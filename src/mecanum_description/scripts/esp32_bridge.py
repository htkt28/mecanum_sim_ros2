#!/usr/bin/env python3
"""ROS 2 Serial Bridge Node connecting Raspberry Pi 5 to ESP32 Mecanum + MPU6050 controller."""

import math
import os
import termios
import time

from geometry_msgs.msg import Quaternion, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray, String


def clamp(val: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, val))


def yaw_to_quaternion(yaw: float) -> Quaternion:
    """Convert planar yaw angle (radians) into a ROS geometry_msgs/Quaternion."""
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


class Esp32MecanumBridge(Node):
    """Bidirectional USB-Serial bridge between ROS 2 and ESP32 motor/IMU controller."""

    def __init__(self) -> None:
        """Initialize ROS 2 publishers, subscribers, parameters, and serial port."""
        super().__init__('esp32_mecanum_bridge')

        self.declare_parameter('serial_port', '/dev/esp32')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('odom_frame_id', 'odom')
        self.declare_parameter('base_frame_id', 'base_link')
        self.declare_parameter('imu_frame_id', 'imu_link')
        self.declare_parameter('cmd_timeout_sec', 1.5)
        # Trần tốc độ & gia tốc chống trượt bánh Mecanum ở tầng cầu nối phần cứng
        # (max_wz=0.18 & max_accel_wz=0.35 giữ xoay êm, không làm hộp văng khỏi khung hình cam)
        self.declare_parameter('max_vx', 0.22)
        self.declare_parameter('max_vy', 0.18)
        self.declare_parameter('max_wz', 0.18)
        self.declare_parameter('max_wheel_speed', 0.28)
        self.declare_parameter('max_accel_xy', 0.65)
        self.declare_parameter('max_accel_wz', 0.45)
        self.declare_parameter('cardinal_only', True)
        self.declare_parameter('enable_arm', True)

        self.port_name = self.get_parameter('serial_port').get_parameter_value().string_value
        self.baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        self.odom_frame = self.get_parameter('odom_frame_id').get_parameter_value().string_value
        self.base_frame = self.get_parameter('base_frame_id').get_parameter_value().string_value
        self.imu_frame = self.get_parameter('imu_frame_id').get_parameter_value().string_value
        self.cmd_timeout = self.get_parameter('cmd_timeout_sec').get_parameter_value().double_value
        self.arm_enabled = bool(self.get_parameter('enable_arm').value)
        self._initial_arm_off_sent = False

        self.odom_pub = self.create_publisher(Odometry, '/wheel/odom', 20)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 20)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 20)
        self.arm_status_pub = self.create_publisher(String, '/arm/status', 10)

        self.cmd_sub = self.create_subscription(Twist, '/cmd_vel', self.cmd_vel_callback, 10)
        self.arm_joints_sub = self.create_subscription(
            Float32MultiArray, '/arm/joint_targets', self.arm_joints_callback, 10
        )
        self.arm_cmd_sub = self.create_subscription(
            String, '/arm/cmd', self.arm_cmd_callback, 10
        )

        self.ser = None
        self.ser_fd: int | None = None
        self.rx_buf = b''
        self.last_reconnect_attempt = 0.0

        self.x = 0.0
        self.y = 0.0
        self.yaw_odom = 0.0
        self.yaw_imu = 0.0
        self.gyro_bias_z = 0.0
        self.bias_samples = 0
        self.last_odom_time = None

        self.latest_cmd = (0.0, 0.0, 0.0)
        self.sent_cmd = (0.0, 0.0, 0.0)
        self.cardinal_axis = ''
        self.last_cmd_msg_time = 0.0
        self.last_ramp_time = time.monotonic()
        self.cmd_active = False

        self.wheel_joints = [
            'front_left_wheel_joint',
            'front_right_wheel_joint',
            'rear_left_wheel_joint',
            'rear_right_wheel_joint',
        ]
        self.arm_joints = [
            'arm_ch0_joint',
            'arm_ch3_joint',
            'arm_ch7_joint',
            'arm_ch11_joint',
            'arm_ch15_joint',
        ]
        self.arm_pos_rad = [
            math.radians(30.0),
            math.radians(0.0),
            math.radians(180.0),
            math.radians(180.0),
            math.radians(90.0),
        ]

        self.connect_serial()
        # Vòng lặp đọc Telemetry 100 Hz và gửi giữ nhịp lệnh /cmd_vel 20 Hz
        self.read_timer = self.create_timer(0.01, self.read_serial_loop)
        self.cmd_timer = self.create_timer(0.05, self.send_cmd_keepalive)

    def _close_fd(self) -> None:
        """Close raw POSIX serial fd without toggling DTR/RTS."""
        if self.ser_fd is not None:
            try:
                os.close(self.ser_fd)
            except Exception:
                pass
            self.ser_fd = None

    def connect_serial(self) -> None:
        """Open USB serial link to ESP32 via TCSANOW/-HUPCL (no reset, no CP210X_PURGE)."""
        now = time.monotonic()
        if now - self.last_reconnect_attempt < 2.0:
            return
        self.last_reconnect_attempt = now
        try:
            fd = os.open(self.port_name, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            baud_map = {
                9600: termios.B9600,
                57600: termios.B57600,
                115200: termios.B115200,
                230400: termios.B230400,
            }
            b_const = baud_map.get(self.baudrate, termios.B115200)
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | b_const
            attrs[3] = 0
            attrs[4] = b_const
            attrs[5] = b_const
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            try:
                while os.read(fd, 4096):
                    pass
            except BlockingIOError:
                pass
            self.ser_fd = fd
            self.rx_buf = b''
            self.get_logger().info(
                f'Connected to ESP32 on {self.port_name} @ {self.baudrate} baud (no-reset)'
            )
            if not self.arm_enabled and not self._initial_arm_off_sent:
                self.write_line('D\n')
                self._initial_arm_off_sent = True
                self.get_logger().info('enable_arm:=false -> Sent ARM_OFF (D) to ESP32')
        except OSError as exc:
            self.ser_fd = None
            self.get_logger().warn(
                f'Waiting for ESP32 on {self.port_name}: {exc}',
                throttle_duration_sec=5.0,
            )

    def write_line(self, text: str) -> None:
        """Write an ASCII command line safely to the ESP32 serial port."""
        if self.ser_fd is None:
            return
        try:
            os.write(self.ser_fd, text.encode('ascii'))
        except OSError as exc:
            self.get_logger().error(f'ESP32 serial write error: {exc}')
            self._close_fd()

    def _clamp_anti_slip(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        """Clamp body twist and lock strictly to 4 cardinal directions (no diagonal motion)."""
        max_vx = float(self.get_parameter('max_vx').value)
        max_vy = float(self.get_parameter('max_vy').value)
        max_wz = float(self.get_parameter('max_wz').value)
        max_wv = float(self.get_parameter('max_wheel_speed').value)
        vx = clamp(vx, -min(0.14, max_vx), max_vx)
        vy = clamp(vy, -max_vy, max_vy)
        wz = clamp(wz, -max_wz, max_wz)

        if bool(self.get_parameter('cardinal_only').value):
            ex = abs(vx)
            ey = abs(vy)
            ez = 0.275 * abs(wz)
            if max(ex, ey, ez) < 1e-4:
                self.cardinal_axis = ''
                return 0.0, 0.0, 0.0
            sx = ex * (1.16 if self.cardinal_axis == 'vx' else 1.0)
            sy = ey * (1.16 if self.cardinal_axis == 'vy' else 1.0)
            sz = ez * (1.22 if self.cardinal_axis == 'wz' else (1.35 if abs(wz) >= 0.058 else 1.0))
            if sz >= sx and sz >= sy and abs(wz) >= 0.015:
                self.cardinal_axis = 'wz'
                wz = math.copysign(clamp(abs(wz), 0.055, max_wz), wz)
                vx, vy = 0.0, 0.0
            elif sy >= sx and abs(vy) >= 0.012:
                self.cardinal_axis = 'vy'
                vy = math.copysign(clamp(abs(vy), 0.078, max_vy), vy)
                vx, wz = 0.0, 0.0
            elif abs(vx) >= 0.012:
                self.cardinal_axis = 'vx'
                vx_lim = max_vx if vx > 0.0 else min(0.14, max_vx)
                vx = math.copysign(clamp(abs(vx), 0.065, vx_lim), vx)
                vy, wz = 0.0, 0.0
            else:
                self.cardinal_axis = ''
                return 0.0, 0.0, 0.0

        peak = abs(vx) + abs(vy) + 0.275 * abs(wz)
        if peak > max_wv and peak > 1e-6:
            sc = max_wv / peak
            vx, vy, wz = vx * sc, vy * sc, wz * sc
        return vx, vy, wz

    def _step_ramped_cmd(
        self, target: tuple[float, float, float], now: float
    ) -> tuple[float, float, float]:
        """Apply smooth single-axis slew-rate limit with zero-cross handoff between axes."""
        dt = clamp(now - self.last_ramp_time, 0.01, 0.15)
        self.last_ramp_time = now
        acc_xy = float(self.get_parameter('max_accel_xy').value)
        acc_wz = float(self.get_parameter('max_accel_wz').value)
        pvx, pvy, pwz = self.sent_cmd
        tvx, tvy, twz = target

        # Khi chuyển giữa các trục (vd: Trượt ngang -> Tiến), phanh trục cũ về 0 hoàn toàn trước
        # để tuyệt đối không xuất hiện tổ hợp vận tốc đi chéo (vx != 0 & vy != 0)!
        if bool(self.get_parameter('cardinal_only').value):
            switching = (
                (abs(tvx) > 1e-4 and (abs(pvy) > 0.006 or abs(pwz) > 0.008))
                or (abs(tvy) > 1e-4 and (abs(pvx) > 0.006 or abs(pwz) > 0.008))
                or (abs(twz) > 1e-4 and (abs(pvx) > 0.006 or abs(pvy) > 0.006))
            )
            if switching:
                self.sent_cmd = (0.0, 0.0, 0.0)
                return self.sent_cmd
        dv_xy = acc_xy * dt
        dv_wz = acc_wz * dt

        def _ramp_axis(tgt: float, prev: float, up_step: float, dn_step: float) -> float:
            # Dải tốc độ vi chỉnh gần hộp (<=0.095 m/s): truyền thẳng và phanh dứt khoát,
            # tránh làm cụt xung nhích lần 2 sau khi Picker đã giới hạn gia tốc!
            if abs(tgt) < 1e-4 and abs(prev) <= 0.105:
                return 0.0
            if abs(tgt) <= 0.095 and abs(prev) <= 0.095 and (tgt * prev) >= -1e-6:
                return tgt
            return prev + clamp(tgt - prev, -dn_step, up_step)

        nvx = _ramp_axis(tvx, pvx, dv_xy, 1.8 * dv_xy)
        nvy = _ramp_axis(tvy, pvy, 0.95 * dv_xy, 1.8 * dv_xy)
        nwz = _ramp_axis(twz, pwz, dv_wz, 2.0 * dv_wz)
        if abs(tvx) < 1e-4 and abs(nvx) < 0.008:
            nvx = 0.0
        if abs(tvy) < 1e-4 and abs(nvy) < 0.008:
            nvy = 0.0
        if abs(twz) < 1e-4 and abs(nwz) < 0.010:
            nwz = 0.0
        self.sent_cmd = (nvx, nvy, nwz)
        return self.sent_cmd

    def cmd_vel_callback(self, msg: Twist) -> None:
        """Clamp incoming /cmd_vel Twist with anti-slip limits and send ramped update."""
        vx, vy, wz = self._clamp_anti_slip(
            float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
        )
        now = time.monotonic()
        self.latest_cmd = (vx, vy, wz)
        self.last_cmd_msg_time = now
        rvx, rvy, rwz = self._step_ramped_cmd(self.latest_cmd, now)
        self.cmd_active = (
            abs(vx) > 1e-4
            or abs(vy) > 1e-4
            or abs(wz) > 1e-4
            or abs(rvx) > 1e-4
            or abs(rvy) > 1e-4
            or abs(rwz) > 1e-4
        )
        self.write_line(f'V,{rvx:.3f},{rvy:.3f},{rwz:.3f}\n')

    def arm_joints_callback(self, msg: Float32MultiArray) -> None:
        """Forward 5-joint target angles [ch0, ch3, ch7, ch11, ch15, (opt)explicit] to ESP32."""
        if not self.arm_enabled:
            return
        if len(msg.data) >= 5:
            a0, a3, a7, a11, a15 = [float(v) for v in msg.data[:5]]
            a15 = max(32.0, min(180.0, a15))
            prefix = 'E' if (len(msg.data) >= 6 and float(msg.data[5]) > 0.5) else 'A'
            self.arm_pos_rad = [math.radians(v) for v in (a0, a3, a7, a11, a15)]
            self.write_line(f'{prefix},{a0:.2f},{a3:.2f},{a7:.2f},{a11:.2f},{a15:.2f}\n')

    def arm_cmd_callback(self, msg: String) -> None:
        """Forward high-level arm command (arm_on, arm_off, arm_kill, home1, home2...) to ESP32."""
        cmd = msg.data.strip().lower()
        if cmd in ('toggle_arm', 'toggle'):
            cmd = 'arm_off' if self.arm_enabled else 'arm_on'

        if cmd in ('arm_on', 'on'):
            self.arm_enabled = True
            self.arm_pos_rad = [math.radians(v) for v in (30.0, 8.0, 180.0, 180.0, 90.0)]
            self.write_line('W\n')
            self.get_logger().info('ARM ON (W) -> Unlocking & waking arm HOME 1 -> HOME 2')
            return
        if cmd in ('arm_off', 'off'):
            self.arm_enabled = False
            self.arm_pos_rad = [math.radians(v) for v in (30.0, 8.0, 180.0, 180.0, 90.0)]
            self.write_line('D\n')
            self.get_logger().info('ARM OFF (D) -> Folding to HOME 2, cutting PWM & locking OFF')
            return
        if cmd in ('arm_kill', 'kill'):
            self.arm_enabled = False
            self.write_line('X\n')
            self.get_logger().warn('ARM KILL (X) -> Instant 0ms PWM cut & locked OFF!')
            return
        if cmd in ('arm_status', 'status', '?'):
            self.write_line('?\n')
            return

        if not self.arm_enabled and cmd != 'relax':
            self.get_logger().warn(
                f'Ignored arm command [{cmd}] because arm is OFF! Send arm_on first.',
                throttle_duration_sec=1.0,
            )
            return

        mapping = {
            'home1': '1\n',
            'home': 'H\n',
            'home2': '2\n',
            'grip': 'G\n',
            'clamp': 'C\n',
            'open': 'O\n',
            'relax': 'S\n',
        }
        if cmd in mapping:
            keep_g = self.arm_pos_rad[4]
            if cmd == 'home1':
                self.arm_pos_rad = [
                    math.radians(90.0),
                    math.radians(90.0),
                    math.radians(90.0),
                    math.radians(90.0),
                    keep_g,
                ]
            elif cmd in ('home', 'home2'):
                self.arm_pos_rad = [
                    math.radians(30.0),
                    math.radians(8.0),
                    math.radians(180.0),
                    math.radians(180.0),
                    keep_g,
                ]
            elif cmd in ('grip', 'clamp'):
                self.arm_pos_rad[4] = math.radians(34.0)
            elif cmd == 'open':
                self.arm_pos_rad[4] = math.radians(90.0)
            self.write_line(mapping[cmd])

    def send_cmd_keepalive(self) -> None:
        """Ramp and refresh /cmd_vel at 20Hz or decelerate cleanly on timeout."""
        if not self.cmd_active:
            self.last_ramp_time = time.monotonic()
            return
        now = time.monotonic()
        elapsed = now - self.last_cmd_msg_time
        if elapsed > self.cmd_timeout:
            self.latest_cmd = (0.0, 0.0, 0.0)
            rvx, rvy, rwz = self._step_ramped_cmd((0.0, 0.0, 0.0), now)
            self.write_line(f'V,{rvx:.3f},{rvy:.3f},{rwz:.3f}\n')
            if abs(rvx) < 1e-4 and abs(rvy) < 1e-4 and abs(rwz) < 1e-4:
                self.cmd_active = False
        else:
            rvx, rvy, rwz = self._step_ramped_cmd(self.latest_cmd, now)
            self.write_line(f'V,{rvx:.3f},{rvy:.3f},{rwz:.3f}\n')
            if (
                abs(self.latest_cmd[0]) < 1e-4
                and abs(self.latest_cmd[1]) < 1e-4
                and abs(self.latest_cmd[2]) < 1e-4
                and abs(rvx) < 1e-4
                and abs(rvy) < 1e-4
                and abs(rwz) < 1e-4
            ):
                self.cmd_active = False

    def read_serial_loop(self) -> None:
        """Read and parse all pending telemetry lines from the ESP32."""
        if self.ser_fd is None:
            self.connect_serial()
            return

        try:
            while True:
                chunk = os.read(self.ser_fd, 8192)
                if not chunk:
                    break
                self.rx_buf += chunk
                if len(self.rx_buf) > 16384:
                    self.rx_buf = self.rx_buf[-4096:]
        except BlockingIOError:
            pass
        except OSError as exc:
            self.get_logger().error(f'ESP32 serial read error: {exc}')
            self._close_fd()
            return

        while b'\n' in self.rx_buf:
            raw, self.rx_buf = self.rx_buf.split(b'\n', 1)
            line = raw.decode('ascii', errors='ignore').strip()
            if line:
                self.handle_line(line)

    def handle_line(self, line: str) -> None:
        """Parse a telemetry frame D,vx,vy,wz,yaw,gz,ax,ay,az,fl,fr,rl,rr."""
        if line.startswith('#'):
            self.get_logger().info(f'ESP32: {line}')
            st_msg = String()
            st_msg.data = line
            self.arm_status_pub.publish(st_msg)
            if 'ARM_POWER_ON' in line or 'ARM_STATE,ENABLED=1' in line:
                self.arm_enabled = True
            elif (
                'ARM_POWERING_OFF' in line
                or 'ARM_POWER_OFF' in line
                or 'ARM_STATE,ENABLED=0' in line
            ):
                self.arm_enabled = False
            if 'MPU6050_READY' in line:
                self.x = 0.0
                self.y = 0.0
                self.yaw_odom = 0.0
                self.yaw_imu = 0.0
                self.gyro_bias_z = 0.0
                self.bias_samples = 0
                self.last_odom_time = None
                self.write_line('R\n')
            return
        if not line.startswith('D,'):
            return

        parts = line.split(',')
        if len(parts) != 13:
            return

        try:
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            return

        vx, vy, wz = vals[0], vals[1], vals[2]
        _, gz_rad_s = vals[3], vals[4]
        ax, ay, az = vals[5], vals[6], vals[7]
        pos_fl, pos_fr, pos_rl, pos_rr = vals[8], vals[9], vals[10], vals[11]

        now_msg = self.get_clock().now().to_msg()
        now_mono = time.monotonic()

        dt = 0.0
        if self.last_odom_time is not None:
            dt = max(0.0, min(0.2, now_mono - self.last_odom_time))
            cos_y = math.cos(self.yaw_odom)
            sin_y = math.sin(self.yaw_odom)
            self.x += (vx * cos_y - vy * sin_y) * dt
            self.y += (vx * sin_y + vy * cos_y) * dt
            self.yaw_odom += wz * dt
        self.last_odom_time = now_mono

        # Thuật toán ZUPT (Zero-Velocity Update) khử trôi Gyro MPU6050 khi xe đứng yên
        wheels_stationary = (
            not self.cmd_active
            and abs(vx) < 0.002
            and abs(vy) < 0.002
            and abs(wz) < 0.005
        )
        if wheels_stationary and self.bias_samples < 40:
            self.gyro_bias_z = (
                (self.gyro_bias_z * self.bias_samples) + gz_rad_s
            ) / (self.bias_samples + 1)
            self.bias_samples += 1
            gz_clean = 0.0
        elif wheels_stationary and abs(gz_rad_s - self.gyro_bias_z) < 0.35:
            self.gyro_bias_z = 0.95 * self.gyro_bias_z + 0.05 * gz_rad_s
            gz_clean = 0.0
        else:
            gz_clean = gz_rad_s - self.gyro_bias_z
            if abs(gz_clean) < 0.008:
                gz_clean = 0.0
            self.yaw_imu += gz_clean * dt

        # 1. Xuất /wheel/odom (hiệp phương sai chuẩn cho bộ lọc EKF)
        odom = Odometry()
        odom.header.stamp = now_msg
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation = yaw_to_quaternion(self.yaw_odom)
        odom.pose.covariance[0] = 0.01
        odom.pose.covariance[7] = 0.03
        odom.pose.covariance[35] = 0.05
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz
        odom.twist.covariance[0] = 0.005
        odom.twist.covariance[7] = 0.02
        odom.twist.covariance[35] = 0.05
        self.odom_pub.publish(odom)

        # 2. Xuất /imu/data từ MPU6050 đã khử trôi ZUPT
        imu = Imu()
        imu.header.stamp = now_msg
        imu.header.frame_id = self.imu_frame
        imu.orientation = yaw_to_quaternion(self.yaw_imu)
        imu.orientation_covariance[0] = 0.01
        imu.orientation_covariance[4] = 0.01
        imu.orientation_covariance[8] = 0.005
        imu.angular_velocity.z = gz_clean
        imu.angular_velocity_covariance[8] = 0.001
        imu.linear_acceleration.x = ax
        imu.linear_acceleration.y = ay
        imu.linear_acceleration.z = az
        imu.linear_acceleration_covariance[0] = 0.05
        imu.linear_acceleration_covariance[4] = 0.05
        imu.linear_acceleration_covariance[8] = 0.05
        self.imu_pub.publish(imu)

        # 3. Xuất /joint_states góc quay thực của 4 bánh xe + 5 khớp tay máy
        js = JointState()
        js.header.stamp = now_msg
        js.name = self.wheel_joints + self.arm_joints
        js.position = [pos_fl, pos_fr, pos_rl, pos_rr] + self.arm_pos_rad
        self.joint_pub.publish(js)


def main(args=None) -> None:
    """Entry point for esp32_mecanum_bridge node."""
    rclpy.init(args=args)
    node = Esp32MecanumBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.write_line('V,0.000,0.000,0.000\n')
    finally:
        node._close_fd()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
