#!/usr/bin/env python3
"""Option 3: Custom YOLO11n 3D Box Detector + 4-DOF RRRR Analytical IK & Smooth Arm Picker."""

import glob
import math
import os
import termios
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
import serial
from std_msgs.msg import Float32MultiArray, String


COLOR_FILTERS = ['ANY', 'DO', 'VANG', 'XANH_LA', 'XANH_DUONG']

BOX_COLOR_THEME = {
    'DO': ((35, 35, 245), (255, 255, 255)),
    'VANG': ((0, 215, 255), (15, 15, 15)),
    'XANH_LA': ((45, 210, 45), (255, 255, 255)),
    'XANH_DUONG': ((255, 130, 20), (255, 255, 255)),
    'KHAC': ((210, 195, 40), (15, 15, 15)),
}


def clamp(val: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, val))


def classify_box_hsv(bgr: np.ndarray, box: np.ndarray) -> str:
    """Classify dominant HSV box color inside inner 55% crop."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(640, max(x1 + 4, x2)), min(480, max(y1 + 4, y2))
    crop = bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    mx, my = max(1, int(w * 0.22)), max(1, int(h * 0.22))
    core = crop[my:max(my + 2, h - my), mx:max(mx + 2, w - mx)]
    if core.size == 0:
        core = crop
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    total = max(1, hsv.shape[0] * hsv.shape[1])
    hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    colored = (sc >= 70) & (vc >= 50)
    counts = {
        'DO': int(np.sum(colored & ((hc <= 10) | (hc >= 166)))),
        'VANG': int(np.sum(colored & (hc >= 16) & (hc <= 36))),
        'XANH_LA': int(np.sum(colored & (hc >= 37) & (hc <= 86))),
        'XANH_DUONG': int(np.sum(colored & (hc >= 92) & (hc <= 136))),
    }
    best_col, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_col if (best_cnt / total) >= 0.24 else 'KHAC'


class AstraBoxArmPicker(Node):
    """Option 3 node: detect 4x4cm colored boxes and drive 4-DOF RRRR arm smoothly to grasp."""

    def __init__(self) -> None:
        """Initialize YOLO11n ONNX model, DH/IK parameters, serial/ROS outputs, and state."""
        super().__init__('astra_box_arm_picker')

        # 1. Tham số Camera & AI YOLO11n
        self.declare_parameter('camera_mode', 'astra')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('webcam_index', 0)
        self.declare_parameter('show_gui', True)
        self.declare_parameter('model_path', '')
        self.declare_parameter('classes_path', '')
        self.declare_parameter('conf_thresh', 0.50)
        self.declare_parameter('nms_thresh', 0.45)
        self.declare_parameter('target_color', 'ANY')
        self.declare_parameter('auto_lock_nearest', True)
        self.declare_parameter('box_size_m', 0.040)

        # 2. Tham số vị trí lắp đặt Camera so với gốc Đế tay máy O_0 (mét & độ)
        # Giá đỡ tay máy nhô +7x10cm trước Tầng 1 (30x24cm); khung Camera (ngang 17cm, cao 3cm,
        # sâu 4cm) nhô tiếp +4cm trước mép giá đỡ -> mặt kính cam tại x ≈ +0.080m, z ≈ +0.015m
        self.declare_parameter('cam_dx_m', 0.080)
        self.declare_parameter('cam_dy_m', 0.000)
        self.declare_parameter('cam_dz_m', 0.015)
        self.declare_parameter('cam_pitch_deg', 27.0)
        self.declare_parameter('grasp_z_offset_m', 0.000)

        # 3. Kích thước Động học DH thực tế 4-DOF RRRR (mét)
        self.declare_parameter('l1_m', 0.090)
        self.declare_parameter('a1_m', 0.020)
        self.declare_parameter('l2_m', 0.120)
        self.declare_parameter('l3_m', 0.120)
        self.declare_parameter('l4_m', 0.100)

        # 4. Ánh xạ góc Động học DH sang góc Servo thực tế trên PCA9685 {CH0, CH3, CH7, CH11, CH15}
        # Home cố định đã hiệu chuẩn: {CH0: 170, CH3: 0, CH7: 180, CH11: 0, CH15: 90}, Gắp = 35
        self.declare_parameter('home_ch0_deg', 170.0)
        self.declare_parameter('home_ch3_deg', 0.0)
        self.declare_parameter('home_ch7_deg', 180.0)
        self.declare_parameter('home_ch11_deg', 0.0)
        self.declare_parameter('grip_open_deg', 90.0)
        self.declare_parameter('grip_box_deg', 35.0)

        # Cấu hình mốc góc Động học DH chuẩn theo:
        #   1) (CH3=90, CH7=90, CH11=90) thẳng đứng lên trần
        #   2) Home {0:170, 3:0, 7:180, 11:0, 15:90} tạo HÌNH VUÔNG đầu gắp hướng vào thân xe:
        #      - CH0  = 90 + theta1  (90° thẳng hướng xe, 180° sang Trái, 0° sang Phải)
        #      - CH3  = theta2       (0° vươn ngang ra, 90° thẳng đứng lên, 180° ngửa ra sau)
        #      - CH7  = 90 - theta3  (90° thẳng hàng CH3, 180° chúc vuông góc xuống -90°)
        #      - CH11 = 90 + theta4  (90° thẳng hàng CH7, 0° gập -90° vào thân xe, 180° ngửa lên)
        self.declare_parameter('base_forward_deg', 90.0)
        self.declare_parameter('ch3_at_dh0_deg', 0.0)
        self.declare_parameter('ch7_at_dh0_deg', 90.0)
        self.declare_parameter('ch11_at_dh0_deg', 90.0)
        self.declare_parameter('dir_ch0', 1.0)
        self.declare_parameter('dir_ch3', 1.0)
        self.declare_parameter('dir_ch7', -1.0)
        self.declare_parameter('dir_ch11', 1.0)

        # 5. Chế độ xuất lệnh xuống ESP32 & tự động vươn tới hộp trên Raspberry Pi 5
        self.declare_parameter('use_direct_serial', 'auto')
        self.declare_parameter('serial_port', 'auto')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('auto_reach_hover', True)
        self.declare_parameter('hover_z_offset_m', 0.030)
        self.declare_parameter('enable_base_approach', False)
        self.declare_parameter('pick_standoff_x_m', 0.20)

        self.camera_mode = str(self.get_parameter('camera_mode').value).strip().lower()
        self.use_compressed = bool(self.get_parameter('use_compressed').value)
        self.show_gui = bool(self.get_parameter('show_gui').value)
        if (
            self.show_gui
            and self.camera_mode != 'pi_viewer'
            and not os.environ.get('DISPLAY')
            and not os.environ.get('WAYLAND_DISPLAY')
        ):
            self.show_gui = False
            self.get_logger().info(
                'Headless Raspberry Pi 5 detected (no DISPLAY) -> GUI disabled locally; '
                'streaming /box_arm_picker/debug_image/compressed for Laptop viewer!'
            )
        self.target_color = str(self.get_parameter('target_color').value).strip().upper()
        self.auto_lock_nearest = bool(self.get_parameter('auto_lock_nearest').value)

        self.bridge = CvBridge()
        self.depth_img: np.ndarray | None = None
        self.fx = 570.34
        self.fy = 570.34
        self.cx = 319.5
        self.cy = 239.5
        self.intrinsics_ready = False
        self.node_t0 = time.monotonic()

        self.sess = None
        self.class_names: list[str] = []
        if self.camera_mode != 'pi_viewer':
            model_file, self.class_names = self._load_yolo_model()
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = 4
            self.sess = ort.InferenceSession(
                model_file, sess_options=opts, providers=['CPUExecutionProvider']
            )
            in_meta = self.sess.get_inputs()[0]
            self.input_name = in_meta.name
            self.inp_h = int(in_meta.shape[2]) if isinstance(in_meta.shape[2], int) else 640
            self.inp_w = int(in_meta.shape[3]) if isinstance(in_meta.shape[3], int) else 640

        # Trạng thái khóa mục tiêu & máy trạng thái vươn/gắp hộp
        self.detections: list[dict] = []
        self.locked_pos_arm: np.ndarray | None = None
        self.locked_color: str = 'ANY'
        self.locked_cls_name: str = ''
        self.locked_box_2d: np.ndarray | None = None
        self.locked_last_seen = 0.0
        self.stable_lock_frames = 0
        self.pending_click: tuple[int, int] | None = None

        self.live_track_hover = bool(self.get_parameter('auto_reach_hover').value)
        self.pick_state = 'IDLE'
        self.pick_phase_t0 = 0.0
        self.pick_phase_dur = 4.5
        self.pick_phase_sent = False
        self.z_nudge_m = 0.0
        self.pitch_nudge_deg = 0.0
        self.pick_target_xyz = np.array([0.20, 0.0, 0.02], dtype=np.float64)
        self.last_cmd_angles = self._home_angles()
        self.last_serial_send = 0.0
        self.last_hover_send = 0.0
        self.resolved_port = ''

        # Kết nối ROS 2 Publishers / Subscribers
        self.arm_joints_pub = self.create_publisher(Float32MultiArray, '/arm/joint_targets', 10)
        self.arm_cmd_pub = self.create_publisher(String, '/arm/cmd', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.debug_pub = self.create_publisher(Image, '/box_arm_picker/debug_image', 5)
        self.debug_comp_pub = self.create_publisher(
            CompressedImage, '/box_arm_picker/debug_image/compressed', 5
        )
        self.status_pub = self.create_publisher(String, '/box_arm_picker/status', 5)

        self.ser: serial.Serial | None = None
        self.ser_fd: int | None = None
        self.ser_rx_buf = b''
        self.esp32_live = False
        self.esp32_folding_home2 = False
        self.window_name = (
            'Option 3: Box Arm Picker '
            '(Click:Chon | T:Vuon | G:Gap | O:Mo | 1:Home1(90) | 2/H:Home2 | F:Mau | S:Tha long)'
        )
        self.gui_ready = False
        self.fps_ema = 0.0
        self.last_frame_ts = time.monotonic()
        self.cap = None

        if self.camera_mode == 'pi_viewer':
            self.viewer_cmd_pub = self.create_publisher(String, '/box_arm_picker/cmd', 10)
            self.viewer_sub = self.create_subscription(
                CompressedImage,
                '/box_arm_picker/debug_image/compressed',
                self._pi_viewer_cb,
                qos_profile_sensor_data,
            )
            self.get_logger().info(
                'Option 3 [Laptop Remote Viewer] ready! Receiving HUD from Raspberry Pi 5...'
            )
            return

        self.ext_cmd_sub = self.create_subscription(
            String, '/box_arm_picker/cmd', self._ext_cmd_cb, 10
        )
        if self._want_direct_serial():
            self._open_direct_serial()

        if self.camera_mode == 'astra':
            try:
                get_package_share_directory('astra_camera')
            except Exception:
                self.camera_mode = 'webcam'
                self.get_logger().info(
                    'astra_camera pkg not present -> opening Orbbec Astra Pro RGB directly '
                    'via V4L2 (/dev/video0) + 4x4cm 3D pinhole localization!'
                )

        if self.camera_mode == 'webcam':
            cam_idx = int(self.get_parameter('webcam_index').value)
            self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(cam_idx)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cam_timer = self.create_timer(1.0 / 15.0, self._webcam_loop)
        else:
            self.info_sub = self.create_subscription(
                CameraInfo, '/camera/depth/camera_info', self._info_cb, qos_profile_sensor_data
            )
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self._depth_cb, qos_profile_sensor_data
            )
            if self.use_compressed:
                self.color_sub = self.create_subscription(
                    CompressedImage,
                    '/camera/color/image_raw/compressed',
                    self._compressed_cb,
                    qos_profile_sensor_data,
                )
            else:
                self.color_sub = self.create_subscription(
                    Image, '/camera/color/image_raw', self._color_cb, qos_profile_sensor_data
                )

        self.serial_timer = self.create_timer(0.02, self._drain_serial_loop)
        self.fsm_timer = self.create_timer(0.05, self._state_machine_tick)
        self.get_logger().info(
            f'Option 3 [AstraBoxArmPicker] ready! AutoReachHover={self.live_track_hover} | '
            f'Classes: {self.class_names}'
        )

    def _home_angles(self, keep_ch15: float | None = None) -> list[float]:
        """Return HOME 2 Square pose [CH0, CH3, CH7, CH11, CH15] (preserving CH15 if given)."""
        grip = (
            float(self.get_parameter('grip_open_deg').value)
            if keep_ch15 is None
            else float(keep_ch15)
        )
        return [
            float(self.get_parameter('home_ch0_deg').value),
            float(self.get_parameter('home_ch3_deg').value),
            float(self.get_parameter('home_ch7_deg').value),
            float(self.get_parameter('home_ch11_deg').value),
            grip,
        ]

    def _load_yolo_model(self) -> tuple[str, list[str]]:
        """Locate custom_objects.onnx and custom_classes.txt."""
        try:
            share_dir = get_package_share_directory('mecanum_description')
            share_models = os.path.join(share_dir, 'models')
        except Exception:
            share_models = os.path.join(os.path.dirname(__file__), '..', 'models')

        src_models = os.path.expanduser('~/mecanum_sim_ws/src/mecanum_description/models')
        u_mod = str(self.get_parameter('model_path').value).strip()
        u_cls = str(self.get_parameter('classes_path').value).strip()

        for m_p, c_p in [
            (u_mod, u_cls),
            (
                os.path.join(src_models, 'custom_objects.onnx'),
                os.path.join(src_models, 'custom_classes.txt'),
            ),
            (
                os.path.join(share_models, 'custom_objects.onnx'),
                os.path.join(share_models, 'custom_classes.txt'),
            ),
        ]:
            if m_p and os.path.isfile(m_p) and os.path.getsize(m_p) > 50_000:
                names = []
                if c_p and os.path.isfile(c_p):
                    with open(c_p, 'r', encoding='utf-8') as f:
                        names = [ln.strip() for ln in f if ln.strip()]
                return m_p, (names or ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien'])

        fallback = os.path.join(share_models, 'yolo11n.onnx')
        return fallback, ['object']

    def _want_direct_serial(self) -> bool:
        """Determine whether to write directly to ESP32 USB or delegate to esp32_bridge."""
        val = str(self.get_parameter('use_direct_serial').value).strip().lower()
        if val in ('true', '1', 'yes'):
            return True
        if val in ('false', '0', 'no'):
            return False
        # 'auto': nếu đã có esp32_mecanum_bridge đang lắng nghe /arm/joint_targets thì nhường cổng
        has_bridge = self.arm_joints_pub.get_subscription_count() > 0
        if has_bridge and self.ser_fd is not None:
            self._close_direct_serial()
        return not has_bridge

    def _close_direct_serial(self) -> None:
        """Close raw POSIX fd cleanly without toggling DTR/RTS."""
        if self.ser_fd is not None:
            try:
                os.close(self.ser_fd)
            except Exception:
                pass
            self.ser_fd = None

    def _configure_raw_fd(self, fd: int, baud: int = 115200) -> None:
        """Configure 8N1 raw tty with TCSANOW and -HUPCL (no ESP32 reset, no CP210X_PURGE)."""
        baud_map = {
            9600: termios.B9600,
            57600: termios.B57600,
            115200: termios.B115200,
            230400: termios.B230400,
        }
        b_const = baud_map.get(baud, termios.B115200)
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

    def _detect_esp32_port(self) -> str:
        """Auto-detect ESP32 USB serial port without resetting ESP32 (skipping LD14 0x54 0x2c)."""
        cfg_port = str(self.get_parameter('serial_port').value).strip()
        if cfg_port and cfg_port.lower() != 'auto' and os.path.exists(cfg_port):
            return cfg_port
        if os.path.exists('/dev/esp32'):
            return '/dev/esp32'

        raw_ports = sorted(glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*'))
        for port in raw_ports:
            fd = None
            try:
                fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                self._configure_raw_fd(fd, int(self.get_parameter('baudrate').value))
                time.sleep(0.16)
                sample = b''
                try:
                    sample = os.read(fd, 512)
                except BlockingIOError:
                    pass
                os.close(fd)
                fd = None
                if b'\x54\x2c' in sample:
                    continue  # Bỏ qua cổng LiDAR LD14
                return port
            except Exception:
                if fd is not None:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                continue
        return raw_ports[0] if raw_ports else '/dev/ttyUSB0'

    def _open_direct_serial(self) -> None:
        """Open direct USB serial link without resetting ESP32 or triggering CP210X_PURGE."""
        port = self._detect_esp32_port()
        baud = int(self.get_parameter('baudrate').value)
        try:
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            self._configure_raw_fd(fd, baud)
            t0 = time.monotonic()
            got = b''
            while time.monotonic() - t0 < 0.25:
                try:
                    chunk = os.read(fd, 4096)
                    if chunk:
                        got += chunk
                except BlockingIOError:
                    time.sleep(0.03)
            # Nếu CP2102 bị kẹt FIFO (0 byte hoặc lặp vô tận không có '\nD,') sau khi nạp esptool
            if len(got) == 0 or (len(got) > 120 and b'\nD,' not in got and b'#INFO' not in got):
                os.close(fd)
                wake = serial.Serial()
                wake.port = port
                wake.baudrate = baud
                wake.timeout = 0.05
                wake.dtr = False
                wake.rts = False
                wake._reset_input_buffer = lambda: None
                wake.open()
                w_attrs = termios.tcgetattr(wake.fd)
                w_attrs[2] &= ~termios.HUPCL
                termios.tcsetattr(wake.fd, termios.TCSANOW, w_attrs)
                wake.close()
                fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                self._configure_raw_fd(fd, baud)
                self.esp32_live = False
                self.get_logger().info(
                    f'Woke ESP32/CP2102 on {port} (waiting ~32s if ESP32 is doing Home startup)...'
                )
            else:
                if b'D,' in got or b'ARM_HOME_READY' in got:
                    self.esp32_live = True
            self.ser_fd = fd
            self.resolved_port = port
            self.get_logger().info(
                f'Direct Serial connected to ESP32 on {port} @ {baud} (live={self.esp32_live})'
            )
        except Exception as exc:
            self.ser_fd = None
            self.get_logger().warn(f'Direct Serial ({port}) not open yet: {exc}')

    def _drain_serial_loop(self) -> None:
        """Continuously drain 40Hz D,... telemetry from ESP32 so CP2102 FIFO never overflows."""
        if not self._want_direct_serial() or self.ser_fd is None:
            return
        try:
            while True:
                chunk = os.read(self.ser_fd, 8192)
                if not chunk:
                    break
                self.ser_rx_buf += chunk
                if len(self.ser_rx_buf) > 16384:
                    self.ser_rx_buf = self.ser_rx_buf[-4096:]
        except BlockingIOError:
            pass
        except OSError as exc:
            self.get_logger().warn(f'ESP32 serial read error: {exc}')
            self._close_direct_serial()
            return

        while b'\n' in self.ser_rx_buf:
            raw_ln, self.ser_rx_buf = self.ser_rx_buf.split(b'\n', 1)
            ln = raw_ln.decode('ascii', errors='ignore').strip()
            if not ln:
                continue
            if ln.startswith('D,'):
                if not self.esp32_live and not self.esp32_folding_home2:
                    self.esp32_live = True
                    self.get_logger().info('ESP32 telemetry LIVE -> Arm ready to reach & grasp!')
            elif ln.startswith('#'):
                self.get_logger().info(f'ESP32: {ln}')
                if 'ARM_HOME1_READY' in ln:
                    self.esp32_folding_home2 = True
                    self.esp32_live = False
                elif 'ARM_HOME_READY' in ln:
                    self.esp32_folding_home2 = False
                    self.esp32_live = True

    def clamp_anti_collision(self, angles_5: list[float]) -> list[float]:
        """Enforce coupled anti-backward-tilt, self-collision, & gripper gear limits."""
        grip_min = float(self.get_parameter('grip_box_deg').value)
        ch0 = clamp(float(angles_5[0]), 0.0, 180.0)
        in_center_zone = 20.0 < ch0 < 160.0

        # 1. Liên động CH0 <-> CH3: vùng giữa [0°..90°]; ngoài hông [0°..135°]
        ch3_min = 0.0
        ch3_max = 90.0 if in_center_zone else 135.0
        ch3 = clamp(float(angles_5[1]), ch3_min, ch3_max)

        # 2. Liên động CH3 <-> CH7 (th23 = 90 + ch3 - ch7 <= 90 => ch7 >= ch3 ở giữa)
        ch7_min = max(55.0, ch3) if in_center_zone else max(0.0, ch3 - 5.0)
        ch7_max = 180.0
        ch7 = clamp(float(angles_5[2]), ch7_min, ch7_max)

        ch11 = clamp(float(angles_5[3]), 0.0, 175.0)
        ch15 = clamp(float(angles_5[4]), grip_min, 92.0)

        # 3. Liên động CH11 (phi = ch3 - ch7 + ch11 <= 90° ở vùng giữa)
        if in_center_zone:
            ch11_max_safe = clamp(90.0 + ch7 - ch3, 0.0, 175.0)
            ch11 = min(ch11, ch11_max_safe)

        # 4. Chặn 3D FK nếu chạm Camera / sàn / trụ đế (nội suy lồi tại cùng ch0)
        if not self.is_pose_collision_free_3d(ch0, ch3, ch7, ch11):
            ref = [ch0, 50.0, 110.0, 90.0]
            lo, hi = 0.0, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                cand = [ref[j] + mid * ([ch0, ch3, ch7, ch11][j] - ref[j]) for j in range(4)]
                if self.is_pose_collision_free_3d(*cand):
                    lo = mid
                else:
                    hi = mid
            ch0 = ref[0] + lo * (ch0 - ref[0])
            ch3 = ref[1] + lo * (ch3 - ref[1])
            ch7 = ref[2] + lo * (ch7 - ref[2])
            ch11 = ref[3] + lo * (ch11 - ref[3])

        return [ch0, ch3, ch7, ch11, ch15]

    def is_pose_collision_free_3d(
        self, ch0: float, ch3: float, ch7: float, ch11: float
    ) -> bool:
        """Verify in 3D FK that arm never hits LiDAR, chassis, Astra camera, base, or floor."""
        in_center_zone = 20.0 < ch0 < 160.0
        ch3_lo = 0.0
        ch3_hi = 90.0 if in_center_zone else 135.0
        ch7_lo = max(55.0, ch3) if in_center_zone else max(0.0, ch3 - 5.0)
        ch7_hi = 180.0
        if not (
            0.0 <= ch0 <= 180.0
            and ch3_lo - 1e-3 <= ch3 <= ch3_hi + 1e-3
            and ch7_lo - 1e-3 <= ch7 <= ch7_hi + 1e-3
            and 0.0 <= ch11 <= 175.0
        ):
            return False
        if in_center_zone and (90.0 + ch3 - ch7) > 90.5:
            return False
        if in_center_zone and (ch3 - ch7 + ch11) > 90.5:
            return False

        l1 = float(self.get_parameter('l1_m').value)
        a1 = float(self.get_parameter('a1_m').value)
        l2 = float(self.get_parameter('l2_m').value)
        l3 = float(self.get_parameter('l3_m').value)
        l4 = float(self.get_parameter('l4_m').value)

        th1 = math.radians(ch0 - 90.0)
        th2 = math.radians(ch3)
        th23 = math.radians(90.0 + ch3 - ch7)
        phi = math.radians(ch3 - ch7 + ch11)

        r_el = a1 + l2 * math.cos(th2)
        z_el = l1 + l2 * math.sin(th2)
        r_wr = r_el + l3 * math.cos(th23)
        z_wr = z_el + l3 * math.sin(th23)
        r_tcp = r_wr + l4 * math.cos(phi)
        z_tcp = z_wr + l4 * math.sin(phi)
        r_mid3 = 0.5 * (r_el + r_wr)
        z_mid3 = 0.5 * (z_el + z_wr)
        r_mid4 = 0.5 * (r_wr + r_tcp)
        z_mid4 = 0.5 * (z_wr + z_tcp)

        pts = (
            (r_el, z_el),
            (r_mid3, z_mid3),
            (r_wr, z_wr),
            (r_mid4, z_mid4),
            (r_tcp, z_tcp),
        )
        for idx_p, (r_pt, z_pt) in enumerate(pts):
            x_pt = r_pt * math.cos(th1)
            y_pt = r_pt * math.sin(th1)
            ay = abs(y_pt)
            if x_pt < -0.020 and ay < 0.140:
                return False
            if -0.025 <= x_pt <= 0.055 and ay <= 0.056 and -0.023 <= z_pt <= 0.012:
                return False
            if -0.180 <= x_pt <= -0.020 and ay <= 0.125 and z_pt <= 0.012:
                return False
            if 0.032 <= x_pt <= 0.112 and ay <= 0.115 and -0.035 <= z_pt <= 0.052:
                return False
            if -0.115 <= x_pt <= 0.015 and 0.120 <= ay <= 0.185 and z_pt <= 0.008:
                return False
            if z_pt < -0.095:
                return False
            if idx_p >= 2 and abs(r_pt) < 0.050 and -0.005 <= z_pt < 0.135:
                return False
        return True

    def _send_arm_angles(self, angles_5: list[float]) -> None:
        """Send 5-joint smooth S-curve targets through coupled anti-collision shield."""
        clean = self.clamp_anti_collision(angles_5)
        self.last_cmd_angles = clean

        msg = Float32MultiArray()
        msg.data = clean
        self.arm_joints_pub.publish(msg)

        if self._want_direct_serial():
            if self.ser_fd is None:
                now = time.monotonic()
                if now - self.last_serial_send > 2.0:
                    self.last_serial_send = now
                    self._open_direct_serial()
            if self.ser_fd is not None:
                try:
                    line = (
                        f'A,{clean[0]:.2f},{clean[1]:.2f},'
                        f'{clean[2]:.2f},{clean[3]:.2f},{clean[4]:.2f}\n'
                    )
                    os.write(self.ser_fd, line.encode('ascii'))
                except Exception as exc:
                    self.get_logger().warn(f'Serial write error: {exc}')
                    self._close_direct_serial()

    def _send_special_arm_cmd(self, cmd_name: str) -> None:
        """Send special arm command ('home', 'open', 'grip', 'relax')."""
        s_msg = String()
        s_msg.data = cmd_name
        self.arm_cmd_pub.publish(s_msg)

        if self._want_direct_serial() and self.ser_fd is not None:
            direct_map = {
                'home1': b'1\n',
                'home': b'H\n',
                'home2': b'2\n',
                'open': b'O\n',
                'grip': b'G\n',
                'relax': b'S\n',
            }
            if cmd_name in direct_map:
                try:
                    os.write(self.ser_fd, direct_map[cmd_name])
                except Exception:
                    pass

    # =========================================================================
    # ĐỘNG HỌC NGƯỢC GIẢI TÍCH 4-DOF RRRR (ELBOW-UP) + TỰ ĐỘNG THÍCH NGHI GÓC CHỤP
    # =========================================================================
    def solve_arm_ik(
        self, x_m: float, y_m: float, z_m: float, gripper_deg: float
    ) -> tuple[bool, list[float], float]:
        """Solve 4-DOF RRRR analytical Elbow-Up IK in arm base frame O_0 (meters -> servo deg)."""
        l1 = float(self.get_parameter('l1_m').value)
        a1 = float(self.get_parameter('a1_m').value)
        l2 = float(self.get_parameter('l2_m').value)
        l3 = float(self.get_parameter('l3_m').value)
        l4 = float(self.get_parameter('l4_m').value)

        base_fwd = float(self.get_parameter('base_forward_deg').value)
        ch3_ref = float(self.get_parameter('ch3_at_dh0_deg').value)
        ch7_ref = float(self.get_parameter('ch7_at_dh0_deg').value)
        ch11_ref = float(self.get_parameter('ch11_at_dh0_deg').value)

        d0 = float(self.get_parameter('dir_ch0').value)
        d3 = float(self.get_parameter('dir_ch3').value)
        d7 = float(self.get_parameter('dir_ch7').value)
        d11 = float(self.get_parameter('dir_ch11').value)

        r_horiz = math.hypot(x_m, y_m)
        if r_horiz < 0.07 or x_m < 0.02:
            return False, self.last_cmd_angles, 0.0

        theta1_deg = math.degrees(math.atan2(y_m, x_m))
        servo_ch0 = base_fwd + d0 * theta1_deg
        if not (0.0 <= servo_ch0 <= 180.0):
            return False, self.last_cmd_angles, 0.0

        # Ưu tiên chụp thẳng từ trên xuống (-90°), tự động cuộn cổ tay cho hộp sát cam (13..17cm)
        # và duỗi vươn góc nghiêng khi hộp ở xa (24..30cm)
        for pitch_deg in (
            -90.0, -82.0, -96.0, -74.0, -104.0, -66.0, -112.0,
            -58.0, -120.0, -50.0, -42.0, -34.0, -26.0, -18.0, -10.0, 0.0,
        ):
            phi = math.radians(pitch_deg)
            rw = r_horiz - a1 - l4 * math.cos(phi)
            zw = z_m - l1 - l4 * math.sin(phi)
            c3 = (rw * rw + zw * zw - l2 * l2 - l3 * l3) / (2.0 * l2 * l3)
            if abs(c3) > 1.0001:
                continue

            theta3 = -math.acos(clamp(c3, -1.0, 1.0))  # Cấu hình Khuỷu nâng (Elbow-Up <= 0)
            theta2 = math.atan2(zw, rw) - math.atan2(
                l3 * math.sin(theta3), l2 + l3 * math.cos(theta3)
            )
            theta4 = phi - theta2 - theta3

            th2_deg = math.degrees(theta2)
            th3_deg = math.degrees(theta3)
            th4_deg = math.degrees(theta4)

            servo_ch3 = ch3_ref + d3 * th2_deg
            servo_ch7 = ch7_ref + d7 * th3_deg
            servo_ch11 = ch11_ref + d11 * th4_deg

            if (
                0.0 <= servo_ch3 <= 180.0
                and 0.0 <= servo_ch7 <= 180.0
                and 0.0 <= servo_ch11 <= 180.0
                and self.is_pose_collision_free_3d(
                    servo_ch0, servo_ch3, servo_ch7, servo_ch11
                )
            ):
                sol = [servo_ch0, servo_ch3, servo_ch7, servo_ch11, gripper_deg]
                return True, sol, pitch_deg

        return False, self.last_cmd_angles, 0.0

    # =========================================================================
    # XỬ LÝ CAMERA, YOLO11n & ĐỊNH VỊ 3D CỰ LY GẦN CHO HỘP 4x4 CM
    # =========================================================================
    def _info_cb(self, msg: CameraInfo) -> None:
        if not self.intrinsics_ready and len(msg.k) >= 6 and msg.k[0] > 0.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])
            self.intrinsics_ready = True

    def _depth_cb(self, msg: Image) -> None:
        try:
            self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception:
            pass

    def _compressed_cb(self, msg: CompressedImage) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            self._process_frame(bgr, msg.header)

    def _color_cb(self, msg: Image) -> None:
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self._process_frame(bgr, msg.header)
        except Exception:
            pass

    def _webcam_loop(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                hdr = PoseStamped().header
                hdr.stamp = self.get_clock().now().to_msg()
                hdr.frame_id = 'camera_color_optical_frame'
                self._process_frame(bgr, hdr)

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if self.camera_mode == 'pi_viewer':
            if event == cv2.EVENT_LBUTTONDOWN:
                m = String()
                m.data = f'click:{int(x)},{int(y)}'
                self.viewer_cmd_pub.publish(m)
            elif event == cv2.EVENT_RBUTTONDOWN:
                m = String()
                m.data = 'unlock'
                self.viewer_cmd_pub.publish(m)
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click = (int(x), int(y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.locked_pos_arm = None
            self.stable_lock_frames = 0
            self.live_track_hover = False

    def _pi_viewer_cb(self, msg: CompressedImage) -> None:
        """Display compressed HUD streamed from Pi 5 and forward Laptop key/mouse cmds."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        vis = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if vis is None:
            return
        if not self.gui_ready:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 860, 640)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.gui_ready = True
        cv2.imshow(self.window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        key_map = {
            ord('g'): 'grasp', ord('G'): 'grasp', ord(' '): 'grasp',
            ord('t'): 'track', ord('T'): 'track',
            ord('o'): 'open', ord('O'): 'open',
            ord('1'): 'home1',
            ord('2'): 'home2', ord('h'): 'home', ord('H'): 'home',
            ord('s'): 'relax', ord('S'): 'relax',
            ord('a'): 'auto_lock', ord('A'): 'auto_lock',
            ord('f'): 'filter', ord('F'): 'filter',
            ord('['): 'z_down', ord(']'): 'z_up',
            ord('-'): 'pitch_down', ord('='): 'pitch_up',
        }
        if key in key_map:
            out = String()
            out.data = key_map[key]
            self.viewer_cmd_pub.publish(out)

    def _ext_cmd_cb(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        if cmd.startswith('click:'):
            parts = cmd[6:].split(',')
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                self.pending_click = (int(parts[0]), int(parts[1]))
        elif cmd == 'unlock':
            self.locked_pos_arm = None
            self.stable_lock_frames = 0
            self.live_track_hover = False
        elif cmd == 'auto_lock':
            self.auto_lock_nearest = not self.auto_lock_nearest
        elif cmd == 'filter':
            idx = (
                (COLOR_FILTERS.index(self.target_color) + 1) % len(COLOR_FILTERS)
                if self.target_color in COLOR_FILTERS else 0
            )
            self.target_color = COLOR_FILTERS[idx]
        elif cmd in ('grasp', 'pick', 'g'):
            self._trigger_grasp()
        elif cmd in ('track', 't'):
            self.live_track_hover = not self.live_track_hover
            self.get_logger().info(f'Live Hover Reach -> {self.live_track_hover}')
        elif cmd in ('home1', '1'):
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self.last_cmd_angles = [90.0, 90.0, 90.0, 90.0, 90.0]
            self._send_special_arm_cmd('home1')
        elif cmd in ('home', 'home2', 'h', '2'):
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self.last_cmd_angles = self._home_angles(keep_ch15=self.last_cmd_angles[4])
            self._send_special_arm_cmd('home2')
        elif cmd in ('open', 'o'):
            self.last_cmd_angles[4] = float(self.get_parameter('grip_open_deg').value)
            self._send_special_arm_cmd('open')
        elif cmd in ('relax', 's'):
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self._send_special_arm_cmd('relax')
        elif cmd == 'z_down':
            self.z_nudge_m = clamp(self.z_nudge_m - 0.010, -0.090, 0.090)
            self.get_logger().info(f'Nudge Z offset -> {self.z_nudge_m*100:+.1f} cm')
        elif cmd == 'z_up':
            self.z_nudge_m = clamp(self.z_nudge_m + 0.010, -0.090, 0.090)
            self.get_logger().info(f'Nudge Z offset -> {self.z_nudge_m*100:+.1f} cm')
        elif cmd == 'pitch_down':
            self.pitch_nudge_deg = clamp(self.pitch_nudge_deg - 2.0, -25.0, 25.0)
            self.get_logger().info(f'Nudge Cam Pitch -> {self.pitch_nudge_deg:+.1f} deg')
        elif cmd == 'pitch_up':
            self.pitch_nudge_deg = clamp(self.pitch_nudge_deg + 2.0, -25.0, 25.0)
            self.get_logger().info(f'Nudge Cam Pitch -> {self.pitch_nudge_deg:+.1f} deg')

    def _detect_boxes(self, bgr: np.ndarray) -> list[tuple[np.ndarray, int, float]]:
        """Run YOLO11n ONNX inference on 640x480 BGR image."""
        scale = min(self.inp_w / 640.0, self.inp_h / 480.0)
        nw, nh = int(round(640 * scale)), int(round(480 * scale))
        px, py = (self.inp_w - nw) // 2, (self.inp_h - nh) // 2
        inp = np.full((self.inp_h, self.inp_w, 3), 114, dtype=np.uint8)
        inp[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh))

        rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        pred = self.sess.run(None, {self.input_name: blob})[0][0].T

        conf_th = float(self.get_parameter('conf_thresh').value)
        nms_th = float(self.get_parameter('nms_thresh').value)
        scores = pred[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(pred)), cls_ids]
        mask = confs >= conf_th
        if not np.any(mask):
            return []

        cb = pred[mask, :4]
        c_cls = cls_ids[mask]
        c_conf = confs[mask]
        cx = (cb[:, 0] - px) / scale
        cy = (cb[:, 1] - py) / scale
        bw = cb[:, 2] / scale
        bh = cb[:, 3] / scale
        x1 = np.clip(cx - 0.5 * bw, 0.0, 639.0)
        y1 = np.clip(cy - 0.5 * bh, 0.0, 479.0)
        x2 = np.clip(cx + 0.5 * bw, 0.0, 639.0)
        y2 = np.clip(cy + 0.5 * bh, 0.0, 479.0)

        nms_boxes = [
            [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
            for i in range(len(c_conf))
        ]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, c_conf.tolist(), conf_th, nms_th)
        if len(idxs) == 0:
            return []

        out = []
        for i in np.array(idxs).flatten():
            if (x2[i] - x1[i]) >= 14.0 and (y2[i] - y1[i]) >= 14.0:
                out.append((
                    np.array([x1[i], y1[i], x2[i], y2[i]], dtype=np.float32),
                    int(c_cls[i]),
                    float(c_conf[i]),
                ))
        return out

    def _box_to_arm_xyz(self, box: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Convert 2D bounding box + RGB-D / 4cm pinhole size into Arm Base (x, y, z) in meters."""
        x1, y1, x2, y2 = box
        bw_px = float(x2 - x1)
        bh_px = float(y2 - y1)
        # Nếu hộp ở sát mép dưới ảnh (y2 >= 474) bị khuất đáy, ưu tiên bề ngang không bị cắt
        if y2 >= 474.0 and x1 > 8.0 and x2 < 631.0:
            span_px = max(18.0, bw_px)
            cu = int(0.5 * (x1 + x2))
            cv = int(min(479.0, y1 + 0.5 * bw_px))
        else:
            span_px = max(18.0, 0.5 * (bw_px + bh_px))
            cu, cv = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
        box_sz = float(self.get_parameter('box_size_m').value)

        z_opt = None
        if self.depth_img is not None:
            dh, dw = self.depth_img.shape[:2]
            su = int(np.clip(cu * dw / 640.0, 4, dw - 5))
            sv = int(np.clip(cv * dh / 480.0, 4, dh - 5))
            rx = max(3, int((x2 - x1) * 0.25 * dw / 640.0))
            ry = max(3, int((y2 - y1) * 0.25 * dh / 480.0))
            roi = self.depth_img[
                max(0, sv - ry):min(dh, sv + ry),
                max(0, su - rx):min(dw, su + rx),
            ]
            if roi.dtype == np.uint16:
                valid = roi[(roi > 350) & (roi < 2500)]
                if valid.size >= 5:
                    z_opt = float(np.median(valid)) * 0.001
            else:
                valid = roi[np.isfinite(roi) & (roi > 0.35) & (roi < 2.5)]
                if valid.size >= 5:
                    z_opt = float(np.median(valid))

        # Cự ly gần (< 0.42m vùng mù hồng ngoại Astra Pro) -> nội suy từ kích thước hộp thực tế
        z_pinhole = clamp(box_sz * self.fx / span_px, 0.10, 1.50)
        if z_opt is None:
            z_opt = z_pinhole
        elif z_opt < 0.48:
            z_opt = 0.5 * z_opt + 0.5 * z_pinhole

        x_opt = (float(cu) - self.cx) * z_opt / self.fx
        y_opt = (float(cv) - self.cy) * z_opt / self.fy

        # Chuyển từ hệ Optical Camera (+X Phải, +Y Xuống, +Z Trước) sang hệ Đế Tay Máy O_0
        eff_pitch = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
        pitch_rad = math.radians(eff_pitch)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        x_cam_fwd = z_opt * cp - y_opt * sp
        y_cam_left = -x_opt
        z_cam_up = -z_opt * sp - y_opt * cp

        x_arm = x_cam_fwd + float(self.get_parameter('cam_dx_m').value)
        y_arm = y_cam_left + float(self.get_parameter('cam_dy_m').value)
        z_arm = (
            z_cam_up
            + float(self.get_parameter('cam_dz_m').value)
            + float(self.get_parameter('grasp_z_offset_m').value)
            + self.z_nudge_m
        )
        return np.array([x_arm, y_arm, z_arm], dtype=np.float64), (cu, cv)

    def _solve_ik_z_fallback(
        self, x_m: float, y_m: float, z_m: float, dz_list: tuple[float, ...], gripper_deg: float
    ) -> tuple[bool, list[float], float]:
        """Try preferred Z offsets above box first, falling back smoothly if near max reach."""
        for dz in dz_list:
            ok, sol, pitch = self.solve_arm_ik(x_m, y_m, z_m + dz, gripper_deg)
            if ok:
                return True, sol, pitch
        return False, self.last_cmd_angles, 0.0

    def _estimate_move_sec(
        self, start_5: list[float], end_5: list[float], min_s: float = 2.0
    ) -> float:
        """Estimate true arrival duration on ESP32 (16 deg/s + accel/decel + gateway overhead)."""
        max_d = max(abs(float(end_5[i]) - float(start_5[i])) for i in range(5))
        cross = (start_5[0] >= 160.0 and end_5[0] < 160.0) or (
            start_5[0] < 160.0 and end_5[0] >= 160.0
        )
        extra = 2.4 if cross else 1.4
        return max(min_s, (max_d / 15.0) + extra)

    def _enter_pick_phase(self, next_state: str, now: float, dur: float = 2.5) -> None:
        """Transition cleanly to the next grasp state and reset one-shot command flag."""
        self.pick_state = next_state
        self.pick_phase_t0 = now
        self.pick_phase_dur = dur
        self.pick_phase_sent = False

    def _trigger_grasp(self) -> None:
        """Start the smooth 5-stage grasp sequence on the currently locked box."""
        if self.pick_state != 'IDLE':
            return
        if self.locked_pos_arm is None:
            self.get_logger().warn('Chua co hop nao duoc chon/thay de gap!')
            return
        ok, _, _ = self.solve_arm_ik(
            float(self.locked_pos_arm[0]),
            float(self.locked_pos_arm[1]),
            float(self.locked_pos_arm[2]),
            float(self.get_parameter('grip_open_deg').value),
        )
        if not ok:
            self.get_logger().warn(
                f'Hop tai ({self.locked_pos_arm[0]*100:.1f}, {self.locked_pos_arm[1]*100:.1f}, '
                f'{self.locked_pos_arm[2]*100:.1f} cm) nam ngoai tam vuon IK cua tay may!'
            )
            return
        self.live_track_hover = False
        self.pick_target_xyz = self.locked_pos_arm.copy()
        now = time.monotonic()
        if not (22.0 < self.last_cmd_angles[0] < 158.0):
            self._enter_pick_phase('UNFOLD_SIDE', now, 7.2)
        else:
            self._enter_pick_phase('PREGRASP', now, 4.5)
        self.get_logger().info(
            f'>>> BAT DAU CHU TRINH GAP HOP [{self.locked_color}] tai '
            f'X={self.pick_target_xyz[0]*100:.1f}cm, Y={self.pick_target_xyz[1]*100:.1f}cm, '
            f'Z={self.pick_target_xyz[2]*100:.1f}cm'
        )

    def _state_machine_tick(self) -> None:
        """Execute smooth 20Hz visual-servoing hover or 5-stage autonomous box grasp."""
        now = time.monotonic()
        grip_open = float(self.get_parameter('grip_open_deg').value)
        grip_box = float(self.get_parameter('grip_box_deg').value)

        if self._want_direct_serial() and not self.esp32_live:
            return
        if not self._want_direct_serial() and (now - self.node_t0) < 6.5:
            return

        # 1. Đang chạy chu trình gắp 5 bước mượt mà (chờ đủ thời gian thực tế 16°/s từng pha)
        if self.pick_state != 'IDLE':
            dt = now - self.pick_phase_t0
            tx, ty, tz = (
                float(self.pick_target_xyz[0]),
                float(self.pick_target_xyz[1]),
                float(self.pick_target_xyz[2]),
            )

            if self.pick_state == 'UNFOLD_SIDE':
                if not self.pick_phase_sent:
                    prev = list(self.last_cmd_angles)
                    home_ch0 = float(self.get_parameter('home_ch0_deg').value)
                    side_ch0 = home_ch0 if prev[0] >= 90.0 else 0.0
                    tgt_unfold = [side_ch0, 42.0, 120.0, 90.0, grip_open]
                    self.pick_phase_dur = self._estimate_move_sec(prev, tgt_unfold, 5.5)
                    self._send_arm_angles(tgt_unfold)
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('PREGRASP', now)

            elif self.pick_state == 'PREGRASP':
                if not self.pick_phase_sent:
                    prev = list(self.last_cmd_angles)
                    ok, sol, _ = self._solve_ik_z_fallback(
                        tx, ty, tz, (0.055, 0.035, 0.020, 0.010, 0.0), grip_open
                    )
                    if ok:
                        self.pick_phase_dur = self._estimate_move_sec(prev, sol, 3.0)
                        self._send_arm_angles(sol)
                    else:
                        self.pick_phase_dur = 1.0
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('DESCEND', now)

            elif self.pick_state == 'DESCEND':
                if not self.pick_phase_sent:
                    prev = list(self.last_cmd_angles)
                    ok, sol, _ = self.solve_arm_ik(tx, ty, tz, grip_open)
                    if ok:
                        self.pick_phase_dur = self._estimate_move_sec(prev, sol, 2.8)
                        self._send_arm_angles(sol)
                    else:
                        self.pick_phase_dur = 1.5
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('GRASP', now)

            elif self.pick_state == 'GRASP':
                if not self.pick_phase_sent:
                    prev = list(self.last_cmd_angles)
                    grasp_sol = list(prev)
                    grasp_sol[4] = grip_box
                    self.pick_phase_dur = self._estimate_move_sec(prev, grasp_sol, 4.2)
                    self._send_arm_angles(grasp_sol)
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('HOLD_HOME', now)

            elif self.pick_state == 'HOLD_HOME':
                if not self.pick_phase_sent:
                    hold_home = self._home_angles(keep_ch15=grip_box)
                    self.pick_phase_dur = 26.0
                    self.last_cmd_angles = hold_home
                    self._send_special_arm_cmd('home2')
                    self.get_logger().info(
                        '>>> DA KEP CHAT HOP (CH15 giu 35d) -> DANG THU TAY VE HOME 2 '
                        '(CH0->170, CH11->0, CH7->180, CH3->0)! Bam [O] khi muon nha hop.'
                    )
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self.pick_state = 'IDLE'
            return

        # 2. Chế độ Nhận diện & Tự động Vươn tay tới trên hộp
        if (
            self.live_track_hover
            and self.locked_pos_arm is not None
            and self.stable_lock_frames >= 2
        ):
            if (now - self.locked_last_seen) < 0.9 and (now - self.last_hover_send) >= 0.08:
                tx, ty, tz = (
                    float(self.locked_pos_arm[0]),
                    float(self.locked_pos_arm[1]),
                    float(self.locked_pos_arm[2]),
                )
                hover_dz = float(self.get_parameter('hover_z_offset_m').value)
                ok, sol, _ = self._solve_ik_z_fallback(
                    tx, ty, tz, (hover_dz, 0.5 * hover_dz, 0.015, 0.0), grip_open
                )
                if ok:
                    diff = max(abs(sol[i] - self.last_cmd_angles[i]) for i in range(5))
                    if diff >= 0.35:
                        self.last_hover_send = now
                        self._send_arm_angles(sol)

                # Nếu bật tự động nhích xe Mecanum khi hộp ở xa ngoài tầm vươn
                if bool(self.get_parameter('enable_base_approach').value):
                    standoff = float(self.get_parameter('pick_standoff_x_m').value)
                    tw = Twist()
                    if abs(tx - standoff) > 0.025:
                        tw.linear.x = clamp(0.65 * (tx - standoff), -0.14, 0.14)
                    if abs(ty) > 0.020:
                        tw.linear.y = clamp(0.65 * ty, -0.12, 0.12)
                    self.cmd_vel_pub.publish(tw)

    def _process_frame(self, raw_bgr: np.ndarray, header) -> None:
        """Detect boxes, update 3D arm-frame coordinates, solve preview IK, and render HUD."""
        now = time.monotonic()
        dt = max(1e-3, now - self.last_frame_ts)
        self.last_frame_ts = now
        fps = 1.0 / dt
        self.fps_ema = fps if self.fps_ema <= 0.0 else (0.85 * self.fps_ema + 0.15 * fps)

        bgr = cv2.resize(raw_bgr, (640, 480)) if (
            raw_bgr.shape[1] != 640 or raw_bgr.shape[0] != 480
        ) else raw_bgr

        raw_dets = self._detect_boxes(bgr)
        dets = []
        for box, cls_id, conf in raw_dets:
            cls_name = (
                self.class_names[cls_id]
                if 0 <= cls_id < len(self.class_names)
                else f'cls_{cls_id}'
            )
            col_name = classify_box_hsv(bgr, box)
            low_c = cls_name.lower()
            if 'do' in low_c:
                col_name = 'DO'
            elif 'vang' in low_c:
                col_name = 'VANG'
            elif 'xanh_la' in low_c:
                col_name = 'XANH_LA'
            elif 'bien' in low_c or 'duong' in low_c:
                col_name = 'XANH_DUONG'

            if self.target_color != 'ANY' and col_name != self.target_color:
                continue

            xyz_arm, c_px = self._box_to_arm_xyz(box)
            dist_arm = float(np.linalg.norm(xyz_arm[:2]))
            dets.append({
                'box': box,
                'cls_name': cls_name,
                'color_name': col_name,
                'conf': conf,
                'xyz_arm': xyz_arm,
                'dist_arm': dist_arm,
                'center_px': c_px,
            })

        # Sắp xếp ưu tiên hộp gần gốc tay máy nhất (Nearest-Outer Box First)
        dets.sort(key=lambda d: d['dist_arm'])
        self.detections = dets

        if self.pending_click is not None:
            px, py = self.pending_click
            self.pending_click = None
            for d in dets:
                x1, y1, x2, y2 = d['box']
                if x1 <= px <= x2 and y1 <= py <= y2:
                    self.locked_pos_arm = d['xyz_arm'].copy()
                    self.locked_color = d['color_name']
                    self.locked_cls_name = d['cls_name']
                    self.locked_box_2d = d['box'].copy()
                    self.locked_last_seen = now
                    self.stable_lock_frames = 4
                    break

        elif self.locked_pos_arm is not None and dets:
            best_d = None
            best_err = 0.12
            for d in dets:
                err = float(np.linalg.norm(d['xyz_arm'] - self.locked_pos_arm))
                if err < best_err:
                    best_err = err
                    best_d = d
            if best_d is not None:
                self.locked_pos_arm = 0.55 * self.locked_pos_arm + 0.45 * best_d['xyz_arm']
                self.locked_color = best_d['color_name']
                self.locked_cls_name = best_d['cls_name']
                self.locked_box_2d = best_d['box'].copy()
                self.locked_last_seen = now
                self.stable_lock_frames = min(50, self.stable_lock_frames + 1)
            elif (now - self.locked_last_seen) > 1.5:
                self.locked_pos_arm = None
                self.stable_lock_frames = 0

        if self.locked_pos_arm is None and self.auto_lock_nearest and dets:
            first = dets[0]
            self.locked_pos_arm = first['xyz_arm'].copy()
            self.locked_color = first['color_name']
            self.locked_cls_name = first['cls_name']
            self.locked_box_2d = first['box'].copy()
            self.locked_last_seen = now
            self.stable_lock_frames = 1

        self._render_hud(bgr, header)

    def _render_hud(self, bgr: np.ndarray, header) -> None:
        """Render interactive Option 3 HUD with 3D arm coordinates and IK joint preview."""
        vis = bgr.copy()
        grip_open = float(self.get_parameter('grip_open_deg').value)

        for idx, d in enumerate(self.detections):
            x1, y1, x2, y2 = [int(round(v)) for v in d['box']]
            col, txt_col = BOX_COLOR_THEME.get(d['color_name'], BOX_COLOR_THEME['KHAC'])
            xyz = d['xyz_arm']
            ik_ok, _, _ = self.solve_arm_ik(float(xyz[0]), float(xyz[1]), float(xyz[2]), grip_open)
            is_sel = (
                self.locked_pos_arm is not None
                and float(np.linalg.norm(xyz - self.locked_pos_arm)) < 0.04
            )
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 4 if is_sel else 2)
            reach_tag = 'TRONG TAM' if ik_ok else 'NGOAI TAM'
            lbl = (
                f'{"[ MUC TIEU ] " if is_sel else f"#{idx+1} "}{d["cls_name"]} '
                f'({xyz[0]*100:.0f},{xyz[1]*100:.0f},{xyz[2]*100:.0f}cm) [{reach_tag}]'
            )
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(vis, (x1, ly - th - 6), (x1 + tw + 6, ly), col, -1)
            cv2.putText(vis, lbl, (x1 + 3, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, txt_col, 2)

        # Thanh trạng thái trên cùng & dòng xem trước góc IK
        cv2.rectangle(vis, (0, 0), (640, 62), (20, 20, 20), -1)
        trk_str = 'ON' if self.live_track_hover else 'OFF'
        top_line = (
            f'[OPTION 3: ARM PICKER] State:{self.pick_state} | Track[T]:{trk_str} | '
            f'Mau[F]:{self.target_color} | {self.fps_ema:.1f}FPS'
        )
        cv2.putText(vis, top_line, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 235, 120), 2)

        if self.locked_pos_arm is not None:
            lx, ly_m, lz = self.locked_pos_arm
            ok, sol, p_deg = self.solve_arm_ik(float(lx), float(ly_m), float(lz), grip_open)
            if ok:
                sub_line = (
                    f'IK OK (pitch {p_deg:.0f}d) -> CH0:{sol[0]:.0f} CH3:{sol[1]:.0f} '
                    f'CH7:{sol[2]:.0f} CH11:{sol[3]:.0f} | Bam [G] Gap, [T] Vuon theo'
                )
                sub_col = (100, 220, 255)
            else:
                sub_line = (
                    f'Hop ({lx*100:.1f}, {ly_m*100:.1f}, {lz*100:.1f}cm) NGOAI TAM VUON '
                    f'(can dat cach de tay may ~14..30cm)'
                )
                sub_col = (80, 110, 255)
        else:
            sub_line = 'Dat hop mau truoc camera (Click chon | G:Gap | O:Mo | H:Home | S:Tha long)'
            sub_col = (200, 200, 200)

        cv2.putText(vis, sub_line, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, sub_col, 1)

        st_msg = String()
        st_msg.data = f'{top_line} || {sub_line}'
        self.status_pub.publish(st_msg)

        img_msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        img_msg.header = header
        self.debug_pub.publish(img_msg)

        ok_jpg, buf_jpg = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if ok_jpg:
            comp_msg = CompressedImage()
            comp_msg.header = header
            comp_msg.format = 'jpeg'
            comp_msg.data = buf_jpg.tobytes()
            self.debug_comp_pub.publish(comp_msg)

        if self.show_gui:
            if not self.gui_ready:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, 860, 640)
                cv2.setMouseCallback(self.window_name, self._on_mouse)
                self.gui_ready = True
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('g'), ord('G'), ord(' ')):
                self._trigger_grasp()
            elif key in (ord('t'), ord('T')):
                self.live_track_hover = not self.live_track_hover
                self.get_logger().info(f'Live Hover Tracking -> {self.live_track_hover}')
            elif key in (ord('o'), ord('O')):
                self.pick_state = 'IDLE'
                self.last_cmd_angles[4] = float(self.get_parameter('grip_open_deg').value)
                self._send_special_arm_cmd('open')
            elif key == ord('1'):
                self.pick_state = 'IDLE'
                self.live_track_hover = False
                self.last_cmd_angles = [90.0, 90.0, 90.0, 90.0, 90.0]
                self._send_special_arm_cmd('home1')
            elif key in (ord('h'), ord('H'), ord('2')):
                self.pick_state = 'IDLE'
                self.live_track_hover = False
                self.last_cmd_angles = self._home_angles(keep_ch15=self.last_cmd_angles[4])
                self._send_special_arm_cmd('home2')
            elif key in (ord('s'), ord('S')):
                self.pick_state = 'IDLE'
                self.live_track_hover = False
                self._send_special_arm_cmd('relax')
            elif key in (ord('a'), ord('A')):
                self.auto_lock_nearest = not self.auto_lock_nearest
            elif key in (ord('f'), ord('F')):
                idx = (
                    (COLOR_FILTERS.index(self.target_color) + 1) % len(COLOR_FILTERS)
                    if self.target_color in COLOR_FILTERS else 0
                )
                self.target_color = COLOR_FILTERS[idx]


def main(args=None) -> None:
    """Entry point for Option 3 AstraBoxArmPicker node."""
    rclpy.init(args=args)
    node = AstraBoxArmPicker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cap is not None:
            node.cap.release()
        node._close_direct_serial()
        if node.gui_ready:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
