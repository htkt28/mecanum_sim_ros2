#!/usr/bin/env python3
"""CLI utility to turn the 4-DOF robot arm ON/OFF/KILL via ROS 2 (Wi-Fi/Local) or direct USB."""

import argparse
import glob
import importlib.util
import os
import sys
import termios
import time


def _configure_wifi_dds_if_needed() -> None:
    """Enable 26-port FastDDS Wi-Fi Unicast BEFORE importing rclpy / libfastrtps."""
    if os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE', '').strip().upper() == 'LOCALHOST':
        return
    os.environ.setdefault('ROS_DOMAIN_ID', '10')
    helper_paths = []
    try:
        from ament_index_python.packages import get_package_share_directory

        share_dir = get_package_share_directory('mecanum_description')
        helper_paths.append(os.path.join(share_dir, 'launch', '_fastdds_unicast.py'))
    except Exception:
        pass
    helper_paths.append(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            '..',
            'launch',
            '_fastdds_unicast.py',
        )
    )
    for path in helper_paths:
        if os.path.isfile(path):
            try:
                spec = importlib.util.spec_from_file_location('_fastdds_unicast', path)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    mod.setup_fastdds_wifi_unicast()
                return
            except Exception:
                return


def _configure_raw_fd(fd: int, baud: int = 115200) -> None:
    """Configure raw 8N1 serial fd without toggling DTR/RTS or resetting ESP32."""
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


def _find_esp32_serial_port(explicit_port: str = 'auto') -> str | None:
    """Locate local ESP32 USB serial port while skipping LD14 LiDAR (0x54 0x2c)."""
    if explicit_port and explicit_port.lower() != 'auto':
        return explicit_port if os.path.exists(explicit_port) else None
    if os.path.exists('/dev/esp32'):
        return '/dev/esp32'

    candidates = sorted(glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*'))
    for port in candidates:
        fd = None
        try:
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            _configure_raw_fd(fd, 115200)
            time.sleep(0.16)
            sample = b''
            try:
                sample = os.read(fd, 384)
            except BlockingIOError:
                pass
            os.close(fd)
            fd = None
            if b'\x54\x2c' in sample:
                continue
            return port
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return None


def _send_direct_serial(port: str, action_cmd: str, wait_reply_s: float = 0.65) -> int:
    """Send raw serial arm power command directly to ESP32 when no ROS 2 node owns USB."""
    raw_map = {
        'arm_on': b'W\n',
        'arm_off': b'D\n',
        'arm_kill': b'X\n',
        'arm_status': b'?\n',
    }
    fd = None
    try:
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        _configure_raw_fd(fd, 115200)
        try:
            while os.read(fd, 4096):
                pass
        except BlockingIOError:
            pass

        if action_cmd == 'toggle_arm':
            os.write(fd, b'?\n')
            t_q = time.monotonic()
            q_buf = b''
            while time.monotonic() - t_q < 0.35:
                try:
                    chunk = os.read(fd, 1024)
                    if chunk:
                        q_buf += chunk
                        if b'ARM_STATE,' in q_buf:
                            break
                except BlockingIOError:
                    time.sleep(0.02)
            action_cmd = 'arm_off' if b'ENABLED=1' in q_buf else 'arm_on'

        payload = raw_map.get(action_cmd, b'?\n')
        os.write(fd, payload)
        print(f'[Direct-USB] Da gui lenh [{action_cmd}] ({payload.decode().strip()}) -> {port}')

        t0 = time.monotonic()
        rx = b''
        while time.monotonic() - t0 < wait_reply_s:
            try:
                chunk = os.read(fd, 2048)
                if chunk:
                    rx += chunk
            except BlockingIOError:
                time.sleep(0.02)
            while b'\n' in rx:
                raw_ln, rx = rx.split(b'\n', 1)
                ln = raw_ln.decode('ascii', errors='ignore').strip()
                if '#' in ln:
                    ln = ln[ln.rfind('#'):]
                if ln.startswith('#'):
                    print(f'  <- ESP32: {ln}')
                    if any(
                        k in ln
                        for k in (
                            'ARM_POWER_ON',
                            'ARM_POWERING_OFF',
                            'ARM_POWER_OFF',
                            'ARM_STATE,',
                        )
                    ):
                        return 0
        return 0
    except OSError as exc:
        print(f'[Loi USB] Khong mo duoc cong {port}: {exc}', file=sys.stderr)
        return 1
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _strip_ros_cli_args(raw_args: list[str]) -> list[str]:
    """Strip `--ros-args ...` tokens without importing rclpy prematurely."""
    out: list[str] = []
    skip_ros = False
    for tok in raw_args:
        if tok == '--ros-args':
            skip_ros = True
            continue
        if skip_ros:
            if tok == '--':
                skip_ros = False
            continue
        out.append(tok)
    return out


def _normalize_action(action: str, instant_now: bool) -> str:
    """Map user CLI verb to canonical internal arm command token."""
    act = action.strip().lower()
    if act == 'off' and instant_now:
        return 'arm_kill'
    mapping = {
        'on': 'arm_on',
        'arm_on': 'arm_on',
        'off': 'arm_off',
        'arm_off': 'arm_off',
        'kill': 'arm_kill',
        'arm_kill': 'arm_kill',
        'toggle': 'toggle_arm',
        'toggle_arm': 'toggle_arm',
        'status': 'arm_status',
        'arm_status': 'arm_status',
    }
    return mapping[act]


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch arm power command over ROS 2 or USB serial."""
    parser = argparse.ArgumentParser(
        description='Bat / Tat / Ngat khan cap canh tay robot 4-DOF (ROS 2 Wi-Fi hoac USB ESP32).'
    )
    parser.add_argument(
        'action',
        choices=['on', 'off', 'kill', 'toggle', 'status'],
        help=(
            'on: mo khoa & dua muot HOME1->HOME2 | '
            'off: gap an toan ve HOME2 roi ngat PWM & khoa | '
            'kill: ngat PWM khan cap 0ms & khoa | '
            'toggle: dao trang thai Bat/Tat | '
            'status: xem trang thai'
        ),
    )
    parser.add_argument(
        '--now',
        '-n',
        action='store_true',
        help='Dung kem "off --now" de ngat PWM khan cap 0ms tai cho (tuong duong "kill").',
    )
    parser.add_argument(
        '--direct',
        action='store_true',
        help='Gui thang qua cong USB Serial ESP32 (bo qua ROS 2).',
    )
    parser.add_argument(
        '--serial-port',
        default='auto',
        help="Cong USB ESP32 khi dung --direct (mac dinh: 'auto', tu ne LiDAR LD14).",
    )
    parser.add_argument(
        '--wait-sec',
        type=float,
        default=0.80,
        help='Thoi gian cho phan hoi xac nhan tu ROS 2 / ESP32 (giay).',
    )

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parsed = parser.parse_args(_strip_ros_cli_args(raw_argv))
    cmd_token = _normalize_action(parsed.action, parsed.now)

    if parsed.direct:
        port = _find_esp32_serial_port(parsed.serial_port)
        if not port:
            print('[!] Khong tim thay cong USB ESP32 tren may nay!', file=sys.stderr)
            return 1
        return _send_direct_serial(port, cmd_token, max(0.25, parsed.wait_sec))

    # QUAN TRỌNG: Thiết lập ROS_DOMAIN_ID=10 & FastDDS Unicast TRƯỚC KHI import rclpy!
    _configure_wifi_dds_if_needed()

    import rclpy
    from std_msgs.msg import String

    rclpy.init(args=argv)
    node = rclpy.create_node('arm_control_cli')
    picker_cmd_pub = node.create_publisher(String, '/box_arm_picker/cmd', 10)
    arm_cmd_pub = node.create_publisher(String, '/arm/cmd', 10)
    latest_state = ['']
    latest_status = ['']
    esp32_replies: list[str] = []

    node.create_subscription(
        String, '/box_arm_picker/state', lambda m: latest_state.__setitem__(0, m.data.strip()), 10
    )
    node.create_subscription(
        String,
        '/box_arm_picker/status',
        lambda m: latest_status.__setitem__(0, m.data.strip()),
        10,
    )
    node.create_subscription(
        String,
        '/arm/status',
        lambda m: esp32_replies.append(m.data.strip()) if m.data.strip() else None,
        10,
    )

    try:
        t0 = time.monotonic()
        has_picker = False
        has_bridge = False
        while time.monotonic() - t0 < 2.80:
            rclpy.spin_once(node, timeout_sec=0.04)
            has_picker = picker_cmd_pub.get_subscription_count() > 0
            has_bridge = arm_cmd_pub.get_subscription_count() > 0
            if has_picker or has_bridge:
                break

        if has_picker or has_bridge:
            msg = String()
            msg.data = cmd_token
            target_pub = picker_cmd_pub if has_picker else arm_cmd_pub
            target_topic = '/box_arm_picker/cmd' if has_picker else '/arm/cmd'
            target_pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.05)

            print(f'[ROS 2] Da gui lenh [{cmd_token}] -> {target_topic}')
            t_wait = time.monotonic()
            printed_replies = 0
            while time.monotonic() - t_wait < max(0.20, parsed.wait_sec):
                rclpy.spin_once(node, timeout_sec=0.04)
                while printed_replies < len(esp32_replies):
                    print(f'  <- ESP32: {esp32_replies[printed_replies]}')
                    printed_replies += 1
                if cmd_token == 'arm_status' and (printed_replies > 0 or latest_status[0]):
                    break
                if cmd_token != 'arm_status' and printed_replies > 0:
                    break

            if latest_state[0]:
                print(f'  <- Picker State: {latest_state[0]}')
            if cmd_token == 'arm_status' and latest_status[0]:
                print(f'  <- HUD Status  : {latest_status[0]}')
            return 0

        port = _find_esp32_serial_port(parsed.serial_port)
        if port:
            return _send_direct_serial(port, cmd_token, max(0.25, parsed.wait_sec))

        print(
            '[!] Chua phat hien node ROS 2 tay may (astra_box_arm_picker / esp32_bridge) '
            'tren mang Wi-Fi (ROS_DOMAIN_ID='
            f'{os.environ.get("ROS_DOMAIN_ID", "10")}) va khong co USB ESP32 cam truc tiep!',
            file=sys.stderr,
        )
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
