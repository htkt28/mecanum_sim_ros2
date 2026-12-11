#!/usr/bin/env python3
"""4-Color Dataset Collector + Auto-Prelabeler (180-Flip, UVC Gamma=155, & Pi 5 Wi-Fi Stream)."""

import fcntl
import glob
import os
import struct
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


CLASSES = ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']

CLASS_COLORS = [
    (40, 40, 245),    # 0: hop_do
    (0, 215, 255),    # 1: hop_vang
    (40, 215, 40),    # 2: hop_xanh_la
    (255, 135, 25),   # 3: hop_xanh_bien
]


def _find_uvc_video_index(preferred: int = 0) -> int | None:
    """Locate real USB UVC /dev/videoN index, skipping Pi 5 ISP/codec video19..37 nodes."""
    ignore_prefixes = ('rpivid', 'pispbe', 'bcm2835', 'rpi-hevc')
    found: list[int] = []
    for sys_dev in sorted(glob.glob('/sys/class/video4linux/video*')):
        base = os.path.basename(sys_dev)
        if not base.startswith('video') or not base[5:].isdigit():
            continue
        idx = int(base[5:])
        if not os.path.exists(f'/dev/video{idx}'):
            continue
        try:
            with open(os.path.join(sys_dev, 'name'), encoding='utf-8') as f:
                vname = f.read().strip().lower()
            if vname and not vname.startswith(ignore_prefixes):
                found.append(idx)
        except OSError:
            continue
    if preferred in found:
        return preferred
    return found[0] if found else None


def apply_v4l2_shadow_lift(dev_idx: int = 0) -> None:
    """Boost Orbbec Astra Pro UVC Gamma/Backlight/Brightness to match live robot inference."""
    vid_s_ctrl = 0xc008561c
    ctrls = (
        (0x00980910, 155),  # Gamma: 155
        (0x0098091c, 2),    # Backlight Compensation: 2
        (0x00980900, 10),   # Brightness: +10
        (0x00980902, 118),  # Saturation: 118
    )
    fd = None
    try:
        fd = os.open(f'/dev/video{int(dev_idx)}', os.O_RDWR | os.O_NONBLOCK)
        for cid, val in ctrls:
            try:
                buf = bytearray(struct.pack('Ii', cid, int(val)))
                fcntl.ioctl(fd, vid_s_ctrl, buf)
            except OSError:
                pass
    except OSError:
        pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def detect_workspace_root(script_path: str = __file__) -> str:
    """Resolve enclosing ROS 2 workspace root from either src/ or install/ layout."""
    cur = os.path.dirname(os.path.abspath(script_path))
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, 'src', 'mecanum_description')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.expanduser('~/mecanum_sim_ws')


class AstraDatasetCollector(Node):
    """Collect 640x480 images per color (or stream from headless Pi 5) with top-down AutoBox."""

    def __init__(self) -> None:
        """Initialize camera streams, UVC registers, 180-flip, and dataset folders."""
        super().__init__('astra_dataset_collector')

        ws_root = detect_workspace_root(__file__)
        default_root = os.path.join(ws_root, 'custom_yolo_dataset', 'raw')
        self.declare_parameter('camera_mode', 'astra')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('webcam_index', 0)
        self.declare_parameter('flip_camera_180', True)
        self.declare_parameter('mask_robot_arm', True)
        self.declare_parameter('dataset_dir', default_root)
        self.declare_parameter('target_per_class', 460)
        self.declare_parameter('auto_interval_sec', 0.45)
        self.declare_parameter('auto_prelabel', True)

        self.camera_mode = str(self.get_parameter('camera_mode').value).strip().lower()
        self.use_compressed = bool(self.get_parameter('use_compressed').value)
        self.flip_camera_180 = bool(self.get_parameter('flip_camera_180').value)
        self.mask_robot_arm = bool(self.get_parameter('mask_robot_arm').value)
        self.dataset_dir = os.path.expanduser(str(self.get_parameter('dataset_dir').value))
        self.target_per_class = int(self.get_parameter('target_per_class').value)
        self.auto_interval = float(self.get_parameter('auto_interval_sec').value)
        self.auto_prelabel = bool(self.get_parameter('auto_prelabel').value)

        self.bridge = CvBridge()
        self.cap = None
        self.gui_ready = False

        # Chế độ 1: Chạy không màn hình trên Raspberry Pi 5 -> Phát JPEG Q=92 từ V4L2 hoặc libuvc
        if self.camera_mode == 'pi_stream':
            req_idx = int(self.get_parameter('webcam_index').value)
            uvc_idx = _find_uvc_video_index(req_idx)
            self.last_pi_pub_t = 0.0
            self.v4l2_streaming = False
            self.stream_pub = self.create_publisher(
                CompressedImage, '/camera/color/image_raw/compressed', 5
            )
            if uvc_idx is not None:
                self.cap = cv2.VideoCapture(uvc_idx, cv2.CAP_V4L2)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(uvc_idx)
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    apply_v4l2_shadow_lift(uvc_idx)
                    self.v4l2_streaming = True
                    self.timer = self.create_timer(1.0 / 15.0, self._pi_stream_loop)
            # Dự phòng song song: nếu libuvc (astra_camera_node) đang giữ 2bc5:0501 thì nén
            # trực tiếp /camera/color/image_raw sang JPEG Q=92 truyền về Laptop qua Wi-Fi!
            self.raw_relay_sub = self.create_subscription(
                Image, '/camera/color/image_raw', self._pi_raw_color_cb, qos_profile_sensor_data
            )
            src_desc = (
                f'V4L2 /dev/video{uvc_idx} (Gamma=155)'
                if self.v4l2_streaming
                else 'astra_camera libuvc (/camera/color/image_raw)'
            )
            self.get_logger().info(
                f'[Pi5-Dataset-Stream] Streaming {src_desc} (Q=92, 15 FPS) '
                '-> /camera/color/image_raw/compressed for Laptop Dataset Collector!'
            )
            return

        self.img_dir = os.path.join(self.dataset_dir, 'images')
        self.lbl_dir = os.path.join(self.dataset_dir, 'labels')
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.lbl_dir, exist_ok=True)

        cls_file = os.path.join(self.dataset_dir, 'classes.txt')
        with open(cls_file, 'w', encoding='utf-8') as f:
            for cname in CLASSES:
                f.write(f'{cname}\n')

        self.active_mode = 0
        self.counts = self._scan_existing_counts()
        self.auto_capture = False
        self.pending_manual_save = False
        self.last_save_time = 0.0
        self.last_saved_gray: np.ndarray | None = None
        self.flash_until = 0.0
        self.depth_img: np.ndarray | None = None
        self.window_name = (
            'Dataset Collector [1:Do 2:Vang 3:XLa 4:XBien 5:HonHop | '
            'Space:Snap A:Auto P:Box V:Flip180]'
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
            apply_v4l2_shadow_lift(cam_idx)
            self.timer = self.create_timer(1.0 / 20.0, self.webcam_loop)
        else:
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self.depth_cb, qos_profile_sensor_data
            )
            if self.use_compressed or self.camera_mode == 'remote':
                self.sub = self.create_subscription(
                    CompressedImage,
                    '/camera/color/image_raw/compressed',
                    self.compressed_cb,
                    qos_profile_sensor_data,
                )
            else:
                self.sub = self.create_subscription(
                    Image, '/camera/color/image_raw', self.color_cb, qos_profile_sensor_data
                )

        self.last_frame_rx_t = 0.0
        self.gui_pump_timer = self.create_timer(1.0 / 15.0, self._gui_waiting_pump)

        self.get_logger().info(
            f'Dataset Collector ready -> {self.dataset_dir} '
            f'(mode={self.camera_mode}, flip180={self.flip_camera_180}, '
            f'Target={self.target_per_class}/color)'
        )

    def _publish_pi_jpeg(self, bgr: np.ndarray, stamp=None) -> None:
        """Resize to 640x480, encode Q=92 JPEG, and publish compressed color frame."""
        if bgr.shape[1] != 640 or bgr.shape[0] != 480:
            bgr = cv2.resize(bgr, (640, 480))
        ok_j, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok_j:
            msg = CompressedImage()
            msg.header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
            msg.header.frame_id = 'camera_color_optical_frame'
            msg.format = 'jpeg'
            msg.data = enc.tobytes()
            self.stream_pub.publish(msg)
            self.last_pi_pub_t = time.monotonic()

    def _pi_stream_loop(self) -> None:
        """Capture V4L2 frame on headless Pi 5 and publish high-quality JPEG over Wi-Fi."""
        if self.cap is None or not self.cap.isOpened():
            return
        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            return
        self._publish_pi_jpeg(bgr)

    def _pi_raw_color_cb(self, msg: Image) -> None:
        """Relay libuvc /camera/color/image_raw as 15 FPS JPEG Q=92 when V4L2 is unbound."""
        if self.v4l2_streaming and (time.monotonic() - self.last_pi_pub_t) < 0.5:
            return
        now = time.monotonic()
        if (now - self.last_pi_pub_t) < (1.0 / 16.0):
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return
        self._publish_pi_jpeg(bgr, stamp=msg.header.stamp)

    def _gui_waiting_pump(self) -> None:
        """Show immediate OpenCV status window while waiting for remote Wi-Fi camera frames."""
        now = time.monotonic()
        if self.last_frame_rx_t > 0.0 and (now - self.last_frame_rx_t) < 1.5:
            return
        if not self.gui_ready:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 860, 645)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.gui_ready = True
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:] = (28, 28, 32)
        msg1 = 'Dang ket noi luong Camera tu Raspberry Pi 5...'
        msg2 = 'Topic: /camera/color/image_raw/compressed (ROS_DOMAIN_ID=10)'
        msg3 = (
            'Hay dam bao tren Pi 5 dang chay: '
            'ros2 launch mecanum_description collect_dataset.launch.py'
        )
        cv2.putText(canvas, msg1, (48, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (50, 215, 255), 2)
        cv2.putText(canvas, msg2, (48, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1)
        cv2.putText(canvas, msg3, (22, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (150, 230, 150), 1)
        cv2.imshow(self.window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            raise SystemExit(0)

    def _scan_existing_counts(self) -> dict[str, int]:
        """Count already collected images per prefix."""
        prefixes = CLASSES + ['hon_hop']
        res = {p: 0 for p in prefixes}
        for fn in os.listdir(self.img_dir):
            if not fn.lower().endswith(('.jpg', '.png')):
                continue
            for p in prefixes:
                if fn.startswith(f'{p}_'):
                    res[p] += 1
                    break
        return res

    def _mode_prefix(self) -> str:
        """Return filename prefix for active capture mode."""
        return CLASSES[self.active_mode] if self.active_mode < 4 else 'hon_hop'

    def _on_mouse(self, event: int, _x: int, _y: int, _flags: int, _param) -> None:
        """Left-click saves 1 frame; Right-click toggles auto-capture."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_manual_save = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.auto_capture = not self.auto_capture

    def depth_cb(self, msg: Image) -> None:
        """Cache latest Astra depth frame (rotating 180 deg if inverted)."""
        try:
            d_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if self.flip_camera_180:
                d_img = cv2.rotate(d_img, cv2.ROTATE_180)
            self.depth_img = d_img
        except Exception:
            pass

    def compressed_cb(self, msg: CompressedImage) -> None:
        """Decode compressed RGB stream."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            self.handle_frame(bgr)

    def color_cb(self, msg: Image) -> None:
        """Decode raw RGB stream."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.handle_frame(bgr)
        except Exception as exc:
            self.get_logger().warn(f'Decode error: {exc}', throttle_duration_sec=5.0)

    def webcam_loop(self) -> None:
        """Read local V4L2 webcam frame."""
        if self.cap is not None and self.cap.isOpened():
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                self.handle_frame(bgr)

    def _detect_draft_box(self, bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        """Auto-detect dominant 3D cube (uniting top glare + dark sides, masking HOME 2 arm)."""
        if not self.auto_prelabel or self.active_mode >= 4:
            return None

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b_c = bgr[:, :, 0].astype(np.int16)
        g_c = bgr[:, :, 1].astype(np.int16)
        r_c = bgr[:, :, 2].astype(np.int16)

        if self.active_mode == 0:  # hop_do
            mask_b = (
                (((hc <= 13) | (hc >= 165)) & (sc >= 95) & (vc >= 26)
                 & ((r_c - np.maximum(g_c, b_c)) >= 20))
                | (((hc <= 15) | (hc >= 164)) & (sc >= 42) & (vc >= 120)
                   & ((r_c - np.maximum(g_c, b_c)) >= 26))
            )
        elif self.active_mode == 1:  # hop_vang
            mask_b = (
                (hc >= 17) & (hc <= 35) & (sc >= 90) & (vc >= 48)
                & ((np.minimum(r_c, g_c) - b_c) >= 26)
            )
        elif self.active_mode == 2:  # hop_xanh_la
            mask_b = (
                (sc >= 80) & (vc >= 20) & (hc >= 38) & (hc <= 86)
                & ((g_c - np.maximum(r_c, b_c)) >= 10)
            )
        else:  # hop_xanh_bien
            mask_b = (
                (sc >= 78) & (vc >= 15) & (hc >= 88) & (hc <= 136)
                & ((b_c - r_c) >= 8)
            )

        mask = (mask_b.astype(np.uint8)) * 255
        mask[:60, :] = 0

        # Loại trừ vùng bệ vai tay máy phía dưới & cánh tay gập HOME 2 + bó dây servo cam bên phải
        if self.mask_robot_arm:
            mask[348:480, 130:640] = 0
            mask[225:480, 415:640] = 0

        if self.depth_img is not None:
            dh, dw = self.depth_img.shape[:2]
            d_640 = (
                self.depth_img
                if (dw == 640 and dh == 480)
                else cv2.resize(self.depth_img, (640, 480), interpolation=cv2.INTER_NEAREST)
            )
            if d_640.dtype == np.uint16:
                fg = (d_640 == 0) | ((d_640 >= 380) & (d_640 <= 2800))
            else:
                fg = (~np.isfinite(d_640)) | ((d_640 >= 0.38) & (d_640 <= 2.80))
            mask &= (fg.astype(np.uint8) * 255)

        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_area = 160.0
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area > best_area:
                x, y, w, h = cv2.boundingRect(c)
                asp = float(w) / max(1.0, float(h))
                if 14 <= w <= 220 and 14 <= h <= 220 and 0.40 <= asp <= 2.40:
                    best_area = area
                    best_box = (x, y, x + w, y + h)
        return best_box

    def _save_sample(
        self,
        clean_bgr: np.ndarray,
        gray_small: np.ndarray,
        draft_box: tuple[int, int, int, int] | None,
        now: float,
    ) -> None:
        """Write clean 180-corrected JPEG + optional draft YOLO .txt label file."""
        prefix = self._mode_prefix()
        self.counts[prefix] += 1
        idx = self.counts[prefix]
        ts = int(time.time() * 1000) % 1_000_000
        stem = f'{prefix}_{idx:04d}_{ts}'

        img_path = os.path.join(self.img_dir, f'{stem}.jpg')
        lbl_path = os.path.join(self.lbl_dir, f'{stem}.txt')
        cv2.imwrite(img_path, clean_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if draft_box is not None and self.active_mode < 4:
            x1, y1, x2, y2 = draft_box
            cx = 0.5 * (x1 + x2) / 640.0
            cy = 0.5 * (y1 + y2) / 480.0
            bw = (x2 - x1) / 640.0
            bh = (y2 - y1) / 480.0
            with open(lbl_path, 'w', encoding='utf-8') as f:
                f.write(f'{self.active_mode} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')

        self.last_saved_gray = gray_small
        self.last_save_time = now
        self.flash_until = now + 0.10

        if self.active_mode < 4 and idx >= self.target_per_class and self.auto_capture:
            self.auto_capture = False
            self.get_logger().info(
                f'DA DU {self.target_per_class} ANH CHO [{prefix}]! Tu dong tam dung.'
            )

    def handle_frame(self, raw_bgr: np.ndarray) -> None:
        """Rotate 180 if configured, auto-prelabel, save snapshots, and render HUD."""
        now = time.monotonic()
        self.last_frame_rx_t = now
        clean = (
            cv2.resize(raw_bgr, (640, 480))
            if (raw_bgr.shape[1] != 640 or raw_bgr.shape[0] != 480)
            else raw_bgr.copy()
        )
        if self.flip_camera_180:
            clean = cv2.rotate(clean, cv2.ROTATE_180)

        gray_small = cv2.resize(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (80, 60))
        draft_box = self._detect_draft_box(clean)

        prefix = self._mode_prefix()
        cur_cnt = self.counts[prefix]

        if self.pending_manual_save:
            self.pending_manual_save = False
            self._save_sample(clean, gray_small, draft_box, now)
        elif self.auto_capture and (now - self.last_save_time) >= self.auto_interval:
            if self.active_mode < 4 and cur_cnt >= self.target_per_class:
                self.auto_capture = False
            else:
                diff = (
                    99.0
                    if self.last_saved_gray is None
                    else float(np.mean(cv2.absdiff(gray_small, self.last_saved_gray)))
                )
                if diff >= 3.8:
                    self._save_sample(clean, gray_small, draft_box, now)

        vis = clean.copy()
        if draft_box is not None:
            x1, y1, x2, y2 = draft_box
            b_col = CLASS_COLORS[self.active_mode]
            cv2.rectangle(vis, (x1, y1), (x2, y2), b_col, 2)
            cv2.putText(
                vis, f'AutoBox: {prefix}', (x1, max(58, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, b_col, 2,
            )

        if now < self.flash_until:
            cv2.rectangle(vis, (0, 0), (639, 479), (255, 255, 255), 8)

        cv2.rectangle(vis, (0, 0), (640, 54), (20, 20, 20), -1)
        cap_str = 'AUTO ON' if self.auto_capture else 'PAUSED'
        pre_str = 'ON' if self.auto_prelabel else 'OFF'
        flp_str = '180' if self.flip_camera_180 else '0'
        goal_str = f'/{self.target_per_class}' if self.active_mode < 4 else ''
        line1 = (
            f'Mode[{self.active_mode + 1}]:{prefix} ({self.counts[prefix]}{goal_str}) | '
            f'{cap_str}[A] | Box[P]:{pre_str} | Flip[V]:{flp_str}'
        )
        line2 = (
            f'1:Do({self.counts["hop_do"]})  2:Vang({self.counts["hop_vang"]})  '
            f'3:XLa({self.counts["hop_xanh_la"]})  4:XBien({self.counts["hop_xanh_bien"]})  '
            f'5:Mix/Bg({self.counts["hon_hop"]})'
        )
        top_col = (50, 210, 255) if self.auto_capture else (120, 245, 120)
        cv2.putText(vis, line1, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, top_col, 2)
        cv2.putText(vis, line2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 215, 215), 1)

        if not self.gui_ready:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 860, 645)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.gui_ready = True

        cv2.imshow(self.window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            self.pending_manual_save = True
        elif key in (ord('a'), ord('A')):
            self.auto_capture = not self.auto_capture
        elif key in (ord('p'), ord('P')):
            self.auto_prelabel = not self.auto_prelabel
        elif key in (ord('v'), ord('V')):
            self.flip_camera_180 = not self.flip_camera_180
            if self.depth_img is not None:
                self.depth_img = cv2.rotate(self.depth_img, cv2.ROTATE_180)
        elif key in (ord('m'), ord('M')):
            self.mask_robot_arm = not self.mask_robot_arm
        elif ord('1') <= key <= ord('5'):
            self.active_mode = key - ord('1')
            self.auto_capture = False
            self.get_logger().info(f'Switched capture class -> {self._mode_prefix()}')
        elif key in (ord('q'), ord('Q'), 27):
            raise SystemExit(0)


def main(args=None) -> None:
    """Run 4-color dataset collector node."""
    rclpy.init(args=args)
    node = AstraDatasetCollector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if node.cap is not None:
            node.cap.release()
        if node.gui_ready:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
