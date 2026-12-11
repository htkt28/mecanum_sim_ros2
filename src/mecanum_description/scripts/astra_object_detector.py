#!/usr/bin/env python3
"""3D Multi-Object Tracker & Motion-Locked Square/Rectangle Detector for Orbbec Astra Pro."""

import math
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


COLOR_PROFILES = [
    {
        'name': 'DO',
        'ranges': [
            ((0, 105, 70), (10, 255, 255)),
            ((168, 105, 70), (179, 255, 255)),
        ],
        'bgr': (40, 40, 245),
        'rgba': (0.95, 0.15, 0.15, 0.85),
        'min_rect': 0.72,
    },
    {
        'name': 'VANG',
        'ranges': [((18, 95, 85), (36, 255, 255))],
        'bgr': (0, 220, 255),
        'rgba': (1.0, 0.85, 0.05, 0.85),
        'min_rect': 0.72,
    },
    {
        'name': 'XANH_LA',
        'ranges': [((38, 80, 22), (85, 255, 255))],
        'bgr': (40, 220, 40),
        'rgba': (0.15, 0.85, 0.20, 0.85),
        'min_rect': 0.72,
    },
    {
        'name': 'XANH_DUONG',
        'ranges': [((88, 90, 16), (135, 255, 255))],
        'bgr': (255, 140, 30),
        'rgba': (0.15, 0.45, 0.98, 0.85),
        'min_rect': 0.72,
    },
    {
        'name': 'TRANG',
        'ranges': [((0, 0, 200), (179, 42, 255))],
        'bgr': (245, 245, 245),
        'rgba': (0.95, 0.95, 0.95, 0.85),
        'min_rect': 0.78,
    },
]


class TrackedObject3D:
    """Maintain 3D position, smoothed velocity, size, and motion history of a tracked block."""

    def __init__(self, track_id: int, det: dict, now: float) -> None:
        """Create a new 3D object track."""
        self.id = track_id
        self.color = det['color']
        self.shape = det['shape']
        self.bgr = det['bgr']
        self.rgba = det['rgba']
        self.pos = np.array([det['x'], det['y'], det['z']], dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.w_m = det['w_m']
        self.h_m = det['h_m']
        self.rect = det['rect']
        self.u = det['u']
        self.v = det['v']
        self.last_seen = now
        self.hits = 1
        self.moving_hits = 0
        self.speed = 0.0

    def predict(self, now: float) -> np.ndarray:
        """Predict 3D position at timestamp now using constant-velocity model."""
        dt = max(0.0, min(0.5, now - self.last_seen))
        return self.pos + self.vel * dt

    def update(self, det: dict, now: float, motion_thresh: float) -> None:
        """Update filtered 3D position and velocity with a matched detection."""
        dt = now - self.last_seen
        new_pos = np.array([det['x'], det['y'], det['z']], dtype=np.float64)
        if 0.01 < dt < 0.6:
            inst_vel = (new_pos - self.pos) / dt
            self.vel = 0.60 * self.vel + 0.40 * inst_vel
            self.speed = float(np.linalg.norm(self.vel))
            if self.speed >= motion_thresh:
                self.moving_hits = min(15, self.moving_hits + 1)
            else:
                self.moving_hits = max(0, self.moving_hits - 1)

        self.pos = 0.30 * self.pos + 0.70 * new_pos
        self.w_m = 0.5 * self.w_m + 0.5 * det['w_m']
        self.h_m = 0.5 * self.h_m + 0.5 * det['h_m']
        self.shape = det['shape']
        self.rect = det['rect']
        self.u = det['u']
        self.v = det['v']
        self.last_seen = now
        self.hits += 1


class AstraObjectDetector(Node):
    """Detect & track moving colored/white squares & rectangles in 3D space."""

    def __init__(self) -> None:
        """Initialize subscribers, publishers, tracker state, and vision parameters."""
        super().__init__('astra_object_detector')

        self.declare_parameter('target_color', 'ANY')
        self.declare_parameter('enable_white', True)
        self.declare_parameter('require_motion_to_lock', True)
        self.declare_parameter('motion_trigger_speed_ms', 0.07)
        self.declare_parameter('gate_radius_m', 0.30)
        self.declare_parameter('max_coast_sec', 1.2)
        self.declare_parameter('min_pixel_area', 900)
        self.declare_parameter('min_detect_dist_m', 0.48)
        self.declare_parameter('max_detect_dist_m', 2.50)
        self.declare_parameter('min_object_size_m', 0.025)
        self.declare_parameter('max_object_size_m', 0.42)
        self.declare_parameter('square_aspect_max', 1.22)

        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)

        self.fx = 570.34
        self.fy = 570.34
        self.cx = 319.5
        self.cy = 239.5
        self.optical_frame = 'camera_color_optical_frame'

        self.latest_depth = None
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

        self.tracks: list[TrackedObject3D] = []
        self.next_track_id = 1
        self.locked_track_id = None

        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/color/camera_info',
            self.camera_info_cb,
            qos_profile_sensor_data,
        )
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth/image_raw',
            self.depth_cb,
            qos_profile_sensor_data,
        )
        self.color_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.color_cb,
            qos_profile_sensor_data,
        )

        self.debug_img_pub = self.create_publisher(Image, '/camera/object_detection/image', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/detected_objects_markers', 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, '/target_object_pose', 10)

        self.get_logger().info(
            '3D Moving-Object Tracker active: locks onto moving target & ignores static clutter'
        )

    def camera_info_cb(self, msg: CameraInfo) -> None:
        """Update camera intrinsic matrix parameters."""
        if msg.k[0] > 1.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])
        if msg.header.frame_id:
            self.optical_frame = msg.header.frame_id

    def depth_cb(self, msg: Image) -> None:
        """Store latest 16-bit depth image (in millimeters)."""
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().warn(f'Depth decode error: {exc}', throttle_duration_sec=5.0)

    def sample_depth_m(self, u: int, v: int, min_d: float, max_d: float) -> float:
        """Compute robust median depth (meters) in an 11x11 window around pixel (u, v)."""
        if self.latest_depth is None:
            return 0.0
        dh, dw = self.latest_depth.shape[:2]
        u0 = max(0, min(dw - 1, u))
        v0 = max(0, min(dh - 1, v))
        patch = self.latest_depth[max(0, v0 - 5):min(dh, v0 + 6), max(0, u0 - 5):min(dw, u0 + 6)]
        min_mm = int(min_d * 1000.0)
        max_mm = int(max_d * 1000.0)
        valid = patch[(patch >= min_mm) & (patch <= max_mm)]
        if valid.size == 0:
            return 0.0
        return float(np.median(valid)) * 0.001

    def extract_detections(self, bgr: np.ndarray) -> tuple[list, list]:
        """Extract 3D-valid detections and 2D-only close detections from BGR frame."""
        enable_white = self.get_parameter('enable_white').value
        target_color = str(self.get_parameter('target_color').value).upper()
        min_area = self.get_parameter('min_pixel_area').value
        min_dist_m = self.get_parameter('min_detect_dist_m').value
        max_dist_m = self.get_parameter('max_detect_dist_m').value
        min_size_m = self.get_parameter('min_object_size_m').value
        max_size_m = self.get_parameter('max_object_size_m').value
        sq_aspect_max = self.get_parameter('square_aspect_max').value

        blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        depth_fg_mask = None
        if self.latest_depth is not None and self.latest_depth.shape[:2] == bgr.shape[:2]:
            min_mm = int(min_dist_m * 1000.0)
            max_mm = int(max_dist_m * 1000.0)
            depth_fg_mask = np.where(
                (self.latest_depth >= min_mm) & (self.latest_depth <= max_mm),
                255,
                0,
            ).astype(np.uint8)

        dets_3d = []
        dets_2d_close = []

        for prof in COLOR_PROFILES:
            cname = prof['name']
            if cname == 'TRANG' and not enable_white:
                continue
            if target_color not in ('ANY', '', 'ALL') and cname != target_color:
                continue

            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in prof['ranges']:
                low_arr = np.array(low, dtype=np.uint8)
                high_arr = np.array(high, dtype=np.uint8)
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low_arr, high_arr))

            if cname == 'TRANG' and depth_fg_mask is not None:
                mask = cv2.bitwise_and(mask, depth_fg_mask)

            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue

                peri = cv2.arcLength(cnt, True)
                if peri <= 1.0:
                    continue
                approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
                n_vert = len(approx)
                if n_vert < 4 or n_vert > 6:
                    continue

                rect = cv2.minAreaRect(cnt)
                (rcx, rcy), (rw, rh), _ = rect
                if rw < 12.0 or rh < 12.0:
                    continue

                rectangularity = area / (rw * rh)
                if rectangularity < prof['min_rect']:
                    continue

                circularity = (4.0 * math.pi * area) / (peri * peri)
                if n_vert > 4 and circularity > 0.86 and rectangularity < 0.82:
                    continue

                long_side = max(rw, rh)
                short_side = min(rw, rh)
                aspect = long_side / short_side
                if aspect > 4.5:
                    continue

                shape_label = 'Vuong' if aspect <= sq_aspect_max else 'Chu Nhat'
                u_px = int(round(rcx))
                v_px = int(round(rcy))
                z_m = self.sample_depth_m(u_px, v_px, min_dist_m, max_dist_m)

                if z_m > 0.0:
                    x_m = ((rcx - self.cx) * z_m) / self.fx
                    y_m = ((rcy - self.cy) * z_m) / self.fy
                    w_m = (long_side * z_m) / self.fx
                    h_m = (short_side * z_m) / self.fy
                    if w_m > max_size_m or h_m < min_size_m:
                        continue
                    dets_3d.append({
                        'color': cname,
                        'shape': shape_label,
                        'bgr': prof['bgr'],
                        'rgba': prof['rgba'],
                        'rect': rect,
                        'u': u_px,
                        'v': v_px,
                        'x': x_m,
                        'y': y_m,
                        'z': z_m,
                        'w_m': w_m,
                        'h_m': h_m,
                    })
                elif cname != 'TRANG':
                    dets_2d_close.append({
                        'color': cname,
                        'shape': shape_label,
                        'bgr': prof['bgr'],
                        'rect': rect,
                        'u': u_px,
                        'v': v_px,
                    })

        return dets_3d, dets_2d_close

    def update_tracks(self, dets_3d: list, now: float) -> None:
        """Associate 3D detections to existing tracks and manage motion-triggered target lock."""
        gate_r = self.get_parameter('gate_radius_m').value
        max_coast = self.get_parameter('max_coast_sec').value
        motion_thresh = self.get_parameter('motion_trigger_speed_ms').value
        require_motion = self.get_parameter('require_motion_to_lock').value

        used_dets = set()
        # Ưu tiên gán cặp cho mục tiêu ĐÃ KHÓA (locked_track_id) trước tiên
        ordered_tracks = sorted(
            self.tracks,
            key=lambda t: (0 if t.id == self.locked_track_id else 1, -t.hits),
        )

        for trk in ordered_tracks:
            pred = trk.predict(now)
            best_idx = -1
            best_cost = gate_r

            for idx, det in enumerate(dets_3d):
                if idx in used_dets or det['color'] != trk.color:
                    continue
                det_pos = np.array([det['x'], det['y'], det['z']], dtype=np.float64)
                dist_3d = float(np.linalg.norm(det_pos - pred))
                # Kiểm tra tương đồng kích thước vật lý để không nhảy sang hộp to/nhỏ khác
                size_diff = abs(det['w_m'] - trk.w_m) + abs(det['h_m'] - trk.h_m)
                cost = dist_3d + 0.5 * size_diff
                if dist_3d <= gate_r and size_diff <= 0.16 and cost < best_cost:
                    best_cost = cost
                    best_idx = idx

            if best_idx >= 0:
                trk.update(dets_3d[best_idx], now, motion_thresh)
                used_dets.add(best_idx)

        # Tạo track mới cho các vật thể mới xuất hiện
        for idx, det in enumerate(dets_3d):
            if idx not in used_dets:
                self.tracks.append(TrackedObject3D(self.next_track_id, det, now))
                self.next_track_id += 1

        # Xóa các track đã biến mất quá thời gian lưu nhớ (max_coast_sec)
        self.tracks = [t for t in self.tracks if (now - t.last_seen) <= max_coast]

        # Kiểm tra mục tiêu đang khóa còn tồn tại không
        locked_obj = next((t for t in self.tracks if t.id == self.locked_track_id), None)
        if locked_obj is None:
            self.locked_track_id = None

        # Tự động KHÓA (LOCK) vào vật bắt đầu di chuyển khi chưa khóa mục tiêu nào
        if self.locked_track_id is None:
            if require_motion:
                movers = [
                    t for t in self.tracks
                    if t.moving_hits >= 2 and (now - t.last_seen) < 0.15
                ]
                if movers:
                    movers.sort(key=lambda t: (-t.speed, t.pos[2]))
                    self.locked_track_id = movers[0].id
                    self.get_logger().info(
                        f'LOCKED onto moving target ID #{movers[0].id} '
                        f'({movers[0].color} {movers[0].shape}, v={movers[0].speed:.2f} m/s)'
                    )
            else:
                ready = [t for t in self.tracks if t.hits >= 3 and (now - t.last_seen) < 0.15]
                if ready:
                    ready.sort(key=lambda t: abs(t.pos[0]) + 0.5 * t.pos[2])
                    self.locked_track_id = ready[0].id

    def color_cb(self, msg: Image) -> None:
        """Run full detection, 3D multi-object tracking, and publish visual/3D outputs."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'RGB decode error: {exc}', throttle_duration_sec=5.0)
            return

        now = time.monotonic()
        dets_3d, dets_2d_close = self.extract_detections(bgr)
        self.update_tracks(dets_3d, now)

        canvas = bgr.copy()
        marker_array = MarkerArray()
        del_m = Marker()
        del_m.action = Marker.DELETEALL
        marker_array.markers.append(del_m)

        locked_track = None

        # Vẽ các track 3D đang hiển thị
        for idx, trk in enumerate(self.tracks):
            age = now - trk.last_seen
            is_locked = (trk.id == self.locked_track_id)
            if is_locked:
                locked_track = trk

            if age < 0.15:
                box_int = np.intp(cv2.boxPoints(trk.rect))
                thickness = 3 if is_locked else 1
                draw_col = (0, 255, 0) if is_locked else trk.bgr
                cv2.drawContours(canvas, [box_int], 0, draw_col, thickness)
                cv2.circle(canvas, (trk.u, trk.v), 5 if is_locked else 3, draw_col, -1)

                w_cm = trk.w_m * 100.0
                h_cm = trk.h_m * 100.0
                tag = f'[LOCKED #{trk.id}] ' if is_locked else f'[#{trk.id} Tinh] '
                txt1 = f'{tag}{trk.color} {trk.shape} ({w_cm:.0f}x{h_cm:.0f}cm)'
                txt2 = (
                    f'X:{trk.pos[0]:+.2f} Y:{trk.pos[1]:+.2f} '
                    f'Z:{trk.pos[2]:.2f}m | v:{trk.speed:.2f}m/s'
                )
                tx = max(8, trk.u - 85)
                ty = max(28, int(np.min(box_int[:, 1])) - 10)
                cv2.putText(
                    canvas, txt1, (tx, ty - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA,
                )
                cv2.putText(
                    canvas, txt1, (tx, ty - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, draw_col, 1, cv2.LINE_AA,
                )
                cv2.putText(
                    canvas, txt2, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA,
                )
                cv2.putText(
                    canvas, txt2, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA,
                )

            if age < 0.35:
                cube = Marker()
                cube.header.stamp = msg.header.stamp
                cube.header.frame_id = self.optical_frame
                cube.ns = 'tracked_blocks'
                cube.id = idx * 2
                cube.type = Marker.CUBE
                cube.action = Marker.ADD
                cube.pose.position.x = float(trk.pos[0])
                cube.pose.position.y = float(trk.pos[1])
                cube.pose.position.z = float(trk.pos[2])
                cube.pose.orientation.w = 1.0
                cube.scale.x = max(0.03, trk.w_m)
                cube.scale.y = max(0.03, trk.h_m)
                cube.scale.z = 0.05 if is_locked else 0.03
                cube.color.r, cube.color.g, cube.color.b, cube.color.a = trk.rgba
                if not is_locked:
                    cube.color.a = 0.35
                marker_array.markers.append(cube)

        # Vẽ cảnh báo cho vật thể tiến quá gần (< 0.48m vùng mù Depth)
        for d2 in dets_2d_close:
            box_int = np.intp(cv2.boxPoints(d2['rect']))
            cv2.drawContours(canvas, [box_int], 0, d2['bgr'], 1)
            cv2.putText(
                canvas, f"{d2['color']} (<0.5m Qua gan)", (d2['u'] - 55, d2['v']),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, d2['bgr'], 1, cv2.LINE_AA,
            )

        # Chỉ xuất /target_object_pose và TF cho MỤC TIÊU ĐÃ KHÓA (còn nhìn thấy trong 0.25s)
        if locked_track is not None and (now - locked_track.last_seen) < 0.25:
            pose_msg = PoseStamped()
            pose_msg.header.stamp = msg.header.stamp
            pose_msg.header.frame_id = self.optical_frame
            pose_msg.pose.position.x = float(locked_track.pos[0])
            pose_msg.pose.position.y = float(locked_track.pos[1])
            pose_msg.pose.position.z = float(locked_track.pos[2])
            pose_msg.pose.orientation.w = 1.0
            self.target_pose_pub.publish(pose_msg)

            tf_msg = TransformStamped()
            tf_msg.header.stamp = msg.header.stamp
            tf_msg.header.frame_id = self.optical_frame
            tf_msg.child_frame_id = 'target_object'
            tf_msg.transform.translation.x = float(locked_track.pos[0])
            tf_msg.transform.translation.y = float(locked_track.pos[1])
            tf_msg.transform.translation.z = float(locked_track.pos[2])
            tf_msg.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(tf_msg)

        # Vẽ thanh trạng thái khóa mục tiêu góc trên trái
        if locked_track is not None:
            hud = f'DANG BAM ID #{locked_track.id} ({locked_track.color} {locked_track.shape})'
            hud_col = (60, 255, 80)
        else:
            hud = 'CHO VAT THE DI CHUYEN DE KHOA...'
            hud_col = (0, 215, 255)

        cv2.rectangle(canvas, (8, 8), (410, 38), (20, 20, 20), -1)
        cv2.putText(
            canvas, hud, (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, hud_col, 2, cv2.LINE_AA,
        )

        out_msg = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
        out_msg.header.stamp = msg.header.stamp
        out_msg.header.frame_id = self.optical_frame
        self.debug_img_pub.publish(out_msg)
        self.marker_pub.publish(marker_array)


def main(args=None) -> None:
    """Run the Astra 3D moving-object tracker node."""
    rclpy.init(args=args)
    node = AstraObjectDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
