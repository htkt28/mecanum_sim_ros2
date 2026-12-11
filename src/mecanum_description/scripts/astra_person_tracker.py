#!/usr/bin/env python3
"""AI Person Tracker with Face Identity (SFace) Veto, OSNet Re-ID & Strict Track Ownership."""

import math
import os
import time
import urllib.request

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


YOLO_POSE_URL = (
    'https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n-pose.onnx'
)
OSNET_REID_URL = (
    'https://huggingface.co/kornia/osnet/resolve/main/osnet_x0_25_msmt17.onnx'
)
SFACE_URL = (
    'https://huggingface.co/opencv/face_recognition_sface/resolve/main/'
    'face_recognition_sface_2021dec.onnx'
)

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Tọa độ chuẩn 112x112 căn chỉnh mặt 3 điểm [Mắt Phải (COCO 2), Mắt Trái (1), Mũi (0)]
SFACE_DST_3PT = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366]],
    dtype=np.float32,
)


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute 2D Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    area_b = max(1.0, float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter)


def extract_color_and_head_descriptor(
    bgr_frame: np.ndarray, box: np.ndarray, kpts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized HSV clothing signature AND head/hair signature (for back/side views)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(640, max(x1 + 4, x2)), min(480, max(y1 + 8, y2))
    bgr_crop = bgr_frame[y1:y2, x1:x2]
    h, w = bgr_crop.shape[:2]

    # 1. Đặc trưng màu Áo + Quần
    if h < 16 or w < 8:
        color_vec = np.zeros(48, dtype=np.float32)
    else:
        hip_ys = [kpts[idx, 1] - y1 for idx in (11, 12) if kpts[idx, 2] > 0.4]
        split_y = int(np.mean(hip_ys)) if hip_ys else int(h * 0.52)
        split_y = max(int(h * 0.25), min(int(h * 0.75), split_y))
        mx = max(1, int(w * 0.18))
        upper = bgr_crop[max(0, int(h * 0.14)):split_y, mx:max(mx + 2, w - mx)]
        lower = bgr_crop[split_y:min(h, int(h * 0.90)), mx:max(mx + 2, w - mx)]

        parts_feat = []
        for part in (upper, lower):
            if part.size == 0 or part.shape[0] < 4 or part.shape[1] < 4:
                parts_feat.append(np.zeros(24, dtype=np.float32))
                continue
            hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
            hh = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
            hs = cv2.calcHist([hsv], [1], None, [6], [0, 256]).flatten()
            hv = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten()
            vec = np.concatenate([hh, hs, hv]).astype(np.float32)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-6:
                vec /= nrm
            parts_feat.append(vec)
        color_vec = np.concatenate(parts_feat)
        c_nrm = float(np.linalg.norm(color_vec))
        if c_nrm > 1e-6:
            color_vec /= c_nrm

    # 2. Đặc trưng vùng Đầu / Kiểu tóc / Kính (phân biệt 2 người mặc áo giống nhau khi quay lưng)
    head_pts = [kpts[i, :2] for i in (0, 1, 2, 3, 4) if kpts[i, 2] > 0.35]
    if head_pts:
        pts = np.array(head_pts)
        hc_x, hc_y = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        rad = max(16.0, 0.22 * float(x2 - x1))
        hx1 = max(0, int(hc_x - rad))
        hy1 = max(0, int(hc_y - 1.25 * rad))
        hx2 = min(640, int(hc_x + rad))
        hy2 = min(480, int(hc_y + 0.95 * rad))
    else:
        hx1 = max(0, x1 + int(w * 0.22))
        hx2 = min(640, x2 - int(w * 0.22))
        hy1 = y1
        hy2 = min(480, y1 + max(12, int(h * 0.22)))

    head_crop = bgr_frame[hy1:hy2, hx1:hx2]
    if head_crop.size == 0 or head_crop.shape[0] < 6 or head_crop.shape[1] < 6:
        head_vec = np.zeros(32, dtype=np.float32)
    else:
        head_small = cv2.resize(head_crop, (24, 24), interpolation=cv2.INTER_AREA)
        hsv_h = cv2.cvtColor(head_small, cv2.COLOR_BGR2HSV)
        # Chia trên (tóc/mũ) và dưới (mặt/cổ) để giữ cấu trúc không gian của đầu
        top_half = hsv_h[:12, :, :]
        bot_half = hsv_h[12:, :, :]
        h1 = cv2.calcHist([top_half], [0, 2], None, [4, 4], [0, 180, 0, 256]).flatten()
        h2 = cv2.calcHist([bot_half], [0, 2], None, [4, 4], [0, 180, 0, 256]).flatten()
        head_vec = np.concatenate([h1, h2]).astype(np.float32)
        h_nrm = float(np.linalg.norm(head_vec))
        if h_nrm > 1e-6:
            head_vec /= h_nrm

    return color_vec, head_vec


class TargetPersonGallery:
    """Multi-modal identity memory: SFace 128-D Face + Head/Hair + OSNet 512-D Body + 3D ratio."""

    def __init__(self, max_views: int = 12, max_faces: int = 6) -> None:
        """Initialize empty identity gallery."""
        self.max_views = max_views
        self.max_faces = max_faces
        self.active = False
        self.locked_track_id = -1
        self.reid_views: list[np.ndarray] = []
        self.color_views: list[np.ndarray] = []
        self.head_views: list[np.ndarray] = []
        self.face_views: list[np.ndarray] = []
        self.ref_shoulder_m: float | None = None
        self.last_pos_3d: np.ndarray | None = None
        self.last_vel_3d = np.zeros(3, dtype=np.float64)
        self.last_box: np.ndarray | None = None
        self.last_seen_time = 0.0
        self.last_similarity = 0.0
        self.total_updates = 0
        self.face_updates = 0

    def lock_onto(self, tr: 'PersonTrack', now: float) -> None:
        """Reset gallery and capture multi-modal identity of the clicked person."""
        self.active = True
        self.locked_track_id = tr.id
        self.reid_views = [tr.reid_vec.copy()]
        self.color_views = [tr.color_vec.copy()]
        self.head_views = [tr.head_vec.copy()]
        self.face_views = [tr.face_vec.copy()] if tr.face_vec is not None else []
        self.ref_shoulder_m = tr.shoulder_m
        self.last_pos_3d = tr.pos.copy()
        self.last_vel_3d = np.zeros(3, dtype=np.float64)
        self.last_box = tr.box.copy()
        self.last_seen_time = now
        self.last_similarity = 1.0
        self.total_updates = 1
        self.face_updates = len(self.face_views)

    def clear(self) -> None:
        """Unlock target and wipe all stored identity templates."""
        self.active = False
        self.locked_track_id = -1
        self.reid_views.clear()
        self.color_views.clear()
        self.head_views.clear()
        self.face_views.clear()
        self.ref_shoulder_m = None
        self.last_pos_3d = None
        self.last_vel_3d = np.zeros(3, dtype=np.float64)
        self.last_box = None
        self.last_similarity = 0.0
        self.total_updates = 0
        self.face_updates = 0

    def compute_face_similarity(self, face_vec: np.ndarray | None) -> float | None:
        """Return max cosine similarity in [-1, 1] against stored SFace gallery, or None."""
        if face_vec is None or not self.face_views:
            return None
        return float(max(float(np.dot(fv, face_vec)) for fv in self.face_views))

    def compute_body_similarity(
        self,
        reid_vec: np.ndarray,
        color_vec: np.ndarray,
        head_vec: np.ndarray,
    ) -> float:
        """Compute combined body + clothing + head/hair similarity in [0, 1]."""
        if not self.reid_views:
            return 0.0
        reid_sims = np.array([float(np.dot(v, reid_vec)) for v in self.reid_views])
        color_sims = np.array([float(np.dot(c, color_vec)) for c in self.color_views])
        head_sims = np.array([float(np.dot(h, head_vec)) for h in self.head_views])

        max_reid = float(np.max(reid_sims))
        top_k = min(3, len(reid_sims))
        mean_top_reid = float(np.mean(np.sort(reid_sims)[-top_k:]))
        reid_score = 0.70 * max_reid + 0.30 * mean_top_reid

        hybrid = 0.65 * reid_score + 0.15 * float(np.max(color_sims)) + 0.20 * float(
            np.max(head_sims)
        )
        return max(0.0, min(1.0, hybrid))

    def evaluate_candidate(
        self,
        tr: 'PersonTrack',
        face_veto_thresh: float = 0.34,
    ) -> tuple[float, bool, float | None]:
        """Return (fused_score, is_face_vetoed, face_sim) for a candidate track."""
        body_sim = self.compute_body_similarity(tr.reid_vec, tr.color_vec, tr.head_vec)
        face_sim = self.compute_face_similarity(tr.latest_face_vec)
        if face_sim is None:
            face_sim = self.compute_face_similarity(tr.face_vec)

        # PHỦ QUYẾT CỨNG BẰNG KHUÔN MẶT: Dù mặc quần áo giống hệt 100%, khác mặt -> Loại ngay!
        if face_sim is not None and face_sim < face_veto_thresh:
            return max(0.0, 0.35 * max(0.0, face_sim)), True, face_sim

        # Phạt sai lệch kích thước vai 3D vật lý (nếu có camera Depth)
        bio_penalty = 0.0
        if self.ref_shoulder_m is not None and tr.shoulder_m is not None:
            diff_m = abs(self.ref_shoulder_m - tr.shoulder_m)
            if diff_m > 0.08:
                bio_penalty = min(0.15, (diff_m - 0.08) * 0.8)

        if face_sim is not None:
            # Khuôn mặt khớp + trang phục khớp -> Độ tin cậy cực đại
            fused = 0.58 * min(1.0, face_sim + 0.15) + 0.42 * body_sim - bio_penalty
        else:
            fused = body_sim - bio_penalty

        return max(0.0, min(1.0, fused)), False, face_sim

    def maybe_learn_view(self, tr: 'PersonTrack', is_isolated: bool) -> None:
        """Safely expand face & body gallery only when target is isolated and unoccluded."""
        if not self.active or not is_isolated:
            return

        # 1. Tự học khuôn mặt ngay khi người được khóa quay mặt về phía camera!
        if tr.latest_face_vec is not None:
            if not self.face_views:
                self.face_views.append(tr.latest_face_vec.copy())
                self.face_updates = 1
            else:
                f_sims = [float(np.dot(fv, tr.latest_face_vec)) for fv in self.face_views]
                max_f = max(f_sims)
                if 0.48 <= max_f <= 0.88:
                    if len(self.face_views) < self.max_faces:
                        self.face_views.append(tr.latest_face_vec.copy())
                    else:
                        idx = 1 + (self.face_updates % (self.max_faces - 1))
                        self.face_views[idx] = tr.latest_face_vec.copy()
                    self.face_updates += 1

        # 2. Học góc nhìn cơ thể mới (nhưng nếu đã có mẫu mặt thì không học khi mặt lạ!)
        if self.reid_views:
            max_r = max(float(np.dot(v, tr.reid_vec)) for v in self.reid_views)
            if 0.80 <= max_r <= 0.94:
                if len(self.reid_views) < self.max_views:
                    self.reid_views.append(tr.reid_vec.copy())
                    self.color_views.append(tr.color_vec.copy())
                    self.head_views.append(tr.head_vec.copy())
                else:
                    idx = 1 + (self.total_updates % (self.max_views - 1))
                    self.reid_views[idx] = tr.reid_vec.copy()
                    self.color_views[idx] = tr.color_vec.copy()
                    self.head_views[idx] = tr.head_vec.copy()
                self.total_updates += 1


class PersonTrack:
    """Represent a tracked person with 2D/3D velocity, Face ID, Head/Hair, and OSNet features."""

    def __init__(self, track_id: int, det: dict, now: float) -> None:
        """Initialize a new person track."""
        self.id = track_id
        self.box = det['box'].copy()
        self.box_vel = np.zeros(2, dtype=np.float32)
        self.kpts = det['kpts'].copy()
        self.conf = det['conf']
        self.pos = det['pos_3d'].copy()
        self.vel = np.zeros(3, dtype=np.float64)
        self.reid_vec = det['reid_vec'].copy()
        self.color_vec = det['color_vec'].copy()
        self.head_vec = det['head_vec'].copy()
        self.face_vec: np.ndarray | None = (
            det['face_vec'].copy() if det['face_vec'] is not None else None
        )
        self.latest_face_vec: np.ndarray | None = self.face_vec
        self.shoulder_m: float | None = det['shoulder_m']
        self.torso_px = det['torso_px']
        self.last_seen = now
        self.matched_this_frame = True
        self.hits = 1

    def predict_pos_and_box(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """Predict 3D position and 2D bounding box using constant-velocity motion."""
        dt = max(0.0, min(0.35, now - self.last_seen))
        pred_3d = self.pos + self.vel * dt
        dx, dy = float(self.box_vel[0] * dt), float(self.box_vel[1] * dt)
        pred_box = self.box + np.array([dx, dy, dx, dy], dtype=np.float32)
        return pred_3d, pred_box

    def update(self, det: dict, now: float) -> None:
        """Update track state, 2D/3D velocities, and multi-modal identity vectors."""
        dt = now - self.last_seen
        new_pos = det['pos_3d']
        new_box = det['box']

        if 0.01 < dt < 0.6:
            inst_vel = (new_pos - self.pos) / dt
            self.vel = 0.60 * self.vel + 0.40 * inst_vel
            old_c = np.array([
                0.5 * (self.box[0] + self.box[2]),
                0.5 * (self.box[1] + self.box[3]),
            ])
            new_c = np.array([0.5 * (new_box[0] + new_box[2]), 0.5 * (new_box[1] + new_box[3])])
            inst_bvel = ((new_c - old_c) / dt).astype(np.float32)
            self.box_vel = 0.60 * self.box_vel + 0.40 * inst_bvel

        self.pos = 0.30 * self.pos + 0.70 * new_pos
        self.box = 0.20 * self.box + 0.80 * new_box
        self.kpts = det['kpts'].copy()
        self.conf = det['conf']
        self.torso_px = det['torso_px']

        for attr in ('reid_vec', 'color_vec', 'head_vec'):
            blended = 0.75 * getattr(self, attr) + 0.25 * det[attr]
            nrm = float(np.linalg.norm(blended))
            if nrm > 1e-6:
                setattr(self, attr, blended / nrm)

        self.latest_face_vec = det['face_vec'].copy() if det['face_vec'] is not None else None
        if det['face_vec'] is not None:
            if self.face_vec is None:
                self.face_vec = det['face_vec'].copy()
            else:
                # Chỉ pha trộn nếu thực sự cùng khuôn mặt (tránh nhiễu khi bị lướt ngang)
                if float(np.dot(self.face_vec, det['face_vec'])) > 0.40:
                    bf = 0.70 * self.face_vec + 0.30 * det['face_vec']
                    fn = float(np.linalg.norm(bf))
                    if fn > 1e-6:
                        self.face_vec = bf / fn

        if det['shoulder_m'] is not None:
            if self.shoulder_m is None:
                self.shoulder_m = det['shoulder_m']
            else:
                self.shoulder_m = 0.80 * self.shoulder_m + 0.20 * det['shoulder_m']

        self.last_seen = now
        self.matched_this_frame = True
        self.hits += 1


class AstraPersonTracker(Node):
    """Detect people, lock via click, distinguish identical outfits via SFace + Track Ownership."""

    def __init__(self) -> None:
        """Initialize YOLO11n-pose + OSNet + SFace ONNX sessions and ROS 2 interfaces."""
        super().__init__('astra_person_tracker')

        self.declare_parameter('camera_mode', 'astra')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('webcam_index', 0)
        self.declare_parameter('show_gui', True)
        self.declare_parameter('conf_thresh', 0.45)
        self.declare_parameter('nms_thresh', 0.45)
        self.declare_parameter('min_depth_m', 0.45)
        self.declare_parameter('max_depth_m', 5.00)
        self.declare_parameter('reacquire_sim_thresh', 0.74)
        self.declare_parameter('keep_lock_sim_thresh', 0.58)
        self.declare_parameter('face_veto_thresh', 0.34)
        self.declare_parameter('optical_frame', 'camera_color_optical_frame')
        self.declare_parameter('flip_camera_180', True)

        self.camera_mode = self.get_parameter('camera_mode').value
        self.use_compressed = self.get_parameter('use_compressed').value
        self.show_gui = self.get_parameter('show_gui').value

        self.bridge = CvBridge()
        self.depth_img: np.ndarray | None = None
        self.fx = 570.34
        self.fy = 570.34
        self.cx = 319.5
        self.cy = 239.5
        self.intrinsics_ready = False

        self.window_name = 'Astra AI Person Follower (Left-Click: Lock | Right-Click/U: Unlock)'
        self.pending_click: tuple[int, int] | None = None
        self.pending_unlock = False
        self.gui_initialized = False

        pose_path, reid_path, sface_path = self._resolve_models()
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess_opts.intra_op_num_threads = 4

        self.pose_sess = ort.InferenceSession(
            pose_path, sess_options=sess_opts, providers=['CPUExecutionProvider']
        )
        self.reid_sess = ort.InferenceSession(
            reid_path, sess_options=sess_opts, providers=['CPUExecutionProvider']
        )
        self.sface_sess = ort.InferenceSession(
            sface_path, sess_options=sess_opts, providers=['CPUExecutionProvider']
        )
        self.pose_input_name = self.pose_sess.get_inputs()[0].name
        self.reid_input_name = self.reid_sess.get_inputs()[0].name
        self.sface_input_name = self.sface_sess.get_inputs()[0].name

        self.tracks: dict[int, PersonTrack] = {}
        self.next_track_id = 1
        self.gallery = TargetPersonGallery(max_views=12, max_faces=6)
        self.fps_ema = 0.0
        self.last_frame_ts = time.monotonic()

        self.target_pub = self.create_publisher(PoseStamped, '/target_object_pose', 10)
        self.debug_pub = self.create_publisher(Image, '/person_tracker/debug_image', 5)
        self.marker_pub = self.create_publisher(MarkerArray, '/person_tracker/markers', 5)
        self.status_pub = self.create_publisher(String, '/person_tracker/status', 5)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.cmd_sub = self.create_subscription(
            String, '/person_tracker/cmd', self.command_cb, 10
        )
        self.click_sub = self.create_subscription(
            Point, '/person_tracker/select_point', self.select_point_cb, 10
        )

        self.cap = None
        if self.camera_mode == 'webcam':
            cam_idx = int(self.get_parameter('webcam_index').value)
            self.cap = cv2.VideoCapture(cam_idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.webcam_timer = self.create_timer(1.0 / 20.0, self.webcam_loop)
            self.get_logger().info(
                f'Running in WEBCAM mode (/dev/video{cam_idx}) + SFace Identity Veto'
            )
        else:
            self.info_sub = self.create_subscription(
                CameraInfo, '/camera/depth/camera_info', self.info_cb, qos_profile_sensor_data
            )
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self.depth_cb, qos_profile_sensor_data
            )
            if self.use_compressed:
                self.color_sub = self.create_subscription(
                    CompressedImage,
                    '/camera/color/image_raw/compressed',
                    self.compressed_color_cb,
                    qos_profile_sensor_data,
                )
            else:
                self.color_sub = self.create_subscription(
                    Image, '/camera/color/image_raw', self.color_cb, qos_profile_sensor_data
                )
            self.get_logger().info(
                f'Running in ASTRA RGB-D mode (compressed={self.use_compressed}) + SFace Veto'
            )

    def _resolve_models(self) -> tuple[str, str, str]:
        """Locate or auto-download YOLO11n-pose, OSNet-ReID, and SFace Face-ID ONNX weights."""
        try:
            share_dir = get_package_share_directory('mecanum_description')
            model_dir = os.path.join(share_dir, 'models')
        except Exception:
            model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')

        os.makedirs(model_dir, exist_ok=True)
        pose_path = os.path.join(model_dir, 'yolo11n-pose.onnx')
        reid_path = os.path.join(model_dir, 'osnet_x0_25_msmt17.onnx')
        sface_path = os.path.join(model_dir, 'face_recognition_sface_2021dec.onnx')

        for path, url, label in [
            (pose_path, YOLO_POSE_URL, 'YOLO11n-pose'),
            (reid_path, OSNET_REID_URL, 'OSNet-ReID'),
            (sface_path, SFACE_URL, 'SFace-FaceID'),
        ]:
            if not os.path.isfile(path) or os.path.getsize(path) < 100_000:
                self.get_logger().info(f'Downloading pretrained {label} ONNX model...')
                urllib.request.urlretrieve(url, path)
                self.get_logger().info(f'Saved {label} -> {path}')

        return pose_path, reid_path, sface_path

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        """Handle mouse clicks on the OpenCV video HUD window."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click = (int(x), int(y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.pending_unlock = True

    def command_cb(self, msg: String) -> None:
        """Process text commands ('unlock', 'lock_center', 'lock_id:N')."""
        cmd = msg.data.strip().lower()
        if cmd == 'unlock':
            self.pending_unlock = True
        elif cmd == 'lock_center':
            self.pending_click = (320, 240)
        elif cmd.startswith('lock_id:'):
            try:
                tid = int(cmd.split(':', 1)[1])
                self._lock_track_by_id(tid)
            except ValueError:
                pass

    def select_point_cb(self, msg: Point) -> None:
        """Lock onto person containing pixel (msg.x, msg.y) via ROS 2 topic."""
        self.pending_click = (int(msg.x), int(msg.y))

    def info_cb(self, msg: CameraInfo) -> None:
        """Store camera pinhole intrinsics (mirrored if flipped 180 deg)."""
        if not self.intrinsics_ready and len(msg.k) >= 6 and msg.k[0] > 0.0:
            w_ref = float(msg.width) if msg.width > 0 else 640.0
            h_ref = float(msg.height) if msg.height > 0 else 480.0
            sx = 640.0 / w_ref
            sy = 480.0 / h_ref
            self.fx = float(msg.k[0]) * sx
            self.fy = float(msg.k[4]) * sy
            cx_s = float(msg.k[2]) * sx
            cy_s = float(msg.k[5]) * sy
            if bool(self.get_parameter('flip_camera_180').value):
                cx_s = 639.0 - cx_s
                cy_s = 479.0 - cy_s
            self.cx = cx_s
            self.cy = cy_s
            self.intrinsics_ready = True

    def depth_cb(self, msg: Image) -> None:
        """Cache latest registered depth image (rotated 180 deg when inverted)."""
        try:
            d_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if bool(self.get_parameter('flip_camera_180').value):
                d_img = cv2.rotate(d_img, cv2.ROTATE_180)
            self.depth_img = d_img
        except Exception as exc:
            self.get_logger().warn(f'Depth decode error: {exc}', throttle_duration_sec=5.0)

    def compressed_color_cb(self, msg: CompressedImage) -> None:
        """Decode compressed RGB image stream and run tracking pipeline."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            self.process_frame(bgr, msg.header)

    def color_cb(self, msg: Image) -> None:
        """Decode raw RGB image stream and run tracking pipeline."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'Color decode error: {exc}', throttle_duration_sec=5.0)
            return
        self.process_frame(bgr, msg.header)

    def webcam_loop(self) -> None:
        """Grab frame from local USB/integrated webcam for standalone testing."""
        if self.cap is None or not self.cap.isOpened():
            return
        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            return
        header = PoseStamped().header
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.get_parameter('optical_frame').value
        self.process_frame(bgr, header)

    def _detect_people_pose(
        self, bgr_640x480: np.ndarray
    ) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Run YOLO11n-pose ONNX on a 640x480 BGR image."""
        rgb = cv2.cvtColor(bgr_640x480, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        pred = self.pose_sess.run(None, {self.pose_input_name: blob})[0][0].T

        conf_th = float(self.get_parameter('conf_thresh').value)
        nms_th = float(self.get_parameter('nms_thresh').value)

        scores = pred[:, 4]
        mask = scores >= conf_th
        if not np.any(mask):
            return []

        cand = pred[mask]
        cx, cy, bw, bh = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
        x1 = np.clip(cx - bw * 0.5, 0.0, 639.0)
        y1 = np.clip(cy - bh * 0.5, 0.0, 479.0)
        x2 = np.clip(cx + bw * 0.5, 0.0, 639.0)
        y2 = np.clip(cy + bh * 0.5, 0.0, 479.0)

        nms_boxes = [
            [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
            for i in range(len(cand))
        ]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, cand[:, 4].tolist(), conf_th, nms_th)
        if len(idxs) == 0:
            return []

        results = []
        for i in np.array(idxs).flatten():
            if (x2[i] - x1[i]) < 24.0 or (y2[i] - y1[i]) < 48.0:
                continue
            box = np.array([x1[i], y1[i], x2[i], y2[i]], dtype=np.float32)
            kpts = cand[i, 5:].reshape(17, 3).astype(np.float32)
            results.append((box, float(cand[i, 4]), kpts))
        return results

    def _extract_face_embedding(self, bgr: np.ndarray, kpts: np.ndarray) -> np.ndarray | None:
        """Align frontal/near-frontal face from pose landmarks and extract 128-D SFace vector."""
        # Kiểm tra chất lượng 3 mốc mặt: Mũi (0), Mắt Trái (1), Mắt Phải (2)
        if kpts[0, 2] < 0.72 or kpts[1, 2] < 0.72 or kpts[2, 2] < 0.72:
            return None

        nx, ny = float(kpts[0, 0]), float(kpts[0, 1])
        lex, ley = float(kpts[1, 0]), float(kpts[1, 1])
        rex, rey = float(kpts[2, 0]), float(kpts[2, 1])

        # Kiểm tra hình học mặt nhìn thẳng: Mắt Phải (bên trái ảnh) < Mũi < Mắt Trái (bên phải ảnh)
        if not (rex + 2.0 < nx < lex - 2.0):
            return None
        eye_mid_y = 0.5 * (ley + rey)
        if ny <= eye_mid_y + 2.0:
            return None

        eye_dist = math.hypot(lex - rex, ley - rey)
        if eye_dist < 13.0:
            return None

        # Loại các góc nghiêng gắt (> 65 độ) để phép biến đổi Affine không làm méo mặt
        d_right = abs(nx - rex)
        d_left = abs(lex - nx)
        sym_ratio = d_right / max(1.0, d_left)
        if sym_ratio < 0.35 or sym_ratio > 2.85:
            return None

        src_3pt = np.array([[rex, rey], [lex, ley], [nx, ny]], dtype=np.float32)
        mat, _ = cv2.estimateAffinePartial2D(src_3pt, SFACE_DST_3PT, method=cv2.LMEDS)
        if mat is None:
            return None

        aligned_bgr = cv2.warpAffine(bgr, mat, (112, 112), flags=cv2.INTER_LINEAR)
        # SFace yêu cầu chính xác đầu vào RGB float32 thang [0..255] kích thước [1, 3, 112, 112]
        aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.transpose(aligned_rgb, (2, 0, 1))[None]
        feat = self.sface_sess.run(None, {self.sface_input_name: blob})[0][0]
        nrm = float(np.linalg.norm(feat))
        if nrm < 1e-6:
            return None
        return (feat / nrm).astype(np.float32)

    def _extract_batch_reid(
        self, bgr: np.ndarray, raw_dets: list[tuple[np.ndarray, float, np.ndarray]]
    ) -> list[np.ndarray]:
        """Run OSNet-ReID ONNX in batches of 16 to extract 512-D L2-normalized vectors."""
        if not raw_dets:
            return []

        embeddings: list[np.ndarray] = []
        for start in range(0, len(raw_dets), 16):
            chunk = raw_dets[start:start + 16]
            batch = np.zeros((16, 3, 256, 128), dtype=np.float32)
            for j, (box, _, _) in enumerate(chunk):
                ix1, iy1, ix2, iy2 = [int(round(v)) for v in box]
                ix1, iy1 = max(0, ix1), max(0, iy1)
                ix2, iy2 = min(640, max(ix1 + 2, ix2)), min(480, max(iy1 + 2, iy2))
                crop = bgr[iy1:iy2, ix1:ix2]
                resized = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensor = np.transpose(rgb, (2, 0, 1))[None]
                batch[j] = ((tensor - IMAGENET_MEAN) / IMAGENET_STD)[0]

            out = self.reid_sess.run(None, {self.reid_input_name: batch})[0][:len(chunk)]
            norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
            normed = out / norms
            for j in range(len(chunk)):
                embeddings.append(normed[j].astype(np.float32))

        return embeddings

    def _estimate_3d_torso_and_biometrics(
        self, box: np.ndarray, kpts: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[int, int], float | None]:
        """Measure true 3D torso coordinates AND real physical shoulder width in meters."""
        x1, y1, x2, y2 = box
        torso_pts = [kpts[i, :2] for i in (5, 6, 11, 12) if kpts[i, 2] > 0.40]
        if len(torso_pts) >= 2:
            pts_arr = np.array(torso_pts)
            tu = int(np.clip(np.mean(pts_arr[:, 0]), x1 + 4, x2 - 4))
            tv = int(np.clip(np.mean(pts_arr[:, 1]), y1 + 4, y2 - 4))
        else:
            tu = int(0.5 * (x1 + x2))
            tv = int(y1 + 0.42 * (y2 - y1))

        min_d = float(self.get_parameter('min_depth_m').value)
        max_d = float(self.get_parameter('max_depth_m').value)

        z_m = None
        real_depth = False
        if self.depth_img is not None:
            dh, dw = self.depth_img.shape[:2]
            su = int(np.clip(tu * dw / 640.0, 4, dw - 5))
            sv = int(np.clip(tv * dh / 480.0, 4, dh - 5))
            rx = max(4, int((x2 - x1) * 0.14 * dw / 640.0))
            ry = max(4, int((y2 - y1) * 0.14 * dh / 480.0))
            roi = self.depth_img[
                max(0, sv - ry):min(dh, sv + ry),
                max(0, su - rx):min(dw, su + rx),
            ]
            if roi.dtype == np.uint16:
                valid = roi[(roi > int(min_d * 1000)) & (roi < int(max_d * 1000))]
                if valid.size >= 8:
                    z_m = float(np.percentile(valid, 35)) * 0.001
                    real_depth = True
            else:
                valid = roi[np.isfinite(roi) & (roi > min_d) & (roi < max_d)]
                if valid.size >= 8:
                    z_m = float(np.percentile(valid, 35))
                    real_depth = True
        # Dự phòng vùng mù cự ly gần (< 0.58m) của Astra Pro hoặc chế độ Webcam
        if z_m is None:
            if kpts[5, 2] > 0.45 and kpts[6, 2] > 0.45:
                shoulder_px = max(25.0, float(np.linalg.norm(kpts[5, :2] - kpts[6, :2])))
                z_m = float(np.clip(0.38 * self.fx / shoulder_px, 0.40, 4.5))
            else:
                bh = max(50.0, float(y2 - y1))
                z_m = float(np.clip(1.65 * self.fy / bh, 0.40, 4.5))

        shoulder_m = None
        if real_depth and kpts[5, 2] > 0.60 and kpts[6, 2] > 0.60:
            sh_px = float(np.linalg.norm(kpts[5, :2] - kpts[6, :2]))
            est_w = sh_px * z_m / self.fx
            if 0.25 <= est_w <= 0.62:
                shoulder_m = est_w

        x_m = (float(tu) - self.cx) * z_m / self.fx
        y_m = (float(tv) - self.cy) * z_m / self.fy
        return np.array([x_m, y_m, z_m], dtype=np.float64), (tu, tv), shoulder_m

    def _update_multi_tracks(self, detections: list[dict], now: float) -> None:
        """Associate detections using Motion + IoU + Face-ID Veto (prevents twin-shirt ID swap)."""
        stale = [tid for tid, tr in self.tracks.items() if (now - tr.last_seen) > 1.2]
        for tid in stale:
            del self.tracks[tid]
        for tr in self.tracks.values():
            tr.matched_this_frame = False

        unmatched_tracks = set(self.tracks.keys())
        unmatched_dets = set(range(len(detections)))
        face_veto_th = float(self.get_parameter('face_veto_thresh').value)

        pairs = []
        for tid in unmatched_tracks:
            tr = self.tracks[tid]
            pred_3d, pred_box = tr.predict_pos_and_box(now)
            pred_cx = 0.5 * float(pred_box[0] + pred_box[2])
            pred_cy = 0.5 * float(pred_box[1] + pred_box[3])

            for di in unmatched_dets:
                det = detections[di]
                # Nếu cả track cũ lẫn detection mới đều thấy mặt mà khác mặt -> CẤM ghép ID!
                face_cost = 0.0
                if tr.face_vec is not None and det['face_vec'] is not None:
                    f_sim = float(np.dot(tr.face_vec, det['face_vec']))
                    if f_sim < face_veto_th:
                        continue
                    face_cost = -0.18 * f_sim

                # Nếu đây là track đang khóa của chủ nhân -> dùng Face Veto chống tráo ID
                if (
                    self.gallery.active
                    and tid == self.gallery.locked_track_id
                    and det['face_vec'] is not None
                ):
                    gf_sim = self.gallery.compute_face_similarity(det['face_vec'])
                    if gf_sim is not None and gf_sim < face_veto_th:
                        continue

                dist_3d = float(np.linalg.norm(pred_3d - det['pos_3d']))
                iou = box_iou(pred_box, det['box'])
                dcx = 0.5 * float(det['box'][0] + det['box'][2])
                dcy = 0.5 * float(det['box'][1] + det['box'][3])
                px_jump = math.hypot(dcx - pred_cx, dcy - pred_cy) / 640.0

                reid_sim = float(np.dot(tr.reid_vec, det['reid_vec']))
                head_sim = float(np.dot(tr.head_vec, det['head_vec']))

                if (dist_3d < 0.70 and px_jump < 0.25) or iou > 0.25:
                    # Ưu tiên mạnh vị trí quán tính 2D/3D + Đầu/Mặt thay vì chỉ dựa vào màu áo!
                    cost = (
                        0.35 * min(1.2, dist_3d)
                        + 0.30 * (1.0 - iou)
                        + 0.20 * px_jump
                        + 0.08 * (1.0 - head_sim)
                        + 0.07 * (1.0 - reid_sim)
                        + face_cost
                    )
                    if cost < 0.65:
                        pairs.append((cost, tid, di))

        pairs.sort(key=lambda x: x[0])
        for _, tid, di in pairs:
            if tid in unmatched_tracks and di in unmatched_dets:
                self.tracks[tid].update(detections[di], now)
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(di)

        for di in sorted(unmatched_dets):
            tid = self.next_track_id
            self.next_track_id += 1
            self.tracks[tid] = PersonTrack(tid, detections[di], now)

    def _lock_track_by_id(self, tid: int) -> None:
        """Lock TargetPersonGallery onto an active track ID."""
        now = time.monotonic()
        if tid in self.tracks:
            tr = self.tracks[tid]
            self.gallery.lock_onto(tr, now)
            has_face = 'YES' if self.gallery.face_views else 'LEARNING...'
            self.get_logger().info(
                f'LOCKED onto Person #{tid} at Z={tr.pos[2]:.2f}m (FaceID={has_face})'
            )

    def _handle_user_selection(self, now: float) -> None:
        """Process mouse clicks or unlock requests against visible tracks."""
        if self.pending_unlock:
            self.pending_unlock = False
            if self.gallery.active:
                self.get_logger().info('Target UNLOCKED by user. Robot stopping.')
            self.gallery.clear()

        if self.pending_click is not None:
            px, py = self.pending_click
            self.pending_click = None
            visible = [tr for tr in self.tracks.values() if tr.matched_this_frame]
            best_tid = None
            best_dist = 1e9
            for tr in visible:
                x1, y1, x2, y2 = tr.box
                if x1 <= px <= x2 and y1 <= py <= y2:
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    d = math.hypot(px - cx, py - cy)
                    if d < best_dist:
                        best_dist = d
                        best_tid = tr.id
            if best_tid is not None:
                self._lock_track_by_id(best_tid)

    def _resolve_locked_target(self, now: float) -> PersonTrack | None:
        """Maintain strict ownership on locked track; use Face Veto + Ambiguity Guard on re-ID."""
        if not self.gallery.active:
            return None

        visible = [tr for tr in self.tracks.values() if tr.matched_this_frame]
        if not visible:
            return None

        keep_th = float(self.get_parameter('keep_lock_sim_thresh').value)
        reacq_th = float(self.get_parameter('reacquire_sim_thresh').value)
        face_veto_th = float(self.get_parameter('face_veto_thresh').value)
        dt_lost = now - self.gallery.last_seen_time

        # BƯỚC 1: KHÓA CHẶT TRACK HIỆN TẠI (Không bao giờ tự nhảy sang người đứng cạnh!)
        if self.gallery.locked_track_id in self.tracks:
            cur_tr = self.tracks[self.gallery.locked_track_id]
            if cur_tr.matched_this_frame and dt_lost < 0.65:
                fused, vetoed, _ = self.gallery.evaluate_candidate(cur_tr, face_veto_th)
                pred_3d = self.gallery.last_pos_3d + self.gallery.last_vel_3d * min(0.4, dt_lost)
                jump_3d = float(np.linalg.norm(cur_tr.pos - pred_3d))
                if not vetoed and fused >= keep_th and jump_3d < 0.80:
                    self._commit_locked_state(cur_tr, visible, fused, dt_lost, now)
                    return cur_tr

        # BƯỚC 2: MỤC TIÊU ĐÃ MẤT DẤU -> TÌM LẠI CÓ BẢO VỆ CHỐNG ĐỒNG PHỤC (AMBIGUITY GUARD)
        candidates = []
        similar_clothes_count = 0
        for tr in visible:
            body_sim = self.gallery.compute_body_similarity(
                tr.reid_vec, tr.color_vec, tr.head_vec
            )
            if body_sim >= 0.68:
                similar_clothes_count += 1
            fused, vetoed, face_sim = self.gallery.evaluate_candidate(tr, face_veto_th)
            if vetoed:
                continue
            candidates.append((fused, face_sim, body_sim, tr))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_fused, best_face_sim, _, best_tr = candidates[0]

        # Nếu có >= 2 người mặc quần áo giống nhau trong khung hình:
        # BẮT BUỘC phải xác thực bằng Khuôn mặt (face_sim >= 0.45) hoặc khớp sát vị trí vừa khuất!
        if similar_clothes_count >= 2:
            near_recent = (
                self.gallery.last_pos_3d is not None
                and dt_lost < 0.75
                and float(np.linalg.norm(best_tr.pos - self.gallery.last_pos_3d)) < 0.40
            )
            face_verified = best_face_sim is not None and best_face_sim >= 0.45
            if not (face_verified or near_recent):
                return None

        # Khi có >= 2 ứng viên điểm sát nhau (< 0.08), bắt buộc phải xác thực bằng Khuôn mặt!
        if len(candidates) >= 2 and (best_fused - candidates[1][0]) < 0.08:
            if best_face_sim is None or best_face_sim < 0.45:
                return None

        if best_fused < reacq_th and (best_face_sim is None or best_face_sim < 0.50):
            return None

        if best_tr.id != self.gallery.locked_track_id:
            f_str = f'{best_face_sim:.2f}' if best_face_sim is not None else 'N/A'
            self.get_logger().info(
                f'Re-ID RE-ACQUIRED target on Track #{best_tr.id} '
                f'(score={best_fused:.2f}, face={f_str})'
            )
        self._commit_locked_state(best_tr, visible, best_fused, dt_lost, now)
        return best_tr

    def _commit_locked_state(
        self,
        best_track: PersonTrack,
        visible: list[PersonTrack],
        score: float,
        dt_lost: float,
        now: float,
    ) -> None:
        """Update gallery trajectory and safely learn new face/body views when isolated."""
        self.gallery.locked_track_id = best_track.id
        if self.gallery.last_pos_3d is not None and 0.01 < dt_lost < 0.6:
            inst_v = (best_track.pos - self.gallery.last_pos_3d) / dt_lost
            self.gallery.last_vel_3d = 0.6 * self.gallery.last_vel_3d + 0.4 * inst_v
        self.gallery.last_pos_3d = best_track.pos.copy()
        self.gallery.last_box = best_track.box.copy()
        self.gallery.last_seen_time = now
        self.gallery.last_similarity = score

        isolated = all(
            box_iou(best_track.box, other.box) < 0.06
            for other in visible
            if other.id != best_track.id
        )
        self.gallery.maybe_learn_view(best_track, isolated)

    def process_frame(self, bgr_raw: np.ndarray, header) -> None:
        """Execute full detection -> Face+Body Re-ID -> 3D tracking -> target lock loop."""
        now = time.monotonic()
        dt_frame = max(1e-3, now - self.last_frame_ts)
        self.last_frame_ts = now
        inst_fps = 1.0 / dt_frame
        self.fps_ema = inst_fps if self.fps_ema <= 0.0 else (0.85 * self.fps_ema + 0.15 * inst_fps)

        if bgr_raw.shape[1] != 640 or bgr_raw.shape[0] != 480:
            bgr = cv2.resize(bgr_raw, (640, 480))
        else:
            bgr = bgr_raw
        if bool(self.get_parameter('flip_camera_180').value):
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)

        raw_dets = self._detect_people_pose(bgr)
        reid_vecs = self._extract_batch_reid(bgr, raw_dets)

        detections = []
        for idx, (box, conf, kpts) in enumerate(raw_dets):
            pos_3d, torso_px, shoulder_m = self._estimate_3d_torso_and_biometrics(box, kpts)
            if pos_3d is None:
                continue
            color_vec, head_vec = extract_color_and_head_descriptor(bgr, box, kpts)
            face_vec = self._extract_face_embedding(bgr, kpts)
            detections.append({
                'box': box,
                'conf': conf,
                'kpts': kpts,
                'pos_3d': pos_3d,
                'torso_px': torso_px,
                'shoulder_m': shoulder_m,
                'reid_vec': reid_vecs[idx],
                'color_vec': color_vec,
                'head_vec': head_vec,
                'face_vec': face_vec,
            })

        self._update_multi_tracks(detections, now)
        self._handle_user_selection(now)
        locked_track = self._resolve_locked_target(now)

        opt_frame = header.frame_id or self.get_parameter('optical_frame').value
        stamp = header.stamp

        if locked_track is not None:
            pose_msg = PoseStamped()
            pose_msg.header.stamp = stamp
            pose_msg.header.frame_id = opt_frame
            pose_msg.pose.position.x = float(locked_track.pos[0])
            pose_msg.pose.position.y = float(locked_track.pos[1])
            pose_msg.pose.position.z = float(locked_track.pos[2])
            pose_msg.pose.orientation.w = 1.0
            self.target_pub.publish(pose_msg)

            tf_msg = TransformStamped()
            tf_msg.header = pose_msg.header
            tf_msg.child_frame_id = 'locked_person_target'
            tf_msg.transform.translation.x = float(locked_track.pos[0])
            tf_msg.transform.translation.y = float(locked_track.pos[1])
            tf_msg.transform.translation.z = float(locked_track.pos[2])
            tf_msg.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(tf_msg)

        self._render_and_publish_hud(bgr, now, locked_track, stamp, opt_frame)

    def _render_and_publish_hud(
        self,
        bgr: np.ndarray,
        now: float,
        locked_track: PersonTrack | None,
        stamp,
        opt_frame: str,
    ) -> None:
        """Render interactive HUD showing Face-ID Veto status, publish debug topics & markers."""
        vis = bgr.copy()
        visible = sorted(
            [tr for tr in self.tracks.values() if tr.matched_this_frame],
            key=lambda t: t.id,
        )
        face_veto_th = float(self.get_parameter('face_veto_thresh').value)

        markers = MarkerArray()
        clear_m = Marker()
        clear_m.action = Marker.DELETEALL
        markers.markers.append(clear_m)

        for tr in visible:
            is_locked = locked_track is not None and tr.id == locked_track.id
            fused, vetoed, face_sim = self.gallery.evaluate_candidate(tr, face_veto_th)
            x1, y1, x2, y2 = [int(round(v)) for v in tr.box]

            if is_locked:
                color = (30, 40, 255)
                thick = 3
            elif self.gallery.active and vetoed:
                color = (0, 140, 255)  # Cam: Cảnh báo khác khuôn mặt dù mặc áo giống!
                thick = 2
            else:
                color = (80, 220, 60)
                thick = 2

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)

            for a, b in SKELETON_EDGES:
                if tr.kpts[a, 2] > 0.40 and tr.kpts[b, 2] > 0.40:
                    pa = (int(tr.kpts[a, 0]), int(tr.kpts[a, 1]))
                    pb = (int(tr.kpts[b, 0]), int(tr.kpts[b, 1]))
                    cv2.line(vis, pa, pb, (255, 220, 0) if is_locked else (180, 255, 180), 2)

            cv2.circle(vis, tr.torso_px, 5, color, -1)

            sim_pct = int(round(100.0 * fused))
            if is_locked:
                f_tag = f'Face:{int(face_sim * 100)}%' if face_sim is not None else 'BodyTrack'
                label = f'LOCKED #{tr.id} | {tr.pos[2]:.2f}m | {f_tag}'
            elif self.gallery.active and vetoed:
                f_pct = int(round(100.0 * max(0.0, face_sim or 0.0)))
                label = f'ID #{tr.id} | WRONG FACE ({f_pct}%)'
            elif self.gallery.active:
                label = f'ID #{tr.id} | {tr.pos[2]:.2f}m | Sim:{sim_pct}%'
            else:
                has_f = ' [Face OK]' if tr.latest_face_vec is not None else ''
                label = f'Click Lock #{tr.id} | {tr.pos[2]:.2f}m{has_f}'

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(vis, (x1, ly - th - 8), (x1 + tw + 8, ly), color, -1)
            cv2.putText(
                vis, label, (x1 + 4, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2,
            )

            mk = Marker()
            mk.header.stamp = stamp
            mk.header.frame_id = opt_frame
            mk.ns = 'tracked_people'
            mk.id = tr.id
            mk.type = Marker.CYLINDER
            mk.action = Marker.ADD
            mk.pose.position.x = float(tr.pos[0])
            mk.pose.position.y = float(tr.pos[1])
            mk.pose.position.z = float(tr.pos[2])
            mk.pose.orientation.w = 1.0
            mk.scale.x = 0.40
            mk.scale.y = 0.40
            mk.scale.z = 1.50
            mk.color.r = 1.0 if is_locked else 0.2
            mk.color.g = 0.15 if is_locked else 0.85
            mk.color.b = 0.15 if is_locked else 0.3
            mk.color.a = 0.80
            markers.markers.append(mk)

        cv2.rectangle(vis, (0, 0), (640, 34), (22, 22, 22), -1)
        f_cnt = len(self.gallery.face_views)
        b_cnt = len(self.gallery.reid_views)
        if not self.gallery.active:
            status_txt = (
                f'IDLE ({len(visible)} people) - Left-Click person to LOCK | '
                f'{self.fps_ema:.1f} FPS'
            )
            bar_col = (120, 235, 120)
        elif locked_track is not None:
            status_txt = (
                f'FOLLOWING #{locked_track.id} (Z={locked_track.pos[2]:.2f}m) | '
                f'FaceID:{f_cnt}/6 Body:{b_cnt}/12 | {self.fps_ema:.1f} FPS'
            )
            bar_col = (80, 180, 255)
        else:
            status_txt = (
                f'SEARCHING... (FaceID:{f_cnt}/6 Body:{b_cnt}/12) | '
                f'Right-Click/U cancel | {self.fps_ema:.1f} FPS'
            )
            bar_col = (0, 190, 255)

        cv2.putText(vis, status_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bar_col, 2)

        st_msg = String()
        st_msg.data = status_txt
        self.status_pub.publish(st_msg)
        self.marker_pub.publish(markers)

        out_img = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        out_img.header.stamp = stamp
        out_img.header.frame_id = opt_frame
        self.debug_pub.publish(out_img)

        if self.show_gui:
            if not self.gui_initialized:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, 800, 600)
                cv2.setMouseCallback(self.window_name, self._on_mouse)
                self.gui_initialized = True
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('u'), ord('U'), 27):
                self.pending_unlock = True
            elif key in (ord('c'), ord('C'), 32):
                self.pending_click = (320, 240)
            elif ord('1') <= key <= ord('9'):
                self._lock_track_by_id(key - ord('0'))


def main(args=None) -> None:
    """Entry point for the AI Person Tracker with SFace Identity Veto."""
    rclpy.init(args=args)
    node = AstraPersonTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cap is not None:
            node.cap.release()
        if node.gui_initialized:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
