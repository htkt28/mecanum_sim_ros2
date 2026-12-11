#!/usr/bin/env python3
"""Autonomous Frontier-Based Explorer & Auto Map Saver with Manual 2D Goal Pose Override."""

import math
import os
import time
from typing import List, Optional, Tuple

from action_msgs.srv import CancelGoal
import cv2
from geometry_msgs.msg import PointStamped, PoseStamped, Quaternion
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def yaw_to_quat(yaw: float) -> Quaternion:
    """Convert planar yaw angle (radians) into a ROS Quaternion."""
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


def quat_to_yaw(q: Quaternion) -> float:
    """Extract planar yaw angle (radians) from a ROS Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class FrontierAutoExplorer(Node):
    """Explore unknown space via Nav2 MPPI Omni, allow manual Goal Pose, and auto-save map."""

    def __init__(self) -> None:
        """Initialize ROS 2 subscribers, Nav2 action client, TF buffer, and timers."""
        super().__init__('frontier_auto_explorer')

        default_prefix = os.path.expanduser('~/mecanum_sim_ws/maps/auto_explored_map')
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('robot_base_frame', 'base_link')
        self.declare_parameter('save_map_prefix', default_prefix)
        self.declare_parameter('auto_save_interval_sec', 15.0)
        self.declare_parameter('planner_period_sec', 2.0)
        self.declare_parameter('min_frontier_cluster_cells', 10)
        self.declare_parameter('min_obstacle_clearance_m', 0.32)
        self.declare_parameter('goal_obstacle_clearance_m', 0.36)
        self.declare_parameter('goal_timeout_sec', 35.0)
        self.declare_parameter('blacklist_radius_m', 0.50)
        self.declare_parameter('blacklist_ttl_sec', 50.0)
        self.declare_parameter('manual_hold_after_reach_sec', 6.0)
        self.declare_parameter('manual_override_timeout_sec', 50.0)
        self.declare_parameter('pause_after_manual_goal', False)
        self.declare_parameter('start_paused', False)
        self.declare_parameter('info_gain_weight', 0.35)
        self.declare_parameter('distance_weight', 1.00)
        self.declare_parameter('heading_weight', 0.35)

        self.map_topic = self.get_parameter('map_topic').value
        self.global_frame = self.get_parameter('global_frame').value
        self.robot_frame = self.get_parameter('robot_base_frame').value
        self.save_prefix = os.path.expanduser(str(self.get_parameter('save_map_prefix').value))
        self.save_interval = float(self.get_parameter('auto_save_interval_sec').value)
        self.plan_period = float(self.get_parameter('planner_period_sec').value)
        self.min_cluster_cells = int(self.get_parameter('min_frontier_cluster_cells').value)
        self.min_clearance_m = float(self.get_parameter('min_obstacle_clearance_m').value)
        self.goal_clearance_m = float(self.get_parameter('goal_obstacle_clearance_m').value)
        self.goal_timeout_sec = float(self.get_parameter('goal_timeout_sec').value)
        self.blacklist_radius = float(self.get_parameter('blacklist_radius_m').value)
        self.blacklist_ttl = float(self.get_parameter('blacklist_ttl_sec').value)
        self.manual_hold_sec = float(self.get_parameter('manual_hold_after_reach_sec').value)
        self.manual_timeout_sec = float(self.get_parameter('manual_override_timeout_sec').value)
        self.pause_after_manual = bool(self.get_parameter('pause_after_manual_goal').value)
        self.w_info = float(self.get_parameter('info_gain_weight').value)
        self.w_dist = float(self.get_parameter('distance_weight').value)
        self.w_head = float(self.get_parameter('heading_weight').value)

        self._boot_wall = time.monotonic()
        self._paused = bool(self.get_parameter('start_paused').value)
        self._completed = False
        self._zero_frontier_streak = 0
        self._dispatched_any_goal = False

        self._latest_map: Optional[OccupancyGrid] = None
        self._map_dirty = False
        self._last_saved_signature: Optional[Tuple[int, int, int, int]] = None
        self._save_count = 0
        self._last_save_wall = time.monotonic()

        # Active Frontier Nav2 goal tracking
        self._nav_active = False
        self._goal_handle = None
        self._active_goal_xy: Optional[Tuple[float, float]] = None
        self._active_goal_sent_wall = 0.0
        self._last_progress_xy: Optional[Tuple[float, float]] = None
        self._last_progress_wall = 0.0

        # Blacklist of (x, y, expire_wall_time)
        self._blacklist: List[Tuple[float, float, float]] = []

        # Manual 2D Goal Pose override state
        self._manual_override = False
        self._manual_goal_pose: Optional[PoseStamped] = None
        self._manual_start_wall = 0.0
        self._manual_reached_wall: Optional[float] = None
        self._manual_fallback_dispatched = False
        self._manual_pose_at_click: Optional[Tuple[float, float]] = None

        # Autonomous Box Arm Picker coordination & Nav2 self-healing state
        self._picker_state = 'SEARCHING'
        self._picker_busy = False
        self._picker_resume_after = 0.0
        self._picker_cmd_grace_until = 0.0
        self._last_completed_free_cells = -9999
        self._nav2_active_ok = False
        self._last_nav2_probe_wall = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.map_sub = self.create_subscription(
            OccupancyGrid, self.map_topic, self._on_map, map_qos
        )
        self.goal_pose_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self._on_manual_goal_pose, 10
        )
        self.clicked_pt_sub = self.create_subscription(
            PointStamped, '/clicked_point', self._on_clicked_point, 10
        )
        self.picker_cmd_sub = self.create_subscription(
            String, '/box_arm_picker/cmd', self._on_picker_cmd, 10
        )
        self.picker_state_sub = self.create_subscription(
            String, '/box_arm_picker/state', self._on_picker_state, 10
        )
        self.marker_pub = self.create_publisher(MarkerArray, '/frontier_markers', 10)
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.cancel_all_client = self.create_client(
            CancelGoal, '/navigate_to_pose/_action/cancel_goal'
        )
        self.nav_active_client = self.create_client(
            Trigger, '/lifecycle_manager_navigation/is_active'
        )
        self.nav_manage_client = self.create_client(
            ManageLifecycleNodes, '/lifecycle_manager_navigation/manage_nodes'
        )

        self.plan_timer = self.create_timer(self.plan_period, self._tick_explore)
        if self.save_interval > 0.0:
            self.save_timer = self.create_timer(2.0, self._tick_autosave)

        self.get_logger().info(
            f'[Auto-Explore] San sang! Tu dong luu ban do tai: {self.save_prefix}.{{yaml,pgm}} '
            f'(moi {self.save_interval:.0f}s khi ban do mo rong) | Click "2D Goal Pose" bat cu '
            'luc nao de dieu khien thu cong | Click "Publish Point" de Tam dung / Tiep tuc.'
        )

    # ------------------------------------------------------------------
    # Callbacks: Map, Manual 2D Goal Pose, Publish Point Toggle
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_map_signature(msg: OccupancyGrid) -> Tuple[int, int, int, int]:
        arr = np.asarray(msg.data, dtype=np.int16)
        free_cnt = int(np.count_nonzero((arr >= 0) & (arr <= 25)))
        obs_cnt = int(np.count_nonzero(arr >= 65))
        return (int(msg.info.width), int(msg.info.height), free_cnt, obs_cnt)

    def _on_map(self, msg: OccupancyGrid) -> None:
        self._latest_map = msg
        sig = self._compute_map_signature(msg)
        if self._last_saved_signature is None:
            self._map_dirty = True
        else:
            w0, h0, f0, o0 = self._last_saved_signature
            if sig[0] != w0 or sig[1] != h0 or abs(sig[2] - f0) >= 20 or abs(sig[3] - o0) >= 10:
                self._map_dirty = True

    def _on_manual_goal_pose(self, msg: PoseStamped) -> None:
        """Yield immediately whenever user clicks 2D Goal Pose on RViz2."""
        now = time.monotonic()
        gx = msg.pose.position.x
        gy = msg.pose.position.y
        self._manual_override = True
        self._manual_goal_pose = msg
        self._manual_start_wall = now
        self._manual_reached_wall = None
        self._manual_fallback_dispatched = False
        pose = self._get_robot_pose()
        self._manual_pose_at_click = (pose[0], pose[1]) if pose is not None else None

        # Clear autonomous frontier state (bt_navigator preempts /navigate_to_pose via /goal_pose)
        self._nav_active = False
        self._goal_handle = None
        self._active_goal_xy = None
        self._completed = False
        self._zero_frontier_streak = 0
        if not self._nav2_active_ok:
            self._maybe_wake_nav2(force=True)

        rx, ry = (pose[0], pose[1]) if pose is not None else (gx, gy)
        self._publish_markers(
            rx, ry, [], (gx, gy), status_text='[MANUAL GOAL] Dang di toi 2D Goal Pose'
        )
        self.get_logger().info(
            f'[Manual 2D Goal Pose] Nhan diem chi dinh thu cong ({gx:.2f}, {gy:.2f})! '
            'Tam nhuong quyen uu tien cho Goal Pose cua ban...'
        )

    def _on_clicked_point(self, _msg: PointStamped) -> None:
        """Toggle PAUSE / RESUME autonomous frontier exploration from RViz2 Publish Point tool."""
        self._paused = not self._paused
        pose = self._get_robot_pose()
        rx, ry = (pose[0], pose[1]) if pose is not None else (0.0, 0.0)

        if self._paused:
            self._manual_override = False
            self._manual_goal_pose = None
            self._cancel_all_navigation_goals()
            self._publish_markers(
                rx, ry, [], None, status_text='[PAUSED] San sang nhan 2D Goal Pose thu cong'
            )
            self.get_logger().info(
                '[PAUSE] Da tam dung che do tu dong kham pha! Ban co the tuy y cham 2D Goal Pose. '
                '(Bam Publish Point lan nua de tiep tuc tu kham pha).'
            )
        else:
            self._manual_override = False
            self._completed = False
            self._zero_frontier_streak = 0
            self._publish_markers(
                rx, ry, [], None, status_text='[AUTO-EXPLORE] Dang tiep tuc kham pha...'
            )
            self.get_logger().info('[RESUME] Tiep tuc che do tu dong kham pha Frontier!')

    def _maybe_wake_nav2(self, force: bool = False) -> None:
        """Auto-startup Nav2 lifecycle_manager if it timed out before Pi 5 /odom arrived."""
        now = time.monotonic()
        if self._nav2_active_ok:
            return
        if not force and (
            (now - self._boot_wall) < 5.0 or (now - self._last_nav2_probe_wall) < 6.0
        ):
            return
        if not self.nav_active_client.service_is_ready():
            return
        self._last_nav2_probe_wall = now
        fut = self.nav_active_client.call_async(Trigger.Request())
        fut.add_done_callback(self._on_nav2_is_active)

    def _on_nav2_is_active(self, fut) -> None:
        """Startup Nav2 automatically when /lifecycle_manager_navigation reports inactive."""
        try:
            res = fut.result()
        except Exception:
            return
        if res is None:
            return
        if res.success:
            self._nav2_active_ok = True
            return
        if self.nav_manage_client.service_is_ready():
            req = ManageLifecycleNodes.Request()
            req.command = ManageLifecycleNodes.Request.STARTUP
            self.nav_manage_client.call_async(req)
            self.get_logger().info(
                '[Auto-Heal Nav2] TF odom da san sang -> Tu dong kich hoat lai '
                'bt_navigator & 2D Goal Pose!'
            )

    def _on_picker_state(self, msg: String) -> None:
        """Coordinate seamlessly between autonomous map exploration and automatic box picking."""
        st = msg.data.strip().upper()
        self._picker_state = st
        now = time.monotonic()
        if st in ('APPROACHING', 'GRASPING', 'HOLDING'):
            # Tuyệt đối KHÔNG hủy Manual 2D Goal Pose khi người dùng đã chấm điểm trên RViz2!
            if self._manual_override:
                return
            if not self._picker_busy:
                was_frontier_active = self._nav_active
                self._picker_busy = True
                self._cancel_active_frontier_goal()
                if was_frontier_active:
                    self._cancel_all_navigation_goals()
                self.get_logger().info(
                    f'[Auto-Explore] Camera phat hien hop ({st}) -> '
                    'Tam dung quet Map de xe tien toi gap!'
                )
        elif st == 'YIELD_MANUAL':
            self._picker_busy = False
        elif st == 'SEARCHING':
            if now < self._picker_cmd_grace_until:
                return
            if self._picker_busy:
                self._picker_busy = False
                self._picker_resume_after = now + 1.5
                self._completed = False
                self._zero_frontier_streak = 0
                self.get_logger().info(
                    '[Auto-Explore] Khong con hop truoc cam -> '
                    'Tu dong tiep tuc quet Map tim hop moi!'
                )

    def _on_picker_cmd(self, msg: String) -> None:
        """Yield autonomous exploration immediately if user explicitly clicks GAP [G]."""
        cmd = msg.data.strip().lower()
        if cmd in ('grasp', 'pick', 'g'):
            self._picker_busy = True
            self._picker_state = 'APPROACHING'
            self._picker_cmd_grace_until = time.monotonic() + 2.5
            self._manual_override = False
            self._manual_goal_pose = None
            self._cancel_active_frontier_goal()
            self._cancel_all_navigation_goals()
            pose = self._get_robot_pose()
            rx, ry = (pose[0], pose[1]) if pose is not None else (0.0, 0.0)
            self._publish_markers(
                rx,
                ry,
                [],
                None,
                status_text='[PICKER] Dang tien toi gap hop...',
            )
            self.get_logger().info(
                '[Auto-Explore] Tam dung quet Map de tay may gap hop '
                '(se tu quet tiep khi khong con hop hoac sau khi nha hop [O]).'
            )

    # ------------------------------------------------------------------
    # TF Lookup & Direct Atomic Map Saver (.pgm + .yaml)
    # ------------------------------------------------------------------
    def _get_robot_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame,
                self.robot_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.15),
            )
            rx = tf.transform.translation.x
            ry = tf.transform.translation.y
            ryaw = quat_to_yaw(tf.transform.rotation)
            return rx, ry, ryaw
        except TransformException:
            return None

    def save_current_map(self, reason: str = 'periodic') -> bool:
        """Atomically write Nav2-compatible .pgm + .yaml map files directly from OccupancyGrid."""
        msg = self._latest_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return False

        w = int(msg.info.width)
        h = int(msg.info.height)
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        oyaw = quat_to_yaw(msg.info.origin.orientation)

        grid = np.array(msg.data, dtype=np.int16).reshape((h, w))
        pgm = np.full((h, w), 205, dtype=np.uint8)
        pgm[(grid >= 0) & (grid <= 25)] = 254
        pgm[grid >= 65] = 0
        pgm_flipped = np.flipud(pgm)

        out_dir = os.path.dirname(self.save_prefix)
        base_name = os.path.basename(self.save_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        pgm_path = f'{self.save_prefix}.pgm'
        yaml_path = f'{self.save_prefix}.yaml'
        tmp_pgm = f'{pgm_path}.tmp'
        tmp_yaml = f'{yaml_path}.tmp'

        try:
            with open(tmp_pgm, 'wb') as f_pgm:
                f_pgm.write(f'P5\n{w} {h}\n255\n'.encode('ascii'))
                f_pgm.write(pgm_flipped.tobytes())
            os.replace(tmp_pgm, pgm_path)

            yaml_content = (
                f'image: {base_name}.pgm\n'
                'mode: trinary\n'
                f'resolution: {res:.4f}\n'
                f'origin: [{ox:.4f}, {oy:.4f}, {oyaw:.4f}]\n'
                'negate: 0\n'
                'occupied_thresh: 0.65\n'
                'free_thresh: 0.25\n'
            )
            with open(tmp_yaml, 'w', encoding='utf-8') as f_yaml:
                f_yaml.write(yaml_content)
            os.replace(tmp_yaml, yaml_path)

            self._last_saved_signature = self._compute_map_signature(msg)
            self._map_dirty = False
            self._last_save_wall = time.monotonic()
            self._save_count += 1
            self.get_logger().info(
                f'[Auto-Save #{self._save_count} | {reason}] Da luu ban do ({w}x{h} px, '
                f'res={res:.2f}m) -> {yaml_path}'
            )
            return True
        except OSError as exc:
            self.get_logger().error(f'Loi khi luu ban do {yaml_path}: {exc}')
            return False

    def _tick_autosave(self) -> None:
        if not self._map_dirty or self._latest_map is None:
            return
        if time.monotonic() - self._last_save_wall >= self.save_interval:
            self.save_current_map(reason='auto_timer')

    # ------------------------------------------------------------------
    # Spoke-Filtered Frontier Detection, Reachability & Utility Scoring
    # ------------------------------------------------------------------
    @staticmethod
    def _preprocess_masks(
        grid: np.ndarray, res: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Close radial LiDAR beam-spoke gaps and isolate contiguous unknown regions."""
        free_u8 = ((grid >= 0) & (grid <= 25)).astype(np.uint8)
        obs_u8 = (grid >= 50).astype(np.uint8)
        unk_u8 = (grid == -1).astype(np.uint8)

        # Close 1-2 cell radial LiDAR ray gaps (~18cm kernel) while preserving obstacles strictly
        close_px = max(3, int(round(0.18 / res)) | 1)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        closed_free = cv2.morphologyEx(free_u8, cv2.MORPH_CLOSE, k_close)
        closed_free[obs_u8 > 0] = 0

        # Retain contiguous unknown pockets (>= 18cm wide core) and discard thin spoke artifacts
        erode_px = max(3, int(round(0.18 / res)) | 1)
        dilate_px = erode_px + 2
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        raw_unk = unk_u8 & (closed_free == 0)
        true_unk = cv2.dilate(cv2.erode(raw_unk, k_erode), k_dilate)
        return closed_free, obs_u8, true_unk

    def _extract_frontiers(
        self, msg: OccupancyGrid, rx: float, ry: float, ryaw: float
    ) -> List[Tuple[float, float, int, float]]:
        """Return sorted list of (goal_x, goal_y, cluster_size, score) reachable frontiers."""
        w = int(msg.info.width)
        h = int(msg.info.height)
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)

        grid = np.array(msg.data, dtype=np.int16).reshape((h, w))
        closed_free, obs_u8, true_unk = self._preprocess_masks(grid, res)
        free_bool = closed_free > 0

        # Euclidean distance (meters) from every cell to nearest obstacle
        non_obs_u8 = np.where(obs_u8 > 0, 0, 1).astype(np.uint8)
        obs_dist_m = cv2.distanceTransform(non_obs_u8, cv2.DIST_L2, 5) * res

        # Connected safe-free space containing the robot so unreachable islands are ignored
        trav_clear = max(0.24, self.min_clearance_m - 0.08)
        trav_mask = (free_bool & (obs_dist_m >= trav_clear)).astype(np.uint8)
        rcx = int((rx - ox) / res)
        rcy = int((ry - oy) / res)
        if 0 <= rcx < w and 0 <= rcy < h:
            cv2.circle(trav_mask, (rcx, rcy), max(2, int(0.18 / res)), 1, -1)
            _, cc_trav = cv2.connectedComponents(trav_mask, connectivity=8)
            robot_cc = int(cc_trav[rcy, rcx])
            reachable_free = cc_trav == robot_cc
        else:
            reachable_free = free_bool

        adj_unknown = cv2.dilate(true_unk, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        yy, xx = np.indices((h, w))
        dist_from_robot = np.hypot(ox + (xx + 0.5) * res - rx, oy + (yy + 0.5) * res - ry)

        frontier_mask = (
            free_bool
            & reachable_free
            & adj_unknown
            & (obs_dist_m >= self.min_clearance_m)
            & (dist_from_robot >= 0.35)
        ).astype(np.uint8)

        # Subdivide wide frontier arcs into 1.5m spatial bins to prevent centroid collapse
        bin_cells = max(12, int(1.50 / res))
        frontier_mask[::bin_cells, :] = 0
        frontier_mask[:, ::bin_cells] = 0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            frontier_mask, connectivity=8
        )
        now = time.monotonic()
        self._blacklist = [(bx, by, exp) for (bx, by, exp) in self._blacklist if exp > now]

        candidates: List[Tuple[float, float, int, float]] = []
        search_rad_cells = max(3, int(0.55 / res))
        raw_free_bool = (grid >= 0) & (grid <= 25)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < self.min_cluster_cells:
                continue

            ys, xs = np.where(labels == lbl)
            mx = float(np.mean(xs))
            my = float(np.mean(ys))
            med_idx = int(np.argmin((xs - mx) ** 2 + (ys - my) ** 2))
            fx_cell = int(xs[med_idx])
            fy_cell = int(ys[med_idx])

            # Snap goal slightly inward to highest-clearance genuinely-free cell near medoid
            x0 = max(0, fx_cell - search_rad_cells)
            x1 = min(w, fx_cell + search_rad_cells + 1)
            y0 = max(0, fy_cell - search_rad_cells)
            y1 = min(h, fy_cell + search_rad_cells + 1)

            sub_free = reachable_free[y0:y1, x0:x1] & (
                raw_free_bool[y0:y1, x0:x1] | free_bool[y0:y1, x0:x1]
            )
            sub_clear = obs_dist_m[y0:y1, x0:x1]
            valid_sub = sub_free & (sub_clear >= self.goal_clearance_m)
            if not np.any(valid_sub):
                valid_sub = sub_free & (sub_clear >= self.min_clearance_m)
            if not np.any(valid_sub):
                continue

            vy, vx = np.where(valid_sub)
            dist_cells = np.hypot((vx + x0) - fx_cell, (vy + y0) - fy_cell) * res
            sub_scores = sub_clear[vy, vx] - 0.6 * np.abs(dist_cells - 0.20)
            best_i = int(np.argmax(sub_scores))
            gx_cell = int(vx[best_i] + x0)
            gy_cell = int(vy[best_i] + y0)

            gx = ox + (gx_cell + 0.5) * res
            gy = oy + (gy_cell + 0.5) * res

            dist_robot = math.hypot(gx - rx, gy - ry)
            if dist_robot < 0.32:
                continue

            if any(
                math.hypot(gx - bx, gy - by) < self.blacklist_radius
                for (bx, by, _) in self._blacklist
            ):
                continue

            heading_to_goal = math.atan2(gy - ry, gx - rx)
            heading_align = math.cos(heading_to_goal - ryaw)
            utility = (
                self.w_info * math.sqrt(float(area))
                - self.w_dist * dist_robot
                + self.w_head * heading_align
            )
            candidates.append((gx, gy, area, utility))

        candidates.sort(key=lambda item: item[3], reverse=True)
        return candidates

    def _is_area_still_unexplored(self, gx: float, gy: float, radius_m: float = 0.70) -> bool:
        """Check if contiguous unknown cells still remain near the active frontier goal."""
        msg = self._latest_map
        if msg is None:
            return True
        w = int(msg.info.width)
        h = int(msg.info.height)
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        cx = int((gx - ox) / res)
        cy = int((gy - oy) / res)
        rad = max(3, int(radius_m / res))
        x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
        if x0 >= x1 or y0 >= y1:
            return False
        grid = np.array(msg.data, dtype=np.int16).reshape((h, w))
        _, _, true_unk = self._preprocess_masks(grid, res)
        patch = true_unk[y0:y1, x0:x1]
        return int(np.count_nonzero(patch)) >= max(6, self.min_cluster_cells // 2)

    # ------------------------------------------------------------------
    # Nav2 Action Client & Main Exploration Loop
    # ------------------------------------------------------------------
    def _send_nav_goal(
        self, gx: float, gy: float, yaw: float, is_manual_fallback: bool = False
    ) -> None:
        if not self.nav_client.wait_for_server(timeout_sec=0.5):
            self.get_logger().warn('Dang doi Nav2 action server /navigate_to_pose khoi dong...')
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = self.global_frame
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = gx
        goal_msg.pose.pose.position.y = gy
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation = yaw_to_quat(yaw)

        if not is_manual_fallback:
            now = time.monotonic()
            self._dispatched_any_goal = True
            self._nav_active = True
            self._active_goal_xy = (gx, gy)
            self._active_goal_sent_wall = now
            pose = self._get_robot_pose()
            self._last_progress_xy = (pose[0], pose[1]) if pose else (gx, gy)
            self._last_progress_wall = now

        future = self.nav_client.send_goal_async(goal_msg)
        if not is_manual_fallback:
            future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future) -> None:
        if self._manual_override or self._paused:
            return
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            if self._active_goal_xy is not None:
                gx, gy = self._active_goal_xy
                self._blacklist.append((gx, gy, time.monotonic() + self.blacklist_ttl))
            self._nav_active = False
            self._active_goal_xy = None
            return
        self._goal_handle = goal_handle
        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(self._on_goal_result)

    def _on_goal_result(self, future) -> None:
        if self._manual_override or self._paused:
            return
        try:
            status = future.result().status
        except Exception:
            status = 6
        if status == 6 and self._active_goal_xy is not None:
            gx, gy = self._active_goal_xy
            self._blacklist.append((gx, gy, time.monotonic() + self.blacklist_ttl))
            self.get_logger().info(
                f'[Auto-Explore] Bo qua bien kho ({gx:.2f}, {gy:.2f}), chon bien tiep theo...'
            )
        self._nav_active = False
        self._goal_handle = None
        self._active_goal_xy = None

    def _cancel_active_frontier_goal(self) -> None:
        if self._goal_handle is not None:
            try:
                self._goal_handle.cancel_goal_async()
            except Exception:
                pass
        self._goal_handle = None
        self._nav_active = False
        self._active_goal_xy = None

    def _cancel_all_navigation_goals(self) -> None:
        """Cancel both autonomous frontier goals and any active bt_navigator goals on PAUSE."""
        self._cancel_active_frontier_goal()
        if self.cancel_all_client.service_is_ready():
            req = CancelGoal.Request()
            self.cancel_all_client.call_async(req)

    def _handle_manual_override(self, rx: float, ry: float) -> bool:
        """Return True while manual 2D Goal Pose override is still active."""
        if not self._manual_override or self._manual_goal_pose is None:
            return False

        now = time.monotonic()
        gx = self._manual_goal_pose.pose.position.x
        gy = self._manual_goal_pose.pose.position.y
        gyaw = quat_to_yaw(self._manual_goal_pose.pose.orientation)
        dist = math.hypot(gx - rx, gy - ry)

        # Fallback: chỉ gửi dự phòng nếu Nav2 chưa kịp active (tránh gửi trùng preempt goal!)
        moved_from_click = (
            math.hypot(rx - self._manual_pose_at_click[0], ry - self._manual_pose_at_click[1])
            if self._manual_pose_at_click is not None
            else 1.0
        )
        if (
            not self._manual_fallback_dispatched
            and not self._nav2_active_ok
            and (now - self._manual_start_wall) > 4.5
            and dist > 0.25
            and moved_from_click < 0.02
        ):
            self._manual_fallback_dispatched = True
            self._send_nav_goal(gx, gy, gyaw, is_manual_fallback=True)

        if dist <= 0.25:
            if self._manual_reached_wall is None:
                self._manual_reached_wall = now
                self.save_current_map(reason='manual_goal_reached')
                if self.pause_after_manual or self._paused:
                    self._paused = True
                    self._manual_override = False
                    self._manual_goal_pose = None
                    self.get_logger().info(
                        '[Manual Goal] Da toi diem chi dinh! Dang giu che do TAM DUNG '
                        '(Bam Publish Point neu muon tiep tuc tu kham pha).'
                    )
                    return False
                self.get_logger().info(
                    f'[Manual Goal] Da toi ({gx:.2f}, {gy:.2f})! Doi {self.manual_hold_sec:.0f}s '
                    'roi tiep tuc tu kham pha cac vung chua quet...'
                )
            elif (now - self._manual_reached_wall) >= self.manual_hold_sec:
                self._manual_override = False
                self._manual_goal_pose = None
                return False
        elif (now - self._manual_start_wall) >= self.manual_timeout_sec:
            self.get_logger().info(
                '[Manual Goal] Het thoi gian cho manual goal, quay lai che do truoc do.'
            )
            self._manual_override = False
            self._manual_goal_pose = None
            return False

        self._publish_markers(
            rx, ry, [], (gx, gy), status_text='[MANUAL GOAL] Dang di toi 2D Goal Pose'
        )
        return True

    def _tick_explore(self) -> None:
        if self._latest_map is None:
            return
        pose = self._get_robot_pose()
        if pose is None:
            return
        rx, ry, ryaw = pose

        # 0. Auto-heal Nav2 lifecycle if Pi 5 /odom came up after Laptop launch
        self._maybe_wake_nav2()

        # 1. Respect Manual 2D Goal Pose override immediately
        if self._handle_manual_override(rx, ry):
            return

        # 2. Respect Manual PAUSE toggle
        if self._paused:
            self._publish_markers(
                rx, ry, [], None, status_text='[PAUSED] San sang nhan 2D Goal Pose thu cong'
            )
            return

        # 2b. Yield autonomously while Box Arm Picker is approaching/grasping/holding a box
        if self._picker_busy or time.monotonic() < self._picker_resume_after:
            if self._picker_state == 'HOLDING':
                st_txt = '[DA GAP HOP] Bam [O] nha hop de quet tiep hoac cham 2D Goal Pose'
            else:
                st_txt = '[PICKER] Camera thay hop -> Dang tiep can & gap hop...'
            self._publish_markers(rx, ry, [], None, status_text=st_txt)
            return

        # Wait until Nav2 NavigateToPose action server is ready before planning frontiers
        if not self.nav_client.server_is_ready():
            self._publish_markers(
                rx, ry, [], None, status_text='[AUTO-EXPLORE] Dang doi Nav2 khoi dong...'
            )
            return

        frontiers = self._extract_frontiers(self._latest_map, rx, ry, ryaw)

        # 3. Monitor active autonomous frontier goal
        if self._nav_active and self._active_goal_xy is not None:
            gx, gy = self._active_goal_xy
            now = time.monotonic()

            if self._last_progress_xy is not None:
                moved_step = math.hypot(
                    rx - self._last_progress_xy[0], ry - self._last_progress_xy[1]
                )
                if moved_step >= 0.12:
                    self._last_progress_xy = (rx, ry)
                    self._last_progress_wall = now

            if not self._is_area_still_unexplored(gx, gy) and math.hypot(gx - rx, gy - ry) < 1.2:
                self._nav_active = False
                self._active_goal_xy = None
            elif (now - self._active_goal_sent_wall) > self.goal_timeout_sec or (
                (now - self._last_progress_wall) > 14.0
            ):
                self.get_logger().info(
                    f'[Auto-Explore] Het gio / ket tai ({gx:.2f}, {gy:.2f}), chuyen sang bien moi!'
                )
                self._blacklist.append((gx, gy, now + self.blacklist_ttl))
                self._cancel_active_frontier_goal()
            else:
                status_str = (
                    f'[AUTO-EXPLORE] Con {len(frontiers)} vung bien | Luu #{self._save_count}'
                )
                self._publish_markers(rx, ry, frontiers, (gx, gy), status_text=status_str)
                return

        # 4. Select & dispatch next best frontier (or declare completion after warmup)
        if not frontiers:
            if (time.monotonic() - self._boot_wall) < 8.0 and not self._dispatched_any_goal:
                return
            self._zero_frontier_streak += 1
            if self._zero_frontier_streak >= 6 and not self._completed:
                self._completed = True
                sig = self._compute_map_signature(self._latest_map)
                free_cells = sig[2]
                if free_cells - self._last_completed_free_cells >= 150:
                    self._last_completed_free_cells = free_cells
                    self.save_current_map(reason='exploration_complete')
                    self.get_logger().info(
                        '================================================================\n'
                        f'[HOAN TAT KHAM PHA 100%] Da quet kin phong va tu dong luu ban do:\n'
                        f'  -> {self.save_prefix}.yaml\n'
                        f'  -> {self.save_prefix}.pgm\n'
                        'Ban van co the tiep tuc cham "2D Goal Pose" tren RViz2 tuy y!\n'
                        '================================================================'
                    )
            done_name = os.path.basename(self.save_prefix)
            done_txt = f'[HOAN TAT] Da luu {done_name}.yaml | San sang 2D Goal Pose'
            self._publish_markers(rx, ry, [], None, status_text=done_txt)
            return

        self._completed = False
        self._zero_frontier_streak = 0
        best_gx, best_gy, best_cells, _ = frontiers[0]
        goal_yaw = math.atan2(best_gy - ry, best_gx - rx)
        self.get_logger().info(
            f'[Auto-Explore] Chon bien toi uu ({best_gx:.2f}, {best_gy:.2f}) | '
            f'kich thuoc={best_cells} o | cach={math.hypot(best_gx - rx, best_gy - ry):.2f}m '
            f'| con {len(frontiers)} bien'
        )
        self._send_nav_goal(best_gx, best_gy, goal_yaw)
        self._publish_markers(
            rx,
            ry,
            frontiers,
            (best_gx, best_gy),
            status_text=f'[AUTO-EXPLORE] Con {len(frontiers)} vung bien | Luu #{self._save_count}',
        )

    # ------------------------------------------------------------------
    # RViz2 3D Visualization Markers
    # ------------------------------------------------------------------
    def _publish_markers(
        self,
        rx: float,
        ry: float,
        frontiers: List[Tuple[float, float, int, float]],
        active_xy: Optional[Tuple[float, float]],
        status_text: str,
    ) -> None:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        clear_m = Marker()
        clear_m.action = Marker.DELETEALL
        arr.markers.append(clear_m)

        for idx, (fx, fy, cells, _) in enumerate(frontiers[:25]):
            m = Marker()
            m.header.frame_id = self.global_frame
            m.header.stamp = stamp
            m.ns = 'frontier_candidates'
            m.id = idx + 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = fx
            m.pose.position.y = fy
            m.pose.position.z = 0.08
            m.pose.orientation.w = 1.0
            scale = min(0.24, max(0.10, 0.03 * math.sqrt(float(cells))))
            m.scale.x = scale
            m.scale.y = scale
            m.scale.z = scale
            m.color.r = 0.0
            m.color.g = 0.85
            m.color.b = 1.0
            m.color.a = 0.75
            arr.markers.append(m)

        if active_xy is not None:
            t = Marker()
            t.header.frame_id = self.global_frame
            t.header.stamp = stamp
            t.ns = 'active_explore_goal'
            t.id = 100
            t.type = Marker.CYLINDER
            t.action = Marker.ADD
            t.pose.position.x = active_xy[0]
            t.pose.position.y = active_xy[1]
            t.pose.position.z = 0.16
            t.pose.orientation.w = 1.0
            t.scale.x = 0.24
            t.scale.y = 0.24
            t.scale.z = 0.32
            if self._manual_override:
                t.color.r, t.color.g, t.color.b, t.color.a = (1.0, 0.2, 0.9, 0.85)
            else:
                t.color.r, t.color.g, t.color.b, t.color.a = (1.0, 0.82, 0.0, 0.88)
            arr.markers.append(t)

        txt = Marker()
        txt.header.frame_id = self.global_frame
        txt.header.stamp = stamp
        txt.ns = 'explore_status'
        txt.id = 200
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.pose.position.x = rx
        txt.pose.position.y = ry
        txt.pose.position.z = 0.55
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.14
        txt.color.r = 1.0
        txt.color.g = 1.0
        txt.color.b = 1.0
        txt.color.a = 0.95
        txt.text = status_text
        arr.markers.append(txt)

        self.marker_pub.publish(arr)


def main(args=None) -> None:
    """Run FrontierAutoExplorer and guarantee final map save on shutdown."""
    rclpy.init(args=args)
    node = FrontierAutoExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_current_map(reason='shutdown_final')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
