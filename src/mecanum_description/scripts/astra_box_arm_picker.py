#!/usr/bin/env python3
"""Option 3: Custom YOLO11n 3D Box Detector + 4-DOF RRRR Analytical IK & Smooth Arm Picker."""

import fcntl
import glob
import heapq
import math
import os
import struct
import termios
import threading
import time

from action_msgs.msg import GoalStatusArray
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    HistoryPolicy,
    qos_profile_sensor_data,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import (
    CameraInfo,
    CompressedImage,
    Image,
    LaserScan,
    PointCloud2,
    PointField,
)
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


def wrap_angle(angle: float) -> float:
    """Normalize planar angle into [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def slew_limit(
    target: float, prev: float, max_acc: float, max_dec: float, dt: float
) -> float:
    """Limit velocity step with exact zero-crossing split to prevent Mecanum wheel slip."""
    if dt <= 0.0:
        return target
    if prev != 0.0 and (target * prev) < 0.0:
        t_zero = abs(prev) / max(1e-4, max_dec)
        if t_zero >= dt:
            return prev + (-max_dec * dt if prev > 0.0 else max_dec * dt)
        step_acc = max_acc * (dt - t_zero)
        return clamp(target, -step_acc, step_acc)
    rate = max_acc if abs(target) > abs(prev) else max_dec
    step = max(1e-4, rate * dt)
    return prev + clamp(target - prev, -step, step)


def slew_limit_breakaway(
    target: float,
    prev: float,
    min_breakaway: float,
    max_acc: float,
    max_dec: float,
    dt: float,
) -> float:
    """Start directly at breakaway speed, brake crisply at close range, and scale by real dt."""
    if abs(target) < 1e-4:
        if abs(prev) <= min_breakaway + 0.030:
            return 0.0
        return slew_limit(0.0, prev, max_acc, max_dec, dt)
    if prev != 0.0 and (target * prev) < 0.0:
        return 0.0
    floor_v = min(abs(target), min_breakaway)
    if abs(prev) < floor_v:
        return math.copysign(floor_v, target)
    return slew_limit(target, prev, max_acc, max_dec, dt)


def scale_holonomic_wheel_cap(
    vx: float, vy: float, wz: float, max_wheel_v: float, lx_ly: float = 0.275
) -> tuple[float, float, float]:
    """Scale (vx, vy, wz) proportionally so no individual Mecanum wheel exceeds max_wheel_v."""
    peak_w = abs(vx) + abs(vy) + lx_ly * abs(wz)
    if peak_w > max_wheel_v and peak_w > 1e-6:
        sc = max_wheel_v / peak_w
        return vx * sc, vy * sc, wz * sc
    return vx, vy, wz


def sdf_asymmetric_box(
    rx: float,
    ry: float,
    x_rear: float = -0.205,
    x_front: float = 0.305,
    y_right: float = -0.220,
    y_left: float = 0.200,
) -> float:
    """Exact signed distance (m) from obstacle (rx, ry) to asymmetric robot+arm shell (>0 safe)."""
    dx = max(x_rear - rx, 0.0, rx - x_front)
    dy = max(y_right - ry, 0.0, ry - y_left)
    if dx > 0.0 or dy > 0.0:
        return math.hypot(dx, dy)
    return max(x_rear - rx, rx - x_front, y_right - ry, ry - y_left)


def escape_dir_from_obs(
    ox: float,
    oy: float,
    x_rear: float = -0.205,
    x_front: float = 0.305,
    y_right: float = -0.220,
    y_left: float = 0.200,
) -> tuple[float, float]:
    """Return unit vector pointing robot safely AWAY from closest obstacle on asymmetric shell."""
    cx = clamp(ox, x_rear, x_front)
    cy = clamp(oy, y_right, y_left)
    vx = cx - ox
    vy = cy - oy
    n = math.hypot(vx, vy)
    if n > 1e-5:
        return vx / n, vy / n
    # Obstacle lies inside shell: push away from nearest face center
    n2 = math.hypot(ox, oy)
    if n2 > 1e-5:
        return -ox / n2, -oy / n2
    return -1.0, 0.0


def quantize_cardinal_twist(
    vx: float,
    vy: float,
    wz: float,
    prev_axis: str = '',
    lx_ly: float = 0.275,
) -> tuple[float, float, float, str]:
    """Select strictly ONE cardinal motion (Forward/Back vx, Slide vy, or Spin wz)."""
    ex = abs(float(vx))
    ey = abs(float(vy))
    ez = lx_ly * abs(float(wz))
    if max(ex, ey, ez) < 1e-4:
        return 0.0, 0.0, 0.0, ''
    sx = ex * (1.16 if prev_axis == 'vx' else 1.0)
    sy = ey * (1.16 if prev_axis == 'vy' else 1.0)
    sz = ez * (1.22 if prev_axis == 'wz' else (1.35 if abs(wz) >= 0.058 else 1.0))
    if sz >= sx and sz >= sy and abs(wz) >= 1e-4:
        return 0.0, 0.0, float(wz), 'wz'
    if sy >= sx and abs(vy) >= 1e-4:
        return 0.0, float(vy), 0.0, 'vy'
    return float(vx), 0.0, 0.0, 'vx'


def project_safe_twist(
    vx: float,
    vy: float,
    wz: float,
    obs_xy: list[tuple[float, float]],
    gy_hint: float = 0.0,
    max_rev: float = 0.11,
    d_safe: float = 0.025,
    horizons: tuple[float, ...] = (0.18, 0.42, 0.72, 1.05),
) -> tuple[float, float, float, bool]:
    """2D Swept-Polygon Shield using strictly pure 4-cardinal candidates (no diagonal stall)."""
    vx = max(float(vx), -max_rev)
    vy = float(vy)
    wz = float(wz)
    vx, vy, wz, _ = quantize_cardinal_twist(vx, vy, wz)
    if abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(wz) < 1e-4:
        return 0.0, 0.0, 0.0, False
    if not obs_xy:
        return vx, vy, wz, False

    near = [(ox, oy) for ox, oy in obs_xy if (ox * ox + oy * oy) <= 0.90]
    if not near:
        return vx, vy, wz, False

    closest_obs = min(near, key=lambda p: sdf_asymmetric_box(p[0], p[1]))
    d0 = sdf_asymmetric_box(closest_obs[0], closest_obs[1])
    esc_x, esc_y = escape_dir_from_obs(closest_obs[0], closest_obs[1])

    def _is_safe(cvx: float, cvy: float, cwz: float) -> bool:
        for t in horizons:
            pth = cwz * t
            half = 0.5 * pth
            ch, sh = math.cos(half), math.sin(half)
            px = (cvx * ch - cvy * sh) * t
            py = (cvx * sh + cvy * ch) * t
            cp, sp = math.cos(pth), math.sin(pth)
            if d0 >= d_safe:
                req = d_safe
            elif d0 >= 0.012:
                req = (d0 - 0.0005) if abs(cwz) < 1e-4 else (d0 + 0.003 * (t / 0.18))
            else:
                req = d0 + 0.004 * (t / 0.18)
            for ox, oy in near:
                dx = ox - px
                dy = oy - py
                rx = dx * cp + dy * sp
                ry = -dx * sp + dy * cp
                if sdf_asymmetric_box(rx, ry) < req:
                    return False
        return True

    # Chỉ sinh các ứng viên THUẦN TRỤC: Tiến/Lùi (vx,0,0), Trượt ngang (0,vy,0), Xoay (0,0,wz)
    cands: list[tuple[float, float, float]] = []
    if abs(vx) > 1e-4:
        cands.append((vx, 0.0, 0.0))
        if abs(vx) > 0.072:
            cands.append((math.copysign(max(0.068, 0.68 * abs(vx)), vx), 0.0, 0.0))
        if vx > 0.02:
            if abs(gy_hint) > 0.02:
                side1 = 0.105 if gy_hint > 0.0 else -0.105
            else:
                side1 = 0.105 if esc_y >= 0.0 else -0.105
            cands.append((0.0, side1, 0.0))
            cands.append((0.0, -side1, 0.0))
    elif abs(vy) > 1e-4:
        cands.append((0.0, vy, 0.0))
        if abs(vy) > 0.084:
            cands.append((0.0, math.copysign(max(0.080, 0.72 * abs(vy)), vy), 0.0))
        step_x = 0.078 if esc_x >= 0.0 else -0.078
        cands.append((clamp(step_x, -max_rev, 0.095), 0.0, 0.0))
    elif abs(wz) > 1e-4:
        cands.append((0.0, 0.0, wz))
        if abs(wz) > 0.062:
            cands.append((0.0, 0.0, math.copysign(max(0.055, 0.68 * abs(wz)), wz)))
        # Khi xoay tại chỗ vướng góc -> tách thuần trục (trượt ngang hoặc lùi/tiến) ra xa góc trước
        lat_esc = 0.092 if esc_y >= 0.0 else -0.092
        lon_esc = clamp(0.082 if esc_x >= 0.0 else -0.082, -max_rev, 0.095)
        if abs(esc_y) >= abs(esc_x):
            cands.append((0.0, lat_esc, 0.0))
            cands.append((lon_esc, 0.0, 0.0))
        else:
            cands.append((lon_esc, 0.0, 0.0))
            cands.append((0.0, lat_esc, 0.0))

    # Dự phòng thoát hiểm thuần trục khi vật cản áp sát sát mép/góc (<2.5cm)
    if d0 < d_safe:
        lat_e = 0.098 if esc_y >= 0.0 else -0.098
        lon_e = clamp(0.090 if esc_x >= 0.0 else -0.090, -max_rev, 0.10)
        if abs(esc_y) >= abs(esc_x):
            cands.append((0.0, lat_e, 0.0))
            cands.append((lon_e, 0.0, 0.0))
        else:
            cands.append((lon_e, 0.0, 0.0))
            cands.append((0.0, lat_e, 0.0))
        cands.append((-0.085, 0.0, 0.0))

    for idx, (cvx, cvy, cwz) in enumerate(cands):
        if abs(cvx) < 1e-4 and abs(cvy) < 1e-4 and abs(cwz) < 1e-4:
            continue
        if _is_safe(cvx, cvy, cwz):
            return cvx, cvy, cwz, (idx > 0)

    return 0.0, 0.0, 0.0, True


class RollingGridAStarPlanner:
    """Fast local rolling-grid asymmetric Minkowski A* planner in robot base_link frame."""

    def __init__(
        self,
        res_m: float = 0.05,
        x_min_m: float = -1.40,
        x_max_m: float = 3.40,
        y_half_m: float = 2.40,
        hard_radius_m: float = 0.23,
        soft_radius_m: float = 0.45,
        x_rear_m: float = -0.21,
        x_front_m: float = 0.31,
        y_right_m: float = -0.23,
        y_left_m: float = 0.21,
    ) -> None:
        """Precompute asymmetric robot+arm Minkowski C-space kernels for narrow corridors."""
        self.res = float(res_m)
        self.x_min = float(x_min_m)
        self.x_max = float(x_max_m)
        self.y_min = -float(y_half_m)
        self.y_max = float(y_half_m)

        self.nx = int(round((self.x_max - self.x_min) / self.res))
        self.ny = int(round((self.y_max - self.y_min) / self.res))
        self.ix0, self.iy0 = self.world_to_grid(0.0, 0.0)

        self.hard_r = float(hard_radius_m)
        self.soft_r = float(soft_radius_m)
        soft_margin = max(0.18, self.soft_r - self.hard_r)
        max_reach = max(abs(x_rear_m), abs(x_front_m), abs(y_right_m), abs(y_left_m)) + soft_margin
        span_cells = int(math.ceil(max_reach / self.res))

        self.hard_offsets: list[tuple[int, int]] = []
        self.soft_offsets: list[tuple[int, int, float]] = []
        for dx in range(-span_cells, span_cells + 1):
            for dy in range(-span_cells, span_cells + 1):
                # Khi tâm xe ở (ox + dx*res, oy + dy*res), vật cản nằm tại (-dx*res, -dy*res)
                rx = -dx * self.res
                ry = -dy * self.res
                d_edge = sdf_asymmetric_box(rx, ry, x_rear_m, x_front_m, y_right_m, y_left_m)
                if d_edge <= 0.0:
                    self.hard_offsets.append((dx, dy))
                elif d_edge <= soft_margin:
                    ratio = (soft_margin - d_edge) / soft_margin
                    self.soft_offsets.append((dx, dy, 4.2 * ratio * ratio))

        self.blocked = np.zeros((self.nx, self.ny), dtype=bool)
        self.penalty = np.zeros((self.nx, self.ny), dtype=np.float32)

    def in_bounds(self, ix: int, iy: int) -> bool:
        """Return True if cell indices lie within local grid."""
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def world_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Convert base_link meters (x, y) into clamped grid indices."""
        ix = int(round((x_m - self.x_min) / self.res))
        iy = int(round((y_m - self.y_min) / self.res))
        return max(0, min(self.nx - 1, ix)), max(0, min(self.ny - 1, iy))

    def grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """Convert grid indices (ix, iy) into base_link meters."""
        return self.x_min + ix * self.res, self.y_min + iy * self.res

    def update_from_points(
        self,
        obs_xy: list[tuple[float, float]],
        target_xy: tuple[float, float],
        clear_target_r: float = 0.075,
    ) -> None:
        """Update obstacle inflation layers from 360-deg LiDAR points."""
        self.blocked.fill(False)
        self.penalty.fill(0.0)
        if not obs_xy:
            return

        tx, ty = target_xy
        c2 = clear_target_r * clear_target_r
        raw_idx: list[tuple[int, int]] = []
        for ox, oy in obs_xy:
            if (ox - tx) ** 2 + (oy - ty) ** 2 <= c2:
                continue
            if self.x_min <= ox <= self.x_max and self.y_min <= oy <= self.y_max:
                ix = int(round((ox - self.x_min) / self.res))
                iy = int(round((oy - self.y_min) / self.res))
                if 0 <= ix < self.nx and 0 <= iy < self.ny:
                    raw_idx.append((ix, iy))
        if not raw_idx:
            return

        pts = np.unique(np.array(raw_idx, dtype=np.int32), axis=0)
        px, py = pts[:, 0], pts[:, 1]
        for dx, dy in self.hard_offsets:
            gx, gy = px + dx, py + dy
            v = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
            self.blocked[gx[v], gy[v]] = True
        for dx, dy, pen in self.soft_offsets:
            gx, gy = px + dx, py + dy
            v = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
            self.penalty[gx[v], gy[v]] = np.maximum(self.penalty[gx[v], gy[v]], pen)

        for sx in range(-1, 2):
            for sy in range(-1, 2):
                cx, cy = self.ix0 + sx, self.iy0 + sy
                if self.in_bounds(cx, cy):
                    self.blocked[cx, cy] = False

    def line_free(
        self, x0: float, y0: float, x1: float, y1: float, check_soft: bool = False
    ) -> bool:
        """Return True if straight segment is free of inflated obstacles."""
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(2, int(math.ceil(dist / (0.5 * self.res))))
        for i in range(1, steps + 1):
            t = i / steps
            px = x0 + t * (x1 - x0)
            py = y0 + t * (y1 - y0)
            if not (self.x_min <= px <= self.x_max and self.y_min <= py <= self.y_max):
                continue
            ix, iy = self.world_to_grid(px, py)
            if self.blocked[ix, iy]:
                return False
            if check_soft and self.penalty[ix, iy] > 0.65:
                return False
        return True

    def raw_sightline_clear(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        obs_xy: list[tuple[float, float]],
        clearance_m: float = 0.15,
    ) -> bool:
        """Return True if camera sightline from (sx, sy) to (gx, gy) is unobstructed."""
        seg_dx, seg_dy = gx - sx, gy - sy
        seg_len2 = seg_dx * seg_dx + seg_dy * seg_dy
        if seg_len2 < 1e-4:
            return True
        seg_len = math.sqrt(seg_len2)
        t_lo = min(0.25, 0.05 / seg_len)
        t_hi = max(t_lo + 0.05, 1.0 - (0.075 / seg_len))
        c2 = clearance_m * clearance_m
        for ox, oy in obs_xy:
            t = ((ox - sx) * seg_dx + (oy - sy) * seg_dy) / seg_len2
            if t_lo < t < t_hi:
                proj_x = sx + t * seg_dx
                proj_y = sy + t * seg_dy
                if (ox - proj_x) ** 2 + (oy - proj_y) ** 2 < c2:
                    return False
        return True

    @staticmethod
    def _oriented_pose_clearance(
        cx: float,
        cy: float,
        yaw: float,
        obs_xy: list[tuple[float, float]],
        target_xy: tuple[float, float],
    ) -> float:
        """Return min clearance of asymmetric shell at (cx, cy, yaw) vs non-target obstacles."""
        if not obs_xy:
            return 9.9
        c, s = math.cos(yaw), math.sin(yaw)
        tx, ty = target_xy
        min_d = 9.9
        for ox, oy in obs_xy:
            if (ox - tx) ** 2 + (oy - ty) ** 2 <= 0.075 * 0.075:
                continue
            dx = ox - cx
            dy = oy - cy
            if dx * dx + dy * dy > 0.80:
                continue
            rx = dx * c + dy * s
            ry = -dx * s + dy * c
            d = sdf_asymmetric_box(rx, ry)
            if d < min_d:
                min_d = d
        return min_d

    def select_standoff_goal(
        self,
        gx: float,
        gy: float,
        standoff_m: float,
        obs_xy: list[tuple[float, float]],
        prefer_side: int = 0,
    ) -> tuple[float, float]:
        """Select collision-free pre-grasp standoff with clear sightline & oriented footprint."""
        base_ang = math.atan2(-gy, -gx)
        best_pt: tuple[float, float] | None = None
        best_cost = 1e9
        angle_steps = [0]
        for k in range(1, 9):
            angle_steps.extend((k, -k))

        for r_scale in (1.0, 0.92, 1.12):
            rad = max(0.32, standoff_m * r_scale)
            for step in angle_steps:
                ang = base_ang + step * (math.pi / 8.0)
                cx = clamp(gx + rad * math.cos(ang), self.x_min + 0.15, self.x_max - 0.15)
                cy = clamp(gy + rad * math.sin(ang), self.y_min + 0.15, self.y_max - 0.15)
                ix, iy = self.world_to_grid(cx, cy)
                if self.blocked[ix, iy]:
                    continue
                # Kiểm tra bao bất đối xứng 6 đỉnh THEO ĐÚNG GÓC XOAY HƯỚNG VÀO HỘP tại standoff!
                face_yaw = math.atan2(gy - cy, gx - cx)
                ori_clear = self._oriented_pose_clearance(cx, cy, face_yaw, obs_xy, (gx, gy))
                if ori_clear < 0.015:
                    continue
                ori_pen = max(0.0, (0.08 - ori_clear) * 12.0)
                los_pen = 0.0 if self.raw_sightline_clear(cx, cy, gx, gy, obs_xy) else 8.5
                side_pen = 0.75 if (prefer_side != 0 and prefer_side * cy < -0.06) else 0.0
                score = (
                    math.hypot(cx, cy)
                    + 0.16 * abs(step)
                    + 0.45 * float(self.penalty[ix, iy])
                    + ori_pen
                    + los_pen
                    + side_pen
                )
                if score < best_cost:
                    best_cost = score
                    best_pt = (cx, cy)
            if best_pt is not None and best_cost < 3.8:
                break

        if best_pt is not None:
            return best_pt
        dist = max(1e-3, math.hypot(gx, gy))
        des = max(0.0, dist - standoff_m)
        return (
            clamp((gx / dist) * des, self.x_min + 0.15, self.x_max - 0.15),
            clamp((gy / dist) * des, self.y_min + 0.15, self.y_max - 0.15),
        )

    def plan(
        self, goal_x: float, goal_y: float, prefer_side: int = 0
    ) -> list[tuple[float, float]]:
        """Plan smooth collision-free trajectory from (0, 0) to (goal_x, goal_y)."""
        g_ix, g_iy = self.world_to_grid(goal_x, goal_y)
        if (g_ix, g_iy) == (self.ix0, self.iy0):
            return [(0.0, 0.0), (goal_x, goal_y)]

        if self.blocked[g_ix, g_iy]:
            found = None
            for rad in range(1, 14):
                for dx in range(-rad, rad + 1):
                    for dy in range(-rad, rad + 1):
                        nx_i, ny_i = g_ix + dx, g_iy + dy
                        if self.in_bounds(nx_i, ny_i) and not self.blocked[nx_i, ny_i]:
                            found = (nx_i, ny_i)
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is None:
                return [(0.0, 0.0)]
            g_ix, g_iy = found

        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        )
        g_cost = np.full((self.nx, self.ny), np.inf, dtype=np.float32)
        parent_x = np.full((self.nx, self.ny), -1, dtype=np.int16)
        parent_y = np.full((self.nx, self.ny), -1, dtype=np.int16)
        closed = np.zeros((self.nx, self.ny), dtype=bool)

        g_cost[self.ix0, self.iy0] = 0.0
        h0 = math.hypot(g_ix - self.ix0, g_iy - self.iy0)
        pq: list[tuple[float, int, int]] = [(h0, self.ix0, self.iy0)]
        best_ix, best_iy, best_h = self.ix0, self.iy0, h0

        while pq:
            _f, cx, cy = heapq.heappop(pq)
            if closed[cx, cy]:
                continue
            closed[cx, cy] = True
            cur_h = math.hypot(g_ix - cx, g_iy - cy)
            if cur_h < best_h:
                best_h, best_ix, best_iy = cur_h, cx, cy
            if cx == g_ix and cy == g_iy:
                best_ix, best_iy = cx, cy
                break
            base_g = float(g_cost[cx, cy])
            for dx, dy, step_len in neighbors:
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < self.nx and 0 <= ny_i < self.ny):
                    continue
                if closed[nx_i, ny_i] or self.blocked[nx_i, ny_i]:
                    continue
                if dx != 0 and dy != 0:
                    if self.blocked[cx + dx, cy] or self.blocked[cx, cy + dy]:
                        continue
                side_bias = 0.0
                if prefer_side != 0:
                    wy_c = self.y_min + ny_i * self.res
                    if prefer_side * wy_c < -0.04:
                        side_bias = 0.55
                cand_g = base_g + step_len * (
                    1.0 + float(self.penalty[nx_i, ny_i]) + side_bias
                )
                if cand_g < float(g_cost[nx_i, ny_i]):
                    g_cost[nx_i, ny_i] = cand_g
                    parent_x[nx_i, ny_i] = cx
                    parent_y[nx_i, ny_i] = cy
                    heapq.heappush(pq, (cand_g + math.hypot(g_ix - nx_i, g_iy - ny_i), nx_i, ny_i))

        cells: list[tuple[int, int]] = []
        tx_i, ty_i = best_ix, best_iy
        while tx_i >= 0 and ty_i >= 0:
            cells.append((tx_i, ty_i))
            if tx_i == self.ix0 and ty_i == self.iy0:
                break
            px_i, py_i = int(parent_x[tx_i, ty_i]), int(parent_y[tx_i, ty_i])
            tx_i, ty_i = px_i, py_i
        cells.reverse()

        raw_pts = [self.grid_to_world(ix, iy) for ix, iy in cells]
        if not raw_pts:
            return [(0.0, 0.0)]
        raw_pts[0] = (0.0, 0.0)
        if best_ix == g_ix and best_iy == g_iy:
            raw_pts[-1] = (goal_x, goal_y)

        if len(raw_pts) <= 2:
            return raw_pts
        smooth: list[tuple[float, float]] = [raw_pts[0]]
        anchor = 0
        while anchor < len(raw_pts) - 1:
            furthest = anchor + 1
            for cand in range(len(raw_pts) - 1, anchor + 1, -1):
                if self.line_free(
                    raw_pts[anchor][0],
                    raw_pts[anchor][1],
                    raw_pts[cand][0],
                    raw_pts[cand][1],
                    check_soft=True,
                ):
                    furthest = cand
                    break
            smooth.append(raw_pts[furthest])
            anchor = furthest
        return smooth

    @staticmethod
    def lookahead_point(
        path: list[tuple[float, float]], lookahead_m: float
    ) -> tuple[float, float]:
        """Return waypoint at distance lookahead_m along planned trajectory."""
        if not path:
            return (0.0, 0.0)
        if len(path) == 1:
            return path[0]
        acc = 0.0
        for i in range(len(path) - 1):
            x0, y0 = path[i]
            x1, y1 = path[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if acc + seg >= lookahead_m and seg > 1e-5:
                ratio = (lookahead_m - acc) / seg
                return x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0)
            acc += seg
        return path[-1]


def classify_box_hsv(bgr: np.ndarray, box: np.ndarray) -> str:
    """Classify dominant HSV box color inside inner crop (edge-aware when clipped at border)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(640, max(x1 + 4, x2)), min(480, max(y1 + 4, y2))
    crop = bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    mx_l = 0 if x1 <= 6 else max(1, int(w * 0.20))
    mx_r = 0 if x2 >= 633 else max(1, int(w * 0.20))
    my_t = 0 if y1 <= 6 else max(1, int(h * 0.20))
    my_b = 0 if y2 >= 473 else max(1, int(h * 0.20))
    core = crop[my_t:max(my_t + 2, h - my_b), mx_l:max(mx_l + 2, w - mx_r)]
    if core.size == 0:
        core = crop
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    total = max(1, hsv.shape[0] * hsv.shape[1])
    hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_c = core[:, :, 0].astype(np.int16)
    g_c = core[:, :, 1].astype(np.int16)
    r_c = core[:, :, 2].astype(np.int16)
    counts = {
        'DO': int(
            np.sum(
                (((hc <= 13) | (hc >= 165)) & (sc >= 75) & (vc >= 24)
                 & ((r_c - np.maximum(g_c, b_c)) >= 16))
                | (((hc <= 15) | (hc >= 164)) & (sc >= 40) & (vc >= 115)
                   & ((r_c - np.maximum(g_c, b_c)) >= 24))
            )
        ),
        'VANG': int(
            np.sum(
                (hc >= 16) & (hc <= 36) & (sc >= 75) & (vc >= 42)
                & ((np.minimum(r_c, g_c) - b_c) >= 24)
            )
        ),
        'XANH_LA': int(
            np.sum(
                (sc >= 72) & (vc >= 18) & (hc >= 37) & (hc <= 86)
                & ((g_c - np.maximum(r_c, b_c)) >= 8)
            )
        ),
        'XANH_DUONG': int(
            np.sum(
                (sc >= 72) & (vc >= 14) & (hc >= 88) & (hc <= 136)
                & ((b_c - r_c) >= 6)
            )
        ),
    }
    best_col, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_col if (best_cnt / total) >= 0.22 else 'KHAC'


def apply_v4l2_shadow_lift(dev_idx: int = 0) -> None:
    """Boost Orbbec Astra Pro UVC Gamma/Backlight/Brightness so dark cubes pop under glare."""
    vid_s_ctrl = 0xc008561c
    ctrls = (
        (0x00980910, 155),  # Gamma: 100 (darkest) -> 155
        (0x0098091c, 2),    # Backlight Compensation: 1 -> 2
        (0x00980900, 10),   # Brightness: 0 -> +10
        (0x00980902, 118),  # Saturation: 110 -> 118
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
        self.declare_parameter('conf_thresh', 0.42)
        self.declare_parameter('edge_conf_thresh', 0.18)
        self.declare_parameter('enable_hsv_edge_fallback', True)
        self.declare_parameter('max_detect_dist_m', 1.75)
        self.declare_parameter('det_confirm_frames', 3)
        self.declare_parameter('center_box_in_camera', True)
        self.declare_parameter('nms_thresh', 0.45)
        self.declare_parameter('target_color', 'ANY')
        self.declare_parameter('auto_lock_nearest', True)
        self.declare_parameter('auto_release_at_home2', True)
        self.declare_parameter('box_size_m', 0.040)

        # 2. Tham số vị trí lắp đặt Camera Orbbec Astra Pro (164.85x30x40mm) lật ngược 180°
        #    treo dưới đầu thanh đỡ ngang 23.5cm (z_bar: 46..48cm, x_front=+8.5cm, chúc thực 45.0°,
        #    yaw=-1.5°) so với gốc Đế tay máy O_0 (x_base=+17.0cm, z_floor=+10.0cm):
        #    - Sàn floor_z_m = -0.100m
        #    - Tâm thấu kính RGB số 4: cam_dx_m=-0.0977m, cam_dy_m=-0.0125m, cam_dz_m=+0.3070m
        self.declare_parameter('cam_dx_m', -0.0977)
        self.declare_parameter('grasp_x_offset_m', 0.000)
        self.declare_parameter('cam_dy_m', -0.0125)
        self.declare_parameter('grasp_y_offset_m', 0.020)
        self.declare_parameter('cam_dz_m', 0.3070)
        self.declare_parameter('cam_pitch_deg', 45.0)
        self.declare_parameter('cam_yaw_deg', -1.5)
        self.declare_parameter('flip_camera_180', True)
        self.declare_parameter('floor_z_m', -0.100)
        self.declare_parameter('floor_grasp_z_m', -0.092)
        self.declare_parameter('grasp_z_offset_m', 0.000)

        # 3. Kích thước Động học DH thực tế 4-DOF RRRR (mét)
        self.declare_parameter('l1_m', 0.090)
        self.declare_parameter('a1_m', 0.020)
        self.declare_parameter('l2_m', 0.120)
        self.declare_parameter('l3_m', 0.120)
        self.declare_parameter('l4_m', 0.100)

        # 4. Ánh xạ góc Động học DH sang góc Servo thực tế trên PCA9685 {CH0, CH3, CH7, CH11, CH15}
        # Home 2 đã hiệu chuẩn (né cam & cách sàn >= 3.5cm): {CH0: 30, CH3: 8, CH7: 180, CH11: 180}
        self.declare_parameter('home_ch0_deg', 30.0)
        self.declare_parameter('home_ch3_deg', 8.0)
        self.declare_parameter('home_ch7_deg', 180.0)
        self.declare_parameter('home_ch11_deg', 180.0)
        self.declare_parameter('grip_open_deg', 90.0)
        self.declare_parameter('grip_box_deg', 34.0)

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
        self.declare_parameter('enable_arm', True)
        self.declare_parameter('auto_reach_hover', True)
        self.declare_parameter('auto_grasp_when_stable', True)
        self.declare_parameter('hover_z_offset_m', 0.035)
        self.declare_parameter('enable_base_approach', True)
        self.declare_parameter('pick_standoff_x_m', 0.220)
        self.declare_parameter('arm_mount_x_base_m', 0.170)
        self.declare_parameter('target_memory_sec', 15.0)
        self.declare_parameter('safety_stop_dist_m', 0.25)
        self.declare_parameter('max_base_vx', 0.15)
        self.declare_parameter('max_base_vy', 0.14)
        self.declare_parameter('max_base_wz', 0.10)
        self.declare_parameter('max_wheel_speed_m_s', 0.20)
        self.declare_parameter('max_base_accel', 0.30)
        self.declare_parameter('onnx_threads', 2)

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
            onnx_th = max(1, min(4, int(self.get_parameter('onnx_threads').value)))
            opts.intra_op_num_threads = onnx_th
            opts.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(
                model_file, sess_options=opts, providers=['CPUExecutionProvider']
            )
            in_meta = self.sess.get_inputs()[0]
            self.input_name = in_meta.name
            self.inp_h = int(in_meta.shape[2]) if isinstance(in_meta.shape[2], int) else 640
            self.inp_w = int(in_meta.shape[3]) if isinstance(in_meta.shape[3], int) else 640

        # Trạng thái khóa mục tiêu + Bộ nhớ Odom + Quy hoạch quỹ đạo A* tránh vật cản
        self.detections: list[dict] = []
        self.locked_pos_arm: np.ndarray | None = None
        self.locked_world_xy: tuple[float, float] | None = None
        self.locked_z_arm = -0.092
        self.locked_color: str = 'ANY'
        self.locked_cls_name: str = ''
        self.locked_box_2d: np.ndarray | None = None
        self.locked_last_seen = 0.0
        self.stable_lock_frames = 0
        self.miss_relock_streak = 0
        self.clear_view_unseen_s = 0.0
        self.user_pinned_target = False
        self.near_switch_streak = 0
        self.other_boxes_world: list[tuple[float, float, float]] = []
        self.det_tracks: list[dict] = []
        self.locked_box_yaw_world: float | None = None
        self.locked_box_yaw_depth_t = -99.0
        self.locked_depth_cloud_info: dict | None = None
        self.goal_wall_escape_until = 0.0
        self.goal_wall_escape_vec = (0.0, 0.0)
        self.locked_box_skew_deg = 0.0
        self.orbit_align_s = 0.0
        self.orbit_dir_locked = 0
        self.last_orbited_world_xy: tuple[float, float] | None = None
        self.grasp_preclamp_done = False
        self.manual_goal_click_t = 0.0
        self.last_box_cloud_t = 0.0
        self.last_outside_fov_t = -99.0
        self.pending_click: tuple[int, int] | None = None

        self.planner = RollingGridAStarPlanner(
            res_m=0.05, hard_radius_m=0.23, soft_radius_m=0.45
        )
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.odom_vx = 0.0
        self.odom_vy = 0.0
        self.odom_wz = 0.0
        self.frame_seq = 0
        self.settle_frame_seq = 0
        self.last_frame_capture_ts = 0.0
        self.nudge_pulse_paused = False
        self.last_ros_odom_t = 0.0
        self.last_ekf_odom_t = 0.0
        self.last_serial_odom_t = 0.0
        self.last_fsm_t = time.monotonic()
        self.dt_fsm = 0.05
        self._vision_lock = threading.Lock()
        self._vision_event = threading.Event()
        self._vision_stop = False
        self._pending_vision_job: tuple | None = None
        self._ready_vision_out: tuple | None = None
        self._vision_thread: threading.Thread | None = None
        self.scan_obs_base: list[tuple[float, float]] = []
        self.block_front = False
        self.block_rear = False
        self.block_left = False
        self.block_right = False
        self.latest_planned_path: list[tuple[float, float]] = []
        self.detour_active = False
        self.detour_side = 0
        self.stall_stop_s = 0.0
        self.search_sweep_s = 0.0
        self._last_scan_id = 0
        self._prev_scan_world: list[tuple[float, float]] = []
        self._prev_scan_world_t = 0.0
        self._dyn_dodge_until = 0.0
        self._dyn_dodge_vec = (0.0, 0.0)
        self.prev_cmd_vx = 0.0
        self.prev_cmd_vy = 0.0
        self.prev_cmd_wz = 0.0
        self.cardinal_axis = ''
        self.orbit_rot_phase = False

        self.live_track_hover = bool(self.get_parameter('auto_reach_hover').value)
        self.auto_grasp_enabled = bool(self.get_parameter('auto_grasp_when_stable').value)
        self.base_approach_enabled = bool(self.get_parameter('enable_base_approach').value)
        self.arm_enabled = bool(self.get_parameter('enable_arm').value)
        self.arm_powering_off = False
        self._boot_arm_off_sent = False
        self.chassis_moving = False
        self.base_align_active = False
        self.manual_goal_active = False
        self.nav2_busy_until = 0.0
        self.nav2_exploring_until = 0.0
        self.picker_handoff_until = 0.0
        self.last_state_pub_t = 0.0
        self.last_published_state = ''
        self.nudge_cycle_t0 = 0.0
        self.nudge_pulse_start_xy = (0.0, 0.0)
        self.base_aligned_since: float | None = None
        self.holding_box = False
        self.auto_pick_cooldown_until = 0.0
        self.hover_settled_since: float | None = None
        self.hover_anchor_xyz: np.ndarray | None = None
        self.hover_eta_wall = 0.0
        self.grip_nudge_deg = 0.0
        self.pick_state = 'IDLE'
        self.pick_phase_t0 = 0.0
        self.pick_phase_dur = 4.5
        self.pick_phase_sent = False
        self.z_nudge_m = 0.0
        self.x_nudge_m = 0.0
        self.y_nudge_m = 0.0
        self.pitch_nudge_deg = 0.0
        self.yaw_nudge_deg = 0.0
        self.received_ros_color = False
        self.v4l2_hybrid_active = False
        self.pick_target_xyz = np.array([0.20, 0.0, 0.02], dtype=np.float64)
        self.last_cmd_angles = self._home_angles()
        self.last_serial_send = 0.0
        self.last_hover_send = 0.0
        self.resolved_port = ''

        # Kết nối ROS 2 Publishers / Subscribers
        self.arm_joints_pub = self.create_publisher(Float32MultiArray, '/arm/joint_targets', 10)
        self.arm_cmd_pub = self.create_publisher(String, '/arm/cmd', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/box_arm_picker/planned_path', 10)
        self.debug_pub = self.create_publisher(Image, '/box_arm_picker/debug_image', 5)
        self.debug_comp_pub = self.create_publisher(
            CompressedImage, '/box_arm_picker/debug_image/compressed', 5
        )
        self.status_pub = self.create_publisher(String, '/box_arm_picker/status', 5)
        self.state_pub = self.create_publisher(String, '/box_arm_picker/state', 10)
        self.box_cloud_pub = self.create_publisher(
            PointCloud2, '/box_arm_picker/obstacle_boxes', 5
        )

        self.ser: serial.Serial | None = None
        self.ser_fd: int | None = None
        self.ser_rx_buf = b''
        self.esp32_live = False
        self.esp32_folding_home2 = False
        self.folding_t0 = 0.0
        self.home2_esp32_confirmed = False
        self.arm_relaxed_state = False
        self.ik_test_mode = False
        self.window_name = (
            'Option 3: Box Arm Picker '
            '(Click:Chon | E:BatTatTay | B:Xe | S:Tha | K:IK | C:Kep | O:Mo | G:Gap | 1/2:Home)'
        )
        self.gui_ready = False
        self.fps_ema = 0.0
        self.last_frame_ts = time.monotonic()
        self.cap = None

        if self.camera_mode == 'pi_viewer':
            self.latest_viewer_vis: np.ndarray | None = None
            self.last_btn_flash = ('', 0.0)
            self.viewer_cmd_pub = self.create_publisher(String, '/box_arm_picker/cmd', 10)
            self.viewer_sub = self.create_subscription(
                CompressedImage,
                '/box_arm_picker/debug_image/compressed',
                self._pi_viewer_cb,
                qos_profile_sensor_data,
            )
            self.viewer_status_sub = self.create_subscription(
                String, '/box_arm_picker/status', self._viewer_status_cb, 5
            )
            self.viewer_gui_timer = self.create_timer(0.03, self._viewer_gui_pump)
            self.get_logger().info(
                'Option 3 [Laptop Remote Viewer] ready! Click nut tren man hinh hoac bam '
                'phim E (Bat/Tat tay) / G / O / 1 / 2 / P / T / F / [ / ] / S!'
            )
            return

        self.ext_cmd_sub = self.create_subscription(
            String, '/box_arm_picker/cmd', self._ext_cmd_cb, 10
        )
        self.arm_status_sub = self.create_subscription(
            String, '/arm/status', self._arm_status_cb, 10
        )
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self._ekf_odom_cb, 20)
        self.wheel_odom_sub = self.create_subscription(
            Odometry, '/wheel/odom', self._wheel_odom_cb, 20
        )
        self.goal_pose_sub = self.create_subscription(
            PoseStamped, '/goal_pose', self._goal_pose_cb, 10
        )
        self.nav_vel_sub = self.create_subscription(
            Twist, '/cmd_vel_smoothed', self._nav_vel_cb, 10
        )
        self.nav_status_sub = self.create_subscription(
            GoalStatusArray, '/navigate_to_pose/_action/status', self._nav_status_cb, 10
        )
        self.nav_cancel_client = self.create_client(
            CancelGoal, '/navigate_to_pose/_action/cancel_goal'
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
            apply_v4l2_shadow_lift(cam_idx)
            self.cam_timer = self.create_timer(1.0 / 15.0, self._webcam_loop)
        else:
            # depth=1 (KEEP_LAST): luôn lấy khung hình MỚI NHẤT, tuyệt đối không tồn hàng đợi
            # 5 khung cũ (~0.5s trễ) gây vọt lố tiến sát hộp ở tốc độ 3-4 FPS trên Pi 5!
            cam_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self.info_sub = self.create_subscription(
                CameraInfo, '/camera/depth/camera_info', self._info_cb, cam_qos
            )
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self._depth_cb, cam_qos
            )
            if self.use_compressed:
                self.color_sub = self.create_subscription(
                    CompressedImage,
                    '/camera/color/image_raw/compressed',
                    self._compressed_cb,
                    cam_qos,
                )
            else:
                self.color_sub = self.create_subscription(
                    Image, '/camera/color/image_raw', self._color_cb, cam_qos
                )
            if self.camera_mode == 'astra':
                self.hybrid_timer = self.create_timer(1.0, self._check_hybrid_v4l2_rgb)

        if self.sess is not None and self.camera_mode != 'pi_viewer':
            self._vision_thread = threading.Thread(
                target=self._vision_worker_loop, name='yolo_bg_worker', daemon=True
            )
            self._vision_thread.start()
        self.vision_drain_timer = self.create_timer(0.02, self._consume_vision_output)
        self.serial_timer = self.create_timer(0.02, self._drain_serial_loop)
        self.fsm_timer = self.create_timer(0.05, self._state_machine_tick)
        self.get_logger().info(
            f'Option 3 [AstraBoxArmPicker] ready! AutoReachHover={self.live_track_hover} | '
            f'Classes: {self.class_names}'
        )

    def destroy_node(self) -> bool:
        """Stop background YOLO inference worker cleanly before destroying ROS 2 node."""
        self._vision_stop = True
        if hasattr(self, '_vision_event'):
            self._vision_event.set()
        vt = getattr(self, '_vision_thread', None)
        if vt is not None and vt.is_alive():
            vt.join(timeout=0.35)
        return super().destroy_node()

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
            if not self.arm_enabled and not self._boot_arm_off_sent:
                try:
                    os.write(self.ser_fd, b'D\n')
                    self._boot_arm_off_sent = True
                    self.get_logger().info('enable_arm:=false -> Sent ARM_OFF (D) to ESP32!')
                except OSError:
                    pass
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
                now_d = time.monotonic()
                parts = ln.split(',')
                if len(parts) >= 6 and (now_d - self.last_ros_odom_t) > 0.45:
                    try:
                        vx_m = float(parts[1])
                        vy_m = float(parts[2])
                        wz_m = float(parts[3])
                        if self.last_serial_odom_t > 0.0:
                            dt_s = clamp(now_d - self.last_serial_odom_t, 0.0, 0.15)
                            cy = math.cos(self.odom_yaw)
                            sy = math.sin(self.odom_yaw)
                            self.odom_x += (vx_m * cy - vy_m * sy) * dt_s
                            self.odom_y += (vx_m * sy + vy_m * cy) * dt_s
                            self.odom_yaw = wrap_angle(self.odom_yaw + wz_m * dt_s)
                        self.last_serial_odom_t = now_d
                    except ValueError:
                        pass
                if self.esp32_folding_home2 and (now_d - self.folding_t0) > 52.0:
                    self.esp32_folding_home2 = False
                if not self.esp32_live and not self.esp32_folding_home2:
                    self.esp32_live = True
                    self.get_logger().info('ESP32 telemetry LIVE -> Arm ready to reach & grasp!')
            elif ln.startswith('#'):
                self.get_logger().info(f'ESP32: {ln}')
                self._handle_esp32_info_tag(ln)

    def _arm_status_cb(self, msg: String) -> None:
        """Receive real-time #INFO tags relayed from esp32_mecanum_bridge (/arm/status)."""
        ln = msg.data.strip()
        if ln:
            self._handle_esp32_info_tag(ln)

    def _handle_esp32_info_tag(self, ln: str) -> None:
        """Process ESP32 #INFO completion & arm power tags."""
        now_t = time.monotonic()
        if 'ARM_POWER_ON' in ln or 'ARM_STATE,ENABLED=1' in ln:
            self.arm_enabled = True
            self.arm_powering_off = False
            self.arm_relaxed_state = False
            if 'ARM_POWER_ON' in ln:
                self.esp32_folding_home2 = True
                self.folding_t0 = now_t
                self.esp32_live = False
        elif 'ARM_POWERING_OFF' in ln:
            self.arm_enabled = False
            self.arm_powering_off = True
            self.esp32_folding_home2 = True
            self.folding_t0 = now_t
        elif (
            'ARM_POWER_OFF_NOW' in ln
            or 'ARM_POWER_OFF' in ln
            or 'ARM_STATE,ENABLED=0' in ln
        ):
            self.arm_enabled = False
            self.arm_powering_off = False
            self.esp32_folding_home2 = False
            if 'ARM_POWER_OFF' in ln:
                self.arm_relaxed_state = True
        elif 'ARM_HOME1_READY' in ln:
            self.esp32_folding_home2 = True
            self.folding_t0 = now_t
            self.esp32_live = False
        elif any(
            tag in ln
            for tag in ('ARM_HOME_READY', 'ARM_ENGAGED_IN_PLACE', 'ARM_RELAXED')
        ):
            self.arm_powering_off = False
            self.esp32_folding_home2 = False
            self.esp32_live = True
            if (
                'ARM_HOME_READY' in ln
                and self.pick_state == 'HOLD_HOME'
                and self.pick_phase_sent
                and not self.home2_esp32_confirmed
                and (now_t - self.pick_phase_t0) >= 2.5
            ):
                self.home2_esp32_confirmed = True
                # Chờ thêm 0.8s ổn định hẳn ở HOME 2 rồi mới mở kẹp thả hộp
                self.pick_phase_dur = (now_t - self.pick_phase_t0) + 0.8
                self.get_logger().info(
                    '>>> ESP32 xac nhan da ve dung HOME 2 (ARM_HOME_READY) '
                    '-> Cho on dinh 0.8s roi mo kep!'
                )

    def _effective_grip_box_deg(self) -> float:
        """Return active closed-jaw angle clamped safely to [32, 75] deg."""
        base_g = float(self.get_parameter('grip_box_deg').value)
        return clamp(base_g + self.grip_nudge_deg, 32.0, 75.0)

    def clamp_anti_collision(self, angles_5: list[float]) -> list[float]:
        """Enforce coupled anti-backward-tilt, self-collision, & gripper gear limits."""
        grip_min = min(32.0, float(self.get_parameter('grip_box_deg').value))
        ch0 = clamp(float(angles_5[0]), 0.0, 180.0)
        in_center_zone = 35.0 < ch0 < 145.0

        # 1. Liên động CH0 <-> CH3: vùng giữa [0°..90°]; ngoài hông [0°..135°]
        ch3_min = 0.0
        ch3_max = 90.0 if in_center_zone else 135.0
        ch3 = clamp(float(angles_5[1]), ch3_min, ch3_max)

        # 2. Liên động CH3 <-> CH7 (th23 = 90 + ch3 - ch7 <= 90 => ch7 >= ch3 ở giữa)
        ch7_min = max(55.0, ch3) if in_center_zone else max(0.0, ch3 - 5.0)
        ch7_max = 180.0
        ch7 = clamp(float(angles_5[2]), ch7_min, ch7_max)

        ch11 = clamp(float(angles_5[3]), 0.0, 180.0)
        ch15 = clamp(float(angles_5[4]), grip_min, 92.0)

        # 3. Liên động CH11 (phi = ch3 - ch7 + ch11 <= 90° ở vùng giữa)
        if in_center_zone:
            ch11_max_safe = clamp(90.0 + ch7 - ch3, 0.0, 180.0)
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
        in_center_zone = 35.0 < ch0 < 145.0
        ch3_lo = 0.0
        ch3_hi = 90.0 if in_center_zone else 135.0
        ch7_lo = max(55.0, ch3) if in_center_zone else max(0.0, ch3 - 5.0)
        ch7_hi = 180.0
        if not (
            0.0 <= ch0 <= 180.0
            and ch3_lo - 1e-3 <= ch3 <= ch3_hi + 1e-3
            and ch7_lo - 1e-3 <= ch7 <= ch7_hi + 1e-3
            and 0.0 <= ch11 <= 180.0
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
        cam_dx_val = float(self.get_parameter('cam_dx_m').value)
        cam_dz_val = float(self.get_parameter('cam_dz_m').value)
        cam_in_front = cam_dx_val >= 0.0
        cam_overhead = (cam_dx_val < 0.0) and (cam_dz_val > 0.20)
        for idx_p, (r_pt, z_pt) in enumerate(pts):
            x_pt = r_pt * math.cos(th1)
            y_pt = r_pt * math.sin(th1)
            ay = abs(y_pt)
            if x_pt < -0.020 and ay < 0.140 and z_pt < 0.165:
                return False
            if -0.025 <= x_pt <= 0.058 and ay <= 0.056 and -0.024 <= z_pt <= 0.008:
                return False
            if -0.180 <= x_pt <= -0.020 and ay <= 0.125 and z_pt <= 0.012:
                return False
            # Camera Orbbec Astra Pro (164.85x30mm) chỉ chặn gầm trước khi lắp dưới giá đỡ trước
            if (
                cam_in_front
                and 0.042 <= x_pt <= 0.108
                and ay <= 0.086
                and -0.085 <= z_pt <= -0.012
            ):
                return False
            # Bảo vệ thân cam treo ngược & thanh đỡ ngang 23.5cm phía trên-sau gốc tay máy O_0
            if cam_overhead and x_pt <= (cam_dx_val + 0.025) and ay <= 0.095 and z_pt >= 0.275:
                return False
            if -0.115 <= x_pt <= 0.015 and 0.120 <= ay <= 0.185 and z_pt <= 0.008:
                return False
            if z_pt < -0.115:
                return False
            if idx_p >= 2 and abs(r_pt) < 0.036 and -0.005 <= z_pt < 0.135:
                return False
        return True

    def _send_arm_angles(
        self, angles_5: list[float], explicit_manual: bool = False
    ) -> None:
        """Send 5-joint smooth S-curve targets through coupled anti-collision shield."""
        if not self.arm_enabled:
            return
        clean = self.clamp_anti_collision(angles_5)
        self.last_cmd_angles = clean

        msg = Float32MultiArray()
        msg.data = clean + [1.0 if explicit_manual else 0.0]
        self.arm_joints_pub.publish(msg)

        if self._want_direct_serial():
            if self.ser_fd is None:
                now = time.monotonic()
                if now - self.last_serial_send > 2.0:
                    self.last_serial_send = now
                    self._open_direct_serial()
            if self.ser_fd is not None:
                try:
                    prefix = 'E' if explicit_manual else 'A'
                    line = (
                        f'{prefix},{clean[0]:.2f},{clean[1]:.2f},'
                        f'{clean[2]:.2f},{clean[3]:.2f},{clean[4]:.2f}\n'
                    )
                    os.write(self.ser_fd, line.encode('ascii'))
                except Exception as exc:
                    self.get_logger().warn(f'Serial write error: {exc}')
                    self._close_direct_serial()

    def _send_special_arm_cmd(self, cmd_name: str) -> None:
        """Send special arm command ('arm_on', 'arm_off', 'arm_kill', 'home1', 'home2', ...)."""
        s_msg = String()
        s_msg.data = cmd_name
        self.arm_cmd_pub.publish(s_msg)

        if self._want_direct_serial():
            if self.ser_fd is None:
                now = time.monotonic()
                if now - self.last_serial_send > 1.5:
                    self.last_serial_send = now
                    self._open_direct_serial()
            if self.ser_fd is not None:
                direct_map = {
                    'arm_on': b'W\n',
                    'arm_off': b'D\n',
                    'arm_kill': b'X\n',
                    'arm_status': b'?\n',
                    'home1': b'1\n',
                    'home': b'H\n',
                    'home2': b'2\n',
                    'open': b'O\n',
                    'grip': b'G\n',
                    'clamp': b'C\n',
                    'relax': b'S\n',
                }
                if cmd_name in direct_map:
                    try:
                        os.write(self.ser_fd, direct_map[cmd_name])
                    except Exception:
                        pass

    def _set_arm_power(self, enable: bool, instant: bool = False) -> None:
        """Enable or disable 4-DOF arm cleanly (fold to HOME 2 -> cut PWM, or instant 0ms kill)."""
        now_p = time.monotonic()
        self._boot_arm_off_sent = True
        if not enable:
            self.arm_enabled = False
            self._stop_chassis()
            self.pick_state = 'IDLE'
            self.holding_box = False
            self.ik_test_mode = False
            self.hover_settled_since = None
            if instant:
                self.arm_powering_off = False
                self.esp32_folding_home2 = False
                self.arm_relaxed_state = True
                self._send_special_arm_cmd('arm_kill')
                self.get_logger().warn(
                    '>>> TAT KHAN CAP TAY MAY [X] (0ms): Da ngat 16 kenh PWM & khoa OFF!'
                )
            else:
                self.arm_powering_off = not self.arm_relaxed_state
                self.esp32_folding_home2 = not self.arm_relaxed_state
                self.folding_t0 = now_p
                self.last_cmd_angles = self._home_angles()
                self._send_special_arm_cmd('arm_off')
                self.get_logger().info(
                    '>>> TAT TAY MAY AN TOAN [E]: Dang gap ve HOME 2 roi ngat PWM & khoa OFF!'
                )
            self._publish_picker_state('ARM_OFF', now_p, force=True)
        else:
            self.arm_enabled = True
            self.arm_powering_off = False
            self.arm_relaxed_state = False
            self.ik_test_mode = False
            self.pick_state = 'IDLE'
            self.hover_settled_since = None
            self.esp32_folding_home2 = True
            self.folding_t0 = now_p
            self.esp32_live = False
            self.last_cmd_angles = self._home_angles()
            self._send_special_arm_cmd('arm_on')
            self._publish_picker_state('ARM_WAKING', now_p, force=True)
            self.get_logger().info(
                '>>> BAT TAY MAY [E]: Dang mo khoa & khoi dong muot HOME 1 -> HOME 2!'
            )

    def _send_chassis_vel(
        self, vx: float, vy: float, wz: float = 0.0, force_stop: bool = False
    ) -> None:
        """Send strictly single-axis 4-cardinal Mecanum velocity (Tiến/Lùi/Trượt ngang/Xoay)."""
        max_vx = float(self.get_parameter('max_base_vx').value)
        max_vy = float(self.get_parameter('max_base_vy').value)
        max_wz = float(self.get_parameter('max_base_wz').value)
        max_wv = float(self.get_parameter('max_wheel_speed_m_s').value)
        vx_c = clamp(float(vx), -min(0.13, max_vx), max_vx)
        vy_c = clamp(float(vy), -max_vy, max_vy)
        wz_c = clamp(float(wz), -max_wz, max_wz)
        vx_c, vy_c, wz_c, new_axis = quantize_cardinal_twist(
            vx_c, vy_c, wz_c, getattr(self, 'cardinal_axis', '')
        )
        # Khi đổi hướng giữa các trục (vd: Trượt ngang -> Tiến), phanh trục cũ về 0 trước
        # để tuyệt đối KHÔNG có khoảnh khắc giao thoa đi chéo giữa 2 trục!
        if not force_stop and new_axis != '':
            other_moving = (
                (new_axis != 'vx' and abs(self.prev_cmd_vx) > 0.006)
                or (new_axis != 'vy' and abs(self.prev_cmd_vy) > 0.006)
                or (new_axis != 'wz' and abs(self.prev_cmd_wz) > 0.008)
            )
            if other_moving:
                vx_c, vy_c, wz_c, new_axis = 0.0, 0.0, 0.0, ''
        vx_c, vy_c, wz_c = scale_holonomic_wheel_cap(vx_c, vy_c, wz_c, max_wv)
        self.cardinal_axis = new_axis
        is_zero = abs(vx_c) < 1e-4 and abs(vy_c) < 1e-4 and abs(wz_c) < 1e-4
        if is_zero and not self.chassis_moving and not force_stop:
            return

        tw = Twist()
        tw.linear.x = vx_c
        tw.linear.y = vy_c
        tw.angular.z = wz_c
        self.cmd_vel_pub.publish(tw)

        if self._want_direct_serial() and self.ser_fd is not None:
            try:
                line = f'V,{vx_c:.3f},{vy_c:.3f},{wz_c:.3f}\n'
                os.write(self.ser_fd, line.encode('ascii'))
            except Exception as exc:
                self.get_logger().warn(f'Chassis serial write error: {exc}')
        self.prev_cmd_vx, self.prev_cmd_vy, self.prev_cmd_wz = vx_c, vy_c, wz_c
        self.chassis_moving = not is_zero

    def _ekf_odom_cb(self, msg: Odometry) -> None:
        """Update robot world pose and velocity from EKF /odom."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom_x = float(p.x)
        self.odom_y = float(p.y)
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        tw = msg.twist.twist
        self.odom_vx = float(tw.linear.x)
        self.odom_vy = float(tw.linear.y)
        self.odom_wz = float(tw.angular.z)
        now = time.monotonic()
        self.last_ros_odom_t = now
        self.last_ekf_odom_t = now

    def _wheel_odom_cb(self, msg: Odometry) -> None:
        """Fallback to /wheel/odom when EKF /odom is inactive."""
        now = time.monotonic()
        if (now - self.last_ekf_odom_t) < 0.45:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom_x = float(p.x)
        self.odom_y = float(p.y)
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        tw = msg.twist.twist
        self.odom_vx = float(tw.linear.x)
        self.odom_vy = float(tw.linear.y)
        self.odom_wz = float(tw.angular.z)
        self.last_ros_odom_t = now

    def _yield_chassis_to_nav2(self) -> None:
        """Release /cmd_vel ownership cleanly without sending zero-twist over Nav2."""
        self.base_align_active = False
        self.base_aligned_since = None
        self.detour_active = False
        self.detour_side = 0
        self.chassis_moving = False
        self.prev_cmd_vx = 0.0
        self.prev_cmd_vy = 0.0
        self.prev_cmd_wz = 0.0
        self.cardinal_axis = ''
        self.orbit_rot_phase = False
        self.hover_settled_since = None
        if self.pick_state == 'BASE_APPROACH':
            self.pick_state = 'IDLE'

    def _publish_picker_state(
        self, state_str: str, now: float, force: bool = False
    ) -> None:
        """Broadcast coordination state on /box_arm_picker/state for FrontierAutoExplorer."""
        if (
            force
            or state_str != self.last_published_state
            or (now - self.last_state_pub_t) >= 0.25
        ):
            msg = String()
            msg.data = state_str
            self.state_pub.publish(msg)
            self.last_published_state = state_str
            self.last_state_pub_t = now

    def _effective_cam_dy(self) -> float:
        """Return effective camera Y offset + lateral grasp trim (+Y = shift gripper LEFT)."""
        y_off = (
            float(self.get_parameter('grasp_y_offset_m').value)
            if self.has_parameter('grasp_y_offset_m')
            else 0.0
        )
        cam_dy = float(self.get_parameter('cam_dy_m').value)
        return cam_dy + y_off + getattr(self, 'y_nudge_m', 0.0)

    def _grasp_target_y(self, obs_pts: list[tuple[float, float]] | None = None) -> float:
        """Target box Y in Arm Base frame: camera center unless elevated rear mast or side obs."""
        try:
            center_cam = bool(self.get_parameter('center_box_in_camera').value)
        except Exception:
            center_cam = True
        if not center_cam:
            return 0.0
        # Camera cột sau tầng 2 (cam_dx < 0, cách hộp ~70cm): lệch 3.6cm chỉ ~2.9° (~29px quanh tâm
        # ảnh) nên căn thẳng trục tay máy Y=0 (CH0=90°) vừa chính xác nhất vừa gọn giữa khung hình!
        if float(self.get_parameter('cam_dx_m').value) < 0.0:
            return 0.0
        cam_dy = self._effective_cam_dy()
        ty = clamp(cam_dy, -0.042, 0.042)
        # Nếu bên sườn có vật cản gần hướng xe cần nhích sang -> thu êm về Y=0 giữ hở an toàn
        if obs_pts and ty > 0.0:
            right_near = any(
                -0.45 <= ox <= 0.45
                and -0.52 <= oy <= -0.05
                and sdf_asymmetric_box(ox, oy) < 0.24
                for ox, oy in obs_pts
            )
            if right_near:
                return 0.0
        elif obs_pts and ty < 0.0:
            left_near = any(
                -0.45 <= ox <= 0.45
                and 0.05 <= oy <= 0.52
                and sdf_asymmetric_box(ox, oy) < 0.24
                for ox, oy in obs_pts
            )
            if left_near:
                return 0.0
        return ty

    @staticmethod
    def _nav2_footprint_clearance(xb: float, yb: float) -> float:
        """Signed clearance (m) from Nav2 6-vertex footprint ([-0.21..+0.32] x [-0.23..+0.21])."""
        x_hi = 0.32
        x_lo = -0.21
        y_hi = 0.17 if xb > 0.16 else 0.21
        y_lo = -0.23 if xb > -0.05 else -0.21
        dx = max(x_lo - xb, 0.0, xb - x_hi)
        dy = max(y_lo - yb, 0.0, yb - y_hi)
        if dx > 0.0 or dy > 0.0:
            return math.hypot(dx, dy)
        return -min(xb - x_lo, x_hi - xb, yb - y_lo, y_hi - yb)

    def _goal_pose_cb(self, _msg: PoseStamped) -> None:
        """Yield chassis immediately when user clicks 2D Goal Pose (escaping wall if wedged)."""
        now = time.monotonic()
        self.manual_goal_active = True
        self.manual_goal_click_t = now
        self.nav2_busy_until = now + 12.0
        self._yield_chassis_to_nav2()
        self._lift_arm_clear_of_cam_if_low()
        # Nếu trước đó Picker kéo xe vào sát tường hơn footprint Nav2 -> tự lùi/lách nhẹ ~1s thoát
        # vùng LETHAL để DWB/Planner lập quỹ đạo được ngay, tránh lỗi "No valid trajectories"!
        self.goal_wall_escape_until = 0.0
        if self.scan_obs_base:
            cl_pt = min(
                self.scan_obs_base,
                key=lambda p: self._nav2_footprint_clearance(p[0], p[1]),
            )
            min_fp_clr = self._nav2_footprint_clearance(cl_pt[0], cl_pt[1])
            if min_fp_clr < 0.015:
                self.goal_wall_escape_vec = escape_dir_from_obs(cl_pt[0], cl_pt[1])
                self.goal_wall_escape_until = now + 1.4
                self.get_logger().info(
                    f'>>> Xe dang sat tuong (Nav2 clr={min_fp_clr*100:+.1f}cm) -> '
                    'Tu tach tuong nhe truoc khi nhuong Nav2!'
                )
        self._publish_picker_state('YIELD_MANUAL', now, force=True)
        self._publish_box_obstacles_cloud(now, force=True)
        self.get_logger().info(
            '>>> Nhan 2D Goal Pose tu RViz2 -> Nhuong quyen banh xe cho Nav2 di chuyen!'
        )

    def _nav_vel_cb(self, msg: Twist) -> None:
        """Track manual 2D Goal Pose driving vs autonomous Frontier map exploration."""
        moving = (
            abs(float(msg.linear.x)) > 0.006
            or abs(float(msg.linear.y)) > 0.006
            or abs(float(msg.angular.z)) > 0.012
        )
        if not moving:
            return
        now = time.monotonic()
        if self.manual_goal_active and self.pick_state == 'IDLE':
            self.nav2_busy_until = max(self.nav2_busy_until, now + 3.0)
            if self.base_align_active or self.chassis_moving:
                self._yield_chassis_to_nav2()
        else:
            self.nav2_exploring_until = now + 1.0

    def _nav_status_cb(self, msg: GoalStatusArray) -> None:
        """Keep yielding chassis as long as Nav2 NavigateToPose action is ACCEPTED/EXECUTING."""
        now = time.monotonic()
        any_active = any(st.status in (1, 2) for st in msg.status_list)
        if any_active:
            if self.manual_goal_active and self.pick_state == 'IDLE':
                self.nav2_busy_until = max(self.nav2_busy_until, now + 3.0)
                if self.base_align_active or self.chassis_moving:
                    self._yield_chassis_to_nav2()
            else:
                self.nav2_exploring_until = max(self.nav2_exploring_until, now + 1.2)
        elif (
            self.manual_goal_active
            and (now - getattr(self, 'manual_goal_click_t', 0.0)) > 2.5
        ):
            self.nav2_busy_until = min(self.nav2_busy_until, now + 0.5)

    def _cancel_nav2_if_active(self) -> None:
        """Cancel any active Nav2 goal so picker can take clean ownership of /cmd_vel."""
        self.manual_goal_active = False
        self.nav2_busy_until = 0.0
        self.nav2_exploring_until = 0.0
        if self.nav_cancel_client.service_is_ready():
            self.nav_cancel_client.call_async(CancelGoal.Request())

    def _is_self_or_arm_echo(self, xb: float, yb: float) -> bool:
        """Return True if a 2D LiDAR hit falls on the robot chassis or 4-DOF arm projection."""
        if -0.19 <= xb <= 0.19 and abs(yb) <= 0.18:
            return True
        if 0.09 <= xb <= 0.255 and abs(yb) <= 0.10:
            return True
        # Phản xạ tay máy gập gọn tư thế HOME 2 bên sườn phải (+11cm, -23cm)
        if -0.155 <= xb <= 0.225 and -0.248 <= yb <= -0.165:
            return True
        mount_x = float(self.get_parameter('arm_mount_x_base_m').value)
        base_fwd = float(self.get_parameter('base_forward_deg').value)
        d0 = float(self.get_parameter('dir_ch0').value)
        ch0, ch3, ch7, ch11, _ = self.last_cmd_angles
        th1 = math.radians((ch0 - base_fwd) / d0)
        th2 = math.radians(ch3 - float(self.get_parameter('ch3_at_dh0_deg').value))
        th3 = math.radians(
            (ch7 - float(self.get_parameter('ch7_at_dh0_deg').value))
            / float(self.get_parameter('dir_ch7').value)
        )
        th4 = math.radians(
            (ch11 - float(self.get_parameter('ch11_at_dh0_deg').value))
            / float(self.get_parameter('dir_ch11').value)
        )
        r_el = 0.020 + 0.120 * math.cos(th2)
        r_wr = r_el + 0.120 * math.cos(th2 + th3)
        r_tcp = r_wr + 0.100 * math.cos(th2 + th3 + th4)
        r_max = max(0.06, r_el, r_wr, r_tcp) + 0.025
        ax1 = mount_x + r_max * math.cos(th1)
        ay1 = r_max * math.sin(th1)
        sdx = ax1 - mount_x
        sdy = ay1
        slen2 = sdx * sdx + sdy * sdy
        if slen2 > 1e-5:
            t_seg = clamp(((xb - mount_x) * sdx + yb * sdy) / slen2, 0.0, 1.0)
            px = mount_x + t_seg * sdx
            py = t_seg * sdy
            if (xb - px) ** 2 + (yb - py) ** 2 <= 0.095 ** 2:
                return True
        return False

    def _is_target_occluded_by_obstacle(self, now: float | None = None) -> bool:
        """Check whether a LiDAR obstacle or closer floor box blocks sightline to locked box."""
        if self.locked_pos_arm is None:
            return False
        mount_x = float(self.get_parameter('arm_mount_x_base_m').value)
        gx_b = float(self.locked_pos_arm[0]) + mount_x
        gy_b = float(self.locked_pos_arm[1])
        if self.scan_obs_base and not self.planner.raw_sightline_clear(
            0.0, 0.0, gx_b, gy_b, self.scan_obs_base, clearance_m=0.24
        ):
            return True
        if self.other_boxes_world:
            t_now = time.monotonic() if now is None else now
            comb = self._get_combined_obs_base(t_now, gx_b, gy_b)
            if len(comb) > len(self.scan_obs_base):
                box_pts = comb[len(self.scan_obs_base):]
                if not self.planner.raw_sightline_clear(
                    0.0, 0.0, gx_b, gy_b, box_pts, clearance_m=0.09
                ):
                    return True
        return False

    def _is_target_outside_cam_fov(self) -> bool:
        """Return True if remembered box is outside ±23.5 deg RGB lens HFOV or <13cm blind zone."""
        if self.locked_pos_arm is None:
            return False
        cam_dx = float(self.get_parameter('cam_dx_m').value) + self.x_nudge_m
        cam_dy = self._effective_cam_dy()
        eff_yaw = float(self.get_parameter('cam_yaw_deg').value) + getattr(
            self, 'yaw_nudge_deg', 0.0
        )
        lx = float(self.locked_pos_arm[0])
        ly = float(self.locked_pos_arm[1])
        dx_c = lx - cam_dx
        dy_c = ly - cam_dy
        cyw, syw = math.cos(math.radians(eff_yaw)), math.sin(math.radians(eff_yaw))
        z_cam = dx_c * cyw + dy_c * syw
        y_cam = -dx_c * syw + dy_c * cyw
        if z_cam <= 0.13:
            return True
        return abs(math.atan2(y_cam, z_cam)) >= math.radians(23.5)

    def _scan_cb(self, msg: LaserScan) -> None:
        """Extract 360-deg obstacle points in base_link & directional safety bumpers."""
        stop_d = float(self.get_parameter('safety_stop_dist_m').value)
        b_front = b_rear = b_left = b_right = False
        pts: list[tuple[float, float]] = []
        angle = float(msg.angle_min)
        inc = float(msg.angle_increment)
        for r in msg.ranges:
            if 0.14 < r < 3.40 and math.isfinite(r):
                xb = -0.010 - r * math.cos(angle)
                yb = -r * math.sin(angle)
                if not self._is_self_or_arm_echo(xb, yb):
                    pts.append((xb, yb))
                    dist_b = math.hypot(xb, yb)
                    if dist_b < stop_d:
                        if xb > 0.20 and abs(yb) < 0.15:
                            b_front = True
                        elif xb < -0.18 and abs(yb) < 0.15:
                            b_rear = True
                        if yb > 0.15 and abs(xb) < 0.16:
                            b_left = True
                        elif yb < -0.15 and abs(xb) < 0.16:
                            b_right = True
            angle += inc
        self.scan_obs_base = pts
        self.block_front = b_front
        self.block_rear = b_rear
        self.block_left = b_left
        self.block_right = b_right

    def _arm_xy_to_world(
        self,
        x_arm: float,
        y_arm: float,
        odom_pose: tuple[float, float, float] | None = None,
    ) -> tuple[float, float]:
        """Convert (x_arm, y_arm) in arm_base_link O_0 into persistent Odom world (Xw, Yw)."""
        mount_x = float(self.get_parameter('arm_mount_x_base_m').value)
        ox, oy, oyaw = (
            (self.odom_x, self.odom_y, self.odom_yaw)
            if odom_pose is None
            else odom_pose
        )
        xb = x_arm + mount_x
        yb = y_arm
        cy = math.cos(oyaw)
        sy = math.sin(oyaw)
        return (ox + xb * cy - yb * sy, oy + xb * sy + yb * cy)

    def _world_to_arm_xy(self, xw: float, yw: float) -> tuple[float, float]:
        """Project remembered Odom world (Xw, Yw) back into current live arm_base_link O_0."""
        mount_x = float(self.get_parameter('arm_mount_x_base_m').value)
        dx = xw - self.odom_x
        dy = yw - self.odom_y
        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        xb = dx * cy + dy * sy
        yb = -dx * sy + dy * cy
        return (xb - mount_x, yb)

    def _publish_planned_path(self, pts_base: list[tuple[float, float]]) -> None:
        """Publish local planned trajectory on /box_arm_picker/planned_path."""
        self.latest_planned_path = pts_base
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        for px, py in pts_base:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def _publish_box_obstacles_cloud(self, now: float, force: bool = False) -> None:
        """Publish confirmed 4cm floor boxes outside Nav2 footprint so DWB never deadlocks."""
        pub = getattr(self, 'box_cloud_pub', None)
        if pub is None:
            return
        last_t = getattr(self, 'last_box_cloud_t', 0.0)
        if not force and (now - last_t) < 0.12:
            return
        self.last_box_cloud_t = now

        centers: list[tuple[float, float]] = [
            (wx, wy) for (wx, wy, ts) in self.other_boxes_world if (now - ts) <= 12.0
        ]
        if self.manual_goal_active and self.locked_world_xy is not None:
            centers.append(self.locked_world_xy)

        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        pts_xyz: list[tuple[float, float, float]] = []
        for cx_w, cy_w in centers:
            dx = cx_w - self.odom_x
            dy = cy_w - self.odom_y
            bx = dx * cy + dy * sy
            by = -dx * sy + dy * cy
            # Không bơm hộp sát/đè footprint Nav2 (tránh khóa 1136 quỹ đạo DWB!)
            if self._nav2_footprint_clearance(bx, by) < 0.08 or math.hypot(bx, by) < 0.40:
                continue
            for k in range(8):
                ang = (2.0 * math.pi * k) / 8.0
                pts_xyz.append((
                    float(cx_w + 0.032 * math.cos(ang)),
                    float(cy_w + 0.032 * math.sin(ang)),
                    0.12,
                ))

        cloud = PointCloud2()
        cloud.header.stamp = self.get_clock().now().to_msg()
        cloud.header.frame_id = 'odom'
        cloud.height = 1
        cloud.width = len(pts_xyz)
        cloud.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = 12 * len(pts_xyz)
        cloud.is_dense = True
        cloud.data = b''.join(struct.pack('<fff', x, y, z) for x, y, z in pts_xyz)
        pub.publish(cloud)

    def _get_combined_obs_base(
        self, now: float, gx_b: float, gy_b: float
    ) -> list[tuple[float, float]]:
        """Merge LiDAR obstacles with virtual floor-box obstacles (boxes below LiDAR plane)."""
        self.other_boxes_world = [
            (wx, wy, ts) for (wx, wy, ts) in self.other_boxes_world if (now - ts) <= 45.0
        ]
        if not self.other_boxes_world:
            return self.scan_obs_base
        obs = list(self.scan_obs_base)
        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        for wx, wy, _ts in self.other_boxes_world:
            dx = wx - self.odom_x
            dy = wy - self.odom_y
            bx = dx * cy + dy * sy
            by = -dx * sy + dy * cy
            if math.hypot(bx - gx_b, by - gy_b) < 0.075:
                continue
            if bx * bx + by * by > 3.2 * 3.2:
                continue
            for k in range(8):
                ang = (2.0 * math.pi * k) / 8.0
                obs.append((bx + 0.052 * math.cos(ang), by + 0.052 * math.sin(ang)))
        return obs

    def _apply_bumper_guard(
        self,
        vx: float,
        vy: float,
        wz: float,
        gy_hint: float,
        pulse_mode: bool = False,
        obs_override: list[tuple[float, float]] | None = None,
    ) -> tuple[float, float, float]:
        """Protect protruding front arm (+31cm), rear (-21cm), & rotation via 2D swept shield."""
        h_tuple = (0.15, 0.30, 0.45) if pulse_mode else (0.18, 0.42, 0.72, 1.05)
        obs_pts = self.scan_obs_base if obs_override is None else obs_override
        svx, svy, swz, _clamped = project_safe_twist(
            vx,
            vy,
            wz,
            obs_pts,
            gy_hint=gy_hint,
            max_rev=0.11,
            d_safe=0.025,
            horizons=h_tuple,
        )
        return svx, svy, swz

    def _is_overhead_camera(self) -> bool:
        """Return True when camera is mounted overhead (rear_boom / rear_mast, cam_dx < 0)."""
        eff_cam_dx = (
            float(self.get_parameter('cam_dx_m').value)
            + float(self.get_parameter('grasp_x_offset_m').value)
            + self.x_nudge_m
        )
        return eff_cam_dx < 0.0

    def _get_standoff_bounds(self, y_arm: float = 0.0) -> tuple[float, float]:
        """Return (min_fwd_x, standoff_arm) in arm frame O_0 for current camera mount."""
        eff_cam_dx = (
            float(self.get_parameter('cam_dx_m').value)
            + float(self.get_parameter('grasp_x_offset_m').value)
            + self.x_nudge_m
        )
        raw_standoff = float(self.get_parameter('pick_standoff_x_m').value)
        if eff_cam_dx < 0.0:
            # Camera treo cao nhìn chúc xuống:
            # - Giữa tâm (|y|<8.5cm): giữ >=18.5cm khỏi bóng trụ vai
            # - Bên phải (y<-6.5cm) khi tay xếp HOME 2 (CH0<=36.5°): giữ >=21.6cm khỏi bóng tay xếp
            # - Hai bên sườn thoáng (|y|>=8.5cm): mở xuống 16.8cm cho các pha lách chéo A*
            if float(self.last_cmd_angles[0]) <= 36.5 and y_arm < -0.065:
                min_fwd_x = 0.216
            elif abs(y_arm) < 0.085:
                min_fwd_x = 0.185
            else:
                min_fwd_x = 0.168
            standoff_arm = clamp(raw_standoff, max(min_fwd_x + 0.008, 0.205), 0.246)
            return min_fwd_x, standoff_arm
        min_fwd_x = max(0.232, eff_cam_dx + 0.122)
        standoff_arm = clamp(raw_standoff, min_fwd_x + 0.010, 0.254)
        return min_fwd_x, standoff_arm

    def _is_box_graspable_now(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        approaching: bool = False,
        target_y: float = 0.0,
    ) -> bool:
        """Verify true 4-DOF IK reach (both PREGRASP & DESCEND) without narrow sweet-spot box."""
        grip_open = float(self.get_parameter('grip_open_deg').value)
        ok_grasp, _, pitch_grasp = self.solve_arm_ik(x_m, y_m, z_m, grip_open)
        if not ok_grasp or pitch_grasp > -60.0:
            return False
        ok_pre, _, _ = self._solve_ik_z_fallback(
            x_m, y_m, z_m, (0.045, 0.030, 0.020, 0.012), grip_open
        )
        if not ok_pre:
            return False

        min_x, _ = self._get_standoff_bounds(y_m)
        if self._is_overhead_camera():
            if approaching:
                # Khi xe đang lăn bánh tiến vào, đi sâu thêm ~1.2cm vào lòng vùng IK (r <= 25.0cm)
                # để khi phanh dừng không bao giờ mấp mé rìa ngoài cùng 26.2cm
                return (
                    x_m >= (min_x + 0.006)
                    and math.hypot(x_m, y_m) <= 0.250
                    and abs(y_m) <= 0.125
                )
            return x_m >= min_x and abs(y_m) <= 0.150

        x_hi = 0.258 if approaching else 0.260
        ey_lim = 0.020 if approaching else 0.026
        y_ok = (
            abs(y_m - target_y) <= ey_lim
            or (target_y > 0.015 and 0.016 <= y_m <= 0.049)
            or (target_y < -0.015 and -0.049 <= y_m <= -0.016)
        ) and abs(y_m) <= 0.049
        return min_x <= x_m <= x_hi and y_ok

    def _step_chassis_to_box(
        self, now: float, lx: float, ly: float, dt_unseen: float
    ) -> bool:
        """Navigate around obstacles via A* + Gaze-Lock, then brake as soon as inside IK reach."""
        mount_x = float(self.get_parameter('arm_mount_x_base_m').value)
        eff_cam_dx = (
            float(self.get_parameter('cam_dx_m').value)
            + float(self.get_parameter('grasp_x_offset_m').value)
            + self.x_nudge_m
        )
        min_fwd_x, standoff_arm = self._get_standoff_bounds(ly)
        gx_b = lx + mount_x
        gy_b = ly
        d_grasp_b = mount_x + standoff_arm
        obs_pts = self._get_combined_obs_base(now, gx_b, gy_b)

        # Phát hiện vật cản động / người đang tiến nhanh vào xe bằng so sánh 2 khung LiDAR
        # trong hệ thế giới odom (lưu bán kính 2.2m nhưng chỉ xét xâm nhập <26cm để tường tĩnh
        # không bao giờ "mới lọt vào vùng nhớ", và đòi >= 2 tia cùng dịch chuyển >= 5.5cm!)
        cur_scan_id = id(self.scan_obs_base)
        if cur_scan_id != self._last_scan_id:
            self._last_scan_id = cur_scan_id
            cy_w, sy_w = math.cos(self.odom_yaw), math.sin(self.odom_yaw)
            cur_world: list[tuple[float, float]] = []
            near_base_world: list[tuple[float, float, float, float, float]] = []
            for ox, oy in self.scan_obs_base:
                r2 = ox * ox + oy * oy
                if r2 <= 2.2 * 2.2:
                    wx_o = self.odom_x + ox * cy_w - oy * sy_w
                    wy_o = self.odom_y + ox * sy_w + oy * cy_w
                    cur_world.append((wx_o, wy_o))
                    if r2 <= 0.90 * 0.90:
                        d_s = sdf_asymmetric_box(ox, oy)
                        if d_s < 0.26:
                            near_base_world.append((d_s, ox, oy, wx_o, wy_o))
            dt_sc = now - self._prev_scan_world_t
            if self._prev_scan_world and 0.04 <= dt_sc <= 0.50 and near_base_world:
                near_base_world.sort(key=lambda item: item[0])
                moving_hits: list[tuple[float, float, float]] = []
                for d_s, ox, oy, wx_o, wy_o in near_base_world:
                    min_shift2 = 9.9
                    for pwx, pwy in self._prev_scan_world:
                        s2 = (wx_o - pwx) ** 2 + (wy_o - pwy) ** 2
                        if s2 < min_shift2:
                            min_shift2 = s2
                    if min_shift2 >= 0.055 * 0.055:
                        moving_hits.append((d_s, ox, oy))
                if len(moving_hits) >= 2:
                    _dm, mox, moy = moving_hits[0]
                    esc_x, esc_y = escape_dir_from_obs(mox, moy)
                    self._dyn_dodge_vec = (esc_x, esc_y)
                    self._dyn_dodge_until = now + 0.40
            self._prev_scan_world = cur_world
            self._prev_scan_world_t = now

        # Phản xạ né người đi ngang chủ động (hoặc vật cản áp sát khẩn < 1.5 cm)
        near_lidar_only = [
            p for p in self.scan_obs_base if (p[0] * p[0] + p[1] * p[1]) <= 0.85
        ]
        d_lidar_min = (
            min(sdf_asymmetric_box(p[0], p[1]) for p in near_lidar_only)
            if near_lidar_only
            else 9.9
        )
        if now < self._dyn_dodge_until or d_lidar_min < 0.015:
            if d_lidar_min < 0.015 and near_lidar_only:
                cl_l = min(near_lidar_only, key=lambda p: sdf_asymmetric_box(p[0], p[1]))
                esc_x, esc_y = escape_dir_from_obs(cl_l[0], cl_l[1])
            else:
                esc_x, esc_y = self._dyn_dodge_vec
            # Phản xạ né thuần trục mạnh nhất (Trượt ngang thuần hoặc Tiến/Lùi thuần)
            if abs(esc_y) >= abs(esc_x):
                evx, evy = 0.0, (0.13 if esc_y >= 0.0 else -0.13)
            else:
                evx, evy = (0.13 if esc_x >= 0.0 else -0.11), 0.0
            svx, svy, swz, _cl = project_safe_twist(
                evx, evy, 0.0, obs_pts, gy_hint=gy_b, max_rev=0.11,
                d_safe=0.025, horizons=(0.14, 0.30, 0.55)
            )
            acc = float(self.get_parameter('max_base_accel').value)
            dt_step = getattr(self, 'dt_fsm', 0.05)
            vx = (
                slew_limit_breakaway(svx, self.prev_cmd_vx, 0.072, 3.5 * acc, 4.5 * acc, dt_step)
                if abs(svx) > 1e-4
                else 0.0
            )
            vy = (
                slew_limit_breakaway(svy, self.prev_cmd_vy, 0.082, 3.5 * acc, 4.5 * acc, dt_step)
                if abs(svy) > 1e-4
                else 0.0
            )
            wz = (
                slew_limit_breakaway(swz, self.prev_cmd_wz, 0.058, 2.5 * acc, 4.0 * acc, dt_step)
                if abs(swz) > 1e-4
                else 0.0
            )
            self._send_chassis_vel(vx, vy, wz)
            return False

        self.planner.update_from_points(obs_pts, (gx_b, gy_b))
        target_y = self._grasp_target_y(obs_pts)
        sx, sy = self.planner.select_standoff_goal(
            gx_b, gy_b, d_grasp_b, obs_pts, prefer_side=self.detour_side
        )
        # Dịch điểm standoff đồng bộ với trục quang học cam (+target_y) để A* và pha tinh chỉnh
        # đồng nhất 100% cùng một đích (không giằng co qua lại khi gần vật cản!)
        if abs(target_y) > 1e-4:
            th_st = math.atan2(gy_b - sy, gx_b - sx)
            sx_c = sx + target_y * math.sin(th_st)
            sy_c = sy - target_y * math.cos(th_st)
            if (
                self.planner._oriented_pose_clearance(
                    sx_c, sy_c, th_st, obs_pts, (gx_b, gy_b)
                ) >= 0.030
            ):
                sx, sy = sx_c, sy_c

        def _continuous_seg_clear(
            tx_s: float, ty_s: float, min_clr: float = 0.015
        ) -> bool:
            dist_s = math.hypot(tx_s, ty_s)
            n_st = max(2, int(math.ceil(dist_s / 0.035)))
            for k in range(0, n_st + 1):
                frac = k / n_st
                px_s, py_s = tx_s * frac, ty_s * frac
                for ox, oy in obs_pts:
                    if sdf_asymmetric_box(ox - px_s, oy - py_s) < min_clr:
                        return False
            return True

        hard_clear = (
            (
                self.planner.line_free(0.0, 0.0, sx, sy, check_soft=False)
                or _continuous_seg_clear(sx, sy)
            )
            and self.planner.raw_sightline_clear(0.0, 0.0, gx_b, gy_b, obs_pts)
        )
        if hard_clear:
            self.detour_side = 0
        if dt_unseen < 0.35:
            self.search_sweep_s = 0.0
        err_arm = math.hypot(lx - standoff_arm, ly - target_y)

        yaw_box_pre = math.atan2(gy_b, gx_b)
        cam_dx_pre = lx - (float(self.get_parameter('cam_dx_m').value) + self.x_nudge_m)
        cam_dy_pre = ly - self._effective_cam_dy()
        yaw_cam_pre = (
            math.atan2(cam_dy_pre, cam_dx_pre)
            if cam_dx_pre > 0.08
            else yaw_box_pre
        )

        near_obs = any((ox * ox + oy * oy) <= 1.35 for ox, oy in obs_pts)
        tight_side_obs = any(sdf_asymmetric_box(ox, oy) < 0.12 for ox, oy in obs_pts)
        is_rolling = (
            max(
                abs(self.odom_vx),
                abs(self.odom_vy),
                abs(self.prev_cmd_vx),
                abs(self.prev_cmd_vy),
            )
            > 0.018
        )

        # Nếu hộp bị xoay chéo rõ >= 24° ở ngoài tầm (lx >= 27.5cm) trên mặt sàn thoáng:
        # Orbit căn góc bằng 2 nhịp THUẦN TRỤC luân phiên (Trượt ngang <-> Xoay tại chỗ)
        # để cả 4 bánh luôn phát 100% lực đều nhau, không đi chéo và không trôi vào vật cản!
        orb_locked = getattr(self, 'orbit_dir_locked', 0)
        skew_abs = abs(self.locked_box_skew_deg)
        skew_need = 14.0 if orb_locked != 0 else 24.0
        if skew_abs < 14.0 or near_obs:
            if orb_locked != 0 and self.orbit_align_s >= 0.4:
                self.orbit_align_s = 4.8
            self.orbit_dir_locked = 0
            self.orbit_rot_phase = False
        elif (
            dt_unseen < 1.60
            and hard_clear
            and not near_obs
            and 0.275 <= lx <= 0.78
            and abs(ly - target_y) <= 0.22
            and skew_abs >= skew_need
            and self.orbit_align_s < 4.8
        ):
            if orb_locked == 0:
                orb_locked = 1 if self.locked_box_skew_deg >= 0.0 else -1
                self.orbit_dir_locked = orb_locked
            if self.locked_world_xy is not None:
                self.last_orbited_world_xy = self.locked_world_xy
            max_wz = float(self.get_parameter('max_base_wz').value)
            if abs(yaw_cam_pre) > math.radians(11.0):
                self.orbit_rot_phase = True
            elif abs(yaw_cam_pre) <= math.radians(3.5):
                self.orbit_rot_phase = False

            if self.orbit_rot_phase:
                wz_mag = clamp(0.55 * abs(yaw_cam_pre), 0.058, max_wz)
                orb_vx, orb_vy, orb_wz = 0.0, 0.0, math.copysign(wz_mag, yaw_cam_pre)
            elif lx < 0.265:
                orb_vx, orb_vy, orb_wz = -0.072, 0.0, 0.0
            else:
                orb_vx, orb_vy, orb_wz = 0.0, -float(orb_locked) * 0.088, 0.0

            svx, svy, swz = self._apply_bumper_guard(
                orb_vx, orb_vy, orb_wz, gy_b, obs_override=obs_pts
            )
            if abs(swz) < 0.020 and abs(svy) < 0.020 and abs(svx) < 0.020:
                self.orbit_align_s = 4.8
            else:
                dt_step = getattr(self, 'dt_fsm', 0.05)
                self.orbit_align_s += dt_step
                self.detour_active = False
                acc = float(self.get_parameter('max_base_accel').value)
                vx = (
                    slew_limit_breakaway(
                        svx, self.prev_cmd_vx, 0.072, 1.5 * acc, 2.5 * acc, dt_step
                    )
                    if abs(svx) > 1e-4
                    else 0.0
                )
                vy = (
                    slew_limit_breakaway(
                        svy, self.prev_cmd_vy, 0.082, 1.5 * acc, 2.5 * acc, dt_step
                    )
                    if abs(svy) > 1e-4
                    else 0.0
                )
                wz = (
                    slew_limit_breakaway(
                        swz, self.prev_cmd_wz, 0.058, 1.2 * acc, 2.5 * acc, dt_step
                    )
                    if abs(swz) > 1e-4
                    else 0.0
                )
                self._send_chassis_vel(vx, vy, wz)
                return False

        # Nếu hộp đã nằm trọn trong tầm vươn IK thực tế của cánh tay -> phanh dừng gắp luôn!
        # (Khi xe nhích vào từ xa, yêu cầu tiến sâu lx <= 25.0cm tránh dừng mấp mé rìa 26cm)
        approaching_chk = (is_rolling or lx > 0.250) and not tight_side_obs
        if (
            dt_unseen < 1.60
            and self._is_box_graspable_now(
                lx,
                ly,
                self.locked_z_arm,
                approaching=approaching_chk,
                target_y=target_y,
            )
            and self.planner.raw_sightline_clear(0.0, 0.0, gx_b, gy_b, obs_pts, clearance_m=0.12)
        ):
            self.detour_active = False
            self.stall_stop_s = 0.0
            self._publish_planned_path([(0.0, 0.0), (0.0, 0.0)])
            self._send_chassis_vel(0.0, 0.0, 0.0)
            return True

        # Giai đoạn tinh chỉnh êm 3 tầng (xa nhanh -> gần nhích nhịp ngắn phá ma sát lăn ngang)
        direct_tx = lx - standoff_arm
        direct_ty = ly - target_y
        nudge_ty = (
            0.0
            if (self._is_overhead_camera() and abs(ly) <= 0.105)
            else direct_ty
        )
        angled_detour_standoff = math.hypot(sx - direct_tx, sy - direct_ty) > 0.065
        direct_standoff_ok = _continuous_seg_clear(
            direct_tx, nudge_ty, min_clr=0.026
        ) or (
            _continuous_seg_clear(direct_tx, direct_ty, min_clr=0.015)
            and (
                not angled_detour_standoff
                or (lx < min_fwd_x and abs(direct_ty) <= 0.065)
            )
        )
        nudge_ok = (
            (err_arm <= 0.45 and abs(direct_ty) <= 0.15 and direct_standoff_ok)
            if near_obs
            else (err_arm <= 0.50)
        )
        if hard_clear and dt_unseen < 1.60 and nudge_ok:
            aligned, vx, vy, wz = self._compute_base_nudge(lx, ly, target_y_override=target_y)
            if aligned:
                self.detour_active = False
                self.stall_stop_s = 0.0
                self._publish_planned_path([(0.0, 0.0), (sx, sy)])
                self._send_chassis_vel(0.0, 0.0, 0.0)
                return True
            svx, svy, swz = self._apply_bumper_guard(
                vx, vy, wz, gy_b, pulse_mode=True, obs_override=obs_pts
            )
            vy_clipped_by_obs = abs(vy) > 0.020 and abs(svy) < 0.65 * abs(vy)
            side_blocked = abs(vy) > 0.04 and abs(svy) < 0.015 and abs(ly - target_y) > 0.10
            if (
                (abs(svx) < 1e-4 and abs(svy) < 1e-4 and abs(swz) < 1e-4)
                or (vy_clipped_by_obs and abs(vx) <= 0.055)
            ):
                if self._is_box_graspable_now(
                    lx, ly, self.locked_z_arm, approaching=False, target_y=target_y
                ):
                    self.detour_active = False
                    self.stall_stop_s = 0.0
                    self._send_chassis_vel(0.0, 0.0, 0.0)
                    return True
            if not side_blocked:
                self.detour_active = False
                self.stall_stop_s = 0.0
                self._publish_planned_path([(0.0, 0.0), (sx, sy)])
                self._run_pulse_nudge(now, svx, svy, swz)
                return False

        # Giai đoạn chạy quỹ đạo cong A* vòng tránh vật cản / tiếp cận từ xa + nhớ Odom
        self.detour_active = True
        planned = self.planner.plan(sx, sy, prefer_side=self.detour_side)
        self._publish_planned_path(planned)
        # Tự thu ngắn lookahead ở khúc cua gấp 90° nếu đoạn 38cm cắt qua góc tường
        wx, wy = self.planner.lookahead_point(planned, 0.38)
        if not self.planner.line_free(0.0, 0.0, wx, wy, check_soft=False):
            wx2, wy2 = self.planner.lookahead_point(planned, 0.24)
            if self.planner.line_free(0.0, 0.0, wx2, wy2, check_soft=False):
                wx, wy = wx2, wy2
            else:
                wx, wy = self.planner.lookahead_point(planned, 0.16)
        if self.detour_side == 0 and abs(wy) > 0.06:
            self.detour_side = 1 if wy > 0.0 else -1
        wp_dist = math.hypot(wx, wy)
        goal_dist = math.hypot(sx, sy)
        yaw_box = math.atan2(gy_b, gx_b)

        max_wz = float(self.get_parameter('max_base_wz').value)
        cam_dx_lens = lx - (float(self.get_parameter('cam_dx_m').value) + self.x_nudge_m)
        cam_dy_lens = ly - self._effective_cam_dy()
        yaw_cam = (
            math.atan2(cam_dy_lens, cam_dx_lens)
            if cam_dx_lens > 0.08
            else yaw_box
        )
        yaw_target = (
            math.atan2(ly - target_y, cam_dx_lens)
            if (cam_dx_lens > 0.14 and abs(target_y) > 1e-4)
            else yaw_box
        )

        def _damped_wz(kp_g: float, err_ang: float, dead_rad: float = 0.05) -> float:
            if abs(err_ang) < dead_rad:
                return 0.0
            return clamp(kp_g * err_ang - 0.22 * self.prev_cmd_wz, -max_wz, max_wz)

        sightline_clear = self.planner.raw_sightline_clear(
            0.0, 0.0, gx_b, gy_b, obs_pts, clearance_m=0.14
        )
        in_close_nose_blind = (
            1.60 <= dt_unseen <= 5.5
            and hard_clear
            and (-0.05 <= lx <= 0.250)
            and abs(ly) <= 0.22
        )
        can_face_box_now = (hard_clear and not angled_detour_standoff) or goal_dist <= 0.14
        # Khi lỡ quay quá độ (kể cả 135°-180° làm hộp rơi ra sau mặt phẳng camera):
        # xoay có giảm chấn PD êm đưa hộp vào sâu trong vùng nhìn (±15° thay vì dừng sát mép 22°)!
        over_rot_recover = (
            dt_unseen >= 1.60
            and not in_close_nose_blind
            and can_face_box_now
            and self.search_sweep_s <= 0.0
            and abs(yaw_cam) > math.radians(15.0)
            and sightline_clear
        )
        if over_rot_recover:
            rot_cap = min(0.12, 1.2 * max_wz)
            rot_wz = clamp(0.55 * yaw_cam - 0.16 * self.prev_cmd_wz, -rot_cap, rot_cap)
            if abs(rot_wz) < 0.055:
                rot_wz = 0.055 if yaw_cam >= 0.0 else -0.055
            rvx, rvy, rwz = self._apply_bumper_guard(
                0.0, 0.0, rot_wz, gy_b, obs_override=obs_pts
            )
            if abs(rwz) >= 0.02 or abs(rvx) >= 0.02 or abs(rvy) >= 0.02:
                acc = float(self.get_parameter('max_base_accel').value)
                dt_step = getattr(self, 'dt_fsm', 0.05)
                vx = slew_limit_breakaway(rvx, self.prev_cmd_vx, 0.072, acc, 2.2 * acc, dt_step)
                vy = slew_limit_breakaway(
                    rvy, self.prev_cmd_vy, 0.082, 0.85 * acc, 2.2 * acc, dt_step
                )
                wz = slew_limit_breakaway(
                    rwz, self.prev_cmd_wz, 0.058, 0.85 * acc, 2.4 * acc, dt_step
                )
                self._send_chassis_vel(vx, vy, wz)
                return False

        # Quét tìm chủ động êm (<= 0.10 rad/s) bao phủ ±25° + ±29° FOV = ±54° chống trôi góc Odom!
        active_search_sweep = (
            dt_unseen >= 1.85
            and not in_close_nose_blind
            and can_face_box_now
            and sightline_clear
            and (self.search_sweep_s > 0.0 or abs(yaw_cam) <= math.radians(15.0))
            and self.search_sweep_s < 12.6
            and math.hypot(lx, ly) <= 1.80
        )
        if active_search_sweep:
            dt_step = getattr(self, 'dt_fsm', 0.05)
            self.search_sweep_s += dt_step
            rot_cap = min(0.10, max_wz)
            # Quét +25° trong 4.4s đầu, rồi đảo êm qua -22° trong 8.2s tiếp theo (vẫn trong FOV!)
            sweep_dir = 1.0 if self.search_sweep_s < 4.4 else -1.0
            raw_wz = sweep_dir * rot_cap
            svx, svy, swz = self._apply_bumper_guard(
                0.0, 0.0, raw_wz, gy_b, obs_override=obs_pts
            )
            acc = float(self.get_parameter('max_base_accel').value)
            vx = slew_limit_breakaway(svx, self.prev_cmd_vx, 0.072, acc, 2.5 * acc, dt_step)
            vy = slew_limit_breakaway(svy, self.prev_cmd_vy, 0.082, 0.85 * acc, 2.5 * acc, dt_step)
            wz = slew_limit_breakaway(swz, self.prev_cmd_wz, 0.058, 0.80 * acc, 2.4 * acc, dt_step)
            self._send_chassis_vel(vx, vy, wz)
            return False

        close_blind_recover = (
            dt_unseen >= 1.60
            and hard_clear
            and (-0.05 <= lx <= 0.46)
            and abs(ly) <= 0.28
        )
        if close_blind_recover:
            # Camera treo cao không bị mù ở 18.5..25cm -> KHÔNG BAO GIỜ ép lùi giả ra 25.5cm
            # nếu hộp theo Odom đã trong tầm IK; chỉ lùi về standoff (22cm) khi trôi < min_fwd_x!
            if self._is_overhead_camera():
                rec_x = (
                    standoff_arm
                    if lx < min_fwd_x
                    else lx
                )
                lat_recover_th = 0.125
            else:
                rec_x = clamp(
                    max(0.255, standoff_arm + 0.020, eff_cam_dx + 2.1 * abs(ly)),
                    0.255,
                    0.50,
                )
                lat_recover_th = 0.030
            raw_vx, raw_vy, raw_wz = 0.0, 0.0, 0.0
            if abs(yaw_box) > 0.22:
                raw_wz = math.copysign(clamp(0.42 * abs(yaw_box), 0.058, max_wz), yaw_box)
            elif (rec_x - lx) > 0.015:
                raw_vx = -clamp(0.95 * (rec_x - lx), 0.072, 0.095)
            elif abs(ly) > lat_recover_th:
                raw_vy = math.copysign(clamp(0.95 * abs(ly), 0.082, 0.105), ly)
        elif goal_dist <= 0.12:
            if dt_unseen >= 1.60:
                if lx < 0.18 and abs(ly) < 0.16:
                    raw_vx, raw_vy, raw_wz = -0.072, 0.0, 0.0
                else:
                    raw_vx, raw_vy = 0.0, 0.0
                    raw_wz = (
                        math.copysign(clamp(0.50 * abs(yaw_cam), 0.058, max_wz), yaw_cam)
                        if abs(yaw_cam) > 0.07
                        else 0.0
                    )
            else:
                # Tới điểm standoff: nếu đã trong tầm vươn IK thì dừng bánh gắp ngay!
                if self._is_box_graspable_now(
                    lx,
                    ly,
                    self.locked_z_arm,
                    approaching=(is_rolling or lx > 0.250),
                    target_y=target_y,
                ):
                    self.detour_active = False
                    self.stall_stop_s = 0.0
                    self._send_chassis_vel(0.0, 0.0, 0.0)
                    return True
                ey_s = ly - target_y
                ey_dead = 0.120 if self._is_overhead_camera() else 0.018
                r_cur = math.hypot(lx, ly)
                wz_cap_st = max_wz if (near_obs or angled_detour_standoff) else 0.080
                rot_th = 0.05 if self.cardinal_axis == 'wz' else 0.13

                # Thuần trục 100%: (1) Xoay hướng hộp -> (2) Trượt ngang -> (3) Tiến/Lùi
                raw_vx, raw_vy, raw_wz = 0.0, 0.0, 0.0
                if abs(yaw_target) > rot_th:
                    raw_wz = math.copysign(
                        clamp(0.45 * abs(yaw_target), 0.058, wz_cap_st), yaw_target
                    )
                elif not angled_detour_standoff and (
                    abs(ey_s) > ey_dead
                    or (
                        self._is_overhead_camera()
                        and r_cur > 0.248
                        and abs(ly) > 0.075
                        and lx <= 0.246
                    )
                ):
                    mag_vy = clamp(0.50 * abs(ey_s) + 0.058, 0.082, 0.105)
                    raw_vy = mag_vy if ey_s > 0.0 else -mag_vy
                elif lx > 0.246 or (
                    self._is_overhead_camera()
                    and r_cur > 0.248
                    and lx > (min_fwd_x + 0.018)
                ):
                    raw_vx = clamp(0.50 * max(0.0, lx - standoff_arm) + 0.054, 0.072, 0.095)
                elif lx < (min_fwd_x + 0.006):
                    raw_vx = -clamp(0.50 * max(0.0, standoff_arm - lx) + 0.054, 0.072, 0.090)
        elif wp_dist > 1e-3:
            max_vx = float(self.get_parameter('max_base_vx').value)
            max_vy = float(self.get_parameter('max_base_vy').value)
            spd = (
                clamp(0.70 * goal_dist, 0.095, max_vx)
                if goal_dist >= 0.40
                else clamp(0.45 * goal_dist + 0.045, 0.070, 0.115)
            )
            # Điều hướng A* chữ L 4 hướng thuần (KHÔNG ĐI CHÉO):
            #   - Khi đang đi vòng né vật cản (angled_detour_standoff / not hard_clear):
            #     đi chữ L (Trượt ngang vy -> Tiến thẳng vx) tới standoff trước, KHÔNG xoay mũi
            #     sớm về phía hộp để tránh chĩa ngược mũi xe vào vật cản gây xoắn ốc!
            #   - Khi đường thẳng tới hộp đã thoáng: Xoay hướng hộp -> Trượt ngang -> Tiến thẳng.
            rot_enter = 0.24
            rot_exit = 0.075
            need_rot = can_face_box_now and (
                abs(yaw_target) > rot_exit
                if self.cardinal_axis == 'wz'
                else abs(yaw_target) > rot_enter
            )
            fwd_blocked = not self.planner.line_free(
                0.0, 0.0, clamp(wx, 0.12, 0.28), 0.0, check_soft=False
            )
            lat_enter = abs(wy) > 0.095 and (abs(wy) >= 0.58 * abs(wx) or fwd_blocked)
            lat_keep = self.cardinal_axis == 'vy' and abs(wy) > 0.045
            raw_vx, raw_vy, raw_wz = 0.0, 0.0, 0.0
            if need_rot:
                raw_wz = math.copysign(
                    clamp(0.45 * abs(yaw_target), 0.058, max_wz), yaw_target
                )
            elif lat_enter or lat_keep:
                vy_spd = clamp(max(0.082, spd), 0.082, max_vy)
                raw_vy = vy_spd if wy > 0.0 else -vy_spd
            elif abs(wx) > 0.025:
                vx_spd = clamp(max(0.072, spd), 0.072, max_vx)
                raw_vx = vx_spd if wx >= 0.0 else -min(0.10, vx_spd)
            elif abs(wy) > 0.040:
                raw_vy = 0.082 if wy > 0.0 else -0.082
        else:
            raw_vx, raw_vy = 0.0, 0.0
            raw_wz = (
                math.copysign(clamp(0.38 * abs(yaw_target), 0.055, 0.080), yaw_target)
                if abs(yaw_target) > 0.06
                else 0.0
            )

        vx, vy, wz = self._apply_bumper_guard(
            raw_vx, raw_vy, raw_wz, gy_b, obs_override=obs_pts
        )
        stopped_by_guard = (
            abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(wz) < 1e-4
        )
        dt_step = getattr(self, 'dt_fsm', 0.05)
        if stopped_by_guard:
            if dt_unseen < 1.60 and self._is_box_graspable_now(
                lx, ly, self.locked_z_arm, approaching=False, target_y=target_y
            ):
                self.detour_active = False
                self.stall_stop_s = 0.0
                self._send_chassis_vel(0.0, 0.0, 0.0)
                return True
            self.stall_stop_s += dt_step
            # Sau 0.6s bị vật cản mới chặn hướng vòng cũ -> reset hướng detour để A* thử phía mở
            if self.stall_stop_s >= 0.60 and self.detour_side != 0:
                self.detour_side = 0
        else:
            self.stall_stop_s = 0.0

        if (
            close_blind_recover
            and stopped_by_guard
            and obs_pts
        ):
            cox, coy = min(obs_pts, key=lambda p: sdf_asymmetric_box(p[0], p[1]))
            ex, ey = escape_dir_from_obs(cox, coy)
            esc_vx = (0.085 if ex >= 0.0 else -0.085) if abs(ex) >= abs(ey) else 0.0
            esc_vy = (0.090 if ey >= 0.0 else -0.090) if abs(ey) > abs(ex) else 0.0
            vx, vy, wz = self._apply_bumper_guard(
                esc_vx, esc_vy, 0.0, gy_b, obs_override=obs_pts
            )
        max_wv = float(self.get_parameter('max_wheel_speed_m_s').value)
        vx, vy, wz = scale_holonomic_wheel_cap(vx, vy, wz, max_wv)
        acc = float(self.get_parameter('max_base_accel').value)
        dec_mult = 3.5 if stopped_by_guard else 1.8
        vx = (
            slew_limit_breakaway(vx, self.prev_cmd_vx, 0.072, 1.4 * acc, dec_mult * acc, dt_step)
            if abs(vx) > 1e-4
            else 0.0
        )
        vy = (
            slew_limit_breakaway(vy, self.prev_cmd_vy, 0.082, 1.4 * acc, dec_mult * acc, dt_step)
            if abs(vy) > 1e-4
            else 0.0
        )
        wz = (
            slew_limit_breakaway(wz, self.prev_cmd_wz, 0.058, 1.1 * acc, 2.5 * acc, dt_step)
            if abs(wz) > 1e-4
            else 0.0
        )
        self._send_chassis_vel(vx, vy, wz)
        return False

    def _stop_chassis(self) -> None:
        """Immediately brake all 4 Mecanum wheels."""
        self.base_align_active = False
        self.base_aligned_since = None
        self.detour_active = False
        self.detour_side = 0
        self._send_chassis_vel(0.0, 0.0, 0.0, force_stop=True)

    def _compute_base_nudge(
        self, tx: float, ty: float, target_y_override: float | None = None
    ) -> tuple[bool, float, float, float]:
        """Compute decisive anti-stiction Mecanum velocity into 4-DOF IK workspace."""
        overhead = self._is_overhead_camera()
        min_fwd_x, standoff = self._get_standoff_bounds(ty)
        rev_trig_x = (min_fwd_x + 0.004) if overhead else max(0.230, min_fwd_x - 0.004)
        target_y = (
            self._grasp_target_y()
            if target_y_override is None
            else float(target_y_override)
        )
        # Khi Odom 40Hz đang sống (và vị trí hộp được chiếu liên tục 20Hz theo Odom),
        # chỉ cần bù quãng trượt phanh vật lý ngắn (~0.06s ≈ 4mm) thay vì 0.18s ảnh cũ!
        now_nudge = time.monotonic()
        odom_live = (now_nudge - max(self.last_ros_odom_t, self.last_serial_odom_t)) < 0.50
        lead_s = 0.06 if odom_live else 0.18
        fwd_spd = max(0.0, self.prev_cmd_vx, self.odom_vx)
        is_rolling = (
            max(
                abs(self.odom_vx),
                abs(self.odom_vy),
                abs(self.prev_cmd_vx),
                abs(self.prev_cmd_vy),
            )
            > 0.018
        )
        tx_eff = tx - fwd_spd * lead_s if fwd_spd > 0.015 else tx
        if self._is_box_graspable_now(
            tx,
            ty,
            self.locked_z_arm,
            approaching=(is_rolling or tx > 0.250),
            target_y=target_y,
        ) and self._is_box_graspable_now(
            tx_eff, ty, self.locked_z_arm, approaching=False, target_y=target_y
        ):
            return True, 0.0, 0.0, 0.0

        ex = tx_eff - standoff
        ey = ty - target_y
        y_tol = 0.105 if overhead else 0.018
        y_ok_band = (
            abs(ty) <= 0.105
            if overhead
            else (
                (
                    abs(ey) <= y_tol
                    or (target_y > 0.015 and 0.016 <= ty <= 0.049)
                    or (target_y < -0.015 and -0.049 <= ty <= -0.016)
                )
                and abs(ty) <= 0.049
            )
        )
        x_hi_stop = 0.246 if overhead else (standoff + 0.012)
        r_eff = math.hypot(tx_eff, ty)
        r_raw = math.hypot(tx, ty)
        outside_radial_ik = overhead and (r_eff > 0.248 or r_raw > 0.250)

        # Tách trục 100% ở mọi cự ly (chỉ Xoay, hoặc Trượt ngang, hoặc Tiến/Lùi — KHÔNG ĐI CHÉO!)
        if tx > 0.48 and abs(ey) > 0.16:
            ang_e = math.atan2(ey, tx)
            wz = math.copysign(clamp(0.40 * abs(ang_e), 0.058, 0.085), ang_e)
            return False, 0.0, 0.0, wz

        need_vy = not y_ok_band or (outside_radial_ik and abs(ty) > 0.065 and tx_eff <= x_hi_stop)
        need_vx_fwd = (
            tx_eff > x_hi_stop
            or (outside_radial_ik and tx_eff > max(0.236, min_fwd_x + 0.020))
            or (not overhead and ex > 0.012 and tx > min_fwd_x)
        )
        need_vx_rev = (tx < rev_trig_x or tx_eff < rev_trig_x) and not need_vx_fwd

        if need_vy and (
            not (need_vx_fwd or need_vx_rev)
            or tx_eff <= x_hi_stop
            or abs(ey) > (y_tol + 0.020)
        ):
            mag_y = clamp(0.50 * abs(ey) + 0.064, 0.082, 0.115)
            return False, 0.0, (mag_y if ey > 0.0 else -mag_y), 0.0
        if need_vx_fwd:
            vx = clamp(0.50 * max(0.0, ex) + 0.056, 0.072, 0.130)
            return False, vx, 0.0, 0.0
        if need_vx_rev:
            vx = -clamp(0.50 * abs(ex) + 0.056, 0.072, 0.100)
            return False, vx, 0.0, 0.0
        if need_vy:
            mag_y = clamp(0.50 * abs(ey) + 0.064, 0.082, 0.115)
            return False, 0.0, (mag_y if ey > 0.0 else -mag_y), 0.0

        if self._is_box_graspable_now(
            tx, ty, self.locked_z_arm, approaching=False, target_y=target_y
        ):
            return True, 0.0, 0.0, 0.0
        return False, (0.072 if tx >= standoff else -0.072), 0.0, 0.0

    def _run_pulse_nudge(self, now: float, vx: float, vy: float, wz: float) -> None:
        """Drive smoothly at >=breakaway speed with 20Hz live Odom brake (pulse if Odom dead)."""
        acc = float(self.get_parameter('max_base_accel').value)
        max_wv = float(self.get_parameter('max_wheel_speed_m_s').value)
        dt_step = getattr(self, 'dt_fsm', 0.05)
        vx, vy, wz = scale_holonomic_wheel_cap(vx, vy, wz, max_wv)
        odom_live = (now - max(self.last_ros_odom_t, self.last_serial_odom_t)) < 0.50
        is_close_micro = (not odom_live) and max(abs(vx), abs(vy)) <= 0.088 and abs(wz) < 0.025
        if is_close_micro:
            if self.nudge_cycle_t0 <= 0.0:
                self.nudge_cycle_t0 = now
                self.nudge_pulse_paused = False
                self.nudge_pulse_start_xy = (self.odom_x, self.odom_y)
            dt_phase = now - self.nudge_cycle_t0
            if not self.nudge_pulse_paused:
                moved_m = math.hypot(
                    self.odom_x - self.nudge_pulse_start_xy[0],
                    self.odom_y - self.nudge_pulse_start_xy[1],
                )
                if (dt_phase >= 0.16 and moved_m >= 0.012) or dt_phase >= 0.42:
                    self.nudge_pulse_paused = True
                    self.nudge_cycle_t0 = now
                    self._send_chassis_vel(0.0, 0.0, 0.0)
                    return
                svx = slew_limit_breakaway(
                    vx, self.prev_cmd_vx, 0.072, 4.5 * acc, 4.0 * acc, dt_step
                )
                svy = slew_limit_breakaway(
                    vy, self.prev_cmd_vy, 0.082, 4.5 * acc, 4.0 * acc, dt_step
                )
                self._send_chassis_vel(svx, svy, 0.0)
                return
            if dt_phase < 0.24:
                self._send_chassis_vel(0.0, 0.0, 0.0)
                return
            self.nudge_pulse_paused = False
            self.nudge_cycle_t0 = now
            self.nudge_pulse_start_xy = (self.odom_x, self.odom_y)
            svx = slew_limit_breakaway(
                vx, self.prev_cmd_vx, 0.072, 4.5 * acc, 4.0 * acc, dt_step
            )
            svy = slew_limit_breakaway(
                vy, self.prev_cmd_vy, 0.082, 4.5 * acc, 4.0 * acc, dt_step
            )
            self._send_chassis_vel(svx, svy, 0.0)
            return
        self.nudge_cycle_t0 = 0.0
        self.nudge_pulse_paused = False
        svx = slew_limit_breakaway(vx, self.prev_cmd_vx, 0.072, 1.25 * acc, 2.5 * acc, dt_step)
        svy = slew_limit_breakaway(vy, self.prev_cmd_vy, 0.082, 1.15 * acc, 2.5 * acc, dt_step)
        swz = slew_limit_breakaway(wz, self.prev_cmd_wz, 0.058, 0.85 * acc, 2.6 * acc, dt_step)
        self._send_chassis_vel(svx, svy, swz)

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

        # Ưu tiên chụp thẳng từ trên xuống (-90°), quét mịn từng 2° để đạt trọn tầm xa 29cm
        pitch_cands = [-90.0]
        for step_d in range(2, 92, 2):
            if -90.0 + step_d <= 0.0:
                pitch_cands.append(-90.0 + step_d)
            if -90.0 - step_d >= -124.0:
                pitch_cands.append(-90.0 - step_d)

        for pitch_deg in pitch_cands:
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

    def _depth_cb(self, msg: Image) -> None:
        try:
            d_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if bool(self.get_parameter('flip_camera_180').value):
                d_img = cv2.rotate(d_img, cv2.ROTATE_180)
            self.depth_img = d_img
        except Exception:
            pass

    def _compressed_cb(self, msg: CompressedImage) -> None:
        self.received_ros_color = True
        cap_ts = time.monotonic()
        cap_odom = (self.odom_x, self.odom_y, self.odom_yaw)
        d_snap = self.depth_img
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            self._submit_vision_frame(bgr, d_snap, msg.header, cap_ts, cap_odom)

    def _color_cb(self, msg: Image) -> None:
        self.received_ros_color = True
        cap_ts = time.monotonic()
        cap_odom = (self.odom_x, self.odom_y, self.odom_yaw)
        d_snap = self.depth_img
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self._submit_vision_frame(bgr, d_snap, msg.header, cap_ts, cap_odom)
        except Exception:
            pass

    def _check_hybrid_v4l2_rgb(self) -> None:
        """Open V4L2 RGB + UVC shadow-lift alongside OpenNI2 Depth if libuvc color is silent."""
        if self.received_ros_color or self.v4l2_hybrid_active:
            return
        if (time.monotonic() - self.node_t0) < 1.2:
            return
        cam_idx = int(self.get_parameter('webcam_index').value)
        self.v4l2_hybrid_active = True
        self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(cam_idx)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        apply_v4l2_shadow_lift(cam_idx)
        self.cam_timer = self.create_timer(1.0 / 15.0, self._webcam_loop)
        self.get_logger().info(
            f'Hybrid RGB-D active: V4L2 RGB (/dev/video{cam_idx}, Gamma=155) '
            '+ OpenNI2 16-bit Depth (/camera/depth/image_raw)!'
        )

    def _webcam_loop(self) -> None:
        if self.v4l2_hybrid_active and self.received_ros_color:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            return
        if self.cap is not None and self.cap.isOpened():
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                cap_ts = time.monotonic()
                cap_odom = (self.odom_x, self.odom_y, self.odom_yaw)
                d_snap = self.depth_img
                hdr = PoseStamped().header
                hdr.stamp = self.get_clock().now().to_msg()
                hdr.frame_id = 'camera_color_optical_frame'
                self._submit_vision_frame(bgr, d_snap, hdr, cap_ts, cap_odom)

    @staticmethod
    def _hud_buttons(
        arm_on: bool = True,
    ) -> list[tuple[int, int, int, int, str, str, tuple[int, int, int]]]:
        """Return clickable bottom toolbar buttons (x1, y1, x2, y2, label, cmd, bgr)."""
        arm_lbl = 'TAY:ON' if arm_on else 'TAY:OFF'
        arm_col = (30, 155, 50) if arm_on else (35, 35, 210)
        specs = [
            (arm_lbl, 'toggle_arm', arm_col),
            ('GAP[G]', 'grasp', (35, 165, 45)),
            ('XE[B]', 'toggle_base', (45, 145, 115)),
            ('IK[K]', 'test_ik', (195, 130, 20)),
            ('KEP[C]', 'clamp', (95, 155, 35)),
            ('MO[O]', 'open', (25, 140, 230)),
            ('H1[1]', 'home1', (160, 110, 35)),
            ('H2[2]', 'home2', (175, 80, 120)),
            ('Z-[[]', 'z_down', (85, 85, 95)),
            ('Z+[]]', 'z_up', (85, 85, 95)),
            ('THA[S]', 'relax', (40, 45, 195)),
        ]
        btns = []
        w_btn = 55
        gap = 3
        x = 2
        for lbl, cmd, col in specs:
            btns.append((x, 442, x + w_btn, 477, lbl, cmd, col))
            x += w_btn + gap
        return btns

    @staticmethod
    def _key_to_cmd(key: int) -> str | None:
        """Map OpenCV ASCII key code to picker command string."""
        key_map = {
            ord('e'): 'toggle_arm', ord('E'): 'toggle_arm',
            ord('x'): 'arm_kill', ord('X'): 'arm_kill',
            ord('g'): 'grasp', ord('G'): 'grasp', ord(' '): 'grasp',
            ord('b'): 'toggle_base', ord('B'): 'toggle_base',
            ord('k'): 'test_ik', ord('K'): 'test_ik',
            ord('c'): 'clamp', ord('C'): 'clamp',
            ord('p'): 'auto_pick', ord('P'): 'auto_pick',
            ord('t'): 'track', ord('T'): 'track',
            ord('o'): 'open', ord('O'): 'open',
            ord('1'): 'home1',
            ord('2'): 'home2', ord('h'): 'home', ord('H'): 'home',
            ord('s'): 'relax', ord('S'): 'relax',
            ord('a'): 'auto_lock', ord('A'): 'auto_lock',
            ord('f'): 'filter', ord('F'): 'filter',
            ord('['): 'z_down', ord(']'): 'z_up',
            ord('u'): 'x_far', ord('U'): 'x_far',
            ord('j'): 'x_near', ord('J'): 'x_near',
            ord(';'): 'y_left', ord("'"): 'y_right',
            ord('-'): 'pitch_down', ord('='): 'pitch_up',
            ord(','): 'grip_tighter', ord('.'): 'grip_looser',
            ord('v'): 'flip_cam', ord('V'): 'flip_cam',
        }
        return key_map.get(key)

    def _draw_hud_buttons(self, img: np.ndarray) -> np.ndarray:
        """Overlay clickable control buttons along bottom bar (y=440..480)."""
        out = img.copy()
        cv2.rectangle(out, (0, 438), (640, 480), (18, 18, 18), -1)
        now = time.monotonic()
        flash_cmd, flash_t0 = getattr(self, 'last_btn_flash', ('', 0.0))
        arm_on = getattr(self, 'arm_enabled', True)
        for x1, y1, x2, y2, lbl, cmd, col in self._hud_buttons(arm_on):
            active = (cmd == flash_cmd) and ((now - flash_t0) < 0.35)
            fill = (60, 235, 255) if active else col
            txt_c = (15, 15, 15) if active else (255, 255, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(out, (x1, y1), (x2, y2), (220, 220, 220), 1)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)
            tx = x1 + max(2, (x2 - x1 - tw) // 2)
            ty = y1 + (y2 - y1 + th) // 2
            cv2.putText(out, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.33, txt_c, 1)
        return out

    def _send_viewer_cmd(self, cmd_str: str) -> None:
        """Publish viewer command to Pi 5 and log confirmation on Laptop terminal."""
        out = String()
        out.data = cmd_str
        self.viewer_cmd_pub.publish(out)
        self.last_btn_flash = (cmd_str, time.monotonic())
        self.get_logger().info(f'>>> Da gui lenh dieu khien sang Pi 5: [{cmd_str}]')

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        arm_on = getattr(self, 'arm_enabled', True)
        if self.camera_mode == 'pi_viewer':
            if event == cv2.EVENT_LBUTTONDOWN:
                for bx1, by1, bx2, by2, _lbl, bcmd, _col in self._hud_buttons(arm_on):
                    if bx1 <= x <= bx2 and by1 <= y <= by2:
                        if bcmd == 'toggle_arm':
                            self.arm_enabled = not self.arm_enabled
                        self._send_viewer_cmd(bcmd)
                        return
                self._send_viewer_cmd(f'click:{int(x)},{int(y)}')
            elif event == cv2.EVENT_RBUTTONDOWN:
                self._send_viewer_cmd('unlock')
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            for bx1, by1, bx2, by2, _lbl, bcmd, _col in self._hud_buttons(arm_on):
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    m = String()
                    m.data = bcmd
                    self._ext_cmd_cb(m)
                    return
            self.pending_click = (int(x), int(y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._stop_chassis()
            self.locked_pos_arm = None
            self.locked_world_xy = None
            self.latest_planned_path = []
            self.stable_lock_frames = 0
            self.user_pinned_target = False
            self.near_switch_streak = 0
            self.other_boxes_world.clear()
            self.live_track_hover = False

    def _viewer_status_cb(self, msg: String) -> None:
        """Mirror Pi 5 live arm ON/OFF state onto Laptop viewer toolbar button."""
        txt = msg.data
        if 'Tay[E]:OFF' in txt:
            self.arm_enabled = False
        elif 'Tay[E]:ON' in txt:
            self.arm_enabled = True

    def _pi_viewer_cb(self, msg: CompressedImage) -> None:
        """Decode compressed HUD frame streamed from Raspberry Pi 5."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        vis = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if vis is not None:
            self.latest_viewer_vis = vis

    def _viewer_gui_pump(self) -> None:
        """Pump OpenCV window events at 33Hz and handle both key presses & button clicks."""
        if self.latest_viewer_vis is None:
            return
        if not self.gui_ready:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 900, 680)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.gui_ready = True
        shown = self._draw_hud_buttons(self.latest_viewer_vis)
        cv2.imshow(self.window_name, shown)
        raw_key = cv2.waitKey(1)
        if raw_key == -1:
            return
        mapped = self._key_to_cmd(raw_key & 0xFF)
        if mapped is not None:
            self._send_viewer_cmd(mapped)

    def _apply_ik_in_place(self) -> None:
        """Lock or step servos directly to the calculated IK grasping pose without going Home."""
        if self.locked_pos_arm is None:
            self.get_logger().warn(
                'Chua thay hop de tinh IK! Hay de camera nhin thay hop 1 lan truoc.'
            )
            return
        lx = float(self.locked_pos_arm[0])
        ly = float(self.locked_pos_arm[1])
        lz = float(self.locked_pos_arm[2])
        keep_ch15 = float(self.last_cmd_angles[4])
        ok, sol, pitch_deg = self._solve_ik_z_fallback(
            lx, ly, lz, (0.0, 0.005, 0.010, 0.015), keep_ch15
        )
        if not ok:
            self.get_logger().warn(
                f'Hop tai XYZ=({lx*100:.1f}, {ly*100:.1f}, {lz*100:.1f} cm) '
                'nam ngoai tam vuon IK cua tay may!'
            )
            return
        self.esp32_folding_home2 = False
        self.esp32_live = True
        self.pick_state = 'IDLE'
        self.live_track_hover = False
        self.auto_grasp_enabled = False
        self.arm_relaxed_state = False
        self.ik_test_mode = True
        self._send_arm_angles(sol, explicit_manual=True)
        self.get_logger().info(
            f'>>> KHOA TAI CHO GOC IK: XYZ=({lx*100:.1f}, {ly*100:.1f}, {lz*100:.1f}cm) '
            f'-> CH0={sol[0]:.1f}d, CH3={sol[1]:.1f}d, CH7={sol[2]:.1f}d, '
            f'CH11={sol[3]:.1f}d, CH15={sol[4]:.0f}d (Pitch={pitch_deg:.0f}d)'
        )

    def _ext_cmd_cb(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        self.last_btn_flash = (cmd, time.monotonic())
        if cmd in ('arm_on', 'on'):
            self._set_arm_power(True)
            return
        if cmd in ('arm_off', 'off'):
            self._set_arm_power(False, instant=False)
            return
        if cmd in ('arm_kill', 'kill', 'x'):
            self._set_arm_power(False, instant=True)
            return
        if cmd in ('toggle_arm', 'toggle', 'e'):
            self._set_arm_power(not self.arm_enabled, instant=False)
            return
        if cmd in ('arm_status', 'status'):
            self._send_special_arm_cmd('arm_status')
            return

        arm_move_cmds = (
            'test_ik', 'k', 'clamp', 'c', 'grasp', 'pick', 'g',
            'home1', '1', 'home', 'home2', 'h', '2', 'open', 'o',
        )
        if not self.arm_enabled and cmd in arm_move_cmds:
            self.get_logger().warn(
                f'Tay may dang TAT [TAY:OFF] -> bo qua lenh [{cmd}]! '
                'Bam nut TAY:OFF (phim E) hoac chay "arm_ctl.sh on" de bat lai.'
            )
            return

        if cmd.startswith('click:'):
            parts = cmd[6:].split(',')
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                self.pending_click = (int(parts[0]), int(parts[1]))
        elif cmd == 'unlock':
            self._stop_chassis()
            if self.pick_state == 'BASE_APPROACH':
                self.pick_state = 'IDLE'
            self.locked_pos_arm = None
            self.locked_world_xy = None
            self.latest_planned_path = []
            self.stable_lock_frames = 0
            self.user_pinned_target = False
            self.near_switch_streak = 0
            self.other_boxes_world.clear()
            self.live_track_hover = False
            self.ik_test_mode = False
        elif cmd == 'toggle_base':
            self.base_approach_enabled = not self.base_approach_enabled
            if not self.base_approach_enabled:
                self._stop_chassis()
                if self.pick_state == 'BASE_APPROACH':
                    self.pick_state = 'IDLE'
            self.get_logger().info(
                f'>>> TU NHICH BANH MECANUM [B] -> {"ON" if self.base_approach_enabled else "OFF"}'
            )
        elif cmd == 'auto_lock':
            self.auto_lock_nearest = not self.auto_lock_nearest
        elif cmd == 'filter':
            idx = (
                (COLOR_FILTERS.index(self.target_color) + 1) % len(COLOR_FILTERS)
                if self.target_color in COLOR_FILTERS else 0
            )
            self.target_color = COLOR_FILTERS[idx]
            self.user_pinned_target = False
            self.near_switch_streak = 0
        elif cmd in ('test_ik', 'k'):
            self._stop_chassis()
            self._apply_ik_in_place()
        elif cmd in ('clamp', 'c'):
            self._stop_chassis()
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self.auto_grasp_enabled = False
            grip_box = self._effective_grip_box_deg()
            self.last_cmd_angles[4] = grip_box
            if self.arm_relaxed_state:
                self._send_special_arm_cmd('clamp')
            else:
                cur_pose = list(self.last_cmd_angles)
                cur_pose[4] = grip_box
                self._send_arm_angles(cur_pose, explicit_manual=True)
                if abs(grip_box - 34.0) <= 3.0:
                    self._send_special_arm_cmd('clamp')
            self.get_logger().info(f'>>> KEP TAI CHO: CH15 -> {grip_box:.0f} deg')
        elif cmd in ('grasp', 'pick', 'g'):
            self._cancel_nav2_if_active()
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.ik_test_mode = False
            self.holding_box = False
            now_g = time.monotonic()
            if (
                self.detections
                and (now_g - self.last_frame_ts) < 0.65
                and (self.locked_pos_arm is None or (now_g - self.locked_last_seen) > 0.45)
            ):
                d0 = self.detections[0]
                self.locked_pos_arm = d0['xyz_arm'].copy()
                self.locked_z_arm = float(d0['xyz_arm'][2])
                self.locked_world_xy = self._arm_xy_to_world(
                    float(d0['xyz_arm'][0]), float(d0['xyz_arm'][1])
                )
                self.locked_color = d0['color_name']
                self.locked_cls_name = d0['cls_name']
                self.locked_box_2d = d0['box'].copy()
                self.locked_last_seen = now_g
                self.stable_lock_frames = 4
            self._trigger_grasp()
        elif cmd in ('auto_pick', 'p'):
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.ik_test_mode = False
            self.auto_grasp_enabled = not self.auto_grasp_enabled
            self.hover_settled_since = None
            self.get_logger().info(f'Auto-Pick When Stable -> {self.auto_grasp_enabled}')
        elif cmd in ('track', 't'):
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.ik_test_mode = False
            self.arm_relaxed_state = False
            self.live_track_hover = not self.live_track_hover
            if not self.live_track_hover:
                self._stop_chassis()
            self.hover_settled_since = None
            self.get_logger().info(f'Live Hover Reach -> {self.live_track_hover}')
        elif cmd in ('home1', '1'):
            self._stop_chassis()
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self.auto_grasp_enabled = False
            self.ik_test_mode = False
            self.arm_relaxed_state = False
            self.holding_box = False
            self.locked_pos_arm = None
            self.locked_world_xy = None
            self.stable_lock_frames = 0
            self.user_pinned_target = False
            self.near_switch_streak = 0
            self.other_boxes_world.clear()
            self.last_cmd_angles = [90.0, 90.0, 90.0, 90.0, self.last_cmd_angles[4]]
            self._send_special_arm_cmd('home1')
        elif cmd in ('home', 'home2', 'h', '2'):
            self._stop_chassis()
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self.auto_grasp_enabled = False
            self.ik_test_mode = False
            self.arm_relaxed_state = False
            self.locked_pos_arm = None
            self.locked_world_xy = None
            self.stable_lock_frames = 0
            self.user_pinned_target = False
            self.near_switch_streak = 0
            self.other_boxes_world.clear()
            self.last_cmd_angles = self._home_angles(keep_ch15=self.last_cmd_angles[4])
            self._send_special_arm_cmd('home2')
        elif cmd in ('open', 'o'):
            self._stop_chassis()
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.pick_state = 'IDLE'
            self.holding_box = False
            self.hover_settled_since = None
            if not self.arm_relaxed_state and not self.ik_test_mode:
                self.locked_pos_arm = None
                self.locked_world_xy = None
                self.stable_lock_frames = 0
                self.user_pinned_target = False
                self.near_switch_streak = 0
                self.orbit_dir_locked = 0
            self.auto_pick_cooldown_until = time.monotonic() + 3.5
            self.last_cmd_angles[4] = float(self.get_parameter('grip_open_deg').value)
            self._send_special_arm_cmd('open')
        elif cmd in ('relax', 's'):
            self._stop_chassis()
            self.esp32_folding_home2 = False
            self.esp32_live = True
            self.pick_state = 'IDLE'
            self.live_track_hover = False
            self.auto_grasp_enabled = False
            self.holding_box = False
            self.ik_test_mode = False
            self.arm_relaxed_state = True
            self._send_special_arm_cmd('relax')
            self.get_logger().info(
                '>>> DA THA LONG SERVO [S]! Ban co the cam tay may dua toi hop, '
                'bam [C]/[O] thu mo kep, hoac bam [K] (IK) de khoa tai cho goc IK!'
            )
        elif cmd == 'z_down':
            self.z_nudge_m = clamp(self.z_nudge_m - 0.005, -0.090, 0.090)
            self.get_logger().info(f'Nudge Z offset -> {self.z_nudge_m*100:+.1f} cm')
            if self.locked_pos_arm is not None:
                self.locked_pos_arm[2] -= 0.005
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'z_up':
            self.z_nudge_m = clamp(self.z_nudge_m + 0.005, -0.090, 0.090)
            self.get_logger().info(f'Nudge Z offset -> {self.z_nudge_m*100:+.1f} cm')
            if self.locked_pos_arm is not None:
                self.locked_pos_arm[2] += 0.005
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'x_far':
            self.x_nudge_m = clamp(self.x_nudge_m + 0.005, -0.080, 0.080)
            self.get_logger().info(f'Nudge X offset (Vuon xa+) -> {self.x_nudge_m*100:+.1f} cm')
            if self.locked_pos_arm is not None:
                self.locked_pos_arm[0] += 0.005
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'x_near':
            self.x_nudge_m = clamp(self.x_nudge_m - 0.005, -0.080, 0.080)
            self.get_logger().info(f'Nudge X offset (Thu gan-) -> {self.x_nudge_m*100:+.1f} cm')
            if self.locked_pos_arm is not None:
                self.locked_pos_arm[0] -= 0.005
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'y_left':
            self.y_nudge_m = clamp(self.y_nudge_m + 0.005, -0.080, 0.080)
            self.get_logger().info(f'Nudge Y offset (Trai+) -> {self.y_nudge_m*100:+.1f} cm')
            if self.locked_pos_arm is not None:
                self.locked_pos_arm[1] += 0.005
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'y_right':
            self.y_nudge_m = clamp(self.y_nudge_m - 0.005, -0.080, 0.080)
            self.get_logger().info(f'Nudge Y offset (Phai-) -> {self.y_nudge_m*100:+.1f} cm')
            if self.locked_pos_arm is not None:
                self.locked_pos_arm[1] -= 0.005
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'pitch_down':
            self.pitch_nudge_deg = clamp(self.pitch_nudge_deg - 1.5, -25.0, 25.0)
            self.get_logger().info(f'Nudge Cam Pitch -> {self.pitch_nudge_deg:+.1f} deg')
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'pitch_up':
            self.pitch_nudge_deg = clamp(self.pitch_nudge_deg + 1.5, -25.0, 25.0)
            self.get_logger().info(f'Nudge Cam Pitch -> {self.pitch_nudge_deg:+.1f} deg')
            if self.ik_test_mode:
                self._apply_ik_in_place()
        elif cmd == 'grip_tighter':
            self.grip_nudge_deg = clamp(self.grip_nudge_deg - 2.0, -10.0, 35.0)
            self.get_logger().info(f'Grip Close Deg -> {self._effective_grip_box_deg():.1f} deg')
        elif cmd == 'grip_looser':
            self.grip_nudge_deg = clamp(self.grip_nudge_deg + 2.0, -10.0, 35.0)
            self.get_logger().info(f'Grip Close Deg -> {self._effective_grip_box_deg():.1f} deg')
        elif cmd == 'flip_cam':
            new_flip = not bool(self.get_parameter('flip_camera_180').value)
            cur_dy = float(self.get_parameter('cam_dy_m').value)
            new_dy = -cur_dy
            self.set_parameters([
                rclpy.parameter.Parameter(
                    'flip_camera_180', rclpy.Parameter.Type.BOOL, new_flip
                ),
                rclpy.parameter.Parameter(
                    'cam_dy_m', rclpy.Parameter.Type.DOUBLE, new_dy
                ),
            ])
            self.cx = 639.0 - self.cx
            self.cy = 479.0 - self.cy
            if self.depth_img is not None:
                self.depth_img = cv2.rotate(self.depth_img, cv2.ROTATE_180)
            self.get_logger().info(
                f'>>> DAO CHIEU CAMERA 180 [V] -> flip_camera_180={new_flip}, '
                f'cam_dy_m={new_dy:+.3f}m'
            )

    def _detect_edge_hsv_boxes(
        self, bgr: np.ndarray, existing: list[tuple[np.ndarray, int, float]]
    ) -> list[tuple[np.ndarray, int, float]]:
        """Rescue backlit/dim/top-glare 4cm floor cubes via RGB dominance + HSV + 3D arm mask."""
        roi_y0 = 66
        roi = bgr[roi_y0:479, 0:640]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b_r = roi[:, :, 0].astype(np.int16)
        g_r = roi[:, :, 1].astype(np.int16)
        r_r = roi[:, :, 2].astype(np.int16)

        color_masks = [
            (
                'DO',
                (((h_ch <= 13) | (h_ch >= 165)) & (s_ch >= 105) & (v_ch >= 26)
                 & ((r_r - np.maximum(g_r, b_r)) >= 20))
                | (((h_ch <= 15) | (h_ch >= 164)) & (s_ch >= 42) & (v_ch >= 120)
                   & ((r_r - np.maximum(g_r, b_r)) >= 26)),
            ),
            (
                'VANG',
                (h_ch >= 17) & (h_ch <= 35) & (s_ch >= 95) & (v_ch >= 48)
                & ((np.minimum(r_r, g_r) - b_r) >= 28),
            ),
            (
                'XANH_LA',
                (s_ch >= 82) & (v_ch >= 20) & (h_ch >= 38) & (h_ch <= 86)
                & ((g_r - np.maximum(r_r, b_r)) >= 10),
            ),
            (
                'XANH_DUONG',
                (s_ch >= 80) & (v_ch >= 15) & (h_ch >= 88) & (h_ch <= 136)
                & ((b_r - r_r) >= 8),
            ),
        ]
        cls_for_col: dict[str, int] = {}
        for idx_c, cname in enumerate(self.class_names):
            lc = cname.lower()
            if 'do' in lc:
                cls_for_col['DO'] = idx_c
            elif 'vang' in lc:
                cls_for_col['VANG'] = idx_c
            elif 'xanh_la' in lc:
                cls_for_col['XANH_LA'] = idx_c
            elif 'bien' in lc or 'duong' in lc:
                cls_for_col['XANH_DUONG'] = idx_c

        eff_pitch = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
        v_horizon = self.cy - self.fy * math.tan(math.radians(eff_pitch))
        min_horizon_y = max(68.0, v_horizon - 26.0)
        try:
            max_det_d = float(self.get_parameter('max_detect_dist_m').value)
        except Exception:
            max_det_d = 1.75
        arm_parked_right = float(self.last_cmd_angles[0]) <= 36.5

        k_open = np.ones((3, 3), np.uint8)
        k_close = np.ones((5, 5), np.uint8)
        rescued: list[tuple[np.ndarray, int, float]] = []
        for col_tag, mask_b in color_masks:
            if int(np.count_nonzero(mask_b)) < 150:
                continue
            m_u8 = (mask_b.astype(np.uint8)) * 255
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_open)
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_close)
            cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                area = float(cv2.contourArea(cnt))
                if area < 155.0 or area > 28000.0:
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                x1, y1 = float(bx), float(by + roi_y0)
                x2, y2 = float(bx + bw), float(by + bh + roi_y0)
                if y1 < min_horizon_y:
                    continue
                h_clipped = (x1 <= 8.0) or (x2 >= 631.0)
                v_clipped = y2 >= 471.0
                if not v_clipped and bh > 190:
                    continue
                if not h_clipped and bw > 190:
                    continue
                if h_clipped or v_clipped:
                    if bw < 9 or bh < 10 or max(bw, bh) < 14:
                        continue
                elif bw < 13 or bh < 13:
                    continue
                fill_ratio = area / max(1.0, float(bw * bh))
                asp = float(bw) / max(1.0, float(bh))
                min_asp, max_asp = (0.32, 2.85) if (h_clipped or v_clipped) else (0.45, 2.15)
                if fill_ratio < 0.50 or not (min_asp <= asp <= max_asp):
                    continue
                cand_arr = np.array([x1, y1, x2, y2], dtype=np.float32)
                if classify_box_hsv(bgr, cand_arr) != col_tag:
                    continue
                xyz_chk, _ = self._box_to_arm_xyz(cand_arr)
                xa_chk, ya_chk = float(xyz_chk[0]), float(xyz_chk[1])
                min_x_arm = 0.16 if abs(eff_pitch) > 14.0 else 0.12
                if xa_chk < min_x_arm or float(np.linalg.norm(xyz_chk[:2])) > max_det_d:
                    continue
                if arm_parked_right and xa_chk < 0.23 and ya_chk < -0.085:
                    continue

                dup = False
                for ebox, _ecls, _econf in existing + rescued:
                    ix1 = max(x1, float(ebox[0]))
                    iy1 = max(y1, float(ebox[1]))
                    ix2 = min(x2, float(ebox[2]))
                    iy2 = min(y2, float(ebox[3]))
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        a_cur = (x2 - x1) * (y2 - y1)
                        a_ex = max(1.0, float((ebox[2] - ebox[0]) * (ebox[3] - ebox[1])))
                        if inter / min(a_cur, a_ex) > 0.20:
                            dup = True
                            break
                if not dup:
                    rescued.append((cand_arr, cls_for_col.get(col_tag, 0), 0.46))
        return rescued

    def _analyze_depth_pointcloud(
        self,
        bgr: np.ndarray,
        box: np.ndarray,
        col_name: str,
        depth_override: np.ndarray | None = None,
    ) -> dict | None:
        """Back-project Astra Pro depth ROI into Arm 3D point cloud for size & yaw."""
        d_src = self.depth_img if depth_override is None else depth_override
        if d_src is None:
            return None
        dh, dw = d_src.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        if (x2 - x1) < 10.0 or (y2 - y1) < 10.0:
            return None

        du1 = max(0, int(round(x1 * dw / 640.0)))
        dv1 = max(0, int(round(y1 * dh / 480.0)))
        du2 = min(dw, int(round(x2 * dw / 640.0)))
        dv2 = min(dh, int(round(y2 * dh / 480.0)))
        if (du2 - du1) < 4 or (dv2 - dv1) < 4:
            return None

        d_roi = d_src[dv1:dv2, du1:du2]
        if d_roi.dtype == np.uint16:
            z_roi = d_roi.astype(np.float32) * 0.001
        else:
            z_roi = d_roi.astype(np.float32)

        valid = np.isfinite(z_roi) & (z_roi >= 0.36) & (z_roi <= 2.20)
        if int(np.count_nonzero(valid)) < 12:
            return None

        eff_pitch = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
        # Camera chúc cao (>14°): lọc trung vị 3x3 triệt nhiễu hạt Astra Pro, giữ sắc cạnh hộp
        if eff_pitch > 14.0 and z_roi.shape[0] >= 3 and z_roi.shape[1] >= 3:
            z_clean = z_roi.copy()
            z_clean[~valid] = float(np.median(z_roi[valid]))
            z_u16 = np.clip(z_clean * 1000.0, 0.0, 65000.0).astype(np.uint16)
            z_roi = cv2.medianBlur(z_u16, 3).astype(np.float32) * 0.001
            valid = valid & (z_roi >= 0.36) & (z_roi <= 2.20)
            if int(np.count_nonzero(valid)) < 12:
                return None

        # Ưu tiên cụm pixel mang đúng màu hộp để loại nền tường/sàn ở 4 góc khung chữ nhật
        bh_r, bw_r = z_roi.shape
        crop_bgr = bgr[
            max(0, int(round(y1))):min(480, int(round(y2))),
            max(0, int(round(x1))):min(640, int(round(x2))),
        ]
        use_mask = valid
        if crop_bgr.size > 0 and crop_bgr.shape[0] >= 4 and crop_bgr.shape[1] >= 4:
            if crop_bgr.shape[0] != bh_r or crop_bgr.shape[1] != bw_r:
                crop_bgr = cv2.resize(crop_bgr, (bw_r, bh_r), interpolation=cv2.INTER_NEAREST)
            hsv_r = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            hc, sc, vc = hsv_r[:, :, 0], hsv_r[:, :, 1], hsv_r[:, :, 2]
            col_ok = (sc >= 55) & (vc >= 42)
            if col_name == 'DO':
                col_ok &= (hc <= 12) | (hc >= 165)
            elif col_name == 'VANG':
                col_ok &= (hc >= 15) & (hc <= 37)
            elif col_name == 'XANH_LA':
                col_ok &= (hc >= 36) & (hc <= 88)
            elif col_name == 'XANH_DUONG':
                col_ok &= (hc >= 90) & (hc <= 138)
            if int(np.count_nonzero(valid & col_ok)) >= 10:
                use_mask = valid & col_ok

        vs_i, us_i = np.nonzero(use_mask)
        z_vals = z_roi[vs_i, us_i].astype(np.float64)
        z_fg = float(np.percentile(z_vals, 25))
        box_sz = float(self.get_parameter('box_size_m').value)
        fg_keep = (z_vals >= z_fg - 0.025) & (z_vals <= z_fg + max(0.085, 2.0 * box_sz))
        if int(np.count_nonzero(fg_keep)) < 10:
            return None
        us_i = us_i[fg_keep]
        vs_i = vs_i[fg_keep]
        z_vals = z_vals[fg_keep]

        # Chiếu ngược (back-project) pixel sang đám mây điểm 3D trong hệ gốc Đế tay máy O_0
        u_px = (us_i.astype(np.float64) + du1) * (640.0 / float(dw))
        v_px = (vs_i.astype(np.float64) + dv1) * (480.0 / float(dh))
        rx_n = (u_px - self.cx) / self.fx
        ry_n = (v_px - self.cy) / self.fy

        cam_dx = float(self.get_parameter('cam_dx_m').value)
        x_off = float(self.get_parameter('grasp_x_offset_m').value) + self.x_nudge_m
        cam_dy = self._effective_cam_dy()
        cam_dz = float(self.get_parameter('cam_dz_m').value)
        floor_z = float(self.get_parameter('floor_z_m').value)
        floor_grasp_z = float(self.get_parameter('floor_grasp_z_m').value)
        z_off = float(self.get_parameter('grasp_z_offset_m').value) + self.z_nudge_m
        eff_yaw = float(self.get_parameter('cam_yaw_deg').value) + getattr(
            self, 'yaw_nudge_deg', 0.0
        )
        cp = math.cos(math.radians(eff_pitch))
        sp = math.sin(math.radians(eff_pitch))
        cyw = math.cos(math.radians(eff_yaw))
        syw = math.sin(math.radians(eff_yaw))

        dx_y = z_vals * (cp - ry_n * sp)
        dy_y = z_vals * (-rx_n)
        px_arm = cam_dx + (dx_y * cyw - dy_y * syw) + x_off
        py_arm = cam_dy + (dx_y * syw + dy_y * cyw)
        pz_arm = cam_dz + z_vals * (-sp - ry_n * cp)

        # Tách mặt sàn (loại điểm sát sàn < 8mm) nếu còn đủ điểm thân hộp
        above_floor = pz_arm >= (floor_z + 0.008)
        if int(np.count_nonzero(above_floor)) >= 10:
            px_arm = px_arm[above_floor]
            py_arm = py_arm[above_floor]
            pz_arm = pz_arm[above_floor]

        if px_arm.size < 10:
            return None

        w_3d = float(np.percentile(py_arm, 95) - np.percentile(py_arm, 5))
        h_3d = float(np.percentile(pz_arm, 95) - floor_z)
        d_3d = float(np.percentile(px_arm, 95) - np.percentile(px_arm, 5))
        # Kiểm chứng hình học 3D thật: loại tường/dép/chân ghế/mảng màu phẳng trên sàn!
        max_h = max(0.105, 2.4 * box_sz)
        max_w = max(0.125, 2.8 * box_sz)
        reject_3d = (h_3d > max_h) or (w_3d > max_w) or (h_3d < 0.010) or (w_3d < 0.014)

        orb_locked = getattr(self, 'orbit_dir_locked', 0)
        yaw_3d_deg = 0.0
        # Camera đặt cao chúc xuống (>14°): nhìn rõ mặt trên 4x4cm -> khớp OBB 2D trên mặt phẳng XY
        # cho góc xoay yaw & tâm (X, Y) chính xác ~1-3mm ngay cả khi depth nhiễu 4-6mm!
        if eff_pitch > 14.0 and d_3d >= 0.50 * box_sz and px_arm.size >= 24:
            angs = np.linspace(-45.0, 43.0, 45, dtype=np.float64)
            rads = np.radians(angs)
            ca_v = np.cos(rads)[:, None]
            sa_v = np.sin(rads)[:, None]
            pu = ca_v * px_arm[None, :] + sa_v * py_arm[None, :]
            pv = -sa_v * px_arm[None, :] + ca_v * py_arm[None, :]
            u_lo, u_hi = np.percentile(pu, [4.0, 96.0], axis=1)
            v_lo, v_hi = np.percentile(pv, [4.0, 96.0], axis=1)
            best_i = int(np.argmin((u_hi - u_lo) * (v_hi - v_lo)))
            yaw_3d_deg = float(angs[best_i])
            if abs(yaw_3d_deg) >= 38.0 and orb_locked != 0:
                yaw_3d_deg = float(orb_locked) * abs(yaw_3d_deg)
            if abs(yaw_3d_deg) < 7.0:
                yaw_3d_deg = 0.0
            top_m = pz_arm >= (floor_z + 0.68 * box_sz)
            cx_pts, cy_pts = (
                (px_arm[top_m], py_arm[top_m])
                if int(np.count_nonzero(top_m)) >= 20
                else (px_arm, py_arm)
            )
            br = math.radians(yaw_3d_deg)
            cb, sb = math.cos(br), math.sin(br)
            cu_p = cx_pts * cb + cy_pts * sb
            cv_p = -cx_pts * sb + cy_pts * cb
            mu = 0.5 * (float(np.percentile(cu_p, 2.0)) + float(np.percentile(cu_p, 98.0)))
            mv = 0.5 * (float(np.percentile(cv_p, 2.0)) + float(np.percentile(cv_p, 98.0)))
            x_center = mu * cb - mv * sb
            y_center = mu * sb + mv * cb
            z_center = floor_grasp_z + z_off
            return {
                'xyz_arm': np.array([x_center, y_center, z_center], dtype=np.float64),
                'yaw_3d_deg': float(yaw_3d_deg),
                'w_3d': w_3d,
                'h_3d': h_3d,
                'd_3d': d_3d,
                'z_front': z_fg,
                'n_pts': int(px_arm.size),
                'reject_3d': bool(reject_3d),
            }

        # Ước lượng góc xoay 3D (yaw_3d_deg in [-45, +45]) từ đám mây điểm mặt đứng (pitch<=14°)
        x_apex = float(np.percentile(px_arm, 10))
        apex_mask = px_arm <= (x_apex + 0.006)
        y_apex = (
            float(np.median(py_arm[apex_mask]))
            if np.any(apex_mask)
            else float(np.median(py_arm))
        )
        left_m = py_arm > (y_apex + 0.004)
        right_m = py_arm < (y_apex - 0.004)

        n_left = int(np.count_nonzero(left_m))
        n_right = int(np.count_nonzero(right_m))

        def _fit_slope_deg(xs_f: np.ndarray, ys_f: np.ndarray) -> float | None:
            if xs_f.size < 4:
                return None
            ym_f = ys_f - float(np.mean(ys_f))
            xm_f = xs_f - float(np.mean(xs_f))
            den_f = float(np.dot(ym_f, ym_f))
            if den_f < 1e-6:
                return None
            return math.degrees(math.atan(float(np.dot(ym_f, xm_f)) / den_f))

        if n_left >= 5 and n_right >= 5:
            dx_l = max(0.0, float(np.percentile(px_arm[left_m], 85)) - x_apex)
            dy_l = max(0.004, float(np.percentile(py_arm[left_m], 95)) - y_apex)
            dx_r = max(0.0, float(np.percentile(px_arm[right_m], 85)) - x_apex)
            dy_r = max(0.004, y_apex - float(np.percentile(py_arm[right_m], 5)))
            if dx_l >= 0.0045 and dx_r >= 0.0045:
                # 2 mặt chữ V: hồi quy tuyến tính trên mặt chính (dài hơn, ít méo phối cảnh)
                sl_r = _fit_slope_deg(px_arm[right_m], py_arm[right_m])
                sl_l = _fit_slope_deg(px_arm[left_m], py_arm[left_m])
                if (dy_r - dy_l) > 0.004 and sl_r is not None:
                    yaw_3d_deg = clamp(-sl_r, 0.0, 45.0)
                elif (dy_l - dy_r) > 0.004 and sl_l is not None:
                    yaw_3d_deg = -clamp(sl_l, 0.0, 45.0)
                else:
                    # Gần đối xứng ~45° -> giữ nguyên chiều khóa chống đảo dấu +45° <-> -45°
                    sign_45 = float(orb_locked) if orb_locked != 0 else (
                        1.0 if dy_r >= dy_l else -1.0
                    )
                    ests = []
                    if sl_r is not None:
                        ests.append(abs(sl_r))
                    if sl_l is not None:
                        ests.append(abs(sl_l))
                    ang_mag = sum(ests) / len(ests) if ests else 45.0
                    yaw_3d_deg = sign_45 * clamp(ang_mag, 15.0, 45.0)
            else:
                sl_all = _fit_slope_deg(px_arm, py_arm)
                if sl_all is not None:
                    yaw_3d_deg = clamp(-sl_all, -45.0, 45.0)
        else:
            sl_all = _fit_slope_deg(px_arm, py_arm)
            if sl_all is not None:
                yaw_3d_deg = clamp(-sl_all, -45.0, 45.0)

        if abs(yaw_3d_deg) < 5.0:
            yaw_3d_deg = 0.0

        # Tâm khối lập phương chính xác tuyệt đối cho mọi góc xoay α in [-45°, +45°]:
        # x_center = x_apex + 0.5 * L * (cos|α| + sin|α|)
        yaw_abs_rad = abs(math.radians(yaw_3d_deg))
        x_center = x_apex + 0.5 * box_sz * (math.cos(yaw_abs_rad) + math.sin(yaw_abs_rad))
        y_center = 0.5 * (float(np.percentile(py_arm, 5)) + float(np.percentile(py_arm, 95)))
        z_center = floor_grasp_z + z_off
        return {
            'xyz_arm': np.array([x_center, y_center, z_center], dtype=np.float64),
            'yaw_3d_deg': float(yaw_3d_deg),
            'w_3d': w_3d,
            'h_3d': h_3d,
            'd_3d': d_3d,
            'z_front': z_fg,
            'n_pts': int(px_arm.size),
            'reject_3d': bool(reject_3d),
        }

    def _estimate_box_skew_deg(
        self, bgr: np.ndarray, box: np.ndarray, col_name: str
    ) -> float:
        """Estimate horizontal yaw skew (-45..+45 deg) with perspective curve & hysteresis."""
        x1, y1, x2, y2 = [float(v) for v in box]
        if x1 <= 6.0 or x2 >= 633.0 or y1 <= 6.0 or y2 >= 473.0:
            return 0.0
        bw = x2 - x1
        bh = y2 - y1
        if bw < 20.0 or bh < 20.0:
            return 0.0
        box_sz = float(self.get_parameter('box_size_m').value)
        eff_pitch = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
        aspect = bw / bh
        if abs(eff_pitch) > 14.0:
            # Góc chúc cao thấy thêm mặt trên hộp -> bh kéo dài theo (cos(p) + sin(p))
            cp_e = math.cos(math.radians(eff_pitch))
            sp_e = abs(math.sin(math.radians(eff_pitch)))
            r_0 = 1.0 / max(0.5, cp_e + sp_e)
            r_45 = 1.41421356 / max(0.6, cp_e + 1.41421356 * sp_e)
            frac = clamp((aspect - (r_0 + 0.018)) / max(0.06, r_45 - (r_0 + 0.018)), 0.0, 1.0)
        else:
            s_est = clamp(box_sz * self.fy / bh, 0.08, 1.40)
            # Tỷ số bw/bh cực đại tại 45° giảm ở cự ly gần do đỉnh trước gần ống kính hơn hai cạnh:
            # r_45(s) = sqrt(2) * s / (s + 0.66 * box_sz) (1.14@24cm, 1.26@35cm, 1.32@50cm)
            r_45 = max(1.12, 1.41421356 * (s_est / (s_est + 0.66 * box_sz)))
            frac = clamp((aspect - 1.012) / max(0.09, r_45 - 1.012), 0.0, 1.0)
        mag = 45.0 * frac
        if mag < 7.0:
            return 0.0

        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(640, int(round(x2))), min(480, int(round(y2)))
        crop = bgr[iy1:iy2, ix1:ix2]
        orb_locked = getattr(self, 'orbit_dir_locked', 0)
        dir_sign = float(orb_locked) if orb_locked != 0 else 1.0
        if crop.size > 0 and crop.shape[0] >= 12 and crop.shape[1] >= 12:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            colored = (sc >= 60) & (vc >= 44)
            if col_name == 'DO':
                cmask = colored & ((hc <= 10) | (hc >= 166))
            elif col_name == 'VANG':
                cmask = colored & (hc >= 16) & (hc <= 36)
            elif col_name == 'XANH_LA':
                cmask = colored & (hc >= 37) & (hc <= 86)
            elif col_name == 'XANH_DUONG':
                cmask = colored & (hc >= 92) & (hc <= 136)
            else:
                cmask = colored
            ys_c, xs_c = np.nonzero(cmask)
            if xs_c.size >= 32:
                max_y = int(np.percentile(ys_c, 95))
                bot_xs = xs_c[ys_c >= max_y - 2]
                if bot_xs.size > 0:
                    apex_frac = float(np.median(bot_xs)) / max(1.0, float(crop.shape[1]))
                    # Đỉnh đáy lệch trái (apex_frac < 0.43) => hộp xoay CCW (+alpha):
                    # cần orbit sang -Y và xoay +wz (dir_sign=+1); vùng 0.43..0.57
                    # giữ nguyên chiều đã khóa để tuyệt đối không đảo dấu +45° <-> -45°!
                    if apex_frac < 0.43:
                        dir_sign = 1.0
                    elif apex_frac > 0.57:
                        dir_sign = -1.0
                    elif orb_locked != 0:
                        dir_sign = float(orb_locked)
                    else:
                        dir_sign = 1.0 if apex_frac <= 0.50 else -1.0
        return dir_sign * mag

    def _detect_boxes(self, bgr: np.ndarray) -> list[tuple[np.ndarray, int, float]]:
        """Run YOLO11n ONNX inference with adaptive border sensitivity + HSV edge fallback."""
        scale = min(self.inp_w / 640.0, self.inp_h / 480.0)
        nw, nh = int(round(640 * scale)), int(round(480 * scale))
        px, py = (self.inp_w - nw) // 2, (self.inp_h - nh) // 2
        inp = np.full((self.inp_h, self.inp_w, 3), 114, dtype=np.uint8)
        inp[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh))

        rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        pred = self.sess.run(None, {self.input_name: blob})[0][0].T

        conf_th = float(self.get_parameter('conf_thresh').value)
        try:
            edge_th = min(conf_th, float(self.get_parameter('edge_conf_thresh').value))
        except Exception:
            edge_th = min(conf_th, 0.20)
        nms_th = float(self.get_parameter('nms_thresh').value)
        scores = pred[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(pred)), cls_ids]
        mask = confs >= edge_th
        out: list[tuple[np.ndarray, int, float]] = []
        if np.any(mask):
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

            expected_col = {0: 'DO', 1: 'VANG', 2: 'XANH_LA', 3: 'XANH_DUONG'}
            nms_boxes = [
                [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
                for i in range(len(c_conf))
            ]
            idxs = cv2.dnn.NMSBoxes(nms_boxes, c_conf.tolist(), edge_th, nms_th)
            if len(idxs) > 0:
                for i in np.array(idxs).flatten():
                    w_i = float(x2[i] - x1[i])
                    h_i = float(y2[i] - y1[i])
                    clipped_i = (x1[i] <= 8.0) or (x2[i] >= 631.0) or (y2[i] >= 471.0)
                    size_ok = (
                        (w_i >= 8.0 and h_i >= 9.0 and max(w_i, h_i) >= 12.0)
                        if clipped_i
                        else (w_i >= 10.0 and h_i >= 10.0)
                    )
                    if not size_ok:
                        continue
                    b_arr = np.array([x1[i], y1[i], x2[i], y2[i]], dtype=np.float32)
                    ci = int(c_cls[i])
                    if float(c_conf[i]) < conf_th:
                        det_c = classify_box_hsv(bgr, b_arr)
                        if det_c == 'KHAC' or (ci in expected_col and det_c != expected_col[ci]):
                            continue
                    out.append((b_arr, ci, float(c_conf[i])))

        try:
            use_hsv_edge = bool(self.get_parameter('enable_hsv_edge_fallback').value)
        except Exception:
            use_hsv_edge = True
        if use_hsv_edge:
            out.extend(self._detect_edge_hsv_boxes(bgr, out))
        return out

    def _box_to_arm_xyz(
        self,
        box: np.ndarray,
        depth_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[int, int]]:
        """Convert 2D box into Arm Base (x, y, z) for direct horizontal or pitched camera."""
        x1, y1, x2, y2 = box
        bw_px = float(x2 - x1)
        bh_px = float(y2 - y1)
        v_clip = (y1 <= 5.0 or y2 >= 474.0)
        h_clip = (x1 <= 5.0 or x2 >= 634.0)
        clipped_vert = v_clip and not h_clip
        clipped_horiz = h_clip and not v_clip
        clipped_both = v_clip and h_clip
        eff_pitch = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
        pitch_rad = math.radians(eff_pitch)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        v_aspect = (cp + abs(sp)) if abs(eff_pitch) > 14.0 else 1.0

        if clipped_vert:
            span_px = max(18.0, bw_px)
            cu = int(0.5 * (x1 + x2))
            half_vh = 0.5 * v_aspect * bw_px
            cv = int(np.clip(y1 + half_vh if y2 >= 474.0 else y2 - half_vh, 0.0, 479.0))
        elif clipped_horiz:
            span_px = max(18.0, bh_px / v_aspect)
            half_hw = 0.5 * (bh_px / v_aspect)
            est_cu = (x2 - half_hw) if x1 <= 5.0 else (x1 + half_hw)
            cu = int(round(est_cu))
            cv = int(0.5 * (y1 + y2))
        elif clipped_both:
            span_px = max(18.0, bw_px, bh_px / v_aspect)
            est_cu = (x2 - 0.5 * span_px) if x1 <= 5.0 else (x1 + 0.5 * span_px)
            half_vh = 0.5 * v_aspect * span_px
            est_cv = (y1 + half_vh) if y2 >= 474.0 else (y2 - half_vh)
            cu = int(round(est_cu))
            cv = int(np.clip(est_cv, 0.0, 479.0))
        else:
            span_px = max(18.0, 0.5 * (bw_px + bh_px))
            cu, cv = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))

        box_sz = float(self.get_parameter('box_size_m').value)
        cam_dx = float(self.get_parameter('cam_dx_m').value)
        x_off = float(self.get_parameter('grasp_x_offset_m').value) + self.x_nudge_m
        cam_dy = self._effective_cam_dy()
        cam_dz = float(self.get_parameter('cam_dz_m').value)
        floor_z = float(self.get_parameter('floor_z_m').value)
        floor_grasp_z = float(self.get_parameter('floor_grasp_z_m').value)
        z_off = float(self.get_parameter('grasp_z_offset_m').value) + self.z_nudge_m

        z_opt = None
        d_src = self.depth_img if depth_override is None else depth_override
        if d_src is not None:
            dh, dw = d_src.shape[:2]
            su = int(np.clip(cu * dw / 640.0, 4, dw - 5))
            sv = int(np.clip(cv * dh / 480.0, 4, dh - 5))
            rx = max(3, int((x2 - x1) * 0.25 * dw / 640.0))
            ry = max(3, int((y2 - y1) * 0.25 * dh / 480.0))
            roi = d_src[
                max(0, sv - ry):min(dh, sv + ry),
                max(0, su - rx):min(dw, su + rx),
            ]
            if roi.dtype == np.uint16:
                valid = roi[(roi > 380) & (roi < 2500)]
                if valid.size >= 5:
                    z_opt = float(np.median(valid)) * 0.001
            else:
                valid = roi[np.isfinite(roi) & (roi > 0.38) & (roi < 2.5)]
                if valid.size >= 5:
                    z_opt = float(np.median(valid))

        # Vector tia quang học từ tâm Camera đi qua tâm ảnh hộp (cu, cv) và đáy hộp (y2)
        eff_yaw = float(self.get_parameter('cam_yaw_deg').value) + getattr(
            self, 'yaw_nudge_deg', 0.0
        )
        cyw = math.cos(math.radians(eff_yaw))
        syw = math.sin(math.radians(eff_yaw))
        rx_norm = (float(cu) - self.cx) / self.fx
        ry_norm = (float(cv) - self.cy) / self.fy
        vx1 = 1.0 * cp - ry_norm * sp
        vy1 = -rx_norm
        ray_dx = vx1 * cyw - vy1 * syw
        ray_dy = vx1 * syw + vy1 * cyw
        ray_dz = -1.0 * sp - ry_norm * cp

        ry_bot = (float(y2) - self.cy) / self.fy
        ray_dz_bot = -1.0 * sp - ry_bot * cp

        # Chế độ 1: Góc nhìn trực diện ngang tầm hộp (|pitch| <= 14°, cam treo dưới gầm)
        if z_opt is None and abs(eff_pitch) <= 14.0 and y2 >= 210.0:
            vert_px = span_px if (clipped_vert or clipped_both) else max(18.0, bh_px)
            apparent_h = box_sz * (cp + 0.45 * abs(sp))
            s_front = clamp(apparent_h * self.fy / vert_px, 0.06, 1.20)
            if ray_dz_bot < -0.11 and floor_z < cam_dz:
                s_front_bot = (floor_z - cam_dz) / ray_dz_bot
                if (
                    not clipped_vert
                    and 0.06 <= s_front_bot <= 0.55
                    and abs(s_front_bot - s_front) < 0.06
                ):
                    s_front = 0.5 * (s_front + s_front_bot)
                elif y2 >= 468.0 and 0.06 <= s_front_bot <= 0.25:
                    # Hộp chạm sát mép dưới ảnh -> ngay trước mũi cam, không tính nhầm ra xa!
                    s_front = min(s_front, s_front_bot + 0.04)
            # Bù hiệu ứng phối cảnh (đỉnh trước hộp xoay gần ống kính hơn hai cạnh bên) để định tâm
            # chuẩn 100% vào tâm khối hộp ở mọi góc xoay 0°..45° (không bị hụt 1.5-2.5cm trục X!)
            persp_comp = (s_front + 0.52 * box_sz) / max(0.08, s_front)
            yaw_scale = (
                1.0
                if (clipped_vert or clipped_horiz or clipped_both)
                else clamp((bw_px / vert_px) * persp_comp, 1.0, 1.414)
            )
            half_depth = 0.5 * box_sz * yaw_scale
            x_arm = cam_dx + (s_front + half_depth) * ray_dx + x_off
            y_arm = cam_dy + (s_front + half_depth) * ray_dy
            z_arm = floor_grasp_z + z_off
            return np.array([x_arm, y_arm, z_arm], dtype=np.float64), (cu, cv)

        # Chế độ 2: Góc nhìn chúc cao (> 14°) giao tia với mặt phẳng tâm hộp trên sàn
        # (hỗ trợ đầy đủ cam cột sau tầng 2 ở cự ly tia 0.60 - 2.80m ngay cả khi mất khung Depth!)
        plane_z = floor_z + 0.5 * box_sz
        if ray_dz < -0.18 and abs(eff_pitch) > 14.0:
            s_ray = (plane_z - cam_dz) / ray_dz
            if 0.08 <= s_ray <= 2.80:
                if z_opt is None:
                    x_arm = cam_dx + s_ray * ray_dx + x_off
                    y_arm = cam_dy + s_ray * ray_dy
                    z_arm = floor_grasp_z + z_off
                    return np.array([x_arm, y_arm, z_arm], dtype=np.float64), (cu, cv)
                # Nếu hộp nằm trên sàn (khớp mặt phẳng sàn trong ±6.5cm) -> ưu tiên giao tia tâm
                # phẳng sàn để không bị lệch mặt trước (-1.5cm) và không dính nhiễu Z Depth!
                z_raw = cam_dz + z_opt * ray_dz
                if abs(z_raw - plane_z) <= 0.065 and abs(z_opt - s_ray) <= 0.12:
                    x_arm = cam_dx + s_ray * ray_dx + x_off
                    y_arm = cam_dy + s_ray * ray_dy
                    z_arm = floor_grasp_z + z_off
                    return np.array([x_arm, y_arm, z_arm], dtype=np.float64), (cu, cv)

        # Dự phòng nếu hộp được giơ lơ lửng trên cao hoặc dùng RGB-D ở xa
        apparent_3d_sz = box_sz * (cp + 0.72 * abs(sp))
        z_pinhole = clamp(apparent_3d_sz * self.fx / span_px, 0.08, 1.50) + 0.5 * box_sz
        if z_opt is None:
            z_opt = z_pinhole
        elif z_opt < 0.48:
            z_opt = 0.5 * z_opt + 0.5 * z_pinhole

        x_arm = cam_dx + z_opt * ray_dx + x_off
        y_arm = cam_dy + z_opt * ray_dy
        z_arm = cam_dz + z_opt * ray_dz + z_off
        if abs((cam_dz + z_opt * ray_dz) - plane_z) <= 0.055:
            z_arm = floor_grasp_z + z_off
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
        max_d = max(abs(float(end_5[i]) - float(start_5[i])) for i in range(4))
        s_in = 35.0 < start_5[0] < 145.0
        e_in = 35.0 < end_5[0] < 145.0
        extra = 2.4 if (s_in != e_in) else 1.4
        return max(min_s, (max_d / 15.0) + extra)

    def _enter_pick_phase(self, next_state: str, now: float, dur: float = 2.5) -> None:
        """Transition cleanly to the next grasp state and reset one-shot command flag."""
        self.pick_state = next_state
        self.pick_phase_t0 = now
        self.pick_phase_dur = dur
        self.pick_phase_sent = False

    def _start_arm_grasp_phases(self, now: float) -> None:
        """Lock stationary target XYZ, brake chassis, and launch smooth arm grasp stages."""
        self._stop_chassis()
        self.hover_settled_since = None
        if self.locked_pos_arm is not None:
            self.pick_target_xyz = self.locked_pos_arm.copy()
        if self.arm_relaxed_state:
            self.arm_relaxed_state = False
            self._enter_pick_phase('PREGRASP', now, 2.8)
        elif not (36.0 < self.last_cmd_angles[0] < 144.0):
            self._enter_pick_phase('UNFOLD_SIDE', now, 7.2)
        else:
            self._enter_pick_phase('PREGRASP', now, 3.5)
        self.get_logger().info(
            f'>>> BAT DAU CHU TRINH GAP HOP [{self.locked_color}] tai '
            f'X={self.pick_target_xyz[0]*100:.1f}cm, Y={self.pick_target_xyz[1]*100:.1f}cm, '
            f'Z={self.pick_target_xyz[2]*100:.1f}cm (Grip={self._effective_grip_box_deg():.0f}d)'
        )

    def _lift_arm_clear_of_cam_if_low(self) -> None:
        """Retract arm compactly above LiDAR (32cm) & clear of overhead/under-shelf camera FOV."""
        if 36.0 < self.last_cmd_angles[0] < 144.0 and self.last_cmd_angles[1] < 82.0:
            grip_open = float(self.get_parameter('grip_open_deg').value)
            cur_ch0 = float(self.last_cmd_angles[0])
            if float(self.get_parameter('cam_dx_m').value) < 0.0:
                # Né trục quang học giữa ảnh khi cam lắp trên thanh ngang nhìn xuống qua O_0
                park_ch0 = 38.0 if cur_ch0 <= 95.0 else 142.0
            else:
                park_ch0 = cur_ch0
            compact_carry = [park_ch0, 90.0, 115.0, 115.0, grip_open]
            self._send_arm_angles(compact_carry, explicit_manual=True)

    def _trigger_grasp(self) -> None:
        """Start grasp immediately if in reach, or pulse-nudge Mecanum base into reach first."""
        if self.pick_state != 'IDLE':
            return
        if self.locked_pos_arm is None:
            self.get_logger().warn('Chua co hop nao duoc chon/thay de gap!')
            return
        lx = float(self.locked_pos_arm[0])
        ly = float(self.locked_pos_arm[1])
        lz = float(self.locked_pos_arm[2])
        grip_open = float(self.get_parameter('grip_open_deg').value)
        ok, _, _ = self._solve_ik_z_fallback(
            lx, ly, lz, (0.0, 0.005, 0.010, 0.015), grip_open
        )
        now = time.monotonic()
        target_y = self._grasp_target_y()
        can_grasp_in_place = self._is_box_graspable_now(
            lx, ly, lz, approaching=False, target_y=target_y
        )
        robot_still_rolling = (
            self.chassis_moving
            or abs(self.odom_vx) > 0.008
            or abs(self.odom_vy) > 0.008
            or abs(self.odom_wz) > 0.025
        )
        need_base = (not can_grasp_in_place) or robot_still_rolling
        if need_base:
            if self.base_approach_enabled:
                self._lift_arm_clear_of_cam_if_low()
                self.nudge_cycle_t0 = 0.0
                self.nudge_pulse_paused = False
                self.base_aligned_since = None
                self.settle_frame_seq = self.frame_seq
                self.clear_view_unseen_s = 0.0
                self.orbit_align_s = 0.0
                self.orbit_dir_locked = 0
                self._enter_pick_phase('BASE_APPROACH', now, 50.0)
                self.get_logger().info(
                    f'>>> HOP NGOAI TAM ({lx*100:.1f}, {ly*100:+.1f}cm) -> '
                    'XE TU LAP QUY DAO A* / NHICH BANH VAO DIEM NGOT ROI GAP!'
                )
                return
            if not ok:
                self.get_logger().warn(
                    f'Hop tai ({lx*100:.1f}, {ly*100:.1f}, {lz*100:.1f}cm) NGOAI TAM VUON! '
                    'Bam nut [XE [B]] de cho phep xe nhich banh tien toi gap.'
                )
                return
        self._start_arm_grasp_phases(now)

    def _ready_to_lock_stationary_grasp(self, now: float) -> bool:
        """Require full chassis stop + 0.35s settle & 1 post-stop frame before locking grasp."""
        if (
            abs(self.odom_vx) > 0.008
            or abs(self.odom_vy) > 0.008
            or abs(self.odom_wz) > 0.025
        ):
            self.base_aligned_since = None
            self.settle_frame_seq = self.frame_seq
            return False
        if self.base_aligned_since is None:
            self.base_aligned_since = now
            self.settle_frame_seq = self.frame_seq
            return False
        elapsed = now - self.base_aligned_since
        # Chốt gắp nhanh trên Pi 5: đứng yên >= 0.35s VÀ có >= 1 khung YOLO chụp sau khi dừng
        # (giảm thời gian đứng chờ từ ~1.7s xuống ~0.4s mà vẫn khử sạch ảnh nhòe lúc đang lăn!)
        if self.frame_seq > 0 and self.last_ros_odom_t > 0.0:
            if elapsed >= 0.90:
                return True
            post_stop_frame = (
                (self.frame_seq - self.settle_frame_seq) >= 1
                and self.last_frame_capture_ts >= (self.base_aligned_since - 0.06)
            )
            return elapsed >= 0.35 and post_stop_frame
        return elapsed >= 0.25

    def _state_machine_tick(self) -> None:
        """Execute smooth 20Hz A* trajectory + visual-servoing base + 6-stage box grasp."""
        self._consume_vision_output()
        now = time.monotonic()
        dt_fsm = clamp(now - self.last_fsm_t, 0.015, 0.25)
        self.last_fsm_t = now
        self.dt_fsm = dt_fsm
        grip_open = float(self.get_parameter('grip_open_deg').value)
        grip_box = self._effective_grip_box_deg()
        mem_sec = float(self.get_parameter('target_memory_sec').value)

        # Tích phân Dead-Reckoning dự phòng nếu chưa có gói /odom hay D,... mới
        if (now - max(self.last_ros_odom_t, self.last_serial_odom_t)) > 0.35:
            cy = math.cos(self.odom_yaw)
            sy = math.sin(self.odom_yaw)
            self.odom_x += (self.prev_cmd_vx * cy - self.prev_cmd_vy * sy) * dt_fsm
            self.odom_y += (self.prev_cmd_vx * sy + self.prev_cmd_vy * cy) * dt_fsm
            self.odom_yaw = wrap_angle(self.odom_yaw + self.prev_cmd_wz * dt_fsm)

        # Cập nhật vị trí hộp từ bộ nhớ Odom khi khuất sau vật cản hoặc xoay quá khỏi góc cam
        dt_unseen = now - self.locked_last_seen
        out_fov_now = self._is_target_outside_cam_fov()
        if out_fov_now:
            self.last_outside_fov_t = now
        recently_out_fov = (now - getattr(self, 'last_outside_fov_t', -99.0)) <= 4.0
        if (out_fov_now or recently_out_fov) and (
            self.pick_state == 'BASE_APPROACH' or self.base_align_active
        ):
            # Hộp ngoài góc cam (hoặc vừa xoay 135-180° quay lại) -> giữ 42s cho cam bắt lại!
            eff_mem_sec = max(mem_sec, 42.0)
        elif self.search_sweep_s > 0.0 and self.search_sweep_s < 14.5:
            eff_mem_sec = max(mem_sec, 42.0)
        elif self.detour_active or self._is_target_occluded_by_obstacle(now):
            eff_mem_sec = max(mem_sec, 22.0)
        else:
            eff_mem_sec = 2.5
        self._publish_box_obstacles_cloud(now)
        robot_moving_now = (
            self.chassis_moving
            or abs(self.odom_vx) > 0.004
            or abs(self.odom_vy) > 0.004
            or abs(self.odom_wz) > 0.012
        )
        if (
            self.locked_world_xy is not None
            and 0.0 < dt_unseen <= eff_mem_sec
            and (robot_moving_now or dt_unseen > 0.12)
            and (
                self.pick_state == 'BASE_APPROACH'
                or self.base_align_active
                or (self.stable_lock_frames >= 3 and self._is_target_occluded_by_obstacle(now))
            )
        ):
            ox_arm, oy_arm = self._world_to_arm_xy(*self.locked_world_xy)
            self.locked_pos_arm = np.array(
                [ox_arm, oy_arm, self.locked_z_arm], dtype=np.float64
            )

        if not self.arm_enabled:
            if not self._boot_arm_off_sent and (
                (not self._want_direct_serial() and self.arm_cmd_pub.get_subscription_count() > 0)
                or (self._want_direct_serial() and self.ser_fd is not None)
                or (now - self.node_t0) >= 1.8
            ):
                self._set_arm_power(False, instant=False)
            if self.chassis_moving or self.base_align_active or self.pick_state != 'IDLE':
                self._stop_chassis()
                self.pick_state = 'IDLE'
            self._publish_picker_state('ARM_OFF', now)
            return

        if self._want_direct_serial() and not self.esp32_live:
            return
        warmup_s = 1.2 if self.last_ros_odom_t > 0.0 else 3.0
        if not self._want_direct_serial() and (now - self.node_t0) < warmup_s:
            return

        # 0. Pha chạy quỹ đạo A* né vật cản + nhích bánh Mecanum vào "điểm ngọt" rồi tự gắp
        if self.pick_state == 'BASE_APPROACH':
            self._publish_picker_state('APPROACHING', now)
            dt = now - self.pick_phase_t0
            if not self.base_approach_enabled or dt > self.pick_phase_dur:
                self._stop_chassis()
                self.pick_state = 'IDLE'
                self.clear_view_unseen_s = 0.0
                self.get_logger().warn('Dung pha nhich banh (het thoi gian hoac da tat XE[B]).')
                return
            if dt_unseen < 0.25:
                self.clear_view_unseen_s = 0.0
                self.search_sweep_s = 0.0
            elif (
                self.locked_pos_arm is not None
                and not self._is_target_occluded_by_obstacle(now)
                and not self._is_target_outside_cam_fov()
                and self.search_sweep_s >= 12.6
                and math.hypot(
                    float(self.locked_pos_arm[0]), float(self.locked_pos_arm[1])
                ) <= 1.25
            ):
                self.clear_view_unseen_s += max(dt_fsm, 0.05)
            if (
                self.locked_pos_arm is None
                or dt_unseen > eff_mem_sec
                or self.clear_view_unseen_s >= 2.5
            ):
                self._stop_chassis()
                self.pick_state = 'IDLE'
                self.locked_pos_arm = None
                self.locked_world_xy = None
                self.stable_lock_frames = 0
                self.user_pinned_target = False
                self.near_switch_streak = 0
                self.clear_view_unseen_s = 0.0
                self._publish_picker_state('SEARCHING', now, force=True)
                self.get_logger().warn(
                    f'Mat dau hop qua {eff_mem_sec:.1f}s -> Phanh dung xe & xoa muc tieu cu!'
                )
                return

            lx = float(self.locked_pos_arm[0])
            ly = float(self.locked_pos_arm[1])
            lz = float(self.locked_pos_arm[2])
            aligned = self._step_chassis_to_box(now, lx, ly, dt_unseen)
            ik_ok = self._is_box_graspable_now(
                lx, ly, lz, approaching=False, target_y=self._grasp_target_y()
            )
            if aligned and ik_ok and dt_unseen < 1.60:
                self._send_chassis_vel(0.0, 0.0, 0.0)
                if self._ready_to_lock_stationary_grasp(now):
                    self._stop_chassis()
                    self._start_arm_grasp_phases(now)
            else:
                self.base_aligned_since = None
                self.settle_frame_seq = self.frame_seq
            return

        # 1. Đang chạy chu trình gắp 6 bước (UNFOLD -> PREGRASP -> DESCEND -> GRASP -> LIFT -> H2)
        if self.pick_state != 'IDLE':
            self._publish_picker_state('GRASPING', now)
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
                    side_ch0 = home_ch0 if prev[0] < 90.0 else 170.0
                    tgt_unfold = [side_ch0, 42.0, 120.0, 90.0, grip_open]
                    self.pick_phase_dur = self._estimate_move_sec(prev, tgt_unfold, 5.5)
                    self._send_arm_angles(tgt_unfold, explicit_manual=True)
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('PREGRASP', now)

            elif self.pick_state == 'PREGRASP':
                if not self.pick_phase_sent:
                    prev = list(self.last_cmd_angles)
                    ok, sol, _ = self._solve_ik_z_fallback(
                        tx, ty, tz, (0.045, 0.030, 0.020, 0.010), grip_open
                    )
                    if ok:
                        self.pick_phase_dur = self._estimate_move_sec(prev, sol, 2.6)
                        self._send_arm_angles(sol, explicit_manual=True)
                    else:
                        self.pick_phase_dur = 0.8
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('DESCEND', now)

            elif self.pick_state == 'DESCEND':
                if not self.pick_phase_sent:
                    self.grasp_preclamp_done = False
                    prev = list(self.last_cmd_angles)
                    ok, sol, _ = self._solve_ik_z_fallback(
                        tx, ty, tz, (0.0, 0.004, 0.008, 0.012), grip_open
                    )
                    if ok:
                        self.pick_phase_dur = self._estimate_move_sec(prev, sol, 3.6)
                        self._send_arm_angles(sol, explicit_manual=True)
                    else:
                        self.pick_phase_dur = 1.2
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self._enter_pick_phase('GRASP', now)

            elif self.pick_state == 'GRASP':
                if not self.pick_phase_sent:
                    prev = list(self.last_cmd_angles)
                    grasp_sol = list(prev)
                    theta1_deg = math.degrees(math.atan2(ty, max(0.05, tx)))
                    jaw_rel_skew = self._fold_cube_yaw_deg(
                        math.radians(self.locked_box_skew_deg - theta1_deg)
                    )
                    need_preclamp = max(abs(self.locked_box_skew_deg), abs(jaw_rel_skew)) >= 16.0
                    if need_preclamp and not self.grasp_preclamp_done:
                        # Nhịp 1 (hộp xoay chéo): khép nhẹ 54° nắn thẳng hộp vào lòng ngàm trước
                        grasp_sol[4] = max(grip_box + 20.0, 54.0)
                        self.pick_phase_dur = 1.1
                        self.grasp_preclamp_done = True
                        self._send_arm_angles(grasp_sol, explicit_manual=True)
                    else:
                        grasp_sol[4] = grip_box
                        self.pick_phase_dur = 2.6
                        # Gửi đúng góc kẹp đã hiệu chuẩn (34°), KHÔNG gửi thêm lệnh 'grip' (32°)
                        # để tránh ép kẹt servo CH15 gây sụt áp nguồn 5V lúc nâng tay về HOME!
                        self._send_arm_angles(grasp_sol, explicit_manual=True)
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    if (
                        self.grasp_preclamp_done
                        and abs(self.last_cmd_angles[4] - grip_box) > 4.0
                    ):
                        self.pick_phase_t0 = now
                        self.pick_phase_sent = False
                    else:
                        # Kẹp chặt hộp -> về HOME 1 rồi gập CH0(30)->CH3(0)->CH11(180)->CH7(180)
                        self._enter_pick_phase('HOLD_HOME', now)

            elif self.pick_state == 'HOLD_HOME':
                if not self.pick_phase_sent:
                    hold_home = self._home_angles(keep_ch15=grip_box)
                    self.home2_esp32_confirmed = False
                    has_arm_status = self.arm_status_sub.get_publisher_count() > 0
                    # Chờ xác nhận ARM_HOME_READY từ ESP32 (+0.8s ổn định);
                    # dự phòng 52s (bridge) / 50s (direct/offline) để không bao giờ mở kẹp sớm!
                    self.pick_phase_dur = 52.0 if has_arm_status else 50.0
                    self.last_cmd_angles = hold_home
                    self.holding_box = True
                    picked_wxy = (
                        self.locked_world_xy
                        if self.locked_world_xy is not None
                        else self._arm_xy_to_world(tx, ty)
                    )
                    # Giữ trí nhớ các hộp khác trên sàn (chỉ xóa đúng hộp vừa gắp <= 9.5cm)
                    # để sau khi gắp hộp 1 không đâm qua hộp 2/3 ở mép hoặc góc khuất!
                    self.other_boxes_world = [
                        (wx, wy, ts)
                        for (wx, wy, ts) in self.other_boxes_world
                        if math.hypot(wx - picked_wxy[0], wy - picked_wxy[1]) > 0.095
                    ]
                    self.locked_pos_arm = None
                    self.locked_world_xy = None
                    self._publish_box_obstacles_cloud(now, force=True)
                    self.stable_lock_frames = 0
                    self.user_pinned_target = False
                    self.near_switch_streak = 0
                    self.locked_box_skew_deg = 0.0
                    self.locked_box_yaw_world = None
                    self.locked_depth_cloud_info = None
                    self.orbit_align_s = 0.0
                    self.orbit_dir_locked = 0
                    self.last_orbited_world_xy = None
                    self.detour_side = 0
                    self.detour_active = False
                    self._send_special_arm_cmd('home2')
                    auto_rel = bool(self.get_parameter('auto_release_at_home2').value)
                    rel_note = (
                        'Toi HOME 2 se TU MO KEP tha hop & tiep tuc quet Map '
                        '(van bam duoc [O]/[C]/[G] thu cong bat cu luc nao).'
                        if auto_rel
                        else 'Bam [O] khi muon nha hop.'
                    )
                    self.get_logger().info(
                        f'>>> DA KEP CHAT HOP (CH15={grip_box:.0f}d) -> QUAY VE HOME 1 ROI GAP '
                        f'CH0(30)->CH3(0)->CH11(180)->CH7(180) VE HOME 2! {rel_note}'
                    )
                    self.pick_phase_sent = True
                elif dt >= self.pick_phase_dur:
                    self.pick_state = 'IDLE'
                    if bool(self.get_parameter('auto_release_at_home2').value):
                        self.holding_box = False
                        self.last_cmd_angles[4] = grip_open
                        self.auto_pick_cooldown_until = now + 2.5
                        self._send_special_arm_cmd('open')
                        self._publish_picker_state('SEARCHING', now, force=True)
                        self.get_logger().info(
                            '>>> DA VE DEN HOME 2 -> TU DONG MO KEP THA HOP (O) '
                            '& TIEP TUC TIM HOP MOI / SLAM + NAV2!'
                        )
            return

        # 2. Nếu người dùng chấm 2D Goal Pose thủ công trên RViz2 -> LUÔN nhường /cmd_vel
        #    (nếu đang kẹt sát tường trong footprint Nav2 -> tự tách nhẹ ~1s trước rồi nhường ngay)
        if self.manual_goal_active:
            if now < self.goal_wall_escape_until and self.scan_obs_base:
                cl_pt = min(
                    self.scan_obs_base,
                    key=lambda p: self._nav2_footprint_clearance(p[0], p[1]),
                )
                if self._nav2_footprint_clearance(cl_pt[0], cl_pt[1]) < 0.030:
                    ex_w, ey_w = escape_dir_from_obs(cl_pt[0], cl_pt[1])
                    esc_vx = (0.080 if ex_w >= 0.0 else -0.080) if abs(ex_w) >= abs(ey_w) else 0.0
                    esc_vy = (0.088 if ey_w >= 0.0 else -0.088) if abs(ey_w) > abs(ex_w) else 0.0
                    svx, svy, swz = self._apply_bumper_guard(
                        esc_vx, esc_vy, 0.0, 0.0, obs_override=self.scan_obs_base
                    )
                    if abs(svx) > 0.01 or abs(svy) > 0.01:
                        self._send_chassis_vel(svx, svy, swz)
                        self._publish_picker_state('YIELD_MANUAL', now)
                        return
                self.goal_wall_escape_until = 0.0
                self._send_chassis_vel(0.0, 0.0, 0.0)
            if now < self.nav2_busy_until:
                self._yield_chassis_to_nav2()
                self._publish_picker_state('YIELD_MANUAL', now)
                return
            self.manual_goal_active = False

        # 2b. Nếu đang giữ hộp ở HOME 2 (khi tắt auto_release) -> đứng yên tới khi bấm [O]/[G]
        if self.holding_box:
            self._publish_picker_state('HOLDING', now)
            return

        # 3. Chế độ Nhận diện -> Dừng quét Map (nếu đang quét) -> Quỹ đạo A* / Nhích bánh -> Gắp
        if (
            self.live_track_hover
            and self.locked_pos_arm is not None
            and self.stable_lock_frames >= 3
        ):
            if dt_unseen > eff_mem_sec:
                if self.chassis_moving or self.base_align_active:
                    self._stop_chassis()
                self.locked_pos_arm = None
                self.locked_world_xy = None
                self.stable_lock_frames = 0
                self.user_pinned_target = False
                self.near_switch_streak = 0
                self._publish_picker_state('SEARCHING', now, force=True)
                return
            if dt_unseen >= 1.60 and not self.base_approach_enabled:
                if self.chassis_moving:
                    self._send_chassis_vel(0.0, 0.0, 0.0)
                self._publish_picker_state('SEARCHING', now)
                return

            self._publish_picker_state('APPROACHING', now)
            if now < self.nav2_exploring_until:
                self._cancel_nav2_if_active()
                self.picker_handoff_until = now + 0.40
                self.get_logger().info(
                    '>>> Phat hien hop khi dang quet Map -> Tam dung quet Map de tien toi gap!'
                )
                return
            if now < self.picker_handoff_until:
                return

            tx, ty, tz = (
                float(self.locked_pos_arm[0]),
                float(self.locked_pos_arm[1]),
                float(self.locked_pos_arm[2]),
            )
            target_y = self._grasp_target_y()
            grasp_ok = self._is_box_graspable_now(
                tx, ty, tz, approaching=False, target_y=target_y
            )
            out_of_sweet = (not grasp_ok) or dt_unseen >= 1.60

            if self.base_approach_enabled and (out_of_sweet or self.base_align_active):
                if not self.base_align_active:
                    self._lift_arm_clear_of_cam_if_low()
                    self.nudge_cycle_t0 = 0.0
                    self.nudge_pulse_paused = False
                    self.base_aligned_since = None
                self.base_align_active = True
                self.hover_settled_since = None
                aligned = self._step_chassis_to_box(now, tx, ty, dt_unseen)
                if aligned and grasp_ok and dt_unseen < 1.60:
                    self._send_chassis_vel(0.0, 0.0, 0.0)
                    if self.auto_grasp_enabled:
                        if now < self.auto_pick_cooldown_until:
                            return
                        # Dừng hẳn & chờ 2 khung hình tĩnh xác nhận X_arm thật (chống vọt lố!)
                        if self._ready_to_lock_stationary_grasp(now):
                            self._stop_chassis()
                            self._start_arm_grasp_phases(now)
                        return
                    self._stop_chassis()
                else:
                    self.base_aligned_since = None
                    self.settle_frame_seq = self.frame_seq
                    return

            if self.chassis_moving:
                self._stop_chassis()

            if (
                self.auto_grasp_enabled
                and self.base_approach_enabled
                and grasp_ok
                and not out_of_sweet
            ):
                if now < self.auto_pick_cooldown_until:
                    return
                if self._ready_to_lock_stationary_grasp(now):
                    self._start_arm_grasp_phases(now)
                return

            if (now - self.last_hover_send) >= 0.30:
                hover_dz = float(self.get_parameter('hover_z_offset_m').value)
                ok, sol, _ = self._solve_ik_z_fallback(
                    tx, ty, tz, (hover_dz, 0.5 * hover_dz, 0.015, 0.0), grip_open
                )
                if ok:
                    prev_cmd = list(self.last_cmd_angles)
                    diff = max(abs(sol[i] - prev_cmd[i]) for i in range(4))
                    if diff >= 2.2:
                        self.last_hover_send = now
                        if diff >= 3.5:
                            move_s = self._estimate_move_sec(prev_cmd, sol, 1.8)
                            self.hover_eta_wall = max(self.hover_eta_wall, now + move_s)
                        self._send_arm_angles(sol)

                    # Tự động kích hoạt hạ xuống kẹp hộp khi tay đã tới trên hộp & hộp nằm yên 1.6s
                    if self.auto_grasp_enabled and now >= self.auto_pick_cooldown_until:
                        drift = (
                            float(np.linalg.norm(self.locked_pos_arm - self.hover_anchor_xyz))
                            if self.hover_anchor_xyz is not None
                            else 99.0
                        )
                        if drift > 0.018:
                            self.hover_anchor_xyz = self.locked_pos_arm.copy()
                            self.hover_settled_since = now
                        elif now >= self.hover_eta_wall and self.hover_settled_since is not None:
                            if (now - self.hover_settled_since) >= 1.6:
                                self._trigger_grasp()
                                return
                else:
                    self.hover_settled_since = None
        else:
            if self.chassis_moving:
                self._stop_chassis()
            self._publish_picker_state('SEARCHING', now)

    def _filter_temporal_dets(self, cand_dets: list[dict], now: float) -> list[dict]:
        """Suppress 1-frame YOLO/HSV flicker via multi-frame track confirmation."""
        try:
            need_hits = max(1, int(self.get_parameter('det_confirm_frames').value))
        except Exception:
            need_hits = 3
        self.det_tracks = [
            tr for tr in self.det_tracks if (now - tr['last_t']) <= 0.45
        ]
        confirmed: list[dict] = []
        used_idx: set[int] = set()
        for d in cand_dets:
            cx, cy = d['center_px']
            col = d['color_name']
            conf = float(d['conf'])
            best_i = -1
            best_dist = 82.0
            for idx_t, tr in enumerate(self.det_tracks):
                if idx_t in used_idx:
                    continue
                if tr['col'] != col and tr['col'] != 'KHAC' and col != 'KHAC':
                    continue
                dist_px = math.hypot(float(cx) - tr['cx'], float(cy) - tr['cy'])
                if dist_px < best_dist:
                    best_dist = dist_px
                    best_i = idx_t
            if best_i >= 0:
                tr = self.det_tracks[best_i]
                tr['cx'] = 0.5 * tr['cx'] + 0.5 * float(cx)
                tr['cy'] = 0.5 * tr['cy'] + 0.5 * float(cy)
                tr['hits'] = min(12, tr['hits'] + 1)
                tr['last_t'] = now
                tr['max_conf'] = max(tr['max_conf'], conf)
                used_idx.add(best_i)
                hits = tr['hits']
            else:
                hits = 1
                self.det_tracks.append({
                    'cx': float(cx),
                    'cy': float(cy),
                    'col': col,
                    'hits': 1,
                    'last_t': now,
                    'max_conf': conf,
                })
                used_idx.add(len(self.det_tracks) - 1)
            # YOLO tin cậy cao (>=0.62) xác nhận ngay; mức thấp/HSV đòi >=3 frame liên tiếp!
            if conf >= 0.62 or hits >= need_hits:
                d['track_hits'] = hits
                confirmed.append(d)
        return confirmed

    def _submit_vision_frame(
        self,
        raw_bgr: np.ndarray,
        depth_snap: np.ndarray | None,
        header,
        capture_ts: float,
        capture_odom: tuple[float, float, float],
    ) -> None:
        """Queue latest RGB-D frame (depth=1) for non-blocking background YOLO inference."""
        if getattr(self, '_vision_thread', None) is None or not self._vision_thread.is_alive():
            self._process_frame(
                raw_bgr,
                header,
                capture_ts=capture_ts,
                capture_odom=capture_odom,
                depth_override=depth_snap,
            )
            return
        ch0_snap = float(self.last_cmd_angles[0])
        with self._vision_lock:
            self._pending_vision_job = (
                raw_bgr,
                depth_snap,
                header,
                capture_ts,
                capture_odom,
                ch0_snap,
            )
        self._vision_event.set()

    def _vision_worker_loop(self) -> None:
        """Dedicated background YOLO11n ONNX worker so 20Hz wheel control never blocks on Pi 5."""
        while not self._vision_stop:
            self._vision_event.wait(0.10)
            self._vision_event.clear()
            if self._vision_stop:
                break
            with self._vision_lock:
                job = self._pending_vision_job
                self._pending_vision_job = None
            if job is None:
                continue
            raw_bgr, depth_snap, header, cap_ts, cap_odom, ch0_snap = job
            try:
                bgr, cand_dets = self._extract_cand_dets(
                    raw_bgr, depth_snap=depth_snap, ch0_deg_snap=ch0_snap
                )
                with self._vision_lock:
                    self._ready_vision_out = (bgr, cand_dets, header, cap_ts, cap_odom)
            except Exception as exc:
                self.get_logger().warn(f'Background YOLO worker error: {exc}')

    def _consume_vision_output(self) -> None:
        """Apply completed background YOLO detections on ROS main thread (<3ms, lock-safe)."""
        if not hasattr(self, '_vision_lock'):
            return
        with self._vision_lock:
            res = self._ready_vision_out
            self._ready_vision_out = None
        if res is None:
            return
        bgr, cand_dets, header, cap_ts, cap_odom = res
        self._finalize_vision_frame(bgr, cand_dets, header, cap_ts, cap_odom)

    def _extract_cand_dets(
        self,
        raw_bgr: np.ndarray,
        depth_snap: np.ndarray | None = None,
        ch0_deg_snap: float | None = None,
    ) -> tuple[np.ndarray, list[dict]]:
        """Run CPU-heavy resize, YOLO11n ONNX, HSV, and 3D depth back-projection."""
        bgr = cv2.resize(raw_bgr, (640, 480)) if (
            raw_bgr.shape[1] != 640 or raw_bgr.shape[0] != 480
        ) else raw_bgr
        if bool(self.get_parameter('flip_camera_180').value):
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)

        ch0_cur = float(self.last_cmd_angles[0]) if ch0_deg_snap is None else float(ch0_deg_snap)
        raw_dets = self._detect_boxes(bgr)
        cand_dets: list[dict] = []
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

            xyz_arm, c_px = self._box_to_arm_xyz(box, depth_override=depth_snap)
            skew_deg = self._estimate_box_skew_deg(bgr, box, col_name)
            depth_cloud = self._analyze_depth_pointcloud(
                bgr, box, col_name, depth_override=depth_snap
            )
            if depth_cloud is not None:
                if depth_cloud['reject_3d'] and conf < 0.80:
                    continue
                if not depth_cloud['reject_3d']:
                    xyz_arm = depth_cloud['xyz_arm'].copy()
                    skew_deg = float(depth_cloud['yaw_3d_deg'])

            eff_p_chk = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
            if abs(eff_p_chk) > 14.0:
                xa_c, ya_c = float(xyz_arm[0]), float(xyz_arm[1])
                if xa_c < 0.16:
                    continue
                if xa_c < 0.215 and ch0_cur <= 36.5 and ya_c < -0.065:
                    continue
                if xa_c < 0.185 and abs(ya_c) < 0.085 and float(box[3]) >= 340.0:
                    continue

            dist_arm = float(np.linalg.norm(xyz_arm[:2]))
            cand_dets.append({
                'box': box,
                'cls_name': cls_name,
                'color_name': col_name,
                'conf': conf,
                'xyz_arm': xyz_arm,
                'dist_arm': dist_arm,
                'center_px': c_px,
                'skew_deg': skew_deg,
                'depth_cloud': depth_cloud,
            })
        return bgr, cand_dets

    def _finalize_vision_frame(
        self,
        bgr: np.ndarray,
        cand_dets: list[dict],
        header,
        capture_ts: float | None = None,
        capture_odom: tuple[float, float, float] | None = None,
    ) -> None:
        """Confirm tracks, compensate capture->now Odom motion, update lock, and render HUD."""
        now = time.monotonic()
        dt = max(1e-3, now - self.last_frame_ts)
        self.last_frame_ts = now
        fps = 1.0 / dt
        self.fps_ema = fps if self.fps_ema <= 0.0 else (0.85 * self.fps_ema + 0.15 * fps)

        all_dets = self._filter_temporal_dets(cand_dets, now)
        self._update_target_lock_from_dets(
            all_dets, now, capture_ts=capture_ts, capture_odom=capture_odom
        )
        self.frame_seq += 1
        self._render_hud(bgr, header)

    def _process_frame(
        self,
        raw_bgr: np.ndarray,
        header,
        capture_ts: float | None = None,
        capture_odom: tuple[float, float, float] | None = None,
        depth_override: np.ndarray | None = None,
    ) -> None:
        """Run synchronous vision pass for direct tests or when worker thread is inactive."""
        cap_t = time.monotonic() if capture_ts is None else capture_ts
        cap_o = (self.odom_x, self.odom_y, self.odom_yaw) if capture_odom is None else capture_odom
        d_snap = self.depth_img if depth_override is None else depth_override
        bgr, cand_dets = self._extract_cand_dets(raw_bgr, depth_snap=d_snap)
        self._finalize_vision_frame(bgr, cand_dets, header, cap_t, cap_o)

    @staticmethod
    def _fold_cube_yaw_deg(rad_diff: float) -> float:
        """Fold cube yaw error modulo 90 deg into [-45, +45] deg."""
        deg = math.degrees(wrap_angle(rad_diff))
        while deg > 45.0:
            deg -= 90.0
        while deg < -45.0:
            deg += 90.0
        return deg

    def _update_target_lock_from_dets(
        self,
        all_dets: list[dict],
        now: float,
        capture_ts: float | None = None,
        capture_odom: tuple[float, float, float] | None = None,
    ) -> None:
        """Update target lock with capture->now Odom latency compensation & floor obstacles."""
        self.last_frame_capture_ts = float(now if capture_ts is None else capture_ts)
        if capture_odom is not None:
            yaw_delta_deg = math.degrees(
                wrap_angle(float(capture_odom[2]) - self.odom_yaw)
            )
            for d in all_dets:
                wx_c, wy_c = self._arm_xy_to_world(
                    float(d['xyz_arm'][0]),
                    float(d['xyz_arm'][1]),
                    odom_pose=capture_odom,
                )
                ax_now, ay_now = self._world_to_arm_xy(wx_c, wy_c)
                d['xyz_arm'] = np.array(
                    [ax_now, ay_now, float(d['xyz_arm'][2])], dtype=np.float64
                )
                d['dist_arm'] = math.hypot(ax_now, ay_now)
                if 'skew_deg' in d:
                    d['skew_deg'] = self._fold_cube_yaw_deg(
                        math.radians(float(d['skew_deg']) + yaw_delta_deg)
                    )
                dc_item = d.get('depth_cloud')
                if dc_item is not None and not dc_item.get('reject_3d', False):
                    dc_item['xyz_arm'] = d['xyz_arm'].copy()
                    dc_item['yaw_3d_deg'] = self._fold_cube_yaw_deg(
                        math.radians(float(dc_item['yaw_3d_deg']) + yaw_delta_deg)
                    )

        try:
            max_det_d = float(self.get_parameter('max_detect_dist_m').value)
        except Exception:
            max_det_d = 1.75
        dets = [
            d for d in all_dets
            if (self.target_color == 'ANY' or d['color_name'] == self.target_color)
            and float(d['dist_arm']) <= max_det_d
        ]
        # Ưu tiên hộp gần gốc tay máy nhất (kết hợp kiểm chứng đáy sàn y2 khi khoảng cách sát nhau)
        dets.sort(key=lambda d: (d['dist_arm'], -float(d['box'][3])))
        self.detections = dets

        mem_sec = float(self.get_parameter('target_memory_sec').value)
        if self.pending_click is not None:
            px, py = self.pending_click
            self.pending_click = None
            for d in dets:
                x1, y1, x2, y2 = d['box']
                if x1 <= px <= x2 and y1 <= py <= y2:
                    self.locked_pos_arm = d['xyz_arm'].copy()
                    self.locked_z_arm = float(d['xyz_arm'][2])
                    self.locked_world_xy = self._arm_xy_to_world(
                        float(d['xyz_arm'][0]), float(d['xyz_arm'][1])
                    )
                    self.locked_color = d['color_name']
                    self.locked_cls_name = d['cls_name']
                    self.locked_box_2d = d['box'].copy()
                    self.locked_last_seen = now
                    self.stable_lock_frames = 4
                    self.user_pinned_target = True
                    self.near_switch_streak = 0
                    self.other_boxes_world.clear()
                    self.detour_side = 0
                    self.clear_view_unseen_s = 0.0
                    self.search_sweep_s = 0.0
                    self.locked_box_skew_deg = float(d.get('skew_deg', 0.0))
                    dc_c = d.get('depth_cloud')
                    self.locked_depth_cloud_info = dc_c
                    if dc_c is not None and not dc_c.get('reject_3d', False):
                        self.locked_box_yaw_world = wrap_angle(
                            self.odom_yaw + math.radians(float(dc_c['yaw_3d_deg']))
                        )
                        self.locked_box_yaw_depth_t = now
                    else:
                        self.locked_box_yaw_world = None
                    self.orbit_align_s = 0.0
                    self.orbit_dir_locked = 0
                    self.base_aligned_since = None
                    self.hover_settled_since = None
                    self.hover_anchor_xyz = None
                    break

        elif self.locked_pos_arm is not None and dets:
            dt_lost = now - self.locked_last_seen
            ref_arm = (
                np.array(
                    [*self._world_to_arm_xy(*self.locked_world_xy), self.locked_z_arm],
                    dtype=np.float64,
                )
                if (
                    self.locked_world_xy is not None
                    and (
                        self.pick_state == 'BASE_APPROACH'
                        or self.base_align_active
                        or dt_lost > 0.25
                    )
                )
                else self.locked_pos_arm
            )
            idle_unmoving = self.pick_state == 'IDLE' and not self.base_align_active
            gate_m = 0.85 if dt_lost > 0.60 else (0.35 if idle_unmoving else 0.22)
            best_d = None
            best_err = gate_m
            for d in dets:
                if (
                    dt_lost > 0.60
                    and self.locked_color not in ('ANY', 'KHAC')
                    and d['color_name'] not in (self.locked_color, 'KHAC')
                ):
                    continue
                err = float(np.linalg.norm(d['xyz_arm'][:2] - ref_arm[:2]))
                if err < best_err:
                    best_err = err
                    best_d = d
            # Chế độ tự động (không ghim hộp xa): nếu xuất hiện hộp hợp lệ gần hơn nằm
            # chắn hành lang tiến của thân xe (|perp| <= 28cm) hoặc gần hơn rõ rệt -> chuyển ngay
            # sang gắp hộp gần hơn để tuyệt đối không đâm qua hộp gần khi đi lấy hộp xa!
            if (
                not self.user_pinned_target
                and self.auto_lock_nearest
                and not self.holding_box
                and not self.arm_relaxed_state
                and not self.ik_test_mode
                and self.pick_state in ('IDLE', 'BASE_APPROACH')
            ):
                nearest_d = dets[0]
                cur_xy = (
                    best_d['xyz_arm'][:2]
                    if best_d is not None
                    else ref_arm[:2]
                )
                cur_ref_dist = float(np.linalg.norm(cur_xy))
                nx_a = float(nearest_d['xyz_arm'][0])
                ny_a = float(nearest_d['xyz_arm'][1])
                cx_a = float(cur_xy[0])
                cy_a = float(cur_xy[1])
                seg_l = max(1e-3, math.hypot(cx_a, cy_a))
                proj_along = (nx_a * cx_a + ny_a * cy_a) / seg_l
                perp_to_path = abs(nx_a * cy_a - ny_a * cx_a) / seg_l
                blocks_corridor = (
                    0.08 <= proj_along <= (seg_l - 0.04)
                    and perp_to_path <= 0.28
                )
                in_fwd_corridor = abs(ny_a) <= 0.28
                min_margin = 0.04 if blocks_corridor else (0.08 if in_fwd_corridor else 0.12)
                if (
                    nearest_d is not best_d
                    and nearest_d['dist_arm'] >= 0.11
                    and (cur_ref_dist - nearest_d['dist_arm']) >= min_margin
                ):
                    self.near_switch_streak += 1
                    if self.near_switch_streak >= 2:
                        best_d = nearest_d
                        ref_arm = nearest_d['xyz_arm']
                        self.near_switch_streak = 0
                        self.detour_side = 0
                        self.clear_view_unseen_s = 0.0
                        self.search_sweep_s = 0.0
                        self.locked_box_yaw_world = None
                        self.orbit_align_s = 0.0
                        self.orbit_dir_locked = 0
                        self.base_aligned_since = None
                        self.hover_settled_since = None
                        self.hover_anchor_xyz = None
                        self.get_logger().info(
                            f'>>> CHUYEN MUC TIEU SANG HOP GAN HON '
                            f'({nearest_d["dist_arm"]*100:.0f}cm < {cur_ref_dist*100:.0f}cm) '
                            'de tranh dam qua hop o gan!'
                        )
                else:
                    self.near_switch_streak = max(0, self.near_switch_streak - 1)
            if (
                best_d is None
                and idle_unmoving
                and not self.arm_relaxed_state
                and not self.ik_test_mode
            ):
                self.miss_relock_streak += 1
                if self.miss_relock_streak >= 2:
                    best_d = dets[0]
                    ref_arm = best_d['xyz_arm']
                    self.user_pinned_target = False
            if best_d is not None:
                self.miss_relock_streak = 0
                self.search_sweep_s = 0.0
                alpha = (
                    0.90
                    if (
                        self.pick_state == 'BASE_APPROACH'
                        or self.base_align_active
                        or dt_lost > 0.45
                    )
                    else 0.50
                )
                self.locked_pos_arm = (
                    (1.0 - alpha) * ref_arm + alpha * best_d['xyz_arm']
                )
                self.locked_z_arm = float(self.locked_pos_arm[2])
                self.locked_world_xy = self._arm_xy_to_world(
                    float(self.locked_pos_arm[0]), float(self.locked_pos_arm[1])
                )
                if best_d['color_name'] != 'KHAC':
                    self.locked_color = best_d['color_name']
                self.locked_cls_name = best_d['cls_name']
                self.locked_box_2d = best_d['box'].copy()
                self.locked_last_seen = now
                self.stable_lock_frames = min(50, self.stable_lock_frames + 1)
                det_skew = float(best_d.get('skew_deg', 0.0))
                dc_b = best_d.get('depth_cloud')
                if dc_b is not None and not dc_b.get('reject_3d', False):
                    self.locked_depth_cloud_info = dc_b
                    self.locked_box_skew_deg = (
                        0.45 * self.locked_box_skew_deg + 0.55 * float(dc_b['yaw_3d_deg'])
                    )
                    self.locked_box_yaw_world = wrap_angle(
                        self.odom_yaw + math.radians(self.locked_box_skew_deg)
                    )
                    self.locked_box_yaw_depth_t = now
                elif (
                    self.locked_box_yaw_world is not None
                    and (now - self.locked_box_yaw_depth_t) <= 12.0
                ):
                    # Vùng mù IR < 38cm: giữ hướng 3D đã đo từ Depth theo odom + kết hợp 2D!
                    rem_deg = self._fold_cube_yaw_deg(
                        self.locked_box_yaw_world - self.odom_yaw
                    )
                    self.locked_box_skew_deg = (
                        0.65 * rem_deg + 0.35 * det_skew
                        if abs(det_skew) >= 7.0
                        else rem_deg
                    )
                else:
                    self.locked_box_skew_deg = (
                        0.60 * self.locked_box_skew_deg + 0.40 * det_skew
                    )
        elif self.locked_pos_arm is not None:
            out_fov_f = self._is_target_outside_cam_fov()
            if out_fov_f:
                self.last_outside_fov_t = now
            rec_out_f = (now - getattr(self, 'last_outside_fov_t', -99.0)) <= 4.0
            if (out_fov_f or rec_out_f) and (
                self.pick_state == 'BASE_APPROACH' or self.base_align_active
            ):
                frame_mem_sec = max(mem_sec, 42.0)
            elif 0.0 < self.search_sweep_s < 12.6:
                frame_mem_sec = max(mem_sec, 42.0)
            elif self.detour_active or self._is_target_occluded_by_obstacle(now):
                frame_mem_sec = max(mem_sec, 22.0)
            else:
                frame_mem_sec = 2.5
            if (
                (now - self.locked_last_seen) > frame_mem_sec
                and not self.arm_relaxed_state
                and not self.ik_test_mode
            ):
                self.locked_pos_arm = None
                self.locked_world_xy = None
                self.stable_lock_frames = 0
                self.miss_relock_streak = 0
                self.user_pinned_target = False
                self.near_switch_streak = 0
                self.search_sweep_s = 0.0
                self.locked_box_skew_deg = 0.0
                self.locked_box_yaw_world = None
                self.locked_depth_cloud_info = None
                self.orbit_align_s = 0.0
                self.orbit_dir_locked = 0

        if self.locked_pos_arm is None and self.auto_lock_nearest and dets:
            first = dets[0]
            self.locked_pos_arm = first['xyz_arm'].copy()
            self.locked_z_arm = float(first['xyz_arm'][2])
            self.locked_world_xy = self._arm_xy_to_world(
                float(first['xyz_arm'][0]), float(first['xyz_arm'][1])
            )
            self.locked_color = first['color_name']
            self.locked_cls_name = first['cls_name']
            self.locked_box_2d = first['box'].copy()
            self.locked_last_seen = now
            self.stable_lock_frames = 1
            self.user_pinned_target = False
            self.near_switch_streak = 0
            self.search_sweep_s = 0.0
            self.locked_box_skew_deg = float(first.get('skew_deg', 0.0))
            self.locked_depth_cloud_info = first.get('depth_cloud')
            dc_f = first.get('depth_cloud')
            if dc_f is not None and not dc_f.get('reject_3d', False):
                self.locked_box_yaw_world = wrap_angle(
                    self.odom_yaw + math.radians(float(dc_f['yaw_3d_deg']))
                )
                self.locked_box_yaw_depth_t = now
            else:
                self.locked_box_yaw_world = None
            same_orb_box = (
                self.last_orbited_world_xy is not None
                and self.locked_world_xy is not None
                and math.hypot(
                    self.locked_world_xy[0] - self.last_orbited_world_xy[0],
                    self.locked_world_xy[1] - self.last_orbited_world_xy[1],
                ) <= 0.18
            )
            if not same_orb_box:
                self.orbit_align_s = 0.0
                self.orbit_dir_locked = 0

        # Lưu tất cả các hộp KHÁC (màu khác / hộp gần bị bỏ qua khi user click hộp xa) làm vật cản
        # ảo trên sàn cho A* & khiên đa giác -> tuyệt đối không cán/đâm qua hộp gần hơn!
        if not self.holding_box and self.pick_state not in ('DESCEND', 'GRASP', 'LIFT'):
            self.other_boxes_world = [
                (wx, wy, ts) for (wx, wy, ts) in self.other_boxes_world if (now - ts) <= 45.0
            ]
            for d in all_dets:
                if d['dist_arm'] < 0.12:
                    continue
                wx_d, wy_d = self._arm_xy_to_world(
                    float(d['xyz_arm'][0]), float(d['xyz_arm'][1])
                )
                if (
                    self.locked_world_xy is not None
                    and math.hypot(
                        wx_d - self.locked_world_xy[0], wy_d - self.locked_world_xy[1]
                    ) < 0.075
                ):
                    continue
                updated = False
                for idx_o, (owx, owy, _ots) in enumerate(self.other_boxes_world):
                    if math.hypot(wx_d - owx, wy_d - owy) < 0.085:
                        self.other_boxes_world[idx_o] = (
                            0.5 * owx + 0.5 * wx_d,
                            0.5 * owy + 0.5 * wy_d,
                            now,
                        )
                        updated = True
                        break
                if not updated and len(self.other_boxes_world) < 16:
                    self.other_boxes_world.append((wx_d, wy_d, now))

    def _project_base_pt_to_px(self, xb: float, yb: float) -> tuple[int, int] | None:
        """Project floor point (xb, yb, floor_z) in base_link onto 640x480 camera HUD."""
        mount_x = float(self.get_parameter('arm_mount_x_base_m').value)
        cam_dx = float(self.get_parameter('cam_dx_m').value) + self.x_nudge_m
        cam_dy = self._effective_cam_dy()
        cam_dz = float(self.get_parameter('cam_dz_m').value)
        floor_z = float(self.get_parameter('floor_z_m').value)
        eff_pitch = float(self.get_parameter('cam_pitch_deg').value) + self.pitch_nudge_deg
        eff_yaw = float(self.get_parameter('cam_yaw_deg').value) + getattr(
            self, 'yaw_nudge_deg', 0.0
        )
        cp = math.cos(math.radians(eff_pitch))
        sp = math.sin(math.radians(eff_pitch))
        cyw = math.cos(math.radians(eff_yaw))
        syw = math.sin(math.radians(eff_yaw))

        dx = (xb - mount_x) - cam_dx
        dy = yb - cam_dy
        dz = floor_z - cam_dz

        x1 = dx * cyw + dy * syw
        y1 = -dx * syw + dy * cyw
        z_c = x1 * cp - dz * sp
        if z_c <= 0.08:
            return None
        x_c = -y1
        y_c = -x1 * sp - dz * cp
        u = int(round(self.cx + self.fx * (x_c / z_c)))
        v = int(round(self.cy + self.fy * (y_c / z_c)))
        if -120 <= u <= 760 and 62 <= v <= 478:
            return (max(0, min(639, u)), max(62, min(438, v)))
        return None

    def _render_hud(self, bgr: np.ndarray, header) -> None:
        """Render interactive Option 3 HUD with 3D arm coordinates and planned A* trajectory."""
        vis = bgr.copy()
        grip_open = float(self.get_parameter('grip_open_deg').value)
        now_hud = time.monotonic()
        target_y_m = self._grasp_target_y()
        target_y_cm = target_y_m * 100.0
        mount_x_hud = float(self.get_parameter('arm_mount_x_base_m').value)
        _, standoff_hud = self._get_standoff_bounds(target_y_m)
        sw_px = self._project_base_pt_to_px(mount_x_hud + standoff_hud, target_y_m)
        sw_u, sw_v = sw_px if sw_px is not None else (320, 330)
        # Tâm ngắm 3D đúng điểm ngọt gắp hộp (X_arm=24.6cm, Y=target_y) chiếu lên mặt sàn
        cv2.line(vis, (sw_u, 66), (sw_u, 476), (70, 175, 175), 1)
        cv2.line(vis, (max(0, sw_u - 16), sw_v), (min(639, sw_u + 16), sw_v), (70, 175, 175), 1)

        # Vẽ quỹ đạo A* tránh vật cản trực tiếp lên mặt sàn nếu xe đang chạy quỹ đạo tiếp cận
        if (
            (self.pick_state == 'BASE_APPROACH' or self.base_align_active)
            and len(self.latest_planned_path) >= 2
        ):
            px_pts: list[tuple[int, int]] = []
            for p_idx in range(len(self.latest_planned_path) - 1):
                x0, y0 = self.latest_planned_path[p_idx]
                x1, y1 = self.latest_planned_path[p_idx + 1]
                for sub_i in range(6):
                    t_s = sub_i / 5.0
                    proj = self._project_base_pt_to_px(
                        x0 + t_s * (x1 - x0), y0 + t_s * (y1 - y0)
                    )
                    if proj is not None:
                        px_pts.append(proj)
            for k in range(len(px_pts) - 1):
                cv2.line(vis, px_pts[k], px_pts[k + 1], (40, 250, 90), 3)
            if px_pts:
                cv2.circle(vis, px_pts[-1], 6, (0, 220, 255), -1)

        for idx, d in enumerate(self.detections):
            x1, y1, x2, y2 = [int(round(v)) for v in d['box']]
            col, txt_col = BOX_COLOR_THEME.get(d['color_name'], BOX_COLOR_THEME['KHAC'])
            xyz = d['xyz_arm']
            ik_ok = self._is_box_graspable_now(
                float(xyz[0]),
                float(xyz[1]),
                float(xyz[2]),
                approaching=False,
                target_y=target_y_m,
            )
            is_sel = (
                self.locked_pos_arm is not None
                and float(np.linalg.norm(xyz - self.locked_pos_arm)) < 0.04
            )
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 4 if is_sel else 2)
            reach_tag = 'TRONG TAM' if ik_ok else 'NGOAI TAM'
            dc_i = d.get('depth_cloud')
            d3d_tag = (
                f' D3D:{dc_i["yaw_3d_deg"]:+.0f}d'
                if (dc_i is not None and not dc_i.get('reject_3d', False))
                else ''
            )
            lbl = (
                f'{"[ MUC TIEU ] " if is_sel else f"#{idx+1} "}{d["cls_name"]} '
                f'({xyz[0]*100:.0f},{xyz[1]*100:.0f},{xyz[2]*100:.0f}cm){d3d_tag} [{reach_tag}]'
            )
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(vis, (x1, ly - th - 6), (x1 + tw + 6, ly), col, -1)
            cv2.putText(vis, lbl, (x1 + 3, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, txt_col, 2)

        # Thanh trạng thái trên cùng & dòng xem trước góc IK
        cv2.rectangle(vis, (0, 0), (640, 62), (20, 20, 20), -1)
        arm_str = 'ON' if self.arm_enabled else 'OFF'
        trk_str = 'ON' if self.live_track_hover else 'OFF'
        ap_str = 'ON' if self.auto_grasp_enabled else 'OFF'
        xe_str = 'ON' if self.base_approach_enabled else 'OFF'
        is_holding_idle = self.pick_state == 'IDLE' and self.holding_box
        if not self.arm_enabled:
            st_tag = 'DANG_TAT...' if self.arm_powering_off else 'TAY_TAT(E)'
        elif self.arm_relaxed_state:
            st_tag = 'THA_LONG(S)'
        elif self.ik_test_mode and self.pick_state == 'IDLE':
            st_tag = 'IK_LOCK(K)'
        elif self.base_align_active and self.pick_state == 'IDLE':
            st_tag = 'XE_NHICH'
        elif is_holding_idle:
            st_tag = 'HOLDING_BOX'
        else:
            st_tag = self.pick_state
        top_line = (
            f'[PICKER] {st_tag} | Tay[E]:{arm_str} | Xe[B]:{xe_str} | '
            f'Trk[T]:{trk_str} | Auto[P]:{ap_str} | {self.fps_ema:.0f}FPS'
        )
        top_col = (80, 235, 120) if self.arm_enabled else (90, 120, 255)
        cv2.putText(vis, top_line, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, top_col, 2)

        if not self.arm_enabled:
            if self.arm_powering_off:
                sub_line = (
                    'DANG GAP TAY MAY VE HOME 2 ROI NGAT PWM... '
                    '(Bam [X] neu can ngat khan cap 0ms)'
                )
                sub_col = (60, 205, 255)
            else:
                sub_line = (
                    'TAY MAY DANG TAT & KHOA AN TOAN! '
                    'Bam nut [TAY:OFF] (phim E) hoac arm_ctl.sh on de bat lai'
                )
                sub_col = (85, 110, 255)
        elif (
            self.manual_goal_active
            and now_hud < self.nav2_busy_until
            and self.pick_state == 'IDLE'
        ):
            sub_line = (
                'DANG DI CHUYEN THEO 2D GOAL POSE / NAV2... '
                '(Toi dich tu tiep tuc | Bam [G] de dung & gap ngay)'
            )
            sub_col = (60, 235, 255)
        elif (
            now_hud < self.nav2_exploring_until
            and self.locked_pos_arm is None
            and self.pick_state == 'IDLE'
            and not self.holding_box
        ):
            sub_line = (
                'KHONG THAY HOP -> XE DANG TU HANH QUET MAP TIM HOP MOI... '
                '(Thay hop tu dung de gap!)'
            )
            sub_col = (80, 240, 255)
        elif self.holding_box and self.pick_state == 'IDLE':
            sub_line = (
                f'DANG GIU CHAT HOP (CH15={self._effective_grip_box_deg():.0f}d)! '
                'Bam [O] de mo kep nha hop, hoac [G] de gap tiep'
            )
            sub_col = (80, 255, 180)
        elif self.locked_pos_arm is not None:
            lx, ly_m, lz = self.locked_pos_arm
            ok, sol, _p_deg = self._solve_ik_z_fallback(
                float(lx), float(ly_m), float(lz), (0.0, 0.005, 0.010, 0.015), grip_open
            )
            if self.pick_state == 'BASE_APPROACH' or self.base_align_active:
                occl_s = now_hud - self.locked_last_seen
                if occl_s >= 1.60:
                    sub_line = (
                        f'NHO ODOM ({occl_s:.1f}s): VONG NE VAT CAN TOI '
                        f'XYZ({lx*100:.0f},{ly_m*100:+.0f}cm) | [B]/[S]:Dung'
                    )
                    sub_col = (40, 215, 255)
                elif self.detour_active:
                    st_cm = standoff_hud * 100.0
                    sub_line = (
                        f'QUY DAO A* TIEP CAN: XYZ({lx*100:.1f},{ly_m*100:+.1f}cm) '
                        f'-> ({st_cm:.1f},{target_y_cm:+.1f}cm) | [B]/[S]:Dung'
                    )
                    sub_col = (75, 250, 145)
                else:
                    st_cm = standoff_hud * 100.0
                    sub_line = (
                        f'XE TIEN VAO TAM IK: XYZ({lx*100:.1f},{ly_m*100:+.1f}cm) '
                        f'-> ({st_cm:.1f},{target_y_cm:+.1f}cm) | [B]/[S]:Dung'
                    )
                    sub_col = (70, 240, 255)
            elif ok and self.arm_relaxed_state:
                sub_line = (
                    f'THA LONG! IK[0:{sol[0]:.0f} 3:{sol[1]:.0f} 7:{sol[2]:.0f} 11:{sol[3]:.0f}] '
                    '-> Dua tay toi hop, bam [K]:Khoa IK / [C]:Kep'
                )
                sub_col = (80, 235, 255)
            elif ok:
                sub_line = (
                    f'XYZ({lx*100:.1f},{ly_m*100:.1f},{lz*100:.1f}cm) '
                    f'IK[0:{sol[0]:.0f} 3:{sol[1]:.0f} 7:{sol[2]:.0f} 11:{sol[3]:.0f}] '
                    f'dZ:{self.z_nudge_m*100:+.1f}cm | [K]:IK [C]:Kep [G]:Gap'
                )
                sub_col = (100, 220, 255)
            elif self.base_approach_enabled:
                sub_line = (
                    f'Hop ({lx*100:.1f},{ly_m*100:+.1f}cm) NGOAI TAM TAY -> '
                    'Bam [G] hoac bat [T] de xe tu nhich banh toi gap!'
                )
                sub_col = (80, 210, 255)
            else:
                sub_line = (
                    f'Hop ({lx*100:.1f},{ly_m*100:+.1f}cm) NGOAI TAM VUON '
                    '-> Bam nut [XE[B]] de cho xe nhich banh toi!'
                )
                sub_col = (80, 110, 255)
        else:
            sub_line = (
                'Dat hop mau truoc camera (S:Tha long | K:Khoa IK | C:Kep | G:Gap | O:Mo)'
            )
            sub_col = (200, 200, 200)

        cv2.putText(vis, sub_line, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sub_col, 1)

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
                cv2.resizeWindow(self.window_name, 900, 680)
                cv2.setMouseCallback(self.window_name, self._on_mouse)
                self.gui_ready = True
            shown_local = self._draw_hud_buttons(vis)
            cv2.imshow(self.window_name, shown_local)
            raw_key = cv2.waitKey(1)
            if raw_key != -1:
                mapped = self._key_to_cmd(raw_key & 0xFF)
                if mapped is not None:
                    cmd_msg = String()
                    cmd_msg.data = mapped
                    self._ext_cmd_cb(cmd_msg)


def main(args=None) -> None:
    """Entry point for Option 3 AstraBoxArmPicker node."""
    os.environ['QT_IM_MODULE'] = 'none'
    os.environ['GTK_IM_MODULE'] = 'gtk-im-context-simple'
    os.environ['XMODIFIERS'] = '@im=none'
    rclpy.init(args=args)
    node = AstraBoxArmPicker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cap is not None:
            node.cap.release()
        if node.camera_mode != 'pi_viewer':
            node._stop_chassis()
        node._close_direct_serial()
        if node.gui_ready:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
