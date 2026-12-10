"""A* global planner over /map plus reactive LiDAR local obstacle avoidance."""

import heapq
import math
import time
from typing import Dict, List, Optional, Tuple

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from nidar_interfaces.action import NavigateTo
from nidar_interfaces.msg import FlightState
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def should_append_trajectory_point(
    last_xy: Optional[Tuple[float, float]], x: float, y: float, min_step_m: float = 0.10
) -> bool:
    """Return True if (x, y) is finite and represents initial takeoff or min_step_m displacement."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    if last_xy is None:
        return True
    return math.hypot(x - last_xy[0], y - last_xy[1]) >= max(0.01, float(min_step_m))


def validate_occupancy_grid(
    msg: Optional[OccupancyGrid],
    expected_frame: str = "map",
    last_rx_monotonic: Optional[float] = None,
    now_monotonic: Optional[float] = None,
    max_age_sec: Optional[float] = None,
) -> Tuple[bool, str]:
    """Validate OccupancyGrid geometry, buffer length, frame_id, and freshness."""
    if msg is None:
        return False, "No occupancy grid received"
    if expected_frame and msg.header.frame_id != expected_frame:
        return False, f"Unexpected map frame '{msg.header.frame_id}' (expected '{expected_frame}')"
    res = float(msg.info.resolution)
    if not math.isfinite(res) or res <= 0.0:
        return False, "Occupancy grid resolution must be positive and finite"
    w = int(msg.info.width)
    h = int(msg.info.height)
    if w <= 0 or h <= 0:
        return False, "Occupancy grid dimensions must be positive"
    if len(msg.data) != w * h:
        return False, f"Occupancy grid data length {len(msg.data)} != {w}*{h}"
    ox = float(msg.info.origin.position.x)
    oy = float(msg.info.origin.position.y)
    if not (math.isfinite(ox) and math.isfinite(oy)):
        return False, "Occupancy grid origin must be finite"
    if max_age_sec is not None and last_rx_monotonic is not None:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        age = now - last_rx_monotonic
        if not math.isfinite(age) or age < 0.0 or age > max_age_sec:
            return False, f"Occupancy grid is outdated (age={age:.2f}s)"
    return True, ""


def world_to_grid(
    wx: float,
    wy: float,
    origin_x: float,
    origin_y: float,
    resolution: float,
    width: int,
    height: int,
) -> Optional[Tuple[int, int]]:
    """Convert world (map) coordinates to grid cell indices, or None if out of bounds."""
    if not all(math.isfinite(v) for v in (wx, wy, origin_x, origin_y, resolution)):
        return None
    if resolution <= 0.0 or width <= 0 or height <= 0:
        return None
    gx = int(math.floor((wx - origin_x) / resolution))
    gy = int(math.floor((wy - origin_y) / resolution))
    if 0 <= gx < width and 0 <= gy < height:
        return (gx, gy)
    return None


def grid_to_world(
    gx: int, gy: int, origin_x: float, origin_y: float, resolution: float
) -> Tuple[float, float]:
    """Convert grid cell indices to world cell-center coordinates."""
    return (origin_x + (gx + 0.5) * resolution, origin_y + (gy + 0.5) * resolution)


def classify_occupancy_grid(
    msg: OccupancyGrid,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks (free, occupied, unknown) for an OccupancyGrid."""
    w, h = int(msg.info.width), int(msg.info.height)
    raw = np.asarray(msg.data, dtype=np.int8).reshape((h, w))
    free = raw == 0
    occupied = raw >= 65
    unknown = raw < 0
    return free, occupied, unknown


def build_planning_grid(
    msg: OccupancyGrid, inflation_radius_m: float, allow_unknown: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (blocked, inflated_occupied) boolean grids from an OccupancyGrid."""
    w, h = int(msg.info.width), int(msg.info.height)
    res = float(msg.info.resolution)
    _free, occupied, unknown = classify_occupancy_grid(msg)
    raw = np.asarray(msg.data, dtype=np.int8).reshape((h, w))
    uncertain = (raw > 0) & (raw < 65)

    rad_cells = max(1, int(math.ceil(inflation_radius_m / res)))
    inflated_occupied = occupied.copy()
    occ_ys, occ_xs = np.where(occupied)
    if len(occ_xs) > 0:
        for dy in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                if dx * dx + dy * dy > rad_cells * rad_cells:
                    continue
                ny = np.clip(occ_ys + dy, 0, h - 1)
                nx = np.clip(occ_xs + dx, 0, w - 1)
                inflated_occupied[ny, nx] = True

    blocked = inflated_occupied | uncertain
    if not allow_unknown:
        blocked = blocked | unknown
    return blocked, inflated_occupied


def _nearest_unblocked_cell(
    blocked: np.ndarray,
    cell: Tuple[int, int],
    max_radius: int = 4,
    forbidden: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int]]:
    h, w = blocked.shape
    cx, cy = cell
    if 0 <= cx < w and 0 <= cy < h and not blocked[cy, cx]:
        return cell
    best = None
    best_d2 = max_radius * max_radius + 1
    for dy in range(-max_radius, max_radius + 1):
        for dx in range(-max_radius, max_radius + 1):
            d2 = dx * dx + dy * dy
            if d2 > max_radius * max_radius:
                continue
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if forbidden is not None and forbidden[ny, nx]:
                continue
            if not blocked[ny, nx] and d2 < best_d2:
                best_d2 = d2
                best = (nx, ny)
    return best


def _line_is_clear(
    blocked: np.ndarray, c0: Tuple[int, int], c1: Tuple[int, int]
) -> bool:
    """Return True if all cells along the Bresenham segment c0->c1 are unblocked."""
    x0, y0 = c0
    x1, y1 = c1
    h, w = blocked.shape
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        if not (0 <= x < w and 0 <= y < h) or blocked[y, x]:
            return False
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return True


def _prune_path_los(
    blocked: np.ndarray, cells: List[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """Prune intermediate grid cells while preserving line-of-sight clearance."""
    if len(cells) <= 2:
        return list(cells)
    pruned = [cells[0]]
    anchor_idx = 0
    while anchor_idx < len(cells) - 1:
        next_idx = len(cells) - 1
        while next_idx > anchor_idx + 1:
            if _line_is_clear(blocked, cells[anchor_idx], cells[next_idx]):
                break
            next_idx -= 1
        pruned.append(cells[next_idx])
        anchor_idx = next_idx
    return pruned


def _a_star(
    blocked: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> Optional[List[Tuple[int, int]]]:
    """8-connected A* planner on boolean blocked grid (H, W) with corner-cutting guard."""
    h, w = blocked.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None
    if blocked[gy, gx]:
        nudged_goal = _nearest_unblocked_cell(blocked, (gx, gy), max_radius=4)
        if nudged_goal is None:
            return None
        gx, gy = nudged_goal

    neighbors = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (-1, -1, 1.41421356),
    ]
    open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, (sx, sy))]
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {(sx, sy): 0.0}

    while open_heap:
        _, curr = heapq.heappop(open_heap)
        if curr == (gx, gy):
            path = [curr]
            while curr in came_from:
                curr = came_from[curr]
                path.append(curr)
            path.reverse()
            return path

        cx, cy = curr
        curr_g = g_score[curr]
        for dx, dy, step_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if blocked[ny, nx] and (nx, ny) != (sx, sy):
                continue
            # Prevent diagonal corner-cutting past occupied cells
            if dx != 0 and dy != 0:
                if (blocked[cy, cx + dx] and (cx + dx, cy) != (sx, sy)) or (
                    blocked[cy + dy, cx] and (cx, cy + dy) != (sx, sy)
                ):
                    continue
            tentative_g = curr_g + step_cost
            nxt = (nx, ny)
            if tentative_g < g_score.get(nxt, math.inf):
                came_from[nxt] = curr
                g_score[nxt] = tentative_g
                h_cost = math.hypot(gx - nx, gy - ny)
                heapq.heappush(open_heap, (tentative_g + h_cost, nxt))
    return None


def analyze_laser_scan(
    scan: Optional[LaserScan],
    min_clearance_m: float,
    max_vx: float,
    max_vy: float,
) -> Tuple[float, float, float, Optional[float]]:
    """Compute repulsive body-frame vector, min obstacle distance, and closest beam angle."""
    if scan is None or not scan.ranges:
        return 0.0, 0.0, math.inf, None
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = (
        scan.angle_min
        + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
    )
    r_min = max(0.05, float(scan.range_min)) if math.isfinite(scan.range_min) else 0.05
    if math.isfinite(scan.range_max) and scan.range_max > r_min:
        valid = np.isfinite(ranges) & (ranges >= r_min) & (ranges <= scan.range_max)
    else:
        valid = np.isfinite(ranges) & (ranges >= r_min)
    if not np.any(valid):
        return 0.0, 0.0, math.inf, None

    r_valid = ranges[valid]
    a_valid = angles[valid]
    min_idx = int(np.argmin(r_valid))
    min_obs = float(r_valid[min_idx])
    closest_angle = float(a_valid[min_idx])

    influence = min_clearance_m + 0.12
    close = r_valid < influence
    if not np.any(close):
        return 0.0, 0.0, min_obs, closest_angle

    r_c = np.maximum(0.15, r_valid[close])
    a_c = a_valid[close]
    strength = ((influence - r_c) / influence) ** 2
    rx = -float(np.mean(strength * np.cos(a_c))) * max_vx * 1.1
    ry = -float(np.mean(strength * np.sin(a_c))) * max_vy * 1.1
    return rx, ry, min_obs, closest_angle


def apply_obstacle_safety(
    vx_b: float,
    vy_b: float,
    wz: float,
    min_obs: float,
    closest_angle: Optional[float],
    min_clearance_m: float,
    emergency_stop_m: float,
    max_vx: float,
    max_vy: float,
    max_wz: float,
) -> Tuple[Twist, bool, bool]:
    """Enforce directional obstacle clearance, emergency stop, and velocity limits."""
    cmd = Twist()
    if not (math.isfinite(vx_b) and math.isfinite(vy_b) and math.isfinite(wz)):
        return cmd, True, True

    if math.isfinite(min_obs) and min_obs < emergency_stop_m:
        return cmd, True, True

    obstacle_near = math.isfinite(min_obs) and min_obs < min_clearance_m
    if obstacle_near and closest_angle is not None and math.isfinite(closest_angle):
        nx = math.cos(closest_angle)
        ny = math.sin(closest_angle)
        into_obstacle = vx_b * nx + vy_b * ny
        if into_obstacle > 0.0:
            vx_b -= into_obstacle * nx
            vy_b -= into_obstacle * ny

    cmd.linear.x = float(max(-max_vx, min(max_vx, vx_b)))
    cmd.linear.y = float(max(-max_vy, min(max_vy, vy_b)))
    cmd.angular.z = float(max(-max_wz, min(max_wz, wz)))
    return cmd, False, obstacle_near


class NavigatorNode(Node):
    """Serves NavigateTo with A* global planning and LiDAR obstacle avoidance."""

    def __init__(self) -> None:
        super().__init__("navigator_node")

        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_footprint_frame", "base_footprint")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("max_linear_vel_mps", 0.60)
        self.declare_parameter("max_lateral_vel_mps", 0.35)
        self.declare_parameter("max_vertical_vel_mps", 0.30)
        self.declare_parameter("max_angular_vel_rps", 0.80)
        self.declare_parameter("inflation_radius_m", 0.45)
        self.declare_parameter("min_obstacle_clearance_m", 0.45)
        self.declare_parameter("emergency_stop_distance_m", 0.32)
        self.declare_parameter("goal_tolerance_m", 0.35)
        self.declare_parameter("goal_timeout_sec", 90.0)
        self.declare_parameter("map_timeout_sec", 10.0)
        self.declare_parameter("scan_timeout_sec", 1.0)
        self.declare_parameter("odom_timeout_sec", 1.0)
        self.declare_parameter("lookahead_check_sec", 0.40)
        self.declare_parameter("trajectory_step_m", 0.10)
        self.declare_parameter("pan_on_goal_arrival", False)
        self.declare_parameter("pan_angular_vel_rps", 0.70)

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._footprint_frame = str(self.get_parameter("base_footprint_frame").value)
        self._use_sim_clock = bool(self.get_parameter("use_sim_time").value)
        self._rate_hz = float(self.get_parameter("control_rate_hz").value)
        self._max_vx = float(self.get_parameter("max_linear_vel_mps").value)
        self._max_vy = float(self.get_parameter("max_lateral_vel_mps").value)
        self._max_vz = float(self.get_parameter("max_vertical_vel_mps").value)
        self._max_wz = float(self.get_parameter("max_angular_vel_rps").value)
        self._inflation_r = float(self.get_parameter("inflation_radius_m").value)
        self._min_clearance = float(self.get_parameter("min_obstacle_clearance_m").value)
        self._emergency_stop_dist = float(
            self.get_parameter("emergency_stop_distance_m").value
        )
        self._default_tol = float(self.get_parameter("goal_tolerance_m").value)
        self._goal_timeout = float(self.get_parameter("goal_timeout_sec").value)
        self._map_timeout = float(self.get_parameter("map_timeout_sec").value)
        self._scan_timeout = float(self.get_parameter("scan_timeout_sec").value)
        self._odom_timeout = float(self.get_parameter("odom_timeout_sec").value)
        self._lookahead_sec = float(self.get_parameter("lookahead_check_sec").value)
        self._traj_step_m = float(self.get_parameter("trajectory_step_m").value)
        self._pan_on_arrival = bool(self.get_parameter("pan_on_goal_arrival").value)
        self._pan_wz = float(self.get_parameter("pan_angular_vel_rps").value)

        self._cb_group = ReentrantCallbackGroup()
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._latest_map: Optional[OccupancyGrid] = None
        self._last_map_monotonic: Optional[float] = None
        self._latest_scan: Optional[LaserScan] = None
        self._last_scan_monotonic: Optional[float] = None
        self._pose = (0.0, 0.0, 0.0)
        self._pose_z = 0.0
        self._has_odom = False
        self._last_odom_monotonic: Optional[float] = None
        self._has_navigated = False
        self._goal_active = False
        self._flight_armed = False
        self._takeoff_started = False
        self._trajectory_poses: List[PoseStamped] = []
        self._last_traj_xy: Optional[Tuple[float, float]] = None

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._cmd_pub = self.create_publisher(Twist, "/nidar/nav/cmd_vel", reliable_qos)
        self._path_pub = self.create_publisher(Path, "/nidar/nav/global_path", reliable_qos)
        self._trajectory_pub = self.create_publisher(Path, "/nidar/nav/trajectory", map_qos)

        self.create_subscription(
            OccupancyGrid, "/map", self._map_cb, map_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data, callback_group=self._cb_group
        )
        self.create_subscription(
            Odometry, "/odom", self._odom_cb, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            FlightState, "/nidar/flight/status", self._flight_status_cb, reliable_qos, callback_group=self._cb_group
        )

        self._action_server = ActionServer(
            self,
            NavigateTo,
            "/nidar/nav/navigate_to_goal",
            execute_callback=self._execute_goal,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self._cb_group,
        )
        self.create_timer(0.1, self._hover_keepalive_tick, callback_group=self._cb_group)
        self.get_logger().info("Navigator node initialized.")

    def _nav_now_sec(self) -> float:
        if getattr(self, "_use_sim_clock", False):
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _resolve_map_pose(self) -> Tuple[float, float, float]:
        """Return (x, y, yaw) in map frame via TF2, falling back to odom pose."""
        tf_buf = getattr(self, "_tf_buffer", None)
        if tf_buf is not None:
            try:
                tf_msg = tf_buf.lookup_transform(
                    self._map_frame,
                    getattr(self, "_footprint_frame", "base_footprint"),
                    rclpy.time.Time(),
                    timeout=Duration(seconds=0.02),
                )
                tr = tf_msg.transform.translation
                rot = tf_msg.transform.rotation
                if all(math.isfinite(v) for v in (tr.x, tr.y, rot.x, rot.y, rot.z, rot.w)):
                    return (
                        float(tr.x),
                        float(tr.y),
                        _yaw_from_quat(rot.x, rot.y, rot.z, rot.w),
                    )
            except TransformException:
                pass
        return self._pose

    def _hover_keepalive_tick(self) -> None:
        """Hold hover setpoint between navigation goals once autonomous flight has started."""
        if self._has_navigated and not self._goal_active:
            self._cmd_pub.publish(Twist())

    def _flight_status_cb(self, msg: FlightState) -> None:
        self._flight_armed = bool(msg.armed)
        if self._flight_armed and not self._takeoff_started:
            self._takeoff_started = True
            self._record_trajectory_point(self._pose[0], self._pose[1], self._pose_z)

    def _record_trajectory_point(self, mx: float, my: float, mz: float) -> None:
        if not should_append_trajectory_point(self._last_traj_xy, mx, my, self._traj_step_m):
            return
        stamp = self.get_clock().now().to_msg()
        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = self._map_frame
        ps.pose.position.x = float(mx)
        ps.pose.position.y = float(my)
        ps.pose.position.z = float(mz)
        yaw = self._pose[2]
        ps.pose.orientation.z = math.sin(0.5 * yaw)
        ps.pose.orientation.w = math.cos(0.5 * yaw)
        self._trajectory_poses.append(ps)
        self._last_traj_xy = (float(mx), float(my))

        traj = Path()
        traj.header.stamp = stamp
        traj.header.frame_id = self._map_frame
        traj.poses = list(self._trajectory_poses)
        self._trajectory_pub.publish(traj)

    def _map_cb(self, msg: OccupancyGrid) -> None:
        valid, reason = validate_occupancy_grid(msg, expected_frame=self._map_frame)
        if not valid:
            self.get_logger().warning(f"Rejected invalid /map: {reason}")
            return
        self._latest_map = msg
        self._last_map_monotonic = self._nav_now_sec()

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg
        self._last_scan_monotonic = self._nav_now_sec()

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not all(
            math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w)
        ):
            return
        self._pose_z = float(p.z) if math.isfinite(p.z) else 0.0
        self._pose = (float(p.x), float(p.y), _yaw_from_quat(q.x, q.y, q.z, q.w))
        self._pose = self._resolve_map_pose()
        self._has_odom = True
        self._last_odom_monotonic = self._nav_now_sec()
        if self._flight_armed or self._has_navigated or self._pose_z >= 0.25:
            self._takeoff_started = True
        if self._takeoff_started:
            self._record_trajectory_point(self._pose[0], self._pose[1], self._pose_z)

    def _goal_cb(self, _goal_request) -> GoalResponse:
        return GoalResponse.ACCEPT

    def _cancel_cb(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _sensors_are_fresh(self, now_s: float) -> Tuple[bool, str]:
        map_ok, map_err = validate_occupancy_grid(
            self._latest_map,
            expected_frame=self._map_frame,
            last_rx_monotonic=self._last_map_monotonic,
            now_monotonic=now_s,
            max_age_sec=self._map_timeout,
        )
        if not map_ok:
            return False, map_err
        if not self._has_odom or self._last_odom_monotonic is None:
            return False, "Odometry unavailable"
        if (now_s - self._last_odom_monotonic) > self._odom_timeout:
            return False, "Odometry stale"
        if self._latest_scan is None or self._last_scan_monotonic is None:
            return False, "LiDAR scan unavailable"
        if (now_s - self._last_scan_monotonic) > self._scan_timeout:
            return False, "LiDAR scan stale"
        return True, ""

    def _plan_path(
        self, sx: float, sy: float, gx: float, gy: float
    ) -> Tuple[List[Tuple[float, float]], Optional[np.ndarray], Optional[np.ndarray]]:
        now_s = self._nav_now_sec()
        map_ok, _ = validate_occupancy_grid(
            self._latest_map,
            expected_frame=self._map_frame,
            last_rx_monotonic=self._last_map_monotonic,
            now_monotonic=now_s,
            max_age_sec=self._map_timeout,
        )
        if not map_ok or self._latest_map is None:
            return [], None, None

        m = self._latest_map
        res = float(m.info.resolution)
        w, h = int(m.info.width), int(m.info.height)
        ox, oy = float(m.info.origin.position.x), float(m.info.origin.position.y)
        _free, occupied, _unknown = classify_occupancy_grid(m)
        blocked, _inflated_occ = build_planning_grid(
            m, self._inflation_r, allow_unknown=False
        )
        _unused, collision_occ = build_planning_grid(
            m, min(self._inflation_r, self._emergency_stop_dist + 0.05), allow_unknown=True
        )

        s_cell = world_to_grid(sx, sy, ox, oy, res, w, h)
        g_cell = world_to_grid(gx, gy, ox, oy, res, w, h)
        if s_cell is None or g_cell is None:
            return [], blocked, collision_occ

        if blocked[s_cell[1], s_cell[0]]:
            nudged_start = _nearest_unblocked_cell(
                blocked, s_cell, max_radius=4, forbidden=occupied
            )
            if nudged_start is not None:
                s_cell = nudged_start

        cells = _a_star(blocked, s_cell, g_cell)
        if not cells:
            return [], blocked, collision_occ

        pruned = _prune_path_los(blocked, cells)
        waypoints = [grid_to_world(cx, cy, ox, oy, res) for cx, cy in pruned]
        if not waypoints:
            return [], blocked, collision_occ
        if not blocked[g_cell[1], g_cell[0]] and waypoints[-1] != (gx, gy):
            waypoints.append((gx, gy))
        return waypoints, blocked, collision_occ

    def _remaining_path_is_blocked(
        self,
        blocked: np.ndarray,
        waypoints: List[Tuple[float, float]],
        wp_idx: int,
    ) -> bool:
        if self._latest_map is None or wp_idx >= len(waypoints):
            return False
        m = self._latest_map
        res = float(m.info.resolution)
        w, h = int(m.info.width), int(m.info.height)
        ox, oy = float(m.info.origin.position.x), float(m.info.origin.position.y)
        for wx, wy in waypoints[wp_idx:]:
            cell = world_to_grid(wx, wy, ox, oy, res, w, h)
            if cell is None or blocked[cell[1], cell[0]]:
                return True
        return False

    def _compute_repulsive_vector(self) -> Tuple[float, float, float, Optional[float]]:
        """Compute body-frame repulsive velocity (rx, ry), min obstacle dist, and bearing."""
        return analyze_laser_scan(
            self._latest_scan, self._min_clearance, self._max_vx, self._max_vy
        )

    def _publish_path(self, waypoints: List[Tuple[float, float]]) -> None:
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self._map_frame
        for wx, wy in waypoints:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = wx
            ps.pose.position.y = wy
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self._path_pub.publish(path)

    def _stop_drone(self) -> None:
        self._cmd_pub.publish(Twist())

    def _perform_arrival_pan(self, goal_handle, dt: float) -> bool:
        """Rotate 360 deg in place so forward RGB/thermal sensors inspect all room directions."""
        pan_wz = min(abs(self._pan_wz), self._max_wz)
        if pan_wz <= 1e-3:
            return True
        _, _, prev_yaw = self._resolve_map_pose()
        swept = 0.0
        start_s = self._nav_now_sec()
        max_dur = (2.0 * math.pi / pan_wz) + 3.0
        target_sweep = 2.0 * math.pi - 0.15
        while rclpy.ok() and swept < target_sweep and (self._nav_now_sec() - start_s) < max_dur:
            if goal_handle.is_cancel_requested:
                return False
            fresh_ok, _ = self._sensors_are_fresh(self._nav_now_sec())
            if not fresh_ok:
                break
            _, _, min_obs, _ = self._compute_repulsive_vector()
            cmd = Twist()
            if not (math.isfinite(min_obs) and min_obs < self._emergency_stop_dist):
                cmd.angular.z = pan_wz
            self._cmd_pub.publish(cmd)
            _, _, cur_yaw = self._resolve_map_pose()
            dyaw = math.atan2(math.sin(cur_yaw - prev_yaw), math.cos(cur_yaw - prev_yaw))
            swept += abs(dyaw)
            prev_yaw = cur_yaw
            time.sleep(dt)
        self._stop_drone()
        return True

    def _execute_goal(self, goal_handle):
        self._has_navigated = True
        self._goal_active = True
        try:
            return self._execute_goal_inner(goal_handle)
        finally:
            self._goal_active = False

    def _execute_goal_inner(self, goal_handle):
        req = goal_handle.request
        gx = float(req.target_pose.pose.position.x)
        gy = float(req.target_pose.pose.position.y)
        tol = float(req.goal_tolerance_m) if req.goal_tolerance_m > 0.05 else self._default_tol

        result = NavigateTo.Result()
        feedback = NavigateTo.Feedback()

        if not (math.isfinite(gx) and math.isfinite(gy)):
            self._stop_drone()
            goal_handle.abort()
            result.success = False
            result.reason_code = NavigateTo.Result.BLOCKED
            result.message = "Invalid non-finite navigation target."
            return result

        fresh_ok, fresh_err = self._sensors_are_fresh(self._nav_now_sec())
        if not fresh_ok:
            self._stop_drone()
            goal_handle.abort()
            result.success = False
            result.reason_code = NavigateTo.Result.FAILSAFE
            result.message = f"Cannot start navigation: {fresh_err}"
            return result

        self._pose = self._resolve_map_pose()
        waypoints, blocked_grid, collision_occ = self._plan_path(self._pose[0], self._pose[1], gx, gy)
        if not waypoints:
            self._stop_drone()
            goal_handle.abort()
            result.success = False
            result.reason_code = NavigateTo.Result.BLOCKED
            result.message = "No collision-free global path to target."
            return result

        self._publish_path(waypoints)
        wp_idx = 0
        last_replan = self._nav_now_sec()
        start_time = last_replan
        dt = 1.0 / max(self._rate_hz, 5.0)

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self._stop_drone()
                goal_handle.canceled()
                result.success = False
                result.reason_code = NavigateTo.Result.PREEMPTED
                result.message = "Navigation goal canceled."
                return result

            now_s = self._nav_now_sec()
            if now_s - start_time > self._goal_timeout:
                self._stop_drone()
                goal_handle.abort()
                result.success = False
                result.reason_code = NavigateTo.Result.TIMEOUT
                result.message = "Navigation timed out."
                return result

            fresh_ok, fresh_err = self._sensors_are_fresh(now_s)
            if not fresh_ok:
                self._stop_drone()
                goal_handle.abort()
                result.success = False
                result.reason_code = NavigateTo.Result.FAILSAFE
                result.message = f"Navigation aborted: {fresh_err}"
                return result

            px, py, pyaw = self._resolve_map_pose()
            dist_goal = math.hypot(gx - px, gy - py)
            if dist_goal <= tol:
                if getattr(self, "_pan_on_arrival", False) and self._pan_wz > 0.0:
                    pan_ok = self._perform_arrival_pan(goal_handle, dt)
                    if not pan_ok:
                        self._stop_drone()
                        goal_handle.canceled()
                        result.success = False
                        result.reason_code = NavigateTo.Result.PREEMPTED
                        result.message = "Navigation goal canceled during perception sweep."
                        return result
                self._stop_drone()
                goal_handle.succeed()
                result.success = True
                result.reason_code = NavigateTo.Result.REACHED
                result.message = "Goal reached."
                return result

            rep_x, rep_y, min_obs, closest_angle = self._compute_repulsive_vector()

            path_obstructed = (
                blocked_grid is not None
                and self._remaining_path_is_blocked(blocked_grid, waypoints, wp_idx)
            )
            periodic_replan = req.allow_replan and (now_s - last_replan) > 2.0
            reactive_replan = (
                req.allow_replan
                and (path_obstructed or min_obs < self._min_clearance)
                and (now_s - last_replan) > 0.4
            )
            if periodic_replan or reactive_replan:
                new_wps, new_blocked, new_collision = self._plan_path(px, py, gx, gy)
                if not new_wps:
                    self._stop_drone()
                    goal_handle.abort()
                    result.success = False
                    result.reason_code = NavigateTo.Result.BLOCKED
                    result.message = "Path became blocked during navigation."
                    return result
                waypoints = new_wps
                blocked_grid = new_blocked
                collision_occ = new_collision
                wp_idx = 0
                self._publish_path(waypoints)
                last_replan = now_s

            wp_advance_tol = min(0.22, max(0.15, 0.5 * tol))
            while wp_idx < len(waypoints) - 1 and math.hypot(
                waypoints[wp_idx][0] - px, waypoints[wp_idx][1] - py
            ) < wp_advance_tol:
                if collision_occ is not None and self._latest_map is not None:
                    m_cur = self._latest_map
                    c_cur = world_to_grid(
                        px,
                        py,
                        float(m_cur.info.origin.position.x),
                        float(m_cur.info.origin.position.y),
                        float(m_cur.info.resolution),
                        int(m_cur.info.width),
                        int(m_cur.info.height),
                    )
                    c_nxt = world_to_grid(
                        waypoints[wp_idx + 1][0],
                        waypoints[wp_idx + 1][1],
                        float(m_cur.info.origin.position.x),
                        float(m_cur.info.origin.position.y),
                        float(m_cur.info.resolution),
                        int(m_cur.info.width),
                        int(m_cur.info.height),
                    )
                    if (
                        c_cur is not None
                        and c_nxt is not None
                        and not _line_is_clear(collision_occ, c_cur, c_nxt)
                    ):
                        break
                wp_idx += 1

            tx, ty = waypoints[min(wp_idx, len(waypoints) - 1)]
            dx_w = tx - px
            dy_w = ty - py
            d_wp = max(1e-3, math.hypot(dx_w, dy_w))

            desired_yaw = math.atan2(dy_w, dx_w)
            yaw_err = math.atan2(math.sin(desired_yaw - pyaw), math.cos(desired_yaw - pyaw))

            # Respect turning constraints before advancing at full speed
            base_speed = min(self._max_vx, max(0.20, dist_goal * 0.8))
            if abs(yaw_err) > math.radians(65.0) and dist_goal > 0.8:
                speed = 0.0
            else:
                speed = base_speed * max(0.25, math.cos(yaw_err))

            vx_w = speed * (dx_w / d_wp)
            vy_w = speed * (dy_w / d_wp)
            c, s = math.cos(pyaw), math.sin(pyaw)
            vx_b = vx_w * c + vy_w * s + rep_x
            vy_b = -vx_w * s + vy_w * c + rep_y
            wz = 1.4 * yaw_err

            cmd, e_stop, _obs_near = apply_obstacle_safety(
                vx_b,
                vy_b,
                wz,
                min_obs,
                closest_angle,
                self._min_clearance,
                self._emergency_stop_dist,
                self._max_vx,
                self._max_vy,
                self._max_wz,
            )

            # Prevent lookahead movement into occupied regions on /map (without blocking frontier approach)
            if not e_stop and self._latest_map is not None and collision_occ is not None:
                m = self._latest_map
                vx_cmd_w = cmd.linear.x * c - cmd.linear.y * s
                vy_cmd_w = cmd.linear.x * s + cmd.linear.y * c
                lx = px + vx_cmd_w * self._lookahead_sec
                ly = py + vy_cmd_w * self._lookahead_sec
                lcell = world_to_grid(
                    lx,
                    ly,
                    float(m.info.origin.position.x),
                    float(m.info.origin.position.y),
                    float(m.info.resolution),
                    int(m.info.width),
                    int(m.info.height),
                )
                if lcell is None or collision_occ[lcell[1], lcell[0]]:
                    # Allow rotational alignment in place without pushing into occupied cell
                    cmd.linear.x = 0.0
                    cmd.linear.y = 0.0

            self._cmd_pub.publish(cmd)

            feedback.current_pose.header.stamp = self.get_clock().now().to_msg()
            feedback.current_pose.header.frame_id = self._map_frame
            feedback.current_pose.pose.position.x = px
            feedback.current_pose.pose.position.y = py
            feedback.distance_remaining_m = float(dist_goal)
            feedback.min_obstacle_distance_m = float(min_obs if math.isfinite(min_obs) else 99.0)
            goal_handle.publish_feedback(feedback)

            time.sleep(dt)

        self._stop_drone()
        goal_handle.abort()
        result.success = False
        result.reason_code = NavigateTo.Result.FAILSAFE
        result.message = "ROS shutdown during navigation."
        return result


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = NavigatorNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
