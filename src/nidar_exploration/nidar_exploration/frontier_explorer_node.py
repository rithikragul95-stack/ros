"""Frontier-based exploration planner serving GetNextFrontier and Explore.action."""

from collections import deque
import math
import time
from typing import List, Optional, Tuple

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_interfaces.action import Explore, NavigateTo
from nidar_interfaces.msg import SurvivorArray
from nidar_interfaces.srv import GetNextFrontier
import numpy as np
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def _yaw_to_quat(yaw: float):
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def validate_exploration_map(
    msg: Optional[OccupancyGrid],
    expected_frame: str = "map",
    last_rx_monotonic: Optional[float] = None,
    now_monotonic: Optional[float] = None,
    max_age_sec: Optional[float] = None,
) -> Tuple[bool, str]:
    """Validate OccupancyGrid structure, frame_id, and freshness for exploration."""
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


def compute_reachable_distances(
    free: np.ndarray,
    occupied: np.ndarray,
    start_xy: Tuple[float, float],
    origin_x: float,
    origin_y: float,
    resolution: float,
    clearance_m: float,
) -> np.ndarray:
    """Compute shortest traversable path distance (meters) from start_xy over cleared free space."""
    h, w = free.shape
    dist_map = np.full((h, w), -1.0, dtype=np.float32)

    clear_cells = max(1, int(math.ceil(clearance_m / resolution)))
    inflated = occupied.copy()
    occ_ys, occ_xs = np.where(occupied)
    if len(occ_xs) > 0:
        for dy in range(-clear_cells, clear_cells + 1):
            for dx in range(-clear_cells, clear_cells + 1):
                if dx * dx + dy * dy > clear_cells * clear_cells:
                    continue
                ny = np.clip(occ_ys + dy, 0, h - 1)
                nx = np.clip(occ_xs + dx, 0, w - 1)
                inflated[ny, nx] = True

    traversable = free & (~inflated)
    sx = int(math.floor((start_xy[0] - origin_x) / resolution))
    sy = int(math.floor((start_xy[1] - origin_y) / resolution))
    if not (0 <= sx < w and 0 <= sy < h):
        return dist_map

    start_cell: Optional[Tuple[int, int]] = None
    if traversable[sy, sx]:
        start_cell = (sx, sy)
    else:
        best_d2 = 26
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                d2 = dx * dx + dy * dy
                if d2 > 16:
                    continue
                nx, ny = sx + dx, sy + dy
                if 0 <= nx < w and 0 <= ny < h and traversable[ny, nx] and d2 < best_d2:
                    best_d2 = d2
                    start_cell = (nx, ny)
        if start_cell is None and free[sy, sx]:
            start_cell = (sx, sy)
            traversable[sy, sx] = True

    if start_cell is None:
        return dist_map

    q = deque([start_cell])
    dist_map[start_cell[1], start_cell[0]] = 0.0
    step_cardinal = float(resolution)
    step_diag = float(resolution * math.sqrt(2.0))
    neighbors = (
        (1, 0, step_cardinal),
        (-1, 0, step_cardinal),
        (0, 1, step_cardinal),
        (0, -1, step_cardinal),
        (1, 1, step_diag),
        (1, -1, step_diag),
        (-1, 1, step_diag),
        (-1, -1, step_diag),
    )
    while q:
        cx, cy = q.popleft()
        cur_d = float(dist_map[cy, cx])
        for dx, dy, step_d in neighbors:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if not traversable[ny, nx] or dist_map[ny, nx] >= 0.0:
                continue
            if dx != 0 and dy != 0 and not (traversable[cy, cx + dx] and traversable[cy + dy, cx]):
                continue
            dist_map[ny, nx] = cur_d + step_d
            q.append((nx, ny))

    return dist_map


class FrontierExplorerNode(Node):
    """Detects reachable unknown-free frontiers on /map and serves GetNextFrontier and Explore.action."""

    def __init__(self) -> None:
        super().__init__("frontier_explorer_node")

        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_footprint_frame", "base_footprint")
        self.declare_parameter("min_frontier_cells", 6)
        self.declare_parameter("max_frontier_cluster_cells", 30)
        self.declare_parameter("distance_weight", 1.0)
        self.declare_parameter("gain_weight", 0.15)
        self.declare_parameter("blacklist_radius_m", 0.8)
        self.declare_parameter("robot_clearance_m", 0.45)
        self.declare_parameter("map_timeout_sec", 10.0)
        self.declare_parameter("initial_perception_pan", False)

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._footprint_frame = str(self.get_parameter("base_footprint_frame").value)
        self._use_sim_clock = bool(self.get_parameter("use_sim_time").value)
        self._min_cells = int(self.get_parameter("min_frontier_cells").value)
        self._max_cluster_cells = int(
            self.get_parameter("max_frontier_cluster_cells").value
        )
        self._w_dist = float(self.get_parameter("distance_weight").value)
        self._w_gain = float(self.get_parameter("gain_weight").value)
        self._bl_radius = float(self.get_parameter("blacklist_radius_m").value)
        self._clearance = float(self.get_parameter("robot_clearance_m").value)
        self._map_timeout = float(self.get_parameter("map_timeout_sec").value)
        self._initial_pan = bool(self.get_parameter("initial_perception_pan").value)

        self._cb_group = ReentrantCallbackGroup()
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._latest_map: Optional[OccupancyGrid] = None
        self._last_map_monotonic: Optional[float] = None
        self._map_seq = 0
        self._latest_odom: Optional[Odometry] = None
        self._survivor_count = 0

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._marker_pub = self.create_publisher(
            MarkerArray, "/nidar/exploration/frontiers", map_qos
        )
        self.create_subscription(
            OccupancyGrid, "/map", self._map_cb, map_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            Odometry, "/odom", self._odom_cb, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            SurvivorArray,
            "/nidar/survivors/confirmed",
            self._survivors_cb,
            map_qos,
            callback_group=self._cb_group,
        )
        self.create_service(
            GetNextFrontier,
            "/nidar/exploration/get_next_frontier",
            self._get_next_frontier_srv,
            callback_group=self._cb_group,
        )
        self._nav_client = ActionClient(
            self, NavigateTo, "/nidar/nav/navigate_to_goal", callback_group=self._cb_group
        )
        self._explore_server = ActionServer(
            self,
            Explore,
            "/nidar/exploration/explore",
            execute_callback=self._execute_explore,
            goal_callback=lambda _req: GoalResponse.ACCEPT,
            cancel_callback=lambda _gh: CancelResponse.ACCEPT,
            callback_group=self._cb_group,
        )
        self.get_logger().info("Frontier explorer initialized (GetNextFrontier + Explore.action).")

    def _explorer_now_sec(self) -> float:
        if getattr(self, "_use_sim_clock", False):
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _current_map_xy(self) -> Tuple[float, float]:
        """Return drone (x, y) in map frame via TF2, falling back to /odom."""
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
                if math.isfinite(tr.x) and math.isfinite(tr.y):
                    return float(tr.x), float(tr.y)
            except TransformException:
                pass
        if self._latest_odom is not None:
            p = self._latest_odom.pose.pose.position
            if math.isfinite(p.x) and math.isfinite(p.y):
                return float(p.x), float(p.y)
        return 0.0, 0.0

    def _map_cb(self, msg: OccupancyGrid) -> None:
        valid, reason = validate_exploration_map(msg, expected_frame=self._map_frame)
        if not valid:
            self.get_logger().warning(f"Rejected invalid /map in explorer: {reason}")
            return
        self._latest_map = msg
        self._last_map_monotonic = self._explorer_now_sec()
        self._map_seq += 1

    def _odom_cb(self, msg: Odometry) -> None:
        self._latest_odom = msg

    def _survivors_cb(self, msg: SurvivorArray) -> None:
        self._survivor_count = len(msg.survivors)

    def _extract_frontiers(
        self, px: float = 0.0, py: float = 0.0
    ) -> Tuple[List[Tuple[float, float, int, float]], bool]:
        """Extract reachable frontier clusters as (wx, wy, size, path_dist_m) and map_valid."""
        valid, _ = validate_exploration_map(
            self._latest_map,
            expected_frame=self._map_frame,
            last_rx_monotonic=self._last_map_monotonic,
            now_monotonic=FrontierExplorerNode._explorer_now_sec(self),
            max_age_sec=self._map_timeout,
        )
        if not valid or self._latest_map is None:
            return [], False

        m = self._latest_map
        res = float(m.info.resolution)
        w, h = int(m.info.width), int(m.info.height)
        ox, oy = float(m.info.origin.position.x), float(m.info.origin.position.y)
        grid = np.asarray(m.data, dtype=np.int8).reshape((h, w))

        free = grid == 0
        unknown = grid < 0
        occupied = grid >= 65

        dist_map = compute_reachable_distances(
            free, occupied, (px, py), ox, oy, res, self._clearance
        )
        reachable = dist_map >= 0.0

        adj_unknown = np.zeros_like(free)
        adj_unknown[1:, :] |= unknown[:-1, :]
        adj_unknown[:-1, :] |= unknown[1:, :]
        adj_unknown[:, 1:] |= unknown[:, :-1]
        adj_unknown[:, :-1] |= unknown[:, 1:]
        frontier_mask = reachable & adj_unknown

        visited = np.zeros_like(frontier_mask)
        clusters: List[Tuple[float, float, int, float]] = []
        f_ys, f_xs = np.where(frontier_mask)
        for sy, sx in zip(f_ys.tolist(), f_xs.tolist()):
            if visited[sy, sx]:
                continue
            q = deque([(sx, sy)])
            visited[sy, sx] = True
            pts = []
            max_cells = max(self._min_cells, self._max_cluster_cells)
            while q and len(pts) < max_cells:
                cx, cy = q.popleft()
                pts.append((cx, cy))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx, ny = cx + dx, cy + dy
                        if (
                            0 <= nx < w
                            and 0 <= ny < h
                            and frontier_mask[ny, nx]
                            and not visited[ny, nx]
                        ):
                            visited[ny, nx] = True
                            q.append((nx, ny))
            # Unmark unconsumed queue items so remaining arc forms its own cluster
            for rx, ry in q:
                visited[ry, rx] = False
            if len(pts) >= self._min_cells:
                mean_x = sum(p[0] for p in pts) / len(pts)
                mean_y = sum(p[1] for p in pts) / len(pts)
                # Snap target to the reachable cleared cell closest to cluster centroid
                snap_x, snap_y = min(
                    pts,
                    key=lambda p: (p[0] - mean_x) ** 2 + (p[1] - mean_y) ** 2,
                )
                wx = ox + (snap_x + 0.5) * res
                wy = oy + (snap_y + 0.5) * res
                path_dist = max(float(dist_map[snap_y, snap_x]), math.hypot(wx - px, wy - py))
                clusters.append((wx, wy, len(pts), path_dist))
        return clusters, True

    def _publish_markers(self, clusters: List[Tuple[float, float, int, float]]) -> None:
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        stamp = self.get_clock().now().to_msg()
        for idx, (wx, wy, _size, _dist) in enumerate(clusters):
            mk = Marker()
            mk.header.frame_id = self._map_frame
            mk.header.stamp = stamp
            mk.ns = "frontiers"
            mk.id = idx + 1
            mk.type = Marker.SPHERE
            mk.action = Marker.ADD
            mk.pose.position.x = wx
            mk.pose.position.y = wy
            mk.pose.position.z = 0.4
            mk.pose.orientation.w = 1.0
            mk.scale.x = 0.35
            mk.scale.y = 0.35
            mk.scale.z = 0.35
            mk.color.r = 0.1
            mk.color.g = 0.85
            mk.color.b = 0.95
            mk.color.a = 0.85
            arr.markers.append(mk)
        self._marker_pub.publish(arr)

    def _select_best_frontier(
        self, px: float, py: float, blacklist: List[Point]
    ) -> Tuple[Optional[PoseStamped], int, int, bool]:
        clusters, map_valid = self._extract_frontiers(px, py)
        self._publish_markers(clusters)
        if not map_valid:
            return None, 0, 0, False
        if not clusters:
            return None, 0, 0, True

        best_score = -math.inf
        best: Optional[Tuple[float, float, int, float]] = None
        for wx, wy, size, path_dist in clusters:
            if any(math.hypot(wx - bl.x, wy - bl.y) < self._bl_radius for bl in blacklist):
                continue
            if math.hypot(wx - px, wy - py) < 0.4:
                continue
            score = self._w_gain * size - self._w_dist * path_dist
            if score > best_score:
                best_score = score
                best = (wx, wy, size, path_dist)

        if best is None:
            return None, 0, len(clusters), True

        wx, wy, size, _path_dist = best
        qx, qy, qz, qw = _yaw_to_quat(math.atan2(wy - py, wx - px))
        goal = PoseStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = self._map_frame
        goal.pose.position.x = wx
        goal.pose.position.y = wy
        goal.pose.position.z = 1.2
        goal.pose.orientation.x = qx
        goal.pose.orientation.y = qy
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw
        return goal, size, len(clusters), False

    def _get_next_frontier_srv(
        self, req: GetNextFrontier.Request, res: GetNextFrontier.Response
    ):
        px = float(req.current_pose.pose.position.x)
        py = float(req.current_pose.pose.position.y)
        goal, size, _count, exhausted = self._select_best_frontier(px, py, list(req.blacklist))
        if goal is None:
            res.found = False
            res.area_exhausted = exhausted
            res.status_message = (
                "No reachable frontiers remaining."
                if exhausted
                else "Valid occupancy grid is unavailable or outdated."
            )
            return res

        res.found = True
        res.area_exhausted = False
        res.target_pose = goal
        res.information_gain = float(size)
        res.status_message = (
            f"Selected frontier ({goal.pose.position.x:.2f}, {goal.pose.position.y:.2f}), size={size}"
        )
        return res

    def _execute_explore(self, goal_handle):
        req = goal_handle.request
        blacklist: List[Point] = list(req.blacklist)
        result = Explore.Result()
        feedback = Explore.Feedback()
        start_s = self._explorer_now_sec()
        visited = 0
        last_visited_pt: Optional[Point] = None

        if getattr(self, "_initial_pan", False) and self._nav_client.wait_for_server(timeout_sec=3.0):
            px0, py0 = self._current_map_xy()
            pan_goal = NavigateTo.Goal()
            pan_goal.target_pose.header.stamp = self.get_clock().now().to_msg()
            pan_goal.target_pose.header.frame_id = self._map_frame
            pan_goal.target_pose.pose.position.x = px0
            pan_goal.target_pose.pose.position.y = py0
            pan_goal.target_pose.pose.position.z = 1.2
            pan_goal.target_pose.pose.orientation.w = 1.0
            pan_goal.goal_tolerance_m = 0.50
            pan_goal.allow_replan = False
            send_pan = self._nav_client.send_goal_async(pan_goal)
            while rclpy.ok() and not send_pan.done() and not goal_handle.is_cancel_requested:
                time.sleep(0.05)
            if send_pan.done():
                pan_handle = send_pan.result()
                if pan_handle.accepted:
                    pan_res_fut = pan_handle.get_result_async()
                    while rclpy.ok() and not pan_res_fut.done() and not goal_handle.is_cancel_requested:
                        time.sleep(0.1)

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success = False
                result.reason_code = Explore.Result.PREEMPTED
                result.frontiers_visited = visited
                result.message = "Exploration canceled."
                return result

            if req.target_survivor_quota > 0 and self._survivor_count >= req.target_survivor_quota:
                goal_handle.succeed()
                result.success = True
                result.reason_code = Explore.Result.QUOTA_REACHED
                result.frontiers_visited = visited
                result.message = "Target survivor quota reached."
                return result

            if (
                req.max_duration_sec > 0.0
                and (self._explorer_now_sec() - start_s) >= req.max_duration_sec
            ):
                goal_handle.succeed()
                result.success = True
                result.reason_code = Explore.Result.TIMEOUT
                result.frontiers_visited = visited
                result.message = "Exploration duration reached."
                return result

            px, py = self._current_map_xy()
            target, _size, rem, exhausted = self._select_best_frontier(px, py, blacklist)
            if (
                target is not None
                and last_visited_pt is not None
                and math.hypot(
                    target.pose.position.x - last_visited_pt.x,
                    target.pose.position.y - last_visited_pt.y,
                )
                < 0.45
            ):
                blacklist.append(last_visited_pt)
                last_visited_pt = None
                target, _size, rem, exhausted = self._select_best_frontier(px, py, blacklist)

            if target is None:
                if exhausted:
                    goal_handle.succeed()
                    result.success = True
                    result.reason_code = Explore.Result.AREA_EXHAUSTED
                    result.frontiers_visited = visited
                    result.message = "Exploration area exhausted."
                    return result
                time.sleep(0.5)
                continue

            feedback.current_goal = target
            feedback.remaining_frontiers = rem
            if self._latest_map and self._latest_map.data:
                known = sum(1 for v in self._latest_map.data if v != -1)
                feedback.coverage_percent = 100.0 * float(known) / float(len(self._latest_map.data))
            goal_handle.publish_feedback(feedback)

            if not self._nav_client.wait_for_server(timeout_sec=1.0):
                time.sleep(0.5)
                continue

            nav_goal = NavigateTo.Goal()
            nav_goal.target_pose = target
            nav_goal.goal_tolerance_m = 0.40
            nav_goal.allow_replan = True

            send_fut = self._nav_client.send_goal_async(nav_goal)
            while rclpy.ok() and not send_fut.done():
                if goal_handle.is_cancel_requested:
                    break
                time.sleep(0.1)
            if goal_handle.is_cancel_requested:
                continue

            nav_handle = send_fut.result()
            if not nav_handle.accepted:
                blacklist.append(target.pose.position)
                continue

            res_fut = nav_handle.get_result_async()
            preempted_by_limit = False
            while rclpy.ok() and not res_fut.done():
                if goal_handle.is_cancel_requested:
                    nav_handle.cancel_goal_async()
                    break
                if (
                    req.max_duration_sec > 0.0
                    and (self._explorer_now_sec() - start_s) >= req.max_duration_sec
                ) or (
                    req.target_survivor_quota > 0
                    and self._survivor_count >= req.target_survivor_quota
                ):
                    nav_handle.cancel_goal_async()
                    preempted_by_limit = True
                    break
                time.sleep(0.1)
            if goal_handle.is_cancel_requested or preempted_by_limit:
                continue

            nav_res = res_fut.result().result
            if nav_res.success:
                visited += 1
                last_visited_pt = target.pose.position
                # Wait briefly in sim/wall time for slam_toolbox to publish an updated /map
                prev_seq = self._map_seq
                wait_end = self._explorer_now_sec() + 1.2
                while (
                    rclpy.ok()
                    and self._map_seq == prev_seq
                    and self._explorer_now_sec() < wait_end
                ):
                    time.sleep(0.05)
            else:
                blacklist.append(target.pose.position)

        goal_handle.abort()
        result.success = False
        result.reason_code = Explore.Result.FAILSAFE
        result.frontiers_visited = visited
        result.message = "ROS shutdown during exploration."
        return result


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = FrontierExplorerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
