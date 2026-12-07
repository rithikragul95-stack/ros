"""A* global planner over /map plus reactive LiDAR local obstacle avoidance."""

import heapq
import math
import time
from typing import Dict, List, Optional, Tuple

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from nidar_interfaces.action import NavigateTo
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import LaserScan


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _a_star(
    blocked: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> Optional[List[Tuple[int, int]]]:
    """8-connected A* planner on boolean blocked grid (H, W)."""
    h, w = blocked.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None
    if blocked[gy, gx]:
        # Nudge goal to nearest unblocked cell within 4 cells
        best = None
        best_d = 999
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx]:
                    d = dx * dx + dy * dy
                    if d < best_d:
                        best_d = d
                        best = (nx, ny)
        if best is None:
            return None
        gx, gy = best

    neighbors = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.414),
        (1, -1, 1.414),
        (-1, 1, 1.414),
        (-1, -1, 1.414),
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
            tentative_g = curr_g + step_cost
            nxt = (nx, ny)
            if tentative_g < g_score.get(nxt, math.inf):
                came_from[nxt] = curr
                g_score[nxt] = tentative_g
                h_cost = math.hypot(gx - nx, gy - ny)
                heapq.heappush(open_heap, (tentative_g + h_cost, nxt))
    return None


class NavigatorNode(Node):
    """Serves NavigateTo with A* global planning and LiDAR obstacle avoidance."""

    def __init__(self) -> None:
        super().__init__("navigator_node")

        self.declare_parameter("map_frame", "map")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("max_linear_vel_mps", 0.60)
        self.declare_parameter("max_lateral_vel_mps", 0.35)
        self.declare_parameter("max_vertical_vel_mps", 0.30)
        self.declare_parameter("max_angular_vel_rps", 0.80)
        self.declare_parameter("inflation_radius_m", 0.55)
        self.declare_parameter("min_obstacle_clearance_m", 0.45)
        self.declare_parameter("goal_tolerance_m", 0.35)

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._rate_hz = float(self.get_parameter("control_rate_hz").value)
        self._max_vx = float(self.get_parameter("max_linear_vel_mps").value)
        self._max_vy = float(self.get_parameter("max_lateral_vel_mps").value)
        self._max_wz = float(self.get_parameter("max_angular_vel_rps").value)
        self._inflation_r = float(self.get_parameter("inflation_radius_m").value)
        self._min_clearance = float(self.get_parameter("min_obstacle_clearance_m").value)
        self._default_tol = float(self.get_parameter("goal_tolerance_m").value)

        self._cb_group = ReentrantCallbackGroup()
        self._latest_map: Optional[OccupancyGrid] = None
        self._latest_scan: Optional[LaserScan] = None
        self._pose = (0.0, 0.0, 0.0)
        self._has_odom = False

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._cmd_pub = self.create_publisher(Twist, "/nidar/nav/cmd_vel", reliable_qos)
        self._path_pub = self.create_publisher(Path, "/nidar/nav/global_path", reliable_qos)

        self.create_subscription(
            OccupancyGrid, "/map", self._map_cb, map_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data, callback_group=self._cb_group
        )
        self.create_subscription(
            Odometry, "/odom", self._odom_cb, 10, callback_group=self._cb_group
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
        self.get_logger().info("Navigator node initialized.")

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self._latest_map = msg

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pose = (p.x, p.y, _yaw_from_quat(q.x, q.y, q.z, q.w))
        self._has_odom = True

    def _goal_cb(self, _goal_request) -> GoalResponse:
        return GoalResponse.ACCEPT

    def _cancel_cb(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _plan_path(self, sx: float, sy: float, gx: float, gy: float) -> List[Tuple[float, float]]:
        if self._latest_map is None or self._latest_map.info.resolution <= 0.0:
            return [(gx, gy)]

        m = self._latest_map
        res = m.info.resolution
        w, h = m.info.width, m.info.height
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        raw = np.asarray(m.data, dtype=np.int8).reshape((h, w))
        occupied = raw >= 65

        # Inflate obstacles by inflation_radius_m
        rad_cells = max(1, int(math.ceil(self._inflation_r / res)))
        blocked = occupied.copy()
        occ_ys, occ_xs = np.where(occupied)
        if len(occ_xs) > 0:
            for dy in range(-rad_cells, rad_cells + 1):
                for dx in range(-rad_cells, rad_cells + 1):
                    if dx * dx + dy * dy > rad_cells * rad_cells:
                        continue
                    ny = np.clip(occ_ys + dy, 0, h - 1)
                    nx = np.clip(occ_xs + dx, 0, w - 1)
                    blocked[ny, nx] = True

        s_cell = (int((sx - ox) / res), int((sy - oy) / res))
        g_cell = (int((gx - ox) / res), int((gy - oy) / res))
        cells = _a_star(blocked, s_cell, g_cell)
        if not cells:
            return []

        waypoints = [(ox + (cx + 0.5) * res, oy + (cy + 0.5) * res) for cx, cy in cells[::4]]
        if waypoints[-1] != (gx, gy):
            waypoints.append((gx, gy))
        return waypoints

    def _compute_repulsive_vector(self) -> Tuple[float, float, float]:
        """Compute body-frame repulsive velocity (rx, ry) and minimum obstacle distance."""
        if self._latest_scan is None:
            return 0.0, 0.0, 99.0
        ranges = np.asarray(self._latest_scan.ranges, dtype=np.float32)
        angles = (
            self._latest_scan.angle_min
            + np.arange(len(ranges), dtype=np.float32) * self._latest_scan.angle_increment
        )
        valid = np.isfinite(ranges) & (ranges >= self._latest_scan.range_min)
        if not np.any(valid):
            return 0.0, 0.0, 99.0
        r_valid = ranges[valid]
        a_valid = angles[valid]
        min_obs = float(np.min(r_valid))

        influence = self._min_clearance + 0.45
        close = r_valid < influence
        if not np.any(close):
            return 0.0, 0.0, min_obs

        r_c = np.maximum(0.15, r_valid[close])
        a_c = a_valid[close]
        strength = ((influence - r_c) / influence) ** 2
        rx = -float(np.mean(strength * np.cos(a_c))) * self._max_vx * 1.6
        ry = -float(np.mean(strength * np.sin(a_c))) * self._max_vy * 1.6
        return rx, ry, min_obs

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

    def _execute_goal(self, goal_handle):
        req = goal_handle.request
        gx = float(req.target_pose.pose.position.x)
        gy = float(req.target_pose.pose.position.y)
        tol = float(req.goal_tolerance_m) if req.goal_tolerance_m > 0.05 else self._default_tol

        result = NavigateTo.Result()
        feedback = NavigateTo.Feedback()

        waypoints = self._plan_path(self._pose[0], self._pose[1], gx, gy)
        if not waypoints:
            self._stop_drone()
            goal_handle.abort()
            result.success = False
            result.reason_code = NavigateTo.Result.BLOCKED
            result.message = "No collision-free global path to target."
            return result

        self._publish_path(waypoints)
        wp_idx = 0
        last_replan = time.monotonic()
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

            now_s = time.monotonic()
            if now_s - start_time > 60.0:
                self._stop_drone()
                goal_handle.abort()
                result.success = False
                result.reason_code = NavigateTo.Result.TIMEOUT
                result.message = "Navigation timed out."
                return result

            px, py, pyaw = self._pose
            dist_goal = math.hypot(gx - px, gy - py)
            if dist_goal <= tol:
                self._stop_drone()
                goal_handle.succeed()
                result.success = True
                result.reason_code = NavigateTo.Result.REACHED
                result.message = "Goal reached."
                return result

            if req.allow_replan and (now_s - last_replan) > 2.0:
                new_wps = self._plan_path(px, py, gx, gy)
                if new_wps:
                    waypoints = new_wps
                    wp_idx = 0
                    self._publish_path(waypoints)
                last_replan = now_s

            while wp_idx < len(waypoints) - 1 and math.hypot(
                waypoints[wp_idx][0] - px, waypoints[wp_idx][1] - py
            ) < max(tol, 0.45):
                wp_idx += 1

            tx, ty = waypoints[min(wp_idx, len(waypoints) - 1)]
            dx_w = tx - px
            dy_w = ty - py
            d_wp = max(1e-3, math.hypot(dx_w, dy_w))

            # Desired world velocity -> body frame
            speed = min(self._max_vx, max(0.20, dist_goal * 0.8))
            vx_w = speed * (dx_w / d_wp)
            vy_w = speed * (dy_w / d_wp)
            c, s = math.cos(pyaw), math.sin(pyaw)
            vx_b = vx_w * c + vy_w * s
            vy_b = -vx_w * s + vy_w * c

            # Local obstacle avoidance
            rep_x, rep_y, min_obs = self._compute_repulsive_vector()
            vx_b += rep_x
            vy_b += rep_y
            if min_obs < self._min_clearance:
                vx_b = min(vx_b, 0.05)

            # Align heading toward target waypoint
            desired_yaw = math.atan2(dy_w, dx_w)
            yaw_err = math.atan2(math.sin(desired_yaw - pyaw), math.cos(desired_yaw - pyaw))

            cmd = Twist()
            cmd.linear.x = float(max(-self._max_vx, min(self._max_vx, vx_b)))
            cmd.linear.y = float(max(-self._max_vy, min(self._max_vy, vy_b)))
            cmd.angular.z = float(max(-self._max_wz, min(self._max_wz, 1.4 * yaw_err)))
            self._cmd_pub.publish(cmd)

            feedback.current_pose.header.stamp = self.get_clock().now().to_msg()
            feedback.current_pose.header.frame_id = self._map_frame
            feedback.current_pose.pose.position.x = px
            feedback.current_pose.pose.position.y = py
            feedback.distance_remaining_m = float(dist_goal)
            feedback.min_obstacle_distance_m = float(min_obs)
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

