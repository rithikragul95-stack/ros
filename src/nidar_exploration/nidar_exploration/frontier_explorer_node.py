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
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


def _yaw_to_quat(yaw: float):
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


class FrontierExplorerNode(Node):
    """Detects unknown-free frontiers on /map and serves GetNextFrontier and Explore.action."""

    def __init__(self) -> None:
        super().__init__("frontier_explorer_node")

        self.declare_parameter("map_frame", "map")
        self.declare_parameter("min_frontier_cells", 6)
        self.declare_parameter("distance_weight", 1.0)
        self.declare_parameter("gain_weight", 0.15)
        self.declare_parameter("blacklist_radius_m", 0.8)
        self.declare_parameter("robot_clearance_m", 0.40)

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._min_cells = int(self.get_parameter("min_frontier_cells").value)
        self._w_dist = float(self.get_parameter("distance_weight").value)
        self._w_gain = float(self.get_parameter("gain_weight").value)
        self._bl_radius = float(self.get_parameter("blacklist_radius_m").value)
        self._clearance = float(self.get_parameter("robot_clearance_m").value)

        self._cb_group = ReentrantCallbackGroup()
        self._latest_map: Optional[OccupancyGrid] = None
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

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self._latest_map = msg

    def _odom_cb(self, msg: Odometry) -> None:
        self._latest_odom = msg

    def _survivors_cb(self, msg: SurvivorArray) -> None:
        self._survivor_count = len(msg.survivors)

    def _extract_frontiers(self) -> List[Tuple[float, float, int]]:
        if self._latest_map is None or self._latest_map.info.resolution <= 0.0:
            return []

        m = self._latest_map
        res = m.info.resolution
        w, h = m.info.width, m.info.height
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        grid = np.asarray(m.data, dtype=np.int8).reshape((h, w))

        free = grid == 0
        unknown = grid == -1
        occupied = grid >= 65

        adj_unknown = np.zeros_like(free)
        adj_unknown[1:, :] |= unknown[:-1, :]
        adj_unknown[:-1, :] |= unknown[1:, :]
        adj_unknown[:, 1:] |= unknown[:, :-1]
        adj_unknown[:, :-1] |= unknown[:, 1:]
        frontier_mask = free & adj_unknown

        clear_cells = max(1, int(math.ceil(self._clearance / res)))
        occ_ys, occ_xs = np.where(occupied)
        if len(occ_xs) > 0:
            for dy in range(-clear_cells, clear_cells + 1):
                for dx in range(-clear_cells, clear_cells + 1):
                    if dx * dx + dy * dy > clear_cells * clear_cells:
                        continue
                    ny = np.clip(occ_ys + dy, 0, h - 1)
                    nx = np.clip(occ_xs + dx, 0, w - 1)
                    frontier_mask[ny, nx] = False

        visited = np.zeros_like(frontier_mask)
        clusters: List[Tuple[float, float, int]] = []
        f_ys, f_xs = np.where(frontier_mask)
        for sy, sx in zip(f_ys.tolist(), f_xs.tolist()):
            if visited[sy, sx]:
                continue
            q = deque([(sx, sy)])
            visited[sy, sx] = True
            pts = []
            while q:
                cx, cy = q.popleft()
                pts.append((cx, cy))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and frontier_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((nx, ny))
            if len(pts) >= self._min_cells:
                mean_x = sum(p[0] for p in pts) / len(pts)
                mean_y = sum(p[1] for p in pts) / len(pts)
                wx = ox + (mean_x + 0.5) * res
                wy = oy + (mean_y + 0.5) * res
                clusters.append((wx, wy, len(pts)))
        return clusters

    def _publish_markers(self, clusters: List[Tuple[float, float, int]]) -> None:
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        stamp = self.get_clock().now().to_msg()
        for idx, (wx, wy, _size) in enumerate(clusters):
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
        clusters = self._extract_frontiers()
        self._publish_markers(clusters)
        if not clusters:
            return None, 0, 0, (self._latest_map is not None)

        best_score = -math.inf
        best: Optional[Tuple[float, float, int]] = None
        for wx, wy, size in clusters:
            if any(math.hypot(wx - bl.x, wy - bl.y) < self._bl_radius for bl in blacklist):
                continue
            dist = math.hypot(wx - px, wy - py)
            if dist < 0.4:
                continue
            score = self._w_gain * size - self._w_dist * dist
            if score > best_score:
                best_score = score
                best = (wx, wy, size)

        if best is None:
            return None, 0, len(clusters), True

        wx, wy, size = best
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
            res.status_message = "No reachable frontiers remaining."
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
        start_s = time.monotonic()
        visited = 0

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

            if req.max_duration_sec > 0.0 and (time.monotonic() - start_s) >= req.max_duration_sec:
                goal_handle.succeed()
                result.success = True
                result.reason_code = Explore.Result.TIMEOUT
                result.frontiers_visited = visited
                result.message = "Exploration duration reached."
                return result

            px = self._latest_odom.pose.pose.position.x if self._latest_odom else 0.0
            py = self._latest_odom.pose.pose.position.y if self._latest_odom else 0.0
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
            while rclpy.ok() and not res_fut.done():
                if goal_handle.is_cancel_requested:
                    nav_handle.cancel_goal_async()
                    break
                time.sleep(0.1)
            if goal_handle.is_cancel_requested:
                continue

            nav_res = res_fut.result().result
            if nav_res.success:
                visited += 1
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
