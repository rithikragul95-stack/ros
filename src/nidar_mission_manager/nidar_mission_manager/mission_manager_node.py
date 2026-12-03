"""Top-level 8-phase mission manager finite state machine for NIDAR."""

from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import List, Optional

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_interfaces.action import NavigateTo
from nidar_interfaces.msg import (
    FlightState,
    MissionStatus,
    SurvivorArray,
    SystemHealth,
)
from nidar_interfaces.srv import (
    ArmAndTakeoff,
    GetNextFrontier,
    LandOrRtl,
    MissionCommand,
    SaveMap,
)
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class MissionManagerNode(Node):
    """Coordinates initialization, takeoff, exploration, marking, failsafes, and RTL."""

    def __init__(self) -> None:
        super().__init__("mission_manager_node")

        self.declare_parameter("auto_start_after_ready", False)
        self.declare_parameter("init_timeout_sec", 30.0)
        self.declare_parameter("takeoff_altitude_m", 1.2)
        self.declare_parameter("takeoff_timeout_sec", 20.0)
        self.declare_parameter("max_survivors", 6)
        self.declare_parameter("max_mission_duration_sec", 600.0)
        self.declare_parameter("inspect_hover_sec", 2.0)
        self.declare_parameter("completion_behavior", "RTL_AND_LAND")
        self.declare_parameter("battery_warn_voltage", 21.6)
        self.declare_parameter("battery_crit_voltage", 20.7)
        self.declare_parameter("battery_warn_percent", 20.0)
        self.declare_parameter("battery_crit_percent", 12.0)
        self.declare_parameter("maps_dir", "maps")
        self.declare_parameter("logs_dir", "logs")

        self._auto_start = bool(self.get_parameter("auto_start_after_ready").value)
        self._init_timeout = float(self.get_parameter("init_timeout_sec").value)
        self._takeoff_alt = float(self.get_parameter("takeoff_altitude_m").value)
        self._takeoff_timeout = float(self.get_parameter("takeoff_timeout_sec").value)
        self._max_survivors = int(self.get_parameter("max_survivors").value)
        self._max_duration = float(self.get_parameter("max_mission_duration_sec").value)
        self._inspect_sec = float(self.get_parameter("inspect_hover_sec").value)
        self._completion_mode = str(self.get_parameter("completion_behavior").value)
        self._warn_v = float(self.get_parameter("battery_warn_voltage").value)
        self._crit_v = float(self.get_parameter("battery_crit_voltage").value)
        self._warn_pct = float(self.get_parameter("battery_warn_percent").value)
        self._crit_pct = float(self.get_parameter("battery_crit_percent").value)
        self._logs_dir = Path(str(self.get_parameter("logs_dir").value))

        self._cb_group = ReentrantCallbackGroup()

        self._state = "INIT"
        self._paused = False
        self._completion_reason = ""
        self._active_goal_id = ""
        self._init_started_at = time.monotonic()
        self._flight_started_at: Optional[float] = None
        self._state_entered_at = time.monotonic()

        self._system_health: Optional[SystemHealth] = None
        self._flight_status: Optional[FlightState] = None
        self._odom: Optional[Odometry] = None
        self._coverage_pct = 0.0
        self._survivor_count = 0
        self._blacklist: List[Point] = []

        self._takeoff_requested = False
        self._frontier_inflight = False
        self._nav_inflight = False
        self._nav_goal_handle = None
        self._rtl_nav_sent = False
        self._land_requested = False
        self._summary_saved = False
        self._goal_seq = 0

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._status_pub = self.create_publisher(
            MissionStatus, "/nidar/mission/status", latched_qos
        )

        self.create_subscription(
            SystemHealth, "/nidar/system/health", self._health_cb, reliable_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            FlightState, "/nidar/flight/status", self._flight_cb, reliable_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            Odometry, "/odom", self._odom_cb, reliable_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            OccupancyGrid, "/map", self._map_cb, latched_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            SurvivorArray,
            "/nidar/survivors/confirmed",
            self._survivors_cb,
            latched_qos,
            callback_group=self._cb_group,
        )

        self.create_service(
            MissionCommand, "/nidar/mission/command", self._command_srv, callback_group=self._cb_group
        )

        self._takeoff_cli = self.create_client(
            ArmAndTakeoff, "/nidar/flight/takeoff", callback_group=self._cb_group
        )
        self._land_cli = self.create_client(
            LandOrRtl, "/nidar/flight/land_rtl", callback_group=self._cb_group
        )
        self._frontier_cli = self.create_client(
            GetNextFrontier, "/nidar/exploration/get_next_frontier", callback_group=self._cb_group
        )
        self._save_map_cli = self.create_client(
            SaveMap, "/nidar/mapping/save_map", callback_group=self._cb_group
        )
        self._nav_client = ActionClient(
            self, NavigateTo, "/nidar/nav/navigate_to_goal", callback_group=self._cb_group
        )

        self.create_timer(0.25, self._fsm_tick, callback_group=self._cb_group)
        self.get_logger().info("Mission manager started in INIT state.")

    def _transition(self, new_state: str, reason: str = "") -> None:
        if new_state == self._state:
            return
        self.get_logger().info(f"FSM transition: {self._state} -> {new_state} ({reason})")
        self._state = new_state
        self._state_entered_at = time.monotonic()
        if reason and not self._completion_reason:
            self._completion_reason = reason

    def _health_cb(self, msg: SystemHealth) -> None:
        self._system_health = msg

    def _flight_cb(self, msg: FlightState) -> None:
        self._flight_status = msg

    def _odom_cb(self, msg: Odometry) -> None:
        self._odom = msg

    def _map_cb(self, msg: OccupancyGrid) -> None:
        if not msg.data:
            return
        known = sum(1 for v in msg.data if v != -1)
        self._coverage_pct = 100.0 * float(known) / float(len(msg.data))

    def _survivors_cb(self, msg: SurvivorArray) -> None:
        new_count = len(msg.survivors)
        if new_count > self._survivor_count:
            self._survivor_count = new_count
            if self._state == "EXPLORING":
                self._cancel_active_nav()
                if self._survivor_count >= self._max_survivors:
                    self._transition("SAFE_COMPLETE", "All 6 survivors recorded")
                else:
                    self._transition("INSPECT_AND_MARK", f"Confirmed survivor #{new_count}")

    def _command_srv(self, req: MissionCommand.Request, res: MissionCommand.Response):
        cmd = req.command
        if cmd == MissionCommand.Request.START:
            if self._state == "READY":
                self._transition("TAKEOFF", "Operator START")
                res.accepted = True
                res.message = "Takeoff initiated."
            else:
                res.accepted = False
                res.message = f"Cannot START from state {self._state}"
        elif cmd == MissionCommand.Request.PAUSE:
            self._paused = True
            self._cancel_active_nav()
            res.accepted = True
            res.message = "Mission paused."
        elif cmd == MissionCommand.Request.RESUME:
            self._paused = False
            res.accepted = True
            res.message = "Mission resumed."
        elif cmd == MissionCommand.Request.ABORT:
            self._cancel_active_nav()
            self._completion_reason = "Operator ABORT"
            self._transition("LANDING", self._completion_reason)
            res.accepted = True
            res.message = "Mission aborted; landing in place."
        elif cmd == MissionCommand.Request.RETURN_HOME:
            self._cancel_active_nav()
            self._transition("SAFE_COMPLETE", "Operator RETURN_HOME")
            res.accepted = True
            res.message = "Returning home to land."
        elif cmd == MissionCommand.Request.EMERGENCY_LAND:
            self._cancel_active_nav()
            self._completion_reason = "Operator EMERGENCY_LAND"
            self._transition("LANDING", self._completion_reason)
            res.accepted = True
            res.message = "Emergency landing initiated."
        else:
            res.accepted = False
            res.message = f"Unknown command {cmd}"
        return res

    def _cancel_active_nav(self) -> None:
        if self._nav_goal_handle is not None:
            self._nav_goal_handle.cancel_goal_async()
            self._nav_goal_handle = None
        self._nav_inflight = False

    def _check_failsafes(self) -> None:
        if self._state not in ("EXPLORING", "INSPECT_AND_MARK", "TAKEOFF"):
            return

        if self._flight_started_at is not None:
            if (time.monotonic() - self._flight_started_at) >= self._max_duration:
                self._cancel_active_nav()
                self._transition("SAFE_COMPLETE", "Mission time limit reached")
                return

        if self._flight_status is not None and self._flight_status.battery_voltage > 0.1:
            v = self._flight_status.battery_voltage
            pct = self._flight_status.battery_percentage
            if v < self._crit_v or pct < self._crit_pct:
                self._cancel_active_nav()
                self._completion_reason = f"Critical 6S LiPo ({v:.2f}V / {pct:.0f}%)"
                self._transition("LANDING", self._completion_reason)
                return
            if v < self._warn_v or pct < self._warn_pct:
                self._cancel_active_nav()
                self._transition("SAFE_COMPLETE", f"Low 6S LiPo RTL ({v:.2f}V / {pct:.0f}%)")

    def _fsm_tick(self) -> None:
        self._check_failsafes()
        now_s = time.monotonic()

        if self._state == "INIT":
            if self._system_health is not None and self._system_health.all_ready:
                self._transition("READY", "")
            elif (now_s - self._init_started_at) > self._init_timeout:
                self._transition("FAILED", "Initialization health timeout")

        elif self._state == "READY":
            if self._auto_start:
                self._transition("TAKEOFF", "Auto-start enabled")

        elif self._state == "TAKEOFF":
            if self._flight_started_at is None:
                self._flight_started_at = now_s
            if not self._takeoff_requested and self._takeoff_cli.service_is_ready():
                req = ArmAndTakeoff.Request()
                req.target_altitude_m = self._takeoff_alt
                req.timeout_sec = self._takeoff_timeout
                self._takeoff_cli.call_async(req)
                self._takeoff_requested = True

            alt_ok = (
                self._flight_status is not None
                and self._flight_status.altitude_m >= 0.75 * self._takeoff_alt
            )
            odom_ok = self._odom is not None
            if alt_ok and odom_ok:
                self._transition("EXPLORING", "")
            elif (now_s - self._state_entered_at) > self._takeoff_timeout:
                self._transition("SAFE_COMPLETE", "Takeoff timeout")

        elif self._state == "EXPLORING":
            if self._paused:
                pass
            elif self._survivor_count >= self._max_survivors:
                self._cancel_active_nav()
                self._transition("SAFE_COMPLETE", "Target survivor quota (6) reached")
            elif not self._nav_inflight and not self._frontier_inflight:
                self._request_next_frontier()

        elif self._state == "INSPECT_AND_MARK":
            if (now_s - self._state_entered_at) >= self._inspect_sec:
                if self._survivor_count >= self._max_survivors:
                    self._transition("SAFE_COMPLETE", "All 6 survivors recorded")
                else:
                    self._transition("EXPLORING", "")

        elif self._state == "SAFE_COMPLETE":
            if self._completion_mode == "RTL_AND_LAND" and not self._rtl_nav_sent:
                dist_home = (
                    math.hypot(
                        self._odom.pose.pose.position.x, self._odom.pose.pose.position.y
                    )
                    if self._odom is not None
                    else 0.0
                )
                if dist_home > 0.6 and self._nav_client.server_is_ready():
                    self._send_home_nav_goal()
                    self._rtl_nav_sent = True
                else:
                    self._transition("LANDING", self._completion_reason or "Near home")
            elif not self._nav_inflight and self._rtl_nav_sent:
                self._transition("LANDING", self._completion_reason or "Returned home")

        elif self._state == "LANDING":
            if not self._land_requested and self._land_cli.service_is_ready():
                req = LandOrRtl.Request()
                req.command = LandOrRtl.Request.LAND_IN_PLACE
                req.timeout_sec = 20.0
                self._land_cli.call_async(req)
                self._land_requested = True

            on_ground = (
                self._flight_status is not None
                and (not self._flight_status.armed or self._flight_status.altitude_m <= 0.12)
            )
            if on_ground or (now_s - self._state_entered_at) > 25.0:
                self._finalize_mission()
                self._transition("COMPLETED", self._completion_reason or "Mission complete")

        self._publish_status()

    def _request_next_frontier(self) -> None:
        if not self._frontier_cli.service_is_ready() or self._odom is None:
            return
        self._frontier_inflight = True
        req = GetNextFrontier.Request()
        req.current_pose.header = self._odom.header
        req.current_pose.pose = self._odom.pose.pose
        req.blacklist = list(self._blacklist)
        fut = self._frontier_cli.call_async(req)
        fut.add_done_callback(self._on_frontier_response)

    def _on_frontier_response(self, fut) -> None:
        self._frontier_inflight = False
        try:
            res: GetNextFrontier.Response = fut.result()
        except Exception:  # noqa: BLE001
            return

        if self._state != "EXPLORING":
            return

        if res.found:
            self._send_nav_goal(res.target_pose)
        elif res.area_exhausted:
            self._transition("SAFE_COMPLETE", "Search area exhausted")

    def _send_nav_goal(self, pose: PoseStamped, is_rtl: bool = False) -> None:
        if not self._nav_client.server_is_ready():
            return
        self._goal_seq += 1
        self._active_goal_id = "HOME" if is_rtl else f"GOAL-{self._goal_seq:03d}"
        goal = NavigateTo.Goal()
        goal.target_pose = pose
        goal.goal_tolerance_m = 0.40
        goal.allow_replan = True

        self._nav_inflight = True
        send_fut = self._nav_client.send_goal_async(goal)
        send_fut.add_done_callback(
            lambda f: self._on_nav_goal_response(f, pose.pose.position, is_rtl)
        )

    def _send_home_nav_goal(self) -> None:
        home = PoseStamped()
        home.header.stamp = self.get_clock().now().to_msg()
        home.header.frame_id = "map"
        home.pose.orientation.w = 1.0
        self._send_nav_goal(home, is_rtl=True)

    def _on_nav_goal_response(self, fut, target_pt: Point, is_rtl: bool) -> None:
        handle = fut.result()
        if not handle.accepted:
            self._nav_inflight = False
            if not is_rtl:
                self._blacklist.append(target_pt)
            return
        self._nav_goal_handle = handle
        res_fut = handle.get_result_async()
        res_fut.add_done_callback(lambda rf: self._on_nav_result(rf, target_pt, is_rtl))

    def _on_nav_result(self, fut, target_pt: Point, is_rtl: bool) -> None:
        self._nav_inflight = False
        self._nav_goal_handle = None
        try:
            wrapped = fut.result()
            if not wrapped.result.success and not is_rtl:
                self._blacklist.append(target_pt)
        except Exception:  # noqa: BLE001
            pass
        if is_rtl and self._state == "SAFE_COMPLETE":
            self._transition("LANDING", self._completion_reason or "Returned home")

    def _finalize_mission(self) -> None:
        if self._summary_saved:
            return
        self._summary_saved = True
        if self._save_map_cli.service_is_ready():
            req = SaveMap.Request()
            req.map_name = f"nidar_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self._save_map_cli.call_async(req)

        self._logs_dir.mkdir(parents=True, exist_ok=True)
        elapsed = (
            (time.monotonic() - self._flight_started_at)
            if self._flight_started_at is not None
            else 0.0
        )
        summary = {
            "completed_at": datetime.now().isoformat(),
            "reason": self._completion_reason or "Completed",
            "survivors_found": self._survivor_count,
            "max_survivors": self._max_survivors,
            "elapsed_sec": round(elapsed, 2),
            "coverage_percent": round(self._coverage_pct, 2),
        }
        out = self._logs_dir / f"mission_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.get_logger().info(f"Mission finalized: {summary}")

    def _publish_status(self) -> None:
        msg = MissionStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.state = self._state
        msg.survivors_found = int(self._survivor_count)
        msg.max_survivors = int(self._max_survivors)
        msg.elapsed_sec = (
            float(time.monotonic() - self._flight_started_at)
            if self._flight_started_at is not None
            else 0.0
        )
        msg.coverage_percent = float(self._coverage_pct)
        msg.active_goal_id = self._active_goal_id
        msg.completion_reason = self._completion_reason
        self._status_pub.publish(msg)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

