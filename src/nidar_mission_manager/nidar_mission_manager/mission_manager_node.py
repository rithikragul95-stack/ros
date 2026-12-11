"""Top-level 8-phase mission manager finite state machine for NIDAR."""

import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from nidar_interfaces.action import NavigateTo
from nidar_interfaces.msg import (
    ComponentHealth,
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
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def _landing_contact_evidence(
    connected: bool,
    armed: bool,
    mode: str,
    rangefinder_ok: bool,
    altitude_valid: bool,
    rangefinder_age_sec: float,
    altitude_m: float,
    threshold_m: float,
    max_range_age_sec: float,
) -> bool:
    return (
        connected
        and not armed
        and mode in ("LAND", "RTL")
        and rangefinder_ok
        and altitude_valid
        and math.isfinite(rangefinder_age_sec)
        and 0.0 <= rangefinder_age_sec < max_range_age_sec
        and math.isfinite(altitude_m)
        and 0.0 <= altitude_m <= threshold_m
    )


def _takeoff_altitude_reached(
    connected: bool,
    armed: bool,
    mode: str,
    rangefinder_ok: bool,
    altitude_valid: bool,
    rangefinder_age_sec: float,
    altitude_m: float,
    target_altitude_m: float,
    tolerance_m: float,
    max_range_age_sec: float,
) -> bool:
    return (
        connected
        and armed
        and mode == "GUIDED"
        and rangefinder_ok
        and altitude_valid
        and math.isfinite(rangefinder_age_sec)
        and 0.0 <= rangefinder_age_sec < max_range_age_sec
        and math.isfinite(altitude_m)
        and altitude_m >= max(0.0, target_altitude_m - tolerance_m)
    )


def _landing_completion_ready(
    contact_samples: int, disarm_samples: int, required_samples: int
) -> bool:
    return contact_samples >= required_samples and disarm_samples >= required_samples


def _flight_status_is_fresh(
    received_at_sec: Optional[float], now_sec: float, timeout_sec: float
) -> bool:
    if received_at_sec is None:
        return False
    age_sec = now_sec - received_at_sec
    return math.isfinite(age_sec) and 0.0 <= age_sec < timeout_sec


def _measurement_age_at_manager(
    reported_age_sec: float,
    status_received_at_sec: Optional[float],
    now_sec: float,
) -> float:
    if (
        not math.isfinite(reported_age_sec)
        or reported_age_sec < 0.0
        or status_received_at_sec is None
    ):
        return math.inf
    status_age_sec = now_sec - status_received_at_sec
    if not math.isfinite(status_age_sec) or status_age_sec < 0.0:
        return math.inf
    return reported_age_sec + status_age_sec


def _measurement_is_fresh(
    valid: bool,
    reported_age_sec: float,
    status_received_at_sec: Optional[float],
    now_sec: float,
    timeout_sec: float,
) -> bool:
    age_sec = _measurement_age_at_manager(
        reported_age_sec, status_received_at_sec, now_sec
    )
    return valid and age_sec < timeout_sec


def _safety_recovery_action(
    telemetry_fresh: bool,
    connected: bool,
    armed: bool,
    mode: str,
    recovery_attempted: bool,
    land_attempts: int,
    max_land_attempts: int,
) -> str:
    if not telemetry_fresh or not connected:
        return "WAIT"
    if mode in ("LAND", "RTL"):
        return "MONITOR_LANDING"
    if (
        armed
        and mode == "GUIDED"
        and not recovery_attempted
        and land_attempts < max_land_attempts
    ):
        return "REQUEST_LANDING"
    return "WAIT"


def _compute_distance_to_home(px: float, py: float, hx: float, hy: float) -> float:
    """Compute planar Euclidean distance from current pose to recorded home."""
    if not all(math.isfinite(v) for v in (px, py, hx, hy)):
        return math.inf
    return math.hypot(px - hx, py - hy)


def _compute_path_length_m(points: List[Tuple[float, float]]) -> float:
    """Compute cumulative 2D Euclidean length of a trajectory in meters."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        x0, y0 = points[i - 1]
        x1, y1 = points[i]
        if all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            total += math.hypot(x1 - x0, y1 - y0)
    return float(total)


def _evaluate_gcs_comms_failsafe(
    action: str,
    gcs_status: Optional[int],
    gcs_received_at_sec: Optional[float],
    now_sec: float,
    timeout_sec: float,
) -> Tuple[bool, str]:
    """Return (triggered, reason) when GCS communication is configured as safety-critical."""
    norm_action = str(action).upper()
    if norm_action not in ("RETURN_HOME", "LAND"):
        return False, ""
    if gcs_received_at_sec is None:
        return False, ""
    age_sec = now_sec - gcs_received_at_sec
    if not math.isfinite(age_sec) or age_sec < 0.0 or age_sec > timeout_sec:
        return True, f"GCS communication heartbeat timed out ({age_sec:.1f}s)"
    if gcs_status == int(ComponentHealth.ERROR):
        return True, "GCS link health entered ERROR state"
    return False, ""


class MissionManagerNode(Node):
    """Coordinates initialization, takeoff, exploration, marking, failsafes, and RTL."""

    def __init__(self) -> None:
        super().__init__("mission_manager_node")

        self.declare_parameter("auto_start_after_ready", False)
        self.declare_parameter("init_timeout_sec", 30.0)
        self.declare_parameter("takeoff_altitude_m", 1.2)
        self.declare_parameter("takeoff_timeout_sec", 20.0)
        self.declare_parameter("takeoff_arm_retry_window_sec", 0.0)
        self.declare_parameter("takeoff_altitude_tolerance_m", 0.15)
        self.declare_parameter("takeoff_confirmation_samples", 3)
        self.declare_parameter("flight_status_timeout_sec", 2.0)
        self.declare_parameter("rangefinder_timeout_sec", 1.5)
        self.declare_parameter("battery_telemetry_timeout_sec", 3.0)
        self.declare_parameter("landing_timeout_sec", 40.0)
        self.declare_parameter("land_service_timeout_sec", 6.0)
        self.declare_parameter("land_retry_interval_sec", 1.0)
        self.declare_parameter("max_land_request_attempts", 3)
        self.declare_parameter("landing_altitude_threshold_m", 0.12)
        self.declare_parameter("landing_confirmation_samples", 3)
        self.declare_parameter("rtl_navigation_timeout_sec", 20.0)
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
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_footprint_frame", "base_footprint")
        self.declare_parameter("initial_perception_pan", False)
        self.declare_parameter("gcs_comms_failsafe_action", "NONE")
        self.declare_parameter("gcs_comms_timeout_sec", 6.0)

        self._auto_start = bool(self.get_parameter("auto_start_after_ready").value)
        self._init_timeout = float(self.get_parameter("init_timeout_sec").value)
        self._takeoff_alt = float(self.get_parameter("takeoff_altitude_m").value)
        self._takeoff_timeout = float(self.get_parameter("takeoff_timeout_sec").value)
        self._takeoff_arm_retry_window = float(
            self.get_parameter("takeoff_arm_retry_window_sec").value
        )
        self._takeoff_alt_tolerance = float(
            self.get_parameter("takeoff_altitude_tolerance_m").value
        )
        self._takeoff_confirmation_samples = int(
            self.get_parameter("takeoff_confirmation_samples").value
        )
        self._flight_status_timeout = float(
            self.get_parameter("flight_status_timeout_sec").value
        )
        self._rangefinder_timeout = float(
            self.get_parameter("rangefinder_timeout_sec").value
        )
        self._battery_telemetry_timeout = float(
            self.get_parameter("battery_telemetry_timeout_sec").value
        )
        self._landing_timeout = float(self.get_parameter("landing_timeout_sec").value)
        self._land_service_timeout = float(
            self.get_parameter("land_service_timeout_sec").value
        )
        self._land_retry_interval = float(
            self.get_parameter("land_retry_interval_sec").value
        )
        self._max_land_attempts = int(self.get_parameter("max_land_request_attempts").value)
        self._landing_altitude_threshold = float(
            self.get_parameter("landing_altitude_threshold_m").value
        )
        self._landing_confirmation_samples = int(
            self.get_parameter("landing_confirmation_samples").value
        )
        self._rtl_navigation_timeout = float(
            self.get_parameter("rtl_navigation_timeout_sec").value
        )
        self._max_survivors = int(self.get_parameter("max_survivors").value)
        self._max_duration = float(self.get_parameter("max_mission_duration_sec").value)
        self._inspect_sec = float(self.get_parameter("inspect_hover_sec").value)
        self._completion_mode = str(self.get_parameter("completion_behavior").value)
        self._warn_v = float(self.get_parameter("battery_warn_voltage").value)
        self._crit_v = float(self.get_parameter("battery_crit_voltage").value)
        self._warn_pct = float(self.get_parameter("battery_warn_percent").value)
        self._crit_pct = float(self.get_parameter("battery_crit_percent").value)
        self._logs_dir = Path(str(self.get_parameter("logs_dir").value))
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._footprint_frame = str(self.get_parameter("base_footprint_frame").value)
        self._initial_perception_pan = bool(self.get_parameter("initial_perception_pan").value)
        self._gcs_comms_failsafe_action = str(
            self.get_parameter("gcs_comms_failsafe_action").value
        ).upper()
        self._gcs_comms_timeout = float(self.get_parameter("gcs_comms_timeout_sec").value)

        self._cb_group = ReentrantCallbackGroup()
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._state = "INIT"
        self._mission_outcome = "ACTIVE"
        self._flight_safety_state = "UNKNOWN"
        self._paused = False
        self._completion_reason = ""
        self._active_goal_id = ""
        self._init_started_at = time.monotonic()
        self._flight_started_at: Optional[float] = None
        self._state_entered_at = time.monotonic()

        self._system_health: Optional[SystemHealth] = None
        self._gcs_health_status: Optional[int] = None
        self._gcs_health_received_at: Optional[float] = None
        self._gcs_failsafe_triggered = False
        self._flight_status: Optional[FlightState] = None
        self._flight_status_received_at: Optional[float] = None
        self._odom: Optional[Odometry] = None
        self._odom_received_at: Optional[float] = None
        self._home_pose: Optional[Tuple[float, float, float]] = None
        self._coverage_pct = 0.0
        self._survivor_count = 0
        self._latest_survivors: List[Any] = []
        self._remaining_frontiers = 0
        self._frontiers_visited = 0
        self._trajectory_point_count = 0
        self._trajectory_length_m = 0.0
        self._blacklist: List[Point] = []
        self._events: List[Dict[str, Any]] = []

        self._takeoff_requested = False
        self._takeoff_accepted = False
        self._takeoff_future = None
        self._takeoff_response_deadline: Optional[float] = None
        self._takeoff_retry_at = 0.0
        self._takeoff_altitude_sample_count = 0
        self._last_takeoff_range_sequence = 0
        self._frontier_inflight = False
        self._nav_inflight = False
        self._nav_goal_handle = None
        self._nav_goal_seq = 0
        self._active_nav_seq: Optional[int] = None
        self._intentionally_canceled_seqs: Set[int] = set()
        self._initial_pan_done = False
        self._initial_pan_seq: Optional[int] = None
        self._rtl_nav_sent = False
        self._land_requested = False
        self._land_future = None
        self._land_attempts = 0
        self._land_response_deadline: Optional[float] = None
        self._land_mode_feedback_deadline: Optional[float] = None
        self._land_retry_at = 0.0
        self._landing_stage = "NONE"
        self._landing_contact_count = 0
        self._landing_disarm_count = 0
        self._last_landing_status_stamp = None
        self._last_landing_range_sequence = 0
        self._landing_fault_reported = False
        self._safety_recovery_attempted = False
        self._last_recovery_blocked_mode = ""
        self._preflight_fault_reported = False
        self._summary_saved = False
        self._summary_file_path: Optional[Path] = None
        self._saved_summary_payload: Optional[Dict[str, Any]] = None
        self._saved_map_path: str = ""
        self._goal_seq = 0
        self._validate_safety_parameters()

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._status_pub = self.create_publisher(
            MissionStatus, "/nidar/mission/status", latched_qos
        )
        self._home_pose_pub = self.create_publisher(
            PoseStamped, "/nidar/mission/home_pose", latched_qos
        )
        self._summary_pub = self.create_publisher(
            String, "/nidar/mission/summary", latched_qos
        )

        self.create_subscription(
            SystemHealth, "/nidar/system/health", self._health_cb, reliable_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            ComponentHealth, "/nidar/health/gcs", self._gcs_health_cb, reliable_qos, callback_group=self._cb_group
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
            MarkerArray, "/nidar/exploration/frontiers", self._frontiers_cb, latched_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            NavPath, "/nidar/nav/trajectory", self._traj_cb, latched_qos, callback_group=self._cb_group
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
        events = getattr(self, "_events", None)
        if events is not None:
            started = getattr(self, "_flight_started_at", None)
            events.append({
                "elapsed_sec": round(time.monotonic() - started, 2) if started is not None else 0.0,
                "from_state": self._state,
                "to_state": new_state,
                "reason": reason,
            })
        if reason and (
            new_state in (
                "SAFE_COMPLETE",
                "LANDING",
                "LANDING_RECOVERY",
                "FLIGHT_SAFETY_UNCONFIRMED",
                "COMPLETED",
                "FAILED",
            )
        ) and not self._completion_reason:
            self._completion_reason = reason
        if new_state in ("LANDING", "SAFE_COMPLETE", "FAILED", "LANDING_RECOVERY", "FLIGHT_SAFETY_UNCONFIRMED"):
            self._paused = False
        if new_state == "LANDING":
            self._landing_stage = "LAND_REQUEST_PENDING"
            self._flight_safety_state = "LANDING"
            self._land_requested = False
            self._land_future = None
            self._land_attempts = 0
            self._land_response_deadline = None
            self._land_mode_feedback_deadline = None
            self._land_retry_at = time.monotonic()
            self._landing_contact_count = 0
            self._landing_disarm_count = 0
            self._last_landing_status_stamp = None
            self._last_landing_range_sequence = (
                self._flight_status.rangefinder_sequence
                if self._flight_status is not None
                else 0
            )
            self._landing_fault_reported = False
            self._safety_recovery_attempted = False
        elif new_state == "TAKEOFF":
            if getattr(self, "_home_pose", None) is None and hasattr(self, "_record_home_pose_if_needed"):
                self._record_home_pose_if_needed()
            self._takeoff_altitude_sample_count = 0
            self._last_takeoff_range_sequence = (
                self._flight_status.rangefinder_sequence
                if self._flight_status is not None
                else 0
            )
        elif new_state == "LANDING_RECOVERY":
            self._flight_safety_state = "RECOVERING"
            self._land_future = None
            self._land_response_deadline = None
            self._land_mode_feedback_deadline = None
            self._land_requested = False
            self._landing_stage = "LAND_REQUEST_PENDING"
            self._landing_contact_count = 0
            self._landing_disarm_count = 0
            self._last_landing_status_stamp = None
            self._last_landing_range_sequence = (
                self._flight_status.rangefinder_sequence
                if self._flight_status is not None
                else 0
            )
            self._landing_fault_reported = False
            self._last_recovery_blocked_mode = ""
            self._safety_recovery_attempted = True
        elif new_state == "FLIGHT_SAFETY_UNCONFIRMED":
            self._mission_outcome = "FAILED"
            self._flight_safety_state = "UNCONFIRMED"
            if self._state in ("LANDING", "LANDING_RECOVERY"):
                self._landing_stage = "FAILED"
        elif new_state == "COMPLETED":
            self._mission_outcome = "COMPLETED"
            self._flight_safety_state = "LANDED"
            self._landing_stage = "COMPLETED"
            if hasattr(self, "_logs_dir") and hasattr(self, "_finalize_mission"):
                self._finalize_mission()
        elif new_state == "FAILED":
            self._mission_outcome = "FAILED"
            if self._state in ("LANDING", "LANDING_RECOVERY"):
                self._landing_stage = "FAILED"
            if hasattr(self, "_logs_dir") and hasattr(self, "_finalize_mission"):
                self._finalize_mission()
        self._state = new_state
        self._state_entered_at = time.monotonic()

    def _validate_safety_parameters(self) -> None:
        positive = {
            "takeoff_timeout_sec": self._takeoff_timeout,
            "flight_status_timeout_sec": self._flight_status_timeout,
            "rangefinder_timeout_sec": self._rangefinder_timeout,
            "battery_telemetry_timeout_sec": self._battery_telemetry_timeout,
            "landing_timeout_sec": self._landing_timeout,
            "land_service_timeout_sec": self._land_service_timeout,
            "land_retry_interval_sec": self._land_retry_interval,
            "landing_altitude_threshold_m": self._landing_altitude_threshold,
            "rtl_navigation_timeout_sec": self._rtl_navigation_timeout,
        }
        invalid = [
            name
            for name, value in positive.items()
            if not math.isfinite(value) or value <= 0.0
        ]
        if invalid:
            raise ValueError(f"Safety parameters must be positive finite values: {', '.join(invalid)}")
        if (
            not math.isfinite(self._takeoff_alt_tolerance)
            or self._takeoff_alt_tolerance < 0.0
        ):
            raise ValueError("takeoff_altitude_tolerance_m must be finite and non-negative")
        if self._max_land_attempts < 1:
            raise ValueError("max_land_request_attempts must be at least one")
        if self._landing_confirmation_samples < 1:
            raise ValueError("landing_confirmation_samples must be at least one")
        if self._takeoff_confirmation_samples < 1:
            raise ValueError("takeoff_confirmation_samples must be at least one")

    def _health_cb(self, msg: SystemHealth) -> None:
        self._system_health = msg
        for comp in msg.components:
            if comp.component_name == "gcs":
                self._gcs_health_status = int(comp.status)
                if int(comp.status) != int(ComponentHealth.UNKNOWN):
                    self._gcs_health_received_at = time.monotonic()

    def _gcs_health_cb(self, msg: ComponentHealth) -> None:
        self._gcs_health_status = int(msg.status)
        self._gcs_health_received_at = time.monotonic()

    def _resolve_map_pose(self) -> Optional[Tuple[float, float, float]]:
        tf_buf = getattr(self, "_tf_buffer", None)
        if tf_buf is not None:
            try:
                tf_msg = tf_buf.lookup_transform(
                    getattr(self, "_map_frame", "map"),
                    getattr(self, "_footprint_frame", "base_footprint"),
                    rclpy.time.Time(),
                    timeout=Duration(seconds=0.01),
                )
                tr = tf_msg.transform.translation
                if math.isfinite(tr.x) and math.isfinite(tr.y):
                    pz = float(tr.z) if math.isfinite(tr.z) else 0.0
                    return float(tr.x), float(tr.y), pz
            except TransformException:
                pass
        if self._odom is not None:
            p = self._odom.pose.pose.position
            if math.isfinite(p.x) and math.isfinite(p.y):
                pz = float(p.z) if math.isfinite(p.z) else 0.0
                return float(p.x), float(p.y), pz
        return None

    def _record_home_pose_if_needed(self) -> None:
        if getattr(self, "_home_pose", None) is not None:
            return
        pose = self._resolve_map_pose()
        if pose is None:
            return
        self._home_pose = (float(pose[0]), float(pose[1]), float(pose[2]))
        self._publish_home_pose()
        self.get_logger().info(
            f"Recorded home position in {getattr(self, '_map_frame', 'map')}: "
            f"({self._home_pose[0]:.2f}, {self._home_pose[1]:.2f})"
        )

    def _publish_home_pose(self) -> None:
        home = getattr(self, "_home_pose", None)
        pub = getattr(self, "_home_pose_pub", None)
        if home is None or pub is None:
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = getattr(self, "_map_frame", "map")
        msg.pose.position.x = home[0]
        msg.pose.position.y = home[1]
        msg.pose.position.z = home[2]
        msg.pose.orientation.w = 1.0
        pub.publish(msg)

    def _frontiers_cb(self, msg: MarkerArray) -> None:
        self._remaining_frontiers = sum(1 for m in msg.markers if m.action == Marker.ADD)

    def _traj_cb(self, msg: NavPath) -> None:
        pts = [
            (float(ps.pose.position.x), float(ps.pose.position.y))
            for ps in msg.poses
            if math.isfinite(ps.pose.position.x) and math.isfinite(ps.pose.position.y)
        ]
        self._trajectory_point_count = len(pts)
        self._trajectory_length_m = _compute_path_length_m(pts)

    def _flight_cb(self, msg: FlightState) -> None:
        self._flight_status = msg
        self._flight_status_received_at = time.monotonic()
        if self._flight_safety_state in ("UNKNOWN", "DISARMED", "AIRBORNE"):
            if not msg.connected:
                return
            if msg.armed and msg.mode in ("LAND", "RTL"):
                self._flight_safety_state = "LANDING"
            elif msg.armed:
                self._flight_safety_state = "AIRBORNE"
            else:
                self._flight_safety_state = "DISARMED"

    def _odom_cb(self, msg: Odometry) -> None:
        self._odom = msg
        self._odom_received_at = time.monotonic()

    def _map_cb(self, msg: OccupancyGrid) -> None:
        if not msg.data:
            return
        known = sum(1 for v in msg.data if v != -1)
        self._coverage_pct = 100.0 * float(known) / float(len(msg.data))

    def _survivors_cb(self, msg: SurvivorArray) -> None:
        self._latest_survivors = list(msg.survivors)
        new_count = len(msg.survivors)
        if new_count > self._survivor_count:
            self._survivor_count = new_count
            if self._state == "EXPLORING":
                self._cancel_active_nav()
                if self._survivor_count >= self._max_survivors:
                    self._transition("SAFE_COMPLETE", "All 6 survivors recorded")
                else:
                    self._transition("INSPECT_AND_MARK", f"Confirmed survivor #{new_count}")

    def _preflight_ready(self) -> Tuple[bool, str]:
        status = self._flight_status
        now_s = time.monotonic()
        if status is None or not _flight_status_is_fresh(
            self._flight_status_received_at, now_s, self._flight_status_timeout
        ):
            return False, "fresh flight telemetry is unavailable"
        if not status.connected or status.armed:
            return False, "FCU must be connected and disarmed"
        if not _measurement_is_fresh(
            status.battery_valid,
            status.battery_age_sec,
            self._flight_status_received_at,
            now_s,
            self._battery_telemetry_timeout,
        ):
            return False, "battery telemetry is unavailable or stale"
        if (
            not math.isfinite(status.battery_voltage)
            or not math.isfinite(status.battery_percentage)
            or status.battery_voltage < self._warn_v
            or status.battery_percentage < self._warn_pct
        ):
            return False, "battery is below the takeoff reserve"
        if (
            not _measurement_is_fresh(
                status.rangefinder_ok and status.altitude_valid,
                status.rangefinder_age_sec,
                self._flight_status_received_at,
                now_s,
                self._rangefinder_timeout,
            )
            or int(status.rangefinder_sequence) <= 0
        ):
            return False, "validated vertical altitude telemetry is unavailable or stale"
        if (
            not math.isfinite(status.altitude_m)
            or status.altitude_m > self._landing_altitude_threshold
        ):
            return False, "FCU is disarmed but near-ground altitude is not confirmed"
        return True, ""

    def _command_srv(self, req: MissionCommand.Request, res: MissionCommand.Response):
        cmd = req.command
        if cmd == MissionCommand.Request.START:
            preflight_ready, reason = self._preflight_ready()
            if self._state == "READY" and preflight_ready:
                self._transition("TAKEOFF", "Operator START")
                res.accepted = True
                res.message = "Takeoff initiated."
            else:
                res.accepted = False
                res.message = (
                    f"Cannot START from state {self._state}: {reason or 'invalid state'}"
                )
        elif cmd == MissionCommand.Request.PAUSE:
            if self._state == "EXPLORING" and not self._paused:
                self._paused = True
                self._cancel_active_nav()
                res.accepted = True
                res.message = "Mission paused."
            else:
                res.accepted = False
                res.message = f"Cannot PAUSE from state {self._state}"
        elif cmd == MissionCommand.Request.RESUME:
            if self._state == "EXPLORING" and self._paused:
                self._paused = False
                res.accepted = True
                res.message = "Mission resumed."
            else:
                res.accepted = False
                res.message = f"Cannot RESUME from state {self._state}"
        elif cmd == MissionCommand.Request.ABORT:
            if self._state in ("TAKEOFF", "EXPLORING", "INSPECT_AND_MARK", "SAFE_COMPLETE"):
                self._cancel_active_nav()
                self._completion_reason = "Operator ABORT"
                self._transition("LANDING", self._completion_reason)
                res.accepted = True
                res.message = "Mission aborted; landing in place."
            else:
                res.accepted = False
                res.message = f"Cannot ABORT from state {self._state}"
        elif cmd == MissionCommand.Request.RETURN_HOME:
            if self._state in ("EXPLORING", "INSPECT_AND_MARK", "SAFE_COMPLETE"):
                self._cancel_active_nav()
                self._transition("SAFE_COMPLETE", "Operator RETURN_HOME")
                res.accepted = True
                res.message = "Returning home to land."
            else:
                res.accepted = False
                res.message = f"Cannot RETURN_HOME from state {self._state}"
        elif cmd == MissionCommand.Request.EMERGENCY_LAND:
            status = self._flight_status
            status_safe = (
                status is not None
                and _flight_status_is_fresh(
                    self._flight_status_received_at,
                    time.monotonic(),
                    self._flight_status_timeout,
                )
                and status.connected
                and status.armed
            )
            if status_safe and self._state in (
                "TAKEOFF",
                "EXPLORING",
                "INSPECT_AND_MARK",
                "SAFE_COMPLETE",
                "FLIGHT_SAFETY_UNCONFIRMED",
            ):
                self._cancel_active_nav()
                self._completion_reason = "Operator EMERGENCY_LAND"
                if self._state == "FLIGHT_SAFETY_UNCONFIRMED":
                    self._safety_recovery_attempted = False
                    self._land_attempts = 0
                    self._transition("LANDING_RECOVERY", self._completion_reason)
                else:
                    self._transition("LANDING", self._completion_reason)
                res.accepted = True
                res.message = "Emergency landing initiated."
            else:
                res.accepted = False
                res.message = (
                    f"Cannot EMERGENCY_LAND from state {self._state}: "
                    "fresh connected and armed FCU telemetry is required"
                )
        else:
            res.accepted = False
            res.message = f"Unknown command {cmd}"
        return res

    def _cancel_active_nav(self) -> None:
        active_seq = getattr(self, "_active_nav_seq", None)
        canceled_set = getattr(self, "_intentionally_canceled_seqs", None)
        if active_seq is not None and canceled_set is not None:
            canceled_set.add(active_seq)
        if self._nav_goal_handle is not None:
            self._nav_goal_handle.cancel_goal_async()
            self._nav_goal_handle = None
        self._nav_inflight = False

    def _on_takeoff_response(self, future) -> None:
        if future is not self._takeoff_future:
            return
        self._takeoff_future = None
        self._takeoff_response_deadline = None
        if self._state != "TAKEOFF":
            self.get_logger().warning(
                "Ignoring takeoff response received after leaving TAKEOFF state"
            )
            return
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            self._handle_takeoff_failure(f"Takeoff service call failed: {exc}")
            return

        if not response.success:
            self._handle_takeoff_failure(
                response.message or "Takeoff command rejected", retryable=True
            )
            return
        self._takeoff_accepted = True
        self.get_logger().info(
            f"Takeoff command accepted; waiting for altitude telemetry: {response.message}"
        )

    def _handle_takeoff_failure(self, reason: str, retryable: bool = False) -> None:
        if self._state != "TAKEOFF":
            self.get_logger().error(reason)
            return
        now_s = time.monotonic()
        armed = self._flight_status is not None and self._flight_status.armed
        retry_window = getattr(self, "_takeoff_arm_retry_window", 0.0)
        if (
            retryable
            and not armed
            and retry_window > 0.0
            and (now_s - getattr(self, "_state_entered_at", now_s)) < retry_window
        ):
            self.get_logger().warning(
                f"Arm/takeoff deferred ({reason}); retrying in 2.0s while FCU aligns."
            )
            self._takeoff_requested = False
            self._takeoff_retry_at = now_s + 2.0
            return
        self.get_logger().error(reason)
        self._completion_reason = reason
        self._cancel_active_nav()
        if self._flight_status is not None and self._flight_status.armed:
            self._transition("LANDING", reason)
        else:
            self._transition("FAILED", reason)

    def _on_land_response(self, future) -> None:
        if future is not self._land_future:
            return
        self._land_future = None
        self._land_response_deadline = None
        if self._state not in ("LANDING", "LANDING_RECOVERY"):
            return

        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Landing service call failed: {exc}")
            self._land_retry_at = time.monotonic() + self._land_retry_interval
            return

        if not response.success:
            self.get_logger().error(f"Landing mode request failed: {response.message}")
            self._land_retry_at = time.monotonic() + self._land_retry_interval
            return

        self._land_requested = True
        self._landing_stage = "LAND_MODE_CONFIRMATION"
        self._land_mode_feedback_deadline = time.monotonic() + 2.0
        self.get_logger().info(
            f"FCU landing mode confirmed; waiting for landing telemetry: {response.message}"
        )

    def _request_landing_mode(self, now_s: float) -> None:
        if self._land_requested or self._land_future is not None:
            return
        if (
            self._flight_status is not None
            and self._flight_status.mode in ("LAND", "RTL")
        ):
            self._land_requested = True
            self._landing_stage = "DESCENT_MONITORING"
            return
        if now_s < self._land_retry_at or self._land_attempts >= self._max_land_attempts:
            return
        if not self._land_cli.service_is_ready():
            self._land_retry_at = now_s + self._land_retry_interval
            return

        request = LandOrRtl.Request()
        request.command = LandOrRtl.Request.LAND_IN_PLACE
        request.timeout_sec = self._land_service_timeout
        try:
            future = self._land_cli.call_async(request)
        except Exception as exc:  # noqa: BLE001
            self._land_attempts += 1
            self._land_retry_at = now_s + self._land_retry_interval
            self.get_logger().error(f"Could not send landing request: {exc}")
            return

        self._land_attempts += 1
        self._landing_stage = "LAND_REQUEST_PENDING"
        self._land_future = future
        self._land_response_deadline = now_s + self._land_service_timeout + 1.0
        future.add_done_callback(self._on_land_response)

    def _update_landing_confirmation(self) -> bool:
        status = self._flight_status
        if status is None:
            self._landing_contact_count = 0
            self._landing_disarm_count = 0
            return False

        range_age_sec = _measurement_age_at_manager(
            status.rangefinder_age_sec,
            self._flight_status_received_at,
            time.monotonic(),
        )
        range_age_valid = (
            status.rangefinder_ok
            and status.altitude_valid
            and math.isfinite(range_age_sec)
            and 0.0 <= range_age_sec < self._rangefinder_timeout
        )
        if not range_age_valid:
            self._landing_contact_count = 0
            self._landing_disarm_count = 0
            if status.mode in ("LAND", "RTL"):
                self._landing_stage = "DESCENT_MONITORING"
            return False

        stamp = (status.header.stamp.sec, status.header.stamp.nanosec)
        if stamp == self._last_landing_status_stamp:
            return False
        self._last_landing_status_stamp = stamp

        range_sequence = int(status.rangefinder_sequence)
        if range_sequence < self._last_landing_range_sequence:
            self._last_landing_range_sequence = range_sequence
            self._landing_contact_count = 0
            self._landing_disarm_count = 0
            return False
        if range_sequence <= self._last_landing_range_sequence:
            return False
        self._last_landing_range_sequence = range_sequence

        contact_valid = _landing_contact_evidence(
            status.connected,
            status.armed,
            status.mode,
            status.rangefinder_ok,
            status.altitude_valid,
            range_age_sec,
            status.altitude_m,
            self._landing_altitude_threshold,
            self._rangefinder_timeout,
        )
        if not contact_valid:
            self._landing_contact_count = 0
            self._landing_disarm_count = 0
            if status.mode in ("LAND", "RTL"):
                self._landing_stage = "DESCENT_MONITORING"
            return False

        self._landing_contact_count += 1
        self._landing_disarm_count += 1
        self._landing_stage = "LANDED_CONFIRMATION"
        if self._landing_contact_count < self._landing_confirmation_samples:
            return False

        self._landing_stage = "DISARM_CONFIRMATION"
        return _landing_completion_ready(
            self._landing_contact_count,
            self._landing_disarm_count,
            self._landing_confirmation_samples,
        )

    def _update_takeoff_altitude_confirmation(self, now_s: float) -> bool:
        status = self._flight_status
        if status is None:
            self._takeoff_altitude_sample_count = 0
            return False

        range_age_sec = _measurement_age_at_manager(
            status.rangefinder_age_sec, self._flight_status_received_at, now_s
        )
        range_age_valid = (
            status.rangefinder_ok
            and status.altitude_valid
            and math.isfinite(range_age_sec)
            and 0.0 <= range_age_sec < self._rangefinder_timeout
        )
        if not range_age_valid:
            self._takeoff_altitude_sample_count = 0
            return False

        odom_fresh = (
            self._odom is not None
            and _flight_status_is_fresh(
                self._odom_received_at, now_s, self._flight_status_timeout
            )
        )
        sequence = int(status.rangefinder_sequence)
        if sequence < self._last_takeoff_range_sequence:
            self._last_takeoff_range_sequence = sequence
            self._takeoff_altitude_sample_count = 0
            return False
        if sequence <= self._last_takeoff_range_sequence:
            return (
                self._takeoff_altitude_sample_count >= self._takeoff_confirmation_samples
                and odom_fresh
            )
        self._last_takeoff_range_sequence = sequence

        reached = _takeoff_altitude_reached(
            status.connected,
            status.armed,
            status.mode,
            status.rangefinder_ok,
            status.altitude_valid,
            range_age_sec,
            status.altitude_m,
            self._takeoff_alt,
            self._takeoff_alt_tolerance,
            self._rangefinder_timeout,
        )
        if reached:
            self._takeoff_altitude_sample_count += 1
        else:
            self._takeoff_altitude_sample_count = 0

        return (
            self._takeoff_altitude_sample_count >= self._takeoff_confirmation_samples
            and odom_fresh
        )

    def _check_failsafes(self) -> None:
        if self._state not in (
            "EXPLORING",
            "INSPECT_AND_MARK",
            "TAKEOFF",
            "SAFE_COMPLETE",
        ):
            return

        if (
            self._flight_status is not None
            and not _flight_status_is_fresh(
                self._flight_status_received_at,
                time.monotonic(),
                self._flight_status_timeout,
            )
        ):
            self._cancel_active_nav()
            reason = "Flight status telemetry stale; aircraft safety is unconfirmed"
            self._completion_reason = reason
            self.get_logger().error(reason)
            self._transition("FLIGHT_SAFETY_UNCONFIRMED", reason)
            return

        if (
            self._flight_status is not None
            and not self._flight_status.connected
        ):
            self._cancel_active_nav()
            reason = (
                "FCU connection lost during active flight; relying on FCU failsafes "
                "until telemetry returns"
            )
            self._completion_reason = reason
            self.get_logger().error(reason)
            self._transition("FLIGHT_SAFETY_UNCONFIRMED", reason)
            return

        if (
            self._flight_status is not None
            and self._flight_status.armed
            and self._flight_status.mode in ("LAND", "RTL")
        ):
            self._cancel_active_nav()
            reason = (
                f"Flight controller entered {self._flight_status.mode} mode; "
                "preserving FCU failsafe behavior"
            )
            self._completion_reason = self._completion_reason or reason
            self._transition("LANDING", reason)
            self._land_requested = True
            self._landing_stage = "DESCENT_MONITORING"
            return

        if (
            self._flight_status is not None
            and (
                not _measurement_is_fresh(
                    self._flight_status.battery_valid,
                    self._flight_status.battery_age_sec,
                    self._flight_status_received_at,
                    time.monotonic(),
                    self._battery_telemetry_timeout,
                )
                or (
                    not math.isfinite(self._flight_status.battery_voltage)
                    or not math.isfinite(self._flight_status.battery_percentage)
                )
            )
        ):
            self._cancel_active_nav()
            reason = "Battery telemetry unavailable or stale; controlled landing required"
            self._completion_reason = reason
            self._mission_outcome = "FAILED"
            self.get_logger().error(reason)
            if self._flight_status.armed and self._flight_status.connected:
                self._transition("LANDING", reason)
            elif self._flight_status.connected:
                self._mission_outcome = "FAILED"
                self._transition("FAILED", reason)
            else:
                self._transition("FLIGHT_SAFETY_UNCONFIRMED", reason)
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
                return

        if not getattr(self, "_gcs_failsafe_triggered", False):
            gcs_tripped, gcs_reason = _evaluate_gcs_comms_failsafe(
                getattr(self, "_gcs_comms_failsafe_action", "NONE"),
                getattr(self, "_gcs_health_status", None),
                getattr(self, "_gcs_health_received_at", None),
                time.monotonic(),
                getattr(self, "_gcs_comms_timeout", 6.0),
            )
            if gcs_tripped:
                self._gcs_failsafe_triggered = True
                self._cancel_active_nav()
                self.get_logger().error(f"GCS communication failsafe triggered: {gcs_reason}")
                if getattr(self, "_gcs_comms_failsafe_action", "NONE") == "LAND":
                    self._completion_reason = f"{gcs_reason}; landing in place"
                    self._transition("LANDING", self._completion_reason)
                elif self._state != "SAFE_COMPLETE":
                    self._transition("SAFE_COMPLETE", f"{gcs_reason}; returning home")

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
                preflight_ready, reason = self._preflight_ready()
                if preflight_ready:
                    self._preflight_fault_reported = False
                    self._transition("TAKEOFF", "Auto-start enabled")
                elif not self._preflight_fault_reported:
                    self.get_logger().warning(
                        f"Auto-start blocked until preflight is valid: {reason}"
                    )
                    self._preflight_fault_reported = True

        elif self._state == "TAKEOFF":
            self._record_home_pose_if_needed()
            if self._flight_started_at is None:
                self._flight_started_at = now_s
            if (
                not self._takeoff_requested
                and now_s >= getattr(self, "_takeoff_retry_at", 0.0)
                and self._takeoff_cli.service_is_ready()
            ):
                req = ArmAndTakeoff.Request()
                req.target_altitude_m = self._takeoff_alt
                req.timeout_sec = self._takeoff_timeout
                try:
                    future = self._takeoff_cli.call_async(req)
                except Exception as exc:  # noqa: BLE001
                    self._handle_takeoff_failure(f"Could not send takeoff request: {exc}")
                    self._publish_status()
                    return
                self._takeoff_requested = True
                self._takeoff_future = future
                self._takeoff_response_deadline = now_s + self._takeoff_timeout + 1.0
                future.add_done_callback(self._on_takeoff_response)

            if (
                self._takeoff_future is not None
                and self._takeoff_response_deadline is not None
                and now_s >= self._takeoff_response_deadline
            ):
                self._takeoff_future = None
                self._takeoff_response_deadline = None
                self._handle_takeoff_failure("Takeoff service response timed out")
            elif (
                self._flight_status is not None
                and not self._flight_status.connected
            ):
                self._handle_takeoff_failure("FCU connection lost during takeoff")
            elif (
                self._flight_status is not None
                and not _flight_status_is_fresh(
                    self._flight_status_received_at,
                    now_s,
                    self._flight_status_timeout,
                )
            ):
                self._handle_takeoff_failure("Flight status telemetry stale during takeoff")
            elif (
                self._takeoff_accepted
                and self._flight_status is not None
                and self._flight_status.armed
                and self._flight_status.mode != "GUIDED"
            ):
                self._handle_takeoff_failure(
                    f"FCU left GUIDED mode during takeoff ({self._flight_status.mode})"
                )

            if self._state != "TAKEOFF":
                self._publish_status()
                return

            altitude_reached = self._update_takeoff_altitude_confirmation(now_s)
            if self._takeoff_accepted and altitude_reached:
                self._transition("EXPLORING", "")
            elif (now_s - self._state_entered_at) > self._takeoff_timeout:
                self._handle_takeoff_failure(
                    "Takeoff altitude was not reached before the mission timeout"
                )

        elif self._state == "EXPLORING":
            if self._paused:
                pass
            elif self._survivor_count >= self._max_survivors:
                self._cancel_active_nav()
                self._transition("SAFE_COMPLETE", "Target survivor quota (6) reached")
            elif (
                getattr(self, "_initial_perception_pan", False)
                and not getattr(self, "_initial_pan_done", False)
                and not self._nav_inflight
                and not self._frontier_inflight
            ):
                pose = self._resolve_map_pose()
                if pose is not None and self._nav_client.server_is_ready():
                    scan_pose = PoseStamped()
                    scan_pose.header.stamp = self.get_clock().now().to_msg()
                    scan_pose.header.frame_id = self._map_frame
                    scan_pose.pose.position.x = pose[0]
                    scan_pose.pose.position.y = pose[1]
                    scan_pose.pose.position.z = self._takeoff_alt
                    scan_pose.pose.orientation.w = 1.0
                    if self._send_nav_goal(scan_pose, goal_label="INIT-SCAN"):
                        self._initial_pan_seq = self._active_nav_seq
                        self._initial_pan_done = True
            elif not self._nav_inflight and not self._frontier_inflight:
                self._request_next_frontier()

        elif self._state == "INSPECT_AND_MARK":
            if (now_s - self._state_entered_at) >= self._inspect_sec:
                if self._survivor_count >= self._max_survivors:
                    self._transition("SAFE_COMPLETE", "All 6 survivors recorded")
                else:
                    self._transition("EXPLORING", "")

        elif self._state == "SAFE_COMPLETE":
            self._publish_home_pose()
            if self._completion_mode == "RTL_AND_LAND" and not self._rtl_nav_sent:
                pose = self._resolve_map_pose()
                home = getattr(self, "_home_pose", None) or (0.0, 0.0, 0.0)
                dist_home = (
                    _compute_distance_to_home(pose[0], pose[1], home[0], home[1])
                    if pose is not None
                    else None
                )
                if dist_home is not None and dist_home <= 0.55:
                    self._transition("LANDING", self._completion_reason or "Near home")
                elif (now_s - self._state_entered_at) >= self._rtl_navigation_timeout:
                    reason = "Return-home navigation unavailable or timed out; landing in place"
                    self.get_logger().error(reason)
                    self._transition("LANDING", self._completion_reason or reason)
                elif (
                    not self._nav_inflight
                    and dist_home is not None
                    and self._nav_client.server_is_ready()
                ):
                    self._send_home_nav_goal()
            elif self._completion_mode != "RTL_AND_LAND":
                self._transition("LANDING", self._completion_reason or "Landing in place")
            elif not self._nav_inflight and self._rtl_nav_sent:
                self._transition("LANDING", self._completion_reason or "Returned home")
            elif (
                self._rtl_nav_sent
                and (now_s - self._state_entered_at) >= max(self._rtl_navigation_timeout, 95.0)
            ):
                self._cancel_active_nav()
                reason = "Return-home execution exceeded maximum duration; landing in place"
                self.get_logger().error(reason)
                self._transition("LANDING", self._completion_reason or reason)

        elif self._state == "FLIGHT_SAFETY_UNCONFIRMED":
            status = self._flight_status
            status_fresh = (
                status is not None
                and _flight_status_is_fresh(
                    self._flight_status_received_at, now_s, self._flight_status_timeout
                )
            )
            action = _safety_recovery_action(
                status_fresh,
                status.connected if status is not None else False,
                status.armed if status is not None else False,
                status.mode if status is not None else "UNKNOWN",
                self._safety_recovery_attempted,
                self._land_attempts,
                self._max_land_attempts,
            )
            if action == "MONITOR_LANDING":
                self._transition(
                    "LANDING_RECOVERY",
                    f"Telemetry restored in {status.mode}; monitoring FCU landing",
                )
                self._land_requested = True
                self._landing_stage = "DESCENT_MONITORING"
            elif action == "REQUEST_LANDING":
                self._transition(
                    "LANDING_RECOVERY",
                    "Telemetry restored in armed GUIDED; requesting controlled landing",
                )
            elif (
                status is not None
                and status_fresh
                and status.connected
                and status.armed
                and status.mode not in ("GUIDED", "LAND", "RTL")
                and status.mode != self._last_recovery_blocked_mode
            ):
                self.get_logger().warning(
                    f"Telemetry restored in {status.mode}; not overriding FCU mode"
                )
                self._last_recovery_blocked_mode = status.mode

        elif self._state in ("LANDING", "LANDING_RECOVERY"):
            if (
                self._flight_status is None
                or not _flight_status_is_fresh(
                    self._flight_status_received_at,
                    now_s,
                    self._flight_status_timeout,
                )
                or not self._flight_status.connected
            ):
                reason = (
                    "FCU telemetry lost during landing; relying on FCU failsafes"
                )
                if not self._landing_fault_reported:
                    self.get_logger().error(reason)
                    self._landing_fault_reported = True
                self._completion_reason = reason
                self._transition("FLIGHT_SAFETY_UNCONFIRMED", reason)
            elif (
                self._land_future is not None
                and self._land_response_deadline is not None
                and now_s >= self._land_response_deadline
            ):
                self.get_logger().error("Landing service response timed out")
                self._land_future = None
                self._land_response_deadline = None
                self._land_retry_at = now_s + self._land_retry_interval
            else:
                if (
                    self._land_requested
                    and self._landing_stage == "LAND_MODE_CONFIRMATION"
                    and self._flight_status is not None
                ):
                    if self._flight_status.mode in ("LAND", "RTL"):
                        self._landing_stage = "DESCENT_MONITORING"
                        self._land_mode_feedback_deadline = None
                    elif (
                        self._land_mode_feedback_deadline is not None
                        and now_s >= self._land_mode_feedback_deadline
                    ):
                        if self._flight_status.mode == "GUIDED":
                            self.get_logger().error(
                                "FCU did not retain LAND mode; retrying the landing request"
                            )
                            self._land_requested = False
                            self._landing_stage = "LAND_REQUEST_PENDING"
                            self._land_retry_at = now_s
                        else:
                            reason = (
                                f"FCU entered {self._flight_status.mode} during landing; "
                                "preserving FCU mode and relying on its failsafes"
                            )
                            self._completion_reason = reason
                            self.get_logger().error(reason)
                            self._transition("FLIGHT_SAFETY_UNCONFIRMED", reason)
                            self._publish_status()
                            return

                if (
                    self._flight_status is not None
                    and self._flight_status.connected
                    and self._flight_status.mode in ("LAND", "RTL")
                    and not self._land_requested
                ):
                    self._land_requested = True
                    self._landing_stage = "DESCENT_MONITORING"
                self._request_landing_mode(now_s)
                if self._update_landing_confirmation():
                    self._flight_safety_state = "LANDED"
                    if self._mission_outcome == "FAILED":
                        self._transition("FAILED", self._completion_reason)
                    else:
                        self._transition(
                            "COMPLETED", self._completion_reason or "Landing confirmed"
                        )
                elif (now_s - self._state_entered_at) >= self._landing_timeout:
                    reason = (
                        "Landing confirmation timed out; aircraft state is unverified"
                    )
                    if not self._landing_fault_reported:
                        self.get_logger().error(reason)
                        self._landing_fault_reported = True
                    self._completion_reason = reason
                    if self._state == "LANDING":
                        self._transition("FLIGHT_SAFETY_UNCONFIRMED", reason)

        self._publish_status()

    def _request_next_frontier(self) -> None:
        pose = self._resolve_map_pose()
        if not self._frontier_cli.service_is_ready() or pose is None:
            return
        self._frontier_inflight = True
        req = GetNextFrontier.Request()
        req.current_pose.header.stamp = self.get_clock().now().to_msg()
        req.current_pose.header.frame_id = self._map_frame
        req.current_pose.pose.position.x = pose[0]
        req.current_pose.pose.position.y = pose[1]
        req.current_pose.pose.position.z = pose[2]
        if self._odom is not None:
            req.current_pose.pose.orientation = self._odom.pose.pose.orientation
        else:
            req.current_pose.pose.orientation.w = 1.0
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

    def _send_nav_goal(
        self, pose: PoseStamped, is_rtl: bool = False, goal_label: Optional[str] = None
    ) -> bool:
        if not self._nav_client.server_is_ready():
            return False
        self._goal_seq += 1
        self._nav_goal_seq += 1
        seq = self._nav_goal_seq
        self._active_nav_seq = seq
        self._active_goal_id = goal_label or ("HOME" if is_rtl else f"GOAL-{self._goal_seq:03d}")
        goal = NavigateTo.Goal()
        goal.target_pose = pose
        goal.goal_tolerance_m = 0.40
        goal.allow_replan = True

        self._nav_inflight = True
        try:
            send_fut = self._nav_client.send_goal_async(goal)
        except Exception as exc:  # noqa: BLE001
            self._nav_inflight = False
            self.get_logger().error(f"Could not send navigation goal: {exc}")
            return False
        send_fut.add_done_callback(
            lambda f: self._on_nav_goal_response(f, pose.pose.position, is_rtl, seq)
        )
        return True

    def _send_home_nav_goal(self) -> bool:
        home_xy = getattr(self, "_home_pose", None) or (0.0, 0.0, 0.0)
        home = PoseStamped()
        home.header.stamp = self.get_clock().now().to_msg()
        home.header.frame_id = self._map_frame
        home.pose.position.x = home_xy[0]
        home.pose.position.y = home_xy[1]
        home.pose.position.z = self._takeoff_alt
        home.pose.orientation.w = 1.0
        self._publish_home_pose()
        return self._send_nav_goal(home, is_rtl=True)

    def _on_nav_goal_response(self, fut, target_pt: Point, is_rtl: bool, goal_seq: int) -> None:
        if goal_seq != getattr(self, "_active_nav_seq", goal_seq):
            return
        try:
            handle = fut.result()
        except Exception as exc:  # noqa: BLE001
            self._nav_inflight = False
            self.get_logger().error(f"Navigation goal response failed: {exc}")
            if is_rtl and self._state == "SAFE_COMPLETE":
                self._transition(
                    "LANDING", "Return-home goal failed; landing in place"
                )
            elif not is_rtl:
                self._blacklist.append(target_pt)
            return
        if not handle.accepted:
            self._nav_inflight = False
            if not is_rtl:
                self._blacklist.append(target_pt)
            elif self._state == "SAFE_COMPLETE":
                self.get_logger().error("Return-home navigation goal was rejected")
                self._transition(
                    "LANDING", "Return-home goal rejected; landing in place"
                )
            return
        if is_rtl:
            self._rtl_nav_sent = True
        self._nav_goal_handle = handle
        res_fut = handle.get_result_async()
        res_fut.add_done_callback(
            lambda rf: self._on_nav_result(rf, target_pt, is_rtl, goal_seq)
        )

    def _on_nav_result(self, fut, target_pt: Point, is_rtl: bool, goal_seq: int) -> None:
        is_current = goal_seq == getattr(self, "_active_nav_seq", goal_seq)
        if is_current:
            self._nav_inflight = False
            self._nav_goal_handle = None
        canceled_set = getattr(self, "_intentionally_canceled_seqs", set())
        if goal_seq in canceled_set:
            canceled_set.discard(goal_seq)
            return
        try:
            wrapped = fut.result()
            nav_success = bool(wrapped.result.success)
            if not nav_success and not is_rtl and goal_seq != getattr(self, "_initial_pan_seq", None):
                self._blacklist.append(target_pt)
            elif nav_success and not is_rtl and goal_seq != getattr(self, "_initial_pan_seq", None):
                self._frontiers_visited += 1
        except Exception as exc:  # noqa: BLE001
            nav_success = False
            self.get_logger().error(f"Navigation result failed: {exc}")
        if is_rtl and self._state == "SAFE_COMPLETE":
            reason = (
                "Returned home"
                if nav_success
                else "Return-home navigation failed; landing in place"
            )
            self._transition("LANDING", self._completion_reason or reason)

    def _on_save_map_response(self, fut) -> None:
        try:
            res = fut.result()
        except Exception:  # noqa: BLE001
            return
        if res.success and res.file_path:
            self._saved_map_path = str(res.file_path)
            if self._saved_summary_payload is not None and self._summary_file_path is not None:
                self._saved_summary_payload["map_file"] = self._saved_map_path
                serialized = json.dumps(self._saved_summary_payload, indent=2)
                self._summary_file_path.write_text(serialized, encoding="utf-8")
                pub = getattr(self, "_summary_pub", None)
                if pub is not None:
                    pub.publish(String(data=serialized))

    def _finalize_mission(self) -> None:
        if self._summary_saved:
            return
        self._summary_saved = True
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self._save_map_cli.service_is_ready():
            req = SaveMap.Request()
            req.map_name = f"nidar_final_{ts}"
            save_fut = self._save_map_cli.call_async(req)
            save_fut.add_done_callback(self._on_save_map_response)

        self._logs_dir.mkdir(parents=True, exist_ok=True)
        elapsed = (
            (time.monotonic() - self._flight_started_at)
            if self._flight_started_at is not None
            else 0.0
        )
        home = getattr(self, "_home_pose", None) or (0.0, 0.0, 0.0)
        pose = self._resolve_map_pose()
        final_pose = pose if pose is not None else home
        dist_home = _compute_distance_to_home(final_pose[0], final_pose[1], home[0], home[1])

        survivors_report = [
            {
                "survivor_id": s.survivor_id,
                "x": round(float(s.map_position.x), 3),
                "y": round(float(s.map_position.y), 3),
                "z": round(float(s.map_position.z), 3),
                "confidence": round(float(s.confidence), 3),
                "thermal_confirmed": bool(s.thermal_confirmed),
                "peak_temp_c": round(float(s.peak_temp_c), 2),
                "observation_count": int(s.observation_count),
            }
            for s in getattr(self, "_latest_survivors", [])
        ]

        summary = {
            "completed_at": datetime.now().isoformat(),
            "mission_outcome": self._mission_outcome,
            "flight_safety_state": self._flight_safety_state,
            "reason": self._completion_reason or "Completed",
            "survivors_found": self._survivor_count,
            "max_survivors": self._max_survivors,
            "elapsed_sec": round(elapsed, 2),
            "coverage_percent": round(self._coverage_pct, 2),
            "home_position": {
                "frame_id": getattr(self, "_map_frame", "map"),
                "x": round(home[0], 3),
                "y": round(home[1], 3),
                "z": round(home[2], 3),
            },
            "final_pose": {
                "frame_id": getattr(self, "_map_frame", "map"),
                "x": round(final_pose[0], 3),
                "y": round(final_pose[1], 3),
                "z": round(final_pose[2], 3),
            },
            "distance_to_home_m": round(dist_home, 3),
            "exploration": {
                "coverage_percent": round(self._coverage_pct, 2),
                "frontiers_visited": int(getattr(self, "_frontiers_visited", 0)),
                "remaining_frontiers": int(getattr(self, "_remaining_frontiers", 0)),
            },
            "trajectory": {
                "point_count": int(getattr(self, "_trajectory_point_count", 0)),
                "total_length_m": round(float(getattr(self, "_trajectory_length_m", 0.0)), 3),
            },
            "map_file": getattr(self, "_saved_map_path", ""),
            "survivors": survivors_report,
            "events": list(getattr(self, "_events", [])),
        }
        self._saved_summary_payload = summary
        out = self._logs_dir / f"mission_summary_{ts}.json"
        self._summary_file_path = out
        serialized = json.dumps(summary, indent=2)
        out.write_text(serialized, encoding="utf-8")

        csv_out = self._logs_dir / f"mission_survivors_{ts}.csv"
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "survivor_id",
                    "x_m",
                    "y_m",
                    "z_m",
                    "confidence",
                    "thermal_confirmed",
                    "peak_temp_c",
                    "observation_count",
                ]
            )
            for s in survivors_report:
                writer.writerow(
                    [
                        s["survivor_id"],
                        s["x"],
                        s["y"],
                        s["z"],
                        s["confidence"],
                        s["thermal_confirmed"],
                        s["peak_temp_c"],
                        s["observation_count"],
                    ]
                )

        pub = getattr(self, "_summary_pub", None)
        if pub is not None:
            pub.publish(String(data=serialized))
        self.get_logger().info(f"Mission finalized: {summary}")

    def _publish_status(self) -> None:
        msg = MissionStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.state = self._state
        msg.mission_outcome = self._mission_outcome
        msg.flight_safety_state = self._flight_safety_state
        msg.landing_stage = self._landing_stage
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

