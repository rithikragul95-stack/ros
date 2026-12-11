"""ArduPilot MAVROS2 flight bridge with 6S LiPo monitor and kinematic mock mode."""

import math
import threading
import time
from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseStamped, Twist
from nidar_interfaces.msg import ComponentHealth, FlightState
from nidar_interfaces.srv import ArmAndTakeoff, LandOrRtl
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Imu, Range

try:
    from mavros_msgs.msg import OpticalFlowRad, State as MavrosState
    from mavros_msgs.srv import CommandBool, CommandTOL, SetMode, StreamRate

    HAS_MAVROS_MSGS = True
except ImportError:
    HAS_MAVROS_MSGS = False


def _quat_from_yaw(yaw: float):
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _yaw_from_quaternion(
    x: float, y: float, z: float, w: float
) -> Optional[float]:
    """Extract ENU yaw from a finite, non-zero quaternion."""
    values = (x, y, z, w)
    if not all(math.isfinite(v) for v in values):
        return None

    norm_sq = sum(v * v for v in values)
    if not math.isfinite(norm_sq) or norm_sq < 1e-12:
        return None

    norm = math.sqrt(norm_sq)
    x, y, z, w = (v / norm for v in values)

    yaw = math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    return yaw if math.isfinite(yaw) else None


def _body_to_enu_velocity(
    vx_body: float, vy_body: float, yaw: float
) -> Tuple[float, float]:
    """Convert body-FLU horizontal velocity to world-ENU."""
    if not all(math.isfinite(v) for v in (vx_body, vy_body, yaw)):
        raise ValueError("Body velocity and yaw must be finite")

    c = math.cos(yaw)
    s = math.sin(yaw)

    return (
        vx_body * c - vy_body * s,
        vx_body * s + vy_body * c,
    )


def _body_twist_to_enu_twist(cmd: Twist, yaw: float) -> Twist:
    """Convert a body-FLU Twist command to world-ENU for MAVROS LOCAL_NED."""
    vx_enu, vy_enu = _body_to_enu_velocity(cmd.linear.x, cmd.linear.y, yaw)
    vz = float(cmd.linear.z)
    wz = float(cmd.angular.z)
    if not (math.isfinite(vz) and math.isfinite(wz)):
        raise ValueError("Vertical and angular velocities must be finite")

    enu_cmd = Twist()
    enu_cmd.linear.x = vx_enu
    enu_cmd.linear.y = vy_enu
    enu_cmd.linear.z = vz
    enu_cmd.angular.z = wz
    return enu_cmd


def _validate_and_clamp_cmd_vel(
    msg: Twist,
    max_vx: float,
    max_vy: float,
    max_vz: float,
    max_wz: float,
) -> Tuple[Optional[Twist], bool, str]:
    """Validate incoming body-FLU Twist values and clamp them to safety limits."""
    values = (
        msg.linear.x,
        msg.linear.y,
        msg.linear.z,
        msg.angular.x,
        msg.angular.y,
        msg.angular.z,
    )
    if not all(math.isfinite(v) for v in values):
        return None, False, "Non-finite velocity command rejected"

    vx = max(-max_vx, min(max_vx, float(msg.linear.x)))
    vy = max(-max_vy, min(max_vy, float(msg.linear.y)))
    vz = max(-max_vz, min(max_vz, float(msg.linear.z)))
    wz = max(-max_wz, min(max_wz, float(msg.angular.z)))
    modified = (
        vx != float(msg.linear.x)
        or vy != float(msg.linear.y)
        or vz != float(msg.linear.z)
        or wz != float(msg.angular.z)
        or float(msg.angular.x) != 0.0
        or float(msg.angular.y) != 0.0
    )

    sanitized = Twist()
    sanitized.linear.x = vx
    sanitized.linear.y = vy
    sanitized.linear.z = vz
    sanitized.angular.z = wz
    return sanitized, modified, ""


def estimate_6s_lipo_percent(voltage: float) -> float:
    """Estimate remaining percentage for a 6S LiPo (19.8V empty to 25.2V full)."""
    if voltage <= 19.8:
        return 0.0
    if voltage >= 25.2:
        return 100.0
    return ((voltage - 19.8) / 5.4) * 100.0


def _is_setpoint_stale(age_sec: Optional[float], timeout_sec: float) -> bool:
    return age_sec is not None and age_sec > timeout_sec


def _navigation_command_is_stale(
    last_command_sec: Optional[float],
    guided_session_started_sec: Optional[float],
    now_sec: float,
    command_timeout_sec: float,
    startup_grace_sec: float,
) -> bool:
    if last_command_sec is not None:
        return _is_setpoint_stale(now_sec - last_command_sec, command_timeout_sec)
    if guided_session_started_sec is None:
        return False
    return now_sec - guided_session_started_sec > startup_grace_sec


def _takeoff_climb_active(
    takeoff_in_progress: bool,
    armed: bool,
    mode: str,
    altitude_m: float,
    target_altitude_m: float,
    takeoff_deadline_sec: Optional[float],
    now_sec: float,
    last_command_sec: Optional[float],
) -> bool:
    """Return True while an accepted takeoff climb is actively ascending to target altitude."""
    if not (takeoff_in_progress and armed and mode == "GUIDED"):
        return False
    if last_command_sec is not None:
        return False
    if takeoff_deadline_sec is not None and now_sec >= takeoff_deadline_sec:
        return False
    completion_alt = max(0.3, target_altitude_m - 0.15)
    return not math.isfinite(altitude_m) or altitude_m < completion_alt


def _stale_land_retry_allowed(
    attempts: int, max_attempts: int, deadline_sec: Optional[float], now_sec: float
) -> bool:
    return attempts < max_attempts and deadline_sec is not None and now_sec < deadline_sec


def _should_publish_velocity(
    armed: bool,
    mode: str,
    fcu_connected: bool,
    stale: bool,
    failsafe_active: bool,
    yaw_valid: bool = True,
) -> bool:
    return (
        armed
        and mode == "GUIDED"
        and fcu_connected
        and not stale
        and not failsafe_active
        and yaw_valid
    )


def _yaw_is_fresh(
    current_yaw: Optional[float],
    last_pose_monotonic: Optional[float],
    now_sec: float,
    timeout_sec: float,
) -> bool:
    if current_yaw is None or not math.isfinite(current_yaw):
        return False
    if last_pose_monotonic is None:
        return False
    age_sec = now_sec - last_pose_monotonic
    return math.isfinite(age_sec) and 0.0 <= age_sec < timeout_sec


def _valid_range_measurement(
    frame_id: str, expected_frame_id: str, value: float, min_range: float, max_range: float
) -> bool:
    return (
        frame_id == expected_frame_id
        and math.isfinite(value)
        and math.isfinite(min_range)
        and math.isfinite(max_range)
        and min_range <= value <= max_range
        and max_range > min_range
    )


def _downward_ray_alignment(
    qx: float, qy: float, qz: float, qw: float
) -> Optional[float]:
    values = (qx, qy, qz, qw)
    if not all(math.isfinite(value) for value in values):
        return None
    norm_sq = sum(value * value for value in values)
    if norm_sq <= 1e-12:
        return None
    return 1.0 - 2.0 * (qx * qx + qy * qy) / norm_sq


def _heartbeat_is_fresh(
    last_heartbeat_sec: Optional[float], now_sec: float, timeout_sec: float
) -> bool:
    if last_heartbeat_sec is None:
        return False
    age_sec = now_sec - last_heartbeat_sec
    return math.isfinite(age_sec) and 0.0 <= age_sec < timeout_sec


def _sensor_went_stale(
    last_sensor_sec: Optional[float], now_sec: float, timeout_sec: float
) -> bool:
    """Return True if a previously active sensor stream has exceeded its timeout."""
    if last_sensor_sec is None:
        return False
    age_sec = now_sec - last_sensor_sec
    return not math.isfinite(age_sec) or age_sec < 0.0 or age_sec >= timeout_sec


class MavrosBridgeNode(Node):
    """Bridges NIDAR autonomy commands to ArduPilot via MAVROS2 or mock kinematics."""

    def __init__(self) -> None:
        super().__init__("mavros_bridge_node")

        self.declare_parameter("mock_mode", False)
        self.declare_parameter("target_altitude_m", 1.2)
        self.declare_parameter("setpoint_rate_hz", 20.0)
        self.declare_parameter("cmd_vel_timeout_sec", 0.5)
        self.declare_parameter("cmd_vel_startup_grace_sec", 2.0)
        self.declare_parameter("stale_setpoint_land_max_attempts", 3)
        self.declare_parameter("stale_setpoint_land_timeout_sec", 6.0)
        self.declare_parameter("mavros_heartbeat_timeout_sec", 2.5)
        self.declare_parameter("pose_timeout_sec", 1.5)
        self.declare_parameter("max_linear_vel_mps", 0.60)
        self.declare_parameter("max_lateral_vel_mps", 0.35)
        self.declare_parameter("max_vertical_vel_mps", 0.30)
        self.declare_parameter("max_angular_vel_rps", 0.80)
        self.declare_parameter("rangefinder_frame_id", "flow_rangefinder_link")
        self.declare_parameter("rangefinder_timeout_sec", 1.5)
        self.declare_parameter("rangefinder_vertical_altitude_valid", False)
        self.declare_parameter("rangefinder_max_tilt_deg", 20.0)
        self.declare_parameter("optical_flow_timeout_sec", 1.5)
        self.declare_parameter("battery_timeout_sec", 3.0)
        self.declare_parameter("battery_cells", 6)
        self.declare_parameter("battery_capacity_mah", 10000.0)
        self.declare_parameter("battery_warn_voltage", 21.6)
        self.declare_parameter("battery_crit_voltage", 20.7)
        self.declare_parameter("battery_warn_percent", 20.0)
        self.declare_parameter("battery_crit_percent", 12.0)
        self.declare_parameter("fcu_stream_rate_hz", 20)

        self._mock_mode = bool(self.get_parameter("mock_mode").value)
        self._rate_hz = float(self.get_parameter("setpoint_rate_hz").value)
        self._cmd_timeout = float(self.get_parameter("cmd_vel_timeout_sec").value)
        self._cmd_startup_grace = float(
            self.get_parameter("cmd_vel_startup_grace_sec").value
        )
        self._failsafe_land_max_attempts = int(
            self.get_parameter("stale_setpoint_land_max_attempts").value
        )
        self._failsafe_land_timeout = float(
            self.get_parameter("stale_setpoint_land_timeout_sec").value
        )
        self._hb_timeout = float(self.get_parameter("mavros_heartbeat_timeout_sec").value)
        self._pose_timeout = float(self.get_parameter("pose_timeout_sec").value)
        self._max_vx = float(self.get_parameter("max_linear_vel_mps").value)
        self._max_vy = float(self.get_parameter("max_lateral_vel_mps").value)
        self._max_vz = float(self.get_parameter("max_vertical_vel_mps").value)
        self._max_wz = float(self.get_parameter("max_angular_vel_rps").value)
        self._use_sim_clock = bool(self.get_parameter("use_sim_time").value)
        self._rangefinder_frame_id = str(self.get_parameter("rangefinder_frame_id").value)
        self._rangefinder_timeout = float(
            self.get_parameter("rangefinder_timeout_sec").value
        )
        self._rangefinder_vertical_altitude_valid = bool(
            self.get_parameter("rangefinder_vertical_altitude_valid").value
        ) or self._mock_mode
        self._rangefinder_max_tilt_deg = float(
            self.get_parameter("rangefinder_max_tilt_deg").value
        )
        if (
            not math.isfinite(self._rangefinder_max_tilt_deg)
            or not 0.0 < self._rangefinder_max_tilt_deg < 90.0
        ):
            raise ValueError("rangefinder_max_tilt_deg must be finite and between 0 and 90")
        self._rangefinder_min_alignment = math.cos(
            math.radians(self._rangefinder_max_tilt_deg)
        )
        self._flow_timeout = float(self.get_parameter("optical_flow_timeout_sec").value)
        self._battery_timeout = float(self.get_parameter("battery_timeout_sec").value)
        self._warn_v = float(self.get_parameter("battery_warn_voltage").value)
        self._crit_v = float(self.get_parameter("battery_crit_voltage").value)
        self._warn_pct = float(self.get_parameter("battery_warn_percent").value)
        self._crit_pct = float(self.get_parameter("battery_crit_percent").value)
        self._fcu_stream_rate_hz = int(self.get_parameter("fcu_stream_rate_hz").value)

        self._cb_group = ReentrantCallbackGroup()
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._status_pub = self.create_publisher(FlightState, "/nidar/flight/status", reliable_qos)
        self._pixhawk_health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/pixhawk", reliable_qos
        )
        self._battery_health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/battery", reliable_qos
        )
        self._mav_cmd_vel_pub = self.create_publisher(
            Twist, "/mavros/setpoint_velocity/cmd_vel_unstamped", reliable_qos
        )
        self._vision_pose_pub = self.create_publisher(
            PoseStamped, "/mavros/vision_pose/pose", qos_profile_sensor_data
        )

        # Flight state tracking
        self._connected = self._mock_mode
        self._armed = False
        self._mode = "GUIDED" if self._mock_mode else "UNKNOWN"
        self._batt_voltage = 25.0 if self._mock_mode else 0.0
        self._batt_percent = 98.0 if self._mock_mode else 0.0
        self._battery_measurement_valid = self._mock_mode
        self._altitude_m = 0.0
        self._range_distance_m = 0.0
        self._downward_alignment: Optional[float] = 1.0 if self._mock_mode else None
        self._current_yaw: Optional[float] = 0.0 if self._mock_mode else None
        self._last_pose_orientation_monotonic = (
            self._bridge_now_sec() if self._mock_mode else None
        )
        self._last_mavros_time = self.get_clock().now() if self._mock_mode else None
        self._last_mavros_monotonic = self._bridge_now_sec() if self._mock_mode else None
        self._last_flow_time = None
        self._last_range_time = None
        self._last_flow_monotonic = None
        self._last_range_monotonic = None
        self._rangefinder_sequence = 0
        self._last_battery_monotonic = self._bridge_now_sec() if self._mock_mode else None
        self._last_cmd_vel = Twist()
        self._last_cmd_time: Optional[float] = None
        self._last_cmd_warn_monotonic: Optional[float] = None
        self._guided_session_started_at: Optional[float] = None
        self._takeoff_in_progress = False
        self._takeoff_target_alt = 0.0
        self._takeoff_deadline: Optional[float] = None
        self._last_failsafe_land_attempt: Optional[float] = None
        self._velocity_failsafe_active = False
        self._failsafe_land_attempts = 0
        self._failsafe_land_deadline: Optional[float] = None
        self._failsafe_land_inflight = False
        self._failsafe_land_fault = ""
        self._failsafe_land_fault_reported = False
        self._heartbeat_fault_reported = False
        self._yaw_fault_reported = False
        self._rangefinder_fault_reported = False
        self._stream_rate_configured = False
        self._stream_rate_inflight = False
        self._command_lock = threading.Lock()
        self._state_lock = threading.Lock()

        bounded_positive = {
            "setpoint_rate_hz": self._rate_hz,
            "cmd_vel_timeout_sec": self._cmd_timeout,
            "cmd_vel_startup_grace_sec": self._cmd_startup_grace,
            "stale_setpoint_land_timeout_sec": self._failsafe_land_timeout,
            "mavros_heartbeat_timeout_sec": self._hb_timeout,
            "pose_timeout_sec": self._pose_timeout,
            "max_linear_vel_mps": self._max_vx,
            "max_lateral_vel_mps": self._max_vy,
            "max_vertical_vel_mps": self._max_vz,
            "max_angular_vel_rps": self._max_wz,
            "rangefinder_timeout_sec": self._rangefinder_timeout,
            "optical_flow_timeout_sec": self._flow_timeout,
            "battery_timeout_sec": self._battery_timeout,
        }
        invalid_parameters = [
            name
            for name, value in bounded_positive.items()
            if not math.isfinite(value) or value <= 0.0
        ]
        if (
            invalid_parameters
            or self._failsafe_land_max_attempts < 1
            or not math.isfinite(self._rangefinder_max_tilt_deg)
            or not 0.0 < self._rangefinder_max_tilt_deg < 90.0
        ):
            raise ValueError(
                "Invalid flight safety parameters: "
                + ", ".join(
                    invalid_parameters
                    or ["stale_setpoint_land_max_attempts or rangefinder_max_tilt_deg"]
                )
            )

        # Mock kinematic state
        self._mock_x = 0.0
        self._mock_y = 0.0
        self._mock_z = 0.0
        self._mock_yaw = 0.0
        self._mock_target_z = 0.0
        self._mock_landing = False

        self.create_subscription(
            Twist, "/nidar/nav/cmd_vel", self._nav_cmd_cb, reliable_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            PoseStamped,
            "/nidar/estimation/vision_pose",
            self._vision_pose_cb,
            qos_profile_sensor_data,
            callback_group=self._cb_group,
        )

        self.create_service(
            ArmAndTakeoff, "/nidar/flight/takeoff", self._takeoff_srv, callback_group=self._cb_group
        )
        self.create_service(
            LandOrRtl, "/nidar/flight/land_rtl", self._land_rtl_srv, callback_group=self._cb_group
        )

        if self._mock_mode:
            self._mock_pose_pub = self.create_publisher(
                PoseStamped, "/nidar/mock/true_pose", qos_profile_sensor_data
            )
            self._mock_imu_pub = self.create_publisher(
                Imu, "/mavros/imu/data", qos_profile_sensor_data
            )
            self._mock_range_pub = self.create_publisher(
                Range, "/mavros/rangefinder/rangefinder", qos_profile_sensor_data
            )
            self._mock_flow_pub = (
                self.create_publisher(
                    OpticalFlowRad, "/mavros/px4flow/raw/optical_flow_rad", qos_profile_sensor_data
                )
                if HAS_MAVROS_MSGS
                else None
            )
            self.get_logger().info("Flight bridge started in MOCK ArduPilot kinematics mode.")
        else:
            if not HAS_MAVROS_MSGS:
                self.get_logger().error("mavros_msgs not installed; cannot connect to Pixhawk.")
            else:
                self.create_subscription(
                    MavrosState,
                    "/mavros/state",
                    self._mav_state_cb,
                    reliable_qos,
                    callback_group=self._cb_group,
                )
                self.create_subscription(
                    OpticalFlowRad,
                    "/mavros/px4flow/raw/optical_flow_rad",
                    self._flow_cb,
                    qos_profile_sensor_data,
                    callback_group=self._cb_group,
                )
                self._arm_cli = self.create_client(
                    CommandBool, "/mavros/cmd/arming", callback_group=self._cb_group
                )
                self._mode_cli = self.create_client(
                    SetMode, "/mavros/set_mode", callback_group=self._cb_group
                )
                self._tol_cli = self.create_client(
                    CommandTOL, "/mavros/cmd/takeoff", callback_group=self._cb_group
                )
                self._land_cli = self.create_client(
                    CommandTOL, "/mavros/cmd/land", callback_group=self._cb_group
                )
                self._stream_cli = self.create_client(
                    StreamRate, "/mavros/set_stream_rate", callback_group=self._cb_group
                )

            self.create_subscription(
                BatteryState,
                "/mavros/battery",
                self._battery_cb,
                qos_profile_sensor_data,
                callback_group=self._cb_group,
            )
            self.create_subscription(
                Range,
                "/mavros/rangefinder/rangefinder",
                self._range_cb,
                qos_profile_sensor_data,
                callback_group=self._cb_group,
            )
            self.create_subscription(
                PoseStamped,
                "/mavros/local_position/pose",
                self._local_pose_cb,
                qos_profile_sensor_data,
                callback_group=self._cb_group,
            )

        self.create_timer(
            1.0 / max(self._rate_hz, 1.0), self._control_tick, callback_group=self._cb_group
        )
        self.create_timer(0.5, self._publish_status_and_health, callback_group=self._cb_group)

    def _bridge_now_sec(self) -> float:
        """Return ROS sim time (s) when use_sim_time is active, else monotonic wall time."""
        if getattr(self, "_use_sim_clock", False):
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _nav_cmd_cb(self, msg: Twist) -> None:
        now_s = MavrosBridgeNode._bridge_now_sec(self)
        sanitized, clamped, reason = _validate_and_clamp_cmd_vel(
            msg, self._max_vx, self._max_vy, self._max_vz, self._max_wz
        )
        if sanitized is None:
            if (
                self._last_cmd_warn_monotonic is None
                or now_s - self._last_cmd_warn_monotonic >= 2.0
            ):
                self.get_logger().warning(f"Rejected invalid /nidar/nav/cmd_vel: {reason}")
                self._last_cmd_warn_monotonic = now_s
            return
        if clamped and (
            self._last_cmd_warn_monotonic is None
            or now_s - self._last_cmd_warn_monotonic >= 2.0
        ):
            self.get_logger().warning("Clamped /nidar/nav/cmd_vel to flight bridge limits")
            self._last_cmd_warn_monotonic = now_s
        with self._state_lock:
            self._last_cmd_vel = sanitized
            self._last_cmd_time = now_s

    def _vision_pose_cb(self, msg: PoseStamped) -> None:
        self._vision_pose_pub.publish(msg)

    def _mav_state_cb(self, msg) -> None:
        was_guided_armed = self._armed and self._mode == "GUIDED"
        self._connected = bool(msg.connected)
        if not self._connected:
            self._stream_rate_configured = False
            if was_guided_armed:
                self._guided_session_started_at = None
            return

        self._armed = bool(msg.armed)
        self._mode = str(msg.mode)
        self._last_mavros_time = self.get_clock().now()
        self._last_mavros_monotonic = MavrosBridgeNode._bridge_now_sec(self)
        self._heartbeat_fault_reported = False
        is_guided_armed = self._armed and self._mode == "GUIDED"
        if is_guided_armed and (
            not was_guided_armed or self._guided_session_started_at is None
        ):
            self._guided_session_started_at = self._last_mavros_monotonic
            with self._state_lock:
                self._last_cmd_time = None
                self._last_cmd_vel = Twist()
        elif not is_guided_armed:
            self._guided_session_started_at = None
            self._takeoff_in_progress = False
            self._takeoff_deadline = None
        if not self._armed:
            self._reset_stale_setpoint_failsafe()
            self._rangefinder_fault_reported = False

    def _battery_cb(self, msg: BatteryState) -> None:
        self._last_battery_monotonic = MavrosBridgeNode._bridge_now_sec(self)
        voltage = float(msg.voltage)
        percentage = float(msg.percentage)
        if not math.isfinite(voltage) or voltage <= 0.1:
            self._battery_measurement_valid = False
            return

        self._batt_voltage = voltage
        if math.isfinite(percentage) and 0.0 <= percentage <= 1.0:
            self._batt_percent = float(percentage * 100.0)
        elif math.isfinite(percentage) and percentage > 1.0:
            self._batt_percent = min(100.0, percentage)
        else:
            self._batt_percent = estimate_6s_lipo_percent(self._batt_voltage)
        self._battery_measurement_valid = math.isfinite(self._batt_percent)

    def _range_cb(self, msg: Range) -> None:
        if _valid_range_measurement(
            msg.header.frame_id,
            self._rangefinder_frame_id,
            msg.range,
            msg.min_range,
            msg.max_range,
        ):
            self._range_distance_m = float(msg.range)
            self._altitude_m = self._range_distance_m
            if self._orientation_is_fresh() and self._downward_alignment is not None:
                self._altitude_m *= self._downward_alignment
            self._last_range_time = msg.header.stamp
            self._last_range_monotonic = MavrosBridgeNode._bridge_now_sec(self)
            self._rangefinder_sequence += 1
            self._rangefinder_fault_reported = False

    def _flow_cb(self, msg) -> None:
        if (
            msg.integration_time_us <= 0
            or not math.isfinite(msg.integrated_x)
            or not math.isfinite(msg.integrated_y)
        ):
            return
        self._last_flow_time = msg.header.stamp
        self._last_flow_monotonic = MavrosBridgeNode._bridge_now_sec(self)

    def _local_pose_cb(self, msg: PoseStamped) -> None:
        orientation = msg.pose.orientation
        now_s = MavrosBridgeNode._bridge_now_sec(self)
        alignment = _downward_ray_alignment(
            orientation.x, orientation.y, orientation.z, orientation.w
        )
        yaw = _yaw_from_quaternion(
            orientation.x, orientation.y, orientation.z, orientation.w
        )
        with self._state_lock:
            self._downward_alignment = alignment
            if alignment is not None and yaw is not None:
                self._current_yaw = yaw
                self._last_pose_orientation_monotonic = now_s
                self._yaw_fault_reported = False
            else:
                self._current_yaw = None

        if self._last_range_time is None:
            z_val = float(msg.pose.position.z)
            if math.isfinite(z_val):
                self._altitude_m = z_val
        elif alignment is not None:
            self._altitude_m = self._range_distance_m * alignment

    def _yaw_is_fresh(self, now_sec: Optional[float] = None) -> bool:
        now = MavrosBridgeNode._bridge_now_sec(self) if now_sec is None else now_sec
        if self._mock_mode:
            return math.isfinite(self._mock_yaw)
        with self._state_lock:
            current_yaw = self._current_yaw
            last_pose_monotonic = self._last_pose_orientation_monotonic
        return _yaw_is_fresh(current_yaw, last_pose_monotonic, now, self._pose_timeout)

    def _orientation_is_fresh(self, now_sec: Optional[float] = None) -> bool:
        now = MavrosBridgeNode._bridge_now_sec(self) if now_sec is None else now_sec
        if self._last_pose_orientation_monotonic is None:
            return False
        age_sec = now - self._last_pose_orientation_monotonic
        return (
            math.isfinite(age_sec)
            and 0.0 <= age_sec < self._rangefinder_timeout
            and self._downward_alignment is not None
        )

    def _rangefinder_altitude_is_valid(self, now_sec: Optional[float] = None) -> bool:
        now = MavrosBridgeNode._bridge_now_sec(self) if now_sec is None else now_sec
        if (
            not self._rangefinder_vertical_altitude_valid
            or self._last_range_monotonic is None
            or not self._orientation_is_fresh(now)
            or self._downward_alignment is None
            or self._downward_alignment < self._rangefinder_min_alignment
        ):
            return False
        age_sec = now - self._last_range_monotonic
        return (
            math.isfinite(age_sec)
            and 0.0 <= age_sec < self._rangefinder_timeout
            and math.isfinite(self._altitude_m)
        )

    def _battery_is_fresh(self, now_sec: Optional[float] = None) -> bool:
        now = MavrosBridgeNode._bridge_now_sec(self) if now_sec is None else now_sec
        if not self._battery_measurement_valid or self._last_battery_monotonic is None:
            return False
        age_sec = now - self._last_battery_monotonic
        return (
            math.isfinite(age_sec)
            and 0.0 <= age_sec < self._battery_timeout
            and math.isfinite(self._batt_voltage)
            and self._batt_voltage > 0.1
        )

    def _battery_is_sufficient_for_takeoff(self, now_sec: Optional[float] = None) -> bool:
        return (
            self._battery_is_fresh(now_sec)
            and self._batt_voltage >= self._warn_v
            and self._batt_percent >= self._warn_pct
        )

    def _fcu_connected(self) -> bool:
        return (
            self._mock_mode
            or (
                self._connected
                and _heartbeat_is_fresh(
                    self._last_mavros_monotonic, MavrosBridgeNode._bridge_now_sec(self), self._hb_timeout
                )
            )
        )

    def _ensure_fcu_stream_rate(self) -> None:
        """Request ArduPilot telemetry streams automatically once MAVROS connects."""
        stream_cli = getattr(self, "_stream_cli", None)
        if (
            self._mock_mode
            or not HAS_MAVROS_MSGS
            or stream_cli is None
            or not self._fcu_connected()
        ):
            return
        now_wall = time.monotonic()
        if getattr(self, "_stream_rate_inflight", False):
            started_at = getattr(self, "_stream_rate_requested_at", 0.0)
            if now_wall - started_at < 5.0:
                return
            self._stream_rate_inflight = False
        if getattr(self, "_stream_rate_configured", False):
            if self._battery_is_fresh() and self._yaw_is_fresh():
                return
            last_req = getattr(self, "_stream_rate_requested_at", 0.0)
            if now_wall - last_req < 3.0:
                return
            self._stream_rate_configured = False
        if not stream_cli.service_is_ready():
            return
        req = StreamRate.Request()
        req.stream_id = 0
        req.message_rate = max(1, int(getattr(self, "_fcu_stream_rate_hz", 20)))
        req.on_off = True
        try:
            future = stream_cli.call_async(req)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"Could not request FCU MAVLink stream rate: {exc}")
            return
        self._stream_rate_inflight = True
        self._stream_rate_requested_at = now_wall
        future.add_done_callback(self._on_stream_rate_response)

    def _on_stream_rate_response(self, future) -> None:
        self._stream_rate_inflight = False
        try:
            future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"FCU MAVLink stream rate request failed: {exc}")
            return
        self._stream_rate_configured = True
        self.get_logger().info(
            f"Requested ArduPilot MAVLink telemetry streams at {getattr(self, '_fcu_stream_rate_hz', 20)} Hz."
        )

    def _call_sync(self, client, req, deadline: float, stage: str) -> Tuple[Optional[object], str]:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return None, f"{stage} timed out before service call"
        try:
            service_ready = client is not None and client.wait_for_service(timeout_sec=remaining)
        except Exception as exc:  # noqa: BLE001
            return None, f"{stage} service check failed: {exc}"
        if not service_ready:
            return None, f"{stage} service unavailable before timeout"

        try:
            future = client.call_async(req)
        except Exception as exc:  # noqa: BLE001
            return None, f"{stage} could not be sent: {exc}"
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            return None, f"{stage} response timed out"
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            return None, f"{stage} failed: {exc}"
        if response is None:
            return None, f"{stage} returned no response"
        return response, ""

    def _wait_for_fcu_state(self, predicate, deadline: float, stage: str) -> Tuple[bool, str]:
        while rclpy.ok():
            if not self._fcu_connected():
                return False, f"FCU heartbeat lost while waiting for {stage}"
            if predicate():
                return True, ""
            if time.monotonic() >= deadline:
                return False, f"Timed out waiting for FCU {stage}"
            time.sleep(0.02)
        return False, f"ROS shutdown while waiting for FCU {stage}"

    def _set_mode_and_confirm(self, mode: str, deadline: float) -> Tuple[bool, str]:
        if not self._fcu_connected():
            return False, "FCU heartbeat unavailable"
        if self._mode == mode:
            return True, ""
        if mode == "LAND" and self._mode == "RTL":
            return False, "FCU RTL mode is active; preserving FCU failsafe behavior"

        if mode == "LAND" and self._last_failsafe_land_attempt is not None:
            retry_at = self._last_failsafe_land_attempt + 1.0
            if retry_at > time.monotonic():
                confirmed, error = self._wait_for_fcu_state(
                    lambda: self._mode == mode,
                    min(deadline, retry_at),
                    f"{mode} mode after pending failsafe request",
                )
                if confirmed:
                    return True, ""
                if time.monotonic() >= deadline:
                    return False, error

        last_error = f"FCU did not confirm {mode} mode"
        for attempt in range(3):
            if time.monotonic() >= deadline:
                break
            if not self._fcu_connected():
                return False, "FCU heartbeat lost during mode transition"
            request = SetMode.Request()
            request.custom_mode = mode
            attempt_deadline = min(deadline, time.monotonic() + 1.0)
            response, error = self._call_sync(
                self._mode_cli, request, attempt_deadline, f"{mode} mode request"
            )
            if response is None:
                last_error = error
            elif not response.mode_sent:
                last_error = f"FCU rejected {mode} mode request"
            else:
                confirmed, state_error = self._wait_for_fcu_state(
                    lambda: self._mode == mode,
                    min(deadline, time.monotonic() + 1.0),
                    f"{mode} mode",
                )
                if confirmed:
                    return True, ""
                last_error = state_error
            if attempt < 2 and time.monotonic() < deadline:
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        return False, last_error

    def _takeoff_sequence(self, req: ArmAndTakeoff.Request, res: ArmAndTakeoff.Response):
        timeout_sec = float(req.timeout_sec)
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            res.success = False
            res.message = "Takeoff timeout_sec must be greater than zero"
            return res

        requested_alt = float(req.target_altitude_m)
        if not math.isfinite(requested_alt) or requested_alt <= 0.0:
            res.success = False
            res.message = "Takeoff target_altitude_m must be a positive finite value"
            return res

        deadline = time.monotonic() + timeout_sec
        alt = max(0.4, requested_alt)
        if self._mock_mode:
            self._armed = True
            self._mode = "GUIDED"
            self._reset_stale_setpoint_failsafe()
            self._mock_landing = False
            self._mock_target_z = alt
            self._takeoff_in_progress = True
            self._takeoff_target_alt = alt
            self._takeoff_deadline = MavrosBridgeNode._bridge_now_sec(self) + timeout_sec
            res.success = True
            res.message = (
                f"Mock takeoff initiated to {alt:.2f} m; monitor flight telemetry for completion"
            )
            self.get_logger().info(res.message)
            return res

        if not HAS_MAVROS_MSGS or not self._fcu_connected():
            res.success = False
            res.message = "Takeoff rejected: FCU heartbeat unavailable"
            return res

        if not self._battery_is_sufficient_for_takeoff():
            res.success = False
            res.message = (
                "Takeoff rejected: battery telemetry is stale or below the takeoff reserve"
            )
            return res
        if not self._rangefinder_altitude_is_valid():
            res.success = False
            res.message = (
                "Takeoff rejected: validated vertical rangefinder altitude is unavailable"
            )
            return res

        mode_ok, error = self._set_mode_and_confirm("GUIDED", deadline)
        if not mode_ok:
            res.success = False
            res.message = f"Takeoff failed during GUIDED mode verification: {error}"
            return res

        arm_request = CommandBool.Request()
        arm_request.value = True
        arm_response, error = self._call_sync(
            self._arm_cli, arm_request, deadline, "Arming request"
        )
        if arm_response is None or not arm_response.success:
            if self._armed:
                self._request_stale_setpoint_land()
            res.success = False
            res.message = error or "FCU rejected arming request"
            return res

        armed, error = self._wait_for_fcu_state(
            lambda: self._armed and self._mode == "GUIDED",
            deadline,
            "armed state in GUIDED mode",
        )
        if not armed:
            if self._armed:
                self._request_stale_setpoint_land()
            res.success = False
            res.message = f"Takeoff failed during arming verification: {error}"
            return res

        self._takeoff_in_progress = True
        self._takeoff_target_alt = alt
        self._takeoff_deadline = MavrosBridgeNode._bridge_now_sec(self) + timeout_sec
        takeoff_request = CommandTOL.Request()
        takeoff_request.altitude = alt
        takeoff_response, error = self._call_sync(
            self._tol_cli, takeoff_request, deadline, "Takeoff command"
        )
        if takeoff_response is None or not takeoff_response.success:
            self._takeoff_in_progress = False
            self._takeoff_deadline = None
            self._request_stale_setpoint_land()
            res.success = False
            res.message = error or "FCU rejected takeoff command"
            return res
        if not self._fcu_connected() or not self._armed or self._mode != "GUIDED":
            self._takeoff_in_progress = False
            self._takeoff_deadline = None
            self._request_stale_setpoint_land()
            res.success = False
            res.message = (
                "Takeoff command was accepted but FCU state was interrupted before "
                "the response; safe LAND requested"
            )
            return res

        res.success = True
        res.message = (
            f"Takeoff command accepted at {alt:.2f} m target; "
            "mission manager must verify altitude progress from telemetry"
        )
        return res

    def _takeoff_srv(self, req: ArmAndTakeoff.Request, res: ArmAndTakeoff.Response):
        if not self._command_lock.acquire(blocking=False):
            res.success = False
            res.message = "Another flight command is in progress"
            return res
        try:
            return self._takeoff_sequence(req, res)
        finally:
            self._command_lock.release()

    def _land_rtl_srv(self, req: LandOrRtl.Request, res: LandOrRtl.Response):
        if not self._command_lock.acquire(blocking=False):
            res.success = False
            res.message = "Another flight command is in progress"
            return res
        try:
            timeout_sec = float(req.timeout_sec)
            if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
                res.success = False
                res.message = "Landing timeout_sec must be greater than zero"
                return res
            if req.command not in (
                LandOrRtl.Request.LAND_IN_PLACE,
                LandOrRtl.Request.RETURN_TO_HOME_AND_LAND,
            ):
                res.success = False
                res.message = f"Unknown landing command {req.command}"
                return res

            mode = (
                "RTL"
                if req.command == LandOrRtl.Request.RETURN_TO_HOME_AND_LAND
                else "LAND"
            )
            if self._mock_mode:
                if self._mode != mode:
                    self._mock_landing = True
                    self._mock_target_z = 0.0
                    self._mode = mode
                res.success = True
                res.message = (
                    f"Mock {mode} mode confirmed; mission manager must verify landing telemetry"
                )
                return res

            if not HAS_MAVROS_MSGS or not self._fcu_connected():
                res.success = False
                res.message = "Landing request rejected: FCU heartbeat unavailable"
                return res

            deadline = time.monotonic() + timeout_sec
            mode_ok, error = self._set_mode_and_confirm(mode, deadline)
            res.success = mode_ok
            res.message = (
                f"FCU confirmed {mode} mode; landing completion requires telemetry"
                if mode_ok
                else f"Failed to confirm {mode} mode: {error}"
            )
            return res
        finally:
            self._command_lock.release()

    def _activate_stale_setpoint_failsafe(self) -> None:
        if self._velocity_failsafe_active:
            return
        self._velocity_failsafe_active = True
        self._failsafe_land_attempts = 0
        self._failsafe_land_deadline = time.monotonic() + self._failsafe_land_timeout
        self._failsafe_land_inflight = False
        self._failsafe_land_fault = ""
        self._failsafe_land_fault_reported = False

    def _reset_stale_setpoint_failsafe(self) -> None:
        self._velocity_failsafe_active = False
        self._failsafe_land_attempts = 0
        self._failsafe_land_deadline = None
        self._failsafe_land_inflight = False
        self._failsafe_land_fault = ""
        self._failsafe_land_fault_reported = False
        self._last_failsafe_land_attempt = None

    def _report_stale_setpoint_failsafe_fault(self, reason: str) -> None:
        if not self._failsafe_land_fault:
            self._failsafe_land_fault = reason
        if not self._failsafe_land_fault_reported:
            self.get_logger().error(self._failsafe_land_fault)
            self._failsafe_land_fault_reported = True

    def _request_stale_setpoint_land(self) -> None:
        self._activate_stale_setpoint_failsafe()
        if self._mock_mode:
            self._mock_landing = True
            self._mock_target_z = 0.0
            self._mode = "LAND"
            self.get_logger().error("Mock stale-setpoint failsafe: initiating LAND.")
            return

        if self._mode in ("LAND", "RTL"):
            return

        now_s = time.monotonic()
        if not _stale_land_retry_allowed(
            self._failsafe_land_attempts,
            self._failsafe_land_max_attempts,
            self._failsafe_land_deadline,
            now_s,
        ):
            self._report_stale_setpoint_failsafe_fault(
                self._failsafe_land_fault
                or "Stale-setpoint LAND was not confirmed within the bounded retry policy"
            )
            return

        if self._failsafe_land_inflight:
            return
        if (
            self._last_failsafe_land_attempt is not None
            and now_s - self._last_failsafe_land_attempt < 1.0
        ):
            return

        if not HAS_MAVROS_MSGS or not self._fcu_connected():
            self._last_failsafe_land_attempt = now_s
            return
        if not self._mode_cli.service_is_ready():
            self._last_failsafe_land_attempt = now_s
            return

        request = SetMode.Request()
        request.custom_mode = "LAND"
        try:
            future = self._mode_cli.call_async(request)
        except Exception as exc:  # noqa: BLE001
            self._last_failsafe_land_attempt = now_s
            self.get_logger().error(f"Stale-setpoint LAND request could not be sent: {exc}")
            return
        self._last_failsafe_land_attempt = now_s
        self._failsafe_land_attempts += 1
        self._failsafe_land_inflight = True
        future.add_done_callback(self._on_stale_setpoint_land_response)

    def _on_stale_setpoint_land_response(self, future) -> None:
        self._failsafe_land_inflight = False
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Stale-setpoint LAND request failed: {exc}")
            return
        if not response.mode_sent:
            self.get_logger().error("ArduPilot rejected the stale-setpoint LAND request.")
            return
        self.get_logger().warning(
            "ArduPilot accepted stale-setpoint LAND request; awaiting mode confirmation."
        )

    def _control_tick(self) -> None:
        cmd = Twist()
        now_s = MavrosBridgeNode._bridge_now_sec(self)
        if self._armed and self._mode == "GUIDED":
            if self._guided_session_started_at is None:
                self._guided_session_started_at = now_s
                with self._state_lock:
                    self._last_cmd_time = None
                    self._last_cmd_vel = Twist()
        else:
            self._guided_session_started_at = None

        with self._state_lock:
            last_cmd_time = self._last_cmd_time
            last_cmd_vel = self._last_cmd_vel
            current_yaw = self._current_yaw
            last_pose_monotonic = self._last_pose_orientation_monotonic

        takeoff_alt_now = self._mock_z if self._mock_mode else self._altitude_m
        takeoff_climbing = _takeoff_climb_active(
            self._takeoff_in_progress,
            self._armed,
            self._mode,
            takeoff_alt_now,
            self._takeoff_target_alt,
            self._takeoff_deadline,
            now_s,
            last_cmd_time,
        )
        if self._takeoff_in_progress and not takeoff_climbing:
            self._takeoff_in_progress = False
            self._takeoff_deadline = None
            if self._armed and self._mode == "GUIDED":
                # Start navigation command startup grace once takeoff climb completes.
                self._guided_session_started_at = now_s

        if last_cmd_time is not None:
            cmd_age_sec = now_s - last_cmd_time
            if not _is_setpoint_stale(cmd_age_sec, self._cmd_timeout):
                cmd = last_cmd_vel

        if not self._mock_mode:
            if not self._armed:
                return
            if not self._fcu_connected():
                self._activate_stale_setpoint_failsafe()
                if not self._heartbeat_fault_reported:
                    self.get_logger().error(
                        f"FCU heartbeat lost while armed in {self._mode}; stopping ROS velocity "
                        "setpoints and relying on ArduPilot failsafes."
                    )
                    self._heartbeat_fault_reported = True
                if (
                    self._mode == "GUIDED"
                    and self._failsafe_land_deadline is not None
                    and now_s >= self._failsafe_land_deadline
                ):
                    self._report_stale_setpoint_failsafe_fault(
                        "FCU heartbeat remained unavailable after stale-setpoint failsafe; "
                        "ROS cannot confirm LAND and ArduPilot failsafes must act"
                    )
                return
            if self._velocity_failsafe_active and self._mode in ("LAND", "RTL"):
                self._failsafe_land_inflight = False
                self._failsafe_land_fault = ""
                self._failsafe_land_fault_reported = False
            if takeoff_climbing:
                # Let ArduPilot CommandTOL complete ascent without zero-velocity interruption.
                return
            stale_command = self._mode == "GUIDED" and _navigation_command_is_stale(
                last_cmd_time,
                self._guided_session_started_at,
                now_s,
                self._cmd_timeout,
                self._cmd_startup_grace,
            )
            if stale_command:
                self._activate_stale_setpoint_failsafe()
            if self._velocity_failsafe_active:
                if self._mode == "GUIDED":
                    self._request_stale_setpoint_land()
                return

            yaw_valid = _yaw_is_fresh(
                current_yaw, last_pose_monotonic, now_s, self._pose_timeout
            )
            if self._mode == "GUIDED" and not yaw_valid:
                if not self._yaw_fault_reported:
                    self.get_logger().error(
                        "Vehicle yaw from /mavros/local_position/pose is unavailable or stale; "
                        "blocking body-to-ENU velocity conversion."
                    )
                    self._yaw_fault_reported = True
                pose_lost_mid_flight = last_pose_monotonic is not None
                grace_expired = (
                    self._guided_session_started_at is not None
                    and now_s - self._guided_session_started_at > self._cmd_startup_grace
                )
                if pose_lost_mid_flight or grace_expired:
                    self._activate_stale_setpoint_failsafe()
                    self._request_stale_setpoint_land()
                return

            if (
                self._mode == "GUIDED"
                and self._rangefinder_vertical_altitude_valid
                and _sensor_went_stale(
                    self._last_range_monotonic, now_s, self._rangefinder_timeout
                )
            ):
                if not getattr(self, "_rangefinder_fault_reported", False):
                    self.get_logger().error(
                        "Rangefinder /mavros/rangefinder/rangefinder went stale in flight; "
                        "blocking velocity commands and requesting LAND."
                    )
                    self._rangefinder_fault_reported = True
                self._activate_stale_setpoint_failsafe()
                self._request_stale_setpoint_land()
                return

            if not _should_publish_velocity(
                self._armed,
                self._mode,
                self._fcu_connected(),
                stale_command,
                self._velocity_failsafe_active,
                yaw_valid,
            ):
                return
            enu_cmd = _body_twist_to_enu_twist(cmd, current_yaw)
            self._mav_cmd_vel_pub.publish(enu_cmd)
            return

        stale_command = (
            not takeoff_climbing
            and self._armed
            and self._mode == "GUIDED"
            and _navigation_command_is_stale(
                last_cmd_time,
                self._guided_session_started_at,
                now_s,
                self._cmd_timeout,
                self._cmd_startup_grace,
            )
        )
        if stale_command:
            self._activate_stale_setpoint_failsafe()
        if (
            not self._armed
            or self._mode != "GUIDED"
            or (self._velocity_failsafe_active and self._armed and self._mode == "GUIDED")
        ):
            if self._velocity_failsafe_active and self._armed and self._mode == "GUIDED":
                self._request_stale_setpoint_land()
            cmd = Twist()

        now = self.get_clock().now()
        dt = 1.0 / max(self._rate_hz, 1.0)
        if self._armed:
            vx_enu, vy_enu = _body_to_enu_velocity(cmd.linear.x, cmd.linear.y, self._mock_yaw)
            self._mock_x += vx_enu * dt
            self._mock_y += vy_enu * dt
            self._mock_yaw = math.atan2(
                math.sin(self._mock_yaw + cmd.angular.z * dt),
                math.cos(self._mock_yaw + cmd.angular.z * dt),
            )
            if self._mock_landing:
                self._mock_z = max(0.0, self._mock_z - 0.35 * dt)
                if self._mock_z <= 0.02:
                    self._mock_z = 0.0
                    self._armed = False
                    self._mock_landing = False
                    self._reset_stale_setpoint_failsafe()
            else:
                z_err = self._mock_target_z - self._mock_z
                vz = max(-0.5, min(0.5, z_err * 1.5 + cmd.linear.z))
                self._mock_z = max(0.0, self._mock_z + vz * dt)

            self._batt_voltage = max(19.5, self._batt_voltage - 0.002 * dt)
            self._batt_percent = estimate_6s_lipo_percent(self._batt_voltage)

        self._altitude_m = self._mock_z
        self._range_distance_m = float(max(0.08, self._mock_z))
        self._downward_alignment = 1.0
        self._current_yaw = self._mock_yaw
        now_now_sec = MavrosBridgeNode._bridge_now_sec(self)
        self._last_pose_orientation_monotonic = now_now_sec
        self._last_mavros_time = now
        self._last_mavros_monotonic = now_now_sec
        self._last_flow_time = now
        self._last_flow_monotonic = now_now_sec
        self._last_range_time = now.to_msg()
        self._last_range_monotonic = now_now_sec
        self._rangefinder_sequence += 1
        self._last_battery_monotonic = now_now_sec
        self._battery_measurement_valid = True
        self._publish_mock_sensors(now.to_msg(), cmd, dt)

    def _publish_mock_sensors(self, stamp, cmd: Twist, dt: float) -> None:
        qx, qy, qz, qw = _quat_from_yaw(self._mock_yaw)
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = "map"
        pose.pose.position.x = self._mock_x
        pose.pose.position.y = self._mock_y
        pose.pose.position.z = self._mock_z
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self._mock_pose_pub.publish(pose)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        imu.orientation = pose.pose.orientation
        imu.angular_velocity.z = cmd.angular.z
        imu.linear_acceleration.z = 9.81
        self._mock_imu_pub.publish(imu)

        rng = Range()
        rng.header.stamp = stamp
        rng.header.frame_id = "flow_rangefinder_link"
        rng.radiation_type = Range.INFRARED
        rng.min_range = 0.08
        rng.max_range = 2.0
        rng.range = float(max(0.08, self._mock_z))
        self._mock_range_pub.publish(rng)

        if self._mock_flow_pub is not None:
            flow = OpticalFlowRad()
            flow.header.stamp = stamp
            flow.header.frame_id = "flow_rangefinder_link"
            flow.integration_time_us = int(dt * 1e6)
            flow.distance = float(max(0.08, self._mock_z))
            flow.integrated_x = float((cmd.linear.x * dt) / max(flow.distance, 0.2))
            flow.integrated_y = float((cmd.linear.y * dt) / max(flow.distance, 0.2))
            flow.quality = 220
            self._mock_flow_pub.publish(flow)

    def _publish_status_and_health(self) -> None:
        now = self.get_clock().now()
        stamp = now.to_msg()
        now_monotonic = MavrosBridgeNode._bridge_now_sec(self)

        connected_now = self._fcu_connected()
        if getattr(self, "_stream_cli", None) is not None:
            MavrosBridgeNode._ensure_fcu_stream_rate(self)

        flow_ok = (
            self._last_flow_monotonic is not None
            and 0.0 <= now_monotonic - self._last_flow_monotonic < self._flow_timeout
        )
        range_ok = (
            self._last_range_monotonic is not None
            and 0.0 <= now_monotonic - self._last_range_monotonic
            < self._rangefinder_timeout
        )
        range_age = (
            now_monotonic - self._last_range_monotonic
            if self._last_range_monotonic is not None
            else -1.0
        )
        battery_age = (
            now_monotonic - self._last_battery_monotonic
            if self._last_battery_monotonic is not None
            else -1.0
        )
        battery_ok = (
            self._battery_measurement_valid
            and self._last_battery_monotonic is not None
            and 0.0 <= battery_age < self._battery_timeout
        )
        altitude_valid = range_ok and self._rangefinder_altitude_is_valid(now_monotonic)
        altitude_m = self._altitude_m
        if altitude_valid and self._downward_alignment is not None:
            altitude_m = self._range_distance_m * self._downward_alignment

        fs = FlightState()
        fs.header.stamp = stamp
        fs.header.frame_id = "base_link"
        fs.connected = connected_now
        fs.armed = self._armed
        fs.mode = self._mode
        fs.battery_voltage = float(self._batt_voltage)
        fs.battery_percentage = float(self._batt_percent)
        fs.altitude_m = float(altitude_m)
        fs.radio_ok = False
        fs.ekf_ok = False
        fs.radio_health_known = False
        fs.ekf_health_known = False
        fs.optical_flow_ok = flow_ok
        fs.rangefinder_ok = range_ok
        fs.altitude_valid = altitude_valid and math.isfinite(altitude_m)
        if self._last_range_time is not None:
            fs.rangefinder_stamp = self._last_range_time
        fs.rangefinder_sequence = self._rangefinder_sequence
        fs.rangefinder_age_sec = float(range_age)
        fs.battery_valid = battery_ok
        fs.battery_age_sec = float(battery_age)
        self._status_pub.publish(fs)

        yaw_ok = self._yaw_is_fresh(now_monotonic)
        ph = ComponentHealth()
        ph.component_name = "pixhawk"
        ph.stamp = stamp
        if connected_now:
            ph.status = ComponentHealth.OK
            ph.detail = (
                f"ArduPilot connected (mode={self._mode}, flow={flow_ok}, rng={range_ok}, "
                f"yaw={yaw_ok}); radio and EKF health are unavailable"
            )
        else:
            ph.status = ComponentHealth.ERROR
            ph.detail = "Waiting for Pixhawk MAVROS2 heartbeat"
        if self._failsafe_land_fault:
            ph.status = ComponentHealth.ERROR
            ph.detail = self._failsafe_land_fault
        self._pixhawk_health_pub.publish(ph)

        bh = ComponentHealth()
        bh.component_name = "battery"
        bh.stamp = stamp
        if not battery_ok:
            bh.status = ComponentHealth.UNKNOWN
            bh.detail = "6S LiPo telemetry unavailable or stale"
        elif self._batt_voltage < self._crit_v or self._batt_percent < self._crit_pct:
            bh.status = ComponentHealth.ERROR
            bh.detail = f"CRITICAL 6S LiPo: {self._batt_voltage:.2f}V ({self._batt_percent:.0f}%)"
        elif self._batt_voltage < self._warn_v or self._batt_percent < self._warn_pct:
            bh.status = ComponentHealth.WARN
            bh.detail = f"LOW 6S LiPo: {self._batt_voltage:.2f}V ({self._batt_percent:.0f}%)"
        else:
            bh.status = ComponentHealth.OK
            bh.detail = f"6S LiPo nominal: {self._batt_voltage:.2f}V ({self._batt_percent:.0f}%)"
        self._battery_health_pub.publish(bh)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = MavrosBridgeNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
