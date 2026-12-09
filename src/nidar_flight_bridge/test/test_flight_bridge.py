"""Unit tests for nidar_flight_bridge 6S 10000mAh LiPo voltage estimation."""

import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from geometry_msgs.msg import PoseStamped, Twist
from nidar_interfaces.msg import ComponentHealth, FlightState
from nidar_interfaces.srv import ArmAndTakeoff
import pytest
from sensor_msgs.msg import BatteryState, Range
import yaml

import nidar_flight_bridge.mavros_bridge_node as bridge_module
from nidar_flight_bridge.mavros_bridge_node import (
    HAS_MAVROS_MSGS,
    MavrosBridgeNode,
    _body_to_enu_velocity,
    _body_twist_to_enu_twist,
    _downward_ray_alignment,
    _heartbeat_is_fresh,
    _is_setpoint_stale,
    _navigation_command_is_stale,
    _quat_from_yaw,
    _should_publish_velocity,
    _stale_land_retry_allowed,
    _takeoff_climb_active,
    _valid_range_measurement,
    _validate_and_clamp_cmd_vel,
    _yaw_from_quaternion,
    _yaw_is_fresh,
    estimate_6s_lipo_percent,
)


class _TakeoffHarness:
    def __init__(self, connected=True, arm_success=True, takeoff_response=None):
        self._mock_mode = False
        self._armed = False
        self._mode = "STABILIZE"
        self._arm_cli = "arm"
        self._tol_cli = "takeoff"
        self.connected = connected
        self.arm_success = arm_success
        self.takeoff_response = takeoff_response or (
            SimpleNamespace(success=True),
            "",
        )
        self.land_requested = False

    def _fcu_connected(self):
        return self.connected

    def _battery_is_sufficient_for_takeoff(self):
        return True

    def _rangefinder_altitude_is_valid(self):
        return True

    def _set_mode_and_confirm(self, mode, _deadline):
        if mode == "GUIDED":
            self._mode = "GUIDED"
            return True, ""
        return False, f"Unsupported test mode: {mode}"

    def _call_sync(self, client, _req, _deadline, _stage):
        if client == "arm":
            if self.arm_success:
                self._armed = True
            return SimpleNamespace(success=self.arm_success), ""
        return self.takeoff_response

    def _wait_for_fcu_state(self, predicate, _deadline, stage):
        confirmed = bool(predicate())
        return confirmed, "" if confirmed else f"Timed out waiting for FCU {stage}"

    def _request_stale_setpoint_land(self):
        self.land_requested = True


class _ModeHarness:
    def __init__(self, mode, responses, apply_mode=True):
        self._mode = mode
        self._mode_cli = object()
        self._last_failsafe_land_attempt = None
        self.responses = list(responses)
        self.apply_mode = apply_mode
        self.calls = 0

    def _fcu_connected(self):
        return True

    def _call_sync(self, _client, request, _deadline, _stage):
        self.calls += 1
        response = self.responses.pop(0)
        if response.mode_sent and self.apply_mode:
            self._mode = request.custom_mode
        return response, ""

    def _wait_for_fcu_state(self, predicate, _deadline, stage):
        confirmed = bool(predicate())
        return confirmed, "" if confirmed else f"Timed out waiting for FCU {stage}"


class _NeverCompletingFuture:
    def done(self):
        return False


class _ServiceClient:
    def __init__(self, available=True):
        self.available = available

    def wait_for_service(self, timeout_sec):
        return self.available

    def call_async(self, _request):
        return _NeverCompletingFuture()


class _AcceptedModeFuture:
    def result(self):
        return SimpleNamespace(mode_sent=True)

    def add_done_callback(self, callback):
        callback(self)


class _FailsafeModeClient:
    def __init__(self):
        self.calls = 0

    def service_is_ready(self):
        return True

    def call_async(self, _request):
        self.calls += 1
        return _AcceptedModeFuture()


class _FailsafeRequestHarness:
    def __init__(self):
        self._mock_mode = False
        self._mode = "GUIDED"
        self._velocity_failsafe_active = False
        self._failsafe_land_attempts = 0
        self._failsafe_land_max_attempts = 3
        self._failsafe_land_timeout = 10.0
        self._failsafe_land_deadline = None
        self._failsafe_land_inflight = False
        self._failsafe_land_fault = ""
        self._failsafe_land_fault_reported = False
        self._last_failsafe_land_attempt = None
        self._mode_cli = _FailsafeModeClient()
        self.errors = []

    def _activate_stale_setpoint_failsafe(self):
        if not self._velocity_failsafe_active:
            self._velocity_failsafe_active = True
            self._failsafe_land_deadline = time.monotonic() + self._failsafe_land_timeout

    def _fcu_connected(self):
        return True

    def _on_stale_setpoint_land_response(self, future):
        MavrosBridgeNode._on_stale_setpoint_land_response(self, future)

    def _report_stale_setpoint_failsafe_fault(self, reason):
        MavrosBridgeNode._report_stale_setpoint_failsafe_fault(self, reason)

    def get_logger(self):
        return SimpleNamespace(
            error=self.errors.append,
            warning=lambda _message: None,
        )


class _BatteryHarness:
    def __init__(self):
        self._battery_measurement_valid = True
        self._last_battery_monotonic = 10.0
        self._battery_timeout = 3.0
        self._batt_voltage = 23.0
        self._batt_percent = 50.0
        self._warn_v = 21.6
        self._warn_pct = 20.0

    def _battery_is_fresh(self, now_sec=None):
        return MavrosBridgeNode._battery_is_fresh(self, now_sec)


def test_6s_lipo_percent_bounds():
    assert estimate_6s_lipo_percent(25.2) == 100.0
    assert estimate_6s_lipo_percent(19.8) == 0.0
    assert abs(estimate_6s_lipo_percent(21.6) - 33.33) < 0.5
    assert abs(estimate_6s_lipo_percent(20.7) - 16.67) < 0.5


def test_setpoint_staleness_requires_received_command_and_exceeded_timeout():
    assert not _is_setpoint_stale(None, 0.5)
    assert not _is_setpoint_stale(0.5, 0.5)
    assert _is_setpoint_stale(0.51, 0.5)


def test_missing_first_command_uses_guided_startup_grace():
    assert not _navigation_command_is_stale(None, 10.0, 11.9, 0.5, 2.0)
    assert _navigation_command_is_stale(None, 10.0, 12.01, 0.5, 2.0)
    assert _navigation_command_is_stale(10.0, 10.0, 10.51, 0.5, 2.0)
    assert not _navigation_command_is_stale(None, None, 12.0, 0.5, 2.0)


def test_stale_land_retry_policy_has_attempt_and_deadline_bounds():
    assert _stale_land_retry_allowed(1, 3, 10.0, 9.0)
    assert not _stale_land_retry_allowed(3, 3, 10.0, 9.0)
    assert not _stale_land_retry_allowed(1, 3, 10.0, 10.0)


@pytest.mark.skipif(not HAS_MAVROS_MSGS, reason="mavros_msgs is required")
def test_stale_setpoint_land_requests_stop_after_bounded_attempts():
    harness = _FailsafeRequestHarness()

    for _ in range(3):
        MavrosBridgeNode._request_stale_setpoint_land(harness)
        harness._last_failsafe_land_attempt = time.monotonic() - 1.1
    MavrosBridgeNode._request_stale_setpoint_land(harness)

    assert harness._mode_cli.calls == 3
    assert harness._failsafe_land_attempts == 3
    assert "bounded retry policy" in harness._failsafe_land_fault


def test_velocity_is_not_published_during_watchdog_transition_or_heartbeat_loss():
    assert _should_publish_velocity(True, "GUIDED", True, False, False)
    assert not _should_publish_velocity(True, "GUIDED", True, True, False)
    assert not _should_publish_velocity(True, "GUIDED", True, False, True)
    assert not _should_publish_velocity(True, "GUIDED", False, False, False)
    assert not _should_publish_velocity(True, "LAND", True, False, False)


def test_landing_range_requires_expected_frame_and_valid_measurement():
    assert _valid_range_measurement(
        "flow_rangefinder_link", "flow_rangefinder_link", 0.08, 0.08, 2.0
    )
    assert not _valid_range_measurement("camera_link", "flow_rangefinder_link", 0.08, 0.08, 2.0)
    assert not _valid_range_measurement(
        "flow_rangefinder_link", "flow_rangefinder_link", 0.04, 0.08, 2.0
    )


def test_downward_range_projection_rejects_invalid_attitude():
    assert _downward_ray_alignment(0.0, 0.0, 0.0, 1.0) == 1.0
    tilted = _downward_ray_alignment(
        math.sin(math.radians(15.0)), 0.0, 0.0, math.cos(math.radians(15.0))
    )
    assert tilted is not None
    assert abs(tilted - math.cos(math.radians(30.0))) < 1e-6
    assert _downward_ray_alignment(0.0, 0.0, 0.0, 0.0) is None


def test_heartbeat_timeout_is_monotonic_and_missing_heartbeat_is_not_fresh():
    assert _heartbeat_is_fresh(10.0, 10.5, 1.0)
    assert not _heartbeat_is_fresh(None, 10.5, 1.0)
    assert not _heartbeat_is_fresh(9.0, 10.5, 1.0)
    assert not _heartbeat_is_fresh(11.0, 10.5, 1.0)


def test_battery_telemetry_freshness_and_takeoff_reserve_use_monotonic_age():
    harness = _BatteryHarness()

    assert MavrosBridgeNode._battery_is_fresh(harness, 12.9)
    assert MavrosBridgeNode._battery_is_sufficient_for_takeoff(harness, 12.9)
    assert not MavrosBridgeNode._battery_is_fresh(harness, 13.1)
    harness._batt_voltage = 21.0
    assert not MavrosBridgeNode._battery_is_sufficient_for_takeoff(harness, 12.9)


def test_takeoff_rejects_when_fcu_is_disconnected():
    harness = _TakeoffHarness(connected=False)
    request = ArmAndTakeoff.Request()
    request.target_altitude_m = 1.2
    request.timeout_sec = 2.0
    response = ArmAndTakeoff.Response()

    MavrosBridgeNode._takeoff_sequence(harness, request, response)

    assert not response.success
    assert "heartbeat" in response.message.lower()


@pytest.mark.skipif(not HAS_MAVROS_MSGS, reason="mavros_msgs is required")
def test_arm_rejection_is_reported():
    harness = _TakeoffHarness(arm_success=False)
    request = ArmAndTakeoff.Request()
    request.target_altitude_m = 1.2
    request.timeout_sec = 2.0
    response = ArmAndTakeoff.Response()

    MavrosBridgeNode._takeoff_sequence(harness, request, response)

    assert not response.success
    assert "arming" in response.message.lower()


@pytest.mark.skipif(not HAS_MAVROS_MSGS, reason="mavros_msgs is required")
def test_takeoff_timeout_requests_safe_landing():
    harness = _TakeoffHarness(
        takeoff_response=(None, "Takeoff command response timed out")
    )
    request = ArmAndTakeoff.Request()
    request.target_altitude_m = 1.2
    request.timeout_sec = 2.0
    response = ArmAndTakeoff.Response()

    MavrosBridgeNode._takeoff_sequence(harness, request, response)

    assert not response.success
    assert "timed out" in response.message.lower()
    assert harness.land_requested


@pytest.mark.skipif(not HAS_MAVROS_MSGS, reason="mavros_msgs is required")
def test_land_mode_request_retries_rejection_then_confirms_mode():
    harness = _ModeHarness(
        "GUIDED",
        [
            SimpleNamespace(mode_sent=False),
            SimpleNamespace(mode_sent=True),
        ],
    )

    success, message = MavrosBridgeNode._set_mode_and_confirm(
        harness, "LAND", time.monotonic() + 3.0
    )

    assert success
    assert not message
    assert harness.calls == 2
    assert harness._mode == "LAND"


def test_already_active_land_mode_needs_no_mode_service_call():
    harness = _ModeHarness("LAND", [])

    success, message = MavrosBridgeNode._set_mode_and_confirm(
        harness, "LAND", time.monotonic() + 1.0
    )

    assert success
    assert not message
    assert harness.calls == 0


def test_call_sync_reports_unavailable_service_and_stage_timeout(monkeypatch):
    monkeypatch.setattr(bridge_module.rclpy, "ok", lambda: True)
    _, unavailable = MavrosBridgeNode._call_sync(
        object(), _ServiceClient(available=False), object(), time.monotonic() + 0.1, "LAND mode"
    )
    _, timed_out = MavrosBridgeNode._call_sync(
        object(), _ServiceClient(), object(), time.monotonic() + 0.05, "takeoff"
    )

    assert "LAND mode service unavailable" in unavailable
    assert "takeoff response timed out" in timed_out


@pytest.mark.skipif(not HAS_MAVROS_MSGS, reason="mavros_msgs is required")
def test_land_mode_request_retry_count_is_bounded():
    harness = _ModeHarness(
        "GUIDED",
        [
            SimpleNamespace(mode_sent=False),
            SimpleNamespace(mode_sent=False),
            SimpleNamespace(mode_sent=False),
        ],
    )

    success, message = MavrosBridgeNode._set_mode_and_confirm(
        harness, "LAND", time.monotonic() + 3.0
    )

    assert not success
    assert "rejected" in message.lower()
    assert harness.calls == 3


@pytest.mark.skipif(not HAS_MAVROS_MSGS, reason="mavros_msgs is required")
def test_mode_service_acceptance_without_fcu_transition_is_not_success():
    harness = _ModeHarness(
        "GUIDED",
        [
            SimpleNamespace(mode_sent=True),
            SimpleNamespace(mode_sent=True),
            SimpleNamespace(mode_sent=True),
        ],
        apply_mode=False,
    )

    success, message = MavrosBridgeNode._set_mode_and_confirm(
        harness, "LAND", time.monotonic() + 3.0
    )

    assert not success
    assert "timed out waiting" in message.lower()
    assert harness.calls == 3


class _DummyPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _DummyClock:
    def now(self):
        return SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=0, nanosec=0))


class _ControlTickHarness:
    def __init__(self, mock_mode=False):
        self._mock_mode = mock_mode
        self._connected = True
        self._armed = True
        self._mode = "GUIDED"
        self._rate_hz = 20.0
        self._cmd_timeout = 0.5
        self._cmd_startup_grace = 2.0
        self._pose_timeout = 1.5
        self._hb_timeout = 2.5
        self._rangefinder_timeout = 1.5
        self._rangefinder_frame_id = "flow_rangefinder_link"
        self._rangefinder_vertical_altitude_valid = True
        self._rangefinder_min_alignment = math.cos(math.radians(20.0))
        self._flow_timeout = 1.5
        self._battery_timeout = 3.0
        self._warn_v = 21.6
        self._crit_v = 20.7
        self._warn_pct = 20.0
        self._crit_pct = 12.0
        self._max_vx = 0.60
        self._max_vy = 0.35
        self._max_vz = 0.30
        self._max_wz = 0.80
        self._last_cmd_vel = Twist()
        self._last_cmd_time = None
        self._last_cmd_warn_monotonic = None
        self._guided_session_started_at = time.monotonic()
        self._takeoff_in_progress = False
        self._takeoff_target_alt = 0.0
        self._takeoff_deadline = None
        self._last_mavros_monotonic = time.monotonic()
        self._last_pose_orientation_monotonic = time.monotonic() if mock_mode else None
        self._current_yaw = 0.0 if mock_mode else None
        self._downward_alignment = 1.0 if mock_mode else None
        self._last_range_time = None
        self._last_range_monotonic = None
        self._last_flow_time = None
        self._last_flow_monotonic = None
        self._rangefinder_sequence = 0
        self._range_distance_m = 0.0
        self._altitude_m = 0.0
        self._batt_voltage = 24.5
        self._batt_percent = 85.0
        self._battery_measurement_valid = True
        self._last_battery_monotonic = time.monotonic()
        self._velocity_failsafe_active = False
        self._failsafe_land_attempts = 0
        self._failsafe_land_max_attempts = 3
        self._failsafe_land_timeout = 6.0
        self._failsafe_land_deadline = None
        self._failsafe_land_inflight = False
        self._failsafe_land_fault = ""
        self._failsafe_land_fault_reported = False
        self._last_failsafe_land_attempt = None
        self._heartbeat_fault_reported = False
        self._yaw_fault_reported = False
        self._rangefinder_fault_reported = False
        self._state_lock = threading.Lock()
        self._mav_cmd_vel_pub = _DummyPublisher()
        self._status_pub = _DummyPublisher()
        self._pixhawk_health_pub = _DummyPublisher()
        self._battery_health_pub = _DummyPublisher()
        self._mock_pose_pub = _DummyPublisher()
        self._mock_imu_pub = _DummyPublisher()
        self._mock_range_pub = _DummyPublisher()
        self._mock_flow_pub = None
        self._mock_x = 0.0
        self._mock_y = 0.0
        self._mock_z = 1.2
        self._mock_yaw = 0.0
        self._mock_target_z = 1.2
        self._mock_landing = False
        self.land_requests = 0
        self.errors = []
        self.warnings = []

    def get_clock(self):
        return _DummyClock()

    def get_logger(self):
        return SimpleNamespace(
            error=self.errors.append,
            warning=self.warnings.append,
            info=lambda _msg: None,
        )

    def _fcu_connected(self):
        return MavrosBridgeNode._fcu_connected(self)

    def _orientation_is_fresh(self, now_sec=None):
        return MavrosBridgeNode._orientation_is_fresh(self, now_sec)

    def _rangefinder_altitude_is_valid(self, now_sec=None):
        return MavrosBridgeNode._rangefinder_altitude_is_valid(self, now_sec)

    def _yaw_is_fresh(self, now_sec=None):
        return MavrosBridgeNode._yaw_is_fresh(self, now_sec)

    def _activate_stale_setpoint_failsafe(self):
        MavrosBridgeNode._activate_stale_setpoint_failsafe(self)

    def _reset_stale_setpoint_failsafe(self):
        MavrosBridgeNode._reset_stale_setpoint_failsafe(self)

    def _report_stale_setpoint_failsafe_fault(self, reason):
        MavrosBridgeNode._report_stale_setpoint_failsafe_fault(self, reason)

    def _request_stale_setpoint_land(self):
        self.land_requests += 1
        self._activate_stale_setpoint_failsafe()

    def _publish_mock_sensors(self, stamp, cmd, dt):
        MavrosBridgeNode._publish_mock_sensors(self, stamp, cmd, dt)


def test_mavros_ardupilot_config_uses_local_ned_enu_frame():
    config_path = (
        Path(__file__).resolve().parents[2]
        / "nidar_bringup"
        / "config"
        / "mavros_ardupilot.yaml"
    )
    assert config_path.exists()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    params = config["mavros_node"]["ros__parameters"]
    assert params["local_position"]["frame_id"] == "map"
    assert params["setpoint_velocity"]["mav_frame"] == "LOCAL_NED"
    assert params["rangefinder"]["frame_id"] == "flow_rangefinder_link"
    assert params["px4flow"]["frame_id"] == "flow_rangefinder_link"


@pytest.mark.parametrize(
    "deg,expected_rad",
    [
        (0.0, 0.0),
        (90.0, math.pi / 2.0),
        (180.0, math.pi),
        (270.0, -math.pi / 2.0),
    ],
)
def test_yaw_from_quaternion_cardinal_angles(deg, expected_rad):
    qx, qy, qz, qw = _quat_from_yaw(math.radians(deg))
    yaw = _yaw_from_quaternion(qx, qy, qz, qw)
    assert yaw is not None
    assert abs(math.atan2(math.sin(yaw - expected_rad), math.cos(yaw - expected_rad))) < 1e-6

    # Non-unit quaternion must normalize cleanly.
    yaw_scaled = _yaw_from_quaternion(2.5 * qx, 2.5 * qy, 2.5 * qz, 2.5 * qw)
    assert yaw_scaled is not None
    assert abs(math.atan2(math.sin(yaw_scaled - expected_rad), math.cos(yaw_scaled - expected_rad))) < 1e-6


def test_yaw_from_quaternion_rejects_invalid_quaternions():
    assert _yaw_from_quaternion(0.0, 0.0, 0.0, 0.0) is None
    assert _yaw_from_quaternion(math.nan, 0.0, 0.0, 1.0) is None
    assert _yaw_from_quaternion(0.0, 0.0, math.inf, 1.0) is None


@pytest.mark.parametrize(
    "yaw_deg,vx_body,vy_body,expected_vx_enu,expected_vy_enu",
    [
        (0.0, 1.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0, 0.0, 1.0),
        (90.0, 1.0, 0.0, 0.0, 1.0),
        (90.0, 0.0, 1.0, -1.0, 0.0),
        (180.0, 1.0, 0.0, -1.0, 0.0),
        (180.0, 0.0, 1.0, 0.0, -1.0),
        (270.0, 1.0, 0.0, 0.0, -1.0),
        (270.0, 0.0, 1.0, 1.0, 0.0),
    ],
)
def test_body_to_enu_velocity_at_0_90_180_270_deg(
    yaw_deg, vx_body, vy_body, expected_vx_enu, expected_vy_enu
):
    vx_enu, vy_enu = _body_to_enu_velocity(vx_body, vy_body, math.radians(yaw_deg))
    assert vx_enu == pytest.approx(expected_vx_enu, abs=1e-6)
    assert vy_enu == pytest.approx(expected_vy_enu, abs=1e-6)


@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, 180.0, 270.0])
def test_simulation_and_real_flight_command_conventions_agree(yaw_deg):
    yaw_rad = math.radians(yaw_deg)
    cmd = Twist()
    cmd.linear.x = 0.50
    cmd.linear.y = 0.20
    cmd.linear.z = 0.15
    cmd.angular.z = 0.25

    # Real-flight bridge path
    real_harness = _ControlTickHarness(mock_mode=False)
    pose = PoseStamped()
    qx, qy, qz, qw = _quat_from_yaw(yaw_rad)
    pose.pose.orientation.x = qx
    pose.pose.orientation.y = qy
    pose.pose.orientation.z = qz
    pose.pose.orientation.w = qw
    MavrosBridgeNode._local_pose_cb(real_harness, pose)
    MavrosBridgeNode._nav_cmd_cb(real_harness, cmd)
    MavrosBridgeNode._control_tick(real_harness)

    assert len(real_harness._mav_cmd_vel_pub.messages) == 1
    real_enu = real_harness._mav_cmd_vel_pub.messages[0]

    # Simulation mock kinematics path
    mock_harness = _ControlTickHarness(mock_mode=True)
    mock_harness._mock_yaw = yaw_rad
    MavrosBridgeNode._nav_cmd_cb(mock_harness, cmd)
    dt = 1.0 / mock_harness._rate_hz
    MavrosBridgeNode._control_tick(mock_harness)
    mock_vx_enu = mock_harness._mock_x / dt
    mock_vy_enu = mock_harness._mock_y / dt

    assert real_enu.linear.x == pytest.approx(mock_vx_enu, abs=1e-6)
    assert real_enu.linear.y == pytest.approx(mock_vy_enu, abs=1e-6)
    assert real_enu.linear.z == pytest.approx(cmd.linear.z, abs=1e-6)
    assert real_enu.angular.z == pytest.approx(cmd.angular.z, abs=1e-6)


def test_body_twist_to_enu_twist_preserves_z_and_yaw_rate_and_zeros_roll_pitch():
    cmd = Twist()
    cmd.linear.x = 0.4
    cmd.linear.y = -0.2
    cmd.linear.z = 0.25
    cmd.angular.x = 0.9
    cmd.angular.y = -0.9
    cmd.angular.z = -0.5

    enu = _body_twist_to_enu_twist(cmd, math.pi / 2.0)
    assert enu.linear.x == pytest.approx(0.2, abs=1e-6)
    assert enu.linear.y == pytest.approx(0.4, abs=1e-6)
    assert enu.linear.z == pytest.approx(0.25, abs=1e-6)
    assert enu.angular.x == 0.0
    assert enu.angular.y == 0.0
    assert enu.angular.z == pytest.approx(-0.5, abs=1e-6)

    with pytest.raises(ValueError):
        _body_to_enu_velocity(math.nan, 0.0, 0.0)


def test_validate_and_clamp_cmd_vel_rejects_non_finite_and_clamps_bounds():
    bad = Twist()
    bad.linear.x = math.nan
    sanitized, modified, reason = _validate_and_clamp_cmd_vel(bad, 0.6, 0.35, 0.3, 0.8)
    assert sanitized is None
    assert not modified
    assert "Non-finite" in reason

    bad_inf = Twist()
    bad_inf.angular.z = math.inf
    sanitized_inf, _, _ = _validate_and_clamp_cmd_vel(bad_inf, 0.6, 0.35, 0.3, 0.8)
    assert sanitized_inf is None

    overspeed = Twist()
    overspeed.linear.x = 2.0
    overspeed.linear.y = -1.0
    overspeed.linear.z = 0.9
    overspeed.angular.x = 0.4
    overspeed.angular.y = -0.4
    overspeed.angular.z = -3.0
    clamped, was_modified, err = _validate_and_clamp_cmd_vel(
        overspeed, 0.6, 0.35, 0.3, 0.8
    )
    assert clamped is not None
    assert was_modified
    assert err == ""
    assert clamped.linear.x == pytest.approx(0.6)
    assert clamped.linear.y == pytest.approx(-0.35)
    assert clamped.linear.z == pytest.approx(0.3)
    assert clamped.angular.x == 0.0
    assert clamped.angular.y == 0.0
    assert clamped.angular.z == pytest.approx(-0.8)


def test_nav_cmd_cb_rejects_non_finite_without_updating_watchdog():
    harness = _ControlTickHarness(mock_mode=False)
    valid = Twist()
    valid.linear.x = 0.3
    MavrosBridgeNode._nav_cmd_cb(harness, valid)
    saved_time = harness._last_cmd_time
    assert saved_time is not None

    invalid = Twist()
    invalid.linear.y = math.nan
    MavrosBridgeNode._nav_cmd_cb(harness, invalid)

    assert harness._last_cmd_time == saved_time
    assert harness._last_cmd_vel.linear.x == pytest.approx(0.3)
    assert harness.warnings


def test_yaw_freshness_and_pose_loss_blocks_velocity_and_triggers_failsafe():
    assert _yaw_is_fresh(0.0, 10.0, 10.5, 1.5)
    assert not _yaw_is_fresh(None, 10.0, 10.5, 1.5)
    assert not _yaw_is_fresh(0.0, None, 10.5, 1.5)
    assert not _yaw_is_fresh(0.0, 8.0, 10.5, 1.5)
    assert not _should_publish_velocity(True, "GUIDED", True, False, False, yaw_valid=False)

    harness = _ControlTickHarness(mock_mode=False)
    cmd = Twist()
    cmd.linear.x = 0.4
    MavrosBridgeNode._nav_cmd_cb(harness, cmd)

    # Simulate stale pose mid-flight
    harness._current_yaw = 0.0
    harness._last_pose_orientation_monotonic = time.monotonic() - 2.0
    MavrosBridgeNode._control_tick(harness)

    assert harness._mav_cmd_vel_pub.messages == []
    assert harness.land_requests == 1
    assert harness._velocity_failsafe_active
    assert harness._yaw_fault_reported


def test_heartbeat_loss_stops_velocity_and_reports_pixhawk_error():
    harness = _ControlTickHarness(mock_mode=False)
    pose = PoseStamped()
    pose.pose.orientation.w = 1.0
    MavrosBridgeNode._local_pose_cb(harness, pose)
    cmd = Twist()
    cmd.linear.x = 0.4
    MavrosBridgeNode._nav_cmd_cb(harness, cmd)

    # Simulate FCU heartbeat timeout
    harness._last_mavros_monotonic = time.monotonic() - 3.0
    MavrosBridgeNode._control_tick(harness)
    MavrosBridgeNode._publish_status_and_health(harness)

    assert harness._mav_cmd_vel_pub.messages == []
    assert harness._velocity_failsafe_active
    assert harness._heartbeat_fault_reported
    assert harness._status_pub.messages[-1].connected is False
    assert harness._pixhawk_health_pub.messages[-1].status == ComponentHealth.ERROR


def test_battery_loss_and_threshold_health_states():
    harness = _ControlTickHarness(mock_mode=False)

    # Invalid voltage invalidates battery
    bad_batt = BatteryState()
    bad_batt.voltage = 0.0
    bad_batt.percentage = 0.5
    MavrosBridgeNode._battery_cb(harness, bad_batt)
    MavrosBridgeNode._publish_status_and_health(harness)
    assert harness._status_pub.messages[-1].battery_valid is False
    assert harness._battery_health_pub.messages[-1].status == ComponentHealth.UNKNOWN

    # Warning voltage (21.5V < 21.6V)
    warn_batt = BatteryState()
    warn_batt.voltage = 21.5
    warn_batt.percentage = -1.0
    MavrosBridgeNode._battery_cb(harness, warn_batt)
    MavrosBridgeNode._publish_status_and_health(harness)
    assert harness._status_pub.messages[-1].battery_valid is True
    assert harness._battery_health_pub.messages[-1].status == ComponentHealth.WARN

    # Critical voltage (20.5V < 20.7V)
    crit_batt = BatteryState()
    crit_batt.voltage = 20.5
    crit_batt.percentage = -1.0
    MavrosBridgeNode._battery_cb(harness, crit_batt)
    MavrosBridgeNode._publish_status_and_health(harness)
    assert harness._battery_health_pub.messages[-1].status == ComponentHealth.ERROR

    # Stale battery telemetry
    harness._last_battery_monotonic = time.monotonic() - 4.0
    MavrosBridgeNode._publish_status_and_health(harness)
    assert harness._status_pub.messages[-1].battery_valid is False
    assert harness._battery_health_pub.messages[-1].status == ComponentHealth.UNKNOWN


def test_rangefinder_and_optical_flow_sensor_loss_behavior():
    harness = _ControlTickHarness(mock_mode=False)
    pose = PoseStamped()
    pose.pose.orientation.w = 1.0
    MavrosBridgeNode._local_pose_cb(harness, pose)

    rng = Range()
    rng.header.frame_id = "flow_rangefinder_link"
    rng.min_range = 0.08
    rng.max_range = 2.0
    rng.range = 1.0
    MavrosBridgeNode._range_cb(harness, rng)

    invalid_flow = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)),
        integration_time_us=0,
        integrated_x=0.0,
        integrated_y=0.0,
    )
    MavrosBridgeNode._flow_cb(harness, invalid_flow)
    MavrosBridgeNode._publish_status_and_health(harness)

    fs = harness._status_pub.messages[-1]
    assert fs.rangefinder_ok is True
    assert fs.altitude_valid is True
    assert fs.optical_flow_ok is False

    # Valid flow then rangefinder timeout
    valid_flow = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)),
        integration_time_us=50000,
        integrated_x=0.01,
        integrated_y=0.0,
    )
    MavrosBridgeNode._flow_cb(harness, valid_flow)
    harness._last_range_monotonic = time.monotonic() - 2.0
    MavrosBridgeNode._publish_status_and_health(harness)

    fs_lost = harness._status_pub.messages[-1]
    assert fs_lost.optical_flow_ok is True
    assert fs_lost.rangefinder_ok is False
    assert fs_lost.altitude_valid is False


def test_takeoff_watchdog_waits_during_climb_then_arms_startup_grace():
    assert _takeoff_climb_active(True, True, "GUIDED", 0.3, 1.2, 100.0, 95.0, None)
    assert not _takeoff_climb_active(True, True, "GUIDED", 1.1, 1.2, 100.0, 95.0, None)
    assert not _takeoff_climb_active(True, True, "GUIDED", 0.5, 1.2, 100.0, 100.1, None)
    assert not _takeoff_climb_active(True, True, "GUIDED", 0.5, 1.2, 100.0, 95.0, 94.9)

    harness = _ControlTickHarness(mock_mode=True)
    harness._mock_z = 0.0
    harness._mock_target_z = 1.2
    harness._takeoff_in_progress = True
    harness._takeoff_target_alt = 1.2
    harness._takeoff_deadline = time.monotonic() + 20.0
    # Simulate > 2.0s elapsed since arming while still climbing at 0.4m
    harness._guided_session_started_at = time.monotonic() - 3.5
    harness._mock_z = 0.4

    MavrosBridgeNode._control_tick(harness)
    assert harness._mode == "GUIDED"
    assert not harness._velocity_failsafe_active
    assert harness._takeoff_in_progress

    # Once altitude reaches target (>= 1.05m), climb completes and startup grace resets
    harness._mock_z = 1.15
    MavrosBridgeNode._control_tick(harness)
    assert not harness._takeoff_in_progress
    assert harness._mode == "GUIDED"
    assert not harness._velocity_failsafe_active


def test_stale_rangefinder_mid_flight_blocks_velocity_and_requests_land():
    harness = _ControlTickHarness(mock_mode=False)
    pose = PoseStamped()
    pose.pose.orientation.w = 1.0
    MavrosBridgeNode._local_pose_cb(harness, pose)

    cmd = Twist()
    cmd.linear.x = 0.4
    MavrosBridgeNode._nav_cmd_cb(harness, cmd)

    # Simulate valid rangefinder previously received, then going stale
    harness._last_range_monotonic = time.monotonic() - 2.0
    MavrosBridgeNode._control_tick(harness)

    assert harness._mav_cmd_vel_pub.messages == []
    assert harness.land_requests == 1
    assert harness._velocity_failsafe_active
    assert harness._rangefinder_fault_reported
    assert any("Rangefinder" in msg for msg in harness.errors)


def test_sim_clock_watchdogs_follow_ros_sim_time_under_slow_rtf():
    harness = _ControlTickHarness(mock_mode=False)
    sim_now_sec = [10.0]

    class _SimClock:
        def now(self):
            ns = int(sim_now_sec[0] * 1e9)
            return SimpleNamespace(nanoseconds=ns, to_msg=lambda: SimpleNamespace(sec=int(sim_now_sec[0]), nanosec=0))

    harness._use_sim_clock = True
    harness.get_clock = lambda: _SimClock()
    harness._last_mavros_monotonic = 9.0
    harness._last_pose_orientation_monotonic = 9.5
    harness._current_yaw = 0.0
    harness._guided_session_started_at = 9.0

    # Even after > 3s wall sleep equivalent if sim clock only advanced 1.0s (< 2.5s hb_timeout), FCU stays connected
    sim_now_sec[0] = 10.2
    assert MavrosBridgeNode._fcu_connected(harness) is True

    # If sim clock advances past pose_timeout_sec (1.5s) without new pose, stale sensor check blocks & requests LAND
    sim_now_sec[0] = 11.2
    cmd = Twist()
    cmd.linear.x = 0.3
    MavrosBridgeNode._nav_cmd_cb(harness, cmd)
    MavrosBridgeNode._control_tick(harness)
    assert harness._mav_cmd_vel_pub.messages == []
    assert harness.land_requests == 1

