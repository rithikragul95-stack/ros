"""Unit tests for nidar_flight_bridge 6S 10000mAh LiPo voltage estimation."""

import math
import time
from types import SimpleNamespace

import pytest

from nidar_interfaces.srv import ArmAndTakeoff
import nidar_flight_bridge.mavros_bridge_node as bridge_module
from nidar_flight_bridge.mavros_bridge_node import (
    HAS_MAVROS_MSGS,
    MavrosBridgeNode,
    _is_setpoint_stale,
    _heartbeat_is_fresh,
    _navigation_command_is_stale,
    _stale_land_retry_allowed,
    _downward_ray_alignment,
    _should_publish_velocity,
    _valid_range_measurement,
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

