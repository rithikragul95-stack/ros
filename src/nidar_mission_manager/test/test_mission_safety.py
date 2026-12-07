"""Safety predicate and evidence-state tests for the mission manager."""

import time
from types import SimpleNamespace

from nidar_interfaces.srv import LandOrRtl, MissionCommand
from nidar_mission_manager.mission_manager_node import (
    MissionManagerNode,
    _landing_completion_ready,
    _landing_contact_evidence,
    _flight_status_is_fresh,
    _measurement_age_at_manager,
    _measurement_is_fresh,
    _safety_recovery_action,
    _takeoff_altitude_reached,
)


def _flight_status(
    *,
    stamp_sec=1,
    range_sequence=1,
    armed=False,
    mode="LAND",
    altitude_m=0.08,
    range_age_sec=0.1,
    altitude_valid=True,
    connected=True,
):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp_sec, nanosec=0)),
        connected=connected,
        armed=armed,
        mode=mode,
        rangefinder_ok=True,
        altitude_valid=altitude_valid,
        rangefinder_age_sec=range_age_sec,
        rangefinder_sequence=range_sequence,
        altitude_m=altitude_m,
    )


def _landing_manager_harness(status):
    manager = MissionManagerNode.__new__(MissionManagerNode)
    manager._flight_status = status
    manager._flight_status_received_at = time.monotonic()
    manager._landing_contact_count = 0
    manager._landing_disarm_count = 0
    manager._last_landing_status_stamp = None
    manager._last_landing_range_sequence = status.rangefinder_sequence - 1
    manager._landing_stage = "DESCENT_MONITORING"
    manager._landing_confirmation_samples = 3
    manager._landing_altitude_threshold = 0.12
    manager._rangefinder_timeout = 1.5
    return manager


def test_takeoff_altitude_requires_fresh_valid_range_data():
    assert _takeoff_altitude_reached(
        True, True, "GUIDED", True, True, 0.1, 1.05, 1.2, 0.15, 1.5
    )
    assert not _takeoff_altitude_reached(
        True, True, "GUIDED", True, True, 0.1, 0.8, 1.2, 0.15, 1.5
    )
    assert not _takeoff_altitude_reached(
        True, True, "GUIDED", True, False, 0.1, 1.2, 1.2, 0.15, 1.5
    )
    assert not _takeoff_altitude_reached(
        True, True, "GUIDED", True, True, 1.6, 1.2, 1.2, 0.15, 1.5
    )
    assert not _takeoff_altitude_reached(
        True, False, "GUIDED", True, True, 0.1, 1.2, 1.2, 0.15, 1.5
    )


def test_preflight_rejects_fresh_battery_below_takeoff_reserve():
    manager = MissionManagerNode.__new__(MissionManagerNode)
    manager._flight_status = SimpleNamespace(
        connected=True,
        armed=False,
        battery_valid=True,
        battery_age_sec=0.1,
        battery_voltage=22.0,
        battery_percentage=19.0,
        rangefinder_ok=True,
        altitude_valid=True,
        rangefinder_age_sec=0.1,
        rangefinder_sequence=1,
        altitude_m=0.05,
    )
    manager._flight_status_received_at = time.monotonic()
    manager._flight_status_timeout = 2.0
    manager._battery_telemetry_timeout = 5.0
    manager._rangefinder_timeout = 1.5
    manager._warn_v = 21.6
    manager._warn_pct = 20.0
    manager._landing_altitude_threshold = 0.12

    ready, reason = MissionManagerNode._preflight_ready(manager)

    assert not ready
    assert "takeoff reserve" in reason


def test_landing_contact_requires_disarmed_fcu_and_fresh_valid_range():
    assert _landing_contact_evidence(
        True, False, "LAND", True, True, 0.1, 0.08, 0.12, 1.5
    )
    assert _landing_contact_evidence(
        True, False, "RTL", True, True, 0.1, 0.08, 0.12, 1.5
    )
    assert not _landing_contact_evidence(
        True, True, "LAND", True, True, 0.1, 0.08, 0.12, 1.5
    )
    assert not _landing_contact_evidence(
        True, False, "GUIDED", True, True, 0.1, 0.08, 0.12, 1.5
    )
    assert not _landing_contact_evidence(
        True, False, "LAND", True, False, 0.1, 0.08, 0.12, 1.5
    )
    assert not _landing_contact_evidence(
        True, False, "LAND", True, True, 1.6, 0.08, 0.12, 1.5
    )


def test_landing_requires_distinct_fresh_range_samples_and_disarmed_status():
    manager = _landing_manager_harness(_flight_status(range_sequence=10))

    assert not MissionManagerNode._update_landing_confirmation(manager)
    manager._flight_status = _flight_status(stamp_sec=2, range_sequence=10)
    assert not MissionManagerNode._update_landing_confirmation(manager)
    assert manager._landing_contact_count == 1

    manager._flight_status = _flight_status(stamp_sec=3, range_sequence=11)
    assert not MissionManagerNode._update_landing_confirmation(manager)
    manager._flight_status = _flight_status(stamp_sec=4, range_sequence=12)
    assert MissionManagerNode._update_landing_confirmation(manager)


def test_landing_does_not_count_armed_or_stale_range_samples():
    manager = _landing_manager_harness(
        _flight_status(range_sequence=10, armed=True)
    )
    assert not MissionManagerNode._update_landing_confirmation(manager)
    assert manager._landing_contact_count == 0

    manager._flight_status = _flight_status(
        stamp_sec=2, range_sequence=11, range_age_sec=2.0
    )
    assert not MissionManagerNode._update_landing_confirmation(manager)
    assert manager._landing_contact_count == 0


def test_takeoff_confirmation_requires_distinct_sustained_altitude_samples():
    manager = MissionManagerNode.__new__(MissionManagerNode)
    manager._flight_status = _flight_status(
        range_sequence=10, armed=True, mode="GUIDED", altitude_m=1.1
    )
    manager._flight_status_received_at = time.monotonic()
    manager._takeoff_altitude_sample_count = 0
    manager._last_takeoff_range_sequence = 9
    manager._takeoff_confirmation_samples = 3
    manager._takeoff_alt = 1.2
    manager._takeoff_alt_tolerance = 0.15
    manager._rangefinder_timeout = 1.5
    manager._odom = object()
    manager._odom_received_at = time.monotonic()
    manager._flight_status_timeout = 2.0

    assert not MissionManagerNode._update_takeoff_altitude_confirmation(
        manager, time.monotonic()
    )
    manager._flight_status = _flight_status(
        stamp_sec=2, range_sequence=10, armed=True, mode="GUIDED", altitude_m=1.1
    )
    assert not MissionManagerNode._update_takeoff_altitude_confirmation(
        manager, time.monotonic()
    )
    assert manager._takeoff_altitude_sample_count == 1

    manager._flight_status = _flight_status(
        stamp_sec=3, range_sequence=11, armed=True, mode="GUIDED", altitude_m=1.1
    )
    assert not MissionManagerNode._update_takeoff_altitude_confirmation(
        manager, time.monotonic()
    )
    manager._flight_status = _flight_status(
        stamp_sec=4, range_sequence=12, armed=True, mode="GUIDED", altitude_m=1.1
    )
    assert MissionManagerNode._update_takeoff_altitude_confirmation(
        manager, time.monotonic()
    )


class _RejectedLandFuture:
    def result(self):
        return SimpleNamespace(success=False, message="FCU rejected")

    def add_done_callback(self, callback):
        callback(self)


class _LandService:
    def __init__(self):
        self.calls = 0

    def service_is_ready(self):
        return True

    def call_async(self, _request):
        self.calls += 1
        return _RejectedLandFuture()


def test_landing_service_retry_exhaustion_is_bounded():
    manager = MissionManagerNode.__new__(MissionManagerNode)
    manager._state = "LANDING"
    manager._flight_status = SimpleNamespace(mode="GUIDED")
    manager._land_requested = False
    manager._land_future = None
    manager._land_retry_at = 0.0
    manager._land_attempts = 0
    manager._max_land_attempts = 2
    manager._land_retry_interval = 1.0
    manager._land_service_timeout = 1.0
    manager._land_response_deadline = None
    manager._landing_stage = "LAND_REQUEST_PENDING"
    manager._land_mode_feedback_deadline = None
    manager._land_cli = _LandService()
    manager.get_logger = lambda: SimpleNamespace(error=lambda _message: None)

    for _ in range(2):
        manager._land_retry_at = 0.0
        MissionManagerNode._request_landing_mode(manager, time.monotonic())
    manager._land_retry_at = 0.0
    MissionManagerNode._request_landing_mode(manager, time.monotonic())

    assert manager._land_cli.calls == 2
    assert manager._land_attempts == 2


def test_commands_are_rejected_outside_legal_mission_states():
    manager = MissionManagerNode.__new__(MissionManagerNode)
    manager._state = "INIT"
    response = SimpleNamespace(accepted=True, message="")

    MissionManagerNode._command_srv(
        manager,
        SimpleNamespace(command=MissionCommand.Request.RETURN_HOME),
        response,
    )

    assert not response.accepted
    assert "Cannot RETURN_HOME" in response.message


def test_landing_completion_requires_repeated_contact_and_disarm_evidence():
    assert not _landing_completion_ready(3, 0, 3)
    assert not _landing_completion_ready(2, 3, 3)
    assert _landing_completion_ready(3, 3, 3)


def test_stale_flight_status_is_not_accepted_as_landing_or_takeoff_evidence():
    assert _flight_status_is_fresh(10.0, 10.5, 1.0)
    assert not _flight_status_is_fresh(None, 10.5, 1.0)
    assert not _flight_status_is_fresh(9.0, 10.5, 1.0)


def test_sensor_age_includes_time_since_status_publication():
    assert abs(_measurement_age_at_manager(0.2, 10.0, 10.5) - 0.7) < 1e-9
    assert _measurement_age_at_manager(-1.0, 10.0, 10.5) == float("inf")
    assert _measurement_age_at_manager(0.2, None, 10.5) == float("inf")
    assert _measurement_is_fresh(True, 0.2, 10.0, 10.5, 1.0)
    assert not _measurement_is_fresh(True, 0.8, 10.0, 10.5, 1.0)
    assert not _measurement_is_fresh(False, 0.2, 10.0, 10.5, 1.0)


def test_safety_recovery_inspects_fcu_before_bounded_action():
    assert _safety_recovery_action(False, False, True, "GUIDED", False, 0, 3) == "WAIT"
    assert _safety_recovery_action(True, True, True, "LAND", False, 3, 3) == (
        "MONITOR_LANDING"
    )
    assert _safety_recovery_action(True, True, True, "GUIDED", False, 1, 3) == (
        "REQUEST_LANDING"
    )
    assert _safety_recovery_action(True, True, True, "GUIDED", True, 1, 3) == "WAIT"
    assert _safety_recovery_action(True, True, True, "GUIDED", False, 3, 3) == "WAIT"
