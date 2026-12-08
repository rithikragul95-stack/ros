"""Unit tests for nidar_state_estimation sensor validation and rejection."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from sensor_msgs.msg import Imu, Range

from nidar_state_estimation.state_estimator_node import (
    StateEstimatorNode,
    _normalize_quaternion,
    icp_2d_delta,
)


def _make_estimator_harness():
    return SimpleNamespace(
        _use_lidar=True,
        _use_range_z=True,
        _use_flow=True,
        _min_z=0.05,
        _max_z=5.0,
        _lidar_matched_recently=False,
        _flow_dx_odom=0.0,
        _flow_dy_odom=0.0,
        _last_flow_monotonic=None,
        _x=0.0,
        _y=0.0,
        _z=1.0,
        _roll=0.1,
        _pitch=0.2,
        _yaw=0.5,
        _vx=0.3,
        _vy=-0.1,
        _wz=0.05,
    )


def test_normalize_quaternion_rejects_zero_and_non_finite():
    assert _normalize_quaternion(0.0, 0.0, 0.0, 0.0) is None
    assert _normalize_quaternion(math.nan, 0.0, 0.0, 1.0) is None
    assert _normalize_quaternion(0.0, 0.0, math.inf, 1.0) is None
    norm = _normalize_quaternion(0.0, 0.0, 2.0, 2.0)
    assert norm is not None
    assert sum(v * v for v in norm) == pytest.approx(1.0, abs=1e-6)


def test_imu_cb_accepts_valid_and_rejects_zero_or_nan_measurements():
    h = _make_estimator_harness()

    zero_q = Imu()
    zero_q.orientation.w = 0.0
    StateEstimatorNode._imu_cb(h, zero_q)
    assert h._yaw == pytest.approx(0.5)
    assert h._wz == pytest.approx(0.05)

    nan_gyro = Imu()
    nan_gyro.orientation.w = 1.0
    nan_gyro.angular_velocity.z = math.nan
    StateEstimatorNode._imu_cb(h, nan_gyro)
    assert h._yaw == pytest.approx(0.5)
    assert h._wz == pytest.approx(0.05)

    valid = Imu()
    valid.orientation.z = math.sin(math.pi / 4.0)
    valid.orientation.w = math.cos(math.pi / 4.0)
    valid.angular_velocity.z = 0.4
    valid.linear_acceleration.z = 9.81
    StateEstimatorNode._imu_cb(h, valid)
    assert h._yaw == pytest.approx(math.pi / 2.0, abs=1e-6)
    assert h._wz == pytest.approx(0.4)


def test_range_cb_rejects_invalid_and_out_of_bounds_measurements():
    h = _make_estimator_harness()

    nan_rng = Range()
    nan_rng.min_range = 0.08
    nan_rng.max_range = 2.0
    nan_rng.range = math.nan
    StateEstimatorNode._range_cb(h, nan_rng)
    assert h._z == pytest.approx(1.0)

    below_sensor_min = Range()
    below_sensor_min.min_range = 0.08
    below_sensor_min.max_range = 2.0
    below_sensor_min.range = 0.06
    StateEstimatorNode._range_cb(h, below_sensor_min)
    assert h._z == pytest.approx(1.0)

    valid = Range()
    valid.min_range = 0.08
    valid.max_range = 2.0
    valid.range = 1.35
    StateEstimatorNode._range_cb(h, valid)
    assert h._z == pytest.approx(1.35)


def test_flow_cb_rejects_invalid_integration_time_low_quality_and_nan():
    h = _make_estimator_harness()

    bad_dt = SimpleNamespace(
        integration_time_us=0, quality=220, integrated_x=0.1, integrated_y=0.0, distance=1.0
    )
    StateEstimatorNode._flow_cb(h, bad_dt)
    assert h._vx == pytest.approx(0.3)

    bad_quality = SimpleNamespace(
        integration_time_us=50000, quality=10, integrated_x=0.1, integrated_y=0.0, distance=1.0
    )
    StateEstimatorNode._flow_cb(h, bad_quality)
    assert h._vx == pytest.approx(0.3)

    bad_nan = SimpleNamespace(
        integration_time_us=50000, quality=220, integrated_x=math.nan, integrated_y=0.0, distance=1.0
    )
    StateEstimatorNode._flow_cb(h, bad_nan)
    assert h._vx == pytest.approx(0.3)

    bad_dist = SimpleNamespace(
        integration_time_us=50000, quality=220, integrated_x=0.02, integrated_y=0.0, distance=math.inf
    )
    StateEstimatorNode._flow_cb(h, bad_dist)
    assert h._vx == pytest.approx(0.3)

    valid = SimpleNamespace(
        integration_time_us=50000, quality=220, integrated_x=0.02, integrated_y=0.0, distance=1.0
    )
    StateEstimatorNode._flow_cb(h, valid)
    assert math.isfinite(h._vx)
    assert h._vx != pytest.approx(0.3)


def test_icp_2d_delta_uses_flow_prior_for_corridor_motion():
    # Two parallel corridor walls along X: Y is constrained, X is unconstrained
    xs = np.linspace(-3.0, 3.0, 20, dtype=np.float32)
    prev_pts = np.concatenate(
        [
            np.stack([xs, np.full_like(xs, 1.5)], axis=1),
            np.stack([xs, np.full_like(xs, -1.5)], axis=1),
        ],
        axis=0,
    )
    # Robot translated +0.10m in X and +0.04m in Y; walls shift by (-0.10, -0.04)
    curr_pts = prev_pts - np.array([0.10, 0.04], dtype=np.float32)

    dx, dy, _, matched = icp_2d_delta(
        prev_pts, curr_pts, dyaw_prior=0.0, dx_prior=0.10, dy_prior=0.04
    )
    assert matched
    assert dx == pytest.approx(0.10, abs=0.02)
    assert dy == pytest.approx(0.04, abs=0.02)
