"""Unit tests for nidar_flight_bridge 6S 10000mAh LiPo voltage estimation."""

from nidar_flight_bridge.mavros_bridge_node import estimate_6s_lipo_percent


def test_6s_lipo_percent_bounds():
    assert estimate_6s_lipo_percent(25.2) == 100.0
    assert estimate_6s_lipo_percent(19.8) == 0.0
    assert abs(estimate_6s_lipo_percent(21.6) - 33.33) < 0.5
    assert abs(estimate_6s_lipo_percent(20.7) - 16.67) < 0.5

