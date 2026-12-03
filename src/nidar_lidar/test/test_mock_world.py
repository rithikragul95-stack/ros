"""Unit tests for nidar_lidar mock world raycasting and blind-sector masking."""

import math

from nidar_lidar.lidar_driver_node import is_angle_masked
from nidar_lidar.mock_world import MOCK_SURVIVORS, has_line_of_sight, raycast_2d


def test_origin_clearance():
    assert len(MOCK_SURVIVORS) == 6
    for angle in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
        assert raycast_2d(0.0, 0.0, angle, 12.0) > 1.0


def test_wall_occlusion():
    assert not has_line_of_sight(0.0, 0.0, -4.2, 3.2)
    assert has_line_of_sight(0.0, 0.0, 0.8, 3.8)


def test_blind_sector_wraparound():
    sectors = [(math.radians(170.0), math.radians(-170.0))]
    assert is_angle_masked(math.radians(179.0), sectors)
    assert is_angle_masked(math.radians(-175.0), sectors)
    assert not is_angle_masked(math.radians(0.0), sectors)
