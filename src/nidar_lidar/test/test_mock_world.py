"""Unit tests for nidar_lidar mock world raycasting, blind-sector masking, and driver node."""

import math
from types import SimpleNamespace

import rclpy
from sensor_msgs.msg import LaserScan

from nidar_lidar.lidar_driver_node import LidarDriverNode, is_angle_masked
from nidar_lidar.mock_world import MOCK_SURVIVORS, has_line_of_sight, raycast_2d


def test_origin_clearance():
    assert len(MOCK_SURVIVORS) == 6
    for angle in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
        assert raycast_2d(0.0, 0.0, angle, 12.0) > 1.0


def test_wall_occlusion():
    # Ray intersects the solid horizontal partition, not the doorway.
    assert not has_line_of_sight(0.0, 0.0, -4.2, 2.0)

    # Ray passes through the North-West doorway.
    assert has_line_of_sight(0.0, 0.0, -4.2, 3.2)

    # Clear line of sight to the North corridor.
    assert has_line_of_sight(0.0, 0.0, 0.8, 3.8)


def test_blind_sector_wraparound():
    sectors = [(math.radians(170.0), math.radians(-170.0))]
    assert is_angle_masked(math.radians(179.0), sectors)
    assert is_angle_masked(math.radians(-175.0), sectors)
    assert not is_angle_masked(math.radians(0.0), sectors)


def test_lidar_driver_blind_sectors_empty_and_raw_scan_filtering():
    rclpy.init()
    node = None
    try:
        node = LidarDriverNode()
        assert node._blind_sectors == []

        published = []
        node._scan_pub = SimpleNamespace(publish=published.append)
        raw = LaserScan()
        raw.header.frame_id = "raw_frame"
        raw.angle_min = -math.pi
        raw.angle_max = math.pi
        raw.angle_increment = math.pi / 2.0
        raw.range_min = 0.1
        raw.range_max = 15.0
        raw.ranges = [0.05, 1.5, math.nan, 13.0]

        node._raw_scan_cb(raw)
        assert len(published) == 1
        out = published[0]
        assert out.header.frame_id == "lidar_link"
        assert out.ranges[0] == math.inf
        assert out.ranges[1] == 1.5
        assert out.ranges[2] == math.inf
        assert out.ranges[3] == math.inf
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
