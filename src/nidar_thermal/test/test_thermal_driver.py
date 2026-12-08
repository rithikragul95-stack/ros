"""Unit tests for nidar_thermal MLX90640 mock grid and ThermalFrame output."""

import math
from types import SimpleNamespace

import rclpy

from nidar_thermal.thermal_driver_node import ThermalDriverNode


def test_thermal_driver_mock_frame_contract():
    rclpy.init(args=["--ros-args", "-p", "mock_mode:=true"])
    node = None
    try:
        node = ThermalDriverNode()
        grids = []
        imgs = []
        node._grid_pub = SimpleNamespace(publish=grids.append)
        node._img_pub = SimpleNamespace(publish=imgs.append)

        node._read_tick()
        assert len(grids) == 1
        assert len(imgs) == 1

        frame = grids[0]
        assert frame.header.frame_id == "thermal_optical_frame"
        assert frame.width == 32
        assert frame.height == 24
        assert len(frame.temperatures_c) == 32 * 24
        assert all(math.isfinite(t) for t in frame.temperatures_c)
        assert 15.0 <= frame.min_temp_c <= frame.max_temp_c <= 50.0

        img = imgs[0]
        assert img.header.frame_id == "thermal_optical_frame"
        assert img.width == 32
        assert img.height == 24
        assert img.encoding == "rgb8"
        assert len(img.data) == 32 * 24 * 3
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
