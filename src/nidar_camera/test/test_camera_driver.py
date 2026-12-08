"""Unit tests for nidar_camera mock image and CameraInfo generation."""

from types import SimpleNamespace

import rclpy

from nidar_camera.camera_driver_node import CameraDriverNode


def test_camera_driver_mock_frame_contract():
    rclpy.init(args=["--ros-args", "-p", "mock_mode:=true"])
    node = None
    try:
        node = CameraDriverNode()
        imgs = []
        infos = []
        node._img_pub = SimpleNamespace(publish=imgs.append)
        node._info_pub = SimpleNamespace(publish=infos.append)

        node._capture_tick()
        assert len(imgs) == 1
        assert len(infos) == 1

        img = imgs[0]
        assert img.header.frame_id == "camera_optical_frame"
        assert img.width == 720
        assert img.height == 576
        assert img.encoding == "bgr8"
        assert img.step == 720 * 3
        assert len(img.data) == 720 * 576 * 3

        info = infos[0]
        assert info.header.frame_id == "camera_optical_frame"
        assert info.width == 720
        assert info.height == 576
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
