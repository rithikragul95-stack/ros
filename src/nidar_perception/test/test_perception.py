"""Unit tests for nidar_perception survivor detection and RGB/thermal fusion."""

from __future__ import annotations

import math

import numpy as np
import pytest
import rclpy
from builtin_interfaces.msg import Time
from nidar_interfaces.msg import DetectionArray, ThermalFrame
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from nidar_perception.survivor_detector_node import (
    SurvivorDetectorNode,
    _HailoDetectorBackend,
    detect_fallback_survivors,
    evaluate_thermal_roi,
    fuse_rgb_thermal_confidence,
)


def _make_thermal_msg(grid: np.ndarray) -> ThermalFrame:
    h, w = grid.shape
    msg = ThermalFrame()
    msg.width = w
    msg.height = h
    msg.temperatures_c = grid.astype(np.float32).flatten().tolist()
    return msg


def _make_bgr_image(width: int = 720, height: int = 576, sec: int = 10, nsec: int = 123456) -> Image:
    msg = Image()
    msg.header.stamp = Time(sec=sec, nanosec=nsec)
    msg.header.frame_id = 'camera_optical_frame'
    msg.height = height
    msg.width = width
    msg.encoding = 'bgr8'
    msg.step = width * 3
    arr = np.full((height, width, 3), 60, dtype=np.uint8)
    # Paint two separated orange survivor vests (BGR ~ 25, 95, 240)
    arr[220:320, 140:200] = (25, 95, 240)
    arr[220:320, 500:560] = (25, 95, 240)
    msg.data = arr.tobytes()
    return msg


def test_hailo_parse_nms_outputs_normalized_and_pixel():
    backend = _HailoDetectorBackend.__new__(_HailoDetectorBackend)
    backend._conf_thresh = 0.50
    backend._input_shape = (640, 640)

    # Batch 0, Class 0 (person):
    # - normalized valid box [y_min, x_min, y_max, x_max, score]
    # - below threshold box
    # - non-finite box
    # - degenerate y_max < y_min
    outputs_norm = {
        'yolov8_nms_postprocess': [[
            [
                [0.2, 0.1, 0.8, 0.3, 0.88],
                [0.1, 0.1, 0.2, 0.2, 0.40],
                [float('nan'), 0.1, 0.5, 0.3, 0.95],
                [0.5, 0.5, 0.4, 0.6, 0.90],
            ]
        ]]
    }
    dets = backend._parse_nms_outputs(outputs_norm, img_w=720, img_h=576)
    assert len(dets) == 1
    bx, by, bw, bh, conf, label = dets[0]
    assert abs(bx - 72) <= 1
    assert abs(by - 115) <= 1
    assert abs(bw - 144) <= 1
    assert abs(bh - 345) <= 1
    assert conf == pytest.approx(0.88)
    assert label == 'person'

    # Pixel coordinates in 640x640 tensor space (> 1.5 triggers input_shape scaling)
    outputs_px = {
        'yolov8_nms_postprocess': [[
            [
                [160.0, 160.0, 480.0, 320.0, 0.77],
            ]
        ]]
    }
    dets_px = backend._parse_nms_outputs(outputs_px, img_w=640, img_h=480)
    assert len(dets_px) == 1
    bx, by, bw, bh, conf, _ = dets_px[0]
    assert bx == 160
    assert by == 120
    assert bw == 160
    assert bh == 240
    assert conf == pytest.approx(0.77)


def test_detect_fallback_survivors_splits_multiple_and_rejects_noise():
    img = np.full((576, 720, 3), 50, dtype=np.uint8)
    # Two distinct orange regions separated horizontally
    img[200:340, 100:170] = (25, 95, 240)
    img[210:350, 480:550] = (25, 95, 240)
    # Tiny speckle noise (should be ignored)
    img[20:24, 20:24] = (25, 95, 240)
    # Gray corridor wall and brown wood door frame (must be rejected)
    img[100:260, 260:320] = (140, 140, 140)
    img[100:260, 350:400] = (50, 80, 110)

    dets = detect_fallback_survivors(img)
    assert len(dets) == 2
    xs = sorted(d[0] for d in dets)
    assert xs[0] < 130
    assert xs[1] > 450

    # Shaded orange rescue vest at ~4m distance (~16x36 px, R=150) must still be detected
    shaded = np.full((576, 720, 3), 70, dtype=np.uint8)
    shaded[260:296, 350:366] = (18, 65, 155)
    shaded_dets = detect_fallback_survivors(shaded)
    assert len(shaded_dets) == 1


def test_evaluate_thermal_roi_and_fusion():
    grid = np.full((24, 32), 23.5, dtype=np.float32)
    # Place human thermal peak at center (row 12, col 16)
    grid[10:15, 14:18] = 37.2
    tmsg = _make_thermal_msg(grid)

    rgb_hfov = math.radians(110.0)
    therm_hfov = math.radians(55.0)

    # Center ROI -> inside thermal FOV & human-range temp
    max_t, t_conf, confirmed, in_fov = evaluate_thermal_roi(
        tmsg,
        bx=320,
        by=220,
        bw=80,
        bh=140,
        img_w=720,
        img_h=576,
        rgb_hfov_rad=rgb_hfov,
        therm_hfov_rad=therm_hfov,
        t_min_c=30.0,
        t_max_c=42.0,
    )
    assert in_fov is True
    assert confirmed is True
    assert max_t == pytest.approx(37.2, abs=0.1)
    assert t_conf > 0.7

    fused_confirmed = fuse_rgb_thermal_confidence(0.80, t_conf, confirmed, in_fov, 0.30)
    assert fused_confirmed > 0.80

    # Cold object at far left edge outside 55° thermal FOV (110° RGB edge)
    _, t_conf_edge, conf_edge, in_fov_edge = evaluate_thermal_roi(
        tmsg,
        bx=10,
        by=240,
        bw=40,
        bh=100,
        img_w=720,
        img_h=576,
        rgb_hfov_rad=rgb_hfov,
        therm_hfov_rad=therm_hfov,
        t_min_c=30.0,
        t_max_c=42.0,
    )
    assert in_fov_edge is False
    assert conf_edge is False
    fused_out_fov = fuse_rgb_thermal_confidence(0.80, t_conf_edge, conf_edge, in_fov_edge, 0.30)
    assert fused_out_fov == pytest.approx(0.80)

    # Cold object inside thermal FOV (right side within FOV with 23.5°C background) -> penalized
    max_t_cold, t_conf_cold, conf_cold, in_fov_cold = evaluate_thermal_roi(
        tmsg,
        bx=420,
        by=240,
        bw=40,
        bh=100,
        img_w=720,
        img_h=576,
        rgb_hfov_rad=rgb_hfov,
        therm_hfov_rad=therm_hfov,
        t_min_c=30.0,
        t_max_c=42.0,
    )
    assert in_fov_cold is True
    assert conf_cold is False
    assert max_t_cold == pytest.approx(23.5, abs=0.1)
    fused_cold = fuse_rgb_thermal_confidence(0.80, t_conf_cold, conf_cold, in_fov_cold, 0.30)
    assert fused_cold < 0.80

    # Invalid / NaN thermal grid
    bad_grid = np.full((24, 32), float('nan'), dtype=np.float32)
    _, _, conf_bad, _ = evaluate_thermal_roi(
        _make_thermal_msg(bad_grid), 320, 220, 80, 140, 720, 576, rgb_hfov, therm_hfov, 30.0, 42.0
    )
    assert conf_bad is False


def test_survivor_detector_node_stamp_and_thermal_freshness():
    rclpy.init()
    node = None
    try:
        node = SurvivorDetectorNode()
        det_msgs = []
        dbg_msgs = []
        sub_det = node.create_subscription(
            DetectionArray,
            '/nidar/perception/detections',
            det_msgs.append,
            10,
        )
        sub_dbg = node.create_subscription(
            Image,
            '/nidar/perception/debug_image',
            dbg_msgs.append,
            qos_profile_sensor_data,
        )

        # Feed stale thermal first (check _thermal_is_fresh beyond thermal_timeout_sec)
        grid = np.full((24, 32), 23.5, dtype=np.float32)
        grid[10:15, 14:18] = 37.5
        node._thermal_cb(_make_thermal_msg(grid))
        assert node._thermal_is_fresh(now_s=node._last_thermal_monotonic + 10.0) is False
        assert node._thermal_is_fresh() is True

        # Process RGB image and check timestamp preservation
        img_msg = _make_bgr_image(sec=42, nsec=987654321)
        node._image_cb(img_msg)
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.02)
            if det_msgs and dbg_msgs:
                break

        assert len(det_msgs) >= 1
        out = det_msgs[-1]
        assert out.header.stamp.sec == 42
        assert out.header.stamp.nanosec == 987654321
        assert len(out.detections) == 2
        assert len(dbg_msgs) >= 1

        node.destroy_subscription(sub_det)
        node.destroy_subscription(sub_dbg)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
