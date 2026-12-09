"""Unit tests for G3 Gazebo sensor model, bridge conversions, and optical-flow math."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from sensor_msgs.msg import Image, LaserScan

from nidar_gazebo.gz_sensor_bridge_node import (
    estimate_optical_flow_shift,
    flow_pixels_to_rad,
    scan_to_downward_range,
    thermal_image_to_celsius_grid,
)


PKG_ROOT = Path(__file__).resolve().parents[1]
SENSORS_MODEL_SDF = PKG_ROOT / "models" / "nidar_drone_sensors" / "model.sdf"
G3_ARENA_SDF = PKG_ROOT / "worlds" / "g3_sensors_arena.sdf"


def test_g3_sensor_model_wraps_g2_and_defines_required_sensors():
    root = ET.parse(SENSORS_MODEL_SDF).getroot()
    model = root.find("model")
    assert model is not None
    inc = model.find("include")
    assert inc is not None
    assert inc.find("uri").text == "model://nidar_drone"

    link = next(l for l in model.findall("link") if l.attrib["name"] == "sensor_suite_link")
    sensors = {s.attrib["name"]: s for s in link.findall("sensor")}
    assert set(sensors.keys()) == {
        "ydlidar_g2",
        "caddx_ratel2_rgb",
        "mlx90640_thermal",
        "matek_rangefinder",
        "matek_optical_flow_cam",
    }
    assert sensors["ydlidar_g2"].find("frame_id").text == "lidar_link"
    assert sensors["caddx_ratel2_rgb"].find("frame_id").text == "camera_optical_frame"
    assert sensors["mlx90640_thermal"].find("frame_id").text == "thermal_optical_frame"
    assert sensors["matek_rangefinder"].find("frame_id").text == "flow_rangefinder_link"
    assert sensors["matek_optical_flow_cam"].find("frame_id").text == "flow_rangefinder_link"
    assert G3_ARENA_SDF.is_file()


def test_thermal_image_to_celsius_grid_mono16():
    # Ambient 23.5 C = 296.65 K -> 29665; Survivor 37.0 C = 310.15 K -> 31015
    arr = np.full((24, 32), 29665, dtype=np.uint16)
    arr[10:14, 14:18] = 31015

    msg = Image()
    msg.width = 32
    msg.height = 24
    msg.encoding = "mono16"
    msg.data = arr.tobytes()

    res = thermal_image_to_celsius_grid(msg, kelvin_scale=0.01)
    assert res is not None
    grid, t_min, t_max = res
    assert grid.shape == (24, 32)
    assert t_min == pytest.approx(23.5, abs=0.02)
    assert t_max == pytest.approx(37.0, abs=0.02)


def test_scan_to_downward_range_accepts_valid_and_rejects_invalid():
    scan = LaserScan()
    scan.header.stamp = Time(sec=5, nanosec=100)
    scan.header.frame_id = "flow_rangefinder_link"
    scan.ranges = [1.45]

    out = scan_to_downward_range(scan, "flow_rangefinder_link", 0.04, 8.0)
    assert out is not None
    assert out.header.frame_id == "flow_rangefinder_link"
    assert out.header.stamp.sec == 5
    assert out.range == pytest.approx(1.45)

    for bad_val in (float("nan"), float("inf"), 0.01, 15.0):
        scan.ranges = [bad_val]
        assert scan_to_downward_range(scan, "flow_rangefinder_link", 0.04, 8.0) is None


def test_optical_flow_shift_and_body_flu_sign():
    # Textured synthetic floor image (64x64) with crisp grid lines/corners
    base = np.zeros((64, 64), dtype=np.uint8)
    base[::8, :] = 180
    base[:, ::8] = 180
    base[20:26, 20:26] = 240
    base[40:46, 36:42] = 240

    # Forward drone motion (+X_body) shifts ground features toward -v (up in image, dv = -3 px)
    shifted_fwd = np.roll(base, shift=(-3, 0), axis=(0, 1))
    du, dv, q = estimate_optical_flow_shift(base, shifted_fwd)
    assert q >= 80
    assert abs(du) < 0.5
    assert dv == pytest.approx(-3.0, abs=0.6)
    ix, iy = flow_pixels_to_rad(du, dv, fx=80.0, fy=80.0)
    assert ix > 0.02  # Positive integrated_x -> forward velocity
    assert abs(iy) < 0.01

    # Leftward drone motion (+Y_body) shifts ground features toward +u (right in image, du = +3 px)
    shifted_left = np.roll(base, shift=(0, 3), axis=(0, 1))
    du_l, dv_l, q_l = estimate_optical_flow_shift(base, shifted_left)
    assert q_l >= 80
    assert du_l == pytest.approx(3.0, abs=0.6)
    ix_l, iy_l = flow_pixels_to_rad(du_l, dv_l, fx=80.0, fy=80.0)
    assert abs(ix_l) < 0.01
    assert iy_l > 0.02  # Positive integrated_y -> leftward velocity
