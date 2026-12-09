#!/usr/bin/env python3
"""Gazebo Jetty sensor adapter bridging thermal, camera health, rangefinder, and optical flow to ROS 2."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from mavros_msgs.msg import OpticalFlowRad
from nidar_interfaces.msg import ComponentHealth, ThermalFrame
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan, Range


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _ironbow_rgb(grid: np.ndarray, t_min: float = 20.0, t_max: float = 42.0) -> np.ndarray:
    norm = np.clip((grid - t_min) / max(t_max - t_min, 1e-3), 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip((norm - 0.35) * 2.0, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(norm - 0.25) * 2.5, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def thermal_image_to_celsius_grid(
    msg: Image, kelvin_scale: float = 0.01, default_offset_k: float = 273.15
) -> Optional[Tuple[np.ndarray, float, float]]:
    """Convert Gazebo L16 (mono16/16UC1) thermal image to a Celsius float32 grid."""
    if msg.width <= 0 or msg.height <= 0 or not msg.data:
        return None
    n_px = int(msg.height) * int(msg.width)
    enc = msg.encoding.lower()
    if enc in ("mono16", "16uc1"):
        if len(msg.data) != n_px * 2:
            return None
        raw = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
        grid = raw.astype(np.float32) * float(kelvin_scale) - float(default_offset_k)
    elif enc == "mono8":
        if len(msg.data) != n_px:
            return None
        raw8 = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width))
        grid = raw8.astype(np.float32) * 3.0 - float(default_offset_k)
    else:
        return None

    finite = grid[np.isfinite(grid)]
    if finite.size == 0:
        return None
    return grid, float(np.min(finite)), float(np.max(finite))


def scan_to_downward_range(
    msg: LaserScan,
    expected_frame: str = "flow_rangefinder_link",
    min_range_m: float = 0.04,
    max_range_m: float = 8.0,
) -> Optional[Range]:
    """Convert single-beam downward Gazebo LaserScan into a validated sensor_msgs/Range."""
    if not msg.ranges:
        return None
    val = float(msg.ranges[len(msg.ranges) // 2])
    if not math.isfinite(val) or val < min_range_m or val > max_range_m:
        return None

    out = Range()
    out.header = msg.header
    out.header.frame_id = expected_frame or msg.header.frame_id
    out.radiation_type = Range.INFRARED
    out.field_of_view = 0.035
    out.min_range = float(min_range_m)
    out.max_range = float(max_range_m)
    out.range = float(val)
    return out


def image_msg_to_gray(msg: Image) -> Optional[np.ndarray]:
    """Decode mono8/rgb8/bgr8 Image into 2D uint8 grayscale array."""
    if msg.width <= 0 or msg.height <= 0 or not msg.data:
        return None
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding.lower()
    if enc in ("mono8", "8uc1"):
        if len(msg.data) != h * w:
            return None
        return np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w))
    if enc in ("rgb8", "bgr8"):
        if len(msg.data) != h * w * 3:
            return None
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))
        if enc == "rgb8":
            return (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
        return (0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]).astype(np.uint8)
    return None


def estimate_optical_flow_shift(
    prev_gray: np.ndarray, curr_gray: np.ndarray
) -> Tuple[float, float, int]:
    """Estimate pixel shift (du, dv) from prev_gray to curr_gray and confidence quality [0..255]."""
    if prev_gray.shape != curr_gray.shape or prev_gray.ndim != 2:
        return 0.0, 0.0, 0
    try:
        import cv2  # type: ignore

        pts0 = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=40, qualityLevel=0.05, minDistance=4, blockSize=5
        )
        if pts0 is not None and len(pts0) >= 4:
            pts1, status, _err = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, pts0, None, winSize=(15, 15), maxLevel=2
            )
            if pts1 is not None and status is not None:
                good = status.reshape(-1) == 1
                if int(np.count_nonzero(good)) >= 4:
                    deltas = (pts1[good] - pts0[good]).reshape(-1, 2)
                    du = float(np.median(deltas[:, 0]))
                    dv = float(np.median(deltas[:, 1]))
                    inlier_ratio = float(np.count_nonzero(good)) / float(len(pts0))
                    quality = max(80, min(255, int(round(120 + 135 * inlier_ratio))))
                    return du, dv, quality

        # Fallback: FFT phase correlation when distinct corners are sparse
        shift, response = cv2.phaseCorrelate(
            prev_gray.astype(np.float32), curr_gray.astype(np.float32)
        )
        du, dv = float(shift[0]), float(shift[1])
        if not (math.isfinite(du) and math.isfinite(dv) and math.isfinite(response)):
            return 0.0, 0.0, 0
        if float(np.std(curr_gray)) < 1.5:
            return 0.0, 0.0, 20
        quality = max(50, min(255, int(round(60 + 195 * min(1.0, max(0.0, response))))))
        return du, dv, quality
    except ImportError:
        return 0.0, 0.0, 0


def flow_pixels_to_rad(du: float, dv: float, fx: float, fy: float) -> Tuple[float, float]:
    """Convert downward-camera pixel flow (du, dv) to body-FLU integrated_x/y radians."""
    if fx <= 0.0 or fy <= 0.0 or not (math.isfinite(du) and math.isfinite(dv)):
        return 0.0, 0.0
    # Camera mounted pitch +90 deg (+X_cam = -Z_body, +Y_cam = +Y_body, +Z_cam = -X_body):
    # Forward drone motion (+X_body) shifts ground features along -v (dv < 0).
    # Left drone motion (+Y_body) shifts ground features along +u (du > 0).
    integrated_x = -float(dv) / float(fy)
    integrated_y = float(du) / float(fx)
    return integrated_x, integrated_y


class GzSensorBridgeNode(Node):
    """Bridges Gazebo thermal, downward rangefinder, optical flow, and sensor health."""

    def __init__(self) -> None:
        super().__init__("gz_sensor_bridge_node")

        self.declare_parameter("thermal_frame_id", "thermal_optical_frame")
        self.declare_parameter("thermal_kelvin_scale", 0.01)
        self.declare_parameter("flow_frame_id", "flow_rangefinder_link")
        self.declare_parameter("range_min_m", 0.04)
        self.declare_parameter("range_max_m", 8.0)
        self.declare_parameter("flow_hfov_rad", 0.733038)
        self.declare_parameter("camera_timeout_sec", 1.5)
        self.declare_parameter("thermal_timeout_sec", 1.5)

        self._thermal_frame = str(self.get_parameter("thermal_frame_id").value)
        self._kelvin_scale = float(self.get_parameter("thermal_kelvin_scale").value)
        self._flow_frame = str(self.get_parameter("flow_frame_id").value)
        self._range_min = float(self.get_parameter("range_min_m").value)
        self._range_max = float(self.get_parameter("range_max_m").value)
        self._flow_hfov = float(self.get_parameter("flow_hfov_rad").value)
        self._cam_timeout = float(self.get_parameter("camera_timeout_sec").value)
        self._therm_timeout = float(self.get_parameter("thermal_timeout_sec").value)

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        # G3.3 Thermal outputs
        self._therm_grid_pub = self.create_publisher(
            ThermalFrame, "/nidar/thermal/temp_grid", qos_profile_sensor_data
        )
        self._therm_img_pub = self.create_publisher(
            Image, "/nidar/thermal/image_raw", qos_profile_sensor_data
        )

        # G3.5 Downward rangefinder & optical flow outputs (MAVROS plugins disabled in G3 config)
        self._range_pub = self.create_publisher(
            Range, "/mavros/rangefinder/rangefinder", qos_profile_sensor_data
        )
        self._flow_pub = self.create_publisher(
            OpticalFlowRad, "/mavros/px4flow/raw/optical_flow_rad", qos_profile_sensor_data
        )

        # Sensor health monitors
        self._cam_health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/camera", reliable_qos
        )
        self._therm_health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/thermal", reliable_qos
        )

        # Subscriptions from ros_gz_bridge topics
        self.create_subscription(
            Image, "/nidar/camera/image_raw", self._rgb_cam_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, "/nidar/sim/thermal_raw", self._thermal_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, "/nidar/sim/rangefinder_raw", self._range_scan_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, "/nidar/sim/flow_image_raw", self._flow_img_cb, qos_profile_sensor_data
        )

        self._last_rgb_time = None
        self._last_thermal_time = None
        self._last_range_m: Optional[float] = None
        self._last_range_stamp_s: Optional[float] = None
        self._prev_flow_gray: Optional[np.ndarray] = None
        self._prev_flow_stamp_s: Optional[float] = None

        self.create_timer(1.0, self._publish_health)
        self.get_logger().info("Gazebo sensor bridge node initialized (thermal, rangefinder, optical flow).")

    def _rgb_cam_cb(self, msg: Image) -> None:
        if msg.width > 0 and msg.height > 0 and len(msg.data) > 0:
            self._last_rgb_time = self.get_clock().now()

    def _thermal_cb(self, msg: Image) -> None:
        parsed = thermal_image_to_celsius_grid(msg, kelvin_scale=self._kelvin_scale)
        if parsed is None:
            return
        grid, t_min, t_max = parsed
        self._last_thermal_time = self.get_clock().now()

        frame = ThermalFrame()
        frame.header = msg.header
        frame.header.frame_id = self._thermal_frame
        frame.height = int(grid.shape[0])
        frame.width = int(grid.shape[1])
        frame.temperatures_c = grid.flatten().astype(float).tolist()
        frame.min_temp_c = t_min
        frame.max_temp_c = t_max
        self._therm_grid_pub.publish(frame)

        rgb = _ironbow_rgb(grid)
        img_out = Image()
        img_out.header = frame.header
        img_out.height = frame.height
        img_out.width = frame.width
        img_out.encoding = "rgb8"
        img_out.is_bigendian = False
        img_out.step = int(frame.width * 3)
        img_out.data = rgb.tobytes()
        self._therm_img_pub.publish(img_out)

    def _range_scan_cb(self, msg: LaserScan) -> None:
        rng = scan_to_downward_range(
            msg,
            expected_frame=self._flow_frame,
            min_range_m=self._range_min,
            max_range_m=self._range_max,
        )
        if rng is None:
            return
        self._last_range_m = rng.range
        self._last_range_stamp_s = stamp_to_sec(rng.header.stamp)
        self._range_pub.publish(rng)

    def _flow_img_cb(self, msg: Image) -> None:
        gray = image_msg_to_gray(msg)
        if gray is None:
            return
        now_s = stamp_to_sec(msg.header.stamp)
        if self._prev_flow_gray is None or self._prev_flow_stamp_s is None:
            self._prev_flow_gray = gray
            self._prev_flow_stamp_s = now_s
            return

        dt_s = now_s - self._prev_flow_stamp_s
        if not math.isfinite(dt_s) or dt_s <= 1e-4:
            self._prev_flow_gray = gray
            self._prev_flow_stamp_s = now_s
            return

        du, dv, quality = estimate_optical_flow_shift(self._prev_flow_gray, gray)
        self._prev_flow_gray = gray
        self._prev_flow_stamp_s = now_s

        fx = (msg.width * 0.5) / max(math.tan(self._flow_hfov * 0.5), 1e-3)
        int_x, int_y = flow_pixels_to_rad(du, dv, fx, fx)
        if not (math.isfinite(int_x) and math.isfinite(int_y)):
            return

        dist = -1.0
        dt_dist_us = 0
        if self._last_range_m is not None and self._last_range_stamp_s is not None:
            age_d = abs(now_s - self._last_range_stamp_s)
            if age_d < 0.5:
                dist = float(self._last_range_m)
                dt_dist_us = int(max(0, round(age_d * 1e6)))

        flow_msg = OpticalFlowRad()
        flow_msg.header = msg.header
        flow_msg.header.frame_id = self._flow_frame
        flow_msg.integration_time_us = int(max(1, round(dt_s * 1e6)))
        flow_msg.integrated_x = float(int_x)
        flow_msg.integrated_y = float(int_y)
        flow_msg.integrated_xgyro = 0.0
        flow_msg.integrated_ygyro = 0.0
        flow_msg.integrated_zgyro = 0.0
        flow_msg.temperature = 2500
        flow_msg.quality = int(quality)
        flow_msg.time_delta_distance_us = dt_dist_us
        flow_msg.distance = float(dist)
        self._flow_pub.publish(flow_msg)

    def _publish_health(self) -> None:
        now = self.get_clock().now()
        stamp = now.to_msg()

        cam_h = ComponentHealth()
        cam_h.component_name = "camera"
        cam_h.stamp = stamp
        if self._last_rgb_time is None:
            cam_h.status = ComponentHealth.WARN
            cam_h.detail = "Waiting for Gazebo RGB frames"
        else:
            age = (now - self._last_rgb_time).nanoseconds / 1e9
            if 0.0 <= age < self._cam_timeout:
                cam_h.status = ComponentHealth.OK
                cam_h.detail = "Gazebo RGB camera streaming"
            else:
                cam_h.status = ComponentHealth.ERROR
                cam_h.detail = f"Gazebo RGB stale ({age:.2f}s)"
        self._cam_health_pub.publish(cam_h)

        th_h = ComponentHealth()
        th_h.component_name = "thermal"
        th_h.stamp = stamp
        if self._last_thermal_time is None:
            th_h.status = ComponentHealth.WARN
            th_h.detail = "Waiting for Gazebo thermal frames"
        else:
            age = (now - self._last_thermal_time).nanoseconds / 1e9
            if 0.0 <= age < self._therm_timeout:
                th_h.status = ComponentHealth.OK
                th_h.detail = "Gazebo MLX90640 thermal streaming"
            else:
                th_h.status = ComponentHealth.ERROR
                th_h.detail = f"Gazebo thermal stale ({age:.2f}s)"
        self._therm_health_pub.publish(th_h)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = GzSensorBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
