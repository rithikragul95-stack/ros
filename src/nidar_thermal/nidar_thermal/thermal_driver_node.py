"""Thermal camera driver (MLX90640 / FLIR Lepton) with mock heat-signature mode."""

import math
from typing import List, Optional

from geometry_msgs.msg import PoseStamped
from nidar_interfaces.msg import ComponentHealth, ThermalFrame
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image

try:
    from nidar_lidar.mock_world import MOCK_SURVIVORS, has_line_of_sight
except ImportError:
    MOCK_SURVIVORS = [(0.8, 3.8), (-4.2, 3.2), (4.6, 3.4), (-4.0, -3.2), (4.2, -3.4), (0.0, -3.8)]

    def has_line_of_sight(x1: float, y1: float, x2: float, y2: float) -> bool:
        return True


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _ironbow_rgb(grid: np.ndarray, t_min: float = 20.0, t_max: float = 42.0) -> np.ndarray:
    """Map Celsius grid to simple false-color RGB image (H, W, 3)."""
    norm = np.clip((grid - t_min) / max(t_max - t_min, 1e-3), 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip((norm - 0.35) * 2.0, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(norm - 0.25) * 2.5, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


class ThermalDriverNode(Node):
    """Publishes /nidar/thermal/temp_grid and /nidar/thermal/image_raw."""

    def __init__(self) -> None:
        super().__init__("thermal_driver_node")

        self.declare_parameter("mock_mode", False)
        self.declare_parameter("sensor_type", "mlx90640")
        self.declare_parameter("i2c_bus", 1)
        self.declare_parameter("i2c_address", 0x33)
        self.declare_parameter("frame_id", "thermal_optical_frame")
        self.declare_parameter("width", 32)
        self.declare_parameter("height", 24)
        self.declare_parameter("fps", 8.0)
        self.declare_parameter("hfov_deg", 55.0)
        self.declare_parameter("lepton_device", "/dev/video2")

        self._mock_mode = bool(self.get_parameter("mock_mode").value)
        self._sensor_type = str(self.get_parameter("sensor_type").value).lower()
        self._i2c_address = int(self.get_parameter("i2c_address").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._width = int(self.get_parameter("width").value)
        self._height = int(self.get_parameter("height").value)
        self._fps = float(self.get_parameter("fps").value)
        self._hfov_rad = math.radians(float(self.get_parameter("hfov_deg").value))
        self._lepton_device = str(self.get_parameter("lepton_device").value)

        self._grid_pub = self.create_publisher(
            ThermalFrame, "/nidar/thermal/temp_grid", qos_profile_sensor_data
        )
        self._img_pub = self.create_publisher(
            Image, "/nidar/thermal/image_raw", qos_profile_sensor_data
        )
        health_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/thermal", health_qos
        )

        self._mlx = None
        self._lepton_cap = None
        self._mock_pose = (0.0, 0.0, 0.0)
        self._last_frame_time = None

        if self._mock_mode:
            self.create_subscription(
                PoseStamped, "/nidar/mock/true_pose", self._mock_pose_cb, qos_profile_sensor_data
            )
            self.get_logger().info("Thermal driver started in MOCK heat-signature mode.")
        else:
            self._init_hardware()

        self.create_timer(1.0 / max(self._fps, 1.0), self._read_tick)
        self.create_timer(1.0, self._publish_health)

    def _init_hardware(self) -> None:
        if self._sensor_type == "mlx90640":
            try:
                import adafruit_mlx90640  # type: ignore
                import board  # type: ignore
                import busio  # type: ignore

                i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
                mlx = adafruit_mlx90640.MLX90640(i2c, address=self._i2c_address)
                mlx.refresh_rate = adafruit_mlx90640.RefreshRate.REFRESH_8_HZ
                self._mlx = mlx
                self.get_logger().info(f"Initialized MLX90640 at I2C 0x{self._i2c_address:02x}.")
                return
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"Failed to init MLX90640: {exc}")
                return

        if self._sensor_type == "lepton":
            try:
                import cv2  # type: ignore

                cap = cv2.VideoCapture(self._lepton_device, cv2.CAP_V4L2)
                if cap.isOpened():
                    self._lepton_cap = cap
                    self.get_logger().info(f"Opened FLIR Lepton UVC device {self._lepton_device}.")
                else:
                    self.get_logger().error(f"Failed to open Lepton device {self._lepton_device}.")
            except ImportError:
                self.get_logger().error("OpenCV required for FLIR Lepton UVC capture.")

    def _mock_pose_cb(self, msg: PoseStamped) -> None:
        q = msg.pose.orientation
        self._mock_pose = (
            msg.pose.position.x,
            msg.pose.position.y,
            _yaw_from_quat(q.x, q.y, q.z, q.w),
        )

    def _generate_mock_grid(self) -> np.ndarray:
        grid = np.full((self._height, self._width), 23.5, dtype=np.float32)
        dx_pos, dy_pos, yaw = self._mock_pose
        fx = (self._width * 0.5) / math.tan(self._hfov_rad * 0.5)
        cx = self._width * 0.5
        cy = self._height * 0.5

        yy, xx = np.mgrid[0 : self._height, 0 : self._width]
        for sx, sy in MOCK_SURVIVORS:
            vx = sx - dx_pos
            vy = sy - dy_pos
            dist = math.hypot(vx, vy)
            if dist < 0.4 or dist > 5.5:
                continue
            bearing = math.atan2(vy, vx) - yaw
            bearing = math.atan2(math.sin(bearing), math.cos(bearing))
            if abs(bearing) > (self._hfov_rad * 0.48):
                continue
            if not has_line_of_sight(dx_pos, dy_pos, sx, sy):
                continue

            forward = dist * math.cos(bearing)
            lateral = -dist * math.sin(bearing)
            u = cx + fx * (lateral / max(forward, 0.1))
            sigma = max(1.2, 3.5 / max(forward, 0.5))
            blob = 13.7 * np.exp(-(((xx - u) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))
            grid = np.maximum(grid, 23.5 + blob.astype(np.float32))
        return grid

    def _read_hardware_grid(self) -> Optional[np.ndarray]:
        if self._mlx is not None:
            buf = [0.0] * (self._width * self._height)
            try:
                self._mlx.getFrame(buf)
                return np.array(buf, dtype=np.float32).reshape((self._height, self._width))
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(f"MLX90640 read error: {exc}")
                return None

        if self._lepton_cap is not None:
            ok, raw = self._lepton_cap.read()
            if not ok or raw is None:
                return None
            # Convert Y16 centi-Kelvin or 8-bit grayscale to approximate Celsius
            if raw.dtype == np.uint16:
                temps = (raw.astype(np.float32) / 100.0) - 273.15
            else:
                gray = raw[:, :, 0] if raw.ndim == 3 else raw
                temps = 20.0 + (gray.astype(np.float32) / 255.0) * 22.0
            self._height, self._width = temps.shape[:2]
            return temps
        return None

    def _read_tick(self) -> None:
        grid = self._generate_mock_grid() if self._mock_mode else self._read_hardware_grid()
        if grid is None:
            return

        now = self.get_clock().now()
        stamp = now.to_msg()
        self._last_frame_time = now

        frame_msg = ThermalFrame()
        frame_msg.header.stamp = stamp
        frame_msg.header.frame_id = self._frame_id
        frame_msg.height = int(grid.shape[0])
        frame_msg.width = int(grid.shape[1])
        frame_msg.temperatures_c = grid.flatten().astype(float).tolist()
        frame_msg.min_temp_c = float(np.min(grid))
        frame_msg.max_temp_c = float(np.max(grid))
        self._grid_pub.publish(frame_msg)

        rgb = _ironbow_rgb(grid)
        img_msg = Image()
        img_msg.header.stamp = stamp
        img_msg.header.frame_id = self._frame_id
        img_msg.height = int(rgb.shape[0])
        img_msg.width = int(rgb.shape[1])
        img_msg.encoding = "rgb8"
        img_msg.is_bigendian = False
        img_msg.step = int(rgb.shape[1] * 3)
        img_msg.data = rgb.tobytes()
        self._img_pub.publish(img_msg)

    def _publish_health(self) -> None:
        health = ComponentHealth()
        health.component_name = "thermal"
        now = self.get_clock().now()
        health.stamp = now.to_msg()
        if self._last_frame_time is None:
            health.status = ComponentHealth.WARN if self._mock_mode else ComponentHealth.ERROR
            health.detail = "Waiting for thermal frames"
        else:
            age = (now - self._last_frame_time).nanoseconds / 1e9
            if age < 1.5:
                health.status = ComponentHealth.OK
                health.detail = f"Thermal ({self._sensor_type}) streaming" + (
                    " (mock)" if self._mock_mode else ""
                )
            else:
                health.status = ComponentHealth.ERROR
                health.detail = f"Thermal frame stale ({age:.2f}s)"
        self._health_pub.publish(health)

    def destroy_node(self) -> None:
        if self._lepton_cap is not None:
            self._lepton_cap.release()
        super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ThermalDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

