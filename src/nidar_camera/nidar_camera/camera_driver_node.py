"""Caddx Ratel 2 CVBS-to-USB V4L2 camera driver with deinterlacing and mock rendering."""

import math
from typing import List, Optional

from geometry_msgs.msg import PoseStamped
from nidar_interfaces.msg import ComponentHealth
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

try:
    from nidar_lidar.mock_world import MOCK_SURVIVORS, has_line_of_sight
except ImportError:
    MOCK_SURVIVORS = [(0.8, 3.8), (-4.2, 3.2), (4.6, 3.4), (-4.0, -3.2), (4.2, -3.4), (0.0, -3.8)]

    def has_line_of_sight(x1: float, y1: float, x2: float, y2: float) -> bool:
        return True


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _deinterlace_bob_blend(frame: np.ndarray) -> np.ndarray:
    """Blend odd/even scanlines to reduce CVBS interlacing combing."""
    out = frame.copy()
    if frame.shape[0] >= 3:
        out[1:-1:2] = ((frame[:-2:2].astype(np.uint16) + frame[2::2].astype(np.uint16)) // 2).astype(
            np.uint8
        )
    return out


class CameraDriverNode(Node):
    """Publishes /nidar/camera/image_raw and /nidar/camera/camera_info."""

    def __init__(self) -> None:
        super().__init__("camera_driver_node")

        self.declare_parameter("mock_mode", False)
        self.declare_parameter("device_index", 0)
        self.declare_parameter("device_path", "/dev/video0")
        self.declare_parameter("frame_id", "camera_optical_frame")
        self.declare_parameter("tv_standard", "PAL")
        self.declare_parameter("width", 720)
        self.declare_parameter("height", 576)
        self.declare_parameter("fps", 25.0)
        self.declare_parameter("deinterlace", True)
        self.declare_parameter("hfov_deg", 110.0)
        self.declare_parameter("distortion_coefficients", [0.0, 0.0, 0.0, 0.0, 0.0])

        self._mock_mode = bool(self.get_parameter("mock_mode").value)
        self._device_index = int(self.get_parameter("device_index").value)
        self._device_path = str(self.get_parameter("device_path").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._tv_standard = str(self.get_parameter("tv_standard").value).upper()
        self._width = int(self.get_parameter("width").value)
        self._height = int(self.get_parameter("height").value)
        self._fps = float(self.get_parameter("fps").value)
        self._deinterlace = bool(self.get_parameter("deinterlace").value)
        self._hfov_rad = math.radians(float(self.get_parameter("hfov_deg").value))
        self._dist_coeffs = [float(v) for v in self.get_parameter("distortion_coefficients").value]
        self._read_failures = 0

        if self._tv_standard == "NTSC" and self._height == 576:
            self._height = 480
            if self._fps == 25.0:
                self._fps = 30.0

        self._img_pub = self.create_publisher(Image, "/nidar/camera/image_raw", qos_profile_sensor_data)
        self._info_pub = self.create_publisher(
            CameraInfo, "/nidar/camera/camera_info", qos_profile_sensor_data
        )
        health_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._health_pub = self.create_publisher(ComponentHealth, "/nidar/health/camera", health_qos)

        self._cap = None
        self._cv2 = None
        self._last_frame_time = None
        self._mock_pose = (0.0, 0.0, 0.0)

        if self._mock_mode:
            self.create_subscription(
                PoseStamped, "/nidar/mock/true_pose", self._mock_pose_cb, qos_profile_sensor_data
            )
            self.get_logger().info("Caddx Ratel 2 CVBS node started in MOCK mode.")
        else:
            self._open_v4l2_capture()

        self.create_timer(1.0 / max(self._fps, 1.0), self._capture_tick)
        self.create_timer(1.0, self._publish_health)

    def _open_v4l2_capture(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            self.get_logger().error("OpenCV (cv2) not installed; camera capture unavailable.")
            return

        self._cv2 = cv2
        cap = cv2.VideoCapture(self._device_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self._device_index)
        if not cap.isOpened():
            self.get_logger().error(
                f"Failed to open CVBS-to-USB capture device {self._device_path} (index {self._device_index})."
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self.get_logger().info(
            f"Opened Caddx Ratel 2 CVBS-to-USB ({self._tv_standard} {self._width}x{self._height}@{self._fps:.1f})."
        )

    def _mock_pose_cb(self, msg: PoseStamped) -> None:
        q = msg.pose.orientation
        self._mock_pose = (
            msg.pose.position.x,
            msg.pose.position.y,
            _yaw_from_quat(q.x, q.y, q.z, q.w),
        )

    def _build_camera_info(self, stamp) -> CameraInfo:
        fx = (self._width * 0.5) / math.tan(self._hfov_rad * 0.5)
        fy = fx
        cx = self._width * 0.5
        cy = self._height * 0.5

        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = self._frame_id
        info.width = self._width
        info.height = self._height
        info.distortion_model = "plumb_bob"
        info.d = self._dist_coeffs if len(self._dist_coeffs) == 5 else [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def _render_mock_frame(self) -> np.ndarray:
        frame = np.full((self._height, self._width, 3), (45, 48, 52), dtype=np.uint8)
        # Floor horizon shading
        frame[self._height // 2 :, :] = (65, 68, 72)

        dx_pos, dy_pos, yaw = self._mock_pose
        fx = (self._width * 0.5) / math.tan(self._hfov_rad * 0.5)
        cx = self._width * 0.5
        cy = self._height * 0.5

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
            lateral = -dist * math.sin(bearing)  # +right in optical frame
            u = int(cx + fx * (lateral / max(forward, 0.1)))
            box_h = int(min(self._height * 0.75, max(36, (1.5 * fx) / max(forward, 0.3))))
            box_w = max(20, int(box_h * 0.45))

            x0 = max(0, u - box_w // 2)
            x1 = min(self._width - 1, u + box_w // 2)
            y0 = max(0, int(cy - box_h * 0.35))
            y1 = min(self._height - 1, y0 + box_h)
            if x1 > x0 and y1 > y0:
                # High-visibility rescue vest orange-red silhouette (BGR: 25, 95, 240)
                frame[y0:y1, x0:x1] = (25, 95, 240)
                head_y1 = min(y1, y0 + max(8, box_h // 5))
                hx0 = max(x0, u - box_w // 4)
                hx1 = min(x1, u + box_w // 4)
                frame[y0:head_y1, hx0:hx1] = (170, 195, 225)
        return frame

    def _capture_tick(self) -> None:
        if self._mock_mode:
            frame = self._render_mock_frame()
        else:
            if self._cap is None:
                return
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._read_failures += 1
                if self._read_failures == 25:
                    self.get_logger().warning("CVBS-to-USB capture stalled; attempting reopen.")
                    self._cap.release()
                    self._cap = None
                    self._open_v4l2_capture()
                return
            self._read_failures = 0
            if self._deinterlace:
                frame = _deinterlace_bob_blend(frame)
            if frame.shape[1] != self._width or frame.shape[0] != self._height:
                if self._cv2 is not None:
                    frame = self._cv2.resize(frame, (self._width, self._height))

        now = self.get_clock().now()
        stamp = now.to_msg()
        self._last_frame_time = now

        img_msg = Image()
        img_msg.header.stamp = stamp
        img_msg.header.frame_id = self._frame_id
        img_msg.height = int(frame.shape[0])
        img_msg.width = int(frame.shape[1])
        img_msg.encoding = "bgr8"
        img_msg.is_bigendian = False
        img_msg.step = int(frame.shape[1] * 3)
        img_msg.data = frame.tobytes()

        self._img_pub.publish(img_msg)
        self._info_pub.publish(self._build_camera_info(stamp))

    def _publish_health(self) -> None:
        health = ComponentHealth()
        health.component_name = "camera"
        now = self.get_clock().now()
        health.stamp = now.to_msg()
        if self._last_frame_time is None:
            health.status = ComponentHealth.WARN if self._mock_mode else ComponentHealth.ERROR
            health.detail = "Waiting for Caddx Ratel 2 CVBS frames"
        else:
            age = (now - self._last_frame_time).nanoseconds / 1e9
            if age < 1.0:
                health.status = ComponentHealth.OK
                health.detail = "Caddx Ratel 2 CVBS streaming" + (" (mock)" if self._mock_mode else "")
            else:
                health.status = ComponentHealth.ERROR
                health.detail = f"Camera frame stale ({age:.2f}s)"
        self._health_pub.publish(health)

    def destroy_node(self) -> None:
        if self._cap is not None:
            self._cap.release()
        super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = CameraDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

