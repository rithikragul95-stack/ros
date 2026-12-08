"""YDLIDAR G2 driver wrapper, scan sector filter, health monitor, and mock raycaster."""

import math
from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseStamped
from nidar_interfaces.msg import ComponentHealth
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from nidar_lidar.mock_world import raycast_2d


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _norm_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def is_angle_masked(angle_rad: float, blind_sectors: List[Tuple[float, float]]) -> bool:
    """Return True if normalized angle falls inside any [start, end] blind sector (supports wrap-around)."""
    a = _norm_angle(angle_rad)
    for start, end in blind_sectors:
        s = _norm_angle(start)
        e = _norm_angle(end)
        if s <= e:
            if s <= a <= e:
                return True
        elif a >= s or a <= e:
            return True
    return False


class LidarDriverNode(Node):
    """Provides /scan from YDLIDAR G2 hardware, /scan_raw relay, or mock raycasting."""

    def __init__(self) -> None:
        super().__init__("lidar_driver_node")

        self.declare_parameter("mock_mode", False)
        self.declare_parameter("port", "/dev/ydlidar")
        self.declare_parameter("baudrate", 230400)
        self.declare_parameter("frame_id", "lidar_link")
        self.declare_parameter("scan_frequency_hz", 10.0)
        self.declare_parameter("range_min_m", 0.18)
        self.declare_parameter("range_max_m", 12.0)
        blind_param = self.declare_parameter(
            "blind_sectors_deg", Parameter.Type.DOUBLE_ARRAY
        )

        self._mock_mode = bool(self.get_parameter("mock_mode").value)
        self._port = str(self.get_parameter("port").value)
        self._baudrate = int(self.get_parameter("baudrate").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._scan_hz = float(self.get_parameter("scan_frequency_hz").value)
        self._range_min = float(self.get_parameter("range_min_m").value)
        self._range_max = float(self.get_parameter("range_max_m").value)
        blind_deg = (
            []
            if blind_param.type_ == Parameter.Type.NOT_SET
            else list(blind_param.value)
        )
        self._blind_sectors = self._parse_sectors(blind_deg)

        self._scan_pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        health_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._health_pub = self.create_publisher(ComponentHealth, "/nidar/health/lidar", health_qos)

        self._mock_x = 0.0
        self._mock_y = 0.0
        self._mock_yaw = 0.0
        self._last_scan_time = None
        self._ydlidar_laser = None

        if self._mock_mode:
            self.create_subscription(
                PoseStamped, "/nidar/mock/true_pose", self._mock_pose_cb, qos_profile_sensor_data
            )
            self.create_timer(1.0 / max(self._scan_hz, 1.0), self._publish_mock_scan)
            self.get_logger().info("YDLIDAR G2 node started in MOCK raycast mode.")
        else:
            if not self._init_ydlidar_sdk():
                self.create_subscription(
                    LaserScan, "/scan_raw", self._raw_scan_cb, qos_profile_sensor_data
                )
                self.get_logger().info(
                    "ydlidar Python SDK unavailable; filtering /scan_raw from ydlidar_ros2_driver."
                )
            else:
                self.create_timer(1.0 / max(self._scan_hz, 1.0), self._poll_ydlidar_sdk)

        self.create_timer(1.0, self._publish_health)

    @staticmethod
    def _parse_sectors(flat_deg: List[float]) -> List[Tuple[float, float]]:
        sectors: List[Tuple[float, float]] = []
        for idx in range(0, len(flat_deg) - 1, 2):
            sectors.append((math.radians(flat_deg[idx]), math.radians(flat_deg[idx + 1])))
        return sectors

    def _init_ydlidar_sdk(self) -> bool:
        try:
            import ydlidar  # type: ignore
        except ImportError:
            return False

        laser = ydlidar.CYdLidar()
        laser.setlidaropt(ydlidar.LidarPropSerialPort, self._port)
        laser.setlidaropt(ydlidar.LidarPropSerialBaudrate, self._baudrate)
        laser.setlidaropt(ydlidar.LidarPropLidarType, ydlidar.TYPE_TRIANGLE)
        laser.setlidaropt(ydlidar.LidarPropDeviceType, ydlidar.YDLIDAR_TYPE_SERIAL)
        laser.setlidaropt(ydlidar.LidarPropScanFrequency, self._scan_hz)
        laser.setlidaropt(ydlidar.LidarPropSampleRate, 5)
        laser.setlidaropt(ydlidar.LidarPropSingleChannel, False)
        laser.setlidaropt(ydlidar.LidarPropMaxRange, self._range_max)
        laser.setlidaropt(ydlidar.LidarPropMinRange, self._range_min)
        if laser.initialize() and laser.turnOn():
            self._ydlidar_laser = (laser, ydlidar.LaserScan())
            self.get_logger().info(f"Connected to YDLIDAR G2 on {self._port} @ {self._baudrate}.")
            return True
        self.get_logger().error(f"Failed to initialize YDLIDAR G2 on {self._port}; falling back to /scan_raw.")
        return False

    def _poll_ydlidar_sdk(self) -> None:
        if self._ydlidar_laser is None:
            return
        laser, scan_data = self._ydlidar_laser
        if not laser.doProcessSimple(scan_data):
            return

        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.angle_min = float(scan_data.config.min_angle)
        msg.angle_max = float(scan_data.config.max_angle)
        msg.angle_increment = float(scan_data.config.angle_increment)
        msg.scan_time = float(scan_data.config.scan_time)
        msg.time_increment = float(scan_data.config.time_increment)
        msg.range_min = self._range_min
        msg.range_max = self._range_max

        ranges: List[float] = []
        intensities: List[float] = []
        for idx, pt in enumerate(scan_data.points):
            angle = msg.angle_min + idx * msg.angle_increment
            r = pt.range
            if (
                self._is_masked(angle)
                or not math.isfinite(r)
                or r < self._range_min
                or r > self._range_max
            ):
                r = math.inf
            ranges.append(float(r))
            intensities.append(float(pt.intensity))
        msg.ranges = ranges
        msg.intensities = intensities
        self._last_scan_time = self.get_clock().now()
        self._scan_pub.publish(msg)

    def _raw_scan_cb(self, msg: LaserScan) -> None:
        filtered = LaserScan()
        filtered.header = msg.header
        filtered.header.frame_id = self._frame_id
        filtered.angle_min = msg.angle_min
        filtered.angle_max = msg.angle_max
        filtered.angle_increment = msg.angle_increment
        filtered.time_increment = msg.time_increment
        filtered.scan_time = msg.scan_time
        filtered.range_min = self._range_min
        filtered.range_max = self._range_max
        filtered.intensities = list(msg.intensities)

        out_ranges: List[float] = []
        for i, r in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment
            if (
                self._is_masked(angle)
                or not math.isfinite(r)
                or r < self._range_min
                or r > self._range_max
            ):
                out_ranges.append(math.inf)
            else:
                out_ranges.append(r)
        filtered.ranges = out_ranges
        self._last_scan_time = self.get_clock().now()
        self._scan_pub.publish(filtered)

    def _mock_pose_cb(self, msg: PoseStamped) -> None:
        self._mock_x = msg.pose.position.x
        self._mock_y = msg.pose.position.y
        q = msg.pose.orientation
        self._mock_yaw = _yaw_from_quat(q.x, q.y, q.z, q.w)

    def _publish_mock_scan(self) -> None:
        num_beams = 360
        angle_inc = (2.0 * math.pi) / num_beams
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.angle_min = -math.pi
        msg.angle_max = math.pi - angle_inc
        msg.angle_increment = angle_inc
        msg.scan_time = 1.0 / max(self._scan_hz, 1.0)
        msg.time_increment = msg.scan_time / num_beams
        msg.range_min = self._range_min
        msg.range_max = self._range_max

        ranges: List[float] = []
        for i in range(num_beams):
            local_angle = msg.angle_min + i * angle_inc
            if self._is_masked(local_angle):
                ranges.append(math.inf)
                continue
            world_angle = self._mock_yaw + local_angle
            dist = raycast_2d(self._mock_x, self._mock_y, world_angle, self._range_max)
            if dist >= self._range_max - 1e-3 or dist < self._range_min:
                ranges.append(math.inf)
            else:
                ranges.append(float(dist))
        msg.ranges = ranges
        self._last_scan_time = self.get_clock().now()
        self._scan_pub.publish(msg)

    def _is_masked(self, angle_rad: float) -> bool:
        return is_angle_masked(angle_rad, self._blind_sectors)

    def _publish_health(self) -> None:
        health = ComponentHealth()
        health.component_name = "lidar"
        now = self.get_clock().now()
        health.stamp = now.to_msg()
        if self._last_scan_time is None:
            health.status = ComponentHealth.WARN
            health.detail = "Waiting for initial YDLIDAR G2 scan"
        else:
            age = (now - self._last_scan_time).nanoseconds / 1e9
            if age < 0.5:
                health.status = ComponentHealth.OK
                health.detail = "YDLIDAR G2 streaming" + (" (mock)" if self._mock_mode else "")
            else:
                health.status = ComponentHealth.ERROR
                health.detail = f"YDLIDAR G2 scan stale ({age:.2f}s)"
        self._health_pub.publish(health)

    def destroy_node(self) -> None:
        if self._ydlidar_laser is not None:
            laser, _ = self._ydlidar_laser
            laser.turnOff()
            laser.disconnecting()
        super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = LidarDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

