"""2D occupancy mapping manager, built-in mock raytrace mapper, and PGM/YAML map saver."""

from datetime import datetime
import math
from pathlib import Path
from typing import List, Optional

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_interfaces.srv import SaveMap
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _bresenham(x0: int, y0: int, x1: int, y1: int):
    """Yield integer grid coordinates along segment (x0, y0) -> (x1, y1)."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        yield x, y
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


class MappingManagerNode(Node):
    """Provides /nidar/mapping/save_map and optional built-in 2D occupancy grid SLAM."""

    def __init__(self) -> None:
        super().__init__("mapping_manager_node")

        self.declare_parameter("use_builtin_mapper", False)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("maps_dir", "maps")
        self.declare_parameter("resolution", 0.05)
        self.declare_parameter("map_width_m", 20.0)
        self.declare_parameter("map_height_m", 20.0)

        self._use_builtin = bool(self.get_parameter("use_builtin_mapper").value)
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._odom_frame = str(self.get_parameter("odom_frame").value)
        self._maps_dir = Path(str(self.get_parameter("maps_dir").value))
        self._res = float(self.get_parameter("resolution").value)
        self._width_cells = int(float(self.get_parameter("map_width_m").value) / self._res)
        self._height_cells = int(float(self.get_parameter("map_height_m").value) / self._res)
        self._origin_x = -0.5 * self._width_cells * self._res
        self._origin_y = -0.5 * self._height_cells * self._res

        self._latest_map: Optional[OccupancyGrid] = None
        self._pose = (0.0, 0.0, 0.0)
        self._has_odom = False
        self._log_odds = np.zeros((self._height_cells, self._width_cells), dtype=np.float32)
        self._observed = np.zeros((self._height_cells, self._width_cells), dtype=bool)

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        if self._use_builtin:
            self._map_pub = self.create_publisher(OccupancyGrid, "/map", map_qos)
            self._tf_broadcaster = TransformBroadcaster(self)
            self.create_subscription(Odometry, "/odom", self._odom_cb, 10)
            self.create_subscription(LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
            self.create_timer(0.5, self._publish_builtin_map)
            self.create_timer(0.05, self._publish_map_tf)
            self.get_logger().info("Mapping manager running with built-in 2D occupancy mapper.")
        else:
            self.create_subscription(OccupancyGrid, "/map", self._external_map_cb, map_qos)
            self.get_logger().info("Mapping manager monitoring external slam_toolbox /map.")

        self.create_service(SaveMap, "/nidar/mapping/save_map", self._save_map_srv)

    def _external_map_cb(self, msg: OccupancyGrid) -> None:
        self._latest_map = msg

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pose = (p.x, p.y, _yaw_from_quat(q.x, q.y, q.z, q.w))
        self._has_odom = True

    def _world_to_cell(self, wx: float, wy: float):
        gx = int(math.floor((wx - self._origin_x) / self._res))
        gy = int(math.floor((wy - self._origin_y) / self._res))
        return gx, gy

    def _in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self._width_cells and 0 <= gy < self._height_cells

    def _scan_cb(self, msg: LaserScan) -> None:
        if not self._has_odom:
            return
        ox, oy, yaw = self._pose
        ranges = np.asarray(msg.ranges[::2], dtype=np.float32)
        if len(ranges) == 0:
            return
        angles = yaw + msg.angle_min + np.arange(0, len(msg.ranges), 2, dtype=np.float32) * msg.angle_increment
        hits = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        beam_lens = np.where(hits, ranges, msg.range_max)

        # Vectorized ray marching along all beams in 1 grid-resolution step increments
        max_steps = max(2, int(math.ceil(msg.range_max / self._res)))
        step_dists = np.linspace(0.0, 1.0, max_steps, endpoint=False, dtype=np.float32)[None, :]
        dists = beam_lens[:, None] * step_dists
        wx_free = ox + dists * np.cos(angles[:, None])
        wy_free = oy + dists * np.sin(angles[:, None])
        gx_free = np.floor((wx_free - self._origin_x) / self._res).astype(np.int32)
        gy_free = np.floor((wy_free - self._origin_y) / self._res).astype(np.int32)
        in_b = (
            (gx_free >= 0)
            & (gx_free < self._width_cells)
            & (gy_free >= 0)
            & (gy_free < self._height_cells)
        )
        gx_v = gx_free[in_b]
        gy_v = gy_free[in_b]
        self._observed[gy_v, gx_v] = True
        self._log_odds[gy_v, gx_v] = np.maximum(-4.0, self._log_odds[gy_v, gx_v] - 0.65)

        if np.any(hits):
            ex = ox + ranges[hits] * np.cos(angles[hits])
            ey = oy + ranges[hits] * np.sin(angles[hits])
            gx_h = np.floor((ex - self._origin_x) / self._res).astype(np.int32)
            gy_h = np.floor((ey - self._origin_y) / self._res).astype(np.int32)
            hb = (
                (gx_h >= 0)
                & (gx_h < self._width_cells)
                & (gy_h >= 0)
                & (gy_h < self._height_cells)
            )
            gxh = gx_h[hb]
            gyh = gy_h[hb]
            self._observed[gyh, gxh] = True
            self._log_odds[gyh, gxh] = np.minimum(6.0, self._log_odds[gyh, gxh] + 1.4)

    def _publish_map_tf(self) -> None:
        tf_msg = TransformStamped()
        tf_msg.header.stamp = self.get_clock().now().to_msg()
        tf_msg.header.frame_id = self._map_frame
        tf_msg.child_frame_id = self._odom_frame
        tf_msg.transform.rotation.w = 1.0
        self._tf_broadcaster.sendTransform(tf_msg)

    def _publish_builtin_map(self) -> None:
        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = self._map_frame
        grid.info.resolution = self._res
        grid.info.width = self._width_cells
        grid.info.height = self._height_cells
        grid.info.origin.position.x = self._origin_x
        grid.info.origin.position.y = self._origin_y
        grid.info.origin.orientation.w = 1.0

        data = np.full((self._height_cells, self._width_cells), -1, dtype=np.int8)
        probs = 1.0 / (1.0 + np.exp(-self._log_odds))
        data[self._observed & (probs >= 0.60)] = 100
        data[self._observed & (probs <= 0.40)] = 0
        grid.data = data.flatten().tolist()

        self._latest_map = grid
        self._map_pub.publish(grid)

    def _save_map_srv(self, req: SaveMap.Request, res: SaveMap.Response):
        if self._latest_map is None:
            res.success = False
            res.file_path = ""
            return res

        self._maps_dir.mkdir(parents=True, exist_ok=True)
        name = req.map_name.strip() or f"nidar_map_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        pgm_path = self._maps_dir / f"{name}.pgm"
        yaml_path = self._maps_dir / f"{name}.yaml"

        w = self._latest_map.info.width
        h = self._latest_map.info.height
        arr = np.asarray(self._latest_map.data, dtype=np.int8).reshape((h, w))

        # Standard ROS map_server PGM encoding (flipped vertically)
        img = np.full((h, w), 205, dtype=np.uint8)
        img[arr == 0] = 254
        img[arr >= 65] = 0
        img_flipped = np.flipud(img)

        with open(pgm_path, "wb") as f:
            f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
            f.write(img_flipped.tobytes())

        ox = self._latest_map.info.origin.position.x
        oy = self._latest_map.info.origin.position.y
        yaml_content = (
            f"image: {pgm_path.name}\n"
            f"mode: trinary\n"
            f"resolution: {self._latest_map.info.resolution}\n"
            f"origin: [{ox}, {oy}, 0.0]\n"
            f"negate: 0\n"
            f"occupied_thresh: 0.65\n"
            f"free_thresh: 0.25\n"
        )
        yaml_path.write_text(yaml_content, encoding="utf-8")
        res.success = True
        res.file_path = str(yaml_path)
        self.get_logger().info(f"Saved map to {yaml_path}")
        return res


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = MappingManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

