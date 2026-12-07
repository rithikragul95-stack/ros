"""Converts survivor camera detections to map coordinates, assigns SURV IDs, and logs them."""

import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

from builtin_interfaces.msg import Time as RosTime
from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_interfaces.msg import (
    DetectionArray,
    Survivor,
    SurvivorArray,
)
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CameraInfo, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def _rot_matrix_from_quat(x: float, y: float, z: float, w: float) -> List[List[float]]:
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


@dataclass
class _Cluster:
    x: float
    y: float
    z: float
    confidence: float
    thermal_confirmed: bool
    peak_temp_c: float
    observations: int
    first_seen: RosTime
    last_updated: RosTime
    survivor_id: str = ""


class SurvivorLocalizerNode(Node):
    """Localizes detections in map frame, deduplicates, assigns SURV-001..006, and saves logs."""

    def __init__(self) -> None:
        super().__init__("survivor_localizer_node")

        self.declare_parameter("map_frame", "map")
        self.declare_parameter("dedup_radius_m", 1.5)
        self.declare_parameter("min_observations_to_confirm", 3)
        self.declare_parameter("max_survivors", 6)
        self.declare_parameter("default_range_m", 2.8)
        self.declare_parameter("log_dir", "logs")

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._dedup_radius = float(self.get_parameter("dedup_radius_m").value)
        self._min_obs = int(self.get_parameter("min_observations_to_confirm").value)
        self._max_survivors = int(self.get_parameter("max_survivors").value)
        self._default_range = float(self.get_parameter("default_range_m").value)
        self._log_dir = Path(str(self.get_parameter("log_dir").value))

        self._session_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._cam_info: Optional[CameraInfo] = None
        self._latest_scan: Optional[LaserScan] = None
        self._latest_map: Optional[OccupancyGrid] = None
        self._latest_odom: Optional[Odometry] = None

        self._clusters: List[_Cluster] = []
        self._confirmed_count = 0

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._confirmed_pub = self.create_publisher(
            SurvivorArray, "/nidar/survivors/confirmed", latched_qos
        )
        self._marker_pub = self.create_publisher(
            MarkerArray, "/nidar/survivors/markers", latched_qos
        )

        self.create_subscription(
            DetectionArray, "/nidar/perception/detections", self._det_cb, 10
        )
        self.create_subscription(
            CameraInfo, "/nidar/camera/camera_info", self._cam_info_cb, qos_profile_sensor_data
        )
        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, "/map", self._map_cb, latched_qos)
        self.create_subscription(Odometry, "/odom", self._odom_cb, 10)

        self.get_logger().info("Survivor localizer initialized.")

    def _cam_info_cb(self, msg: CameraInfo) -> None:
        self._cam_info = msg

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self._latest_map = msg

    def _odom_cb(self, msg: Odometry) -> None:
        self._latest_odom = msg

    def _estimate_range_from_scan_or_map(
        self, ox: float, oy: float, dx: float, dy: float
    ) -> float:
        # 1) Try raycasting on /map occupancy grid up to 6.0 m
        if self._latest_map is not None and self._latest_map.info.resolution > 0.0:
            res = self._latest_map.info.resolution
            w = self._latest_map.info.width
            h = self._latest_map.info.height
            mx0 = self._latest_map.info.origin.position.x
            my0 = self._latest_map.info.origin.position.y
            norm_xy = math.hypot(dx, dy)
            if norm_xy > 1e-4:
                ux, uy = dx / norm_xy, dy / norm_xy
                d = 0.5
                while d <= 6.0:
                    gx = int((ox + d * ux - mx0) / res)
                    gy = int((oy + d * uy - my0) / res)
                    if 0 <= gx < w and 0 <= gy < h:
                        val = self._latest_map.data[gy * w + gx]
                        if val >= 65:
                            return max(0.5, d - 0.35)
                    d += res

        # 2) Fallback: check /scan sector around bearing
        if self._latest_scan is not None and self._latest_odom is not None:
            q = self._latest_odom.pose.pose.orientation
            drone_yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
            world_bearing = math.atan2(dy, dx)
            rel_angle = math.atan2(
                math.sin(world_bearing - drone_yaw), math.cos(world_bearing - drone_yaw)
            )
            idx = int(
                round(
                    (rel_angle - self._latest_scan.angle_min)
                    / max(self._latest_scan.angle_increment, 1e-4)
                )
            )
            if 0 <= idx < len(self._latest_scan.ranges):
                r = self._latest_scan.ranges[idx]
                if math.isfinite(r) and 0.4 < r < 6.0:
                    return max(0.5, float(r) - 0.35)

        return self._default_range

    def _project_to_map(
        self, frame_id: str, u: float, v: float
    ) -> Optional[Tuple[float, float, float]]:
        if self._cam_info is None:
            return None
        fx = float(self._cam_info.k[0]) or 300.0
        cx = float(self._cam_info.k[2]) or (self._cam_info.width * 0.5)
        fy = float(self._cam_info.k[4]) or 300.0
        cy = float(self._cam_info.k[5]) or (self._cam_info.height * 0.5)

        rx = (u - cx) / fx
        ry = (v - cy) / fy
        rz = 1.0
        norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / norm, ry / norm, rz / norm

        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame,
                frame_id or "camera_optical_frame",
                rclpy.time.Time(),
                timeout=Duration(seconds=0.15),
            )
            rot = _rot_matrix_from_quat(
                tf.transform.rotation.x,
                tf.transform.rotation.y,
                tf.transform.rotation.z,
                tf.transform.rotation.w,
            )
            ox = tf.transform.translation.x
            oy = tf.transform.translation.y
            oz = tf.transform.translation.z
            dx = rot[0][0] * rx + rot[0][1] * ry + rot[0][2] * rz
            dy = rot[1][0] * rx + rot[1][1] * ry + rot[1][2] * rz
            dz = rot[2][0] * rx + rot[2][1] * ry + rot[2][2] * rz
        except TransformException:
            if self._latest_odom is None:
                return None
            p = self._latest_odom.pose.pose.position
            q = self._latest_odom.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            ox, oy, oz = p.x, p.y, p.z
            # Optical frame: +Z forward, +X right -> base yaw offset
            bearing = yaw - math.atan2(rx, rz)
            dx, dy, dz = math.cos(bearing), math.sin(bearing), -ry

        rng = self._estimate_range_from_scan_or_map(ox, oy, dx, dy)
        return (ox + rng * dx, oy + rng * dy, max(0.0, oz + rng * dz))

    def _det_cb(self, msg: DetectionArray) -> None:
        if not msg.detections:
            return
        stamp = msg.header.stamp
        updated = False

        for det in msg.detections:
            u = det.bbox_x + 0.5 * det.bbox_w
            v = det.bbox_y + 0.5 * det.bbox_h
            pt = self._project_to_map(msg.header.frame_id, u, v)
            if pt is None:
                continue
            mx, my, mz = pt

            match: Optional[_Cluster] = None
            best_d = self._dedup_radius
            for cluster in self._clusters:
                d = math.hypot(mx - cluster.x, my - cluster.y)
                if d < best_d:
                    best_d = d
                    match = cluster

            if match is not None:
                n = match.observations
                match.x = (match.x * n + mx) / (n + 1)
                match.y = (match.y * n + my) / (n + 1)
                match.z = (match.z * n + mz) / (n + 1)
                match.observations += 1
                match.confidence = max(match.confidence, float(det.fused_confidence))
                match.thermal_confirmed = match.thermal_confirmed or bool(det.thermal_confirmed)
                match.peak_temp_c = max(match.peak_temp_c, float(det.max_roi_temp_c))
                match.last_updated = stamp
                if (
                    not match.survivor_id
                    and match.observations >= self._min_obs
                    and self._confirmed_count < self._max_survivors
                ):
                    self._confirmed_count += 1
                    match.survivor_id = f"SURV-{self._confirmed_count:03d}"
                    self.get_logger().info(
                        f"Confirmed {match.survivor_id} at ({match.x:.2f}, {match.y:.2f})"
                    )
                updated = True
            else:
                cluster = _Cluster(
                    x=mx,
                    y=my,
                    z=mz,
                    confidence=float(det.fused_confidence),
                    thermal_confirmed=bool(det.thermal_confirmed),
                    peak_temp_c=float(det.max_roi_temp_c),
                    observations=1,
                    first_seen=stamp,
                    last_updated=stamp,
                )
                if self._min_obs <= 1 and self._confirmed_count < self._max_survivors:
                    self._confirmed_count += 1
                    cluster.survivor_id = f"SURV-{self._confirmed_count:03d}"
                self._clusters.append(cluster)
                updated = True

        if updated:
            self._publish_and_persist(stamp)

    def _publish_and_persist(self, stamp) -> None:
        confirmed = [c for c in self._clusters if c.survivor_id]
        rec_arr = SurvivorArray()
        rec_arr.header.stamp = stamp
        rec_arr.header.frame_id = self._map_frame

        markers = MarkerArray()
        rows = []
        for idx, c in enumerate(confirmed):
            rec = Survivor()
            rec.survivor_id = c.survivor_id
            rec.first_seen = c.first_seen
            rec.last_updated = c.last_updated
            rec.map_position.x = c.x
            rec.map_position.y = c.y
            rec.map_position.z = c.z
            rec.confidence = c.confidence
            rec.thermal_confirmed = c.thermal_confirmed
            rec.peak_temp_c = c.peak_temp_c
            rec.observation_count = c.observations
            rec_arr.survivors.append(rec)

            m = Marker()
            m.header.frame_id = self._map_frame
            m.header.stamp = stamp
            m.ns = "survivors"
            m.id = idx * 2
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = c.x
            m.pose.position.y = c.y
            m.pose.position.z = 0.5
            m.pose.orientation.w = 1.0
            m.scale.x = 0.4
            m.scale.y = 0.4
            m.scale.z = 1.0
            m.color.r = 1.0
            m.color.g = 0.2 if c.thermal_confirmed else 0.7
            m.color.b = 0.0
            m.color.a = 0.9
            markers.markers.append(m)

            lbl = Marker()
            lbl.header = m.header
            lbl.ns = "survivor_labels"
            lbl.id = idx * 2 + 1
            lbl.type = Marker.TEXT_VIEW_FACING
            lbl.action = Marker.ADD
            lbl.pose.position.x = c.x
            lbl.pose.position.y = c.y
            lbl.pose.position.z = 1.25
            lbl.pose.orientation.w = 1.0
            lbl.scale.z = 0.35
            lbl.color.r = 1.0
            lbl.color.g = 1.0
            lbl.color.b = 1.0
            lbl.color.a = 1.0
            lbl.text = f"{c.survivor_id} ({c.confidence:.2f})"
            markers.markers.append(lbl)

            rows.append(
                {
                    "survivor_id": c.survivor_id,
                    "x": round(c.x, 3),
                    "y": round(c.y, 3),
                    "z": round(c.z, 3),
                    "confidence": round(c.confidence, 3),
                    "thermal_confirmed": c.thermal_confirmed,
                    "peak_temp_c": round(c.peak_temp_c, 2),
                    "observations": c.observations,
                }
            )

        self._confirmed_pub.publish(rec_arr)
        self._marker_pub.publish(markers)

        if rows:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            json_path = self._log_dir / f"survivors_{self._session_tag}.json"
            csv_path = self._log_dir / f"survivors_{self._session_tag}.csv"
            json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = SurvivorLocalizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

