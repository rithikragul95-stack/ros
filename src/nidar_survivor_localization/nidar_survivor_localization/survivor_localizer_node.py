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


def estimate_bbox_range_m(
    bbox_h: int,
    fy: float,
    assumed_person_height_m: float = 1.5,
    min_range_m: float = 0.5,
    max_range_m: float = 5.5,
) -> Optional[float]:
    """Estimate horizontal/forward distance to a standing survivor from bbox height."""
    if bbox_h < 12 or not math.isfinite(fy) or fy <= 0.0:
        return None
    est = (assumed_person_height_m * fy) / float(bbox_h)
    if not math.isfinite(est):
        return None
    return max(min_range_m, min(max_range_m, est))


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
        self.declare_parameter("assumed_person_height_m", 1.5)
        self.declare_parameter("min_bbox_height_px", 12)
        self.declare_parameter("max_detection_range_m", 5.5)
        self.declare_parameter("log_dir", "logs")

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._dedup_radius = float(self.get_parameter("dedup_radius_m").value)
        self._min_obs = int(self.get_parameter("min_observations_to_confirm").value)
        self._max_survivors = int(self.get_parameter("max_survivors").value)
        self._default_range = float(self.get_parameter("default_range_m").value)
        self._person_height_m = float(self.get_parameter("assumed_person_height_m").value)
        self._min_bbox_h = int(self.get_parameter("min_bbox_height_px").value)
        self._max_range_m = float(self.get_parameter("max_detection_range_m").value)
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

    def _estimate_wall_bound_from_scan_or_map(
        self, ox: float, oy: float, dx: float, dy: float
    ) -> Optional[float]:
        # 1) Try raycasting on /map occupancy grid up to 6.0 m
        if (
            self._latest_map is not None
            and self._latest_map.info.resolution > 0.0
            and self._latest_map.info.width > 0
            and self._latest_map.info.height > 0
            and len(self._latest_map.data)
            == int(self._latest_map.info.width) * int(self._latest_map.info.height)
        ):
            res = float(self._latest_map.info.resolution)
            w = int(self._latest_map.info.width)
            h = int(self._latest_map.info.height)
            mx0 = float(self._latest_map.info.origin.position.x)
            my0 = float(self._latest_map.info.origin.position.y)
            norm_xy = math.hypot(dx, dy)
            if norm_xy > 1e-4:
                ux, uy = dx / norm_xy, dy / norm_xy
                d = 0.5
                while d <= 6.0:
                    gx = int(math.floor((ox + d * ux - mx0) / res))
                    gy = int(math.floor((oy + d * uy - my0) / res))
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
                # Use widest free distance in a tiny ±1-beam cone to avoid clipping doorway edges
                sector = [
                    float(self._latest_scan.ranges[j])
                    for j in range(max(0, idx - 1), min(len(self._latest_scan.ranges), idx + 2))
                    if math.isfinite(self._latest_scan.ranges[j]) and self._latest_scan.ranges[j] > 0.4
                ]
                if sector:
                    r = max(sector)
                    if r < 6.0:
                        return max(0.5, r - 0.35)

        return None

    def _estimate_range(
        self,
        ox: float,
        oy: float,
        dx: float,
        dy: float,
        bbox_h: int,
        fy: float,
        ray_norm: float = 1.0,
    ) -> float:
        wall_bound = self._estimate_wall_bound_from_scan_or_map(ox, oy, dx, dy)
        max_r = getattr(self, "_max_range_m", 5.5)
        bbox_depth = estimate_bbox_range_m(
            bbox_h, fy, self._person_height_m, max_range_m=max_r
        )
        bbox_est = (bbox_depth * ray_norm) if bbox_depth is not None else None
        if bbox_est is not None and wall_bound is not None:
            # Clamp consistent walls or far back-walls without truncating doorway jambs
            if wall_bound >= 0.65 * bbox_est or (
                bbox_h > 0 and bbox_h <= 42 and wall_bound >= 2.5
            ):
                return max(0.5, min(bbox_est, wall_bound))
            return bbox_est
        if bbox_est is not None:
            return bbox_est
        if wall_bound is not None:
            return wall_bound
        return self._default_range

    def _lookup_camera_transform(self, frame_id: str, stamp: RosTime):
        target_frame = frame_id or "camera_optical_frame"
        zero_timeout = Duration(seconds=0.0)
        if stamp.sec > 0 or stamp.nanosec > 0:
            try:
                return self._tf_buffer.lookup_transform(
                    self._map_frame,
                    target_frame,
                    rclpy.time.Time.from_msg(stamp),
                    timeout=zero_timeout,
                )
            except TransformException:
                pass
        tf = self._tf_buffer.lookup_transform(
            self._map_frame,
            target_frame,
            rclpy.time.Time(),
            timeout=zero_timeout,
        )
        if stamp.sec > 0 or stamp.nanosec > 0:
            det_s = stamp.sec + stamp.nanosec * 1e-9
            tf_s = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            if abs(det_s - tf_s) > 0.35:
                raise TransformException("TF timestamp skew too large for projection")
        return tf

    def _project_to_map(
        self, frame_id: str, stamp: RosTime, u: float, v: float, bbox_h: int = 0
    ) -> Optional[Tuple[float, float, float]]:
        if self._cam_info is None or self._cam_info.width <= 0 or self._cam_info.height <= 0:
            return None
        fx = float(self._cam_info.k[0]) if self._cam_info.k[0] > 0.0 else 300.0
        cx = float(self._cam_info.k[2]) if self._cam_info.k[2] > 0.0 else (self._cam_info.width * 0.5)
        fy = float(self._cam_info.k[4]) if self._cam_info.k[4] > 0.0 else fx
        cy = float(self._cam_info.k[5]) if self._cam_info.k[5] > 0.0 else (self._cam_info.height * 0.5)

        rx = (u - cx) / fx
        ry = (v - cy) / fy
        rz = 1.0
        norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / norm, ry / norm, rz / norm

        try:
            tf = self._lookup_camera_transform(frame_id, stamp)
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

        rng = self._estimate_range(ox, oy, dx, dy, bbox_h, fy, norm)
        px = ox + rng * dx
        py = oy + rng * dy
        pz = max(0.0, oz + rng * dz)
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            return None
        return (px, py, pz)

    def _maybe_confirm_cluster(self, cluster: _Cluster) -> None:
        if (
            not cluster.survivor_id
            and cluster.observations >= self._min_obs
            and self._confirmed_count < self._max_survivors
        ):
            self._confirmed_count += 1
            cluster.survivor_id = f"SURV-{self._confirmed_count:03d}"
            self.get_logger().info(
                f"Confirmed {cluster.survivor_id} at ({cluster.x:.2f}, {cluster.y:.2f})"
            )

    def _merge_nearby_clusters(self) -> None:
        """Merge unconfirmed or overlapping clusters that converged within dedup_radius."""
        merged: List[_Cluster] = []
        for c in self._clusters:
            target: Optional[_Cluster] = None
            for existing in merged:
                if math.hypot(c.x - existing.x, c.y - existing.y) < self._dedup_radius:
                    target = existing
                    break
            if target is None:
                merged.append(c)
                continue
            # Preserve any existing confirmed ID; do not merge two separately confirmed IDs
            if target.survivor_id and c.survivor_id and target.survivor_id != c.survivor_id:
                merged.append(c)
                continue
            total_obs = target.observations + c.observations
            w1 = target.observations / float(total_obs)
            w2 = c.observations / float(total_obs)
            target.x = target.x * w1 + c.x * w2
            target.y = target.y * w1 + c.y * w2
            target.z = target.z * w1 + c.z * w2
            target.observations = total_obs
            target.confidence = max(target.confidence, c.confidence)
            target.thermal_confirmed = target.thermal_confirmed or c.thermal_confirmed
            target.peak_temp_c = max(target.peak_temp_c, c.peak_temp_c)
            if not target.survivor_id and c.survivor_id:
                target.survivor_id = c.survivor_id
            target.last_updated = c.last_updated
        self._clusters = merged

    def _det_cb(self, msg: DetectionArray) -> None:
        if not msg.detections:
            return
        stamp = msg.header.stamp
        updated = False

        for det in msg.detections:
            if (
                det.bbox_w <= 0
                or det.bbox_h < getattr(self, "_min_bbox_h", 12)
                or not math.isfinite(det.fused_confidence)
                or det.fused_confidence <= 0.0
            ):
                continue
            u = det.bbox_x + 0.5 * det.bbox_w
            v = det.bbox_y + 0.5 * det.bbox_h
            det_frame = det.header.frame_id or msg.header.frame_id
            det_stamp = det.header.stamp if (det.header.stamp.sec > 0 or det.header.stamp.nanosec > 0) else stamp
            pt = self._project_to_map(det_frame, det_stamp, u, v, int(det.bbox_h))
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
                n_eff = min(match.observations, 25)
                alpha = 1.0 / float(n_eff + 1)
                match.x = match.x * (1.0 - alpha) + mx * alpha
                match.y = match.y * (1.0 - alpha) + my * alpha
                match.z = match.z * (1.0 - alpha) + mz * alpha
                match.observations += 1
                match.confidence = max(match.confidence, float(det.fused_confidence))
                match.thermal_confirmed = match.thermal_confirmed or bool(det.thermal_confirmed)
                if math.isfinite(det.max_roi_temp_c):
                    match.peak_temp_c = max(match.peak_temp_c, float(det.max_roi_temp_c))
                match.last_updated = det_stamp
                self._maybe_confirm_cluster(match)
                updated = True
            else:
                cluster = _Cluster(
                    x=mx,
                    y=my,
                    z=mz,
                    confidence=float(det.fused_confidence),
                    thermal_confirmed=bool(det.thermal_confirmed),
                    peak_temp_c=float(det.max_roi_temp_c) if math.isfinite(det.max_roi_temp_c) else 0.0,
                    observations=1,
                    first_seen=det_stamp,
                    last_updated=det_stamp,
                )
                self._maybe_confirm_cluster(cluster)
                self._clusters.append(cluster)
                updated = True

        if updated:
            self._merge_nearby_clusters()
            for c in self._clusters:
                self._maybe_confirm_cluster(c)
            self._publish_and_persist(stamp)

    def _publish_and_persist(self, stamp) -> None:
        confirmed = [c for c in self._clusters if c.survivor_id]
        rec_arr = SurvivorArray()
        rec_arr.header.stamp = stamp
        rec_arr.header.frame_id = self._map_frame

        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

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
            m.id = idx * 2 + 1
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
            lbl.id = idx * 2 + 2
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
            tmp_json = json_path.with_suffix(".json.tmp")
            tmp_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            tmp_json.replace(json_path)

            tmp_csv = csv_path.with_suffix(".csv.tmp")
            with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            tmp_csv.replace(csv_path)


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
