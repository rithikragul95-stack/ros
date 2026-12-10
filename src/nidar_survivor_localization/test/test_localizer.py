"""Unit tests for nidar_survivor_localization range, projection, dedup, and persistence."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
import rclpy
from builtin_interfaces.msg import Time
from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_interfaces.msg import Detection, DetectionArray, SurvivorArray
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, LaserScan
from visualization_msgs.msg import MarkerArray

from nidar_survivor_localization.survivor_localizer_node import (
    SurvivorLocalizerNode,
    _Cluster,
    estimate_bbox_range_m,
)


def _make_camera_info(width: int = 720, height: int = 576, fx: float = 252.0) -> CameraInfo:
    info = CameraInfo()
    info.width = width
    info.height = height
    cx = width * 0.5
    cy = height * 0.5
    info.k = [fx, 0.0, cx, 0.0, fx, cy, 0.0, 0.0, 1.0]
    return info


def _make_detection_array(
    detections: list[dict],
    sec: int = 10,
    nsec: int = 0,
    frame_id: str = 'camera_optical_frame',
) -> DetectionArray:
    msg = DetectionArray()
    msg.header.stamp = Time(sec=sec, nanosec=nsec)
    msg.header.frame_id = frame_id
    for item in detections:
        d = Detection()
        d.header = msg.header
        d.label = item.get('label', 'survivor')
        d.rgb_confidence = item.get('rgb_confidence', 0.85)
        d.thermal_confidence = item.get('thermal_confidence', 0.90)
        d.fused_confidence = item.get('fused_confidence', 0.88)
        d.max_roi_temp_c = item.get('max_roi_temp_c', 37.1)
        d.bbox_x = item.get('bbox_x', 330)
        d.bbox_y = item.get('bbox_y', 220)
        d.bbox_w = item.get('bbox_w', 60)
        d.bbox_h = item.get('bbox_h', 120)
        d.thermal_confirmed = item.get('thermal_confirmed', True)
        msg.detections.append(d)
    return msg


def _make_odom(x: float, y: float, z: float = 0.0, yaw: float = 0.0, sec: int = 10) -> Odometry:
    msg = Odometry()
    msg.header.stamp = Time(sec=sec, nanosec=0)
    msg.header.frame_id = 'odom'
    msg.child_frame_id = 'base_link'
    msg.pose.pose.position.x = x
    msg.pose.pose.position.y = y
    msg.pose.pose.position.z = z
    msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
    msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
    return msg


def test_estimate_bbox_range_m():
    # fx = 252 px; 1.5m person at 3.0m -> bbox_h = 126 px
    fy = 252.0
    r = estimate_bbox_range_m(bbox_h=126, fy=fy, assumed_person_height_m=1.5)
    assert r == pytest.approx(3.0, abs=0.05)

    # Very small bbox clamps to max_range_m
    r_far = estimate_bbox_range_m(bbox_h=20, fy=fy, max_range_m=5.5)
    assert r_far == pytest.approx(5.5)

    # Invalid bbox returns None
    assert estimate_bbox_range_m(bbox_h=0, fy=fy) is None
    assert estimate_bbox_range_m(bbox_h=100, fy=0.0) is None


def test_range_bounded_by_map_and_scan(tmp_path: Path):
    rclpy.init()
    node = None
    try:
        node = SurvivorLocalizerNode()
        node._log_dir = tmp_path

        node._odom_cb(_make_odom(0.0, 0.0, yaw=0.0))

        # Configure occupancy grid: 20x20 cells at 0.5m resolution centered at (-5, -5)
        grid = OccupancyGrid()
        grid.info.resolution = 0.5
        grid.info.width = 20
        grid.info.height = 20
        grid.info.origin.position.x = -5.0
        grid.info.origin.position.y = -5.0
        data = [0] * (20 * 20)
        # Put a solid wall along x = 3.5m -> gx = int((3.5 - (-5.0)) / 0.5) = 17
        for gy in range(20):
            data[gy * 20 + 17] = 100
        grid.data = data
        node._map_cb(grid)

        # Also check scan sector
        scan = LaserScan()
        scan.angle_min = -math.pi
        scan.angle_increment = math.radians(10.0)
        scan.range_min = 0.2
        scan.range_max = 12.0
        ranges = [8.0] * 36
        ranges[18] = 3.6
        scan.ranges = ranges
        node._scan_cb(scan)

        # Ray from (0, 0) along +x with bbox requesting 4.5m (bbox_h=84, fy=252) -> bounded by wall ~3.15m
        r = node._estimate_range(
            ox=0.0,
            oy=0.0,
            dx=1.0,
            dy=0.0,
            bbox_h=84,
            fy=252.0,
        )
        assert r < 3.5
        assert r > 2.8

        # Off-axis ray along -x (open space, no wall): Z_cam = 4.2m * ray_norm -> ~5.4m
        r_slant = node._estimate_range(
            ox=0.0,
            oy=0.0,
            dx=-1.0,
            dy=0.0,
            bbox_h=90,
            fy=252.0,
            ray_norm=1.287,
        )
        assert r_slant == pytest.approx(4.2 * 1.287, abs=0.05)

        # Doorway jamb near (1.5, 0) must not truncate a far survivor seen through doorway (bbox_h=32 -> ~4.6m)
        for gy in range(20):
            data[gy * 20 + 13] = 100
        grid.data = data
        node._map_cb(grid)
        node._person_height_m = 0.58
        r_doorway = node._estimate_range(
            ox=0.0,
            oy=0.0,
            dx=1.0,
            dy=0.0,
            bbox_h=32,
            fy=252.0,
        )
        assert r_doorway > 4.0
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


def test_dedup_confirm_merge_max_survivors_and_logging(tmp_path: Path):
    rclpy.init()
    node = None
    try:
        node = SurvivorLocalizerNode()
        node._log_dir = tmp_path
        node._min_obs = 3
        node._max_survivors = 6
        node._dedup_radius = 1.5
        node._min_bbox_h = 26

        confirmed_msgs: list[SurvivorArray] = []
        marker_msgs: list[MarkerArray] = []
        latched_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        sub_s = node.create_subscription(
            SurvivorArray, '/nidar/survivors/confirmed', confirmed_msgs.append, latched_qos
        )
        sub_m = node.create_subscription(
            MarkerArray, '/nidar/survivors/markers', marker_msgs.append, latched_qos
        )

        # Provide CameraInfo and odom at (0, 0) facing +x (yaw=0)
        node._cam_info_cb(_make_camera_info())
        node._odom_cb(_make_odom(0.0, 0.0, yaw=0.0, sec=10))

        # Far cross-room detections below min_bbox_height_px (18 < 26) must be ignored
        for k in range(5):
            node._det_cb(
                _make_detection_array(
                    [{'bbox_x': 350, 'bbox_y': 260, 'bbox_w': 14, 'bbox_h': 18}],
                    sec=5 + k,
                )
            )
        assert len(node._clusters) == 0

        # 3 observations near same location -> should produce 1 confirmed SURV-001
        for k in range(3):
            det = _make_detection_array(
                [{'bbox_x': 330, 'bbox_y': 210, 'bbox_w': 60, 'bbox_h': 130, 'fused_confidence': 0.85 + 0.01 * k}],
                sec=10 + k,
            )
            node._det_cb(det)

        for _ in range(30):
            rclpy.spin_once(node, timeout_sec=0.02)
            if confirmed_msgs and marker_msgs and len(confirmed_msgs[-1].survivors) == 1:
                break

        assert len(confirmed_msgs) >= 1
        latest = confirmed_msgs[-1]
        assert len(latest.survivors) == 1
        assert latest.survivors[0].survivor_id == 'SURV-001'
        assert latest.survivors[0].observation_count == 3
        assert latest.survivors[0].thermal_confirmed is True

        # Move drone to (0, 4.0) facing +y (yaw=pi/2) and observe a 2nd distinct survivor -> SURV-002
        node._odom_cb(_make_odom(0.0, 4.0, yaw=math.pi / 2.0, sec=20))
        for k in range(3):
            node._det_cb(
                _make_detection_array(
                    [{'bbox_x': 330, 'bbox_y': 210, 'bbox_w': 60, 'bbox_h': 130}],
                    sec=20 + k,
                )
            )
        for _ in range(30):
            rclpy.spin_once(node, timeout_sec=0.02)
            if confirmed_msgs and len(confirmed_msgs[-1].survivors) == 2:
                break

        latest = confirmed_msgs[-1]
        assert [s.survivor_id for s in latest.survivors] == ['SURV-001', 'SURV-002']

        # Verify markers include DELETEALL + survivor markers
        assert len(marker_msgs) >= 1
        assert any(m.action == 3 for m in marker_msgs[-1].markers)  # DELETEALL == 3

        # Verify JSON and CSV files written cleanly
        json_path = tmp_path / f'survivors_{node._session_tag}.json'
        csv_path = tmp_path / f'survivors_{node._session_tag}.csv'
        assert json_path.exists()
        assert csv_path.exists()
        jdata = json.loads(json_path.read_text())
        assert len(jdata) == 2
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]['survivor_id'] == 'SURV-001'
        assert rows[1]['survivor_id'] == 'SURV-002'

        # Verify _merge_nearby_clusters merges an unconfirmed cluster overlapping SURV-001
        unconfirmed = _Cluster(
            x=node._clusters[0].x + 0.2,
            y=node._clusters[0].y + 0.2,
            z=0.0,
            confidence=0.90,
            thermal_confirmed=True,
            peak_temp_c=37.5,
            observations=2,
            first_seen=Time(sec=30),
            last_updated=Time(sec=31),
            survivor_id='',
        )
        node._clusters.append(unconfirmed)
        node._merge_nearby_clusters()
        surv1 = [c for c in node._clusters if c.survivor_id == 'SURV-001']
        assert len(surv1) == 1
        assert surv1[0].observations == 5
        assert len(node._clusters) == 2

        node.destroy_subscription(sub_s)
        node.destroy_subscription(sub_m)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
