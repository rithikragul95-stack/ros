"""Indoor state estimator fusing 2D LiDAR scan matching, Matek 3901-L0X flow/range, and IMU."""

import math
import time
from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan, Range
from tf2_ros import TransformBroadcaster

try:
    from mavros_msgs.msg import OpticalFlowRad

    HAS_FLOW_MSG = True
except ImportError:
    HAS_FLOW_MSG = False


def _normalize_quaternion(
    x: float, y: float, z: float, w: float
) -> Optional[Tuple[float, float, float, float]]:
    """Return normalized (x, y, z, w) if finite and nonzero, else None."""
    values = (x, y, z, w)
    if not all(math.isfinite(v) for v in values):
        return None
    norm_sq = sum(v * v for v in values)
    if not math.isfinite(norm_sq) or norm_sq < 1e-12:
        return None
    norm = math.sqrt(norm_sq)
    return (x / norm, y / norm, z / norm, w / norm)


def _rpy_from_quat(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def _scan_to_xy(scan: LaserScan, stride: int = 2) -> np.ndarray:
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    angles = scan.angle_min + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
    mask = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    pts = np.stack([ranges[mask] * np.cos(angles[mask]), ranges[mask] * np.sin(angles[mask])], axis=1)
    return pts[::stride] if len(pts) > stride else pts


def icp_2d_delta(
    prev_pts: np.ndarray,
    curr_pts: np.ndarray,
    dyaw_prior: float,
    max_iters: int = 16,
    max_corr_dist: float = 0.25,
    dx_prior: float = 0.0,
    dy_prior: float = 0.0,
) -> Tuple[float, float, float, bool]:
    """Estimate planar displacement (dx, dy, dyaw, valid) between consecutive 2D scans."""
    if len(prev_pts) < 12 or len(curr_pts) < 12:
        return dx_prior, dy_prior, dyaw_prior, False

    c, s = math.cos(dyaw_prior), math.sin(dyaw_prior)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    p = (curr_pts @ rot.T).copy()
    p[:, 0] += float(dx_prior)
    p[:, 1] += float(dy_prior)
    tx, ty = float(dx_prior), float(dy_prior)
    matched = False

    for _ in range(max_iters):
        diff = p[:, None, :] - prev_pts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        nn_idx = np.argmin(d2, axis=1)
        nn_d2 = d2[np.arange(len(p)), nn_idx]
        valid = nn_d2 < (max_corr_dist * max_corr_dist)
        if np.count_nonzero(valid) < 8:
            break
        matched = True
        src = p[valid]
        dst = prev_pts[nn_idx[valid]]
        delta = np.mean(dst - src, axis=0)
        p += delta
        tx += float(delta[0])
        ty += float(delta[1])
        if float(np.linalg.norm(delta)) < 1e-3:
            break

    return tx, ty, dyaw_prior, matched


class StateEstimatorNode(Node):
    """Estimates 6-DoF drone pose in odom/map and feeds /mavros/vision_pose/pose."""

    def __init__(self) -> None:
        super().__init__("state_estimator_node")

        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_footprint_frame", "base_footprint")
        self.declare_parameter("base_link_frame", "base_link")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("publish_rate_hz", 30.0)
        self.declare_parameter("use_lidar_odom", True)
        self.declare_parameter("use_optical_flow", True)
        self.declare_parameter("use_rangefinder_z", True)
        self.declare_parameter("min_altitude_m", 0.05)
        self.declare_parameter("max_altitude_m", 5.0)

        self._odom_frame = str(self.get_parameter("odom_frame").value)
        self._footprint_frame = str(self.get_parameter("base_footprint_frame").value)
        self._base_frame = str(self.get_parameter("base_link_frame").value)
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self._use_lidar = bool(self.get_parameter("use_lidar_odom").value)
        self._use_flow = bool(self.get_parameter("use_optical_flow").value)
        self._use_range_z = bool(self.get_parameter("use_rangefinder_z").value)
        self._min_z = float(self.get_parameter("min_altitude_m").value)
        self._max_z = float(self.get_parameter("max_altitude_m").value)

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._odom_pub = self.create_publisher(Odometry, "/odom", reliable_qos)
        self._vision_pub = self.create_publisher(
            PoseStamped, "/nidar/estimation/vision_pose", qos_profile_sensor_data
        )
        self._tf_broadcaster = TransformBroadcaster(self)

        self._x = 0.0
        self._y = 0.0
        self._z = 0.0
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0

        self._prev_yaw_for_scan: Optional[float] = None
        self._prev_scan_pts: Optional[np.ndarray] = None
        self._last_scan_time = None
        self._lidar_matched_recently = False
        self._flow_dx_odom = 0.0
        self._flow_dy_odom = 0.0
        self._last_flow_monotonic: Optional[float] = None

        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Imu, "/mavros/imu/data", self._imu_cb, qos_profile_sensor_data)
        self.create_subscription(
            Range, "/mavros/rangefinder/rangefinder", self._range_cb, qos_profile_sensor_data
        )
        if HAS_FLOW_MSG:
            self.create_subscription(
                OpticalFlowRad,
                "/mavros/px4flow/raw/optical_flow_rad",
                self._flow_cb,
                qos_profile_sensor_data,
            )

        self.create_timer(1.0 / max(self._rate_hz, 1.0), self._publish_state)
        self.get_logger().info("State estimator initialized (YDLIDAR G2 + Matek 3901-L0X + IMU).")

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        normalized = _normalize_quaternion(q.x, q.y, q.z, q.w)
        if normalized is None:
            return
        kinematics = (
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        )
        if not all(math.isfinite(v) for v in kinematics):
            return
        self._roll, self._pitch, self._yaw = _rpy_from_quat(*normalized)
        self._wz = float(msg.angular_velocity.z)

    def _range_cb(self, msg: Range) -> None:
        if not self._use_range_z:
            return
        if not math.isfinite(msg.range):
            return
        z = float(msg.range)
        if (
            math.isfinite(msg.min_range)
            and math.isfinite(msg.max_range)
            and msg.max_range > msg.min_range
            and not (msg.min_range <= z <= msg.max_range)
        ):
            return
        if self._min_z <= z <= self._max_z:
            self._z = z

    def _flow_cb(self, msg) -> None:
        if not self._use_flow:
            return
        if msg.integration_time_us <= 0 or msg.quality < 40:
            return
        if not (
            math.isfinite(msg.integrated_x)
            and math.isfinite(msg.integrated_y)
            and math.isfinite(msg.distance)
        ):
            return
        dt = msg.integration_time_us / 1e6
        dist = max(0.08, float(msg.distance) if msg.distance > 0.05 else self._z)
        vx_b = (float(msg.integrated_x) * dist) / dt
        vy_b = (float(msg.integrated_y) * dist) / dt
        if not (math.isfinite(vx_b) and math.isfinite(vy_b)):
            return
        self._vx = 0.6 * self._vx + 0.4 * vx_b
        self._vy = 0.6 * self._vy + 0.4 * vy_b
        c_y, s_y = math.cos(self._yaw), math.sin(self._yaw)
        dx_odom = (vx_b * c_y - vy_b * s_y) * dt
        dy_odom = (vx_b * s_y + vy_b * c_y) * dt
        self._last_flow_monotonic = time.monotonic()
        if self._use_lidar and self._lidar_matched_recently:
            self._flow_dx_odom += dx_odom
            self._flow_dy_odom += dy_odom
        else:
            # Fallback dead-reckoning if LiDAR scan matching is unavailable or feature-starved
            self._x += dx_odom
            self._y += dy_odom

    def _scan_cb(self, msg: LaserScan) -> None:
        if not self._use_lidar:
            return
        pts = _scan_to_xy(msg)
        now = self.get_clock().now()
        flow_fresh = (
            self._use_flow
            and self._last_flow_monotonic is not None
            and (time.monotonic() - self._last_flow_monotonic) < 0.5
        )
        flow_dx_odom = self._flow_dx_odom
        flow_dy_odom = self._flow_dy_odom
        self._flow_dx_odom = 0.0
        self._flow_dy_odom = 0.0

        if self._prev_scan_pts is not None and self._prev_yaw_for_scan is not None:
            dyaw = math.atan2(
                math.sin(self._yaw - self._prev_yaw_for_scan),
                math.cos(self._yaw - self._prev_yaw_for_scan),
            )
            c = math.cos(self._prev_yaw_for_scan)
            s = math.sin(self._prev_yaw_for_scan)
            dx_prior = flow_dx_odom * c + flow_dy_odom * s if flow_fresh else 0.0
            dy_prior = -flow_dx_odom * s + flow_dy_odom * c if flow_fresh else 0.0

            dx_prev, dy_prev, _, matched = icp_2d_delta(
                self._prev_scan_pts,
                pts,
                dyaw,
                dx_prior=dx_prior,
                dy_prior=dy_prior,
            )
            self._lidar_matched_recently = matched
            if matched:
                icp_dx_odom = dx_prev * c - dy_prev * s
                icp_dy_odom = dx_prev * s + dy_prev * c
                if flow_fresh:
                    # Blend optical flow prior with ICP correction to prevent corridor wall-slip
                    corr_x = max(-0.04, min(0.04, icp_dx_odom - flow_dx_odom))
                    corr_y = max(-0.04, min(0.04, icp_dy_odom - flow_dy_odom))
                    dx_odom = flow_dx_odom + 0.35 * corr_x
                    dy_odom = flow_dy_odom + 0.35 * corr_y
                else:
                    dx_odom = icp_dx_odom
                    dy_odom = icp_dy_odom
                self._x += dx_odom
                self._y += dy_odom

                if self._last_scan_time is not None and not flow_fresh:
                    dt = max(1e-3, (now - self._last_scan_time).nanoseconds / 1e9)
                    c_cur, s_cur = math.cos(self._yaw), math.sin(self._yaw)
                    self._vx = (dx_odom * c_cur + dy_odom * s_cur) / dt
                    self._vy = (-dx_odom * s_cur + dy_odom * c_cur) / dt

        self._prev_scan_pts = pts
        self._prev_yaw_for_scan = self._yaw
        self._last_scan_time = now

    def _publish_state(self) -> None:
        stamp = self.get_clock().now().to_msg()
        qx_f, qy_f, qz_f, qw_f = _quat_from_rpy(0.0, 0.0, self._yaw)
        qx_b, qy_b, qz_b, qw_b = _quat_from_rpy(self._roll, self._pitch, 0.0)
        qx_w, qy_w, qz_w, qw_w = _quat_from_rpy(self._roll, self._pitch, self._yaw)

        # TF: odom -> base_footprint
        tf_fp = TransformStamped()
        tf_fp.header.stamp = stamp
        tf_fp.header.frame_id = self._odom_frame
        tf_fp.child_frame_id = self._footprint_frame
        tf_fp.transform.translation.x = self._x
        tf_fp.transform.translation.y = self._y
        tf_fp.transform.translation.z = 0.0
        tf_fp.transform.rotation.x = qx_f
        tf_fp.transform.rotation.y = qy_f
        tf_fp.transform.rotation.z = qz_f
        tf_fp.transform.rotation.w = qw_f

        # TF: base_footprint -> base_link
        tf_bl = TransformStamped()
        tf_bl.header.stamp = stamp
        tf_bl.header.frame_id = self._footprint_frame
        tf_bl.child_frame_id = self._base_frame
        tf_bl.transform.translation.z = self._z
        tf_bl.transform.rotation.x = qx_b
        tf_bl.transform.rotation.y = qy_b
        tf_bl.transform.rotation.z = qz_b
        tf_bl.transform.rotation.w = qw_b

        self._tf_broadcaster.sendTransform([tf_fp, tf_bl])

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._footprint_frame
        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.position.z = self._z
        odom.pose.pose.orientation.x = qx_f
        odom.pose.pose.orientation.y = qy_f
        odom.pose.pose.orientation.z = qz_f
        odom.pose.pose.orientation.w = qw_f
        odom.twist.twist.linear.x = self._vx
        odom.twist.twist.linear.y = self._vy
        odom.twist.twist.angular.z = self._wz
        self._odom_pub.publish(odom)

        vision = PoseStamped()
        vision.header.stamp = stamp
        # Continuous odom frame prevents discrete SLAM loop-closure jumps into ArduPilot EKF3
        vision.header.frame_id = self._odom_frame
        vision.pose.position.x = self._x
        vision.pose.position.y = self._y
        vision.pose.position.z = self._z
        vision.pose.orientation.x = qx_w
        vision.pose.orientation.y = qy_w
        vision.pose.orientation.z = qz_w
        vision.pose.orientation.w = qw_w
        self._vision_pub.publish(vision)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = StateEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

