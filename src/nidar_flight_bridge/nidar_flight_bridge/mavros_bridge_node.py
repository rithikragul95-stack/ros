"""ArduPilot MAVROS2 flight bridge with 6S LiPo monitor and kinematic mock mode."""

import math
import time
from typing import List, Optional

from geometry_msgs.msg import PoseStamped, Twist
from nidar_interfaces.msg import ComponentHealth, FlightState
from nidar_interfaces.srv import ArmAndTakeoff, LandOrRtl
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Imu, Range

try:
    from mavros_msgs.msg import OpticalFlowRad, State as MavrosState
    from mavros_msgs.srv import CommandBool, CommandTOL, SetMode

    HAS_MAVROS_MSGS = True
except ImportError:
    HAS_MAVROS_MSGS = False


def _quat_from_yaw(yaw: float):
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def estimate_6s_lipo_percent(voltage: float) -> float:
    """Estimate remaining percentage for a 6S LiPo (19.8V empty to 25.2V full)."""
    return max(0.0, min(100.0, ((voltage - 19.8) / 5.4) * 100.0))


class MavrosBridgeNode(Node):
    """Bridges NIDAR autonomy commands to ArduPilot via MAVROS2 or mock kinematics."""

    def __init__(self) -> None:
        super().__init__("mavros_bridge_node")

        self.declare_parameter("mock_mode", False)
        self.declare_parameter("target_altitude_m", 1.2)
        self.declare_parameter("setpoint_rate_hz", 20.0)
        self.declare_parameter("cmd_vel_timeout_sec", 0.5)
        self.declare_parameter("mavros_heartbeat_timeout_sec", 2.5)
        self.declare_parameter("battery_cells", 6)
        self.declare_parameter("battery_capacity_mah", 10000.0)
        self.declare_parameter("battery_warn_voltage", 21.6)
        self.declare_parameter("battery_crit_voltage", 20.7)
        self.declare_parameter("battery_warn_percent", 20.0)
        self.declare_parameter("battery_crit_percent", 12.0)

        self._mock_mode = bool(self.get_parameter("mock_mode").value)
        self._rate_hz = float(self.get_parameter("setpoint_rate_hz").value)
        self._cmd_timeout = float(self.get_parameter("cmd_vel_timeout_sec").value)
        self._hb_timeout = float(self.get_parameter("mavros_heartbeat_timeout_sec").value)
        self._warn_v = float(self.get_parameter("battery_warn_voltage").value)
        self._crit_v = float(self.get_parameter("battery_crit_voltage").value)
        self._warn_pct = float(self.get_parameter("battery_warn_percent").value)
        self._crit_pct = float(self.get_parameter("battery_crit_percent").value)

        self._cb_group = ReentrantCallbackGroup()
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._status_pub = self.create_publisher(FlightState, "/nidar/flight/status", reliable_qos)
        self._pixhawk_health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/pixhawk", reliable_qos
        )
        self._battery_health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/battery", reliable_qos
        )
        self._mav_cmd_vel_pub = self.create_publisher(
            Twist, "/mavros/setpoint_velocity/cmd_vel_unstamped", reliable_qos
        )
        self._vision_pose_pub = self.create_publisher(
            PoseStamped, "/mavros/vision_pose/pose", qos_profile_sensor_data
        )

        # Flight state tracking
        self._connected = self._mock_mode
        self._armed = False
        self._mode = "GUIDED" if self._mock_mode else "UNKNOWN"
        self._batt_voltage = 25.0 if self._mock_mode else 0.0
        self._batt_percent = 98.0 if self._mock_mode else 0.0
        self._altitude_m = 0.0
        self._last_mavros_time = self.get_clock().now() if self._mock_mode else None
        self._last_flow_time = None
        self._last_range_time = None
        self._last_cmd_vel = Twist()
        self._last_cmd_time = None

        # Mock kinematic state
        self._mock_x = 0.0
        self._mock_y = 0.0
        self._mock_z = 0.0
        self._mock_yaw = 0.0
        self._mock_target_z = 0.0
        self._mock_landing = False

        self.create_subscription(
            Twist, "/nidar/nav/cmd_vel", self._nav_cmd_cb, reliable_qos, callback_group=self._cb_group
        )
        self.create_subscription(
            PoseStamped,
            "/nidar/estimation/vision_pose",
            self._vision_pose_cb,
            qos_profile_sensor_data,
            callback_group=self._cb_group,
        )

        self.create_service(
            ArmAndTakeoff, "/nidar/flight/takeoff", self._takeoff_srv, callback_group=self._cb_group
        )
        self.create_service(
            LandOrRtl, "/nidar/flight/land_rtl", self._land_rtl_srv, callback_group=self._cb_group
        )

        if self._mock_mode:
            self._mock_pose_pub = self.create_publisher(
                PoseStamped, "/nidar/mock/true_pose", qos_profile_sensor_data
            )
            self._mock_imu_pub = self.create_publisher(
                Imu, "/mavros/imu/data", qos_profile_sensor_data
            )
            self._mock_range_pub = self.create_publisher(
                Range, "/mavros/rangefinder/rangefinder", qos_profile_sensor_data
            )
            self._mock_flow_pub = (
                self.create_publisher(
                    OpticalFlowRad, "/mavros/px4flow/raw/optical_flow_rad", qos_profile_sensor_data
                )
                if HAS_MAVROS_MSGS
                else None
            )
            self.get_logger().info("Flight bridge started in MOCK ArduPilot kinematics mode.")
        else:
            if not HAS_MAVROS_MSGS:
                self.get_logger().error("mavros_msgs not installed; cannot connect to Pixhawk.")
            else:
                self.create_subscription(
                    MavrosState,
                    "/mavros/state",
                    self._mav_state_cb,
                    reliable_qos,
                    callback_group=self._cb_group,
                )
                self.create_subscription(
                    OpticalFlowRad,
                    "/mavros/px4flow/raw/optical_flow_rad",
                    self._flow_cb,
                    qos_profile_sensor_data,
                    callback_group=self._cb_group,
                )
                self._arm_cli = self.create_client(
                    CommandBool, "/mavros/cmd/arming", callback_group=self._cb_group
                )
                self._mode_cli = self.create_client(
                    SetMode, "/mavros/set_mode", callback_group=self._cb_group
                )
                self._tol_cli = self.create_client(
                    CommandTOL, "/mavros/cmd/takeoff", callback_group=self._cb_group
                )
                self._land_cli = self.create_client(
                    CommandTOL, "/mavros/cmd/land", callback_group=self._cb_group
                )

            self.create_subscription(
                BatteryState,
                "/mavros/battery",
                self._battery_cb,
                qos_profile_sensor_data,
                callback_group=self._cb_group,
            )
            self.create_subscription(
                Range,
                "/mavros/rangefinder/rangefinder",
                self._range_cb,
                qos_profile_sensor_data,
                callback_group=self._cb_group,
            )
            self.create_subscription(
                PoseStamped,
                "/mavros/local_position/pose",
                self._local_pose_cb,
                qos_profile_sensor_data,
                callback_group=self._cb_group,
            )

        self.create_timer(
            1.0 / max(self._rate_hz, 1.0), self._control_tick, callback_group=self._cb_group
        )
        self.create_timer(0.5, self._publish_status_and_health, callback_group=self._cb_group)

    def _nav_cmd_cb(self, msg: Twist) -> None:
        self._last_cmd_vel = msg
        self._last_cmd_time = self.get_clock().now()

    def _vision_pose_cb(self, msg: PoseStamped) -> None:
        self._vision_pose_pub.publish(msg)

    def _mav_state_cb(self, msg) -> None:
        self._connected = bool(msg.connected)
        self._armed = bool(msg.armed)
        self._mode = str(msg.mode)
        self._last_mavros_time = self.get_clock().now()

    def _battery_cb(self, msg: BatteryState) -> None:
        self._batt_voltage = float(msg.voltage)
        if 0.0 <= msg.percentage <= 1.0:
            self._batt_percent = float(msg.percentage * 100.0)
        elif msg.percentage > 1.0:
            self._batt_percent = min(100.0, float(msg.percentage))
        elif self._batt_voltage > 1.0:
            self._batt_percent = estimate_6s_lipo_percent(self._batt_voltage)

    def _range_cb(self, msg: Range) -> None:
        if math.isfinite(msg.range) and msg.range >= 0.0:
            self._altitude_m = float(msg.range)
            self._last_range_time = self.get_clock().now()

    def _flow_cb(self, _msg) -> None:
        self._last_flow_time = self.get_clock().now()

    def _local_pose_cb(self, msg: PoseStamped) -> None:
        if self._last_range_time is None:
            self._altitude_m = float(msg.pose.position.z)

    def _call_sync(self, client, req, timeout_sec: float = 3.0):
        if not client.wait_for_service(timeout_sec=2.0):
            return None
        fut = client.call_async(req)
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and not fut.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return fut.result() if fut.done() else None

    def _takeoff_srv(self, req: ArmAndTakeoff.Request, res: ArmAndTakeoff.Response):
        alt = max(0.4, float(req.target_altitude_m))
        if self._mock_mode:
            self._armed = True
            self._mode = "GUIDED"
            self._mock_landing = False
            self._mock_target_z = alt
            res.success = True
            res.message = f"Mock takeoff initiated to {alt:.2f} m"
            self.get_logger().info(res.message)
            return res

        if not HAS_MAVROS_MSGS or not self._connected:
            res.success = False
            res.message = "MAVROS2 not connected to Pixhawk"
            return res

        mode_req = SetMode.Request()
        mode_req.custom_mode = "GUIDED"
        mode_res = self._call_sync(self._mode_cli, mode_req)
        if mode_res is None or not mode_res.mode_sent:
            res.success = False
            res.message = "Failed to switch Pixhawk to GUIDED mode"
            return res

        arm_req = CommandBool.Request()
        arm_req.value = True
        arm_res = self._call_sync(self._arm_cli, arm_req)
        if arm_res is None or not arm_res.success:
            res.success = False
            res.message = "Failed to arm Pixhawk"
            return res

        tol_req = CommandTOL.Request()
        tol_req.altitude = alt
        tol_res = self._call_sync(self._tol_cli, tol_req)
        if tol_res is None or not tol_res.success:
            res.success = False
            res.message = "ArduPilot takeoff command rejected"
            return res

        res.success = True
        res.message = f"ArduPilot takeoff commanded to {alt:.2f} m"
        return res

    def _land_rtl_srv(self, req: LandOrRtl.Request, res: LandOrRtl.Response):
        if self._mock_mode:
            self._mock_landing = True
            self._mock_target_z = 0.0
            self._mode = "RTL" if req.command == LandOrRtl.Request.RETURN_TO_HOME_AND_LAND else "LAND"
            res.success = True
            res.message = f"Mock {self._mode} initiated"
            return res

        if not HAS_MAVROS_MSGS or not self._connected:
            res.success = False
            res.message = "MAVROS2 not connected"
            return res

        mode = "RTL" if req.command == LandOrRtl.Request.RETURN_TO_HOME_AND_LAND else "LAND"
        mode_req = SetMode.Request()
        mode_req.custom_mode = mode
        mode_res = self._call_sync(self._mode_cli, mode_req)
        ok = mode_res is not None and bool(mode_res.mode_sent)
        res.success = ok
        res.message = f"Switched Pixhawk to {mode}" if ok else f"Failed to switch to {mode}"
        return res

    def _control_tick(self) -> None:
        now = self.get_clock().now()
        cmd = Twist()
        if self._last_cmd_time is not None:
            age = (now - self._last_cmd_time).nanoseconds / 1e9
            if age <= self._cmd_timeout:
                cmd = self._last_cmd_vel

        if not self._mock_mode:
            if self._armed and self._mode == "GUIDED":
                self._mav_cmd_vel_pub.publish(cmd)
            return

        dt = 1.0 / max(self._rate_hz, 1.0)
        if self._armed:
            vx_b = cmd.linear.x
            vy_b = cmd.linear.y
            c_y = math.cos(self._mock_yaw)
            s_y = math.sin(self._mock_yaw)
            self._mock_x += (vx_b * c_y - vy_b * s_y) * dt
            self._mock_y += (vx_b * s_y + vy_b * c_y) * dt
            self._mock_yaw = math.atan2(
                math.sin(self._mock_yaw + cmd.angular.z * dt),
                math.cos(self._mock_yaw + cmd.angular.z * dt),
            )
            if self._mock_landing:
                self._mock_z = max(0.0, self._mock_z - 0.35 * dt)
                if self._mock_z <= 0.02:
                    self._mock_z = 0.0
                    self._armed = False
                    self._mock_landing = False
            else:
                z_err = self._mock_target_z - self._mock_z
                vz = max(-0.5, min(0.5, z_err * 1.5 + cmd.linear.z))
                self._mock_z = max(0.0, self._mock_z + vz * dt)

            self._batt_voltage = max(19.5, self._batt_voltage - 0.002 * dt)
            self._batt_percent = estimate_6s_lipo_percent(self._batt_voltage)

        self._altitude_m = self._mock_z
        self._last_mavros_time = now
        self._last_flow_time = now
        self._last_range_time = now
        self._publish_mock_sensors(now.to_msg(), cmd, dt)

    def _publish_mock_sensors(self, stamp, cmd: Twist, dt: float) -> None:
        qx, qy, qz, qw = _quat_from_yaw(self._mock_yaw)
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = "map"
        pose.pose.position.x = self._mock_x
        pose.pose.position.y = self._mock_y
        pose.pose.position.z = self._mock_z
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self._mock_pose_pub.publish(pose)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        imu.orientation = pose.pose.orientation
        imu.angular_velocity.z = cmd.angular.z
        imu.linear_acceleration.z = 9.81
        self._mock_imu_pub.publish(imu)

        rng = Range()
        rng.header.stamp = stamp
        rng.header.frame_id = "flow_rangefinder_link"
        rng.radiation_type = Range.INFRARED
        rng.min_range = 0.08
        rng.max_range = 2.0
        rng.range = float(max(0.08, self._mock_z))
        self._mock_range_pub.publish(rng)

        if self._mock_flow_pub is not None:
            flow = OpticalFlowRad()
            flow.header.stamp = stamp
            flow.header.frame_id = "flow_rangefinder_link"
            flow.integration_time_us = int(dt * 1e6)
            flow.distance = float(max(0.08, self._mock_z))
            flow.integrated_x = float((cmd.linear.x * dt) / max(flow.distance, 0.2))
            flow.integrated_y = float((cmd.linear.y * dt) / max(flow.distance, 0.2))
            flow.quality = 220
            self._mock_flow_pub.publish(flow)

    def _publish_status_and_health(self) -> None:
        now = self.get_clock().now()
        stamp = now.to_msg()

        hb_ok = (
            self._last_mavros_time is not None
            and ((now - self._last_mavros_time).nanoseconds / 1e9) < self._hb_timeout
        )
        connected_now = self._connected and hb_ok

        flow_ok = (
            self._last_flow_time is not None
            and ((now - self._last_flow_time).nanoseconds / 1e9) < 1.5
        )
        range_ok = (
            self._last_range_time is not None
            and ((now - self._last_range_time).nanoseconds / 1e9) < 1.5
        )

        fs = FlightState()
        fs.header.stamp = stamp
        fs.header.frame_id = "base_link"
        fs.connected = connected_now
        fs.armed = self._armed
        fs.mode = self._mode
        fs.battery_voltage = float(self._batt_voltage)
        fs.battery_percentage = float(self._batt_percent)
        fs.altitude_m = float(self._altitude_m)
        fs.radio_ok = connected_now
        fs.ekf_ok = connected_now
        fs.optical_flow_ok = flow_ok
        fs.rangefinder_ok = range_ok
        self._status_pub.publish(fs)

        ph = ComponentHealth()
        ph.component_name = "pixhawk"
        ph.stamp = stamp
        if connected_now:
            ph.status = ComponentHealth.OK
            ph.detail = f"ArduPilot connected (mode={self._mode}, flow={flow_ok}, rng={range_ok})"
        else:
            ph.status = ComponentHealth.ERROR
            ph.detail = "Waiting for Pixhawk MAVROS2 heartbeat"
        self._pixhawk_health_pub.publish(ph)

        bh = ComponentHealth()
        bh.component_name = "battery"
        bh.stamp = stamp
        if self._batt_voltage <= 0.1:
            bh.status = ComponentHealth.WARN
            bh.detail = "Waiting for 6S LiPo telemetry"
        elif self._batt_voltage < self._crit_v or self._batt_percent < self._crit_pct:
            bh.status = ComponentHealth.ERROR
            bh.detail = f"CRITICAL 6S LiPo: {self._batt_voltage:.2f}V ({self._batt_percent:.0f}%)"
        elif self._batt_voltage < self._warn_v or self._batt_percent < self._warn_pct:
            bh.status = ComponentHealth.WARN
            bh.detail = f"LOW 6S LiPo: {self._batt_voltage:.2f}V ({self._batt_percent:.0f}%)"
        else:
            bh.status = ComponentHealth.OK
            bh.detail = f"6S LiPo nominal: {self._batt_voltage:.2f}V ({self._batt_percent:.0f}%)"
        self._battery_health_pub.publish(bh)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = MavrosBridgeNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
