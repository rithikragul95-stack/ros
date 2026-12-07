"""Ground Control Station WebSocket + MAVLink STATUSTEXT telemetry/map/video bridge."""

import asyncio
import base64
import json
import math
import threading
from typing import Any, Dict, List, Optional, Set

from nav_msgs.msg import OccupancyGrid, Odometry
from nidar_interfaces.msg import (
    ComponentHealth,
    FlightState,
    MissionStatus,
    SurvivorArray,
    SystemHealth,
)
from nidar_interfaces.srv import MissionCommand
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image

try:
    from mavros_msgs.msg import StatusText

    HAS_STATUSTEXT = True
except ImportError:
    HAS_STATUSTEXT = False


class GcsBridgeNode(Node):
    """Streams mission, flight, map, survivor, and video payloads to the GCS."""

    def __init__(self) -> None:
        super().__init__("gcs_bridge_node")

        self.declare_parameter("ws_host", "0.0.0.0")
        self.declare_parameter("ws_port", 8765)
        self.declare_parameter("telemetry_rate_hz", 5.0)
        self.declare_parameter("map_publish_rate_hz", 1.0)
        self.declare_parameter("stream_video", True)

        self._ws_host = str(self.get_parameter("ws_host").value)
        self._ws_port = int(self.get_parameter("ws_port").value)
        self._telem_hz = float(self.get_parameter("telemetry_rate_hz").value)
        self._map_hz = float(self.get_parameter("map_publish_rate_hz").value)
        self._stream_video = bool(self.get_parameter("stream_video").value)

        self._lock = threading.Lock()
        self._latest_state: Dict[str, Any] = {
            "mission": {},
            "flight": {},
            "pose": {},
            "health": {},
            "survivors": [],
        }
        self._latest_map_payload: Optional[Dict[str, Any]] = None
        self._latest_video_b64: Optional[str] = None
        self._sent_survivor_ids: Set[str] = set()
        self._ws_clients: Set[Any] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/gcs", reliable_qos
        )
        self._statustext_pub = (
            self.create_publisher(StatusText, "/mavros/statustext/send", reliable_qos)
            if HAS_STATUSTEXT
            else None
        )
        self._cmd_cli = self.create_client(MissionCommand, "/nidar/mission/command")

        self.create_subscription(MissionStatus, "/nidar/mission/status", self._mission_cb, latched_qos)
        self.create_subscription(FlightState, "/nidar/flight/status", self._flight_cb, reliable_qos)
        self.create_subscription(SystemHealth, "/nidar/system/health", self._sys_health_cb, reliable_qos)
        self.create_subscription(Odometry, "/odom", self._odom_cb, reliable_qos)
        self.create_subscription(
            SurvivorArray, "/nidar/survivors/confirmed", self._survivors_cb, latched_qos
        )
        self.create_subscription(OccupancyGrid, "/map", self._map_cb, latched_qos)
        if self._stream_video:
            self.create_subscription(
                Image, "/nidar/perception/debug_image", self._video_cb, qos_profile_sensor_data
            )

        self._start_ws_server()
        self.create_timer(1.0 / max(self._telem_hz, 1.0), self._broadcast_telemetry)
        self.create_timer(1.0 / max(self._map_hz, 0.2), self._broadcast_map)
        self.create_timer(1.0, self._publish_heartbeat)
        self.get_logger().info(f"GCS bridge initialized on ws://{self._ws_host}:{self._ws_port}.")

    def _mission_cb(self, msg: MissionStatus) -> None:
        with self._lock:
            self._latest_state["mission"] = {
                "state": msg.state,
                "mission_outcome": msg.mission_outcome,
                "flight_safety_state": msg.flight_safety_state,
                "landing_stage": msg.landing_stage,
                "survivors_found": msg.survivors_found,
                "max_survivors": msg.max_survivors,
                "elapsed_sec": round(msg.elapsed_sec, 1),
                "coverage_percent": round(msg.coverage_percent, 1),
                "active_goal_id": msg.active_goal_id,
                "completion_reason": msg.completion_reason,
            }

    def _flight_cb(self, msg: FlightState) -> None:
        with self._lock:
            self._latest_state["flight"] = {
                "connected": msg.connected,
                "armed": msg.armed,
                "mode": msg.mode,
                "battery_voltage": round(msg.battery_voltage, 2),
                "battery_percentage": round(msg.battery_percentage, 1),
                "battery_valid": msg.battery_valid,
                "battery_age_sec": round(msg.battery_age_sec, 2),
                "altitude_m": round(msg.altitude_m, 2),
                "altitude_valid": msg.altitude_valid,
                "optical_flow_ok": msg.optical_flow_ok,
                "rangefinder_ok": msg.rangefinder_ok,
                "rangefinder_sequence": int(msg.rangefinder_sequence),
                "rangefinder_stamp": {
                    "sec": msg.rangefinder_stamp.sec,
                    "nanosec": msg.rangefinder_stamp.nanosec,
                },
                "rangefinder_age_sec": round(msg.rangefinder_age_sec, 2),
                "radio_ok": msg.radio_ok,
                "radio_health_known": msg.radio_health_known,
                "ekf_ok": msg.ekf_ok,
                "ekf_health_known": msg.ekf_health_known,
            }

    def _sys_health_cb(self, msg: SystemHealth) -> None:
        with self._lock:
            self._latest_state["health"] = {
                "all_ready": msg.all_ready,
                "components": {c.component_name: int(c.status) for c in msg.components},
            }

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._latest_state["pose"] = {
                "x": round(p.x, 3),
                "y": round(p.y, 3),
                "z": round(p.z, 3),
                "yaw_deg": round(math.degrees(yaw), 1),
            }

    def _survivors_cb(self, msg: SurvivorArray) -> None:
        items = []
        for s in msg.survivors:
            items.append(
                {
                    "survivor_id": s.survivor_id,
                    "x": round(s.map_position.x, 3),
                    "y": round(s.map_position.y, 3),
                    "z": round(s.map_position.z, 3),
                    "confidence": round(s.confidence, 2),
                    "thermal_confirmed": s.thermal_confirmed,
                    "peak_temp_c": round(s.peak_temp_c, 1),
                }
            )
            if s.survivor_id not in self._sent_survivor_ids:
                self._sent_survivor_ids.add(s.survivor_id)
                self._send_mavlink_alert(
                    f"NIDAR {s.survivor_id} @ ({s.map_position.x:.2f},{s.map_position.y:.2f})"
                )
        with self._lock:
            self._latest_state["survivors"] = items

    def _map_cb(self, msg: OccupancyGrid) -> None:
        w, h = msg.info.width, msg.info.height
        if w == 0 or h == 0:
            return
        # Downsample 2x for compact GCS streaming
        arr = np.asarray(msg.data, dtype=np.int8).reshape((h, w))[::2, ::2]
        with self._lock:
            self._latest_map_payload = {
                "type": "map",
                "resolution": msg.info.resolution * 2.0,
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "origin_x": msg.info.origin.position.x,
                "origin_y": msg.info.origin.position.y,
                "data": arr.flatten().tolist(),
            }

    def _video_cb(self, msg: Image) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            return
        if msg.encoding not in ("bgr8", "rgb8"):
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        bgr = arr[:, :, ::-1] if msg.encoding == "rgb8" else arr
        thumb = cv2.resize(bgr, (320, 240))
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if ok:
            with self._lock:
                self._latest_video_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    def _send_mavlink_alert(self, text: str) -> None:
        if self._statustext_pub is None:
            return
        msg = StatusText()
        msg.severity = 2  # CRITICAL / high-visibility alert
        msg.text = text[:50]
        self._statustext_pub.publish(msg)

    def _handle_incoming_cmd(self, raw: str) -> None:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return
        cmd_name = str(payload.get("command", "")).upper()
        cmd_map = {
            "START": MissionCommand.Request.START,
            "PAUSE": MissionCommand.Request.PAUSE,
            "RESUME": MissionCommand.Request.RESUME,
            "ABORT": MissionCommand.Request.ABORT,
            "RETURN_HOME": MissionCommand.Request.RETURN_HOME,
            "EMERGENCY_LAND": MissionCommand.Request.EMERGENCY_LAND,
        }
        if cmd_name not in cmd_map or not self._cmd_cli.service_is_ready():
            return
        req = MissionCommand.Request()
        req.command = cmd_map[cmd_name]
        self._cmd_cli.call_async(req)

    def _start_ws_server(self) -> None:
        try:
            import websockets  # type: ignore
        except ImportError:
            self.get_logger().warning("Python 'websockets' not installed; WS server disabled.")
            return

        async def handler(ws):
            self._ws_clients.add(ws)
            try:
                async for message in ws:
                    self._handle_incoming_cmd(str(message))
            finally:
                self._ws_clients.discard(ws)

        def runner():
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)

            async def serve():
                async with websockets.serve(handler, self._ws_host, self._ws_port):
                    await asyncio.Future()

            loop.run_until_complete(serve())

        t = threading.Thread(target=runner, daemon=True)
        t.start()

    def _ws_broadcast(self, text: str) -> None:
        if self._loop is None or not self._ws_clients:
            return

        async def _send():
            dead = []
            for ws in list(self._ws_clients):
                try:
                    await ws.send(text)
                except Exception:  # noqa: BLE001
                    dead.append(ws)
            for ws in dead:
                self._ws_clients.discard(ws)

        asyncio.run_coroutine_threadsafe(_send(), self._loop)

    def _broadcast_telemetry(self) -> None:
        with self._lock:
            pkt = {"type": "telemetry", **self._latest_state}
            if self._latest_video_b64 is not None:
                pkt["video_jpeg_b64"] = self._latest_video_b64
        self._ws_broadcast(json.dumps(pkt))

    def _broadcast_map(self) -> None:
        with self._lock:
            if self._latest_map_payload is None:
                return
            pkt = json.dumps(self._latest_map_payload)
        self._ws_broadcast(pkt)

    def _publish_heartbeat(self) -> None:
        hb = ComponentHealth()
        hb.component_name = "gcs"
        hb.stamp = self.get_clock().now().to_msg()
        hb.status = ComponentHealth.OK
        hb.detail = f"GCS bridge ready (clients={len(self._ws_clients)})"
        self._health_pub.publish(hb)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = GcsBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

