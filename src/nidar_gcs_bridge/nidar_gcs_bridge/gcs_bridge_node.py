"""Ground Control Station WebSocket, HTTP status, ROS marker, and MAVLink bridge."""

import asyncio
import base64
import hashlib
import json
import math
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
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
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

try:
    from mavros_msgs.msg import StatusText

    HAS_STATUSTEXT = True
except ImportError:
    HAS_STATUSTEXT = False

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def compute_websocket_accept(sec_websocket_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept header value."""
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_ws_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a server-to-client unmasked RFC 6455 WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


def encode_ws_text_frame(text: str) -> bytes:
    """Encode a UTF-8 text WebSocket frame."""
    return encode_ws_frame(0x1, text.encode("utf-8"))


def decode_ws_frame(buf: bytearray) -> Optional[Tuple[int, bytes]]:
    """Decode one complete WebSocket frame from buf, or return None if incomplete."""
    if len(buf) < 2:
        return None
    b0, b1 = buf[0], buf[1]
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    idx = 2
    if length == 126:
        if len(buf) < idx + 2:
            return None
        length = struct.unpack("!H", buf[idx : idx + 2])[0]
        idx += 2
    elif length == 127:
        if len(buf) < idx + 8:
            return None
        length = struct.unpack("!Q", buf[idx : idx + 8])[0]
        idx += 8

    mask_key = b""
    if masked:
        if len(buf) < idx + 4:
            return None
        mask_key = bytes(buf[idx : idx + 4])
        idx += 4

    if len(buf) < idx + length:
        return None
    raw = bytearray(buf[idx : idx + length])
    del buf[: idx + length]
    if masked:
        for i in range(length):
            raw[i] ^= mask_key[i & 3]
    return opcode, bytes(raw)


def compute_path_length_m(points: List[Tuple[float, float]]) -> float:
    """Compute cumulative 2D Euclidean path length in meters."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        x0, y0 = points[i - 1]
        x1, y1 = points[i]
        if all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            total += math.hypot(x1 - x0, y1 - y0)
    return float(total)


def downsample_path_points(
    points: List[Tuple[float, float, float]], max_points: int = 300
) -> List[Dict[str, float]]:
    """Downsample 3D trajectory points for compact GCS streaming while retaining endpoints."""
    if not points:
        return []
    n = len(points)
    if max_points <= 0 or n <= max_points:
        selected = points
    else:
        step = max(1, (n - 1) // max(1, max_points - 1))
        selected = [points[i] for i in range(0, n, step)]
        if selected[-1] != points[-1]:
            selected.append(points[-1])
    return [{"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)} for x, y, z in selected]


class _StdlibWsClient:
    """Minimal asyncio WebSocket connection wrapper supporting text send + ping/close."""

    def __init__(self, writer: asyncio.StreamWriter) -> None:
        self._writer = writer
        self._closed = False
        self._write_lock = asyncio.Lock()

    async def send(self, text: str) -> None:
        async with self._write_lock:
            if self._closed or self._writer.is_closing():
                raise ConnectionError("WebSocket writer closed")
            self._writer.write(encode_ws_text_frame(text))
            await self._writer.drain()

    async def send_pong(self, payload: bytes) -> None:
        async with self._write_lock:
            if self._closed or self._writer.is_closing():
                return
            self._writer.write(encode_ws_frame(0xA, payload[:125]))
            await self._writer.drain()

    def close(self) -> None:
        self._closed = True
        if not self._writer.is_closing():
            self._writer.close()


class GcsBridgeNode(Node):
    """Streams map, telemetry, trajectory, home, survivors, exploration, and reports to GCS."""

    def __init__(self) -> None:
        super().__init__("gcs_bridge_node")

        self.declare_parameter("ws_host", "0.0.0.0")
        self.declare_parameter("ws_port", 8765)
        self.declare_parameter("telemetry_rate_hz", 5.0)
        self.declare_parameter("map_publish_rate_hz", 1.0)
        self.declare_parameter("stream_video", True)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_footprint_frame", "base_footprint")
        self.declare_parameter("require_gcs_client", False)
        self.declare_parameter("client_timeout_sec", 8.0)

        self._ws_host = str(self.get_parameter("ws_host").value)
        self._ws_port = int(self.get_parameter("ws_port").value)
        self._telem_hz = float(self.get_parameter("telemetry_rate_hz").value)
        self._map_hz = float(self.get_parameter("map_publish_rate_hz").value)
        self._stream_video = bool(self.get_parameter("stream_video").value)
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._footprint_frame = str(self.get_parameter("base_footprint_frame").value)
        self._require_gcs_client = bool(self.get_parameter("require_gcs_client").value)
        self._client_timeout = float(self.get_parameter("client_timeout_sec").value)

        self._lock = threading.Lock()
        self._latest_state: Dict[str, Any] = {
            "mission": {},
            "flight": {},
            "pose": {"frame_id": self._map_frame},
            "home": {"frame_id": self._map_frame, "x": 0.0, "y": 0.0, "z": 0.0, "set": False, "distance_m": 0.0},
            "trajectory": {"frame_id": self._map_frame, "point_count": 0, "total_length_m": 0.0, "points": []},
            "planned_path": {"frame_id": self._map_frame, "waypoint_count": 0, "points": []},
            "exploration": {"remaining_frontiers": 0, "frontier_points": []},
            "health": {},
            "survivors": [],
            "survivor_markers": {"count": 0, "ids": [], "frame_id": self._map_frame},
            "failsafe": {"alerts": []},
            "mission_summary": None,
        }
        self._latest_map_payload: Optional[Dict[str, Any]] = None
        self._latest_video_b64: Optional[str] = None
        self._trajectory_raw: List[Tuple[float, float, float]] = []
        self._planned_path_raw: List[Tuple[float, float, float]] = []
        self._sent_survivor_ids: Set[str] = set()
        self._last_safety_alert: str = ""
        self._ws_clients: Set[_StdlibWsClient] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_listening = False
        self._ws_bind_error: Optional[str] = None
        self._had_ws_client = False
        self._last_client_activity_sec: Optional[float] = None
        self._last_heartbeat_sec = time.monotonic()

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/gcs", reliable_qos
        )
        self._telemetry_pub = self.create_publisher(
            String, "/nidar/gcs/telemetry", reliable_qos
        )
        self._gcs_markers_pub = self.create_publisher(
            MarkerArray, "/nidar/gcs/markers", latched_qos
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
        self.create_subscription(PoseStamped, "/nidar/mission/home_pose", self._home_cb, latched_qos)
        self.create_subscription(Path, "/nidar/nav/trajectory", self._trajectory_cb, latched_qos)
        self.create_subscription(Path, "/nidar/nav/global_path", self._planned_path_cb, reliable_qos)
        self.create_subscription(MarkerArray, "/nidar/exploration/frontiers", self._frontiers_cb, latched_qos)
        self.create_subscription(
            SurvivorArray, "/nidar/survivors/confirmed", self._survivors_cb, latched_qos
        )
        self.create_subscription(
            MarkerArray, "/nidar/survivors/markers", self._survivor_markers_cb, latched_qos
        )
        self.create_subscription(String, "/nidar/mission/summary", self._summary_cb, latched_qos)
        self.create_subscription(OccupancyGrid, "/map", self._map_cb, latched_qos)
        if self._stream_video:
            self.create_subscription(
                Image, "/nidar/perception/debug_image", self._video_cb, qos_profile_sensor_data
            )

        self._start_ws_server()
        self.create_timer(1.0 / max(self._telem_hz, 1.0), self._broadcast_telemetry)
        self.create_timer(1.0 / max(self._map_hz, 0.2), self._broadcast_map)
        self.create_timer(1.0, self._publish_heartbeat)
        self.create_timer(0.5, self._publish_gcs_markers)
        self.get_logger().info(f"GCS bridge initialized on ws://{self._ws_host}:{self._ws_port}.")

    def _resolve_map_pose(self) -> Optional[Tuple[float, float, float, float]]:
        try:
            tf_msg = self._tf_buffer.lookup_transform(
                self._map_frame,
                self._footprint_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.01),
            )
            tr = tf_msg.transform.translation
            q = tf_msg.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            if all(math.isfinite(v) for v in (tr.x, tr.y, tr.z, yaw)):
                return float(tr.x), float(tr.y), float(tr.z), float(yaw)
        except TransformException:
            pass
        return None

    def _record_alert_locked(self, message: str) -> None:
        alerts = self._latest_state["failsafe"]["alerts"]
        if not alerts or alerts[-1].get("message") != message:
            alerts.append({"ts": round(time.time(), 2), "message": message})
            if len(alerts) > 20:
                del alerts[:-20]

    def _mission_cb(self, msg: MissionStatus) -> None:
        alert_text = ""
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
            if msg.state in ("FLIGHT_SAFETY_UNCONFIRMED", "LANDING_RECOVERY", "FAILED"):
                alert_text = f"{msg.state}: {msg.completion_reason or 'Failsafe active'}"
            elif msg.completion_reason and (
                "failsafe" in msg.completion_reason.lower()
                or "lost" in msg.completion_reason.lower()
                or "abort" in msg.completion_reason.lower()
                or "emergency" in msg.completion_reason.lower()
                or "lipo" in msg.completion_reason.lower()
            ):
                alert_text = msg.completion_reason

            if alert_text and alert_text != self._last_safety_alert:
                self._last_safety_alert = alert_text
                self._record_alert_locked(alert_text)
            else:
                alert_text = ""
        if alert_text:
            self._send_mavlink_alert(f"NIDAR ALERT {alert_text}")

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
        map_pose = self._resolve_map_pose()
        if map_pose is not None:
            px, py, pz_tf, yaw = map_pose
            pz = msg.pose.pose.position.z if math.isfinite(msg.pose.pose.position.z) else pz_tf
            frame_id = self._map_frame
        else:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            px, py, pz = float(p.x), float(p.y), float(p.z)
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            frame_id = msg.header.frame_id or self._map_frame

        with self._lock:
            self._latest_state["pose"] = {
                "frame_id": frame_id,
                "x": round(px, 3),
                "y": round(py, 3),
                "z": round(pz, 3),
                "yaw_deg": round(math.degrees(yaw), 1),
            }
            home = self._latest_state["home"]
            home["distance_m"] = round(math.hypot(px - home["x"], py - home["y"]), 3)

    def _home_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            return
        with self._lock:
            px = float(self._latest_state["pose"].get("x", p.x))
            py = float(self._latest_state["pose"].get("y", p.y))
            self._latest_state["home"] = {
                "frame_id": msg.header.frame_id or self._map_frame,
                "x": round(float(p.x), 3),
                "y": round(float(p.y), 3),
                "z": round(float(p.z) if math.isfinite(p.z) else 0.0, 3),
                "set": True,
                "distance_m": round(math.hypot(px - float(p.x), py - float(p.y)), 3),
            }

    def _trajectory_cb(self, msg: Path) -> None:
        raw_3d = [
            (
                float(ps.pose.position.x),
                float(ps.pose.position.y),
                float(ps.pose.position.z) if math.isfinite(ps.pose.position.z) else 0.0,
            )
            for ps in msg.poses
            if math.isfinite(ps.pose.position.x) and math.isfinite(ps.pose.position.y)
        ]
        length_m = compute_path_length_m([(x, y) for x, y, _ in raw_3d])
        with self._lock:
            self._trajectory_raw = raw_3d
            self._latest_state["trajectory"] = {
                "frame_id": msg.header.frame_id or self._map_frame,
                "point_count": len(raw_3d),
                "total_length_m": round(length_m, 3),
                "points": downsample_path_points(raw_3d, max_points=300),
            }

    def _planned_path_cb(self, msg: Path) -> None:
        raw_3d = [
            (
                float(ps.pose.position.x),
                float(ps.pose.position.y),
                float(ps.pose.position.z) if math.isfinite(ps.pose.position.z) else 0.0,
            )
            for ps in msg.poses
            if math.isfinite(ps.pose.position.x) and math.isfinite(ps.pose.position.y)
        ]
        with self._lock:
            self._planned_path_raw = raw_3d
            self._latest_state["planned_path"] = {
                "frame_id": msg.header.frame_id or self._map_frame,
                "waypoint_count": len(raw_3d),
                "points": downsample_path_points(raw_3d, max_points=120),
            }

    def _frontiers_cb(self, msg: MarkerArray) -> None:
        pts = [
            {"x": round(float(m.pose.position.x), 3), "y": round(float(m.pose.position.y), 3)}
            for m in msg.markers
            if m.action == Marker.ADD and math.isfinite(m.pose.position.x) and math.isfinite(m.pose.position.y)
        ]
        with self._lock:
            self._latest_state["exploration"] = {
                "remaining_frontiers": len(pts),
                "frontier_points": pts,
            }

    def _survivors_cb(self, msg: SurvivorArray) -> None:
        items = []
        new_alerts: List[str] = []
        for s in msg.survivors:
            items.append(
                {
                    "survivor_id": s.survivor_id,
                    "x": round(s.map_position.x, 3),
                    "y": round(s.map_position.y, 3),
                    "z": round(s.map_position.z, 3),
                    "confidence": round(s.confidence, 2),
                    "thermal_confirmed": bool(s.thermal_confirmed),
                    "peak_temp_c": round(s.peak_temp_c, 1),
                    "observation_count": int(s.observation_count),
                }
            )
            if s.survivor_id not in self._sent_survivor_ids:
                self._sent_survivor_ids.add(s.survivor_id)
                new_alerts.append(
                    f"NIDAR {s.survivor_id} @ ({s.map_position.x:.2f},{s.map_position.y:.2f})"
                )
        with self._lock:
            self._latest_state["survivors"] = items
        for alert in new_alerts:
            self._send_mavlink_alert(alert)

    def _survivor_markers_cb(self, msg: MarkerArray) -> None:
        add_markers = [m for m in msg.markers if m.action == Marker.ADD]
        ids = sorted({m.text for m in add_markers if m.text})
        with self._lock:
            self._latest_state["survivor_markers"] = {
                "count": len(add_markers),
                "ids": ids,
                "frame_id": add_markers[0].header.frame_id if add_markers else self._map_frame,
            }

    def _summary_cb(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
        except json.JSONDecodeError:
            parsed = {"raw": msg.data}
        with self._lock:
            self._latest_state["mission_summary"] = parsed
        self._ws_broadcast(json.dumps({"type": "mission_summary", "summary": parsed}))

    def _map_cb(self, msg: OccupancyGrid) -> None:
        w, h = msg.info.width, msg.info.height
        if w == 0 or h == 0:
            return
        # Downsample 2x for compact GCS streaming
        arr = np.asarray(msg.data, dtype=np.int8).reshape((h, w))[::2, ::2]
        with self._lock:
            self._latest_map_payload = {
                "type": "map",
                "frame_id": msg.header.frame_id or self._map_frame,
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

    def _send_command_ack(self, client: Optional[_StdlibWsClient], cmd: str, accepted: bool, message: str) -> None:
        if client is None or self._loop is None:
            return
        pkt = json.dumps({
            "type": "command_ack",
            "command": cmd,
            "accepted": bool(accepted),
            "message": message,
        })

        async def _send_one():
            try:
                await client.send(pkt)
            except Exception:  # noqa: BLE001
                pass

        asyncio.run_coroutine_threadsafe(_send_one(), self._loop)

    def _handle_incoming_cmd(self, raw: str, client: Optional[_StdlibWsClient] = None) -> None:
        with self._lock:
            self._last_client_activity_sec = time.monotonic()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return
        cmd_name = str(payload.get("command", "")).upper()
        if cmd_name in ("PING", "HEARTBEAT"):
            if client is not None and self._loop is not None:
                pong = json.dumps({"type": "pong", "ts": round(time.time(), 3)})

                async def _send_pong():
                    try:
                        await client.send(pong)
                    except Exception:  # noqa: BLE001
                        pass

                asyncio.run_coroutine_threadsafe(_send_pong(), self._loop)
            return

        cmd_map = {
            "START": MissionCommand.Request.START,
            "PAUSE": MissionCommand.Request.PAUSE,
            "RESUME": MissionCommand.Request.RESUME,
            "ABORT": MissionCommand.Request.ABORT,
            "RETURN_HOME": MissionCommand.Request.RETURN_HOME,
            "EMERGENCY_LAND": MissionCommand.Request.EMERGENCY_LAND,
        }
        if cmd_name not in cmd_map:
            self._send_command_ack(client, cmd_name, False, f"Unknown GCS command: {cmd_name}")
            return
        if not self._cmd_cli.service_is_ready():
            self._send_command_ack(client, cmd_name, False, "Mission command service not ready")
            return
        req = MissionCommand.Request()
        req.command = cmd_map[cmd_name]
        fut = self._cmd_cli.call_async(req)
        fut.add_done_callback(lambda f: self._on_cmd_response(f, cmd_name, client))

    def _on_cmd_response(self, fut, cmd_name: str, client: Optional[_StdlibWsClient]) -> None:
        try:
            res = fut.result()
            self._send_command_ack(client, cmd_name, res.accepted, res.message)
        except Exception as exc:  # noqa: BLE001
            self._send_command_ack(client, cmd_name, False, f"Service error: {exc}")

    def _snapshot_telemetry_json(self) -> str:
        with self._lock:
            pkt = {"type": "telemetry", **self._latest_state}
            pkt["failsafe"] = {
                **pkt["failsafe"],
                "gcs_ws_listening": self._ws_listening,
                "gcs_clients": len(self._ws_clients),
                "gcs_link_active": self._gcs_link_healthy()[0],
            }
            if self._latest_video_b64 is not None:
                pkt["video_jpeg_b64"] = self._latest_video_b64
        return json.dumps(pkt)

    def _start_ws_server(self) -> None:
        ready_ev = threading.Event()

        async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            client: Optional[_StdlibWsClient] = None
            try:
                raw_req = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            except Exception:  # noqa: BLE001
                writer.close()
                return

            lines = raw_req.decode("latin1", errors="ignore").split("\r\n")
            headers: Dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            ws_key = headers.get("sec-websocket-key")
            if "websocket" not in headers.get("upgrade", "").lower() or not ws_key:
                # Non-WS HTTP GET returns JSON status snapshot cleanly for health/browser checks
                body = self._snapshot_telemetry_json().encode("utf-8")
                resp = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + body
                )
                writer.write(resp)
                try:
                    await writer.drain()
                except Exception:  # noqa: BLE001
                    pass
                writer.close()
                return

            accept = compute_websocket_accept(ws_key)
            handshake = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
            writer.write(handshake)
            await writer.drain()

            client = _StdlibWsClient(writer)
            with self._lock:
                self._ws_clients.add(client)
                self._had_ws_client = True
                self._last_client_activity_sec = time.monotonic()

            # Push immediate map + summary + telemetry state to newly connected GCS client
            try:
                await client.send(self._snapshot_telemetry_json())
                with self._lock:
                    map_pkt = (
                        json.dumps(self._latest_map_payload)
                        if self._latest_map_payload is not None
                        else None
                    )
                if map_pkt is not None:
                    await client.send(map_pkt)

                buf = bytearray()
                while True:
                    chunk = await reader.read(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        frame = decode_ws_frame(buf)
                        if frame is None:
                            break
                        opcode, payload = frame
                        if opcode == 0x8:  # CLOSE
                            return
                        if opcode == 0x9:  # PING
                            await client.send_pong(payload)
                        elif opcode in (0x1, 0x2):  # TEXT / BINARY JSON
                            self._handle_incoming_cmd(
                                payload.decode("utf-8", errors="ignore"), client
                            )
            except Exception:  # noqa: BLE001
                pass
            finally:
                with self._lock:
                    self._ws_clients.discard(client)
                client.close()

        def runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)

            async def serve() -> None:
                try:
                    server = await asyncio.start_server(handle_conn, self._ws_host, self._ws_port)
                except Exception as exc:  # noqa: BLE001
                    self._ws_bind_error = str(exc)
                    self._ws_listening = False
                    ready_ev.set()
                    return
                self._ws_listening = True
                self._ws_bind_error = None
                ready_ev.set()
                async with server:
                    await server.serve_forever()

            try:
                loop.run_until_complete(serve())
            except Exception as exc:  # noqa: BLE001
                self._ws_bind_error = str(exc)
                self._ws_listening = False
                ready_ev.set()

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        ready_ev.wait(timeout=2.0)

    def _ws_broadcast(self, text: str) -> None:
        if self._loop is None:
            return
        with self._lock:
            clients = list(self._ws_clients)
        if not clients:
            return

        async def _send() -> None:
            dead: List[_StdlibWsClient] = []
            for client in clients:
                try:
                    await client.send(text)
                except Exception:  # noqa: BLE001
                    dead.append(client)
            if dead:
                with self._lock:
                    for client in dead:
                        self._ws_clients.discard(client)

        asyncio.run_coroutine_threadsafe(_send(), self._loop)

    def _broadcast_telemetry(self) -> None:
        pkt_str = self._snapshot_telemetry_json()
        msg = String()
        msg.data = pkt_str
        self._telemetry_pub.publish(msg)
        self._ws_broadcast(pkt_str)

    def _broadcast_map(self) -> None:
        with self._lock:
            if self._latest_map_payload is None:
                return
            pkt = json.dumps(self._latest_map_payload)
        self._ws_broadcast(pkt)

    def _publish_gcs_markers(self) -> None:
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        stamp = self.get_clock().now().to_msg()
        with self._lock:
            home = dict(self._latest_state["home"])
            traj_pts = list(self._trajectory_raw)
            plan_pts = list(self._planned_path_raw)

        # Home position sphere + label
        hx, hy = float(home["x"]), float(home["y"])
        hm = Marker()
        hm.header.frame_id = self._map_frame
        hm.header.stamp = stamp
        hm.ns = "home"
        hm.id = 1
        hm.type = Marker.SPHERE
        hm.action = Marker.ADD
        hm.pose.position.x = hx
        hm.pose.position.y = hy
        hm.pose.position.z = 0.25
        hm.pose.orientation.w = 1.0
        hm.scale.x = 0.45
        hm.scale.y = 0.45
        hm.scale.z = 0.45
        hm.color.r = 0.1
        hm.color.g = 0.45
        hm.color.b = 1.0
        hm.color.a = 0.95
        arr.markers.append(hm)

        ht = Marker()
        ht.header = hm.header
        ht.ns = "home_label"
        ht.id = 2
        ht.type = Marker.TEXT_VIEW_FACING
        ht.action = Marker.ADD
        ht.pose.position.x = hx
        ht.pose.position.y = hy
        ht.pose.position.z = 0.85
        ht.pose.orientation.w = 1.0
        ht.scale.z = 0.30
        ht.color.r = 1.0
        ht.color.g = 1.0
        ht.color.b = 1.0
        ht.color.a = 0.95
        ht.text = "HOME"
        arr.markers.append(ht)

        # Recorded trajectory LINE_STRIP
        if len(traj_pts) >= 2:
            tm = Marker()
            tm.header.frame_id = self._map_frame
            tm.header.stamp = stamp
            tm.ns = "trajectory"
            tm.id = 3
            tm.type = Marker.LINE_STRIP
            tm.action = Marker.ADD
            tm.pose.orientation.w = 1.0
            tm.scale.x = 0.08
            tm.color.r = 0.15
            tm.color.g = 0.90
            tm.color.b = 0.35
            tm.color.a = 0.95
            tm.points = [Point(x=x, y=y, z=max(0.15, z)) for x, y, z in traj_pts]
            arr.markers.append(tm)

        # Active planned / RTH path LINE_STRIP
        if len(plan_pts) >= 2:
            pm = Marker()
            pm.header.frame_id = self._map_frame
            pm.header.stamp = stamp
            pm.ns = "planned_path"
            pm.id = 4
            pm.type = Marker.LINE_STRIP
            pm.action = Marker.ADD
            pm.pose.orientation.w = 1.0
            pm.scale.x = 0.06
            pm.color.r = 1.0
            pm.color.g = 0.80
            pm.color.b = 0.10
            pm.color.a = 0.90
            pm.points = [Point(x=x, y=y, z=0.5) for x, y, _z in plan_pts]
            arr.markers.append(pm)

        self._gcs_markers_pub.publish(arr)

    def _gcs_link_healthy(self) -> Tuple[bool, str]:
        if self._ws_bind_error:
            return False, f"GCS WebSocket error: {self._ws_bind_error}"
        if not self._ws_listening:
            return False, "GCS WebSocket server not listening"
        if self._require_gcs_client:
            if not self._ws_clients:
                return False, "No active GCS WebSocket client connected"
            if (
                self._last_client_activity_sec is not None
                and (time.monotonic() - self._last_client_activity_sec) > self._client_timeout
            ):
                return False, "GCS client heartbeat timed out"
        return True, f"GCS bridge ready (clients={len(self._ws_clients)})"

    def _publish_heartbeat(self) -> None:
        ok, detail = self._gcs_link_healthy()
        hb = ComponentHealth()
        hb.component_name = "gcs"
        hb.stamp = self.get_clock().now().to_msg()
        hb.status = ComponentHealth.OK if ok else ComponentHealth.ERROR
        hb.detail = detail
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
