"""Hailo-8/8L survivor detection node with thermal-assisted ROI validation."""

from collections import deque
import math
from pathlib import Path
import time
from typing import List, Optional, Tuple

from nidar_interfaces.msg import (
    ComponentHealth,
    Detection,
    DetectionArray,
    ThermalFrame,
)
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image


def evaluate_thermal_roi(
    thermal_msg: Optional[ThermalFrame],
    bx: int,
    by: int,
    bw: int,
    bh: int,
    img_w: int,
    img_h: int,
    rgb_hfov_rad: float,
    therm_hfov_rad: float,
    t_min_c: float,
    t_max_c: float,
) -> Tuple[float, float, bool, bool]:
    """Project RGB bbox center into thermal frame and return (max_temp_c, t_conf, confirmed, in_fov)."""
    if (
        thermal_msg is None
        or not thermal_msg.temperatures_c
        or thermal_msg.width <= 0
        or thermal_msg.height <= 0
        or img_w <= 0
        or img_h <= 0
    ):
        return 0.0, 0.0, False, False

    tw = int(thermal_msg.width)
    th = int(thermal_msg.height)
    if len(thermal_msg.temperatures_c) != tw * th:
        return 0.0, 0.0, False, False
    grid = np.asarray(thermal_msg.temperatures_c, dtype=np.float32).reshape((th, tw))

    fx_rgb = (img_w * 0.5) / max(math.tan(rgb_hfov_rad * 0.5), 1e-3)
    fx_th = (tw * 0.5) / max(math.tan(therm_hfov_rad * 0.5), 1e-3)
    dx_ang = (bx + 0.5 * bw - img_w * 0.5) / fx_rgb
    dy_ang = (by + 0.5 * bh - img_h * 0.5) / fx_rgb

    tx_f = (tw * 0.5) + fx_th * dx_ang
    ty_f = (th * 0.5) + fx_th * dy_ang
    if not (-1.0 <= tx_f <= tw and -1.0 <= ty_f <= th):
        return 0.0, 0.0, False, False

    tx_c = int(np.clip(tx_f, 0, tw - 1))
    ty_c = int(np.clip(ty_f, 0, th - 1))
    rad_x = max(2, int(0.12 * tw))
    rad_y = max(2, int(0.15 * th))
    roi = grid[
        max(0, ty_c - rad_y) : min(th, ty_c + rad_y + 1),
        max(0, tx_c - rad_x) : min(tw, tx_c + rad_x + 1),
    ]
    finite_roi = roi[np.isfinite(roi)]
    if finite_roi.size == 0:
        return 0.0, 0.0, False, False

    max_temp = float(np.max(finite_roi))
    confirmed = t_min_c <= max_temp <= t_max_c
    t_conf = 1.0 if confirmed else 0.1
    return max_temp, t_conf, confirmed, True


def fuse_rgb_thermal_confidence(
    rgb_conf: float,
    t_conf: float,
    t_confirmed: bool,
    in_thermal_fov: bool,
    thermal_weight: float,
) -> float:
    """Fuse RGB detection confidence with thermal evidence inside the thermal FOV."""
    if not in_thermal_fov:
        return float(rgb_conf)
    w = max(0.0, min(1.0, float(thermal_weight)))
    evidence = 1.0 if t_confirmed else float(t_conf)
    return float((1.0 - w) * float(rgb_conf) + w * evidence)


def detect_fallback_survivors(bgr: np.ndarray) -> List[Tuple[int, int, int, int, float, str]]:
    """Detect separate high-visibility rescue-vest survivor blobs when Hailo is absent."""
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return []
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    mask = (
        (r > 135)
        & (g < 150)
        & (b < 90)
        & ((r - g) >= 55)
        & ((r - b) >= 85)
    ).astype(np.uint8)
    if int(np.count_nonzero(mask)) < 80:
        return []

    boxes: List[Tuple[int, int, int, int, int]] = []
    try:
        import cv2  # type: ignore

        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        for lbl in range(1, num_labels):
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            boxes.append((x0, y0, bw, bh, area))
    except ImportError:
        h, w = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        ys, xs = np.where(mask > 0)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            q = deque([(sx, sy)])
            visited[sy, sx] = True
            min_x = max_x = sx
            min_y = max_y = sy
            area = 0
            while q:
                cx, cy = q.popleft()
                area += 1
                min_x = min(min_x, cx)
                max_x = max(max_x, cx)
                min_y = min(min_y, cy)
                max_y = max(max_y, cy)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((nx, ny))
            boxes.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area))

    detections: List[Tuple[int, int, int, int, float, str]] = []
    for x0, y0, bw, bh, area in boxes:
        if area < 80 or bw < 10 or bh < 16:
            continue
        aspect = float(bw) / float(max(bh, 1))
        if not (0.15 <= aspect <= 2.5):
            continue
        fill_ratio = min(1.0, float(area) / float(max(1, bw * bh)))
        conf = min(0.95, max(0.55, 0.55 + 0.4 * fill_ratio))
        detections.append((x0, y0, bw, bh, conf, "survivor"))
    return detections


class _HailoDetectorBackend:
    """Wraps HailoRT HEF inference when hailo_platform and HEF model are available."""

    def __init__(self, hef_path: str, conf_thresh: float) -> None:
        self.available = False
        self._conf_thresh = conf_thresh
        self._vdevice = None
        self._network_group = None
        self._input_name = ""
        self._input_shape = (640, 640)

        if not Path(hef_path).is_file():
            return
        try:
            from hailo_platform import (  # type: ignore
                ConfigureParams,
                FormatType,
                HEF,
                InferVStreams,
                InputVStreamParams,
                OutputVStreamParams,
                VDevice,
            )

            self._InferVStreams = InferVStreams
            hef = HEF(hef_path)
            self._vdevice = VDevice()
            cfg = ConfigureParams.create_from_hef(hef=hef, interface=None)
            self._network_group = self._vdevice.configure(hef, cfg)[0]
            in_info = hef.get_input_vstream_infos()[0]
            self._input_name = in_info.name
            self._input_shape = (int(in_info.shape[1]), int(in_info.shape[0]))
            self._in_params = InputVStreamParams.make(
                self._network_group, quantized=False, format_type=FormatType.UINT8
            )
            self._out_params = OutputVStreamParams.make(
                self._network_group, quantized=False, format_type=FormatType.FLOAT32
            )
            self.available = True
        except Exception:  # noqa: BLE001
            self.close()
            self.available = False

    def close(self) -> None:
        if self._vdevice is not None:
            try:
                self._vdevice.release()
            except Exception:  # noqa: BLE001
                pass
            self._vdevice = None
        self._network_group = None
        self.available = False

    def infer(self, bgr: np.ndarray) -> List[Tuple[int, int, int, int, float, str]]:
        if not self.available:
            return []
        try:
            import cv2  # type: ignore

            h_in, w_in = self._input_shape[1], self._input_shape[0]
            resized = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w_in, h_in))
            batch = np.expand_dims(resized, axis=0)
            with self._network_group.activate():
                with self._InferVStreams(
                    self._network_group, self._in_params, self._out_params
                ) as pipe:
                    outputs = pipe.infer({self._input_name: batch})
            return self._parse_nms_outputs(outputs, bgr.shape[1], bgr.shape[0])
        except Exception:  # noqa: BLE001
            return []

    def _parse_nms_outputs(
        self, outputs: dict, img_w: int, img_h: int
    ) -> List[Tuple[int, int, int, int, float, str]]:
        detections: List[Tuple[int, int, int, int, float, str]] = []
        if not outputs or img_w <= 0 or img_h <= 0:
            return detections
        first_tensor = next(iter(outputs.values()))
        # Standard Hailo YOLOv8 NMS output: list/array per class (class 0 = person)
        person_boxes = (
            first_tensor[0][0]
            if len(first_tensor) > 0 and len(first_tensor[0]) > 0
            else []
        )
        in_w, in_h = max(1, self._input_shape[0]), max(1, self._input_shape[1])
        for det in person_boxes:
            if len(det) < 5:
                continue
            y_min, x_min, y_max, x_max, score = [float(v) for v in det[:5]]
            if not all(math.isfinite(v) for v in (y_min, x_min, y_max, x_max, score)):
                continue
            if score < self._conf_thresh or x_max <= x_min or y_max <= y_min:
                continue
            if max(x_max, y_max) > 1.5:
                x_min, x_max = x_min / in_w, x_max / in_w
                y_min, y_max = y_min / in_h, y_max / in_h
            x0 = max(0, min(img_w - 1, int(x_min * img_w)))
            y0 = max(0, min(img_h - 1, int(y_min * img_h)))
            x1 = max(x0 + 1, min(img_w, int(x_max * img_w)))
            y1 = max(y0 + 1, min(img_h, int(y_max * img_h)))
            bw = x1 - x0
            bh = y1 - y0
            detections.append((x0, y0, bw, bh, score, "person"))
        return detections


class SurvivorDetectorNode(Node):
    """Detects survivors in RGB frames using HailoRT (or fallback) and validates via thermal."""

    def __init__(self) -> None:
        super().__init__("survivor_detector_node")

        self.declare_parameter("mock_mode", False)
        self.declare_parameter("hailo_hef_path", "/opt/nidar/models/yolov8n_survivor.hef")
        self.declare_parameter("rgb_conf_threshold", 0.50)
        self.declare_parameter("thermal_min_human_c", 30.0)
        self.declare_parameter("thermal_max_human_c", 42.0)
        self.declare_parameter("thermal_boost_weight", 0.30)
        self.declare_parameter("fused_conf_threshold", 0.55)
        self.declare_parameter("require_thermal_for_confirm", False)
        self.declare_parameter("rgb_hfov_deg", 110.0)
        self.declare_parameter("thermal_hfov_deg", 55.0)
        self.declare_parameter("thermal_timeout_sec", 1.5)

        self._mock_mode = bool(self.get_parameter("mock_mode").value)
        hef_path = str(self.get_parameter("hailo_hef_path").value)
        self._rgb_thresh = float(self.get_parameter("rgb_conf_threshold").value)
        self._t_min = float(self.get_parameter("thermal_min_human_c").value)
        self._t_max = float(self.get_parameter("thermal_max_human_c").value)
        self._t_weight = float(self.get_parameter("thermal_boost_weight").value)
        self._fused_thresh = float(self.get_parameter("fused_conf_threshold").value)
        self._require_thermal = bool(self.get_parameter("require_thermal_for_confirm").value)
        self._rgb_hfov = math.radians(float(self.get_parameter("rgb_hfov_deg").value))
        self._therm_hfov = math.radians(float(self.get_parameter("thermal_hfov_deg").value))
        self._thermal_timeout = float(self.get_parameter("thermal_timeout_sec").value)
        self._use_sim_clock = bool(self.get_parameter("use_sim_time").value)

        self._hailo = _HailoDetectorBackend(hef_path, self._rgb_thresh)
        self._latest_thermal: Optional[ThermalFrame] = None
        self._last_thermal_monotonic: Optional[float] = None

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._det_pub = self.create_publisher(
            DetectionArray, "/nidar/perception/detections", reliable_qos
        )
        self._dbg_pub = self.create_publisher(
            Image, "/nidar/perception/debug_image", qos_profile_sensor_data
        )
        self._health_pub = self.create_publisher(
            ComponentHealth, "/nidar/health/perception", reliable_qos
        )

        self.create_subscription(
            Image, "/nidar/camera/image_raw", self._image_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            ThermalFrame, "/nidar/thermal/temp_grid", self._thermal_cb, qos_profile_sensor_data
        )
        self.create_timer(1.0, self._publish_health)

        mode_str = "HailoRT HEF" if self._hailo.available else "Color/Contour Fallback"
        self.get_logger().info(f"Perception initialized using backend: {mode_str}.")

    def _det_now_sec(self) -> float:
        if getattr(self, "_use_sim_clock", False):
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _thermal_cb(self, msg: ThermalFrame) -> None:
        if (
            msg.width <= 0
            or msg.height <= 0
            or len(msg.temperatures_c) != int(msg.width) * int(msg.height)
        ):
            return
        self._latest_thermal = msg
        self._last_thermal_monotonic = self._det_now_sec()

    def _thermal_is_fresh(self, now_s: Optional[float] = None) -> bool:
        now = self._det_now_sec() if now_s is None else now_s
        if self._latest_thermal is None or self._last_thermal_monotonic is None:
            return False
        age = now - self._last_thermal_monotonic
        return math.isfinite(age) and 0.0 <= age <= self._thermal_timeout

    def _fallback_detect(self, bgr: np.ndarray) -> List[Tuple[int, int, int, int, float, str]]:
        return detect_fallback_survivors(bgr)

    def _evaluate_thermal_roi(
        self, bx: int, by: int, bw: int, bh: int, img_w: int, img_h: int
    ) -> Tuple[float, float, bool, bool]:
        if not self._thermal_is_fresh():
            return 0.0, 0.0, False, False
        return evaluate_thermal_roi(
            self._latest_thermal,
            bx,
            by,
            bw,
            bh,
            img_w,
            img_h,
            self._rgb_hfov,
            self._therm_hfov,
            self._t_min,
            self._t_max,
        )

    def _image_cb(self, msg: Image) -> None:
        if msg.encoding not in ("bgr8", "rgb8") or msg.width <= 0 or msg.height <= 0:
            return
        expected_bytes = int(msg.height) * int(msg.width) * 3
        if len(msg.data) != expected_bytes:
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        bgr = arr[:, :, ::-1].copy() if msg.encoding == "rgb8" else arr.copy()

        raw_dets = self._hailo.infer(bgr) if self._hailo.available else self._fallback_detect(bgr)

        out = DetectionArray()
        out.header = msg.header
        out.header.frame_id = msg.header.frame_id or "camera_optical_frame"

        for bx, by, bw, bh, rgb_conf, label in raw_dets:
            max_temp, t_conf, t_ok, in_therm_fov = self._evaluate_thermal_roi(
                bx, by, bw, bh, msg.width, msg.height
            )
            if self._require_thermal and not t_ok:
                continue
            fused = fuse_rgb_thermal_confidence(
                rgb_conf, t_conf, t_ok, in_therm_fov, self._t_weight
            )
            if fused < self._fused_thresh:
                continue

            det = Detection()
            det.header = out.header
            det.label = label
            det.rgb_confidence = float(rgb_conf)
            det.thermal_confidence = float(t_conf)
            det.fused_confidence = float(fused)
            det.max_roi_temp_c = float(max_temp)
            det.bbox_x = int(bx)
            det.bbox_y = int(by)
            det.bbox_w = int(bw)
            det.bbox_h = int(bh)
            det.thermal_confirmed = bool(t_ok)
            out.detections.append(det)

            # Draw box on debug image
            x1 = min(msg.width - 1, bx + bw)
            y1 = min(msg.height - 1, by + bh)
            color = (0, 255, 0) if t_ok else (0, 200, 255)
            bgr[by : min(by + 3, y1), bx:x1] = color
            bgr[max(by, y1 - 3) : y1, bx:x1] = color
            bgr[by:y1, bx : min(bx + 3, x1)] = color
            bgr[by:y1, max(bx, x1 - 3) : x1] = color

        self._det_pub.publish(out)

        dbg = Image()
        dbg.header = msg.header
        dbg.height = msg.height
        dbg.width = msg.width
        dbg.encoding = "bgr8"
        dbg.is_bigendian = False
        dbg.step = int(msg.width * 3)
        dbg.data = bgr.tobytes()
        self._dbg_pub.publish(dbg)

    def _publish_health(self) -> None:
        health = ComponentHealth()
        health.component_name = "perception"
        health.stamp = self.get_clock().now().to_msg()
        health.status = ComponentHealth.OK
        thermal_state = "thermal_ok" if self._thermal_is_fresh() else "thermal_stale"
        health.detail = (
            f"HailoRT HEF active ({thermal_state})"
            if self._hailo.available
            else f"Fallback detector active ({thermal_state})"
            + (" (mock)" if self._mock_mode else "")
        )
        self._health_pub.publish(health)

    def destroy_node(self) -> None:
        self._hailo.close()
        super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = SurvivorDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
