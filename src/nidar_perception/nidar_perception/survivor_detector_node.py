"""Hailo-8/8L survivor detection node with thermal-assisted ROI validation."""

import math
from pathlib import Path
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
        first_tensor = next(iter(outputs.values()))
        # Standard Hailo YOLOv8 NMS output: list/array per class (class 0 = person)
        person_boxes = first_tensor[0][0] if len(first_tensor) > 0 and len(first_tensor[0]) > 0 else []
        for det in person_boxes:
            if len(det) < 5:
                continue
            y_min, x_min, y_max, x_max, score = [float(v) for v in det[:5]]
            if score < self._conf_thresh:
                continue
            x0 = max(0, int(x_min * img_w))
            y0 = max(0, int(y_min * img_h))
            bw = max(1, int((x_max - x_min) * img_w))
            bh = max(1, int((y_max - y_min) * img_h))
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

        self._hailo = _HailoDetectorBackend(hef_path, self._rgb_thresh)
        self._latest_thermal: Optional[ThermalFrame] = None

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

    def _thermal_cb(self, msg: ThermalFrame) -> None:
        self._latest_thermal = msg

    def _fallback_detect(self, bgr: np.ndarray) -> List[Tuple[int, int, int, int, float, str]]:
        """Detect rescue-vest / high-visibility survivor blobs when Hailo hardware is absent."""
        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        mask = (r > 180) & (g < 140) & (b < 80)
        ys, xs = np.where(mask)
        if len(xs) < 120:
            return []
        x0, x1 = int(np.min(xs)), int(np.max(xs))
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if bw < 12 or bh < 20:
            return []
        fill_ratio = float(len(xs)) / float(bw * bh)
        conf = min(0.95, max(0.55, 0.55 + 0.4 * fill_ratio))
        return [(x0, y0, bw, bh, conf, "survivor")]

    def _evaluate_thermal_roi(
        self, bx: int, by: int, bw: int, bh: int, img_w: int, img_h: int
    ) -> Tuple[float, float, bool]:
        if self._latest_thermal is None or not self._latest_thermal.temperatures_c:
            return 0.0, 0.0, False

        tw = int(self._latest_thermal.width)
        th = int(self._latest_thermal.height)
        grid = np.asarray(self._latest_thermal.temperatures_c, dtype=np.float32).reshape((th, tw))

        # Project RGB normalized X offset through tangent ratio of HFOVs into thermal pixels
        cx_norm = ((bx + 0.5 * bw) / max(img_w, 1)) - 0.5
        cy_norm = ((by + 0.5 * bh) / max(img_h, 1)) - 0.5
        fov_scale = math.tan(self._rgb_hfov * 0.5) / max(math.tan(self._therm_hfov * 0.5), 1e-3)
        tx_norm = 0.5 + cx_norm * fov_scale
        ty_norm = 0.5 + cy_norm * fov_scale

        if not (-0.1 <= tx_norm <= 1.1 and -0.1 <= ty_norm <= 1.1):
            return 0.0, 0.0, False

        tx_c = int(np.clip(tx_norm * tw, 0, tw - 1))
        ty_c = int(np.clip(ty_norm * th, 0, th - 1))
        rad_x = max(2, int(0.12 * tw))
        rad_y = max(2, int(0.15 * th))
        roi = grid[
            max(0, ty_c - rad_y) : min(th, ty_c + rad_y + 1),
            max(0, tx_c - rad_x) : min(tw, tx_c + rad_x + 1),
        ]
        max_temp = float(np.max(roi)) if roi.size > 0 else 0.0
        confirmed = self._t_min <= max_temp <= self._t_max
        t_conf = 1.0 if confirmed else 0.1
        return max_temp, t_conf, confirmed

    def _image_cb(self, msg: Image) -> None:
        if msg.encoding not in ("bgr8", "rgb8"):
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        bgr = arr[:, :, ::-1].copy() if msg.encoding == "rgb8" else arr.copy()

        raw_dets = self._hailo.infer(bgr) if self._hailo.available else self._fallback_detect(bgr)

        out = DetectionArray()
        out.header = msg.header
        out.header.frame_id = msg.header.frame_id or "camera_optical_frame"

        for bx, by, bw, bh, rgb_conf, label in raw_dets:
            max_temp, t_conf, t_ok = self._evaluate_thermal_roi(
                bx, by, bw, bh, msg.width, msg.height
            )
            if self._require_thermal and not t_ok:
                continue
            fused = (1.0 - self._t_weight) * rgb_conf + self._t_weight * (t_conf if t_ok else rgb_conf)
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
        health.detail = (
            "HailoRT HEF active"
            if self._hailo.available
            else "Fallback detector active" + (" (mock)" if self._mock_mode else "")
        )
        self._health_pub.publish(health)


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

