"""Aggregates component health heartbeats for Phase 1 system initialization."""

import time
from typing import Dict, List, Optional, Tuple

from nidar_interfaces.msg import ComponentHealth, SystemHealth
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy


REQUIRED_COMPONENTS = (
    "lidar",
    "camera",
    "thermal",
    "pixhawk",
    "battery",
    "perception",
    "gcs",
)


class SystemHealthNode(Node):
    """Publishes aggregated /nidar/system/health from all hardware and comms modules."""

    def __init__(self) -> None:
        super().__init__("system_health_node")
        self.declare_parameter("heartbeat_timeout_sec", 3.0)
        self._timeout = float(self.get_parameter("heartbeat_timeout_sec").value)

        self._latest: Dict[str, Tuple[ComponentHealth, float]] = {}
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(SystemHealth, "/nidar/system/health", reliable_qos)

        for name in REQUIRED_COMPONENTS:
            self.create_subscription(
                ComponentHealth,
                f"/nidar/health/{name}",
                lambda msg, comp=name: self._health_cb(comp, msg),
                reliable_qos,
            )

        self.create_timer(0.5, self._publish_aggregate)
        self.get_logger().info("System health aggregator initialized.")

    def _health_cb(self, comp: str, msg: ComponentHealth) -> None:
        self._latest[comp] = (msg, time.monotonic())

    def _publish_aggregate(self) -> None:
        now_s = time.monotonic()
        now_msg = self.get_clock().now().to_msg()

        agg = SystemHealth()
        agg.header.stamp = now_msg
        all_ready = True

        for name in REQUIRED_COMPONENTS:
            if name not in self._latest:
                ch = ComponentHealth()
                ch.component_name = name
                ch.status = ComponentHealth.UNKNOWN
                ch.detail = "No heartbeat received yet"
                ch.stamp = now_msg
                agg.components.append(ch)
                all_ready = False
                continue

            msg, rx_time = self._latest[name]
            if (now_s - rx_time) > self._timeout:
                ch = ComponentHealth()
                ch.component_name = name
                ch.status = ComponentHealth.ERROR
                ch.detail = f"Heartbeat stale ({now_s - rx_time:.1f}s)"
                ch.stamp = now_msg
                agg.components.append(ch)
                all_ready = False
                continue

            agg.components.append(msg)
            if msg.status != ComponentHealth.OK:
                all_ready = False

        agg.all_ready = all_ready
        self._pub.publish(agg)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = SystemHealthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

