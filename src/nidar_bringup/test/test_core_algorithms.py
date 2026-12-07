"""Workspace-level bringup unit tests."""

from nidar_bringup.system_health_node import REQUIRED_COMPONENTS


def test_required_health_components():
    for name in ("lidar", "camera", "thermal", "pixhawk", "battery", "perception", "gcs"):
        assert name in REQUIRED_COMPONENTS
