"""Unit tests validating G7 complete mission + GCS config and launch composition."""

from pathlib import Path
import yaml


PKG_DIR = Path(__file__).resolve().parents[1]


def test_g7_params_enable_full_mission_rth_and_gcs_without_mocks():
    params = yaml.safe_load(
        (PKG_DIR / "config" / "gazebo_g7_params.yaml").read_text(encoding="utf-8")
    )
    assert params["/**"]["ros__parameters"]["mock_mode"] is False
    assert params["/**"]["ros__parameters"]["use_sim_time"] is True

    mm = params["mission_manager_node"]["ros__parameters"]
    assert mm["completion_behavior"] == "RTL_AND_LAND"
    assert mm["max_survivors"] == 6
    assert mm["initial_perception_pan"] is True
    assert mm["gcs_comms_failsafe_action"] == "RETURN_HOME"
    assert mm["rtl_navigation_timeout_sec"] >= 30.0

    gcs = params["gcs_bridge_node"]["ros__parameters"]
    assert gcs["ws_host"] == "0.0.0.0"
    assert gcs["telemetry_rate_hz"] > 0.0
    assert gcs["map_publish_rate_hz"] > 0.0


def test_g7_launch_composes_g6_with_gcs_health_and_mission_manager_without_mocks():
    text = (PKG_DIR / "launch" / "gazebo_full_mission.launch.py").read_text(encoding="utf-8")
    for required in (
        "gazebo_survivor_exploration.launch.py",
        "gcs_bridge_node",
        "system_health_node",
        "mission_manager_node",
        "auto_start_after_ready",
    ):
        assert required in text

    for forbidden in ("camera_driver_node", "thermal_driver_node", '"mock_mode": True'):
        assert forbidden not in text
