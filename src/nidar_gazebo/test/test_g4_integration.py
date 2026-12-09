"""Unit tests validating G4 SITL + Gazebo + ROS 2 integration configuration."""

from pathlib import Path
import yaml


PKG_DIR = Path(__file__).resolve().parents[1]


def test_g4_params_disable_mock_and_enable_sim_time_and_rangefinder_mount():
    params_path = PKG_DIR / "config" / "gazebo_g4_params.yaml"
    assert params_path.exists()
    data = yaml.safe_load(params_path.read_text(encoding="utf-8"))

    global_p = data["/**"]["ros__parameters"]
    assert global_p["mock_mode"] is False
    assert global_p["use_sim_time"] is True

    bridge_p = data["mavros_bridge_node"]["ros__parameters"]
    assert bridge_p["mock_mode"] is False
    assert bridge_p["use_sim_time"] is True
    assert bridge_p["rangefinder_vertical_altitude_valid"] is True
    assert bridge_p["rangefinder_frame_id"] == "flow_rangefinder_link"

    mavros_cfg = yaml.safe_load(
        (PKG_DIR / "config" / "gazebo_sensors_mavros.yaml").read_text(encoding="utf-8")
    )
    allowlist = mavros_cfg["/**"]["ros__parameters"]["plugin_allowlist"]
    assert "rangefinder" not in allowlist
    assert "px4flow" not in allowlist
    assert "imu" in allowlist
    assert "sys_status" in allowlist


def test_g4_launch_excludes_exploration_and_mock_nodes():
    launch_path = PKG_DIR / "launch" / "gazebo_sitl_integration.launch.py"
    assert launch_path.exists()
    text = launch_path.read_text(encoding="utf-8")

    for required in (
        "lidar_driver_node",
        "gz_sensor_bridge_node.py",
        "mavros_node",
        "state_estimator_node",
        "mavros_bridge_node",
        '"mock_mode": False',
        '"use_sim_time": True',
    ):
        assert required in text, f"Missing expected G4 launch component: {required}"

    # G4 validates integration only: no exploration, perception, or duplicate mock camera/thermal drivers
    for forbidden in (
        "frontier_explorer_node",
        "navigator_node",
        "survivor_detector_node",
        "survivor_localizer_node",
        "camera_driver_node",
        "thermal_driver_node",
        "mission_manager_node",
    ):
        assert forbidden not in text, f"Unexpected G4 node found in integration launch: {forbidden}"
