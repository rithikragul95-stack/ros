"""Unit tests validating G5 SLAM, navigation, frontier exploration, and trajectory config."""

from pathlib import Path
import yaml


PKG_DIR = Path(__file__).resolve().parents[1]


def test_g5_params_enable_sim_time_disable_mock_and_clear_120cm_doorways():
    params = yaml.safe_load(
        (PKG_DIR / "config" / "gazebo_g5_params.yaml").read_text(encoding="utf-8")
    )
    assert params["/**"]["ros__parameters"]["mock_mode"] is False
    assert params["/**"]["ros__parameters"]["use_sim_time"] is True
    assert params["mavros_bridge_node"]["ros__parameters"]["rangefinder_vertical_altitude_valid"] is True

    nav = params["navigator_node"]["ros__parameters"]
    exp = params["frontier_explorer_node"]["ros__parameters"]
    assert nav["inflation_radius_m"] < 0.55
    assert exp["robot_clearance_m"] < 0.55
    assert nav["trajectory_step_m"] > 0.0

    slam = yaml.safe_load(
        (PKG_DIR / "config" / "gazebo_g5_slam.yaml").read_text(encoding="utf-8")
    )["slam_toolbox"]["ros__parameters"]
    assert slam["use_sim_time"] is True
    assert slam["odom_frame"] == "odom"
    assert slam["map_frame"] == "map"
    assert slam["base_frame"] == "base_footprint"
    assert slam["scan_topic"] == "/scan"


def test_g5_launch_integrates_slam_nav_exploration_without_mocks_or_perception():
    text = (PKG_DIR / "launch" / "gazebo_exploration.launch.py").read_text(encoding="utf-8")
    for required in (
        "gazebo_sitl_integration.launch.py",
        "mapping.launch.py",
        '"use_builtin_mapper": "false"',
        '"use_sim_time": "true"',
        "navigator_node",
        "frontier_explorer_node",
    ):
        assert required in text, f"Missing expected G5 component: {required}"

    for forbidden in (
        "survivor_detector_node",
        "survivor_localizer_node",
        "camera_driver_node",
        "thermal_driver_node",
        '"mock_mode": True',
    ):
        assert forbidden not in text, f"Unexpected mock/perception entry in G5 launch: {forbidden}"
