"""Unit tests validating G6 RGB+thermal survivor detection and localization integration."""

from pathlib import Path
import yaml


PKG_DIR = Path(__file__).resolve().parents[1]


def test_g6_params_enable_thermal_fusion_torso_scale_and_no_mocks():
    params = yaml.safe_load(
        (PKG_DIR / "config" / "gazebo_g6_params.yaml").read_text(encoding="utf-8")
    )
    assert params["/**"]["ros__parameters"]["mock_mode"] is False
    assert params["/**"]["ros__parameters"]["use_sim_time"] is True

    det = params["survivor_detector_node"]["ros__parameters"]
    assert det["mock_mode"] is False
    assert det["require_thermal_for_confirm"] is True
    assert det["thermal_min_human_c"] == 30.0
    assert det["thermal_max_human_c"] == 42.0

    loc = params["survivor_localizer_node"]["ros__parameters"]
    assert loc["map_frame"] == "map"
    assert loc["max_survivors"] == 6
    assert loc["dedup_radius_m"] == 1.5
    assert 0.45 <= loc["assumed_person_height_m"] <= 0.70

    assert params["navigator_node"]["ros__parameters"]["pan_on_goal_arrival"] is True
    assert params["frontier_explorer_node"]["ros__parameters"]["initial_perception_pan"] is True


def test_g6_launch_composes_g5_with_perception_and_localization_without_mocks():
    text = (PKG_DIR / "launch" / "gazebo_survivor_exploration.launch.py").read_text(encoding="utf-8")
    for required in (
        "gazebo_exploration.launch.py",
        "survivor_detector_node",
        "survivor_localizer_node",
        '"mock_mode": False',
        '"use_sim_time": True',
    ):
        assert required in text

    for forbidden in ("camera_driver_node", "thermal_driver_node", '"mock_mode": True'):
        assert forbidden not in text
