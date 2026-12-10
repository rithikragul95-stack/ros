"""Launch Gazebo Jetty G6 autonomous exploration with live RGB+thermal survivor detection & localization."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    gz_pkg = Path(get_package_share_directory("nidar_gazebo"))

    default_world = str(gz_pkg / "worlds" / "g4_sitl_arena.sdf")
    default_models_dir = str(gz_pkg / "models")
    g6_params = str(gz_pkg / "config" / "gazebo_g6_params.yaml")
    g5_slam = str(gz_pkg / "config" / "gazebo_g5_slam.yaml")

    g5_launch = str(gz_pkg / "launch" / "gazebo_exploration.launch.py")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    fcu_url = LaunchConfiguration("fcu_url")
    gui = LaunchConfiguration("gui")
    params_file = LaunchConfiguration("params_file")
    log_dir = LaunchConfiguration("log_dir")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("fcu_url", default_value="udp://:14550@"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("params_file", default_value=g6_params),
        DeclareLaunchArgument("log_dir", default_value="logs"),
        # G5 autonomous SLAM, navigation, and exploration over G4 SITL + Gazebo sensors
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(g5_launch),
            launch_arguments={
                "world_file": world_file,
                "models_dir": models_dir,
                "fcu_url": fcu_url,
                "gui": gui,
                "params_file": params_file,
                "slam_params_file": g5_slam,
            }.items(),
        ),
        # G6 RGB + Thermal fusion survivor detector (no mocks)
        Node(
            package="nidar_perception",
            executable="survivor_detector_node",
            name="survivor_detector_node",
            output="screen",
            parameters=[params_file, {"mock_mode": False, "use_sim_time": True}],
        ),
        # G6 Map-frame projection, SURV-001..006 deduplication, MarkerArray, JSON/CSV logging
        Node(
            package="nidar_survivor_localization",
            executable="survivor_localizer_node",
            name="survivor_localizer_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": True, "log_dir": log_dir}],
        ),
    ])
