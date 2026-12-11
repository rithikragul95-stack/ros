"""Launch Gazebo Jetty G7 complete autonomous rescue mission + GCS integration."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    gz_pkg = Path(get_package_share_directory("nidar_gazebo"))

    default_world = str(gz_pkg / "worlds" / "g4_sitl_arena.sdf")
    default_models_dir = str(gz_pkg / "models")
    g7_params = str(gz_pkg / "config" / "gazebo_g7_params.yaml")
    g6_launch = str(gz_pkg / "launch" / "gazebo_survivor_exploration.launch.py")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    fcu_url = LaunchConfiguration("fcu_url")
    gui = LaunchConfiguration("gui")
    params_file = LaunchConfiguration("params_file")
    log_dir = LaunchConfiguration("log_dir")
    auto_start = LaunchConfiguration("auto_start_after_ready")
    ws_port = LaunchConfiguration("ws_port")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("fcu_url", default_value="udp://:14550@"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("params_file", default_value=g7_params),
        DeclareLaunchArgument("log_dir", default_value="logs"),
        DeclareLaunchArgument("auto_start_after_ready", default_value="false"),
        DeclareLaunchArgument("ws_port", default_value="8765"),
        # G6 stack: Gazebo Jetty + SITL + MAVROS2 + sensors + SLAM + nav + exploration + RGB/thermal perception
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(g6_launch),
            launch_arguments={
                "world_file": world_file,
                "models_dir": models_dir,
                "fcu_url": fcu_url,
                "gui": gui,
                "params_file": params_file,
                "log_dir": log_dir,
            }.items(),
        ),
        # G7 Ground Control Station live map, telemetry, trajectory, markers, and command bridge
        Node(
            package="nidar_gcs_bridge",
            executable="gcs_bridge_node",
            name="gcs_bridge_node",
            output="screen",
            parameters=[
                params_file,
                {"use_sim_time": True, "ws_port": ParameterValue(ws_port, value_type=int)},
            ],
        ),
        # G7 System health aggregator across all 7 required components
        Node(
            package="nidar_bringup",
            executable="system_health_node",
            name="system_health_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": True}],
        ),
        # G7 Autonomous mission manager FSM with RTH planning, home tracking, failsafes & reports
        Node(
            package="nidar_mission_manager",
            executable="mission_manager_node",
            name="mission_manager_node",
            output="screen",
            parameters=[
                params_file,
                {
                    "use_sim_time": True,
                    "auto_start_after_ready": ParameterValue(auto_start, value_type=bool),
                    "logs_dir": log_dir,
                },
            ],
        ),
    ])
