"""Launch Gazebo Jetty G5 autonomous mapping and frontier exploration over the verified G4 stack."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    gz_pkg = Path(get_package_share_directory("nidar_gazebo"))
    map_pkg = Path(get_package_share_directory("nidar_mapping"))

    default_world = str(gz_pkg / "worlds" / "g4_sitl_arena.sdf")
    default_models_dir = str(gz_pkg / "models")
    g5_params = str(gz_pkg / "config" / "gazebo_g5_params.yaml")
    g5_slam = str(gz_pkg / "config" / "gazebo_g5_slam.yaml")

    g4_launch = str(gz_pkg / "launch" / "gazebo_sitl_integration.launch.py")
    mapping_launch = str(map_pkg / "launch" / "mapping.launch.py")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    fcu_url = LaunchConfiguration("fcu_url")
    gui = LaunchConfiguration("gui")
    params_file = LaunchConfiguration("params_file")
    slam_params_file = LaunchConfiguration("slam_params_file")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("fcu_url", default_value="udp://:14550@"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("params_file", default_value=g5_params),
        DeclareLaunchArgument("slam_params_file", default_value=g5_slam),
        # G4 core: Gazebo Jetty + TF2 + real Gazebo sensors + MAVROS2 SITL + estimator + flight bridge
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(g4_launch),
            launch_arguments={
                "world_file": world_file,
                "models_dir": models_dir,
                "fcu_url": fcu_url,
                "gui": gui,
                "params_file": params_file,
            }.items(),
        ),
        # Live 2D SLAM via slam_toolbox synchronized to /clock
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(mapping_launch),
            launch_arguments={
                "use_builtin_mapper": "false",
                "use_sim_time": "true",
                "slam_params_file": slam_params_file,
            }.items(),
        ),
        # A* global navigation, local obstacle avoidance, and trajectory recorder from takeoff
        Node(
            package="nidar_navigation",
            executable="navigator_node",
            name="navigator_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": True}],
        ),
        # Frontier detection and autonomous exploration action server
        Node(
            package="nidar_exploration",
            executable="frontier_explorer_node",
            name="frontier_explorer_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": True}],
        ),
    ])
