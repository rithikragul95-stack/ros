"""Launch the NIDAR indoor rescue arena world in Gazebo Jetty."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    gz_pkg = Path(get_package_share_directory("nidar_gazebo"))

    default_world = str(gz_pkg / "worlds" / "nidar_rescue_arena.sdf")
    default_models_dir = str(gz_pkg / "models")
    worlds_dir = str(gz_pkg / "worlds")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    gui = LaunchConfiguration("gui")
    ardupilot_plugin_dir = LaunchConfiguration("ardupilot_plugin_dir")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument(
            "ardupilot_plugin_dir",
            default_value="/home/yogesh/ardupilot_gazebo/build",
        ),
        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", ardupilot_plugin_dir),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", [models_dir, ":", worlds_dir]),
        ExecuteProcess(
            cmd=["gz", "sim", "-s", "-r", "-v", "2", world_file],
            output="screen",
            condition=UnlessCondition(gui),
        ),
        ExecuteProcess(
            cmd=["gz", "sim", "-r", "-v", "2", world_file],
            output="screen",
            condition=IfCondition(gui),
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="arena_clock_bridge",
            output="screen",
            arguments=[
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                "/world/nidar_rescue_arena/dynamic_pose/info@geometry_msgs/msg/PoseArray[gz.msgs.Pose_V",
            ],
            remappings=[
                ("/world/nidar_rescue_arena/dynamic_pose/info", "/nidar/sim/arena_poses"),
            ],
        ),
    ])
