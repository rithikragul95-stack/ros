from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_slam = str(
        Path(get_package_share_directory("nidar_bringup")) / "config" / "slam_toolbox.yaml"
    )
    use_builtin = LaunchConfiguration("use_builtin_mapper")
    slam_params = LaunchConfiguration("slam_params_file")

    return LaunchDescription([
        DeclareLaunchArgument("use_builtin_mapper", default_value="false"),
        DeclareLaunchArgument("slam_params_file", default_value=default_slam),
        Node(
            package="slam_toolbox",
            executable="async_slam_toolbox_node",
            name="slam_toolbox",
            output="screen",
            parameters=[slam_params],
            condition=UnlessCondition(use_builtin),
        ),
        Node(
            package="nidar_mapping",
            executable="mapping_manager_node",
            name="mapping_manager_node",
            output="screen",
            parameters=[{"use_builtin_mapper": use_builtin}],
        ),
    ])

