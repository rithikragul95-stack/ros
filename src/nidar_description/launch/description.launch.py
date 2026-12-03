from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory("nidar_description"))
    default_xacro = str(pkg_share / "urdf" / "nidar_drone.urdf.xacro")

    use_sim_time = LaunchConfiguration("use_sim_time")
    xacro_path = LaunchConfiguration("xacro_path")
    lidar_xyz = LaunchConfiguration("lidar_xyz")
    camera_xyz = LaunchConfiguration("camera_xyz")
    camera_pitch_rad = LaunchConfiguration("camera_pitch_rad")
    thermal_xyz = LaunchConfiguration("thermal_xyz")
    flow_xyz = LaunchConfiguration("flow_xyz")

    robot_description = ParameterValue(
        Command([
            "xacro ",
            xacro_path,
            " lidar_xyz:='", lidar_xyz, "'",
            " camera_xyz:='", camera_xyz, "'",
            " camera_pitch_rad:=", camera_pitch_rad,
            " thermal_xyz:='", thermal_xyz, "'",
            " flow_xyz:='", flow_xyz, "'",
        ]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("xacro_path", default_value=default_xacro),
        DeclareLaunchArgument("lidar_xyz", default_value="0.0 0.0 0.09"),
        DeclareLaunchArgument("camera_xyz", default_value="0.14 0.0 -0.01"),
        DeclareLaunchArgument("camera_pitch_rad", default_value="0.174533"),
        DeclareLaunchArgument("thermal_xyz", default_value="0.14 0.035 -0.01"),
        DeclareLaunchArgument("flow_xyz", default_value="0.0 0.0 -0.065"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "robot_description": robot_description,
            }],
        ),
    ])
