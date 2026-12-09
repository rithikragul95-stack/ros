"""Launch Gazebo Jetty G2 flight-physics world with joint feedback bridge and MAVROS2."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    gz_pkg = Path(get_package_share_directory("nidar_gazebo"))

    default_world = str(gz_pkg / "worlds" / "g2_flight_test.sdf")
    default_models_dir = str(gz_pkg / "models")
    worlds_dir = str(gz_pkg / "worlds")
    mavros_params = str(gz_pkg / "config" / "gazebo_mavros.yaml")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    fcu_url = LaunchConfiguration("fcu_url")
    start_mavros = LaunchConfiguration("start_mavros")
    ardupilot_plugin_dir = LaunchConfiguration("ardupilot_plugin_dir")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("fcu_url", default_value="udp://:14550@"),
        DeclareLaunchArgument("start_mavros", default_value="true"),
        DeclareLaunchArgument(
            "ardupilot_plugin_dir",
            default_value="/home/yogesh/ardupilot_gazebo/build",
        ),
        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", ardupilot_plugin_dir),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", [models_dir, ":", worlds_dir]),
        ExecuteProcess(
            cmd=["gz", "sim", "-s", "-r", "-v", "2", world_file],
            output="screen",
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="gz_physics_bridge",
            output="screen",
            arguments=[
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                "/world/g2_flight_test/model/nidar_drone/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model",
            ],
            remappings=[
                ("/world/g2_flight_test/model/nidar_drone/joint_state", "/nidar/sim/rotor_states"),
            ],
        ),
        Node(
            package="mavros",
            executable="mavros_node",
            output="screen",
            condition=IfCondition(start_mavros),
            parameters=[mavros_params, {"fcu_url": fcu_url}],
        ),
    ])
