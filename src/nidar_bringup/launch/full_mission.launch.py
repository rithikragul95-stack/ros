from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    bringup_share = Path(get_package_share_directory("nidar_bringup"))
    default_params = str(bringup_share / "config" / "system_params.yaml")
    default_slam = str(bringup_share / "config" / "slam_toolbox.yaml")
    default_mavros = str(bringup_share / "config" / "mavros_ardupilot.yaml")
    default_fastdds = str(bringup_share / "config" / "fastdds_profiles.xml")

    desc_launch = str(
        Path(get_package_share_directory("nidar_description")) / "launch" / "description.launch.py"
    )
    map_launch = str(
        Path(get_package_share_directory("nidar_mapping")) / "launch" / "mapping.launch.py"
    )

    mock_mode = LaunchConfiguration("mock_mode")
    auto_start = LaunchConfiguration("auto_start_after_ready")
    params_file = LaunchConfiguration("params_file")

    return LaunchDescription([
        SetEnvironmentVariable("FASTDDS_DEFAULT_PROFILES_FILE", default_fastdds),
        DeclareLaunchArgument("mock_mode", default_value="false"),
        DeclareLaunchArgument("auto_start_after_ready", default_value="false"),
        DeclareLaunchArgument("params_file", default_value=default_params),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(desc_launch)),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(map_launch),
            launch_arguments={
                "use_builtin_mapper": "false",
                "slam_params_file": default_slam,
            }.items(),
        ),
        Node(
            package="mavros",
            executable="mavros_node",
            name="mavros_node",
            output="screen",
            parameters=[default_mavros],
        ),
        Node(
            package="nidar_lidar",
            executable="lidar_driver_node",
            name="lidar_driver_node",
            output="screen",
            parameters=[params_file, {"mock_mode": mock_mode}],
        ),
        Node(
            package="nidar_camera",
            executable="camera_driver_node",
            name="camera_driver_node",
            output="screen",
            parameters=[params_file, {"mock_mode": mock_mode}],
        ),
        Node(
            package="nidar_thermal",
            executable="thermal_driver_node",
            name="thermal_driver_node",
            output="screen",
            parameters=[params_file, {"mock_mode": mock_mode}],
        ),
        Node(
            package="nidar_flight_bridge",
            executable="mavros_bridge_node",
            name="mavros_bridge_node",
            output="screen",
            parameters=[params_file, {"mock_mode": mock_mode}],
        ),
        Node(
            package="nidar_state_estimation",
            executable="state_estimator_node",
            name="state_estimator_node",
            output="screen",
            parameters=[params_file],
        ),
        Node(
            package="nidar_perception",
            executable="survivor_detector_node",
            name="survivor_detector_node",
            output="screen",
            parameters=[params_file, {"mock_mode": mock_mode}],
        ),
        Node(
            package="nidar_survivor_localization",
            executable="survivor_localizer_node",
            name="survivor_localizer_node",
            output="screen",
            parameters=[params_file],
        ),
        Node(
            package="nidar_navigation",
            executable="navigator_node",
            name="navigator_node",
            output="screen",
            parameters=[params_file],
        ),
        Node(
            package="nidar_exploration",
            executable="frontier_explorer_node",
            name="frontier_explorer_node",
            output="screen",
            parameters=[params_file],
        ),
        Node(
            package="nidar_gcs_bridge",
            executable="gcs_bridge_node",
            name="gcs_bridge_node",
            output="screen",
            parameters=[params_file],
        ),
        Node(
            package="nidar_bringup",
            executable="system_health_node",
            name="system_health_node",
            output="screen",
            parameters=[params_file],
        ),
        Node(
            package="nidar_mission_manager",
            executable="mission_manager_node",
            name="mission_manager_node",
            output="screen",
            parameters=[params_file, {"auto_start_after_ready": auto_start}],
        ),
    ])

