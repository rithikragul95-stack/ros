"""Launch Gazebo Jetty G4 integrated SITL + MAVROS2 + sensors + estimator + flight bridge (no exploration/mock)."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    gz_pkg = Path(get_package_share_directory("nidar_gazebo"))
    desc_pkg = Path(get_package_share_directory("nidar_description"))
    bringup_pkg = Path(get_package_share_directory("nidar_bringup"))

    default_world = str(gz_pkg / "worlds" / "g4_sitl_arena.sdf")
    default_models_dir = str(gz_pkg / "models")
    worlds_dir = str(gz_pkg / "worlds")
    mavros_params = str(gz_pkg / "config" / "gazebo_sensors_mavros.yaml")
    g4_params = str(gz_pkg / "config" / "gazebo_g4_params.yaml")
    fastdds_xml = str(bringup_pkg / "config" / "fastdds_profiles.xml")
    desc_launch = str(desc_pkg / "launch" / "description.launch.py")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    fcu_url = LaunchConfiguration("fcu_url")
    gui = LaunchConfiguration("gui")
    ardupilot_plugin_dir = LaunchConfiguration("ardupilot_plugin_dir")
    params_file = LaunchConfiguration("params_file")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("fcu_url", default_value="udp://:14550@"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("params_file", default_value=g4_params),
        DeclareLaunchArgument(
            "ardupilot_plugin_dir",
            default_value="/home/yogesh/ardupilot_gazebo/build",
        ),
        SetEnvironmentVariable("FASTDDS_DEFAULT_PROFILES_FILE", fastdds_xml),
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
        # Static TF2 tree synchronized to Gazebo /clock
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(desc_launch),
            launch_arguments={"use_sim_time": "true"}.items(),
        ),
        # Gazebo <-> ROS 2 transport bridge (zero competing mock publishers)
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="gz_sensor_transport_bridge",
            output="screen",
            arguments=[
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                "/nidar/sim/scan_raw@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                "/nidar/sim/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/nidar/sim/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                "/nidar/sim/thermal_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/nidar/sim/rangefinder_raw@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                "/nidar/sim/flow_image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/world/g4_sitl_arena/model/nidar_drone/model/nidar_drone/link/imu_link/sensor/imu_sensor/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                "/world/g4_sitl_arena/model/nidar_drone/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model",
            ],
            remappings=[
                ("/nidar/sim/scan_raw", "/scan_raw"),
                ("/nidar/sim/camera/image_raw", "/nidar/camera/image_raw"),
                ("/nidar/sim/camera/camera_info", "/nidar/camera/camera_info"),
                (
                    "/world/g4_sitl_arena/model/nidar_drone/model/nidar_drone/link/imu_link/sensor/imu_sensor/imu",
                    "/nidar/sim/imu_raw",
                ),
                ("/world/g4_sitl_arena/model/nidar_drone/joint_state", "/nidar/sim/rotor_states"),
            ],
        ),
        # Filtered YDLIDAR G2 scan (real Gazebo source -> /scan)
        Node(
            package="nidar_lidar",
            executable="lidar_driver_node",
            name="lidar_driver_node",
            output="screen",
            parameters=[params_file, {"mock_mode": False, "use_sim_time": True}],
        ),
        # Gazebo thermal, camera health, downward rangefinder & optical flow bridge
        Node(
            package="nidar_gazebo",
            executable="gz_sensor_bridge_node.py",
            name="gz_sensor_bridge_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": True}],
        ),
        # MAVROS2 connected to ArduPilot SITL (do not override node name so /mavros/* topics stay canonical)
        Node(
            package="mavros",
            executable="mavros_node",
            output="screen",
            parameters=[mavros_params, {"fcu_url": fcu_url, "use_sim_time": True}],
        ),
        # Odometry & odom -> base_footprint -> base_link TF2 from Gazebo sensors + FCU IMU
        Node(
            package="nidar_state_estimation",
            executable="state_estimator_node",
            name="state_estimator_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": True}],
        ),
        # Real SITL flight bridge (zero mock kinematics/sensors)
        Node(
            package="nidar_flight_bridge",
            executable="mavros_bridge_node",
            name="mavros_bridge_node",
            output="screen",
            parameters=[
                params_file,
                {
                    "mock_mode": False,
                    "use_sim_time": True,
                    "rangefinder_vertical_altitude_valid": True,
                },
            ],
        ),
    ])
