"""Launch Gazebo Jetty G3 sensor-equipped arena, bridges, TF2, MAVROS2, and state estimator."""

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

    default_world = str(gz_pkg / "worlds" / "g3_sensors_arena.sdf")
    default_models_dir = str(gz_pkg / "models")
    worlds_dir = str(gz_pkg / "worlds")
    mavros_params = str(gz_pkg / "config" / "gazebo_sensors_mavros.yaml")
    sys_params = str(bringup_pkg / "config" / "system_params.yaml")
    fastdds_xml = str(bringup_pkg / "config" / "fastdds_profiles.xml")
    desc_launch = str(desc_pkg / "launch" / "description.launch.py")

    world_file = LaunchConfiguration("world_file")
    models_dir = LaunchConfiguration("models_dir")
    fcu_url = LaunchConfiguration("fcu_url")
    gui = LaunchConfiguration("gui")
    start_mavros = LaunchConfiguration("start_mavros")
    start_estimator = LaunchConfiguration("start_estimator")
    ardupilot_plugin_dir = LaunchConfiguration("ardupilot_plugin_dir")

    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value=default_world),
        DeclareLaunchArgument("models_dir", default_value=default_models_dir),
        DeclareLaunchArgument("fcu_url", default_value="udp://:14550@"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("start_mavros", default_value="true"),
        DeclareLaunchArgument("start_estimator", default_value="true"),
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
        # Static TF2 robot tree synchronized to Gazebo /clock
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(desc_launch),
            launch_arguments={"use_sim_time": "true"}.items(),
        ),
        # Direct Gazebo <-> ROS 2 transport bridge (zero competing mock publishers)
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
                "/world/g3_sensors_arena/model/nidar_drone/model/nidar_drone/link/imu_link/sensor/imu_sensor/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                "/world/g3_sensors_arena/model/nidar_drone/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model",
            ],
            remappings=[
                ("/nidar/sim/scan_raw", "/scan_raw"),
                ("/nidar/sim/camera/image_raw", "/nidar/camera/image_raw"),
                ("/nidar/sim/camera/camera_info", "/nidar/camera/camera_info"),
                (
                    "/world/g3_sensors_arena/model/nidar_drone/model/nidar_drone/link/imu_link/sensor/imu_sensor/imu",
                    "/nidar/sim/imu_raw",
                ),
                ("/world/g3_sensors_arena/model/nidar_drone/joint_state", "/nidar/sim/rotor_states"),
            ],
        ),
        # G3.1: YDLIDAR G2 filter node (mock_mode=false -> subscribes /scan_raw, publishes /scan)
        Node(
            package="nidar_lidar",
            executable="lidar_driver_node",
            name="lidar_driver_node",
            output="screen",
            parameters=[sys_params, {"mock_mode": False, "use_sim_time": True}],
        ),
        # G3.2/3/5: Thermal Kelvin->Celsius, camera health, downward rangefinder & optical flow
        Node(
            package="nidar_gazebo",
            executable="gz_sensor_bridge_node.py",
            name="gz_sensor_bridge_node",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        # G3.4: MAVROS2 (sole publisher of FCU /mavros/imu/data, /mavros/state, /mavros/local_position/pose)
        Node(
            package="mavros",
            executable="mavros_node",
            output="screen",
            condition=IfCondition(start_mavros),
            parameters=[mavros_params, {"fcu_url": fcu_url, "use_sim_time": True}],
        ),
        # G3.6: Odometry & dynamic odom->base_link TF2 from live Gazebo sensors + FCU IMU
        Node(
            package="nidar_state_estimation",
            executable="state_estimator_node",
            name="state_estimator_node",
            output="screen",
            condition=IfCondition(start_estimator),
            parameters=[sys_params, {"use_sim_time": True}],
        ),
    ])
