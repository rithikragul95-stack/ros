from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description() -> LaunchDescription:
    target = str(
        Path(get_package_share_directory("nidar_bringup")) / "launch" / "sitl_ardupilot.launch.py"
    )
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(target)),
    ])
