from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, RegisterEventHandler
from launch.conditions import UnlessCondition
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description() -> LaunchDescription:
    default_slam = str(
        Path(get_package_share_directory("nidar_bringup")) / "config" / "slam_toolbox.yaml"
    )
    use_builtin = LaunchConfiguration("use_builtin_mapper")
    slam_params = LaunchConfiguration("slam_params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")

    slam_node = LifecycleNode(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        namespace="",
        output="screen",
        parameters=[slam_params, {"use_lifecycle_manager": False, "use_sim_time": use_sim_time}],
        condition=UnlessCondition(use_builtin),
    )

    configure_slam = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(slam_node),
            transition_id=Transition.TRANSITION_CONFIGURE,
        ),
        condition=UnlessCondition(use_builtin),
    )

    activate_slam = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=slam_node,
            start_state="configuring",
            goal_state="inactive",
            entities=[
                LogInfo(msg="[nidar_mapping] Activating slam_toolbox lifecycle node."),
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_action(slam_node),
                        transition_id=Transition.TRANSITION_ACTIVATE,
                    )
                ),
            ],
        ),
        condition=UnlessCondition(use_builtin),
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_builtin_mapper", default_value="false"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("slam_params_file", default_value=default_slam),
        slam_node,
        configure_slam,
        activate_slam,
        Node(
            package="nidar_mapping",
            executable="mapping_manager_node",
            name="mapping_manager_node",
            output="screen",
            parameters=[{"use_builtin_mapper": use_builtin, "use_sim_time": use_sim_time}],
        ),
    ])

