# Aggregated sensor and subsystem readiness
# header.stamp: ROS clock timestamp
# header.frame_id: "base_link"
# all_ready: true only when every required ComponentHealth has status == OK (0)

std_msgs/Header header
bool all_ready
nidar_interfaces/ComponentHealth[] components
