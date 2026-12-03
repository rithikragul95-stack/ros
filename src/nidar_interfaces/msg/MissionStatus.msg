# Current mission state and progress
# header.stamp: ROS clock timestamp
# header.frame_id: "map"
# elapsed_sec: seconds since takeoff
# coverage_percent: [0.0, 100.0] % of occupancy map explored

string STATE_INIT="INIT"
string STATE_READY="READY"
string STATE_TAKEOFF="TAKEOFF"
string STATE_EXPLORING="EXPLORING"
string STATE_INSPECT_AND_MARK="INSPECT_AND_MARK"
string STATE_SAFE_COMPLETE="SAFE_COMPLETE"
string STATE_LANDING="LANDING"
string STATE_COMPLETED="COMPLETED"
string STATE_FAILED="FAILED"

std_msgs/Header header
string state
uint8 survivors_found
uint8 max_survivors
float32 elapsed_sec
float32 coverage_percent
string active_goal_id
string completion_reason
