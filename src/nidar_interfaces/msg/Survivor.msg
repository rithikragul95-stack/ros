# Confirmed survivor identity, confidence, and world position
# map_position: meters in "map" frame (REP-103 ENU: +X East, +Y North, +Z Up)
# confidence: normalized [0.0, 1.0]
# peak_temp_c: degrees Celsius
# first_seen / last_updated: ROS clock timestamps

string survivor_id
builtin_interfaces/Time first_seen
builtin_interfaces/Time last_updated
geometry_msgs/Point map_position
float32 confidence
bool thermal_confirmed
float32 peak_temp_c
uint32 observation_count

