# Flight-controller state and telemetry (Pixhawk / ArduPilot via MAVROS2)
# header.stamp: ROS clock timestamp
# header.frame_id: "base_link"
# battery_voltage: Volts (6S LiPo: 25.2V full, 21.6V warn, 20.7V critical)
# battery_percentage: [0.0, 100.0] %, valid only when battery_valid
# altitude_m: meters from the active altitude source; valid only when altitude_valid
# rangefinder_stamp: source ROS timestamp; rangefinder_sequence distinguishes received samples
# rangefinder_age_sec / battery_age_sec: monotonic receipt age at publication; -1 means unknown

std_msgs/Header header
bool connected
bool armed
string mode
float32 battery_voltage
float32 battery_percentage
float32 altitude_m
bool radio_ok
bool ekf_ok
bool optical_flow_ok
bool rangefinder_ok
bool radio_health_known
bool ekf_health_known
bool altitude_valid
builtin_interfaces/Time rangefinder_stamp
uint64 rangefinder_sequence
float32 rangefinder_age_sec
bool battery_valid
float32 battery_age_sec

