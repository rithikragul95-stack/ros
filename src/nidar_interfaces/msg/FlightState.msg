# Flight-controller state and telemetry (Pixhawk / ArduPilot via MAVROS2)
# header.stamp: ROS clock timestamp
# header.frame_id: "base_link"
# battery_voltage: Volts (6S LiPo: 25.2V full, 21.6V warn, 20.7V critical)
# battery_percentage: [0.0, 100.0] %
# altitude_m: meters AGL from Matek 3901-L0X LiDAR rangefinder (or EKF fallback)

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

