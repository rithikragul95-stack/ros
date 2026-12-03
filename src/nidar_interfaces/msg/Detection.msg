# AI detection result in camera pixel coordinates
# header.stamp: source RGB frame capture timestamp (ROS clock)
# header.frame_id: "camera_optical_frame" (+Z forward, +X right, +Y down)
# Pixel bbox origin: top-left (0, 0), units: pixels
# Confidence fields: normalized [0.0, 1.0]

std_msgs/Header header
string label
float32 rgb_confidence
float32 thermal_confidence
float32 fused_confidence
float32 max_roi_temp_c
uint32 bbox_x
uint32 bbox_y
uint32 bbox_w
uint32 bbox_h
bool thermal_confirmed

