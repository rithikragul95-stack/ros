# Collection of AI detections from a single synchronized camera frame
# header.stamp: source RGB frame timestamp
# header.frame_id: "camera_optical_frame"

std_msgs/Header header
nidar_interfaces/Detection[] detections

