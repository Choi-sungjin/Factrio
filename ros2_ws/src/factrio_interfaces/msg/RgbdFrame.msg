# Color + aligned depth + intrinsics captured together (same stamp), compressed for Wi-Fi.
std_msgs/Header header
sensor_msgs/CompressedImage color       # jpeg
sensor_msgs/CompressedImage depth       # png, 16UC1, millimeters, aligned to color
sensor_msgs/CameraInfo camera_info      # color camera intrinsics
