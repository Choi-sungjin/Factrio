# Color + aligned depth + intrinsics captured together (same stamp), compressed for Wi-Fi.
std_msgs/Header header
sensor_msgs/CompressedImage color       # jpeg
sensor_msgs/CompressedImage depth       # png, 16UC1, millimeters, aligned to color
sensor_msgs/CameraInfo camera_info      # color camera intrinsics
# Robot TF at header.stamp, looked up ON THE ROBOT by rgbd_relay_node, so the PC does not need the robot's
# /tf to have crossed Wi-Fi by then (12/04: 0.2-5 s behind the frame). Empty child_frame_id = lookup failed
# on the robot; the PC then falls back to its own /tf.
geometry_msgs/TransformStamped odom_to_base     # odom -> base_footprint
geometry_msgs/TransformStamped base_to_camera   # base_footprint -> header.frame_id
