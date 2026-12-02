#!/usr/bin/env bash
# Run ON THE ROBOT (RPi): starts base + arm + lidar + camera, and the RGB-D relay for the PC.
# Uses the prebuilt driver workspace ~/waffle_mpx (turtlebot3_manipulation_* , dynamixel_sdk, coin_d4).
# usage: ~/Factrio/scripts/robot_bringup.sh
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVER_WS="${DRIVER_WS:-$HOME/waffle_mpx}"
set -a; source "$ROOT/scripts/network.env"; set +a

source "$DRIVER_WS/src/tools/lyrical_env.bash"
source "$ROOT/ros2_ws/install/local_setup.bash"   # factrio_perception, factrio_navigation
export ROS_DOMAIN_ID
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_STATIC_PEERS="$PC_IP"
export FASTDDS_DEFAULT_PROFILES_FILE="$ROOT/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml"

# RGB-D relay: color jpeg + aligned depth png + intrinsics -> /rgbd/frame (5 Hz) for the PC over Wi-Fi.
ros2 run factrio_perception rgbd_relay_node --ros-args -p rate_hz:=5.0 &
RELAY_PID=$!
# Approach controller: closed-loop base motion on odometry (ApproachPoint action), local to the robot.
ros2 run factrio_navigation approach_controller_node --ros-args -p max_angular:=0.4 &
APPROACH_PID=$!
trap 'kill $RELAY_PID $APPROACH_PID 2>/dev/null' EXIT

ros2 launch turtlebot3_manipulation_bringup robot.launch.py mode:=hardware \
  opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 \
  color_profile:=424,240,15 depth_profile:=424,240,15 home:=false
