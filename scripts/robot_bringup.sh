#!/usr/bin/env bash
# Run ON THE ROBOT (RPi): starts base + arm + lidar + camera + approach controller + RGB-D relay
# (ros2 launch factrio_bringup robot.launch.py).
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

# Base (gyro controller), arm, lidar, camera, approach controller and RGB-D relay all come from one launch.
exec ros2 launch factrio_bringup robot.launch.py mode:=hardware \
  opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 \
  color_profile:=424,240,15 depth_profile:=424,240,15 home:=false
