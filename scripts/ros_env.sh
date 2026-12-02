#!/usr/bin/env bash
# Source on the PC:  source scripts/ros_env.sh
# Sets ROS 2 + Factrio workspace + discovery settings to reach the robot.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a; source "$_ROOT/scripts/network.env"; set +a
source /opt/ros/lyrical/setup.bash
[ -f "$_ROOT/ros2_ws/install/setup.bash" ] && source "$_ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_STATIC_PEERS="$ROBOT_IP"
export FASTDDS_DEFAULT_PROFILES_FILE="$_ROOT/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml"
unset _ROOT
