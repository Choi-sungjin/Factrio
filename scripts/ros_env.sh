#!/usr/bin/env bash
# Source on the PC:  source scripts/ros_env.sh
# Sets ROS 2 + Factrio workspace + discovery settings to reach the robot.
# A ROS_DOMAIN_ID already exported in the shell wins over network.env (same rule as shortcuts.bash / sbr).
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_SHELL_DOMAIN="${ROS_DOMAIN_ID:-}"
_SHELL_PEERS="${ROS_STATIC_PEERS:-}"   # an exported peer wins too (network.env IPs go stale with DHCP)
set -a; source "$_ROOT/scripts/network.env"; set +a
[ -n "$_SHELL_DOMAIN" ] && ROS_DOMAIN_ID="$_SHELL_DOMAIN"
source /opt/ros/lyrical/setup.bash
[ -f "$_ROOT/ros2_ws/install/setup.bash" ] && source "$_ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_STATIC_PEERS="${_SHELL_PEERS:-$ROBOT_IP}"
export FASTDDS_DEFAULT_PROFILES_FILE="$_ROOT/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml"
unset _ROOT _SHELL_DOMAIN
