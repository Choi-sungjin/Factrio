#!/usr/bin/env bash
# MoveIt move_group (+ RViz) on the PC, connected to the robot over Wi-Fi.
# usage: scripts/moveit.sh [rviz:=false]
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/ros_env.sh"
exec ros2 launch factrio_moveit_config move_group.launch.py "$@"
