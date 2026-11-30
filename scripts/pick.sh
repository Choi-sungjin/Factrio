#!/usr/bin/env bash
# pick_node (PickObject action) on the PC. Needs scripts/moveit.sh running.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/ros_env.sh"
exec ros2 launch factrio_manipulation pick.launch.xml "$@"
