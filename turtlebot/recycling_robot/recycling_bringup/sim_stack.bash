#!/usr/bin/env bash
# Usage: source both overlays, then bash sim_stack.bash [--execute-in-sim] [virtual-port]
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mode=dry
if [[ ${1:-} == --execute-in-sim ]]; then mode=execute; shift; fi
navigation=false
if [[ ${1:-} == --with-nav ]]; then navigation=true; shift; fi
port=${1:-/tmp/astra-recycling-vopencr}
if [[ ! -L $port || ! $(readlink -f "$port") =~ ^/dev/pts/[0-9]+$ ]]; then
  echo "A running virtual OpenCR PTY is required at $port" >&2
  exit 1
fi
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
work=$(mktemp -d)
children=()
cleanup() {
  trap - EXIT INT TERM
  for p in "${children[@]}"; do kill -INT -- "-$p" 2>/dev/null || true; done
  for p in "${children[@]}"; do wait "$p" 2>/dev/null || true; done
  rm -f "$work/config.json"
  rmdir "$work"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
config=$here/../config/isaac.json
if [[ $mode == execute ]]; then
  jq '.dry_run=false' "$config" > "$work/config.json"
  config=$work/config.json
fi
setsid ros2 launch "$here/../../launch/vbot.launch.py" opencr_port:="$port" isaac_camera_tf:=true use_sim_time:=true &
children+=($!)
setsid ros2 launch turtlebot3_manipulation_moveit_config move_group.launch.py rviz:=false use_sim_time:=true &
children+=($!)
setsid ros2 run recycling_robot tool_server "$config" &
children+=($!)
if [[ $navigation == true ]]; then
  setsid ros2 launch "$here/../recycling_navigation/isaac_nav.launch.py" map:="$here/../config/maps/maze.yaml" &
  children+=($!)
fi
wait -n "${children[@]}"
