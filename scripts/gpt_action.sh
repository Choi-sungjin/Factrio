#!/usr/bin/env bash
# Full end-to-end C++ GPT + Wrist-D435 3D + cuRobo Smooth-Arc RAG runner (`gpt_action_node`).
# Note: `/rgbd/frame` comes from rgbd_relay_node, started on the robot by the bringup (`sbr`, rgbd_relay:=true).
# Do not run the relay on the PC: pulling raw images over Wi-Fi starves DDS discovery.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "$ROOT/.env" ]; then
  echo "missing $ROOT/.env (copy .env.example and fill OPENAI_API_KEY, OPENAI_VLM_MODEL)" >&2
  exit 1
fi
set -a; source "$ROOT/.env"; set +a

source "$ROOT/scripts/ros_env.sh"
if [ -f "$ROOT/scripts/shortcuts.bash" ]; then
  source "$ROOT/scripts/shortcuts.bash"
fi

mkdir -p "$ROOT/logs"
ROS_ARGS=(
  --params-file "$ROOT/ros2_ws/src/factrio_policy/config/gpt_action.yaml"
  -p "timing_log:=$ROOT/logs/gpt_action_timing.csv"
)
for arg in "$@"; do
  if [[ "$arg" == *:=* && "$arg" != -* ]]; then
    ROS_ARGS+=(-p "$arg")
  else
    ROS_ARGS+=("$arg")
  fi
done

exec ros2 run factrio_policy gpt_action_node --ros-args "${ROS_ARGS[@]}"
