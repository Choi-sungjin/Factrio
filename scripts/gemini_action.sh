#!/usr/bin/env bash
# Standalone C++ Gemini Robotics ER 2 (`gemini-robotics-er-2-preview`) + Wrist-D435 3D + cuRobo Smooth-Arc RAG runner.
# Leaves `gpt_action_node` / `scripts/gpt_action.sh` completely untouched so switching back to GPT requires zero edits.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/log_style.sh"

if [ ! -f "$ROOT/.env" ]; then
  factrio_log 오류 Gemini "설정 파일 .env가 없습니다. Gemini API 키 설정을 확인하세요." >&2
  exit 1
fi
set -a; source "$ROOT/.env"; set +a

source "$ROOT/scripts/ros_env.sh"
if [ -f "$ROOT/scripts/shortcuts.bash" ]; then
  source "$ROOT/scripts/shortcuts.bash"
  _factrio_setup_ros_env || true
fi

mkdir -p "$ROOT/logs"
factrio_banner Gemini "Gemini 조작 노드 실행 | ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-미설정}"
ROS_ARGS=(
  --params-file "$ROOT/ros2_ws/src/factrio_policy/config/gemini_action.yaml"
  -p "timing_log:=$ROOT/logs/gemini_action_timing.csv"
)
for arg in "$@"; do
  if [[ "$arg" == *:=* && "$arg" != -* ]]; then
    ROS_ARGS+=(-p "$arg")
  else
    ROS_ARGS+=("$arg")
  fi
done

exec ros2 run factrio_policy gemini_action_node --ros-args "${ROS_ARGS[@]}"
