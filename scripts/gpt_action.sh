#!/usr/bin/env bash
# GPT action test: loads .env, sources ROS, launches gpt_action_node.
# usage: scripts/gpt_action.sh [dry_run:=false] [model:=gpt-6.2-sol] [save_dir:=/path] [timing_log:=/path.csv]
# timing CSV default: logs/gpt_action_timing.csv
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "$ROOT/.env" ]; then
  echo "missing $ROOT/.env (copy .env.example and fill OPENAI_API_KEY, OPENAI_VLM_MODEL)" >&2
  exit 1
fi
set -a; source "$ROOT/.env"; set +a

source "$ROOT/scripts/ros_env.sh"

mkdir -p "$ROOT/logs"
exec ros2 launch factrio_policy gpt_action.launch.xml timing_log:="$ROOT/logs/gpt_action_timing.csv" "$@"
