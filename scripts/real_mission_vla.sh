#!/usr/bin/env bash
# One-click full real-robot mission launcher using SmolVLA (.safetensors GPU worker) + C++ ActionAdapter:
#   - Automatically starts (or reuses) RPi SSH hardware bringup (`robot.launch.py`)
#   - Verifies Wi-Fi DDS sensors (/scan, /joint_states) & battery voltage
#   - Starts Nav2 + trash_search + vla_policy (`vla_infer_worker.py` + C++ `vla_policy_node`) + mission_node + /mission/start
#   - Ctrl+C immediately sends /mission/abort and shuts down all nodes cleanly
#
# Usage:
#   bash scripts/real_mission_vla.sh                                   # VLA pick + deterministic mission bin drop
#   BAG=1 bash scripts/real_mission_vla.sh                             # with MCAP bag recording
#   PLACE_BACKEND=vla BAG=1 bash scripts/real_mission_vla.sh           # full VLA (both pick & Pi-cam bin place)
#   PLACE_BACKEND=gpt_action VLM_BACKEND=gemini BAG=1 bash scripts/real_mission_vla.sh
#   ROBOT_SSH=jje5976@<로봇_IP> bash scripts/real_mission_vla.sh       # if tb3jje.local mDNS is blocked
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/log_style.sh"
factrio_log 정보 SmolVLA "실물 전체 미션 | SmolVLA 집기 사용"
exec env POLICY_BACKEND="${POLICY_BACKEND:-vla}" bash "$HERE/real_mission.sh" "$@"
