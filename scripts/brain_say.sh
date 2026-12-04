#!/usr/bin/env bash
# 두뇌에 한국어 명령 보내기: scripts/brain_say.sh "분리수거해줘"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/ros_env.sh"
ros2 topic pub --once /brain/instruction std_msgs/msg/String "{data: '${1:?명령}'}" > /dev/null && echo "보냄: $1"
