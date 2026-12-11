#!/usr/bin/env bash
# 두뇌 다리 노드 실행(PC 두뇌 서버 ↔ 분리수거 미션 노드)
#   PC:   python3 learning/brain/brain_server.py --port 47620
#   로봇: FACTRIO_BRAIN_URL=http://<PC 주소>:47620 scripts/brain_bridge.sh
#         scripts/brain_say.sh "캔만 분리수거해줘"   /   ros2 topic echo /brain/reply
# 실제로 움직이는 것은 미션 노드(scripts/recycling_mission.sh dry_run:=false)를 띄웠을 때뿐이다.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/ros_env.sh"
exec ros2 launch factrio_brain_bridge brain_bridge.launch.xml "$@"
