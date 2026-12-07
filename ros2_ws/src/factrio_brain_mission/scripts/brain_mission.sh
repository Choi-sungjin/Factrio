#!/usr/bin/env bash
# 두뇌 미션 노드를 tmux(brain-mission)로 계속 띄워 둔다.
#   bash ~/factrio_brain_ws/brain_mission.sh            # 시험 모드(움직이지 않음)
#   bash ~/factrio_brain_ws/brain_mission.sh real       # 실제 모드(바퀴가 움직임)
#   bash ~/factrio_brain_ws/brain_mission.sh stop       # 끄기
URL="${FACTRIO_BRAIN_URL:-http://10.2.150.157:47620}"
case "${1:-dry}" in
  stop) tmux kill-session -t brain-mission 2>/dev/null; echo "두뇌 미션 노드를 껐어요."; exit 0 ;;
  real) DRY=false ;;
  *) DRY=true ;;
esac
tmux kill-session -t brain-mission 2>/dev/null
tmux new-session -d -s brain-mission "source $HOME/Factrio/scripts/ros_env.sh; source $HOME/factrio_brain_ws/install/setup.bash; ros2 launch factrio_brain_mission brain_mission.launch.xml brain_url:=$URL dry_run:=$DRY > $HOME/factrio_brain_ws/mission.log 2>&1"
sleep 8
grep -a "ready" "$HOME/factrio_brain_ws/mission.log" | sed "s/.*brain_mission_node\]: //" | tail -1
echo "대화 창: bash ~/factrio_brain_ws/brain_chat.sh   /   기록: tail -f ~/factrio_brain_ws/mission.log"
