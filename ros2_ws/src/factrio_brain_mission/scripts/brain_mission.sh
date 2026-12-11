#!/usr/bin/env bash
# 두뇌 미션 노드를 tmux(brain-mission)로 계속 띄워 둔다.
#   bash ~/factrio_brain_ws/brain_mission.sh            # 시험 모드(움직이지 않음)
#   bash ~/factrio_brain_ws/brain_mission.sh real       # 실제 모드(바퀴가 움직임)
#   bash ~/factrio_brain_ws/brain_mission.sh stop       # 끄기
#   추가 launch 인자는 뒤에: bash brain_mission.sh dry arm_mode:=smolvla test_fail_attempts:=2
#   인지 보조 노드(/rgbd/frame, /body_cam/*)는 bash ~/factrio_brain_ws/brain_perception.sh 로 먼저 띄운다.
# PC 주소는 DHCP로 바뀐다(12-04 .157 → 12-07 .158). PC mDNS 이름으로 찾고, 못 찾으면 예전 주소를 쓴다.
PC_HOST="${FACTRIO_BRAIN_HOST:-pa12-Legion-Pro-5-16IAX10.local}"
PC_IP="$(getent ahostsv4 "$PC_HOST" 2>/dev/null | awk 'NR==1{print $1}')"
URL="${FACTRIO_BRAIN_URL:-http://${PC_IP:-10.2.150.157}:47620}"
echo "두뇌 서버: $URL"
MODE="${1:-dry}"
shift || true
EXTRA="$*"
case "$MODE" in
  stop) tmux kill-session -t brain-mission 2>/dev/null; echo "두뇌 미션 노드를 껐어요."; exit 0 ;;
  real) DRY=false ;;
  *) DRY=true ;;
esac
tmux kill-session -t brain-mission 2>/dev/null
tmux new-session -d -s brain-mission "source $HOME/Factrio/scripts/ros_env.sh; source $HOME/factrio_brain_ws/install/setup.bash; ros2 launch factrio_brain_mission brain_mission.launch.xml brain_url:=$URL dry_run:=$DRY $EXTRA > $HOME/factrio_brain_ws/mission.log 2>&1"
sleep 8
grep -a "ready" "$HOME/factrio_brain_ws/mission.log" | sed "s/.*brain_mission_node\]: //" | tail -1
echo "대화 창: bash ~/factrio_brain_ws/brain_chat.sh   /   기록: tail -f ~/factrio_brain_ws/mission.log"
