#!/usr/bin/env bash
# SmolVLA 집기 노드(pa18)를 PC(pa12) VLA 서버에 붙여 tmux(brain-vla)로 띄운다. VLA 추론은 PC GPU에서만 한다.
# 미션 노드 arm_mode:=smolvla가 /vla/start로 부를 때만 팔이 움직이게 autostart:=false, return_to_start:=false로 띄운다.
#   bash ~/factrio_brain_ws/brain_vla.sh          # 켜기(먼저 PC에서 vla_server.py :8770)
#   bash ~/factrio_brain_ws/brain_vla.sh stop     # 끄기
# PC 서버: ~/waffle_mpx/.venv-lerobot/bin/python ~/factory/Factrio-vla/learning/smolvla/vla_server.py <체크포인트> --port 8770
PC_HOST="${FACTRIO_BRAIN_HOST:-pa12-Legion-Pro-5-16IAX10.local}"
PC_IP="$(getent ahostsv4 "$PC_HOST" 2>/dev/null | awk 'NR==1{print $1}')"
SERVER="${FACTRIO_VLA_HOST:-${PC_IP:-10.2.150.158}}"
PORT="${FACTRIO_VLA_PORT:-8770}"
case "${1:-start}" in
  stop) tmux kill-session -t brain-vla 2>/dev/null; echo "VLA 노드를 껐어요."; exit 0 ;;
esac
if ! timeout 3 bash -c "echo > /dev/tcp/$SERVER/$PORT" 2>/dev/null; then
  echo "PC VLA 서버($SERVER:$PORT)가 안 열려 있어요. PC에서 vla_server.py를 먼저 켜 주세요." >&2
  exit 1
fi
tmux kill-session -t brain-vla 2>/dev/null
tmux new-session -d -s brain-vla "source $HOME/Factrio/scripts/ros_env.sh; source $HOME/factrio_vla_ws/install/setup.bash; ros2 launch factrio_vla vla_policy.launch.xml server_host:=$SERVER server_port:=$PORT autostart:=false return_to_start:=false > $HOME/factrio_brain_ws/vla.log 2>&1"
sleep 5
echo "VLA 노드: 서버 $SERVER:$PORT, 기록 ~/factrio_brain_ws/vla.log"
tail -3 "$HOME/factrio_brain_ws/vla.log"
