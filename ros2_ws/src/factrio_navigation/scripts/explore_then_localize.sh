#!/bin/bash
# pa18용: 탐사(explore) → 지도 저장 → 같은 자리에서 위치추정(localize)으로 자동 전환.
#   ros2 run factrio_navigation explore_then_localize.sh [map_dir] [map_name] [추가 런치 인자...]
#   예) ros2 run factrio_navigation explore_then_localize.sh ~/factrio_maps arena use_sim_time:=false
# explore_supervisor_node가 탐사 완료를 받아 <map_dir>/<map_name>(.posegraph/.data/.pgm/.yaml)과
# <map_name>_explore.json(ok, final_pose 등)을 남기면, 탐사 런치를 끄고 final_pose에서 localize 런치를 띄운다.
# 끝내려면 Ctrl+C(localize 런치가 같이 꺼진다).
set -u
# 작업 제어를 켜서 탐사 런치를 자기 프로세스 그룹으로 띄운다. 끄면 비대화형 bash가 &로 띄운 프로세스와 그 자식이
# SIGINT를 무시하게 되어, launch가 보낸 SIGINT에 노드 일부(scan_self_filter, twist_mux, explore 등)가 고아로 남았다(트윈).
set -m
map_dir=$(realpath -m "${1:-$HOME/factrio_maps}")
map_name="${2:-arena}"
shift $(( $# >= 2 ? 2 : $# ))
extra=("$@")
report="$map_dir/${map_name}_explore.json"
wall_timeout="${EXPLORE_WALL_TIMEOUT:-3600}"

mkdir -p "$map_dir"
rm -f "$report"
echo "[explore_then_localize] 탐사 시작: $map_dir/$map_name"
ros2 launch factrio_navigation bringup.launch.py mode:=explore map_dir:="$map_dir" map_name:="$map_name" "${extra[@]}" &
explore_pid=$!
# 탐사 런치 그룹(launch + 모든 노드)을 INT → TERM → KILL 순서로 끄고, 그룹에 아무것도 안 남을 때까지 기다린다
stop_explore() {
  local sig
  for sig in INT TERM KILL; do
    kill -$sig -- -$explore_pid 2>/dev/null || break
    for _ in $(seq 1 20); do pgrep -g $explore_pid >/dev/null || break; sleep 1; done
    pgrep -g $explore_pid >/dev/null || break
    echo "[explore_then_localize] SIG$sig 뒤에도 탐사 노드가 남아 다음 신호로"
  done
  wait $explore_pid 2>/dev/null
}
trap 'stop_explore; exit 130' INT TERM

t0=$(date +%s)
until [ -f "$report" ]; do
  sleep 2
  if ! kill -0 $explore_pid 2>/dev/null; then echo "[explore_then_localize] 탐사 런치가 먼저 끝남"; exit 1; fi
  if [ $(( $(date +%s) - t0 )) -gt "$wall_timeout" ]; then
    echo "[explore_then_localize] ${wall_timeout} s 안에 탐사가 끝나지 않음"; stop_explore; exit 1
  fi
done
sleep 1   # 감독 노드가 파일을 다 쓰도록
if ! grep -q '"ok":true' "$report"; then
  echo "[explore_then_localize] 지도 저장 실패: $(head -c 400 "$report")"; stop_explore; exit 1
fi
pose=$(python3 -c "import json,sys; p=json.load(open(sys.argv[1])).get('final_pose'); print(','.join(map(str, p)) if p else '')" "$report")
echo "[explore_then_localize] 지도 저장됨. 탐사 끝 자세(지도): ${pose:-없음(원점에서 시작)}"

stop_explore
trap - INT TERM
echo "[explore_then_localize] localize 시작"
exec ros2 launch factrio_navigation bringup.launch.py mode:=localize map:="$map_dir/$map_name" \
  ${pose:+start_pose:=$pose} "${extra[@]}"
