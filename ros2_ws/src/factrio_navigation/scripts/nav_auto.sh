#!/bin/bash
# pa18 주행 스택을 지도 유무에 따라 띄운다(미션 전에 지도부터).
#   ros2 run factrio_navigation nav_auto.sh [map_dir] [map_name] [추가 런치 인자...]
#   - <map_dir>/<map_name>.posegraph 가 있으면: 그 지도로 위치추정(localize). 시작 자세는 지도 원점(탐사를 시작한 자리)
#     — 다른 자리에서 켰으면 추가 인자로 start_pose:=x,y,yaw 를 준다
#   - 없으면: explore_then_localize.sh(탐사 → 저장 → 탐사 끝 자세에서 위치추정)
set -u
map_dir=$(realpath -m "${1:-$HOME/factrio_maps}")
map_name="${2:-arena}"
shift $(( $# >= 2 ? 2 : $# ))
if [ -f "$map_dir/$map_name.posegraph" ]; then
  echo "[nav_auto] 지도 있음: $map_dir/$map_name → 위치추정"
  exec ros2 launch factrio_navigation bringup.launch.py mode:=localize map:="$map_dir/$map_name" "$@"
fi
echo "[nav_auto] 지도 없음: 탐사부터($map_dir/$map_name)"
exec "$(dirname "$(readlink -f "$0")")/explore_then_localize.sh" "$map_dir" "$map_name" "$@"
