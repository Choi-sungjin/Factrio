#!/bin/bash
# 크로스 빌드 결과를 pa18 ~/factrio_brain_ws/install/<패키지>에 그대로 덮어쓴다(경로가 같아서 setup 파일도 그대로 맞다).
# 소스도 pa18 ~/factrio_brain_ws/src/<패키지>로 맞춰 둔다(pa18에서 직접 빌드하는 예비 경로용).
#   tools/pa18_cross/deploy.sh                 # 복사만(노드는 그대로)
#   tools/pa18_cross/deploy.sh --restart dry   # 복사 후 미션 노드 다시 켜기(dry 또는 real)
set -eo pipefail
source "$(dirname "$0")/env.sh"
mode=""
[ "$1" = "--restart" ] && mode="${2:?dry 또는 real}"
for p in $PKGS; do
  b="$CROSS_WS/install/$p/lib/$p"
  [ -d "$b" ] || continue   # 메시지 패키지 등 실행 파일이 없는 패키지
  file -b "$b"/* | grep -q "ARM aarch64" || { echo "$p: aarch64 실행 파일이 아님 — cross_build.sh 먼저"; exit 1; }
done
rs=(rsync -a --delete -e "${PA18_SSH[*]}")
for p in $PKGS; do
  "${rs[@]}" "$CROSS_WS/install/$p/" "$PA18_HOST:factrio_brain_ws/install/$p/"
  "${rs[@]}" "$(pkg_path "$p")/" "$PA18_HOST:factrio_brain_ws/src/$p/"
  echo "$p 보냄"
done
if [ -n "$mode" ]; then
  "${PA18_SSH[@]}" "$PA18_HOST" "bash ~/factrio_brain_ws/brain_mission.sh stop; bash ~/factrio_brain_ws/brain_mission.sh $mode | tail -1"
fi
