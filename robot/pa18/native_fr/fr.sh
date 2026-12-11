#!/usr/bin/env bash
set -e
input_epoch=${FR_INPUT_EPOCH:-$EPOCHREALTIME}
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
case "$#:${1:-}" in
  1:--help|1:-h) echo "fr         대기자세에서 팔만 전진"
                  echo "fr --check 저장 경로와 실행 파일 확인 (이동 없음)"; exit 0 ;;
  1:--check) (cd "$root" && sha256sum -c --quiet fr_native.sha256)
             echo '검증된 경로와 실행 파일 일치. 이동 명령 0건.'; exit 0 ;;
  0:) ;;
  *) echo "사용법: fr [--check]" >&2; exit 2 ;;
esac
echo "fr 입력 받았어. 팔 상태 확인 중"
lock=/tmp/pa18-policy-motion.lock
if [[ ! /proc/$$/fd/3 -ef "$lock" ]]; then
  exec 9>>"$lock"
  flock -n 9 || { echo "다른 팔 명령이 실행 중이야." >&2; exit 75; }
fi
export ROS_DOMAIN_ID=18 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OPENBLAS_NUM_THREADS=1
if [[ ${ROS_DISTRO:-} != lyrical ]]; then
  source /opt/ros/lyrical/setup.bash
fi
out=$(mktemp -d "$HOME/api_grasp/runs/forward-XXXXXX")
printf '%s\n' "$input_epoch" > "$out/request.time"
cp "$root"/{plan.npz,scene.json,certification.json} "$out/"
echo "실행 기록 $out"
"$root/fr_recorder" "$out" 3>&- 9>&- >"$out/record.log" 2>&1 &
recorder=$!
finish_recording() {
  touch "$out/STOP"
  wait "$recorder" || true
}
trap finish_recording EXIT
status=0
"$root/fr_native" run "$out" || status=$?
if [[ -s "$out/result.json" ]]; then
  "$root/fr_timing" "$out" || echo "상세 시각은 result.json에서 확인해." >&2
fi
exit "$status"
