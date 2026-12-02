#!/usr/bin/env bash
set -e
started=$EPOCHREALTIME
root=$(cd "$(dirname "$0")" && pwd -P)
case "$#:${1:-}" in
    1:--check) bash "$root/forward/fr.sh" --check
               exec /usr/bin/python3 "$root/saved_forward.py" ;;
    1:--help|1:-h) echo 'fr [--check | --check-route]   대기자세 또는 dr에서 전진'; exit 0 ;;
    0:|1:--check-route) ;;
    *) echo '사용법: fr [--check | --check-route]' >&2; exit 2 ;;
esac
lock=/tmp/pa18-policy-motion.lock
if [[ ! /proc/$$/fd/3 -ef "$lock" ]]; then exec 3>>"$lock"; fi
flock -n 3 || { echo '다른 팔 명령이 실행 중이야.' >&2; exit 75; }
export ROS_DOMAIN_ID=18 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OPENBLAS_NUM_THREADS=1
if [[ ${ROS_DISTRO:-} != lyrical ]]; then source /opt/ros/lyrical/setup.bash; fi
args=()
if (( $# )); then args+=(--check); fi
status=0
/usr/bin/python3 "$root/forward_route.py" "${args[@]}" || status=$?
if (( status != 42 )); then exit "$status"; fi
if (( $# )); then exec bash "$root/forward/fr.sh" --check; fi
export FR_INPUT_EPOCH="$started"
exec bash "$root/forward/fr.sh"
