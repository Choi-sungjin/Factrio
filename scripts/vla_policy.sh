#!/usr/bin/env bash
# End-to-end SmolVLA (.safetensors GPU worker) + C++ ActionAdapter (`vla_policy_node`) runner.
# Note: `/rgbd/frame` comes from `rgbd_relay_node` on the robot (`sbr`, rgbd_relay:=true).
#       Do NOT run `rgbd_relay_node` on the PC in real hardware mode (Wi-Fi DDS discovery rule).
#
# Examples:
#   # 1) Live hardware execution with default trained checkpoint (`logs/checkpoints/smolvla_curobo_v6/best_020000`)
#   export ROS_DOMAIN_ID=58
#   bash scripts/vla_policy.sh dry_run:=false
#
#   # 2) Specify a custom checkpoint or step checkpoint
#   bash scripts/vla_policy.sh checkpoint:=logs/checkpoints/smolvla_curobo_v6/best_020000 dry_run:=false
#
#   # 3) Safe dry-run / dummy pipeline check before training completes
#   bash scripts/vla_policy.sh dummy:=true dry_run:=true
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/log_style.sh"

IS_SIM=0
for _a in "$@"; do
  case "$_a" in
    env:=sim|use_sim_time:=true|use_sim_time:=1) IS_SIM=1 ;;
  esac
done

set +u
if [ "$IS_SIM" = "1" ]; then
  source /opt/ros/lyrical/setup.bash
  [ -f "$ROOT/ros2_ws/install/setup.bash" ] && source "$ROOT/ros2_ws/install/setup.bash"
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  unset ROS_STATIC_PEERS FASTDDS_DEFAULT_PROFILES_FILE
else
  source "$ROOT/scripts/ros_env.sh"
  if [ -f "$ROOT/scripts/shortcuts.bash" ]; then
    source "$ROOT/scripts/shortcuts.bash"
  fi
fi
set -u

SMOLVLA_PY="${SMOLVLA_PY:-/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python}"
if [ ! -x "$SMOLVLA_PY" ]; then
  SMOLVLA_PY="python3"
fi

CHECKPOINT="${CHECKPOINT:-$ROOT/logs/checkpoints/smolvla_curobo_v7/best}"
DEVICE="${DEVICE:-}"
RATE_HZ="${RATE_HZ:-}"
N_ACTION_STEPS="${N_ACTION_STEPS:-}"
RUN_ID="${RUN_ID:-run_$(date +%s)}"
DUMMY="false"
USE_SIM_TIME="false"

NODE_ROS_ARGS=(
  --params-file "$ROOT/ros2_ws/src/factrio_policy/config/vla_policy.yaml"
  -p "run_id:=$RUN_ID"
)

for arg in "$@"; do
  case "$arg" in
    checkpoint:=*)     CHECKPOINT="${arg#checkpoint:=}" ;;
    device:=*)         DEVICE="${arg#device:=}" ;;
    rate_hz:=*)        RATE_HZ="${arg#rate_hz:=}" ;;
    n_action_steps:=*) N_ACTION_STEPS="${arg#n_action_steps:=}" ;;
    dummy:=*)          DUMMY="${arg#dummy:=}" ;;
    run_id:=*)         RUN_ID="${arg#run_id:=}"; NODE_ROS_ARGS+=(-p "$arg") ;;
    use_sim_time:=*)   USE_SIM_TIME="${arg#use_sim_time:=}"; NODE_ROS_ARGS+=(-p "$arg") ;;
    *:=*)              NODE_ROS_ARGS+=(-p "$arg") ;;
    *)                 NODE_ROS_ARGS+=("$arg") ;;
  esac
done

WORKER_ARGS=(--run-id "$RUN_ID")
if [ "$DUMMY" = "true" ] || [ "$DUMMY" = "1" ]; then
  WORKER_ARGS+=(--dummy)
else
  WORKER_ARGS+=(--checkpoint "$CHECKPOINT")
fi
[ -n "$DEVICE" ] && WORKER_ARGS+=(--device "$DEVICE")
[ -n "$RATE_HZ" ] && WORKER_ARGS+=(--rate-hz "$RATE_HZ")
[ -n "$N_ACTION_STEPS" ] && WORKER_ARGS+=(--n-action-steps "$N_ACTION_STEPS")

WORKER_ROS_ARGS=(--ros-args -p "use_sim_time:=$USE_SIM_TIME")

PIDS=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${PIDS[@]}"; do
    kill -INT "$pid" 2>/dev/null || true
  done
  sleep 1
  for pid in "${PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [ "$DUMMY" = "true" ] || [ "$DUMMY" = "1" ]; then
  factrio_banner SmolVLA "연결 확인 모드 | 회차=$RUN_ID | 실제 모델 추론은 하지 않음"
else
  factrio_banner SmolVLA "모델 실행 | 회차=$RUN_ID | 가중치=$(basename "$CHECKPOINT") | 장치=${DEVICE:-자동}"
fi
factrio_log 정보 SmolVLA "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-미설정} | 실행 환경=$([ "$IS_SIM" = 1 ] && echo 시뮬레이터 || echo 실물)"
ros2 run factrio_policy vla_policy_node --ros-args "${NODE_ROS_ARGS[@]}" &
PIDS+=($!)

"$SMOLVLA_PY" "$ROOT/learning/vla_infer_worker.py" "${WORKER_ARGS[@]}" "${WORKER_ROS_ARGS[@]}" &
PIDS+=($!)

wait -n "${PIDS[@]}"
