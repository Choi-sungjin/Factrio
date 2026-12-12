#!/usr/bin/env bash
# Full mission in Isaac Sim, the same stack as on the robot (sim only, nothing reaches a real robot):
#   Isaac (headless) -> factrio_bringup mode:=isaac -> rgbd_relay (PC is fine here: localhost, no Wi-Fi)
#   -> trash_search + viewpoint_planner -> Nav2 on the saved real map -> gpt_action_node -> mission_node -> /mission/start
# The robot spawns at the saved map's start mark (sim/config/mission_props.json robot_start_map_xyyaw_deg, through
# map_from_set); AMCL init and mission start_xyyaw take the pose Isaac prints, so they always match the spawn.
#
#   sim/launch/isaac_mission.sh                       # default layout, trash at the config's default spots
#   sim/launch/isaac_mission.sh --seed 7 --shuffle-bins   # trash + bin order drawn by seed 7
#   NO_START=1 sim/launch/isaac_mission.sh --seed 7   # stack only; start later:
#       ros2 topic pub --once /mission/start std_msgs/msg/String "{data: '시작'}"
#   BAG=1 ... records a bag next to the logs (no /pi_cam topics, see CLAUDE.md)
# Arguments go to run_isaac_arena.py. Env: ROS_DOMAIN_ID (43), RUN_MODE (practice), MISSION_VERSION (v1.0-sim),
# GUI=1 (Isaac window), MISSION_ARGS (extra "-p name:=value ..." for mission_node), VLM_BACKEND (gemini | gpt).
# Needs .env (GEMINI_API_KEY; OPENAI_API_KEY with VLM_BACKEND=gpt).
# Logs: logs/isaac_runs/<stamp>/{isaac,bringup,relay,search,nav,gpt,mission}.log. Ctrl-C stops everything.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT" || exit 1
source "$ROOT/scripts/log_style.sh"

# isolated sim DDS: own domain, localhost only, no robot peer / Wi-Fi profile
source /opt/ros/lyrical/setup.bash
[ -f "$HOME/waffle_mpx/src/tools/lyrical_env.bash" ] && source "$HOME/waffle_mpx/src/tools/lyrical_env.bash" >/dev/null 2>&1
source "$ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS FASTDDS_DEFAULT_PROFILES_FILE
set -u   # after the ROS setup scripts (they read unset variables)

POLICY_BACKEND="${POLICY_BACKEND:-gpt_action}"   # "gpt_action" | "vla"
VLM_BACKEND="${VLM_BACKEND:-gemini}"             # action node: "gemini" (gemini_action_node) | "gpt" (gpt_action_node)
PLACE_BACKEND="${PLACE_BACKEND:-}"               # defaults to gpt_action (if gpt_action) or mission (if vla; set PLACE_BACKEND=vla for full VLA)
VLA_CHECKPOINT="${VLA_CHECKPOINT:-$ROOT/logs/checkpoints/smolvla_curobo_v7/best}"
VLA_DUMMY="${VLA_DUMMY:-false}"

if [ "$POLICY_BACKEND" = "gpt_action" ] && [ ! -f "$ROOT/.env" ]; then
  factrio_log 오류 Isaac "설정 파일 .env가 없습니다. API 키 설정을 확인하세요." >&2
  exit 1
fi
if [ "$(cat /sys/class/power_supply/ADP0/online 2>/dev/null || echo 1)" != 1 ]; then
  factrio_log 주의 Isaac "배터리 사용 중입니다. 시뮬레이션 속도가 크게 낮아질 수 있습니다." >&2
fi
if pgrep -u "$UID" -f "sim/launch/run_isaac_arena[.]py" >/dev/null 2>&1; then
  factrio_log 주의 Isaac "기존 시뮬레이터를 종료해 GPU 자원을 확보합니다." >&2
  pkill -INT -u "$UID" -f "sim/launch/isaac_mission[.]sh|sim/launch/run_isaac_arena[.]py" 2>/dev/null || true
  sleep 5
  pkill -TERM -u "$UID" -f "sim/launch/run_isaac_arena[.]py" 2>/dev/null || true
  sleep 2
fi
command -v fastdds >/dev/null 2>&1 && fastdds shm clean >/dev/null 2>&1 || true

LOG="$ROOT/logs/isaac_runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOG"
export FACTRIO_LAUNCH_LOG="$LOG/launcher.log"
factrio_banner Isaac "전체 미션 시뮬레이션 준비 | ROS 도메인=$ROS_DOMAIN_ID"
factrio_log 정보 Isaac "실행 로그 위치: $LOG"
printf '%q ' "$0" "$@" > "$LOG/command.txt"; echo >> "$LOG/command.txt"

set -m   # every background job its own process group: stop_all reaches launch children too
GROUPS_=()
stop_all() {
  trap - EXIT INT TERM
  factrio_log 진행 Isaac "실행 중인 노드를 종료합니다."
  for g in "${GROUPS_[@]}"; do kill -INT -- -"$g" 2>/dev/null; done; sleep 6
  for g in "${GROUPS_[@]}"; do kill -TERM -- -"$g" 2>/dev/null; done; sleep 2
  for g in "${GROUPS_[@]}"; do kill -KILL -- -"$g" 2>/dev/null; done
  [ -s "$LOG/mission.log" ] && python3 "$ROOT/tools/mission_digest.py" "$LOG" --write --quiet 2>/dev/null && \
    factrio_log 완료 기록 "물품별 요약 | $LOG/summary.md"
}
trap stop_all EXIT INT TERM
CORE=()       # stack processes whose exit ends the run (not the bag recorder)
start() { local name=$1; shift; "$@" > "$LOG/$name.log" 2>&1 & GROUPS_+=($!)
  printf '%s [기동] [%s] pid=%s | %s\n' "$(date +%s.%N)" "$name" "$!" "$*" >> "$LOG/launcher.log"
  [ "$name" = bag ] || [ "$name" = foxglove ] || [ "$name" = target_pose ] || CORE+=($!); }
wait_for() {   # file regex timeout_s
  local t=0
  until grep -qE "$2" "$1" 2>/dev/null; do
    sleep 2; t=$((t + 2))
    if [ $t -ge "$3" ]; then
      factrio_log 오류 Isaac "노드 준비 시간 초과: $(basename "$1" .log)" >&2
      tail -5 "$1" >&2
      exit 1
    fi
  done
}

ISAAC_FLAGS=(); [ "${GUI:-0}" = 1 ] || ISAAC_FLAGS+=(--headless)
# In a mission run, render camera products at the relay's useful sensor rate instead of every app update.
# Defaults can be overridden per machine; SIM_PROFILE=0 disables the RTF profiler.
ISAAC_FLAGS+=(--cam-hz "${SIM_CAM_HZ:-5}" --pi-hz "${SIM_PI_HZ:-5}")
[ "${SIM_RENDER_ON_DEMAND:-1}" = 1 ] && ISAAC_FLAGS+=(--render-on-demand)
[ "${SIM_PROFILE:-1}" = 1 ] && ISAAC_FLAGS+=(--profile)
start isaac "$HERE/run_isaac_arena.sh" "${ISAAC_FLAGS[@]}" "$@"
ISAAC_PID="${GROUPS_[-1]}"
t=0
until grep -qE "ROS 2 연결 활성화" "$LOG/isaac.log" 2>/dev/null; do
  if ! kill -0 "$ISAAC_PID" 2>/dev/null; then
    factrio_log 오류 Isaac "시뮬레이터가 ROS 연결 전에 종료됐습니다. 상세 원인은 isaac.log를 확인하세요." >&2
    tail -30 "$LOG/isaac.log" >&2
    exit 1
  fi
  sleep 2; t=$((t + 2))
  if [ "$t" -ge 300 ]; then
    factrio_log 오류 Isaac "시뮬레이터 ROS 연결 대기 시간 초과" >&2
    tail -30 "$LOG/isaac.log" >&2
    exit 1
  fi
done
# 로봇 시작 좌표 로그에서 지도 기준 x, y, yaw 값을 읽습니다.
read -r MX MY MYAW_DEG < <(grep -oE "로봇 시작점 [-0-9.]+ [-0-9.]+ [-0-9.]+" "$LOG/isaac.log" | tail -1 | cut -d' ' -f3-)
if [ -z "${MX:-}" ]; then factrio_log 오류 Isaac "시작 위치를 읽지 못했습니다. isaac.log의 맵 변환을 확인하세요." >&2; exit 1; fi
MYAW=$(python3 -c "import math; print(round(math.radians($MYAW_DEG), 4))")
factrio_log 완료 Isaac "시뮬레이터 연결 완료 | 시작 위치=($MX, $MY, ${MYAW_DEG}°)"

start bringup ros2 launch factrio_bringup robot.launch.py mode:=isaac
wait_for "$LOG/bringup.log" "Configured and activated .*diff_drive" 180
start relay ros2 run factrio_perception rgbd_relay_node --ros-args -p use_sim_time:=true -p rate_hz:=5.0
start search ros2 launch factrio_perception trash_search.launch.xml use_sim_time:=true \
  camera_calib:="$ROOT/ros2_ws/src/factrio_perception/config/camera_calib_sim.yaml" \
  save_dir:="$ROOT/logs/search_runs_sim"
sleep 10   # Nav2 after the perception nodes: its bond timeout is tight while the PC is busy starting them
# Nav2 bringup sometimes stalls (component load_node timeout while discovery is busy): stop just Nav2 and start it
# again, up to NAV_RETRIES (5) times, before giving up on the run
nav_up=0
for attempt in $(seq 0 "${NAV_RETRIES:-5}"); do
  [ "$attempt" -gt 0 ] && factrio_log 주의 Nav2 "활성화 재시도 $attempt/${NAV_RETRIES:-5}"
  [ "$attempt" -gt 0 ] && mv "$LOG/nav.log" "$LOG/nav_try$attempt.log"
  start nav ros2 launch factrio_navigation navigation.launch.xml use_sim_time:=true \
    map:="$ROOT/ros2_ws/src/factrio_navigation/maps/project3_arena_real.yaml" \
    init_x:="$MX" init_y:="$MY" init_yaw_deg:="$MYAW_DEG"
  NAV_PG=${GROUPS_[-1]}
  t=0
  until [ "$(grep -c 'Managed nodes are active' "$LOG/nav.log" 2>/dev/null)" -ge 2 ]; do
    sleep 2; t=$((t + 2)); [ $t -ge 180 ] && break
  done
  if [ "$(grep -c 'Managed nodes are active' "$LOG/nav.log" 2>/dev/null)" -ge 2 ]; then nav_up=1; break; fi
  # drop this Nav2 from the lists and stop its whole process group before the next try
  keep=(); for g in "${GROUPS_[@]}"; do [ "$g" = "$NAV_PG" ] || keep+=("$g"); done; GROUPS_=("${keep[@]}")
  keep=(); for g in "${CORE[@]}"; do [ "$g" = "$NAV_PG" ] || keep+=("$g"); done; CORE=("${keep[@]}")
  kill -INT -- -"$NAV_PG" 2>/dev/null; sleep 5; kill -KILL -- -"$NAV_PG" 2>/dev/null; sleep 2
done
[ "$nav_up" = 1 ] || { factrio_log 오류 Nav2 "활성화에 실패했습니다. nav 로그를 확인하세요." >&2; exit 1; }
QZ=$(python3 -c "import math; print(math.sin(0.5 * $MYAW))"); QW=$(python3 -c "import math; print(math.cos(0.5 * $MYAW))")
ros2 topic pub --once -w 1 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped "{header: {frame_id: map}, pose: \
{pose: {position: {x: $MX, y: $MY}, orientation: {z: $QZ, w: $QW}}, covariance: [0.0025,0,0,0,0,0, 0,0.0025,0,0,0,0, \
0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.003]}}" >/dev/null
factrio_log 완료 Nav2 "경로 계획·주행 준비 완료"

if [ "$POLICY_BACKEND" = "vla" ]; then
  EFFECTIVE_PLACE_BACKEND="${PLACE_BACKEND:-mission}"
else
  EFFECTIVE_PLACE_BACKEND="${PLACE_BACKEND:-gpt_action}"
fi
ACTION_LABEL="$([ "$VLM_BACKEND" = gemini ] && echo Gemini || echo GPT)"
PICK_LABEL="$([ "$POLICY_BACKEND" = vla ] && echo SmolVLA || echo "$ACTION_LABEL")"
case "$EFFECTIVE_PLACE_BACKEND" in vla) PLACE_LABEL="SmolVLA" ;; mission) PLACE_LABEL="미션 제어" ;; *) PLACE_LABEL="$ACTION_LABEL" ;; esac
if [ "$POLICY_BACKEND" = "vla" ] || [ "$EFFECTIVE_PLACE_BACKEND" = "vla" ]; then
  # unbuffered: the worker's ready line reaches vla.log at once; model load waits for the GPU while Isaac runs
  start vla env PYTHONUNBUFFERED=1 bash "$ROOT/scripts/vla_policy.sh" \
    "checkpoint:=$VLA_CHECKPOINT" "dummy:=$VLA_DUMMY" \
    use_sim_time:=true env:=sim dry_run:=false
  wait_for "$LOG/vla.log" "\[준비 완료\] SmolVLA \| 모델=" "${VLA_READY_TIMEOUT:-300}"
  factrio_log 완료 SmolVLA "모델 추론기 준비 완료 | 모델=$(basename "$VLA_CHECKPOINT")"
fi
if [ "$POLICY_BACKEND" = "gpt_action" ] || [ "$EFFECTIVE_PLACE_BACKEND" = "gpt_action" ]; then
  # gemini_action_node (VLM_BACKEND=gpt -> gpt_action_node): arm + gripper on, bins handled by mission_node
  mkdir -p "$ROOT/logs/gpt_action_sim"
  if [ "$VLM_BACKEND" = "gemini" ]; then
    start gpt bash -c "set -a; source '$ROOT/.env'; set +a; exec ros2 run factrio_policy gemini_action_node --ros-args \
      --params-file '$ROOT/ros2_ws/src/factrio_policy/config/gemini_action.yaml' -p use_sim_time:=true -p dry_run:=false \
      -p enable_arm:=true -p enable_gripper:=true -p use_nav2_for_bins:=false -p allow_reverse:=false -p bin_tag_parking:=false \
      -p use_hw_sag_comp:=false \
      -p save_dir:='$ROOT/logs/gpt_action_sim' -p timing_log:='$ROOT/logs/gpt_action_sim/timing.csv'"
    wait_for "$LOG/gpt.log" "\[준비 완료\] Gemini 조작 노드" 90
    factrio_log 완료 Gemini "조작 노드 준비 완료"
  else
    start gpt bash -c "set -a; source '$ROOT/.env'; set +a; exec ros2 run factrio_policy gpt_action_node --ros-args \
      --params-file '$ROOT/ros2_ws/src/factrio_policy/config/gpt_action.yaml' -p use_sim_time:=true -p dry_run:=false \
      -p enable_arm:=true -p enable_gripper:=true -p use_nav2_for_bins:=false -p allow_reverse:=false -p bin_tag_parking:=false \
      -p use_hw_sag_comp:=false \
      -p save_dir:='$ROOT/logs/gpt_action_sim' -p timing_log:='$ROOT/logs/gpt_action_sim/timing.csv'"
    wait_for "$LOG/gpt.log" "gpt_action_node ====" 90
    factrio_log 완료 GPT "조작 노드 준비 완료"
  fi
fi
factrio_log 완료 정책 "집기=$PICK_LABEL | 놓기=$PLACE_LABEL"
# search-time posture of every candidate (GPT crop -> long-axis ends -> floor plane), asked as soon as it appears.
# Off by default (mission target_pose_wait_s 0); TARGET_POSE=1 MISSION_ARGS="-p target_pose_wait_s:=20.0" turns it on.
if [ "${TARGET_POSE:-0}" = 1 ]; then
  start target_pose bash -c "set -a; source '$ROOT/.env'; set +a; exec python3 '$ROOT/tools/target_pose/target_pose_gpt.py' \
    --ros-args -p use_sim_time:=true -p out_dir:='$LOG/target_pose'"
fi

# shellcheck disable=SC2086
start mission ros2 run factrio_mission mission_node --ros-args -p use_sim_time:=true \
  -p "pick_backend:=$POLICY_BACKEND" -p "place_backend:=$EFFECTIVE_PLACE_BACKEND" -p run_mode:="${RUN_MODE:-practice}" \
  -p mission_version:="${MISSION_VERSION:-v1.0-sim}" -p "start_xyyaw:=[$MX, $MY, $MYAW]" ${MISSION_ARGS:-}
wait_for "$LOG/mission.log" "\[준비 완료\] 미션 노드" 60
factrio_log 완료 미션 "전체 미션 노드 준비 완료"

# Show Korean mission/model summaries live; raw diagnostics remain in the per-node log files.
python3 "$ROOT/tools/mission_view.py" -f "$LOG" &
VIEW_PID=$!
GROUPS_+=("$VIEW_PID")
factrio_log 정보 Isaac "실시간 미션 요약 표시 | 상세 로그=$LOG"

if [ "${BAG:-0}" = 1 ]; then
  start bag ros2 bag record -o "$LOG/bag" --use-sim-time --disable-keyboard-controls --topics /clock /tf /tf_static /scan /odom /joint_states \
    /rgbd/frame /mission/events /mission/hold /mission/bin_marks /trash_search_node/targets \
    /trash_search_node/detections /gpt_action/instruction /gpt_action/result /gpt_action/raw /gpt_action/grasp_check \
    /vla/instruction /vla/stop /vla/model_raw /vla/action_candidate /vla/done /perception/vlm_decision \
    /perception/object_pose /amcl_pose /plan /sim/items /sim/ground_truth
fi

if [ "${FOXGLOVE:-0}" = 1 ]; then
  start foxglove bash "$ROOT/scripts/foxglove.sh" --sim
fi

if [ "${NO_START:-0}" != 1 ]; then
  sleep 3
  ros2 topic pub --once -w 1 /mission/start std_msgs/msg/String "{data: '시작'}" >/dev/null
  factrio_log 시작 미션 "시작 신호를 보냈습니다."
fi
factrio_log 진행 Isaac "미션 실행 중 | 진행 기록: $LOG/mission.log"
if [ "${BAG:-0}" = 1 ]; then
  sleep 5
  kill -0 "${GROUPS_[-1]}" 2>/dev/null || factrio_log 주의 기록 "기록 프로세스가 종료됐습니다. bag.log를 확인하세요." >&2
fi
wait -n "${CORE[@]}"
factrio_log 주의 Isaac "실행 프로세스가 종료됐습니다. 상세 로그: $LOG"
