#!/usr/bin/env bash
# One-click full mission launcher on the REAL TurtleBot3 + OpenMANIPULATOR-X (mirrors sim/launch/isaac_mission.sh):
#   1) RPi bringup over SSH (reuses existing `sbr` if already up, or starts it cleanly without PC rgbd_relay)
#   2) Verifies Wi-Fi DDS topics (/scan, /odom, /joint_states) reach the PC
#   3) trash_search + viewpoint_planner -> Nav2 (saved real arena map, auto-retry on bond timeout)
#   4) gpt_action_node (or vla_policy) -> mission_node -> /mission/start (streams live [Run ...] events)
#   5) Ctrl-C publishes /mission/abort first, then cleanly stops all PC nodes (and RPi bringup if started here)
#
# Usage:
#   bash scripts/real_mission.sh                         # practice run, starts immediately
#   BAG=1 bash scripts/real_mission.sh                   # also record MCAP bag (excludes /pi_cam/*)
#   FOXGLOVE=1 BAG=1 bash scripts/real_mission.sh        # with Foxglove (Camera + Nav2 + 3D + Mission) + bag
#   RVIZ=1 BAG=1 bash scripts/real_mission.sh            # with RViz window + bag
#   RUN_MODE=full_eval BAG=1 bash scripts/real_mission.sh  # official full-pipeline evaluation run
#   NO_START=1 bash scripts/real_mission.sh              # bring up full stack only; trigger /mission/start manually
#   RESTART_RPI=1 bash scripts/real_mission.sh           # force-restart RPi bringup even if already running
#
# Logs: logs/real_runs/<YYYYMMDD-HHMMSS>/{bringup,search,nav,gpt,mission,bag}.log
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

# 1. Load ROS 2 + FastDDS Wi-Fi static-peer environment (respects exported ROS_DOMAIN_ID, else scripts/network.env)
set +u
source "$ROOT/scripts/ros_env.sh"
if [[ -f "$ROOT/scripts/shortcuts.bash" ]]; then
  source "$ROOT/scripts/shortcuts.bash"
  _factrio_setup_ros_env
fi
set -u

POLICY_BACKEND="${POLICY_BACKEND:-gpt_action}"   # "gpt_action" | "vla"
EFFECTIVE_PLACE_BACKEND="${PLACE_BACKEND:-$([[ "$POLICY_BACKEND" == "vla" ]] && echo mission || echo gpt_action)}"
VLA_CHECKPOINT="${VLA_CHECKPOINT:-$ROOT/logs/checkpoints/smolvla_curobo_v5/final}"
VLA_DUMMY="${VLA_DUMMY:-false}"
MAP_YAML="${MAP:-$ROOT/ros2_ws/src/factrio_navigation/maps/project3_arena_real.yaml}"

if [[ "$POLICY_BACKEND" == "gpt_action" && ! -f "$ROOT/.env" ]]; then
  echo "[real_mission] 오류: $ROOT/.env 파일이 없습니다 (OPENAI_API_KEY 필요)." >&2
  exit 1
fi
if [[ ! -f "$MAP_YAML" ]]; then
  echo "[real_mission] 오류: 지도 파일을 찾을 수 없습니다: $MAP_YAML" >&2
  exit 1
fi

# Guard against leftover sim/PC nodes on the same machine
if pgrep -u "$UID" -f "rgbd_relay_node" >/dev/null 2>&1; then
  echo "[real_mission] 오류: PC에서 rgbd_relay_node가 실행 중입니다! (실물 Wi-Fi 대역폭 고갈 원인)" >&2
  echo "  -> 먼저 종료하세요: pkill -INT -f rgbd_relay_node" >&2
  exit 1
fi
if pgrep -u "$UID" -f "factrio_mission/lib/factrio_mission/mission_node|gpt_action_node" >/dev/null 2>&1; then
  echo "[real_mission] 오류: 기존 mission_node 또는 gpt_action_node가 아직 실행 중입니다." >&2
  echo "  -> 먼저 종료하세요: pkill -INT -f 'mission_node|gpt_action_node'" >&2
  exit 1
fi

# Stop stale ros2-daemon first so it does not hold old SHM ports, then clean zombie FastDDS SHM segments
ros2 daemon stop >/dev/null 2>&1 || true
pkill -u "$UID" -f "ros2-daemon" >/dev/null 2>&1 || true
if command -v fastdds >/dev/null 2>&1; then
  fastdds shm clean >/dev/null 2>&1 || true
fi
rm -f /dev/shm/fastdds_* 2>/dev/null || true

# Resolve RPi SSH target (same config file as `sbr`)
CONF_FILE="${HOME}/.config/factrio/robot_ssh.conf"
TARGET="${ROBOT_SSH:-}"
if [[ -z "$TARGET" && -f "$CONF_FILE" ]]; then
  TARGET="$(cat "$CONF_FILE")"
fi
TARGET="${TARGET:-jje5976@tb3jje.local}"
[[ "$TARGET" == *@tb3jje ]] && TARGET="${TARGET}.local"
HOST_ONLY="${TARGET#*@}"
RPI_IPV4="$(getent ahostsv4 "$HOST_ONLY" 2>/dev/null | awk '$1 ~ /^[0-9]+\./ {print $1; exit}' || true)"
if [[ -n "$RPI_IPV4" ]]; then
  export ROS_STATIC_PEERS="$RPI_IPV4"
fi
PC_PEER="$(ip -4 route get "${ROS_STATIC_PEERS:-10.2.15.112}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' || true)"
PC_PEER="${PC_PEER:-${PC_IP:-10.2.15.120}}"

LOG="$ROOT/logs/real_runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOG"
printf 'ROS_DOMAIN_ID=%s ROS_STATIC_PEERS=%s RUN_MODE=%s BAG=%s %q ' \
  "$ROS_DOMAIN_ID" "${ROS_STATIC_PEERS:-}" "${RUN_MODE:-practice}" "${BAG:-0}" "$0" "$@" > "$LOG/command.txt"
echo >> "$LOG/command.txt"

echo "=================================================================="
echo " [real_mission] 실물 전체 미션 원클릭 런처"
echo "  - Robot SSH       : $TARGET (Peer IP: ${ROS_STATIC_PEERS:-unknown}, PC IP: $PC_PEER)"
echo "  - ROS_DOMAIN_ID   : $ROS_DOMAIN_ID"
echo "  - Mode / Version  : ${RUN_MODE:-practice} / ${MISSION_VERSION:-v1.0}"
echo "  - Policy / Bag    : $POLICY_BACKEND (place=$EFFECTIVE_PLACE_BACKEND) / BAG=${BAG:-0}"
echo "  - Logs            : $LOG"
echo "  - 비상정지/종료   : 이 창에서 Ctrl+C (/mission/abort 즉시 전송 후 전체 종료)"
echo "=================================================================="

set -m
GROUPS_=()
CORE=()
OWNED_RPI_BRINGUP=0
TAIL_PID=""

stop_all() {
  trap - EXIT INT TERM HUP
  echo ""
  echo "[real_mission] 비상정지(/mission/abort) 전송 및 스택 종료 중..."
  timeout 2 ros2 topic pub --once /mission/abort std_msgs/msg/Empty "{}" >/dev/null 2>&1 || true
  [[ -n "$TAIL_PID" ]] && kill "$TAIL_PID" 2>/dev/null || true
  for g in "${GROUPS_[@]}"; do kill -INT -- -"$g" 2>/dev/null || true; done
  if [[ "$OWNED_RPI_BRINGUP" == "1" ]]; then
    ssh -o ConnectTimeout=3 "$TARGET" \
      "pkill -INT -u \$UID -f 'ros2 launch (turtlebot3_manipulation_bringup|factrio_bringup) robot.launch.py' || true" \
      </dev/null >/dev/null 2>&1 || true
  fi
  sleep 5
  for g in "${GROUPS_[@]}"; do kill -TERM -- -"$g" 2>/dev/null || true; done
  sleep 2
  for g in "${GROUPS_[@]}"; do kill -KILL -- -"$g" 2>/dev/null || true; done
  echo "[real_mission] 종료 완료. 로그: $LOG"
}
trap stop_all EXIT INT TERM HUP

start() {
  local name=$1; shift
  "$@" > "$LOG/$name.log" 2>&1 &
  GROUPS_+=($!)
  [[ "$name" == "bag" || "$name" == "bringup" || "$name" == "foxglove" ]] || CORE+=($!)
}

wait_for() {   # file regex timeout_s
  local t=0
  until grep -qE "$2" "$1" 2>/dev/null; do
    sleep 2; t=$((t + 2))
    if [[ $t -ge "$3" ]]; then
      echo "[real_mission] TIMEOUT waiting for '$2' in $1" >&2
      tail -15 "$1" >&2 || true
      exit 1
    fi
  done
}

# 2. Check / start RPi hardware bringup over SSH (without pty so background job never hits SIGTTIN)
RPI_RUNNING="$(ssh -o ConnectTimeout=5 "$TARGET" \
  "pgrep -u \$UID -f 'ros2 launch (turtlebot3_manipulation_bringup|factrio_bringup) robot.launch.py' || true" </dev/null)"

if [[ -n "$RPI_RUNNING" && "${RESTART_RPI:-0}" != "1" ]]; then
  echo "[real_mission] 로봇 브링업(robot.launch.py)이 이미 실행 중입니다 (PID: $(echo "$RPI_RUNNING" | tr '\n' ' ')) -> 그대로 재사용"
  echo "reused existing RPi bringup PID: $RPI_RUNNING" > "$LOG/bringup.log"
else
  if [[ -n "$RPI_RUNNING" ]]; then
    echo "[real_mission] RESTART_RPI=1 -> 기존 로봇 브링업 재시작 중..."
    ssh -o ConnectTimeout=5 "$TARGET" \
      "pkill -INT -u \$UID -f 'ros2 launch (turtlebot3_manipulation_bringup|factrio_bringup) robot.launch.py' || true; sleep 4" \
      </dev/null
  fi
  echo "[real_mission] SSH로 로봇 하드웨어 브링업 기동 중..."
  OWNED_RPI_BRINGUP=1
  start bringup ssh -o ServerAliveInterval=10 "$TARGET" \
    "ROS_DOMAIN_ID='$ROS_DOMAIN_ID' PC_PEER='$PC_PEER' bash -lc '
      set +u
      source \"\$HOME/waffle_mpx/src/tools/lyrical_env.bash\"
      source \"\$HOME/Factrio/ros2_ws/install/local_setup.bash\"
      set -u
      export ROS_DOMAIN_ID=\"$ROS_DOMAIN_ID\"
      export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
      export ROS_STATIC_PEERS=\"\${SSH_CLIENT%% *}\"
      [[ -n \"\${ROS_STATIC_PEERS}\" ]] || export ROS_STATIC_PEERS=\"$PC_PEER\"
      if [[ -f \"\$HOME/Factrio/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml\" ]]; then
        export FASTDDS_DEFAULT_PROFILES_FILE=\"\$HOME/Factrio/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml\"
      fi
      exec ros2 launch factrio_bringup robot.launch.py \
        mode:=hardware opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 \
        color_profile:=424,240,15 depth_profile:=424,240,15 sigterm_timeout:=30
    '" </dev/null
  # "approach_controller_node-7]: process started" appears within 1 s of launch, so wait for the
  # controller spawner instead (OpenCR IMU re-calibration takes a few seconds before it).
  wait_for "$LOG/bringup.log" "Configured and activated .*diff_drive" 120
fi

# Verify live topics from RPi actually arrive on PC over Wi-Fi FastDDS
echo "[real_mission] 로봇 센서 토픽(/scan, /joint_states) 수신 확인 중..."
# Pass the type: without it `topic echo` exits at once when the topic is not discovered yet
# (daemon was just stopped above), so all 3 tries finished in a few seconds (20261209-112311).
for tp_ty in /scan:sensor_msgs/msg/LaserScan /joint_states:sensor_msgs/msg/JointState; do
  tp="${tp_ty%%:*}"
  ok=0
  for _ in 1 2 3; do   # Wi-Fi discovery can take a while right after bringup
    if timeout 15 ros2 topic echo --once --no-daemon "$tp" "${tp_ty#*:}" >/dev/null 2>&1; then ok=1; break; fi
    echo "[real_mission] $tp 아직 수신 안 됨, 재시도..."
  done
  if [[ $ok != 1 ]]; then
    echo "[real_mission] 오류: PC에서 $tp 토픽이 수신되지 않습니다! (ROS_DOMAIN_ID=$ROS_DOMAIN_ID, Peer=${ROS_STATIC_PEERS:-})" >&2
    echo "  -> sbr 로그($LOG/bringup.log) 또는 로봇/PC Wi-Fi IP(scripts/network.env)를 확인하세요." >&2
    exit 1
  fi
done
echo "[real_mission] 로봇 센서 수신 정상 (/scan, /joint_states OK)"
# Battery (OpenCR via battery_broadcaster): arm servos drop out near 11.6 V under load (20261208-223806)
BATT_V="$(timeout 30 ros2 topic echo --once --no-daemon --field values /battery_broadcaster/values control_msgs/msg/Float64Values 2>/dev/null | head -1 | \
  python3 -c "import re,sys; n=re.findall(r'[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?', sys.stdin.read().split('[',1)[-1]); print(f'{float(n[0]):.2f}' if n else '')" 2>/dev/null || true)"
if [[ -z "$BATT_V" ]]; then
  echo "[real_mission] 경고: 배터리 전압 미수신 (/battery_broadcaster/values) -> 로봇 브링업이 예전 버전이면 RESTART_RPI=1"
elif python3 -c "import sys; sys.exit(0 if float('$BATT_V') < float('${BATTERY_MIN_V:-11.8}') else 1)"; then
  echo "[real_mission] 오류: 배터리 ${BATT_V} V < ${BATTERY_MIN_V:-11.8} V (11.6 V 근처에서 팔 서보가 꺼짐) -> 충전/교체 후 재시작" >&2
  echo "  (무시하려면 BATTERY_MIN_V=0)" >&2
  exit 1
else
  echo "[real_mission] 배터리 ${BATT_V} V (OK, 기준 ${BATTERY_MIN_V:-11.8} V)"
fi

# 3. Nav2 on saved real arena map (started FIRST on PC so any retry SHM clean never disturbs perception/policy/mission)
nav_up=0
for attempt in $(seq 0 "${NAV_RETRIES:-3}"); do
  [[ "$attempt" -gt 0 ]] && echo "[real_mission] Nav2 활성화 재시도 $attempt/${NAV_RETRIES:-3}..."
  [[ "$attempt" -gt 0 ]] && mv "$LOG/nav.log" "$LOG/nav_try$attempt.log"
  NAV_EXTRA=()
  [[ -n "${INIT_X:-}" ]] && NAV_EXTRA+=("init_x:=$INIT_X")
  [[ -n "${INIT_Y:-}" ]] && NAV_EXTRA+=("init_y:=$INIT_Y")
  [[ -n "${INIT_YAW_DEG:-}" ]] && NAV_EXTRA+=("init_yaw_deg:=$INIT_YAW_DEG")
  start nav ros2 launch factrio_navigation navigation.launch.xml \
    use_sim_time:=false \
    map:="$MAP_YAML" \
    rviz:="${RVIZ:-false}" \
    "${NAV_EXTRA[@]}"
  NAV_PG=${GROUPS_[-1]}
  t=0
  until [[ "$(grep -c 'Managed nodes are active' "$LOG/nav.log" 2>/dev/null || true)" -ge 2 ]]; do
    sleep 2; t=$((t + 2)); [[ $t -ge 90 ]] && break
  done
  if [[ "$(grep -c 'Managed nodes are active' "$LOG/nav.log" 2>/dev/null || true)" -ge 2 ]]; then
    probe_ok=0
    for probe_try in 1 2 3; do
    if python3 -c "
import sys, rclpy
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose, ComputePathToPose
rclpy.init()
n = rclpy.create_node('nav_ready_probe')
ok = ActionClient(n, NavigateToPose, '/navigate_to_pose').wait_for_server(timeout_sec=40.0) and \
     ActionClient(n, ComputePathToPose, '/compute_path_to_pose').wait_for_server(timeout_sec=20.0)
print('probe', '$probe_try', 'ok' if ok else 'timeout', flush=True)
n.destroy_node()
rclpy.shutdown()
sys.exit(0 if ok else 1)
" >>"$LOG/nav_probe.log" 2>&1; then
      probe_ok=1; break
    fi
    echo "[real_mission] Nav2 액션 서버 탐색 대기 중... ($probe_try/3)"
    done
    if [[ $probe_ok == 1 ]]; then
      nav_up=1
      break
    fi
    echo "[real_mission] 경고: Nav2 컨테이너는 켜졌으나 DDS에서 /navigate_to_pose 미발견 -> SHM 정리 후 재시도..."
    {
      echo "## ros2 daemon restarted, then:"; ros2 daemon stop >/dev/null 2>&1; ros2 daemon start >/dev/null 2>&1; sleep 3
      echo "## action list"; timeout 10 ros2 action list 2>&1
      echo "## nodes (nav2)"; timeout 10 ros2 node list 2>&1 | grep -E "bt_navigator|planner_server|controller_server|amcl|map_server|lifecycle"
      echo "## node count"; timeout 10 ros2 node list 2>&1 | wc -l
      echo "## navigate_to_pose topics/services"; timeout 10 ros2 topic list 2>&1 | grep -E "navigate_to_pose|/plan$|global_costmap/costmap$"
      timeout 10 ros2 service list 2>&1 | grep -E "navigate_to_pose|bt_navigator/get_parameters"
      echo "## costmap publishers"; timeout 10 ros2 topic info /global_costmap/costmap 2>&1
    } > "$LOG/nav_diag_try$attempt.txt" 2>&1
  fi
  keep=(); for g in "${GROUPS_[@]}"; do [[ "$g" == "$NAV_PG" ]] || keep+=("$g"); done; GROUPS_=("${keep[@]}")
  keep=(); for g in "${CORE[@]}"; do [[ "$g" == "$NAV_PG" ]] || keep+=("$g"); done; CORE=("${keep[@]}")
  kill -INT -- -"$NAV_PG" 2>/dev/null || true; sleep 4; kill -KILL -- -"$NAV_PG" 2>/dev/null || true; sleep 2
  ros2 daemon stop >/dev/null 2>&1 || true
  command -v fastdds >/dev/null 2>&1 && fastdds shm clean >/dev/null 2>&1 || true
  rm -f /dev/shm/fastdds_* 2>/dev/null || true
done
[[ "$nav_up" == "1" ]] || { echo "[real_mission] 오류: Nav2 활성화 실패 ($LOG/nav.log 확인)" >&2; exit 1; }
echo "[real_mission] Nav2 활성화 완료"

# 4. Perception: trash_search + viewpoint_planner (receives /map immediately from active Nav2)
start search ros2 launch factrio_perception trash_search.launch.xml \
  use_sim_time:=false save_dir:="$LOG/search_runs"
wait_for "$LOG/search.log" "map [0-9]+x[0-9]+" 30
echo "[real_mission] Perception(trash_search) 지도 수신 완료"

# 5. Policy backend (vla_policy and/or gpt_action_node — both start in hybrid POLICY_BACKEND=vla PLACE_BACKEND=gpt_action)
if [[ "$POLICY_BACKEND" == "vla" || "$EFFECTIVE_PLACE_BACKEND" == "vla" ]]; then
  start vla bash "$ROOT/scripts/vla_policy.sh" \
    "checkpoint:=$VLA_CHECKPOINT" "dummy:=$VLA_DUMMY" \
    use_sim_time:=false env:=real dry_run:=false
  wait_for "$LOG/vla.log" "VLA worker ready" 90
fi
if [[ "$POLICY_BACKEND" == "gpt_action" || "$EFFECTIVE_PLACE_BACKEND" == "gpt_action" ]]; then
  mkdir -p "$LOG/gpt_frames"
  start gpt bash -c "set -a; source '$ROOT/.env'; set +a; exec ros2 run factrio_policy gpt_action_node --ros-args \
    --params-file '$ROOT/ros2_ws/src/factrio_policy/config/gpt_action.yaml' \
    -p use_sim_time:=false -p dry_run:=false \
    -p enable_arm:=true -p enable_gripper:=true \
    -p use_nav2_for_bins:=false -p allow_reverse:=false -p bin_tag_parking:=false \
    -p save_dir:='$LOG/gpt_frames' -p timing_log:='$LOG/gpt_timing.csv'"
  wait_for "$LOG/gpt.log" "gpt_action_node ====" 60
fi
echo "[real_mission] Policy($POLICY_BACKEND) 준비 완료"

# 6. mission_node
# shellcheck disable=SC2086
start mission ros2 run factrio_mission mission_node --ros-args \
  -p use_sim_time:=false \
  -p "pick_backend:=$POLICY_BACKEND" \
  -p "place_backend:=$EFFECTIVE_PLACE_BACKEND" \
  -p "run_mode:=${RUN_MODE:-practice}" \
  -p "mission_version:=${MISSION_VERSION:-v1.0}" \
  ${MISSION_ARGS:-}
wait_for "$LOG/mission.log" "mission_node ready" 45
echo "[real_mission] mission_node 준비 완료"

# 7. Optional MCAP bag recording (NEVER include /pi_cam/* — subscribing keeps RPi camera on continuously!)
# --disable-keyboard-controls: with `set -m` the recorder is a background job, and its keyboard handler touching the
# terminal stopped it (SIGTTOU, state T) before it wrote anything: 2026-12-08 run had a 0-byte bag.log and no bag
if [[ "${BAG:-0}" == "1" ]]; then
  start bag ros2 bag record -s mcap -o "$LOG/bag" --disable-keyboard-controls --topics \
    /tf /tf_static /scan /odom /joint_states /rgbd/frame \
    /mission/events /mission/hold /mission/bin_marks \
    /trash_search_node/targets /trash_search_node/detections \
    /gpt_action/instruction /gpt_action/result /gpt_action/raw /gpt_action/grasp_check \
    /vla/instruction /vla/stop /vla/model_raw /vla/action_candidate /vla/done \
    /perception/vlm_decision /perception/object_pose /amcl_pose /plan
  sleep 2
  echo "[real_mission] Bag 기록 시작 ($LOG/bag)"
fi

if [[ "${FOXGLOVE:-0}" == "1" ]]; then
  start foxglove bash "$ROOT/scripts/foxglove.sh"
  echo "[real_mission] Foxglove 기동 완료 ($LOG/foxglove.log)"
fi

# Stream [Run ...] mission events live to terminal (own process group under set -m so stop_all kills tail+grep)
bash -c "tail -n +1 -f '$LOG/mission.log' | grep --line-buffered -E 'mission_node ready|\\[Run |bin tag '" &
TAIL_PID=$!
GROUPS_+=("$TAIL_PID")

if [[ "${NO_START:-0}" != "1" ]]; then
  sleep 3
  ros2 topic pub --once -w 1 /mission/start std_msgs/msg/String "{data: '시작'}" >/dev/null
  echo "[real_mission] /mission/start 전송 완료! (Ctrl+C 누르면 즉시 비상정지 및 전체 종료)"
else
  echo "[real_mission] NO_START=1: 스택 대기 중. 시작하려면 다른 터미널에서:"
  echo "  ros2 topic pub --once /mission/start std_msgs/msg/String \"{data: '시작'}\""
fi

wait -n "${CORE[@]}"
echo "[real_mission] 핵심 노드 중 하나가 종료되었습니다 ($LOG 확인)"
