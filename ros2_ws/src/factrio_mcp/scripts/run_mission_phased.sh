#!/usr/bin/env bash
# 4-Phase Session-Split Autonomous Recycling Mission Runner
# Breaks O(N^2) single-session token growth by resetting Codex history between phases
# while preserving /tmp/factrio_bin_memory.json, /tmp/factrio_item_memory.json, and start pose.
#
# Usage:
#   ./run_mission_phased.sh [--model gpt-6.2-sol|gpt-6.1-terra] [--bin-mode place_first|throw_first]
set -euo pipefail

DOMAIN_ID="${ASTRA_REAL_ROS_DOMAIN_ID:-42}"
CONTAINER="${ASTRA_SIM_CONTAINER:-astrav2-experiment}"
PI_IP="${ASTRA_PI_IP:-10.2.170.81}"
MODEL="${ASTRA_REAL_MODEL:-gpt-6.1-terra}"
REASONING="${ASTRA_REAL_REASONING:-medium}"
SERVICE_TIER="${ASTRA_REAL_SERVICE_TIER:-ultrafast}"
COMPACT_LIMIT="${ASTRA_AUTO_COMPACT_TOKENS:-35000}"
BIN_MODE="${ASTRA_BIN_MODE:-place_first}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --reasoning) REASONING="$2"; shift 2 ;;
    --tier) SERVICE_TIER="$2"; shift 2 ;;
    --bin-mode) BIN_MODE="$2"; shift 2 ;;
    --pi-ip) PI_IP="$2"; shift 2 ;;
    *) shift ;;
  esac
done

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="/tmp/phased_mission_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"

echo "[phased] MODEL=${MODEL} TIER=${SERVICE_TIER} COMPACT=${COMPACT_LIMIT} BIN_MODE=${BIN_MODE} LOGS=${LOG_DIR}"

# Clear previous mission item/bin caches so this run starts fresh
docker exec "${CONTAINER}" rm -f /tmp/factrio_bin_memory.json /tmp/factrio_item_memory.json || true

# Record exact initial map pose before Phase 1 so Phase 4 can return to it cleanly
START_POSE_JSON="$(docker exec \
  -e ROS_DOMAIN_ID="${DOMAIN_ID}" \
  -e ROS_LOCALHOST_ONLY=0 \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml \
  "${CONTAINER}" bash -lc 'source /opt/ros/lyrical/setup.bash && python3 - << "PY"
import json, math, time, rclpy
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
rclpy.init()
n = rclpy.create_node("capture_start_pose")
buf = Buffer(); TransformListener(buf, n)
t0 = time.monotonic()
pose = {"x": 0.0, "y": 0.0, "yaw": 0.0}
while time.monotonic() - t0 < 5.0:
    rclpy.spin_once(n, timeout_sec=0.1)
    try:
        tf = buf.lookup_transform("map", "base_footprint", Time())
        q = tf.transform.rotation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        pose = {"x": round(tf.transform.translation.x, 3), "y": round(tf.transform.translation.y, 3), "yaw": round(yaw, 3)}
        break
    except Exception:
        pass
print(json.dumps(pose))
PY' 2>/dev/null | tail -n 1)"

echo "[phased] Recorded start pose: ${START_POSE_JSON}"
echo "${START_POSE_JSON}" > "${LOG_DIR}/start_pose.json"

run_phase() {
  local phase_name="$1"
  local prompt="$2"
  echo "============================================================"
  echo "[phased] Starting ${phase_name} ($(date +%H:%M:%S))"
  echo "============================================================"
  pkill -f "[f]actrio_mcp/mcp_server.py" || true
  docker exec "${CONTAINER}" pkill -f "[f]actrio_mcp/session_node.py" || true
  sleep 0.5

  local tier_args=()
  if [[ "${MODEL}" == "gpt-6.2-sol" ]]; then
    tier_args=(-c "service_tier=\"${SERVICE_TIER}\"")
  fi

  cd "${PKG_DIR}/config"
  "${HOME}/.local/bin/codex" exec \
    -C "${PKG_DIR}/config" \
    -s danger-full-access \
    --skip-git-repo-check \
    -m "${MODEL}" \
    -c "model_reasoning_effort=\"${REASONING}\"" \
    "${tier_args[@]}" \
    -c "model_auto_compact_token_limit=${COMPACT_LIMIT}" \
    -c 'features.shell_tool=true' \
    -c 'mcp_servers.astra_robot.command="/usr/bin/python3"' \
    -c "mcp_servers.astra_robot.args=[\"${PKG_DIR}/factrio_mcp/mcp_server.py\"]" \
    -c 'mcp_servers.astra_robot.env.ASTRA_LOCAL_DOCKER="1"' \
    -c 'mcp_servers.astra_robot.env.ASTRA_WALL_TIME="1"' \
    -c "mcp_servers.astra_robot.env.ASTRA_SIM_CONTAINER=\"${CONTAINER}\"" \
    -c "mcp_servers.astra_robot.env.ASTRA_SIM_ROS_DOMAIN_ID=\"${DOMAIN_ID}\"" \
    -c 'mcp_servers.astra_robot.env.ASTRA_ROS_LOCALHOST_ONLY="0"' \
    -c 'mcp_servers.astra_robot.env.ASTRA_FASTDDS_FILE="/tmp/astra_fastdds_peers.xml"' \
    -c "mcp_servers.astra_robot.env.ASTRA_BIN_MODE=\"${BIN_MODE}\"" \
    -c 'mcp_servers.astra_robot.startup_timeout_sec=30' \
    -c 'mcp_servers.astra_robot.tool_timeout_sec=300' \
    -c 'mcp_servers.astra_robot.default_tools_approval_mode="approve"' \
    - <<< "${prompt}" 2>&1 | tee "${LOG_DIR}/${phase_name}.log"
}

run_phase "phase1_scan" \
"1단계 탐색만 수행하고 바로 종료해.
1) observe()로 상태를 확인하고 scan_panorama()로 2단 360도 파노라마를 촬영해 수거함(30=can, 31=pet, 32=paper)과 쓰레기 후보 방향을 파악해.
2) 쓰레기 후보 방향에 inspect_bearing(yaw_deg, include_near=true)로 정밀 촬영·코스트맵 등록을 완료하고, 보이는 물체들은 measure_pixel(u, v, label='can'|'pet'|'paper')로 좌표를 저장해.
3) 수거나 주행은 하지 말고, 파악된 물체와 수거함 좌표를 요약하고 즉시 종료해."

run_phase "phase2_can" \
"2단계 캔(can) 수거 및 태그 30 수거함 투입만 수행하고 바로 종료해.
1) observe()로 state.known_items와 state.known_bins를 확인해 캔(can) 1개를 찾아 접근해.
2) 앞 범퍼 기준 최대 3cm 여유(r<=0.275m, 목표 r~0.23m)까지 근접하고 누운 경우 장축 정렬 후 grasp_at으로 집어.
3) 태그 30(can) 수거함에 투입한 뒤 move_robot(distance=-0.24, speed=0.10, arm_preset='stow')로 후진·팔 접기 완료하고 즉시 종료해."

run_phase "phase3_paper" \
"3단계 종이팩(paper) 수거 및 태그 32 수거함 투입만 수행하고 바로 종료해.
1) observe()로 state.known_items와 state.known_bins를 확인해 종이팩(paper) 1개를 찾아 접근해.
2) 앞 범퍼 기준 최대 3cm 여유(r<=0.275m, 목표 r~0.23m)까지 근접하고 장축 정렬 후 grasp_at으로 집어.
3) 태그 32(paper) 수거함에 투입한 뒤 move_robot(distance=-0.24, speed=0.10, arm_preset='stow')로 후진·팔 접기 완료하고 즉시 종료해."

run_phase "phase4_pet_and_return" \
"4단계 페트병(pet) 수거 및 태그 31 수거함 투입 후 시작 위치로 복귀해.
1) observe()로 state.known_items와 state.known_bins를 확인해 페트병(pet) 1개를 찾아 접근해.
2) 앞 범퍼 기준 최대 3cm 여유(r<=0.275m, 목표 r~0.23m, 서 있는 병은 수평 pitch=0.25~0.35 rad)까지 저속(speed=0.08, stop_dist=0.185) 근접해 grasp_at으로 집어.
3) 태그 31(pet) 수거함에 투입한 뒤 move_robot(distance=-0.24, speed=0.10, arm_preset='stow')로 후진·팔 접기해.
4) 마지막으로 시작 위치 ${START_POSE_JSON} (map 프레임)으로 navigate_to 복귀한 뒤 stop()하고 최종 완료 보고해."

echo "[phased] ALL 4 PHASES COMPLETE! Logs in ${LOG_DIR}"
