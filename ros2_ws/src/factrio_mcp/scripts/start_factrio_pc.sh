#!/bin/bash
set -eo pipefail

DOMAIN_ID="${ASTRA_REAL_ROS_DOMAIN_ID:-42}"
CONTAINER="${ASTRA_SIM_CONTAINER:-astrav2-experiment}"
BIN_MODE="${ASTRA_BIN_MODE:-place_first}"
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-mode)
      BIN_MODE="${2:-place_first}"
      shift 2
      ;;
    --bin-mode=*)
      BIN_MODE="${1#*=}"
      shift
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done
case "${BIN_MODE}" in
  throw_first|place_first|auto) ;;
  *)
    echo "[start_factrio_pc] WARN: invalid BIN_MODE='${BIN_MODE}' (use throw_first|place_first|auto); defaulting to place_first" >&2
    BIN_MODE="place_first"
    ;;
esac
PI_HOST="${ASTRA_PI_HOST:-pa03.local}"
PI_IP="${ASTRA_PI_IP:-}"
if [[ -n "${PI_IP}" ]] && ! ping -c 1 -W 1 "${PI_IP}" >/dev/null 2>&1; then
  echo "[start_factrio_pc] WARN: ASTRA_PI_IP=${PI_IP} unreachable; resolving ${PI_HOST} instead." >&2
  PI_IP=""
fi
if [[ -z "${PI_IP}" ]]; then
  PI_IP="$(getent ahostsv4 "${PI_HOST}" 2>/dev/null | awk '{print $1; exit}')"
fi
if [[ -z "${PI_IP}" ]]; then
  echo "[start_factrio_pc] ERROR: cannot resolve ${PI_HOST}. Set ASTRA_PI_IP=<ip>." >&2
  exit 1
fi
LAPTOP_IP="${ASTRA_LAPTOP_IP:-$(ip -4 route get "${PI_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')}"
if [[ -z "${LAPTOP_IP}" ]]; then
  LAPTOP_IP="$(hostname -I | awk '{print $1}')"
fi
echo "[start_factrio_pc] DOMAIN_ID=${DOMAIN_ID} LAPTOP_IP=${LAPTOP_IP} PI_IP=${PI_IP} BIN_MODE=${BIN_MODE}" >&2

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "${PKG_DIR}/../.." && pwd)"

# 1. Generate FastDDS unicast peer XML inside container
docker exec "${CONTAINER}" bash -c "python3 /astra/astra_console/write_fastdds_peers.py --local ${LAPTOP_IP} --peers ${LAPTOP_IP} ${PI_IP}"

# 2. Launch unified PC ROS 2 stack (factrio_pc.launch.py: rtsp_client + isaac_ros_apriltag + Nav2 + foxglove_bridge)
if ! docker exec "${CONTAINER}" pgrep -f "factrio_pc.launch.py" >/dev/null 2>&1; then
  echo "[start_factrio_pc] Launching ros2 launch factrio_mcp factrio_pc.launch.py pi_ip:=${PI_IP}" >&2
  docker exec -d \
    -e ROS_DOMAIN_ID="${DOMAIN_ID}" \
    -e ROS_LOCALHOST_ONLY=0 \
    -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
    -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml \
    "${CONTAINER}" bash -lc \
    "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; exec ros2 launch factrio_mcp factrio_pc.launch.py pi_ip:=${PI_IP} enable_nav2:=${FACTRIO_ENABLE_NAV2:-true} enable_apriltag:=${FACTRIO_ENABLE_APRILTAG:-true} enable_foxglove:=${FACTRIO_ENABLE_FOXGLOVE:-true} >/tmp/factrio_pc_launch.log 2>&1"
fi

# 3. Start Codex autonomous console with factrio_mcp server + config/AGENTS.md
cd "${PKG_DIR}/config"
exec "${HOME}/.local/bin/codex" \
  -C "${PKG_DIR}/config" \
  -s danger-full-access \
  -m "${ASTRA_REAL_MODEL:-gpt-6.2-sol}" \
  -c "model_reasoning_effort=\"${ASTRA_REAL_REASONING:-medium}\"" \
  -c "service_tier=\"${ASTRA_REAL_SERVICE_TIER:-ultrafast}\"" \
  -c "model_auto_compact_token_limit=${ASTRA_AUTO_COMPACT_TOKENS:-35000}" \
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
  "${PASS_ARGS[@]}"
