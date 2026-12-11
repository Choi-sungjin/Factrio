#!/bin/bash
set -eo pipefail

DOMAIN_ID="${ASTRA_REAL_ROS_DOMAIN_ID:-42}"
CONTAINER="${ASTRA_SIM_CONTAINER:-astrav2-experiment}"
BIN_MODE="${ASTRA_BIN_MODE:-place_first}"
PI_HOST="${ASTRA_PI_HOST:-pa03.local}"
PI_IP="${ASTRA_PI_IP:-}"

if [[ -n "${PI_IP}" ]] && ! ping -c 1 -W 1 "${PI_IP}" >/dev/null 2>&1; then
  PI_IP=""
fi
if [[ -z "${PI_IP}" ]]; then
  PI_IP="$(getent ahostsv4 "${PI_HOST}" 2>/dev/null | awk '{print $1; exit}')"
fi
if [[ -z "${PI_IP}" ]]; then
  echo "[start_mission_agent] ERROR: cannot resolve ${PI_HOST}. Set ASTRA_PI_IP=<ip>." >&2
  exit 1
fi
LAPTOP_IP="${ASTRA_LAPTOP_IP:-$(ip -4 route get "${PI_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')}"
LAPTOP_IP="${LAPTOP_IP:-$(hostname -I | awk '{print $1}')}"

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[start_mission_agent] DOMAIN_ID=${DOMAIN_ID} LAPTOP_IP=${LAPTOP_IP} PI_IP=${PI_IP} BIN_MODE=${BIN_MODE}" >&2

# 1. Generate FastDDS unicast peer XML inside container
docker exec "${CONTAINER}" bash -c "python3 /astra/ros2_ws/src/factrio_console/factrio_console/write_fastdds_peers.py --local ${LAPTOP_IP} --peers ${LAPTOP_IP} ${PI_IP}"

# 2. Ensure unified PC ROS 2 stack (Nav2 + AMCL + Foxglove) is running with FastDDS XML
if ! docker exec "${CONTAINER}" pgrep -f "factrio_pc.launch.py" >/dev/null 2>&1; then
  echo "[start_mission_agent] Launching factrio_pc.launch.py pi_ip:=${PI_IP}" >&2
  docker exec -d \
    -e ROS_DOMAIN_ID="${DOMAIN_ID}" \
    -e ROS_LOCALHOST_ONLY=0 \
    -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
    -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml \
    "${CONTAINER}" bash -lc \
    "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; exec ros2 launch factrio_mcp factrio_pc.launch.py pi_ip:=${PI_IP} enable_nav2:=${FACTRIO_ENABLE_NAV2:-true} enable_apriltag:=${FACTRIO_ENABLE_APRILTAG:-true} enable_foxglove:=${FACTRIO_ENABLE_FOXGLOVE:-true} >/tmp/factrio_pc.log 2>&1"
  sleep 4
fi

# 3. Launch Direct OpenAI Responses API Agent (sliding-window images, zero Codex CLI prompt overhead)
export ASTRA_LOCAL_DOCKER=1
export ASTRA_WALL_TIME=1
export ASTRA_SIM_CONTAINER="${CONTAINER}"
export ASTRA_SIM_ROS_DOMAIN_ID="${DOMAIN_ID}"
export ASTRA_ROS_LOCALHOST_ONLY=0
export ASTRA_FASTDDS_FILE="/tmp/astra_fastdds_peers.xml"
export ASTRA_BIN_MODE="${BIN_MODE}"

exec /usr/bin/python3 -u "${PKG_DIR}/factrio_mcp/mission_agent.py" "$@"
