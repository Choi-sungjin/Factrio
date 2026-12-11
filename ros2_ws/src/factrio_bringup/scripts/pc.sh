#!/bin/bash
set -eo pipefail

# Start off-board Laptop/PC ROS 2 stack (RTSP/decompress + AprilTag + Nav2 + Foxglove) inside Docker.
# Usage: pc.sh

DOMAIN_ID="${ASTRA_REAL_ROS_DOMAIN_ID:-42}"
CONTAINER="${ASTRA_SIM_CONTAINER:-astrav2-experiment}"
PI_HOST="${ASTRA_PI_HOST:-pa03.local}"
PI_IP="${ASTRA_PI_IP:-}"

if [[ -n "${PI_IP}" ]] && ! ping -c 1 -W 1 "${PI_IP}" >/dev/null 2>&1; then
  PI_IP=""
fi
if [[ -z "${PI_IP}" ]]; then
  PI_IP="$(getent ahostsv4 "${PI_HOST}" 2>/dev/null | awk '{print $1; exit}')"
fi
if [[ -z "${PI_IP}" ]]; then
  echo "[pc.sh] ERROR: cannot resolve ${PI_HOST}. Set ASTRA_PI_IP=<ip>." >&2
  exit 1
fi
LAPTOP_IP="${ASTRA_LAPTOP_IP:-$(ip -4 route get "${PI_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')}"
LAPTOP_IP="${LAPTOP_IP:-$(hostname -I | awk '{print $1}')}"

echo "[pc.sh] DOMAIN_ID=${DOMAIN_ID} LAPTOP_IP=${LAPTOP_IP} PI_IP=${PI_IP}" >&2

# 1. Generate FastDDS unicast peer XML via ROS 2 package
docker exec "${CONTAINER}" bash -lc \
  "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; ros2 run factrio_bringup write_fastdds_peers --local ${LAPTOP_IP} --peers ${LAPTOP_IP} ${PI_IP}"

# 2. Launch unified PC ROS 2 stack if not already running
if ! docker exec "${CONTAINER}" pgrep -f "factrio_bringup.*pc\.launch\.py" >/dev/null 2>&1; then
  echo "[pc.sh] Launching ros2 launch factrio_bringup pc.launch.py pi_ip:=${PI_IP}" >&2
  docker exec -d \
    -e ROS_DOMAIN_ID="${DOMAIN_ID}" \
    -e ROS_LOCALHOST_ONLY=0 \
    -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
    -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml \
    "${CONTAINER}" bash -lc \
    "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; exec ros2 launch factrio_bringup pc.launch.py pi_ip:=${PI_IP} enable_nav2:=${FACTRIO_ENABLE_NAV2:-true} enable_apriltag:=${FACTRIO_ENABLE_APRILTAG:-true} enable_foxglove:=${FACTRIO_ENABLE_FOXGLOVE:-true} >/tmp/factrio_pc.log 2>&1"
fi
