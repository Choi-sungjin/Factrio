#!/bin/bash
set -eo pipefail

DOMAIN_ID="${ASTRA_REAL_ROS_DOMAIN_ID:-42}"
PI_HOST="${ASTRA_PI_HOST:-pa03.local}"
PI_IP="${ASTRA_PI_IP:-$(getent ahostsv4 "${PI_HOST}" 2>/dev/null | awk '{print $1; exit}')}"
if [[ -z "${PI_IP}" ]]; then
  echo "[start_real_on_laptop] ERROR: cannot resolve ${PI_HOST}. Set ASTRA_PI_IP=<ip>." >&2
  exit 1
fi
LAPTOP_IP="${ASTRA_LAPTOP_IP:-$(ip -4 route get "${PI_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')}"
if [[ -z "${LAPTOP_IP}" ]]; then
  LAPTOP_IP="$(hostname -I | awk '{print $1}')"
fi
echo "[start_real_on_laptop] DOMAIN_ID=${DOMAIN_ID} LAPTOP_IP=${LAPTOP_IP} PI_IP=${PI_IP}" >&2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Generate FastDDS peer profile inside astrav2-experiment (/tmp/astra_fastdds_peers.xml)
docker exec astrav2-experiment bash -c "python3 /astra/astra_console/write_fastdds_peers.py --local ${LAPTOP_IP} --peers ${LAPTOP_IP} ${PI_IP}"

# Ensure astra_camera rtsp_client is connected to Pi's 640x480 RTSP server (port 8554)
docker exec astrav2-experiment bash -c "cat > /tmp/rtsp_client_real.yaml << EOF
/**:
  ros__parameters:
    d435_rgb_url: \"rtsp://${PI_IP}:8554/d435/rgb\"
    d435_depth_url: \"rtsp://${PI_IP}:8554/d435/depth\"
    pi_rgb_url: \"rtsp://${PI_IP}:8554/pi/rgb\"
    pi_depth_url: \"\"
    transport: \"tcp\"
    fps: 30
EOF"
if ! docker exec astrav2-experiment pgrep -x rtsp_client >/dev/null 2>&1; then
  docker exec -d -e ROS_DOMAIN_ID="${DOMAIN_ID}" -e ROS_LOCALHOST_ONLY=0 -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml astrav2-experiment bash -c "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; exec ros2 run astra_camera rtsp_client --ros-args --params-file /tmp/rtsp_client_real.yaml >/tmp/rtsp_client_real.log 2>&1"
fi

# Auto-start Isaac ROS GPU AprilTag detector (wrist D435 + 3rd-floor Pi camera)
START_APRILTAG="${ASTRA_START_APRILTAG:-1}"
APRILTAG_SIZE="${ASTRA_APRILTAG_SIZE:-0.06}"
if [[ "${START_APRILTAG}" == "1" ]] && ! docker exec astrav2-experiment pgrep -f "apriltag_container" >/dev/null 2>&1; then
  if docker exec astrav2-experiment bash -c "source /opt/ros/lyrical/setup.bash; [ -f /astra/install-exp/setup.bash ] && source /astra/install-exp/setup.bash; ros2 pkg prefix isaac_ros_apriltag >/dev/null 2>&1"; then
    echo "[start_real_on_laptop] Starting isaac_ros_apriltag (size=${APRILTAG_SIZE}m)" >&2
    docker exec -d -e ROS_DOMAIN_ID="${DOMAIN_ID}" -e ROS_LOCALHOST_ONLY=0 -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml astrav2-experiment bash -c "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; exec ros2 launch /astra/astra_console/isaac_apriltag.launch.py tag_size:=${APRILTAG_SIZE} use_sim_time:=false >/tmp/isaac_apriltag_real.log 2>&1"
  else
    echo "[start_real_on_laptop] WARN: isaac_ros_apriltag not installed in container; falling back to OpenCV detector." >&2
  fi
fi

# Auto-start Factrio Nav2 stack (map_server + AMCL + MPPI + collision_monitor + scan_range_filter + cmd_vel_hold)
START_NAV2="${ASTRA_START_NAV2:-1}"
NAV2_MAP="${ASTRA_NAV2_MAP:-/astra/ros2_ws/src/factrio_navigation/maps/project3_arena_real.yaml}"
if [[ "${START_NAV2}" == "1" ]] && ! docker exec astrav2-experiment pgrep -f "nav2_container" >/dev/null 2>&1; then
  if docker exec astrav2-experiment bash -c "source /opt/ros/lyrical/setup.bash; [ -f /astra/install-exp/setup.bash ] && source /astra/install-exp/setup.bash; ros2 pkg prefix factrio_navigation >/dev/null 2>&1"; then
    echo "[start_real_on_laptop] Starting factrio_navigation (map=${NAV2_MAP})" >&2
    docker exec -d -e ROS_DOMAIN_ID="${DOMAIN_ID}" -e ROS_LOCALHOST_ONLY=0 -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml astrav2-experiment bash -c "source /opt/ros/lyrical/setup.bash; source /astra/install-exp/setup.bash; exec ros2 launch factrio_navigation navigation.launch.xml map:=${NAV2_MAP} use_sim_time:=false >/tmp/nav2_real.log 2>&1"
  else
    echo "[start_real_on_laptop] WARN: factrio_navigation not built yet in container. Run astra_console/build_nav2_in_docker.sh first." >&2
  fi
fi

cd "${ROOT}/astra_console/sim"
exec "${HOME}/.local/bin/codex" \
  -C "${ROOT}/astra_console/sim" \
  -s danger-full-access \
  -m "${ASTRA_REAL_MODEL:-gpt-6-luna}" \
  -c "model_reasoning_effort=\"${ASTRA_REAL_REASONING:-low}\"" \
  -c 'features.shell_tool=true' \
  -c 'mcp_servers.astra_robot.command="/usr/bin/python3"' \
  -c "mcp_servers.astra_robot.args=[\"${ROOT}/astra_console/sim/free_mcp.py\"]" \
  -c 'mcp_servers.astra_robot.env.ASTRA_LOCAL_DOCKER="1"' \
  -c 'mcp_servers.astra_robot.env.ASTRA_WALL_TIME="1"' \
  -c 'mcp_servers.astra_robot.env.ASTRA_SIM_CONTAINER="astrav2-experiment"' \
  -c "mcp_servers.astra_robot.env.ASTRA_SIM_ROS_DOMAIN_ID=\"${DOMAIN_ID}\"" \
  -c 'mcp_servers.astra_robot.env.ASTRA_ROS_LOCALHOST_ONLY="0"' \
  -c 'mcp_servers.astra_robot.env.ASTRA_FASTDDS_FILE="/tmp/astra_fastdds_peers.xml"' \
  -c 'mcp_servers.astra_robot.startup_timeout_sec=30' \
  -c 'mcp_servers.astra_robot.tool_timeout_sec=300' \
  -c 'mcp_servers.astra_robot.default_tools_approval_mode="approve"' \
  "$@"
