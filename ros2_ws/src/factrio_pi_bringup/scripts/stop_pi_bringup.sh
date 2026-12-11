#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WS_DIR="$(cd "${PKG_DIR}/../.." && pwd)"

set +u
source /opt/ros/lyrical/setup.bash
if [[ -n "${PI_WS_SETUP:-}" && -f "${PI_WS_SETUP}" ]]; then
  source "${PI_WS_SETUP}"
elif [[ -f "${WS_DIR}/install/setup.bash" ]]; then
  source "${WS_DIR}/install/setup.bash"
elif [[ -f "${HOME}/waffle_mpx/install/setup.bash" ]]; then
  source "${HOME}/waffle_mpx/install/setup.bash"
fi
set -u

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-SUBNET}"
unset ROS_STATIC_PEERS
export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"

PGID_FILE="/tmp/real_pi_bringup.pgid"

echo "[stop_pi_bringup] Moving arm to safe pre-shutdown park pose [0.00, -1.98, 1.48, 0.68]..."
if timeout 5 ros2 control list_controllers 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep -q "arm_controller.*active"; then
  ros2 run factrio_pi_bringup pi_arm_park || echo "[stop_pi_bringup] Warning: pi_arm_park exited non-zero"
else
  echo "[stop_pi_bringup] arm_controller not active; skipping park trajectory."
fi

if [[ -f "${PGID_FILE}" ]]; then
  PGID="$(cat "${PGID_FILE}")"
  if [[ -n "${PGID}" ]] && kill -0 "-${PGID}" 2>/dev/null; then
    echo "[stop_pi_bringup] Sending SIGINT to bringup process group -${PGID}..."
    kill -INT "-${PGID}" || true
    for _ in $(seq 1 20); do
      kill -0 "-${PGID}" 2>/dev/null || break
      sleep 0.25
    done
    kill -TERM "-${PGID}" 2>/dev/null || true
  fi
  rm -f "${PGID_FILE}"
fi

for pid in $(pgrep -f "real_pi_bringup\.launch\.py" || true); do
  kill -INT "${pid}" 2>/dev/null || true
done
pkill -f "[p]i_lidar_estop" || true
pkill -f "[f]actrio_d435_bridge_node" || true
pkill -f "[p]i_d435_bridge_node" || true
pkill -f "[r]os2_cam_compress" || true
pkill -f "[p]i_cam_bridge" || true
echo "[stop_pi_bringup] Bringup stopped safely."
