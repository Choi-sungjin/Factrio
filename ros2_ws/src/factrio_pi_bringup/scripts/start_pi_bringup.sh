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

PI_V4=$(ip -4 -o addr show dev wlan0 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}')
MAC_PEER=$(awk '{print $1}' <<< "${SSH_CLIENT:-}" | sed 's/^::ffff://')
if [[ -z "${MAC_PEER}" ]] || { [[ -n "${PI_V4}" ]] && [[ "${MAC_PEER}" == *:* ]]; }; then
  V4_PEER=$(ss -Htn state established '( sport = :22 )' 2>/dev/null | awk '$5 ~ /^[0-9]+\./ || $5 ~ /ffff:/ {print $5; exit}' | sed 's/^\[//; s/\]:[0-9]*$//; s/:[0-9]*$//; s/^::ffff://')
  if [[ -n "${V4_PEER}" ]]; then
    MAC_PEER="${V4_PEER}"
  elif [[ -z "${MAC_PEER}" ]]; then
    MAC_PEER=$(ss -Htn state established '( sport = :22 )' 2>/dev/null | awk '$5 !~ /fe80:/ {print $5; exit}' | sed 's/^\[//; s/\]:[0-9]*$//; s/:[0-9]*$//; s/^::ffff://')
  fi
fi
if [[ -z "${MAC_PEER}" && -f /tmp/astra_mac_peer.txt ]]; then
  CACHED_PEER="$(cat /tmp/astra_mac_peer.txt)"
  if [[ -z "${PI_V4}" ]] || [[ "${CACHED_PEER}" != *:* ]]; then
    MAC_PEER="${CACHED_PEER}"
  fi
fi
if [[ -n "${PI_V4}" && "${MAC_PEER}" == *:* ]]; then
  MAC_PEER=""
fi
if [[ -n "${MAC_PEER}" ]]; then
  echo "${MAC_PEER}" > /tmp/astra_mac_peer.txt
fi

if [[ -z "${PI_V4}" ]] && { [[ "${MAC_PEER}" == *:* ]] || [[ -z "$(ip -4 route get "${MAC_PEER:-10.2.150.91}" 2>/dev/null)" ]]; }; then
  PREFIX=""
  PI_SRC=""
  if [[ "${MAC_PEER}" == *:* ]]; then
    PREFIX="$(cut -d: -f1-4 <<< "${MAC_PEER}"):"
    PI_SRC=$(ip -6 route get "${MAC_PEER}" 2>/dev/null | sed -n 's/.* src \([^ ]*\).*/\1/p' | head -n1 || true)
  fi
  PI_V6=($(ip -6 addr show dev wlan0 scope global 2>/dev/null | awk -v p="${PREFIX}" -v s="${PI_SRC}" '/inet6 2/ && !/deprecated/ {split($2,a,"/"); if (p=="" || index(a[1], p)==1) {if (a[1]==s) first=a[1]; else rest[++n]=a[1]}} END {if (first!="") print first; for (i=1;i<=n;i++) print rest[i]}'))
  PI_LOCAL=("${PI_V6[@]:0:2}")
  ros2 run factrio_pi_bringup write_fastdds_peers --local "${PI_LOCAL[@]}" --peers "${MAC_PEER}" "${PI_LOCAL[@]}"
else
  PI_IP="${PI_V4:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
  PI_IP="${PI_IP:-10.2.150.218}"
  EXTRA_PEER=""
  if [[ -n "${1:-}" && "${1:-}" != --* ]]; then
    EXTRA_PEER="${1}"
  fi
  LAPTOP_PEER=$(avahi-resolve -n -4 laptop.local 2>/dev/null | awk '{print $2}' || true)
  PEERS=("${PI_IP}")
  for cand in "${EXTRA_PEER}" "${LAPTOP_PEER}" "${MAC_PEER}" "10.2.150.100"; do
    if [[ -n "${cand}" && "${cand}" != *:* ]]; then
      PEERS+=("${cand}")
    fi
  done
  ros2 run factrio_pi_bringup write_fastdds_peers --local "${PI_IP}" --peers "${PEERS[@]}"
fi
export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"

pkill -f ros2-daemon 2>/dev/null || true

PGID_FILE="/tmp/real_pi_bringup.pgid"
LOG_FILE="${HOME}/robot_bringup.log"

cleanup_and_stop() {
  echo "[start_pi_bringup] Caught shutdown signal; parking arm before stopping bringup..."
  "${SCRIPT_DIR}/stop_pi_bringup.sh" || true
  exit 0
}

setsid ros2 launch factrio_pi_bringup real_pi_bringup.launch.py \
  opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 > "${LOG_FILE}" 2>&1 < /dev/null &
LAUNCH_PID=$!
echo "${LAUNCH_PID}" > "${PGID_FILE}"

# Start Pi-local 50 Hz LiDAR e-stop guard immediately (never skip even if controller wait times out)
pkill -f "[p]i_lidar_estop" || true
setsid ros2 run factrio_pi_bringup pi_lidar_estop > /tmp/pi_lidar_estop.log 2>&1 < /dev/null &

echo "[start_pi_bringup] Launched bringup PGID=${LAUNCH_PID} (log: ${LOG_FILE}). Waiting for controllers..."
READY=0
for _ in $(seq 1 40); do
  if ros2 control list_controllers 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep -q "arm_controller.*active"; then
    READY=1
    break
  fi
  sleep 0.5
done

if [[ "${READY}" -ne 1 ]]; then
  echo "[start_pi_bringup] Timed out waiting for arm_controller. Check ${LOG_FILE}" >&2
  exit 1
fi

ros2 control list_controllers
ros2 run factrio_pi_bringup pi_arm_unpark

if [[ "${1:-}" == "--foreground" ]]; then
  trap cleanup_and_stop INT TERM
  echo "[start_pi_bringup] Running in foreground. Press Ctrl+C to safely park arm & stop bringup."
  wait "${LAUNCH_PID}"
fi
