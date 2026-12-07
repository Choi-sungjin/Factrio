#!/bin/bash
set -eo pipefail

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
if [[ -n "${MAC_PEER}" ]]; then
  echo "${MAC_PEER}" > /tmp/astra_mac_peer.txt
fi
if [[ -f /home/pi/waffle_mpx/write_fastdds_peers.py ]]; then
  if [[ -z "${PI_V4}" ]] && { [[ "${MAC_PEER}" == *:* ]] || [[ -z "$(ip -4 route get "${MAC_PEER:-10.2.150.91}" 2>/dev/null)" ]]; }; then
    PREFIX=""
    PI_SRC=""
    if [[ "${MAC_PEER}" == *:* ]]; then
      PREFIX="$(cut -d: -f1-4 <<< "${MAC_PEER}"):"
      PI_SRC=$(ip -6 route get "${MAC_PEER}" 2>/dev/null | sed -n 's/.* src \([^ ]*\).*/\1/p' | head -n1 || true)
    fi
    PI_V6=($(ip -6 addr show dev wlan0 scope global 2>/dev/null | awk -v p="${PREFIX}" -v s="${PI_SRC}" '/inet6 2/ && !/deprecated/ {split($2,a,"/"); if (p=="" || index(a[1], p)==1) {if (a[1]==s) first=a[1]; else rest[++n]=a[1]}} END {if (first!="") print first; for (i=1;i<=n;i++) print rest[i]}'))
    PI_LOCAL=("${PI_V6[@]:0:2}")
    python3 /home/pi/waffle_mpx/write_fastdds_peers.py --local "${PI_LOCAL[@]}" --peers "${MAC_PEER}" "${PI_LOCAL[@]}"
  else
    PI_IP="${PI_V4:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
    PI_IP="${PI_IP:-10.2.150.218}"
    python3 /home/pi/waffle_mpx/write_fastdds_peers.py --local "${PI_IP}" --peers "${PI_IP}" "${MAC_PEER:-10.2.150.91}"
  fi
  export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"
fi

set +u
source /opt/ros/lyrical/setup.bash
source ~/waffle_mpx/install/setup.bash
set -u

PGID_FILE="/tmp/real_pi_bringup.pgid"

echo "[stop_pi_bringup] Moving arm to safe pre-shutdown park pose [0.00, -1.98, 1.48, 0.68]..."
if timeout 5 ros2 control list_controllers 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep -q "arm_controller.*active"; then
  python3 /home/pi/waffle_mpx/pi_arm_park.py || echo "[stop_pi_bringup] Warning: pi_arm_park.py exited non-zero"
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
echo "[stop_pi_bringup] Bringup stopped safely."
