#!/bin/bash
set -eo pipefail

# Unified Raspberry Pi helper:
#   pi.sh start [--foreground | <laptop_ip>]
#   pi.sh stop
#   pi.sh build
#   pi.sh chrony [laptop_ip]

CMD="${1:-start}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
PGID_FILE="/tmp/factrio_pi_bringup.pgid"
LOG_FILE="${HOME}/robot_bringup.log"

source_ws() {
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
}

case "${CMD}" in
  build)
    set +u
    source /opt/ros/lyrical/setup.bash
    set -u
    cd "${WS_DIR}"
    colcon build --symlink-install --packages-select \
      dynamixel_sdk \
      coin_d4_driver \
      topic_based_ros2_control \
      factrio_camera \
      factrio_estop \
      turtlebot3_manipulation_description \
      turtlebot3_manipulation_hardware \
      turtlebot3_manipulation_bringup \
      factrio_interfaces \
      factrio_bringup
    ;;

  chrony)
    LAPTOP_IP="${1:-10.2.170.77}"
    sudo apt-get update && sudo apt-get install -y chrony
    sudo systemctl disable --now systemd-timesyncd 2>/dev/null || true
    sudo tee /etc/chrony/chrony.conf >/dev/null <<EOF
server time.apple.com iburst
server ${LAPTOP_IP} iburst prefer
driftfile /var/lib/chrony/chrony.drift
makestep 1.0 -1
rtcsync
EOF
    sudo systemctl enable --now chrony
    sudo systemctl restart chrony
    sleep 2
    chronyc sources -v
    ;;

  stop)
    source_ws
    export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"
    if timeout 5 ros2 control list_controllers 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep -q "arm_controller.*active"; then
      ros2 run factrio_bringup pi_arm_park || true
    fi
    if [[ -f "${PGID_FILE}" ]]; then
      PGID="$(cat "${PGID_FILE}")"
      if [[ -n "${PGID}" ]] && kill -0 "-${PGID}" 2>/dev/null; then
        kill -INT "-${PGID}" || true
        for _ in $(seq 1 20); do
          kill -0 "-${PGID}" 2>/dev/null || break
          sleep 0.25
        done
        kill -TERM "-${PGID}" 2>/dev/null || true
      fi
      rm -f "${PGID_FILE}"
    fi
    pkill -f "factrio_bringup.*pi\.launch\.py" 2>/dev/null || true
    pkill -f "[l]idar_estop" 2>/dev/null || true
    pkill -f "[p]i_lidar_estop" 2>/dev/null || true
    pkill -f "[d]435_bridge" 2>/dev/null || true
    pkill -f "[p]i_d435_bridge_node" 2>/dev/null || true
    pkill -f "[r]os2_cam_compress" 2>/dev/null || true
    pkill -f "[p]i_cam_bridge" 2>/dev/null || true
    echo "[pi.sh] Bringup stopped safely."
    ;;

  start)
    source_ws
    PI_IP=$(ip -4 -o addr show dev wlan0 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}')
    PI_IP="${PI_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
    EXTRA_PEER=""
    if [[ -n "${1:-}" && "${1:-}" != --* ]]; then
      EXTRA_PEER="${1}"
    fi
    LAPTOP_PEER=$(avahi-resolve -n -4 laptop.local 2>/dev/null | awk '{print $2}' || true)
    SSH_PEER=$(awk '{print $1}' <<< "${SSH_CLIENT:-}" | sed 's/^::ffff://')
    PEERS=("${PI_IP}")
    for cand in "${EXTRA_PEER}" "${LAPTOP_PEER}" "${SSH_PEER}"; do
      if [[ -n "${cand}" && "${cand}" != *:* ]]; then
        PEERS+=("${cand}")
      fi
    done
    ros2 run factrio_bringup write_fastdds_peers --local "${PI_IP}" --peers "${PEERS[@]}"
    export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"

    pkill -f ros2-daemon 2>/dev/null || true
    setsid ros2 launch factrio_bringup pi.launch.py \
      opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 enable_estop:=true \
      > "${LOG_FILE}" 2>&1 < /dev/null &
    LAUNCH_PID=$!
    echo "${LAUNCH_PID}" > "${PGID_FILE}"

    echo "[pi.sh] Launched pi.launch.py PGID=${LAUNCH_PID} (log: ${LOG_FILE}). Waiting for controllers..."
    READY=0
    for _ in $(seq 1 40); do
      if ros2 control list_controllers 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | grep -q "arm_controller.*active"; then
        READY=1
        break
      fi
      sleep 0.5
    done
    if [[ "${READY}" -ne 1 ]]; then
      echo "[pi.sh] Timed out waiting for arm_controller. Check ${LOG_FILE}" >&2
      exit 1
    fi
    ros2 control list_controllers
    ros2 run factrio_bringup pi_arm_unpark
    if [[ "${1:-}" == "--foreground" ]]; then
      trap '"${BASH_SOURCE[0]}" stop || true; exit 0' INT TERM
      wait "${LAUNCH_PID}"
    fi
    ;;

  *)
    echo "Usage: $0 {start|stop|build|chrony}" >&2
    exit 1
    ;;
esac
