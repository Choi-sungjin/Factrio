#!/usr/bin/env bash
# Starts hardware bringup on the robot's Raspberry Pi over SSH from your PC terminal.
# Remembers your `<user@robot_ip>` target in ~/.config/factrio/robot_ssh.conf after the first run,
# forwards your shell's ROS_DOMAIN_ID automatically, and uses `ssh -t` so Ctrl+C cleanly shuts down
# ros2 launch on the robot without leaving orphan serial/controller processes.
#
# Usage:
#   sbr <user@robot_ip>        # First time (saves target automatically)
#   sbr                        # Subsequent runs
#   sbr --home-false           # Optional: pass extra robot.launch.py args (e.g. home:=false)
set -euo pipefail

CONF_FILE="${HOME}/.config/factrio/robot_ssh.conf"

if [[ -z "${ROS_DOMAIN_ID:-}" ]]; then
  echo "오류: 현재 PC 터미널에 ROS_DOMAIN_ID가 설정되어 있지 않습니다. (예: export ROS_DOMAIN_ID=58)" >&2
  exit 1
fi

TARGET="${ROBOT_SSH:-}"
RESTART=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --restart|-r)
      RESTART=1
      shift
      ;;
    *@*)
      TARGET="$1"
      shift
      ;;
    *:=*)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    *)
      if [[ -z "${TARGET}" && "$1" != -* ]]; then
        TARGET="$1"
      else
        EXTRA_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

if [[ -z "${TARGET}" && -f "${CONF_FILE}" ]]; then
  TARGET="$(cat "${CONF_FILE}")"
fi
TARGET="${TARGET:-jje5976@tb3jje.local}"
if [[ "${TARGET}" == *@tb3jje ]]; then
  TARGET="${TARGET}.local"
fi

if [[ -z "${TARGET}" ]]; then
  echo "사용법: sbr <라즈베리파이_계정@IP_또는_호스트명> [추가 launch 인자...]" >&2
  echo "  예시: sbr ubuntu@10.2.150.84" >&2
  echo "  (한 번 입력하면 ~/.config/factrio/robot_ssh.conf 에 기억되어 다음부터는 'sbr'만 치면 됩니다)" >&2
  exit 1
fi

mkdir -p "$(dirname "${CONF_FILE}")"
printf '%s\n' "${TARGET}" > "${CONF_FILE}"

HOST_ONLY="${TARGET#*@}"
RPI_IPV4="$(getent ahostsv4 "${HOST_ONLY}" 2>/dev/null | awk '$1 ~ /^[0-9]+\./ {print $1; exit}' || true)"
PC_PEER=""
if [[ -n "${RPI_IPV4}" ]]; then
  PC_PEER="$(ip -4 route get "${RPI_IPV4}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' || true)"
fi
PC_PEER="${PC_PEER:-10.2.150.128}"

echo "=================================================================="
echo " SSH 원격 로봇 브링업 연결: ${TARGET} (ROS_DOMAIN_ID=${ROS_DOMAIN_ID}, PC_PEER=${PC_PEER})"
echo " 종료하려면 이 창에서 Ctrl+C 를 한 번 누르고 'System stopped'까지 기다리세요."
echo "=================================================================="

exec ssh -t "${TARGET}" "ROS_DOMAIN_ID='${ROS_DOMAIN_ID}' PC_PEER='${PC_PEER}' bash -lc '
  set -e
  launch_pat=\"^([^[:space:]]*/)?python3([.][0-9]+)?[[:space:]]+[^[:space:]]*/ros2[[:space:]]+launch[[:space:]]+(turtlebot3_manipulation_bringup|factrio_bringup)[[:space:]]+robot[.]launch[.]py\"
  if pgrep -u \"\$UID\" -f \"\${launch_pat}\" >/dev/null; then
    if [[ \"${RESTART}\" == \"1\" ]]; then
      echo \"[재시작] 기존 로봇 브링업 종료 신호(SIGINT) 전송 중...\"
      pkill -INT -u \"\$UID\" -f \"\${launch_pat}\" || true
      for _ in {1..30}; do
        pgrep -u \"\$UID\" -f \"\${launch_pat}\" >/dev/null || break
        sleep 0.5
      done
      pkill -TERM -u \"\$UID\" -f \"^(/usr/bin/python3[[:space:]]+)?/opt/ros/lyrical/lib/(controller_manager|realsense2_camera)/|^/home/[^[:space:]]*/(single_coin_d4_node|approach_controller_node)\" 2>/dev/null || true
      sleep 1.0
    else
      echo \"[알림] 로봇에서 이미 robot.launch.py 브링업이 실행 중입니다! (PID: \$(pgrep -u \"\$UID\" -f \"\${launch_pat}\" | tr \"\\n\" \" \"))\"
      if grep -q \"Not connected manipulator\" ~/.ros/log/latest/launch.log 2>/dev/null; then
        echo \"[오류 감지] 현재 떠 있는 브링업에서 [Not connected manipulator] (팔 모터 미연결/전원 꺼짐) 오류가 발생했습니다!\"
        echo \"  -> 1) OpenCR 보드의 DYNAMIXEL 전원 스위치(SW2) ON 및 팔 케이블 연결 확인\"
        echo \"  -> 2) OpenCR RESET 버튼을 한 번 누르고 3초 대기 후: sbr --restart\"
        exit 1
      fi
      echo \"새 URDF/네트워크 설정으로 다시 띄우려면: sbr --restart\"
      exit 0
    fi
  fi
  set +u
  source \"\$HOME/waffle_mpx/src/tools/lyrical_env.bash\"
  set -u
  python3 - <<\"PY\"
import struct, sys
from dynamixel_sdk import PortHandler, PacketHandler

port = PortHandler(\"/dev/ttyACM0\")
pkt = PacketHandler(2.0)
if not port.openPort() or not port.setBaudRate(1000000):
    print(\"[오류] /dev/ttyACM0 (OpenCR) 포트를 열 수 없습니다. USB 케이블을 확인하세요.\", file=sys.stderr)
    sys.exit(1)
data, res, _ = pkt.readTxRx(port, 200, 0, 250)
port.closePort()
if res != 0 or len(data) < 244:
    print(\"[오류] OpenCR 보드 응답 없음. OpenCR 전원 및 RESET 버튼을 확인하세요.\", file=sys.stderr)
    sys.exit(1)
b = bytes(data)
uptime_s = struct.unpack_from(\"<I\", b, 10)[0] / 1000.0
conn_manip = b[16]
batt_v = struct.unpack_from(\"<i\", b, 42)[0] / 100.0
batt_pct = struct.unpack_from(\"<i\", b, 46)[0] / 100.0
conn_wheels = b[148]
if conn_manip == 0 or conn_wheels == 0:
    w_str = \"연결됨(OK)\" if conn_wheels else \"미연결(FAIL)\"
    m_str = \"연결됨(OK)\" if conn_manip else \"미연결(FAIL)\"
    print(\"==================================================================\", file=sys.stderr)
    print(\"[하드웨어 오류] OpenCR 모터 연결 확인 실패 -> 브링업 중단!\", file=sys.stderr)
    print(f\"  - 배터리 전압      : {batt_v:.2f} V ({batt_pct:.1f}%)\", file=sys.stderr)
    print(f\"  - 바퀴 모터(ID 1,2): {w_str}\", file=sys.stderr)
    print(f\"  - 팔 모터(ID 11~15): {m_str}\", file=sys.stderr)
    print(f\"  - OpenCR 가동시간  : {uptime_s:.1f}초 (리셋되면 0초부터 다시 시작함)\", file=sys.stderr)
    print(\"------------------------------------------------------------------\", file=sys.stderr)
    if uptime_s > 60.0:
        print(\"  [원인 1] OpenCR 보드가 아직 한 번도 리셋되지 않았습니다!\", file=sys.stderr)
        print(\"    -> OpenCR 마이크로USB 단자 바로 옆의 [RESET] 버튼을 누르세요 (PUSH SW1/2 아님).\", file=sys.stderr)
    print(\"  [원인 2] 리셋 후에도 계속 미연결이면 팔 3핀 케이블 중 하나가 빠진 상태입니다:\", file=sys.stderr)
    print(\"    -> OpenCR <-> J1 <-> J2 <-> J3 <-> J4 <-> 그리퍼(ID 15) 커넥터를 꾹 눌러 확인하세요.\", file=sys.stderr)
    print(\"==================================================================\", file=sys.stderr)
    sys.exit(2)
print(f\"[OpenCR 정상] 배터리 {batt_v:.2f}V ({batt_pct:.1f}%) | 바퀴=OK | 팔(ID 11~15)=OK | 가동 {uptime_s:.1f}s\")
PY
  export ROS_DOMAIN_ID=\"${ROS_DOMAIN_ID}\"
  export ROS_AUTOMATIC_DISCOVERY_RANGE=\"LOCALHOST\"
  export ROS_STATIC_PEERS=\"\${SSH_CLIENT%% *}\"
  [[ -n \"\${ROS_STATIC_PEERS}\" ]] || export ROS_STATIC_PEERS=\"${PC_PEER}\"
  if [[ -f \"\$HOME/Factrio/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml\" ]]; then
    export FASTDDS_DEFAULT_PROFILES_FILE=\"\$HOME/Factrio/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml\"
  fi
  echo \"[RPi] 로봇 하드웨어 브링업 시작 (HOST=\$(hostname), ROS_DOMAIN_ID=\${ROS_DOMAIN_ID}, ROS_STATIC_PEERS=\${ROS_STATIC_PEERS}, FASTDDS=\${FASTDDS_DEFAULT_PROFILES_FILE:-none})\"
  # Factrio bringup only (gyro base controller + approach_controller + rgbd relay).
  FACTRIO_INSTALL=\"\$HOME/Factrio/ros2_ws/install\"
  if [[ ! -f \"\${FACTRIO_INSTALL}/factrio_bringup/share/factrio_bringup/launch/robot.launch.py\" || ! -d \"\${FACTRIO_INSTALL}/factrio_base_controller\" ]]; then
    echo \"[오류] 로봇에 factrio_bringup / factrio_base_controller 가 빌드되어 있지 않습니다.\" >&2
    echo \"  PC: rsync -av ros2_ws/src/factrio_{base_controller,bringup,navigation,perception,interfaces} <robot>:~/Factrio/ros2_ws/src/\" >&2
    echo \"  로봇: cd ~/Factrio/ros2_ws && colcon build --packages-select factrio_interfaces factrio_base_controller factrio_navigation factrio_perception factrio_bringup\" >&2
    exit 1
  fi
  set +u
  source \"\${FACTRIO_INSTALL}/local_setup.bash\"
  set -u
  exec ros2 launch factrio_bringup robot.launch.py \
    mode:=hardware opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 \
    color_profile:=424,240,15 depth_profile:=424,240,15 sigterm_timeout:=30 ${EXTRA_ARGS[*]:-}
'"
