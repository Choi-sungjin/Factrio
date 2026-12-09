#!/usr/bin/env bash
# 브링업(br)이 켜진 PA18에 두뇌 미션 노드가 보는 인지 보조 노드만 더 띄운다. 브링업은 다시 시작하지 않고,
# 바퀴·팔 명령은 내지 않는다.
#   rgbd_relay_node → /rgbd/frame            (손목 D435 컬러 JPEG + 정렬 깊이 PNG + 내부값, 5 Hz)
#   body_cam_node   → /body_cam/image_raw/compressed, /body_cam/camera_info  (차체 Pi 카메라, AprilTag 수거함)
#
#   bash ~/factrio_brain_ws/brain_perception.sh          # 없는 것만 띄움
#   bash ~/factrio_brain_ws/brain_perception.sh status   # 노드·토픽 주파수·깊이 상태
#   bash ~/factrio_brain_ws/brain_perception.sh stop     # 이 스크립트가 띄운 것만 끔
# 깊이 스트림이 죽으면 rgbd_relay_node는 아무것도 내지 않는다(컬러·깊이 시각 맞춤). 그때 미션 노드는
# 손목 RGB(/camera/color/image_raw) + TF 바닥 광선 교차 폴백으로 쓰레기를 찾는다.
# ROS setup 스크립트는 미정의 변수를 쓰므로 set -u를 켜지 않는다
FACTRIO_ROOT="${FACTRIO_ROOT:-$HOME/Factrio}"
LOG_DIR="${BRAIN_LOG_DIR:-$HOME/factrio_brain_ws/logs}"
RGBD_RATE="${RGBD_RATE:-5.0}"
# shellcheck disable=SC1091
source "$FACTRIO_ROOT/scripts/ros_env.sh"          # lyrical + CycloneDDS, ROS_DOMAIN_ID=18(브링업과 같음)
mkdir -p "$LOG_DIR"
LAUNCH_RE='ros2[[:space:]]+launch[[:space:]]+(turtlebot3_manipulation_bringup|factrio_bringup)[[:space:]]+robot[.]launch[.]py'   # 12-08: factrio_bringup도(예전 것만 찾아 body_cam_node를 안 켰다)

running() { pgrep -u "$UID" -f "lib/factrio_perception/$1( |$)" >/dev/null; }

start_one() {
  local name=$1; shift
  if running "$name"; then echo "$name: 이미 실행 중이라 그대로 둠"; return 0; fi
  if [[ ! -x "$FACTRIO_ROOT/ros2_ws/install/factrio_perception/lib/factrio_perception/$name" ]]; then
    echo "$name: 실행 파일 없음($FACTRIO_ROOT/ros2_ws/install/factrio_perception). factrio_perception을 먼저 빌드해야 함" >&2
    return 1
  fi
  nohup setsid ros2 run factrio_perception "$name" --ros-args "$@" >"$LOG_DIR/$name.log" 2>&1 </dev/null &
  echo $! >"$LOG_DIR/$name.pid"
  echo "$name: 시작(pid $!, 기록 $LOG_DIR/$name.log)"
}

hz() { timeout 6 ros2 topic hz "$1" 2>/dev/null | awk '/average rate/ {r=$3} END {print (r ? r " Hz" : "없음")}'; }

case "${1:-start}" in
  stop)
    for name in rgbd_relay_node body_cam_node; do
      if [[ -f "$LOG_DIR/$name.pid" ]]; then
        pid=$(cat "$LOG_DIR/$name.pid")
        kill -INT -- "-$pid" 2>/dev/null && echo "$name: 끔(pid $pid)" || echo "$name: 이미 꺼짐"
        rm -f "$LOG_DIR/$name.pid"
      fi
    done
    ;;
  status)
    pgrep -u "$UID" -f "$LAUNCH_RE" >/dev/null && echo "브링업: 켜짐" || echo "브링업: 꺼짐"
    for name in rgbd_relay_node body_cam_node; do running "$name" && echo "$name: 실행 중" || echo "$name: 꺼짐"; done
    echo "/camera/color/image_raw: $(hz /camera/color/image_raw)"
    echo "/camera/aligned_depth_to_color/image_raw: $(hz /camera/aligned_depth_to_color/image_raw)"
    echo "/rgbd/frame: $(hz /rgbd/frame)"
    echo "/body_cam/image_raw/compressed: $(hz /body_cam/image_raw/compressed)"
    echo "/scan: $(hz /scan)   /odom: $(hz /odom)"
    ;;
  start|*)
    if ! pgrep -u "$UID" -f "$LAUNCH_RE" >/dev/null; then
      echo "브링업이 꺼져 있어요. 먼저 br로 켜 주세요(이 스크립트는 브링업을 켜지 않음)." >&2
      exit 1
    fi
    start_one rgbd_relay_node -p "rate_hz:=$RGBD_RATE"
    start_one body_cam_node
    sleep 6
    for name in rgbd_relay_node body_cam_node; do
      running "$name" || { echo "$name: 시작 직후 꺼짐 — 기록:" >&2; tail -5 "$LOG_DIR/$name.log" >&2; }
    done
    echo "확인: bash $0 status"
    ;;
esac
