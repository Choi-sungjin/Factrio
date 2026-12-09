#!/usr/bin/env bash
# Factrio Foxglove Studio + ROS 2 Bridge + Wi-Fi-safe Camera/Nav2/Mission Viz Relay
#
# Usage:
#   bash scripts/foxglove.sh                      # Real robot (respects ROS_DOMAIN_ID or scripts/network.env)
#   bash scripts/foxglove.sh --sim                # Isaac Sim (domain 43 by default, use_sim_time:=true)
#   bash scripts/foxglove.sh --bag <bag_path>     # Replay recorded bag with 3D URDF + wrist RGB-D unpacked
#   bash scripts/foxglove.sh --no-gui             # Bridge + relay only (for Mac mini / browser ws://<PC_IP>:8765)
#   bash scripts/foxglove.sh --install            # Install/repair Foxglove Bridge & Desktop in ~/.local (no sudo)
#
# First-time layout import in Foxglove:
#   Top bar -> Layout menu -> "Import from file..." -> tools/foxglove/factrio_mission_layout.json
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

MODE="real"          # real | sim | bag
BAG_PATH=""
PORT="${FOXGLOVE_PORT:-8765}"
OPEN_GUI=1
MAX_FPS=""
ALLOW_RAW_CAM=0
INSTALL_ONLY=0

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  cat <<EOF

Options:
  --sim               Isaac Sim mode (ROS_DOMAIN_ID=\${ROS_DOMAIN_ID:-43}, LOCALHOST, use_sim_time=true)
  --bag <path>        Replay a recorded ROS 2 bag directory or .mcap on isolated domain 96
  --port <port>       WebSocket port for foxglove_bridge (default: 8765)
  --fps <hz>          Max camera visualization FPS (default: 3.0 real Wi-Fi, 5.0 sim/bag)
  --no-gui            Do not open Foxglove Desktop window (connect remotely to ws://<PC_IP>:<port>)
  --allow-raw-cam     Do NOT block /camera/* and /pi_cam/* (ONLY for wired/localhost bench debug!)
  --install           Download & unpack Foxglove Bridge + Foxglove Desktop into ~/.local (no sudo)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sim) MODE="sim"; shift ;;
    --bag) MODE="bag"; BAG_PATH="${2:-}"; shift 2 ;;
    --port) PORT="${2:-8765}"; shift 2 ;;
    --fps) MAX_FPS="${2:-}"; shift 2 ;;
    --no-gui|--headless) OPEN_GUI=0; shift ;;
    --allow-raw-cam) ALLOW_RAW_CAM=1; shift ;;
    --install) INSTALL_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[foxglove] 알 수 없는 옵션: $1" >&2; usage >&2; exit 2 ;;
  esac
done

install_user_space_foxglove() {
  local fg_ros_root="$HOME/.local/opt/foxglove_ros"
  local fg_app_root="$HOME/.local/opt/foxglove_studio"
  mkdir -p "$HOME/.local/bin" "$HOME/.local/share/applications" "$HOME/.local/share/icons"

  if [[ ! -f "/opt/ros/lyrical/share/foxglove_bridge/launch/foxglove_bridge_launch.xml" && \
        ! -f "$fg_ros_root/opt/ros/lyrical/share/foxglove_bridge/launch/foxglove_bridge_launch.xml" ]]; then
    echo "[foxglove] ros-lyrical-foxglove-bridge 사용자 영역 설치 중 ($fg_ros_root)..."
    local tmp_debs
    tmp_debs="$(mktemp -d)"
    (
      cd "$tmp_debs"
      apt-get download ros-lyrical-foxglove-bridge ros-lyrical-foxglove-msgs ros-lyrical-rosx-introspection
      mkdir -p "$fg_ros_root"
      for deb in *.deb; do dpkg-deb -x "$deb" "$fg_ros_root"; done
    )
    rm -rf "$tmp_debs"
  fi

  if ! command -v foxglove-studio >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/foxglove-studio" ]]; then
    echo "[foxglove] Foxglove Desktop 다운로드 및 설치 중 ($fg_app_root)..."
    local tmp_app
    tmp_app="$(mktemp -d)"
    curl -fL "https://get.foxglove.dev/desktop/latest/foxglove-studio-latest-linux-amd64.deb" \
      -o "$tmp_app/foxglove-studio.deb"
    mkdir -p "$fg_app_root"
    dpkg-deb -x "$tmp_app/foxglove-studio.deb" "$fg_app_root"
    rm -rf "$tmp_app"

    cat <<'WRAP' > "$HOME/.local/bin/foxglove-studio"
#!/usr/bin/env bash
exec "$HOME/.local/opt/foxglove_studio/opt/Foxglove/foxglove-studio" --no-sandbox "$@"
WRAP
    chmod +x "$HOME/.local/bin/foxglove-studio"
    ln -sf "$HOME/.local/bin/foxglove-studio" "$HOME/.local/bin/foxglove"
    cp -r "$fg_app_root/usr/share/icons/"* "$HOME/.local/share/icons/" 2>/dev/null || true
    if [[ -f "$fg_app_root/usr/share/applications/foxglove-studio.desktop" ]]; then
      sed "s|/opt/Foxglove/foxglove-studio|$HOME/.local/bin/foxglove-studio|g" \
        "$fg_app_root/usr/share/applications/foxglove-studio.desktop" \
        > "$HOME/.local/share/applications/foxglove-studio.desktop"
    fi
  fi
}

install_user_space_foxglove
if [[ "$INSTALL_ONLY" == "1" ]]; then
  echo "[foxglove] 설치 완료!"
  exit 0
fi

# Configure ROS 2 environment per mode
export PATH="$HOME/.local/bin:$PATH"
SHELL_DOMAIN="${ROS_DOMAIN_ID:-}"

set +u
if [[ "$MODE" == "sim" ]]; then
  source /opt/ros/lyrical/setup.bash
  [[ -f "$HOME/waffle_mpx/src/tools/lyrical_env.bash" ]] && source "$HOME/waffle_mpx/src/tools/lyrical_env.bash" >/dev/null 2>&1 || true
  [[ -f "$ROOT/ros2_ws/install/setup.bash" ]] && source "$ROOT/ros2_ws/install/setup.bash"
  export ROS_DOMAIN_ID="${SHELL_DOMAIN:-43}"
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  unset ROS_STATIC_PEERS FASTDDS_DEFAULT_PROFILES_FILE
  USE_SIM_TIME="true"
  MAX_FPS="${MAX_FPS:-5.0}"
elif [[ "$MODE" == "bag" ]]; then
  if [[ -z "$BAG_PATH" || ! -e "$BAG_PATH" ]]; then
    echo "[foxglove] 오류: 유효한 bag 경로를 지정하세요 (--bag <dir_or_mcap>)." >&2
    exit 1
  fi
  source /opt/ros/lyrical/setup.bash
  [[ -f "$ROOT/ros2_ws/install/setup.bash" ]] && source "$ROOT/ros2_ws/install/setup.bash"
  export ROS_DOMAIN_ID="${SHELL_DOMAIN:-96}"
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  unset ROS_STATIC_PEERS FASTDDS_DEFAULT_PROFILES_FILE
  USE_SIM_TIME="true"
  MAX_FPS="${MAX_FPS:-5.0}"
else
  source "$ROOT/scripts/ros_env.sh"
  if [[ -f "$ROOT/scripts/shortcuts.bash" ]]; then
    source "$ROOT/scripts/shortcuts.bash"
    _factrio_setup_ros_env
  fi
  USE_SIM_TIME="false"
  MAX_FPS="${MAX_FPS:-3.0}"
fi
set -u

# Overlay user-space foxglove_bridge if not installed system-wide in /opt/ros/lyrical
FG_USER_PREFIX="$HOME/.local/opt/foxglove_ros/opt/ros/lyrical"
if [[ ! -f "/opt/ros/lyrical/share/foxglove_bridge/launch/foxglove_bridge_launch.xml" && \
      -d "$FG_USER_PREFIX" ]]; then
  export AMENT_PREFIX_PATH="$FG_USER_PREFIX:${AMENT_PREFIX_PATH:-}"
  export LD_LIBRARY_PATH="$FG_USER_PREFIX/lib:$FG_USER_PREFIX/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$FG_USER_PREFIX/lib/python3.12/site-packages:${PYTHONPATH:-}"
fi

# Block raw RealSense (/camera/*) & on-demand RPi front cam (/pi_cam/*) to protect Wi-Fi DDS & RPi CPU
if [[ "$ALLOW_RAW_CAM" == "1" ]]; then
  TOPIC_WHITELIST="['.*']"
else
  TOPIC_WHITELIST="['^(?!/(camera|pi_cam|pi_camera)/).*']"
fi

LAYOUT_PATH="$ROOT/tools/foxglove/factrio_mission_layout.json"
PC_IP_ADDR="$(hostname -I 2>/dev/null | awk '{print $1}' || echo localhost)"

echo "=================================================================="
echo " [Factrio Foxglove] 카메라 + Nav2 + 3D 로봇 + 미션 통합 뷰어"
echo "  - Mode            : $MODE (ROS_DOMAIN_ID=$ROS_DOMAIN_ID, use_sim_time=$USE_SIM_TIME)"
[[ -n "${ROS_STATIC_PEERS:-}" ]] && echo "  - Robot Peer      : $ROS_STATIC_PEERS (Wi-Fi 보호: /camera/*, /pi_cam/* 차단)"
[[ "$MODE" == "bag" ]] && echo "  - Bag Path        : $BAG_PATH"
echo "  - WebSocket URL   : ws://localhost:$PORT  (원격/Mac 접속: ws://${PC_IP_ADDR}:$PORT)"
echo "  - 추천 레이아웃   : $LAYOUT_PATH"
echo "                      (Foxglove 상단 Layout -> Import from file... 에서 선택)"
echo "=================================================================="

PIDS=()
cleanup() {
  trap - EXIT INT TERM
  echo ""
  echo "[foxglove] 브리지 및 릴레이 종료 중..."
  for pid in "${PIDS[@]}"; do
    kill -INT "$pid" 2>/dev/null || true
  done
  sleep 1
  for pid in "${PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# 1. Start PC-side Wi-Fi-safe RGB-D / Bin Markers / Trail / URDF fallback relay
python3 "$ROOT/tools/foxglove_viz_relay.py" --max-fps "$MAX_FPS" \
  --ros-args -p "use_sim_time:=$USE_SIM_TIME" &
PIDS+=($!)

# 2. Start foxglove_bridge (disable remote parameter/service polling so RPi Wi-Fi & single-threaded Nav2 stay 100% responsive!)
ros2 launch foxglove_bridge foxglove_bridge_launch.xml \
  "port:=$PORT" \
  "use_sim_time:=$USE_SIM_TIME" \
  "capabilities:=[clientPublish,assets]" \
  "topic_whitelist:=$TOPIC_WHITELIST" \
  "param_whitelist:=['(?!)']" \
  "service_whitelist:=['(?!)']" \
  "send_buffer_limit:=33554432" &
PIDS+=($!)

# 3. Optional bag playback
if [[ "$MODE" == "bag" ]]; then
  sleep 1.5
  echo "[foxglove] ros2 bag play 시작 (--clock 100 --loop)..."
  ros2 bag play "$BAG_PATH" --clock 100 --loop &
  PIDS+=($!)
fi

# Wait briefly for WebSocket port to start listening, then open Foxglove Desktop
if [[ "$OPEN_GUI" == "1" && -n "${DISPLAY:-}" ]]; then
  for _ in $(seq 1 20); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', int('$PORT')), 0.2); s.close()" 2>/dev/null; then
      break
    fi
    sleep 0.25
  done
  if command -v foxglove-studio >/dev/null 2>&1; then
    if ! pgrep -u "$UID" -f "foxglove-studio" >/dev/null 2>&1; then
      nohup foxglove-studio "foxglove://open?ds=foxglove-websocket&ds.url=ws://localhost:${PORT}" \
        >/dev/null 2>&1 &
    else
      echo "[foxglove] 기존 Foxglove 창이 열려 있어 중복 창을 띄우지 않습니다 (ws://localhost:${PORT} 자동 재연결)."
    fi
  fi
fi

wait -n "${PIDS[@]}"
