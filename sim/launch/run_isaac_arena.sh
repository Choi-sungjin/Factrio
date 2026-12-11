#!/usr/bin/env bash
# Launch Project 3 Arena in Isaac Sim 6.1/6.2 (+ ROS 2 Lyrical bridge).
# Auto-detects Isaac Sim Python across team machines so other teams can run directly.
#
# Examples:
#   ./sim/launch/run_isaac_arena.sh                           # 1-set single arena (default) + ROS bridge
#   ./sim/launch/run_isaac_arena.sh --layout quad             # 4-set quad map, Robot in Set 1 (SW)
#   ./sim/launch/run_isaac_arena.sh --layout quad --set 2     # Spawn in Set 2 (SE) of 4-set map
#   ./sim/launch/run_isaac_arena.sh --layout quad --all-sets --no-ros  # Preview 4 robots in all 4 sets
#   ./sim/launch/run_isaac_arena.sh --direct-cmd-vel          # Drive directly via /cmd_vel without ros2_control
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$SIM_DIR/.." && pwd)"
source "$ROOT/scripts/log_style.sh"

# Source ROS 2 Lyrical + optional waffle_mpx / Factrio workspaces
if [ -f "$HOME/waffle_mpx/src/tools/lyrical_env.bash" ]; then
  # shellcheck disable=SC1091
  source "$HOME/waffle_mpx/src/tools/lyrical_env.bash" >/dev/null 2>&1 || true
elif [ -f /opt/ros/lyrical/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/lyrical/setup.bash
fi
if [ -f "$SIM_DIR/../ros2_ws/install/local_setup.bash" ]; then
  # shellcheck disable=SC1091
  source "$SIM_DIR/../ros2_ws/install/local_setup.bash" >/dev/null 2>&1 || true
fi

# Isolate simulation DDS traffic from live hardware robots by default
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-43}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}/usr/lib/python3/dist-packages"

# Auto-detect Isaac Sim Python if ISAAC_PYTHON is not set
if [ -z "${ISAAC_PYTHON:-}" ]; then
  for cand in \
    "$HOME/env_isaacsim62/bin/python" \
    "$HOME/pa-course/.venv-isaacsim/bin/python" \
    "$HOME/isaacsim6_venv/bin/python" \
    "$HOME/pa-course/IsaacLab-6.2/.venv/bin/python" \
    "$HOME/pa-course/IsaacLab-6.1/.venv/bin/python" \
    "$HOME/IsaacLab/.venv/bin/python"; do
    if [ -x "$cand" ]; then
      ISAAC_PYTHON="$cand"
      break
    fi
  done
fi

if [ -z "${ISAAC_PYTHON:-}" ] || [ ! -x "$ISAAC_PYTHON" ]; then
  factrio_log 오류 Isaac "Isaac Sim Python을 찾지 못했습니다. ISAAC_PYTHON 경로를 설정하세요." >&2
  exit 1
fi

# Build USD worlds automatically if missing
if [ ! -f "$SIM_DIR/worlds/project3_arena_single.usd" ]; then
  "$ISAAC_PYTHON" "$SIM_DIR/tools/build_arena_map.py"
fi

factrio_log 시작 Isaac "시뮬레이터 시작 | ROS 도메인=$ROS_DOMAIN_ID"
exec "$ISAAC_PYTHON" "$HERE/run_isaac_arena.py" "$@"
