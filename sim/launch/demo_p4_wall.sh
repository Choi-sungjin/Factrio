#!/usr/bin/env bash
# Launch the V7 P4 Wall/Divider-Constrained Pick Demo in Isaac Sim 6.2 GUI (DISPLAY=:1).
# Runs all 3 wall-adjacent strategies live in PhysX and saves annotated snapshots to logs/p4_wall_demo/.
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$(cd "$HERE/.." && pwd)"

if [ -z "${ISAAC_PYTHON:-}" ]; then
  for cand in \
    "$HOME/env_isaacsim62/bin/python" \
    "$HOME/pa-course/.venv-isaacsim/bin/python" \
    "$HOME/isaacsim6_venv/bin/python" \
    "$HOME/pa-course/IsaacLab-6.2/.venv/bin/python"; do
    if [ -x "$cand" ]; then
      ISAAC_PYTHON="$cand"
      break
    fi
  done
fi

if [ -z "${ISAAC_PYTHON:-}" ] || [ ! -x "$ISAAC_PYTHON" ]; then
  echo "[ERROR] Isaac Sim Python not found." >&2
  exit 1
fi

export OMNI_KIT_ACCEPT_EULA=YES
export DISPLAY="${DISPLAY:-:1}"

echo "[demo_p4_wall] Launching Isaac Sim GUI on DISPLAY=$DISPLAY using $ISAAC_PYTHON ..."
exec "$ISAAC_PYTHON" "$SIM_DIR/tools/demo_p4_wall_isaac.py" "$@"
