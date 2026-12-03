#!/usr/bin/env bash
# 경기장 미션 한 번 실행(대화 없이). 사용: sim/arena_chat/run_arena.sh 이름 [미션 인자...]
#   ROBOT_DIR: 로봇 URDF·USD(기본 ~/waffle_mpx/simulation/factrio_dev = develop factrio_description, use_sim:=true)
#   결과: $RUNS/이름/(run.log, decisions.jsonl, summary.json, frames/)
NAME=$1; shift
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RUNS=${RUNS:-$HOME/waffle_mpx/learning_runs}
OUT=$RUNS/$NAME
mkdir -p "$OUT"
ROBOT_DIR=${ROBOT_DIR:-$HOME/waffle_mpx/simulation/factrio_dev}
EP="$REPO/sim/launch/_mission_episode.py"
if [ ! -f "$EP" ] || [ "$EP" -ot "$REPO/sim/launch/run_isaac_arena.py" ] || [ "$EP" -ot "$HERE/make_mission.py" ]; then
  python3 "$HERE/make_mission.py" "$REPO/sim/launch/run_isaac_arena.py" "$EP" || exit 1
fi
cd "$REPO" || exit 1
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="${PYTHONPATH:-}:/usr/lib/python3/dist-packages" \
  ${ISAAC_PY:-$HOME/pa-course/IsaacLab-6.1/.venv/bin/python} "$EP" --no-ros --layout single \
  --urdf "$ROBOT_DIR/factrio.urdf" --robot-usd "$ROBOT_DIR/waffle.usda" --mission-out "$OUT" "$@" > "$OUT/run.log" 2>&1
echo "exit $?" >> "$OUT/run.log"
grep -a "\[mission\]" "$OUT/run.log" | tail -25
