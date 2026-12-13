#!/usr/bin/env bash
# 경기장 미션 한 번 실행(대화 없이). 사용: sim/arena_chat/run_arena.sh 이름 [미션 인자...]
#   P3=1 이면 프로젝트 3 URDF·USD(P3_DIR) 사용. 결과: $RUNS/이름/(run.log, decisions.jsonl, summary.json, frames/)
NAME=$1; shift
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RUNS=${RUNS:-$HOME/waffle_mpx/learning_runs}
OUT=$RUNS/$NAME
mkdir -p "$OUT"
EXTRA=()
P3_DIR=${P3_DIR:-$HOME/waffle_mpx/simulation/project3}
if [ "${P3:-0}" = 1 ]; then EXTRA=(--urdf "$P3_DIR/waffle.urdf" --robot-usd "$P3_DIR/waffle.usda"); fi
EP="$REPO/sim/launch/_mission_episode.py"
if [ ! -f "$EP" ] || [ "$EP" -ot "$REPO/sim/launch/run_isaac_arena.py" ] || [ "$EP" -ot "$HERE/make_mission.py" ]; then
  python3 "$HERE/make_mission.py" "$REPO/sim/launch/run_isaac_arena.py" "$EP" || exit 1
fi
cd "$REPO" || exit 1
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="${PYTHONPATH:-}:/usr/lib/python3/dist-packages" \
  ${ISAAC_PY:-$HOME/pa-course/IsaacLab-6.1/.venv/bin/python} "$EP" --no-ros --layout single "${EXTRA[@]}" --mission-out "$OUT" "$@" > "$OUT/run.log" 2>&1
echo "exit $?" >> "$OUT/run.log"
grep -a "\[mission\]" "$OUT/run.log" | tail -25
