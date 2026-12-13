#!/usr/bin/env bash
# 대화형 Isaac 경기장: 창을 띄우고 메시지를 기다린다. 다른 터미널에서 robot_chat.py로 말한다.
# 사용: sim/arena_chat/chat_arena.sh [--seed N] [--headless] [그 밖의 _mission_episode.py 인자]
#   BRAIN=qwen(기본, 증류한 생각하는 두뇌) | gpt(GPT-6.2 Sol, 사진을 보는 VLM) | rule(낱말 규칙)
#   BRAIN_FAST=1 이면 Qwen 두뇌가 생각 없이 행동만(빠름)
#   어댑터·로봇 모델 경로: PLANNER, BRAIN_CKPT, P3_DIR 환경 변수(기본값은 아래)
#  - 로봇: 프로젝트 3 URDF(손목 D435·Pi 카메라), 1세트 경기장
#  - 쓰레기: 무작위 배치(벽 비용), 크기·형상 변화, 30%는 누워 있음 / 동적 상자 70×210×210 mm(10 s마다 25%, 30~90 s 뒤 사라짐)
#  - 분리수거 판단: 경기장 크기·누움을 배운 Qwen 계획기
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# 이미 대화형 경기장이 떠 있으면 하나 더 띄우지 않는다(GPU 8 GB에 Isaac 두 개 + Qwen 두 개는 안 들어가 둘 다 멈춤)
if pgrep -f "[_]mission_episode.py.*--chat" >/dev/null; then
  echo "이미 대화형 경기장이 떠 있어요. 대화 창만 여세요: python3 $HERE/robot_chat.py"
  echo "다시 띄우려면 먼저 끄세요: pkill -f _mission_episode.py"
  exit 1
fi
NAME=${NAME:-chat-$(date +%m%d-%H%M%S)}
RUNS=${RUNS:-$HOME/waffle_mpx/learning_runs}
OUT=$RUNS/arena-chat/$NAME
mkdir -p "$OUT"
if [ -f ~/.config/openai.env ]; then set -a; . ~/.config/openai.env; set +a; fi
P3_DIR=${P3_DIR:-$HOME/waffle_mpx/simulation/project3}
DIST=${DIST:-$RUNS/trash-compare/distill}
PLANNER=${PLANNER:-$DIST/student-planner-arena/adapter}
BRAIN_CKPT=${BRAIN_CKPT:-$DIST/brain/student-brain-v2/adapter}
BRAIN=${BRAIN:-qwen}
EXTRA=()
if [ "$BRAIN" = qwen ]; then EXTRA+=(--brain-ckpt "$BRAIN_CKPT"); fi
if [ "${BRAIN_FAST:-0}" = 1 ]; then EXTRA+=(--brain-fast); fi
EP="$REPO/sim/launch/_mission_episode.py"
if [ ! -f "$EP" ] || [ "$EP" -ot "$REPO/sim/launch/run_isaac_arena.py" ] || [ "$EP" -ot "$HERE/make_mission.py" ]; then
  python3 "$HERE/make_mission.py" "$REPO/sim/launch/run_isaac_arena.py" "$EP" || exit 1
fi
cd "$REPO" || exit 1
echo "기록 폴더: $OUT"
echo "대화 창: python3 $HERE/robot_chat.py"
DISPLAY=${DISPLAY:-:1} OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="${PYTHONPATH:-}:/usr/lib/python3/dist-packages" \
  ${ISAAC_PY:-$HOME/pa-course/IsaacLab-6.1/.venv/bin/python} "$EP" --no-ros \
  --urdf "$P3_DIR/waffle.urdf" --robot-usd "$P3_DIR/waffle.usda" --layout single --random-layout --seed 7 --real-sizes \
  --mission-out "$OUT" --mission-planner qwen --planner-ckpt "$PLANNER" --chat --brain "$BRAIN" "${EXTRA[@]}" "$@" > "$OUT/run.log" 2>&1
echo "exit $?" >> "$OUT/run.log"
