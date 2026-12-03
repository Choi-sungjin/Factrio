#!/usr/bin/env bash
# 대화형 Isaac 경기장: 창을 띄우고 메시지를 기다린다. 다른 터미널에서 robot_chat.py로 말한다(한 번에 하려면 go.sh).
# 사용: sim/arena_chat/chat_arena.sh [--seed N] [--headless] [그 밖의 _mission_episode.py 인자]
#   BRAIN=qwen(기본, 증류한 생각하는 두뇌) | gpt(GPT-6.2 Sol, 사진을 보는 VLM) | rule(낱말 규칙)
#   BRAIN_FAST=1 이면 Qwen 두뇌가 생각 없이 행동만(빠름)
#   어댑터·로봇 모델 경로: PLANNER, BRAIN_CKPT, ROBOT_DIR 환경 변수(기본값은 아래)
#   QWEN_REMOTE=사용자@호스트 와 QWEN_REMOTE_DIR·QWEN_REMOTE_PLANNER·QWEN_REMOTE_BRAIN 이 있으면 Qwen 작업자를 그 PC GPU에서 돌린다
#  - 로봇: develop factrio_description URDF(손목 D435·뒤집힌 Pi 카메라, use_sim:=true), 1세트 경기장
#  - 도면 배치: 수거함 3칸은 동쪽 벽(시뮬 북쪽 벽)에 고정, 어느 태그가 어디인지는 매번 무작위(AprilTag로 읽음)
#  - 쓰레기: 도면 수거 1·2·3 자리 ±15 cm에 무작위 배정, 실물 스캔 소품, 50%는 누워 있음
#  - 동적 상자 70×205×205 mm: 미션마다 한 번 경로 앞에, 20초 보이고 60초 사라짐을 반복 / 라이다 코스트맵(본 상자는 20초 기억)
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
ROBOT_DIR=${ROBOT_DIR:-$HOME/waffle_mpx/simulation/factrio_dev}   # factrio.urdf, waffle.usda (make_p3_usd.py로 변환)
DIST=${DIST:-$RUNS/trash-compare/distill}
PLANNER=${PLANNER:-$DIST/student-planner-arena/adapter}
BRAIN_CKPT=${BRAIN_CKPT:-$DIST/brain/student-brain-v5/adapter}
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
  --urdf "$ROBOT_DIR/factrio.urdf" --robot-usd "$ROBOT_DIR/waffle.usda" --layout single --random-layout --seed 7 --real-sizes \
  --mission-out "$OUT" --mission-planner qwen --planner-ckpt "$PLANNER" --chat --brain "$BRAIN" "${EXTRA[@]}" "$@" > "$OUT/run.log" 2>&1
echo "exit $?" >> "$OUT/run.log"
