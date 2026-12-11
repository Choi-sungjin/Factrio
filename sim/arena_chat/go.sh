#!/usr/bin/env bash
# go: 분리수거 미션을 한 줄로 — Isaac 경기장(도면 배치) + 생각하는 Qwen 두뇌 v5 + 대화 창
#
#   go                          경기장을 띄우고(이미 떠 있으면 그대로) 대화 창을 연다. 한국어로 말하고 Enter
#   go 분리수거해줘 [메시지 ...]   띄운 뒤 메시지를 차례로 보내고, 하나가 끝나야 다음을 보낸다
#   go --fast ...               빠른 모드(생각 없이 행동만, 더 빠름)
#   go --headless ...           창 없이(작업마다 2배속 영상이 기록 폴더 tasks/에 남음)
#   go --seed 11 --pick-drop-p .5 ...   그 밖의 미션 인자는 그대로 경기장에 넘긴다
#   go --local | --remote       Qwen 작업자(두뇌·계획기)를 이 PC / 원격 GPU(GO_REMOTE_HOST)에서 돌림
#                               기본은 자동: 원격에 v5 어댑터가 있고 GPU가 비어 있으면 원격, 아니면 이 PC
#   go chat                     떠 있는 경기장에 대화 창만 연다
#   go status                   떠 있는지, 기록 폴더, 마지막 상태
#   go stop                     경기장을 끈다
#
# 환경 변수: RUNS(기록 루트), DIST(어댑터 루트), BRAIN_CKPT, PLANNER, ROBOT_DIR, ISAAC_PY,
#           GO_REMOTE_HOST(기본 pasp1@pasp1.local, none이면 원격을 쓰지 않음), GO_REMOTE_DIR(기본 /home/pasp1/factrio_brain)
#           새 PC에서는 먼저 source mission/env.sh (mission/README.md)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
RUNS=${RUNS:-$HOME/waffle_mpx/learning_runs}
DIST=${DIST:-$RUNS/trash-compare/distill}
BRAIN_CKPT=${BRAIN_CKPT:-$DIST/brain/student-brain-v5/adapter}
PLANNER=${PLANNER:-$DIST/student-planner-arena/adapter}
RHOST=${GO_REMOTE_HOST:-pasp1@pasp1.local}
RDIR=${GO_REMOTE_DIR:-/home/pasp1/factrio_brain}
RBRAIN=$RDIR/runs/$(basename "$(dirname "$BRAIN_CKPT")")/adapter
RPLANNER=$RDIR/runs/$(basename "$(dirname "$PLANNER")")/adapter
CUR=$RUNS/arena-chat/.go_current
CHAT=(python3 "$HERE/robot_chat.py")
running() { pgrep -f "[_]mission_episode.py.*--chat" >/dev/null; }

CMD=run
case "${1:-}" in
  stop|status|chat) CMD=$1; shift ;;
  -h|--help|help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

case $CMD in
  stop)
    if running; then
      pkill -f "[_]mission_episode.py"
      for _ in $(seq 1 20); do running || break; sleep 1; done
      echo "경기장을 껐어요."
    else
      echo "떠 있는 경기장이 없어요."
    fi
    exit 0 ;;
  status)
    if running; then echo "경기장: 떠 있음"; else echo "경기장: 꺼져 있음"; fi
    if [ -f "$CUR" ]; then
      OUT=$(cat "$CUR"); echo "기록 폴더: $OUT"
      grep -a "\[chat\]\|\[mission\]" "$OUT/run.log" 2>/dev/null | tail -3
    fi
    exit 0 ;;
  chat)
    running || { echo "떠 있는 경기장이 없어요. 먼저 go 로 띄우세요."; exit 1; }
    exec "${CHAT[@]}" ;;
esac

# ---- 인자: go 자신의 옵션 / 경기장에 넘길 미션 인자 / 보낼 메시지 ----
FAST=0; WHERE=auto; PASS=(); MSGS=()
BOOL=" --headless --dyn-test --bin-random --no-bin-random --spots --no-spots --cost-order --no-cost-order --bin-shuffle --no-bin-shuffle --real-sizes "
while [ $# -gt 0 ]; do
  case "$1" in
    --fast) FAST=1 ;;
    --think) FAST=0 ;;
    --local) WHERE=local ;;
    --remote) WHERE=remote ;;
    --*=*) PASS+=("$1") ;;
    --*) if [[ "$BOOL" == *" $1 "* ]]; then PASS+=("$1"); else PASS+=("$1" "${2:-}"); shift; fi ;;
    *) MSGS+=("$1") ;;
  esac
  shift
done

if running; then
  echo "경기장이 이미 떠 있어요. 그대로 씁니다(새로 띄우려면 go stop)."
  [ ${#PASS[@]} -gt 0 ] && echo "  (이미 떠 있어서 미션 인자 ${PASS[*]} 는 적용되지 않아요)"
else
  # Qwen 작업자 위치 정하기(GO_REMOTE_HOST=none이면 이 PC만)
  [ "$RHOST" = none ] && [ "$WHERE" = auto ] && WHERE=local
  if [ "$WHERE" != local ]; then
    free=$(ssh -o BatchMode=yes -o ConnectTimeout=4 "$RHOST" \
      "test -f $RBRAIN/adapter_config.json && test -f $RPLANNER/adapter_config.json && nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1" \
      < /dev/null 2>/dev/null)
    if [[ "$free" =~ ^[0-9]+$ ]] && [ "$free" -ge 3500 ]; then
      WHERE=remote
    elif [ "$WHERE" = remote ]; then
      echo "원격($RHOST)을 쓸 수 없어요: 연결·어댑터($RBRAIN)·GPU 여유(3.5 GB) 중 하나가 안 맞음"; exit 1
    else
      WHERE=local
    fi
  fi
  if [ "$WHERE" = remote ]; then
    export QWEN_REMOTE=$RHOST QWEN_REMOTE_DIR=$RDIR QWEN_REMOTE_PLANNER=$RPLANNER QWEN_REMOTE_BRAIN=$RBRAIN
  else
    unset QWEN_REMOTE
    for f in "$BRAIN_CKPT" "$PLANNER"; do
      [ -f "$f/adapter_config.json" ] || { echo "어댑터가 없어요: $f"; exit 1; }
    done
  fi
  NAME=go-$(date +%m%d-%H%M%S)
  OUT=$RUNS/arena-chat/$NAME
  mkdir -p "$OUT"; echo "$OUT" > "$CUR"
  echo "경기장 띄우는 중: 두뇌 $(basename "$(dirname "$BRAIN_CKPT")")($([ $FAST = 1 ] && echo 빠른 || echo 생각) 모드), Qwen 작업자 $([ $WHERE = remote ] && echo "원격 $RHOST" || echo "이 PC")"
  echo "기록 폴더: $OUT"
  NAME=$NAME RUNS=$RUNS DIST=$DIST BRAIN_CKPT=$BRAIN_CKPT PLANNER=$PLANNER BRAIN_FAST=$FAST \
    nohup setsid bash "$HERE/chat_arena.sh" "${PASS[@]}" > "$OUT/go_launch.log" 2>&1 < /dev/null &
  t0=$SECONDS
  until grep -aq "\[chat\] ready" "$OUT/run.log" 2>/dev/null; do
    if grep -aq "^exit " "$OUT/run.log" 2>/dev/null || grep -aq "이미 대화형 경기장" "$OUT/go_launch.log" 2>/dev/null; then
      printf '\n경기장이 뜨지 못했어요. 마지막 기록:\n'; tail -15 "$OUT/run.log" 2>/dev/null || cat "$OUT/go_launch.log"; exit 1
    fi
    if [ $((SECONDS - t0)) -gt 900 ]; then printf '\n15분 안에 준비되지 않았어요: %s\n' "$OUT/run.log"; exit 1; fi
    printf '\r  준비 중... %3d초' $((SECONDS - t0)); sleep 2
  done
  printf '\r  준비 끝(%d초)            \n' $((SECONDS - t0))
fi

if [ ${#MSGS[@]} -gt 0 ]; then
  "${CHAT[@]}" --timeout 3000 --send "${MSGS[@]}"
else
  "${CHAT[@]}"
fi
echo "경기장은 계속 떠 있어요. 다시 말하기: go  /  상태: go status  /  끄기: go stop"
