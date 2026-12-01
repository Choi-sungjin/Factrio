#!/bin/bash
# 사용: run.sh 출력이름 [trash_run.py 인자...]
# 바꿀 수 있는 환경 변수:
#   SCENE          장면 USD (기본: ~/factrio_assets/isaac-scene-waffle/scene.usda가 있으면 그것, 없으면 ~/waffle_mpx/simulation/scene.usda)
#   TRASH_RUNS     결과 폴더 (기본 ~/waffle_mpx/learning_runs/trash-compare)
#   ISAAC_PYTHON   Isaac Lab 6.1 가상환경 파이썬
#   LEROBOT_PY     LeRobot 가상환경 파이썬(Qwen 계획기 작업 프로세스)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # cd 전에 계산(상대 경로로 불러도 되게)
ASSETS=${FACTRIO_ASSETS:-$HOME/factrio_assets}
if [ -z "${SCENE:-}" ]; then
  SCENE="$ASSETS/isaac-scene-waffle/scene.usda"
  [ -f "$SCENE" ] || SCENE=~/waffle_mpx/simulation/scene.usda
fi
[ -d ~/waffle_mpx/src ] && cd ~/waffle_mpx/src   # waffle_mpx 워크스페이스가 있으면 그 안에서(없어도 실행됨)
export HF_HUB_OFFLINE=1
# GPT·Gemini 실험용 키: 사용자가 만든 파일에서만 읽는다(내용을 출력하지 않음)
[ -f ~/.config/openai.env ] && set -a && . ~/.config/openai.env && set +a
[ -f ~/.config/gemini.env ] && set -a && . ~/.config/gemini.env && set +a
[ -f tools/lyrical_env.bash ] && source tools/lyrical_env.bash >/dev/null 2>&1
export PYTHONPATH="${PYTHONPATH:-}:/usr/lib/python3/dist-packages"
NAME=$1; shift
OUT=${TRASH_RUNS:-$HOME/waffle_mpx/learning_runs/trash-compare}/$NAME
echo "OUT=$OUT"
echo "SCENE=$SCENE"
[ -f "$SCENE" ] || { echo "장면이 없습니다: $SCENE (scripts/setup_qwen_isaac.sh로 받기)"; exit 1; }
${ISAAC_PYTHON:-$HOME/pa-course/IsaacLab-6.1/.venv/bin/python} "$HERE/trash_run.py" "$SCENE" "$OUT" "$@"
echo "EXIT=$?"
