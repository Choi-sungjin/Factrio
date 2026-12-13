#!/bin/bash
# 사용: run.sh 출력이름 [trash_run.py 인자...]
cd ~/waffle_mpx/src   # waffle_mpx 워크스페이스(장면·로봇 USD)
export HF_HUB_OFFLINE=1
# GPT 실험용 키: 사용자가 만든 파일에서만 읽는다(내용을 출력하지 않음)
[ -f ~/.config/openai.env ] && set -a && . ~/.config/openai.env && set +a
source tools/lyrical_env.bash >/dev/null 2>&1
export PYTHONPATH="${PYTHONPATH:-}:/usr/lib/python3/dist-packages"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=$1; shift
OUT=~/waffle_mpx/learning_runs/trash-compare/$NAME
echo "OUT=$OUT"
${ISAAC_PYTHON:-$HOME/pa-course/IsaacLab-6.1/.venv/bin/python} "$HERE/trash_run.py" ~/waffle_mpx/simulation/scene.usda "$OUT" "$@"
echo "EXIT=$?"
