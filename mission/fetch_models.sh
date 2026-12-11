#!/usr/bin/env bash
# (새 PC에서) mission/pack_models.sh로 만든 묶음을 풀어 미션 모델 자리에 놓는다.
#   models/* → $MISSION_HOME/models/,  hf/* → ~/.cache/huggingface/hub/,  vla/* → $MISSION_HOME/vla/
# 사용: bash mission/fetch_models.sh ~/mission_models.tar
#       묶음 없이 기본 모델만: HF_HUB_OFFLINE=0 bash mission/fetch_models.sh --base-only
set -euo pipefail
. "$(dirname "$0")/env.sh"
HFH=${HF_HOME:-$HOME/.cache/huggingface}/hub
mkdir -p "$MISSION_HOME/models" "$HFH"
if [ "${1:-}" = --base-only ]; then
  HF_HUB_OFFLINE=0 "$(dirname "$LEROBOT_PY")/hf" download Qwen/Qwen2.5-1.5B-Instruct
  exit 0
fi
TAR=${1:?묶음 tar 경로}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
tar -xf "$TAR" -C "$T"
[ -d "$T/models" ] && cp -r "$T/models/." "$MISSION_HOME/models/"
[ -d "$T/hf" ] && cp -r "$T/hf/." "$HFH/"
[ -d "$T/vla" ] && { mkdir -p "$MISSION_HOME/vla"; cp -r "$T/vla/." "$MISSION_HOME/vla/"; }
find "$MISSION_HOME/models" -name adapter_config.json | sed 's/^/어댑터: /'
ls "$HFH" | grep -i "qwen\|smolvla" | sed 's/^/기본 모델: /'
[ -d "$MISSION_HOME/vla" ] && ls "$MISSION_HOME/vla" | sed 's/^/VLA: /' || true
