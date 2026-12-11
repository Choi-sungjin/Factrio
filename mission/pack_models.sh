#!/usr/bin/env bash
# (예전 PC에서) 미션에 필요한 로컬 모델을 한 묶음으로 만든다 → 새 PC에서 mission/fetch_models.sh 묶음.tar
#   models/student-brain-v5/adapter       Qwen 두뇌 v5 LoRA(약 71 MB)
#   models/student-planner-arena/adapter  Qwen 계획기 LoRA(약 71 MB)
#   hf/models--Qwen--Qwen2.5-1.5B-Instruct  기본 모델(약 2.9 GB, PACK_BASE=0이면 뺌 → 새 PC에서 hf download)
#   [선택] vla/<이름>/                     VLA 체크포인트(PACK_VLA=폴더)
# 사용: BRAIN_CKPT=... PLANNER=... bash mission/pack_models.sh ~/mission_models.tar
set -euo pipefail
OUT=${1:-$HOME/mission_models.tar}
DIST=${DIST:-$HOME/waffle_mpx/learning_runs/trash-compare/distill}
BRAIN_CKPT=${BRAIN_CKPT:-$DIST/brain/student-brain-v5/adapter}
PLANNER=${PLANNER:-$DIST/student-planner-arena/adapter}
HFH=${HF_HOME:-$HOME/.cache/huggingface}/hub
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/models"
for a in "$BRAIN_CKPT" "$PLANNER"; do
  [ -f "$a/adapter_config.json" ] || { echo "어댑터 없음: $a"; exit 1; }
  n=$(basename "$(dirname "$a")"); mkdir -p "$T/models/$n"; cp -r "$a" "$T/models/$n/adapter"
done
if [ "${PACK_BASE:-1}" = 1 ]; then
  mkdir -p "$T/hf"; cp -rL "$HFH/models--Qwen--Qwen2.5-1.5B-Instruct" "$T/hf/"
fi
if [ -n "${PACK_VLA:-}" ]; then
  mkdir -p "$T/vla"; cp -rL "$PACK_VLA" "$T/vla/$(basename "$PACK_VLA")"
  [ -d "$HFH/models--lerobot--smolvla_base" ] && { mkdir -p "$T/hf"; cp -rL "$HFH/models--lerobot--smolvla_base" "$T/hf/"; }
fi
tar -cf "$OUT" -C "$T" .
echo "묶음: $OUT ($(du -sh "$OUT" | cut -f1))"; tar -tf "$OUT" | awk -F/ 'NF<=4' | sort -u | head -20
