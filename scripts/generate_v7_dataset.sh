#!/usr/bin/env bash
# End-to-End V7 424x240 Anti-Shortcut 360-Deg + P4 Wall-Constrained 4,000-Episode Dataset Generator
# + Fast Streaming H.264 LeRobot Packer + V7 cuRobo Smooth-Arc RAG DB Builder.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python"
CFG="$ROOT/learning/configs/recycling_legs_v7_config.yaml"
OUT="$ROOT/logs/synth_curobo_8d_v7"
NUM_EP="${NUM_EP:-4000}"
WORKERS="${WORKERS:-4}"

export TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS=2

mkdir -p "$OUT/episodes" "$OUT/meta" "$OUT/shard_logs"

if [[ ! -f "$ROOT/logs/opensource_trash_assets/manifest_v6_real5.json" ]]; then
  echo "[v7_pipeline] Preparing Real-5 meshes & precomputing CoACD collision hulls..."
  "$PY" "$ROOT/learning/synth/prepare_v6_real5_assets.py" > "$OUT/shard_logs/prepare_assets.log" 2>&1
fi

echo "[v7_pipeline] Launching $WORKERS parallel GPU workers (staggered CUDA graph init) for $NUM_EP V7 episodes -> $OUT"
PIDS=()
CHUNK=$(( (NUM_EP + WORKERS - 1) / WORKERS ))

cleanup() {
  for p in "${PIDS[@]:-}"; do
    pkill -TERM -P "$p" 2>/dev/null || true
    kill -TERM "$p" 2>/dev/null || true
  done
}
trap cleanup INT TERM

run_shard_with_retry() {
  local wid="$1"
  local s="$2"
  local e="$3"
  local logf="$OUT/shard_logs/s${wid}.log"
  local tries=0
  while (( tries < 5 )); do
    tries=$(( tries + 1 ))
    echo "[s${wid}] Attempt ${tries}/5 for episodes [${s}, ${e}) at $(date -Iseconds)" >> "$logf"
    if "$PY" "$ROOT/learning/synth/generate_curobo_dataset.py" \
      --config "$CFG" \
      --output-dir "$OUT" \
      --num-episodes "$NUM_EP" \
      --start-episode "$s" \
      --end-episode "$e" \
      --no-lerobot-native \
      --resume >> "$logf" 2>&1; then
      echo "[s${wid}] COMPLETED [${s}, ${e})!" >> "$logf"
      return 0
    fi
    echo "[s${wid}] Worker exited non-zero on attempt ${tries}; retrying with --resume in 4s..." >> "$logf"
    sleep 4
  done
  return 1
}

for ((w=0; w<WORKERS; w++)); do
  S=$(( w * CHUNK ))
  E=$(( (w + 1) * CHUNK ))
  if (( E > NUM_EP )); then E=$NUM_EP; fi
  if (( S >= NUM_EP )); then continue; fi
  : > "$OUT/shard_logs/s${w}.log"
  echo "[v7_pipeline]   Worker s${w}: episodes [${S}, ${E}) -> $OUT/shard_logs/s${w}.log"
  run_shard_with_retry "$w" "$S" "$E" &
  PIDS+=("$!")
  # Stagger startup by 5s so Warp/cuRobo CUDA graph stream captures never collide across workers
  if (( w + 1 < WORKERS )); then
    sleep 5
  fi
done

FAIL=0
for p in "${PIDS[@]}"; do
  if ! wait "$p"; then
    FAIL=1
  fi
done

if (( FAIL != 0 )); then
  echo "[v7_pipeline] ERROR: One or more shard workers failed after 5 retries. Check $OUT/shard_logs/s*.log" >&2
  exit 1
fi

DONE_NPZ=$(find "$OUT/episodes" -maxdepth 1 -name 'episode_*.npz' | wc -l)
echo "[v7_pipeline] All shard workers finished ($DONE_NPZ / $NUM_EP .npz episodes). Packing native LeRobotDataset..."

"$PY" "$ROOT/learning/synth/generate_curobo_dataset.py" \
  --config "$CFG" \
  --output-dir "$OUT" \
  --num-episodes "$NUM_EP" \
  --lerobot-repo-id "factrio/recycling_curobo_8d_v7" \
  --resume > "$OUT/shard_logs/pack_lerobot.log" 2>&1

echo "[v7_pipeline] Rebuilding V7 cuRobo Smooth-Arc RAG DB..."
"$PY" "$ROOT/learning/rag_db/build_curobo_rag_db.py" \
  --config "$CFG" \
  --synth-dir "$OUT" > "$OUT/shard_logs/build_rag_db.log" 2>&1

echo "[v7_pipeline] ALL V7 DATASET + LEROBOT + RAG DB STEPS COMPLETED SUCCESSFULLY!"
