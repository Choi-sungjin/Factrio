#!/bin/bash
# SmolVLA 미세조정. 사용: train_smolvla.sh 데이터셋폴더 출력폴더 [스텝=8000] [배치=8]
# 근거: LeRobot 0.7.0 소스 분석(ai/out_codex_lerobot.md) — front→camera1 이름 연결, input_features=null로 카메라 1대·상태 5차원을 다시 읽음.
set -e
DATA=$1; OUT=$2; STEPS=${3:-8000}; BATCH=${4:-8}
LR_BASE=~/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
export HF_HUB_OFFLINE=1
cd "$(dirname "$OUT")"
~/waffle_mpx/.venv-lerobot/bin/lerobot-train \
  --policy.path="$LR_BASE" --dataset.repo_id=local/trash_sort_4hz --dataset.root="$DATA" --dataset.video_backend=pyav \
  --dataset.use_imagenet_stats=false --dataset.image_transforms.enable=false \
  --rename_map='{"observation.images.front":"observation.images.camera1"}' --policy.input_features=null \
  --policy.device=cuda --policy.chunk_size=16 --policy.n_action_steps=4 --policy.empty_cameras=0 \
  --policy.freeze_vision_encoder=true --policy.train_expert_only=true --policy.train_state_proj=true \
  --policy.scheduler_decay_steps="$STEPS" --accelerator.mixed_precision=bf16 --batch_size="$BATCH" --num_workers=4 \
  --steps="$STEPS" --log_freq=100 --save_freq=2000 --env_eval_freq=0 --trackio.enable=false \
  --policy.push_to_hub=false --save_checkpoint_to_hub=false --seed=1000 \
  --output_dir="$OUT" --job_name=trash_sort_smolvla
