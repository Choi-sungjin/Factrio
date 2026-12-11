# `learning/` — Factrio 단일 VLA 학습 & 실시간 추론 구성 (SmolVLA / LeRobot 0.7+)

생성된 V5 3,000 에피소드 데이터셋(`logs/synth_curobo_8d/lerobot`, `164,226` 프레임, `10 Hz`, `12`개 태스크, `11D` 통합 행동)으로 **`lerobot/smolvla_base`** 를 파인튜닝하고, 학습 완료 즉시 ROS 2 C++ 안전 어댑터(`factrio_policy/vla_policy_node`) 및 미션 상태머신(`factrio_mission/mission_node`)에 연결해 실행합니다.

## 1. 폴더 핵심 파일 구성

| 파일 | 역할 |
|---|---|
| `configs/smolvla_train.yaml` | 공식 LeRobot 0.7+ `SmolVLA` 학습·런타임 하이퍼파라미터 및 GPU 프리셋 (`rtx5060_8gb`, `rtx5060_fast`, `workstation_64gb`) |
| `configs/recycling_legs_config.yaml` | 로봇 기구학·카메라·어댑터 한계·V5 합성 데이터 생성 명세 |
| `train_smolvla.py` | 공식 `lerobot-train` 런처 (`rename_map`, `input_features=null`, `bf16`, 에피소드 단위 `eval_split`, `final` 심볼릭 링크 & `factrio_adapter_meta.json` 자동 생성) |
| `eval_smolvla_offline.py` | 학습된 체크포인트 오프라인 검증 (8D 제어 MAE, `HOLD` 게이트 재현율, 3D 클래스 정확도, C++ `ActionAdapter` 통과율, GPU 추론 지연 측정) |
| `vla_infer_worker.py` | 실시간 ROS 2 GPU 추론 워커 (`/rgbd/frame` 손목 D435 + 수거함 배치 시 `/pi_cam/compressed` 동적 구독 → `/vla/model_raw` + `/perception/vlm_decision`) |
| `synth/` | cuRobo Smooth-Arc 500 Hz 물리 검증 V5 데이터셋 생성기 (`generate_curobo_dataset.py`) |
| `rag_db/` | cuRobo Sport 20 Hz RAG SQLite DB (`gpt_action` 비교군·백업용) |

## 2. 학습 실행 (스모크 테스트 → 본 학습)

`train_smolvla.py`는 시스템 `python3`로 실행해도 자동으로 `/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python` 가상환경과 로컬 HuggingFace 캐시(`HF_HUB_OFFLINE=1`)를 감지해 구동됩니다.

```bash
# 1) 4-step 빠른 스모크 검증 (GPU VRAM + 체크포인트 저장 확인, 약 15초)
python3 learning/train_smolvla.py --smoke-test

# 2) 본 학습 시작 — 추천 기본 프리셋 (RTX 5060 8GB: batch=16, grad_accum=4 -> 유효 배치 64, 30,000 steps)
python3 learning/train_smolvla.py

# (선택) 노트북 GPU 단독 집중 학습 시 고속 프리셋 (batch=32, grad_accum=2 -> 유효 배치 64, 20,000 steps)
python3 learning/train_smolvla.py --profile rtx5060_fast

# (선택) 워크스테이션(>=24GB VRAM) / Mac mini 64GB 프리셋 (batch=64, grad_accum=1, 10,000 steps)
python3 learning/train_smolvla.py --profile workstation_64gb

# 중단된 학습 이어서 재개
python3 learning/train_smolvla.py --resume
```

학습이 끝나면 `logs/checkpoints/smolvla_curobo_v5/final` (→ `checkpoints/last/pretrained_model`)에 `model.safetensors`, `policy_preprocessor.json`, `policy_postprocessor.json`, `factrio_adapter_meta.json`이 생성됩니다.

## 3. 오프라인 성능 & 안전 게이트 검증

```bash
python3 learning/eval_smolvla_offline.py \
  --checkpoint logs/checkpoints/smolvla_curobo_v5/final
```

## 4. 학습 직후 ROS 2 실물 / Isaac Sim 바로 연결 실행

```bash
# [실물 로봇] 1) 로봇 브링업(`sbr`) 후 PC 터미널에서 VLA 추론 워커 + C++ ActionAdapter 일괄 실행
export ROS_DOMAIN_ID=58
bash scripts/vla_policy.sh dry_run:=false

# [실물 로봇] 2) 다른 터미널에서 서치 + Nav2 + 미션 노드(`pick_backend:=vla` 기본값) 실행
#   - 추천 하이브리드: 집기·보류판단=VLA(`pick_backend:=vla`), 수거함 하역=AprilTag 정밀정렬(`place_backend:=mission`)
#   - 전 구간 VLA   : `pick_backend:=vla place_backend:=vla`

# [Isaac Sim 통합 미션] 한 줄로 전체 공정 VLA 연결 시험
POLICY_BACKEND=vla sim/launch/isaac_mission.sh --seed 7 --shuffle-bins
```

> 데이터셋(`logs/synth_curobo_8d/`) 및 체크포인트(`logs/checkpoints/`)는 `.gitignore` 처리되어 저장소에 커밋되지 않습니다.
