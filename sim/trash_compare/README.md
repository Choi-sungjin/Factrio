# Isaac Sim 쓰레기 분리수거 비교 실험

가상 방에서 쓰레기 3종(캔·페트병·종이팩)을 집어 AprilTag로 찾은 재질별 수거함에 넣는 일을,
팔 동작을 맡는 정책만 바꿔 가며 비교한다. 결과는 [docs/experiments/trash-compare/RESULTS.md](../../docs/experiments/trash-compare/RESULTS.md).

- 공통: 주행(시뮬 정답 위치를 쓰는 제어기), AprilTag 36h11로 수거함 찾기, 처리 순서, 판정.
- 비교: 하위 지시 `pick up the X` / `put the X in the bin`의 팔 동작.
  - `teacher`: 정답 물체 좌표로 역기구학 궤적(시연 생성용, 고정 궤적 기준)
  - `gpt`: OpenAI Responses API가 카메라 영상과 손끝 상태를 보고 다음 손끝 목표를 JSON으로 냄(한 번에 최대 30 mm, 역기구학·관절 한계 검사 후 실행)
  - `smolvla`: 교사 시연으로 미세조정한 LeRobot SmolVLA
- 시간: 시뮬 시간(동작)과 정책 응답 대기(물리를 멈춘 채 잰 벽시계 시간)를 따로 재고, 합을 실물 환산 시간으로 본다.

이 실험 코드는 로봇에서 도는 노드가 아니라 Isaac Sim 단독 실행 스크립트라서 Python이다(Isaac Sim·LeRobot API).
로봇 쪽 구현은 저장소 규칙대로 C++(rclcpp)·ONNX로 옮긴다.

## 증류한 Qwen 계획기로 돌리기 (다른 PC에서)

상위 판단(처리 순서, 애매하면 다시 보기, 실패 복구, 수거함·팔 지시)을 GPT-6.2 Astra에서 증류한 Qwen2.5-1.5B LoRA가 맡는다.
계획기 코드와 증류 결과는 [learning/planner/README.md](../../learning/planner/README.md)에 있다.

**준비(한 번).** 이 PC에 필요한 것은 Isaac Lab 6.1 가상환경, LeRobot 가상환경(`learning/smolvla/setup_lerobot.sh`), `gh` 로그인이다.

```bash
scripts/setup_qwen_isaac.sh
```

이 스크립트가 하는 일은 다음과 같다.
1. LeRobot 가상환경에 peft를 넣는다.
2. 기반 모델 Qwen/Qwen2.5-1.5B-Instruct(3.1 GB)를 받는다.
3. Release `planner-qwen-op1`(어댑터)과 `isaac-scene-waffle-v1`(장면)을 `~/factrio_assets`에 받아 풀고 체크섬을 확인한다.
4. 계획기에 판단 한 번을 물어 동작을 확인한다.

**실행.** 같은 배치(시드 5000), 방 3개 × 1회차, 영상을 포함한다.

```bash
A=~/factrio_assets/qwen2.5-1.5b-trash-planner-lora-op1/adapter
# 팔 = 정답 좌표 IK 교사(가장 안정적), 판단 = Qwen
sim/trash_compare/run.sh qwen-teacher --controller teacher --planner qwen --planner-ckpt $A --envs 3 --episodes 1 --seed 5000 --video
# 팔 = 닫힌 고리 전문가(캔은 아직 약함)
sim/trash_compare/run.sh qwen-expert --controller expert --planner qwen --planner-ckpt $A --envs 3 --episodes 1 --seed 5000 --video
# 비교: 규칙 계획기, 교사 Astra(비용 발생, OPENAI_API_KEY 필요, --planner-budget 상한)
sim/trash_compare/run.sh rule-teacher --controller teacher --planner rule --envs 3 --episodes 1 --seed 5000
```

- **결과 위치:** `~/waffle_mpx/learning_runs/trash-compare/<이름>`이고, `TRASH_RUNS`로 바꿀 수 있다.
- **회차 기록:** 회차마다 `decisions.jsonl`에 계획기 입력과 판단(`plan_call`), 지연이 남는다.
- **경로가 다를 때 지정하는 환경 변수:**
  - `ISAAC_PYTHON`: Isaac Lab 가상환경 파이썬
  - `LEROBOT_PY`: LeRobot 가상환경 파이썬
  - `SCENE`: 장면 USD
  - `FACTRIO_ASSETS`: 받은 파일을 둘 곳
- **GPU:** RTX 5060 Laptop 8 GB에서 방 3개, 영상, Qwen을 함께 돌렸을 때 최대 7.6 GB였다. 메모리가 모자라면 `--envs 2`로 줄이거나 `--video`를 뺀다. 방 6개는 Qwen과 같이 돌리지 않는다.
- **시험 결과(2026-12-01, 위 첫 명령, 시드 5000):**
  - 계획기: 판단 17번 모두 형식 오류가 없었고, 집어 넣기 판단의 재질은 13/13 맞았다. 판단 지연은 첫 번째가 2.5초, 나머지는 중앙값 0.49초였다.
  - 미션 결과: 5/9 성공. 실패는 모두 팔(IK 교사)이 집기에 실패한 경우다.
  - 참고: 같은 팔에 계획기 없이 고정 순서로 돌린 평가에서도 27개 중 17개만 성공했다. 특히 캔이 약하다.

## 파일

| 위치 | 내용 |
|---|---|
| `sim/trash_compare/trash_run.py` | 실행기: 방 N개 병렬 장면 생성, 주행·태그·판정, 제어기 연결, 영상·판단 기록(decisions.jsonl) |
| `sim/trash_compare/ik.py`, `tags.py` | OMX 순·역기구학(URDF 값), AprilTag 생성·검출·자세 |
| `sim/trash_compare/gpt_policy.py`, `api_prices.yaml`, `gpt_probe.py` | GPT 제어기, 공식 단가표(2026-11-30), 호출 1회 시험 |
| `sim/trash_compare/smolvla_worker.py`, `smolvla_load.py` | SmolVLA 추론 작업 프로세스(LeRobot 가상환경), 일반·LoRA 체크포인트 불러오기 |
| `sim/trash_compare/gemini_policy.py` | Gemini 제어기(`--llm gemini:...`, 응답 지연 비교 실험) |
| `sim/trash_compare/diag_targeting.py` | SmolVLA가 정답 물체를 겨눴는지 진단 |
| `sim/trash_compare/run.sh` | 실행 래퍼(장면: `SCENE` → `~/factrio_assets/isaac-scene-waffle/scene.usda` → `~/waffle_mpx/simulation/scene.usda` 순) |
| `learning/planner/` | 상위 판단 계획기: 규칙, GPT 교사, 증류한 Qwen 학생(`--planner rule\|gpt\|qwen`) |
| `scripts/setup_qwen_isaac.sh` | 다른 PC 준비(peft, Qwen 기반 모델, 어댑터·장면 Release) |
| `sim/trash_compare/probe_scene.py`, `probe_links.py` | 장면 측정(그리퍼 간격·주행·카메라, 링크 프레임) |
| `learning/smolvla/` | LeRobot 설치(`setup_lerobot.sh`), 시연→데이터셋(`to_lerobot.py`), 미세조정(`train_smolvla.sh`), 열린 고리 확인(`offline_check.py`) |
| `tools/trash_compare/` | 판단 기록→ROS 2 bag(`to_bag.py`, `bag.sh`, Docker ROS 2 Lyrical), 비교표(`compare.py`), 보고서(`report.py`), 진행 화면(`status.py`) |
| `tools/trash_compare/latency_*.py`, `same_task_latency.py`, `pair_videos.py`, `quad_video.py`, `finish_videos.py` | API 응답 지연 비교 실험의 진행 화면·보고서·영상 합치기 |
| `scripts/key_form.py`, `set_openai_key.sh`, `set_gemini_key.sh` | OpenAI·Gemini API 키를 `~/.config/*.env`(권한 600)에 저장하는 도구 |

## 실행 순서

```bash
# 0. LeRobot 가상환경(torch는 Isaac 환경 것을 빌려 씀)과 smolvla_base
learning/smolvla/setup_lerobot.sh

# 1. 교사 시연 수집(방 6개 × 8회차) → 성공 시연만 데이터셋
sim/trash_compare/run.sh demos-teacher --controller teacher --envs 6 --episodes 8 --record --seed 3000
~/waffle_mpx/.venv-lerobot/bin/python learning/smolvla/to_lerobot.py <데이터셋폴더> <시연실행폴더> ...

# 2. SmolVLA 미세조정(8000스텝, 배치 8)
learning/smolvla/train_smolvla.sh <데이터셋폴더> <출력폴더> 8000 8

# 3. 평가: 모든 조건 같은 배치(시드 5000, 방 3개 × 3회차), 영상 포함
sim/trash_compare/run.sh eval-teacher --controller teacher --envs 3 --episodes 3 --seed 5000 --video
sim/trash_compare/run.sh eval-gpt-astra-low --controller gpt --gpt-model gpt-6.2-astra --gpt-effort low --envs 3 --episodes 3 --seed 5000 --video
sim/trash_compare/run.sh eval-gpt-sol-ultrafast --controller gpt --gpt-model gpt-6.2-sol --gpt-tier ultrafast --gpt-effort low --envs 3 --episodes 3 --seed 5000 --video
sim/trash_compare/run.sh eval-smolvla --controller smolvla --smolvla-ckpt <출력폴더>/checkpoints/last/pretrained_model --envs 3 --episodes 3 --seed 5000 --video

# 4. 판단 기록 bag, 비교 보고서
tools/trash_compare/bag.sh ~/waffle_mpx/learning_runs/trash-compare/eval-*
REPORT_DIR=docs/experiments/trash-compare python3 tools/trash_compare/report.py
```

- GPT 조건은 `~/.config/openai.env`의 `OPENAI_API_KEY`를 쓴다(`run.sh`가 읽음, 키는 기록하지 않음). 조건별 누적 추정 비용 장부(`api_ledger.json`)로 `--gpt-budget`(기본 $10)을 넘지 않게 멈춘다.
- 실행 결과 폴더(기본 `~/waffle_mpx/learning_runs/trash-compare/`, `TRASH_RUNS`로 변경)에 회차마다 `result.json`, `decisions.jsonl`, `decision_images/`, `video_2x.mp4`가 생긴다.
- 영상·데이터셋·체크포인트·bag은 용량 때문에 저장소에 넣지 않는다.

## 시뮬 설정 메모 (모든 제어기에 공통)

기존 장면 그대로는 집기가 안 돼서 다음을 바꿨다: 팔 관절 강성 25·최대 3 Nm(기본 1.75·1 Nm면 처짐),
그리퍼 최대 3 N, 바퀴 드라이브 이득 2.0(기본 0.0175면 저속에서 멈춤), 차체 앞 마찰 0 받침 구(팔을 뻗으면 8.6° 앞으로 기울었음),
손끝 패드 높이 24 mm·마찰 1.5, 물체 40 g·마찰 1.2.
