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

## 파일

| 위치 | 내용 |
|---|---|
| `sim/trash_compare/trash_run.py` | 실행기: 방 N개 병렬 장면 생성, 주행·태그·판정, 제어기 연결, 영상·판단 기록(decisions.jsonl) |
| `sim/trash_compare/ik.py`, `tags.py` | OMX 순·역기구학(URDF 값), AprilTag 생성·검출·자세 |
| `sim/trash_compare/gpt_policy.py`, `api_prices.yaml`, `gpt_probe.py` | GPT 제어기, 공식 단가표(2026-11-30), 호출 1회 시험 |
| `sim/trash_compare/smolvla_worker.py` | SmolVLA 추론 작업 프로세스(LeRobot 가상환경) |
| `sim/trash_compare/run.sh` | 실행 래퍼(장면은 waffle_mpx 워크스페이스 `simulation/scene.usda`) |
| `sim/trash_compare/probe_scene.py`, `probe_links.py` | 장면 측정(그리퍼 간격·주행·카메라, 링크 프레임) |
| `learning/smolvla/` | LeRobot 설치(`setup_lerobot.sh`), 시연→데이터셋(`to_lerobot.py`), 미세조정(`train_smolvla.sh`), 열린 고리 확인(`offline_check.py`) |
| `tools/trash_compare/` | 판단 기록→ROS 2 bag(`to_bag.py`, `bag.sh`, Docker ROS 2 Lyrical), 비교표(`compare.py`), 보고서(`report.py`), 진행 화면(`status.py`) |
| `scripts/key_form.py`, `set_openai_key.sh` | OpenAI API 키를 `~/.config/openai.env`(권한 600)에 저장하는 도구 |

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
