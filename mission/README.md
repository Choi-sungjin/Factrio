# 미션 환경: 새 PC에서 로컬 모델(VLA) 평가

Isaac Sim 경기장에서 분리수거 미션을 돌리고, 새 모델을 같은 조건으로 평가하는 방법입니다. 클라우드 API는 쓰지 않고 모든 모델을 PC 안에서 돌립니다. 경기장·로봇·판정은 develop의 미션 환경(`sim/arena_chat`)과 같습니다.

## 미션 한눈에

| 단계 | 하는 일 | 맡는 것(모두 로컬) |
|---|---|---|
| 명령 해석 | "분리수거해줘", "캔만 버려줘" 같은 한국어를 보고 다음 행동을 고름 | Qwen2.5-1.5B + LoRA 두뇌 v5(`go` 대화형에서만) |
| 찾기 | 순찰·둘러보기로 쓰레기 3종(캔·페트병·종이팩)을 찾음 | 차체 Pi 카메라 시야 판정 |
| 수거함 읽기 | 동쪽 벽 3칸의 AprilTag(30 캔, 31 페트병, 32 종이팩)를 읽음 | OpenCV aruco(36h11) |
| 순서·수거함 판단 | 무엇을 어느 수거함에 넣을지 | Qwen2.5-1.5B + LoRA 계획기 |
| 주행 | A* 경로 + 가상 라이다(LDS-03) 코스트맵, 동적 상자 회피, 비상 정지 | 경기장 코드 |
| **집기·넣기 팔 동작** | 물체 앞에서 쥐고 들어 올림 / 수거함 위에서 놓음 | **IK 교사(`scripted`) 또는 평가할 VLA(`vla`)** |
| 판정 | 맞는 수거함에 들어갔는지, 실패 이유 | 경기장 코드(`summary.json`) |

경기장 설정(도면 배치, 크기, 누운 쓰레기 50%, 동적 상자 20초↔60초, 라이다 코스트맵 등)은 [sim/arena_chat/README.md](../sim/arena_chat/README.md)에 있습니다. 두뇌·계획기 결과는 [docs/experiments/thinking-brain-v5/RESULTS.md](../docs/experiments/thinking-brain-v5/RESULTS.md)에 있습니다.

## 1. 필요 사양

확인한 환경입니다. 다른 버전이면 이 버전에 맞추는 것이 가장 안전합니다.

| 항목 | 확인한 값 |
|---|---|
| OS | Ubuntu 24.04.5 LTS. AprilTag 읽기에 시스템 `python3-opencv`(파이썬 3.12용 4.6.0)를 씀 |
| GPU | NVIDIA RTX 5060 Laptop 8 GB, 드라이버 615.71 |
| Isaac | Isaac Sim 6.1.0(Isaac Lab 3.0.0 가상환경, 파이썬 3.12, torch 2.11.0+cu128) |
| Qwen·VLA 가상환경 | LeRobot 0.7.0, transformers 5.22.2, peft 0.22.0. torch는 Isaac 환경 것을 빌려 씀 |
| 디스크 | 약 40 GB(Isaac 약 25 GB, Qwen 기본 모델 2.9 GB, 로봇 USD 170 MB, 기록) |

GPU 메모리는 Isaac 약 3.5 GB, Qwen 두뇌+계획기 약 3.5 GB, VLA(SmolVLA 기준) 약 2 GB를 씁니다. VLA 평가는 12 GB 이상을 권합니다. 8 GB에서는 대화 없는 평가(계획기만)로 돌리거나, Qwen 작업자를 다른 PC GPU로 보냅니다(`GO_REMOTE_HOST`, `QWEN_REMOTE`).

## 2. 설치

### 2.1 저장소

```bash
git clone https://github.com/Choi-sungjin/Factrio.git ~/Factrio
cd ~/Factrio && git checkout mission
```

로봇 USD를 만들 때 이력 속 커밋(`1f5a7bf`)이 필요하니 `--depth`로 받지 않습니다.

### 2.2 시스템 패키지

```bash
sudo apt install python3-opencv fonts-noto-cjk ffmpeg git
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2.3 Isaac Sim 6.1

둘 중 하나로 설치합니다. 경기장 코드는 `isaacsim`만 씁니다(Isaac Lab API는 쓰지 않음).

- 가: Isaac Lab 3.0.0 설치 안내(가상환경 방식)를 따라 `~/IsaacLab/.venv`를 만듭니다. 확인한 방식입니다.
- 나: Isaac Sim만 pip로 설치합니다.

```bash
uv venv ~/IsaacLab/.venv --python 3.12
uv pip install --python ~/IsaacLab/.venv/bin/python "isaacsim[all,extscache]==6.1.0" --extra-index-url https://pypi.nvidia.com
uv pip install --python ~/IsaacLab/.venv/bin/python torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

처음 실행할 때 확장 캐시를 받느라 몇 분 걸리고, EULA는 스크립트가 `OMNI_KIT_ACCEPT_EULA=YES`로 동의합니다.

### 2.4 경로 설정

기본 경로는 [mission/env.sh](env.sh)에 있습니다. 바꿀 값만 `~/.factrio_mission.env`에 적습니다.

```bash
cat > ~/.factrio_mission.env <<'EOF'
export ISAAC_PY=$HOME/IsaacLab/.venv/bin/python     # 2.3에서 만든 파이썬
export MISSION_HOME=$HOME/factrio_mission           # 로봇 USD·모델·기록이 놓일 곳
EOF
```

| 변수 | 기본값 | 내용 |
|---|---|---|
| `ISAAC_PY` | `~/IsaacLab/.venv/bin/python` | Isaac Sim 6.1 파이썬 |
| `MISSION_HOME` | `~/factrio_mission` | 저장소 밖 데이터 |
| `LEROBOT_PY` | `$MISSION_HOME/.venv-lerobot/bin/python` | Qwen·VLA 작업 프로세스 파이썬 |
| `ROBOT_DIR` | `$MISSION_HOME/robot` | `factrio.urdf`, `waffle.usda` |
| `BRAIN_CKPT`, `PLANNER` | `$MISSION_HOME/models/…/adapter` | 두뇌 v5, 계획기 LoRA |
| `RUNS` | `$MISSION_HOME/runs` | 미션 기록 |
| `GO_REMOTE_HOST` | `none` | Qwen 작업자를 이 PC에서만 |

### 2.5 점검·설치 스크립트

```bash
bash mission/setup_pc.sh
```

시스템 패키지, Isaac 파이썬, OpenCV aruco를 확인합니다. LeRobot 가상환경과 로봇 USD는 없으면 만듭니다([mission/build_robot.sh](build_robot.sh)). 모델이 없으면 다음 단계를 안내합니다. `[필요]` 줄이 없어질 때까지 고치고 다시 돌립니다.

로봇 USD는 지금 미션에 쓰는 것과 같은 것을 만듭니다. `factrio_description`을 커밋 `1f5a7bf`에서 꺼내고, 그때 xacro(`use_sim:=true`)로 만든 URDF([mission/robot/factrio.urdf.in](robot/factrio.urdf.in))로 변환하므로 ROS·xacro가 없어도 됩니다.

### 2.6 모델 옮기기

LoRA 어댑터는 저장소에 없습니다. 예전 PC에서 묶어 새 PC로 옮깁니다.

```bash
# 예전 PC(어댑터가 있는 곳)
bash mission/pack_models.sh ~/mission_models.tar        # 어댑터 2개 + Qwen 기본 모델(약 3 GB)
PACK_VLA=<VLA 체크포인트 폴더> bash mission/pack_models.sh ~/mission_models.tar   # VLA도 같이
# 새 PC(파일을 옮긴 뒤)
bash mission/fetch_models.sh ~/mission_models.tar
bash mission/setup_pc.sh                                # 모두 [OK]인지 확인
```

기본 모델만 인터넷에서 받으려면 `bash mission/fetch_models.sh --base-only`를 씁니다. 실행 중에는 `HF_HUB_OFFLINE=1`로 인터넷을 쓰지 않습니다.

## 3. 미션 실행

```bash
source mission/env.sh
bash sim/arena_chat/go.sh 분리수거해줘        # Isaac 창 + 두뇌 v5(생각 모드), 끝나면 경기장은 떠 있음
bash sim/arena_chat/go.sh                     # 대화 창: 한국어로 말하고 Enter
bash sim/arena_chat/go.sh --headless --seed 11 --pick-drop-p .5 분리수거해줘   # 창 없이, 시험 조건
bash sim/arena_chat/go.sh status | stop
```

셸에 함수로 넣어 두면 `go 분리수거해줘`로 씁니다.

```bash
echo 'go() { ( source ~/Factrio/mission/env.sh && bash ~/Factrio/sim/arena_chat/go.sh "$@" ); }' >> ~/.bashrc
```

대화 없이 한 회차만 돌리려면 `run_arena.sh`를 씁니다(찾기 → 계획기 → 집기·넣기 → 판정).

```bash
bash sim/arena_chat/run_arena.sh test/s5 --seed 5 --random-layout --real-sizes --headless --mission-planner qwen --planner-ckpt $PLANNER
```

## 4. 새 VLA 평가

### 4.1 연결 방식

주행·찾기·수거함 읽기·판정은 그대로 두고, 집기·넣기의 팔 동작만 VLA로 바꿉니다(`--arm-policy vla`). 예전 SmolVLA 비교 실험([sim/trash_compare/README.md](../sim/trash_compare/README.md))과 같은 방식입니다.

1. 로봇이 물체 앞 집기 자리(또는 수거함 앞 0.16 m)까지 주행하고 방향을 맞춥니다.
2. VLA가 손목 D435 영상과 관절 상태를 보고 관절 목표를 냅니다. 0.05 s마다 한 번씩, 집기 46번·넣기 36번입니다.
3. 경기장이 관절 한계로 자른 뒤 그대로 따라갑니다.
4. 집기는 물체가 들렸는지, 넣기는 맞는 수거함에 들어갔는지 판정합니다.

VLA 작업 프로세스는 별도 가상환경에서 돌고, 경기장과 한 줄 JSON으로 주고받습니다(구현: [sim/arena_chat/arm_policy.py](../sim/arena_chat/arm_policy.py)).

| 방향 | 내용 |
|---|---|
| 시작 | 작업 프로세스가 `{"ready": true, ...}` 한 줄을 씀 |
| 요청 → | `{"rgb": 손목 영상 PNG 경로(640x480), "state": [joint1..4, gripper], "task": "pick up the can", "reset": 동작의 첫 요청이면 true}` |
| ← 응답 | `{"action": [joint1..4, gripper] 절대 관절 목표, "inferred": 새로 추론했는지, "ms": 추론 시간}` |

- 지시문: `pick up the can` / `pick up the plastic bottle` / `pick up the paper carton`, `put the … in the bin`
- 관절 단위는 rad, gripper는 m입니다(열림 0.019, 닫힘 -0.0095).
- 표준 출력에는 응답 JSON만 씁니다.

새 모델은 [mission/vla_worker_template.py](vla_worker_template.py)의 `load_model`, `predict`만 채우면 됩니다. SmolVLA는 체크포인트만 주면 기존 작업 프로세스로 바로 돕니다(`--vla-ckpt`).

### 4.2 평가 순서

```bash
source mission/env.sh
# 1) 기준선: IK 교사 팔(같은 시드로 비교할 기준)
python3 mission/eval_mission.py --name base-scripted --seeds 1-10
# 2) 연결 확인: 틀(모델 없음 = 제자리 유지)로 1회차. 팔은 안 움직이고 집기 실패로 끝나야 정상
python3 mission/eval_mission.py --name vla-hook-check --seeds 1 --arm-policy vla --vla-cmd "$LEROBOT_PY mission/vla_worker_template.py"
# 3) 학습 데이터: 교사 팔 동작을 시연으로 저장(시드는 평가와 겹치지 않게)
python3 mission/eval_mission.py --name demos --seeds 101-160 --record-demos
$LEROBOT_PY learning/smolvla/to_lerobot.py $MISSION_HOME/datasets/arena $(ls -d $RUNS/demos/s*/demos)
# 4) 미세조정(SmolVLA 예. 다른 모델은 자기 학습 코드로)
HF_HUB_OFFLINE=0 $(dirname $LEROBOT_PY)/hf download lerobot/smolvla_base     # 처음 한 번
bash learning/smolvla/train_smolvla.sh $MISSION_HOME/datasets/arena $MISSION_HOME/vla/smolvla-arena 8000 8
# 5) 평가: 기준선과 같은 시드
python3 mission/eval_mission.py --name smolvla-arena --seeds 1-10 --arm-policy vla --vla-ckpt $MISSION_HOME/vla/smolvla-arena/checkpoints/last/pretrained_model
python3 mission/eval_mission.py --name myvla --seeds 1-10 --arm-policy vla --vla-cmd "$LEROBOT_PY mission/vla_worker_template.py <체크포인트>"
```

- 시연(`--record-demos`)은 `$RUNS/<이름>/s<시드>/demos/env0-ep000/NN-pick-can/{frames/NNN.jpg, steps.jsonl, meta.json}` 형식입니다.
- 손목 영상, 관절 상태, 관절 목표를 0.05 s 간격(`UPD` 3갱신)으로 저장합니다.
- `meta.json`의 `ok`(집기 = 들어 올림, 넣기 = 맞는 수거함)가 참인 시연만 데이터셋에 들어갑니다.
- 미션 인자는 `--` 뒤에 붙입니다. 예: `-- --pick-drop-p .5`(놓침 50%), `-- --lying-p .8`. 비교하는 조건끼리는 같은 인자를 씁니다.
- `--pick-drop-p`(일부러 놓치게 하는 시험 조건)는 스크립트 팔에만 적용됩니다. VLA 회차에서는 VLA가 실제로 놓친 것만 셉니다.

### 4.3 결과 읽기

`$RUNS/<이름>/eval.md`에 표가 생깁니다. 회차별 원본은 `s<시드>/summary.json`, `decisions.jsonl`, `run.log`입니다.

| 지표 | 뜻 |
|---|---|
| 쓰레기 단위 성공 | 맞는 수거함에 들어간 쓰레기 수 / (회차 × 3) |
| 3개 모두 성공 | 한 회차에서 3개 모두 맞게 넣은 비율 |
| 실패 결과 | `pick_failed`(집기 실패), `no_path`(접근 경로 없음), `place_failed`(수거함까지 못 감), `dropped`(수거함 밖), `wrong_bin`, `slipped`(옮기다 빠짐), `too_long`(누운 페트병, 원래 넣을 수 없음), `not_found` |
| VLA 응답 대기 | 회차당 VLA 추론에 쓴 벽시계 시간(`summary.json`의 `vla.wall_s`) |

누운 페트병(`too_long`)은 수거함 깊이(19 cm)보다 길어 교사도 넣지 못합니다. 모델끼리 비교할 때는 같은 시드의 회차끼리 짝지어 봅니다.

## 5. 문제 해결

| 증상 | 확인 |
|---|---|
| `준비 중...`에서 15분 넘게 멈춤 | `$RUNS/arena-chat/<이름>/run.log` 끝. 첫 실행은 확장 캐시를 받느라 오래 걸림 |
| `No module named cv2` 또는 aruco 없음 | `sudo apt install python3-opencv`(Ubuntu 24.04). 다른 OS면 Isaac 가상환경에 `opencv-contrib-python-headless` |
| 한글이 네모로 나옴, 글꼴 오류 | `sudo apt install fonts-noto-cjk` |
| Qwen 작업자 오류(`peft`, 모델 없음) | `bash mission/setup_pc.sh`의 3·5단계, `HF_HUB_OFFLINE=1`이면 기본 모델이 미리 받아져 있어야 함 |
| GPU 메모리 부족 | 다른 Isaac을 끄기(`go stop`), VLA 평가는 대화 없는 `eval_mission.py`로(두뇌를 띄우지 않음) |
| 창이 안 뜸 | `DISPLAY`(기본 `:1`)를 확인하거나 `--headless` |

## 6. 이 브랜치

- `mission` = develop의 미션 환경 + 이 폴더 + VLA 팔 정책 연결(`--arm-policy`, `--record-demos`)입니다.
- develop에 주행 개선 같은 새 변경이 들어오면 `git merge origin/develop`으로 맞춥니다.
- 새 PC에서 고친 것은 `feat/*` 브랜치로 develop에 PR을 올립니다.
