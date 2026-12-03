# 대화형 Isaac 경기장 — 한국어로 말하면 생각하고 움직이는 분리수거 로봇

프로젝트 3 경기장(`sim/launch/run_isaac_arena.py`, 1세트 단독 맵, 실물 스캔 소품)에서 로봇에게 한국어로 말하면, 증류한 Qwen2.5-1.5B 두뇌가 상황을 보고 다음 행동을 하나씩 골라 수행합니다. 예를 들면 "맵을 순찰해줘", "분리수거할 대상들이 무엇이 있어?", "페트병만 분리수거해줘", "캔 있으면 집고 없으면 순찰해", "멈춰"가 있습니다.

- 생각하는 고리: 메시지 하나에 두뇌를 최대 8번 부릅니다.
  1. 두뇌가 생각을 쓰고 행동 하나를 고릅니다.
  2. 로봇이 그 기술을 실행합니다.
  3. 실행 결과(성공·실패와 이유)를 보고 다시 생각합니다.
  4. 할 일이 끝나면 답하거나 되묻습니다.
- 기술: patrol(순찰), survey(찾기), look_around(둘러보기), scan_bins(수거함 AprilTag 읽기), sort(분리수거, 종류 지정), pick(집기), place(수거함·바닥에 놓기), find(그 앞으로 가서 보여 주기), goto(시작·가운데·수거함 앞), reset(재배치), wait(15초 기다리기)
- 분리수거 안의 재질·수거함 판단은 별도로 증류한 Qwen 계획기(`learning/planner`, 경기장 프롬프트)가 맡습니다.
- 작업 중 "멈춰"는 다음 갱신에서 멈춥니다. "지금 뭐해?"는 바로 답하고, 다른 메시지는 작업이 끝난 뒤 처리합니다.

## 경기장 설정 (`arena_mission.py`, v5: 도면 배치)

| 항목 | 내용 |
|---|---|
| 맵 | 1세트 단독(`--layout single`). 고정 종이 상자는 없음(`--static-boxes 0`). 도면은 이 경기장을 반시계 90° 돌린 것(도면 동쪽 벽 = 시뮬 북쪽 벽) |
| 수거함 | 도면대로 동쪽 벽 3칸에 고정. 어느 칸이 캔(태그 30)·페트병(31)·종이팩(32)인지는 매번 무작위(`--bin-shuffle`)라서 손목·Pi 카메라로 AprilTag를 읽어야 앎. 두뇌에는 "동쪽 벽 수거함 중 남쪽에서 N번째"로 알려 줌 |
| 쓰레기 배치 | 도면의 수거 1·2·3 자리 ±15 cm에 캔·페트병·종이팩을 매번 무작위로 배정(`--spots`) |
| 쓰레기 크기 | 실물 스캔 소품 기준(캔 133 mm·Ø53, 페트병 170 mm·Ø53, 종이팩 118×37×50 mm)에 높이·굵기 배율 변화(`SCALE_RANGE`) |
| 누운 쓰레기 | 50%(`--lying-p`). 캔·종이팩은 축 방향에서 몸통 가운데를 집음. 누운 페트병은 수거함 깊이(19 cm)보다 길어 넣지 못한다고 보고 |
| 놓침 | 시험 조건 `--pick-drop-p 0.5`: 집을 때마다 50%로 놓치고, 물체는 경기장 안 0.3~0.5 m 밖으로 튕겨 나감(공중에 떠도 물리로 떨어짐). 다시 찾아 여러 번 재시도 |
| 동적 장애물 | 70×205×205 mm 종이 상자 1개. 미션마다 한 번 로봇이 가려는 경로 1.2~2.0 m 앞에 나타나 20초 보이고 60초 사라지기를 반복(`--dyn-mode mission --dyn-on-s 20 --dyn-off-s 60`) |
| 라이다 코스트맵 | 가상 LDS-03(360°, 1° 간격, 높이 약 17 cm)이 벽·기둥·칸막이·상자를 봄. 지도로 설명되지 않는 점은 동적 장애물로 격자에 두고, 사라진 뒤에도 20초 기억(`MAP_MEMORY_S`). 앞으로 갈 경로가 막히면 A*로 다시 계획하고, 길이 없으면 상자가 보이는 시간 + 기억 시간 + 8초(기본 48초)까지 기다림. 상자 기억을 빼도 길이 없으면 상자 탓으로 보지 않고 경로 없음으로 처리 |
| 충돌 | 차체 모서리가 벽·상자에 4 cm 안으로 다가가면 비상 정지(`ESTOP_M`). 닿으면 감점으로 세고 두뇌에 알림 → 두뇌는 답할 때 보고해야 함 |
| 분리수거 순서 | 순서를 말하지 않으면 로봇→쓰레기→수거함 경로 비용이 낮은 것부터(`--cost-order`). "큰 것부터"처럼 말하면 그 순서 |
| 접근 경로 없음 | 누운 쓰레기에 다가갈 길이 없으면 뒤로 물러날 수 있을 때 후진해서 다시 계획, 아니면 다른 길로 돌며 손목 카메라로 둘러봐 다시 찾음 |
| 집기 재시도 | `pick_failed`·`no_path`·`blocked`면 다시 보고 대기 거리·접근 방향을 바꿔 경로 재계획. 그래도 안 되면 이유·시도 횟수를 두뇌에 알림 |
| 넣기 | 수거함 턱에서 0.45→0.25 m 사이 비어 있는 첫 지점에서 정렬한 뒤 0.16 m까지 다가가 넣음(`BIN_PRE`, 칸막이 끝과 가까운 칸 대응) |
| 팔 | 프로젝트 3 관절 한계에서 높이별로 IK가 닿는 자세 표(`GRASP_TABLE_P3`, `LYING_TABLE_P3`). 놓기는 수거함 바닥 위 3 cm |

## 실행

필요한 것:
- Isaac Lab 6.1 가상환경(`ISAAC_PY`)
- 로봇 URDF·USD(`ROBOT_DIR`의 `factrio.urdf`, `waffle.usda`): develop `factrio_description`을 `use_sim:=true`로 xacro한 URDF를 `make_p3_usd.py`로 변환
- 어댑터 두 개: 계획기(`PLANNER`), 두뇌(`BRAIN_CKPT`, 기본 `student-brain-v5`)
- LeRobot 가상환경(transformers + peft, `LEROBOT_PY`). 또는 Qwen 작업자를 다른 PC GPU에서(`go.sh --remote`)
- 한글 글꼴 `fonts-noto-cjk`

### 한 줄로: `go.sh`

```bash
sim/arena_chat/go.sh                        # 경기장을 띄우고 대화 창을 엶(이미 떠 있으면 대화 창만)
sim/arena_chat/go.sh 분리수거해줘             # 띄운 뒤 미션 메시지를 보내고 끝날 때까지 기다림
sim/arena_chat/go.sh --fast "캔 분리수거해줘" "시작 위치로 돌아가"   # 빠른 모드, 메시지 여러 개
sim/arena_chat/go.sh --headless --seed 11 --pick-drop-p .5 분리수거해줘   # 창 없이, 시험 조건
sim/arena_chat/go.sh status | stop | chat   # 상태 / 끄기 / 떠 있는 경기장에 대화 창만
```

- Qwen 작업자는 기본으로 자동 선택합니다. 원격(`GO_REMOTE_HOST`)에 같은 이름의 어댑터가 있고 GPU가 3.5 GB 이상 비어 있으면 원격, 아니면 이 PC입니다(`--local`, `--remote`로 고정).
- 셸에 `go() { bash <저장소>/sim/arena_chat/go.sh "$@"; }`를 넣어 두면 `go 분리수거해줘`로 씁니다.

### 나눠서

```bash
sim/arena_chat/chat_arena.sh            # Isaac 창 + 두뇌(생각 모드). 이미 떠 있으면 안내만 하고 끝남
BRAIN_FAST=1 sim/arena_chat/chat_arena.sh   # 빠른 모드(생각 없이 행동만)
BRAIN=gpt sim/arena_chat/chat_arena.sh      # GPT-6.2 Sol(사진을 보는 VLM, ~/.config/openai.env)
python3 sim/arena_chat/robot_chat.py        # 대화 창(끊기면 자동으로 다시 붙음)
sim/arena_chat/live_test.sh                 # 대표 명령 실시험(v5)
```

- 대화 창에는 매 턴 `(생각)`, `→ 행동`, `· 결과`가 보이고, 메시지가 끝나면 `⏱ 전체 = 생각 + 수행` 시간이 찍힙니다.
- 작업마다 2배속 영상이 `$RUNS/arena-chat/<이름>/tasks/NNN_<기술>.mp4`로 남습니다.
- 대화 없이 미션만 돌리거나 시험할 때는 `run_arena.sh`를 씁니다.
  - `--dyn-test`: 상자 충돌·우회
  - `--size-fixed min|max`: 크기 범위 끝
  - `--lying-fixed all`: 모두 누운 배치

## 주의

- GPU 8 GB에는 Isaac + 작업자(계획기·두뇌 어댑터 함께 3.3 GB) 한 벌만 들어갑니다. 두 개를 띄우면 둘 다 멈춥니다(`chat_arena.sh`가 막음).
- 학생 두뇌는 지난 대화 없이 학습했습니다. 그래서 Isaac에서도 지난 대화를 넣지 않습니다(넣으면 엇나감). 필요한 정보는 상태(world)에 있습니다.
- 인식은 아직 대역입니다: 시야·가림을 계산한 정답 위치에 잡음을 섞습니다. 실물 검출기는 이 자리에 붙입니다.
- 결과와 한계는 `docs/experiments/thinking-brain/RESULTS.md`(v2), `docs/experiments/thinking-brain-v3/RESULTS.md`(v3, 누운 쓰레기 재시도), `docs/experiments/thinking-brain-v5/RESULTS.md`(v5, 도면 경기장)를 보세요.
