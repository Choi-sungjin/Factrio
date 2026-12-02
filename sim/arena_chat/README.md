# 대화형 Isaac 경기장 — 한국어로 말하면 생각하고 움직이는 분리수거 로봇

프로젝트 3 경기장(`sim/launch/run_isaac_arena.py`, 1세트 단독 맵)에서 로봇에게 한국어로 말하면, 증류한 Qwen2.5-1.5B 두뇌가 상황을 보고 다음 행동을 하나씩 골라 수행합니다. 예를 들면 "맵을 순찰해줘", "분리수거할 대상들이 무엇이 있어?", "페트병만 분리수거해줘", "캔 있으면 집고 없으면 순찰해", "멈춰"가 있습니다.

- 생각하는 고리: 메시지 하나에 두뇌를 최대 8번 부릅니다.
  1. 두뇌가 생각을 쓰고 행동 하나를 고릅니다.
  2. 로봇이 그 기술을 실행합니다.
  3. 실행 결과(성공·실패와 이유)를 보고 다시 생각합니다.
  4. 할 일이 끝나면 답하거나 되묻습니다.
- 기술: patrol(순찰), survey(찾기), look_around(둘러보기), sort(분리수거, 종류 지정), pick(집기), place(수거함·바닥에 놓기), find(그 앞으로 가서 보여 주기), goto(시작·가운데·수거함 앞), reset(재배치), wait(15초 기다리기)
- 분리수거 안의 재질·수거함 판단은 별도로 증류한 Qwen 계획기(`learning/planner`, 경기장 프롬프트)가 맡습니다.
- 작업 중 "멈춰"는 다음 갱신에서 멈춥니다. "지금 뭐해?"는 바로 답하고, 다른 메시지는 작업이 끝난 뒤 처리합니다.

## 경기장 설정 (`arena_mission.py`)

| 항목 | 내용 |
|---|---|
| 맵 | 1세트 단독(`--layout single`). 고정 종이 상자는 없음(`--static-boxes 0`) |
| 동적 장애물 | 70×210×210 mm 상자 1개. 시뮬 10 s마다(없을 때) 25% 확률로 나타나 30~90 s 뒤 사라짐(`--dyn-p --dyn-every --dyn-life`) |
| 등장 조건 | 로봇 0.55 m·앞으로 갈 경로 0.30 m·쓰레기 0.25 m·벽 0.05 m 밖, 수거함 앞 제외 |
| 감지·주행 | 360° 시야선 3.5 m로 상자를 알게 됨. 남은 경로가 막히면 다시 계획하고, 길이 없으면 20 s 기다린 뒤 "막힘" 보고 |
| 쓰레기 크기 | 캔 107~161 mm/Ø49~57, 페트병 168~235 mm/Ø58~68, 종이팩 76~119 mm/폭 49~54 mm(가로·세로 따로) |
| 누운 쓰레기 | 30%(`--lying-p`). 캔·종이팩은 축 방향에서 몸통 가운데를 집음. 누운 페트병은 수거함 깊이(19 cm)보다 길어 넣지 못한다고 보고 |
| 팔 | 프로젝트 3 관절 한계에서 높이별로 IK가 닿는 자세 표(`GRASP_TABLE_P3`, `LYING_TABLE_P3`). 놓기는 수거함 바닥 위 3 cm |

## 실행

필요한 것:
- Isaac Lab 6.1 가상환경(`ISAAC_PY`)
- 프로젝트 3 로봇 USD(`P3_DIR`의 `waffle.urdf`, `waffle.usda`)
- 어댑터 두 개: 계획기(`PLANNER`), 두뇌(`BRAIN_CKPT`)
- LeRobot 가상환경(transformers + peft, `LEROBOT_PY`)
- 한글 글꼴 `fonts-noto-cjk`

```bash
sim/arena_chat/chat_arena.sh            # Isaac 창 + 두뇌(생각 모드). 이미 떠 있으면 안내만 하고 끝남
BRAIN_FAST=1 sim/arena_chat/chat_arena.sh   # 빠른 모드(생각 없이 행동만, 더 정확·빠름)
BRAIN=gpt sim/arena_chat/chat_arena.sh      # GPT-6.2 Sol(사진을 보는 VLM, ~/.config/openai.env)
python3 sim/arena_chat/robot_chat.py        # 대화 창(끊기면 자동으로 다시 붙음)
sim/arena_chat/live_test.sh                 # 대표 명령 실시험
```

- 대화 창에는 매 턴 `(생각)`, `→ 행동`, `· 결과`가 보입니다.
- 작업마다 2배속 영상이 `$RUNS/arena-chat/<이름>/tasks/NNN_<기술>.mp4`로 남습니다.
- 프로젝트 3 USD는 waffle-mpx-lyrical의 `tools/export_urdf.py --project3-cameras`로 만든 URDF를 `make_p3_usd.py`로 변환해 만들었습니다.
- 대화 없이 미션만 돌리거나 시험할 때는 `run_arena.sh`를 씁니다.
  - `--dyn-test`: 상자 충돌·우회
  - `--size-fixed min|max`: 크기 범위 끝
  - `--lying-fixed all`: 모두 누운 배치

## 주의

- GPU 8 GB에는 Isaac + 작업자(계획기·두뇌 어댑터 함께 3.3 GB) 한 벌만 들어갑니다. 두 개를 띄우면 둘 다 멈춥니다(`chat_arena.sh`가 막음).
- 학생 두뇌는 지난 대화 없이 학습했습니다. 그래서 Isaac에서도 지난 대화를 넣지 않습니다(넣으면 엇나감). 필요한 정보는 상태(world)에 있습니다.
- 인식은 아직 대역입니다: 시야·가림을 계산한 정답 위치에 잡음을 섞습니다. 실물 검출기는 이 자리에 붙입니다.
- 결과와 한계는 `docs/experiments/thinking-brain/RESULTS.md`를 보세요.
