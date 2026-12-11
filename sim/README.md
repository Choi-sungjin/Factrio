# Factrio Simulation — 프로젝트 3 공통 맵 (1세트 / 4세트) + 미션 소품

현장 실물 사진과 `Project2_Turtle_Ninja` 연결 부품 규격(`maze_parts_R3_R5_M4`), 그리고 공식 `project3_isaac_assets` 미션 소품(실물 **화이트 PLA 수거함 3종**·받침대 3종·재활용품 3종·AprilTag·장애물)을 통합한 **Isaac Sim 월드·에셋·실행 스크립트**입니다.

---

## 1. 맵 및 미션 소품 구성

### A. 경기장 벽체 (`Project2_Turtle_Ninja` 동일 부품)
- **1세트(`single`, 기본값) 치수**: 기둥 중심 **`1,862 × 2,202 mm`** (외곽 `1.922 × 2.262 × 0.390 m`, 180° 점대칭)
  - 가로(남·북): `734 + 394 + 734 mm` (`720 + 380 + 720 mm` 벽판)
  - 세로(동·서): `734 + 734 + 734 mm` (`720 mm` 벽판 × 3)
  - 내부 격벽 2개: 서쪽 벽 `y = 734 mm`에서 동쪽으로 `394 mm` 돌출 / 동쪽 벽 `y = 1,468 mm`에서 서쪽으로 `394 mm` 돌출 (`380 mm` 벽판 + 끝단 `3030`)
- **4세트(`quad`, `--layout quad` 옵션)**: 동일한 경기장 4개(`set_1` SW, `set_2` SE, `set_3` NW, `set_4` NE)가 중앙 십자(`+`) 벽을 공유하는 **2×2 블록 (`3,724 × 4,404 mm`**, 외곽 `3.784 × 4.464 × 0.390 m`)
- **연결 파트**: `3030` 알루미늄 + `D60` 마운트(`Ø60 × 25 mm`), `R3` 분리형 연결기둥 + `R5` 마운트(`Ø60 × 73.55 mm`, M3 체결 볼트 6개 포함)

### B. 미션 소품 (`sim/models/props/` & `sim/config/mission_props.json`)
| 소품 | 치수 / 특징 | AprilTag (`tag36h11`, 외곽 60 mm / 흑색 48 mm) |
|---|---|---|
| **분리수거함 3개** (`recycle_bin.usda`) | **전부 화이트 PLA** (`246(W) × 196(D) × 160(H) mm`, 북쪽 벽을 따라 입구는 남쪽 `−Y`를 향함. [설치도](project3_closed_layout.png)를 반시계 방향으로 90° 돌려 맞춘 중심 좌표는 세트 남서쪽 기둥 기준으로 서쪽부터 종이팩 `(445, 2083)` · 페트병 `(933, 2083)` · 캔 `(1419, 2083)` mm) | 안쪽 뒷벽(`z = 100 mm`): **`30`(캔) · `31`(페트) · `32`(종이)** |
| **바닥 쓰레기 3종** (받침대 없음) | `can_slim` (`Ø53×134 mm`, 11g) / `pet_bottle` (`Ø65·목Ø28×210 mm`, 15g) / `paper_pack` (`55×55×95 mm`, 10g) — **바닥(`z = 0`)에 불규칙 산재 배치** (`--item-pose upright|fallen|mixed`, `--seed N`) | — |
| **동적 장애물 상자** (`obstacle_box.usda`) | 실물 6면 종이 박스 **`205 × 205 × 70 mm`** (`70×205×205 mm` 세움 기본 / `pose=flat` 변형 지원, 0.18 kg — `--obstacle bypass|blocking|dynamic` 및 `/sim/obstacle` 실시간 출현·제거) | — |

> 소품 배치 좌표는 [mission_props.json](config/mission_props.json)에 정의되어 있어, 현장 실측 좌표가 확정되면 숫자만 수정해 바로 반영할 수 있습니다.

---

## 2. 디렉터리 구조

```text
sim/
├── config/
│   ├── mission_props.json                  # 세트 내부 받침대·수거함·물품·장애물·시작 위치 설정
│   ├── project3_arena_quad_layout.json     # 4세트 벽·기둥·충돌체 명세
│   └── project3_arena_single_layout.json   # 1세트 벽·기둥·충돌체 명세
├── launch/
│   ├── run_isaac_arena.sh                  # Isaac Sim + ROS 2 실행 래퍼 (가상환경 자동 탐색)
│   └── run_isaac_arena.py                  # Standalone 실행기 (소품·시드·VLM 장면·장애물·리지 포함)
├── models/
│   ├── maze_parts/                         # D60/R5/R3 STL, parts.usd, 카펫·강의실 파노라마·실측 색상
│   ├── props/                              # 화이트 PLA 수거함, 받침대, 캔/페트/종이팩, AprilTag, 장애물 USD
│   ├── project3_arena_{quad,single}.usd    # 순수 벽체 에셋 (/Arena)
├── tools/
│   ├── build_props_usd.py                  # 미션 소품 USD 생성기
│   └── build_arena_map.py                  # 맵·미션 월드 USD·JSON·시뮬 시험용 점유 지도 생성기
└── worlds/
    ├── project3_mission_{quad,single}.usd  # 맵 + 화이트 PLA 수거함·받침대·쓰레기 3종 포함 단독 월드
    └── project3_arena_{quad,single}.usd    # 벽·바닥·조명만 있는 빈 경기장 월드 (SLAM 등)
```

---

## 3. 실행 방법 (우리 팀 & 다른 팀 공통)

```bash
cd /home/jje5976/Desktop/physical_ai/projects/Factrio

# 1) 기본 실행: 1세트(single) 맵 + 화이트 PLA 수거함·실물 쓰레기 3종 + 로봇 스폰 + ROS 2 브리지
ROS_DOMAIN_ID=43 ./sim/launch/run_isaac_arena.sh

# 2) 회차별 물품 랜덤 배치(--seed, 통 순서까지 --shuffle-bins) / VLM 단위시험 장면(--vlm-case) / 장애물 시험(--obstacle)
#    로봇은 저장된 Nav2 지도의 시작점(mission_props.json robot_start_map_xyyaw_deg)에 스폰된다. 시작 구역 안 무작위
#    스폰은 --start-jitter(이때는 로그의 map_start를 AMCL·mission start_xyyaw에 줘야 함)
ROS_DOMAIN_ID=43 ./sim/launch/run_isaac_arena.sh --seed 7 --shuffle-bins
ROS_DOMAIN_ID=43 ./sim/launch/run_isaac_arena.sh --vlm-case ambiguous   # normal | multi_normal | ambiguous | absent
ROS_DOMAIN_ID=43 ./sim/launch/run_isaac_arena.sh --obstacle dynamic     # none | bypass | blocking | dynamic (--obstacle-period 15)

# 3) 4세트(quad) 맵 실행, 다른 세트 선택(1:SW, 2:SE, 3:NW, 4:NE), 또는 소품 없는 SLAM용 빈 맵
ROS_DOMAIN_ID=43 ./sim/launch/run_isaac_arena.sh --layout quad --set 2
./sim/launch/run_isaac_arena.sh --layout quad --all-sets --no-ros --render pt
ROS_DOMAIN_ID=43 ./sim/launch/run_isaac_arena.sh --props none

# 4) 터미널 2: Factrio 브링업(ros2_control 컨트롤러) 기동
source ~/waffle_mpx/src/tools/lyrical_env.bash && source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=43
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch factrio_bringup robot.launch.py mode:=isaac
```

### 전체 미션 (Isaac + 브링업 + 서치 + Nav2 + gpt_action + mission_node 한 번에)
```bash
sim/launch/isaac_mission.sh --seed 7 --shuffle-bins          # 끝나면 Ctrl-C (전부 정리)
NO_START=1 BAG=1 sim/launch/isaac_mission.sh --seed 7        # 스택만 띄우고 bag 기록, 시작은 직접
```
- Nav2 지도는 실물 지도(`project3_arena_real.yaml`)를 그대로 쓴다. Isaac 월드 ↔ 지도 변환은 `mission_props.json`의 `map_from_set`(약 ±3 cm). `maps/project3_arena_single_sim.yaml`은 월드 좌표라 미션 좌표(서치 뷰포인트·통 칸)와 90° 어긋나므로 미션에 쓰지 않는다.
- `/sim/ground_truth`는 지도 좌표(`map`), `/sim/items`는 월드(`items`)와 지도(`items_map`) 좌표를 함께 낸다. `/sim/reset_robot`은 스폰 자세로 `/initialpose`도 다시 보낸다.
- 미션·gpt_action의 동작 대기·시간 초과는 ROS 시간(`/clock`)을 따른다. `mission_node`는 시작 때 `/clock` 속도를 START 이벤트에 남기고 `min_clock_rate`(기본 0.5) 미만이면 움직이지 않는다. 이 값은 시뮬레이션 속도 배수가 아니라 시작 허용 하한이다.
- 전체 미션 실행은 카메라 렌더를 기본 5 Hz로 제한하고 on-demand로 켜며, 10초마다 RTF와 stage별 시간을 출력한다. 컴퓨터 사양에 따라 `SIM_CAM_HZ`, `SIM_PI_HZ`, `SIM_RENDER_ON_DEMAND`, `SIM_PROFILE`을 조정한다. RGB-D는 5 Hz로 전달되므로 시뮬레이터와 ROS 노드가 따라갈 수 있는지 프로파일로 확인한다.
- 기록: `logs/isaac_runs/<시각>/`(노드별 로그, `command.txt`, `BAG=1`이면 `bag/`). 시뮬 결과는 실물 성공률에 합산하지 않는다.

### 주행 중 실시간 동적 장애물 출현 · 제거 (`/sim/obstacle` / `toggle_obstacle.py`)
```bash
# CLI 헬퍼로 프리셋 위치에 장애물 출현(길막) / 제거 / 주기적 반복(있다가 없다가)
python3 sim/tools/toggle_obstacle.py show --preset bypass        # 통로 중앙 출현 (우회 시험)
python3 sim/tools/toggle_obstacle.py show --preset blocking      # 북쪽 수거함 진입로 차단
python3 sim/tools/toggle_obstacle.py hide                        # 경기장 밖으로 즉시 제거
python3 sim/tools/toggle_obstacle.py cycle --preset bypass --on 12 --off 12

# 또는 직접 토픽 발행: 월드 좌표 (x, y) m, z >= 0 이면 yaw 각도(deg), z < 0 이면 제거
ros2 topic pub --once /sim/obstacle geometry_msgs/msg/PointStamped "{point: {x: -0.931, y: -1.252, z: 90.0}}"
ros2 topic pub --once /sim/obstacle geometry_msgs/msg/PointStamped "{point: {x: 0.0, y: 0.0, z: -1.0}}"
```

### 유광 반사 · 조명 설정 (`Project2_Turtle_Ninja --real` 1:1 동일값)
- **벽판 유광**: `ior=2.6`, `roughness=0.08` (`--panel-ior`, `--panel-rough`)
- **조명**: 강의실 360° 파노라마 `DomeLight`(`1800`, `--dome-yaw`) + 천장 `RectLight` 6개(`10000`, `0.6×1.2 m`, `z=2.6 m`)
- **렌더 모드**: `--render rt`(기본 실시간 반사) / `--render pt`(PathTracing `spp=16` + OptiX 디노이저)
