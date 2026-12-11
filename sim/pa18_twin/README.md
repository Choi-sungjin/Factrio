# pa18 디지털 트윈 (PC)

pa18 없이 미션 노드를 실물과 같은 토픽 구성에서 실제 모드(`dry_run:=false`)로 돌려 보는 PC 환경이다.
pa18에 보낼 크로스 빌드 실행 파일(aarch64)도 QEMU로 여기에 붙여 같은 시험을 할 수 있다.
도메인은 `ROS_DOMAIN_ID=43`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`라서 실물 로봇(도메인 18)과는 통신하지 않는다.

## 구성

| 구성 요소 | 하는 일 | pa18에서 대응하는 것 |
|---|---|---|
| Isaac 경기장 `sim/launch/run_isaac_arena.sh` | 1세트 경기장 + 소품 3종. `/clock`, `/scan`, `/camera/color/*`, `/camera/aligned_depth_to_color/image_raw`, `/isaac/joint_states` | 실물 센서·모터 |
| 로봇 모델 `~/waffle_mpx/simulation/factrio_dev` | factrio_description(develop)을 `use_sim:=true`로 뽑은 URDF·USD. 손목 D435, 차체 Pi 카메라, joint1 ±π | 같은 description |
| `pa18_twin.launch.py` | robot_state_publisher + ros2_control(topic_based) + 제어기 4개(joint_state_broadcaster, diff_drive_controller, arm_controller, gripper_controller) | 브링업 `br` |
| `rgbd_relay_node` | 컬러 JPEG + 정렬 깊이 PNG → `/rgbd/frame` 5 Hz | 같은 노드 |
| `brain_server.py` (`BRAIN_LAZY_QWEN=1`) | `/v1/classify`(SmolVLM2), `/v1/rag/*`. Qwen은 첫 `/v1/turn` 때 올린다(VRAM 절약) | PC 두뇌 서버 |
| `brain_mission_node` | `dry_run:=false use_sim_time:=true`. x86 빌드 또는 크로스 빌드 aarch64(QEMU 컨테이너) | 같은 노드 |

VRAM은 Isaac 약 2 GB + 분류 모델 약 1 GB + 화면 약 1 GB로 3 GB대다.

## 사용법

```bash
sim/pa18_twin/twin.sh up --item-pose fallen --seed 3 --pose=-0.10,-0.45,150   # 값이 -로 시작하면 --pose= 형태로
sim/pa18_twin/twin.sh pick '{"scan":true,"stop_after":"plan","kind":"any","profiles":["linear"]}' 600   # 바퀴 안 움직임
sim/pa18_twin/twin.sh pick '{"scan":true,"kind":"any","profiles":["quintic"],"place_back":true}'
sim/pa18_twin/twin.sh mission arm64    # 미션 노드를 크로스 빌드 aarch64 실행 파일로 바꾸기(tools/pa18_cross 먼저)
sim/pa18_twin/twin.sh mission x86      # 다시 PC 빌드로
sim/pa18_twin/twin.sh status | down
```

로그와 결과(`pick_*.json`)는 `~/.cache/factrio/twin/`에 남는다.

## 주행 스택(Nav2·SLAM) 시험

```bash
sim/pa18_twin/twin.sh up --item-pose fallen --seed 3 --obstacle bypass   # 상자(205 mm)가 있는 장면
sim/pa18_twin/twin.sh nav explore-localize      # 탐사 → 지도 저장(~/.cache/factrio/twin/maps) → 탐사 끝 자세로 localize
sim/pa18_twin/twin.sh nav explore-script arena_e2l   # pa18용 explore_then_localize.sh를 컨테이너에서 그대로(지도 이름을 따로 줘서 기준 지도 arena는 그대로)
NAV_BACKEND=nav2 sim/pa18_twin/twin.sh mission x86
sim/pa18_twin/twin.sh nav check check_self_filter        # a
sim/pa18_twin/twin.sh nav check check_goals -p goals:="'x,y,yaw;...'"   # b
sim/pa18_twin/twin.sh nav check check_obstacle -p mode:=crossing -p goal_x:=.. -p goal_y:=..   # c (sudden이면 d)
sim/pa18_twin/twin.sh nav check check_mux       # e
sim/pa18_twin/twin.sh nav check check_edge -p cases:=f1,f2,f3,f4    # f5·f6은 따로, 끝나면 nav restart
sim/pa18_twin/twin.sh nav check check_pick -p label:=nav2           # g
sim/pa18_twin/twin.sh nav restart               # localize 스택을 지금 자리에서 다시
```

Nav2 스택은 resolute amd64 컨테이너(`tools/pa18_cross/Dockerfile.nav`, pa18과 같은 Nav2 1.5.3)에서 호스트 네트워크로 돈다.
`nav restart`는 `maps/map_world.json`(저장 지도를 경기장 벽에 맞춘 지도↔월드 변환, 평균 벽 거리 2.1 cm)이 있으면
`/sim/ground_truth`로 시작 자세를 잡는다. 노드를 죽인 시험 뒤에는 TF로 읽은 자세가 틀릴 수 있다.

## 시간에 대해

카메라 3대를 RTX로 렌더링해서 시뮬은 실시간의 약 0.43배로 돈다. 미션 노드는 `use_sim_time:=true`면 대기·시간 제한을 `/clock` 기준으로 재므로 배율과 상관없이 맞게 동작한다(실물에서는 지금처럼 단조 시계).
결과에 찍히는 시간(스캔·주행·집기 초)은 시뮬 시간이다.

## 실물과 다른 점

- 시뮬 깊이는 손가락처럼 0.1 m 안쪽도 다 나온다(실물 D435는 못 낸다). `end_effector_link`의 1 cm 빨간 상자도 카메라에 보인다.
- 실물 앞 카메라 브래킷(바닥까지 내려오는 검은 마운트)이 모델에 없다. 내려놓은 캔이 그 자리로 굴러들어 오면 스캔(차체 영역 제외)과 정면 검출 모두 놓친다.
- 시뮬 제어기는 linear 방식도 단계마다 0.01 rad 안으로 도착한다. 실물 linear는 0.055~0.135 rad를 남기고 다음 단계로 넘어갔다. 방식별 절대 시간 비교는 실물에서 다시 재야 한다.
- 누운 캔은 놓은 뒤에도 굴러서, 같은 요청 안에서 방식을 이어 시험하기 어렵다. 방식 비교는 요청 하나에 방식 하나씩 보낸다.
- 분류기(SmolVLM2)는 찌그러진 종이팩을 `none`으로, 페트병을 `can`으로 보는 일이 잦다. 1 m 넘게 떨어진 작은 물체는 실행마다 결과가 갈린다.

## 시뮬 쪽 고친 것

- `run_isaac_arena.py`: `/sim/obstacle`을 받으면 상자 속도를 `set_velocities([[0]*6])`로 줘서 Isaac 6.x에서 예외 → 시뮬이 통째로 꺼졌다.
  선속도·각속도를 따로(N×3) 넘기고, 처리 중 예외가 나도 시뮬이 꺼지지 않게 감쌌다.
- `/sim/obstacle` 규약: z < 0이면 숨기기라 방향은 0~360°로 보낸다(검사 라이브러리가 맞춘다).

## 트윈에서 찾아 고친 것

| 증상 | 고친 것 |
|---|---|
| 노드가 벽시계로 기다려 시뮬(0.43배)에서 팔이 도착하기 전에 넘어감 | 미션 시계 `mnow()`/`msleep()` — `use_sim_time`이면 `/clock`, 아니면 단조 시계 |
| 구석 물체에 A*가 벽 밖을 5.6 m 돌아가는 경로를 만듦 | 라이다 광선이 지나간 "본 빈 칸"만 A*가 지나감(`free_memory_s`) |
| 들어갈 직진 구간에 벽이 있어도 후보로 남음 | 후보마다 Pre → P 구간을 차체(앞판·마운트 포함) 폭으로 훑어 라이다 점이 닿으면 버림 |
| 가장 가까운 물체가 구석이면 포기 | 가까운 순서로 보며 들어갈 자리가 있는 첫 물체를 고름 |
| 내려놓다 물체가 움직이면 다음 방식이 바로 실패 | 작은 보정 주행으로 다시 다가감(예상 위치에서 벗어나면 안전하게 멈춤) |
| 스캔이 바로 앞 물체를 못 봄 | 스캔이 비면 정면(lk)으로 한 번 더 보고 기존 정면 어프로치 |
| 스캔(3 cm 칸)이 어림한 축이 틀려, 도착 후 다시 돌다가 물체를 놓침 | 대상 다시 재기 `refine_target`: 팔을 물체 쪽으로 돌려 전체 해상도 깊이 점으로 위치·축·높이를 다시 잼. 차체 상자·그리퍼(link5→end_effector 둘레 6 cm)·0.11 m 안쪽 깊이는 뺌 |
| 물체가 0.31 m 안이면 첫 제자리 회전에 칠 수 있음 | 먼저 진행 방향으로 곧게 벌림(뒤 간격·전방 확인). 옆구리에 붙고 앞이 막혔으면 건너뜀 |
