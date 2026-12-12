# Factrio — Gemini Robotics-ER 2 브랜치

바닥의 쓰레기를 찾아 분리수거 통에 넣는 TurtleBot3 + OpenMANIPULATOR-X 미션입니다. 이 브랜치는 대상 확인·집기·하역 판단을 **Gemini Robotics-ER 2**(`gemini-robotics-er-2-preview`)로 처리하는 구성이고, main과 합치지 않고 태그(`gemini-robotics-er-2-v1` …)로 버전을 남깁니다.

| 항목 | 이 브랜치 |
|---|---|
| 대상 확인·집기·하역 | `gemini_action_node` (Gemini 대상 픽셀 + cuRobo RAG 호 궤적) |
| 탐색 | 스크립트 서치(depth 덩어리 검출) + 뷰포인트 계획, VLM은 후보 확인만 |
| 이동 | SLAM 지도 + Nav2(SmacPlannerLattice + MPPI) + 로봇 쪽 approach controller |
| 안전 | C++ `ActionAdapter`(관절·작업공간 검사), 로봇 로컬 `bumper_guard`, 배터리 정지 |

## 결과

시연 영상·bag: [Google Drive — Project3_분리수거로봇 / gemini-robotics-er-2-preview](https://drive.google.com/drive/folders/1woPJ45JYxRK_MKDk4U6nT8W8R9dplAl_) (`Gemini-robotics-er.mp4`, `gemini-robotics-er-2-preview_bag.zip`)

실물 평가 전체 공정 1회 (`run_1797070972`, 2026-12-12 19:22, `RUN_MODE=full_eval`, 로그 `logs/real_runs/20261212-192206/`)
- 결과: **성공 — 3/3 수거·배치 확인** (PET → 31번 통, 종이팩 → 32번 통, 캔 → 30번 통), 소요 6분 9초
- 집기: Gemini 4회 시도 중 3회 성공. PET 첫 시도는 `pick_bad_orientation`(그리퍼 폭보다 넓게 걸림) → 긴 축 방향으로 재접근해 성공
- 배치 확인: 3/3 통 안 확인(손목 영상 + depth 3D), 통 중심 대비 오차 평균 34 mm / 최대 45 mm (물체 윗면 중심 ↔ 태그로 추정한 통 중심, 태그 위치 오차 포함)
- 후보 확인: Gemini가 후보 4건 모두 쓰레기로 판정, 후보 확인 종류와 집기 때 종류 3/3 일치
- 3D 위치 재현성: 탐색 위치 ↔ 근거리 재확인 평균 20 mm / 최대 42 mm, 접근 거리 오차 평균 3 mm
- 주행: Nav2 목표 실패 4회가 있었고, 모두 재시도·접근 제어로 복구하고 회차를 마침
- 수동 개입 없음 (자율 완주)
- bag 재계산(`tools/run_recalc.py`): 배치 판정·집기 결과·후보 확인·회차 결과 12/12 MATCH

## 실행

```bash
# 실물 (PC에서; 로봇 브링업까지 SSH로 확인·기동)
VLM_BACKEND=gemini BAG=1 bash scripts/real_mission.sh

# Isaac Sim (기본 백엔드 gemini)
sim/launch/isaac_mission.sh --seed 7 --shuffle-bins
```

- `.env`에 `GEMINI_API_KEY`가 있어야 합니다. `.env`는 커밋하지 않습니다(`.env.example` 참고).
- `real_mission.sh`는 `VLM_BACKEND`를 주지 않으면 `.env`에 Gemini 키만 있을 때 gemini, OpenAI 키도 있으면 gpt를 고릅니다. 이 브랜치에서는 `VLM_BACKEND=gemini`를 붙여 실행합니다.
- 자주 쓰는 옵션: `NO_START=1`(스택만 띄우고 시작은 수동), `RUN_MODE=full_eval`(평가 회차), `FOXGLOVE=1` / `RVIZ=1`, `MISSION_ARGS="-p name:=value ..."`. 전체 목록은 `bash scripts/real_mission.sh -h`.
- 수동 시작: `ros2 topic pub --once /mission/start std_msgs/msg/String "{data: '시작'}"`, 중단: `/mission/abort`.

## 노드 구성

rqt_graph처럼 둥근 상자는 노드, 네모 상자는 토픽, 점선은 액션·서비스(요청하는 쪽 → 서버)입니다. 로봇(RPi) 노드는 `ros2 launch factrio_bringup robot.launch.py`, PC 노드는 `scripts/real_mission.sh`가 띄웁니다.

**① 센서·인식 데이터 흐름**

```mermaid
flowchart LR
  classDef robot fill:#e8f0fe,stroke:#4a6fb5,color:#111
  classDef pc fill:#e9f7ef,stroke:#3c8d5a,color:#111
  classDef topic fill:#fff,stroke:#999,color:#333

  D435(["realsense2_camera<br/>손목 D435"]):::robot --> RELAY(["rgbd_relay_node"]):::robot
  PICAM(["pi_camera_relay_node<br/>앞 Pi 카메라"]):::robot
  LIDAR(["coin_d4_driver<br/>LiDAR"]):::robot
  HW(["ros2_control"]):::robot

  RELAY --> T_RGBD["/rgbd/frame"]:::topic
  PICAM --> T_TAG["/pi_cam/bin_tag_pose"]:::topic
  LIDAR --> T_SCAN["/scan"]:::topic
  HW --> T_STATE["/odom · /joint_states<br/>/battery_broadcaster/values"]:::topic

  T_SCAN --> SCANF(["scan_range_filter"]):::pc --> T_SCANCM["/scan_cm"]:::topic
  T_RGBD --> SEARCH(["trash_search_node"]):::pc
  SEARCH --> T_TARGETS["/trash_search_node/targets"]:::topic
  SEARCH --> T_CAND["/trash_search_node/candidate_frame"]:::topic
  T_CAND --> GEMINI(["gemini_action_node<br/>Gemini Robotics-ER 2"]):::pc
  T_RGBD --> GEMINI
  T_TAG --> GEMINI
  GEMINI --> T_CC["/gpt_action/candidate_check"]:::topic

  T_RGBD --> MISSION(["mission_node"]):::pc
  T_TAG --> MISSION
  T_SCANCM --> MISSION
  T_STATE --> MISSION
  T_TARGETS --> MISSION
  T_CC --> MISSION

  T_SCAN --> NAV(["Nav2"]):::pc
  T_STATE --> NAV
  T_TARGETS --> NAV
```

**② 판단·명령 흐름**

```mermaid
flowchart LR
  classDef robot fill:#e8f0fe,stroke:#4a6fb5,color:#111
  classDef pc fill:#e9f7ef,stroke:#3c8d5a,color:#111
  classDef topic fill:#fff,stroke:#999,color:#333

  MISSION(["mission_node<br/>상태머신"]):::pc
  GEMINI(["gemini_action_node<br/>cuRobo RAG · ActionAdapter"]):::pc
  SEARCH(["trash_search_node"]):::pc
  VP(["viewpoint_planner_node"]):::pc
  NAV(["Nav2<br/>TrashMarkLayer"]):::pc
  APPROACH(["approach_controller_node"]):::robot
  BUMPER(["bumper_guard_node"]):::robot
  HW(["ros2_control<br/>arm · gripper · base"]):::robot

  MISSION --> T_INS["/gpt_action/instruction"]:::topic --> GEMINI
  GEMINI --> T_RES["/gpt_action/result"]:::topic --> MISSION
  MISSION --> T_BIN["/mission/bin_marks"]:::topic --> NAV
  MISSION --> T_EV["/mission/events"]:::topic

  MISSION -. "capture · mark · reset" .-> SEARCH
  MISSION -. "next_viewpoint" .-> VP
  MISSION -. "navigate_to_pose · compute_path · spin" .-> NAV
  MISSION -. "approach_point" .-> APPROACH
  GEMINI -. "approach_point" .-> APPROACH
  MISSION -. "follow_joint_trajectory" .-> HW

  GEMINI --> T_JT["/arm_controller · /gripper_controller<br/>joint_trajectory"]:::topic --> HW
  NAV --> T_CMD["/cmd_vel"]:::topic
  APPROACH --> T_CMD
  T_CMD --> BUMPER --> T_GUARD["/cmd_vel_guarded"]:::topic --> HW
```

파란 상자는 로봇(RPi), 초록 상자는 PC에서 실행됩니다.

- 카메라 영상을 Wi-Fi로 계속 끌어오지 않도록 `rgbd_relay_node`는 로봇에서 실행하고, 촬영할 때만 구독합니다.
- `pi_camera_relay_node`는 `/pi_cam/bin_tag_pose`를 구독할 때만 카메라를 켭니다(태그 읽을 때만).
- `bumper_guard_node`가 모든 `/cmd_vel`을 받아 LiDAR 앞뒤 통로가 가까우면 직진 성분만 0으로 만들고 `/cmd_vel_guarded`로 넘깁니다.
- 모든 노드의 결과 이벤트는 `mission_node`가 `/mission/events`로 내보내고, 런처가 bag(`BAG=1`)과 `logs/real_runs/<stamp>/`에 남깁니다.

| 패키지 | 역할 |
|---|---|
| `factrio_bringup` | 로봇 launch, 컨트롤러·모터 보정 설정, FastDDS Wi-Fi 설정 |
| `factrio_description` | URDF/xacro (손목 D435, Pi 카메라 포함) |
| `factrio_base_controller` | 회전은 자이로, 직진은 엔코더로 계산하는 diff-drive 컨트롤러 |
| `factrio_navigation` | Nav2 파라미터·지도, `TrashMarkLayer`(쓰레기·통 costmap), approach controller, bumper guard |
| `factrio_perception` | RGB-D 릴레이, 바닥 쓰레기 검출·등록(`trash_search_node`), Pi 카메라 태그 |
| `factrio_policy` | `gemini_action_node` / `gpt_action_node`, cuRobo RAG 궤적 DB, `ActionAdapter` |
| `factrio_mission` | `mission_node` 상태머신, `viewpoint_planner_node` |
| `factrio_manipulation` | 해석적 IK, 팔 jog |
| `factrio_interfaces` | msg / srv / action |

## 미션 흐름

한 회차는 `/mission/start`부터 결과 이벤트(`SUCCESS` / `FAIL` / `HOLD_STOP`)까지입니다. 모든 단계가 같은 회차 ID로 `/mission/events`와 `logs/real_runs/<stamp>/mission.log`에 남습니다.

### 0. 시작 점검
- Nav2 액션 서버와 로봇 하드웨어 토픽(`/arm_controller/...`, `/joint_states`) 연결을 확인한 뒤 시작합니다(Wi-Fi DDS 연결에 10–30 s 걸림).
- 배터리 11.7 V 미만이면 시작을 거부합니다. 주행 중 4 s 중앙값이 11.6 V 아래로 떨어지면 정지합니다.
- Isaac은 `/clock` 속도가 `min_clock_rate`(0.5) 미만이면 시작을 거부합니다.

### 1. 서치 (스크립트, VLM 아님) — `SEARCH`
- 시작점 V1에서 제자리 스캔 9장 → Nav2로 V2 → 스캔 7장을 찍습니다(`sim/config/search_scan_plan.json`, 커버리지 실측 97.5 %).
- `trash_search_node`: depth와 촬영 시각 TF를 지도 좌표로 바꾸고, 바닥면을 맞춘 뒤 2 cm 이상 솟은 덩어리를 후보로 등록합니다. 벽·칸막이 근처, 25 cm 넘는 덩어리, 등록된 통은 제외합니다.
- 새 후보 영상은 `gemini_action_node`가 확인합니다(쓰레기인지, 종류는 무엇인지 → `/gpt_action/candidate_check`).
- 필요한 개수보다 열린 후보가 적으면 `viewpoint_planner_node`에 다음 뷰포인트를 물어 탐색합니다(최대 12곳, 480 s).
- 빈손으로 Nav2를 주행할 때는 팔을 높이 접고 joint1을 흔들며 주행 중에도 촬영합니다.

### 2. 통 찾기 — `LOC3D`
- 통 위치는 고정 좌표를 쓰지 않습니다. AprilTag를 TF로 지도에 등록하고 평균을 냅니다(0.65 m 이하에서 읽은 태그만).
- 카메라 선택: 빈손이면 손목 D435, 물건을 들고 있으면 앞쪽 Pi 카메라를 씁니다(든 물체가 손목 시야를 가림). Pi 카메라는 태그를 읽을 때만 켭니다.
- 등록된 통은 `/mission/bin_marks` → Nav2 `bin_layer`에 실제 246 × 196 mm 상자로 그립니다(LiDAR는 통 옆벽만 보기 때문).
- 못 읽은 통은 동쪽 벽 관측 위치에서 먼저 읽고, 없으면 배달할 때 그 칸 정면에서 읽습니다.

### 3. 이동·접근 — `NAV`
- 가까운 후보부터 Nav2로 45 cm 앞까지 갑니다. 쓰레기는 `TrashMarkLayer`로 costmap에 원판으로 그려서 피해 갑니다(LiDAR보다 낮아 안 보이기 때문).
- 마지막 22 cm는 로봇의 `approach_point`로 직진합니다. 이때만 대상 표시를 costmap에서 뺍니다.
- Nav2 구간 전 계획 경로 방향과 45° 넘게 어긋나면 먼저 제자리 회전합니다. 회전 원은 LiDAR로 검사합니다.
- 갇힘·실패 대응:
  - 같은 자리에서 Nav2가 3번 실패하면 검사된 탈출을 하고, 그래도 안 되면 `HOLD_STOP STUCK`입니다.
  - 대상별 예산은 300 s, Nav2 목표 5개, 접근 방향 3개입니다. Nav2가 못 간 곳은 20 s 동안 제외합니다.
  - 후진은 후방 띠(지도 벽·등록 쓰레기·/scan)가 비었을 때만 짧게 합니다.

### 4. 재확인·집기 — `VERIFY` / `PICK`
- `look` 자세 depth로 다시 확인합니다. 가리면 joint1을 ±0.30/±0.55로 돌려 봅니다. 빈 바닥이면 `gone`입니다.
- `gemini_action_node`가 손목 영상과 지시로 대상 픽셀을 받고, depth로 3D 위치를 구합니다. cuRobo RAG DB에서 호 궤적을 고르고, `ActionAdapter`가 관절·작업공간 범위를 검사한 뒤에만 팔로 보냅니다.
- 누운 물체가 그리퍼 폭보다 넓게 걸리면 `pick_bad_orientation`, 팔이 안 닿으면 `pick_out_of_reach`로 답합니다. 그러면 미션이 축 방향으로 다시 접근합니다.
- 쥠 판정은 그리퍼 전류(실물: 빈손 ≤ 0.011 A, 쥠 ≈ 0.21 A)와 손목 영상 확인으로 합니다. 운반 중에는 그리퍼를 닫은 채로 두고 10 Hz로 낙하를 감시합니다.

### 5. 운반·하역 — `NAV` / `PICK`
- 통 태그 법선 방향으로 0.40 m 앞까지 Nav2로 이동합니다(통 목표는 정밀 도착 판정 xy 5 cm / yaw 0.12 rad).
- 남쪽 칸(벽과 칸막이 사이)은 고정 대기 위치까지 Nav2로 가고, 이후 칸 안으로 직진해 옆으로 팔을 뻗어 놓습니다. 칸 안은 costmap 대신 LiDAR(`/scan_cm`)로 검사합니다.
- 통 구간이 실패하면 한 번 더 시도합니다. 그래도 안 되면 바닥에 내려놓고 후보로 다시 등록한 뒤 다음 물체로 넘어갑니다.

### 6. 배치 확인 — `VERIFY`
- 놓은 뒤 새 손목 영상으로 Gemini가 통 안에 들어갔는지 답하고 물체 픽셀도 줍니다. 그 픽셀 주변 depth로 물체 3D 위치를 구합니다.
- 통 상자(+2 cm) 안이면 `VERIFY camera_confirmed`이고 통 중심 대비 오차(mm)를 기록합니다. 3D가 없으면 `UNVERIFIED`입니다.

### 7. 종료
- `SUCCESS`: 지정 개수를 모두 놓고 새 관측으로 확인했을 때만 냅니다. 일부만 했으면 `FAIL ... partial`, 0개면 `HOLD_STOP`입니다.
- 남은 할 일이 없는데 개수가 모자라면 실패·skip 대상을 다시 여는 재시도 패스를 거칩니다(`retry_passes` 3).

## 기록·재현

| 위치 | 내용 |
|---|---|
| `logs/real_runs/<stamp>/` | 노드별 로그, `mission.log`(원문), `summary.md`(물품별 요약, `tools/mission_digest.py`), `command.txt`, `bag/` |
| `logs/isaac_runs/<stamp>/` | Isaac 회차 (같은 구조) |
| `logs/search_runs/<run_id>.json` | 서치 촬영별 검출 결과 |

- 실행 중 보기: `tools/mission_view.py -f <run_dir>` (런처가 자동으로 띄움)
- bag 재계산: `tools/run_recalc.py <bag|mission.log>` — 배치 판정, 집기 결과, 회차 결과를 원출력으로 다시 계산해 MATCH/MISMATCH를 냅니다.
- bag에는 `/pi_cam/compressed`를 넣지 않습니다(구독만으로 카메라가 켜짐). 대신 `/pi_cam/record/compressed`를 기록합니다.

## 주요 설정 파일

| 파일 | 내용 |
|---|---|
| `ros2_ws/src/factrio_policy/config/gemini_action.yaml` | Gemini 모델, 집기·하역 파라미터 |
| `ros2_ws/src/factrio_navigation/config/nav2_params.yaml` | Nav2 (footprint 285 × 310 mm, costmap 레이어) |
| `ros2_ws/src/factrio_perception/config/trash_search.yaml` | 검출 기준, 제외 영역 |
| `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml` | 바퀴·자이로 보정, 속도 한계 |
| `sim/config/search_scan_plan.json`, `sim/config/mission_props.json` | 서치 자세·뷰포인트, 시뮬 배치 |

footprint를 바꿀 때는 `nav2_params.yaml`, 미션 `footprint_xxyy`, `trash_search.yaml`을 함께 바꿉니다.

## 빌드

```bash
cd ros2_ws
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
```

로봇 패키지를 바꾼 뒤에는 `scripts/sync_robot.sh`로 로봇 `~/Factrio`에 동기화·빌드하고 브링업을 다시 띄웁니다.

## 관련 문서

- [docs/experiments/code-comment-evidence.md](docs/experiments/code-comment-evidence.md) — 파라미터·동작을 왜 바꿨는지 날짜별 실험 기록
