# Factrio

바닥의 재활용 쓰레기(캔·페트병·종이팩)를 찾아 지정 수거함(Tag 30=can, Tag 31=pet, Tag 32=paper)에 분리수거한 뒤 시작 위치로 복귀하는 TurtleBot3 Waffle Pi + OpenMANIPULATOR-X 미션입니다. 이 브랜치는 탐색·대상 확인·3D 파지 좌표 계산·하역 판단·예외 복구 전체를 **GPT-6.2-Sol**(`gpt-6.2-sol`, OpenAI Responses API + MCP 도구) 에이전트가 단일 루프로 수행하는 구성입니다.

| 항목 | 이 브랜치 |
|---|---|
| 대상 확인·집기·하역 | `mission_agent.py` (GPT-6.2-Sol 멀티모달 추론) + `session_node.py` (MCP 백엔드 · 해석적 IK) |
| 탐색 | 3단 360° 파노라마(`scan_panorama`) → 방향별 정밀 재촬영(`inspect_bearing`) + 픽셀 3D 측정(`measure_pixel`) |
| 이동 | SLAM 지도 + AMCL + Nav2(MPPI + `TrashMarkLayer`) + 단거리 `move_base` |
| 안전 | Pi 로컬 50 Hz `lidar_estop`(C++17), 후진 전 `look_back` 바닥 확인, Nav2 `collision_monitor` |

## 결과

- **Isaac Sim 자율 완주 (`single` 레이아웃):** 3/3 수거·투입 및 시작 좌표 `stow` 복귀 자율 완주 (`logs/videos/isaac_sim_single_3d_complete.mp4`, `logs/rosbags/rosbag_single_sim_complete/` MCAP + `mission_log.jsonl`)
- **실물 로봇 스택 (Ubuntu 26.04 + ROS 2 Lyrical):** 라즈베리파이(`d435_bridge` + `pi_cam_bridge` + `lidar_estop` + `ros2_control` 5개 컨트롤러) ↔ PC Docker(`factrio:lyrical`, Nav2 + `pupil_apriltags` + Foxglove) 연동 및 멀티 프로바이더(`gpt-6.2-sol`, `claude-fable-5-2`, `gemini-4-carbon`) 실시간 실행 검증

## 분리수거 시연 영상

| 환경 | 영상 | 주요 장면 |
| --- | --- | --- |
| 실물 로봇 | [현장 영상과 실행 로그 · 10분 05초](https://drive.google.com/file/d/1HpTYADTSRxcfcg4_wU0ICCd2lgPQDqDz/view) | 로봇의 동작과 판단을 함께 보며 장애물 우회, 종이팩 집기 재시도, 복귀 과정을 확인할 수 있습니다. 한국어 해설과 자막이 있습니다. |
| Isaac Sim | [3D 시뮬레이션 · 2분 13초](https://drive.google.com/file/d/18y-pPAsfZR-9oC6nR658UHIUDqvpEoaI/view) | 시뮬레이션에서 캔·페트병·종이팩을 각 수거함에 넣고 출발 지점으로 돌아가는 과정입니다. |

두 영상은 Google Drive에서 열리며, 시청하려면 해당 파일에 대한 열람 권한이 필요합니다.

## 실행

```bash
# 1. 로봇(RPi): 하드웨어 브링업 (컨트롤러 5개 + LiDAR + E-stop + D435/Pi 카메라 + 팔 언파크)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/pi.sh start <노트북_IP>

# 2. PC(노트북): ROS 2 스택(Nav2 + 카메라 디컴프레스 + Foxglove :8766) 기동
ASTRA_PI_IP=<로봇_IP> ~/Factrio/ros2_ws/src/factrio_bringup/scripts/pc.sh

# 3. PC(노트북): AI 미션 콘솔 실행 (기본: OpenAI gpt-6.2-sol, reasoning=medium)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/console.sh --max-turns 0

# 안전 종료 (로봇 팔 파킹 후 전체 종료)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/pi.sh stop
```

- `~/Factrio/.env`에 `OPENAI_API_KEY`가 있어야 합니다(`.env`는 커밋하지 않습니다).
- 다른 모델로 실행할 때는 `--provider`를 지정합니다:
  - Anthropic (`claude-fable-5-2`, medium): `console.sh --provider anthropic --max-turns 0`
  - Gemini (`gemini-4-carbon`, medium): `console.sh --provider gemini --max-turns 0`
- 콘솔 내부 명령어: `/mission` (3종 자동 분리수거 시작), `/stop` (긴급정지), `/tokens` (토큰·비용 확인), `/reset` (대화 초기화), `/quit` (종료).
- Foxglove 접속: `ws://<노트북_IP>:8766` (레이아웃: `ros2_ws/src/factrio_mcp/config/foxglove_layout.json`).

## 노드 구성

둥근 상자는 노드(또는 에이전트 프로세스), 네모 상자는 토픽·IPC 채널, 점선은 액션·서비스·MCP 호출입니다. 로봇(RPi) 노드는 `pi.sh start`(`pi.launch.py`), PC 노드는 `pc.sh`(`pc.launch.py`), AI 에이전트는 `console.sh`(`mission_agent.py`)가 띄웁니다.

**① 센서·인식 데이터 흐름**

```mermaid
flowchart LR
  classDef robot fill:#e8f0fe,stroke:#4a6fb5,color:#111
  classDef pc fill:#e9f7ef,stroke:#3c8d5a,color:#111
  classDef topic fill:#fff,stroke:#999,color:#333

  D435(["d435_bridge<br/>손목 D435 (JPEG+zlib)"]):::robot
  PICAM(["pi_cam_bridge<br/>3층 앞 Pi 카메라"]):::robot
  LIDAR(["single_coin_d4_node<br/>LiDAR"]):::robot
  HW(["ros2_control<br/>OpenCR · Dynamixel"]):::robot

  D435 --> T_D435C["/camera/color/image_raw/compressed<br/>/camera/aligned_depth_to_color/image_raw/zlib"]:::topic
  PICAM --> T_PIC["/pi_camera/image_raw/compressed"]:::topic
  LIDAR --> T_SCAN["/scan"]:::topic
  HW --> T_STATE["/odom · /joint_states · /imu"]:::topic

  T_D435C --> DECOMP(["ros2_cam_decompress"]):::pc
  T_PIC --> DECOMP
  DECOMP --> T_RAW["/camera/color/image_raw<br/>/camera/aligned_depth_to_color/image_raw<br/>/pi_camera/image_raw"]:::topic

  T_RAW --> SESSION(["session_node<br/>pupil_apriltags · Depth 3D"]):::pc
  T_SCAN --> SESSION
  T_STATE --> SESSION

  T_SCAN --> NAV(["Nav2<br/>AMCL · MPPI · TrashMarkLayer"]):::pc
  T_STATE --> NAV

  T_D435C --> FOX(["foxglove_bridge :8766"]):::pc
  T_PIC --> FOX
  T_SCAN --> FOX
```

**② 판단·명령 흐름**

```mermaid
flowchart LR
  classDef robot fill:#e8f0fe,stroke:#4a6fb5,color:#111
  classDef pc fill:#e9f7ef,stroke:#3c8d5a,color:#111
  classDef topic fill:#fff,stroke:#999,color:#333

  AGENT(["mission_agent.py<br/>GPT-6.2-Sol (Responses API)"]):::pc
  SESSION(["session_node<br/>MCP 백엔드 · 해석적 IK"]):::pc
  NAV(["Nav2<br/>TrashMarkLayer · collision_monitor"]):::pc
  ESTOP(["lidar_estop<br/>50 Hz 로컬 E-stop"]):::robot
  HW(["ros2_control<br/>arm · gripper · base"]):::robot

  AGENT -. "JSON-RPC stdio<br/>(observe · scan · measure_pixel · grasp_at · drop_in_bin)" .-> SESSION
  SESSION --> T_LOG["/astra/codex_log · /astra/mission_markers"]:::topic
  SESSION --> T_TRASH["/trash_search_node/targets · /mission/bin_marks"]:::topic --> NAV

  SESSION -. "navigate_to_pose · compute_path" .-> NAV
  SESSION -. "follow_joint_trajectory" .-> HW
  SESSION --> T_CMD["/cmd_vel"]:::topic
  NAV --> T_CMD

  T_CMD --> ESTOP --> HW
```

파란 상자는 로봇(RPi), 초록 상자는 PC에서 실행됩니다.

- Wi-Fi 대역폭을 아끼기 위해 로봇의 `d435_bridge`와 `pi_cam_bridge`(C++20)가 컬러는 JPEG, depth는 무손실 zlib로 압축해 전송하고, PC의 `ros2_cam_decompress`가 `< 1 ms`로 디코딩해 로컬 ROS 2 토픽으로 내보냅니다.
- AprilTag(Tag 30/31/32) 인식과 3D 포즈 추정은 별도 노드 없이 `session_node` 내부에서 `pupil_apriltags`(OpenCV `SOLVEPNP_IPPE_SQUARE` fallback 포함)로 처리합니다.
- `lidar_estop`(C++17)은 로봇 로컬에서 50 Hz로 `/scan`을 감시해 장애물 근접 시 주행 명령을 즉시 차단합니다.
- `mission_agent.py`는 슬라이딩 윈도우 이미지 관리와 영구 `item_memory` / `dropped_history` 요약을 유지하며, 추론 로그와 토큰 사용량을 `/astra/codex_log`로 Foxglove에 실시간 스트리밍합니다.

| 패키지 | 역할 |
|---|---|
| `factrio_bringup` | Pi/PC/Sim 통합 launch(`pi.launch.py`, `pc.launch.py`), 기동 스크립트(`pi.sh`, `pc.sh`, `console.sh`), FastDDS 설정 |
| `factrio_camera` | C++20 손목 D435(JPEG + lossless zlib depth) 및 앞 Pi 카메라 브릿지 |
| `factrio_description` | Waffle Pi + OpenMANIPULATOR-X + 손목 D435 URDF/xacro 및 메시 |
| `factrio_estop` | C++17 라즈베리파이 로컬 50 Hz LiDAR E-stop |
| `factrio_interfaces` | 커스텀 ROS 2 메시지·액션 인터페이스 |
| `factrio_manipulation` | 로봇팔 제어 및 해석적 IK 유틸리티 |
| `factrio_mcp` | `mission_agent.py`(OpenAI/Anthropic/Gemini), `mcp_server.py`, `session_node.py`, `ros2_cam_decompress`, `AGENTS.md` |
| `factrio_navigation` | Nav2 파라미터(`nav2_params.yaml`), `TrashMarkLayer`(쓰레기·수거함 costmap 레이어), 경기장 지도 |
| `turtlebot3_manipulation_hardware` | OpenCR/Dynamixel `ros2_control` 하드웨어 인터페이스 (ROS 2 Lyrical 6.x 포팅) |
| `vendor` | `coin_d4_driver`, `dynamixel_sdk`, `topic_based_ros2_control` |

## 미션 흐름

한 회차는 `/mission`(또는 자연어 지시) 입력부터 3종 분리수거 완료 및 `finish_mission()` 복귀까지입니다. 모든 추론·도구 호출·이미지는 `mission_agent.py`가 관리하며 `/astra/codex_log`에 남습니다.

### 0. 시작 점검
- `pi.sh start`가 `ros2_control` 컨트롤러 5개 활성화, 팔 언파크(`pi_arm_unpark.py`), LiDAR·카메라·E-stop 기동을 확인합니다.
- 에이전트는 첫 턴에 `observe()`를 호출해 시작 좌표 `(x_start, y_start, yaw_start)`를 기록하고 현재 센서·배터리·카메라 상태를 확인합니다.

### 1. 2단계 탐색 및 사전 등록
- `scan_panorama(stow_after=true)`로 3단(`UPPER -8°` / `MID +10°` / `LOWER +35°`) 360° 파노라마를 촬영해 경기장 전체 배치·칸막이·수거함·쓰레기 후보 방향을 파악합니다.
- 첫 물체로 이동하기 전에 후보가 보인 각 방향을 제자리에서 `inspect_bearing(yaw_deg)`(선명한 640×480 RGB + depth)로 재촬영해 종류(`can`/`pet`/`paper`)를 확정하고, `measure_pixel(..., label=...)`로 지도 좌표를 `known_items`에 등록합니다.
- 등록된 `known_items`(AI 검증 항목만, 최대 3개)는 `/trash_search_node/targets` → Nav2 `trash_layer`에 원판(`clearance 8 cm`, `gradient 6 cm`)으로 표시돼 주행 중 밟고 지나가지 않습니다.

### 2. 통 찾기
- AprilTag(30=can, 31=pet, 32=paper)를 손목 D435 또는 3층 Pi 카메라로 인식해 지도 좌표와 정면 법선 방향(`face_yaw`), 접근 좌표(`approach_map`)를 `known_bins`에 자동 저장합니다.
- 등록된 수거함은 `/mission/bin_marks` → Nav2 `bin_layer`(`clearance 10 cm`, `gradient 10 cm`)에 표시됩니다.

### 3. 이동·접근
- 장거리 이동은 `navigate_to`(Nav2 MPPI)를 사용하며, 불필요한 제자리 회전을 줄이기 위해 일반 주행에서는 목표 `yaw`를 생략합니다.
- `approach_and_grasp(x, y, label=...)`로 물체 앞 스테이징 후 바퀴를 돌리지 않고 `joint1`(±152° 범위)만 돌려 `look_down` 자세로 손목 카메라를 맞춥니다.
- 기둥·벽에 막히면 빈손일 때는 `look_back`으로 뒤 바닥을 확인한 뒤 `10–15 cm` 후진해 우회하고, 물건을 들고 있을 때는 후진을 차단하고 LiDAR 여유가 넓은 방향으로 제자리 회전 후 전진합니다.

### 4. AI 3D 자세 추정·집기
- 에이전트가 손목 RGB + TURBO depth 영상을 직접 보고, 유효 depth 픽셀에 `measure_pixel(u, v, label=..., points=[end1, end2])`를 호출해 원시 640×480 depth로 3D 좌표와 물체 크기·방향을 계산합니다.
- 물체 종류(투명 페트병은 불투명 라벨 몸통 중심, 캔은 몸통 중심, 종이팩은 좁은 폭)와 직립/누움 상태를 판단해 `grasp_at(x, y, z, pitch)`로 직접 파지합니다.
- 누운 물체의 폭이 그리퍼 최대 개방(68 mm)보다 넓게 걸리면 벽·기둥에서 먼 **열린 긴 축 끝**으로 이동해 ±25–30° 사선 `joint1` 각도로 파지합니다(`nudge_object` 미사용).
- 파지 성공은 그리퍼 측정 위치(`> -0.0070 m`)와 후속 카메라 영상으로 판정하며, 이동 후에는 반드시 새 프레임에서 `measure_pixel`로 재측정합니다.

### 5. 운반·하역
- 파지 직후 높은 `carry` 자세(`z ≈ 13.8 cm` 이상, LiDAR 평면 위)를 유지한 채 목표 수거함 `approach_map`으로 이동합니다.
- `drop_in_bin(tag_id, auto_navigate=false, backup_dist=0.24)`는 `45 cm` 이내에서 실시간 AprilTag가 보이면 AMCL 누적 오차가 없는 `direct_live_tag`를 우선 사용하고, 수거함 정면 수직 법선(`face_yaw`) 기준으로 중심 좌표를 계산해 좌우 편차 `±2.5 cm` 이내로 정렬한 뒤 원샷 투입합니다.
- 투입 후 `look_back`으로 뒤 바닥을 확인하고 안전하게 `24 cm` 후진한 뒤 `stow` 자세로 접습니다.

### 6. 배치 확인
- 투입 직후 촬영되는 `wrist_drop_verify`와 후진 후 Pi 카메라 영상을 에이전트가 직접 시각 확인해 수거함 안 착지 여부를 판정합니다.
- 통 밖이나 옆에 떨어졌으면 즉시 재파지해 다시 투입합니다.

### 7. 종료
- 3종 재활용품 모두 투입이 시각 확인되면 `finish_mission()`으로 시작 좌표 `(x_start, y_start, yaw_start)`에 `stow` 상태로 복귀하고 `stop()`으로 미션을 마칩니다.

## 기록·재현

| 위치 | 내용 |
|---|---|
| `~/Factrio/results/rosbag_real_<stamp>/` | 실물 ROS 2 MCAP bag (TF, LiDAR, 오도메트리, 압축 카메라, `/astra/codex_log`, `/astra/mission_markers`) |
| `logs/rosbags/` · `logs/videos/` | 시뮬레이션 완주 MCAP bag, `mission_log.jsonl`, HUD 렌더링 영상 (git 추적 제외) |
| `/home/pi/robot_bringup.log` | 라즈베리파이 하드웨어 브링업 로그 |

실물 주행 중 MCAP bag 녹화 (PC):
```bash
docker exec -it \
  -e ROS_DOMAIN_ID=42 -e ROS_LOCALHOST_ONLY=0 \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  -e FASTDDS_DEFAULT_PROFILES_FILE=/tmp/astra_fastdds_peers.xml \
  factrio bash -lc '
    source /opt/ros/lyrical/setup.bash
    source /astra/install-exp/setup.bash
    ros2 bag record -s mcap -o /astra/results/rosbag_real_$(date +%Y%m%d_%H%M%S) --topics \
      /tf /tf_static /odom /amcl_pose /scan /cmd_vel /plan /joint_states \
      /camera/color/camera_info /camera/color/image_raw/compressed \
      /camera/aligned_depth_to_color/colorized/compressed \
      /pi_camera/camera_info /pi_camera/image_raw/compressed \
      /rosout /astra/codex_log /astra/mission_markers
  '
```

## 주요 설정 파일

| 파일 | 내용 |
|---|---|
| `ros2_ws/src/factrio_mcp/config/AGENTS.md` | GPT-6.2-Sol 운영 규칙(탐색·파지·충돌 회피·투입 검증·복귀) |
| `ros2_ws/src/factrio_navigation/config/nav2_params.yaml` | Nav2 (footprint 285 × 310 mm, MPPI, `trash_layer` / `bin_layer`, `inflate_unknown: false`) |
| `ros2_ws/src/factrio_bringup/config/hardware_controller_manager.yaml` | `ros2_control` 컨트롤러 5개 및 바퀴·팔·그리퍼 파라미터 |
| `docker/Dockerfile` | PC용 ROS 2 Lyrical 런타임 이미지(`factrio:lyrical`, Nav2 + Foxglove + `pupil-apriltags`) |
| `ros2_ws/src/factrio_mcp/config/foxglove_layout.json` | Foxglove 모니터링 레이아웃 |

## 빌드

### PC (Docker `factrio:lyrical`)

```bash
git clone -b model/gpt-6.2-sol git@github.com:Choi-sungjin/Factrio.git ~/Factrio
cd ~/Factrio
sudo apt-get install -y python3-requests

docker build -t factrio:lyrical -f docker/Dockerfile .
docker run -dit --name factrio \
  --net=host --ipc=host --privileged --gpus all \
  -v ~/Factrio:/astra \
  factrio:lyrical

docker exec -it factrio bash -lc '
  source /opt/ros/lyrical/setup.bash
  cd /astra/ros2_ws
  colcon build \
    --base-paths src \
    --build-base /astra/build-exp \
    --install-base /astra/install-exp \
    --symlink-install \
    --cmake-args -DBUILD_TESTING=OFF \
    --packages-select \
      dynamixel_sdk coin_d4_driver factrio_interfaces factrio_description \
      factrio_camera factrio_estop turtlebot3_manipulation_hardware \
      factrio_manipulation factrio_navigation factrio_mcp factrio_bringup
'
```

### 라즈베리파이 (Ubuntu 26.04 + ROS 2 Lyrical)

**직접 빌드 (Pi):**
```bash
git clone -b model/gpt-6.2-sol git@github.com:Choi-sungjin/Factrio.git ~/Factrio
cd ~/Factrio/ros2_ws
sudo apt-get update && sudo apt-get install -y \
  python3-colcon-common-extensions librealsense2-dev libjpeg-dev zlib1g-dev chrony
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF --packages-select \
  dynamixel_sdk coin_d4_driver factrio_camera factrio_estop \
  factrio_description turtlebot3_manipulation_hardware \
  factrio_interfaces factrio_bringup
```

**Apple Silicon 맥북(`container`) 크로스 빌드 후 Pi 전송:**
```bash
container run --rm -c 6 -m 6G \
  -v /Users/<USER>/Develop/Factrio_pi:/home/pi/Factrio \
  -w /home/pi/Factrio/ros2_ws \
  ros:lyrical-ros-base bash -lc '
    set -eo pipefail
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq && apt-get install -y -qq \
      build-essential cmake git pkg-config python3-colcon-common-extensions \
      libjpeg-dev zlib1g-dev libopencv-dev \
      ros-lyrical-ros2-control ros-lyrical-ros2-controllers \
      ros-lyrical-xacro ros-lyrical-robot-state-publisher \
      ros-lyrical-cv-bridge ros-lyrical-image-transport \
      ros-lyrical-compressed-image-transport \
      ros-lyrical-hardware-interface ros-lyrical-controller-interface \
      ros-lyrical-realtime-tools ros-lyrical-control-toolbox \
      ros-lyrical-angles ros-lyrical-tf2-ros
    source /opt/ros/lyrical/setup.bash
    colcon build --merge-install --cmake-args -DBUILD_TESTING=OFF --packages-select \
      dynamixel_sdk coin_d4_driver factrio_camera factrio_estop \
      factrio_description turtlebot3_manipulation_hardware \
      factrio_interfaces factrio_bringup
  '

rsync -avz --delete /Users/<USER>/Develop/Factrio_pi/ros2_ws/install/ pi@<로봇_IP>:~/Factrio/ros2_ws/install/
rsync -avz /Users/<USER>/Develop/Factrio_pi/ros2_ws/src/factrio_bringup/scripts/ pi@<로봇_IP>:~/Factrio/ros2_ws/src/factrio_bringup/scripts/
```

Pi 최초 1회 권한·시간 동기화:
```bash
sudo usermod -aG dialout,video "$USER"   # 적용 후 재부팅
~/Factrio/ros2_ws/src/factrio_bringup/scripts/pi.sh chrony <노트북_IP>
```
