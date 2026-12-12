# Factrio

TurtleBot3 Waffle Pi + OpenMANIPULATOR-X로 바닥 재활용품(캔·페트병·종이팩)을 탐색·파지하여 지정 수거함(Tag 30=can, Tag 31=pet, Tag 32=paper)에 분리수거한 뒤 시작 위치로 복귀하는 자율 물류 로봇 프로젝트입니다.

---

## 프로젝트 구조

```text
docker/
  Dockerfile                       # PC용 ROS 2 Lyrical 런타임 이미지 (factrio:lyrical)
ros2_ws/src/
  factrio_bringup/                 # 통합 launch(pi/pc/sim) 및 스크립트(pi.sh/pc.sh/console.sh)
  factrio_camera/                  # C++20 D435(JPEG+zlib) & Pi 카메라 브릿지
  factrio_description/             # Waffle Pi + OpenMANIPULATOR-X + 손목 D435 URDF/meshes
  factrio_estop/                   # C++17 Pi 로컬 50Hz LiDAR E-stop
  factrio_interfaces/              # 커스텀 ROS 2 메시지
  factrio_manipulation/            # 로봇팔 제어
  factrio_mcp/                     # AI 자율 미션 에이전트 (OpenAI / Anthropic / Gemini)
  factrio_navigation/              # Nav2 파라미터, TrashMarkLayer, 경기장 맵
  turtlebot3_manipulation_hardware/# OpenCR/Dynamixel ros2_control 하드웨어 (Lyrical 6.x)
  vendor/                          # coin_d4_driver, dynamixel_sdk, topic_based_ros2_control
sim/                               # Isaac Sim 월드·에셋·런처
```

---

## 1. 노트북 (PC) 세팅 · 빌드 · 실행

### ① 레포 클론 및 API 키 설정
```bash
git clone -b feat/astra-real-robot git@github.com:Choi-sungjin/Factrio.git ~/Factrio
cd ~/Factrio

sudo apt-get install -y python3-requests

cat << 'EOF' > ~/Factrio/.env
OPENAI_API_KEY="sk-..."
ANTHROPIC_API_KEY="sk-ant-..."
GEMINI_API_KEY="AIza..."
EOF
```

### ② Docker 이미지(`factrio:lyrical`) 빌드 및 컨테이너 실행
```bash
docker build -t factrio:lyrical -f docker/Dockerfile .

docker run -dit --name factrio \
  --net=host --ipc=host --privileged --gpus all \
  -v ~/Factrio:/astra \
  factrio:lyrical
```

### ③ 컨테이너 내부 ROS 2 전체 빌드
```bash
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
      dynamixel_sdk \
      coin_d4_driver \
      factrio_interfaces \
      factrio_description \
      factrio_camera \
      factrio_estop \
      turtlebot3_manipulation_hardware \
      factrio_manipulation \
      factrio_navigation \
      factrio_mcp \
      factrio_bringup
'
```

### ④ PC ROS 2 스택 실행 (Nav2 + AprilTag + Foxglove)
```bash
ASTRA_PI_IP=<로봇_IP> ~/Factrio/ros2_ws/src/factrio_bringup/scripts/pc.sh
```
- **Foxglove 접속:** `ws://<노트북_IP>:8766`
- **스택 초기화(재시작):** `docker restart factrio` 후 위 `pc.sh` 재실행

### ⑤ AI 미션 콘솔 실행 (`console.sh`)
```bash
# OpenAI (기본: gpt-6.2-sol, medium)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/console.sh --max-turns 0

# Anthropic (기본: claude-fable-5-2, medium)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/console.sh --provider anthropic --max-turns 0

# Gemini (기본: gemini-4-carbon, medium)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/console.sh --provider gemini --max-turns 0
```
- 콘솔 내부 명령어: `/mission` (3종 자동 미션), `/stop` (긴급정지), `/tokens` (토큰·비용), `/reset` (대화 초기화), `/quit` (종료)

### ⑥ ROS 2 Bag (MCAP, 카메라 이미지 포함) 저장
```bash
docker exec -it \
  -e ROS_DOMAIN_ID=42 \
  -e ROS_LOCALHOST_ONLY=0 \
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
- 종료 시 `Ctrl+C`를 한 번 누르면 `~/Factrio/results/`에 `metadata.yaml`과 함께 정상 저장됩니다.

---

## 2. 라즈베리파이 (로봇, Ubuntu 26.04 + ROS 2 Lyrical)

### 방법 A. 맥북(Apple Silicon + Apple `container`)에서 빌드 후 Pi로 복사
```bash
# 1) 맥북에서 linux/arm64 (Ubuntu 26.04 / ROS 2 Lyrical) 컨테이너로 빌드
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

# 2) 빌드 결과물과 실행 스크립트를 Pi로 전송
ssh pi@<로봇_IP> 'mkdir -p ~/Factrio/ros2_ws/src/factrio_bringup/scripts'
rsync -avz --delete /Users/<USER>/Develop/Factrio_pi/ros2_ws/install/ pi@<로봇_IP>:~/Factrio/ros2_ws/install/
rsync -avz /Users/<USER>/Develop/Factrio_pi/ros2_ws/src/factrio_bringup/scripts/ pi@<로봇_IP>:~/Factrio/ros2_ws/src/factrio_bringup/scripts/
```

### 방법 B. 라즈베리파이에서 직접 빌드
```bash
git clone -b feat/astra-real-robot git@github.com:Choi-sungjin/Factrio.git ~/Factrio
cd ~/Factrio/ros2_ws

sudo apt-get update && sudo apt-get install -y \
  python3-colcon-common-extensions librealsense2-dev libjpeg-dev zlib1g-dev chrony

source /opt/ros/lyrical/setup.bash
colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF --packages-select \
  dynamixel_sdk coin_d4_driver factrio_camera factrio_estop \
  factrio_description turtlebot3_manipulation_hardware \
  factrio_interfaces factrio_bringup
```

### Pi 최초 1회 설정 (권한 + 시간 동기화)
```bash
sudo usermod -aG dialout,video "$USER"   # 적용 후 재부팅
~/Factrio/ros2_ws/src/factrio_bringup/scripts/pi.sh chrony <노트북_IP>
```

### Pi 실행 / 안전 종료
```bash
# 시작 (컨트롤러 5개 + LiDAR + E-stop + D435/Pi 카메라 + 팔 언파크)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/pi.sh start <노트북_IP>

# 안전 종료 (팔 파킹 후 전체 종료)
~/Factrio/ros2_ws/src/factrio_bringup/scripts/pi.sh stop
```

---

## 브랜치 규칙

```text
main        최종 제출·시연용. 직접 커밋/푸시 금지, develop에서만 병합
 └ develop  통합 브랜치. 모든 기능 브랜치는 여기서 분기하고 여기로 병합
    ├ feat/<기능>      새 기능        예) feat/vlm-node, feat/nav2-params
    ├ fix/<내용>       버그 수정      예) fix/tf-frame
    └ docs/<내용>      문서           예) docs/mission-spec
```
- 작업 시작: `git switch develop && git pull && git switch -c feat/<기능>`
- 브랜치 이름은 소문자와 하이픈(`-`)만 사용하고, 병합 후 기능 브랜치는 삭제합니다.
