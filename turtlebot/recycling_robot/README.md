# Astra 분리수거 로봇

TurtleBot3 Manipulation의 카메라·LiDAR·오도메트리·관절 상태를 관측하고 GPT‑6.2 Astra가 한 번에 한 행동을 선택하는 C++20 ROS 2 패키지다. 개발 순서와 기존 인터페이스의 근거는 [구현 계획](docs/implementation-plan.md), 시뮬레이션과 실물 간 측정 방법은 [Real2Sim 및 Sim2Real](docs/calibration.md)에 있다.

## 구성

| 구성 요소 | 담당 |
|---|---|
| recycling_agent | libcurl HTTPS Responses API, RGB 및 깊이 영상, 한 단계 실행과 재관측, 최근 행동 기록 |
| recycling_mcp | JSON-RPC 2.0 stdio MCP, initialize·tools/list·tools/call, JPEG·PNG 이미지 콘텐츠 |
| recycling_interfaces | 두 클라이언트가 공유하는 20개 도구 스키마, 검증 및 명령 ID, ROS 서비스 |
| recycling_perception | RGB, 깊이, 360° LiDAR, odom, 관절, 점유 지도, TF, OpenCV 압축 |
| recycling_navigation | 오도메트리로 확인하는 이동·회전, Nav2의 별도 속도 토픽을 통한 제한 주행 |
| recycling_manipulation | MoveGroup 위치 제약, IK·충돌 검사, 관절·그리퍼 목표와 동작 결과 |
| recycling_safety | 로컬 센서 유효성, 비상 정지, 이동 한도 및 액션 감시, GoogleTest |
| recycling_bringup | ROS 도구 서버, mock, Isaac 장면·센서·Windows↔WSL 가상 OpenCR 연결 |

위 디렉터리를 하나의 ament 패키지로 빌드한다. 두 클라이언트는 같은 실행 중인 `recycling/tool` 서비스를 호출한다. ROS executor는 센서를 수신하고, 별도 에이전트 프로세스가 HTTP 응답을 기다린다. RGB는 JPEG, 깊이는 단위를 명시한 PNG로 전송한다. RGB와 깊이의 광학 좌표계가 다르다. 원본 metric depth는 로컬에 유지한다.

## WSL 또는 Linux 빌드

검증 환경은 WSL Ubuntu 24.04의 ROS 2 Lyrical이다. 작업 경로에 맞게 첫 줄을 지정한다.

```bash
export TURTLEBOT=/mnt/c/Users/minty/Documents/Develop/Astra/turtlebot
source /opt/ros/lyrical/setup.bash
mkdir -p ~/astra-recycling-build
cd ~/astra-recycling-build
# 처음 설치할 때
rosdep install --from-paths "$TURTLEBOT/recycling_robot" --ignore-src -r -y
MAKEFLAGS=-j2 colcon build --base-paths "$TURTLEBOT/recycling_robot" --executor sequential --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
colcon test --base-paths "$TURTLEBOT/recycling_robot" --packages-select recycling_robot
colcon test-result --verbose
```

실제 빌드에는 libcurl, nlohmann-json, OpenCV, ROS rclcpp, MoveIt 및 Nav2의 메시지 패키지가 필요하다. 시뮬레이션 컨트롤러에는 기존 README의 Waffle MPX overlay와 diff_drive_controller, joint_state_broadcaster, joint_trajectory_controller, imu_sensor_broadcaster가 필요하다. 이 PC에서는 Waffle MPX 네 패키지를 `~/astra-waffle-build/install`에 빌드했다. Nav2 시뮬레이션 옵션은 Waffle MPX의 nav2.yaml, MPPI, Navfn, map_server, AMCL, BT navigator, controller, behaviors, lifecycle manager를 사용한다. 시뮬레이션 스크립트는 Bash와 jq를 사용한다.

## 기본 mock 실행

서비스 프로세스 하나를 실행한다.

```bash
source ~/astra-recycling-build/install/setup.bash
export ROS_DOMAIN_ID=42
cd ~/astra-recycling-build
ros2 run recycling_robot tool_server "$TURTLEBOT/recycling_robot/config/mock.json"
```

별도 터미널에서 같은 overlay와 domain을 설정한다. MCP 클라이언트는 아래 명령을 stdio 서버로 등록한다.

```bash
ros2 run recycling_robot recycling_mcp
```

API 에이전트를 사용할 때는 해당 프로세스 환경에 프로젝트 API 키를 설정한다. 셸 히스토리에 키를 남기지 않는 실행 예다.

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
ros2 run recycling_robot recycling_agent "$TURTLEBOT/recycling_robot/config/mock.json"
unset OPENAI_API_KEY
```

`mock`은 메모리의 단순 장면만 갱신한다. `ros` 백엔드의 기본 `dry_run: true`는 실제 관측을 사용하고 동작 요청에 `executed: false`를 반환한다. dry-run에서는 베이스 명령 publisher와 모션 action client를 생성하지 않는다. 모델 ID·최대 해상도·JPEG 품질·호출 간격·타임아웃·최대 단계 수·기록 길이·과제는 JSON 설정에서 변경한다. `log_path`는 프로세스의 작업 디렉터리 기준이며 요청, 응답, 도구 실행 및 상태를 JSONL로 기록한다. 인증 헤더는 로그 경로에 들어가지 않고 영상 본문은 인코딩 길이로 기록한다.

## Isaac Sim에서 실행

Windows PowerShell에서 저장소 루트 Astra를 기준으로 실행한다. 아래 명령으로 물체 안착 높이, 컬러 영상, 밀리미터 깊이 PNG, 400방향의 수평 거리 측정값을 얻는다. LiDAR는 LDS-03의 공칭 각 간격 0.9°와 측정 범위 0.05~12 m를 사용한다. 정지 상태의 벽 이동 실험과 실제 ROS 수신 주기는 [Real2Sim 검증 결과](docs/fidelity.md)에 기록했다.

```powershell
$sim = (Resolve-Path turtlebot/recycling_robot/recycling_bringup/isaac).Path
& C:/isaacsim/python.bat "$sim/observe.py" --output "$env:TEMP/recycling-observation"
```

연속 실행은 다음 명령을 사용한다. Linux의 Isaac에서는 같은 인자를 Isaac Python으로 실행한다. Windows에서는 WSL 안에서 기존 가상 OpenCR이 PTY를 제공한다.

```powershell
& C:/isaacsim/python.bat turtlebot/sim/run_isaac.py --headless --scene "$sim/recycling.usda" --sensor-size 128 96 --port /tmp/astra-recycling-vopencr --ros-domain 42 --ros-setup /home/minty/astra-recycling-build/install/setup.bash
```

`--ros-setup`은 센서 릴레이가 사용할 Linux 절대 경로다. 릴레이가 RGB·depth·CameraInfo·LaserScan과 monotonic wall-time 속도의 `/clock`을 제공한다. 센서 취득 직전에 같은 ROS 시계에서 시각을 받아 Windows와 WSL 간 시차를 제거한다. 가상 OpenCR heartbeat는 monotonic wall time을 사용한다. `--steps 600`처럼 종료 조건을 줄 수 있다.

WSL에서 PTY가 생긴 뒤 실행한다. `--with-nav`는 장면에서 내보낸 지도로 AMCL과 Nav2를 함께 시작한다. 이 지도는 시뮬레이션 위치 추정에 쓰인다.

```bash
source ~/astra-waffle-build/install/setup.bash
source ~/astra-recycling-build/install/local_setup.bash
export ROS_DOMAIN_ID=42
cd ~/astra-recycling-build
bash "$TURTLEBOT/recycling_robot/recycling_bringup/sim_stack.bash" --with-nav
```

같은 도메인에 하나의 stack만 실행한다. 위 명령을 종료한 뒤 `sim_stack.bash --execute-in-sim --with-nav`로 실행하면 가상 바퀴와 팔에 명령을 보낸다. 이 스크립트는 지정한 포트가 실제 Linux PTY를 가리키는지 확인한다. 단일 동작 회귀 검사는 해당 실행 모드에서 `bash "$TURTLEBOT/recycling_robot/recycling_bringup/check_sim.bash"`로 실행한다. 시뮬레이션 정지는 stack을 먼저 종료하고 Isaac을 종료한다.

### Codex 로그인으로 Astra 시각 판단 시험

낮은 종이 상자를 집어 파란 수거함에 넣는 전체 임무는 `-PaperSorting`으로 요청한다. 최종 실행은 파지·인양에 성공했고 운반을 위한 회전에서 정지했다. [실행 예시](docs/paper-sort.md#재현) · [RGB·깊이 보정 결과와 실제 시뮬레이션 영상](docs/corrected-sort.md)

기본 모드는 센서 관측 시험이다. 가상 PTY에서 `--execute-in-sim`으로 stack을 실행한 경우 아래 PowerShell 명령에 `-ActiveVision`을 추가하면 Astra가 작은 회전 방향을 선택한 뒤 RGB와 자세를 재확인한다. 가상 포트를 변경한 경우 `-VirtualPort`도 지정한다.

시뮬레이션과 도구 서버가 켜진 상태에서 PowerShell에서 실행한다. 세 개의 읽기 전용 MCP 센서 도구를 연결한 뒤, Astra가 관측 근거·불확실성·다음 행동을 JSON 파일에 남긴다. `-RosSetup`에는 WSL의 설치 경로를 사용한다.

```powershell
./turtlebot/recycling_robot/recycling_bringup/test_astra.ps1 -RosSetup /home/minty/astra-recycling-build/install/setup.bash -Output "$env:TEMP/astra-live.json"
```

독립적인 C++ Responses API 루프는 별도 터미널에서 `recycling_agent`에 `config/isaac.json`을 전달해 시작한다. 실제 모델 호출에는 프로젝트의 인증 및 해당 모델 접근 권한이 필요하다. [GPT‑6.2 Astra 모델](https://developers.openai.com/api/docs/models/gpt-6.2-astra) · [Function calling](https://developers.openai.com/api/docs/guides/function-calling) · [이미지 입력](https://developers.openai.com/api/docs/guides/images-vision)

## 안전 동작 및 실물 전환

상대 이동은 한 번에 0.20 m, 회전은 0.60 rad, 속도는 0.08 m/s와 0.35 rad/s로 제한한다. base_footprint 기준 팔 상대 이동은 0.05 m까지 허용한다. Nav2는 자신만의 속도 채널에 출력하고 도구 서버가 실행 중인 Nav2 목표, 센서, 속도, 이동 거리 및 명령 시각을 검사한 뒤 전달한다. 시뮬레이션에서 직접 연결된 다른 cmd_vel publisher가 감지되면 동작을 중단한다. 팔의 성공 결과는 컨트롤러가 목표를 달성했다는 뜻이며, 물체 파지·투입은 다음 영상에서 확인해야 한다.

```bash
ros2 service call /recycling/emergency_stop std_srvs/srv/SetBool '{data: true}'
# 원인을 해소하고 재개할 때
ros2 service call /recycling/emergency_stop std_srvs/srv/SetBool '{data: false}'
```

Pi 4 실물에서는 실제 센서 드라이버·ros2_control·MoveIt을 기존 bringup으로 띄운다. 별도 설정을 만들고 `backend: ros`, `dry_run: true`, `use_sim_time: false`에서 시작한다. `ros2 topic list -t`, `ros2 action list -t`, `ros2 control list_controllers`, `ros2 run tf2_ros tf2_echo base_footprint camera_depth_optical_frame`으로 인스턴스별 토픽·타입·TF를 기록한다. 미확인 선택 엔드포인트는 빈 문자열로 둔다. RealSense의 실제 CameraInfo와 RGB-D frame을 매핑하고 실물 ROS 그래프에서 동일한 비상 정지·통신 단절 검사를 수행한다. 소프트웨어 정지 서비스와 별도로 전원·구동기 수준의 비상 정지는 하드웨어에서 확인해야 한다.

실행 결과와 아직 시험하지 못한 항목은 [검증 기록](docs/validation.md)에 정리했다. [Astra 한 단계 구동 기록](docs/validation/astra-active.json)에는 모델이 직접 선택한 회전, 실행 전후의 자세, 다시 관측한 영상의 해석이 들어 있다.
