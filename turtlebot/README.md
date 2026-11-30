# turtlebot — Waffle MPX 가상 봇

GPT‑6.2 Astra를 사용하는 분리수거 프로젝트의 빌드·Isaac Sim·MCP 실행 방법은 [recycling_robot 실행 가이드](recycling_robot/README.md)에 있다. 기존 가상 OpenCR과 로봇 모델을 공유한다.

TurtleBot3 Waffle Pi + OpenMANIPULATOR-X(Waffle MPX)를 **하드웨어 경계에서** 시뮬레이션하는 셋업이다. ROS 쪽은 실물과 똑같이 `turtlebot3_manipulation_hardware` 플러그인이 DynamixelSDK로 시리얼 포트를 연다. 그 포트 반대편에 진짜 OpenCR 대신 가상 OpenCR(`opencr/board.py`)이 앉아 펌웨어처럼 응답한다. 그래서 ros2_control 위의 코드(controller, Nav2, MoveIt)뿐 아니라 플러그인과 DYNAMIXEL 프로토콜, 펌웨어의 heartbeat·watchdog 규칙까지 실물 경로 그대로 돈다.

```
ROS (실물과 같은 launch·URDF·플러그인)          가상 OpenCR                       plant
controller_manager                              opencr/board.py                   ┌ KinematicPlant (물리 없음)
 └ TurtleBot3ManipulationSystemHardware ─PTY─▶  DYNAMIXEL 2.0 slave, ID 200  ──▶  │
    └ DynamixelSDK (ping/read/write)            펌웨어 control table·규칙         └ Isaac Sim articulation (sim/run_isaac.py)
                                                서보 profile (XM430)
```

절대 경로가 없으므로 폴더째 clone·복사해서 어느 머신에서든 쓴다.

## 폴더

| 경로 | 내용 |
|---|---|
| `model/waffle.urdf`, `model/meshes/` | 로봇 URDF(xacro 펼친 것)와 메시. 메시 경로는 URDF 기준 상대 경로 |
| `sim/waffle.usda` | 로봇 USD(flatten, 메시 내장, 단독으로 열림) |
| `sim/scene.usda` | 장면(바닥·벽·블록, D435 카메라 prim). 로봇은 `./waffle.usda` 참조 |
| `sim/run_isaac.py` | Isaac Sim plant: 장면을 열고 가상 OpenCR이 articulation을 움직이게 함 |
| `opencr/board.py` | 가상 OpenCR. 단독 실행하면 물리 없는 kinematic plant로 돈다 |
| `opencr/test_board.py` | 계약 테스트: 공식 DynamixelSDK로 펌웨어 규칙을 검사 |
| `launch/vbot.launch.py` | ROS 쪽: `robot.launch.py mode:=hardware`와 같은 경로, 포트만 가상, LiDAR·D435 드라이버 없음 |

## 필요한 것

- ROS 2 Lyrical + Waffle MPX 워크스페이스(`~/waffle_mpx`, [원본 레포](https://github.com/SpartaPA/waffle-mpx-lyrical))를 빌드해 둔다. 이 레포는 거기 있는 `turtlebot3_manipulation_description`·`_bringup`·`_hardware`·`dynamixel_sdk` 패키지를 그대로 쓴다.
- Isaac plant를 쓸 때만 Isaac Sim Python 환경이 필요하다. 가상 OpenCR 자체는 Python 표준 라이브러리만 쓴다.
- 대용량 파일(`*.usda`, `*.stl`)은 Git LFS로 올린다(`.gitattributes`). clone 후 `git lfs pull`.

## 실행

터미널마다 먼저 아래를 실행한다.

```bash
source ~/waffle_mpx/src/tools/lyrical_env.bash
```

### 1) 물리 없이 (가상 OpenCR + kinematic plant)

```bash
python3 opencr/board.py --port /tmp/vopencr
```

```bash
ros2 launch launch/vbot.launch.py
```

팔은 서보 profile대로 목표에 붙고, 바퀴는 명령 속도로 돈다. 플러그인·컨트롤러·상위 스택의 동작 확인용이다.

### 2) Isaac Sim 위에서

```bash
~/IsaacSim_venv/bin/python sim/run_isaac.py
```

```bash
ros2 launch launch/vbot.launch.py
```

Isaac 쪽은 실시간 속도로 맞춰 돈다. 가상 OpenCR은 실물처럼 wall clock을 쓰기 때문이다. `/clock`은 내보내지 않는다.

### 실물 보드로 같은 launch

```bash
ros2 launch launch/vbot.launch.py opencr_port:=/dev/ttyACM0
```

### 계약 테스트

```bash
source ~/waffle_mpx/install/setup.bash && python3 opencr/test_board.py
```

## 펌웨어에서 그대로 옮긴 것

출처는 OpenCR 보드 패키지 1.5.3의 `turtlebot3_ros2` 라이브러리(V221004R1)와 Dynamixel2Arduino의 `slave.cpp`다.

- control table 주소·크기·등록 순서. 읽기는 등록 안 된 바이트와 범위에 걸친 항목을 0으로 돌려주고, 쓰기는 범위 안에 온전히 들어온 항목만 쓴 뒤 항목마다 write callback을 부른다.
- heartbeat(주소 19)가 바뀌는 동안만 연결 상태다. 500 ms 동안 그대로면 연결이 끊긴다. 연결이 끊긴 동안에는 바퀴 명령이 0이 되고, 관절 목표·profile 쓰기는 무시된다.
  - 그래서 플러그인 `on_activate`의 첫 `set_joint_positions`(heartbeat 0을 보낸 직후)는 실물에서도 무시된다.
- 바퀴: 20 ms마다 `cmd_vel × 0.01`을 ±0.266 m/s, ±1.855 rad/s로 자른다. 그 값을 goal velocity 단위로 바꾼다(× 1263.632956882, ±337, 소수점 버림).
- present 값은 20 ms마다 서보 단위(tick, 0.229 rpm)로 갱신된다.
- IMU 재보정(주소 59)은 loop를 막는다. 그래서 status packet이 늦게 오고, 플러그인은 실물에서처럼 `There is no status packet!`을 한 번 찍는다.
- 펌웨어 버그도 그대로 옮겼다: 그리퍼 profile acceleration 쓰기(305)는 자기 플래그 대신 관절 플래그(304)를 지운다.

흉내 내지 않는 것: 버튼, RC100, LED, sonar/IR, 부저, read-back 플래그, 모터 전류(0).

## 조정 손잡이 (아직 실측 전)

환경변수로 바꾼다. 실물 로그로 맞추는 것이 다음 단계다.

| 변수 | 기본값 | 의미 |
|---|---|---|
| `VOPENCR_IMU_CALIB_S` | 0.5 | gyro 보정 시간 [s] (펌웨어는 5 s에서 포기) |
| `VOPENCR_WHEEL_TAU` | 0 | 바퀴 속도 1차 지연 [s], kinematic plant만 |
| `VOPENCR_BATTERY_V` | 12.0 | 배터리 전압 |

코드 안 `ponytail:` 주석은 일부러 단순화한 곳과 그 한계다: 서보 profile 근사, torque off 시 자세 유지, Isaac IMU 유한차분, 그리퍼 링크 비(−0.015 m/rad).

## 이 셋업으로 드러난 실물 경로의 특성

가상 OpenCR이 서보 단위를 정직하게 내기 때문에, 플러그인의 단위 처리가 실물과 똑같이 재현된다.

- 팔 관절 velocity state는 0.229 rpm 단위 값에 `RPM_TO_RAD_PER_SEC`만 곱한다. 실제 rad/s의 약 4.4배가 된다.
- 바퀴 velocity state는 m/s 값이 rad/s 자리에 들어간다(`RPM_TO_MS`).

odom은 바퀴 position으로 계산하므로 주행에는 영향이 없다. 하지만 velocity를 쓰는 노드가 있으면 시뮬과 실물 모두 같은 값을 받는다.

## 검증 상태

- `opencr/test_board.py`: 통과.
- kinematic plant + 실제 C++ 플러그인 end-to-end: 통과. 컨트롤러 5개 active, 팔 trajectory 목표 도달(SUCCEEDED, 오차 1 tick 안), `cmd_vel` 0.1 m/s로 odom이 증가.
- `sim/run_isaac.py`: 코드만 작성했다. Isaac 6.2.0의 API 시그니처는 대조했지만 아직 실행하지 않았다.
