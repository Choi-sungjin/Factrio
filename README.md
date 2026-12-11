# Factrio
TurtleBot3와 OpenMANIPULATOR-X로 지정된 물품을 찾아 운반하고 하역하는 자율 물류 로봇 프로젝트입니다.

미션: 분리수거 로봇 — 지시된 재활용품(캔/페트병/종이팩)을 VLM으로 골라 해당 수거함에 배치합니다.

Isaac Sim 미션 환경을 새 PC에 그대로 꾸리고 로컬 모델(VLA)을 평가하는 방법은 [mission/README.md](mission/README.md)에 있습니다.

## 구조
```
ros2_ws/src/
  factrio_interfaces/    msg
  factrio_description/   URDF/xacro, meshes
  factrio_bringup/       실제 로봇·전체 시스템 launch, 파라미터
  factrio_navigation/    SLAM·Nav2 파라미터, 맵
  factrio_perception/    VLM, 3D 위치 추정
  factrio_policy/        VLA 추론, 행동 검사
  factrio_manipulation/  팔 제어
  factrio_mission/       상태머신
learning/        VLA 학습·데이터 변환 (학습만 Python, 추론은 C++)
sim/             Isaac Sim 월드·에셋·데이터 생성
tools/           bag 재현, 지표 계산
docs/            미션 명세, 계획, 회의록
scripts/         환경 세팅·실행 스크립트
mission/         새 PC 미션 환경 구성·로컬 모델(VLA) 평가
```

## 빌드
```bash
cd ros2_ws
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## 설정
`.env.example`을 `.env`로 복사해 API 키를 넣습니다. `.env`는 커밋하지 않습니다.

## PA18 터미널 명령

브링업이 설정된 PA18에서는 **라즈베리 파이의 터미널**에서 아래 명령을 실행합니다. 새 SD 카드라면 먼저 [PA18 하드웨어 설정](robot/pa18/hardware/README.md)을 진행합니다.

```bash
git clone --branch bringbring https://github.com/Choi-sungjin/Factrio.git
cd Factrio
# 이미 받은 저장소에서는 위 두 줄 대신 저장소에서 git switch bringbring && git pull --ff-only
sudo apt install build-essential cmake libssl-dev libjson-c-dev libeigen3-dev libfcl-dev ros-lyrical-ruckig libopencv-dev python3-numpy python3-opencv ros-lyrical-rclcpp-action ros-lyrical-control-msgs ros-lyrical-tf2-ros-py ros-lyrical-rmw-cyclonedds-cpp
./scripts/install-pa18-arm.sh
source ~/.bashrc
fr --check
```

설치기는 이 기기에서 C++ 실행 파일과 충돌 검사 라이브러리를 빌드하고, 로그인할 때 팔 명령 서버 두 개가 시작되도록 등록합니다. `fr --check`는 저장 경로와 실행 파일이 설치 당시와 일치하는지 확인합니다. 팔은 움직이지 않습니다. 설치 후 한 터미널에서 `br`를 켜고, 다른 터미널에서 `st --check`, `dr --check`, `jog --check 1 +1`로 현재 자세에서 경로를 검사할 수 있습니다.

| 명령 | 동작 |
| --- | --- |
| `br` | 하드웨어와 제어기를 시작합니다. |
| `st` | 현재 자세에서 중간 정지 없이 대기자세까지 복귀합니다. 충돌 여유를 확보할 수 없으면 멈춥니다. |
| `dr` | PA18에서 기록한 네 관절 각도로 이동합니다. |
| `fr` | 대기자세에서는 최고 명령 속도 58.1°/초(약 1.014 rad/s)의 저장된 경로로, `dr`에서는 러킥으로 계산한 경로로 팔만 전진합니다. `dr → fr`의 중간 구간은 등속이며 관절 속도 한도는 0.46 rad/s, 가속도는 0.45 rad/s², 저크는 1.1 rad/s³입니다. `fr --check-route`로 현재 출발 경로를 확인할 수 있습니다. |
| `routine` | 학습한 경로로 팔을 `st → dr → fr → dr → st → fr → st` 순서로 이동합니다. `dr` 또는 `fr`에서 시작하면 먼저 `st`로 복귀합니다. `routine --check`는 현재 자세와 나머지 예정 경로를 검사합니다. |
| `jog` | `1`~`4`로 팔 관절을 고른 뒤 `↑`·`↓`를 누르고 있으면 가속합니다. `5`는 바퀴 주행 모드입니다. `↑`·`↓`는 전후진, `←`·`→`는 제자리 회전입니다. |
| `sp` | 수동 조그와 자동 자세 이동에 쓸 모터별 속도를 설정합니다. `1`~`4`는 팔, `5`·`6`은 왼쪽·오른쪽 바퀴입니다. `↑`·`↓` 또는 `+`·`-`로 5%p씩 조절한 뒤 Enter로 저장합니다. |
| `esc` | 브링업 중이면 대기자세 복귀 후 전원을 끕니다. 팔이 사용 중이거나 복귀에 실패하면 종료를 중단합니다. 브링업이 꺼져 있으면 바로 종료합니다. |

`sp --show`로 저장값을 확인합니다. 기본값은 각 모터 100%이고 범위는 5~100%입니다. 저장 후 새로 실행하는 `jog`(방향키·키패드·숫자 명령), `st`, `dr`, `fr`, `routine`에 적용됩니다. 자동 이동은 각 구간에서 실제로 움직이는 팔 관절 중 가장 낮은 비율로 전체 구간의 시간을 조절합니다. 예를 들어 `st → dr`에서 어깨를 50%, 나머지 관절을 100%로 두면 명령 시간은 두 배가 됩니다. 대기자세에서 출발하는 `fr`은 감속 시 모터별 응답 지연을 보정하고 출발 전 손끝 경로와 충돌 여유를 다시 검사합니다. `fr --check`는 검사 대기 시간을 제외한 예정 이동 시간을 표시합니다. 바퀴 설정은 수동 주행에만 적용됩니다. 곧게 주행하려면 양쪽 바퀴를 같은 값으로 맞춥니다.

`jog`에서 방향키를 놓으면 감속합니다. 키 해제 신호를 지원하는 터미널은 손을 떼는 즉시 감속을 시작합니다. 일반 SSH 터미널은 키 반복이 0.16초 끊기면 감속하므로, 처음 길게 누를 때 키보드 반복이 시작될 때까지 잠깐 멈출 수 있습니다. 팔의 최고 명령 속도는 약 20°/초, 바퀴는 전후진 0.16 m/s·회전 0.8 rad/s입니다. `Space`로 정지한 뒤에는 번호를 다시 선택하고, `q`로 끝냅니다. 팔을 한 스텝만 움직이려면 키패드 `+`·`-`를 쓰고, `[`·`]`로 스텝 크기를 바꿉니다. `jog --check`로 모터 출력 없이 키 조작을 시험할 수 있습니다.

루틴의 대기자세에서는 손목과 베이스 사이에 여유를 두기 위해 원래 `st`보다 팔꿈치를 0.44°, 손목을 0.09° 덜 접습니다. 도착 오차는 원래 `st`를 기준으로 확인합니다. 각 구간은 팔 제어기에 한 번 전송하며, 실행 기록은 PA18의 `~/api_grasp/runs/routine-*/`에 저장합니다.

팔 명령의 소스와 전진 경로는 [robot/pa18](robot/pa18)에 있습니다. `st`, `dr`, `fr`, `jog`에는 API 키가 필요하지 않습니다. 경로 실험은 [오프라인 학습 루틴](learning/pa18_routine/README.md)을 참고하세요.

## 규칙
- ROS 노드는 모두 C++(rclcpp)로 작성합니다. launch 파일은 XML(`*.launch.xml`)을 사용합니다.
- `learning/`의 학습 코드만 Python이며, 추론은 C++에서 ONNX 모델을 불러와 수행합니다.

## 브랜치 규칙
```
main        최종 제출·시연용. 직접 커밋/푸시 금지, develop에서만 병합
 └ develop  통합 브랜치. 모든 기능 브랜치는 여기서 분기하고 여기로 병합
    ├ feat/<기능>      새 기능        예) feat/vlm-node, feat/nav2-params
    ├ fix/<내용>       버그 수정      예) fix/tf-frame
    └ docs/<내용>      문서           예) docs/mission-spec
```
- 작업 시작: `develop`에서 분기
  ```bash
  git switch develop && git pull
  git switch -c feat/<기능>
  ```
- 작업 완료: `feat/*` → `develop`으로 PR. 구현자가 아닌 팀원 1명 이상 리뷰 후 병합.
- `develop` → `main`: 통합 시험을 통과한 시점(시연·제출 전)에만 PR로 병합.
- 브랜치 이름은 소문자와 하이픈(`-`)만 사용하고, 병합 후 기능 브랜치는 삭제합니다.
