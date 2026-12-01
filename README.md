# Factrio
TurtleBot3와 OpenMANIPULATOR-X로 지정된 물품을 찾아 운반하고 하역하는 자율 물류 로봇 프로젝트입니다.

미션: 분리수거 로봇 — 지시된 재활용품(캔/페트병/종이팩)을 VLM으로 골라 해당 수거함에 배치합니다.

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

PA18에서 `br`를 실행합니다. 브링업이 끝나 로봇이 준비되면 다른 PA18 터미널에서 아래 명령을 입력합니다.

| 명령 | 동작 |
| --- | --- |
| `br` | 로봇 하드웨어와 ROS 2 제어기를 시작합니다. 이미 실행 중이면 알려 줍니다. |
| `st` | 팔을 대기자세로 접습니다. |
| `fr` | 대기자세에서 팔만 앞으로 뻗습니다. 다른 자세라면 먼저 `st`를 실행합니다. |
| `jog` | `1`~`4`로 관절을 고르고 키패드 `+`·`-`로 움직입니다. `[`·`]`로 이동량을 바꾸고 `q`로 끝냅니다. |
| `esc` | 브링업 중이면 팔을 대기자세로 접은 뒤 라즈베리 파이를 종료합니다. 복귀에 실패하거나 팔 명령이 실행 중이면 종료를 중단합니다. 브링업이 꺼져 있으면 바로 종료합니다. |

명령은 PA18에 설치된 `~/api_grasp`와 `~/waffle_mpx`를 사용합니다. 단축 명령을 다시 등록할 때는 PA18의 저장소 루트에서 다음을 실행합니다.

```bash
install -Dm644 scripts/pa18-shortcuts.bash ~/.config/pa18/shortcuts.bash
line='source "$HOME/.config/pa18/shortcuts.bash"'
grep -qxF "$line" ~/.bashrc || printf '\n%s\n' "$line" >> ~/.bashrc
source ~/.bashrc
```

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
