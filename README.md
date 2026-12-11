# Factrio
TurtleBot3 Waffle Pi + OpenMANIPULATOR-X(손목 장착 카메라, Eye-in-Hand)로 바닥에 무작위 배치된 대상 쓰레기를 찾아 수거·하역하는 자율 로봇 프로젝트입니다.

미션: 실주행 SLAM + Nav2로 작업 구역에 이동한 뒤, `look` 자세에서 **단일 VLA 모델(`SmolVLA` / `π₀.₅` 등)** 로 대상 판단(모호·부재 시 `HOLD` 정지) 및 바닥 쓰레기 접근·파지를 수행합니다. (최종 공통 맵·세부 미션은 1일차 확정)

## 구조
```
ros2_ws/src/
  factrio_interfaces/    msg, action
  factrio_description/   URDF/xacro, meshes
  factrio_bringup/       실제 로봇·전체 시스템 launch, 파라미터
  factrio_navigation/    SLAM·Nav2 파라미터, 맵, 접근 제어
  factrio_perception/    RGB-D 릴레이, 3D 위치 추정
  factrio_policy/        C++ 안전 어댑터(ActionAdapter), VLA 정책 실행·거부 검증
  factrio_manipulation/  해석적 IK(arm_ik), MoveIt 파지 제어
  factrio_mission/       미션 상태머신 및 회차 이벤트 기록
learning/        VLA 학습·추론 워커(.safetensors LeRobot / ONNX 변환)
sim/             MuJoCo(LEGS-Lite) 손목 뷰 절차적 궤적·합성 데이터 생성
tools/           3x3 색 보정(color_calibrate.py), bag 재계산 검증(replay_recalc.py), 지표 계산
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

## 규칙
- 핵심 ROS 제어·센서·안전 어댑터·상태머신 노드는 C++(`rclcpp`)로 작성합니다. launch 파일은 XML(`*.launch.xml`)을 사용합니다.
- `learning/`에서는 PyTorch/LeRobot 기반 VLA 학습 및 `.safetensors` GPU/MPS(Mac mini 64GB 등) 추론 워커(`vla_infer_worker.py`) 또는 ONNX 변환을 수행하며, 로봇 제어 명령은 반드시 C++ `vla_policy_node`(`ActionAdapter`)의 안전 검사를 거쳐 전송됩니다.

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
