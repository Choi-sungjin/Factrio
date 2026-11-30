# Isaac Sim 우선 개발 계획

## 확인한 출발점

2026-11-28 작업 디렉터리는 Git 메타데이터 없이 복사된 turtlebot 트리다. sim/scene.usda는 로봇 USD를 상대 경로로 참조한다. RGB·depth 카메라 prim은 있지만 센서 publisher와 수거함은 없다. opencr/board.py는 Linux PTY를 사용한다. 기존 sim/run_isaac.py는 wall clock으로 속도를 맞춘다. [Waffle MPX 가이드](WAFFLE.md)의 테스트 기록과 이번 실행 결과는 별도로 관리한다.

이 워크스테이션에는 Windows Isaac Sim 6.1.0-rc.26, RTX 4070 12 GB, WSL Ubuntu 24.04, /opt/ros/lyrical, OpenCV 4.6, libcurl 8.5, MoveIt 및 Nav2 라이브러리가 있다. 초기 ROS 그래프에서는 /parameter_events와 /rosout만 발견했다. WSL 기본 설치에는 Waffle MPX 하드웨어 플러그인과 controller_manager가 없다.

| 계약 | 파일에서 확인한 내용 | 런타임 확인 |
|---|---|---|
| 베이스 | launch/vbot.launch.py가 diff_drive_controller의 cmd_vel과 odom을 /cmd_vel, /odom으로 remap | 명령 메시지 형식 및 publisher 소유권 확인 |
| 팔 | joint1~4, gripper_left_joint, mimic 우측 손가락, end_effector_link | MoveIt 서버, SRDF, joint states 확인 |
| TF | URDF에 base_footprint, base_link, base_scan, camera_color_optical_frame, camera_depth_optical_frame | odom부터 카메라까지 연결 확인 |
| 카메라·LiDAR | 기존 vbot launch가 드라이버를 시작하지 않음 | 시뮬 센서 출력과 실물 드라이버 그래프를 각각 수집 |
| 지도·경로 | 기존 vbot launch에 지도와 Nav2 서버 없음 | 제공자가 없으면 해당 Tool에서 오류 반환 |

외부 Waffle MPX 소스 9fbf0c14 기준 wheel_radius 0.033 m, wheel_separation 0.288 m, odom 기준 base_footprint, 구동기 watchdog 0.5 s, arm/gripper trajectory controller 구성을 확인했다. SRDF의 close 값 -0.01 m는 로컬 URDF의 하한 -0.0019 m 밖에 있으므로 실측 전에 그대로 사용하지 않는다. [Waffle MPX](https://github.com/SpartaPA/waffle-mpx-lyrical/tree/9fbf0c14e443698347ad79e99c6ed57147b557de)

## 구현 순서와 합격 조건

1. 기존 USD에 별도 미로·수거물·통 장면을 합성한다. headless에서 로봇 articulation, D435 RGB·metric depth, 벽까지의 360° 거리, 물체 낙하를 측정한다. 같은 파일을 Linux 가상 OpenCR plant에서도 연다.
2. 16개 도구를 C++20 registry 한 곳에서 정의한다. OpenAI와 MCP가 같은 스키마, 단위, 오류, 실행 후 상태를 사용하도록 한다. mock에서는 거리 초과, 중복 요청, 정지, 재관측을 GoogleTest로 확인한다.
3. rclcpp 센서 구독과 도구 서버를 구현한다. QoS, 시각, depth scale, frame을 검사하고 지도·TF·Action은 확인 가능한 이름만 연결한다. API 통신과 ROS 콜백을 독립 실행한다.
4. 단일 행동 후 새 관측을 받는 Responses API 루프 및 stdio MCP 서버를 연결한다. 설정으로 모델, 대기 시간, 이미지 압축을 선택한다. 요청 실패와 잘못된 tool call은 정지로 처리한다.
5. 시뮬에서 이동·회전의 오도메트리 피드백, MoveIt의 IK·충돌·joint limits, 그리퍼 결과와 잔여 오차를 확인한다. 장애물 접근, 오래된 센서, 서버 중단과 중복 호출을 주입한다.
6. 실물 D435 camera_info, TF, LiDAR와 odom, joint_states, 실제 물체 질량·마찰·그립 폭을 기록한다. 동일 초기조건에서 Isaac과 실물을 비교해 보정한다. 실측 전 값은 초기 추정으로 표시한다.
7. Pi 4에서 같은 C++ 바이너리를 빌드하고 실물 센서 dry-run, 거치대 시험, 저속 단일 동작, 한 물체 수거 순으로 전환한다. 비상정지·충돌 예방·네트워크 단절 시험을 통과한 환경에서 실물 동작을 검증한다.

GPT는 관측 및 제한된 탐색 기록에서 행동을 선택한다. ROS가 측정한 실행 완료와 GPT가 영상에서 확인한 파지·투입 결과를 구분한다. API 오류 처리, 센서 감시 및 구동기 정지는 로컬 책임이다.
