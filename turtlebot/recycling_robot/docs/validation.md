# 검증 기록 · 2026-11-28

[낮은 종이 상자 수거 시험](paper-sort.md)에서는 Astra가 실시간 RGB와 깊이 영상을 사용해 차체를 접근시키고 두 번 파지를 시도했다. 팔 끝과 상자의 독립 위치 기록으로 인양 및 투입을 판정했다.

## Astra가 관측한 장면

아래는 360개 광선을 사용했던 초기 시험의 기록이다. LDS-03 공칭 각 간격 적용 후의 두 장면 비교와 ROS 수신 결과는 [Real2Sim 검증](fidelity.md)에 있다.

Windows의 RTX 4070에서 Isaac Sim 6.1.0-rc.26을 headless로 실행했다. USD에 놓인 종이 상자 중심은 낙하 후 z=0.0250 m였다. RGB·metric depth는 320×240이었다. 0~10 m 유효 깊이는 70.56%, 수평 광선은 360개 중 360개가 충돌체를 반환했다. 렌더러 산출물은 [RGB](validation/rgb.png), [밀리미터 깊이 PNG](validation/depth_mm.png), [스캔·측정값](validation/observation.json)에 있다.

| 테스트 | 실행 경로 | 관측 결과 |
|---|---|---|
| 저장 프레임 시각 판단 | Codex 로그인, gpt-6.2-astra, RGB와 깊이 이미지 | 정면 물체를 노란 금속 수거함으로 오인하고 get_scan을 요청했다. 같은 이름의 C++ MCP 도구를 실행해 36구간 거리와 로봇 상태를 받았다. |
| 실시간 센서 도구 사용 | Codex 로그인, gpt-6.2-astra → MCP stdio → ROS 서비스 → Isaac 센서 | get_rgb, get_depth, get_scan 모두 응답했다. 모델은 가까운 물체를 황갈색 직육면체로 묘사했고 재질은 불확실하다고 답했다. 다음 제안은 get_depth였다. |

[저장 이미지 시험 응답](validation/astra-decision.json) · [실시간 MCP 시험 응답](validation/live-astra.json). 시각적 외형 관찰과 분리수거 분류 성공을 별도로 평가했다. 이 두 시험은 API 키 없이 Codex 로그인을 사용했다. 독립 C++ 클라이언트의 인증된 /v1/responses 호출은 실행하지 못했다.

### Astra의 한 단계 폐루프 구동

별도 실행에서 초기 자세·RGB·스캔을 읽고, 스캔이 허용하는 경우 ±0.12 rad 중 한 방향으로 한 번 회전한 뒤 다시 관측하도록 했다. Astra가 +0.12 rad를 선택했고, 도구 서버가 성공을 반환했다. 전후 yaw는 0.002285 → 0.099134 rad였다. 모델은 128×96 영상에서 전경·배경의 물체가 함께 오른쪽으로 약 10픽셀 이동했다고 보고했고, 두 물체 사이의 시차는 확정하지 않았다. 회전량은 ROS odom으로 확인했으며 픽셀 변화는 모델의 영상 해석이다. 이번 시험은 동작 크기를 정한 한 단계 실험이다. [Astra 구동 및 재관측 응답](validation/astra-active.json)

재현용 `test_astra.ps1 -ActiveVision`도 별도 실행했다. 이때 Astra는 −0.12 rad를 선택했고, odom은 −0.00721 → −0.10406 rad로 변했다. 전후 영상과 자세를 다시 받아 반환한 [스크립트 실행 결과](validation/astra-script.json)를 보관했다.

## ROS·시뮬레이션

- WSL에서 C++ 패키지 및 Waffle MPX의 description, hardware, bringup, MoveIt config 네 패키지를 빌드했다. WSL에는 controller_manager, DynamixelSDK와 필요한 컨트롤러 의존성을 추가했다.
- GoogleTest 7개가 통과했다. 두 인터페이스의 스키마 일치, 입력·거리 검증, 명령 중복, 비상정지 래치와 복구, 도달 범위·충돌, 이동 뒤 재관측, 무효 깊이를 검사했다.
- 기존 opencr/test_board.py를 실제 실행해 가상 OpenCR 계약 테스트 통과를 확인했다.
- mock에서 MCP 초기화와 tools/list 16개, 0.10 m 이동 후 pose.x=0.10을 확인했다. API 키를 제거한 C++ agent는 오류 종료했고 서버 로그에 stop 요청을 남겼다.
- Isaac 센서 브리지, WSL 가상 PTY, 실제 ros2_control 플러그인으로 컨트롤러 다섯 개가 active가 됐다. 실제 그래프에서 /cmd_vel (TwistStamped), /odom, /joint_states, /tf, /tf_static, /move_action, arm·gripper의 FollowJointTrajectory를 확인했다.
- 최초 이동에서 optical TF가 빠져 제어기가 명령을 거부했다. Isaac 모드에 한정해 기존 URDF의 카메라 고정 관절을 합성했다. 별도 도착하는 RGB·depth도 최근 동기화 쌍으로 묶었다. Windows와 WSL의 시계 차이를 재현한 뒤 시뮬레이션 센서와 제어 스택에 같은 /clock을 사용했다.
- MoveIt에서 reset_arm, open_gripper, close_gripper의 성공 결과를 받았다. 0.40 m 이동 요청은 0.20 m 한도에서 거부됐다. 물체를 물거나 통 안에 놓았는지는 이 시험으로 확인할 수 없다.

## 구동 시험에서 발견한 차이

320×240 스트리밍 반복 시험에서는 일부 실행에서 odom 미수신이나 RGB-D 만료로 로컬 제어기가 멈췄다. 첫 0.04 m 이동도 약 0.015 m에서 timeout이 발생했다. 가상 OpenCR의 바퀴 목표와 Isaac 바퀴 속도를 CSV로 기록해 저속 영역의 추종 오차를 확인했다. 속도 한도 안에서 위치 오차를 적분하도록 구동 제어를 수정했다. 시험용 바퀴 damping 변경은 최종 장면에서 제거했다.

128×96 RGB-D, 가상 PTY, ROS domain 48에서 같은 MCP 회귀 검사를 재실행했다. 0.04 m 목표의 측정 변위는 0.0333 m였고 0.12 rad 회전의 측정 변화는 0.0958 rad였다. 각각 0.008 m, 0.025 rad 종료 허용오차 안에서 도구가 성공을 반환했다. 이어서 팔 홈 복귀·그리퍼 열기·닫기·범위 밖 명령 거부·stop을 확인했다. 아래 기록은 컨트롤러의 오도메트리 기준이다. [실행 결과](validation/motion.jsonl)

Nav2 초기 시험에서는 BT가 planner action을 발견하기 전에 초기화가 실패했다. discovery 대기 시간을 늘린 뒤 domain 54에서 lifecycle manager의 active 상태를 확인하고 map 기준 (0.12 m, 0.00 m, 0.00 rad) 목표를 보냈다. Nav2와 도구 서버가 성공을 반환했다. 최종 odom의 x는 0.0608 m였으며 이 시뮬레이션의 Nav2 위치 허용오차 설정은 0.06 m다. get_map의 240×240 격자 반환과 move_arm_relative의 MoveIt 실행도 별도로 확인했다. [Nav2 요청 결과](validation/navigation.jsonl)

MoveIt의 IK·자기 충돌 계획기를 사용했다. 이 환경의 MoveIt launch에는 실시간 3D OctoMap 센서 플러그인이 설정되어 있지 않다. 쓰레기를 들어 특정 통에 넣는 전체 임무는 아직 합격 판정 전이다.

실측 D435 보정, 실제 LDS 센서의 누락·반사 특성, 실물 그리퍼 접촉과 파지력, Pi 4 성능, 실제 비상정지 및 분리수거 완료율은 미검증이다. 이 기록에는 실물 구동 결과가 없다.
