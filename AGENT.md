# Astra 작업 현황

마지막 갱신: 2026-12-04
기록 근거: Rex 세션 `astra-visual-mission`의 터미널 기록, `/tmp/astra-e2e`의 실행 로그와 결과 파일.

## 작성 규칙

- 코드 및 설정 파일에 주석(comment)을 작성하지 않는다.
- `AGENT.md` 외의 Markdown(`.md`) 파일을 생성하지 않는다.

## 프로젝트 범위

Astra v2 ROS 2 기반 로봇 재활용 미션을 개발하고 검증하고 있다. 작업 환경은 이 작업 디렉터리(`/Users/hsmint/Develop/Astra`), 원격 `astrav2-ros` 컨테이너, Raspberry Pi arm64 컨테이너(`tb3-lyrical-arm64`), 시뮬레이션 컨테이너(`astrav2-experiment`)로 나뉘어 있다. 현재 디렉터리 자체는 Git 저장소가 아니다.

## 완료한 작업

- 원격 `astrav2-ros` 컨테이너에서 Ubuntu/ROS 패키지 목록을 갱신하고 cuMotion, MoveIt, Nav2, SLAM Toolbox, ros2_control, xacro, Dynamixel SDK 의존 패키지를 설치했다.
- ROS 2 Lyrical 환경에서 전체 워크스페이스 빌드를 수행했다. `astra_manipulation`과 `astra_mission`을 포함한 패키지 빌드가 성공한 기록이 있다. 일부 패키지에서 컴파일러 경고가 출력됐지만 빌드는 완료됐다.
- `astrav2-experiment`에서 미션/조작 패키지를 반복 빌드했다. `simcenter.log`에는 `astra_manipulation`과 `astra_mission` 두 패키지 빌드 완료가 기록돼 있다.
- Raspberry Pi arm64용 빌드 스크립트로 9개 패키지를 빌드하고 배포 아카이브를 만들었다. 로그에 기록된 아카이브는 `astrav2-0.2.0-ubuntu26.04-lyrical-arm64.tar.gz`이며, SHA-256은 `b8db58c0762cd0933d546173bae8fbf1b9e2eb5e07f53fcea167003601d33f49`다.
- Pi 배포물 검사에서 패키지의 ament 인덱스와 주요 AArch64 실행 파일/공유 라이브러리를 확인했다. 아카이브 의존성, ROS import, RTSP 코덱 검사도 통과한 기록이 있다.
- 자율 재활용 시나리오 `autonomous-recycle-05`에서 캔을 한 번 물리적으로 잡은 것이 확인됐다. 이후 태그 30 관측은 깊이 재검증에서 거부되어 캐시에 반영되지 않았다.

## 현재 상태와 확인된 문제

- **자율 개방형 시뮬레이션 콘솔 전환 완료 (`free-autonomous-01`, `ROS_DOMAIN_ID=82`).**
  - `src/astra_bringup/launch/astra.launch.py`에서 `navigation:=false`, `known_items:=false`, `foxglove:=true`를 기본값으로 설정해 Nav2·코스트맵·사전 아이템 지도를 제거하고 `foxglove_bridge` (`ws://10.2.15.90:8765`, 레이아웃 `src/astra_bringup/config/astra_foxglove_layout.json`)를 자동 기동하도록 구성했다.
  - `src/experiments/free_session.py` + `astra_console/sim/free_mcp.py`로 직접 제어 MCP(`observe`, `measure_pixel` + 3D `object_cluster`, `drive` 최고속 `0.26 m/s` + LiDAR 근접 정지, `rotate` `1.40 rad/s`, `move_arm`/`move_joints` 최소 저크 궤적, `grasp_at` 직선 카테시안 진입 + LiDAR 회피 고상 운반 `x=0.10, z=0.30, pitch=0.0`, `scan_panorama` 300° 손목 파노라마, `set_gripper`, `stop`, `search_knowledge`)를 구축하고 `start_astra_sim.sh`의 셸·샌드박스를 해제했다.
  - `astra_console/sim/arm_kinematics_rag.md`와 `astra_console/sim/AGENTS.md`에 분리수거 3종 미션 규칙(캔 30, PET 31, 종이팩 32), LiDAR 회피 고상 운반(`base_scan z=0.138 m`), 비충돌 원칙, 도달 가능 피치 표, 최대 접근 정밀 중심 파지 전략을 반영했다.
- Pi의 최신 빌드 로그(`/tmp/astra-e2e/pi/refresh-1796310020614065000/build.log`)에는 9개 패키지 완료와 배포 아카이브 생성이 기록돼 있다.

## 다음 작업

1. `./astra_console/start_astra_sim.sh --ros-domain-id 82`로 개방형 자율 콘솔을 실행하고, Foxglove(`ws://10.2.15.90:8765`, `src/astra_bringup/config/astra_foxglove_layout.json`)로 3D·듀얼 카메라·관절 텔레메트리를 보며 분리수거 3종(캔 30, PET 31, 종이팩 32) 자율 수행을 검증한다.
2. 시뮬레이션 검증 통과 후, 실물 로봇 실행 전에는 실제 파지 상태와 주변 여유 공간을 확인한 뒤 진행한다.
3. 새 실행마다 결과 JSON, 원본 로그, 사용한 빌드/소스 버전을 함께 남겨 이전 결과와 구분한다.

## 참고 파일

- `astra_console/pi_scripts/build_astrav2.sh`: Raspberry Pi용 빌드 스크립트
- `astra_console/pi_scripts/start_pi_bringup.sh`, `stop_pi_bringup.sh`: Pi bringup 제어 스크립트
- `/tmp/astra-e2e/score/05-outcome.json`: 최신 자율 실행의 요약 결과
- `/tmp/astra-e2e/score/follow.log`: 추종 및 후진 복구 로그
- `/tmp/astra-e2e/pi/refresh-1796310020614065000/build.log`: 최신 Pi 빌드 로그
- `/tmp/astra-e2e/pi/final-check.log`: Pi 배포물 검사 결과
