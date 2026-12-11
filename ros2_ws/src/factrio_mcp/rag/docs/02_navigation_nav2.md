# Nav2 주행 · 카메라+LiDAR 융합 · 능동 탐색 (`category: navigation`)

## Nav2 기본 주행 (`navigate_to`) 및 `TrashMarkLayer`
- 경기장 일반 이동·탐색·통 접근은 **Nav2 `navigate_to(x, y, yaw?, frame="map"|"base_footprint")`**를 기본 주행으로 사용한다.
- `factrio_navigation` 스택은 `map_server`(`project3_arena_real`), AMCL(`pose_map`), `NavfnPlanner` + `RegulatedPurePursuitController`(`desired_linear_vel: 0.22 m/s`, `rotate_to_heading_angular_vel: 0.90 rad/s`), `collision_monitor`(`/scan_cm`), **`TrashMarkLayer`**(`trash_layer` + `bin_layer`)를 포함한다.
- `measure_pixel(u, v)`로 바닥 물체를 측정하면 `session_node.py`가 자동으로 `/trash_search_node/targets`에 등록해 Nav2 코스트맵(`TrashMarkLayer`)에 원반 장애물로 표시한다. `navigate_to` 목표 반경 `0.38 m` 이내 대상만 일시 `approaching`으로 열어 주고, `grasp_at` 성공 시 `picked`로 자동 제거한다.
- **전진 우선 + 필요 시 안전 후진 허용:** `RegulatedPurePursuitController`는 전진(`use_rotate_to_heading: true`)으로 깔끔하게 주행하며, 좁은 코너·쓰레기통 앞 탈출은 `move_base(distance < 0)`로 `scan_m.back` 및 코스트맵을 확인하며 짧게(`-0.15 ~ -0.30 m`) 후진한다.
- **`move_base(angle?, distance?, ...)` 탈출 및 손목 카메라 후방 직접 확인:** `navigate_to`가 장애물·충돌로 `aborted`되면 무리하게 벽으로 밀지 않고 실패를 반환한다. 전방 기둥·벽 근접(`front < 0.25 m`)이나 `scan_m.back == null`(Waffle 후방 기둥 사각)일 때 바로 포기(`stop`)하지 말고, **물체를 들고 있지 않다면 `move_arm(preset="look_back")` (`[-3.1416, -0.50, -0.10, 1.15]`, 정후방 `-180°`)으로 손목 D435 카메라를 정후방(`-180°`)으로 돌려 후방 바닥·장애물 유무를 RGB+Depth로 직접 확인**한 뒤 안전하게 후진(`move_base(distance=-0.12..-0.20)`)하거나 열린 좌/우 방향으로 제자리 회전(`move_base(angle=±1.0)`)해 탈출한다.

## 전방 바닥 카메라(`pi`·`wrist`) + 8방향 LiDAR(`scan_m`) 융합 주행
- **LiDAR 단독 주행의 한계:** LDS-03 LiDAR(`base_scan`)는 지상 `z = 0.138 m` 단일 수평면만 스캔한다. 벽·칸막이·통·사람·서 있는 키 큰 병은 감지되지만, **바닥에 누워 있는 물체(누운 페트병·캔 `65 mm`, 종이팩 `40~70 mm`, 낮은 장애물)는 LiDAR 평면 아래에 있어 `scan_m`에 안 잡힐 수 있다.**
- **교차 확인 의무:** 모든 주행(`navigate_to`, `move_base`) 전·중간·후에는 반드시 **3층 전방 바닥 `pi` 카메라(`z = 0.081 m`), 손목 `wrist` RGB + 흑백 깊이 `wrist_depth`**와 **8방향 `scan_m`**을 함께 확인한다.
- **실전 주행 절차:**
  1. `scan_m.front`가 열려 있더라도 `pi` 카메라 바닥 중앙(`u ∈ [0.25, 0.75]`)에 물체가 보이면 밀고 가지 말고 우회하거나 목표 앞(`x ≈ 0.20 ~ 0.26 m`)에서 멈춘다.
  2. 회전·후진 전 `scan_m`의 측면·후방 거리가 차체 회전 반경(`0.264 m`)보다 좁거나 직전 바닥 영상에서 바로 옆에 물체가 보였으면 먼저 열린 방향으로 `0.15 ~ 0.25 m` 빠져나온 뒤 회전한다.
  3. 물체를 든 운반 주행 중에는 항상 `move_arm(preset="carry")`를 유지해 `pi` 카메라와 LiDAR 시야를 100% 확보한다.

## 갈색 박스 장애물 회피 & 능동 경기장 탐색
- **갈색 박스 장애물 (`205 × 205 × 70 mm`, 회피 필수 / 파지 금지):** 분리수거 대상이 아니라 장애물이다. LiDAR와 `pi`/`wrist` 카메라로 확인해 차체 폭(`±0.16 m`) 여유를 두고 완전히 우회하며, 절대 종이팩으로 착각해 집지 않는다.
- **관측·탐색 전 그리퍼 열기:** 물체를 들고 있지 않을 때는 항상 `set_gripper(0.0192)`로 열어 손목 카메라 하단 시야를 확보한다.
- **능동 순찰 탐색:** 파노라마에서 모든 쓰레기나 통이 보이지 않으면 포기하지 말고, `navigate_to`로 열린 구역을 순찰 이동하며 매 지점에서 `observe()`·`scan_panorama()`로 사각지대(박스 뒤, 벽면, 모서리)를 확인한다.

## Wi-Fi 압축 ROS 2 카메라 동기화 원칙
- 실물 로봇은 Zero-RTSP 압축 ROS 2 토픽(`pi_camera` MJPEG 8Hz, `wrist` JPEG 6Hz + `depth` zlib 4Hz, RELIABLE)으로 영상을 전송한다.
- **정지 후 최신 프레임 자동 대기:** `move_arm`·`move_base`·`navigate_to`는 동작 완료 후 최신 손목 RGB+Depth 및 Pi 프레임이 도착할 때까지 자동 대기하므로, 반환된 영상이 선명하면 습관적인 추가 `observe()` 없이 바로 `measure_pixel`·`align_to_bin`을 수행한다.
- **AMCL 위치 오차 보완:** 카펫 슬립으로 맵 좌표(`pose_map`)에 `5~10 cm` 오차가 생길 수 있으므로, 최종 파지(`measure_pixel` + `grasp_at`)와 통 정면 정렬(`align_to_bin`)은 항상 정지 상태에서 실시간 카메라(`wrist`/`pi`) 측정값을 최우선 기준으로 삼는다.

## 카펫 마찰 고려 — Nav2 Goal 설계 원칙
- **카펫 마찰 때문에 과도한 제자리 회전을 피하고** `general_goal_checker.yaw_goal_tolerance: 0.45 rad`, `precise_bin_goal_checker.yaw_goal_tolerance: 0.25 rad`를 사용한다.
- **`navigate_to(x, y, yaw?)` 목표 지정 시 주의:**
  - 도착 지점에서 90°~180° 제자리 회전이 필요한 목표(`yaw`가 진입 방향과 크게 어긋난 목표)를 주지 않는다.
  - 일반 이동 시에는 `yaw`를 생략해 진입 방향 그대로 부드럽게 도착하게 하고, 통 정면이나 물체 측면처럼 특정 `yaw`가 필요할 때는 **목표물 앞 `0.50~0.60 m` 여유 위치**를 경유해 부드러운 곡선으로 진입하도록 목표를 잡는다.
  - 제자리에서 각도를 틀어야 할 때도 작은 회전만 시도하지 말고, 필요 시 `move_base`로 약간 후진/전진하며 아크를 그려 방향을 바꾼다.
