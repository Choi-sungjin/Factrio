# Nav2 주행 · 카메라+LiDAR 융합 · 능동 탐색 (`category: navigation`)

## Nav2 기본 주행 (`navigate_to`) 및 `TrashMarkLayer`
- 경기장 일반 이동·탐색·통 접근은 **Nav2 `navigate_to(x, y, yaw?, frame="map"|"base_footprint")`**를 기본 주행으로 사용한다.
- `factrio_navigation` 스택은 `map_server`(`project3_arena_real`), AMCL(`pose_map`), MPPI 제한후진 컨트롤러, `collision_monitor`(`/scan_cm >= 0.12 m`), **`TrashMarkLayer`**를 포함한다.
- `measure_pixel(u, v)`로 바닥 물체를 측정하면 `free_session.py`가 자동으로 `/trash_search_node/targets`에 등록해 Nav2 코스트맵(`TrashMarkLayer`)에 원반 장애물로 표시한다. `navigate_to` 목표 반경 `0.38 m` 이내 대상만 일시 `approaching`으로 열어 주고, `grasp_at` 성공 시 `picked`로 자동 제거한다.
- **전진 우선 + 필요 시 안전 후진 허용:** Nav2는 전진을 우선하되(`PreferForwardCritic`, `reverse_penalty: 2.5`) 좁은 코너·쓰레기통 앞 탈출을 위해 제한 후진(`allow_reverse_expansion: true`, `vx_min: -0.12 m/s`)을 허용한다. `move_base(distance < 0)` 직접 후진 시에는 `scan_m.back` 및 코스트맵을 확인하며 짧게(`-0.15 ~ -0.30 m`) 후진한다.
- **`move_base(angle?, distance?, ...)` 강제 폴백 및 극근접 정렬:** Nav2 코스트맵 인플레이션 안쪽의 극근접 정렬뿐만 아니라, **`navigate_to`가 `aborted`/`rejected`/타임아웃으로 막히거나 코스트맵에 갇혀 움직이지 못할 때는 Nav2를 반복 재시도하지 말고 즉시 `move_base`로 열린 방향을 향해 회전·전진해 빠져나와 목표 방향으로 이동한다.** (`navigate_to` 내부에도 실패 시 자동 `move_base` 전진/회전 폴백이 내장돼 있다.)

## 전방 바닥 카메라(`pi`·`wrist`) + 8방향 LiDAR(`scan_m`) 융합 주행
- **LiDAR 단독 주행의 한계:** LDS-03 LiDAR(`base_scan`)는 지상 `z = 0.138 m` 단일 수평면만 스캔한다. 벽·칸막이·통·사람·서 있는 키 큰 병은 감지되지만, **바닥에 누워 있는 물체(누운 페트병·캔 `65 mm`, 종이팩 `40~70 mm`, 낮은 장애물)는 LiDAR 평면 아래에 있어 `scan_m`에 안 잡힐 수 있다.**
- **교차 확인 의무:** 모든 주행(`navigate_to`, `move_base`) 전·중간·후에는 반드시 **3층 전방 바닥 `pi` 카메라(`z = 0.081 m`), 손목 `wrist` RGB + 흑백 깊이 `wrist_depth`**와 **8방향 `scan_m`**을 함께 확인한다.
- **실전 주행 절차:**
  1. `scan_m.front`가 열려 있더라도 `pi` 카메라 바닥 중앙(`u ∈ [0.25, 0.75]`)에 물체가 보이면 밀고 가지 말고 우회하거나 목표 앞(`x ≈ 0.20 ~ 0.26 m`)에서 멈춘다.
  2. 회전·후진 전 `scan_m`의 측면·후방 거리가 차체 회전 반경(`0.264 m`)보다 좁거나 직전 바닥 영상에서 바로 옆에 물체가 보였으면 먼저 열린 방향으로 `0.15 ~ 0.25 m` 빠져나온 뒤 회전한다.
  3. 물체를 든 운반 주행 중에는 항상 `move_arm(preset="carry")`를 유지해 `pi` 카메라와 LiDAR 시야를 100% 확보한다.

## 갈색 박스 장애물 회피 & 능동 경기장 탐색
- **갈색 박스 장애물 (`205 × 205 × 70 mm`, 회피 필수 / 파지 금지):** 분리수거 대상이 아니라 장애물이다. LiDAR와 `pi`/`wrist` 카메라로 확인해 차체 폭(`±0.16 m`) 여유를 두고 완전히 우회하며, 절대 종이팩으로 착각해 집지 않는다.
- **관측·탐색 전 그리퍼 열기:** 물체를 들고 있지 않을 때는 항상 `set_gripper(0.0229)`로 열어 손목 카메라 하단 시야를 확보한다.
- **능동 순찰 탐색:** 파노라마에서 모든 쓰레기나 통이 보이지 않으면 포기하지 말고, `navigate_to`로 열린 구역을 순찰 이동하며 매 지점에서 `observe()`·`scan_panorama()`로 사각지대(박스 뒤, 벽면, 모서리)를 확인한다.

## Wi-Fi 카메라 지연 및 위치 추정 동기화 원칙
- 실물 로봇은 Pi↔노트북 간 Wi-Fi RTSP(`4~5 Hz`)로 영상을 전송하므로 **카메라 프레임이 `/odom`·AMCL `pose_map`보다 약 `0.3~0.7 s` 지연**될 수 있다.
- **정지 후 동기화 촬영 의무:** 주행·회전 직후에는 RTSP 버퍼에 남아 있던 이동 중 프레임이 들어올 수 있으므로, 반드시 완전 정지 후(`0.42~0.45 s` 이상 정지, `state.sync_quality.wifi_camera_synced == true`) 도착한 최신 프레임으로만 `measure_pixel`, 코스트맵 장애물 등록, AprilTag 통 좌표 기록, `align_to_bin` 정렬을 수행한다.
- **AMCL 위치 오차 보완:** Wi-Fi 지연이나 카펫 슬립으로 맵 좌표(`pose_map`)에 `5~10 cm` 오차가 생길 수 있으므로, 최종 파지(`measure_pixel` + `grasp_at`)와 통 정면 정렬(`align_to_bin`)은 항상 정지 상태에서 실시간 카메라(`wrist`/`pi`) 측정값을 최우선 기준으로 삼는다.

## 제자리 회전 불가 고려 — Nav2 Goal 설계 원칙 (Arc-First Navigation)
- **로봇은 카펫 마찰과 차체 길이 때문에 제자리 회전(in-place spin)이 잘 안 된다.** `SmacPlannerLattice`에는 `rotation_penalty: 25.0`, `general_goal_checker.yaw_goal_tolerance: 0.45 rad`가 적용되어 곡선 주행을 우선한다.
- **`navigate_to(x, y, yaw?)` 목표 지정 시 주의:**
  - 도착 지점에서 90°~180° 제자리 회전이 필요한 목표(`yaw`가 진입 방향과 크게 어긋난 목표)를 주지 않는다.
  - 일반 이동 시에는 `yaw`를 생략해 진입 방향 그대로 부드럽게 도착하게 하고, 통 정면이나 물체 측면처럼 특정 `yaw`가 필요할 때는 **목표물 앞 `0.50~0.60 m` 여유 위치**를 경유해 부드러운 곡선으로 진입하도록 목표를 잡는다.
  - 제자리에서 각도를 틀어야 할 때도 작은 회전만 시도하지 말고, 필요 시 `move_base`로 약간 후진/전진하며 아크를 그려 방향을 바꾼다.
