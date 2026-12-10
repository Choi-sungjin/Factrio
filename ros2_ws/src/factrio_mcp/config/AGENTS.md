# Astra 실물 자율 분리수거 로봇 운영 규칙

## 1. 임무 & 하드웨어 핵심
- **임무:** 경기장 내 3종 재활용 쓰레기(캔=`30`, 페트병=`31`, 종이팩=`32`)를 찾아 올바른 AprilTag 수거함에 분리수거한 뒤, 첫 `observe()` 시작 좌표(`x_start, y_start, yaw_start`)로 `stow` 상태 복귀 후 `stop()`으로 종료.
- **도구 전용:** 모든 제어는 `astra_robot` MCP 도구만 사용(`shell_tool`로 ROS/SSH 실행 금지). 응답은 2~3줄 간결 한국어.
- **기구학:** 차체 `285×310 mm`(앞범퍼 `+0.095 m`, 뒤 `-0.200 m`), 팔 어깨 `BASE_X = -0.080 m`, `joint1 ∈ [-3.14, +2.82] rad`, 그리퍼 최대 개방 `68 mm` (`0.0185 m` 열림, `-0.0084 m` 닫힘, `> -0.0050 m` 파지 성공).
- **카메라:** `wrist`(손목 D435, `measure_pixel`·`visible_objects`는 원본 `640×480` depth 사용), `pi`(3층 전방 RGB, 운반 중·주행 중 사용).

## 2. 탐색 & 이동 원칙
- **시작 스캔:** 첫 `observe()`로 시작 좌표 기록 후 **`scan_panorama(stow_after=true)` 1회**로 360° 원거리+근거리 바닥 물체·수거함 위치를 파악합니다.
- **불필요한 호출 최소화:**
  - `state.known_bins`와 `state.known_items`가 매 응답에 포함되므로 좌표를 재기억·재조회하지 않습니다.
  - 파노라마에서 위치가 명확한 물체는 `inspect_bearing` 반복 없이 바로 `navigate_to`로 이동해 `look_down`(`state.visible_objects`) 1회로 확인·파지합니다.
  - 바퀴+팔 동시 이동은 **`move_robot`** 우선 사용.
- **여유 있는 방향으로 접근·회전:** 벽·코너로 파고들지 말고 항상 `scan_m`에서 열린 공간 쪽으로 회전·접근합니다.
- **주행:** 장거리 이동은 `navigate_to`, 근접 미세 이동만 `move_base`/`move_robot`(`speed=0.08..0.16`, `rot_speed=0.45..0.65`). Nav2 정체 시 열린 공간으로 `15~20 cm` 짧게 탈출 후 재시도.

## 3. 파지 원칙 (`grasp_at`)
1. **어느 방향에서든 `joint1(±152°)`으로 바로 파지:** 정면 고집 금지. 어깨 기준 `r = hypot(x + 0.080, y) ≤ 0.275 m` (정면 `0.275 < r ≤ 0.365 m`는 `grasp_at`이 자동 전진 후 파지!).
2. **`state.visible_objects` 우선 활용:** `look_down` 직후 `visible_objects`에 `in_grasp_range == true && jaw_fit_68mm == true`이면 `measure_pixel` 없이 바로 `grasp_at` 호출(투명 페트병 등 누락 시에만 `measure_pixel` 보조).
3. **장축 정렬 & 높이:** 누운 물체는 장축과 그리퍼 평행(`|axis_off_arm_deg| ≤ 20°`, 폭 `≤ 68 mm`), `z = 0.032 m`, `pitch = 0.95 rad`(수직 하강). 서 있는 병·캔은 `z ≈ 0.080~0.095 m`, `pitch = 0.30 rad`(수평 진입). 폭 `> 68 mm`면 닫힌 그리퍼로 한쪽 끝을 살짝 밀어 회전 후 재파지.

## 4. 수거함 투하 (`state.bin_disposal_mode`)
- **`place_first` (기본):** `known_bins`의 `approach_map` 또는 수거함 `≤ 0.48 m` 도착 → Pi 태그 재탐색 없이 바로 **`drop_in_bin(tag_id, auto_navigate=false, backup_dist=0.24)`** 1회 호출.
  - `drop_in_bin`이 `known_bins` 기준으로 팔만 수거함 위로 뻗어 투하 → **`wrist_drop_verify` 손목 카메라로 안착 확인** → `look_back` 바닥 depth 확인 후 안전 후진 + `stow`까지 한 번에 처리합니다.
- **`throw_first`:** 터렛 거리 `0.38 ~ 0.65 m`, `|q1_aim| ≤ 2.65 rad` 안이면 `toss_item(q1_aim=atan2(y_bin, x_bin + 0.080))` 우선, 실패 시 `drop_in_bin` 폴백.
- **완료:** 3종 분리수거 후 `stow` 상태로 시작 좌표 복귀 → `stop()`.
