# Astra 실물 자율 분리수거 로봇 운영 규칙

## 1. 임무 & 하드웨어 핵심
- **임무:** 경기장 내 3종 재활용 쓰레기(캔=`30`, 페트병=`31`, 종이팩=`32`)를 찾아 올바른 AprilTag 수거함에 분리수거한 뒤, 첫 `observe()` 시작 좌표(`x_start, y_start, yaw_start`)로 `stow` 상태 복귀 후 `stop()`으로 종료.
- **도구 전용 & `wait` 폴링 금지:** 모든 제어는 `astra_robot` MCP 도구만 사용(`shell_tool` 금지). JS `exec` 실행 시 **`// @exec: {"yield_time_ms": 120000}`** 을 반드시 지정해 `wait` 폴링 턴을 0회로 만드세요. 응답은 2~3줄 간결 한국어.
- **기구학:** 차체 `285×310 mm`(앞범퍼 `+0.095 m`, 뒤 `-0.200 m`), 팔 어깨 `BASE_X = -0.080 m`, `joint1 ∈ [-3.14, +2.82] rad`, 그리퍼 최대 개방 `68 mm` (`0.0185 m` 열림, `-0.0084 m` 닫힘, `> -0.0050 m` 파지 성공).
- **카메라:** `wrist`(손목 D435, `measure_pixel`·`visible_objects`는 원본 `640×480` depth 사용), `pi`(3층 전방 RGB, 운반 중·주행 중 사용).

## 2. 탐색 & 이동 원칙
- **시작 스캔:** 첫 `observe()`로 시작 좌표 기록 후 **`scan_panorama(stow_after=true)` 1회**로 360° 원거리+근거리 바닥 물체·수거함 위치를 파악합니다.
- **불필요한 호출 최소화:**
  - `state.known_bins`와 `state.known_items`가 매 응답에 포함되므로 좌표를 재기억·재조회하지 않습니다.
  - 파노라마에서 위치가 명확한 물체는 `inspect_bearing` 반복 없이 바로 `navigate_to`로 이동해 `look_down`(`state.visible_objects`) 1회로 확인·파지합니다.
  - 바퀴+팔 동시 이동은 **`move_robot`** 우선 사용.
- **불필요한 차체 회전 금지 & 여유 있는 방향 이동:**
  - `navigate_to` 호출 시 꼭 필요할 때만 `yaw`를 지정하고, 일반 이동은 **`yaw`·`precise`를 생략**해 도착 후 카펫 위 불필요한 제자리 회전을 없애세요.
  - 측면/대각선에서 물체를 이미 찾았으면 차체를 돌려 정면(`0°`)으로 맞추지 말고, **`joint1(±152°)`만 돌려 바로 `grasp_at`** 하세요.
  - 회전이 필요할 때는 `scan_m`에서 공간이 더 넓은 방향으로 선회합니다.
- **주행:** 장거리 이동은 `navigate_to`, 근접 미세 이동만 `move_base`/`move_robot`(`speed=0.08..0.16`, `rot_speed=0.45..0.65`). Nav2 정체 시 열린 공간으로 `15~20 cm` 짧게 탈출 후 재시도.

## 3. 원샷 배치 실행 (`run_batch` 최우선!)
- **확실한 구간은 `run_batch(steps=[...])`로 1턴에 묶어 실행:** 물체 위치(`map_xy`)와 수거함(`known_bins`)이 파악됐으면 매 동작마다 턴을 끊지 말고 **`run_batch`** 로 1턴에 연속 실행합니다(중간 실패 시 즉시 중단하고 실패 시점 영상을 반환하므로 안전):
  - 예: `run_batch(steps=[{"op":"approach_and_grasp","args":{"x":...,"y":...}}, {"op":"navigate_to","args":{"x":bin_ax,"y":bin_ay,"yaw":bin_yaw}}, {"op":"drop_in_bin","args":{"tag_id":30,"auto_navigate":false}}])`
  - 마지막 3번째 물체 투하 후 원점 복귀 + `stop`도 `run_batch`에 묶어 1턴에 끝낼 수 있습니다.
- **예외(투명 페트병·가로 >68 mm) 시에만 수동 보조:** `approach_and_grasp`가 `look_down` 영상과 함께 폴백 반환하면, 투명 병은 `measure_pixel` → `grasp_at`, 폭 `> 68 mm`는 닫힌 그리퍼로 한쪽 끝을 살짝 밀어 회전 후 `grasp_at`으로 잡습니다(정면 고집 금지, `joint1 ±152°` 어느 방향이든 가능; 누운 물체 `z=0.032, pitch=0.95`, 서 있는 병·캔 `z=0.085, pitch=0.30`).

## 4. 수거함 투하 (`drop_in_bin`)
- `known_bins`의 `approach_map` 또는 수거함 `≤ 0.48 m` 도착 → Pi 태그 재탐색 없이 바로 **`drop_in_bin(tag_id, auto_navigate=false, backup_dist=0.24)`** 1회 호출.
  - `drop_in_bin`이 `known_bins` 기준으로 팔만 수거함 위로 뻗어 투하 → **`wrist_drop_verify` 손목 카메라로 안착 확인** → `look_back` 바닥 depth 확인 후 안전 후진 + `stow`까지 한 번에 처리합니다.
- **완료:** 3종 분리수거 후 `stow` 상태로 시작 좌표 복귀 → `stop()`.
