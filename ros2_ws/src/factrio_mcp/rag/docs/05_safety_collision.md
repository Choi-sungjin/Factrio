# 운반 자세 및 도구 사용 (`category: safety`)

## 고상 운반 (`preset="carry"`)
- 물체를 잡고 주행할 때는 `move_arm(preset="carry")` (`x=0.10, z=0.30, pitch=0.0`)를 유지해 LiDAR(`z=0.138 m`)와 3층 `pi` 카메라 시야를 확보한다.
- 물체 운반 중에는 `pi` 카메라·LiDAR·코스트맵으로 주행·정렬·투입을 진행한다.

## MCP 도구 전용 원칙
- 미션 중 `docker exec`, `ros2` CLI, 소스코드 열람을 하지 않고 `astra_robot` MCP 도구만 사용한다.
- 거리 오차나 일시적 센서 흔들림이 있어도 임의로 `stop()`하고 포기하지 말고, 재관측·`align_to_bin`·`move_base`로 스스로 보정해 3종 분리수거를 끝까지 완수한다.
