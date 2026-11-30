# Real2Sim 측정과 Sim2Real 비교

현재 확인된 센서 장착 기하와 미로 벽 측정 오차, 실물 검증에 필요한 데이터는 [Real2Sim 시험 기록](fidelity.md)에 정리했다.

## 동일 조건 만들기

실물 Waffle Pi와 Isaac 장면에서 바닥에 같은 기준점을 정한다. 같은 거리의 평면 표적, 미로 벽, 물체와 통을 놓고 시작 자세와 조명을 기록한다. 시뮬레이션의 종이 상자 12 g과 캔 16 g은 시험용 가정이다. LiDAR는 USD 충돌체에 대한 수평 raycast다. 반사율, 유리, 실물 D435의 스테레오 깊이 누락, 마찰 변동은 장면에서 자동으로 재현되지 않는다.

| 측정 대상 | 실물에서 기록 | 비교 단위 |
|---|---|---|
| D435 | RGB·depth CameraInfo의 K·크기, optical frame→base_footprint 변환, 표적까지 거리별 유효 깊이 | 재투영 오차 px, 깊이 중앙 오차 mm, 무효 픽셀 비율 |
| LiDAR | base_scan→base_footprint, 같은 자세에서 직선 벽 4면 스캔 | 각도별 거리 편향 m, 무효 구간, 주기 ms |
| 베이스 | 0.04 m 직진·0.12 rad 회전 10회, cmd_vel·odom·외부 자 측정 | 이동 및 회전 오차, 정지 거리, 명령→응답 지연 |
| 팔·그리퍼 | 같은 시작 관절, 팁 위치, 모터 tick별 손가락 사이 거리 | 관절·팁 오차, 개구 폭 mm, 접촉 후 미끄럼 |
| 환경 | 물체 질량·크기, 바닥과 손가락 패드의 마찰, 조명·통 표식 | 영상 분류 혼동, 파지·운반·투입 각각의 성공 횟수 |

비교 시 오도메트리와 외부 측정치를 함께 보관한다. 같은 소프트웨어가 계산한 odom끼리만 비교하면 바퀴 슬립과 반지름 오차를 놓칠 수 있다. 센서 기록은 그래프에서 확인한 토픽을 사용해 `ros2 bag record -o RUN_NAME TOPIC1 TOPIC2 ...`로 수집한다. 보정에 사용한 주행과 평가 주행을 나눈다.

## 측정값 적용

Isaac의 `observe.py`와 센서 릴레이를 켠 `run_isaac.py`는 모두 `--calibration FILE.json`을 받는다. 항목을 생략하면 기존 장면값을 사용한다. 적용은 해당 실행의 USD session layer에 한정된다. 다음은 형식 설명을 위한 예시이며 실제 계측 결과는 아니다.

```json
{
  "cameras": {
    "depth": {
      "intrinsics": {"width": 640, "height": 480, "fx": 336, "fy": 336, "cx": 320, "cy": 240},
      "optical_to_base": {"translation_m": [0.1167547, 0.0175, 0.0875], "quaternion_xyzw": [-0.5, 0.5, -0.5, 0.5]}
    }
  },
  "scan_to_base": {"translation_m": [-0.0212, 0, 0.138], "quaternion_xyzw": [0, 0, 0, 1]},
  "objects": {"PaperCarton": {"mass_kg": 0.012}, "Floor": {"static_friction": 0.6, "dynamic_friction": 0.5}}
}
```

카메라 보정에는 rectified pinhole 영상의 K를 사용한다. color 스트림도 같은 형식이다. 출력 종횡비를 측정 해상도와 맞춘다. mount는 각 광학·스캔 좌표의 점을 base_footprint로 옮기는 변환이다. 시뮬레이션 장착 위치를 바꾸면 ROS에 제공하는 URDF/TF도 같은 외부 보정값으로 갱신한다. 물리 마찰값은 실측 미끄럼 시험으로 보정한다. 가상 보드가 근사한 그리퍼의 m/rad 비, 모터 전류와 접촉력은 별도 실측이 필요하다.

고정된 벽·통 배치를 변경하면 `export_map.py OUTPUT_DIR`로 지도와 YAML을 다시 생성한다. 실물 지도는 실제 SLAM/측량 결과를 연결한다. 성공률을 보고할 때 고정 장면 반복과 위치·질량·조명 변경 조건을 분리하고, 분류 오류·접근 실패·파지 실패·투입 실패를 각각 집계한다. Pi 4에서는 같은 해상도로 에이전트와 센서 노드의 RSS, 센서 손실, API 왕복시간, 주행 정지 지연을 함께 기록한다.
