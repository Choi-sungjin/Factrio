# Isaac 장면이 재현한 것과 실물에서 측정할 것

2026-11-28 기준으로 로봇 모델의 카메라 장착 위치·방향과 바퀴 간격이 Isaac 장면에 보존됐고, 정지한 두 장면에서 센서가 벽까지의 거리를 올바르게 출력했다. 실물 장착 편차, 제동 거리, 파지 중 미끄럼은 이 장면으로 판정할 수 없다. 작업 환경에서 대응되는 실물 rosbag이나 연결된 센서·구동기를 확인하지 못했다.

## 벽을 250 mm 옮겨 확인한 결과

로봇은 두 번 모두 같은 시작점에 두었다. 두 번째 실행에서는 정면 벽 중심의 x만 2.00 m에서 1.75 m로 옮겼다. 각 실행마다 Isaac을 새로 시작하고 물체가 안착한 뒤 320×240 깊이 영상과 수평 LiDAR 스캔을 캡처했다. 예상값은 ROS 로봇 모델(URDF)의 센서 위치, 장면 파일(USD)의 벽 안쪽 면, 각 광선의 방향으로 따로 계산했다.

| 측정 | 기본 장면 | 벽을 옮긴 장면 | 해석 |
|---|---:|---:|---|
| 깊이 영상 중앙 | 1,833 mm | 1,583 mm | 두 기대값 1,833.25 mm, 1,583.25 mm와 저장 영상의 1 mm 단위 안에서 일치 |
| LiDAR 정면 | 1,971.20 mm | 1,721.20 mm | 센서가 깊이 카메라보다 약 138 mm 뒤에 있어 같은 벽까지 더 길게 측정 |
| 400방향 LiDAR 기하 오차 | 최대 0.004 mm 미만 | 최대 0.004 mm 미만 | 외벽 4개·칸막이 2개·블록 1개에 대해 광선과 처음 만나는 면을 계산한 값과 비교 |

전체 400방향 중 59방향에서 거리가 1 mm 넘게 바뀌었다. 칸막이나 블록이 정면 벽을 가리는 방향에서는 가까운 장애물이 계속 먼저 관측됐다. 이 시험의 작은 오차는 동일한 가상 장면을 두 방식으로 계산한 결과다. 실제 레이저의 잡음, 투명한 물체의 반사, D435가 광택 있는 캔의 깊이를 놓치는 빈도는 별도 측정 대상이다. [기본 장면 측정](validation/lds03/geometry.json) · [이동 후 측정](validation/lds03/near/geometry.json)

![두 장면의 LiDAR 반사점과 깊이 카메라 및 LiDAR의 정면 거리](validation/lds03/wall-test.png)

**Astra의 RGB 판독**. 별도로 GPT-6.2 Astra에 파일명을 A와 B로 바꾼 컬러 영상 두 장만 보여 줬다. A가 벽을 옮긴 장면이며 B가 기본 장면이다. 수치나 정답은 프롬프트에 주지 않았다. 모델은 벽이 세로로 더 크게 보인다는 근거로 A를 골랐다. 한 쌍에서 원근 단서를 읽은 결과이며, 250 mm 변화량은 깊이와 LiDAR 데이터에서 측정했다. [Astra의 원문 응답](validation/lds03/astra-wall-answer.json)

## 로봇 모델과 실행 경로

종이 상자가 로봇 바로 앞에 있어도 정면 LiDAR는 뒤쪽 벽까지 약 1.97 m를 읽었다. 안착한 상자의 높이는 약 50 mm이고 레이저 스캔 평면은 바닥 위 138 mm를 지나기 때문이다. 이 배치에서 수거물을 찾고 접근할 때는 카메라 영상에서 상자를 찾아 해당 위치의 깊이를 확인해야 한다.

- **장착 기하**. URDF의 관절 변환을 바닥 기준 좌표계까지 합성해 USD의 월드 변환과 대조했다. 좌우 바퀴 중심 간 거리는 두 모델 모두 288 mm, RGB·깊이 광학 중심 간 좌우 간격은 15 mm였다. 두 카메라의 전방·위쪽 축도 ROS와 USD의 광학 좌표 관례를 변환한 뒤 일치했다. 이 비교는 모델 변환 과정에서 단위·축·장착 위치가 보존됐는지를 검사한다.
- **LiDAR와 시간**. 저장소의 LDS-03을 기준으로 기존 360방향·0.02~8 m를 400방향·0.05~12 m로 수정했다. Windows Isaac → WSL C++ 릴레이 → ROS 2 구독자에서 연속 12개 스캔의 frame, 표본 수, 각 간격, 거리 범위와 정면값을 확인했다. 128×96 스트리밍에서 메시지 시각 간격은 평균 126.8 ms였고 실효 주파수는 7.89 Hz였다. 공칭 10 Hz와 차이가 있다. 모든 광선은 같은 시점에 계산하므로 회전식 스캔 중 로봇이 움직일 때 생기는 왜곡은 남은 차이다. [ROS 수신 기록](validation/lds03/ros-scan.json) · [ROBOTIS LDS-03 사양](https://emanual.robotis.com/docs/en/platform/turtlebot3/appendix_lds_03/)
- **베이스**. 이전 40 mm 직진 시험에서 명령 반환 시점의 ROS 바퀴 오도메트리 변위는 33.33 mm였다. 독립적으로 기록한 Isaac 차체 위치는 양쪽 바퀴가 전진 목표였던 마지막 표본에서 시작 대비 33.66 mm, 다음 회전 목표의 첫 표본에서 36.50 mm였다. 이는 바퀴 명령에 따라 시뮬레이션 차체도 움직였음을 보여 준다. 위치 표본은 시뮬레이션 시간 100 ms 간격이며 명령 반환 시각과 동기화되지 않았다. 두 값의 차이를 슬립 추정이나 실물 주행 오차로 사용할 수 없다. [구동 구간 원시 표본](validation/lds03/drive-transition.csv) · [동작 반환값](validation/motion.jsonl)

## 재현

저장소 루트에서 아래 명령을 실행한다. 검사기는 NumPy, Pillow와 OpenUSD의 pxr 바인딩을 사용한다. 물리 장면 실행과 독립적으로 저장된 프레임을 다시 검사할 수 있다.

```powershell
$sim = "turtlebot/recycling_robot/recycling_bringup/isaac"
$fixture = "turtlebot/recycling_robot/docs/validation/lds03/front-nearer.usda"
$capture = Join-Path $env:TEMP "recycling-fidelity"
& C:/isaacsim/python.bat "$sim/observe.py" --output "$capture/base"
& C:/isaacsim/python.bat "$sim/observe.py" --output "$capture/near" --scene $fixture
python "$sim/check_geometry.py" "$capture/base"
python "$sim/check_geometry.py" "$capture/near" --scene $fixture
```

## 실물로 판정하는 기준

같은 로봇에서 센서 모델명을 확인하고 바닥에 로봇 기준점을 표시한다. 평면 표적을 두 거리에서 측량한 뒤 실물 RGB-D·CameraInfo·LaserScan·TF를 함께 기록하면 장착 오차와 거리별 편향을 나눠 볼 수 있다. 깊이의 중앙 편향과 무효 픽셀 비율, LiDAR의 각도별 편향과 수신 주기를 각각 비교한다. 주행은 40 mm 전진 및 0.12 rad 회전을 각 10회 반복해 외부에서 측정한 정지 위치·각도와 비교한다. 파지는 같은 크기·질량의 종이 상자와 캔으로 들어 올리기, 운반, 투입 단계별 성공 횟수를 남긴다. 보정에 쓰지 않은 거리·배치에서도 오차와 성공률을 다시 측정해야 실물 전이 여부를 판단할 수 있다. [측정 항목과 보정값 적용 방법](calibration.md)
