# 낮은 종이 상자 수거 시험

RGB·깊이 좌표 보정을 적용한 후속 실행은 [파지 보정 재시험](corrected-sort.md)에 기록했다.

2026-11-28, GPT-6.2 Astra가 Isaac Sim에서 낮은 갈색 종이 상자를 찾아 접근했다. 두 번 손가락을 닫았고 첫 시도에서 팔을 올렸으나 상자는 바닥에 남았다. 두 번째 시도 후 Astra가 현장에서 정지했다. 검증한 미션은 한 번이며, 그 안에 두 번의 파지 시도가 있다.

## 시험 조건

실시간 160×120 RGB·Depth, Codex 로그인, MCP → ROS 2 → MoveIt·ros2_control → 가상 OpenCR → Isaac 경로를 사용했다. 시험 전용 ROS domain 73과 가상 PTY에서만 구동을 활성화했다. 모델은 임무, 종이 통 색, 센서 장착 위치와 도구 제한을 받았다. 상자·통의 월드 좌표는 평가기에만 사용했다. RGB와 깊이 도구는 각각 22회 실행됐다. 팔 동작은 위치 목표로 요청했고 손가락은 모터 관절 목표로 제어했다. [도구 호출 및 반환값](validation/paper-sort/tools.jsonl) · [Astra의 관찰 및 판단](validation/paper-sort/astra.json)

| 단계 | 결과 | 근거 |
|---|---|---|
| 상자 찾기 | 성공 | Astra가 전방 바닥의 낮은 갈색 직육면체와 깊이 영상의 윤곽을 찾았다. 실물 종이의 재질 식별 정확도는 별도 시험 항목이다. |
| 접근 | 성공 | 회전 후 45 mm와 34 mm 전진 명령을 실행했다. Isaac 차체 원점과 상자 중심 사이의 수평 거리가 360.0 mm에서 최소 294.5 mm로 줄었다. |
| 파지·인양 | 실패 | 실제 손가락 이동으로 확인한 두 번의 닫힘 시점에 팔 끝과 상자 중심 간 3차원 거리는 61.2 mm, 44.0 mm였다. 상자의 최대 수평 이동은 2.56 mm, 바닥면의 최대 이격은 0.009 mm 미만이었다. |
| 운반·투입 | 미실행 | 마지막 RGB·Depth 관찰 뒤 stop이 성공했다. 종료 시 상자와 종이 통 중심 사이의 수평 거리는 1.334 m였다. |

![두 시도 후의 RGB와 깊이 영상](validation/paper-sort/trial-views.png)

그림은 도구와 같은 ROS 센서에서 수동 조작 없이 별도로 저장한 프레임이다. 첫 번째 쌍은 모델이 읽은 RGB보다 256 ms 이르고 두 번째 쌍은 같은 시각이다. 깊이는 센서 원본을 mm 단위로 저장한 뒤 가까운 영역을 보기 쉽게 색으로 바꿨다. 모델 입력은 0~5 m 범위의 회색조였다. [프레임 시각](validation/paper-sort/frames.json)

## 왜 실패했나

1. 첫 접근 목표 (0.320, 0.029, 0.081) m는 모델의 어깨 축에서 약 412.5 mm 떨어져 있었다. URDF에서 어깨부터 팔 끝까지 세 링크 길이의 합은 약 380.2 mm다. 이 목표는 관절을 모두 펴도 닿을 수 없다. MoveIt은 유효한 목표 자세를 찾지 못했다. Astra가 더 가까운 목표로 바꾸자 팔 이동과 닫기, 상승이 실행됐지만 첫 닫힘에서 팔 끝은 상자 중심보다 전방 x 기준 60.5 mm 뒤에 있었다.
2. 두 번째 닫힘에서 팔 끝은 상자 중심보다 x 방향으로 약 28 mm 뒤, z 방향으로 약 34 mm 위에 있었다. 상자가 조금 밀렸고 팔이 상자 영상을 가렸다. 이후 두 절대 상승 목표와 한 상대 상승 목표에서 MoveIt은 시작 자세의 `camera_link`와 `link4`가 충돌한다고 판정했다. 안전 검사가 세 요청을 모두 거부했다. 이는 MoveIt 충돌 모델의 판정이다. 실제 카메라 하우징에 가해진 접촉력을 측정한 결과는 없다. [ROS·MoveIt 원본 로그](validation/paper-sort/ros.log.gz)

평가기는 상자가 처음 바닥에 안착한 뒤부터 0.1초 시뮬레이션 시간 간격으로 차체, 팔 끝, 손가락, 상자의 중심 및 상·하면을 기록했다. 상자 바닥이 바닥면보다 10 mm 이상 높은 상태를 0.5초 유지하는 것을 인양 기준으로 잡았다. 두 번 모두 그 상태는 0초였다. 닫힘 시점은 왼쪽 손가락 관절이 15 mm를 넘어 열린 뒤 8 mm 미만으로 내려온 첫 표본이다. 이 값은 양쪽 손가락 사이의 간격이나 접촉력이 아니다. [평가 수치](validation/paper-sort/score.json) · [물리 위치 기록](validation/paper-sort/world.csv.gz)

## Real2Sim2Real에서 일치한 부분과 남은 차이

| 대상 | 이번에 재현하고 확인한 것 | 개별 실물에서 확인할 차이 |
|---|---|---|
| 카메라와 LiDAR | URDF와 USD에서 RGB·깊이 광학 중심 간 거리는 15 mm, LiDAR 높이는 138 mm다. 높이 50 mm인 상자는 수평 스캔 아래에 있고, 접근한 팔이 실제 렌더링된 영상에서 상자를 가렸다. | 실물 D435는 스테레오 영상과 적외선 프로젝터로 깊이를 구한다. Isaac은 표면까지의 기하학적 깊이를 렌더링한다. 같은 상자·조명·거리에서 깊이 누락과 장착 편차를 측정해야 한다. 모델에 전달한 8비트 깊이는 단계당 약 19.7 mm다. [D435 데이터시트](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf) |
| 팔과 작업공간 | 팔 4축과 그리퍼, 링크 길이, MoveIt 관절 한계와 자기충돌 검사를 사용했다. 가장 먼 목표의 도달 불가능성은 링크 길이로도 확인했다. | 실물 OpenMANIPULATOR-X의 공칭 도달 거리는 380 mm다. 개별 조립품의 관절 영점, 하중에서의 처짐, 카메라 외장과 팔 사이의 최소 간격은 아직 측정하지 않았다. [ROBOTIS 사양](https://emanual.robotis.com/docs/en/platform/openmanipulator_x/specification/) |
| 손가락과 종이 | Isaac은 32×28×50 mm, 12 g 상자를 중력과 접촉이 작용하는 강체로 계산했다. 손가락을 닫아도 상자를 팔에 강제로 붙이지 않았다. | 상자 압축, 패드 마찰, 실제 손가락 개구 폭과 전류·파지력 관계는 보정 전이다. 이번 실패에서 확인된 원인은 위치 오차와 충돌 판정이다. 마찰이 원인인지는 이 시험으로 판정할 수 없다. |
| 구동과 시간 | 실물용 ROS 하드웨어 플러그인과 DynamixelSDK가 가상 OpenCR과 통신했고, 차체 월드 위치가 실제로 변했다. | 전원·모터 부하·바닥 슬립·Pi 4 지연은 실측 전이다. 이전 128×96 시험의 스캔 수신은 7.89 Hz로 LDS-03의 공칭 10 Hz보다 느렸다. [주기·기하 비교](fidelity.md) |

실물에서 가장 먼저 대조할 값은 같은 저상 파지 자세에서의 **팔 끝과 상자 중심 간 거리**, **카메라 하우징과 팔 4번 링크 사이의 간격**이다. 안전한 자세에서 시작해 외부 눈금이나 측면 카메라로 재면, 로봇 모델의 장착 오차와 제어기가 목표를 추종하는 오차를 나눠 볼 수 있다. 이번 기록에는 실물 구동 결과가 없다.

## 재현

프로젝트 [실행 가이드](../README.md)에 따라 같은 장면을 시작하고 Isaac에 `--sensor-size 160 120 --sort-trace NEW_FILE.csv`를 전달한다. 같은 도메인·가상 포트를 사용하여 `sim_stack.bash --execute-in-sim --with-nav PORT`를 띄운 뒤 아래처럼 실행한다. 추적 파일은 매 실행 새 경로를 사용한다.

```powershell
./turtlebot/recycling_robot/recycling_bringup/test_astra.ps1 -PaperSorting -Domain 73 -VirtualPort /tmp/astra-sort73 -RosSetup /home/minty/astra-recycling-build/install/setup.bash -Output "$env:TEMP/paper-sort-result.json"
python turtlebot/recycling_robot/recycling_bringup/isaac/score_sort.py NEW_FILE.csv
```
