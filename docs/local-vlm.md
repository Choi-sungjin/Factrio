# PA18 로컬 모델의 판단과 수행

캔이 보일 때 어떤 행동을 선택했는지, 그 행동이 실제 제어기까지 갔는지, 캔이 수거함 안에 들어갔는지는 서로 다른 기록에서 확인합니다.

## 실행 경로 비교

| 경로 | 입력 | 집기 요청을 발행하는 쪽 | 마지막 확인 지점 |
|---|---|---|---|
| [모델 재생](../learning/smolvla/replay.py) | 저장된 사진, 관절값, 한국어 지시 | ROS 발행 없음 | 예측값 4 × 5의 모양과 유한성 |
| [로컬 행동 플래너](../ros2_ws/src/factrio_vla/src/vlm_planner_node.cpp) | 손목 카메라와 `/vlm/mission` | 전송 모드의 `vlm_planner_node` | `/vlm/decision`과 `/vla/status` |
| [기존 전체 미션](../ros2_ws/src/factrio_brain_mission/src/brain_mission_node.cpp) | `/brain/instruction`, 물체·태그·로봇 상태 | `arm_mode:=smolvla`인 `brain_mission_node` | 그리퍼 실측 확인, 운반·투입 후 별도 판정 |

**한 번에 한 경로만 집기 요청을 발행합니다.** 전체 미션에서 행동 플래너를 함께 관찰할 때는 `dispatch:=false`를 유지합니다. 두 경로는 같은 `/vla/start`를 사용하며 서로를 순서대로 호출하지 않습니다.

현장용 맥북의 `pa18-mission 실행`은 실물 브링업 후 지시를 기다립니다. Foxglove에서 “분리수거해줘”를 보낼 때 사용하는 현장 게이트웨이의 `/v1/turn`과 이 브랜치의 `/v1/plan`은 입력 형식이 다릅니다. 현장 런처, 개인 설정, 모델 가중치는 이 브랜치에 포함하지 않았습니다. 기존 전체 미션의 기본 집기 방식은 `ik`이며 브랜치를 내려받아도 실물 설정은 그대로 유지됩니다.

## 캔 한 개의 데이터 흐름

1. [예제의 한국어 지시와 상태](../learning/smolvla/examples/isaac_can.json)를 읽습니다. 같은 시점의 손목 사진을 JPEG로 인코딩합니다.
2. [맥북 게이트웨이](../learning/smolvla/vlm_server.py)가 `POST /v1/plan`에서 `mission`, `image_jpeg_b64`, `history`를 받습니다. Gemma 4에는 `/v1/chat/completions`로 사진과 지시를 전달합니다.
3. 게이트웨이가 반환된 물체 종류와 행동 문장을 대조합니다. 아래는 **허용되는 응답의 예시**입니다.

```json
{
  "scene": "바닥에 빨간 캔이 누워 있다.",
  "target": "can",
  "subtask": "pick up the can",
  "done": false
}
```

4. `target`이 `can`인데 `subtask`가 `pick up the paper carton`이면 `valid=false`로 처리합니다. 작업과 완료를 동시에 요청해도 거부합니다. `none`이면 정책을 호출하지 않습니다.
5. [정책 노드](../ros2_ws/src/factrio_vla/src/vla_policy_node.cpp)는 실행할 때마다 최신 상태와 사진을 다시 읽습니다. [GPU 서버](../learning/smolvla/vla_server.py)의 `POST /v1/act`에 `task`, `state`, `image_jpeg_b64`를 보냅니다. 재생 도구에서는 같은 저장 프레임을 두 모델에 씁니다.
6. 응답의 한 행은 `[joint1, joint2, joint3, joint4, gripper]` 순서입니다. 앞의 네 값은 rad, 마지막은 m 단위의 절대 목표입니다. 정책 노드가 [경로 검사](../ros2_ws/src/factrio_vla/include/factrio_vla/arm_safety.hpp)를 거쳐 궤적 시간을 계산하므로 모델 추론 시간과 로봇 동작 시간은 다릅니다.

## 제어와 중단 조건

| 신호 | 검사와 처리 |
|---|---|
| `/astra_pa18/vla_operator` | 외부 운영 신호가 750 ms 이상 끊기면 시작 거부 또는 중단 |
| `/odom` | 최근 500 ms 이내 정차 표본 요구. 선속도 절댓값 0.01 m/s 미만, 각속도 절댓값 0.03 rad/s 미만 |
| `/gripper_feedback_broadcaster/values` | 최근 500 ms 이내 표본의 첫 값 절댓값이 30 이하여야 함 |
| `/joint_states` | 팔·그리퍼 측정값과 수신 시각 확인 |
| `/vla/stop`, `/brain_mission/cancel` | 정책 실행을 중단하고 진행 중인 목표 취소 |
| `/vla/status` | `gates`, `prepare`, `transit`, `act`, `done`, `stopped`, `error` 단계 구분 |

정책 노드는 자체적으로 운영 신호를 만들지 않습니다. 관찰 모드에서 서브태스크가 보인다는 사실만으로 실물 실행 권한이 생기지 않습니다. `/vla/stop`은 플래너의 전송도 멈춥니다.

## 재현과 검증

[관측] 2026-12-13, ROS 2 Lyrical, PC 로컬 환경에서 아래 명령을 실행했습니다.

```bash
python3 -m unittest discover -s learning/smolvla -p 'test_local_vlm.py' -v
# Ran 7 tests, OK

source /opt/ros/lyrical/setup.bash
cd ros2_ws
colcon build --packages-select factrio_vla
colcon test --packages-select factrio_vla
colcon test-result --verbose
# Summary: 10 tests, 0 errors, 0 failures, 0 skipped
```

### 실제 모델 연결과 시간 초과 원인

[관측] 맥북의 llama.cpp가 45초 유휴 후 가중치를 내리는 설정에서 `/v1/models`는 0.046초 만에 목록을 반환했습니다. 같은 시점의 추론 슬롯 확인은 120초가 지나도 끝나지 않았고 이어진 모델 목록 조회는 기존 4초 제한에 걸렸습니다. 슬롯만 기다린 별도 시험에서는 이미지 추론이 75초를 넘겼습니다.

게이트웨이는 준비 요청을 하나로 제한합니다. 모델 목록과 슬롯을 확인하고 배포본에 포함된 Isaac 사진으로 한 토큰을 생성합니다. 단독 스크립트로 복사할 때도 사진을 함께 복사해 `--warm-image`로 지정하세요. 참조 사진이 없으면 슬롯 확인만 수행하며 슬롯 API도 없으면 텍스트로 준비합니다. 준비 예산은 기본 300초, 실제 판단은 75초입니다. 재생은 준비를 최대 310초 기다립니다. 플래너는 준비 중(503 warming)이나 사용 중(429)에 기존 사진을 대기열에 쌓지 않고 다음 주기에 최신 사진을 읽습니다.

[관측] 같은 사진과 관절값으로 `분리수거해줘`를 두 번 재생했습니다. Gemma 4 26B A4B Q4_K_M의 두 판단 모두 `can`이었고 정책 서버의 실제 입력은 `pick up the can`이었습니다. SmolVLA `008000`의 모델 파일 SHA-256은 `9695f59b9c53a9197467890716e79dd367fc055e49da9765e70ad08b6c0739c7`입니다.

| 실행 기록 | 준비 대기 | 영상 판단 | 정책 추론 | 유한한 목표값 |
|---|---:|---:|---:|---:|
| [첫 실행](../learning/smolvla/examples/real-cold.json) | 70.821초 | 15.956초 | 250.2 ms | 4 × 5 |
| [연속 실행](../learning/smolvla/examples/real-warm.json) | 0.084초 | 11.900초 | 186.1 ms | 4 × 5 |

`ready_wait_ms`는 해당 실행의 대기 시간입니다. `server_warmup_ms`는 마지막으로 모델을 준비한 시간으로 두 번째 실행에서 다시 소요되지 않습니다. 두 기록은 저장 장면 하나로 검증한 결과이며 ROS 제어기는 연결하지 않았습니다.

### 이전 제어기 시험

| 별도 통합 시험 | 관측 결과 |
|---|---|
| 입력 | Isaac Sim에서 12월 12일 저장한 누운 캔 사진(384 × 288), 학습 시작 자세에 맞춘 모의 관절 상태 |
| 판단 | Gemma 4 형식의 모의 응답을 사용해 `observe_dispatch`에서 발행 0건, 전송 모드에서 `pick up the can` 1건 |
| 수행 | 실제 SmolVLA `008000`, 첫 묶음 4 × 5, 추론 215 ms, HTTP 왕복 220 ms. 팔·그리퍼 모의 액션 서버가 각각 목표를 받음 |
| 중단 | 취소 뒤 두 목표가 취소됐고 관찰 구간 동안 자동 재발행 0건 |
| 한계 | 이전 제어기 시험에 사용한 선택 응답은 모의 데이터입니다. 모의 제어기 시험에는 실제 케이블·전원 단자, 모터 지연·강성, 그리퍼 접촉, 파지와 투입 결과가 반영되지 않습니다. |

[모델 재생 절차](../README.md#실행)에서 실제 서버를 사용하면 선택 문장과 계산 시간이 출력됩니다. 모델 체크포인트 및 추론 환경에 따라 출력값은 바뀔 수 있습니다. 응답이 늦거나 판단이 불명확하면 이전 목표를 재사용하지 않습니다.
