# Factrio — Gemma 4 × SmolVLA 브랜치

PA18이 **“분리수거해줘”**라는 지시와 손목 영상을 보고 집을 물체를 고릅니다. `local-vlm`은 시각·언어·행동(VLA)을 두 단계로 나눕니다. **Gemma 4**가 사진 속 캔을 보고 `pick up the can`을 선택하면, **SmolVLA**가 최신 영상과 관절값을 이용해 팔과 그리퍼의 다음 목표를 예측합니다.

| 항목 | 이 브랜치 |
|---|---|
| 상위 행동 선택 | 맥북의 Gemma 4 26B가 장면·대상·집기 명령·완료 여부를 JSON으로 반환 |
| 집기 수행 | PC GPU의 SmolVLA가 한 번에 4개 시점의 절대 목표를 예측. 각 목표는 팔 관절 4개와 그리퍼 1개 |
| 제어 | PA18의 `vla_policy_node`가 경로와 실측 상태를 검사하고 두 제어기에 궤적 전달 |
| 탐색·운반 | 전체 미션의 `brain_mission_node`가 물체 접근과 수거함 이동을 담당. 집기 단계에서 정책 호출 가능 |
| 결과 판정 | 정책 종료, 물체를 쥔 상태, 수거함 투입을 각각 구분 |

## 결과

[관측] 2026-12-13에 Isaac Sim에서 저장한 사진과 관절값을 실제 Gemma 4 26B와 SmolVLA에 두 번 입력했습니다. 두 번 모두 빨간 캔을 선택했고 SmolVLA가 4 × 5 목표를 반환했습니다. 모델 재생에는 ROS 명령 발행이 없습니다. **실물 3종 수거·투입은 미검증**입니다.

| 검증 | 입력과 결과 |
|---|---|
| [첫 실행](learning/smolvla/examples/real-cold.json) | 준비 대기 70.821초 · Gemma 4 판단 15.956초 · `pick up the can` → SmolVLA `008000` 추론 250.2 ms |
| [연속 실행](learning/smolvla/examples/real-warm.json) | 준비 대기 0.084초 · Gemma 4 판단 11.900초 · 같은 집기 문장 → SmolVLA 추론 186.1 ms |
| 모의 제어기 | 실제 SmolVLA와 격리된 ROS 2 제어기를 연결. 시작 직후와 운영 신호가 없을 때 목표 발행 0건 |
| 취소 경로 | 정지 요청, 운영 신호 단절, 그리퍼 전류 기준 초과를 각각 재현. 세 경우 모두 팔과 그리퍼 목표 취소 확인 |
| 자동 시험 | C++ 판정 시험 10개와 Python 계약 시험 7개 통과 |

[재생용 손목 사진](learning/smolvla/examples/isaac_can.jpg) · [같은 시점의 관절값](learning/smolvla/examples/isaac_can.json) · [검증 절차와 한계](docs/local-vlm.md)

## 실행

### 모델만 연결해 보기

저장소 루트에서 각 명령을 별도 터미널로 실행합니다. 아래 재생은 ROS 토픽을 발행하지 않습니다. 맥북에 Gemma 4의 이미지 입력을 지원하는 로컬 서버가, GPU PC에 학습한 SmolVLA 체크포인트와 LeRobot 환경이 필요합니다.

```bash
# 맥북 · 로컬 모델 서버의 /v1/models와 /v1/chat/completions 사용
python3 learning/smolvla/vlm_server.py --upstream http://127.0.0.1:8080 --warm-image learning/smolvla/examples/isaac_can.jpg

# GPU PC · 체크포인트 디렉터리는 설치 위치에 맞게 지정
export CKPT="$HOME/waffle_mpx/learning_runs/trash-compare/smolvla-train/checkpoints/008000/pretrained_model"
"$HOME/waffle_mpx/.venv-lerobot/bin/python" learning/smolvla/vla_server.py "$CKPT"

# GPU PC · 맥북 SSH 별칭이 mba인 환경
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8771:127.0.0.1:8771 mba

# GPU PC · 두 서버 확인 후 저장된 한 장면 재생
curl -sS http://127.0.0.1:8771/v1/health  # 준비 중에는 HTTP 503 warming
curl -fsS http://127.0.0.1:8770/v1/health
python3 learning/smolvla/replay.py --report /tmp/can-replay.json
```

### PA18에서 판단 관찰

[빌드](#빌드)를 마치고 두 모델 서버를 PA18의 로컬 포트로 연결한 상태에서 실행합니다. 손목 카메라가 `/pa18/wrist/compressed`를 발행해야 합니다.

```bash
# PA18 · 터미널 1
source ros2_ws/install/setup.bash
ros2 launch factrio_vla vlm_planner.launch.xml dispatch:=false mission:="분리수거해줘"

# PA18 · 터미널 2
source ros2_ws/install/setup.bash
ros2 topic echo /vlm/decision
```

기본값은 관찰 전용입니다. `observe_dispatch`는 선택한 문장을 보여 줍니다. 이 모드에서는 `/vla/start` 발행자를 만들지 않습니다. 현장용 `pa18-mission 실행`은 브링업과 대기까지 담당하며, 별도로 설치한 Foxglove의 Gemma 4 입력란에서 지시를 보냅니다. [두 실행 경로의 차이](docs/local-vlm.md)를 먼저 확인하세요.

## 노드 구성

둥근 상자는 노드·서버, 네모는 ROS 토픽입니다. 실선은 데이터 흐름, 점선은 HTTP 요청·응답 또는 ROS 액션입니다. 파랑은 PA18, 초록은 맥북, 보라는 GPU PC입니다.

**① 시각·언어 입력과 행동 선택**

```mermaid
flowchart LR
  classDef robot fill:#E8F0FE,stroke:#536787,color:#172033
  classDef mac fill:#DCFCE7,stroke:#536787,color:#172033
  classDef topic fill:#FFFFFF,stroke:#536787,color:#172033
  W["/pa18/wrist/compressed"]:::topic --> P(["vlm_planner_node"]):::robot
  M["/vlm/mission"]:::topic --> P
  S["/vla/status"]:::topic --> P
  P -. "/v1/plan" .-> G(["vlm_server.py"]):::mac
  G -. "영상과 지시" .-> L(["Gemma 4"]):::mac
  L -. "JSON" .-> G
  G -. "검증한 행동" .-> P
  P --> D["/vlm/decision · /vlm/raw"]:::topic
  P -->|"dispatch=true"| A["/vla/start"]:::topic
```

**② 행동 예측과 관절 제어**

```mermaid
flowchart LR
  classDef robot fill:#E8F0FE,stroke:#536787,color:#172033
  classDef gpu fill:#F3E8FF,stroke:#536787,color:#172033
  classDef topic fill:#FFFFFF,stroke:#536787,color:#172033
  T["/vla/start"]:::topic --> V(["vla_policy_node"]):::robot
  F["/pa18/wrist/compressed<br/>/joint_states"]:::topic --> V
  O["/odom · 운영 신호<br/>그리퍼 전류"]:::topic --> V
  X["/vla/stop<br/>/brain_mission/cancel"]:::topic --> V
  V -. "/v1/act" .-> GPU(["vla_server.py<br/>SmolVLA"]):::gpu
  GPU -. "관절 목표 4 × 5" .-> V
  V -. "FollowJointTrajectory" .-> ARM(["arm_controller"]):::robot
  V -. "FollowJointTrajectory" .-> GRIP(["gripper_controller"]):::robot
  V --> R["/vla/status"]:::topic
```

| 패키지·구성 요소 | 역할 |
|---|---|
| [factrio_vla](ros2_ws/src/factrio_vla) | 행동 선택 노드, 정책 실행 노드, 관절 경로 검사 |
| [learning/smolvla](learning/smolvla) | 모델별 HTTP 서버, 시뮬레이션 관측 재생 |
| [factrio_brain_mission](ros2_ws/src/factrio_brain_mission) | 기존 전체 미션의 탐색·접근·집기 결과 판정·운반 |
| [factrio_navigation](ros2_ws/src/factrio_navigation) | 지도·위치 추정과 Nav2 이동 설정 |
| [factrio_bringup](ros2_ws/src/factrio_bringup) | 로봇 하드웨어, 카메라와 제어기 기동 |

## 미션 흐름

**전체 미션의 설계 순서**는 지시 수신 → 물체·수거함 탐색 → 접근 → 집기 → 파지 확인 → 운반 → 투입 확인 순으로 진행합니다. 파지에 실패하면 접근 단계로 돌아가고, 투입을 확인하지 못하면 해당 물체를 완료 목록에서 제외합니다.

아래는 한 물체를 집을 때의 호출 순서입니다. 플래너가 다음 행동을 한 번 고르면 정책 노드가 더 빠른 주기로 손목 영상과 관절값을 다시 읽습니다.

```mermaid
sequenceDiagram
  autonumber
  participant P as PA18 플래너
  participant G as Gemma 4
  participant V as PA18 정책 노드
  participant S as SmolVLA
  participant C as 팔과 그리퍼
  P->>G: 지시 + 손목 사진 + 이전 시도
  G-->>P: 대상과 집기 문장 또는 none
  alt 관찰 전용 또는 대상 불명확
    P->>P: 판단만 기록
  else 전송 허용 및 유효한 집기 문장
    P->>V: /vla/start
    V->>V: 운영 신호, 정차, 전류, 관절 상태 확인
    loop 실행 조건이 유지되는 동안
      V->>S: 최신 사진 + 상태 5개 + 집기 문장
      S-->>V: 절대 목표 4개
      V->>V: 관절 한계와 경로 검사
      V->>C: 검사 통과 시 궤적 전송
      C-->>V: 실행 결과와 새 관절값
    end
    V-->>P: /vla/status로 종료 상태 보고
  end
```

### 0. 시작 점검
두 서버의 상태와 센서 수신을 확인합니다. 정책 노드는 시작 시 대기합니다. 실행하려면 외부 운영 신호와 정지한 차체, 유효한 그리퍼 전류·관절값이 필요합니다.

### 1. 탐색과 접근
전체 미션은 시야에서 물체 후보를 찾아 위치와 자세를 추정하고 집기 위치까지 접근합니다. 단독 모델 재생에서는 이미 접근한 시점의 사진을 사용합니다.

### 2. 대상 확인과 행동 선택
Gemma 4는 사용자의 지시와 손목 사진, 이전 시도를 읽습니다. 게이트웨이가 물체와 행동 문장의 조합을 검사합니다. `none`이나 형식 오류는 정책에 보내지 않습니다.

| 대상 | Gemma 4가 선택하고 SmolVLA가 받는 문장 | 전체 미션의 수거함 태그 |
|---|---|---|
| 캔 | `pick up the can` | 30 |
| 페트병 | `pick up the plastic bottle` | 31 |
| 종이팩 | `pick up the paper carton` | 32 |

### 3. 작업 전달
플래너가 이전 작업의 상태를 확인합니다. 전달 모드에서 같은 행동은 연속 2회, 지시당 총 4회까지 허용합니다. 중지·오류 뒤에는 자동 재전송을 멈춥니다.

### 4. 집기
SmolVLA가 손목 JPEG, `[joint1, joint2, joint3, joint4, gripper]`, 집기 문장을 받습니다. 정책 노드는 예측값의 유한성, 한 번의 변화량, 관절 범위, 바닥과 카메라 간격을 검사합니다. 한 묶음이 끝나면 새 영상과 관절값으로 다시 추론합니다.

### 5. 집기 확인
`/vla/status`의 `done`은 정책 실행 구간이 끝났다는 뜻입니다. 전체 미션은 그리퍼가 완전히 닫히거나 열린 상태인지 실측값으로 추가 확인합니다. 물체가 잡히지 않았으면 다시 관측합니다.

### 6. 운반과 투입
전체 미션은 물체 종류에 대응하는 태그의 수거함으로 이동해 하역합니다. 이 브랜치의 SmolVLA 동작 범위는 집기까지입니다. 현장 설계에서는 전방 던지기(`th`) 후 실패가 확인되면 물체를 다시 집어 직접 놓습니다. 이 복구 단계의 실물 완주는 검증 전입니다.

### 7. 종료
플래너는 전송 모드에서 유효한 완료 응답이 2회 연속일 때 지시를 종료합니다. 전체 분리수거의 성공 판정에는 각 물체가 해당 수거함 안에 들어간 별도 증거가 필요합니다.

## 기록·재현

| 위치 | 기록 |
|---|---|
| `/vlm/raw` · `/vlm/decision` | 모델 원문, 허용 여부, 선택한 행동과 판정 이유 |
| `/vla/status` | 준비·실행·정지·오류·종료 단계 |
| `~/vla_runs/<시각>/` | 관측 사진 `chunk_NNN.jpg`, 상태·목표·지연 `steps.jsonl` |
| [examples](learning/smolvla/examples) | 동일 입력으로 모델 경계를 다시 확인할 수 있는 Isaac 샘플 |

## 주요 설정 파일

| 파일 | 확인할 내용 |
|---|---|
| [vlm_planner.launch.xml](ros2_ws/src/factrio_vla/launch/vlm_planner.launch.xml) | 입력 영상, 지시, 관찰·전송 구분 |
| [vla_policy.launch.xml](ros2_ws/src/factrio_vla/launch/vla_policy.launch.xml) | 서버 주소, 시작 시 대기, 속도·가속도, 최대 묶음 수 |
| [vlm_decide.hpp](ros2_ws/src/factrio_vla/include/factrio_vla/vlm_decide.hpp) | 반복 제한과 완료 판정 |
| [arm_safety.hpp](ros2_ws/src/factrio_vla/include/factrio_vla/arm_safety.hpp) | 관절 범위, 손끝 위치와 부품 간격 |
| [brain_mission.launch.xml](ros2_ws/src/factrio_brain_mission/launch/brain_mission.launch.xml) | 전체 미션의 `dry_run`과 `arm_mode` |

## 빌드

```bash
# 저장소 루트에서 ROS 2 Lyrical 환경 사용
source /opt/ros/lyrical/setup.bash
cd ros2_ws
colcon build --packages-select factrio_vla
colcon test --packages-select factrio_vla
colcon test-result --verbose
source install/setup.bash
```

## 관련 문서

- [실행 경로 비교와 시험 방법](docs/local-vlm.md)
- [전체 미션의 탐색·집기·운반 로직](ros2_ws/src/factrio_brain_mission/README.md)
- [Nav2 구성](ros2_ws/src/factrio_navigation/README.md)
