# 분리수거 미션 — 튜터 레퍼런스 분석 & 구현안 검토

출처: Google Drive 「분리수거-미션-실습.pptx」 (66장, 2026-11-30 업로드).
튜터 구현은 **Isaac Sim 녹화 회차** 기준이며, 우리는 **실물 TurtleBot3 + OpenMANIPULATOR-X**로 해야 한다는 점을 전제로 읽는다.

---

## 1. 튜터 구현 요약

### 1-1. 아키텍처 (프로세스·파일 분리)
```
chat.py (터미널, 한국어 주문) ──orders.json──▶ mission.py (Trial: 상태머신, Isaac 제어)
                                                 │ front.png / object.png / measurement.json / joint-input.json
                                                 ▼
                                           perception.py (VLM 추론 + VLA 추론)
                                                 │ inference.json {kind, vla[...]}
                                                 ▼
                                  Trial: 검증 → 이동/파지/배치 → events.log ("camera confirmed", "PASS")
chat.py status() ◀── events.log 집계로 "몇 개 끝났어?" 응답
```
- **정책(모델)은 바퀴·팔을 직접 제어하지 않는다.** 모델 출력 → 미션 제어기가 검사 → 검증된 명령만 전송.
- 주문 해석은 LLM이 아니라 **정규식 규칙 기반** ("페트병부터 수거해 줘" → `bottle`). 상태 질의도 로그 집계.
- `write_orders()`는 임시 파일에 쓰고 `replace()`로 **원자적 교체** (쓰는 도중의 JSON을 읽지 않도록).

### 1-2. 인지 (VLM + 3D)
- 물체 3종: `can_slim`(134 mm), `pet_bottle`(210 mm), `paper_pack`(95 mm). 인식기 추가 학습 **없음** (사전학습 모델 그대로).
- **AprilTag 36h11 (ID 21·22·23)**로 받침대를 찾고, 태그 주변 깊이 조건으로 물체 영역을 잘라 `object.png` 생성 → VLM 입력. 전방 전체 영상 `front.png` → VLA 입력.
- VLM = **SmolVLM2-500M**. 두 가지 질의:
  1. 객관식(A=캔/B=병/C=종이팩) → 첫 토큰 로짓 비교
  2. 자유 설명(형태·색·재질, max 36 tokens) → 설명에서 종류 추출
- **깊이 높이 보정**: `score − 0.5·((측정높이 − 기준높이)/0.015)²`.
  실제 사례: 페트병 영상 단독 로짓은 종이팩(9.16) > 병(8.98)으로 **오분류**였으나, 측정 높이 215 mm로 보정 후 병 8.92가 1위.
- **보정 결과와 자유 설명이 불일치하면 `hold`** → 요청 종류 검사에서 집기 차단.
- 3D: 핀홀 역투영 `X=(u−320)·Z/457.6`, 마스크 표면점들의 **중앙값** → 월드 좌표 → 종류별 파지 높이 오프셋(병: 받침대 70 mm + 153 mm).
- 오류 원인 분리 로그: 태그 검출 수 → 유효 깊이 화소 수 → VLM 최초 답 순서로 비교.

### 1-3. VLA (행동정책)
- RT-2 아이디어(행동 이산화)만 차용. **SmolVLM2 인코더 고정** + 작은 action head:
  `[마지막 토큰 특징 ⊕ 정규화 7축 상태] → LayerNorm → Linear(128) → SiLU → Linear(7×257)`, 축별 CE loss.
- 7축 = 전진, 회전, 팔 관절 4, 그리퍼 1. 양자화 `round((y+1)·128)` → 257 bins.
- 데이터: 공개 OMX 시연 1,114개 중 **4개 에피소드만**, 30 Hz에서 6프레임 간격, **0.2초 뒤 관절 목표를 정답**으로 → 176 샘플. **에피소드 단위 분할**(학습 3 / 평가 1).
- 보조학습: Flickr8k 16쌍으로 이미지-캡션 일치 BCE (가중치 0.15) → 그리퍼 MAE 0.524 → 0.554로 **오히려 악화**. 소규모라 결론 불가라고 명시.
- **실행에 쓴 출력은 마지막 축(그리퍼 열림) 하나뿐**: 0.015035 m. 팔 궤적은 해석적 IK, 차체는 별도 제어기.
- 어댑터 검사: `0.012 ≤ opening ≤ 0.019` 아니면 `RuntimeError` → `bench_pick` 미호출. 29 mm 시험 입력으로 **거부 검증**.
- 직접 시연 수집기 `ros_policy.py --record`: 5 Hz, RGB·관절·odom 근사동기화(0.10 s), `episode.json` + `frames.jsonl`.

### 1-4. 주행 (SLAM / Nav2)
- 녹화 회차(dialogue01)는 **자체 위치 피드백 제어기**로 이동 → Nav2 아님.
- 별도 Nav2 시험: Cartographer(2D scan 1개 + odom, IMU 없음, 0.12–3.5 m) → map_server + AMCL(500–2000 입자) → NavFn(Dijkstra) + **MPPI**(2000 샘플, 0.05 s × 56 = 2.8 s) → velocity_smoother → collision_monitor.
- 기본 도착 허용 오차 0.25 m / 0.25 rad → **작업대 정밀 도킹은 팀이 별도로**.
- ⚠️ 튜터 스스로 지적한 반면교사: 짧은 시험에서 저장된 지도 87×81칸이 **전부 미관측(205)** 인데 SUCCEEDED. → "저장 파일 + SUCCEEDED만으로 지도 품질 인정 불가".
- navmove05 통합 회차도 "고정 벽 도면 → 점유 지도"를 썼고 **새 SLAM 지도 미사용** → 발제 ⑥ 기준으로는 불인정 사례. 우리는 반드시 실주행 SLAM.

### 1-5. 조작 (MoveIt 2 / cuMotion)
- dialogue01: 해석적 IK + 직선 보간 (`Trial.ik()`, `move()`).
- navmove05/08: MoveIt `move_action`에 `pipeline_id='isaac_ros_cumotion'` → 접근 자세 계획, 닫기·들기·배치는 Isaac 제어. navmove08은 전 궤적 cuMotion.
- **들기 검증**: 들기 후 물체 z < 0.120 m 이면 `no physical lift` (시뮬 GT 위치 사용).
- **배치 검증**: 함 내부 좌표 + 손끝 이격(0.26 m) 확인 → **후퇴 후 새 깊이 영상**에서 함 내부 3D 점 ≥ 40 → `camera confirmed`.

### 1-6. 결과와 실패 사례
| 회차 | 결과 | 비고 |
|---|---|---|
| dialogue01 | 3/3 | 자체 주행 제어 |
| navmove01 | 2/3 | 종이팩 접근에서 cuMotion **자기충돌**, MoveIt 결과 −1, 궤적 0점 |
| navmove05 | 3/3 | Nav2 도착 6회, MoveIt 3회. 일부 Nav2 목표는 SUCCEEDED + 복구 오류 코드 |
| navmove08 | 2/3 | 종이팩 RGB 분류 선택됐지만 **설명 판정 hold** → 파지 전 정지 (보류 로직 정상 작동) |

### 1-7. 평가 관점 (슬라이드 37·38)
- 통합 점수 예: 3D위치 사용 2 / Nav 목표 전송 2 / **도착→팔 시작 자동 연결 0 (사람이 버튼)** / 배치 관측 판정 2 → 6/8, 자율 성공 0/1.
- 기록 기준: 시작 전(회차 ID, 지도 버전, 도착 오차, 재시도 한도) / 실행 중(주문·모델 원출력·Nav2 결과·팔 명령·카메라를 **같은 시간축**) / 실행 후(별도 ROS 도메인에서 bag 재생 → 재계산).
- 튜터 bag에는 `/cmd_vel`·모델 원출력이 없어 복원 불가 → **우리는 모델 원출력을 토픽으로 발행해 bag에 반드시 포함.**

---

## 2. 우리 프로젝트에 가져올 것

| # | 가져올 패턴 | 실물 적용 시 변경점 |
|---|---|---|
| 1 | 모델 ↔ 미션 제어기 분리, 모델은 "후보"만 제안 | ROS 2 노드로: `perception_node`, `policy_node`, `mission_node`(상태머신). 파일 대신 토픽/서비스 + 원출력도 토픽으로 발행(bag 재현용) |
| 2 | AprilTag로 받침대/수거함 식별 + ROI crop | 실물 태그 부착. 태그 자세로 카메라→로봇 좌표 검증(③ 3D 오차 측정 기준점)도 겸함 |
| 3 | VLM 점수 + **깊이 기하 보정** + 자유설명 일치 → 불일치 시 hold | 실물 물품 높이/폭 실측해 기준표 작성. 모호(후보 ≥2) 처리 로직은 튜터 코드에 없으므로 **추가 필요** |
| 4 | 역투영 + 마스크 점 중앙값 + 종류별 파지 오프셋 | 실 카메라 intrinsics(`camera_info`)·hand-eye/마운트 TF 캘리브레이션 필수 |
| 5 | VLA 출력 범위 검사 + 고의로 범위 밖 입력 넣어 거부 검증 | 축별 범위 + 작업공간 박스 + 1-step 최대 변화량 + 관절 한계. 거부 시 명령 미전송 로그 |
| 6 | Nav2 `SUCCEEDED` + 같은 `map` 프레임 도착 오차 + 정지 확인 후에만 팔 시작 | 0.25 m 허용오차는 너무 큼 → Nav2로 작업대 근처 → AprilTag 기반 **정밀 도킹** 단계 분리 |
| 7 | 들기 검증, 배치 후 후퇴·재관측 | 실물엔 GT가 없으므로 그리퍼 위치/전류 + 카메라 재관측으로 대체 |
| 8 | 에피소드 단위 train/eval 분할, 단일 변수 대조 실험(A/B/C) | VLA 평가·선택확장에 그대로 사용 |
| 9 | 실패 회차도 그대로 표로 남기기 | events/상태 전이 로그에 회차 ID 부여 |

---

## 3. 구현안 검토

발제 필수 조건 재확인: **VLM = 대상 판단(정상/모호/부재 → 보류)**, **VLA = 접근·집기·놓기 중 ≥1개를 "현재 영상+지시 → 행동 원출력 → 어댑터 → 검사 → 실물 실행"**. 두 역할은 별개라 **안 1과 안 2는 경쟁이 아니라 결합 가능**하다.

### 안 1. GPT API → robot action

**적합한 위치: VLM 단계 (강력 추천)**
- 입력: AprilTag ROI crop + 전방 영상 + 작업 지시. 출력: Structured Outputs(JSON Schema)로 `{decision: select|hold, target_class, candidates:[{class, bbox/point, conf}], reason}`.
- 모호/부재 판정을 GPT가 잘 하는 영역 → 튜터처럼 **깊이 기하 보정과 교차검증**해서 불일치면 hold.
- bbox/point → depth 역투영 → 3D (튜터 1-2 그대로).
- 원출력 JSON을 `std_msgs/String` 토픽으로 발행 → bag 재현 시 동일 JSON으로 판정 재계산 가능 (재추론 불필요).

**VLA로 쓰는 경우 (GPT가 행동 출력)**
- 형태: 영상+지시+관절상태 → 접근 waypoint / 그리퍼 개폐 / EE delta를 JSON으로 출력 → 어댑터 검사 → IK/MoveIt 실행. (VoxPoser·MOKA·PIVOT 계열의 "VLM-as-policy")
- 장점: 학습 불필요, 빠른 프로토타입, 언어 일반화 좋음.
- 리스크:
  - **"VLA로 인정되는가"가 불확실** → 1일차 튜터 검토에서 반드시 확인. (발제는 "영상과 지시로 행동을 만드는 모델"이라 문구상 가능성은 있으나, 튜터 자료는 학습된 행동정책을 VLA로 다룸)
  - 지연 1–5 s, 네트워크 의존, 비결정성 → 폐루프 제어엔 부적합. **단발성 목표(접근 자세 1개, 그리퍼 개폐값)** 정도로 한정해야 함.
  - 숫자 좌표 정밀도 낮음 → 출력은 "픽셀 포인트" 같은 이미지 공간으로 받고 3D 변환은 우리 코드가.
  - API 키는 `.env` + `.gitignore`, 로그·영상·bag에 절대 포함 금지.

### 안 2. VLA 모델 구현 및 튜닝

**레벨별 선택지**
| 레벨 | 모델 | 장점 | 비용/리스크 |
|---|---|---|---|
| L0 (튜터식) | 고정 VLM 인코더 + 작은 이산 action head | 하루 내 구현, CPU 추론 가능, 튜터 코드 참고 가능 | 성능 제한, 사실상 1축만 사용 |
| L1 (추천) | **SmolVLA (~450M, LeRobot)** fine-tune | OMX/LeRobot 생태계, action chunk, 단일 GPU 학습 가능 | 실물 텔레옵 데이터 수십 에피소드 필요 |
| L2 | π0 / π0.5 (openpi), GR00T N1.x | 강한 사전학습 | VRAM·학습시간 큼, 9일 일정에 과함 |
| L3 | OpenVLA-7B (LoRA) | 문서 많음 | 4-DOF OMX에 오버킬, 추론 느림 |

**VLA 담당 범위 권장: "접근(approach)" 단일 동작**
- 출력: 4관절 + 그리퍼 action chunk (또는 EE delta). 집기 닫기·들기·놓기는 IK/MoveIt.
- 어댑터 검사: 관절 한계, 작업공간 박스, step당 최대 Δ, 그리퍼 범위, 자기충돌(MoveIt 상태 검사).

### 학습 방식: RFM 가중치 → 합성 SFT → 실물 RL

**권장 파이프라인**
```
RFM 사전학습 가중치 (SmolVLA base 등)
  └▶ Stage 1. 합성 데이터 SFT (Isaac Sim)
        - 튜터 Isaac 에셋(can/bottle/carton USD) 재사용
        - 스크립트 expert(IK 기반 접근 궤적)로 수백~수천 에피소드 자동 생성
        - 도메인 랜덤화: 조명, 텍스처, 물체 위치/회전, 카메라 외부파라미터 ±
  └▶ Stage 2. 실물 데이터 SFT (co-training: sim + real 혼합)
        - 실물 텔레옵 20–50 에피소드 (LeRobot record 또는 튜터 ros_policy.py --record 방식)
        - 카메라 장착 위치·해상도를 sim과 일치시키는 게 sim-to-real의 핵심
  └▶ Stage 3 (선택). 실물 개선
        - 현실적 대안: 실물 rollout 중 성공 에피소드만 다시 SFT (filtered BC / RWR 류)
        - 또는 실패 지점에서 사람이 교정한 데이터 추가 (DAgger 류)
```

**실물 RL에 대한 솔직한 판단**
- 9일·72시간 필수 범위 내에서 **실물 온라인 RL은 비현실적** (보상 자동화·리셋·안전·샘플 효율 모두 문제).
- RL을 하고 싶다면 **Isaac Lab에서 sim RL**(PPO 등으로 residual policy, 또는 VLA 위 residual head)을 하고 실물은 SFT/필터링 BC로 마무리하는 쪽이 가능성 있음.
- 어느 쪽이든 **선택 확장**으로 두고, 필수 공정(물품 1개 전 공정 연결)을 먼저 끝낸다.

### 결합 추천안
```
[작업 지시] ─▶ GPT VLM (select/hold + 2D point, JSON)
                   │ + depth 높이/폭 기하 교차검증 → 불일치면 HOLD (후속 차단)
                   ▼
            3D 역투영 → map/base 좌표 (TF)
                   ▼
            Nav2 (실주행 SLAM 지도) → SUCCEEDED + 오차 검사 → AprilTag 정밀 도킹
                   ▼
            VLA(SmolVLA fine-tuned) "approach the <target>" → action chunk 원출력
                   │ 어댑터: 단위·범위·관절한계·작업공간 검사 → 거부 시 명령 미전송
                   ▼
            IK/MoveIt: 닫기 → 들기(검증) → 수거함 이동 → 놓기
                   ▼
            후퇴 → 새 관측(깊이 점 수/태그 기준 오차 mm) → SUCCESS / FAIL / UNVERIFIED
```
- **Plan A (필수 보장)**: GPT VLM + 튜터식 L0 VLA(또는 GPT 출력 VLA)로 6일차까지 전 공정 연결.
- **Plan B (성능)**: 병렬로 SmolVLA 합성→실물 SFT 진행, 준비되면 approach 단계만 교체 (어댑터 인터페이스 동일하게 설계).
- 둘의 출력 형식을 같은 `ActionCandidate` 메시지로 통일하면 교체·비교 실험이 쉬움.

---

## 4. 1일차 튜터 확인 질문
1. GPT 같은 범용 API VLM이 행동(접근 waypoint/그리퍼값)을 출력하는 방식이 **VLA 요건으로 인정**되는가?
2. 실물 로봇에서 Isaac 튜터 코드(`final_run/`, `src/learning/`)를 참고·재사용해도 되는가? 저장소 접근 경로는?
3. 공개 OMX 시연 데이터셋(1,114개)의 정확한 출처·리비전.
4. 학습용 GPU 자원(VRAM) 및 로봇 탑재/원격 추론 환경.
5. 분리수거 물품 실물(캔/페트병/종이팩)과 수거함·받침대 제공 여부, AprilTag 부착 허용 여부.
