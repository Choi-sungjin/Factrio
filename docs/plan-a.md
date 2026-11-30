# Plan A — 실행 계획 (GPT VLM + 경량 VLA, 전 공정 우선 연결)

목표: **6일차(12/9)까지 물품 1개 전 공정 자율 완주**, 7~8일차 평가·재현, 9일차 시연.
원칙: 기능 고도화보다 **연결 → 기록 → 측정**. 모든 단계는 "다음 단계 진입 조건"을 코드로 검사한다.

> 일차-날짜 매핑은 평일 기준 추정 (12/2 수 ~ 12/14 월). 운영 공지와 다르면 수정.
> 장비 사양(카메라 종류, GPU, 네트워크)은 배정 후 확정하고 이 문서에 반영.

---

## 0. 미션 초안 (v0 → 1일차 튜터 검토 후 v1 고정)

- **한 문장**: 작업대(AprilTag 받침대) 위에 놓인 재활용품 중 **지시된 종류 1개**를 골라, 맵 반대편의 **해당 종류 수거함 구역**에 놓는다.
- 물품: 캔 / 페트병 / 종이팩 (실물 크기·무게가 OMX 그리퍼·가반하중 안인지 **사전 실측**)
- 수거함: OMX 도달 범위 안 높이의 낮은 함 or 표시된 바닥 구역 + AprilTag 기준점
- 지시 예: "페트병을 수거해 줘"
- VLM 시험 장면:
  - 정상: 지시 종류 1개 + 다른 종류
  - 모호: 지시 종류 2개 이상
  - 부재: 지시 종류 없음
- **VLA 담당: 접근(approach)** — 사전 파지 자세(4관절) + 그리퍼 열림값 후보. 닫기·들기·운반·놓기는 IK.
- 성공: 개입 없이 완료 + 후퇴 후 새 관측으로 함 내부 확인 + 함 기준점 대비 오차 ≤ **TBD mm**
- 실패: 오물품 / 허용 오차 밖 / 낙하. 미확인: 최종 관측 불가.
- 재시도: 자동 재관측 TBD회, 파지 재시도 TBD회 (v1에서 숫자 확정)
- 최소 범위 → 확장: 물품 1개 → 3종 순차 수거

---

## 1. 시스템 구조 (ROS 2)

```
/order (지시) ─▶ mission_node (상태머신, 단일 진실원천)
                            │ 서비스 호출
        ┌───────────────────┼───────────────────────┬────────────────────┐
        ▼                   ▼                       ▼                    ▼
   vlm_node (GPT)     localize_node            Nav2 + docking       vla_node → adapter
   select/hold+point  tag ROI·depth→3D·TF      NavigateToPose       후보 → 검사 → 채택/거부
        │                   │                       │                    │
        └──── 원출력·판정을 전부 토픽으로 발행 → rosbag2 ────────────────┘
                                                    arm_node (IK: close/lift/place)
```

### 패키지
| 패키지 | 내용 |
|---|---|
| `factrio_interfaces` | msg/srv: `VlmDecision`, `ObjectPose`, `ActionCandidate`, `AdapterResult`, `RunEvent` |
| `factrio_perception` | `vlm_node`(GPT, 녹화/실시간 입력), `localize_node`(AprilTag + depth 역투영 + 기하 검증) |
| `factrio_policy` | `vla_node`(경량 VLA 추론), `adapter.cpp`(순수 함수, gtest 단위테스트 대상) |
| `factrio_manipulation` | `arm_node`(OMX IK, 집기·들기·놓기, 들기 검증) |
| `factrio_mission` | `mission_node`(상태머신), `run_id` 발급, 결과 판정 |
| `factrio_bringup` | launch, Nav2/Cartographer params, 맵, `record.sh`(bag) |
| `tools/` | `recompute`(rosbag2_cpp, bag → 판정 재계산), `metrics`(회차 표 → 지표) — C++ |

### 핵심 설계 규칙
- **모델 원출력과 판정 로직 분리**: `vlm_node`는 GPT 원문 JSON을 `/vlm/raw`로 발행. 판정(`decide()`)은 순수 함수. bag 재생 시 같은 함수로 재계산.
- 모든 메시지에 `run_id`, `stamp`. 상태 전이는 `/state`(`RunEvent`)로 발행.
- 모델은 명령을 직접 보내지 않는다. `mission_node`만 Nav2·팔에 명령.
- API 키는 `.env`(gitignore). 로그·bag에 키·요청 헤더 기록 금지.

### 상태머신 (mission_node)
```
IDLE → OBSERVE_STATION → VLM_DECIDE ─hold→ HOLD(종료, 후속 차단)
                               └select→ LOCALIZE_3D → NAV_TO_STATION → DOCK
→ VLA_APPROACH ─reject→ (재시도 n회) → FAIL
              └accept→ GRASP → LIFT_VERIFY → NAV_TO_BIN → DOCK_BIN → PLACE
→ RETREAT → VERIFY_PLACEMENT → SUCCESS | FAIL | UNVERIFIED
(어느 상태든) E-STOP/timeout → ABORT
```
각 화살표의 진입 조건 예:
- `NAV_*` → 다음: `SUCCEEDED` + map 프레임 위치 오차 < 임계 + 속도 ≈ 0
- `DOCK` → `VLA_APPROACH`: 태그 기준 상대 자세 오차 < 임계

---

## 2. 컴포넌트별 구현 방침

### 2-1. VLM (GPT)
- 입력: 태그 ROI crop + 전방 전체 영상 + 지시문.
- 출력: Structured Outputs JSON
  ```json
  {"decision":"select|hold","target":"bottle|can|carton|none",
   "matches":[{"class":"bottle","point_px":[u,v],"confidence":0.0}],
   "hold_reason":"ambiguous|absent|uncertain|null","description":"..."}
  ```
- `decide()` 규칙 (튜터 방식 + 모호 처리 추가):
  1. 지시 종류와 일치하는 `matches` 수 ≠ 1 → **hold** (0개=부재, ≥2개=모호)
  2. 선택점 주변 depth로 잰 높이/폭이 종류 기준표와 불일치 → **hold**
  3. 판정 hold면 `mission_node`가 이후 상태로 넘어가지 않음 (차단 로그 남김)
- 입력 모드: `live`(카메라) / `recorded`(녹화 영상) — 회차 로그에 입력 출처 기록.
- 대비책: 네트워크·지연 문제 시 로컬 SmolVLM2(튜터 방식)로 교체 가능하도록 인터페이스 고정.

### 2-2. 3D 위치
- AprilTag(36h11)로 받침대·수거함 식별, 태그 자세로 카메라 외부파라미터 검증.
- `point_px` 주변 마스크 → depth 역투영 → 점 중앙값 → TF로 `base_link`/`map` 변환. 단위는 m로 통일.
- 검증: 줄자로 잰 실측 위치 vs 추정 위치 오차(mm) 단위시험 표.

### 2-3. SLAM / Nav2
- 공통 맵 **실주행 Cartographer**로 지도 생성 → 저장 → AMCL + Nav2.
- 지도 검증: 벽 간 거리·작업대 기준점 실측 vs 지도값 (3곳 이상).
- 작업대·수거함 앞은 Nav2로 근접 → **AprilTag 기반 정밀 도킹**(별도 저속 제어).
- 장애물 시험: 우회 가능 통로(정지→재계획→우회→재개), 막힌 통로(정지·취소 → 팔 명령 차단).

### 2-4. VLA (경량, 튜터 L0 방식 확장)
- 모델: 고정 SmolVLM2 인코더 + 작은 MLP head, 5축(관절 4 + 그리퍼) × 257 bins.
- 데이터:
  1. 공개 OMX 시연(튜터가 쓴 1,114개 세트에서 접근 구간 위주로 더 많이)
  2. **우리 실물 텔레옵 20~30 에피소드**: 도킹 후 받침대 물체로의 접근만. 에피소드 단위 train/eval 분할.
- 출력 사용: 사전 파지 관절 목표 + 그리퍼 열림.
- **어댑터 검사**(순수 함수, gtest):
  - 단위(rad/m), 관절 한계, 그리퍼 범위
  - FK 결과가 작업공간 박스 안인지
  - **IK 기준해와의 편차 ≤ 임계** (3D 위치로 계산한 기하 해를 안전 기준으로 사용)
  - 1-step 최대 변화량
  - → 불통과 시 명령 미전송 + 사유 기록
- 거부 검증: 범위 밖 시험 입력(예: 그리퍼 29 mm, 관절 한계 초과)을 주입해 미전송 확인.
- 폴백: head 성능 부족 시 VLA 담당을 그리퍼 열림값만으로 축소(튜터 수준). GPT 행동 출력은 튜터가 VLA로 인정한 경우에만 대안으로.

### 2-5. 조작
- OMX 해석적 IK(또는 MoveIt) — 닫기 → 들기 → 운반 자세 → 놓기 → 후퇴.
- 들기 검증: 그리퍼 위치(완전 닫힘 아님) + 손목 카메라/전방 카메라 재관측.
- 배치 검증: 후퇴 후 새 depth로 함 내부 점 수 ≥ 임계 + 태그 기준 물체 위치 오차(mm).

### 2-6. 기록·지표
- `record.sh <run_id>`: `/*`, `/tf`, `/tf_static`, `/scan`, `/odom`, `/map`, `/plan`, `/cmd_vel`, `/joint_states`, 카메라(압축) 기록.
- 회차 표(CSV): run_id, 종류(연습/단위/전체), 미션 버전, 시작 상태, 기대, 결과, 측정값(mm), 개입 시각·사유, 영상·bag 경로.
- `metrics`: VLM 유형별 정확도, 자율 성공률, 사이클 타임, 처리량, 배치 오차.
- `recompute`: bag의 raw 토픽 → `decide()`/`adapter()`/완료 판정 재계산 → 원 회차와 diff.

---

## 3. 일정

| 일차 | 날짜(추정) | 할 일 | 완료 기준 (DoD) |
|---|---|---|---|
| 사전 | ~12/1 | 후보 맵 제출, 장비 사양 확인, GPT API 시험, 레포 골격·interfaces, 물품 실측 | GPT가 샘플 사진에 JSON 반환 |
| 1 | 12/2 | 맵 추첨, 미션 v0 → **튜터 검토**(VLA 인정 범위·물품·함 높이 확인), 역할 분배 | 미션 명세 v0 승인 |
| 2 | 12/3 | 카메라 캘리브레이션·TF, **SLAM 지도 생성·검증**, 태그 부착, **명세 v1 고정** | 지도 + 실측 비교표, v1 커밋 |
| 3 | 12/4 | VLM 노드 + `decide()` 단위시험(정상/모호/부재), 3D 위치 오차 시험, 텔레옵 데이터 수집 시작 | VLM 단위시험 표 1차 |
| 4 | 12/7 | Nav2 목표 주행 + 장애물(정지/우회/재개), 도킹, IK pick&place 단독 시험, VLA head 학습 | 주행·집기 단위시험 표 |
| 5 | 12/8 | VLA 추론 + 어댑터 + 거부 시험 + 실물 접근 실행, 상태머신 골격 연결 | 채택/거부 로그, 실물 접근 영상 |
| 6 | 12/9 | **물품 1개 전 공정 연결** (튜터 점검) | 같은 run_id로 SUCCESS 1회 이상 |
| 7 | 12/10 | 전체 공정 평가 회차(사전 지정), 지표 계산, 실패 수정·재시험 | 회차 표 + metrics |
| 8 | 12/11 | 추가 평가, **타 팀원 bag 재현**, (여유 시) 3종 확장·선택 확장 1개 | recompute diff 결과 |
| 9 | 12/14 | 최종 시연, main 병합, contributions.md, 제출 | 제출 체크리스트 완료 |

크리티컬 패스: **SLAM/TF(2일차) → 3D·도킹(3~4) → 상태머신 연결(5~6)**. VLA 학습은 병렬로 진행하고, 5일차까지 성능이 안 나오면 폴백.

---

## 4. 역할 분담 (4인 가정, Issue 단위로 구현자 ≠ 검토자)

| 역할 | 주 담당 | 교차 검토 |
|---|---|---|
| A. 인지 | vlm_node, decide(), localize_node, 캘리브레이션 | C |
| B. 주행 | SLAM, Nav2 params, 도킹, 장애물 시험 | D |
| C. 조작·정책 | IK·arm_node, 텔레옵 수집, VLA 학습·adapter | A |
| D. 통합·기록 | mission_node, interfaces, record/metrics/recompute, 회차 표 | B |
- 6일차 이후는 전원이 평가 회차·재현에 참여, 재현은 **구현자가 아닌 사람**이 수행.

---

## 5. 리스크 & 대응

| 리스크 | 대응 |
|---|---|
| GPT 출력을 VLA로 불인정 | 경량 VLA head를 기본으로, GPT는 VLM 전용 |
| 현장 네트워크 불안정 / API 지연 | 타임아웃 → hold 처리, 로컬 SmolVLM2 폴백 |
| VLA 성능 부족 | IK 기준해 편차 검사로 안전 확보, 담당 축 축소(그리퍼값) |
| Nav2 도착 오차가 파지에 부족 | 태그 기반 도킹 단계 분리 |
| 물품이 그리퍼/가반하중 초과 | 사전 실측, 작은 물품(미니 캔·소형 병)으로 교체 |
| 통합 지연 | 4일차부터 상태머신을 mock 노드로 먼저 연결 |
| 실물 depth 노이즈 | 마스크 점 중앙값, 다중 프레임 평균 |
