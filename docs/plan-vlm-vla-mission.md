# 분리수거 미션 구현 계획 (VLM gemma4 + VLA SmolVLA)

작성 2026-12-09. 대상 로봇 pa18(Waffle + OpenManipulator-X, 라즈베리파이). 개발 기준 브랜치 `develop`, 작업마다 `feat/*` 분기 → develop 대상 PR.

## 큰 틀

| 계층 | 담당 | 비고 |
|---|---|---|
| 계획 | `qwen_planner` → `brain_server` → `brain_mission_node` | 한국어 명령을 기술 순서로 바꾼다 |
| 인식 | **VLM = gemma4 26B (Mac, llama.cpp 클러스터)** | 퓨샷 + 고정 JSON 스키마로 답 꼴을 일정하게 |
| 팔 | **VLA = SmolVLA** (+ 대안 `pick` IK, `tr` 던지기) | 퓨샷이 아니라 Isaac 시연 파인튜닝 + 고정 지시문으로 품질을 맞춘다 |
| 주행 | Cartographer(지도·루프 클로저) + Nav2(inflation은 코스트맵 설정) | 순찰 경유점 |
| 수거함 | AprilTag 30·31·32 → 종류·지도 위치 | `brain_mission_node` scan_bins에 이미 있음 |

```
"분리수거해" → qwen_planner → brain_server(/v1/turn) → brain_mission_node
   ├ 순찰: cartographer 지도 + nav2 경유점
   ├ 찾기: rgbd_relay → brain_server /v1/classify → mac_vlm(gemma4) → 깊이로 3D → 쓰레기 표시 레이어
   ├ 접근: approach / jacobian_approach
   ├ 집기·넣기·던지기: /vla/start(SmolVLA) 또는 pick(IK) 또는 tr(오버헤드 던지기) → arm_command_server
   └ 수거함: scan_bins(AprilTag) → 종류 맞는 수거함으로
```

## 명령 ↔ 기술

| 명령 | 기술 순서 |
|---|---|
| 1) 분리수거해 | (수거함 모르면 scan_bins) → 순찰하며 찾기 → 접근 → 집기 → 맞는 수거함에 넣기/던지기 → 반복 |
| 2) 캔 찾아 / 3) 플라스틱 찾아 / 4) 종이 찾아 | 순찰하며 찾기(종류 필터) → 찾으면 접근해서 멈추고 보고 |
| 5) 순찰해 | 지도 경유점 순회, 본 쓰레기는 지도에 표시만 |
| 6) 태그 읽어 | scan_bins → 태그 ID·종류·위치 보고 |

## 작업 목록

### A. VLM gemma4 인식 (진행 중)
- 파일: `learning/brain/mac_vlm.py`, `learning/brain/brain_server.py`, `learning/brain/fewshot/`
- 할 일
  1. 답 스키마에 화면 위치 `bbox`(정규화 x0,y0,x1,y1) 추가 → `brain_mission_node`의 깊이 투영에 넘긴다.
  2. `SAVE_CROPS`로 실물 사진 모으기 → 종류별 2장 퓨샷 고르기(none은 바닥·케이블·로봇 부품).
  3. 판정 시간(현재 장당 약 5 s) 줄이기: 사진 크기 축소, 퓨샷 이미지 캐시 확인.
- 완료 기준: 실물 사진 40장(종류별 10) 정확도 90% 이상, 답 꼴 100% 스키마 일치, 장당 3 s 이하.

### B. SmolVLA 학습과 실물 노드
- 파일: `sim/throw_opt/to_lerobot_throw.py`, `Factrio-vla`(`feat/smolvla-real-node`)의 `learning/smolvla/`, `sim/trash_compare/smolvla_worker.py`
- 할 일
  1. 고정 지시문 정하기: `pick the can|bottle|carton`, `place in the can|plastic|paper bin`, `throw into the … bin`.
  2. Isaac에서 시연 에피소드 생성(성공만) → LeRobot 데이터셋 변환.
  3. Mac(MPS)에서 학습(`--steps=30000`, fp32, batch 8) → 체크포인트 회수.
  4. PC Isaac에서 닫힌 루프 성공률 평가 → 실물 노드(`/vla/start`)에 연결.
- 완료 기준: Isaac 평가에서 지시문별 성공률 80% 이상, 실물 빈 동작 안전 확인.

### C. 지도·순찰 (Cartographer + Nav2)
- 파일: `ros2_ws/src/factrio_navigation/launch/cartographer.launch.xml`, `config/factrio_2d.lua`, `config/nav2_params.yaml`, `config/slam_*.yaml`
- 할 일
  1. pa18 실물로 지도 만들기, 루프 클로저 확인(같은 자리 돌아왔을 때 지도 어긋남 확인), 지도 저장.
  2. inflation 반경·비용 조정(차체 반경 기준, 좁은 통로 통과 확인).
  3. 저장 지도에서 순찰 경유점 자동 생성 → `brain_mission_node` 순찰에 넣기.
- 완료 기준: 경기장 한 바퀴 루프 클로저 뒤 벽 어긋남 5 cm 이하, 순찰 한 바퀴 무충돌.

### D. 쓰레기 표시 레이어
- 파일: `Factrio-astra-real-robot`의 `ros2_ws/src/factrio_navigation/src/trash_mark_layer.cpp`, `trash_mark_layer_plugin.xml`
- 할 일: Factrio-nav로 옮기고, VLM 판정 + 깊이 3D 위치를 지도에 표시(종류·시각·신뢰도). 같은 물체 중복 합치기.
- 완료 기준: RViz/Foxglove에서 찾은 쓰레기가 지도 위치에 종류별로 표시, 집으면 지워짐.

### E. 수거함 태그
- 파일: `ros2_ws/src/factrio_brain_mission/src/brain_mission_node.cpp`(scan_bins)
- 할 일: 태그 ID → 종류 대응(30·31·32)을 설정 파일로 빼기, 찾은 수거함 위치를 토픽으로 내보내기, "태그 읽어" 명령으로 단독 실행.
- 완료 기준: 세 수거함 태그를 모두 읽고 종류·지도 위치 보고.

### F. 미션 명령과 던지기 기술
- 파일: `learning/brain/brain_server.py`(의도 분류), `learning/planner/qwen_planner.py`, `brain_mission_node.cpp`, pa18 `tr.py`
- 할 일
  1. 명령 6개를 의도로 고정(정규식 + Qwen 폴백) → 기술 순서로.
  2. "찾아"에 종류 필터, "순찰해"에 표시만 모드.
  3. 던지기 기술 추가: 수거함이 38~44 cm 앞이면 `tr --task F_<종류>_<자세>_<거리>`.
- 완료 기준: chat_sim / mission_sim에서 명령 6개가 맞는 기술 순서로 나옴.

## 순서와 의존

- A, C, D, E는 서로 독립이라 동시에 진행 가능.
- B는 데이터 생성에 GPU를 오래 쓰므로 다른 Isaac 작업과 겹치지 않게.
- F는 A·C·D·E의 토픽·서비스 이름이 정해진 뒤 마무리(먼저 시뮬로 기술 순서만 맞춰 둘 수 있음).
- 실물 시험은 pa18 전원부 점검 뒤. 팔은 차체 뒤 낮은 곳 금지 규칙 유지, 속도는 낮은 값부터.
