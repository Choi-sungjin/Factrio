# Torque-Conditioned Overhead Throw RL & VLA RAG (`sim/throw_opt`)

정식 아레나(`sim/worlds/project3_arena_single.usd`, `1862 × 2202 mm`)에서 벽·내부 칸막이 인플레이션으로 정면 접근이 제한되는 수거함(`BinCan`, `BinPet`, `BinPaper`)에 대해, **바퀴 고정 + 파지 토크(`τ_grip`, `Δτ_j2..j4`) 실측 + 오버헤드 스로우인**으로 투입하는 강화학습·RAG·SmolVLA 데이터셋 도구 모음입니다.

## 디렉터리 구성
- `torque_multitask_rl.py`: 종이팩·페트병·알루미늄 캔 12종 미세 다변화(무게 `18~165 g`, 변형 `clean/dented/crushed`, 편심 파지, 거리 `44~54 cm`, 각도 `-38°~+38°`) CEM 정책 학습 및 XL430 스톨 검증
- `harvest_vla_rag_episodes.py`: 실제 물리 시뮬레이션에서 `PLACED_IN_BIN` 성공한 184건의 실측 위치·관절각·각속도·그리퍼 토크·50 Hz 액션 청크 추출 및 `GraspRag` SQLite(FTS5+Vector) 적재
- `render_smolvla_throw_demos.py` / `to_lerobot_throw.py`: 정식 아레나 20 Hz 전면·손목 카메라(`384×288`) + 토크 시연을 SmolVLA 호환 `LeRobotDataset`으로 변환
- `arena_throw_demo.py` / `record_arena_all_props.py`: 정식 아레나 전체 지도 GUI 시연 및 2분할 HUD 영상 녹화
- `rag/`
  - `query_rag.py`: 실측 `τ_grip`, `Δτ_j2`, 거리, 방위각 기반 상위 3개 태스크 커널 보간 검색기 (`brain_server.py` `POST /v1/rag/throw` 연동)
  - `throw_knowledge.md`: 토크-무게 환산 공식(`mass_g = Δτ_j2 / 0.000320`, `R² = 0.998`) 및 12종 학습 결과표
  - `torque_throw_knowledge_12.jsonl`, `throw_knowledge.jsonl`: 정책 요약 RAG 인덱스
  - `vla_throw_rag_success.jsonl`: 184건 전수 실측 VLA 성공 에피소드 데이터셋
  - `all_12_tasks_summary.json`: 12종 태스크 검증 통계 요약

## 미션 노드 & 두뇌 서버 연동
- `learning/brain/brain_server.py`: `POST /v1/rag/throw` 엔드포인트 제공
- `ros2_ws/src/factrio_brain_mission/src/brain_mission_node.cpp`: `enable_rag_throw:=true` (기본값) 상태에서 수거함 정면 접근이 막힐 경우 자동으로 안전 사선 투척 지점으로 이동해 토크 계측 및 RAG 오버헤드 스로우인(`throw_in_bin_rag`)을 수행합니다.
