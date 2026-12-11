# 세션 저장 및 내일 재개 가이드 (2026-12-07)

## 1. 오늘 저장 완료된 핵심 데이터 & 코드 목록

### A. 분산 듀얼캠 + Foxglove 지도 + 4-Gate 오인식 차단 & 3단계 만회 미션
- 통합 실행 노드: `/home/pa12/factory/Factrio-nav/sim/throw_opt/mac_vlm_pa12_vla_foxglove.py`
- Foxglove 2채널+3D 지도 레이아웃: `/home/pa12/factory/Factrio-nav/sim/throw_opt/foxglove_dualcam_vlm_vla_layout.json`
- 기본 토크-RAG 투척 노드 & 레이아웃:
  - `/home/pa12/factory/Factrio-nav/sim/throw_opt/foxglove_throw_task.py`
  - `/home/pa12/factory/Factrio-nav/sim/throw_opt/foxglove_throw_layout.json`
- C++ 미션 노드 반영 (`colcon build` 완료):
  - `/home/pa12/factory/Factrio-nav/ros2_ws/src/factrio_brain_mission/src/brain_mission_node.cpp` (`throw_in_bin_rag`, `still_holding` 상·하한 보정, `GHOST_HOLD_BLOCKED` 바닥 잔류 검문 및 밀린 좌표 갱신)
- Brain Server 토크 RAG 엔드포인트 (`POST /v1/rag/throw`):
  - `/home/pa12/factory/Factrio-nav/learning/brain/brain_server.py`
  - `/home/pa12/factory/Factrio-nav/learning/brain/grasp_rag.py`

### B. 물리 검증 완료 RAG DB & SmolVLA 데이터셋 (SQLite WAL 체크포인트 완료)
- 184개 성공 에피소드 원본 JSONL:
  - `/home/pa12/factory/throw_rag/vla_throw_rag_success.jsonl`
  - `/home/pa12/factory/Factrio-nav/sim/throw_opt/rag/vla_throw_rag_success.jsonl`
- 12-태스크 토크-투척 지식 베이스:
  - `/home/pa12/factory/Factrio-nav/sim/throw_opt/rag/torque_throw_knowledge_12.jsonl`
  - `/home/pa12/factory/Factrio-nav/sim/throw_opt/rag/query_rag.py`
- SQLite FTS5+Vector RAG DB (3곳 동기화 저장):
  - `/home/pa12/waffle_mpx/learning_runs/grasp_rag/grasp_rag.db` (407 rows)
  - `/home/pa12/.cache/factrio/twin/rag/grasp_rag.db` (337 rows)
  - `/home/pa12/factory/throw_rag/grasp_rag_throw_success.db` (184 rows)
- SmolVLA 파인튜닝용 LeRobotDataset (`20 Hz`, 32 episodes / 872 frames):
  - `/home/pa12/factory/lerobot_torque_throw_dataset`

### C. 검증 녹화본 (MCAP & MP4)
- 고장 주입(위치 이탈 / 밀림+허위파지 차단 / 주행 중 낙하 재수거) & 만회 실증 MCAP (`87 MB`):
  - `/home/pa12/.cache/factrio/twin/mcap/foxglove_recovery_verified/0_foxglove_recovery_verified_2026_12_07-13_43_03.mcap`
- 듀얼캠 + Mac VLM + `pa12` SmolVLA 3/3 전 종목 성공 MCAP (`30 MB`):
  - `/home/pa12/.cache/factrio/twin/mcap/foxglove_vlm_vla_dualcam/0_foxglove_vlm_vla_dualcam_2026_12_07-13_18_23.mcap`
- 기본 Foxglove 토크-RAG 3/3 투척 데모 MCAP:
  - `/home/pa12/.cache/factrio/twin/mcap/foxglove_throw_demo/`
- 12-태스크 전 재질(종이팩·페트병·캔) 정식 아레나 6/6 성공 영상:
  - `/home/pa12/factory/throw_opt_torque12/arena_all_props_success.mp4`

---

## 2. 내일 바로 이어서 실행하는 명령어

```bash
# 1) 디지털 트윈(Isaac Sim + ros2_control + Foxglove Bridge) 상태 확인 / 기동
/home/pa12/factory/Factrio-nav/sim/pa18_twin/twin.sh status

# 2) pa12 로컬 SmolVLA 서버(:8770) 기동
~/waffle_mpx/.venv-lerobot/bin/python /home/pa12/factory/Factrio-vla/learning/smolvla/vla_server.py \
  /home/pa12/waffle_mpx/learning_runs/trash-compare/smolvla-train/checkpoints/008000/pretrained_model \
  --port 8770 --n-action-steps 4 &

# 3) USB3 10Gbps Mac VLM(:11435) + Brain Server(:47620) 헬스 체크
curl -s http://127.0.0.1:11435/api/tags | head -c 120 && echo ""
curl -s http://127.0.0.1:47620/health && echo ""

# 4) 듀얼캠 + 지도(/map,/plan) + 4-Gate 오인식차단 + 3단계 만회 미션 실행
export ROS_DOMAIN_ID=43 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
source /opt/ros/lyrical/setup.bash
source /home/pa12/factory/Factrio-nav/ros2_ws/install/setup.bash
python3 /home/pa12/factory/Factrio-nav/sim/throw_opt/mac_vlm_pa12_vla_foxglove.py --cycles 4 --dist-m 0.35
# (고장 주입 & 만회 시연 포함 시 --demo-recovery 추가)
```
