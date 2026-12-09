# factrio_brain_mission

PA18 실물 분리수거 미션 노드. PC 두뇌 서버(`learning/brain/brain_server.py`)가 기술을 고르면 수행하고 결과를 돌려준다.

## 실행(PA18)

```bash
br                                                   # 브링업(이미 켜져 있으면 그대로)
bash ~/factrio_brain_ws/brain_perception.sh          # 인지 보조 노드만 추가: /rgbd/frame, /body_cam/*(브링업 재시작 없음)
bash ~/factrio_brain_ws/brain_mission.sh             # 미션 노드, 시험 모드(dry_run: 바퀴·팔·/vla/start 명령 없음)
bash ~/factrio_brain_ws/brain_mission.sh real        # 실제 모드(바퀴·팔이 움직임) — 실행 직전 확인
ros2 topic pub --once /brain/instruction std_msgs/msg/String "{data: '분리수거하고 bag 저장해'}"
ros2 topic pub --once /brain/instruction std_msgs/msg/String "{data: '멈춰'}"
```

## 연속 분리수거(두뇌 action `continuous=true`)

```
제자리 8방향 탐색 → (없으면) 순찰 경유점(출발점 둘레 0.8·1.6 m × 8방향 중 코스트맵 빈 칸)으로 A* 이동해 다시 탐색
 → 수거함 태그(30 캔·31 페트병·32 종이팩) 없으면 scan_bins
 → (로봇→물체 + 물체→수거함) 거리 최소 물체 선택
 → 집기: 최대 max_pick_attempts(10)번, rescan_after_failures(2)번 연속 실패하면 손목 카메라로 다시 찾기
         arm_mode=ik(기본, 닫힌 형식 IK) | smolvla(factrio_vla vla_policy_node에 /vla/start, autostart:=false return_to_start:=false로 띄움)
 → 맞는 태그 수거함 앞(차체 앞 모서리와 0.05 m)에서 넣기 → 다시 처음부터, "멈춰"까지
```

주행: `/scan`을 오도메트리 4 cm 격자에 20 s 기억, 차체 반경 0.20 m 부풀림, 8방향 A* + 가시선 직선화, 앞 0.12 m 안 장애물이면 미리 멈추고 다시 계획, 길이 없으면 기다림, `/odom` 0.5 s 끊기면 정지, `/cmd_vel`은 `TwistStamped`(RELIABLE, diff_drive_controller와 같음).

## 쓰레기 찾기

- 깊이: `/rgbd/frame`(rgbd_relay_node) 깊이 점을 3 cm 칸에 모아 바닥 위 덩어리 → 잘라 낸 영상을 PC `/v1/classify`.
- 깊이 장애 폴백: `/rgbd/frame`이 없거나 깊이가 비면 손목 `/camera/color/image_raw`(없으면 `/body_cam`) + camera_info + TF(카메라 → `base_footprint`)로 화소 광선과 바닥 z=0 교차, 바닥 색(Lab 중앙값·MAD)과 다른 덩어리의 바닥 접점·높이·긴 축을 어림한 뒤 같은 분류(`floor_rgb.cpp`). `force_rgb:=true`로 강제.

## bag 기록과 집기 RAG

- 두뇌 action `record_bag=true`(또는 `record_bag:=true`)면 `ros2 bag record`(mcap, zstd_fast)를 자식 프로세스로 띄워 `bag_dir/<시각>`에 기록하고, 끝·멈춰·노드 종료 때 SIGINT로 마감한다(metadata.yaml). 남은 디스크가 `bag_min_free_gb`(1 GB) 아래면 기록하지 않는다. 손목 원본 영상(약 27 MB/s) 대신 `/brain_mission/wrist/compressed`(3 Hz JPEG)를 기록한다(`bag_raw_color:=true`면 원본도).
- 집기 시도(`PICK_SUCCESS`·`PICK_MISSED`)와 투입(`PLACED_IN_BIN`·`PLACE_FAILED`)마다 `rag_dir/grasp_rag_index.jsonl` + `grasp_rag.db`(SQLite FTS5·특징 벡터) + 손목 키프레임(`keyframes/<episode_id>.jpg`)을 남기고 PC `/v1/rag/ingest`로 보낸다. 검색·bag 구간 추출은 `learning/brain/grasp_rag.py`.

## 시험(움직임 없음)

```bash
python3 $(ros2 pkg prefix factrio_brain_mission)/lib/factrio_brain_mission/brain_e2e_dryrun.py --inject --run-s 60 --out result.json
```

`--inject`는 시험용 물체 3개와 수거함 3개를 `/brain_mission/test_inject`로 넣는다(dry_run일 때만 받음). `test_fail_attempts:=2`로 띄우면 물체마다 처음 두 번을 실패로 처리해 손목 재탐색 경로까지 본다.

HTTP는 libcurl 없이 POSIX 소켓 클라이언트(`include/factrio_brain_mission/http_client.hpp`)를 쓴다.

## 찾기: 파노라마 스캔 (2026-12-06)

`survey_mode`(기본 `panorama`)에서 찾기(`survey`·연속 미션 SURVEY)와 집기 시험 스캔은 바퀴로 제자리 회전하지 않는다.
모터 11(joint1)을 `pano_j1_max_deg`(기본 180, joint1 한계 ±π 바로 안쪽으로 잘림)에서 반대쪽 끝까지 먼 단(HOME 자세)으로 돌고,
돌아오며 가까운 단(lk 자세)으로 `pano_step_deg`(30°)마다 손목 D435 프레임을 찍는다. 찍는 동안은 깊이 덩어리(후보)만 모으고,
다 돈 뒤 (1) 프레임을 각도 순으로 이어 붙인 파노라마 영상(`bag_dir/panorama/pano_*.jpg`, 후보에 노란 상자)을 저장하고
(2) 여러 장에 겹친 후보를 `pano_merge_m`(0.10 m) 안이면 하나로 합쳐 화면 가운데에 가장 가깝게 찍힌 영상으로 후보마다 한 번 `/v1/classify`에 보낸다.
이벤트 `PANORAMA`에 장수·걸린 시간·후보 수(합치기 전 → 후)·판정 결과·영상 경로가 남는다. 예전 방식은 `survey_mode:=rotate`.

## 주행 입력과 길 막힘 (2026-12-06)

- `scan_topic`: 비우면 nav2 백엔드는 `/scan_filtered`(자기 몸 필터 뒤 — 팔·든 물체가 A* 격자에 장애물로 안 찍힘), astar는 `/scan`.
- `push_low_objects`(기본 true): A* 길이 없으면 낮은 물체(라이다에 안 잡히는 쓰레기) 둘레를 빼고 다시 계획해 밀고 지나간다(`NAV_PUSH`).
- 수거함처럼 거리를 두는 목표는 고리(± 4 cm)가 다 막히면 바깥으로 0.10 m까지 넓힌다(`NAV_RING`).
- `publish_virtual_obstacles`(기본 false): 집기 대상을 Nav2 코스트맵 장애물로 내던 점구름. 집기 대상은 장애물이 아니라 집을 대상이라 기본은 끔.
- nav2 백엔드 실패 분류는 Nav2 `error_code`로 한다(200번대 계획 실패 → `no_path`, 그 밖 → `blocked`). 막힘·정체·시간 초과면 3 m 안에서 미션 A*가 이어받는다(`NAV_HANDOFF`).
