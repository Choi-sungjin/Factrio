# cuRobo (cuMotion) V5 — 360° 전방향 + 벽면 회피 Sport 20Hz RAG DB & 3,000ep VLA 데이터셋 인계서 (Claude 작업용)

이 문서는 cuRobo GPU IK/궤적 플래너로 생성한 **V5 360° 전방향(`-172° .. +172°`) + 미로 벽면 고각 회피 Sport 고속(20Hz) RAG 데이터베이스(`3,791`건)**와 **41종 쓰레기 모델 × 5단계 찌그러짐 × 카메라 시야 기반 시작 자세 다양화가 적용된 3,000 에피소드(`164,226` 프레임) SmolVLA 데이터셋**을 구글 드라이브(`https://drive.google.com/drive/folders/1s4Qq_RFxHrohIlp2vTIeUodnzzf1L0q_`, `Factrio_cuRobo_RAG_20261204`)로 팀원에게 전달하기 위한 최신 인계 문서입니다.

---

## 1. 보안 필수 확인 (`AGENTS.md` 준수)
- **절대 포함 금지**: `.env` 파일(`OPENAI_API_KEY`, 토큰, 비밀번호, 개인정보)은 어떤 압축 파일이나 구글 드라이브 업로드에도 **절대 포함하지 말 것**.
- 아래 사전 패키징된 아카이브(`logs/factrio_curobo_rag_*.tar.gz`, `logs/factrio_sport_vla_lerobot_3000ep_v5.tar`)는 모두 `.env` 미포함(`0`건) 검증 완료본임.

---

## 2. 업로드 대상 파일 목록

저장소 루트: `/home/jje5976/Desktop/physical_ai/projects/Factrio`
대상 구글 드라이브 폴더: `https://drive.google.com/drive/folders/1s4Qq_RFxHrohIlp2vTIeUodnzzf1L0q_` (`Factrio_cuRobo_RAG_20261204`)

### A. [필수] V5 cuRobo Sport 20Hz RAG DB & 코드 번들
- 원본 DB 경로: `learning/rag_db/store/`
  - `curobo_smooth_arc_rag.sqlite` (`25.61 MB`, 총 **`3,791` 레코드**, URDF HEAD `0150d9b`)
    - `curobo_grid_20hz`: `-172° .. +172°` 360° 개방 바닥 파지 격자 **`657`셀** (`pa18_compatible: 657/657`)
    - `curobo_wall_20hz`: 미로 벽면 밀착(`72~115mm`, 전방·좌·우) 고각(`55°~82°`) 수직 진입·인양 격자 **`44`셀**
    - `curobo_place_20hz`: 360° 바닥 소프트 안착 + 수거함 25mm 전면 턱 넘기 안착 격자 **`128`셀**
    - 안전 보류(`HOLD`)/차체 접근(`APPROACH_BASE`) 규칙 + 500Hz 물리 검증 에피소드 **`2,962`건**
  - `curobo_smooth_arc_rag.jsonl` (`14.63 MB`), `curobo_rag_vectors.npz` (`480 KB`)
- **준비된 압축 파일 (`logs/` 내 위치)**:
  1. `logs/factrio_curobo_rag_full_bundle_v5.tar.xz` (**`4.6 MB`**, SHA256: `e4f3c095c04edec4f7008aacfa69afcdbbc453bba8d0ad933e802ca17cc16d49`; 동일 내용 `.tar.gz` 본: `logs/factrio_curobo_rag_full_bundle_v5.tar.gz`, `8.9 MB`)
     - **V5 RAG DB(`3,791`건) + C++ `factrio_interfaces` / `factrio_perception` / `factrio_bringup` / `factrio_policy` / `factrio_mission` / `factrio_navigation` + `learning/synth/` 궤적 생성기 + `learning/train_smolvla.py` + `learning/vla_infer_worker.py` + 실행 스크립트** 통합 풀 번들.
  2. `logs/factrio_curobo_rag_db_only.tar.gz` (**`7.1 MB`**, SHA256: `b067fd9c4495eeaa9745890e9857c73ede134bf4c541ad00f4a345f23e167b00`)
     - 코드는 Git 브랜치로 공유하고 `learning/rag_db/store/` DB 파일 3종만 전달할 때 사용.

### B. [학습용] SmolVLA 학습용 V5 3,000 에피소드 Sport 데이터셋 (`logs/synth_curobo_8d/`)
- 준비된 패키징 파일: `logs/factrio_sport_vla_lerobot_3000ep_v5.tar` (**`7.8 GB`**)
  - 포함 경로: `logs/synth_curobo_8d/lerobot` (네이티브 `LeRobotDataset` Parquet + SVT-AV1 MP4) + `logs/synth_curobo_8d/meta` + `logs/synth_curobo_8d/preview_grid.jpg`
  - 원본 `.npz` 샤드(`logs/synth_curobo_8d/episodes/episode_000000.npz` ~ `episode_002999.npz`, `13 GB`)도 로컬 보존됨.
- **V5 데이터셋 핵심 명세 (`3,000` 에피소드 / `164,226` 프레임 / `10 Hz` Sport 속도 최대 `2.772 rad/s`)**:
  - **41종 전체 쓰레기 모델 × 5단계 변형 균형**:
    - 캔 12종 + 페트병 12종 + 종이팩 17종 = **41종 전 모델** 포함 (`183`개 고유 `(모델, 변형)` 조합 층화 추출)
    - 클래스 1:1:1 균형: `can: 944` / `paper_pack: 907` / `pet_bottle: 894` / `hold(none): 255`
    - 5단계 변형 분포(전체 **58% 찌그러짐/변형**): `clean: 1,225` / `dented_squeeze: 629` / `crushed_kink: 426` / `crushed_axial: 347` / `crushed_side: 267`
  - **물리적·논리적 카메라 시야 기반 시작 자세 다양화 ("보고 집기 / 보고 놓기")**:
    - 집기·보류(`Wrist-D435` Eye-in-Hand): `pose_look` 외 근접 확인 스캔·중원거리 탐색 스캔·상단 컴팩트 스캔 자세에서 시작하되, **프레임 0에 대상 물품이 손목 카메라 중앙 FoV 내부에 실제로 투영되는(`_is_in_wrist_fov == True`) 경우만 채택**.
    - 수거함 놓기(`전방 Pi Camera V2`): 전방 카메라 시야 가림 `0%` 및 미로 벽 충돌 `0%`인 차체 폭 내부 `standby` 파지 자세(하중 처짐·서보 편차 반영)에서 시작.
    - 바닥 내려놓기(`Wrist-D435`): 목표 착지 지점이 손목 카메라 중앙 FoV에 들어오는 하방 확인 파지 자세들에서 시작.
  - **9종 실전 시나리오 분포 (장면당 동종 품목 최대 1개 규칙 적용)**:
    - 집기(`2,039`건): `standard_pick: 965`, `retry_recovery: 375`, `wall_constrained_pick: 357`, `clutter_obstacle_pick: 342`
    - 놓기(`706`건): `bin_approach_and_place: 470`, `gentle_floor_place: 236`
    - 안전 보류(`255`건): `absent_hold: 114`, `empty_hold: 106`, `entangled_hold: 35`

---

## 3. 받는 팀원 설치, 검증 및 SmolVLA 학습 명령어 (복사용)

```bash
cd ~/Desktop/physical_ai/projects/Factrio

# 1) 구글 드라이브에서 받은 V5 번들 압축 해제
tar -xzf ~/Downloads/factrio_curobo_rag_full_bundle_v5.tar.gz

# (선택) SmolVLA 학습용 3,000ep LeRobotDataset 풀기
tar -xf ~/Downloads/factrio_sport_vla_lerobot_3000ep_v5.tar

# 2) 의존성 확인 (최초 1회)
sudo apt-get update && sudo apt-get install -y libsqlite3-dev

# 3) ROS 2 워크스페이스 빌드
source scripts/ros_env.sh
cd ros2_ws
colcon build --symlink-install \
  --packages-up-to factrio_bringup factrio_policy factrio_mission factrio_perception \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
cd ..

# 4) C++ V5 cuRobo RAG DB 11개 자가검증 실행
bash scripts/rag_test.sh --self-test
# -> "Records : 3791" 및 "ALL 11 C++ SELF-TESTS PASSED" 출력 확인!

# 5) (선택) SmolVLA 파인튜닝 바로 시작 (LeRobot 0.7+)
/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python learning/train_smolvla.py \
  --dataset-dir logs/synth_curobo_8d \
  --output-dir logs/checkpoints/smolvla_curobo_3000ep
```
