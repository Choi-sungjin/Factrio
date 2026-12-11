# Factrio cuRobo Smooth-Arc RAG Database (`learning/rag_db/`)

VLA 가중치 학습용 대용량(`2.1 GB`) 이미지 `.npz` 대신, **OpenAI API(`Chat Completions` / `Responses API` Structured Outputs)에 RAG로 붙여 즉시 검증된 팔 호(Dome Arc) 궤적과 보류(`HOLD`)·접근(`APPROACH_BASE`) 판단을 주입·실행**하기 위한 경량 데이터베이스입니다.

최신 URDF(`1d92075` / `612865b`) 기준이 100% 반영되어 있습니다:
- **충돌 메쉬**: `link1` 박스 + `rmx52_link2.stl` ~ `rmx52_link5.stl` + 손목 브래킷(`project3_wrist.stl`) + 전면 역장착 RPi Camera V2 + LDS-03(`base_scan`)
- **카메라 투영**: 손목 Eye-in-Hand RealSense D435(`camera_color_optical_frame`, `pose_look`) 및 전면 RPi Camera V2(`pi_camera_optical_frame`)의 `(u_norm, v_norm, depth_m)` 동시 수록
- **모터 각도·속도·처짐 보정**:
  - 실측 관절 한계 `[-3.1032, 3.0986], [-2.0985, 1.5064], [-1.5324, 1.5064], [-1.1965, 1.9313]` rad + 안전 마진 `0.03 rad` (`pa18_arm:=true` URDF 한계와도 호환 여부 태깅)
  - 속도 상한: 스윙 `<= 0.90 rad/s`, 최종 하강·인양 `<= 0.45 rad/s` (`20 Hz`, `dt = 0.05 s` 샘플링)
  - 실물 처짐 자동 보정(`1d92075`): 서보 P게인 처짐(`k_sag = [0, 0.0280, 0.0478, 0.0330]`) + 와플 플레이트/앞바퀴 압축 처짐(`structural_sag_z_per_nm = 0.0222 m/Nm`)이 반영된 **실물 보정 궤적(`*_sag_*`)**과 **명목 URDF 궤적**을 모두 저장
- **부드러운 호 프로필**: `joint3`(팔꿈치, `s^0.60`)이 먼저 뻗고 `joint4`(손목, `s^1.68`)가 뒤따라 펴지는 돔 아치 궤적

---

## 1. 생성된 DB 파일 구조 (`learning/rag_db/store/`)

팀원들은 GPU나 `cuRobo` 설치 없이 **표준 Python(`sqlite3`, `numpy`, `pyyaml`)만으로** 바로 조회할 수 있습니다.

| 파일 | 용도 |
|---|---|
| `curobo_smooth_arc_rag.sqlite` | 단일 파일 SQLite DB (`rag_records` 공간 인덱스 + `rag_fts` 전문 검색 + `rag_meta` 로봇 보정 메타데이터) |
| `curobo_smooth_arc_rag.jsonl` | OpenAI Vector Store / File Search 업로드, LangChain / LlamaIndex 연동, `jq` 확인용 평면 JSONL |
| `curobo_rag_vectors.npz` | 오프라인 `< 1 ms` 하이브리드 공간·시맨틱 64차원 벡터 (+ 선택적 OpenAI `text-embedding-3-small` 임베딩) |

---

## 2. 빠른 사용법 (Python + OpenAI API)

### ① CLI 테스트 (오프라인 검색 + 어댑터 검증)
```bash
# 1) 도달 범위 내 정상 파지 (전방 22cm, 좌측 2.5cm, 높이 2.8cm 캔)
python3 learning/rag_db/openai_curobo_rag.py --xyz 0.220 0.025 0.028 --target-class can --instruction "캔 집어"

# 2) 모호 장면 (후보 2개 -> AGENTS.md 규정에 따라 HOLD + 동작 차단)
python3 learning/rag_db/openai_curobo_rag.py --xyz 0.225 0.010 0.025 --candidates 2 --instruction "캔 집어"

# 3) 팔 도달 밖 원거리 (전방 36cm -> APPROACH_BASE 회전·전진 제안)
python3 learning/rag_db/openai_curobo_rag.py --xyz 0.360 -0.080 0.050 --target-class pet_bottle --instruction "페트병 집어"

# 4) 실제 OpenAI API 호출 (환경변수 OPENAI_API_KEY 사용)
OPENAI_API_KEY=... python3 learning/rag_db/openai_curobo_rag.py --xyz 0.220 0.025 0.028 --target-class can --live-openai
```

### ② 코드에서 OpenAI API에 RAG 붙여서 쓰기
```python
from learning.rag_db import OpenAICuRoboRAGPipeline

pipeline = OpenAICuRoboRAGPipeline(model="gpt-4.1-mini")

# 1. 카메라/TF로 측정한 base_link 3D 좌표(m)로 Top-K 검증 궤적 검색 (< 1 ms)
rag_docs = pipeline.retriever.retrieve(
    target_base_xyz_m=[0.218, -0.030, 0.025],
    target_class="can",
    candidate_count=1,   # 0(부재) 또는 >=2(모호)면 자동으로 HOLD 규칙 문서 반환
    query_text="우측 앞에 누워있는 캔 집어",
    top_k=3,
)

# 2. 검색된 cuRobo 호 궤적 키프레임·한계가 주입된 프롬프트로 OpenAI Structured Output 호출
user_prompt = pipeline.build_user_prompt(
    instruction="캔 집어",
    rag_records=rag_docs,
    target_base_xyz_m=[0.218, -0.030, 0.025],
    candidate_count=1,
    target_class_hint="can",
)
raw_output_json = pipeline.call_openai(user_prompt=user_prompt, jpeg_bytes=current_rgb_jpeg)
# -> raw_output_json 원본 그대로 ROS 2 bag (/gpt_action/raw)에 기록!

# 3. 원출력(raw_output_json)만으로 결정론적 안전 검사 + 20Hz JointTrajectory 변환 (bag 재현 호환)
result = pipeline.evaluate_raw_output(raw_output_json, use_hw_sag_comp=True)
if result.hold_requested or not result.accepted:
    print("동작 차단:", result.hold_reason or result.reject_reason)
elif result.decision == "EXECUTE_ARC":
    # /arm_controller/joint_trajectory 및 /gripper_controller/joint_trajectory에 그대로 발행 가능
    arm_approach_msg = result.ros2_arm_approach_trajectory
    gripper_close_msg = result.ros2_gripper_close_trajectory
    arm_lift_msg = result.ros2_arm_lift_trajectory
```

---

## 3. URDF나 모터 보정값 변경 시 DB 재생성
```bash
/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python learning/rag_db/build_curobo_rag_db.py --rebuild-urdf
```
OpenAI `text-embedding-3-small` 벡터까지 함께 구워 넣으려면 `--embed-openai` 플래그를 추가하면 됩니다.
