# 생각하는 로봇 두뇌 증류 (GPT-6.2 Sol → Qwen2.5-1.5B)

한국어 명령을 매핑하는 대신, 상태를 보고 생각한 뒤 다음 행동 하나를 고르는 두뇌를 Qwen2.5-1.5B-Instruct + LoRA로 증류합니다. 결과를 본 뒤 다시 고르는 닫힌 고리 방식입니다. 실행은 `sim/arena_chat`에서 합니다.

## 파일

| 파일 | 역할 |
|---|---|
| `brain_io.py` | 턴 형식(입력 world·steps_so_far → 출력 thought·do·kinds·bin·place·say), 교사·학생 시스템 프롬프트, 상태와 기술 결과 문장(Isaac·시뮬 공용) |
| `brain_agents.py` | `GptAgent`(Responses API, 증류 비용 장부와 상한), `RuleAgent`(낱말 규칙), `QwenAgent`(학생) |
| `chat_sim.py` | 텍스트 경기장 시뮬. 기술 결과를 Isaac 실측에 맞춘 확률로 뽑고, 동적 상자·누운 물체·놓침·충돌을 반영. 27범주 성공 판정(`check_category`, 동의어·제자리 보정 `recheck`)과 마지막 답의 보고 판정(`report_check`) |
| `make_commands.py` | 명령 말뭉치. 범주·슬롯은 코드로 정하고 표현은 Sol(low)이 바꿔 말함. `data/commands.jsonl` 2,091개(v3 누운 쓰레기·재시도, v5 수거함 위치·태그 읽기 명령 추가), 시험 15%는 묶음 단위로 분리, 정답 세트 123개 |
| `brain_prompt.py` | 학생 프롬프트·라벨, 디코딩. 생각은 탐욕 생성(한자 토큰 억제), do·kinds·bin·place는 후보 로그우도(공유 프롬프트 KV 캐시), say는 생성 |
| `train_brain.py` | Distilling Step-by-Step 두 과제: `[THINK]` 생각+행동, `[ACT]` 행동만. LoRA r16, 묶음 2 × 누적 8. `폴더:비율`로 데이터별 표본 비율, `--init`으로 이전 어댑터에서 이어 학습 |
| `robot_brain.py` | 이전 한 번 해석기(규칙·GPT)와 규칙 낱말 표 |

## 순서

```bash
# 1. 명령 말뭉치(이미 data/에 있음)
python3 learning/brain/make_commands.py
# 2. 교사 데이터: 교사 Sol(medium)이 텍스트 시뮬을 끝까지 직접 수행
python3 learning/brain/chat_sim.py OUT/teacher --agent gpt --split train --episodes 1100 --seed 303000 --workers 10 --budget 29.51
# 3. 학생 학습
$LEROBOT_PY learning/brain/train_brain.py OUT/student OUT/teacher [OUT/onpolicy] --epochs 2 --batch 2 --accum 8
# 4. on-policy: 학생이 수행하고, 학생이 간 상태마다 교사 라벨
python3 learning/brain/chat_sim.py OUT/onpolicy --agent qwen --ckpt-brain OUT/student/adapter --teacher-label --split train --episodes 450 --seed 320000
# 5. 평가(평가 시드는 900000 이상, 학습 시드와 겹치면 assert)
python3 learning/brain/chat_sim.py OUT/eval --agent qwen --ckpt-brain OUT/student/adapter [--fast] --split test --episodes 300 --seed 900000
```

## v3: 누운 쓰레기 재시도 (`data/v3/`)

텍스트 시뮬도 Isaac v3 경기장과 같은 규칙으로 바꿨습니다.
- 수거함: 12시 방향 좌우 무작위
- 누운 쓰레기: 80%
- 동적 상자: 경로 앞에 나타남
- 집기 실패: `pick_failed`·`no_path`·`blocked`면 재계획 재시도

교사 데이터는 `data/v3/*.episodes.jsonl.gz`(gzip)입니다. 학습에 쓰려면 `<이름>/episodes.jsonl`로 풀어 둡니다.

| 데이터 | 회차 | 내용 |
|---|---|---|
| `teacher-sol-v3` | 1,670 | 교사 Sol, v3 시뮬 |
| `teacher-sol-v3a` | 511 | 교사 Sol, 재시도 규칙을 넣기 전 v3 시뮬 수집분 중 실패가 없는 회차 |
| `teacher-sol-v3b` | 131 | 교사 Sol, 중간에 끊긴 수집분(끝에 붙은 널 바이트를 뺀 정리본) |
| `teacher-sol-1800-noretry` | 604 | v2 교사 데이터에서 집기 실패·경로 없음 뒤 포기한 회차를 뺀 사본 |
| `teacher-sol-lying-noretry` | 830 | v2 누운 쓰레기 교사 데이터, 같은 기준 |
| `onpolicy-think-r1-noretry` | 340 | v2 on-policy(생각 모드) 데이터, 같은 기준 |

```bash
cd OUT && for f in $REPO/learning/brain/data/v3/*.episodes.jsonl.gz; do n=$(basename $f .episodes.jsonl.gz); mkdir -p $n && gunzip -c $f > $n/episodes.jsonl; done
# v2 어댑터에서 1에폭 이어 학습(v2 데이터는 절반 비율)
$LEROBOT_PY learning/brain/train_brain.py OUT/student-brain-v3 OUT/teacher-sol-v3 OUT/teacher-sol-v3b OUT/teacher-sol-v3a \
  OUT/teacher-sol-1800-noretry:0.5 OUT/teacher-sol-lying-noretry:0.5 OUT/onpolicy-think-r1-noretry:0.5 \
  --init OUT/student-brain-v2/adapter --epochs 1 --lr 1e-4 --batch 2 --accum 8
```


## v4: 수거함 태그 읽기 (`data/v4/`)

수거함 순서를 무작위로 두고 AprilTag를 읽어야(`scan_bins`) 어느 통인지 알게 한 환경입니다. v3 어댑터에서 1에폭 이어 학습했습니다.

| 데이터 | 회차 | 교사 성공률 |
|---|---|---|
| `teacher-v4` | 2,500 | 93.9% |
| `teacher-v4-bins` | 250 | 99.2% |
| `teacher-v4-pilot` | 40 | 92.5% |
| `teacher-v4-binspilot` | 12 | 100% |

## v5: 도면 경기장 (`data/v5/`)

텍스트 시뮬을 Isaac v5 경기장(`sim/arena_chat/README.md`)과 같은 규칙으로 바꿨습니다.
- 수거함: 도면대로 동쪽 벽 3칸 고정, 어느 칸이 어느 태그인지는 무작위 → `scan_bins`로 AprilTag를 읽어야 앎
- 쓰레기: 도면 수거 1·2·3 자리 ±15 cm에 종류 무작위 배정, 누운 쓰레기 50%
- 놓침 50%: 놓치면 경기장 안 0.3~0.5 m로 튕겨 나가고(누운 물체는 30%가 벽에 붙어 접근 경로가 없어짐) 다시 찾아 재시도
- 접근 경로 없음: 후진(70%) 또는 다른 길로 돌며 손목 카메라로 다시 찾기
- 동적 상자: 미션마다 한 번 경로 앞, 20초 보임 ↔ 60초 사라짐 반복. 라이다 코스트맵이 본 상자는 20초 기억
- 충돌·비상 정지는 결과 문장에 붙여 두뇌에 알림
- 분리수거 순서: 말한 순서가 없으면 로봇→쓰레기→수거함 경로 비용이 낮은 것부터

보고 판정(`report_check`)은 마지막 답에서 세 가지를 실패로 잡습니다.
- 태그를 실제로 읽었는데 "태그를 못 읽었다"는 이유를 지어냄(`fabricated_reason`)
- 남긴 쓰레기의 실제 이유(누워서 안 들어감·상자에 막힘·놓침·경로 없음 등)를 말하지 않음(`reason_missing_*`)
- 넣지 않은 것을 넣었다고 하거나, 넣은 수거함을 다르게 말함(`claimed_not_done_*`, `misreported_bin_*`), 충돌을 말하지 않음(`unreported_collision`)

| 데이터 | 회차 | 명령 | 교사 성공률 |
|---|---|---|---|
| `teacher-v5` | 2,800 | `data/commands.jsonl` 전체 범주 | 94.3% |
| `teacher-v5-bins` | 250 | `data/commands_bins.jsonl` 수거함 위치·태그 읽기 3범주 | 100% |
| `teacher-v5-focus` | 400 | `data/commands_focus.jsonl` 넣기·누운 쓰레기·순서 9범주 | 91.0% |
| `teacher-v5-pilot` | 40 | `data/commands.jsonl` 시범 수집 | 95% |

```bash
# 교사 수집(Sol medium, 장부 상한으로 비용 제한)
python3 learning/brain/chat_sim.py OUT/teacher-v5-bins --agent gpt --commands learning/brain/data/commands_bins.jsonl --split train --episodes 250 --seed 385000 --workers 12 --budget 67.85
python3 learning/brain/chat_sim.py OUT/teacher-v5-focus --agent gpt --commands learning/brain/data/commands_focus.jsonl --split train --episodes 400 --seed 387000 --workers 14 --budget 67.85
python3 learning/brain/chat_sim.py OUT/teacher-v5 --agent gpt --split train --episodes 2800 --seed 390000 --workers 14 --budget 67.85
# v4 어댑터에서 1에폭 이어 학습
$LEROBOT_PY learning/brain/train_brain.py OUT/student-brain-v5 OUT/teacher-v5 OUT/teacher-v5-bins OUT/teacher-v5-focus OUT/teacher-v5-pilot \
  --init OUT/student-brain-v4/adapter --epochs 1 --lr 1e-4 --batch 2 --accum 8
```

## 실물 로봇 연결: 두뇌 서버 (`brain_server.py`)

PC GPU에서 두뇌 v5를 HTTP JSON으로 열어, 로봇(pa18)의 분리수거 미션 노드가 명령 해석과 결과 보고를 묻게 합니다. 클라우드 API는 쓰지 않습니다.

```bash
python3 learning/brain/brain_server.py --port 47620          # BRAIN_CKPT·PLANNER 어댑터, 로컬 GPU(또는 QWEN_REMOTE)
curl -s -X POST localhost:47620/v1/intent -d '{"instruction":"캔만 분리수거해줘"}'
```

| 경로 | 입력 → 출력 |
|---|---|
| `POST /v1/intent` | `{instruction}` → `{do, kinds, is_recycle, target_filter, say, thought, latency_ms}` |
| `POST /v1/report` | `{instruction, kinds, events:[{state, reason}]}` → `{say, summary}` |
| `POST /v1/turn` | `{message, facts, steps}` → `{action: {do, kinds, bin, place, say, thought[, continuous, record_bag]}}` |
| `POST /v1/classify` | `{jpeg_b64}` → `{kind, scores}` (로컬 SmolVLM2) |
| `POST /v1/rag/ingest` | 집기 기록 한 건 → `{ok, episode_id, count}` |
| `POST /v1/rag/retrieve` | `{kind, pose_type, result, text, k}` → `{cases, prompt, count}` |
| `GET /health` | `{ok, model, rag_records}` |

- 실물 미션 노드는 찾기·집기·넣기를 한 번에 하므로, 두뇌가 고를 행동을 `sort`(분리수거, 종류 지정)·`answer`·`ask`로 좁힙니다(`brain_prompt.decide`의 `allowed`).
- 상태는 "아직 아무것도 찾지 않았고 수거함 태그도 읽지 않음"으로 줍니다.
- 멈춤 말(멈춰·정지·그만)은 두뇌를 거치지 않고 `{"do": "stop", "cancel": true}`로 답합니다.
- 결과 보고는 미션 노드 사건(`PICK_SUCCESS`, `PLACED_IN_BIN`, `MISSION_DONE` 등)을 결과 문장으로 바꿔 두뇌가 답을 쓰게 합니다.
- 요청 기록은 `$RUNS/brain-server/requests.jsonl`에 남습니다.
- "분리수거하고 bag 저장해"처럼 분리수거 + bag(로스백·녹화·기록) 요청은 모델을 거치지 않고 `do=sort, continuous=true, record_bag=true`로 답합니다(`/v1/intent`, `/v1/turn` 첫 턴). 종류를 말하면 그 종류만(`kinds`). 미션 노드는 이것을 받으면 멈춰까지 연속 분리수거를 하며 bag을 남깁니다.
- 같은 PC에서 SmolVLA 서버(`learning/smolvla/vla_server.py`, :8770)와 함께 띄울 수 있습니다(RTX 5060 Laptop 8 GB 기준 VRAM 합계 약 6.6 GB: SmolVLA 1.1 + Qwen 3.6 + SmolVLM2 1.2).

### 집기 RAG (`grasp_rag.py`)

미션 노드(`factrio_brain_mission`)는 집기 시도·성공·수거함 투입마다 기록 한 줄을 로봇의 `~/brain_rag/grasp_rag_index.jsonl`과 SQLite(`grasp_rag.db`: 구조화 표 + FTS5 + 특징 벡터)에 넣고, 같은 기록을 두뇌 서버 `/v1/rag/ingest`로 보냅니다(PC DB 기본 `~/waffle_mpx/learning_runs/grasp_rag/grasp_rag.db`, `GRASP_RAG_DB`로 바꿈). 기록에는 그 집기 구간의 bag 위치와 시각(`bag_uri`, `grasp_window_ns`), 손목 키프레임(`wrist_image_path`)이 들어 있습니다.

```bash
python3 learning/brain/grasp_rag.py ingest ~/brain_rag/grasp_rag_index.jsonl         # 로봇에서 가져온 기록 넣기
python3 learning/brain/grasp_rag.py query --kind can --pose lying --result PICK_SUCCESS   # 비슷한 성공 사례 + 프롬프트용 요약
python3 learning/brain/grasp_rag.py extract <episode_id> --out ep/                    # bag에서 그 구간 메시지·손목 영상 꺼내기
```

검색 점수 = 특징 벡터(종류·누움·축-접근 각·손끝 위치·높이) 코사인 유사도 + FTS5 순위 + 성공 가산 − 시험 모드 감산. 미션 노드는 집기 전에 `/v1/rag/retrieve`로 같은 종류·자세의 성공 사례를 받아 기록(`rag_hints`)에 남깁니다.

결과는 `docs/experiments/thinking-brain/RESULTS.md`(v2), `docs/experiments/thinking-brain-v3/RESULTS.md`(v3), `docs/experiments/thinking-brain-v5/RESULTS.md`(v5)에 있습니다.
