# 생각하는 로봇 두뇌 증류 (GPT-6.2 Sol → Qwen2.5-1.5B)

한국어 명령을 매핑하는 대신, 상태를 보고 생각한 뒤 다음 행동 하나를 고르는 두뇌를 Qwen2.5-1.5B-Instruct + LoRA로 증류합니다. 결과를 본 뒤 다시 고르는 닫힌 고리 방식입니다. 실행은 `sim/arena_chat`에서 합니다.

## 파일

| 파일 | 역할 |
|---|---|
| `brain_io.py` | 턴 형식(입력 world·steps_so_far → 출력 thought·do·kinds·bin·place·say), 교사·학생 시스템 프롬프트, 상태와 기술 결과 문장(Isaac·시뮬 공용) |
| `brain_agents.py` | `GptAgent`(Responses API, 증류 비용 장부와 상한), `RuleAgent`(낱말 규칙), `QwenAgent`(학생) |
| `chat_sim.py` | 텍스트 경기장 시뮬. 기술 결과를 Isaac 실측에 맞춘 확률로 뽑고, 동적 상자·누운 물체를 반영. 25범주 성공 판정(`check`, 동의어·제자리 보정 `recheck`) |
| `make_commands.py` | 명령 말뭉치. 범주·슬롯은 코드로 정하고 표현은 Sol(low)이 바꿔 말함. `data/commands.jsonl` 1,993개(v3에서 누운 쓰레기·재시도 명령 추가), 시험 15%는 묶음 단위로 분리, 정답 세트 123개 |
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

결과는 `docs/experiments/thinking-brain/RESULTS.md`(v2)와 `docs/experiments/thinking-brain-v3/RESULTS.md`(v3)에 있습니다.
