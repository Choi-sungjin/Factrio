# 생각하는 로봇 두뇌 증류 (GPT-6.2 Sol → Qwen2.5-1.5B)

한국어 명령을 매핑하는 대신, 상태를 보고 생각한 뒤 다음 행동 하나를 고르는 두뇌를 Qwen2.5-1.5B-Instruct + LoRA로 증류합니다. 결과를 본 뒤 다시 고르는 닫힌 고리 방식입니다. 실행은 `sim/arena_chat`에서 합니다.

## 파일

| 파일 | 역할 |
|---|---|
| `brain_io.py` | 턴 형식(입력 world·steps_so_far → 출력 thought·do·kinds·bin·place·say), 교사·학생 시스템 프롬프트, 상태와 기술 결과 문장(Isaac·시뮬 공용) |
| `brain_agents.py` | `GptAgent`(Responses API, 증류 비용 장부와 상한), `RuleAgent`(낱말 규칙), `QwenAgent`(학생) |
| `chat_sim.py` | 텍스트 경기장 시뮬. 기술 결과를 Isaac 실측에 맞춘 확률로 뽑고, 동적 상자·누운 물체를 반영. 25범주 성공 판정(`check`, 동의어·제자리 보정 `recheck`) |
| `make_commands.py` | 명령 말뭉치. 범주·슬롯은 코드로 정하고 표현은 Sol(low)이 바꿔 말함. `data/commands.jsonl` 1,399개, 시험 15%는 묶음 단위로 분리, 정답 세트 123개 |
| `brain_prompt.py` | 학생 프롬프트·라벨, 디코딩. 생각은 탐욕 생성(한자 토큰 억제), do·kinds·bin·place는 후보 로그우도(공유 프롬프트 KV 캐시), say는 생성 |
| `train_brain.py` | Distilling Step-by-Step 두 과제: `[THINK]` 생각+행동, `[ACT]` 행동만. LoRA r16, 묶음 2 × 누적 8 |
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

결과는 `docs/experiments/thinking-brain/RESULTS.md`에 있습니다.
