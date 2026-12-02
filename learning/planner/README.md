# 학생 계획기 (Qwen2.5-1.5B + LoRA, GPT-6.2 Astra 증류)

분리수거 미션의 **상위 판단**을 맡는 로컬 모델이다. 입력은 인식 결과를 적은 글(물체마다 재질 후보와 확신도, 높이·폭, 모양·색 단서, 위치·슬롯)과 지난 일이다. 출력은 다음에 할 일 하나다.

| 행동 | 뜻 |
|---|---|
| `pick_place` | `item_id`를 집어 그 재질의 수거함(`bin_tag`)에 넣는다. 팔 정책에 줄 문장 `sub_instruction`도 함께 정한다. |
| `look_again` | 애매한 물체를 가까이에서 다시 본다(약 15초). |
| `retry` / `skip` | 방금 실패한 집기를 다시 하거나 포기한다. |
| `finish` | 끝낸다. |

팔 동작은 하지 않는다. 팔은 SmolVLA나 IK가 맡는다. 계획기는 결정 지점마다 한 번만 불린다(시작할 때, 집기·놓기 결과가 나왔을 때, 다시 본 결과가 나왔을 때).

## 파일

| 파일 | 내용 |
|---|---|
| `planner_layer.py` | 인식 대역 `Perception`(잡음, 어려운 물체 30%), 판단 스키마, 규칙 계획기, GPT 교사 클라이언트(Responses API) |
| `planner_prompt.py` | 학생 프롬프트와 라벨 형식, 제약 디코딩 `decide()`. 학습과 추론이 같이 쓴다. |
| `train_planner.py` | Distilling Step-by-Step LoRA 학습. 판단과 근거 두 과제를 함께 학습한다. |
| `qwen_planner_worker.py` | 학생 추론 프로세스. 줄 단위 JSON으로 입출력한다. |
| `qwen_planner.py` | 위 작업 프로세스를 띄워 쓰는 클라이언트. 미션 시뮬레이터와 Isaac 실행기가 쓴다. |
| `mission_sim.py` | Isaac 없이 계획기만 돌리는 미션 시뮬레이터. 교사 데이터 수집, on-policy 라벨 수집, 평가에 쓴다. |
| `planner_compare.py` | 실행 결과를 비교표(마크다운)로 만든다. |
| `distill_status.py` | 학습·평가 진행률을 터미널 그래프로 보여 준다. |

## 증류 방식

1. **교사 데이터:** `mission_sim.py --planner gpt`로 GPT-6.2 Astra(추론 high)의 판단과 짧은 근거를 모은다.
2. **Distilling Step-by-Step (Google, 2023):** 같은 입력에 과제 접두어를 두 가지 붙인다.
   - `[DECISION]` → 판단 JSON `{"action","item_id","material"}`
   - `[RATIONALE]` → 교사 근거
   - 손실 = 판단 + λ·근거(λ=1). 실행할 때는 판단만 만든다.
3. **On-policy 증류 (GKD식 블랙박스판):** 학생 계획기로 미션을 돌린다. 학생이 지나간 상태마다 같은 입력을 교사에게도 묻고(`--teacher-label`), 그 라벨을 교사 데이터에 합쳐 다시 학습한다. 교사 데이터만으로 학습하면 학생은 교사가 가 본 상태만 배우고, 학생이 실제로 마주치는 상태는 배우지 못한다. 이 단계가 그 차이를 메운다.
4. **제약 디코딩:** 행동 → 물체 번호 → 재질 순서로, 허용된 후보만 로그확률을 비교해 고른다. 그래서 형식 오류가 생기지 않는다. `bin_tag`와 `sub_instruction`은 재질과 위치에서 규칙으로 정한다.

## 환경

- **학생 학습·추론:** transformers 5.x와 peft 0.22가 든 가상환경(LeRobot 가상환경)을 쓴다. 경로는 `LEROBOT_PY`로 바꿀 수 있다.
- **GPU 사용량:** bf16으로 약 3.1 GB. 판단 1번에 0.43초(RTX 5060 Laptop 8 GB)다. 학습 중 최대 사용량은 4.3 GB다.
- **미션 시뮬레이터:** 시스템 `python3`와 `numpy`면 된다. 학생을 쓸 때는 위 가상환경의 작업 프로세스를 띄운다.
- **기반 모델 가중치:** 처음 한 번 `Qwen/Qwen2.5-1.5B-Instruct`(약 3.1 GB)를 받아 둔다. 작업 프로세스는 `HF_HUB_OFFLINE=1`로 돈다.
- **교사 호출:** `OPENAI_API_KEY` 환경 변수가 필요하다. 비용은 장부(`--ledger`)와 상한(`--budget`)으로 막는다.

## 학습된 어댑터

어댑터는 git에 넣지 않고 Release 파일로 둔다.

```bash
gh release download planner-qwen-op1 -R Choi-sungjin/Factrio -p 'qwen2.5-1.5b-trash-planner-lora-op1.zip'
unzip qwen2.5-1.5b-trash-planner-lora-op1.zip
```

결과는 [docs/experiments/planner-distill/RESULTS.md](../../docs/experiments/planner-distill/RESULTS.md)에 있다.

## 사용 예

```bash
# 평가: 규칙 기준선과 학생(시드 900000은 평가 전용, 학습 데이터 시드와 겹치지 않게)
python3 mission_sim.py runs/eval-rule --planner rule --episodes 300 --seed 900000
python3 mission_sim.py runs/eval-student --planner qwen --ckpt qwen2.5-1.5b-trash-planner-lora-op1/adapter --episodes 300 --seed 900000

# 교사 데이터(비용 발생, 장부 상한에서 자동 정지)
python3 mission_sim.py runs/teacher --planner gpt --model gpt-6.2-astra --effort high --episodes 800 --seed 100000 --budget 50 --ledger runs/api_ledger.json

# 학생 학습(교사 데이터만 → 1차 학생)
$LEROBOT_PY train_planner.py runs/student runs/teacher --epochs 3

# on-policy 라벨 수집 → 합쳐서 다시 학습
python3 mission_sim.py runs/onpolicy --planner qwen --ckpt runs/student/adapter --teacher-label --episodes 300 --seed 200000 --ledger runs/api_ledger.json
$LEROBOT_PY train_planner.py runs/student-op1 runs/teacher runs/onpolicy --epochs 3

# 비교표, 진행 화면
python3 planner_compare.py 비교.md 규칙=runs/eval-rule 학생=runs/eval-student
DISTILL_DIR=runs watch -t -n 10 python3 distill_status.py student-op1 eval-student
```

## 한계

- 인식은 시뮬 대역(잡음 모델)이다. 실물 D435와 검출기가 내는 확신도 분포는 다를 수 있으니, 실물 인식 기록으로 다시 확인해야 한다.
- Isaac 실행기(`sim/trash_compare/trash_run.py --planner qwen`)와의 통합 시험은 아직 하지 않았다.
- 로봇 쪽 추론 규칙(C++, ONNX)과 달리 아직 Python 작업 프로세스로 돈다.

## 경기장 판(2026-12-02)
- `planner_layer.Perception(sizes=, lying=)`: 물체마다 다른 실제 크기와 누운 자세를 반영합니다. 누운 물체는 높이 칸이 두께, 폭 칸이 길이입니다.
- `--prompt arena`(`train_planner.py`): 경기장 크기 범위와 "누운 페트병은 건너뜀" 규칙이 든 프롬프트로 학습합니다. 어댑터 폴더의 `prompt_arena` 표시로 작업자가 같은 프롬프트를 고릅니다.
- `mission_sim.py --sizes arena --lying-p 0.3`: 같은 조건으로 교사 데이터 수집과 평가를 합니다(Sol 단가 반영).
- 작업자 하나에 계획기와 두뇌 어댑터(`learning/brain`)를 함께 올리고, 요청의 `mode`로 고릅니다(`qwen_planner.Client(ckpt, brain_ckpt=...)`, `client.brain(inp, think=)`).
