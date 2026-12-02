"""Qwen2.5-1.5B 학생 계획기 추론 프로세스(LeRobot 가상환경: transformers + peft).

stdin 한 줄 JSON = 계획기 입력(planner_layer.planner_input) → stdout 한 줄 JSON {action: 판단, latency, scores}
디코더: 제약 디코딩. 행동 → 물체 번호 → 재질 순으로, 허용된 후보만 모델 우도(로그확률 합)로 비교해 고른다.
그래서 형식 오류가 없다. 수거함 태그와 하위 지시는 재질·위치에서 정해진다(planner_layer와 같은 규칙).
학습할 때와 같은 프롬프트(planner_prompt.build)를 쓴다.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import planner_prompt as PP  # noqa: E402


def main():
    proto = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != 'base' else None
    device = os.environ.get('PLANNER_DEVICE', 'cuda')
    tok, model = PP.load(ckpt, device)
    proto.write(json.dumps(dict(ready=True, ckpt=str(ckpt), device=device)) + '\n')
    proto.flush()
    for line in sys.stdin:
        inp = json.loads(line)
        t0 = time.monotonic()
        with torch.inference_mode():
            dec, scores = PP.decide(tok, model, inp, device)
        proto.write(json.dumps(dict(action=dec, latency=time.monotonic() - t0, scores=scores)) + '\n')
        proto.flush()


if __name__ == '__main__':
    main()
