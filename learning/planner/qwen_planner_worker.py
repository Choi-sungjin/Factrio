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
_REPO = Path(__file__).resolve().parents[2]          # 저장소 루트(Factrio): 다른 폴더의 모듈을 찾게 한다
for _d in ('learning/planner', 'learning/brain', 'sim/trash_compare', 'sim/arena_chat'):
    if (_REPO / _d).is_dir() and str(_REPO / _d) not in sys.path:
        sys.path.append(str(_REPO / _d))
import planner_prompt as PP  # noqa: E402


def main():
    proto = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != 'base' else None
    brain = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != 'none' else None
    device = os.environ.get('PLANNER_DEVICE', 'cuda')
    tok, model = PP.load(ckpt, device)
    has_planner = ckpt is not None
    if brain is not None:            # 두뇌 어댑터를 같은 기반 모델에 하나 더 얹는다(GPU 한 번만)
        import brain_prompt as BP
        if has_planner:
            model.load_adapter(str(brain), adapter_name='brain')
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(brain), adapter_name='brain').to(device).eval()
    proto.write(json.dumps(dict(ready=True, ckpt=str(ckpt), brain=str(brain), device=device)) + '\n')
    proto.flush()
    for line in sys.stdin:
        req = json.loads(line)
        t0 = time.monotonic()
        with torch.inference_mode():
            if req.get('mode') == 'brain':
                model.set_adapter('brain')
                act, scores = BP.decide(tok, model, req['inp'], device, think=req.get('think', True), allowed=req.get('allowed'))
                out = dict(action=act, scores=scores)
            else:
                if has_planner and brain is not None:
                    model.set_adapter('default')
                dec, scores = PP.decide(tok, model, req, device)
                out = dict(action=dec, scores=scores)
        out['latency'] = time.monotonic() - t0
        proto.write(json.dumps(out, ensure_ascii=False) + '\n')
        proto.flush()


if __name__ == '__main__':
    main()
