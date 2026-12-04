"""쓰레기 종류 판별 작업 프로세스(LeRobot 가상환경, 로컬 SmolVLM2-500M, API 없음).

stdin 한 줄 JSON {"jpeg_b64": 잘라 낸 물체 영상(base64 JPEG)} → stdout 한 줄 JSON {"kind": can|bottle|carton|none, "scores": {...}, "ms": ...}
판별은 생성이 아니라 한 번 계산한 다음 토큰 분포에서 후보 답 4개(한 단어) 첫 토큰의 확률을 비교한다(답이 늘 넷 중 하나로 나옴).
장치: VISION_DEVICE(기본 auto = GPU 여유 1.5 GB 이상이면 cuda, 아니면 cpu)
"""
import base64
import io
import json
import os
import sys
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = os.environ.get('VISION_MODEL', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
CANDS = {'can': 'can', 'bottle': 'bottle', 'carton': 'carton', 'none': 'nothing'}     # 한 단어 답(길이 차이로 점수가 쏠리지 않게)
QUESTION = 'Is there a can, a bottle, or a carton in the middle of this photo? Answer with one word: can, bottle, carton, or nothing.'


def pick_device():
    want = os.environ.get('VISION_DEVICE', 'auto')
    if want != 'auto':
        return want
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 1.5e9:
            return 'cuda'
    return 'cpu'


def main():
    proto = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    dev = pick_device()
    dtype = torch.bfloat16 if dev == 'cuda' else torch.float32
    proc = AutoProcessor.from_pretrained(MODEL)
    if hasattr(proc, 'image_processor'):
        proc.image_processor.do_image_splitting = False      # 영상을 잘게 나누지 않음(토큰 수·시간을 크게 줄임)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=dtype).to(dev).eval()
    first_ids = {k: proc.tokenizer(a.capitalize(), add_special_tokens=False)['input_ids'][0] for k, a in CANDS.items()}
    assert len(set(first_ids.values())) == len(first_ids), first_ids
    proto.write(json.dumps(dict(ready=True, model=MODEL, device=dev)) + '\n')
    for line in sys.stdin:
        req = json.loads(line)
        t0 = time.monotonic()
        img = Image.open(io.BytesIO(base64.b64decode(req['jpeg_b64']))).convert('RGB')
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': QUESTION}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
        scores = {}
        with torch.inference_mode():          # 한 번만 계산: 답 첫 토큰의 로그 확률을 후보끼리 비교
            enc = proc(text=prompt, images=[img], return_tensors='pt').to(dev)
            enc = {a: (b.to(dtype) if b.is_floating_point() else b) for a, b in enc.items()}
            lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1)
            for k, tid in first_ids.items():
                scores[k] = round(float(lp[tid]), 3)
        kind = max(scores, key=scores.get)
        proto.write(json.dumps(dict(kind=kind, scores=scores, ms=round((time.monotonic() - t0) * 1000))) + '\n')


if __name__ == '__main__':
    main()
