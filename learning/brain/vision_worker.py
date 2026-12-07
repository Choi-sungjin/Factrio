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
    try:
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free > 1.5e9:
                return 'cuda'
    except Exception as exc:
        print(f'[vision_worker] CUDA check failed, falling back to cpu: {exc}', file=sys.stderr, flush=True)
    return 'cpu'


def _decode_image(jpeg_b64):
    if not isinstance(jpeg_b64, str) or not jpeg_b64.strip():
        raise ValueError('jpeg_b64 is missing or empty')
    raw_bytes = base64.b64decode(jpeg_b64)
    if not raw_bytes:
        raise ValueError('decoded image bytes are empty')
    with Image.open(io.BytesIO(raw_bytes)) as raw:
        img = raw.convert('RGB')
    if img.width <= 0 or img.height <= 0:
        raise ValueError(f'invalid image dimensions: {img.size}')
    return img


def _send(proto, payload):
    try:
        proto.write(json.dumps(payload, ensure_ascii=False) + '\n')
        proto.flush()
        return True
    except BrokenPipeError:
        return False


def main():
    proto = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    dev = pick_device()
    try:
        if dev.startswith('cuda'):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        proc = AutoProcessor.from_pretrained(MODEL)
        if hasattr(proc, 'image_processor'):
            proc.image_processor.do_image_splitting = False      # 영상을 잘게 나누지 않음(토큰 수·시간을 크게 줄임)
        model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=dtype).to(dev).eval()
        # SmolVLM2 채팅 템플릿 끝("Assistant:") 다음 첫 토큰은 공백+소문자(" can", " bottle", " carton", " nothing")다.
        first_ids = {k: proc.tokenizer(' ' + a, add_special_tokens=False)['input_ids'][0] for k, a in CANDS.items()}
        assert len(set(first_ids.values())) == len(first_ids), first_ids
        cand_keys = list(first_ids.keys())
        cand_id_tensor = torch.tensor([first_ids[k] for k in cand_keys], dtype=torch.long, device=dev)
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': QUESTION}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
    except Exception as exc:
        print(f'[vision_worker] init error: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        _send(proto, dict(ready=False, model=MODEL, device=dev, error=f'{type(exc).__name__}: {exc}'))
        proto.close()
        sys.exit(1)
    if not _send(proto, dict(ready=True, model=MODEL, device=dev)):
        proto.close()
        return
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', ())
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            t0 = time.monotonic()
            meta = {}
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError('request must be a JSON object')
                for key in ('id', 'camera', 'source'):
                    if key in req:
                        meta[key] = req[key]
                img = _decode_image(req.get('jpeg_b64'))
                with torch.inference_mode():          # 한 번만 계산: 답 첫 토큰의 로그 확률을 후보끼리 비교
                    enc = proc(text=prompt, images=[img], return_tensors='pt').to(dev)
                    enc = {a: (b.to(dtype) if b.is_floating_point() else b) for a, b in enc.items()}
                    lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1)
                    vals = lp.index_select(0, cand_id_tensor).cpu().tolist()
                scores = {k: round(float(v), 3) for k, v in zip(cand_keys, vals)}
                best_trash = max(('can', 'bottle', 'carton'), key=lambda k: scores[k])
                # SmolVLM2는 ' can' 사전 확률이 ' nothing'보다 높아, nothing 대비 마진(1.5) 이상일 때만 쓰레기로 판정
                kind = best_trash if (scores[best_trash] - scores['none']) > 1.5 else 'none'
                resp = dict(kind=kind, scores=scores, ms=round((time.monotonic() - t0) * 1000))
                resp.update(meta)
            except Exception as exc:
                if dev.startswith('cuda') and (isinstance(exc, oom_cls) or 'out of memory' in str(exc).lower()):
                    torch.cuda.empty_cache()
                print(f'[vision_worker] request error: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
                resp = dict(
                    kind='none',
                    scores={},
                    ms=round((time.monotonic() - t0) * 1000),
                    error=f'{type(exc).__name__}: {exc}',
                )
                resp.update(meta)
            if not _send(proto, resp):
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            proto.close()
        except OSError:
            pass


if __name__ == '__main__':
    main()
