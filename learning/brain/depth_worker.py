#!/usr/bin/env python3
"""Depth Pro 2 단안 깊이 워커 — stdin JSONL → stdout JSONL.

입력: {"jpeg_b64": "...", "f_px": 605.0, "d435_png_b64": "...(선택, 16-bit mm PNG)"}
출력: {"depth_png_b64": "...(16-bit mm PNG)", "scale": float, "ms": float, "model": "..."}
d435_png_b64가 있으면 유효한 D435 픽셀(0.15~1.5 m)의 중앙값 비율로 Depth Pro 2 스케일을 맞춘다.
"""
import base64
import io
import json
import os
import sys
import time
from functools import partial

import cv2
import numpy as np
import torch
from PIL import Image
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor


def main():
    model_id = os.environ.get('DEPTH_PRO2_MODEL', 'apple/DepthPro2-S')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    model = DepthPro2.from_pretrained(model_id, precision=dtype).to(device).eval()
    transform = partial(to_normalized_tensor, device=torch.device(device))
    print(json.dumps({'ready': True, 'model': model_id, 'device': device}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t0 = time.monotonic()
        try:
            req = json.loads(line)
            raw = base64.b64decode(req['jpeg_b64'])
            img = np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
            f_px = req.get('f_px')
            f_tensor = torch.tensor(float(f_px), device=device) if f_px else None
            with torch.no_grad():
                pred = model.infer(transform(img), f_px=f_tensor)
            if device == 'cuda':
                torch.cuda.synchronize()
            depth = pred['depth'].float().cpu().numpy()

            scale = 1.0
            d435_b64 = req.get('d435_png_b64')
            if d435_b64:
                arr = np.frombuffer(base64.b64decode(d435_b64), np.uint8)
                d435 = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                if d435 is not None and d435.dtype == np.uint16:
                    if d435.shape[:2] != depth.shape[:2]:
                        d435 = cv2.resize(d435, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
                    d435_m = d435.astype(np.float32) / 1000.0
                    valid = (d435_m > 0.15) & (d435_m < 1.50) & (depth > 0.05) & np.isfinite(depth)
                    if int(valid.sum()) >= 100:
                        scale = float(np.median(d435_m[valid] / depth[valid]))
                        depth = depth * scale

            mm = np.clip(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0, 65535).astype(np.uint16)
            ok, buf = cv2.imencode('.png', mm)
            if not ok:
                raise RuntimeError('png encode failed')
            out = {
                'depth_png_b64': base64.b64encode(buf.tobytes()).decode('ascii'),
                'scale': round(scale, 4),
                'ms': round((time.monotonic() - t0) * 1000.0, 1),
                'model': model_id,
            }
        except Exception as e:  # noqa: BLE001
            out = {'error': f'{type(e).__name__}: {e}', 'ms': round((time.monotonic() - t0) * 1000.0, 1)}
        print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
