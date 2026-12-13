#!/usr/bin/env python3
"""SmolVLA 추론 서버(PC GPU). 실물 로봇의 `factrio_vla/vla_policy_node`가 HTTP로 부른다.

POST /v1/act  {"image_jpeg_b64": 손목 카메라 JPEG(base64), "state": [joint1..4 rad, gripper m], "task": 문장}
           → {"actions": [[joint1..4, gripper] × n], "ms_infer": 추론 ms, "ms_total": 요청 처리 ms}
              actions는 절대 관절 목표(rad, m). 요청마다 새로 추론해 행동 묶음(n_action_steps개)을 돌려준다.
GET  /v1/health → {"ok": true, "ckpt": ..., "n_action_steps": n}

입력 영상은 학습과 같게 384×288로 줄여 넣는다(학습 키 observation.images.front).
LeRobot 가상환경에서 실행: ~/waffle_mpx/.venv-lerobot/bin/python learning/smolvla/vla_server.py CKPT [--port 8770]
요청·응답은 --log(JSONL)에 남긴다(영상 제외).
"""
import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from instructions import canonical  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

W, H = 384, 288
IMAGE_KEY = 'observation.images.front'


class Policy:
    def __init__(self, ckpt, n_steps):
        self.ckpt, self.lock = Path(ckpt), threading.Lock()
        self.policy = SmolVLAPolicy.from_pretrained(self.ckpt)
        self.policy.to('cuda').eval()
        self.policy.config.n_action_steps = n_steps
        self.n = n_steps
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=self.ckpt,
            preprocessor_overrides={'device_processor': {'device': 'cuda'}},
            postprocessor_overrides={'device_processor': {'device': 'cpu'}})
        self.act(np.zeros((H, W, 3), np.uint8), [0.] * 5, 'pick up the can')    # 첫 호출 초기화(약 5 s)를 미리

    def act(self, rgb, state, task):
        """새로 추론한 행동 묶음 n개. 같은 관측을 n번 넣어 SmolVLA 큐에서 꺼낸다(첫 번째만 추론)."""
        with self.lock:
            self.policy.reset()
            self.pre.reset()
            self.post.reset()
            obs = {IMAGE_KEY: torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1),
                   'observation.state': torch.tensor(state, dtype=torch.float32), 'task': task}
            out, t0 = [], time.monotonic()
            with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                for _ in range(self.n):
                    a = self.policy.select_action(self.pre(obs))
                    out.append(self.post(a).squeeze(0).float().cpu().numpy().tolist())
            return out, (time.monotonic() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt', type=Path, help='SmolVLA pretrained_model 폴더')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--n-action-steps', type=int, default=4)
    ap.add_argument('--log', type=Path, default=Path.home() / 'waffle_mpx/learning_runs/vla-real/requests.jsonl')
    ap.add_argument('--fixed-instr', action='store_true',
                    help='고정 지시문 체크포인트: 과제 문장을 instructions.canonical()로 바꾸고, 못 바꾸면 400')
    args = ap.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    pol = Policy(args.ckpt, args.n_action_steps)
    log_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/v1/health':
                return self.reply(200, dict(ok=True, ckpt=str(args.ckpt), n_action_steps=pol.n))
            self.reply(404, dict(error='not found'))

        def do_POST(self):
            if self.path != '/v1/act':
                return self.reply(404, dict(error='not found'))
            t0 = time.monotonic()
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                img = Image.open(io.BytesIO(base64.b64decode(req['image_jpeg_b64']))).convert('RGB')
                rgb = np.asarray(img.resize((W, H), Image.BILINEAR), np.uint8)
                state = [float(v) for v in req['state']]
                if len(state) != 5:
                    raise ValueError('state는 [joint1..4, gripper] 5개')
                task = str(req.get('task') or 'pick up the can')
                if args.fixed_instr:                       # 예전 문장(brain_mission_node의 'pick up the …')도 받아 준다
                    task = canonical(task)
                actions, ms_infer = pol.act(rgb, state, task)
            except Exception as exc:                       # 잘못된 요청은 400으로 알리고 서버는 계속
                return self.reply(400, dict(error=f'{type(exc).__name__}: {exc}'))
            res = dict(actions=actions, ms_infer=round(ms_infer, 1), ms_total=round((time.monotonic() - t0) * 1000, 1))
            with log_lock, open(args.log, 'a') as f:
                f.write(json.dumps(dict(t=time.strftime('%Y-%m-%d %H:%M:%S'), client=self.client_address[0],
                                        task=req.get('task'), task_used=task, state=state, image_wh=list(img.size), **res)) + '\n')
            self.reply(200, res)

        def log_message(self, fmt, *a):          # 기본 접근 기록은 끄고 JSONL만 남긴다
            pass

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(json.dumps(dict(ready=True, url=f'http://{args.host}:{args.port}', ckpt=str(args.ckpt), n_action_steps=pol.n)), flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
