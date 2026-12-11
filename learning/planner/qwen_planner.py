"""실행기(Isaac 파이썬)에서 쓰는 학생 계획기 클라이언트: LeRobot 가상환경의 qwen_planner_worker.py를 띄워 줄 단위 JSON으로 묻는다."""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = Path(os.environ.get('LEROBOT_PY', Path.home() / 'waffle_mpx/.venv-lerobot/bin/python'))   # transformers + peft가 든 가상환경


class Client:
    def __init__(self, ckpt, brain_ckpt=None):
        env = os.environ.copy()
        env['HF_HUB_OFFLINE'] = '1'
        env.pop('PYTHONPATH', None)
        cmd = [str(PY), str(HERE / 'qwen_planner_worker.py'), str(ckpt) if ckpt else 'base', str(brain_ckpt) if brain_ckpt else 'none']
        host = os.environ.get('QWEN_REMOTE')        # 예: pasp1@pasp1.local → 작업자(GPU)를 SSH로 원격 PC에서 돌린다
        if host:
            rd = os.environ.get('QWEN_REMOTE_DIR', '~/factrio_brain')
            rp = os.environ.get('QWEN_REMOTE_PLANNER', 'base' if not ckpt else '')
            rb = os.environ.get('QWEN_REMOTE_BRAIN', 'none' if not brain_ckpt else '')
            if not rp or not rb:
                raise RuntimeError('QWEN_REMOTE에는 QWEN_REMOTE_PLANNER·QWEN_REMOTE_BRAIN(원격 어댑터 경로)이 필요합니다')
            cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=15', host,
                   f'cd {rd}/code && HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '
                   f'{rd}/.venv/bin/python -u qwen_planner_worker.py {rp} {rb}']
        self.p = subprocess.Popen(cmd,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(HERE / '.qwen_worker.log', 'w'),
                                  text=True, bufsize=1, env=env)
        self.lock = threading.Lock()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('qwen 계획기 프로세스가 시작하지 못함(.qwen_worker.log 확인)')
            if line.startswith('{') and json.loads(line).get('ready'):
                break

    def __call__(self, inp):
        t0 = time.monotonic()
        with self.lock:
            self.p.stdin.write(json.dumps(inp) + '\n')
            self.p.stdin.flush()
            out = json.loads(self.p.stdout.readline())
        return dict(status='ok', action=out['action'], latency=time.monotonic() - t0, usage=None,
                    reasoning_summary='', scores=out.get('scores'))

    def brain(self, inp, think=True, allowed=None):
        """학생 두뇌 한 턴: → {action, latency, scores}. allowed: 고를 수 있는 do 목록(없으면 전부)"""
        t0 = time.monotonic()
        req = dict(mode='brain', inp=inp, think=think)
        if allowed:
            req['allowed'] = list(allowed)
        with self.lock:
            self.p.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
            self.p.stdin.flush()
            out = json.loads(self.p.stdout.readline())
        out['latency'] = time.monotonic() - t0
        return out

    def close(self):
        self.p.terminate()
