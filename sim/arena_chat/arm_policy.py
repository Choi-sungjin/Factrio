"""팔 동작 정책 연결: 로컬 VLA 작업 프로세스 + 시연 기록.

미션에서 주행·수거함 찾기·판정은 그대로 두고, 집기(`pick up the can`)·넣기(`put the can in the bin`)의
팔 동작만 VLA가 맡게 할 때 쓴다(`--arm-policy vla`). API는 쓰지 않는다. 작업 프로세스는 이 PC의 GPU에서 돈다.

작업 프로세스 규약(한 줄 JSON, `sim/trash_compare/smolvla_worker.py`와 같음):
  시작하면  → {"ready": true, ...}
  요청      ← {"rgb": 손목 카메라 PNG 경로, "state": [joint1..4, gripper], "task": 문장, "reset": 회차 첫 요청이면 true}
  응답      → {"action": [joint1..4, gripper] 절대 관절 목표(rad), "inferred": 이번에 새로 추론했는지, "ms": 추론 시간}
  JSON이 아닌 줄(라이브러리 안내)은 건너뛴다. 새 모델은 이 규약만 맞추면 된다(`mission/vla_worker_template.py`).

시연 기록(`--record-demos`): 스크립트 팔 동작(교사)을 같은 형식으로 저장해 `learning/smolvla/to_lerobot.py`로
LeRobot 데이터셋을 만든다. 폴더 구조: <out>/demos/env0-ep000/NN-pick-can/{frames/NNN.jpg, steps.jsonl, meta.json}
"""
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image


class VlaClient:
    """별도 가상환경의 VLA 작업 프로세스. 한 줄 JSON 요청 → 한 줄 JSON 응답."""

    def __init__(self, cmd, log=print):
        env = os.environ.copy()
        for k in ('PYTHONPATH', 'PYTHONHOME', 'LD_LIBRARY_PATH'):   # Isaac 환경 경로가 VLA 가상환경에 섞이지 않게
            env.pop(k, None)
        env.setdefault('HF_HUB_OFFLINE', '1')
        self.cmd = cmd if isinstance(cmd, list) else shlex.split(cmd)
        self.log = log
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        first = self._read()
        if not first.get('ready'):
            raise RuntimeError(f'VLA 작업 프로세스가 준비되지 않음: {first}')
        self.info = first
        self.calls = self.inferred = 0
        self.wall_s = 0.

    def _read(self):
        while True:
            raw = self.p.stdout.readline()
            if not raw:
                raise RuntimeError(f'VLA 작업 프로세스가 끝남: {self.cmd}')
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                self.log('[vla]', raw.rstrip()[:200])

    def __call__(self, req):
        t = time.monotonic()
        self.p.stdin.write(json.dumps(req) + '\n')
        self.p.stdin.flush()
        out = self._read()
        self.wall_s += time.monotonic() - t
        self.calls += 1
        self.inferred += bool(out.get('inferred', True))
        return out

    def stats(self):
        return dict(cmd=' '.join(self.cmd), info=self.info, calls=self.calls, inferred=self.inferred, wall_s=round(self.wall_s, 2))

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def default_cmd(ckpt, python=None):
    """--vla-ckpt만 주면 SmolVLA 작업 프로세스(LeRobot 가상환경)로 시작한다."""
    here = Path(__file__).resolve().parent
    py = python or os.environ.get('LEROBOT_PY', str(Path.home() / 'waffle_mpx/.venv-lerobot/bin/python'))
    return [str(py), str(here.parent / 'trash_compare' / 'smolvla_worker.py'), str(ckpt)]


class DemoWriter:
    """스크립트 팔 동작을 20 Hz(0.05 s 간격) (손목 영상, 관절 상태, 관절 목표) 시연으로 저장한다."""

    def __init__(self, root, episode='env0-ep000', fps=20.):
        self.fps = fps                              # 한 단계 = 관절 목표 한 칸(경기장 UPD 3갱신 = 0.05 s)
        self.ep = Path(root) / episode
        self.ep.mkdir(parents=True, exist_ok=True)
        self.n = len([p for p in self.ep.iterdir() if p.is_dir()])
        self.cur = None
        self.results = []

    def start(self, skill, kind, task):
        self.n += 1
        d = self.ep / f'{self.n:02d}-{skill}-{kind}'
        (d / 'frames').mkdir(parents=True, exist_ok=True)
        self.cur = dict(dir=d, skill=skill, kind=kind, task=task, t=0, f=(d / 'steps.jsonl').open('w'))

    def step(self, rgb, state, action):
        c = self.cur
        if c is None:
            return
        Image.fromarray(np.asarray(rgb)[..., :3]).save(c['dir'] / 'frames' / f"{c['t']:03d}.jpg", quality=92)
        c['f'].write(json.dumps(dict(t=c['t'], state=[round(float(v), 5) for v in state],
                                     action=[round(float(v), 5) for v in action])) + '\n')
        c['t'] += 1

    def end(self, ok, **extra):
        """ok: 이 시연을 학습에 쓸지(집기 = 들어 올림, 넣기 = 맞는 수거함에 들어감)"""
        c = self.cur
        if c is None:
            return
        c['f'].close()
        meta = dict(task=c['task'], skill=c['skill'], kind=c['kind'], ok=bool(ok), steps=c['t'], fps=self.fps, **extra)
        (c['dir'] / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False))
        self.results.append(meta)
        (self.ep / 'result.json').write_text(json.dumps(dict(results=self.results), ensure_ascii=False, indent=1))
        self.cur = None
