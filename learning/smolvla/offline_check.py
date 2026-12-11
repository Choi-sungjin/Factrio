"""학습 시연을 그대로 넣었을 때 SmolVLA 예측이 교사 행동과 얼마나 가까운지(열린 고리 확인).
사용: .venv-lerobot/bin/python offline_check.py 체크포인트 시연폴더 [시연폴더 ...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / 'sim' / 'trash_compare'))   # Factrio 저장소 배치(smolvla_load.py)
from smolvla_load import load_policy  # noqa: E402

W, H = 384, 288
ckpt = Path(sys.argv[1])
DEV = os.environ.get('DEV', 'cuda')
policy, pre, post, _ = load_policy(ckpt, DEV)
policy.config.n_action_steps = 1
for demo in sys.argv[2:]:
    demo = Path(demo)
    meta = json.loads((demo / 'meta.json').read_text())
    steps = [json.loads(line) for line in (demo / 'steps.jsonl').read_text().splitlines()]
    policy.reset()
    pre.reset()
    post.reset()
    errs = []
    for st in steps:
        rgb = np.asarray(Image.open(demo / 'frames' / f"{st['t']:03d}.jpg").convert('RGB').resize((W, H)), np.uint8)
        obs = {'observation.images.front': torch.from_numpy(rgb.copy()).permute(2, 0, 1),
               'observation.state': torch.tensor(st['state'], dtype=torch.float32), 'task': meta['task']}
        with torch.inference_mode(), torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == 'cuda'):
            a = post(policy.select_action(pre(obs))).squeeze(0).float().numpy()
        errs.append(np.abs(a - np.asarray(st['action'])))
        if st['t'] in (0, 10, 20, 30):
            print(f"  t={st['t']:2d} 교사 {np.round(st['action'], 3).tolist()}  예측 {np.round(a, 3).tolist()}")
    e = np.mean(errs, axis=0)
    print(f"{meta['task']:<34} 평균 절대오차 관절1~4 {np.round(e[:4], 3).tolist()} rad, 그리퍼 {e[4] * 1000:.1f} mm")
