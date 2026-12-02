"""GPT 조건마다 실제 호출 1번: 응답 형식·지연·토큰·비용 확인. 비용은 조건별 장부에 더한다.
사용: python3 gpt_probe.py 시작영상.jpg 출력폴더
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpt_policy  # noqa: E402

img_path, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
prices = yaml.safe_load((Path(__file__).resolve().parent / 'api_prices.yaml').read_text())['models']
ledger_path = Path.home() / 'waffle_mpx/learning_runs/trash-compare/api_ledger.json'
rgb = np.asarray(Image.open(img_path).convert('RGB'))
obs = dict(image=rgb, instruction='pick up the can', step=0, max_steps=20, pad_mm=[190.0, 0.0, 210.0],
           pitch_rad=0.8, gripper_gap_mm=46.0, history=[], skill='pick', kind='can')
for model, effort, tier in [('gpt-6.2-astra', 'low', None), ('gpt-6.2-sol', 'low', 'ultrafast')]:
    c = gpt_policy.Client(model, effort, out / 'api_usage.jsonl', service_tier=tier)
    r = c(obs)
    key = f'{model}@{tier}' if tier else model
    p = prices[key]
    u = r.get('usage') or {}
    cost = None
    if u.get('input_tokens') is not None:
        cached = u.get('cached_input_tokens') or 0
        cost = ((u['input_tokens'] - cached) * p['input'] + cached * p['cached_input'] + u['output_tokens'] * p['output']) / 1e6
        cond = f"{model}@{tier or 'standard'}/{effort}"
        led = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        e = led.setdefault(cond, dict(spent_usd=0., budget_usd=10.0, runs={}))
        e['spent_usd'] = round(e['spent_usd'] + cost, 6)
        e['runs'][f'probe:{out}'] = round(e['runs'].get(f'probe:{out}', 0.) + cost, 6)
        ledger_path.write_text(json.dumps(led, indent=2))
    print(json.dumps(dict(condition=key, effort=effort, status=r['status'], latency_s=round(r['latency'], 2),
                          usage=u, cost_usd=round(cost, 5) if cost is not None else None,
                          tier_returned=r.get('service_tier_returned'), model_returned=r.get('model_returned'),
                          action=r.get('action'), error=r.get('error')), ensure_ascii=False))
