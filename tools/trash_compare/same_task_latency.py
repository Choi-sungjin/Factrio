"""같은 일(같은 배치·같은 쓰레기)을 여러 모델이 했을 때 호출 지연 비교표.
사용: python3 same_task_latency.py 쓰레기종류 실행폴더:방번호 [실행폴더:방번호 ...]
예:   python3 same_task_latency.py bottle latency-sol-vs-neon:0 latency-sol-vs-neon:3 latency-hydrogen-carbon-bottle:0 ...
단가는 api_prices.yaml, 호출 기록은 각 실행의 api_usage.jsonl(방 번호로 거른다).
"""
import json
import statistics as st
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BASE = Path.home() / 'waffle_mpx/learning_runs/trash-compare'
NAMES = {'can': 'can', 'bottle': 'plastic bottle', 'carton': 'paper carton'}
KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
_PRICES = HERE / 'api_prices.yaml'
if not _PRICES.exists():                                     # Factrio 저장소 배치(tools/ ↔ sim/trash_compare)
    _PRICES = HERE.parents[1] / 'sim' / 'trash_compare' / 'api_prices.yaml'
prices = yaml.safe_load(_PRICES.read_text())['models']
kind = sys.argv[1]
rows = []
for spec in sys.argv[2:]:
    run, env = spec.rsplit(':', 1)
    env = int(env)
    R = BASE / run
    calls = [json.loads(x) for x in open(R / 'api_usage.jsonl')]
    calls = [c for c in calls if c.get('env') == env and NAMES[kind] in c['instruction'] and c.get('episode', 0) == 0]
    ev = [json.loads(x) for x in open(R / f'env{env:02d}-ep00' / 'decisions.jsonl')]
    res = next((e for e in ev if e['kind'] == 'item_result' and e['item'] == kind), None)
    m = calls[0]['model']
    tier = calls[0].get('tier')
    p = prices.get(f'{m}@{tier}' if tier else m) or prices[m]
    cost = 0.
    for c in calls:
        u = c.get('usage') or {}
        ca = u.get('cached_input_tokens') or 0
        cost += (((u.get('input_tokens') or 0) - ca) * p['input'] + ca * p['cached_input'] + (u.get('output_tokens') or 0) * p['output']) / 1e6
    lat = [c['latency'] for c in calls]
    pick = [c['latency'] for c in calls if c['instruction'].startswith('pick')]
    place = [c['latency'] for c in calls if c['instruction'].startswith('put')]
    rows.append(dict(model=f"{m}{' ' + tier if tier else ''} ({calls[0]['effort']})", n=len(lat), mean=st.mean(lat), median=st.median(lat),
                     p90=sorted(lat)[int(.9 * (len(lat) - 1))], mn=min(lat), mx=max(lat), wait=sum(lat),
                     pick=(len(pick), sum(pick)), place=(len(place), sum(place)),
                     think=st.mean([(c.get('usage') or {}).get('reasoning_tokens') or 0 for c in calls]),
                     out=st.mean([(c.get('usage') or {}).get('output_tokens') or 0 for c in calls]),
                     errors=sum(c['status'] != 'ok' for c in calls), cost=cost,
                     ok=None if res is None else res.get('success'), sim=None if res is None else res.get('item_sim_s'),
                     src=f'{run} 방{env}'))
rows.sort(key=lambda r: r['mean'])
print(f'## 같은 일: 배치방 0의 {KO[kind]} 집기 + 놓기 (추론 low)\n')
print('| 모델 | 호출 지연 평균 | 중앙 | 90% | 최소~최대 | 호출 수 (집기+놓기) | 응답 대기 합 | 동작(시뮬) | 실물 환산 | 사고 토큰/호출 | 성공 | 비용 |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in rows:
    real = None if r['sim'] is None else r['sim'] + r['wait']
    sim_txt = '-' if r['sim'] is None else f"{r['sim']:.0f}s"
    print(f"| {r['model']} | **{r['mean']:.1f}s** | {r['median']:.1f}s | {r['p90']:.1f}s | {r['mn']:.1f}~{r['mx']:.1f}s | "
          f"{r['n']} ({r['pick'][0]}+{r['place'][0]}) | {r['wait']:.0f}s | {sim_txt} | "
          f"{'-' if real is None else f'{real:.0f}s'} | {r['think']:.0f} | {'-' if r['ok'] is None else ('○' if r['ok'] else '×')} | "
          f"${r['cost']:.3f} |")
print('\n출처: ' + ', '.join(f"{r['model']} = {r['src']}" for r in rows))
print('동작(시뮬) = 그 쓰레기 하나의 집기·주행·태그·놓기 전체 시뮬 시간(주행 포함). 실물 환산 = 동작 + 응답 대기.')
