"""계획기 비교표(미션 시뮬레이터 결과). 사용: python3 planner_compare.py 출력.md 이름=실행폴더 [이름=실행폴더 ...]"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

rows = []
for spec in sys.argv[2:]:
    name, run = spec.split('=', 1)
    run = Path(run).expanduser()
    S = json.loads((run / 'summary.json').read_text())
    calls = [json.loads(x) for f in glob.glob(f'{run}/env*-ep*/decisions.jsonl') for x in open(f)]
    calls = [c for c in calls if c.get('kind') == 'plan_call']
    place = [c for c in calls if (c.get('decision') or {}).get('action') in ('pick_place', 'retry')]
    mat_ok = sum(c['decision'].get('material') == c['truth'].get(str(c['decision'].get('item_id'))) for c in place)
    lat = [c['latency_s'] for c in calls if c.get('latency_s') is not None]
    E, I = S['episodes'], S['items']
    rows.append(dict(name=name, E=E, I=I, correct=S['correct'] / I, wrong=S['wrong_bin'] / I, dropped=S['dropped'] / I,
                     failed=S['failed'], mat=mat_ok / max(1, len(place)), n_place=len(place),
                     look=S['look_again'] / E, calls=S['calls'] / E, wait=S['mean_plan_wait_s'],
                     lat=st.median(lat) if lat else 0., sim=S['mean_sim_s'], real=S['mean_real_equiv_s'],
                     cost=S.get('cost_usd', 0.), cost_ep=S.get('cost_usd', 0.) / E, invalid=S['invalid']))
L = ['| 계획기 | 회차 | 올바른 분류 | 잘못된 수거함 | 집어 넣기 판단 재질 정확도 | 다시 보기/회차 | 판단/회차 | 판단 1번 지연(중앙) | 판단 대기/회차 | 동작(시뮬)/회차 | 실물 환산/회차 | 비용 | 형식 오류 |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    L.append(f"| {r['name']} | {r['E']} | {100 * r['correct']:.1f}% | {100 * r['wrong']:.2f}% | {100 * r['mat']:.1f}% ({r['n_place']}) | "
             f"{r['look']:.2f} | {r['calls']:.1f} | {r['lat']:.2f}초 | {r['wait']:.1f}초 | {r['sim']:.0f}초 | {r['real']:.0f}초 | "
             f"{'$' + format(r['cost'], '.2f') + ' ($' + format(r['cost_ep'], '.3f') + '/회차)' if r['cost'] else '-'} | {r['invalid']} |")
L += ['', '- 올바른 분류에는 팔 결과(집기 성공·운반 중 떨어뜨림, 실측 성공률로 뽑음)가 섞여 있다. 계획기 자체의 판단 품질은 "잘못된 수거함"과 "재질 정확도"로 본다.',
      '- 실물 환산 = 동작(시뮬) + 판단 대기(로봇이 멈춰 기다림). 다시 보기 1번은 15초.']
Path(sys.argv[1]).write_text('\n'.join(L) + '\n')
print('\n'.join(L))
