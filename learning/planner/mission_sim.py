"""가벼운 미션 시뮬레이터: 계획기(상위 판단) 데이터 수집·평가용. Isaac 없이 계획기 결정만 빠르게 돌린다.

인식은 Isaac 실행과 같은 planner_layer.Perception을 쓰고, 팔 결과(집기 성공·운반 중 떨어뜨림)는 실측 성공률로 뽑는다.
시간: 집기+놓기 약 60 s, 집기 실패 약 25 s, 다시 보기 15 s(시뮬 대역), 여기에 계획기 응답 대기(벽시계)를 더한다.
기록 형식은 trash_run.py의 plan_call과 같아 train_planner.py가 그대로 읽는다.
사용:
  python3 mission_sim.py 출력폴더 --planner gpt --episodes 300 --seed 100000 --workers 8 --budget 50
  python3 mission_sim.py 출력폴더 --planner rule --episodes 300 --seed 900000
  python3 mission_sim.py 출력폴더 --planner qwen --ckpt 어댑터폴더 ... (LeRobot 가상환경 워커 사용)
"""
import argparse
import concurrent.futures as cf
import json
import threading
import time
from pathlib import Path

import numpy as np

import planner_layer as PL

ap = argparse.ArgumentParser()
ap.add_argument('out', type=Path)
ap.add_argument('--planner', choices=['rule', 'gpt', 'qwen'], required=True)
ap.add_argument('--episodes', type=int, default=100)
ap.add_argument('--seed', type=int, default=100000, help='회차 k의 난수 = seed + k (Isaac 평가 시드와 무관한 큰 수)')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--model', default='gpt-6.2-astra')
ap.add_argument('--effort', default='high')
ap.add_argument('--budget', type=float, default=50.)
ap.add_argument('--ledger', type=Path, default=Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill/api_ledger.json')
ap.add_argument('--ckpt', type=Path, default=None)
ap.add_argument('--teacher-label', action='store_true', help='qwen 실행에서 같은 입력에 교사(gpt) 판단도 받아 저장(on-policy 증류)')
ap.add_argument('--hard-p', type=float, default=.3)
ap.add_argument('--sizes', choices=['table', 'arena'], default='table', help='arena = 경기장 쓰레기 실제 크기(물체마다 높이·굵기 변화)+누운 물체')
ap.add_argument('--lying-p', type=float, default=.3, help='arena: 물체가 누워 있을 확률')
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=False)

P_PICK = {'can': .75, 'bottle': .9, 'carton': .88}      # 집기 성공(실측 근거: 교사·GPT 평가의 재질별 집기 결과)
P_DROP = {'can': .15, 'bottle': .03, 'carton': .06}     # 집은 뒤 운반 중 떨어뜨림
T_PICK_PLACE, T_PICK_FAIL, T_LOOK = 60., 25., 15.
PRICES = {'gpt-6.2-astra': {'input': 8., 'cached_input': .4, 'output': 40.}, 'gpt-6.2-sol': {'input': 2., 'cached_input': .1, 'output': 10.}}
PRICE = PRICES.get(args.model, PRICES['gpt-6.2-astra'])   # Standard (api_prices.yaml)
P_PICK_LY = {'can': .70, 'bottle': .70, 'carton': .75}    # 누운 물체 집기 성공률
lock = threading.Lock()
led_key = f'planner:{args.model}@standard/{args.effort}'
led = json.loads(args.ledger.read_text()) if args.ledger.exists() else {}
spent = [float(led.get(led_key, {}).get('spent_usd', 0.))]
spent0 = spent[0]


def cost(u):
    if not u:
        return 0.
    c = u.get('cached_input_tokens') or 0
    return (((u.get('input_tokens') or 0) - c) * PRICE['input'] + c * PRICE['cached_input'] + (u.get('output_tokens') or 0) * PRICE['output']) / 1e6


def save_ledger():
    with lock:
        L = json.loads(args.ledger.read_text()) if args.ledger.exists() else {}
        e = L.setdefault(led_key, dict(spent_usd=0., budget_usd=args.budget, runs={}))
        e['runs'][str(args.out)] = round(spent[0] - spent0, 6)
        e['spent_usd'] = round(sum(e['runs'].values()), 6)
        e['budget_usd'] = args.budget
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        args.ledger.write_text(json.dumps(L, indent=2))


gpt = PL.GptPlanner(args.model, args.effort, args.out / 'planner_usage.jsonl', system=PL.SYSTEM_ARENA if args.sizes == 'arena' else None) \
    if (args.planner == 'gpt' or args.teacher_label) else None
qwen = None
if args.planner == 'qwen':
    import qwen_planner
    qwen = qwen_planner.Client(args.ckpt)


def call_gpt(inp):
    if spent[0] >= args.budget:
        return dict(status='budget', action=None, latency=0.)
    o = gpt(inp)
    o['cost'] = cost(o.get('usage'))
    with lock:
        spent[0] += o['cost']
    return o


def plan(inp):
    if args.planner == 'rule':
        t0 = time.monotonic()
        return dict(status='ok', action=PL.rule_planner(inp), latency=time.monotonic() - t0)
    if args.planner == 'gpt':
        return call_gpt(inp)
    return qwen(inp)


def episode(k):
    rng = np.random.default_rng(args.seed + k)
    # 배치: Isaac과 같은 범위(받침 x 240~255 mm, 슬롯 y -35/25/85 mm ± 4 mm, 재질 순서 무작위)
    kinds = list(rng.permutation(PL.KINDS))
    xy = {kk: (rng.uniform(240, 255), [-35, 25, 85][s] + rng.uniform(-4, 4)) for s, kk in enumerate(kinds)}
    sizes = None
    if args.sizes == 'arena':
        import brain_io as BIO
        srng = np.random.default_rng(args.seed + k + 555)
        sizes = {kk: (BIO.NOMINAL_MM[kk][0] * srng.uniform(*BIO.SCALE_RANGE[kk][0]), BIO.NOMINAL_MM[kk][1] * srng.uniform(*BIO.SCALE_RANGE[kk][1]))
                 for kk in xy}
    lying = {kk: bool(srng.random() < args.lying_p) for kk in xy} if args.sizes == 'arena' else None
    per = PL.Perception(xy, rng, hard_p=args.hard_p, sizes=sizes, lying=lying)
    d = args.out / f'env00-ep{k:04d}'
    d.mkdir()
    remaining, close_ids, history, tries = set(per.items), set(), [], {}
    t_sim = t_wait = 0.
    res = dict(episode=k, correct=0, wrong_bin=0, dropped=0, failed=0, look_again=0, calls=0, invalid=0, skips=0)
    rows = []
    for n_dec in range(16):
        if not remaining:
            break
        inp = PL.planner_input('Sort the three kinds of trash', per.scene(remaining, close_ids), history)
        out = plan(inp)
        if out.get('status') == 'budget':
            res['budget_stop'] = True
            break
        res['calls'] += 1
        t_wait += out.get('latency') or 0.
        dec = out.get('action') or {}
        row = dict(kind='plan_call', planner=args.planner, step=n_dec, input=inp, decision=dec, status=out.get('status'),
                   error=out.get('error'), rationale=dec.get('rationale'), reasoning_summary=out.get('reasoning_summary', ''),
                   latency_s=out.get('latency'), usage=out.get('usage'), cost_usd=out.get('cost'),
                   truth={str(n): it['kind'] for n, it in per.items.items()}, env=0, episode=k)
        if args.teacher_label and args.planner != 'gpt':
            t = call_gpt(inp)
            row['teacher'] = t.get('action')
            row['teacher_cost_usd'] = t.get('cost')
        rows.append(row)
        act, n = dec.get('action'), dec.get('item_id')
        if act == 'finish':
            break
        if n not in remaining or act not in ('pick_place', 'look_again', 'retry', 'skip'):
            res['invalid'] += 1
            history.append(dict(event='invalid_decision', detail=f'{act} {n}'))
            continue
        if act == 'look_again':
            res['look_again'] += 1
            t_sim += T_LOOK
            close_ids.add(n)
            history.append(dict(event='looked_again', item_id=n))
            continue
        if act == 'skip':
            res['skips'] += 1
            remaining.discard(n)
            history.append(dict(event='skipped', item_id=n))
            continue
        kind = per.items[n]['kind']
        tag = dec.get('bin_tag') if dec.get('bin_tag') in (1, 2, 3) else PL.TAG.get(dec.get('material'), 0)
        tries[n] = tries.get(n, 0) + 1
        ly = per.items[n].get('lying')
        if ly and kind == 'bottle':          # 누운 페트병은 수거함보다 길어 못 넣음(집었다가 내려놓음)
            t_sim += T_PICK_FAIL
            res['impossible'] = res.get('impossible', 0) + 1
            history.append(dict(event='cannot_place', item_id=n, reason='lying bottle is longer than the bin is deep'))
            if tries[n] >= 2:
                remaining.discard(n)
            continue
        if rng.random() > (P_PICK_LY if ly else P_PICK)[kind]:
            t_sim += T_PICK_FAIL
            history.append(dict(event='pick_failed', item_id=n, tries=tries[n]))
            if tries[n] >= 3:
                remaining.discard(n)
                res['failed'] += 1
            continue
        t_sim += T_PICK_PLACE
        dropped = bool(rng.random() < P_DROP[kind])
        remaining.discard(n)
        history.append(dict(event='placed', item_id=n, bin_tag=tag, dropped_before_bin=dropped))
        if dropped:
            res['dropped'] += 1
        elif tag == PL.TAG[kind]:
            res['correct'] += 1
        else:
            res['wrong_bin'] += 1
    res.update(sim_s=t_sim, plan_wait_s=t_wait, real_equiv_s=t_sim + t_wait)
    with open(d / 'decisions.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    (d / 'result.json').write_text(json.dumps(res))
    return res


t0 = time.monotonic()
results = []
with cf.ThreadPoolExecutor(max_workers=args.workers if (args.planner == 'gpt' or args.teacher_label) else 1) as ex:   # qwen 호출은 잠금으로 줄 세움
    futs = [ex.submit(episode, k) for k in range(args.episodes)]
    for j, f in enumerate(cf.as_completed(futs)):
        results.append(f.result())
        if (j + 1) % 10 == 0 or j + 1 == len(futs):
            c = sum(r['correct'] for r in results)
            print(f'PROGRESS {j + 1}/{len(futs)} ({100 * (j + 1) / len(futs):.0f}%) 올바른 분류 {c}/{3 * len(results)} '
                  f'다시 보기 {sum(r["look_again"] for r in results)} 비용 ${spent[0] - spent0:.2f} 경과 {time.monotonic() - t0:.0f}s', flush=True)
            if gpt:
                save_ledger()
if gpt:
    save_ledger()
R = results
summary = dict(planner=args.planner, model=args.model if args.planner == 'gpt' else str(args.ckpt), effort=args.effort,
               episodes=len(R), items=3 * len(R), correct=sum(r['correct'] for r in R), wrong_bin=sum(r['wrong_bin'] for r in R),
               dropped=sum(r['dropped'] for r in R), failed=sum(r['failed'] for r in R), look_again=sum(r['look_again'] for r in R),
               invalid=sum(r['invalid'] for r in R), calls=sum(r['calls'] for r in R),
               mean_plan_wait_s=float(np.mean([r['plan_wait_s'] for r in R])), mean_sim_s=float(np.mean([r['sim_s'] for r in R])),
               mean_real_equiv_s=float(np.mean([r['real_equiv_s'] for r in R])), cost_usd=spent[0] - spent0,
               budget_stop=any(r.get('budget_stop') for r in R), wall_s=time.monotonic() - t0)
(args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
print('RESULT', json.dumps(summary, ensure_ascii=False))
if qwen:
    qwen.close()
