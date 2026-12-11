"""모델별 진행률과 응답 지연 (터미널용).
사용: watch -t -n 15 python3 latency_status.py 실행폴더 [방당 회차 수=3] [장부 파일]

진행률 = 처리한 쓰레기 / 계획한 쓰레기(방 수 × 회차 × 회차당 쓰레기 수). 집기까지 끝난 쓰레기는 0.5개로 센다.
응답 대기 = 그 모델 자기 호출의 지연 합(다른 모델을 함께 기다린 동기화 시간은 넣지 않음).
같은 진행 지점 비교: 두 모델이 똑같이 k개를 처리했을 때까지 각자 기다린 누적 시간.
"""
import glob
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

RUN = Path(sys.argv[1]).expanduser()
EPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
LEDGER = Path(sys.argv[3]).expanduser() if len(sys.argv) > 3 else Path.home() / 'waffle_mpx/learning_runs/trash-compare/latency-exp/api_ledger.json'
BUDGET = 10.0


def events():
    out = {}
    for f in sorted(glob.glob(f'{RUN}/env*-ep*/decisions.jsonl')):
        env, ep = map(int, re.findall(r'env(\d+)-ep(\d+)', f)[0])
        rows = []
        for line in open(f):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        out[(env, ep)] = rows
    return out


def bar(frac, width=30):
    n = int(min(1, frac) * width)
    return '[' + '#' * n + '.' * (width - n) + ']'


def mmss(s):
    return f'{int(s // 60):d}분 {int(s % 60):02d}초' if s >= 60 else f'{s:.0f}초'


def main():
    ev = events()
    arms = {}
    for (env, ep), rows in ev.items():
        start = next((r for r in rows if r['kind'] == 'episode_start'), None)
        if not start:
            continue
        a = arms.setdefault(start.get('arm') or '?', dict(label=start.get('label') or start.get('arm'), rooms=set(), eps={},
                                                          per_ep=len((start.get('layout') or {}).get('order') or [0, 0, 0])))
        a['rooms'].add(env)
        a['eps'][(env, ep)] = rows
    log = RUN.parent / f'{RUN.name}.log'
    logtxt = log.read_text(errors='ignore') if log.exists() else ''
    stopped = set(int(x) for x in re.findall(r'BUDGET_STOP env(\d+)', logtxt))
    led = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    now = time.time()
    t_first = min((r['t_wall'] for rows in ev.values() for r in rows), default=now)
    print(f'쓰레기 분리수거 · 모델별 응답 지연 비교   {time.strftime("%H:%M:%S")} 갱신 · 시작 후 {mmss(now - t_first)}')
    print(f'실행 폴더 {RUN}')
    if not arms:
        print('\n  아직 시작한 회차가 없습니다(장면 준비 중).')
    print()
    stats = {}
    for key, a in sorted(arms.items(), key=lambda kv: min(kv[1]['rooms'])):
        planned = len(a['rooms']) * EPS * a['per_ep']          # --items로 줄인 회차도 맞게
        done = ok = 0
        part = 0.
        calls, lat, cost, comp = 0, [], 0., []   # comp: (t_wall, 누적 대기) — 쓰레기 하나 끝날 때마다
        sim = 0.
        allcalls = []
        for (env, ep), rows in sorted(a['eps'].items()):
            t0 = next(r['t_sim'] for r in rows if r['kind'] == 'episode_start')
            sim += rows[-1]['t_sim'] - t0
            last_item = -1
            for k, r in enumerate(rows):
                if r['kind'] == 'gpt_call':
                    calls += 1
                    if r.get('latency_s') is not None:
                        lat.append(r['latency_s'])
                        allcalls.append((r['t_wall'], r['latency_s']))
                    cost += r.get('cost_usd') or 0.
                elif r['kind'] == 'item_result':
                    done += 1
                    ok += bool(r.get('success'))
                    comp.append(r['t_wall'])
                    last_item = k
            tail = rows[last_item + 1:]
            finished = (RUN / f'env{env:02d}-ep{ep:02d}' / 'result.json').exists()
            if not finished and any(r['kind'] == 'gpt_call' and r['instruction'].startswith('put') for r in tail):
                part += .5
        allcalls.sort()
        cum, j, waits_at = 0., 0, []
        for t in sorted(comp):
            while j < len(allcalls) and allcalls[j][0] <= t:
                cum += allcalls[j][1]
                j += 1
            waits_at.append(cum)
        wait = sum(lat)
        frac = (done + part) / planned if planned else 0.
        m_, eff_ = key.rsplit('/', 1) if '/' in key else (key, '')
        ent = led.get(f"{m_ if '@' in m_ else m_ + '@standard'}/{eff_}") or {}
        # 장부는 주기적으로 저장되므로: (다른 실행분) + 이번 실행의 실시간 비용
        spent = (ent.get('spent_usd', 0.) - (ent.get('runs') or {}).get(str(RUN.resolve()), 0.)) + cost if ent else None
        state = '예산 정지' if a['rooms'] & stopped and not any(not (RUN / f'env{e:02d}-ep{p:02d}' / 'result.json').exists()
                                                               for (e, p) in a['eps']) else ''
        if done >= planned:
            state = '완료'
        stats[key] = dict(waits_at=waits_at, done=done, wait=wait, lat=lat, label=a['label'])
        p90 = sorted(lat)[int(.9 * (len(lat) - 1))] if lat else 0.
        print(f"  {a['label']}   방 {sorted(a['rooms'])}  {state}")
        print(f"    진행률 {100 * frac:5.1f}% {bar(frac)}  쓰레기 {done}/{planned} (성공 {ok})")
        print(f"    호출 {calls}번 · 지연 평균 {st.mean(lat) if lat else 0:5.1f}s · 중앙 {st.median(lat) if lat else 0:5.1f}s"
              f" · 90% {p90:5.1f}s · 최대 {max(lat) if lat else 0:5.1f}s")
        print(f"    누적 응답 대기 {mmss(wait)} · 동작(시뮬) {mmss(sim)} → 실물 환산 {mmss(sim + wait)}"
              f" (대기 비중 {100 * wait / max(1e-9, sim + wait):4.1f}%)")
        print(f"    비용 이번 실행 ${cost:.2f} · 장부 누적 ${spent if spent is not None else cost:.2f} / ${BUDGET:.0f}"
              + (f" · 쓰레기 1개당 대기 {mmss(waits_at[-1] / done)}" if done else ''))
        print()
    if len(stats) >= 2:
        ks = list(stats)
        k = min(stats[x]['done'] for x in ks)
        print('  같은 진행 지점에서 누적 응답 대기')
        if k == 0:
            print('    아직 두 모델 모두 끝낸 쓰레기가 없습니다.')
        else:
            pts = sorted({max(1, round(k * f)) for f in (.25, .5, .75, 1.)})
            head = '    처리한 쓰레기 ' + ''.join(f'{p:>10}개' for p in pts)
            print(head)
            for x in ks:
                print(f"    {stats[x]['label'][:22]:<22}" + ''.join(f'{stats[x]["waits_at"][p - 1] / 60:>9.1f}분' for p in pts))
            a_, b_ = (stats[x]['waits_at'][k - 1] for x in ks[:2])
            fast, slow = (ks[0], ks[1]) if a_ <= b_ else (ks[1], ks[0])
            d = abs(a_ - b_)
            r = max(a_, b_) / max(1e-9, min(a_, b_))
            print(f"    → 쓰레기 {k}개까지 {stats[slow]['label']}이(가) {mmss(d)} 더 기다림 (×{r:.1f})")


if __name__ == '__main__':
    main()
