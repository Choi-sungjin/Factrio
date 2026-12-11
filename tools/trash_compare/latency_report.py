"""모델별 응답 지연 비교 보고서: LATENCY.md + 그래프 2장 + latency_results.json.
사용: python latency_report.py 실행폴더 [출력폴더]   (matplotlib 필요: Isaac 가상환경 python)

- 응답 대기 = 자기 호출 지연 합(다른 모델 응답을 함께 기다린 동기화 시간 제외). 실물 환산 = 시뮬 + 응답 대기.
- 같은 진행 지점: 두 모델이 같은 수(k개)의 쓰레기를 처리했을 때까지 각자의 누적 대기.
- 같은 일 짝짓기: 같은 배치(방 i와 방 i+N/2는 같은 난수), 같은 회차, 같은 쓰레기, 같은 단계(집기/놓기).
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

RUN = Path(sys.argv[1]).expanduser().resolve()
OUT = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else RUN / 'report'
OUT.mkdir(parents=True, exist_ok=True)
for f in ('/usr/share/fonts/truetype/nanum/NanumSquareR.ttf', '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False
KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
SK = {'pick': '집기', 'place': '놓기'}
COLORS = ['#2a6fdb', '#d9822b', '#3a9a5b', '#a23b72']


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * (len(v) - 1) + .5))] if v else None


def f1(v, d=1):
    return '-' if v is None else f'{v:.{d}f}'


eps = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f'{RUN}/env*-ep*/result.json'))]
summary = json.loads((RUN / 'summary.json').read_text()) if (RUN / 'summary.json').exists() else {}
arm_info = {a['arm']: a for a in summary.get('arms', [])}
arms = []
for e in eps:
    if e['arm'] not in arms:
        arms.append(e['arm'])
label = {a: (arm_info.get(a, {}).get('label') or a) for a in arms}

# 호출 단위 기록(시간순): decisions.jsonl
calls = {a: [] for a in arms}
items_done = {a: [] for a in arms}
for e in eps:
    rows = [json.loads(x) for x in open(RUN / f"env{e['env']:02d}-ep{e['episode']:02d}" / 'decisions.jsonl')]
    for r in rows:
        if r['kind'] == 'gpt_call' and r.get('latency_s') is not None:
            calls[e['arm']].append(dict(t=r['t_wall'], lat=r['latency_s'], usage=r.get('usage') or {}, status=r.get('status'),
                                        instr=r['instruction']))
        elif r['kind'] == 'item_result':
            items_done[e['arm']].append(r['t_wall'])
for a in arms:
    calls[a].sort(key=lambda c: c['t'])
    items_done[a].sort()


def waits_at(a):
    cum, j, out = 0., 0, []
    cs = calls[a]
    for t in items_done[a]:
        while j < len(cs) and cs[j]['t'] <= t:
            cum += cs[j]['lat']
            j += 1
        out.append(cum)
    return out


rows_sum = []
for a in arms:
    E = [e for e in eps if e['arm'] == a and not e.get('budget_cut')]
    its = [r for e in E for r in e['results']]
    lat = [c['lat'] for c in calls[a]]
    us = [c['usage'] for c in calls[a] if c['usage']]
    rows_sum.append(dict(
        arm=a, label=label[a], episodes=len(E), budget_cut=sum(bool(e.get('budget_cut')) for e in eps if e['arm'] == a),
        items=len(its), success=sum(r['success'] for r in its), calls=len(lat),
        lat_mean=st.mean(lat) if lat else None, lat_median=st.median(lat) if lat else None, lat_p90=q(lat, .9),
        lat_max=max(lat) if lat else None, lat_min=min(lat) if lat else None,
        errors=sum(c['status'] != 'ok' for c in calls[a]),
        ep_sim=st.mean([e['sim_s'] for e in E]) if E else None, ep_wait=st.mean([e['infer_wall_s'] for e in E]) if E else None,
        ep_real=st.mean([e['real_equiv_s'] for e in E]) if E else None,
        ep_sync=st.mean([e.get('sync_wall_s', 0.) for e in E]) if E else None,
        calls_per_ep=st.mean([e['api_calls'] for e in E]) if E else None,
        cost=sum(e['api_cost_usd'] for e in eps if e['arm'] == a),
        tok_in=st.mean([u.get('input_tokens') or 0 for u in us]) if us else None,
        tok_out=st.mean([u.get('output_tokens') or 0 for u in us]) if us else None,
        tok_think=st.mean([u.get('reasoning_tokens') or 0 for u in us]) if us else None))
for r in rows_sum:
    r['wait_share'] = r['ep_wait'] / r['ep_real'] if r['ep_real'] else None
    r['cost_per_success'] = r['cost'] / r['success'] if r['success'] else None

# 같은 일 짝짓기
tasks = {}
for e in eps:
    if e.get('budget_cut'):
        continue
    for s in e['skills']:
        tasks.setdefault((e['layout_room'], e['episode'], s['kind'], s['skill']), {})[e['arm']] = s
    for r in e['results']:
        tasks.setdefault((e['layout_room'], e['episode'], r['kind'], 'result'), {})[e['arm']] = r
pairs = []
if len(arms) >= 2:
    A0, A1 = arms[:2]
    for key, v in sorted(tasks.items()):
        if key[3] == 'result' or A0 not in v or A1 not in v:
            continue
        res = tasks.get((key[0], key[1], key[2], 'result'), {})
        pairs.append(dict(room=key[0], ep=key[1], kind=key[2], skill=key[3],
                          w0=v[A0]['infer_wall_s'], c0=v[A0]['calls'], s0=v[A0]['sim_s'], ok0=res.get(A0, {}).get('success'),
                          w1=v[A1]['infer_wall_s'], c1=v[A1]['calls'], s1=v[A1]['sim_s'], ok1=res.get(A1, {}).get('success')))

# ---- 그래프 1: 진행에 따른 누적 대기
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for k, a in enumerate(arms):
    w = waits_at(a)
    ax[0].step(range(1, len(w) + 1), [x / 60 for x in w], where='post', color=COLORS[k], lw=2, label=label[a])
    ts = [c['t'] - calls[a][0]['t'] for c in calls[a]] if calls[a] else []
    ax[1].scatter([t / 60 for t in ts], [c['lat'] for c in calls[a]], s=9, alpha=.55, color=COLORS[k], label=label[a])
ax[0].set_xlabel('처리한 쓰레기 수')
ax[0].set_ylabel('누적 응답 대기 (분)')
ax[0].set_title('진행에 따른 누적 응답 대기')
ax[0].grid(alpha=.3)
ax[0].legend()
ax[1].set_xlabel('실행 시작 후 (분)')
ax[1].set_ylabel('호출 1번 지연 (초)')
ax[1].set_title('시간에 따른 호출 지연')
ax[1].grid(alpha=.3)
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / 'latency_progress.png', dpi=130)

# ---- 그래프 2: 같은 일의 응답 대기(짝)
if pairs:
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for sk, mk in (('pick', 'o'), ('place', 's')):
        P = [p for p in pairs if p['skill'] == sk]
        ax.scatter([p['w0'] for p in P], [p['w1'] for p in P], marker=mk, alpha=.7, label=SK[sk])
    m = max(max(p['w0'] for p in pairs), max(p['w1'] for p in pairs)) * 1.05
    ax.plot([0, m], [0, m], 'k--', lw=1, alpha=.5, label='같음')
    ax.set_xlabel(f'{label[arms[0]]} 응답 대기 (초)')
    ax.set_ylabel(f'{label[arms[1]]} 응답 대기 (초)')
    ax.set_title('같은 일(같은 배치·쓰레기·단계)의 응답 대기')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'latency_pairs.png', dpi=130)

# ---- 보고서
L = ['# 응답 지연 비교: ' + ' vs '.join(label[a] for a in arms), '',
     f'- 실행 폴더 `{RUN}`. 같은 배치(시드 {summary.get("seed", "-")})를 두 모델이 같은 시간대에 함께 수행(방을 나눠 맡음).',
     '- 응답 대기 = 자기 호출 지연 합(요청~응답, 재시도 포함). 다른 모델 응답을 함께 기다린 동기화 시간은 넣지 않음.',
     '- 실물 환산 = 시뮬(동작) + 응답 대기. 예산으로 중간에 끊긴 회차는 평균·짝짓기에서 뺌.', '',
     '## 조건별 요약', '',
     '| 조건 | 회차 | 쓰레기 성공 | 호출 | 지연 평균 | 중앙 | 90% | 최대 | 회차당 호출 | 회차 평균 시뮬 s | 응답 대기 s | 실물 환산 s | 대기 비중 | 호출당 토큰 입력/출력(사고) | 비용 | 성공 1개당 |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows_sum:
    L.append(f"| {r['label']} | {r['episodes']}{' (+예산 끊김 ' + str(r['budget_cut']) + ')' if r['budget_cut'] else ''} | "
             f"{r['success']}/{r['items']} | {r['calls']} | {f1(r['lat_mean'], 2)}s | {f1(r['lat_median'], 2)}s | {f1(r['lat_p90'], 2)}s | "
             f"{f1(r['lat_max'])}s | {f1(r['calls_per_ep'])} | {f1(r['ep_sim'])} | {f1(r['ep_wait'])} | {f1(r['ep_real'])} | "
             f"{f1(100 * r['wait_share'] if r['wait_share'] is not None else None, 0)}% | "
             f"{f1(r['tok_in'], 0)}/{f1(r['tok_out'], 0)}({f1(r['tok_think'], 0)}) | ${r['cost']:.2f} | "
             f"{'$' + f1(r['cost_per_success'], 2) if r['cost_per_success'] else '-'} |")
if len(arms) >= 2:
    W = {a: waits_at(a) for a in arms}
    k = min(len(W[a]) for a in arms)
    if k:
        pts = sorted({max(1, round(k * f)) for f in (.25, .5, .75, 1.)})
        L += ['', '## 진행에 따른 누적 응답 대기 (같은 진행 지점)', '',
              '| 처리한 쓰레기 | ' + ' | '.join(label[a] for a in arms) + ' | 차이 | 배율 |', '|---|' + '---|' * (len(arms) + 2)]
        for p in pts:
            w = [W[a][p - 1] for a in arms]
            L.append(f'| {p}개 | ' + ' | '.join(f'{x / 60:.1f}분' for x in w)
                     + f' | {abs(w[1] - w[0]) / 60:.1f}분 | ×{max(w) / max(1e-9, min(w)):.1f} |')
    if pairs:
        d = [p['w1'] - p['w0'] for p in pairs]
        L += ['', f'## 같은 일끼리 비교 ({len(pairs)}쌍: 같은 배치·회차·쓰레기·단계)', '',
              f"- 응답 대기 차이({label[arms[1]]} − {label[arms[0]]}): 평균 {st.mean(d):.1f}s, 중앙 {st.median(d):.1f}s, "
              f"{label[arms[1]]}가 더 오래 기다린 쌍 {sum(x > 0 for x in d)}/{len(d)}",
              f"- 호출 수: {label[arms[0]]} 평균 {st.mean(p['c0'] for p in pairs):.1f}번, {label[arms[1]]} 평균 {st.mean(p['c1'] for p in pairs):.1f}번", '',
              f"| 배치방 | 회차 | 쓰레기 | 단계 | {label[arms[0]]} 대기 s (호출) | {label[arms[1]]} 대기 s (호출) | 차이 s | 성공 |",
              '|---|---|---|---|---|---|---|---|']
        for p in pairs:
            L.append(f"| {p['room']} | {p['ep'] + 1} | {KO[p['kind']]} | {SK[p['skill']]} | {p['w0']:.1f} ({p['c0']}) | "
                     f"{p['w1']:.1f} ({p['c1']}) | {p['w1'] - p['w0']:+.1f} | "
                     f"{'○' if p['ok0'] else '×'} / {'○' if p['ok1'] else '×'} |")
L += ['', '## 그래프', '', '![진행에 따른 누적 대기와 시간에 따른 지연](latency_progress.png)', '']
if pairs:
    L += ['![같은 일의 응답 대기](latency_pairs.png)', '']
pv = sorted((RUN / 'pairs').glob('*.mp4')) if (RUN / 'pairs').exists() else []
if pv:
    L += ['## 나란히 보기 영상 (위: ' + label[arms[0]] + ', 아래: ' + label[arms[1]] + ', 실물 환산 2배속)', '']
    L += [f'- `{p}`' for p in pv]
(OUT / 'LATENCY.md').write_text('\n'.join(L) + '\n')
(OUT / 'latency_results.json').write_text(json.dumps(dict(summary=rows_sum, pairs=pairs), indent=2, ensure_ascii=False))
print('\n'.join(L))
