"""조건별 결과 비교표. 사용: python3 compare.py 이름=실행폴더 [이름=실행폴더 ...]  (실행폴더 여러 개는 쉼표로)

쓰레기 단위 성공률, 회차 전체 성공, 회차 평균 시간(시뮬 / 추론 대기 / 실물 환산), 하위 작업별 시간,
GPT는 호출 수·추정 비용·성공 1개당 비용, 실패 단계 분류를 낸다. 결과를 표준 출력과 compare.json에 쓴다.
"""
import collections
import glob
import json
import sys
from pathlib import Path


def stage(r):
    if r['success']:
        return 'success'
    if r.get('error'):
        return 'nav_or_tag'
    if not r.get('picked'):
        return 'pick_fail'
    if not r.get('held_before_place'):
        return 'dropped'
    return 'place_fail'


def load(dirs):
    eps = []
    for d in dirs:
        for f in sorted(glob.glob(f'{d}/env*-ep*/result.json')):
            eps.append(json.loads(Path(f).read_text()))
    return eps


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(name, dirs):
    eps = load(dirs)
    items = [r for e in eps for r in e['results']]
    n_ok = sum(r['success'] for r in items)
    skills = [s for e in eps for s in e['skills']]
    calls = [a for s in skills for a in s.get('api', [])]
    cost = sum(a['cost'] for a in calls if a.get('cost') is not None)
    lat = [a['latency'] for a in calls if a.get('latency') is not None]
    out = dict(
        condition=name, runs=dirs, episodes=len(eps), items=len(items), item_success=n_ok,
        item_success_rate=n_ok / len(items) if items else None,
        episode_all_success=sum(e['all_success'] for e in eps),
        per_kind={k: f"{sum(r['success'] for r in items if r['kind'] == k)}/{sum(r['kind'] == k for r in items)}"
                  for k in ('can', 'bottle', 'carton')},
        failure_stages=dict(collections.Counter(stage(r) for r in items)),
        mean_episode_sim_s=mean([e['sim_s'] for e in eps]),
        mean_episode_infer_wall_s=mean([e['infer_wall_s'] for e in eps]),
        mean_episode_real_equiv_s=mean([e['real_equiv_s'] for e in eps]),
        mean_pick_sim_s=mean([s['sim_s'] for s in skills if s['skill'] == 'pick']),
        mean_place_sim_s=mean([s['sim_s'] for s in skills if s['skill'] == 'place']),
        mean_pick_infer_s=mean([s['infer_wall_s'] for s in skills if s['skill'] == 'pick']),
        mean_place_infer_s=mean([s['infer_wall_s'] for s in skills if s['skill'] == 'place']),
        api_calls=len(calls), api_cost_usd=cost if calls else 0.,
        api_cost_per_item_success_usd=(cost / n_ok if n_ok else None) if calls else None,
        api_mean_latency_s=mean(lat),
    )
    return out


def fmt(v, d=1):
    return '-' if v is None else (f'{v:.{d}f}' if isinstance(v, float) else str(v))


def main():
    rows = []
    for arg in sys.argv[1:]:
        name, paths = arg.split('=', 1)
        rows.append(summarize(name, paths.split(',')))
    head = ['조건', '쓰레기 성공', '회차 전부', '시뮬 s', '추론대기 s', '실물환산 s', '집기 s', '놓기 s', 'API 호출', 'API $', '성공1개당 $']
    print(' | '.join(head))
    for r in rows:
        print(' | '.join([r['condition'], f"{r['item_success']}/{r['items']} ({fmt(100 * (r['item_success_rate'] or 0), 0)}%)",
                          f"{r['episode_all_success']}/{r['episodes']}", fmt(r['mean_episode_sim_s']),
                          fmt(r['mean_episode_infer_wall_s']), fmt(r['mean_episode_real_equiv_s']),
                          fmt(r['mean_pick_sim_s']), fmt(r['mean_place_sim_s']), str(r['api_calls']),
                          fmt(r['api_cost_usd'], 2), fmt(r['api_cost_per_item_success_usd'], 2)]))
        print('    종류별', r['per_kind'], '실패 단계', r['failure_stages'])
    Path('compare.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
