"""미션 평가: 같은 시드 목록으로 분리수거 미션을 여러 번 돌려 성공률을 잰다(창 없이, API 없음).

각 시드마다 sim/arena_chat/run_arena.sh로 한 회차를 돌린다. 쓰레기를 찾고(explore), Qwen 계획기가 순서·수거함을
정하고, 집기·넣기 팔 동작은 --arm-policy(scripted = IK 교사, vla = 로컬 VLA 작업 프로세스)가 맡는다.
결과: $RUNS/<이름>/s<시드>/summary.json(회차) + $RUNS/<이름>/eval.json, eval.md(합계)

사용(먼저 source mission/env.sh):
  python3 mission/eval_mission.py --name base-scripted --seeds 1-10
  python3 mission/eval_mission.py --name myvla --seeds 1-10 --arm-policy vla --vla-cmd "$LEROBOT_PY mission/vla_worker_template.py"
  python3 mission/eval_mission.py --name smolvla --seeds 1-10 --arm-policy vla --vla-ckpt $MISSION_HOME/vla/smolvla/pretrained_model
  python3 mission/eval_mission.py --name demos --seeds 101-130 --record-demos      # VLA 학습용 시연 모으기
그 밖의 미션 인자는 -- 뒤에 그대로 넘긴다(예: -- --pick-drop-p .5 --lying-p .8).
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KINDS = ('can', 'bottle', 'carton')


def mission_env():
    """mission/env.sh를 읽은 환경 변수"""
    out = subprocess.run(['bash', '-c', f'source "{REPO}/mission/env.sh" >/dev/null && env -0'], capture_output=True, check=True)
    return dict(kv.split('=', 1) for kv in out.stdout.decode().split('\0') if '=' in kv)


def seeds_of(text):
    s = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        s += list(range(int(a), int(b or a) + 1))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True, help='평가 이름(기록 폴더 $RUNS/이름)')
    ap.add_argument('--seeds', default='1-5', help='예: 1-10 또는 3,5,9')
    ap.add_argument('--arm-policy', choices=['scripted', 'vla'], default='scripted')
    ap.add_argument('--vla-cmd', default=None)
    ap.add_argument('--vla-ckpt', default=None)
    ap.add_argument('--record-demos', action='store_true')
    ap.add_argument('--resume', action='store_true', help='summary.json이 있는 시드는 건너뜀')
    ap.add_argument('--timeout', type=float, default=3600., help='회차 하나의 벽시계 제한(초)')
    ap.add_argument('extra', nargs=argparse.REMAINDER, help='-- 뒤: 미션 인자 그대로')
    a = ap.parse_args()
    extra = [x for x in a.extra if x != '--']
    env = mission_env()                    # 이미 정한 환경 변수는 env.sh가 그대로 둔다
    runs = Path(env['RUNS'])
    root = runs / a.name
    root.mkdir(parents=True, exist_ok=True)
    seeds = seeds_of(a.seeds)
    arm = ['--arm-policy', a.arm_policy] + (['--vla-cmd', a.vla_cmd] if a.vla_cmd else []) + \
          (['--vla-ckpt', a.vla_ckpt] if a.vla_ckpt else []) + (['--record-demos'] if a.record_demos else [])
    (root / 'eval_args.json').write_text(json.dumps(dict(seeds=seeds, arm=arm, extra=extra, planner=env.get('PLANNER'),
                                                         robot=env.get('ROBOT_DIR')), ensure_ascii=False, indent=1))
    rows = []
    t0 = time.monotonic()
    for k, seed in enumerate(seeds):
        out = root / f's{seed}'
        if not (a.resume and (out / 'summary.json').exists()):
            cmd = ['bash', str(REPO / 'sim/arena_chat/run_arena.sh'), f'{a.name}/s{seed}', '--seed', str(seed), '--random-layout',
                   '--real-sizes', '--headless', '--mission-planner', 'qwen', '--planner-ckpt', env['PLANNER']] + arm + extra
            print(f'[{k / len(seeds) * 100:5.1f}%] 시드 {seed} 시작', flush=True)
            try:
                subprocess.run(cmd, env=env, timeout=a.timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                subprocess.run(['pkill', '-f', 'python.*[_]mission_episode.py'])
                print(f'  시드 {seed}: {a.timeout:.0f}초 넘어 멈춤', flush=True)
        if (out / 'summary.json').exists():
            s = json.loads((out / 'summary.json').read_text())
            res = {r['kind']: r['result'] for r in s['results']}
            rows.append(dict(seed=seed, correct=s['correct'], results=res, sim_s=s.get('sim_s'), wall_s=s.get('wall_s'),
                             vla=(s.get('vla') or {}).get('wall_s'), vla_calls=(s.get('vla') or {}).get('inferred')))
            print(f'  시드 {seed}: 맞게 넣음 {s["correct"]}/3 {res}  시뮬 {s.get("sim_s")} s, 벽시계 {s.get("wall_s")} s', flush=True)
        else:
            rows.append(dict(seed=seed, correct=0, results={}, error='summary.json 없음(run.log 확인)'))
            print(f'  시드 {seed}: 결과 없음 → {out}/run.log', flush=True)
    n = len(rows)
    per_kind = {kd: sum(r['results'].get(kd) == 'correct' for r in rows) for kd in KINDS}
    why = collections.Counter(v for r in rows for v in r['results'].values() if v != 'correct')
    total = dict(name=a.name, n=n, items=3 * n, correct=sum(r['correct'] for r in rows),
                 all3=sum(r['correct'] == 3 for r in rows), per_kind=per_kind, fail_results=dict(why.most_common()),
                 sim_s_mean=round(sum(r.get('sim_s') or 0 for r in rows) / max(1, n), 1),
                 vla_wall_s_mean=round(sum(r.get('vla') or 0 for r in rows) / max(1, n), 1) if a.arm_policy == 'vla' else None,
                 arm=arm, extra=extra, wall_min=round((time.monotonic() - t0) / 60, 1), rows=rows)
    (root / 'eval.json').write_text(json.dumps(total, ensure_ascii=False, indent=1))
    md = [f'# 미션 평가: {a.name}', '',
          f'- 회차 {n}개(시드 {a.seeds}), 팔 정책 `{a.arm_policy}`' + (f', 미션 인자 `{" ".join(extra)}`' if extra else ''),
          f'- 쓰레기 단위 성공 **{total["correct"]}/{total["items"]} ({total["correct"] / max(1, total["items"]) * 100:.1f}%)**, '
          f'3개 모두 성공한 회차 {total["all3"]}/{n}',
          f'- 종류별: ' + ', '.join(f'{kd} {per_kind[kd]}/{n}' for kd in KINDS),
          f'- 실패 결과: ' + (', '.join(f'{k} {v}' for k, v in why.most_common()) or '없음'),
          f'- 회차 평균 시뮬 시간 {total["sim_s_mean"]} s' + (f', VLA 응답 대기 평균 {total["vla_wall_s_mean"]} s' if total['vla_wall_s_mean'] is not None else ''),
          '', '| 시드 | 맞게 넣음 | 캔 | 페트병 | 종이팩 | 시뮬 s |', '|---|---|---|---|---|---|']
    md += [f"| {r['seed']} | {r['correct']}/3 | " + ' | '.join(r['results'].get(kd, '-') for kd in KINDS) + f" | {r.get('sim_s', '-')} |" for r in rows]
    (root / 'eval.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[:7]))
    print(f'기록: {root}/eval.md, eval.json')


if __name__ == '__main__':
    sys.exit(main())
