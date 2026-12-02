"""비교 실험 진행 상황 (터미널용). 사용: watch -n 20 python3 status.py"""
import glob
import json
import os
import re
import subprocess
import time
from pathlib import Path

BASE = Path(os.environ.get('TRASH_RUNS', Path.home() / 'waffle_mpx/learning_runs/trash-compare'))
RUNS = [  # (표시 이름, 실행 폴더 이름, 계획 회차 수, 전체 진행률 가중치=예상 분)
    ('교사 시연 수집 2차', 'demos-teacher-v2', 48, 90),
    ('교사 시연 수집(캔)', 'demos-teacher-can', 36, 40),
    ('GPT astra low 평가', 'eval-gpt-astra-low', 9, 70),
    ('GPT sol ultrafast 평가', 'eval-gpt-sol-ultrafast', 9, 50),
    ('SmolVLA 학습(스텝)', 'smolvla-train', 8000, 60),
    ('SmolVLA 평가', 'eval-smolvla', 9, 25),
    ('SmolVLA 평가(매 스텝 재추론)', 'eval-smolvla-n1', 9, 25),
    ('교사(고정 궤적) 평가', 'eval-teacher', 9, 20),
]


def train_status(folder, planned):
    log = BASE / f'{folder}.log'
    if not log.exists():
        return None
    txt = log.read_text(errors='ignore')
    steps = [int(x) for x in re.findall(r'step:(\d+)', txt)] + [int(x) for x in re.findall(r'(\d+)/\d+ \[', txt[-4000:])]
    losses = re.findall(r'loss:([\d.]+)', txt)
    done = (BASE / folder / 'checkpoints' / 'last').exists() and (steps and steps[-1] >= planned)
    return dict(step=steps[-1] if steps else 0, loss=losses[-1] if losses else '-', done=done)


def run_status(folder, planned):
    d = BASE / folder
    if not d.exists():
        return None
    eps = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f'{d}/env*-ep*/result.json'))]
    items = [r for e in eps for r in e['results']]
    ok = sum(r['success'] for r in items)
    log = BASE / f'{folder}.log'
    sim = wall = None
    done = (d / 'summary.json').exists()
    if log.exists():
        m = re.findall(r'SIM ([\d.]+)s wall (\d+)s', log.read_text(errors='ignore'))
        if m:
            sim, wall = float(m[-1][0]), int(m[-1][1])
        if 'Traceback' in log.read_text(errors='ignore') and not done:
            done = '오류'
    calls = cost = 0
    u = d / 'api_usage.jsonl'
    if u.exists():
        calls = sum(1 for _ in u.open())
    s = d / 'summary.json'
    if s.exists():
        cost = json.loads(s.read_text()).get('api_cost_usd', 0)
    return dict(eps=len(eps), planned=planned, items=len(items), ok=ok, sim=sim, wall=wall, done=done, calls=calls)


def bar(n, total, width=24):
    if not total:
        return ''
    f = min(1, n / total)
    return '[' + '#' * int(f * width) + '.' * (width - int(f * width)) + ']'


def main():
    lines, total_w, done_w = [], 0, 0.
    for name, folder, planned, weight in RUNS:
        total_w += weight
        if folder == 'smolvla-train':
            st = train_status(folder, planned)
            if st is None:
                lines.append(f'  {name:<24}   0%  대기')
                continue
            frac = 1. if st['done'] else min(1, st['step'] / planned)
            done_w += weight * frac
            lines.append(f"  {name:<24} {100 * frac:3.0f}%  {bar(frac * planned, planned)}  스텝 {st['step']}/{planned} 손실 {st['loss']}")
            continue
        st = run_status(folder, planned)
        if st is None:
            lines.append(f'  {name:<24}   0%  대기')
            continue
        frac = 1. if st['done'] is True else min(1, st['eps'] / planned)
        done_w += weight * frac
        state = '끝' if st['done'] is True else ('오류' if st['done'] == '오류' else '진행 중')
        rate = f"{100 * st['ok'] / st['items']:.0f}% ({st['ok']}/{st['items']})" if st['items'] else '-'
        extra = f"  API 호출 {st['calls']}" if st['calls'] else ''
        clock = f"  벽시계 {st['wall'] // 60}분" if st['wall'] else ''
        lines.append(f"  {name:<24} {100 * frac:3.0f}%  {bar(frac * planned, planned)}  {state} · 회차 {st['eps']}/{planned}")
        lines.append(f"  {'':<24}       쓰레기 성공률 {rate}{extra}{clock}")
    print(f'쓰레기 분리수거 비교 실험 — {time.strftime("%H:%M:%S")}')
    print(f'\n  전체 진행률 {100 * done_w / total_w:5.1f}%  {bar(done_w, total_w, 40)}\n')
    print('\n'.join(lines))
    led = BASE / 'api_ledger.json'
    if led.exists():
        print('\n  API 예산 (조건별 누적 / 상한)')
        for k, v in json.loads(led.read_text()).items():
            pct = 100 * v['spent_usd'] / v.get('budget_usd', 10)
            print(f"    {k:<32} {pct:5.1f}%  {bar(v['spent_usd'], v.get('budget_usd', 10), 20)}  ${v['spent_usd']:.2f} / ${v.get('budget_usd', 10):.0f}")
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=5).stdout.strip()
        print(f'\n  GPU {g}')
    except Exception:
        pass


if __name__ == '__main__':
    main()
