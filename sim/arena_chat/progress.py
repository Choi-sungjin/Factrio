#!/usr/bin/env python3
"""두뇌 v3 진행 상황을 터미널에 백분율로 계속 보여 준다(10초마다 갱신, Ctrl+C로 끝).

단계: 교사 Sol v3 수집(이 PC) → v3 학습(pasp1) → 시험 평가(빠른 모드) → 시험 평가(생각 모드) → Isaac 실시험
전체 %는 단계별 예상 시간 비중으로 합친다.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import os
RUNS = Path(os.environ.get('RUNS', Path.home() / 'waffle_mpx/learning_runs'))
D = RUNS / 'trash-compare/distill/brain'
LIVE = RUNS / 'arena-chat'
LEDGER = RUNS / 'trash-compare/distill/api_ledger.json'
N_LIVE = 18          # 실시험에서 보내는 메시지 수(live_test.sh)
# (이름, 예상 분)
STAGES = [('교사 Sol v3 수집', 35.), ('v3 학습(pasp1)', 240.), ('시험 평가: 빠른 모드', 12.), ('시험 평가: 생각 모드', 28.), ('Isaac 실시험', 30.)]
N_TEACH = 2400
REMOTE = 'pasp1@pasp1.local'
REMOTE_LOG = 'factrio_brain/runs/student-brain-v3.log'


def pad(t, w):
    import unicodedata
    n = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in t)
    return t + ' ' * max(0, w - n)


def bar(p, w=40):
    p = max(0., min(1., p))
    return '█' * int(p * w) + '░' * (w - int(p * w)) + f' {p * 100:5.1f}%'


def teacher_state():
    f = D / 'teacher-sol-v3.log'
    if not f.exists():
        return 0., '시작 전', ''
    s = f.read_text(errors='ignore')
    if (D / 'teacher-sol-v3' / 'summary.json').exists():
        sm = json.loads((D / 'teacher-sol-v3' / 'summary.json').read_text())
        return 1., '끝', f"교사 성공 {sm['success'] * 100:.1f}%"
    m = re.findall(r'(\d+)/(\d+) 성공 (\d+)/\d+ 경과 \d+s 비용 \$([0-9.]+)', s)
    if not m:
        return 0., '준비 중', ''
    n, tot, ok, c = m[-1]
    return int(n) / int(tot), f'{n}/{tot}회차', f'성공 {ok}/{n}, 이번 비용 ${float(c):.2f}'


def remote_log():
    try:
        return subprocess.run(['ssh', '-o', 'ConnectTimeout=5', '-o', 'BatchMode=yes', REMOTE, f'cat {REMOTE_LOG} 2>/dev/null; echo; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL).stdout
    except Exception:
        return ''


def train_state(s):
    if not s.strip():
        return 0., '시작 전', ''
    if '완료' in s:
        m = re.findall(r"검증\(ACT\) .*?'agree': ([0-9.]+)", s)
        return 1., '끝', f"검증 일치 {float(m[-1]) * 100:.1f}%" if m else ''
    m = re.findall(r'epoch (\d+) step (\d+)/(\d+) loss ([0-9.]+).*?남은 예상 ([0-9.]+)분', s)
    if not m:
        return 0., '준비 중(데이터·모델 불러오는 중)', ''
    ep, st, tot, loss, left = m[-1]
    ev = re.findall(r"검증\(ACT\) \{'epoch': (\d+).*?'agree': ([0-9.]+)", s)
    extra = f"손실 {float(loss):.3f}, 남은 약 {float(left):.0f}분" + (f", {int(ev[-1][0]) + 1}에폭 검증 일치 {float(ev[-1][1]) * 100:.1f}%" if ev else '')
    return int(st) / int(tot), f'에폭 {int(ep) + 1}, 단계 {st}/{tot}(전체)', extra


def eval_state(name, total=300):
    d = D / name
    if (d / 'summary.json').exists():
        sm = json.loads((d / 'summary.json').read_text())
        return 1., '끝', f"성공 {sm['success'] * 100:.1f}%"
    if not (d / 'episodes.jsonl').exists():
        return 0., '시작 전', ''
    rows = [json.loads(l) for l in open(d / 'episodes.jsonl')]
    ok = sum(1 for r in rows if r.get('ok'))
    return len(rows) / total, f'{len(rows)}/{total}회차', f'지금까지 성공 {ok}/{len(rows)}'


def live_state():
    runs = sorted(LIVE.glob('live-qwen-v3*'))
    if not runs or not (runs[-1] / 'live_test.txt').exists():
        return 0., '시작 전', ''
    t = (runs[-1] / 'live_test.txt').read_text(errors='ignore')
    n = t.count('나> ')
    return min(1., n / N_LIVE), f'메시지 {n}/{N_LIVE}', ''


def cost():
    try:
        L = json.loads(LEDGER.read_text())
        s = L.get('brain:gpt-6.2-sol@standard/medium', {}).get('spent_usd', 0) + L.get('planner:gpt-6.2-sol@standard/medium', {}).get('spent_usd', 0)
        return f'${s:.2f} / $49.51'
    except Exception:
        return '?'


def gpu():
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5).stdout.strip().split(', ')
        return f'{int(o[0]) / 1024:.1f}/{int(o[1]) / 1024:.1f} GB, 사용률 {o[2]}%'
    except Exception:
        return '?'


def main():
    once = '--once' in sys.argv
    while True:
        rl = remote_log()
        lines = rl.rstrip().split('\n')
        rgpu = lines[-1].split(', ') if lines and lines[-1].count(',') == 2 else None
        states = [teacher_state(), train_state('\n'.join(lines[:-1]) if rgpu else rl), eval_state('eval-v3-act-test300'), eval_state('eval-v3-think-test300'), live_state()]
        total_w = sum(w for _, w in STAGES)
        overall = sum(p * w for (p, _, _), (_, w) in zip(states, STAGES)) / total_w
        out = [f"생각하는 Qwen 두뇌 v3 진행 상황   {time.strftime('%H:%M:%S')}   (10초마다 갱신, Ctrl+C로 끝)", '',
               f"{pad('전체', 22)}{bar(overall, 30)}", '']
        for (name, _), (p, where, extra) in zip(STAGES, states):
            out.append(f"{pad(name, 22)}{bar(p, 30)}  {where}")
            if extra:
                out.append(f"{pad('', 22)}{extra}")
        out += ['', f'증류 비용  {cost()}', f'GPU(이 PC) {gpu()}',
                f'GPU(pasp1) ' + (f'{int(rgpu[0]) / 1024:.1f}/{int(rgpu[1]) / 1024:.1f} GB, 사용률 {rgpu[2]}%' if rgpu else '연결 안 됨')]
        if once:
            print('\n'.join(out))
            return
        sys.stdout.write('\033[2J\033[H' + '\n'.join(out) + '\n')
        sys.stdout.flush()
        time.sleep(10)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
