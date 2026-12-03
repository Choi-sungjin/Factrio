#!/usr/bin/env python3
"""두뇌 v5 진행 상황을 터미널에 백분율 막대로 계속 보여 준다(10초마다 갱신, Ctrl+C로 끝).

단계(전체 %는 이어서 도는 단계의 예상 시간 비중으로 합침):
  교사 GPT-6.2 Sol 수집(이 PC: 수거함 250 → 넣기·누움 400 → 일반 2,800) → v5 학습(pasp1) → v5 평가(빠른·생각) → Isaac 실시험
  v4 기준선 평가와 Isaac 미션 검증은 다른 단계와 동시에 돌아서 전체 %에는 넣지 않는다.
"""
import json
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

D = Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill/brain'
LIVE = Path.home() / 'waffle_mpx/learning_runs/arena-chat'
LEDGER = Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill/api_ledger.json'
LEDGER_KEY = 'brain:gpt-6.2-sol@standard/medium'
CAP, V5_START = 67.85, 44.244618          # 장부 상한(기존 $47.85 + 추가 $20), v5 시작 시점 누적
REMOTE = 'pasp1@pasp1.local'
REMOTE_LOG = 'factrio_brain/runs/student-brain-v5.log'
TEACH = [('teacher-v5-bins', 250), ('teacher-v5-focus', 400), ('teacher-v5', 2800)]
N_LIVE = 17
# (이름, 예상 분, 전체 %에 넣는지)
STAGES = [('교사 수집(GPT Sol)', 45., True), ('v5 학습(pasp1)', 190., True),
          ('v4 기준선: 빠른 모드', 12., False), ('v4 기준선: 생각 모드', 28., False),
          ('v5 평가: 빠른 모드', 12., True), ('v5 평가: 생각 모드', 28., True),
          ('Isaac 실시험(v5 두뇌)', 35., True)]


def pad(t, w):
    n = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in t)
    return t + ' ' * max(0, w - n)


def bar(p, w=30):
    p = max(0., min(1., p))
    return '█' * int(p * w) + '░' * (w - int(p * w)) + f' {p * 100:5.1f}%'


def teacher_state():
    done, okn, tot, where = 0, 0, sum(n for _, n in TEACH), '시작 전'
    for name, n in TEACH:
        d = D / name
        if (d / 'summary.json').exists():
            sm = json.loads((d / 'summary.json').read_text())
            done += n
            okn += round(sm['success'] * sm['episodes'])
            where = f'{name} 끝'
            continue
        f = D / f'{name}.log'
        if not f.exists():
            break
        m = re.findall(r'(\d+)/(\d+) 성공 (\d+)/\d+', f.read_text(errors='ignore'))
        k, o = (int(m[-1][0]), int(m[-1][2])) if m else (0, 0)
        if '예산 도달' in f.read_text(errors='ignore'):
            where = f'{name} 예산 도달'
        else:
            where = f'{name} {k}/{n}회차'
        done += k
        okn += o
        break
    return min(1., done / tot), where, f'성공 {okn}/{done}' if done else ''


def remote():
    try:
        return subprocess.run(['ssh', '-o', 'ConnectTimeout=5', '-o', 'BatchMode=yes', REMOTE,
                               f'cat {REMOTE_LOG} 2>/dev/null; echo; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL).stdout
    except Exception:
        return ''


def train_state(s):
    if not s.strip():
        return 0., '시작 전(교사 수집 끝나면 자동 시작)', ''
    if '완료' in s:
        m = re.findall(r"검증\(ACT\) .*?'agree': ([0-9.]+)", s)
        return 1., '끝', f"검증 일치 {float(m[-1]) * 100:.1f}%" if m else ''
    if 'Traceback' in s or re.search(r'^exit [1-9]', s, re.M):
        return 0., '오류로 멈춤', s.strip().splitlines()[-1][:80]
    m = re.findall(r'epoch (\d+) step (\d+)/(\d+) loss ([0-9.]+).*?남은 예상 ([0-9.]+)분', s)
    if not m:
        return 0., '준비 중(데이터·모델 불러오는 중)', ''
    ep, st, tot, loss, left = m[-1]
    return int(st) / int(tot), f'단계 {st}/{tot}', f'손실 {float(loss):.3f}, 남은 약 {float(left):.0f}분'


def eval_state(name, total=300):
    d = D / name
    if (d / 'summary.json').exists():
        sm = json.loads((d / 'summary.json').read_text())
        return 1., '끝', f"성공 {sm['success'] * 100:.1f}%, 응답 중앙값 {sm['latency_median_s']:.2f}s"
    if not (d / 'episodes.jsonl').exists():
        return 0., '시작 전', ''
    rows = [json.loads(l) for l in open(d / 'episodes.jsonl') if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    return len(rows) / total, f'{len(rows)}/{total}회차', f'지금까지 성공 {ok}/{len(rows)}'


def live_state():
    runs = sorted(LIVE.glob('live-qwen-v5*'))
    if not runs:
        return 0., '시작 전', ''
    r = runs[-1]
    if not (r / 'live_test.txt').exists():
        return .02, 'Isaac 띄우는 중', ''
    t = (r / 'live_test.txt').read_text(errors='ignore')
    n = t.count('⏱')                                    # 끝난 메시지 수
    vid = r / 'highlights'
    return min(1., n / N_LIVE), f'메시지 {n}/{N_LIVE}' + (' · 영상 정리 중' if n >= N_LIVE and not any(vid.glob('*.mp4')) else ''), ''


def verify_state():
    r = LIVE / 'v5-verify1' / 'run.log'
    if not r.exists():
        return '시작 전'
    s = r.read_text(errors='ignore')
    m = re.findall(r'\[mission\] RESULT (\{.*\})', s)
    if m:
        try:
            j = json.loads(m[-1])
            return f"끝: 맞게 넣음 {j.get('correct')}/{len(j.get('results', []))}"
        except Exception:
            return '끝'
    if 'exit ' in s:
        return '끝(결과 없음, 로그 확인)'
    return '진행 중'


def cost():
    try:
        b = json.loads(LEDGER.read_text()).get(LEDGER_KEY, {}).get('spent_usd', 0)
        return f'교사 누적 ${b:.2f} / ${CAP:.2f}  (이번 v5 사용 ${b - V5_START:.2f} / $23.61)'
    except Exception:
        return '?'


def gpu_local():
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5).stdout.strip().split(', ')
        return f'{int(o[0]) / 1024:.1f}/{int(o[1]) / 1024:.1f} GB, 사용률 {o[2]}%'
    except Exception:
        return '?'


def main():
    once = '--once' in sys.argv
    t_start = time.time()
    while True:
        rl = remote()
        lines = rl.rstrip().split('\n')
        rgpu = lines[-1].split(', ') if lines and lines[-1].count(',') == 2 else None
        tlog = '\n'.join(lines[:-1]) if rgpu else rl
        states = [teacher_state(), train_state(tlog), eval_state('eval-v4-v5env-act-test300'), eval_state('eval-v4-v5env-think-test300'),
                  eval_state('eval-v5-act-test300'), eval_state('eval-v5-think-test300'), live_state()]
        crit = [(p, w) for (p, _, _), (_, w, c) in zip(states, STAGES) if c]
        tot = sum(w for _, w in crit)
        overall = sum(p * w for p, w in crit) / tot
        left = sum((1 - p) * w for p, w in crit)
        out = [f"생각하는 Qwen 두뇌 v5 진행 상황   {time.strftime('%H:%M:%S')}   (10초마다 갱신, Ctrl+C로 끝)", '',
               f"{pad('전체', 24)}{bar(overall)}   남은 예상 약 {left / 60:.1f}시간", '']
        for (name, _, crit_), (p, where, extra) in zip(STAGES, states):
            out.append(f"{pad(name, 24)}{bar(p)}  {where}" + ('' if crit_ else '  (동시 진행)'))
            if extra:
                out.append(f"{pad('', 24)}{extra}")
        out += ['', f"{pad('Isaac 미션 검증', 24)}{verify_state()}", '',
                f'증류 비용   {cost()}', f'GPU(이 PC)  {gpu_local()}',
                'GPU(pasp1)  ' + (f'{int(rgpu[0]) / 1024:.1f}/{int(rgpu[1]) / 1024:.1f} GB, 사용률 {rgpu[2]}%' if rgpu else '연결 안 됨')]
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
