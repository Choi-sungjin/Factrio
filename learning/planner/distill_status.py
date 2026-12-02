"""계획기 재학습·평가 진행 화면(터미널). 사용: watch -t -n 10 python3 distill_status.py [학습이름] [평가이름]"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

D = Path(os.environ.get('DISTILL_DIR', Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill'))
TRAIN = sys.argv[1] if len(sys.argv) > 1 else 'student-qwen-sbs-r16-op1'
EVAL = sys.argv[2] if len(sys.argv) > 2 else 'eval-student-op1'
W = 40
SPARK = '▁▂▃▄▅▆▇█'


def bar(f, w=W):
    f = max(0., min(1., f))
    n = int(f * w)
    return '█' * n + ('▌' if f * w - n >= .5 else '') + '·' * (w - n - (1 if f * w - n >= .5 else 0))


def mmss(s):
    s = int(s)
    return f'{s // 3600}시간 {s % 3600 // 60:02d}분' if s >= 3600 else f'{s // 60}분 {s % 60:02d}초'


def etimes(pattern):
    try:
        pid = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True).stdout.split()[0]
        return int(subprocess.run(['ps', '-o', 'etimes=', '-p', pid], capture_output=True, text=True).stdout.strip())
    except Exception:
        return None


tl = (D / f'{TRAIN}.log').read_text(errors='ignore') if (D / f'{TRAIN}.log').exists() else ''
steps = [(int(a), int(b), float(c)) for a, b, c in re.findall(r'step (\d+)/(\d+) loss ([\d.]+)', tl)]
vals = re.findall(r"검증 \{'epoch': (\d+).*?'agree': ([\d.]+), 'material': ([\d.]+)", tl)
before = re.search(r"학습 전 검증 \{'agree': ([\d.]+)", tl)
done_train = '완료' in tl
el = (D / f'{EVAL}.log').read_text(errors='ignore') if (D / f'{EVAL}.log').exists() else ''
ev = re.findall(r'PROGRESS (\d+)/(\d+)', el)
done_eval = 'RESULT' in el

print(f'계획기 재학습 (교사 판단 + on-policy 라벨) · {time.strftime("%H:%M:%S")} 갱신\n')
# 학습
if steps:
    s, tot, loss = steps[-1]
    f_tr = 1. if done_train else s / tot
    e = etimes('train_planner.py.*' + TRAIN)
    eta = f' · 남은 시간 약 {mmss(e / max(1, s) * (tot - s))}' if (e and not done_train and s) else ''
    print(f'  학습   {100 * f_tr:5.1f}% |{bar(f_tr)}| {s}/{tot}스텝 · 손실 {loss:.3f}{eta}')
else:
    f_tr = 0.
    print(f'  학습     0.0% |{bar(0)}| 준비 중(데이터·학습 전 검증)')
# 손실 그래프
if len(steps) >= 2:
    ls = [x[2] for x in steps][-W:]
    lo, hi = min(ls), max(ls)
    spark = ''.join(SPARK[int((v - lo) / (hi - lo + 1e-9) * (len(SPARK) - 1))] for v in ls)
    print(f'  손실   {hi:5.3f} ┤{spark}')
    print(f'         {lo:5.3f} ┘ (20스텝마다, 최근 {len(ls)}개)')
# 검증
print()
row = ['  검증(교사와 판단 일치)']
if before:
    row.append(f'학습 전 {100 * float(before.group(1)):.1f}%')
for ep, ag, mt in vals:
    row.append(f'{int(ep) + 1}에폭 {100 * float(ag):.1f}% (재질 {100 * float(mt):.1f}%)')
print('  ·  '.join(row) if len(row) > 1 else row[0] + ' : 아직 없음')
print('  참고: 1차 학생(교사 데이터만) 3에폭 83.4% (재질 84.8%)')
# 평가
print()
if ev:
    a, b = map(int, ev[-1])
    f_ev = 1. if done_eval else a / b
    print(f'  평가   {100 * f_ev:5.1f}% |{bar(f_ev)}| 미션 {a}/{b}회차')
else:
    f_ev = 0.
    print(f'  평가     0.0% |{bar(0)}| 학습이 끝나면 시작(미션 시뮬레이터 300회차)')
# 전체
f_all = .85 * f_tr + .15 * f_ev
print(f'\n  전체   {100 * f_all:5.1f}% |{bar(f_all)}|' + ('  완료' if done_eval else ''))
