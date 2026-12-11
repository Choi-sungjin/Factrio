"""SmolVLA가 집기에서 어느 물체를 겨누는지 진단한다(물체 찾기 실패 vs 닫힌 고리 오차 구분).

같은 배치를 교사가 돈 실행을 기준으로 삼는다: 교사가 각 물체를 잡을 때의 joint1(yaw)을 그 물체의 정답 방향으로 보고,
학생의 k번째 결정 joint1이 세 물체 중 어느 방향에 가장 가까운지 센다.
사용: python3 diag_targeting.py 교사실행폴더 학생실행폴더 [학생실행폴더 ...]
"""
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

NAMES = {'can': 'can', 'bottle': 'plastic bottle', 'carton': 'paper carton'}
KS = (3, 11)          # 3 = 첫 청크(4결정)의 마지막, 11 = 12번째 결정


def load(run):
    out = {}
    for f in glob.glob(f'{run}/env*-ep*/decisions.jsonl'):
        env, ep = map(int, re.findall(r'env(\d+)-ep(\d+)', f)[0])
        out[(env, ep)] = [json.loads(x) for x in open(f)]
    return out


def picks(rows, kind_step):
    """지시별 (step → action) 사전."""
    by = {}
    for r in rows:
        if r.get('kind') == kind_step and r['instruction'].startswith('pick up'):
            by.setdefault(r['instruction'], {})[r['step']] = r['action']
    return by


teacher = load(sys.argv[1])
ref = {}                                   # (env, ep) → {kind: 정답 yaw}
for key, rows in teacher.items():
    by = picks(rows, 'teacher_step')
    ref[key] = {}
    for kind, name in NAMES.items():
        acts = by.get(f'pick up the {name}')
        if not acts:
            continue
        ys = [acts[s][0] for s in range(12, 19) if s in acts]
        ref[key][kind] = st.median(ys)
for run in sys.argv[2:]:
    stu = load(run)
    print(f'## {Path(run).name}')
    for k in KS:
        hit = n = 0
        errs = []
        for key, rows in sorted(stu.items()):
            by = picks(rows, 'smolvla_step')
            for kind, name in NAMES.items():
                acts = by.get(f'pick up the {name}')
                if not acts or k not in acts or len(ref.get(key, {})) < 3:
                    continue
                y = acts[k][0]
                aimed = min(ref[key], key=lambda kk: abs(ref[key][kk] - y))
                hit += aimed == kind
                n += 1
                errs.append(abs(y - ref[key][kind]))
        if n:
            print(f'  결정 {k + 1}번째: 정답 물체를 겨눔 {hit}/{n} · yaw 오차 중앙 {st.median(errs):.3f} rad · 최대 {max(errs):.3f}')
    gaps = [abs(a - b) for r in ref.values() for a in r.values() for b in r.values() if a > b]
    if gaps:
        print(f'  (참고) 이웃 물체 사이 yaw 간격 중앙 {st.median(sorted(gaps)[:len(gaps) // 2 or 1]):.3f} rad')
