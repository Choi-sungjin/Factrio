#!/usr/bin/env python3
"""단계 시험 결과 표(마크다운). ~/.cache/factrio/twin/stage/<이름>/trials.jsonl을 읽는다.

  python3 sim/pa18_twin/stage_report.py [이름 접두어...]
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path.home() / '.cache/factrio/twin/stage'


def why(row):
    m = row.get('mission') or {}
    if row['timeout']:
        return 'timeout'
    if m.get('error'):
        return 'error:' + str(m['error'])[:40]
    st = row['request']['stage']
    if st == 'mission':
        bad = [f"{i['kind']}{'(누움)' if i['lying'] else ''}→{i['in_bin']}" for i in row.get('items', []) if not i['good']]
        return ', '.join(bad) or 'ok'
    if st == 'judge':
        return f"judged {m.get('kind')}"
    if m.get('pick') != 'ok':
        return f"pick {m.get('pick')}"
    if st == 'pick_place':
        return f"place {m.get('place')} / in {row.get('final_in_bin')}"
    return 'claimed held, not lifted' if not row.get('truth_held') else 'ok'


def main():
    prefixes = sys.argv[1:]
    print('| 시험 | 통과 | 판단 어긋남 | 평균 시간(s) | 시도 수 | 실패 이유 |')
    print('|---|---|---|---|---|---|')
    for d in sorted(ROOT.iterdir()):
        if prefixes and not any(d.name.startswith(p) for p in prefixes):
            continue
        f = d / 'trials.jsonl'
        if not f.exists():
            continue
        rows = [json.loads(line) for line in f.open()]
        if not rows:
            continue
        n = len(rows)
        ok = sum(r['pass'] for r in rows)
        mism = sum(1 for r in rows if r.get('claim_matches') is False)
        wall = sum(r['wall_s'] for r in rows) / n
        att = collections.Counter((r.get('mission') or {}).get('attempts') for r in rows if r['request']['stage'] != 'judge')
        fails = collections.Counter(why(r) for r in rows if not r['pass'])
        if rows[0]['request']['stage'] == 'judge':
            by_d = collections.defaultdict(lambda: [0, 0])
            for r in rows:
                k = round(r['dist0_m'] * 2.5) / 2.5
                by_d[k][0] += r['pass']
                by_d[k][1] += 1
            extra = ' · '.join(f"{k:.1f} m {v[0]}/{v[1]}" for k, v in sorted(by_d.items()))
            fails_s = (extra + '; ' if extra else '') + ', '.join(f'{k} ×{v}' for k, v in fails.most_common())
        else:
            fails_s = ', '.join(f'{k} ×{v}' for k, v in fails.most_common()) or '-'
        att_s = ', '.join(f'{k}번 ×{v}' for k, v in sorted(att.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))) or '-'
        print(f'| {d.name} | {ok}/{n} | {mism} | {wall:.0f} | {att_s} | {fails_s} |')


if __name__ == '__main__':
    main()
