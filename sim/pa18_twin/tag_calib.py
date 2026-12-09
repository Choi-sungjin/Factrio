#!/usr/bin/env python3
"""수거함 태그 위치 측정 오차(트윈 정답 대비). 장면을 새로 띄운 직후(오도메트리 = 출발 자세 기준)에 쓴다.

  python3 sim/pa18_twin/tag_calib.py
결과: ~/.cache/factrio/twin/stage/tag_calib.json, 화면에 태그별 방향·거리 오차
"""
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_run  # noqa: E402

TAG_OF_BIN = {'BinCan': 30, 'BinPet': 31, 'BinPaper': 32}
SPOTS = [  # 오도메트리(= 지도) 자리, 수거함 쪽(+x)을 본다
    {'goto': [0.30, 0.45], 'face_deg': 0.0},
    {'goto': [0.70, 0.45], 'face_deg': 0.0},
    {'goto': [0.50, 0.00], 'face_deg': 0.0},
    {'goto': [0.50, 0.90], 'face_deg': 0.0},
]


def truth_tags(rig):
    """수거함 범위 중심에서 뒷벽(북쪽, 월드 +y) 쪽 9.5 cm가 태그(recycle_bin.usda: 안쪽 뒷벽, 옆 0, 높이 0.10 m)."""
    sx, sy, syaw = rig.start_pose()
    c, s = math.cos(syaw), math.sin(syaw)
    out = {}
    for b in rig.snap()['bins']:
        bx, by = 0.5 * (b['min'][0] + b['max'][0]), 0.5 * (b['min'][1] + b['max'][1]) + 0.095
        dx, dy = bx - sx, by - sy
        out[TAG_OF_BIN[b['name']]] = (c * dx + s * dy, -s * dx + c * dy)
    return out


def main():
    rig = stage_run.Rig()
    rig.wait_items()
    truth = truth_tags(rig)
    print('truth tags (odom):', {k: (round(v[0], 3), round(v[1], 3)) for k, v in truth.items()}, flush=True)
    rows = []
    for sp in SPOTS:
        req = dict(sp, stage='tags', j1_deg=[-25.0, 0.0, 25.0])
        res = rig.stage_call(req, timeout=600.0) or {}
        for rd in res.get('reads', []):
            t = rd['tag']
            if t not in truth or not rd.get('cam'):
                continue
            cx, cy = rd['cam'][0], rd['cam'][1]
            tx, ty = truth[t]
            b_true = math.atan2(ty - cy, tx - cx)
            b_meas = math.atan2(rd['y'] - cy, rd['x'] - cx)
            r_true = math.hypot(tx - cx, ty - cy)
            r_meas = math.hypot(rd['x'] - cx, rd['y'] - cy)
            row = {'spot': sp['goto'], 'j1_deg': rd['j1_deg'], 'tag': t, 'range_m': round(r_true, 3),
                   'bearing_err_deg': round(math.degrees(math.atan2(math.sin(b_meas - b_true), math.cos(b_meas - b_true))), 2),
                   'range_err_m': round(r_meas - r_true, 3), 'pos_err_m': round(math.hypot(rd['x'] - tx, rd['y'] - ty), 3)}
            rows.append(row)
            print(row, flush=True)
        print('spot', sp['goto'], 'nav', res.get('nav'), 'pose', res.get('pose'), 'reads', len(res.get('reads', [])), flush=True)
    if rows:
        be = [r['bearing_err_deg'] for r in rows]
        re_ = [r['range_err_m'] for r in rows]
        summ = {'n': len(rows), 'bearing_err_mean_deg': round(sum(be) / len(be), 2),
                'bearing_err_min_max': [min(be), max(be)], 'range_err_mean_m': round(sum(re_) / len(re_), 3),
                'range_err_min_max': [min(re_), max(re_)]}
        print('SUMMARY', json.dumps(summ), flush=True)
        out = Path.home() / '.cache/factrio/twin/stage/tag_calib.json'
        out.write_text(json.dumps({'summary': summ, 'rows': rows, 'truth': truth}, indent=1))
    os._exit(0)


if __name__ == '__main__':
    main()
