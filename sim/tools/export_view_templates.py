#!/usr/bin/env python3
"""Export wrist-camera floor view templates for the online next-viewpoint planner.

One template per (search posture, joint1): the floor points the real wrist D435 sees from that arm
configuration, in base_footprint (m), using the same model as plan_search_scan.py (exact URDF chain,
measured intrinsics, gripper mask, min/max detection range, robot-body occlusion). Everything here is
relative to the base, so it is computed once; walls, bins and boxes are checked online by
factrio_mission/viewpoint_planner_node against the live map / costmap (line of sight).

usage: python3 sim/tools/export_view_templates.py [--camera real] [--out ros2_ws/src/factrio_mission/config/view_templates.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_search_scan import (BODY_TOP_Z, CAMERAS, CAN_DIAM, FOOTPRINT, Q_LIM, REPO,  # noqa: E402
                              fk_batch, load_chain, make_mask_fn)

# Search postures (joint2..4) used by the fixed 2-viewpoint plan (sim/config/search_scan_plan.json),
# keyed by optical-axis pitch below horizontal: 35/45 look far, 80 looks down near the base.
POSTURES = {35.0: [-0.17, -1.4, 1.65], 45.0: [-0.17, -1.4, 1.81], 80.0: [-0.17, -0.8, 1.85]}


def template_cells(cam_pose, cam, cell, min_px, min_range, body_r):
    half = 1.5
    g = np.arange(-half, half + 1e-9, cell)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
    R, t = cam_pose[:3, :3], cam_pose[:3, 3]
    pc = (P - t) @ R
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = cam['fx'] * pc[:, 0] / z + cam['cx']
        v = cam['fy'] * pc[:, 1] / z + cam['cy']
    rng = np.linalg.norm(P - t, axis=1)
    ok = (z > 0.05) & (u >= 0) & (u < cam['w']) & (v >= 0) & (v < cam['h'])
    ok &= (rng >= min_range) & (rng <= cam['fx'] * CAN_DIAM / min_px)
    ok &= ~cam['mask_fn'](u, v)
    # robot body (disc at body-top height) and the floor under the footprint
    sb = (t[2] - BODY_TOP_Z) / max(t[2], 1e-6)
    if 0 < sb < 1:
        q = t[None, :2] + sb * (P[:, :2] - t[None, :2])
        ok &= np.linalg.norm(q, axis=1) >= body_r
    (x0, y0), (x1, y1) = FOOTPRINT.min(0), FOOTPRINT.max(0)
    ok &= ~((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1))
    return P[ok, :2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', choices=list(CAMERAS), default='real')
    ap.add_argument('--urdf', type=Path, default=REPO / 'logs/sim_cache/waffle.urdf')
    ap.add_argument('--cell', type=float, default=0.04, help='template point spacing (m)')
    ap.add_argument('--joint1-step', type=float, default=15.0, help='deg')
    ap.add_argument('--min-px', type=float, default=13.0)
    ap.add_argument('--min-range', type=float, default=0.25)
    ap.add_argument('--body-r', type=float, default=0.21)
    ap.add_argument('--out', type=Path, default=REPO / 'ros2_ws/src/factrio_mission/config/view_templates.json')
    args = ap.parse_args()

    cam = dict(CAMERAS[args.camera])
    cam['mask_fn'] = make_mask_fn(cam['mask'])
    chain_cam = load_chain(args.urdf, 'camera_color_optical_frame')
    j1_max = math.degrees(Q_LIM[0, 1])
    j1s = [a for a in np.arange(-180.0, 180.0, args.joint1_step) if abs(a) <= j1_max]

    templates = []
    for pitch, q234 in POSTURES.items():
        q = np.array([[math.radians(a), *q234] for a in j1s])
        M = fk_batch(chain_cam, q)
        for k, a in enumerate(j1s):
            pts = template_cells(M[k], cam, args.cell, args.min_px, args.min_range, args.body_r)
            templates.append(dict(pitch_deg=pitch, joint1_deg=float(a), q=[round(float(v), 4) for v in q[k]],
                                  cam_xyz=[round(float(v), 4) for v in M[k][:3, 3]],
                                  points=np.round(pts, 3).tolist()))
        n = [len(t['points']) for t in templates if t['pitch_deg'] == pitch]
        print(f'pitch {pitch:4.0f}: {len(n)} templates, {min(n)}..{max(n)} points '
              f'({min(n) * args.cell ** 2:.2f}..{max(n) * args.cell ** 2:.2f} m^2), cam_z {M[0][2, 3]:.3f} m')

    out = dict(meta=dict(camera=args.camera, intrinsics={k: cam[k] for k in ('w', 'h', 'fx', 'fy', 'cx', 'cy')},
                         cell_m=args.cell, min_px=args.min_px, min_range_m=args.min_range,
                         max_range_m=cam['fx'] * CAN_DIAM / args.min_px, frame='base_footprint',
                         urdf=str(args.urdf.relative_to(REPO)) if args.urdf.is_relative_to(REPO) else str(args.urdf),
                         generator='sim/tools/export_view_templates.py'),
               templates=templates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(',', ':')))
    print(f'wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB)')


if __name__ == '__main__':
    main()
