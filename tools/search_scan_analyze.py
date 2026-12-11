#!/usr/bin/env python3
"""Offline check of a search_scan_check.py capture (no ROS, no robot access).

1. Pose: wall points from the aligned depth (robot frame, via URDF FK of the measured joints) are fitted
   to the sim arena walls -> where the robot really stood vs the planned viewpoint.
2. View: floor cells actually seen (depth, outside the gripper mask, within the detection range) vs the
   planner's predicted visibility from that fitted pose (IoU, weighted coverage).
Writes analysis.json + analysis.png into the capture folder.

usage: python3 tools/search_scan_analyze.py [logs/search_check/<capture>]   (default: newest capture)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'sim/tools'))
import plan_search_scan as P  # noqa: E402

W_SET = 1.862      # sim set frame x span (m); drawing frame Y = W_SET - x
CLIP_M = 0.10      # pose score: distance to the nearest sim wall, clipped
MIN_PX = 13.0


def main():
    cap = Path(sys.argv[1]) if len(sys.argv) > 1 else max((REPO / 'logs/search_check').iterdir())
    meta = json.loads((cap / 'meta.json').read_text())
    chain = P.load_chain(REPO / 'logs/sim_cache/waffle.urdf', 'camera_color_optical_frame')
    cam = dict(P.CAMERAS['real'])
    cam['mask_fn'] = P.make_mask_fn(cam['mask'])
    fx, fy, cx, cy = cam['fx'], cam['fy'], cam['cx'], cam['cy']
    vv, uu = np.mgrid[0:cam['h'], 0:cam['w']].astype(float)
    ray = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1)
    gripper = cam['mask_fn'](uu.ravel(), vv.ravel()).reshape(uu.shape)

    frames = []
    for f in meta['frames']:
        d = cv2.imread(str(cap / f'{f["idx"]:02d}_depth.png'), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        Mc = P.fk_batch(chain, np.array([f['q_meas']]))[0]                  # camera in base_footprint
        p = (ray * (d.astype(float) / 1000.0)[..., None]) @ Mc[:3, :3].T + Mc[:3, 3]
        frames.append((f, d.astype(float) / 1000.0, Mc, p))

    # ---- 1. pose: LiDAR scan (360 deg of walls) when saved, camera wall points otherwise / as a cross-check
    x0, y0, yaw0 = meta['base_set_mm_deg']
    x0, y0, th0 = x0 / 1000, y0 / 1000, math.radians(yaw0)
    ar2 = P.build_arena(0.02)

    def fit_pose(pts, occ):
        """Pose (dx, dy, dyaw from the plan, sim set frame) that puts `pts` (robot frame) on `occ`."""
        dist = distance_transform_edt(~occ) * 0.02

        def wall_dist(x, y, th):
            c, s_ = math.cos(th), math.sin(th)
            q = pts @ np.array([[c, s_], [-s_, c]]) + [x, y]
            i = np.clip((q[:, 1] / 0.02).astype(int), 0, occ.shape[0] - 1)
            j = np.clip((q[:, 0] / 0.02).astype(int), 0, occ.shape[1] - 1)
            return dist[i, j]

        def score(x, y, th):
            return np.minimum(wall_dist(x, y, th), CLIP_M).mean()

        def local_search(cx, cy, cth, half_m, half_deg, step_m, step_deg):
            best = (np.inf, 0.0, 0.0, 0.0)
            for dth in np.radians(np.arange(-half_deg, half_deg + 1e-9, step_deg)):
                for dx in np.arange(-half_m, half_m + 1e-9, step_m):
                    for dy in np.arange(-half_m, half_m + 1e-9, step_m):
                        sc = score(cx + dx, cy + dy, cth + dth)
                        if sc < best[0]:
                            best = (sc, cx + dx - x0, cy + dy - y0, cth + dth - th0)
            return best

        def edge(best, cx, cy, cth):
            return abs(best[1] - (cx - x0)) > 0.33 or abs(best[2] - (cy - y0)) > 0.33 or \
                abs(math.degrees(best[3] - (cth - th0))) > 11.5

        # 1) near the planned spot (+-0.35 m, +-12 deg), re-centred up to twice if the best is on the edge
        cx, cy, cth = x0, y0, th0
        best = local_search(cx, cy, cth, 0.35, 12.0, 0.02, 1.0)
        for _ in range(2):
            if not edge(best, cx, cy, cth):
                break
            cx, cy, cth = x0 + best[1], y0 + best[2], th0 + best[3]
            best = local_search(cx, cy, cth, 0.35, 12.0, 0.02, 1.0)
        near_ok = not edge(best, cx, cy, cth) and \
            (wall_dist(x0 + best[1], y0 + best[2], th0 + best[3]) < 0.04).mean() >= 0.9
        used_global, ambiguous, rivals = False, False, []
        if not near_ok:
            # 2) whole arena, vectorised per yaw; partial views can match several places in this
            #    180 deg point-symmetric arena, so alternatives are listed and the fit is flagged
            used_global = True
            rng = np.random.default_rng(0)
            sub = pts[rng.choice(len(pts), min(800, len(pts)), replace=False)]
            gx, gy = np.meshgrid(np.arange(0.20, ar2['W'] - 0.19, 0.04), np.arange(0.20, ar2['H'] - 0.19, 0.04))
            cand = np.c_[gx.ravel(), gy.ravel()]
            results = []
            for th in np.radians(np.arange(0.0, 360.0, 4.0)):
                c, s_ = math.cos(th), math.sin(th)
                q = sub @ np.array([[c, s_], [-s_, c]])
                i = np.clip(((q[None, :, 1] + cand[:, 1:2]) / 0.02).astype(int), 0, occ.shape[0] - 1)
                j = np.clip(((q[None, :, 0] + cand[:, 0:1]) / 0.02).astype(int), 0, occ.shape[1] - 1)
                sc = np.minimum(dist[i, j], CLIP_M).mean(1)
                results += [(sc[m], cand[m, 0], cand[m, 1], th) for m in np.argsort(sc)[:5]]
            results.sort(key=lambda r: r[0])
            for r in results:  # distinct candidates (> 0.2 m or > 20 deg apart)
                if all(math.hypot(r[1] - o[1], r[2] - o[2]) > 0.2 or
                       abs(math.atan2(math.sin(r[3] - o[3]), math.cos(r[3] - o[3]))) > math.radians(20)
                       for o in rivals):
                    rivals.append(r)
                if len(rivals) == 3:
                    break
            ambiguous = len(rivals) > 1 and rivals[1][0] < rivals[0][0] * 1.15 + 0.002
            best = (rivals[0][0], rivals[0][1] - x0, rivals[0][2] - y0, rivals[0][3] - th0)
        for _ in range(2):  # fine refinement
            _, dx0, dy0, dth0 = best
            for dth in np.radians(np.arange(-2, 2.01, 0.5)) + dth0:
                for dx in np.arange(-0.03, 0.031, 0.005) + dx0:
                    for dy in np.arange(-0.03, 0.031, 0.005) + dy0:
                        sc = score(x0 + dx, y0 + dy, th0 + dth)
                        if sc < best[0]:
                            best = (sc, dx, dy, dth)
        _, dx, dy, dth = best
        return dict(dx=dx, dy=dy, dth=dth, used_global=used_global, ambiguous=ambiguous, rivals=rivals,
                    inlier_nominal=float((wall_dist(x0, y0, th0) < 0.04).mean()),
                    inlier_fit=float((wall_dist(x0 + dx, y0 + dy, th0 + dth) < 0.04).mean()), n=len(pts))

    # camera wall points 0.08-0.38 m (clutter in the arena also lands here)
    wall = []
    for _, d, _, p in frames:
        body = (p[..., 0] > -0.30) & (p[..., 0] < 0.22) & (np.abs(p[..., 1]) < 0.24)
        wall.append(p[(d > 0.15) & ~body & (p[..., 2] > 0.08) & (p[..., 2] < 0.38)][::4, :2])
    wall = np.concatenate(wall)
    cam_fit = fit_pose(wall, ar2['height'] > 0.3)
    lidar_fit = None
    scan_file = cap / 'scan.json'
    if scan_file.exists():
        sc_ = json.loads(scan_file.read_text())
        r = np.array([np.nan if v is None else v for v in sc_['ranges']], float)
        a = sc_['angle_min'] + np.arange(len(r)) * sc_['angle_increment']
        ok = np.isfinite(r) & (r > max(0.15, sc_['range_min'])) & (r < 4.0)
        # base_scan sits 0.036 m behind base_footprint (URDF scan_joint), scan plane z = 0.142 m:
        # walls (0.39 m) and bins (0.16 m) are both seen
        lidar_pts = np.c_[r[ok] * np.cos(a[ok]) - 0.036, r[ok] * np.sin(a[ok])]
        lidar_fit = fit_pose(lidar_pts, ar2['height'] > 0.14)
    fit = lidar_fit if lidar_fit is not None else cam_fit
    dx, dy, dth = fit['dx'], fit['dy'], fit['dth']
    bx, by, th = x0 + dx, y0 + dy, th0 + dth
    used_global, ambiguous, rivals = fit['used_global'], fit['ambiguous'], fit['rivals']
    inlier_nominal, inlier_fit = fit['inlier_nominal'], fit['inlier_fit']
    # camera walls at the chosen pose (cross-check; also used in the plot)
    occ = ar2['height'] > 0.3

    # ---- 2. seen floor vs predicted, from the fitted pose
    ar = P.build_arena(0.04)
    w = P.cell_weights(ar, 0.3)
    wm = w > 0
    XX, YY = np.meshgrid(ar['xs'], ar['ys'])
    (ax0, ax1), (ay0, ay1) = ar['area']
    wv = np.where((XX >= ax0) & (XX <= ax1) & (YY >= ay0) & (YY <= ay1), 0.0, w)
    Tb = np.eye(4)
    Tb[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
    Tb[:2, 3] = [bx, by]
    max_r = fx * P.CAN_DIAM / MIN_PX
    meas = np.zeros(w.shape, bool)
    pred = np.zeros(w.shape, bool)
    per = []
    for f, d, Mc, p in frames:
        M = Tb @ Mc
        pw = p @ Tb[:3, :3].T + Tb[:3, 3]
        rng = np.linalg.norm(pw - M[:3, 3], axis=-1)
        use = (d > 0.15) & (np.abs(pw[..., 2]) < 0.03) & ~gripper & (rng >= 0.25) & (rng <= max_r)
        i = (pw[use][:, 1] / 0.04).astype(int)
        j = (pw[use][:, 0] / 0.04).astype(int)
        k = (i >= 0) & (i < w.shape[0]) & (j >= 0) & (j < w.shape[1])
        mf = np.zeros(w.shape, bool)
        mf[i[k], j[k]] = True
        pf = P.frame_visibility(ar, M, cam, MIN_PX, 0.25, np.array([bx, by]), 0.21)
        per.append(round(float((mf & pf & wm).sum() / max(((mf | pf) & wm).sum(), 1)), 2))
        meas |= mf
        pred |= pf
    iou = float((meas & pred & wm).sum() / max(((meas | pred) & wm).sum(), 1))

    res = dict(
        capture=str(cap), planned_drawing_mm_deg=[round(y0 * 1000), round((W_SET - x0) * 1000), yaw0 - 90],
        fitted_drawing_mm_deg=[round(by * 1000), round((W_SET - bx) * 1000), round(math.degrees(th) - 90, 1)],
        offset_drawing_mm_deg=[round(dy * 1000), round(-dx * 1000), round(math.degrees(dth), 1)],
        pose_source='lidar' if lidar_fit is not None else 'camera walls',
        wall_inliers_4cm=dict(planned_pose=round(inlier_nominal, 3), fitted_pose=round(inlier_fit, 3)),
        camera_vs_lidar_mm_deg=None if lidar_fit is None else [
            round((cam_fit['dy'] - lidar_fit['dy']) * 1000), round(-(cam_fit['dx'] - lidar_fit['dx']) * 1000),
            round(math.degrees(cam_fit['dth'] - lidar_fit['dth']), 1)],
        pose_fit_reliable=bool(inlier_fit >= 0.9 and not used_global),
        pose_fit_note=('robot not near the planned spot; whole-arena search' +
                       (' found several matching poses (partial wall view), first shown' if ambiguous else '')
                       if used_global else ('low wall agreement' if inlier_fit < 0.9 else 'ok (near plan)')),
        global_candidates_drawing_mm_deg=[[round(r[2] * 1000), round((W_SET - r[1]) * 1000),
                                           round(math.degrees(r[3]) - 90, 1)] for r in rivals],
        iou=round(iou, 3), per_frame_iou=per,
        coverage_weighted=dict(measured=round(float((wv * meas).sum() / wv.sum()), 3),
                               predicted=round(float((wv * pred).sum() / wv.sum()), 3)),
        cells=dict(pred_only=int((pred & ~meas & wm).sum()), meas_only=int((meas & ~pred & wm).sum())))
    # robot-relative: how far the robot stands from the planned spot along its own planned heading
    hd = th0 - math.pi / 2                                   # planned heading in the drawing frame
    odx, ody = dy, -dx                                       # offset in the drawing frame (m)
    fwd = odx * math.cos(hd) + ody * math.sin(hd)
    left = -odx * math.sin(hd) + ody * math.cos(hd)
    turn = math.degrees(dth)
    res['robot_relative_offset'] = dict(forward_mm=round(fwd * 1000), left_mm=round(left * 1000),
                                        turned_left_deg=round(turn, 1))
    (cap / 'analysis.json').write_text(json.dumps(res, indent=1))
    # camera / base poses in the real SLAM map frame (drawing frame: X = set y, Y = W_SET - set x; map =
    # R(-2 deg)(drawing - (0.500, 0.562))) -> offline input for the C++ trash detector (trash_detect_offline)
    a = math.radians(-2.0)
    T_draw_set = np.array([[0, 1, 0, 0], [-1, 0, 0, W_SET], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    T_map_draw = np.eye(4)
    T_map_draw[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T_map_draw[:2, 3] = T_map_draw[:2, :2] @ -np.array([0.500, 0.562])
    T_map_set = T_map_draw @ T_draw_set
    (cap / 'camera_poses_map.json').write_text(json.dumps(dict(
        note='4x4 row-major; camera = camera_color_optical_frame; pose from ' + res['pose_source'],
        frames=[dict(idx=f['idx'], camera_in_map=(T_map_set @ Tb @ Mc).round(5).tolist(),
                     base_in_map=(T_map_set @ Tb).round(5).tolist()) for f, _, Mc, _ in frames]), indent=1))
    # floor-cell grids (4 cm, sim set frame) so several viewpoints can be combined
    np.savez_compressed(cap / 'analysis_grids.npz', measured=meas, predicted=pred, weights=wv, cell=0.04)
    print(json.dumps(res, indent=1))

    def say(v, pos, neg, unit):
        return f'{abs(v):.0f}{unit} {pos if v > 0 else neg}'
    ok = abs(fwd) < 0.02 and abs(left) < 0.02 and abs(turn) < 2.0
    if not res['pose_fit_reliable']:
        print(f"\n[주의] 위치 추정 신뢰 낮음: {res['pose_fit_note']} (벽 일치 {inlier_fit * 100:.0f}%)")
    print('\n로봇 기준 현재 위치: ' + ', '.join([
        say(fwd * 1000, '앞', '뒤', ' mm'), say(left * 1000, '왼쪽', '오른쪽', ' mm'),
        say(turn, '왼쪽으로 돌아감', '오른쪽으로 돌아감', '°')]))
    if ok:
        print('=> 계획 위치 ±2 cm / ±2° 안: 이 자리를 테이프로 표시하세요.')
    else:
        print('=> 맞추려면: ' + ', '.join(
            ([f'{"앞으" if fwd < 0 else "뒤"}로 {abs(fwd) * 1000:.0f} mm 이동'] if abs(fwd) >= 0.02 else []) +
            ([f'{"왼쪽" if left < 0 else "오른쪽"}으로 {abs(left) * 1000:.0f} mm 이동'] if abs(left) >= 0.02 else []) +
            ([f'제자리에서 {"왼쪽" if turn < 0 else "오른쪽"}으로 {abs(turn):.0f}° 회전'] if abs(turn) >= 2.0 else [])))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        plt.rcParams['font.family'] = 'NanumSquare'
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass
    img = np.ones(w.shape + (3,))
    img[~wm] = (0.45, 0.45, 0.5)
    img[pred & ~meas & wm] = (0.98, 0.7, 0.45)
    img[meas & ~pred & wm] = (0.55, 0.7, 0.98)
    img[meas & pred & wm] = (0.55, 0.85, 0.6)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(np.flipud(np.transpose(img, (1, 0, 2))), extent=[0, ar['H'], 0, W_SET], origin='lower')
    c, s = math.cos(th), math.sin(th)
    q = wall @ np.array([[c, s], [-s, c]]) + [bx, by]
    ax.scatter(q[:, 1], W_SET - q[:, 0], s=1, c='crimson')
    for (px, py, ph), col in (((y0, W_SET - x0, th0), 'k'), ((by, W_SET - bx, th), 'crimson')):
        ax.plot(px, py, 'o', color=col)
        ax.arrow(px, py, 0.15 * math.cos(ph - math.pi / 2), 0.15 * math.sin(ph - math.pi / 2), head_width=0.04,
                 color=col)
    ax.set_title(f'검정=계획 위치  빨강=벽으로 추정한 실제 위치 {res["fitted_drawing_mm_deg"]} (오차 {res["offset_drawing_mm_deg"]})\n'
                 f'초록=둘 다  주황=계산만  파랑=실측만   IoU {iou:.2f}   빨간 점=실측 벽', fontsize=10)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(cap / 'analysis.png', dpi=100)
    print(f'-> {cap}/analysis.png')


if __name__ == '__main__':
    main()
