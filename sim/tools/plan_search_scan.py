#!/usr/bin/env python3
"""Plan the floor-search scan: best start pose inside the green start area + wrist-camera sweep.

The base stays still; the arm holds a raised "search" posture per ring (joint2..4) and joint1 sweeps
stop-and-shoot headings. Every frame is projected onto the floor with the exact URDF camera chain
(base_link -> link5 -> camera_color_optical_frame) and the measured D435 intrinsics, so the score is
"which floor cells would the real wrist camera see well enough to detect a can".

Model (all in the arena set frame, metres, origin = SW corner post, +Y = North / bins):
  - walls / posts (0.39 m) and bins (0.16 m) from sim layout + mission_props block line of sight
  - a cell counts as seen if it projects inside the image, outside the gripper mask, between
    min_range and the range where a 53 mm can still spans `min_px` pixels, and is not hidden by
    walls or the robot body
  - cell weight: 0 within 4 cm of an obstacle (no item centre fits), `near_wall_weight` within
    15 cm (trash rarely touches walls), 1 elsewhere
  - time: settle+capture per frame, joint1 travel, posture change per ring

usage: python3 sim/tools/plan_search_scan.py [--camera real|sim] [--lam 0.004] [--out logs/search_plan]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parents[2]

# Measured on the real robot 2026-12-03 (/camera/color/camera_info, color_profile 424,240,15).
# Gripper masks (both fingers) traced from a live wrist frame (gripper open 0.0192 m); fixed in image space.
# 'sim' mask = pixels nearer than 0.2 m in Isaac wrist depth (sim gripper closed, fingers closer together).
CAMERAS = {
    'real': dict(w=424, h=240, fx=302.95, fy=302.70, cx=214.0, cy=122.95,
                 mask=[[(175, 119), (212, 119), (232, 160), (285, 190), (285, 239), (40, 239), (56, 220),
                        (132, 200), (160, 170)],
                       [(392, 112), (424, 112), (424, 239), (368, 239), (378, 175)]]),
    # Same sensor mode at 848x480 (2x the measured 424x240 intrinsics); verify with camera_info before use.
    'real848': dict(w=848, h=480, fx=605.90, fy=605.40, cx=428.0, cy=245.9,
                    mask=[[(350, 238), (424, 238), (464, 320), (570, 380), (570, 479), (80, 479), (112, 440),
                           (264, 400), (320, 340)],
                          [(784, 224), (848, 224), (848, 479), (736, 479), (756, 350)]]),
    'sim': dict(w=640, h=480, fx=457.6, fy=457.6, cx=320.0, cy=240.0,
                mask=[[(521, 371), (433, 359), (386, 312), (367, 228), (332, 228), (282, 347), (235, 350),
                       (184, 386), (178, 415), (503, 415), (503, 403)],
                      [(543, 229), (525, 285), (578, 415), (640, 415), (640, 264), (583, 228)],
                      [(445, 282), (439, 318), (448, 345), (495, 345), (504, 309), (489, 282)]]),
}
JOINTS = ('joint1', 'joint2', 'joint3', 'joint4')
# Narrowest of URDF (use_sim) and measured hardware limits, minus 0.05 rad margin.
Q_LIM = np.array([(-3.09, 3.09), (-2.05, 1.45), (-1.48, 1.45), (-1.15, 1.88)])
FOOTPRINT = np.array([[-0.205, -0.16], [0.125, -0.16], [0.125, 0.16], [-0.205, 0.16]])  # base_footprint
BODY_TOP_Z = 0.20       # robot body + LiDAR top (m)
CAN_DIAM = 0.053        # smallest trash width (m)


# ----------------------------------------------------------------------------- kinematics
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def load_chain(urdf: Path, tip: str, root: str = 'base_footprint'):
    joints = {j.find('child').get('link'): j for j in ET.parse(urdf).getroot().findall('joint')}
    chain, link = [], tip
    while link != root:
        j = joints[link]
        o = j.find('origin')
        fixed = np.eye(4)
        fixed[:3, :3] = _rpy(*map(float, o.get('rpy', '0 0 0').split()))
        fixed[:3, 3] = list(map(float, o.get('xyz', '0 0 0').split()))
        axis = None
        if j.get('type') == 'revolute':
            axis = np.array(list(map(float, j.find('axis').get('xyz').split())))
        chain.append((j.get('name'), fixed, axis))
        link = j.find('parent').get('link')
    return chain[::-1]


def fk_batch(chain, q: np.ndarray) -> np.ndarray:
    """q: (N, 4) joint1..4 -> (N, 4, 4) tip pose in base_footprint."""
    n = q.shape[0]
    M = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    for name, fixed, axis in chain:
        M = M @ fixed
        if axis is not None:
            a = q[:, JOINTS.index(name)]
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = np.eye(4)[None].repeat(n, 0)
            R[:, :3, :3] = (np.eye(3)[None] + np.sin(a)[:, None, None] * K
                            + (1 - np.cos(a))[:, None, None] * (K @ K))
            M = M @ R
    return M


# ----------------------------------------------------------------------------- arena
def build_arena(cell: float):
    layout = json.loads((REPO / 'sim/config/project3_arena_single_layout.json').read_text())
    props = json.loads((REPO / 'sim/config/mission_props.json').read_text())
    ox, oy = layout['sets']['set_1']['origin_sim_m']
    W, H = (v / 1000.0 for v in layout['single_arena_post_span_mm'])
    nx, ny = int(round(W / cell)), int(round(H / cell))
    xs = (np.arange(nx) + 0.5) * cell
    ys = (np.arange(ny) + 0.5) * cell
    height = np.zeros((ny, nx))                       # obstacle top height per cell (0 = free floor)

    def stamp(cx, cy, sx, sy, h):
        m = (np.abs(xs[None, :] - cx) <= sx / 2 + cell / 2) & (np.abs(ys[:, None] - cy) <= sy / 2 + cell / 2)
        height[m] = np.maximum(height[m], h)

    for b in layout['collision_boxes']:
        stamp(b['center'][0] - ox, b['center'][1] - oy, max(b['size'][0], 0.02), max(b['size'][1], 0.02),
              b['size'][2])
    for b in props['bins']:
        bx, by = (v / 1000.0 for v in b['xy_mm'])
        rot = abs(math.sin(math.radians(b['yaw_deg']))) > 0.5
        stamp(bx, by, 0.196 if rot else 0.246, 0.246 if rot else 0.196, 0.16)
    # outside the wall ring is not floor
    inside = (xs[None, :] > 0) & (xs[None, :] < W) & (ys[:, None] > 0) & (ys[:, None] < H)
    zone = props['robot_start_zone_mm_deg']
    return dict(xs=xs, ys=ys, cell=cell, height=height, inside=inside, W=W, H=H,
                area=[[v / 1000.0 for v in zone['area_mm']['x']], [v / 1000.0 for v in zone['area_mm']['y']]],
                yaw_range=zone['yaw_range_deg'])


def cell_weights(arena, near_wall_weight: float):
    free = (arena['height'] == 0) & arena['inside']
    d = distance_transform_edt(free) * arena['cell']
    w = np.where(d < 0.04, 0.0, np.where(d < 0.15, near_wall_weight, 1.0))
    return np.where(free, w, 0.0)


# ----------------------------------------------------------------------------- search postures
def search_postures(chain_cam, chain_keys, pitches_deg):
    """For each target optical-axis pitch, the highest collision-free (joint2, joint3, joint4)."""
    g2 = np.arange(Q_LIM[1, 0], Q_LIM[1, 1], 0.04)
    g3 = np.arange(Q_LIM[2, 0], Q_LIM[2, 1], 0.04)
    g4 = np.arange(Q_LIM[3, 0], Q_LIM[3, 1], 0.04)
    q = np.array(list(itertools.product([0.0], g2, g3, g4)))
    cam = fk_batch(chain_cam, q)
    z_axis = cam[:, :3, 2]
    pitch = np.degrees(np.arcsin(np.clip(-z_axis[:, 2], -1, 1)))
    cz = cam[:, 2, 3]
    ok = cz > 0.25
    for ch in chain_keys:                         # every arm keypoint above the body / floor
        p = fk_batch(ch, q)[:, :3, 3]
        over_body = (p[:, 0] > -0.24) & (p[:, 0] < 0.16) & (np.abs(p[:, 1]) < 0.19)
        ok &= np.where(over_body, p[:, 2] > BODY_TOP_Z + 0.03, p[:, 2] > 0.06)
    out = []
    for target in pitches_deg:
        sel = ok & (np.abs(pitch - target) < 1.5)
        if not sel.any():
            continue
        i = np.flatnonzero(sel)[np.argmax(cz[sel])]
        out.append(dict(pitch_deg=float(target), q=q[i].tolist(), cam_z=float(cz[i])))
    return out


# ----------------------------------------------------------------------------- visibility
def frame_visibility(arena, cam_world, camera, min_px, min_range, body_xy, body_r):
    """Boolean (ny, nx) of cells seen by one camera pose (4x4 in arena frame)."""
    xs, ys = np.meshgrid(arena['xs'], arena['ys'])
    P = np.stack([xs, ys, np.zeros_like(xs)], -1).reshape(-1, 3)
    R, t = cam_world[:3, :3], cam_world[:3, 3]
    pc = (P - t) @ R                                  # world -> optical (z forward)
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = camera['fx'] * pc[:, 0] / z + camera['cx']
        v = camera['fy'] * pc[:, 1] / z + camera['cy']
    rng = np.linalg.norm(P - t, axis=1)
    max_range = camera['fx'] * CAN_DIAM / min_px
    seen = (z > 0.05) & (u >= 0) & (u < camera['w']) & (v >= 0) & (v < camera['h'])
    seen &= (rng >= min_range) & (rng <= max_range)
    seen &= ~camera['mask_fn'](u, v)
    # line of sight: sample the ray, blocked where ray height < obstacle height
    idx = np.flatnonzero(seen)
    if idx.size:
        s = np.linspace(0.05, 0.97, 28)[None, :, None]
        pts = t[None, None, :] + s * (P[idx][:, None, :] - t[None, None, :])
        ix = np.clip((pts[..., 0] / arena['cell']).astype(int), 0, len(arena['xs']) - 1)
        iy = np.clip((pts[..., 1] / arena['cell']).astype(int), 0, len(arena['ys']) - 1)
        blocked = (arena['height'][iy, ix] > pts[..., 2]).any(1)
        # robot body: ray at body-top height inside the body disc
        sb = (t[2] - BODY_TOP_Z) / max(t[2], 1e-6)
        if 0 < sb < 1:
            q = t[None, :2] + sb * (P[idx, :2] - t[None, :2])
            blocked |= np.linalg.norm(q - body_xy[None], axis=1) < body_r
        seen[idx[blocked]] = False
    return seen.reshape(xs.shape)


def make_mask_fn(polys):
    from matplotlib.path import Path as MPath
    paths = [MPath(np.array(p, float)) for p in polys]

    def fn(u, v):
        out = np.zeros(u.shape, bool)
        good = np.isfinite(u) & np.isfinite(v)
        pts = np.stack([u[good], v[good]], 1)
        hit = np.zeros(len(pts), bool)
        for path in paths:
            hit |= path.contains_points(pts)
        out[good] = hit
        return out
    return fn


# ----------------------------------------------------------------------------- sweep search
def viewpoint_frames(arena, weights, postures, headings, chain_cam, cam, args, bx, by):
    """V[posture][heading] = flat bool of weighted floor cells seen from base (bx, by), yaw 0."""
    wmask = weights > 0
    body_xy = np.array([bx, by])
    Tb = np.eye(4)
    Tb[:2, 3] = [bx, by]
    V = []
    for p in postures:
        q = np.array([[math.radians(((h + 180) % 360) - 180), *p['q'][1:]] for h in headings])
        Mc = fk_batch(chain_cam, q)
        V.append([(frame_visibility(arena, Tb @ Mc[i], cam, args.min_px, args.min_range, body_xy, 0.21)
                   & wmask).ravel() for i in range(len(headings))])
    return V


def union(V, rings, shape=None):
    m = np.zeros_like(V[0][0])
    for r, ks in rings:
        for k in ks:
            m |= V[r][k]
    return m if shape is None else m.reshape(shape)


def best_sweeps(V, wvec, headings_deg, args, seen0=None, top=8, seeds2=20):
    """Best 1-2 ring sweeps at one base pose. Coverage counts the union with `seen0` (earlier scans).

    Arcs are evenly strided runs of headings spanning <= 300 deg (joint1 range); each arc's union is
    built incrementally so every candidate costs one OR.
    """
    n_head = len(headings_deg)
    step = headings_deg[1] - headings_deg[0]
    total = float(wvec.sum())
    base0 = np.zeros_like(V[0][0]) if seen0 is None else seen0.copy()

    def ring_time(n_frames, stride):
        return (args.ring_change_s + n_frames * args.frame_s
                + math.radians((n_frames - 1) * stride * step) / args.joint1_rps)

    def arcs(ring, base):
        for start in range(n_head):
            for stride in (1, 2, 3):
                m = base.copy()
                ks = []
                for i in range(n_head // stride):
                    if i * stride * step > 300:
                        break
                    k = (start + i * stride) % n_head
                    m |= V[ring][k]
                    ks.append(k)
                    yield m, list(ks), stride

    first = []
    for r in range(len(V)):
        for m, ks, stride in arcs(r, base0):
            c = float(wvec @ m) / total
            t = ring_time(len(ks), stride)
            first.append((c - args.lam * t, c, t, [(r, ks)]))
    first.sort(key=lambda x: -x[0])
    results = first[:top * 4]
    for _, c1, t1, rings in first[:seeds2]:
        m1 = base0 | union(V, rings)
        for r2 in range(len(V)):
            if r2 == rings[0][0]:
                continue
            for m, ks, stride in arcs(r2, m1):
                c = float(wvec @ m) / total
                t = t1 + ring_time(len(ks), stride)
                results.append((c - args.lam * t, c, t, rings + [(r2, ks)]))
    results.sort(key=lambda x: -x[0])
    return results[:top]


def sweep_yaw_joint1(rings, headings, yaw_options):
    """Pick the base yaw (from options) that centres the sweep, return (yaw, joint1 lists) or None."""
    all_h = [headings[k] for _, ks in rings for k in ks]
    mid = math.degrees(math.atan2(np.mean(np.sin(np.radians(all_h))), np.mean(np.cos(np.radians(all_h)))))
    yaw = min(yaw_options, key=lambda y: abs(((y - mid + 180) % 360) - 180))
    j1 = [[round(math.radians(((headings[k] - yaw + 180) % 360) - 180), 4) for k in ks] for _, ks in rings]
    if max(abs(a) for ring in j1 for a in ring) > Q_LIM[0, 1]:
        return None
    return float(yaw), j1


def safe_centres(arena, weights, clear, robot_r):
    """Base centres whose robot disc touches neither obstacles nor any unscanned trash-capable floor."""
    cell = arena['cell']
    obstacle = (arena['height'] > 0) | ~arena['inside']
    unscanned = (weights > 0) & ~clear
    d_obs = distance_transform_edt(~obstacle) * cell
    d_uns = distance_transform_edt(~unscanned) * cell
    return (d_obs >= robot_r + 0.03) & (d_uns >= robot_r + 0.02)


def geodesic(safe, start_ij):
    """8-connected BFS path length (cells) over `safe`; inf where unreachable."""
    from collections import deque
    dist = np.full(safe.shape, np.inf)
    if not safe[start_ij]:
        return dist
    dist[start_ij] = 0.0
    dq = deque([start_ij])
    nbr = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
           (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while dq:
        i, j = dq.popleft()
        for di, dj, w in nbr:
            a, b = i + di, j + dj
            if 0 <= a < safe.shape[0] and 0 <= b < safe.shape[1] and safe[a, b] and dist[a, b] > dist[i, j] + w:
                dist[a, b] = dist[i, j] + w
                dq.append((a, b))
    return dist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', choices=list(CAMERAS), default='real')
    ap.add_argument('--urdf', type=Path, default=REPO / 'logs/sim_cache/waffle.urdf')
    ap.add_argument('--cell', type=float, default=0.04)
    ap.add_argument('--pos-step', type=float, default=0.06, help='start-position grid step (m)')
    ap.add_argument('--yaw-step', type=float, default=15.0)
    ap.add_argument('--head-step', type=float, default=15.0, help='joint1 heading grid (deg)')
    ap.add_argument('--pitches', default='25,30,35,40,45,50,55,60,65,70,75,80')
    ap.add_argument('--min-px', type=float, default=13.0,
                    help='min can width in px; sim 2026-12-03: depth detector hit every visible item, smallest 13 px')
    ap.add_argument('--min-range', type=float, default=0.25, help='D435 depth min range (m)')
    ap.add_argument('--near-wall-weight', type=float, default=0.3)
    ap.add_argument('--frame-s', type=float, default=0.7, help='settle + capture per frame (s)')
    ap.add_argument('--joint1-rps', type=float, default=1.0)
    ap.add_argument('--ring-change-s', type=float, default=1.5)
    ap.add_argument('--lam', type=float, default=0.004, help='coverage traded per second of scan')
    ap.add_argument('--viewpoints', type=int, choices=(1, 2), default=2,
                    help='2 = scan at start, drive only over scanned floor, scan again')
    ap.add_argument('--k1', type=int, default=4, help='start candidates expanded with a 2nd viewpoint')
    ap.add_argument('--pos2-step', type=float, default=0.12)
    ap.add_argument('--pitches2', default='35,45,60,70,80', help='postures tried at the 2nd viewpoint')
    ap.add_argument('--drive-mps', type=float, default=0.15)
    ap.add_argument('--drive-overhead-s', type=float, default=3.0, help='stow arm, turn, settle')
    ap.add_argument('--robot-r', type=float, default=0.22)
    ap.add_argument('--out', type=Path, default=REPO / 'logs/search_plan')
    args = ap.parse_args()

    cam = dict(CAMERAS[args.camera])
    cam['mask_fn'] = make_mask_fn(cam['mask'])
    chain_cam = load_chain(args.urdf, 'camera_color_optical_frame')
    chain_keys = [load_chain(args.urdf, l) for l in ('link4', 'link5', 'end_effector_link', 'camera_link')]
    arena = build_arena(args.cell)
    weights = cell_weights(arena, args.near_wall_weight)
    shape = weights.shape
    XX, YY = np.meshgrid(arena['xs'], arena['ys'])
    (ax0, ax1), (ay0, ay1) = arena['area']
    start_zone = (XX >= ax0) & (XX <= ax1) & (YY >= ay0) & (YY <= ay1)
    wvec = np.where(start_zone, 0.0, weights).ravel()      # the start area holds the robot, not trash

    postures = search_postures(chain_cam, chain_keys, [float(p) for p in args.pitches.split(',')])
    print(f'[plan] camera={args.camera} max_range={cam["fx"] * CAN_DIAM / args.min_px:.2f} m, '
          f'{len(postures)} search postures:')
    for p in postures:
        print(f'   pitch {p["pitch_deg"]:4.0f} deg  cam_z {p["cam_z"]:.3f} m  q2..4 '
              f'{np.round(p["q"][1:], 3).tolist()}')
    headings = np.arange(0.0, 360.0, args.head_step)

    # ---- stage 1: start pose inside the green area
    stage1 = []
    for bx in np.arange(ax0, ax1 + 1e-9, args.pos_step):
        for by in np.arange(ay0, ay1 + 1e-9, args.pos_step):
            y0, y1 = arena['yaw_range']
            fit = []
            for yaw in np.arange(y0, y1 + 1e-9, args.yaw_step):     # start facing into the arena
                c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                corners = FOOTPRINT @ np.array([[c, s], [-s, c]]) + [bx, by]
                if (corners[:, 0].min() >= ax0 and corners[:, 0].max() <= ax1 and
                        corners[:, 1].min() >= ay0 and corners[:, 1].max() <= ay1):
                    fit.append(float(yaw))
            if not fit:
                continue
            V = viewpoint_frames(arena, weights, postures, headings, chain_cam, cam, args, bx, by)
            for score, cov, t, rings in best_sweeps(V, wvec, headings, args, top=3):
                yj = sweep_yaw_joint1(rings, headings, fit)
                if yj:
                    stage1.append(dict(score=score, coverage=cov, time_s=t, bxy=(bx, by), yaw=yj[0], j1=yj[1],
                                       rings=rings, seen=union(V, rings, shape)))
        print(f'[plan] stage1 x={bx:.2f}  best {max((b["score"] for b in stage1), default=0):.3f}', flush=True)
    stage1.sort(key=lambda b: -b['score'])

    plans = [dict(viewpoints=[b]) for b in stage1[:10]]
    # ---- stage 2: second viewpoint reachable over scanned floor only
    if args.viewpoints == 2:
        postures2 = [p for p in postures if p['pitch_deg'] in {float(v) for v in args.pitches2.split(',')}]
        seen_pos, firsts = set(), []
        for b in stage1:                                   # k1 distinct start positions
            if b['bxy'] not in seen_pos:
                seen_pos.add(b['bxy'])
                firsts.append(b)
            if len(firsts) == args.k1:
                break
        for b1 in firsts:
            clear = b1['seen'] | start_zone
            safe = safe_centres(arena, weights, clear, args.robot_r)
            i0 = (int(b1['bxy'][1] / args.cell), int(b1['bxy'][0] / args.cell))
            safe[max(i0[0] - 2, 0):i0[0] + 3, max(i0[1] - 2, 0):i0[1] + 3] = True   # robot already there
            dist = geodesic(safe, i0)
            stride = max(1, int(round(args.pos2_step / args.cell)))
            best2 = None
            for i in range(0, shape[0], stride):
                for j in range(0, shape[1], stride):
                    if not np.isfinite(dist[i, j]) or dist[i, j] * args.cell < 0.2:
                        continue
                    bx, by = arena['xs'][j], arena['ys'][i]
                    travel = dist[i, j] * args.cell / args.drive_mps + args.drive_overhead_s
                    V2 = viewpoint_frames(arena, weights, postures2, headings, chain_cam, cam, args, bx, by)
                    for score, cov, t, rings in best_sweeps(V2, wvec, headings, args,
                                                            seen0=b1['seen'].ravel(), top=1, seeds2=8):
                        total_t = b1['time_s'] + travel + t
                        sc = cov - args.lam * total_t
                        yj = sweep_yaw_joint1(rings, headings, list(np.arange(0.0, 360.0, args.yaw_step)))
                        if yj and (best2 is None or sc > best2['score']):
                            best2 = dict(score=sc, coverage=cov, time_s=t, travel_s=travel,
                                         path_m=dist[i, j] * args.cell, bxy=(bx, by), yaw=yj[0], j1=yj[1],
                                         rings=[(r, ks) for r, ks in rings], postures=postures2,
                                         seen=union(V2, rings, shape))
            if best2:
                plans.append(dict(viewpoints=[b1, best2], total_score=best2['score'],
                                  total_coverage=best2['coverage'],
                                  total_time_s=b1['time_s'] + best2['travel_s'] + best2['time_s']))
            print(f'[plan] stage2 from start {np.round(b1["bxy"], 2).tolist()}: '
                  f'{"none reachable" if not best2 else "%.1f%% in %.1f s" % (best2["coverage"] * 100, plans[-1]["total_time_s"])}',
                  flush=True)

    for p in plans:
        p.setdefault('total_score', p['viewpoints'][0]['score'])
        p.setdefault('total_coverage', p['viewpoints'][0]['coverage'])
        p.setdefault('total_time_s', p['viewpoints'][0]['time_s'])
    plans.sort(key=lambda p: -p['total_score'])

    def export(p):
        out = dict(score=round(p['total_score'], 4), coverage=round(p['total_coverage'], 4),
                   time_s=round(p['total_time_s'], 1), viewpoints=[])
        for n, v in enumerate(p['viewpoints']):
            pst = v.get('postures', postures)
            out['viewpoints'].append(dict(
                base_set_mm_deg=[round(v['bxy'][0] * 1000), round(v['bxy'][1] * 1000), v['yaw']],
                scan_time_s=round(v['time_s'], 1),
                **({'drive_m': round(v['path_m'], 2), 'drive_s': round(v['travel_s'], 1)} if n else {}),
                rings=[dict(pitch_deg=pst[r]['pitch_deg'], q234=[round(x, 4) for x in pst[r]['q'][1:]],
                            joint1_rad=j) for (r, _), j in zip(v['rings'], v['j1'])]))
        return out

    args.out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(plans[:5]):
        e = export(p)
        print(f'#{i + 1} score {e["score"]:.3f} coverage {e["coverage"] * 100:.1f}% time {e["time_s"]} s  ' +
              '  ->  '.join(f'{v["base_set_mm_deg"]} ' +
                            '|'.join(f'p{r["pitch_deg"]:.0f}x{len(r["joint1_rad"])}' for r in v['rings'])
                            for v in e['viewpoints']))
    meta = dict(camera=args.camera, intrinsics={k: CAMERAS[args.camera][k] for k in ('w', 'h', 'fx', 'fy', 'cx', 'cy')},
                min_px=args.min_px, max_range_m=cam['fx'] * CAN_DIAM / args.min_px, cell_m=args.cell,
                frame='arena set frame, mm from SW corner post (+Y north); joint1 relative to base yaw',
                sim_world_offset_m=json.loads((REPO / 'sim/config/project3_arena_single_layout.json')
                                              .read_text())['sets']['set_1']['origin_sim_m'])
    (args.out / 'search_plan.json').write_text(json.dumps(dict(meta=meta, plans=[export(p) for p in plans[:10]]),
                                                         indent=1))
    if plans:
        render(arena, weights, start_zone, plans[0], args.out / 'search_plan.png', export(plans[0]))
    print(f'[plan] wrote {args.out}/search_plan.json (+ .png)')


def render(arena, weights, start_zone, plan, path, e):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    vps = plan['viewpoints']
    img = np.ones(weights.shape + (3,))
    img[weights == 0] = (0.35, 0.35, 0.4)
    floor = (weights > 0) & ~start_zone
    img[floor] = (0.95, 0.55, 0.5)
    img[(weights > 0) & start_zone] = (0.93, 0.93, 0.9)
    colours = [(0.55, 0.85, 0.6), (0.55, 0.7, 0.95)]
    for v, col in zip(vps, colours):
        img[floor & v['seen'] & ~(img == colours[0]).all(-1)] = col
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.imshow(img, origin='lower', extent=[0, arena['W'], 0, arena['H']])
    (ax0, ax1), (ay0, ay1) = arena['area']
    ax.add_patch(plt.Rectangle((ax0, ay0), ax1 - ax0, ay1 - ay0, fill=False, ec='teal', lw=1.5, ls='--'))
    for n, v in enumerate(vps):
        bx, by = v['bxy']
        yaw = math.radians(v['yaw'])
        c, s = math.cos(yaw), math.sin(yaw)
        ax.add_patch(plt.Polygon(FOOTPRINT @ np.array([[c, s], [-s, c]]) + [bx, by], fill=False, ec='k', lw=1.5))
        ax.arrow(bx, by, 0.15 * c, 0.15 * s, head_width=0.04, color='k')
        ax.text(bx + 0.05, by - 0.12, f'V{n + 1}', fontsize=10, weight='bold')
    if len(vps) == 2:
        ax.plot([vps[0]['bxy'][0], vps[1]['bxy'][0]], [vps[0]['bxy'][1], vps[1]['bxy'][1]], 'k:', lw=1)
    ax.set_title(f'coverage {e["coverage"] * 100:.1f}%  total {e["time_s"]} s\n'
                 'green=V1 scan  blue=V2 scan  red=missed  grey=wall/bin  white=start area', fontsize=9)
    ax.set_xlabel('x (m, set frame)')
    ax.set_ylabel('y (m)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == '__main__':
    main()
