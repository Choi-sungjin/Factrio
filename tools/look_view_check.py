#!/usr/bin/env python3
"""How much of the floor in front of the robot the wrist camera sees in the current arm posture, and how much
the gripper hides it (subscribe only: /rgbd/frame + /joint_states, never commands the robot).

For the mission's re-check after the approach (approach stops base_link `pick_standoff_m` = 0.22 m from the
target): projects the target point (x, y on the floor, base_footprint) and the 8 cm re-check disc into the
image with URDF FK of the measured joints, and marks depth pixels standing > 2 cm above the floor near it.
Saves color / depth / overlay + numbers to logs/look_check/<time>_<label>/.

  python3 tools/look_view_check.py --label can_lying_across            # target 0.22 m straight ahead
  python3 tools/look_view_check.py --label pet_left --y 0.05            # target 5 cm to the left

Overlay: red = gripper mask, yellow = re-check disc (filled where hidden), green = object pixels the camera
sees (> 2 cm above the floor, within 15 cm of the target), blue cross = target point.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'sim/tools'))
import plan_search_scan as P  # noqa: E402

JOINTS = ['joint1', 'joint2', 'joint3', 'joint4']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', required=True, help='e.g. can_standing, pet_lying_across')
    ap.add_argument('--x', type=float, default=0.22, help='target ahead of base_footprint (m)')
    ap.add_argument('--y', type=float, default=0.0, help='target to the left (m)')
    ap.add_argument('--radius', type=float, default=0.08, help='re-check disc radius (m), mission verify_radius_m')
    ap.add_argument('--out', type=Path, default=REPO / 'logs/look_check')
    args = ap.parse_args()

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from factrio_interfaces.msg import RgbdFrame
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node('look_view_check')
    st = dict(js=None, frame=None, n=0)
    node.create_subscription(JointState, '/joint_states', lambda m: st.__setitem__('js', m), 10)

    def on_frame(m):
        st['frame'] = m
        st['n'] += 1
    node.create_subscription(RgbdFrame, '/rgbd/frame', on_frame, QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
    t0 = time.time()
    while (st['js'] is None or st['n'] < 3) and time.time() - t0 < 20:   # 3rd frame: arm settled, fresh
        rclpy.spin_once(node, timeout_sec=0.1)
    if st['js'] is None or st['frame'] is None:
        raise SystemExit('no /joint_states or /rgbd/frame (bringup running? same ROS_DOMAIN_ID?)')
    d = dict(zip(st['js'].name, st['js'].position))
    q = [d[k] for k in JOINTS]
    grip = d.get('gripper_left_joint', float('nan'))
    fr = st['frame']
    node.destroy_node()
    rclpy.shutdown()

    color = cv2.imdecode(np.frombuffer(bytes(fr.color.data), np.uint8), cv2.IMREAD_COLOR)
    depth = cv2.imdecode(np.frombuffer(bytes(fr.depth.data), np.uint8), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
    h, w = depth.shape
    k = fr.camera_info.k
    s = w / fr.camera_info.width if fr.camera_info.width else 1.0
    fx, fy, cx, cy = k[0] * s, k[4] * s, k[2] * s, k[5] * s

    cam = P.CAMERAS['real']
    mask_fn = P.make_mask_fn([[(u * w / cam['w'], v * h / cam['h']) for u, v in poly] for poly in cam['mask']])
    vv, uu = np.mgrid[0:h, 0:w].astype(float)
    hidden = mask_fn(uu.ravel(), vv.ravel()).reshape(h, w)

    chain = P.load_chain(REPO / 'logs/sim_cache/waffle.urdf', 'camera_color_optical_frame')
    Mc = P.fk_batch(chain, np.array([q]))[0]           # camera in base_footprint
    Mi = np.linalg.inv(Mc)

    def project(pts):                                   # base_footprint (N, 3) -> pixels, in front?
        pc = pts @ Mi[:3, :3].T + Mi[:3, 3]
        z = pc[:, 2]
        return np.c_[fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy], z > 0.05, np.linalg.norm(pc, axis=1)

    # re-check disc on the floor: which part is in the image, which part is under the gripper
    rr = np.sqrt(np.random.default_rng(0).uniform(0, 1, 4000)) * args.radius
    aa = np.random.default_rng(1).uniform(0, 2 * math.pi, 4000)
    disc = np.c_[args.x + rr * np.cos(aa), args.y + rr * np.sin(aa), np.zeros_like(rr)]
    uv, front, rng = project(disc)
    inimg = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    ui, vi = np.clip(uv[:, 0].astype(int), 0, w - 1), np.clip(uv[:, 1].astype(int), 0, h - 1)
    under = inimg & hidden[vi, ui]
    in_range = inimg & (rng >= 0.15)                    # D435 minimum depth
    seen = inimg & ~under & (rng >= 0.15)
    centre_uv, _, centre_rng = project(np.array([[args.x, args.y, 0.0]]))

    # object pixels: depth points > 2 cm above the floor plane, within 15 cm of the target
    ray = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1)
    p = (ray * depth[..., None]) @ Mc[:3, :3].T + Mc[:3, 3]
    valid = (depth > 0.15) & ~hidden
    near = np.hypot(p[..., 0] - args.x, p[..., 1] - args.y) < 0.15
    floor = valid & near & (np.abs(p[..., 2]) < 0.03)
    z0 = float(np.median(p[..., 2][floor])) if floor.sum() > 50 else 0.0   # floor offset (URDF / sag)
    obj = valid & near & (p[..., 2] - z0 > 0.02) & (p[..., 2] - z0 < 0.30)

    ov = color.copy()
    red = np.zeros_like(ov)
    red[hidden] = (0, 0, 255)
    ov = cv2.addWeighted(ov, 1.0, red, 0.35, 0)
    ov[obj] = (0.4 * ov[obj] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    for (u, v), a, b in zip(uv[inimg], under[inimg], seen[inimg]):
        ov[int(v), int(u)] = (0, 200, 255) if not a else (0, 120, 160)
    if np.isfinite(centre_uv).all():
        cv2.drawMarker(ov, tuple(int(c) for c in centre_uv[0]), (255, 0, 0), cv2.MARKER_CROSS, 14, 2)

    res = dict(label=args.label, joints_rad=[round(v, 4) for v in q], gripper_m=round(grip, 4),
               target_base_m=[args.x, args.y], target_px=[round(float(c), 1) for c in centre_uv[0]],
               target_range_m=round(float(centre_rng[0]), 3),
               disc_in_image=round(float(inimg.mean()), 3), disc_under_gripper=round(float(under.sum() / max(inimg.sum(), 1)), 3),
               disc_seen_ratio=round(float(seen.mean()), 3), disc_closer_than_min_depth=round(float((inimg & ~in_range).mean()), 3),
               object_px_visible=int(obj.sum()), floor_offset_mm=round(z0 * 1000, 1),
               note='mission verify: found needs >= 25 object px; gone needs disc_seen_ratio >= 0.6')
    out = args.out / time.strftime(f'%Y%m%d-%H%M%S_{args.label}')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'color.jpg').write_bytes(bytes(fr.color.data))
    (out / 'depth.png').write_bytes(bytes(fr.depth.data))
    cv2.imwrite(str(out / 'overlay.jpg'), ov)
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(f'-> {out}/overlay.jpg')
    if abs(grip - 0.0192) > 0.003:
        print(f'[warn] gripper at {grip:.4f} m, the mask was traced open (0.0192 m)')


if __name__ == '__main__':
    main()
