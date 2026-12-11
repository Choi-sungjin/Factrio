#!/usr/bin/env python3
"""Run one viewpoint of the floor-search scan on the robot and save what the wrist camera saw.

Reads sim/config/search_scan_plan.json (plans[0]), moves the arm through every ring posture x joint1
heading of the chosen viewpoint (stop-and-shoot), and saves per frame: color jpg, aligned depth png
(16-bit mm) and the measured joint angles. The base never moves; place the robot at the viewpoint first.
Finishes in the `look` pose (jog.yaml). Ctrl+C holds the arm where it is.

Speed/limits follow factrio_manipulation/config/jog.yaml (0.9 rad/s + 0.45 s ramp, hardware limits).
Uses the same motion lock as the shortcuts.bash arm presets, so it refuses to run while `lk`/`hm`/jog run.

usage (robot PC terminal, after `source scripts/ros_env.sh`):
  python3 tools/search_scan_check.py --viewpoint 1 --dry-run   # print the sequence only
  python3 tools/search_scan_check.py --viewpoint 1             # move + capture
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4']
LOWER = [-3.1032, -2.0985, -1.5324, -1.1965]          # jog.yaml measured hardware limits
UPPER = [3.0986, 1.5064, 1.5064, 1.9313]
MARGIN = 0.03
MAX_VEL, RAMP, T_MIN, T_MAX = 0.90, 0.45, 0.50, 4.50  # jog.yaml preset timing
POSE_LOOK = [0.0169, -0.9173, 0.5952, 0.9403]
GRIPPER_OPEN = 0.0192                                 # search masks were traced with the gripper open


def sequence(plan_path: Path, viewpoint: int):
    plan = json.loads(plan_path.read_text())['plans'][0]
    vp = plan['viewpoints'][viewpoint - 1]
    seq = []
    for ring in vp['rings']:
        for j1 in ring['joint1_rad']:
            q = [j1, *ring['q234']]
            for i, v in enumerate(q):
                if not LOWER[i] + MARGIN <= v <= UPPER[i] - MARGIN:
                    raise SystemExit(f'{JOINTS[i]}={v:.3f} outside hardware limits + margin; refusing')
            seq.append(dict(pitch_deg=ring['pitch_deg'], q=q))
    return vp, seq


def duration(q0, q1):
    return min(T_MAX, max(T_MIN, max(abs(a - b) for a, b in zip(q0, q1)) / MAX_VEL + RAMP))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--viewpoint', type=int, choices=(1, 2), required=True)
    ap.add_argument('--plan', type=Path, default=REPO / 'sim/config/search_scan_plan.json')
    ap.add_argument('--out', type=Path, default=REPO / 'logs/search_check')
    ap.add_argument('--settle-s', type=float, default=0.3, help='extra wait after the arm is still')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    vp, seq = sequence(args.plan, args.viewpoint)
    xs, ys, yaw = vp['base_set_mm_deg']
    # drawing frame (설치도, bins on the right wall): X = sim y, Y = 1862 - sim x, heading = sim yaw - 90
    print(f'viewpoint {args.viewpoint}: place the wheel-axle centre at drawing X {ys:.0f} mm, Y {1862 - xs:.0f} mm, '
          f'heading {yaw - 90:+.0f} deg (sim set frame {vp["base_set_mm_deg"]}; see sim/config/search_start_pose.png)')
    for i, s in enumerate(seq):
        print(f'  {i:2d} pitch {s["pitch_deg"]:4.0f}  joint1 {math.degrees(s["q"][0]):6.1f} deg  '
              f'q = {[round(v, 3) for v in s["q"]]}')
    if args.dry_run:
        return

    import numpy as np
    import rclpy
    from builtin_interfaces.msg import Duration
    from rclpy.qos import qos_profile_sensor_data
    from factrio_interfaces.msg import RgbdFrame
    from sensor_msgs.msg import JointState, LaserScan
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    lock = open(f'/tmp/factrio-motion-domain-{os.environ.get("ROS_DOMAIN_ID", "default")}.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another arm motion (lk/hm/jog) holds the motion lock; stop it first')

    out = args.out / time.strftime(f'%Y%m%d-%H%M%S-vp{args.viewpoint}')
    out.mkdir(parents=True, exist_ok=True)
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # keep the context alive on Ctrl+C
    node = rclpy.create_node('search_scan_check')
    state = dict(js=None, frame=None)
    counts = dict(frame=0)
    scans = []

    def on_image(key):
        def cb(m):
            state[key] = m
            counts[key] += 1
        return cb
    node.create_subscription(JointState, '/joint_states', lambda m: state.__setitem__('js', m), 10)
    # robot-side rgbd_relay: jpeg color + 16-bit png aligned depth, same stamp, 5 Hz (~5 Mbit/s). The raw
    # aligned depth topic is ~24 Mbit/s and saturates the robot Wi-Fi (frames and scans get dropped).
    node.create_subscription(RgbdFrame, '/rgbd/frame', on_image('frame'), rclpy.qos.QoSProfile(
        depth=2, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(LaserScan, '/scan', scans.append, qos_profile_sensor_data)
    arm = node.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
    grip = node.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)

    def spin(sec):
        t = time.time()
        while time.time() - t < sec:
            rclpy.spin_once(node, timeout_sec=0.02)

    def joints():
        d = dict(zip(state['js'].name, state['js'].position))
        return [d[k] for k in JOINTS]

    def send(pub, names, q, sec):
        msg = JointTrajectory()
        msg.joint_names = names
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1) * 1e9))
        msg.points = [pt]
        pub.publish(msg)

    def err(q):
        return max(abs(a - b) for a, b in zip(joints(), q))

    def move(q):
        """Send q, wait for it; resend once if something else (e.g. bringup's home move) preempted it."""
        for attempt in (1, 2):
            sec = duration(joints(), q)
            send(arm, JOINTS, q, sec)
            t0 = time.time()
            while time.time() - t0 < sec + 2.0:
                spin(0.05)
                if err(q) < 0.03 and time.time() - t0 >= sec:
                    return True
            print(f'  [warn] target not reached (max joint error {err(q):.3f} rad), attempt {attempt}', flush=True)
        return False

    def wait_arm_still(timeout=15.0, still_s=1.0, tol=0.002):
        """Wait until no joint moved more than `tol` rad for `still_s` (also covers bringup's home move)."""
        last, still_since, t0 = joints(), time.time(), time.time()
        while time.time() - t0 < timeout:
            spin(0.05)
            cur = joints()
            if max(abs(a - b) for a, b in zip(cur, last)) > tol:
                still_since = time.time()
            last = cur
            if time.time() - still_since >= still_s:
                return True
        return False

    t0 = time.time()
    while (state['js'] is None or arm.get_subscription_count() == 0) and time.time() - t0 < 15:
        spin(0.1)
    if state['js'] is None or arm.get_subscription_count() == 0:
        raise SystemExit('no /joint_states or /arm_controller subscriber: is the bringup (sbr) running?')

    meta = dict(plan=str(args.plan), viewpoint=args.viewpoint, base_set_mm_deg=vp['base_set_mm_deg'], frames=[])
    try:
        if not wait_arm_still():
            print('  [warn] arm still moving after 15 s; starting anyway', flush=True)
        # LiDAR scans while the base is still: the analyzer localises the robot from these (360 deg walls)
        scans.clear()
        t1 = time.time()
        while len(scans) < 10 and time.time() - t1 < 5:
            spin(0.05)
        if scans:
            r = np.array([sc.ranges for sc in scans if len(sc.ranges) == len(scans[0].ranges)], float)
            r[~np.isfinite(r)] = np.nan
            sc0 = scans[0]
            (out / 'scan.json').write_text(json.dumps(dict(
                frame_id=sc0.header.frame_id, angle_min=sc0.angle_min, angle_increment=sc0.angle_increment,
                range_min=sc0.range_min, range_max=sc0.range_max, n_scans=len(r),
                ranges=[None if not np.isfinite(v) else round(float(v), 4) for v in np.nanmedian(r, 0)])))
            print(f'  saved LiDAR ({len(r)} scans, median) for localisation', flush=True)
        else:
            print('  [warn] no /scan received; the analyzer falls back to camera walls', flush=True)
        send(grip, ['gripper_left_joint'], [GRIPPER_OPEN], 0.8)
        spin(1.0)
        for i, s in enumerate(seq):
            reached = move(s['q'])
            # wait until the arm has really stopped (it can still swing inside the 0.03 rad target band),
            # then use only images stamped after that moment -> no motion blur, joints match the image
            if not wait_arm_still(timeout=5.0, still_s=0.3, tol=0.0017):
                print('  [warn] arm still moving after 5 s', flush=True)
            spin(args.settle_s)
            # robot and PC clocks may differ, so go by arrival order: skip the first image pair that
            # arrives after the stop (may have been exposed while moving), keep the next one
            n0 = counts['frame']
            t1 = time.time()
            while time.time() - t1 < 5 and counts['frame'] < n0 + 2:
                spin(0.03)
            q_meas = joints()
            rec = dict(idx=i, pitch_deg=s['pitch_deg'], q_cmd=s['q'], q_meas=q_meas, reached=reached)
            fr = state['frame'] if counts['frame'] >= n0 + 2 else None
            if fr is not None:
                (out / f'{i:02d}_color.jpg').write_bytes(bytes(fr.color.data))
                (out / f'{i:02d}_depth.png').write_bytes(bytes(fr.depth.data))   # 16UC1 png, mm
            rec['saved'] = fr is not None
            meta['frames'].append(rec)
            print(f'[{i:2d}/{len(seq)}] pitch {s["pitch_deg"]:.0f} joint1 {math.degrees(q_meas[0]):6.1f} deg '
                  f'saved={rec["saved"]}' + ('' if reached else '  NOT AT TARGET'), flush=True)
        print('done -> returning to look pose')
        move(POSE_LOOK)
    except KeyboardInterrupt:
        send(arm, JOINTS, joints(), 0.5)      # hold where it is
        print('interrupted: arm holding current pose')
    finally:
        (out / 'meta.json').write_text(json.dumps(meta, indent=1))
        print(f'saved {len(meta["frames"])} frames to {out}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
