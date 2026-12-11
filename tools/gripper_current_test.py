#!/usr/bin/env python3
"""Gripper Present Current (/joint_states effort of gripper_left_joint, A) empty vs. holding, for grasp_current_min_a.

Needs the driver that exports the gripper effort (turtlebot3_manipulation_hardware get_gripper_current) and
factrio_description with the effort state interface; check first:  ros2 topic echo /joint_states --once
Only the gripper moves (open 19.2 mm / close -8.4 mm, as mission_node). Put the arm somewhere a hand can reach (st).

  python3 tools/gripper_current_test.py --trials 3 --label paper,can,pet

Each trial: open -> close empty -> (Enter after putting an item between the fingers) close on the item -> open.
Per close it records 1.5 s of samples after the fingers stop. Raw samples + summary:
logs/gripper_current/<stamp>/{samples.csv,summary.json}
"""
import argparse
import csv
import json
import math
import os
import statistics
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

OPEN_M = 0.0192
CLOSE_M = -0.0084


class GripperCurrent(Node):
    def __init__(self):
        super().__init__('gripper_current_test')
        self.lock = threading.Lock()
        self.pos = None
        self.cur = None
        self.rec = None
        self.pub = self.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, qos_profile_sensor_data)

    def on_js(self, m):
        if 'gripper_left_joint' not in m.name:
            return
        i = m.name.index('gripper_left_joint')
        pos = m.position[i] if i < len(m.position) else float('nan')
        cur = m.effort[i] if i < len(m.effort) else float('nan')
        with self.lock:
            self.pos, self.cur = pos, cur
            if self.rec is not None:
                self.rec.append((time.monotonic(), pos, cur))

    def send(self, meters, dur_s=1.0):
        t = JointTrajectory()
        t.joint_names = ['gripper_left_joint']
        p = JointTrajectoryPoint()
        p.positions = [meters]
        p.time_from_start = Duration(sec=int(dur_s), nanosec=int((dur_s % 1) * 1e9))
        t.points = [p]
        self.pub.publish(t)

    def move_and_record(self, meters, settle_s=1.5):
        """command, wait until the position stops changing (or 4 s), then record settle_s of samples"""
        self.send(meters)
        t0 = time.monotonic()
        last = None
        still_since = None
        while time.monotonic() - t0 < 4.0:
            time.sleep(0.05)
            with self.lock:
                p = self.pos
            if p is None:
                continue
            if last is not None and abs(p - last) < 0.0002:
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.4 and time.monotonic() - t0 > 0.8:
                    break
            else:
                still_since = None
            last = p
        with self.lock:
            self.rec = []
        time.sleep(settle_s)
        with self.lock:
            out, self.rec = self.rec, None
        return out


def stats(samples):
    cur = [c for _, _, c in samples if math.isfinite(c)]
    pos = [p for _, p, _ in samples if math.isfinite(p)]
    if not cur:
        return {'n': len(samples), 'pos_mm': statistics.mean(pos) * 1000 if pos else None, 'current_a': None}
    return {'n': len(samples), 'pos_mm': round(statistics.mean(pos) * 1000, 2),
            'current_a': round(statistics.mean(cur), 4), 'abs_min_a': round(min(abs(c) for c in cur), 4),
            'abs_max_a': round(max(abs(c) for c in cur), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--label', default='item', help='item per trial, comma separated, e.g. paper,can,pet')
    a = ap.parse_args()
    rclpy.init()
    n = GripperCurrent()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    t0 = time.monotonic()
    while n.pos is None and time.monotonic() - t0 < 5.0:
        time.sleep(0.1)
    if n.pos is None:
        print('no gripper_left_joint in /joint_states (ROS_DOMAIN_ID? bringup?)')
        return 1
    if n.cur is None or not math.isfinite(n.cur):
        print(f'gripper effort missing / NaN ({n.cur}): driver or URDF without the effort interface')
        return 1
    out = os.path.join('logs', 'gripper_current', time.strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out, exist_ok=True)
    rows, summary = [], []

    def run(case, trial, meters):
        s = n.move_and_record(meters)
        st = stats(s)
        st.update(case=case, trial=trial)
        summary.append(st)
        rows.extend((case, trial, round(t, 3), p, c) for t, p, c in s)
        print(f'  {case:12s} pos {st["pos_mm"]} mm  current {st["current_a"]} A  (|min| {st.get("abs_min_a")}, '
              f'|max| {st.get("abs_max_a")}, n={st["n"]})')

    labels = a.label.split(',')   # --label paper,can,pet: one item per trial in this order
    try:
        for k in range(1, a.trials + 1):
            lab = labels[(k - 1) % len(labels)]
            print(f'[trial {k}/{a.trials}] item {lab}')
            run('open', k, OPEN_M)
            run('close_empty', k, CLOSE_M)
            run('open', k, OPEN_M)
            input(f'  put the {lab} between the fingers, keep holding it lightly, Enter -> close ')
            run('close_' + lab, k, CLOSE_M)
            input('  Enter -> open (take the item) ')
            run('open', k, OPEN_M)
    except KeyboardInterrupt:
        print('\ninterrupted: saving what was measured')

    with open(os.path.join(out, 'samples.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'trial', 't_mono', 'pos_m', 'current_a'])
        w.writerows(rows)
    by = {}
    for s in summary:
        if s['current_a'] is not None:
            by.setdefault(s['case'], []).append(s)
    agg = {c: {'pos_mm': [x['pos_mm'] for x in v], 'current_a': [x['current_a'] for x in v],
               'abs_min_a': min(x['abs_min_a'] for x in v), 'abs_max_a': max(x['abs_max_a'] for x in v)}
           for c, v in by.items()}
    json.dump({'labels': labels, 'trials': summary, 'by_case': agg}, open(os.path.join(out, 'summary.json'), 'w'),
              indent=1)
    print(json.dumps(agg, indent=1))
    print('saved', out)
    n.send(OPEN_M)
    time.sleep(0.3)
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
