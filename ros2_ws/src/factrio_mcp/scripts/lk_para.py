#!/usr/bin/env python3
"""CLI helper for `lk` (look pose) and `para` (continuous 30-deg panorama sweep in lk pose).

Usage:
  lk_para.py lk
  lk_para.py para -0.5          # 0.5 rad/s continuous sweep (+2.72 -> -2.72 rad, 30 deg steps)
  lk_para.py batch 0.8 0.7 0.6 0.5 0.4
"""
import math
import sys
import time
import threading
import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from builtin_interfaces.msg import Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from factrio_mcp import session_node as sn

LK_POSE = [0.0000, -0.9173, 0.5952, 0.9403]  # origin/feat/gpt-action-policy kPoseLookRad
LK_GRIPPER = 0.0185
J1_START = 2.72   # +155.8 deg (inside Pi +-2.827 rad hard limit)
J1_END = -2.72    # -155.8 deg
MILESTONES_DEG = [150, 120, 90, 60, 30, 0, -30, -60, -90, -120, -150]


def init_robot():
    rclpy.init()
    robot = sn.FreeRobot(sim_time=False)
    ex = MultiThreadedExecutor()
    ex.add_node(robot)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    t0 = time.monotonic()
    while time.monotonic() - t0 < 10.0:
        with robot.lock:
            ok_j = 'joint1' in robot.joints
            ok_c = robot.cams['wrist']['rgb'] is not None
        if ok_j and ok_c:
            break
        time.sleep(0.05)
    assert robot.arm_client.wait_for_server(timeout_sec=10.0), 'arm_client not ready'
    return robot


def move_lk(robot, j1=0.0, open_gripper=True, duration=1.8):
    if open_gripper:
        try:
            robot._send_gripper(LK_GRIPPER, duration=0.4)
        except Exception:
            pass
    q = [float(j1), LK_POSE[1], LK_POSE[2], LK_POSE[3]]
    ok, msg = robot._send_smooth_arm(q, duration=duration)
    time.sleep(0.35)
    return ok, msg


def send_sweep_async(robot, q_start, q_end, speed_rad_s):
    dq = abs(q_end[0] - q_start[0])
    total_t = max(0.5, dq / speed_rad_s)
    n_pts = 40
    traj = JointTrajectory()
    traj.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
    v_sign = -1.0 if q_end[0] < q_start[0] else 1.0
    for i in range(1, n_pts + 1):
        frac = i / n_pts
        pt = JointTrajectoryPoint()
        pt.positions = [q_start[k] + (q_end[k] - q_start[k]) * frac for k in range(4)]
        pt.velocities = [v_sign * speed_rad_s if i < n_pts else 0.0, 0.0, 0.0, 0.0]
        t_pt = total_t * frac
        sec = int(t_pt)
        nsec = int((t_pt - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points.append(pt)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = traj
    goal.goal_tolerance = [
        JointTolerance(name='joint1', position=0.15),
        JointTolerance(name='joint2', position=0.10),
    ]
    gh = sn.wait_future(robot.arm_client.send_goal_async(goal), 5.0)
    return gh, total_t


def run_para_sweep(robot, speed_rad_s, out_path=None):
    fx, fy, cx, cy = 605.0, 605.0, 320.0, 240.0
    with robot.lock:
        info_msg = robot.cams['wrist']['rgb_info']
    if info_msg is not None and len(info_msg.k) >= 6 and float(info_msg.k[0]) > 10.0:
        fx, fy = float(info_msg.k[0]), float(info_msg.k[4])
        cx, cy = float(info_msg.k[2]), float(info_msg.k[5])

    ok_init, msg_init = move_lk(robot, j1=J1_START, open_gripper=True, duration=2.2)
    with robot.lock:
        cur0 = float(robot.joints.get('joint1', J1_START))
    print(f"[lk_para spd={speed_rad_s}] move_to_start ok={ok_init} ({msg_init}) cur_j1={cur0:.3f}", flush=True)

    q_start = [cur0, LK_POSE[1], LK_POSE[2], LK_POSE[3]]
    q_end = [J1_END, LK_POSE[1], LK_POSE[2], LK_POSE[3]]
    gh, cmd_dur = send_sweep_async(robot, q_start, q_end, speed_rad_s)
    if gh is None or not gh.accepted:
        print(f"[lk_para spd={speed_rad_s}] sweep rejected!", flush=True)
        return None

    t_sweep_start = time.monotonic()
    idx = 0
    captured = []
    t_first_deg = None
    t_last_deg = None
    seen_rx_ids = set()

    max_wait = cmd_dur + 10.0
    while idx < len(MILESTONES_DEG) and (time.monotonic() - t_sweep_start) < max_wait:
        with robot.lock:
            cur_j1 = robot.joints.get('joint1')
            rm = robot.cams['wrist']['rgb']
            rx = float(robot.cams['wrist']['rgb_rx'])
        if cur_j1 is not None and cur_j1 <= math.radians(MILESTONES_DEG[idx]):
            now = time.monotonic()
            if t_first_deg is None:
                t_first_deg = now
            t_last_deg = now
            if rm is not None:
                rgb = sn.decode_rgb(rm)
                tags = robot._get_tags('wrist', rgb, info_msg)
                captured.append((float(cur_j1), rgb, tags, MILESTONES_DEG[idx], rx))
                seen_rx_ids.add(round(rx, 4))
            idx += 1
        time.sleep(0.008)

    try:
        sn.wait_future(gh.get_result_async(), 2.5)
    except Exception:
        pass
    time.sleep(0.25)

    elapsed_300deg = (t_last_deg - t_first_deg) if (t_first_deg and t_last_deg and t_last_deg > t_first_deg) else 0.0
    actual_spd = (math.radians(300.0) / elapsed_300deg) if elapsed_300deg > 0 else 0.0
    frames_for_stitch = [(c[0], c[1], c[2]) for c in captured]
    all_tags = sorted(set(str(t['id']) for c in captured for t in c[2]))

    if not frames_for_stitch:
        print(f"[lk_para spd={speed_rad_s}] NO FRAMES CAPTURED!", flush=True)
        return None

    pano = robot._stitch_cylindrical_panorama(frames_for_stitch, fx=fx, fy=fy, cx=cx, cy=cy)
    h, w = pano.shape[:2]
    banner = np.zeros((34, w, 3), dtype=np.uint8)
    label = f"LK_POSE | CMD={speed_rad_s:g} rad/s | ACTUAL={actual_spd:.3f} rad/s | 300deg={elapsed_300deg:.2f}s | shots={len(captured)} (unique={len(seen_rx_ids)}) | tags={all_tags}"
    cv2.putText(banner, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    out_img = np.vstack([banner, pano])
    if out_path is None:
        tag = str(speed_rad_s).replace('.', 'p')
        out_path = f"/tmp/pano_lk_{tag}rads.jpg"
    cv2.imwrite(out_path, cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"DONE {label} -> {out_path}", flush=True)
    return out_path


def parse_speed(arg: str) -> float:
    return abs(float(arg.lstrip('-')))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1].lower()
    robot = init_robot()

    if cmd == 'lk':
        ok, msg = move_lk(robot, j1=0.0, open_gripper=True, duration=1.8)
        print(f"LK_DONE ok={ok} msg={msg} pose={LK_POSE} gripper={LK_GRIPPER}", flush=True)
    elif cmd == 'para':
        spd = parse_speed(sys.argv[2]) if len(sys.argv) >= 3 else 0.5
        run_para_sweep(robot, spd)
        move_lk(robot, j1=0.0, open_gripper=True, duration=1.8)
    elif cmd == 'batch':
        speeds = [parse_speed(a) for a in sys.argv[2:]]
        saved = []
        for spd in speeds:
            p = run_para_sweep(robot, spd)
            if p:
                saved.append(p)
        if saved:
            imgs = [cv2.imread(p) for p in saved]
            w = max(im.shape[1] for im in imgs)
            padded = []
            for im in imgs:
                if im.shape[1] < w:
                    im = np.hstack([im, np.zeros((im.shape[0], w - im.shape[1], 3), dtype=np.uint8)])
                padded.append(im)
                padded.append(np.full((8, w, 3), 45, dtype=np.uint8))
            cmp_img = np.vstack(padded[:-1])
            cv2.imwrite('/tmp/pano_lk_compare_5.jpg', cmp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            print("SAVED /tmp/pano_lk_compare_5.jpg", flush=True)
        move_lk(robot, j1=0.0, open_gripper=True, duration=1.8)
        print("BATCH_DONE", flush=True)
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == '__main__':
    main()
