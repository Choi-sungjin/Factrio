#!/usr/bin/env python3
"""Isaac trial: pull a wall-hugging item out with a tilted closed-gripper wedge (hand-made arm path, no DB yet).

Scene (sim/launch/run_isaac_arena.sh, see --print-launch): one lying can against the map west wall (set-frame y = 0
panel), robot facing the wall with joint1 0.27 m from the can. Path in base_link (pitch 60 deg = 30 deg off vertical,
tip toward the wall):
  A  above the wall/can junction      (0.208, 0, 0.095)
  B  slow diagonal wedge down          -> (0.212, 0, 0.012)   (the tip slides down the wall, pushes the can off it)
  then --mode arm : C  drag toward the robot at z 0.015 -> x 0.135 (7.7 cm), D lift
       --mode base: arm holds B, the base backs up --base-m at --base-speed, then D lift
The can pose from /sim/items (ground truth, map frame) is printed before / after each phase: distance from the wall
and the pull achieved.

  python3 sim/tools/wall_drag_trial.py --print-launch       # the Isaac + bringup commands for this scene
  python3 sim/tools/wall_drag_trial.py --mode arm
  python3 sim/tools/wall_drag_trial.py --mode base --base-m 0.12
"""
import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'learning' / 'synth'))
from arm_ik_py import ArmIk  # noqa: E402

WALL_X_MAP = -0.501 + 0.0015          # west wall inner face in the map frame (set-frame y = 0 panel, 3 mm thick)
CAN_R = 0.02625
LOOK_Q = [0.0169, -0.9173, 0.5952, 0.9403]
PITCH = math.radians(60.0)   # overridden by --pitch
A = (0.208, 0.0, 0.095)
B = (0.212, 0.0, 0.012)
C = (0.135, 0.0, 0.015)
D = (0.135, 0.0, 0.120)
GRIP_CLOSED = -0.0084
GRIP_OPEN = 0.0192          # look / search posture: the gripper masks assume it open

K_SAG = (0.0, 0.0280, 0.0478, 0.0330)   # rad / Nm, the RAG builder's compensate_gravity_sag (curobo_ik_planner.py)


def sag_compensated(q, payload_kg=0.0):
    """Commanded joints that droop onto q under gravity (Isaac and the real arm both sag ~30 mm at r 0.29 m)."""
    g = 9.81
    m3, m4, m5 = 0.13851, 0.13275, 0.271386
    q2, q23, q234 = q[1], q[1] + q[2], q[1] + q[2] + q[3]
    r_j3 = 0.024 * math.cos(q2) + 0.128 * math.sin(q2)
    r_j4 = r_j3 + 0.124 * math.cos(q23)
    r_ee = r_j4 + 0.126 * math.cos(q234)
    r_c3 = 0.01031 * math.cos(q2) + 0.10170 * math.sin(q2)
    r_c4 = r_j3 + 0.09091 * math.cos(q23) + 0.00022 * math.sin(q23)
    r_c5 = r_j4 + 0.050279 * math.cos(q234) + 0.025440 * math.sin(q234)
    tau = (0.0,
           g * (m3 * r_c3 + m4 * r_c4 + m5 * r_c5 + payload_kg * r_ee),
           g * (m4 * (r_c4 - r_j3) + m5 * (r_c5 - r_j3) + payload_kg * (r_ee - r_j3)),
           g * (m5 * (r_c5 - r_j4) + payload_kg * (r_ee - r_j4)))
    return [q[0]] + [q[j] - K_SAG[j] * tau[j] for j in (1, 2, 3)]


LAUNCH = """# Isaac (GUI) with one lying can against the west wall, robot facing it (domain 99, isolated)
export ROS_DOMAIN_ID=99
sim/launch/run_isaac_arena.sh --item-pose fallen --item-deform clean --item-xy "1450,29,0" --pose "0.519,-0.882,-90"
# second terminal, after "bridge active":
export ROS_DOMAIN_ID=99; source scripts/ros_env.sh
ros2 launch factrio_bringup robot.launch.py mode:=isaac"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['arm', 'base'], default='arm')
    ap.add_argument('--base-m', type=float, default=0.12, help='base mode: back-up distance [m]')
    ap.add_argument('--base-speed', type=float, default=0.04, help='base mode: back-up speed [m/s]')
    ap.add_argument('--wedge-s', type=float, default=3.0, help='A -> B duration (slow)')
    ap.add_argument('--tip-off-wall', type=float, default=0.004, help='wedge bottom: TCP this far off the wall face [m]')
    ap.add_argument('--arm-pull', type=float, default=0.08, help='arm mode: drag distance [m]')
    ap.add_argument('--aim-y-map', type=float, default=None,
                    help='aim along the wall at this map y (the /sim/items can pose may be an end, not the centre)')
    ap.add_argument('--pitch', type=float, default=45.0,
                    help='tool pitch below horizontal [deg]; > ~50 puts the wrist D435 (mounted 58 mm above link5) '
                         'past the fingertip into the wall (Isaac 12-10)')
    ap.add_argument('--cam-clear', type=float, default=0.010, help='min wrist-camera to wall distance [m]')
    ap.add_argument('--advance', type=float, default=0.0, help='creep this far toward the wall first [m]')
    ap.add_argument('--item', default='Item1', help='/sim/items name (Item3 = paper pack with --item-xy 3 entries)')
    ap.add_argument('--half-depth', type=float, default=CAN_R, help='item half thickness toward the wall [m]')
    ap.add_argument('--no-sag-comp', dest='sag_comp', action='store_false',
                    help='command the IK joints as is (the arm then droops ~7 cm short at the wedge, Isaac 12-10)')
    ap.add_argument('--drag-grip', type=float, default=0.010,
                    help='gripper_left_joint while wedging / pulling (open 0.0192, closed -0.0084) [m]')
    ap.add_argument('--hold-at-b', action='store_true', help='stop at the wedge bottom (for camera snapshots)')
    ap.add_argument('--print-launch', action='store_true')
    a = ap.parse_args()
    global PITCH
    PITCH = math.radians(a.pitch)
    if a.print_launch:
        print(LAUNCH)
        return

    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    ik = ArmIk()
    rclpy.init()
    node = Node('wall_drag_trial', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
    arm_pub = node.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
    grip_pub = node.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)
    vel_pub = node.create_publisher(TwistStamped, '/cmd_vel', 10)
    st = {'items': None, 'js': None, 'gt': None}
    node.create_subscription(Odometry, '/sim/ground_truth', lambda m: st.__setitem__('gt', m), 10)
    node.create_subscription(String, '/sim/items', lambda m: st.__setitem__('items', json.loads(m.data)), 10)
    node.create_subscription(JointState, '/joint_states', lambda m: st.__setitem__('js', m), 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def sleep_sim(s):
        t0 = node.get_clock().now().nanoseconds
        while (node.get_clock().now().nanoseconds - t0) * 1e-9 < s:
            time.sleep(0.02)

    def can():
        # mesh centre when Isaac publishes it (the item pose is the can's bottom end), else the pose
        msg = st['items'] or {}
        c = msg.get('items_centre_map', {}).get(a.item)
        p = msg.get('items_map', {}).get(a.item)
        if c and p:
            return [c[0], c[1], c[2], p[3]]
        return p

    def report(tag):
        c = can()
        if not c:
            print(f'[{tag}] no /sim/items yet')
            return None
        gap = c[0] - a.half_depth - WALL_X_MAP
        print(f'[{tag}] can map ({c[0]:+.3f}, {c[1]:+.3f}) z {c[2]:.3f} yaw {c[3]:+.0f} deg | '
              f'gap to wall {gap * 1000:.0f} mm', flush=True)
        return c

    def q_at(p):
        q = ik.inverse(p, PITCH)
        if q is None:
            raise SystemExit(f'no IK at {p}')
        return [float(v) for v in q]

    def send_arm(points, dur):
        """points: list of joint vectors, spread evenly over dur seconds (quintic ends by the controller)."""
        tr = JointTrajectory()
        tr.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
        n = len(points)
        for i, q in enumerate(points, start=1):
            pt = JointTrajectoryPoint()
            pt.positions = sag_compensated(q) if a.sag_comp else q
            if i == n:
                pt.velocities = [0.0] * 4
                pt.accelerations = [0.0] * 4
            t = dur * i / n
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            tr.points.append(pt)
        arm_pub.publish(tr)
        sleep_sim(dur + 0.3)

    def cam_front_x(q):
        # wrist D435 box (90 x 25 x 25 mm) centre: link5 + (0.0325, 0, 0.058), tilted +30 deg (project3_cameras.xacro);
        # its farthest x toward the wall, in base_link
        j1, j2, j3, j4 = q
        th = j2 + j3 + j4                       # tool pitch below horizontal
        p_tcp, _ = ik.forward(q)
        r_tcp = math.hypot(p_tcp[0] + 0.08, p_tcp[1])
        r5 = r_tcp - 0.126 * math.cos(th)
        rc = r5 + 0.0325 * math.cos(th) + 0.058 * math.sin(th)
        half = 0.5 * (0.025 * abs(math.cos(th - math.radians(30))) + 0.090 * 0.0 + 0.025 * abs(math.sin(th - math.radians(30))))
        return -0.08 + (rc + max(half, 0.0125)) * math.cos(j1)

    def check_cam(qs, wall_x):
        worst = min(wall_x - cam_front_x(q) for q in qs)
        if worst < a.cam_clear:
            raise SystemExit(f'wrist camera would come {worst * 1000:.0f} mm from the wall (< {a.cam_clear * 1000:.0f}): '
                             f'lower --pitch or stand farther')
        return worst

    def line(p0, p1, n):
        return [q_at(tuple(p0[k] + (p1[k] - p0[k]) * i / n for k in range(3))) for i in range(1, n + 1)]

    def gripper(pos, dur=0.8):
        tr = JointTrajectory()
        tr.joint_names = ['gripper_left_joint']
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9))
        tr.points.append(pt)
        grip_pub.publish(tr)
        sleep_sim(dur + 0.2)

    print('waiting for /sim/items and /joint_states ...', flush=True)
    t0 = time.time()
    while (st['items'] is None or st['js'] is None or st['gt'] is None) and time.time() - t0 < 30:
        time.sleep(0.1)
    c0 = report('start')
    send_arm([LOOK_Q], 2.0)
    if a.advance > 0:
        # creep up to the wall (spawning this close pushed the can and the robot apart, Isaac 12-10)
        n_adv = int(a.advance / 0.03 * 20)
        for _ in range(n_adv):
            m = TwistStamped()
            m.header.stamp = node.get_clock().now().to_msg()
            m.twist.linear.x = 0.03
            vel_pub.publish(m)
            sleep_sim(0.05)
        vel_pub.publish(TwistStamped())
        sleep_sim(0.8)
        c0 = report(f'after a {a.advance * 1000:.0f} mm creep')
    # aim from ground truth: can and wall in base_link (the map wall face is x = WALL_X_MAP)
    pz = st['gt'].pose.pose
    rx, ry = pz.position.x, pz.position.y
    ryaw = 2 * math.atan2(pz.orientation.z, pz.orientation.w)
    cy_, sy_ = math.cos(ryaw), math.sin(ryaw)
    def to_base(mx, my):
        dx, dy = mx - rx, my - ry
        return cy_ * dx + sy_ * dy, -sy_ * dx + cy_ * dy
    cbx, cby = to_base(c0[0], c0[1] if a.aim_y_map is None else a.aim_y_map)
    wbx, _ = to_base(WALL_X_MAP, c0[1])
    print(f'robot map ({rx:+.3f}, {ry:+.3f}, {math.degrees(ryaw):+.0f} deg) | can base ({cbx:.3f}, {cby:+.3f}) | '
          f'wall face base x {wbx:.3f} | r_j1 {math.hypot(cbx + 0.08, cby):.3f}', flush=True)
    xj = wbx - a.tip_off_wall
    print(f'wedge: pitch {a.pitch:.0f} deg, tip {a.tip_off_wall * 1000:.0f} mm off the wall', flush=True)
    wall_x_base = wbx
    global A, B, C, D
    A = (xj - 0.006, cby, 0.095)
    B = (xj, cby, 0.012)
    C = (max(0.13, cbx - a.arm_pull), cby, 0.015)
    D = (C[0], cby, 0.120)
    gripper(GRIP_OPEN)            # look and approach open (closed fingers hide the item; masks assume open)
    above = (A[0] - 0.02, A[1], 0.16)
    cc = check_cam([q_at(above), q_at(A)] + line(A, B, 12) + (line(B, C, 12) if a.mode == 'arm' else []), wall_x_base)
    print(f'wrist camera stays >= {cc * 1000:.0f} mm off the wall', flush=True)
    send_arm([q_at(above), q_at(A)], 2.0)
    report('A above the junction')
    gripper(a.drag_grip)          # only slightly closed: the fingers hook the item edge for the pull
    send_arm(line(A, B, 12), a.wedge_s)
    report('B wedge down')
    if a.hold_at_b:
        print('holding at B (--hold-at-b)', flush=True)
        rclpy.shutdown()
        return
    if a.mode == 'arm':
        send_arm(line(B, C, 12), 3.0)
        report('C arm drag')
    else:
        n = int(a.base_m / a.base_speed * 20)
        for _ in range(n):
            m = TwistStamped()
            m.header.stamp = node.get_clock().now().to_msg()
            m.twist.linear.x = -a.base_speed
            vel_pub.publish(m)
            sleep_sim(0.05)
        vel_pub.publish(TwistStamped())
        sleep_sim(0.5)
        report('C base back-up')
    gripper(GRIP_OPEN)
    cur = C if a.mode == 'arm' else B
    # straight up, then in toward the robot, then the look pose (a joint move from the wedge swung the wrist over the
    # 39 cm wall top, Isaac 12-10)
    up = (cur[0], cur[1], 0.15)
    send_arm(line(cur, up, 6), 1.5)
    send_arm(line(up, (0.12, cur[1], 0.15), 6), 1.2)
    send_arm([LOOK_Q], 2.0)
    c1 = report('end (look pose)')
    if c0 and c1:
        pull = (c1[0] - c0[0]) * 1000
        print(f'RESULT mode={a.mode}: pulled {pull:+.0f} mm off the wall, sideways {(c1[1] - c0[1]) * 1000:+.0f} mm, '
              f'gap to wall now {(c1[0] - a.half_depth - WALL_X_MAP) * 1000:.0f} mm, yaw {c0[3]:+.0f} -> {c1[3]:+.0f} deg')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
