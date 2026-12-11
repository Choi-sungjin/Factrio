#!/usr/bin/env python3
"""Foxglove 실시간 3D 시각화 & End-to-End [집기 → 주행 → 파지토크 계측 → RAG 조회 → 오버헤드 스로우인] 수행 태스크.

실행 중인 디지털 트윈(run_isaac_arena.py + pa18_twin.launch.py, ROS_DOMAIN_ID=43) 위에서:
  1. map(=아레나 월드) -> odom 실시간 TF 브로드캐스트 (Foxglove 3D에서 로봇 URDF가 정확한 경기장 위치에서 움직임)
  2. /throw_viz/markers (MarkerArray, 20Hz) 퍼블리시:
     - 정식 아레나 외벽·내부 칸막이(P06_380, P10_380)·기둥 3D 모델
     - 북쪽 3개 수거함(BinPaper, BinPet, BinCan) 및 우측 인플레이션 금지 구역(r=30cm) 표시
     - 실시간 3종 쓰레기(캔·페트병·종이팩) 3D 위치 마커 + 비행 포물선 궤적(LINE_STRIP) + 상단 토크/RAG 상태 3D HUD
  3. 3종 쓰레기 연속 미션 수행:
     - 바닥 쓰레기 앞으로 주행/정렬 → IK 집기(grasp_bench 최적 파라미터) → 들어올려 파지 토크(τ_grip, Δτ_j2) 실측
     - 두뇌 서버 POST /v1/rag/throw 호출로 최적 스로우인 궤적·개방 트리거 조회
     - Nav2 인플레이션 안전 투척 지점까지 실제 바퀴 주행(/cmd_vel) → 정지 고정 → 오버헤드 스로우인 발사 → 수거함 골인(/sim/items in_bin 검증)!
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, TransformStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, String
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

SIM_DIR = Path(__file__).resolve().parents[1]
LAYOUT_JSON = SIM_DIR / 'config/project3_arena_single_layout.json'
PROPS_JSON = SIM_DIR / 'config/mission_props.json'

# 미션 노드와 동일한 팔 IK (arm_ik.cpp / grasp_bench.py)
J1X, J1Y, SH_Z = -0.080, 0.0, 0.1675
UP_F, UP_U, FORE, TOOL = 0.024, 0.128, 0.124, 0.126
L1 = math.hypot(UP_F, UP_U)
UP_EL = math.atan2(UP_U, UP_F)
LIM = [(-3.1032, 3.0986), (-2.0985, 1.5064), (-1.5324, 1.5064), (-1.1965, 1.9313)]
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
K_LOOK = [0.0, -0.7197, 0.6073, 0.8019]


def ik(px: float, py: float, pz: float, pitch: float):
    q1 = math.atan2(py - J1Y, px - J1X)
    r = math.hypot(px - J1X, py - J1Y)
    wr = r - TOOL * math.cos(pitch)
    wh = pz - SH_Z + TOOL * math.sin(pitch)
    c = (wr * wr + wh * wh - L1 * L1 - FORE * FORE) / (2 * L1 * FORE)
    if abs(c) > 1.0:
        return None
    bend = math.acos(c)
    upper = math.atan2(wh, wr) + math.atan2(FORE * math.sin(bend), L1 + FORE * math.cos(bend))
    q2 = UP_EL - upper
    q3 = -(upper - bend) - q2
    q4 = pitch - q2 - q3
    q = [q1, q2, q3, q4]
    if any(v < lo or v > hi for v, (lo, hi) in zip(q, LIM)):
        return None
    return q


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def dquintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 30.0 * s * s * (1.0 - 2.0 * s + s * s)


class FoxgloveThrowRunner:
    def __init__(self, brain_url: str = 'http://127.0.0.1:47620', dist_scale: float = 0.42):
        self.brain_url = brain_url
        self.dist_scale = dist_scale
        self.layout = json.loads(LAYOUT_JSON.read_text())
        self.props = json.loads(PROPS_JSON.read_text())
        self.ox, self.oy = self.layout['sets']['set_1']['origin_sim_m']

        self.node = rclpy.create_node(
            'foxglove_throw_task',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        self.lock = threading.Lock()
        self.sim_state = None
        self.gt_pose = (0.0, 0.0, 0.0)
        self.odom_pose = (0.0, 0.0, 0.0)
        self.have_gt = False
        self.have_odom = False
        self.q = [0.0, 0.0, 0.0, 0.0]
        self.qd = [0.0, 0.0, 0.0, 0.0]
        self.grip_q = 0.0
        self.active_item = None
        self.trail_pts: list[tuple[float, float, float]] = []
        self.hud_text = 'Foxglove RAG Torque-Throw 대기 중...'
        self.status_dict = {'phase': 'init', 'round': 0, 'success_count': 0}

        self.tf_br = TransformBroadcaster(self.node)
        self.pub_markers = self.node.create_publisher(MarkerArray, '/throw_viz/markers', 10)
        self.pub_status = self.node.create_publisher(String, '/throw_viz/status', 10)
        self.pub_arm = self.node.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.pub_grip = self.node.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)
        self.pub_cmd_stamped = self.node.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.pub_set_item = self.node.create_publisher(String, '/sim/set_item', 10)
        self.pub_set_robot = self.node.create_publisher(String, '/sim/set_robot', 10)

        self.node.create_subscription(String, '/sim/items', self._on_items, 10)
        self.node.create_subscription(Odometry, '/sim/ground_truth', self._on_gt, 10)
        self.node.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.node.create_subscription(JointState, '/joint_states', self._on_joints, 20)
        self.node.create_timer(0.05, self._on_viz_timer)

    def _on_items(self, msg: String):
        d = json.loads(msg.data)
        with self.lock:
            self.sim_state = d
            if self.active_item:
                it = next((x for x in d['items'] if x['name'] == self.active_item), None)
                if it and it['cz'] > 0.08:
                    pt = (float(it['cx']), float(it['cy']), float(it['cz']))
                    if not self.trail_pts or math.dist(self.trail_pts[-1], pt) > 0.012:
                        self.trail_pts.append(pt)
                        if len(self.trail_pts) > 120:
                            self.trail_pts = self.trail_pts[-120:]

    def _on_gt(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.gt_pose = (p.x, p.y, yaw)
            self.have_gt = True

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.odom_pose = (p.x, p.y, yaw)
            self.have_odom = True

    def _on_joints(self, msg: JointState):
        with self.lock:
            for k, n in enumerate(msg.name):
                if n in ('joint1', 'joint2', 'joint3', 'joint4') and k < len(msg.position):
                    j = int(n[-1]) - 1
                    self.q[j] = msg.position[k]
                    if k < len(msg.velocity):
                        self.qd[j] = msg.velocity[k]
                elif n == 'gripper_left_joint' and k < len(msg.position):
                    self.grip_q = msg.position[k]

    def _on_viz_timer(self):
        now_msg = self.node.get_clock().now().to_msg()
        with self.lock:
            gt = self.gt_pose
            od = self.odom_pose
            have_tf = self.have_gt and self.have_odom
            sim = self.sim_state
            trail = list(self.trail_pts)
            hud = self.hud_text
            st = dict(self.status_dict)

        # 1) map -> odom TF 실시간 보정 (Foxglove 3D URDF가 아레나 정위치에 일치)
        if have_tf:
            dyaw = wrap(gt[2] - od[2])
            c, s = math.cos(dyaw), math.sin(dyaw)
            tx = gt[0] - (c * od[0] - s * od[1])
            ty = gt[1] - (s * od[0] + c * od[1])
            t = TransformStamped()
            t.header.stamp = now_msg
            t.header.frame_id = 'map'
            t.child_frame_id = 'odom'
            t.transform.translation.x = tx
            t.transform.translation.y = ty
            t.transform.translation.z = 0.0
            t.transform.rotation.z = math.sin(0.5 * dyaw)
            t.transform.rotation.w = math.cos(0.5 * dyaw)
            self.tf_br.sendTransform(t)

        # 2) 3D 아레나 + 수거함 + 인플레이션 + 쓰레기 + 비행 궤적 + HUD 마커 퍼블리시
        ma = MarkerArray()
        mid = 0

        def add_box(ns, x, y, z, sx, sy, sz, rgba, yaw_deg=0.0):
            nonlocal mid
            mid += 1
            m = Marker()
            m.header.stamp = now_msg
            m.header.frame_id = 'map'
            m.ns = ns
            m.id = mid
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
            hy = 0.5 * math.radians(yaw_deg)
            m.pose.orientation.z, m.pose.orientation.w = math.sin(hy), math.cos(hy)
            m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
            m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
            ma.markers.append(m)

        # 아레나 벽·기둥
        for cb in self.layout['collision_boxes']:
            cx, cy, cz = cb['center']
            sx, sy, sz = cb['size']
            is_post = 'post' in cb['kind']
            col = (0.20, 0.42, 0.90, 0.85) if is_post else (0.58, 0.63, 0.72, 0.42)
            add_box('arena_walls', cx, cy, cz, max(sx, 0.012), max(sy, 0.012), sz, col)

        # 북쪽 3개 수거함 (열린 상자 4면 표현 + 라벨)
        bin_cols = {'paper': (0.25, 0.85, 0.45, 0.75), 'pet': (0.25, 0.72, 1.0, 0.75), 'can': (1.0, 0.55, 0.20, 0.80)}
        for b in self.props['bins']:
            bx = self.ox + b['xy_mm'][0] / 1000.0
            by = self.oy + b['xy_mm'][1] / 1000.0
            col = bin_cols.get(b['bin_type'], (0.9, 0.9, 0.9, 0.7))
            add_box('bins', bx, by, 0.003, 0.246, 0.196, 0.006, col)
            add_box('bins', bx, by + 0.096, 0.08, 0.246, 0.006, 0.16, col)
            add_box('bins', bx - 0.121, by, 0.08, 0.006, 0.196, 0.16, col)
            add_box('bins', bx + 0.121, by, 0.08, 0.006, 0.196, 0.16, col)
            add_box('bins', bx, by - 0.096, 0.0125, 0.246, 0.006, 0.025, col)

            mid += 1
            mt = Marker()
            mt.header.stamp = now_msg
            mt.header.frame_id = 'map'
            mt.ns = 'bin_labels'
            mt.id = mid
            mt.type = Marker.TEXT_VIEW_FACING
            mt.pose.position.x, mt.pose.position.y, mt.pose.position.z = bx, by + 0.05, 0.24
            mt.scale.z = 0.065
            mt.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.95)
            mt.text = f"{b['name']} (Tag {b['tag_id']})"
            ma.markers.append(mt)

        # 우측 칸막이(post_N09) Nav2 인플레이션(r=30cm) 반투명 원판 표시
        mid += 1
        inf_m = Marker()
        inf_m.header.stamp = now_msg
        inf_m.header.frame_id = 'map'
        inf_m.ns = 'inflation_zone'
        inf_m.id = mid
        inf_m.type = Marker.CYLINDER
        inf_m.pose.position.x, inf_m.pose.position.y, inf_m.pose.position.z = 0.537, 0.367, 0.005
        inf_m.scale.x, inf_m.scale.y, inf_m.scale.z = 0.60, 0.60, 0.008
        inf_m.color = ColorRGBA(r=1.0, g=0.20, b=0.20, a=0.22)
        ma.markers.append(inf_m)

        # 실시간 3종 쓰레기 위치
        if sim:
            icols = {'can': (1.0, 0.30, 0.25, 0.95), 'pet_bottle': (0.20, 0.80, 1.0, 0.95), 'paper_pack': (0.30, 0.95, 0.45, 0.95)}
            for it in sim.get('items', []):
                mid += 1
                im = Marker()
                im.header.stamp = now_msg
                im.header.frame_id = 'map'
                im.ns = 'trash_items'
                im.id = mid
                im.type = Marker.CUBE if it['cls'] == 'paper_pack' else Marker.CYLINDER
                im.pose.position.x, im.pose.position.y, im.pose.position.z = float(it['cx']), float(it['cy']), float(it['cz'])
                im.pose.orientation.w = 1.0
                if it['cls'] == 'paper_pack':
                    im.scale.x, im.scale.y, im.scale.z = 0.050, 0.038, 0.115 if not it['lying'] else 0.045
                else:
                    im.scale.x, im.scale.y, im.scale.z = 0.054, 0.054, 0.135 if not it['lying'] else 0.054
                c = icols.get(it['cls'], (1.0, 1.0, 0.3, 0.95))
                im.color = ColorRGBA(r=c[0], g=c[1], b=c[2], a=c[3])
                ma.markers.append(im)

        # 비행 포물선 궤적(LINE_STRIP)
        if len(trail) >= 2:
            mid += 1
            tr = Marker()
            tr.header.stamp = now_msg
            tr.header.frame_id = 'map'
            tr.ns = 'throw_arc'
            tr.id = mid
            tr.type = Marker.LINE_STRIP
            tr.pose.orientation.w = 1.0
            tr.scale.x = 0.016
            tr.color = ColorRGBA(r=1.0, g=0.92, b=0.15, a=0.95)
            tr.points = [Point(x=p[0], y=p[1], z=p[2]) for p in trail]
            ma.markers.append(tr)

        # 상단 3D 텍스트 HUD
        mid += 1
        ht = Marker()
        ht.header.stamp = now_msg
        ht.header.frame_id = 'map'
        ht.ns = 'hud'
        ht.id = mid
        ht.type = Marker.TEXT_VIEW_FACING
        ht.pose.position.x, ht.pose.position.y, ht.pose.position.z = gt[0], gt[1], 0.48
        ht.scale.z = 0.058
        ht.color = ColorRGBA(r=0.45, g=1.0, b=0.65, a=1.0)
        ht.text = hud
        ma.markers.append(ht)

        self.pub_markers.publish(ma)
        self.pub_status.publish(String(data=json.dumps(st, ensure_ascii=False)))

    # ---------------------------------------------------------------- 제어 헬퍼
    def sim_sleep(self, sec: float):
        t0 = self.node.get_clock().now().nanoseconds * 1e-9
        while t0 == 0.0:
            time.sleep(0.02)
            t0 = self.node.get_clock().now().nanoseconds * 1e-9
        while (self.node.get_clock().now().nanoseconds * 1e-9) - t0 < sec:
            time.sleep(0.005)

    def send_cmd_vel(self, vx: float, wz: float):
        msg = TwistStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x = float(vx)
        msg.twist.angular.z = float(wz)
        self.pub_cmd_stamped.publish(msg)

    def stop_wheels(self, hold_s: float = 0.20):
        t0 = time.monotonic()
        while time.monotonic() - t0 < hold_s:
            self.send_cmd_vel(0.0, 0.0)
            time.sleep(0.03)

    def drive_to_world(self, gx: float, gy: float, goal_yaw_deg: float):
        """실제 차동 구동 바퀴(/cmd_vel)로 목표 투척 위치까지 주행 및 정밀 조향."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 18.0:
            with self.lock:
                rx, ry, ryaw = self.gt_pose
            dx, dy = gx - rx, gy - ry
            dist = math.hypot(dx, dy)
            if dist < 0.025:
                break
            ang_to = math.atan2(dy, dx)
            err_a = wrap(ang_to - ryaw)
            if abs(err_a) > 0.25:
                self.send_cmd_vel(0.0, float(np.clip(1.6 * err_a, -0.75, 0.75)))
            else:
                v = float(np.clip(0.85 * dist, 0.04, 0.20))
                w = float(np.clip(1.8 * err_a, -0.65, 0.65))
                self.send_cmd_vel(v, w)
            time.sleep(0.03)
        # 목표 방향으로 정밀 회전
        target_yaw = math.radians(goal_yaw_deg)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            with self.lock:
                _, _, ryaw = self.gt_pose
            err_a = wrap(target_yaw - ryaw)
            if abs(err_a) < 0.022:
                break
            self.send_cmd_vel(0.0, float(np.clip(1.8 * err_a, -0.65, 0.65)))
            time.sleep(0.03)
        self.stop_wheels(0.30)

    def move_arm(self, q_tgt: list[float], dur_s: float):
        msg = JointTrajectory()
        msg.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in q_tgt]
        pt.velocities = [0.0, 0.0, 0.0, 0.0]
        pt.time_from_start = Duration(sec=int(dur_s), nanosec=int((dur_s % 1.0) * 1e9))
        msg.points.append(pt)
        self.pub_arm.publish(msg)
        self.sim_sleep(dur_s + 0.15)

    def move_grip(self, pos_m: float, dur_s: float = 0.45, wait_s: float | None = None):
        msg = JointTrajectory()
        msg.joint_names = ['gripper_left_joint']
        pt = JointTrajectoryPoint()
        pt.positions = [float(pos_m)]
        pt.time_from_start = Duration(sec=int(dur_s), nanosec=int((dur_s % 1.0) * 1e9))
        msg.points.append(pt)
        self.pub_grip.publish(msg)
        self.sim_sleep(dur_s + 0.12 if wait_s is None else wait_s)

    def query_brain_rag_throw(self, kind: str, grip_m: float, dtau_j2: float, dist_m: float, ang_deg: float) -> dict:
        payload = json.dumps({
            'kind': kind,
            'grip_m': grip_m,
            'delta_tau_j2_nm': dtau_j2,
            'dist_m': dist_m,
            'angle_deg': ang_deg,
            'interpolate': True,
        }).encode()
        req = urllib.request.Request(f'{self.brain_url}/v1/rag/throw', data=payload, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return json.loads(resp.read().decode())

    def execute_mission_cycle(self, cycle_idx: int, boost_pitch: float = 0.16):
        """3종 쓰레기(캔→BinCan, 종이팩→BinPaper, 페트병→BinPet) 연속 [파지 → 주행 → 토크계측 → RAG투척] 수행."""
        # (item_name, kind, label_ko, bin_name, pick_xy, robot_pick_xy_yaw, throw_dist_m, throw_ang_deg)
        plan_seq = [
            ('Item1', 'can', '알루미늄 캔', 'BinCan', (0.10, 0.08), (0.10, -0.14, 90.0), self.dist_scale, -35.0),
            ('Item3', 'carton', '종이팩', 'BinPaper', (-0.21, 0.10), (-0.21, -0.12, 90.0), self.dist_scale - 0.01, +35.0),
            ('Item2', 'bottle', '페트병', 'BinPet', (0.00, 0.10), (0.00, -0.12, 90.0), self.dist_scale - 0.01, 0.0),
        ]

        # 먼저 무부하 기준 Q_HOLD 자세에서 빈 팔 q2 측정
        self.move_grip(GRIP_OPEN, 0.3)
        self.move_arm(Q_HOLD, 0.8)
        self.sim_sleep(0.25)
        with self.lock:
            q2_empty = self.q[1]

        for step_i, (iname, kind, label_ko, bname, (ix, iy), (px, py, pyaw), t_dist, t_ang) in enumerate(plan_seq, start=1):
            binfo = next(b for b in self.props['bins'] if b['name'] == bname)
            bx = self.ox + binfo['xy_mm'][0] / 1000.0
            by = self.oy + binfo['xy_mm'][1] / 1000.0

            with self.lock:
                self.active_item = iname
                self.trail_pts.clear()
                self.hud_text = f'[{step_i}/3] {label_ko} ({iname}) 집기 위치로 이동 중...'
                self.status_dict.update({'phase': 'approach_pick', 'item': iname, 'kind': kind, 'target_bin': bname, 'cycle': cycle_idx})

            # 1) 팔을 위로 접은 상태(Q_HOLD)에서 아이템 38cm 남쪽 사전 위치로 이동 -> 깨끗한 바닥에 아이템 스폰 -> 22cm 앞까지 직진 접근 후 파지!
            self.move_arm(Q_HOLD, 0.65)
            self.move_grip(GRIP_OPEN, 0.30)
            if step_i == 1 and cycle_idx == 1:
                self.pub_set_robot.publish(String(data=json.dumps({'x': ix, 'y': iy - 0.42, 'yaw_deg': 90.0})))
                self.sim_sleep(0.35)
            self.drive_to_world(ix, iy - 0.38, 90.0)
            self.pub_set_item.publish(String(data=json.dumps({'name': iname, 'x': ix, 'y': iy, 'yaw_deg': 0.0, 'pose': 'up'})))
            self.sim_sleep(0.35)
            self.drive_to_world(ix, iy - 0.215, 90.0)

            # 실측 상대 위치 계산 후 IK 집기 + 파지 성공 확인(재시도 1회 포함)
            for _try in range(2):
                with self.lock:
                    rx, ry, ryaw = self.gt_pose
                    it_now = next(x for x in self.sim_state['items'] if x['name'] == iname)
                dx_w, dy_w = it_now['cx'] - rx, it_now['cy'] - ry
                c, s = math.cos(-ryaw), math.sin(-ryaw)
                cx_b, cy_b = c * dx_w - s * dy_w, s * dx_w + c * dy_w
                gz = 0.072 if kind == 'bottle' else 0.056
                qg = ik(cx_b, cy_b, gz, 0.65) or ik(0.215, 0.0, gz, 0.65)
                qp = ik(max(0.15, cx_b - 0.05), cy_b, gz + 0.055, 0.65) or ik(0.165, 0.0, gz + 0.055, 0.65)

                with self.lock:
                    self.hud_text = f'[{step_i}/3] {label_ko} IK 파지 중...'
                    self.status_dict['phase'] = 'grasping'
                self.move_grip(GRIP_OPEN, 0.25)
                self.move_arm(qp, 0.55)
                self.move_arm(qg, 0.60)
                self.move_grip(GRIP_CLOSED, 0.65, wait_s=0.75)
                self.move_arm(Q_HOLD, 0.70)
                self.sim_sleep(0.25)
                with self.lock:
                    held_ok = (self.grip_q > GRIP_CLOSED + 0.004)
                if held_ok:
                    break
                self.pub_set_item.publish(String(data=json.dumps({'name': iname, 'x': ix, 'y': iy, 'yaw_deg': 0.0, 'pose': 'up'})))
                self.sim_sleep(0.30)
                self.drive_to_world(ix, iy - 0.215, 90.0)

            # 2) 파지 토크(τ_grip) 및 어깨 부하 토크(Δτ_j2) 실측 -> 두뇌 서버 /v1/rag/throw 조회!
            with self.lock:
                g_act = self.grip_q
                q2_act = self.q[1]
            # ros2_control(stiffness=25) 기준 토크 환산
            grip_tau = max(0.0, g_act - GRIP_CLOSED) * 1200.0 * 0.014
            dtau_j2 = max(0.006, 25.0 * abs(q2_act - q2_empty))

            # 3) Nav2 인플레이션 바깥 안전 투척 지점까지 실제 바퀴 주행!
            arad = math.radians(t_ang)
            tx_goal = bx + t_dist * math.sin(arad)
            ty_goal = by - t_dist * math.cos(arad)
            with self.lock:
                self.hud_text = f'[{step_i}/3] {bname} 안전 투척점({tx_goal:+.2f},{ty_goal:+.2f}) 주행 중 (τ_grip={grip_tau:.3f}Nm)'
                self.status_dict['phase'] = 'drive_to_throw_spot'
            self.drive_to_world(tx_goal, ty_goal, 90.0)

            # 정지 후 실제 수거함까지 정밀 거리·방위각 계산 및 RAG 조회
            with self.lock:
                rx, ry, ryaw = self.gt_pose
            real_dist = math.hypot(bx - rx, by - ry)
            # 로봇 북향(+90도) 기준 우측이 음수(-), 좌측이 양수(+) -> RAG 좌표계와 동일
            real_bearing_deg = math.degrees(wrap(math.atan2(by - ry, bx - rx) - ryaw))
            rag = self.query_brain_rag_throw(kind, g_act, dtau_j2, min(0.54, max(0.42, real_dist + 0.07)), real_bearing_deg)
            rp = rag['recommended_params']

            # ros2_control(stiffness=25.0) 위상 보정 + RAG 학습 팔꿈치 완전 신전(q3_end <= -0.55)으로 사거리 확보
            q1_aim = float(math.radians(real_bearing_deg) * 0.91)
            q2_w = float(min(-1.32, rp['q2_wind']))
            q2_e = float(min(0.85, max(0.65, rp['q2_end'] + boost_pitch)))
            q3_w = float(rp['q3_wind'])
            q3_e = float(min(-0.55, rp['q3_end']))
            q4_w = float(rp['q4_wind'])
            q4_e = float(max(0.25, rp['q4_end'] + 0.12))
            t_sw = 0.25
            rel_f = 0.54

            with self.lock:
                self.trail_pts.clear()
                self.hud_text = (
                    f'[{step_i}/3] RAG 매칭: {rag["matched_id"]} | τ_grip={grip_tau:.3f}Nm '
                    f'| dist={real_dist*100:.0f}cm ang={real_bearing_deg:+.0f}° -> 스로우인!'
                )
                self.status_dict.update({
                    'phase': 'overhead_throw',
                    'rag_matched': rag['matched_id'],
                    'grip_torque_nm': round(grip_tau, 4),
                    'estimated_mass_g': rag['estimated_mass_g'],
                    'real_dist_m': round(real_dist, 3),
                    'real_bearing_deg': round(real_bearing_deg, 1),
                    't_swing_s': round(t_sw, 3),
                    'rel_frac': round(rel_f, 3),
                })
            print(f'[foxglove_task] {iname} -> {bname}: pose=({rx:+.3f},{ry:+.3f}) dist={real_dist:.3f}m ang={real_bearing_deg:+.1f}deg rag={rag["matched_id"]}', flush=True)

            # 4) 오버헤드 와인드업 -> 고속 5차 다항식 스윙 & 실시간 스냅 오픈!
            self.stop_wheels(0.15)
            self.move_arm([q1_aim, q2_w, q3_w, q4_w], 0.75)
            self.stop_wheels(0.10)

            ts = JointTrajectory()
            ts.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
            qw = [q1_aim, q2_w, q3_w, q4_w]
            qe = [q1_aim, q2_e, q3_e, q4_e]
            for k_pt in range(1, 13):
                s_f = k_pt / 12.0
                u = quintic(s_f)
                du = dquintic(s_f) / t_sw
                pt = JointTrajectoryPoint()
                pt.positions = [qw[j] + (qe[j] - qw[j]) * u for j in range(4)]
                pt.velocities = [0.0]*4 if k_pt == 12 else [(qe[j] - qw[j]) * du for j in range(4)]
                dur_pt = s_f * t_sw
                pt.time_from_start = Duration(sec=int(dur_pt), nanosec=int((dur_pt % 1.0) * 1e9))
                ts.points.append(pt)

            t_sw0 = self.node.get_clock().now().nanoseconds * 1e-9
            self.pub_arm.publish(ts)
            opened = False
            while True:
                el = (self.node.get_clock().now().nanoseconds * 1e-9) - t_sw0
                self.send_cmd_vel(0.0, 0.0)
                if not opened and el >= rel_f * t_sw:
                    tg = JointTrajectory()
                    tg.joint_names = ['gripper_left_joint']
                    pg = JointTrajectoryPoint()
                    pg.positions = [GRIP_OPEN]
                    pg.time_from_start = Duration(sec=0, nanosec=30_000_000)
                    tg.points.append(pg)
                    self.pub_grip.publish(tg)
                    opened = True
                if el >= t_sw + 0.15:
                    break
                time.sleep(0.003)

            self.sim_sleep(1.30)
            with self.lock:
                it_end = next(x for x in self.sim_state['items'] if x['name'] == iname)
                in_b = it_end.get('in_bin')
                err_cm = math.hypot(it_end['cx'] - bx, it_end['cy'] - by) * 100.0
                ok = (in_b == bname) or (abs(it_end['cx'] - bx) <= 0.123 and abs(it_end['cy'] - by) <= 0.098 and it_end['cz'] <= 0.18)
                if ok:
                    self.status_dict['success_count'] += 1
                self.hud_text = f"{'성공!' if ok else '빗나감'} {label_ko} → {in_b or bname} (오차 {err_cm:.1f} cm)"
                self.status_dict.update({'phase': 'landed', 'last_result': 'PLACED_IN_BIN' if ok else 'MISSED', 'in_bin': in_b, 'err_cm': round(err_cm, 1)})
            print(f'[foxglove_task] RESULT {iname}: ok={ok} in_bin={in_b} pos=({it_end["cx"]:+.3f},{it_end["cy"]:+.3f},{it_end["cz"]:.3f}) err={err_cm:.1f}cm', flush=True)
            self.sim_sleep(1.50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cycles', type=int, default=5, help='3종 쓰레기 전체 반복 사이클 수')
    ap.add_argument('--dist-m', type=float, default=0.38, help='ros2_control(stiffness=25) 기준 수거함 투척 거리 [m]')
    ap.add_argument('--boost-pitch', type=float, default=0.20)
    args = ap.parse_args()

    rclpy.init()
    runner = FoxgloveThrowRunner(dist_scale=args.dist_m)
    spin_th = threading.Thread(target=rclpy.spin, args=(runner.node,), daemon=True)
    spin_th.start()

    while runner.sim_state is None or not runner.have_gt:
        time.sleep(0.05)
    print('[foxglove_task] Connected to live Isaac Arena + ros2_control + Brain RAG!', flush=True)

    for c in range(1, args.cycles + 1):
        runner.execute_mission_cycle(c, boost_pitch=args.boost_pitch)

    import os
    os._exit(0)


if __name__ == '__main__':
    main()
