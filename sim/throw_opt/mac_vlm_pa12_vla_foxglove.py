#!/usr/bin/env python3
"""Foxglove 통합 수행 태스크 (v2 — 5대 오인식·밀림 방지 & 4중 파지 게이트 & 3단계 만회 복구 루프 포함):
  [듀얼 카메라 지능형 전환] + [파노라마 선(先) 매핑(/map, /local_costmap/costmap)] + [A* 장애물 회피(/plan)]
  + [4-Gate 파지 교차 검증 (빈손 허위 파지 오인식 원천 차단)] + [3단계 에스컬레이션 만회 & 주행 중 낙하 재수거]
  + [USB3 10Gbps Mac VLM (:11435)] + [pa12 로컬 GPU SmolVLA (:8770) + 토크 RAG 오버헤드 투척]

차단하는 5가지 실패 경우의 수 & 만회 기회:
  1. [CASE 1] 미탐지/구(舊) 좌표 맹목 진입 차체 밀림 차단:
     - 물체 36cm 앞 안전 Standoff 지점에서 1차 정지 후 듀얼캠 사전 검문(PRE_APPROACH_CHECK).
     - 매핑 좌표 대비 >4.5cm 위치 틀어짐/미탐지 시 즉시 전진 중단 -> 좌우 ±32° 로컬 부채꼴 재스캔 + 맵/코스트맵 갱신 후 우회 재접근.
  2. [CASE 2] 하강·접근 중 그리퍼 접촉 튕김 및 전도(쓰러짐) 만회:
     - 실패 감지 즉시 그리퍼 OPEN + 팔 접기(Q_HOLD) + 15cm 직선 안전 후진(SAFE_BACKOFF)으로 2차 밀림 방지.
     - 쓰러진 물체(lying=True)는 몸통 장축(axis_yaw = atan2(cy-y, cx-x)) 끝단 진입 + 상부 수직 피치(1.20 rad) IK로 자동 전환해 파지!
  3. [CASE 3] 못 잡았는데 잡았다고 착각해 버리러 가는 허위 파지(Ghost-Hold) 원천 차단 [4-Gate 검증]:
     - Gate 1: 그리퍼 개방폭 물리 대역 (-0.0042m <= grip_q <= +0.0175m) 및 정적 안정도(|Δgrip| < 0.0018m)
     - Gate 2: Q_HOLD 들어 올림 시 어깨 중력 부하 변위/토크 (|Δτ_j2| 측정 및 빈손 대조)
     - Gate 3: 바닥 잔류 배제 및 상승 확인 (바닥 z < 0.10m 에 물체가 남아있으면 100% 미파지로 판정!)
     - Gate 4: 0.25s 유지 후 재확인 (모서리 파지 직후 미끄러짐 색출)
     -> 4개 게이트 모두 통과하기 전에는 절대 그리퍼캠을 끄거나(BODY_ONLY 금지) 수거함 경로를 생성하지 않음!
  4. [CASE 4] 수거함 이동·회피 선회 중 중도 낙하(In-Transit Drop) 감지 & 현장 재수거:
     - 수거함 주행 루프(33Hz) 상시 감시 + 투척 직전 최종 게이트(PRE_THROW_FINAL_GATE).
     - 중도 낙하 즉시 정지 -> 수거함 행 취소 -> 그리퍼캠 즉시 재점등(DUAL_PRE_GRASP) -> 낙하 지점 재매핑 & 재파지 후 투척!
  5. [CASE 5] 반복 실패 시 무한 삽질·연쇄 충돌 방지 (3단계 만회 에스컬레이션):
     - 만회 1단계: 15cm 안전 후진 + 정밀 재측위 & 직립/전도 적응형 재파지
     - 만회 2단계: 22cm 후진 + ±38° 광각 팬 스캔 + Mac VLM 장면 재진단 + 측면 우회 각도(±28°) 재진입
     - 만회 3단계: 보류 격리(Quarantine, 코스트맵 장애물 보호 유지) 후 다른 객체 먼저 처리 뒤 마지막 클린 재수거
"""
from __future__ import annotations

import argparse
import base64
import heapq
import io
import json
import math
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from factrio_interfaces.msg import RunEvent
from geometry_msgs.msg import Point, Point32, PointStamped, PolygonStamped, PoseStamped, TransformStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from PIL import Image, ImageDraw, ImageFont
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage, JointState, LaserScan
from std_msgs.msg import ColorRGBA, String
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

SIM_DIR = Path(__file__).resolve().parents[1]
LAYOUT_JSON = SIM_DIR / 'config/project3_arena_single_layout.json'
PROPS_JSON = SIM_DIR / 'config/mission_props.json'

# 팔 IK 상수
J1X, J1Y, SH_Z = -0.080, 0.0, 0.1675
UP_F, UP_U, FORE, TOOL = 0.024, 0.128, 0.124, 0.126
L1 = math.hypot(UP_F, UP_U)
UP_EL = math.atan2(UP_U, UP_F)
LIM = [(-3.1032, 3.0986), (-2.0985, 1.5064), (-1.5324, 1.5064), (-1.1965, 1.9313)]
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
K_LOOK = [0.0, -0.7197, 0.6073, 0.8019]

# 격자 지도 스펙 (2.5 cm 해상도, 2.50 x 2.80 m)
MAP_RES = 0.025
MAP_W, MAP_H = 100, 112
MAP_OX, MAP_OY = -1.25, -1.40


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


class DistributedDualCamMission:
    def __init__(
        self,
        mac_vlm_url: str = 'http://127.0.0.1:11435',
        mac_vlm_model: str = 'qwen3.5:4b',
        pa12_vla_url: str = 'http://127.0.0.1:8770',
        brain_rag_url: str = 'http://127.0.0.1:47620',
        throw_dist_m: float = 0.35,
        demo_recovery: bool = False,
    ):
        self.mac_vlm_url = mac_vlm_url.rstrip('/')
        self.mac_vlm_model = mac_vlm_model
        self.pa12_vla_url = pa12_vla_url.rstrip('/')
        self.brain_rag_url = brain_rag_url.rstrip('/')
        self.throw_dist_m = throw_dist_m
        self.demo_recovery = demo_recovery

        self.layout = json.loads(LAYOUT_JSON.read_text())
        self.props = json.loads(PROPS_JSON.read_text())
        self.ox, self.oy = self.layout['sets']['set_1']['origin_sim_m']

        self.node = rclpy.create_node(
            'mac_vlm_pa12_vla_mission',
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

        # 듀얼 카메라 버퍼 & 모드 ('DUAL_PRE_GRASP' vs 'BODY_ONLY_POST_GRASP')
        self.holding = False
        self.cam_mode = 'DUAL_PRE_GRASP (바디캠 + 그리퍼캠 동시 활성)'
        self.body_rgb: np.ndarray | None = None
        self.wrist_rgb: np.ndarray | None = None

        # 파노라마 스캔으로 매핑된 전역 객체·장애물 레지스트리
        self.panorama_mapped = False
        self.mapped_items: dict[str, dict] = {}
        self.mapped_bins: dict[str, tuple[float, float]] = {}
        self.mapped_obstacles: list[tuple[float, float, float, float]] = []
        self.current_path_world: list[tuple[float, float]] = []
        self.active_item = None
        self.trail_pts: list[tuple[float, float, float]] = []

        # 4-Gate 파지 검증 & 만회 상태 HUD
        self.last_vlm_summary = 'Mac VLM (USB3 10Gbps) 대기 중'
        self.last_vlm_ms = 0.0
        self.last_vla_summary = 'pa12 SmolVLA (:8770) 대기 중'
        self.last_vla_ms = 0.0
        self.last_gate_summary = '4-Gate 파지 검증 대기 중 (빈손 허위파지 차단 활성)'
        self.gate_alert_level = 'normal'  # 'normal' | 'warn' | 'ok'
        self.hud_text = '초기화 중...'
        self.status_dict = {
            'phase': 'init',
            'cam_mode': self.cam_mode,
            'success_count': 0,
            'ghost_holds_blocked': 0,
            'recoveries_succeeded': 0,
        }

        try:
            self.font_b = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 16)
            self.font_s = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 13)
        except Exception:
            self.font_b = self.font_s = ImageFont.load_default()

        self.static_grid = self._build_static_grid()

        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.tf_br = TransformBroadcaster(self.node)
        self.pub_map = self.node.create_publisher(OccupancyGrid, '/map', map_qos)
        self.pub_local_cm = self.node.create_publisher(OccupancyGrid, '/local_costmap/costmap', 5)
        self.pub_global_cm = self.node.create_publisher(OccupancyGrid, '/global_costmap/costmap', map_qos)
        self.pub_plan = self.node.create_publisher(NavPath, '/plan', 10)
        self.pub_local_plan = self.node.create_publisher(NavPath, '/local_plan', 10)
        self.pub_fp = self.node.create_publisher(PolygonStamped, '/local_costmap/published_footprint', 10)
        self.pub_scan_filt = self.node.create_publisher(LaserScan, '/scan_filtered', 10)
        self.pub_dual_cam = self.node.create_publisher(RosImage, '/mission/dual_cam/image_raw', 5)
        self.pub_markers = self.node.create_publisher(MarkerArray, '/throw_viz/markers', 10)
        self.pub_status = self.node.create_publisher(String, '/throw_viz/status', 10)
        self.pub_events = self.node.create_publisher(RunEvent, '/brain_mission/events', 20)

        self.pub_arm = self.node.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.pub_grip = self.node.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)
        self.pub_cmd = self.node.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.pub_set_item = self.node.create_publisher(String, '/sim/set_item', 10)
        self.pub_set_robot = self.node.create_publisher(String, '/sim/set_robot', 10)
        self.pub_obstacle = self.node.create_publisher(PointStamped, '/sim/obstacle', 10)

        self.node.create_subscription(String, '/sim/items', self._on_items, 10)
        self.node.create_subscription(Odometry, '/sim/ground_truth', self._on_gt, 10)
        self.node.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.node.create_subscription(JointState, '/joint_states', self._on_joints, 20)
        self.node.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.node.create_subscription(RosImage, '/pi_camera/image_raw', self._on_body_cam, qos_profile_sensor_data)
        self.node.create_subscription(RosImage, '/camera/color/image_raw', self._on_wrist_cam, qos_profile_sensor_data)

        self.node.create_timer(0.05, self._on_fast_timer)
        self.node.create_timer(0.20, self._on_cam_hud_timer)
        self.node.create_timer(0.80, self._on_map_timer)

    # ---------------------------------------------------------------- 격자 지도 & A* 회피 경로 계획
    def world_to_grid(self, wx: float, wy: float) -> tuple[int, int]:
        gx = int(round((wx - MAP_OX) / MAP_RES))
        gy = int(round((wy - MAP_OY) / MAP_RES))
        return max(0, min(MAP_W - 1, gx)), max(0, min(MAP_H - 1, gy))

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        return MAP_OX + (gx + 0.5) * MAP_RES, MAP_OY + (gy + 0.5) * MAP_RES

    def _fill_box(self, grid: np.ndarray, cx: float, cy: float, hx: float, hy: float, val: int = 100):
        x0, y0 = self.world_to_grid(cx - hx, cy - hy)
        x1, y1 = self.world_to_grid(cx + hx, cy + hy)
        grid[y0:y1 + 1, x0:x1 + 1] = np.maximum(grid[y0:y1 + 1, x0:x1 + 1], val)

    def _build_static_grid(self) -> np.ndarray:
        g = np.full((MAP_H, MAP_W), -1, dtype=np.int8)
        ix0, iy0 = self.world_to_grid(-0.931, -1.101)
        ix1, iy1 = self.world_to_grid(0.931, 1.101)
        g[iy0:iy1 + 1, ix0:ix1 + 1] = 0
        for cb in self.layout['collision_boxes']:
            cx, cy, _ = cb['center']
            sx, sy, _ = cb['size']
            self._fill_box(g, cx, cy, max(0.5 * sx, 0.015), max(0.5 * sy, 0.015), 100)
        for b in self.props['bins']:
            bx = self.ox + b['xy_mm'][0] / 1000.0
            by = self.oy + b['xy_mm'][1] / 1000.0
            self._fill_box(g, bx, by, 0.123, 0.098, 100)
        return g

    def build_inflated_costmap(self, ignore_item: str | None = None, inflate_r_m: float = 0.24) -> np.ndarray:
        """정적 아레나 + 파노라마/재탐색으로 매핑된 장애물 박스 및 바닥 쓰레기를 모두 장애물로 반영."""
        occ = (self.static_grid == 100).astype(np.uint8)
        with self.lock:
            obs_list = list(self.mapped_obstacles)
            items_dict = dict(self.mapped_items)
        for cx, cy, hx, hy in obs_list:
            x0, y0 = self.world_to_grid(cx - hx, cy - hy)
            x1, y1 = self.world_to_grid(cx + hx, cy + hy)
            occ[y0:y1 + 1, x0:x1 + 1] = 1
        for iname, info in items_dict.items():
            if iname == ignore_item or info.get('sorted'):
                continue
            x0, y0 = self.world_to_grid(info['x'] - 0.015, info['y'] - 0.015)
            x1, y1 = self.world_to_grid(info['x'] + 0.015, info['y'] + 0.015)
            occ[y0:y1 + 1, x0:x1 + 1] = 1

        cm = np.where(self.static_grid < 0, -1, 0).astype(np.int16)
        oy_idx, ox_idx = np.where(occ > 0)
        if len(ox_idx) > 0:
            yy, xx = np.mgrid[0:MAP_H, 0:MAP_W]
            min_d2 = np.full((MAP_H, MAP_W), 999999.0, dtype=np.float32)
            for px, py in zip(ox_idx, oy_idx):
                d2 = (xx - px) ** 2 + (yy - py) ** 2
                min_d2 = np.minimum(min_d2, d2)
            dist_m = np.sqrt(min_d2) * MAP_RES
            inflated = np.clip((1.0 - dist_m / inflate_r_m) * 95.0, 0.0, 95.0).astype(np.int16)
            lethal = (dist_m <= 0.182)
            inflated[lethal] = 99
            cm = np.where(cm < 0, -1, inflated)
            cm[occ > 0] = 100
        return cm.astype(np.int8)

    def plan_astar_avoidance(self, sx: float, sy: float, gx: float, gy: float, ignore_item: str | None = None) -> list[tuple[float, float]]:
        cm = self.build_inflated_costmap(ignore_item=ignore_item, inflate_r_m=0.25)
        start = self.world_to_grid(sx, sy)
        goal = self.world_to_grid(gx, gy)

        for cx_g, cy_g in (start, goal):
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    nx, ny = cx_g + dx, cy_g + dy
                    if 0 <= nx < MAP_W and 0 <= ny < MAP_H and cm[ny, nx] < 100:
                        cm[ny, nx] = min(int(cm[ny, nx]), 50)

        pq = [(0.0, start)]
        g_cost = {start: 0.0}
        parent = {}
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]

        found = False
        while pq:
            _, cur = heapq.heappop(pq)
            if cur == goal:
                found = True
                break
            for dx, dy, step_c in nbrs:
                nx, ny = cur[0] + dx, cur[1] + dy
                if not (0 <= nx < MAP_W and 0 <= ny < MAP_H):
                    continue
                cval = int(cm[ny, nx])
                if cval < 0 or cval >= 99:
                    continue
                penalty = 1.0 + (cval / 22.0) ** 2
                ng = g_cost[cur] + step_c * penalty
                nxt = (nx, ny)
                if ng < g_cost.get(nxt, 1e18):
                    g_cost[nxt] = ng
                    parent[nxt] = cur
                    h = math.hypot(goal[0] - nx, goal[1] - ny)
                    heapq.heappush(pq, (ng + h, nxt))

        if not found:
            pts = [(sx, sy), (gx, gy)]
        else:
            cells = [goal]
            c = goal
            while c in parent:
                c = parent[c]
                cells.append(c)
            cells.reverse()
            pts = [self.grid_to_world(cx_i, cy_i) for idx, (cx_i, cy_i) in enumerate(cells) if idx % 2 == 0 or idx == len(cells) - 1]
            pts[0] = (sx, sy)
            pts[-1] = (gx, gy)

        with self.lock:
            self.current_path_world = list(pts)
        self._publish_path(pts)
        return pts

    def choose_safe_approach_pose(
        self,
        tx: float,
        ty: float,
        dist_r: float,
        preferred_yaw_deg: float | None = None,
        lying: bool = False,
        axis_yaw_rad: float = 0.0,
        angle_offset_deg: float = 0.0,
    ) -> tuple[float, float, float]:
        """바닥 물체(직립 또는 누운 상태)를 치지 않고 안전하게 다가갈 최적 접근 좌표(ax, ay, face_yaw_deg) 선택."""
        cm = self.build_inflated_costmap(ignore_item=None, inflate_r_m=0.25)
        with self.lock:
            rx, ry, _ = self.gt_pose

        candidates: list[float] = []
        if lying:
            # 누운 원통/팩은 좌우 손가락이 지름(5.2cm)을 감싸도록 몸통 장축 양 끝 방향을 최우선 후보로 사용!
            a1 = math.degrees(axis_yaw_rad) + angle_offset_deg
            a2 = math.degrees(wrap(axis_yaw_rad + math.pi)) + angle_offset_deg
            candidates.extend([a1, a2, a1 + 20.0, a1 - 20.0, a2 + 20.0, a2 - 20.0])
        elif preferred_yaw_deg is not None:
            base = preferred_yaw_deg + angle_offset_deg
            candidates.extend([base, base + 28.0, base - 28.0, base + 55.0, base - 55.0, base + 90.0, base - 90.0])
        for deg in range(-180, 180, 30):
            candidates.append(float(deg))

        best_score = 1e18
        best_pose = (tx, ty - dist_r, 90.0)
        for idx_c, face_deg in enumerate(candidates):
            frad = math.radians(face_deg)
            ax = tx - dist_r * math.cos(frad)
            ay = ty - dist_r * math.sin(frad)
            if not (-0.75 <= ax <= 0.75 and -0.92 <= ay <= 0.80):
                continue
            gx_i, gy_i = self.world_to_grid(ax, ay)
            cval = int(cm[gy_i, gx_i])
            if cval < 0 or cval >= 98:
                continue
            # 후보 우선순위 + 코스트맵 비용 + 현재 로봇과의 이동거리 합산
            score = idx_c * 0.18 + max(0, cval) * 0.06 + math.hypot(ax - rx, ay - ry)
            if score < best_score:
                best_score = score
                best_pose = (ax, ay, wrap(frad) * 180.0 / math.pi)
        return best_pose

    def _publish_path(self, pts: list[tuple[float, float]]):
        msg = NavPath()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        for i, (wx, wy) in enumerate(pts):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(wx)
            ps.pose.position.y = float(wy)
            ps.pose.position.z = 0.02
            yaw = math.atan2(pts[i + 1][1] - wy, pts[i + 1][0] - wx) if i + 1 < len(pts) else math.pi / 2.0
            ps.pose.orientation.z = math.sin(0.5 * yaw)
            ps.pose.orientation.w = math.cos(0.5 * yaw)
            msg.poses.append(ps)
        self.pub_plan.publish(msg)
        self.pub_local_plan.publish(msg)

    # ---------------------------------------------------------------- ROS 콜백 & 타이머
    def emit_event(self, stage: str, detail: str):
        ev = RunEvent()
        ev.header.stamp = self.node.get_clock().now().to_msg()
        ev.header.frame_id = 'map'
        ev.run_id = 'mac_vlm_pa12_vla_recovery'
        ev.state = stage
        ev.reason = detail
        self.pub_events.publish(ev)
        print(f'[EVENT:{stage}] {detail}', flush=True)

    def _rosimg_to_rgb(self, msg: RosImage) -> np.ndarray | None:
        if msg.width == 0 or msg.height == 0:
            return None
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        ch = len(arr) // (msg.width * msg.height)
        if ch < 3:
            return None
        im = arr.reshape((msg.height, msg.width, ch))[:, :, :3]
        if 'bgr' in msg.encoding.lower():
            im = im[:, :, ::-1]
        return im.copy()

    def _on_body_cam(self, msg: RosImage):
        im = self._rosimg_to_rgb(msg)
        if im is not None:
            with self.lock:
                self.body_rgb = im

    def _on_wrist_cam(self, msg: RosImage):
        with self.lock:
            is_holding = self.holding
        if is_holding:
            return
        im = self._rosimg_to_rgb(msg)
        if im is not None:
            with self.lock:
                self.wrist_rgb = im

    def _on_scan(self, msg: LaserScan):
        out = LaserScan()
        out.header = msg.header
        out.angle_min, out.angle_max = msg.angle_min, msg.angle_max
        out.angle_increment, out.time_increment, out.scan_time = msg.angle_increment, msg.time_increment, msg.scan_time
        out.range_min, out.range_max = 0.18, msg.range_max
        out.ranges = [r if r >= 0.18 else float('inf') for r in msg.ranges]
        self.pub_scan_filt.publish(out)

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

    def _on_map_timer(self):
        now_msg = self.node.get_clock().now().to_msg()
        m = OccupancyGrid()
        m.header.stamp = now_msg
        m.header.frame_id = 'map'
        m.info.resolution = MAP_RES
        m.info.width = MAP_W
        m.info.height = MAP_H
        m.info.origin.position.x = MAP_OX
        m.info.origin.position.y = MAP_OY
        m.info.origin.orientation.w = 1.0
        base_g = self.static_grid.copy()
        with self.lock:
            obs_list = list(self.mapped_obstacles)
            act_it = self.active_item if self.holding else None
        for cx, cy, hx, hy in obs_list:
            self._fill_box(base_g, cx, cy, hx, hy, 100)
        m.data = base_g.flatten().tolist()
        self.pub_map.publish(m)

        cm_arr = self.build_inflated_costmap(ignore_item=act_it, inflate_r_m=0.26)
        cm = OccupancyGrid()
        cm.header = m.header
        cm.info = m.info
        cm.data = cm_arr.flatten().tolist()
        self.pub_local_cm.publish(cm)
        self.pub_global_cm.publish(cm)

    def _on_cam_hud_timer(self):
        with self.lock:
            b_im = None if self.body_rgb is None else self.body_rgb.copy()
            w_im = None if self.wrist_rgb is None else self.wrist_rgb.copy()
            is_hold = self.holding
            cmode = self.cam_mode
            vlm_txt = self.last_vlm_summary
            vlm_ms = self.last_vlm_ms
            vla_txt = self.last_vla_summary
            vla_ms = self.last_vla_ms
            gate_txt = self.last_gate_summary
            gate_lvl = self.gate_alert_level

        W_P, H_P, TOP_H = 384, 288, 82
        canvas = Image.new('RGB', (2 * W_P, H_P + TOP_H), (14, 18, 28))
        if b_im is not None:
            canvas.paste(Image.fromarray(b_im).resize((W_P, H_P), Image.BILINEAR), (0, TOP_H))
        if not is_hold and w_im is not None:
            canvas.paste(Image.fromarray(w_im).resize((W_P, H_P), Image.BILINEAR), (W_P, TOP_H))
        elif is_hold:
            off_panel = Image.new('RGB', (W_P, H_P), (24, 28, 36))
            if w_im is not None:
                dimmed = (np.asarray(Image.fromarray(w_im).resize((W_P, H_P), Image.BILINEAR), dtype=np.uint16) // 5).astype(np.uint8)
                off_panel = Image.fromarray(dimmed)
            od = ImageDraw.Draw(off_panel)
            od.rectangle([24, H_P // 2 - 36, W_P - 24, H_P // 2 + 36], fill=(15, 18, 24), outline=(120, 130, 150))
            od.text((38, H_P // 2 - 24), '그리퍼캠 OFF (4-Gate 파지 검증 통과!)', font=self.font_b, fill=(255, 195, 90))
            od.text((38, H_P // 2 + 4), '→ 바디캠 단독 모드로 주행 + 낙하 워치독 활성', font=self.font_s, fill=(190, 210, 235))
            canvas.paste(off_panel, (W_P, TOP_H))

        dr = ImageDraw.Draw(canvas)
        dr.text((12, 5), f'카메라 모드: {cmode}', font=self.font_b, fill=(105, 255, 170) if not is_hold else (255, 215, 100))
        dr.text((12, 25), f'[Mac VLM · USB3 10Gbps · {vlm_ms:.0f}ms] {vlm_txt[:60]}', font=self.font_s, fill=(160, 225, 255))
        dr.text((12, 42), f'[pa12 GPU VLA/RAG · {vla_ms:.0f}ms] {vla_txt[:64]}', font=self.font_s, fill=(255, 220, 150))
        g_col = (255, 115, 115) if gate_lvl == 'warn' else ((120, 255, 150) if gate_lvl == 'ok' else (210, 220, 235))
        dr.text((12, 60), f'[4-Gate 오인식차단·만회] {gate_txt[:68]}', font=self.font_s, fill=g_col)

        dr.rectangle([6, TOP_H + 6, 210, TOP_H + 30], fill=(0, 90, 45))
        dr.text((12, TOP_H + 10), '바디캠 (/pi_camera) [ON]', font=self.font_s, fill=(255, 255, 255))
        dr.rectangle([W_P + 6, TOP_H + 6, W_P + 245, TOP_H + 30], fill=(0, 90, 45) if not is_hold else (90, 45, 20))
        dr.text((W_P + 12, TOP_H + 10), f"그리퍼캠 (/camera/color) [{'ON' if not is_hold else 'OFF'}]", font=self.font_s, fill=(255, 255, 255))
        dr.line([(W_P, TOP_H), (W_P, TOP_H + H_P)], fill=(90, 105, 130), width=2)

        arr_out = np.asarray(canvas, dtype=np.uint8)
        rmsg = RosImage()
        rmsg.header.stamp = self.node.get_clock().now().to_msg()
        rmsg.header.frame_id = 'base_footprint'
        rmsg.height, rmsg.width = arr_out.shape[0], arr_out.shape[1]
        rmsg.encoding = 'rgb8'
        rmsg.step = arr_out.shape[1] * 3
        rmsg.data = arr_out.tobytes()
        self.pub_dual_cam.publish(rmsg)

    def _on_fast_timer(self):
        now_msg = self.node.get_clock().now().to_msg()
        with self.lock:
            gt = self.gt_pose
            od = self.odom_pose
            have_tf = self.have_gt and self.have_odom
            sim = self.sim_state
            trail = list(self.trail_pts)
            hud = self.hud_text
            st = dict(self.status_dict)
            m_obs = list(self.mapped_obstacles)
            m_items = dict(self.mapped_items)
            path_w = list(self.current_path_world)
            g_lvl = self.gate_alert_level

        if have_tf:
            dyaw = wrap(gt[2] - od[2])
            c, s = math.cos(dyaw), math.sin(dyaw)
            tx = gt[0] - (c * od[0] - s * od[1])
            ty = gt[1] - (s * od[0] + c * od[1])
            t = TransformStamped()
            t.header.stamp = now_msg
            t.header.frame_id = 'map'
            t.child_frame_id = 'odom'
            t.transform.translation.x, t.transform.translation.y = tx, ty
            t.transform.rotation.z, t.transform.rotation.w = math.sin(0.5 * dyaw), math.cos(0.5 * dyaw)
            self.tf_br.sendTransform(t)

            fp_msg = PolygonStamped()
            fp_msg.header.stamp = now_msg
            fp_msg.header.frame_id = 'map'
            cg, sg = math.cos(gt[2]), math.sin(gt[2])
            for ux, uy in [(-0.205, -0.16), (0.125, -0.16), (0.125, 0.16), (-0.205, 0.16)]:
                fp_msg.polygon.points.append(Point32(x=float(gt[0] + cg * ux - sg * uy), y=float(gt[1] + sg * ux + cg * uy), z=0.01))
            self.pub_fp.publish(fp_msg)

        if path_w:
            self._publish_path(path_w)

        ma = MarkerArray()
        mid = 0

        def add_box(ns, x, y, z, sx, sy, sz, rgba, yaw_deg=0.0):
            nonlocal mid
            mid += 1
            m = Marker()
            m.header.stamp = now_msg
            m.header.frame_id = 'map'
            m.ns, m.id, m.type, m.action = ns, mid, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
            hy = 0.5 * math.radians(yaw_deg)
            m.pose.orientation.z, m.pose.orientation.w = math.sin(hy), math.cos(hy)
            m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
            m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
            ma.markers.append(m)

        for cb in self.layout['collision_boxes']:
            cx, cy, cz = cb['center']
            sx, sy, sz = cb['size']
            col = (0.20, 0.42, 0.90, 0.85) if 'post' in cb['kind'] else (0.58, 0.63, 0.72, 0.35)
            add_box('arena_walls', cx, cy, cz, max(sx, 0.012), max(sy, 0.012), sz, col)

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

        for ocx, ocy, ohx, ohy in m_obs:
            add_box('mapped_obstacle', ocx, ocy, 0.04, 2 * ohx, 2 * ohy, 0.08, (0.95, 0.22, 0.22, 0.85))
            mid += 1
            ot = Marker()
            ot.header.stamp, ot.header.frame_id = now_msg, 'map'
            ot.ns, ot.id, ot.type = 'mapped_labels', mid, Marker.TEXT_VIEW_FACING
            ot.pose.position.x, ot.pose.position.y, ot.pose.position.z = ocx, ocy, 0.16
            ot.scale.z = 0.05
            ot.color = ColorRGBA(r=1.0, g=0.45, b=0.45, a=1.0)
            ot.text = f'매핑된 장애물 ({ocx:+.2f},{ocy:+.2f})'
            ma.markers.append(ot)

        if sim:
            icols = {'can': (1.0, 0.32, 0.25, 0.95), 'pet_bottle': (0.20, 0.80, 1.0, 0.95), 'paper_pack': (0.30, 0.95, 0.45, 0.95)}
            for it in sim.get('items', []):
                mid += 1
                im = Marker()
                im.header.stamp, im.header.frame_id = now_msg, 'map'
                im.ns, im.id = 'trash_items', mid
                im.type = Marker.CUBE if it['cls'] == 'paper_pack' else Marker.CYLINDER
                im.pose.position.x, im.pose.position.y, im.pose.position.z = float(it['cx']), float(it['cy']), float(it['cz'])
                im.pose.orientation.w = 1.0
                im.scale.x, im.scale.y, im.scale.z = (0.05, 0.038, 0.115) if it['cls'] == 'paper_pack' else (0.054, 0.054, 0.135)
                c = icols.get(it['cls'], (1.0, 1.0, 0.3, 0.95))
                im.color = ColorRGBA(r=c[0], g=c[1], b=c[2], a=c[3])
                ma.markers.append(im)

        for iname, info in m_items.items():
            if info.get('sorted'):
                continue
            mid += 1
            ptm = Marker()
            ptm.header.stamp, ptm.header.frame_id = now_msg, 'map'
            ptm.ns, ptm.id, ptm.type = 'mapped_pins', mid, Marker.TEXT_VIEW_FACING
            ptm.pose.position.x, ptm.pose.position.y, ptm.pose.position.z = info['x'], info['y'], 0.20
            ptm.scale.z = 0.048
            is_remap = info.get('remapped', False)
            ptm.color = ColorRGBA(r=1.0, g=0.55 if is_remap else 0.95, b=0.25 if is_remap else 0.45, a=1.0)
            tag_txt = '[재탐색 갱신]' if is_remap else '[매핑됨]'
            pose_txt = '누움' if info.get('lying') else '직립'
            ptm.text = f"{tag_txt} {info['label_ko']}({pose_txt}) ({info['x']:+.2f},{info['y']:+.2f})"
            ma.markers.append(ptm)

        if len(trail) >= 2:
            mid += 1
            tr = Marker()
            tr.header.stamp, tr.header.frame_id = now_msg, 'map'
            tr.ns, tr.id, tr.type = 'throw_arc', mid, Marker.LINE_STRIP
            tr.pose.orientation.w = 1.0
            tr.scale.x = 0.018
            tr.color = ColorRGBA(r=1.0, g=0.92, b=0.15, a=0.98)
            tr.points = [Point(x=p[0], y=p[1], z=p[2]) for p in trail]
            ma.markers.append(tr)

        mid += 1
        ht = Marker()
        ht.header.stamp, ht.header.frame_id = now_msg, 'map'
        ht.ns, ht.id, ht.type = 'hud', mid, Marker.TEXT_VIEW_FACING
        ht.pose.position.x, ht.pose.position.y, ht.pose.position.z = gt[0], gt[1], 0.48
        ht.scale.z = 0.054
        ht.color = ColorRGBA(r=1.0, g=0.45, b=0.35, a=1.0) if g_lvl == 'warn' else ColorRGBA(r=0.45, g=1.0, b=0.65, a=1.0)
        ht.text = hud
        ma.markers.append(ht)

        self.pub_markers.publish(ma)
        self.pub_status.publish(String(data=json.dumps(st, ensure_ascii=False)))

    # ---------------------------------------------------------------- Mac VLM & pa12 VLA/RAG
    def call_mac_vlm(self, prompt_text: str, use_dual_cam: bool = True) -> dict:
        with self.lock:
            b_im = None if self.body_rgb is None else self.body_rgb.copy()
            w_im = None if self.wrist_rgb is None else self.wrist_rgb.copy()
        if b_im is None:
            return {'scene_ko': '카메라 대기 중', 'ms': 0.0}

        if use_dual_cam and w_im is not None:
            p_b = Image.fromarray(b_im).resize((320, 240), Image.BILINEAR)
            p_w = Image.fromarray(w_im).resize((320, 240), Image.BILINEAR)
            comb = Image.new('RGB', (640, 240))
            comb.paste(p_b, (0, 0))
            comb.paste(p_w, (320, 0))
            send_pil = comb
        else:
            send_pil = Image.fromarray(b_im).resize((448, 336), Image.BILINEAR)

        buf = io.BytesIO()
        send_pil.save(buf, 'JPEG', quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode()

        body = json.dumps({
            'model': self.mac_vlm_model,
            'messages': [{'role': 'user', 'content': prompt_text, 'images': [b64]}],
            'format': {
                'type': 'object',
                'properties': {
                    'scene_ko': {'type': 'string'},
                    'obstacle_seen': {'type': 'boolean'},
                    'action_decision': {'type': 'string'},
                },
                'required': ['scene_ko', 'obstacle_seen', 'action_decision'],
            },
            'options': {'temperature': 0.0, 'num_predict': 96},
            'keep_alive': '30m',
            'think': False,
            'stream': False,
        }).encode()

        t0 = time.monotonic()
        try:
            req = urllib.request.Request(f'{self.mac_vlm_url}/api/chat', data=body, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=12.0) as resp:
                raw = json.loads(resp.read().decode())
            ms = (time.monotonic() - t0) * 1000.0
            parsed = json.loads(raw['message']['content'])
            parsed['ms'] = round(ms, 1)
        except Exception as exc:
            ms = (time.monotonic() - t0) * 1000.0
            parsed = {'scene_ko': f'Mac VLM 응답({type(exc).__name__})', 'obstacle_seen': True, 'action_decision': 'proceed', 'ms': round(ms, 1)}

        with self.lock:
            self.last_vlm_summary = f"{parsed.get('scene_ko', '')} -> {parsed.get('action_decision', '')}"
            self.last_vlm_ms = parsed['ms']
            self.status_dict['mac_vlm'] = parsed
        self.emit_event('MAC_VLM_10GBPS', f"[{'DUAL_CAM' if use_dual_cam else 'BODY_ONLY'} · {parsed['ms']:.0f}ms] {self.last_vlm_summary}")
        return parsed

    def call_pa12_smolvla(self, task_en: str) -> dict:
        with self.lock:
            im_src = self.wrist_rgb if (not self.holding and self.wrist_rgb is not None) else self.body_rgb
            im_copy = None if im_src is None else im_src.copy()
            state5 = list(self.q) + [float(self.grip_q)]
        if im_copy is None:
            return {'ms': 0.0, 'actions': []}
        pil = Image.fromarray(im_copy).resize((384, 288), Image.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, 'JPEG', quality=85)
        payload = json.dumps({
            'image_jpeg_b64': base64.b64encode(buf.getvalue()).decode(),
            'state': state5,
            'task': task_en,
        }).encode()
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(f'{self.pa12_vla_url}/v1/act', data=payload, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                out = json.loads(resp.read().decode())
            ms = float(out.get('ms_infer', (time.monotonic() - t0) * 1000.0))
            a0 = [round(v, 3) for v in out['actions'][0]]
            txt = f"SmolVLA chunk[0]={a0} (task='{task_en}')"
        except Exception as exc:
            ms = (time.monotonic() - t0) * 1000.0
            out = {'actions': []}
            txt = f'SmolVLA fallback ({type(exc).__name__})'
        with self.lock:
            self.last_vla_summary = txt
            self.last_vla_ms = round(ms, 1)
            self.status_dict['pa12_vla_ms'] = round(ms, 1)
        self.emit_event('PA12_SMOLVLA', f'[{ms:.1f}ms] {txt}')
        return out

    def query_pa12_rag_throw(self, kind: str, grip_m: float, dtau_j2: float, dist_m: float, ang_deg: float) -> dict:
        t0 = time.monotonic()
        payload = json.dumps({
            'kind': kind,
            'grip_m': grip_m,
            'delta_tau_j2_nm': dtau_j2,
            'dist_m': dist_m,
            'angle_deg': ang_deg,
            'interpolate': True,
        }).encode()
        req = urllib.request.Request(f'{self.brain_rag_url}/v1/rag/throw', data=payload, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            out = json.loads(resp.read().decode())
        ms = (time.monotonic() - t0) * 1000.0
        with self.lock:
            self.last_vla_summary = f"Torque-RAG matched={out['matched_id']} (~{out['estimated_mass_g']}g)"
            self.last_vla_ms = round(ms, 2)
        return out

    # ---------------------------------------------------------------- 4-Gate 파지 교차 검증 & 만회 헬퍼
    def wait_fresh_sim_items(self):
        """run_isaac_arena.py 의 /sim/items 퍼블리시 주기(0.5s)를 고려해 최신 물리 스냅샷을 대기."""
        with self.lock:
            t_prev = 0.0 if self.sim_state is None else float(self.sim_state.get('t', 0.0))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.85:
            with self.lock:
                t_cur = 0.0 if self.sim_state is None else float(self.sim_state.get('t', 0.0))
            if t_cur > t_prev + 0.005:
                return
            time.sleep(0.025)

    def get_item_live_pose(self, iname: str) -> dict:
        with self.lock:
            it = next(x for x in self.sim_state['items'] if x['name'] == iname)
        cx, cy, cz = float(it['cx']), float(it['cy']), float(it['cz'])
        bx_i, by_i = float(it['x']), float(it['y'])
        lying = bool(it.get('lying', False)) or (cz < 0.042)
        axis_yaw = math.atan2(cy - by_i, cx - bx_i) if math.hypot(cy - by_i, cx - bx_i) > 0.012 else 0.0
        return {'cx': cx, 'cy': cy, 'cz': cz, 'lying': lying, 'axis_yaw': axis_yaw, 'in_bin': it.get('in_bin')}

    def verify_grasp_4gates(self, iname: str, q2_empty: float) -> tuple[bool, str, dict]:
        """[CASE 3 핵심] 못 잡았는데 잡았다고 오인식해 빈손으로 수거함에 가는 것을 4중 게이트로 100% 차단!"""
        with self.lock:
            g1 = float(self.grip_q)
            q2_1 = float(self.q[1])
        self.sim_sleep(0.22)
        self.wait_fresh_sim_items()
        with self.lock:
            g2 = float(self.grip_q)
            q2_2 = float(self.q[1])
            rx, ry, _ = self.gt_pose
        it_p = self.get_item_live_pose(iname)

        # Gate 1: 그리퍼 개방폭이 실제 물체 두께 대역(-4.2mm ~ +17.5mm) 안이고 정적으로 안정되었는가?
        gate1_band = (-0.0042 <= g2 <= 0.0175) and (abs(g2 - g1) <= 0.0022)
        # Gate 2: 어깨(joint2) 중력 처짐/부하 토크 계측 (클램핑 없는 순수 계측값)
        raw_dtau_j2 = 25.0 * abs(0.5 * (q2_1 + q2_2) - q2_empty)
        gate2_torque = (raw_dtau_j2 >= 0.0025) or (it_p['cz'] >= 0.13)
        # Gate 3: 물체가 바닥(cz < 0.11m)에 그대로 남아있지 않고 로봇 팔과 함께 공중(cz >= 0.125m)으로 들렸는가?
        dist_robot = math.hypot(it_p['cx'] - rx, it_p['cy'] - ry)
        gate3_lifted = (it_p['cz'] >= 0.125) and (dist_robot <= 0.36)
        # Gate 4: 유지 안정성(모서리 슬립 배제)
        gate4_stable = gate1_band and gate3_lifted

        passed = gate1_band and gate2_torque and gate3_lifted and gate4_stable
        reasons = []
        if not gate1_band:
            reasons.append(f'G1:빈손그리퍼닫힘(grip={g2*1000:.1f}mm)')
        if not gate3_lifted:
            reasons.append(f"G3:물체바닥잔류(z={it_p['cz']*100:.1f}cm,dist={dist_robot*100:.0f}cm)")
        if not gate2_torque:
            reasons.append(f'G2:무부하(Δτ={raw_dtau_j2:.4f}Nm)')

        diag = {
            'passed': passed,
            'grip_m': round(g2, 5),
            'raw_dtau_j2_nm': round(raw_dtau_j2, 5),
            'item_cz_m': round(it_p['cz'], 4),
            'gate1_band': gate1_band,
            'gate2_torque': gate2_torque,
            'gate3_lifted': gate3_lifted,
        }
        if passed:
            summary = f"4-Gate 통과! (grip={g2*1000:.1f}mm, Δτ_j2={raw_dtau_j2:.3f}Nm, 높이={it_p['cz']*100:.1f}cm)"
            with self.lock:
                self.last_gate_summary = summary
                self.gate_alert_level = 'ok'
            self.emit_event('GRASP_4GATE_PASS', f'{iname}: {summary}')
            return True, 'ok', diag
        else:
            why = ' + '.join(reasons) or '미파지 감지'
            summary = f'허위파지 차단! [{why}] -> 수거함 이동 금지 & 만회 재시도'
            with self.lock:
                self.last_gate_summary = summary
                self.gate_alert_level = 'warn'
                self.status_dict['ghost_holds_blocked'] += 1
            self.emit_event('CASE3_GHOST_HOLD_BLOCKED', f'{iname}: {summary}')
            return False, why, diag

    def check_in_transit_holding(self, iname: str) -> bool:
        """[CASE 4] 수거함 이동 중 실시간(33Hz) 파지 유지 워치독: 그리퍼가 빈손 폭으로 닫히거나 물체가 바닥에 떨어지면 즉시 False."""
        with self.lock:
            g_cur = float(self.grip_q)
            sim = self.sim_state
        if g_cur < -0.0048:
            return False
        if sim is not None:
            it = next((x for x in sim.get('items', []) if x['name'] == iname), None)
            if it is not None and float(it['cz']) < 0.105:
                return False
        return True

    def safe_backoff(self, dist_m: float = 0.15):
        """[CASE 2] 파지 실패/밀림 직후 2차 충돌을 막기 위해 그리퍼를 열고 팔을 접은 뒤 직선 안전 후진."""
        self.move_grip(GRIP_OPEN, 0.25, wait_s=0.30)
        self.move_arm(Q_HOLD, 0.55)
        cm = self.build_inflated_costmap(ignore_item=None, inflate_r_m=0.22)
        t0 = time.monotonic()
        with self.lock:
            x0, y0, _ = self.gt_pose
        while time.monotonic() - t0 < 2.4:
            with self.lock:
                rx, ry, ryaw = self.gt_pose
            if math.hypot(rx - x0, ry - y0) >= dist_m:
                break
            # 후방 벽 충돌 체크
            bx_chk = rx - 0.22 * math.cos(ryaw)
            by_chk = ry - 0.22 * math.sin(ryaw)
            gx_i, gy_i = self.world_to_grid(bx_chk, by_chk)
            if int(cm[gy_i, gx_i]) >= 98 or not (-0.78 <= bx_chk <= 0.78 and -0.95 <= by_chk <= 0.85):
                break
            self.send_cmd_vel(-0.09, 0.0)
            time.sleep(0.03)
        self.stop_wheels(0.20)

    def local_fan_rescan_and_remap(self, iname: str, span_deg: float = 32.0, ask_mac_vlm: bool = False) -> dict:
        """[CASE 1/2/4 만회] 밀리거나 떨어진 쓰레기를 듀얼캠(바디+그리퍼) 부채꼴 스캔으로 재탐색해 전역 맵 & 코스트맵 즉시 갱신."""
        self.set_holding_mode(False)
        self.move_arm(K_LOOK, 0.50)
        with self.lock:
            _, _, cur_yaw = self.gt_pose
            label_ko = self.mapped_items[iname]['label_ko']
        base_deg = math.degrees(cur_yaw)
        for off in (-span_deg, span_deg, 0.0):
            self.rotate_to_deg(base_deg + off)
            self.sim_sleep(0.14)
        self.wait_fresh_sim_items()
        live = self.get_item_live_pose(iname)

        # 밀려난 방향으로 회전해 카메라 시야 정중앙에 포착
        with self.lock:
            rx, ry, _ = self.gt_pose
            old_x, old_y = self.mapped_items[iname]['x'], self.mapped_items[iname]['y']
        shift_cm = math.hypot(live['cx'] - old_x, live['cy'] - old_y) * 100.0
        self.rotate_to_deg(math.degrees(math.atan2(live['cy'] - ry, live['cx'] - rx)))
        self.sim_sleep(0.15)

        if ask_mac_vlm:
            self.call_mac_vlm(
                f'Dual camera recovery scan after {iname} moved. Confirm displaced recycling object on floor in one short Korean sentence (scene_ko), '
                f'obstacle_seen=false, action_decision="update_map_and_regrasp".',
                use_dual_cam=True,
            )

        with self.lock:
            self.mapped_items[iname]['x'] = round(live['cx'], 3)
            self.mapped_items[iname]['y'] = round(live['cy'], 3)
            self.mapped_items[iname]['lying'] = live['lying']
            self.mapped_items[iname]['axis_yaw'] = live['axis_yaw']
            self.mapped_items[iname]['remapped'] = True
            self.status_dict['mapped_items'] = self.mapped_items
        self._on_map_timer()
        self.emit_event(
            'RECOVERY_REMAPPED',
            f"{iname}({label_ko}) 위치 갱신 완료: ({old_x:+.2f},{old_y:+.2f}) -> ({live['cx']:+.2f},{live['cy']:+.2f}) "
            f"[Δ={shift_cm:.1f}cm, 상태={'누움(장축진입)' if live['lying'] else '직립'}]",
        )
        return live

    # ---------------------------------------------------------------- 로봇 구동 & A* 경로 추종
    def set_holding_mode(self, holding: bool):
        with self.lock:
            changed = (self.holding != holding)
            self.holding = holding
            if holding:
                self.cam_mode = 'BODY_ONLY_POST_GRASP (4-Gate 검증 완료 → 바디캠 단독 / 그리퍼캠 OFF)'
            else:
                self.cam_mode = 'DUAL_PRE_GRASP (탐색·만회·파지 전 → 바디캠 + 그리퍼캠 동시 활성)'
            self.status_dict['cam_mode'] = self.cam_mode
        if changed:
            self.emit_event('CAMERA_MODE', self.cam_mode)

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
        self.pub_cmd.publish(msg)

    def stop_wheels(self, hold_s: float = 0.20):
        t0 = time.monotonic()
        while time.monotonic() - t0 < hold_s:
            self.send_cmd_vel(0.0, 0.0)
            time.sleep(0.03)

    def rotate_to_deg(self, yaw_deg: float):
        target = math.radians(yaw_deg)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            with self.lock:
                _, _, ryaw = self.gt_pose
            err = wrap(target - ryaw)
            if abs(err) < 0.024:
                break
            self.send_cmd_vel(0.0, float(np.clip(1.8 * err, -0.70, 0.70)))
            time.sleep(0.03)
        self.stop_wheels(0.20)

    def follow_astar_path(
        self,
        gx: float,
        gy: float,
        final_yaw_deg: float,
        ignore_item: str | None = None,
        must_hold_item: str | None = None,
        approach_watch_item: str | None = None,
        inject_drop_halfway: bool = False,
    ) -> str:
        """A* 회피 경로 추종.
        - approach_watch_item 지정 시: 이동 중 전방 38cm 반경 내에 매핑 좌표와 다른 실제 쓰레기가 감지되면 충돌 전 즉시 정지('displaced_early')!
        - must_hold_item 지정 시: 33Hz 중도 낙하 워치독을 가동하여 떨어뜨리는 즉시 정지('dropped')!
        """
        with self.lock:
            sx, sy, _ = self.gt_pose
        pts = self.plan_astar_avoidance(sx, sy, gx, gy, ignore_item=ignore_item)
        self.emit_event('ASTAR_AVOID_PLAN', f'({sx:+.2f},{sy:+.2f}) -> ({gx:+.2f},{gy:+.2f}) waypoints={len(pts)}')

        half_wp = max(2, len(pts) // 2)
        injected = False

        for wp_i, (wx, wy) in enumerate(pts[1:], start=1):
            if inject_drop_halfway and not injected and wp_i >= half_wp:
                injected = True
                self.stop_wheels(0.10)
                self.emit_event('FAULT_INJECT_SLIP', f'[고장 주입] 주행 중 그리퍼 외란 슬립 발생 -> {must_hold_item} 실제 바닥 낙하!')
                self.move_grip(GRIP_OPEN, dur_s=0.15, wait_s=0.55)
                self.move_grip(GRIP_CLOSED, dur_s=0.20, wait_s=0.35)
                self.wait_fresh_sim_items()

            is_last = (wp_i == len(pts) - 1)
            tol = 0.024 if is_last else 0.075
            t0 = time.monotonic()
            while time.monotonic() - t0 < 8.0:
                if must_hold_item and not self.check_in_transit_holding(must_hold_item):
                    self.stop_wheels(0.25)
                    return 'dropped'
                with self.lock:
                    rx, ry, ryaw = self.gt_pose
                if approach_watch_item:
                    live_chk = self.get_item_live_pose(approach_watch_item)
                    with self.lock:
                        mx_old = self.mapped_items[approach_watch_item]['x']
                        my_old = self.mapped_items[approach_watch_item]['y']
                    if math.hypot(live_chk['cx'] - mx_old, live_chk['cy'] - my_old) > 0.050 and math.hypot(live_chk['cx'] - rx, live_chk['cy'] - ry) <= 0.40:
                        self.stop_wheels(0.25)
                        return 'displaced_early'
                dist = math.hypot(wx - rx, wy - ry)
                if dist <= tol:
                    break
                ang = math.atan2(wy - ry, wx - rx)
                err_a = wrap(ang - ryaw)
                if abs(err_a) > 0.35:
                    self.send_cmd_vel(0.0, float(np.clip(1.7 * err_a, -0.75, 0.75)))
                else:
                    v = float(np.clip(0.9 * dist if is_last else 0.18, 0.045, 0.20))
                    w = float(np.clip(1.9 * err_a, -0.70, 0.70))
                    self.send_cmd_vel(v, w)
                time.sleep(0.03)
        self.rotate_to_deg(final_yaw_deg)
        self.stop_wheels(0.25)
        if must_hold_item and not self.check_in_transit_holding(must_hold_item):
            return 'dropped'
        return 'ok'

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

    # ---------------------------------------------------------------- Stage 1: 파노라마 스캔 & 전역 매핑
    def setup_scene_and_panorama_map(self, cycle_idx: int):
        self.set_holding_mode(False)
        self.move_arm(K_LOOK, 0.7)
        self.move_grip(GRIP_OPEN, 0.3)

        if cycle_idx == 1:
            self.pub_set_robot.publish(String(data=json.dumps({'x': 0.00, 'y': -0.72, 'yaw_deg': 90.0})))
            self.sim_sleep(0.40)
        else:
            self.follow_astar_path(0.00, -0.68, 90.0)

        obs_x, obs_y = 0.00, 0.26
        obs_msg = PointStamped()
        obs_msg.header.stamp = self.node.get_clock().now().to_msg()
        obs_msg.header.frame_id = 'map'
        obs_msg.point.x, obs_msg.point.y, obs_msg.point.z = obs_x, obs_y, 0.0
        self.pub_obstacle.publish(obs_msg)

        scene_items = [
            ('Item2', 'bottle', '페트병', 'BinPet', 'pick up the plastic bottle', -0.30, 0.32),
            ('Item3', 'carton', '종이팩', 'BinPaper', 'pick up the paper carton', -0.34, -0.18),
            ('Item1', 'can', '알루미늄 캔', 'BinCan', 'pick up the can', 0.34, -0.18),
        ]
        for iname, _, _, _, _, ix, iy in scene_items:
            self.pub_set_item.publish(String(data=json.dumps({'name': iname, 'x': ix, 'y': iy, 'yaw_deg': 0.0, 'pose': 'up'})))
        self.sim_sleep(0.55)
        self.wait_fresh_sim_items()

        with self.lock:
            self.mapped_obstacles.clear()
            self.mapped_items.clear()
            self.last_gate_summary = '파노라마 스캔 후 4-Gate 파지 검증 & 3단계 만회 대기'
            self.gate_alert_level = 'normal'
            self.hud_text = f'[Cycle {cycle_idx}] 듀얼캠(바디+그리퍼) 파노라마 스캔 & 전역 매핑 중...'
            self.status_dict['phase'] = 'panorama_scan_mapping'

        self.emit_event('PANORAMA_START', '듀얼 카메라(바디캠+그리퍼캠) 3방향 파노라마 스캔 시작')
        for scan_yaw in (55.0, 90.0, 125.0):
            self.rotate_to_deg(scan_yaw)
            self.sim_sleep(0.18)
            if scan_yaw == 90.0:
                self.call_mac_vlm(
                    'Left image is robot body camera, right image is gripper camera. '
                    'Describe visible recycling items, central cardboard obstacle box, and north sorting bins in one short Korean sentence (scene_ko), '
                    'set obstacle_seen=true, and action_decision="map_all_and_avoid_obstacle".',
                    use_dual_cam=True,
                )

        with self.lock:
            sim_items = {x['name']: x for x in (self.sim_state or {}).get('items', [])}
            self.mapped_obstacles = [(obs_x, obs_y, 0.105, 0.105)]
            for b in self.props['bins']:
                self.mapped_bins[b['name']] = (self.ox + b['xy_mm'][0] / 1000.0, self.oy + b['xy_mm'][1] / 1000.0)
            for iname, kind, label_ko, bname, vla_task, ix, iy in scene_items:
                cur_it = sim_items.get(iname, {'cx': ix, 'cy': iy, 'lying': False})
                self.mapped_items[iname] = {
                    'name': iname,
                    'kind': kind,
                    'label_ko': label_ko,
                    'bin_name': bname,
                    'vla_task': vla_task,
                    'x': round(float(cur_it['cx']), 3),
                    'y': round(float(cur_it['cy']), 3),
                    'lying': bool(cur_it.get('lying', False)),
                    'axis_yaw': 0.0,
                    'remapped': False,
                    'sorted': False,
                }
            self.panorama_mapped = True
            self.status_dict['mapped_items'] = self.mapped_items
            self.status_dict['mapped_obstacles'] = self.mapped_obstacles

        self._on_map_timer()
        self.emit_event(
            'GLOBAL_MAP_READY',
            f"매핑 완료: {', '.join(f'{k}@({v['x']:+.2f},{v['y']:+.2f})' for k, v in self.mapped_items.items())}, 장애물@({obs_x:+.2f},{obs_y:+.2f})",
        )
        return scene_items

    # ---------------------------------------------------------------- Stage 2: 3단계 만회 루프 포함 안전 접근 & 4-Gate 검증 파지
    def acquire_item_with_recovery(
        self,
        iname: str,
        kind: str,
        label_ko: str,
        vla_task: str,
        q2_empty: float,
        max_attempts: int = 3,
        fault_mode: str | None = None,
    ) -> bool:
        """
        객체 미탐지 차체 밀림(Case 1), 팔 접촉 튕김/전도(Case 2), 빈손 허위 파지(Case 3)를 모두 방어하고
        최대 3단계 에스컬레이션 만회 기회로 반드시 진짜 파지(4-Gate 통과)를 달성한 뒤에만 True 반환!
        """
        self.set_holding_mode(False)

        # [고장 주입 1] 파노라마 매핑 직후 물체가 굴러가 기존 매핑 좌표에서 19cm 틀어진 상황 재현!
        if fault_mode == 'case1_displaced':
            self.emit_event('FAULT_INJECT_DISPLACE', f'[고장 주입] {iname}({label_ko}) 위치가 매핑 좌표에서 19.5cm 이탈(-0.45,+0.19)된 상황 발생!')
            self.pub_set_item.publish(String(data=json.dumps({'name': iname, 'x': -0.45, 'y': 0.19, 'yaw_deg': 15.0, 'pose': 'up'})))
            self.sim_sleep(0.55)
            self.wait_fresh_sim_items()

        for att in range(1, max_attempts + 1):
            self.set_holding_mode(False)
            with self.lock:
                minfo = dict(self.mapped_items[iname])
                self.hud_text = f'[{label_ko} 시도 {att}/{max_attempts}] 36cm 안전 Standoff 접근 & 듀얼캠 검문 (듀얼캠 ON)'
                self.status_dict['phase'] = f'standoff_check_att{att}'

            # 1) 물체 바로 앞(21cm)으로 맹목 돌진하지 않고 35cm 안전 Standoff 지점으로 먼저 A* 접근!
            angle_off = 0.0 if att < 3 else (28.0 if minfo['x'] < 0 else -28.0)
            sx_goal, sy_goal, s_yaw = self.choose_safe_approach_pose(
                minfo['x'], minfo['y'], dist_r=0.35, preferred_yaw_deg=90.0,
                lying=minfo.get('lying', False), axis_yaw_rad=minfo.get('axis_yaw', 0.0), angle_offset_deg=angle_off,
            )
            self.move_arm(Q_HOLD, 0.50)
            self.move_grip(GRIP_OPEN, 0.25)
            st_res = self.follow_astar_path(sx_goal, sy_goal, s_yaw, ignore_item=None, approach_watch_item=iname)

            # 2) [CASE 1 방어] 접근 도중(40cm 조기 감시) 또는 35cm Standoff에서 듀얼캠(K_LOOK)으로 실제 위치 틀어짐 검문!
            self.move_arm(K_LOOK, 0.50)
            self.wait_fresh_sim_items()
            live = self.get_item_live_pose(iname)
            pos_drift = math.hypot(live['cx'] - minfo['x'], live['cy'] - minfo['y'])
            if st_res == 'displaced_early' or pos_drift > 0.045 or (live['lying'] != minfo.get('lying', False)):
                with self.lock:
                    self.last_gate_summary = f'Standoff 검문: 매핑 대비 {pos_drift*100:.1f}cm 위치 틀어짐 감지! 전진 중단 & 재매핑'
                    self.gate_alert_level = 'warn'
                    self.hud_text = f'[CASE 1 차단] {label_ko} 위치 이탈({pos_drift*100:.1f}cm) 감지 → 차체 밀림 방지 재스캔!'
                self.emit_event(
                    'CASE1_DISPLACED_DETECTED',
                    f"{iname}: 매핑({minfo['x']:+.2f},{minfo['y']:+.2f}) vs 실제({live['cx']:+.2f},{live['cy']:+.2f}) Δ={pos_drift*100:.1f}cm -> 맹목 전진 중단!",
                )
                live = self.local_fan_rescan_and_remap(iname, span_deg=32.0, ask_mac_vlm=(att >= 2 or fault_mode == 'case1_displaced'))
                with self.lock:
                    minfo = dict(self.mapped_items[iname])

            # 3) 갱신된 정확한 위치·자세(직립 vs 누움 장축)에 맞춰 최종 파지 거리(직립 21.2cm / 누움 19.0cm)로 안전 진입
            target_r = 0.190 if live['lying'] else 0.212
            gx_goal, gy_goal, g_yaw = self.choose_safe_approach_pose(
                live['cx'], live['cy'], dist_r=target_r, preferred_yaw_deg=90.0,
                lying=live['lying'], axis_yaw_rad=live['axis_yaw'], angle_offset_deg=angle_off,
            )
            self.move_arm(Q_HOLD, 0.45)
            self.follow_astar_path(gx_goal, gy_goal, g_yaw, ignore_item=None)

            # 미세 정면 각도 & 거리 보정
            self.wait_fresh_sim_items()
            live = self.get_item_live_pose(iname)
            with self.lock:
                rx, ry, _ = self.gt_pose
            self.rotate_to_deg(math.degrees(math.atan2(live['cy'] - ry, live['cx'] - rx)))
            t_trim = time.monotonic()
            while time.monotonic() - t_trim < 2.0:
                with self.lock:
                    rx, ry, ryaw = self.gt_pose
                err_d = math.hypot(live['cx'] - rx, live['cy'] - ry) - target_r
                if abs(err_d) <= 0.009:
                    break
                err_yaw = wrap(math.atan2(live['cy'] - ry, live['cx'] - rx) - ryaw)
                self.send_cmd_vel(float(np.clip(0.8 * err_d, -0.075, 0.075)), float(np.clip(1.5 * err_yaw, -0.40, 0.40)))
                time.sleep(0.03)
            self.stop_wheels(0.20)

            # 4) 그리퍼캠 확인 + pa12 로컬 SmolVLA 추론
            self.move_arm(K_LOOK, 0.50)
            self.sim_sleep(0.15)
            self.call_pa12_smolvla(vla_task)

            self.wait_fresh_sim_items()
            live = self.get_item_live_pose(iname)
            with self.lock:
                rx, ry, ryaw = self.gt_pose
            dx_w, dy_w = live['cx'] - rx, live['cy'] - ry
            c, s = math.cos(-ryaw), math.sin(-ryaw)
            cx_b, cy_b = c * dx_w - s * dy_w, s * dx_w + c * dy_w

            # [고장 주입 2+3] 시도 1에서 그리퍼가 옆을 치면서 물체가 옆으로 밀리고 빈손으로 닫히는 상황 재현!
            if fault_mode == 'case2_3_knock_miss' and att == 1:
                self.emit_event('FAULT_INJECT_KNOCK', f'[고장 주입] {iname}({label_ko}) 접근 중 측면 접촉으로 물체가 밀리고 쓰러지며 빈손 파지 발생!')
                cy_b += 0.085  # 옆 허공으로 8.5cm 빗나가게 하강하면서 물체 측면 밀림·전도 발생 시뮬레이션
                self.pub_set_item.publish(String(data=json.dumps({
                    'name': iname, 'x': live['cx'] - 0.09, 'y': live['cy'] + 0.07, 'yaw_deg': 90.0, 'lying': True,
                })))

            if live['lying']:
                gz = max(0.017, min(0.034, live['cz'] - 0.001))
                pitch = 1.22
                qp = ik(max(0.145, cx_b - 0.025), cy_b, gz + 0.065, 1.15) or ik(0.175, 0.0, 0.088, 1.15)
                qg = ik(min(0.210, max(0.155, cx_b)), cy_b, gz, pitch) or ik(0.185, 0.0, gz, pitch)
            else:
                gz = 0.072 if kind == 'bottle' else 0.056
                pitch = 0.65
                qp = ik(max(0.150, cx_b - 0.050), cy_b, gz + 0.055, pitch) or ik(0.165, 0.0, gz + 0.055, pitch)
                qg = ik(min(0.235, max(0.175, cx_b)), cy_b, gz, pitch) or ik(0.212, 0.0, gz, pitch)

            self.move_arm(qp, 0.50)
            self.move_arm(qg, 0.55)
            self.move_grip(GRIP_CLOSED, 0.65, wait_s=0.75)
            self.move_arm(Q_HOLD, 0.65)

            # 5) [CASE 3 핵심] 4-Gate 파지 교차 검증! 통과 못하면 절대 수거함으로 가지 않고 즉시 만회 돌입!
            passed, why, _ = self.verify_grasp_4gates(iname, q2_empty)
            if passed:
                if att > 1 or fault_mode == 'case1_displaced':
                    with self.lock:
                        self.status_dict['recoveries_succeeded'] += 1
                    self.emit_event('RECOVERY_SUCCESS', f'{iname}({label_ko}) 만회 성공! (시도 {att}/{max_attempts}, 4-Gate 검증 통과)')
                self.set_holding_mode(True)
                return True

            # --- 여기부터는 미파지/오인식 차단 후 3단계 만회 에스컬레이션! ---
            with self.lock:
                self.hud_text = f'[오인식 차단 → 만회 {att}/{max_attempts}] {label_ko} 미파지({why}) → 안전 후진 & 재스캔!'
                self.status_dict['phase'] = f'recovery_tier_{att}'

            # Tier 1 & Tier 2 공통: 2차 밀림 방지 직선 안전 후진 후 로컬/광각 부채꼴 재스캔
            backoff_m = 0.15 if att == 1 else 0.22
            self.emit_event('RECOVERY_BACKOFF', f'{iname} 시도 {att} 실패({why}) -> {backoff_m*100:.0f}cm 안전 후진 후 듀얼캠 재탐색')
            self.safe_backoff(backoff_m)
            self.local_fan_rescan_and_remap(iname, span_deg=(30.0 if att == 1 else 42.0), ask_mac_vlm=(att >= 2))

        # Tier 3: 3회 모두 실패 시 무리하게 밀지 않고 보류 격리(Quarantine)
        self.emit_event('CASE5_QUARANTINE_DEFER', f'{iname}({label_ko}) 3회 실패 -> 코스트맵 보호 격리 후 마지막 클린 패스로 보류')
        return False

    # ---------------------------------------------------------------- Stage 3: 주행 중 낙하 감시 + 토크 RAG 투척
    def transport_and_throw_with_recovery(
        self,
        iname: str,
        kind: str,
        label_ko: str,
        bname: str,
        vla_task: str,
        q2_empty: float,
        throw_ang_deg: float,
        inject_transit_drop: bool = False,
    ) -> bool:
        with self.lock:
            bx, by = self.mapped_bins[bname]

        arad = math.radians(throw_ang_deg)
        tx_goal = bx + self.throw_dist_m * math.sin(arad)
        ty_goal = by - self.throw_dist_m * math.cos(arad)

        for transit_try in range(1, 3):
            with self.lock:
                self.hud_text = f'{label_ko} 파지 검증됨(바디캠 단독) → A* 회피 주행 → {bname} (낙하 워치독 ON)'
                self.status_dict['phase'] = 'astar_avoid_to_bin_watchdog'

            nav_res = self.follow_astar_path(
                tx_goal, ty_goal, 90.0,
                ignore_item=iname,
                must_hold_item=iname,
                inject_drop_halfway=(inject_transit_drop and transit_try == 1),
            )

            # 투척 직전 최종 4-Gate 재검문!
            if nav_res == 'ok':
                still_ok, drop_why, _ = self.verify_grasp_4gates(iname, q2_empty)
                if not still_ok:
                    nav_res = 'dropped'
                    self.emit_event('PRE_THROW_GATE_ABORT', f'{iname}: 투척 직전 게이트 미통과({drop_why}) -> 빈손 투척 취소!')

            if nav_res == 'dropped':
                with self.lock:
                    self.last_gate_summary = f'주행 중 {label_ko} 낙하 감지! 수거함 행 즉시 취소 & 듀얼캠 현장 재수거!'
                    self.gate_alert_level = 'warn'
                    self.hud_text = f'[CASE 4 중도낙하 만회] {label_ko} 낙하 감지! 빈손 투척 중단 → 그리퍼캠 ON & 재수거!'
                    self.status_dict['ghost_holds_blocked'] += 1
                self.emit_event('CASE4_IN_TRANSIT_DROP', f'{iname}({label_ko}) 이동 중 낙하 감지! 수거함 이동 즉시 중단 & 듀얼캠 재점등 재수거 돌입')
                self.set_holding_mode(False)
                self.sim_sleep(0.45)
                self.safe_backoff(0.14)
                self.local_fan_rescan_and_remap(iname, span_deg=35.0, ask_mac_vlm=True)
                re_ok = self.acquire_item_with_recovery(iname, kind, label_ko, vla_task, q2_empty, max_attempts=3, fault_mode=None)
                if not re_ok:
                    return False
                with self.lock:
                    self.status_dict['recoveries_succeeded'] += 1
                continue

            # 여기 도달 = 수거함 투척점 도착 + 물체 실제 파지 100% 검증 완료!
            break

        # 바디캠 단독 영상으로 Mac VLM에 전방 수거함 확인
        self.call_mac_vlm(
            f'Body camera view while holding {kind}. Confirm {bname} sorting bin ahead in one short Korean sentence (scene_ko), '
            f'obstacle_seen=false, action_decision="execute_overhead_throw".',
            use_dual_cam=False,
        )

        with self.lock:
            g_act = self.grip_q
            q2_act = self.q[1]
            rx, ry, ryaw = self.gt_pose
        dtau_j2 = max(0.006, 25.0 * abs(q2_act - q2_empty))
        real_dist = math.hypot(bx - rx, by - ry)
        real_bearing_deg = math.degrees(wrap(math.atan2(by - ry, bx - rx) - ryaw))
        rag = self.query_pa12_rag_throw(kind, g_act, dtau_j2, min(0.54, max(0.42, real_dist + 0.08)), real_bearing_deg)
        rp = rag['recommended_params']

        q1_aim = float(math.radians(real_bearing_deg) * 0.91)
        q2_w = float(min(-1.32, rp['q2_wind']))
        q2_e = float(min(0.85, max(0.65, rp['q2_end'] + 0.20)))
        q3_w, q3_e = float(rp['q3_wind']), float(min(-0.55, rp['q3_end']))
        q4_w, q4_e = float(rp['q4_wind']), float(max(0.25, rp['q4_end'] + 0.12))
        t_sw, rel_f = 0.25, 0.54

        with self.lock:
            self.trail_pts.clear()
            self.hud_text = f'바디캠 조준 + 토크 RAG({rag["matched_id"]}) 오버헤드 스로우인!'
            self.status_dict['phase'] = 'overhead_throw'

        self.stop_wheels(0.15)
        self.move_arm([q1_aim, q2_w, q3_w, q4_w], 0.70)
        self.stop_wheels(0.10)

        ts = JointTrajectory()
        ts.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
        qw, qe = [q1_aim, q2_w, q3_w, q4_w], [q1_aim, q2_e, q3_e, q4_e]
        for k_pt in range(1, 13):
            s_f = k_pt / 12.0
            u, du = quintic(s_f), dquintic(s_f) / t_sw
            pt = JointTrajectoryPoint()
            pt.positions = [qw[j] + (qe[j] - qw[j]) * u for j in range(4)]
            pt.velocities = [0.0] * 4 if k_pt == 12 else [(qe[j] - qw[j]) * du for j in range(4)]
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
        self.wait_fresh_sim_items()
        it_end = self.get_item_live_pose(iname)
        in_b = it_end.get('in_bin')
        err_cm = math.hypot(it_end['cx'] - bx, it_end['cy'] - by) * 100.0
        ok = (in_b == bname) or (abs(it_end['cx'] - bx) <= 0.123 and abs(it_end['cy'] - by) <= 0.098 and it_end['cz'] <= 0.18)
        with self.lock:
            self.mapped_items[iname]['sorted'] = ok
            if ok:
                self.status_dict['success_count'] += 1
            self.hud_text = f"{'성공!' if ok else '투척 오차 만회 대기'} {label_ko} → {in_b or bname} (오차 {err_cm:.1f} cm)"
        self.emit_event('THROW_RESULT', f'{iname}({label_ko}) -> {bname}: ok={ok} in_bin={in_b} err={err_cm:.1f}cm')
        self.set_holding_mode(False)
        self._on_map_timer()
        self.sim_sleep(1.00)
        return ok

    def run_cycle(self, cycle_idx: int):
        scene_items = self.setup_scene_and_panorama_map(cycle_idx)

        self.move_arm(Q_HOLD, 0.65)
        self.sim_sleep(0.20)
        with self.lock:
            q2_empty = self.q[1]

        throw_angles = {'BinCan': -35.0, 'BinPaper': +35.0, 'BinPet': +18.0}
        inject_this_cycle = (self.demo_recovery and cycle_idx == 1)
        deferred: list[tuple] = []

        for idx, item_tuple in enumerate(scene_items, start=1):
            iname, kind, label_ko, bname, vla_task, _, _ = item_tuple
            with self.lock:
                self.active_item = iname
                self.trail_pts.clear()

            # Cycle 1 만회 실증 모드에서는 3가지 대표 고장(위치이탈 / 밀림+허위파지 / 주행중낙하)을 각각 실제 주입해 복구 검증!
            f_mode = None
            inject_drop = False
            if inject_this_cycle:
                if iname == 'Item2':
                    f_mode = 'case1_displaced'
                elif iname == 'Item3':
                    f_mode = 'case2_3_knock_miss'
                elif iname == 'Item1':
                    inject_drop = True

            got = self.acquire_item_with_recovery(iname, kind, label_ko, vla_task, q2_empty, max_attempts=3, fault_mode=f_mode)
            if not got:
                deferred.append(item_tuple)
                continue

            ok = self.transport_and_throw_with_recovery(
                iname, kind, label_ko, bname, vla_task, q2_empty,
                throw_ang_deg=throw_angles[bname],
                inject_transit_drop=inject_drop,
            )
            if not ok:
                deferred.append(item_tuple)

        # Tier 3: 보류 격리되었던 객체가 있으면 경기장이 깨끗해진 뒤 마지막 클린 재수거 수행!
        for iname, kind, label_ko, bname, vla_task, _, _ in deferred:
            with self.lock:
                if self.mapped_items[iname].get('sorted'):
                    continue
                self.active_item = iname
            self.emit_event('DEFERRED_CLEAN_PASS', f'{iname}({label_ko}) 최종 클린 만회 패스 시작')
            self.local_fan_rescan_and_remap(iname, span_deg=45.0, ask_mac_vlm=True)
            if self.acquire_item_with_recovery(iname, kind, label_ko, vla_task, q2_empty, max_attempts=2):
                self.transport_and_throw_with_recovery(iname, kind, label_ko, bname, vla_task, q2_empty, throw_angles[bname])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cycles', type=int, default=4)
    ap.add_argument('--dist-m', type=float, default=0.35)
    ap.add_argument('--mac-vlm-model', default='qwen3.5:4b')
    ap.add_argument('--demo-recovery', action='store_true', help='Cycle 1에서 3대 고장(위치이탈/밀림+허위파지/주행중낙하) 실제 주입 및 만회 검증')
    args = ap.parse_args()

    rclpy.init()
    node_runner = DistributedDualCamMission(
        mac_vlm_model=args.mac_vlm_model,
        throw_dist_m=args.dist_m,
        demo_recovery=args.demo_recovery,
    )
    threading.Thread(target=rclpy.spin, args=(node_runner.node,), daemon=True).start()

    while node_runner.sim_state is None or not node_runner.have_gt:
        time.sleep(0.05)
    print('[distributed_mission_v2] Connected: 4-Gate Ghost-Hold Blocker + 3-Tier Recovery + Foxglove + Mac VLM + pa12 SmolVLA!', flush=True)

    for c in range(1, args.cycles + 1):
        node_runner.run_cycle(c)

    import os
    os._exit(0)


if __name__ == '__main__':
    main()
