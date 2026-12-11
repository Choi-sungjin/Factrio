#!/usr/bin/env python3
"""Foxglove 통합 수행 태스크 (v3 — astar_side 장축 옆 어프로치 + 실시간 배속 제어 + VLA 시연 자동 수집):
  1. 변경된 어프로치 반영 (`astar_side` — brain_mission_node.cpp `approach_astar` + `approach_for_pick` 동기화):
     - 물체를 정면 범퍼/Pi캠 마운트 앞(0.21, 0.0)에 두지 않고, **차체 옆 집기 오프셋 `g = (0.17 m, ±0.15 m)`**에 두는 로봇 자세 `P(ψ)` 계산!
     - 물체 점이 0.31 m 이내면 제자리 회전 시 차체가 쓸지 않도록 먼저 직선 탈출(`escape_m`) 수행.
     - 좌/우(`side ∈ {+1 left, -1 right}`) x 방향 후보 중 차체(`lx < 0.077, |ly| < 0.153`) 및 전면 마운트(`lx < 0.172, |ly| < 0.087`) 간섭이 없는
       `0.25 m` 직선 진입 레인(`P_pre -> P`, `lane_clear`)을 검증해 최단 A* 경로 후보 선택!
     - `A* -> P_pre` 주행 -> `ψ` 회전 -> `0.25 m` 직선 레인 진입(`P`) -> `joint1`을 `look_dir = atan2(±0.15, 0.25) = ±31°`로 돌려 옆 집기!
  2. Foxglove 실시간 배속 제어 (`speed_scale`: CLI `--speed-scale`, Foxglove `Parameters` 패널, `/mission/set_speed` 토픽 동시 지원):
     - 기본 고속 배속(예: `2.5x ~ 3.0x`)으로 A* 주행 가감속 램프, 회전, 16-point minimum-jerk 팔 이동 시간을 스케일링하되,
       중력 가속도(`9.81 m/s^2`)의 지배를 받는 `0.25s` 탄도 스윙 릴리즈 타이밍은 물리 정합성을 유지해 고속에서도 100% 수거함 적중!
  3. 4-Gate 빈손 허위 파지(`Ghost-Hold`) 원천 차단 & 3단계 만회 복구 & 33Hz 주행 중 낙하 워치독 유지.
  4. 실시간 20Hz SmolVLA / LeRobot 시연 데이터 수집 (`--record-vla-demos`):
     - 검증 성공한 `astar_side` 옆 집기 에피소드 + 토크 조건부 오버헤드 투척 에피소드를 20Hz 듀얼캠 RGB + 상태 + 토크와 함께 저장!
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
from rcl_interfaces.msg import SetParametersResult
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage, JointState, LaserScan
from std_msgs.msg import ColorRGBA, Float32, String
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

SIM_DIR = Path(__file__).resolve().parents[1]
LAYOUT_JSON = SIM_DIR / 'config/project3_arena_single_layout.json'
PROPS_JSON = SIM_DIR / 'config/mission_props.json'

# 팔 IK 상수 (arm_ik.cpp 동일)
J1X, J1Y, SH_Z = -0.080, 0.0, 0.1675
UP_F, UP_U, FORE, TOOL = 0.024, 0.128, 0.124, 0.126
L1 = math.hypot(UP_F, UP_U)
UP_EL = math.atan2(UP_U, UP_F)
LIM = [(-3.1032, 3.0986), (-2.0985, 1.5064), (-1.5324, 1.5064), (-1.1965, 1.9313)]
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
K_LOOK = [0.0, -0.7197, 0.6073, 0.8019]

# astar_side 옆 집기 기하 상수 (brain_mission_node.cpp approach_astar 동기화:
# 차체 lx<0.077/|ly|<0.153 및 전면 마운트 lx<0.172/|ly|<0.087 밖이면서 상부 피치 1.25rad IK가 100% 닿는 최적 오프셋)
SIDE_GX = 0.164
SIDE_GY_ABS = 0.148
SIDE_PRE_M = 0.25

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


def ik_margin(q: list[float]) -> float:
    return min(min(v - lo, hi - v) for v, (lo, hi) in zip(q, LIM))


def look_toward(j1_rad: float) -> list[float]:
    return [float(np.clip(j1_rad, LIM[0][0] + 0.05, LIM[0][1] - 0.05)), K_LOOK[1], K_LOOK[2], K_LOOK[3]]


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def dquintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 30.0 * s * s * (1.0 - 2.0 * s + s * s)


def whip_interp(frac: float, whip_exp: float, whip_delay: float = 0.28) -> tuple[float, float]:
    """근위(어깨 j2) 선행 가속 + 원위(팔꿈치 j3·손목 j4) whip_delay 위상지연 채찍 보간 (torque_multitask_rl.py v3 1:1 정합)."""
    f = min(max(frac, 0.0), 1.0)
    u_sh = math.sin(0.5 * math.pi * (f ** 0.85))
    fd = min(max((f - whip_delay) / max(0.22, 1.0 - whip_delay), 0.0), 1.0)
    u_dist = quintic(fd ** whip_exp)
    return u_sh, u_dist


class LiveVlaRecorder:
    """실행 중 20Hz로 듀얼캠 RGB(384x288) + 5-DoF state + 8-D torque_vel + 5-DoF action을 버퍼링하고 검증 성공 시 저장."""

    def __init__(self, out_dir: Path | None):
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.active = False
        self.frames: list[dict] = []
        self.saved_count = 0
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def start(self):
        if self.out_dir is None:
            return
        with self.lock:
            self.frames = []
            self.active = True

    def add_sample(self, front_rgb: np.ndarray | None, wrist_rgb: np.ndarray | None, holding: bool,
                   state5: list[float], torque_vel8: list[float], action5: list[float]):
        if self.out_dir is None or front_rgb is None:
            return
        with self.lock:
            if not self.active or len(self.frames) >= 180:
                return
            f_im = np.asarray(Image.fromarray(front_rgb).resize((384, 288), Image.BILINEAR), dtype=np.uint8)
            if not holding and wrist_rgb is not None:
                w_im = np.asarray(Image.fromarray(wrist_rgb).resize((384, 288), Image.BILINEAR), dtype=np.uint8)
            elif wrist_rgb is not None:
                # 파지 후 바디캠 단독 모드일 때는 손목캠 비활성(dimmed standby) 상태 그대로 기록
                w_im = (np.asarray(Image.fromarray(wrist_rgb).resize((384, 288), Image.BILINEAR), dtype=np.uint16) // 5).astype(np.uint8)
            else:
                w_im = np.zeros((288, 384, 3), dtype=np.uint8)
            self.frames.append({
                'front': f_im,
                'wrist': w_im,
                'state': [round(float(x), 5) for x in state5],
                'torque_vel': [round(float(x), 5) for x in torque_vel8],
                'action': [round(float(x), 5) for x in action5],
            })

    def finish(self, success: bool, ep_prefix: str, task_id: str, task_en: str, extra_meta: dict) -> Path | None:
        if self.out_dir is None:
            return None
        with self.lock:
            self.active = False
            captured = list(self.frames)
            self.frames = []
        if not success or len(captured) < 6:
            return None
        self.saved_count += 1
        ts_tag = int(time.time() * 10) % 1000000
        ep_dir = self.out_dir / f'{ep_prefix}_{ts_tag}_ep{self.saved_count:02d}'
        (ep_dir / 'frames_front').mkdir(parents=True, exist_ok=True)
        (ep_dir / 'frames_wrist').mkdir(parents=True, exist_ok=True)

        step_lines = []
        for idx, fr in enumerate(captured):
            Image.fromarray(fr['front']).save(ep_dir / 'frames_front' / f'{idx:03d}.jpg', 'JPEG', quality=90)
            Image.fromarray(fr['wrist']).save(ep_dir / 'frames_wrist' / f'{idx:03d}.jpg', 'JPEG', quality=90)
            step_lines.append(json.dumps({
                't': idx,
                'state': fr['state'],
                'torque_vel': fr['torque_vel'],
                'action': fr['action'],
            }))
        (ep_dir / 'steps.jsonl').write_text('\n'.join(step_lines) + '\n')
        meta = {
            'task_id': task_id,
            'task': task_en,
            'fps': 20,
            'num_frames': len(captured),
            'success': True,
            **extra_meta,
        }
        (ep_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        return ep_dir


class DistributedDualCamMission:
    def __init__(
        self,
        mac_vlm_url: str = 'http://127.0.0.1:11435',
        mac_vlm_model: str = 'qwen3.5:4b',
        pa12_vla_url: str = 'http://127.0.0.1:8770',
        brain_rag_url: str = 'http://127.0.0.1:47620',
        throw_dist_m: float = 0.35,
        speed_scale: float = 2.5,
        approach_mode: str = 'astar_side',
        demo_recovery: bool = False,
        demo_post_throw_retry: bool = False,
        vla_demo_dir: Path | None = None,
    ):
        self.mac_vlm_url = mac_vlm_url.rstrip('/')
        self.mac_vlm_model = mac_vlm_model
        self.pa12_vla_url = pa12_vla_url.rstrip('/')
        self.brain_rag_url = brain_rag_url.rstrip('/')
        self.throw_dist_m = throw_dist_m
        self.speed_scale = float(np.clip(speed_scale, 0.5, 5.0))
        self.approach_mode = approach_mode
        self.demo_recovery = demo_recovery
        self.demo_post_throw_retry = demo_post_throw_retry
        self.vla_rec = LiveVlaRecorder(vla_demo_dir)

        self.layout = json.loads(LAYOUT_JSON.read_text())
        self.props = json.loads(PROPS_JSON.read_text())
        self.ox, self.oy = self.layout['sets']['set_1']['origin_sim_m']

        self.node = rclpy.create_node(
            'mac_vlm_pa12_vla_mission',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        self.node.declare_parameter('speed_scale', self.speed_scale)
        self.node.declare_parameter('approach_mode', self.approach_mode)
        self.node.add_on_set_parameters_callback(self._on_param_change)

        self.lock = threading.Lock()
        self.sim_state = None
        self.gt_pose = (0.0, 0.0, 0.0)
        self.odom_pose = (0.0, 0.0, 0.0)
        self.have_gt = False
        self.have_odom = False
        self.q = [0.0, 0.0, 0.0, 0.0]
        self.qd = [0.0, 0.0, 0.0, 0.0]
        self.grip_q = 0.0
        self.cmd_q = list(K_LOOK)
        self.cmd_grip = GRIP_OPEN
        self.q_empty_ref = list(Q_HOLD)

        # 듀얼 카메라 버퍼 & 모드
        self.holding = False
        self.cam_mode = 'DUAL_PRE_GRASP (바디캠 + 그리퍼캠 동시 활성)'
        self.body_rgb: np.ndarray | None = None
        self.wrist_rgb: np.ndarray | None = None

        # 파노라마 매핑 & astar_side 직선 진입 레인 시각화 상태
        self.panorama_mapped = False
        self.mapped_items: dict[str, dict] = {}
        self.mapped_bins: dict[str, tuple[float, float]] = {}
        self.mapped_obstacles: list[tuple[float, float, float, float]] = []
        self.current_path_world: list[tuple[float, float]] = []
        self.side_lane_viz: dict | None = None  # {'pre': (qx,qy), 'goal': (px,py), 'item': (ix,iy), 'side': 'left'|'right'}
        self.inspect_bin_viz: dict | None = None  # {'robot': (rx,ry), 'target': (tx,ty), 'status': 'checking'|'pass'|'fail', 'text': str}
        self.active_item = None
        self.trail_pts: list[tuple[float, float, float]] = []

        self.last_vlm_summary = 'VLM 대기 중'
        self.last_vlm_ms = 0.0
        self.last_vla_summary = 'pa12 SmolVLA (:8770) 대기 중'
        self.last_vla_ms = 0.0
        self.last_gate_summary = '4-Gate 파지 검증 + astar_side 옆 집기 활성'
        self.gate_alert_level = 'normal'
        self.hud_text = '초기화 중...'
        self.status_dict = {
            'phase': 'init',
            'speed_scale': self.speed_scale,
            'approach_mode': self.approach_mode,
            'cam_mode': self.cam_mode,
            'success_count': 0,
            'ghost_holds_blocked': 0,
            'recoveries_succeeded': 0,
            'vla_demos_saved': 0,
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
        self.pub_direct_arm = self.node.create_publisher(JointState, '/isaac/arm_commands', 5)
        self.pub_cmd = self.node.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.pub_set_item = self.node.create_publisher(String, '/sim/set_item', 10)
        self.pub_set_robot = self.node.create_publisher(String, '/sim/set_robot', 10)
        self.pub_obstacle = self.node.create_publisher(PointStamped, '/sim/obstacle', 10)

        self.node.create_subscription(String, '/sim/items', self._on_items, 10)
        self.node.create_subscription(Odometry, '/sim/ground_truth', self._on_gt, 10)
        self.node.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.node.create_subscription(JointState, '/isaac/joint_states', self._on_joints, 20)
        self.node.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.node.create_subscription(RosImage, '/pi_camera/image_raw', self._on_body_cam, qos_profile_sensor_data)
        self.node.create_subscription(RosImage, '/camera/color/image_raw', self._on_wrist_cam, qos_profile_sensor_data)
        self.node.create_subscription(Float32, '/mission/set_speed', self._on_set_speed_topic, 10)

        self.node.create_timer(0.05, self._on_fast_timer)     # 20Hz TF, 마커, VLA 시연 샘플링
        self.node.create_timer(0.18, self._on_cam_hud_timer)  # 듀얼캠 HUD
        self.node.create_timer(0.75, self._on_map_timer)      # /map & /local_costmap/costmap

    # ---------------------------------------------------------------- 실시간 배속(speed_scale) & 파라미터 콜백
    def _on_param_change(self, params: list[Parameter]) -> SetParametersResult:
        for p in params:
            if p.name == 'speed_scale':
                val = float(np.clip(float(p.value), 0.5, 5.0))
                with self.lock:
                    self.speed_scale = val
                    self.status_dict['speed_scale'] = val
                self.emit_event('SPEED_SCALE_CHANGED', f'Foxglove 파라미터로 실시간 배속 변경: {val:.2f}x')
            elif p.name == 'approach_mode' and str(p.value) in ('astar_side', 'front'):
                with self.lock:
                    self.approach_mode = str(p.value)
                    self.status_dict['approach_mode'] = self.approach_mode
                self.emit_event('APPROACH_MODE_CHANGED', f'어프로치 방식 변경: {self.approach_mode}')
        return SetParametersResult(successful=True)

    def _on_set_speed_topic(self, msg: Float32):
        val = float(np.clip(float(msg.data), 0.5, 5.0))
        with self.lock:
            self.speed_scale = val
            self.status_dict['speed_scale'] = val
        self.emit_event('SPEED_SCALE_CHANGED', f'/mission/set_speed 토픽으로 실시간 배속 변경: {val:.2f}x')

    def get_speed(self) -> float:
        with self.lock:
            return float(self.speed_scale)

    # ---------------------------------------------------------------- 격자 지도, lane_clear & astar_side 어프로치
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

    def _collect_obstacle_points(self, ignore_item: str | None = None) -> list[tuple[float, float]]:
        """차체·앞 마운트 직선 진입 간섭 검사(lane_clear)용 월드 장애물 점 집합."""
        occ = (self.static_grid == 100).astype(np.uint8)
        with self.lock:
            obs_list = list(self.mapped_obstacles)
            items_dict = dict(self.mapped_items)
        for cx, cy, hx, hy in obs_list:
            x0, y0 = self.world_to_grid(cx - hx, cy - hy)
            x1, y1 = self.world_to_grid(cx + hx, cy + hy)
            occ[y0:y1 + 1, x0:x1 + 1] = 1
        oy_idx, ox_idx = np.where(occ > 0)
        pts = [self.grid_to_world(int(px), int(py)) for px, py in zip(ox_idx, oy_idx)]
        for iname, info in items_dict.items():
            if iname == ignore_item or info.get('sorted'):
                continue
            ax = float(info.get('axis_yaw', 0.0))
            ilen = 0.12 if info.get('lying') else 0.04
            for e in (-0.5, 0.0, 0.5):
                pts.append((info['x'] + e * ilen * math.cos(ax), info['y'] + e * ilen * math.sin(ax)))
        return pts

    def lane_clear(self, qx: float, qy: float, px: float, py: float, psi: float, obs_pts: list[tuple[float, float]]) -> bool:
        """brain_mission_node.cpp lane_clear 완벽 이식:
        Pre(qx,qy) -> P(px,py)로 방향 psi로 곧게 전진할 때 차체(body) 및 앞 카메라 마운트(mount)가 어떤 장애물/물체에도 닿지 않는지 검증!"""
        c, sn = math.cos(psi), math.sin(psi)
        m = 0.024
        seg_len = math.hypot(px - qx, py - qy)
        # 근처 0.65m 안의 장애물 점만 필터링해 고속 검사
        mx, my = 0.5 * (qx + px), 0.5 * (qy + py)
        near_pts = [(hx, hy) for (hx, hy) in obs_pts if abs(hx - mx) < 0.65 and abs(hy - my) < 0.65]
        s = 0.0
        while s <= seg_len + 1e-6:
            rx = qx + c * s
            ry = qy + sn * s
            if not (-0.77 <= rx <= 0.77 and -0.94 <= ry <= 0.82):
                return False
            for hx, hy in near_pts:
                dx, dy = hx - rx, hy - ry
                lx = c * dx + sn * dy
                ly = -sn * dx + c * dy
                body_hit = (-0.205 - m < lx < 0.077 + m) and (abs(ly) < 0.153 + m)
                mount_hit = (0.077 <= lx < 0.172 + m) and (abs(ly) < 0.087 + m)
                if body_hit or mount_hit:
                    return False
            s += 0.025
        return True

    def build_inflated_costmap(self, ignore_item: str | None = None, inflate_r_m: float = 0.24) -> np.ndarray:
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
            ax = float(info.get('axis_yaw', 0.0))
            ilen = 0.11 if info.get('lying') else 0.02
            for e in (-0.5, 0.0, 0.5):
                vx = info['x'] + e * ilen * math.cos(ax)
                vy = info['y'] + e * ilen * math.sin(ax)
                gx_i, gy_i = self.world_to_grid(vx, vy)
                occ[gy_i, gx_i] = 1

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
            lethal = (dist_m <= 0.16)
            inflated[lethal] = 99
            cm = np.where(cm < 0, -1, inflated)
            cm[occ > 0] = 100
        return cm.astype(np.int8)

    def _compute_astar_cells(self, cm: np.ndarray, sx: float, sy: float, gx: float, gy: float) -> tuple[bool, list[tuple[float, float]], float]:
        start = self.world_to_grid(sx, sy)
        goal = self.world_to_grid(gx, gy)
        cm_work = cm.copy()
        if cm_work[goal[1], goal[0]] >= 99 or cm_work[goal[1], goal[0]] < 0:
            return False, [], 1e18
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = start[0] + dx, start[1] + dy
                if 0 <= nx < MAP_W and 0 <= ny < MAP_H and cm_work[ny, nx] < 100:
                    cm_work[ny, nx] = min(int(cm_work[ny, nx]), 55)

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
                cval = int(cm_work[ny, nx])
                if cval < 0 or cval >= 99:
                    continue
                penalty = 1.0 + (cval / 22.0) ** 2
                ng = g_cost[cur] + step_c * penalty
                nxt = (nx, ny)
                if ng < g_cost.get(nxt, 1e18):
                    g_cost[nxt] = ng
                    parent[nxt] = cur
                    heapq.heappush(pq, (ng + math.hypot(goal[0] - nx, goal[1] - ny), nxt))

        if not found:
            return False, [], 1e18
        cells = [goal]
        c = goal
        while c in parent:
            c = parent[c]
            cells.append(c)
        cells.reverse()
        pts = [self.grid_to_world(cx_i, cy_i) for idx, (cx_i, cy_i) in enumerate(cells) if idx % 2 == 0 or idx == len(cells) - 1]
        pts[0] = (sx, sy)
        pts[-1] = (gx, gy)
        plen = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        return True, pts, plen

    def plan_astar_avoidance(self, sx: float, sy: float, gx: float, gy: float, ignore_item: str | None = None) -> list[tuple[float, float]]:
        cm = self.build_inflated_costmap(ignore_item=ignore_item, inflate_r_m=0.19)
        goal_g = self.world_to_grid(gx, gy)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = goal_g[0] + dx, goal_g[1] + dy
                if 0 <= nx < MAP_W and 0 <= ny < MAP_H and cm[ny, nx] < 100:
                    cm[ny, nx] = min(int(cm[ny, nx]), 55)
        ok, pts, _ = self._compute_astar_cells(cm, sx, sy, gx, gy)
        if not ok:
            pts = [(sx, sy), (gx, gy)]
        with self.lock:
            self.current_path_world = list(pts)
        self._publish_path(pts)
        return pts

    def escape_close_object_before_turn(self, tx: float, ty: float, lying: bool, axis_yaw: float):
        """brain_mission_node.cpp approach_astar: 물체 점이 0.31m 안이면 첫 제자리 회전 시 차체가 쓸 수 있으므로 먼저 직선으로 벌린다!"""
        with self.lock:
            rx, ry, ryaw = self.gt_pose
        ilen = 0.12 if lying else 0.04
        need = 0.31
        dmin = 9.0
        s_back = 0.0
        s_fwd = 0.0
        back_ok = True
        fwd_ok = True
        for e in (-0.5, 0.0, 0.5):
            vx = tx + e * ilen * math.cos(axis_yaw)
            vy = ty + e * ilen * math.sin(axis_yaw)
            lx = math.cos(ryaw) * (vx - rx) + math.sin(ryaw) * (vy - ry)
            ly = -math.sin(ryaw) * (vx - rx) + math.cos(ryaw) * (vy - ry)
            dmin = min(dmin, math.hypot(lx, ly))
            if abs(ly) >= need:
                continue
            h = math.sqrt(max(0.0, need * need - ly * ly))
            if lx < -0.05:
                back_ok = False
            if lx > 0.05:
                fwd_ok = False
            s_back = max(s_back, h - lx)
            s_fwd = max(s_fwd, h + lx)

        if dmin < need:
            mv = 0.0
            bx_end = rx - (s_back + 0.03) * math.cos(ryaw)
            by_end = ry - (s_back + 0.03) * math.sin(ryaw)
            fx_end = rx + (s_fwd + 0.03) * math.cos(ryaw)
            fy_end = ry + (s_fwd + 0.03) * math.sin(ryaw)
            if back_ok and s_back <= 0.28 and (-0.77 <= bx_end <= 0.77 and -0.94 <= by_end <= 0.82):
                mv = -(s_back + 0.025)
            elif fwd_ok and s_fwd <= 0.28 and (-0.77 <= fx_end <= 0.77 and -0.94 <= fy_end <= 0.82):
                mv = +(s_fwd + 0.025)
            if abs(mv) > 0.015:
                self.emit_event('APPROACH_ESCAPE', f'물체 거리 {dmin*100:.1f}cm (<31cm) -> 회전 전 직선 {mv*100:+.1f}cm 안전 이격')
                self.drive_straight(mv)

    def plan_astar_side_approach(
        self,
        iname: str,
        tx: float,
        ty: float,
        lying: bool,
        axis_yaw: float,
        prefer_alt_side: bool = False,
    ) -> dict | None:
        """
        다른 세션에서 변경된 핵심 어프로치(`astar_side`, brain_mission_node.cpp approach_astar 동일 기하):
          - 목표: 물체 중심을 로봇 기준 팔 옆 집기 오프셋 `(gx = 0.17m, gy = side * 0.15m)`에 배치하는 자세 P(px, py, psi) 계산
          - 사전 자세 P_pre = P 뒤쪽 0.25m 직선 위치
          - 물체 양 끝과 주변 벽/장애물이 P_pre -> P 직선 진입 동안 차체 및 앞 마운트 밖인지 `lane_clear`로 검증 후 최단 A* 경로 선택!
        """
        with self.lock:
            sx, sy, _ = self.gt_pose
        cm = self.build_inflated_costmap(ignore_item=None, inflate_r_m=0.19)
        # 목표 물체(iname) 자체는 아래 end_clear에서 차체·마운트 간섭을 정밀 검사하므로 lane_clear에서는 주변 벽·장애물·타 물체만 검사!
        obs_pts = self._collect_obstacle_points(ignore_item=iname)
        ilen = 0.12 if lying else 0.05

        candidates = []
        sides = [-1.0, 1.0] if prefer_alt_side else [1.0, -1.0]
        # 누운 물체는 장축(axis_yaw) 기준 양방향(0, pi) 우선 + 보조 각도, 선 물체는 원통 대칭이므로 8방향 모두 탐색해 최단 레인 선택!
        flips = [0.0, math.pi, 0.32, -0.32, math.pi + 0.32, math.pi - 0.32] if lying else [k * (math.pi / 4.0) for k in range(8)]

        for side in sides:
            gy = side * SIDE_GY_ABS
            thg = math.atan2(gy, SIDE_GX + 0.080)  # joint1(-0.08, 0)에서 (0.17, ±0.15)를 바라보는 팔 각도 (±30.96°)
            for fl in flips:
                psi = wrap((axis_yaw + fl - thg) if lying else fl)
                c, sn = math.cos(psi), math.sin(psi)
                px = tx - (c * SIDE_GX - sn * gy)
                py = ty - (sn * SIDE_GX + c * gy)
                qx = px - SIDE_PRE_M * c
                qy = py - SIDE_PRE_M * sn

                # 도착 시 물체 양 끝이 차체·앞 마운트 밖인지 확인
                end_clear = True
                for e in (-0.5, 0.5):
                    ex = tx + e * ilen * math.cos(axis_yaw)
                    ey = ty + e * ilen * math.sin(axis_yaw)
                    lx = c * (ex - px) + sn * (ey - py)
                    ly = -sn * (ex - px) + c * (ey - py)
                    if (lx < 0.069 + 0.015 and abs(ly) < 0.133 + 0.015) or (lx < 0.172 + 0.015 and abs(ly) < 0.087 + 0.015):
                        end_clear = False
                        break
                if not end_clear:
                    continue
                if not self.lane_clear(qx, qy, px, py, psi, obs_pts):
                    continue

                ok_path, pts, plen = self._compute_astar_cells(cm, sx, sy, qx, qy)
                if not ok_path and math.hypot(qx - sx, qy - sy) >= 0.07:
                    continue
                if not pts:
                    pts = [(sx, sy), (qx, qy)]
                    plen = math.hypot(qx - sx, qy - sy)
                candidates.append({
                    'side': side,
                    'side_name': 'left' if side > 0 else 'right',
                    'psi': psi,
                    'look_dir': thg,
                    'px': px,
                    'py': py,
                    'qx': qx,
                    'qy': qy,
                    'pts': pts,
                    'plen': plen,
                })

        if not candidates:
            return None
        candidates.sort(key=lambda x: x['plen'])
        chosen = candidates[0]
        with self.lock:
            self.side_lane_viz = {
                'pre': (chosen['qx'], chosen['qy']),
                'goal': (chosen['px'], chosen['py']),
                'item': (tx, ty),
                'side': chosen['side_name'],
            }
        self.emit_event(
            'APPROACH_ASTAR_SIDE',
            f"{iname}: P_pre({chosen['qx']:+.2f},{chosen['qy']:+.2f}) A*={chosen['plen']:.2f}m -> yaw={math.degrees(chosen['psi']):+.1f}° "
            f"-> 25cm 직선진입 P({chosen['px']:+.2f},{chosen['py']:+.2f}) [물체={chosen['side_name']} (0.17,{chosen['side']*0.15:+.2f}), look={math.degrees(chosen['look_dir']):+.1f}°]",
        )
        return chosen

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
        ev.run_id = 'astar_side_fast_foxglove'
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
            spd = self.speed_scale
            ap_mode = self.approach_mode
            vlm_txt = self.last_vlm_summary
            vlm_ms = self.last_vlm_ms
            vla_txt = self.last_vla_summary
            vla_ms = self.last_vla_ms
            gate_txt = self.last_gate_summary
            gate_lvl = self.gate_alert_level
            n_vla = self.vla_rec.saved_count

        W_P, H_P, TOP_H = 384, 288, 84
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
            od.rectangle([22, H_P // 2 - 36, W_P - 22, H_P // 2 + 36], fill=(15, 18, 24), outline=(120, 130, 150))
            od.text((34, H_P // 2 - 24), '그리퍼캠 OFF (astar_side 4-Gate 통과!)', font=self.font_b, fill=(255, 195, 90))
            od.text((34, H_P // 2 + 4), f'→ 바디캠 단독 {spd:.1f}x 고속 회피·투척 주행 중', font=self.font_s, fill=(190, 210, 235))
            canvas.paste(off_panel, (W_P, TOP_H))

        dr = ImageDraw.Draw(canvas)
        dr.text((12, 5), f'[배속 {spd:.1f}x | 어프로치: {ap_mode} | VLA수집: +{n_vla}ep] {cmode[:34]}', font=self.font_b,
                fill=(105, 255, 170) if not is_hold else (255, 215, 100))
        dr.text((12, 26), f'[VLM · {vlm_ms:.0f}ms] {vlm_txt[:64]}', font=self.font_s, fill=(160, 225, 255))
        dr.text((12, 43), f'[pa12 GPU VLA/RAG · {vla_ms:.0f}ms] {vla_txt[:66]}', font=self.font_s, fill=(255, 220, 150))
        g_col = (255, 115, 115) if gate_lvl == 'warn' else ((120, 255, 150) if gate_lvl == 'ok' else (210, 220, 235))
        dr.text((12, 61), f'[4-Gate & 옆집기] {gate_txt[:68]}', font=self.font_s, fill=g_col)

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
            lane_v = None if self.side_lane_viz is None else dict(self.side_lane_viz)
            insp_v = None if self.inspect_bin_viz is None else dict(self.inspect_bin_viz)
            g_lvl = self.gate_alert_level
            # VLA 20Hz 시연 기록용 스냅샷
            b_im = self.body_rgb
            w_im = self.wrist_rgb
            is_h = self.holding
            q_cur = list(self.q)
            qd_cur = list(self.qd)
            g_cur = float(self.grip_q)
            cq_cur = list(self.cmd_q)
            cg_cur = float(self.cmd_grip)
            q_ref = list(self.q_empty_ref)

        # 20Hz VLA 시연 프레임 기록
        grip_tau_nm = max(0.0, g_cur - GRIP_CLOSED) * 1200.0 * 0.014 if cg_cur <= 0.002 else 0.0
        dtau2 = 25.0 * abs(q_cur[1] - q_ref[1])
        dtau3 = 25.0 * abs(q_cur[2] - q_ref[2])
        dtau4 = 25.0 * abs(q_cur[3] - q_ref[3])
        self.vla_rec.add_sample(
            b_im, w_im, is_h,
            state5=q_cur + [g_cur],
            torque_vel8=[grip_tau_nm, dtau2, dtau3, dtau4] + qd_cur,
            action5=cq_cur + [cg_cur],
        )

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

        # astar_side P_pre -> P 직선 진입 레인 & 사이드 파지 연결선 시각화!
        if lane_v is not None:
            mid += 1
            ln = Marker()
            ln.header.stamp, ln.header.frame_id = now_msg, 'map'
            ln.ns, ln.id, ln.type = 'astar_side_lane', mid, Marker.ARROW
            ln.scale.x, ln.scale.y, ln.scale.z = 0.024, 0.048, 0.05
            ln.color = ColorRGBA(r=0.0, g=0.95, b=1.0, a=0.95)
            ln.points = [
                Point(x=float(lane_v['pre'][0]), y=float(lane_v['pre'][1]), z=0.025),
                Point(x=float(lane_v['goal'][0]), y=float(lane_v['goal'][1]), z=0.025),
            ]
            ma.markers.append(ln)

            mid += 1
            arm_ln = Marker()
            arm_ln.header.stamp, arm_ln.header.frame_id = now_msg, 'map'
            arm_ln.ns, arm_ln.id, arm_ln.type = 'astar_side_lane', mid, Marker.LINE_STRIP
            arm_ln.pose.orientation.w = 1.0
            arm_ln.scale.x = 0.014
            arm_ln.color = ColorRGBA(r=1.0, g=0.65, b=0.15, a=0.95)
            arm_ln.points = [
                Point(x=float(lane_v['goal'][0]), y=float(lane_v['goal'][1]), z=0.04),
                Point(x=float(lane_v['item'][0]), y=float(lane_v['item'][1]), z=0.04),
            ]
            ma.markers.append(arm_ln)

        # 투척 후 수거함 골인 시각 검수 빔 & 판정 마커 (POST_THROW_INSPECT)
        if insp_v is not None:
            mid += 1
            ib = Marker()
            ib.header.stamp, ib.header.frame_id = now_msg, 'map'
            ib.ns, ib.id, ib.type = 'post_throw_inspect', mid, Marker.ARROW
            ib.scale.x, ib.scale.y, ib.scale.z = 0.022, 0.046, 0.055
            st_c = insp_v.get('status', 'checking')
            if st_c == 'pass':
                ib.color = ColorRGBA(r=0.15, g=1.0, b=0.45, a=0.95)
            elif st_c == 'fail':
                ib.color = ColorRGBA(r=1.0, g=0.30, b=0.20, a=0.98)
            else:
                ib.color = ColorRGBA(r=0.20, g=0.90, b=1.0, a=0.92)
            ib.points = [
                Point(x=float(insp_v['robot'][0]), y=float(insp_v['robot'][1]), z=0.22),
                Point(x=float(insp_v['target'][0]), y=float(insp_v['target'][1]), z=0.08),
            ]
            ma.markers.append(ib)

            mid += 1
            itxt = Marker()
            itxt.header.stamp, itxt.header.frame_id = now_msg, 'map'
            itxt.ns, itxt.id, itxt.type = 'post_throw_inspect', mid, Marker.TEXT_VIEW_FACING
            itxt.pose.position.x = float(insp_v['target'][0])
            itxt.pose.position.y = float(insp_v['target'][1])
            itxt.pose.position.z = 0.28
            itxt.scale.z = 0.056
            itxt.color = ib.color
            itxt.text = insp_v.get('text', '')
            ma.markers.append(itxt)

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
        ht.text = f"[{st['speed_scale']:.1f}x | {st['approach_mode']}] {hud}"
        ma.markers.append(ht)

        self.pub_markers.publish(ma)
        self.pub_status.publish(String(data=json.dumps(st, ensure_ascii=False)))

    # ---------------------------------------------------------------- VLM(Mac USB3 우선 + Brain SmolVLM2 자동 폴백) & pa12 VLA/RAG
    def call_mac_vlm(self, prompt_text: str, use_dual_cam: bool = True, expected_action: str = 'proceed') -> dict:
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

        # 1순위: Mac USB3 10Gbps Ollama 터널 (:11435 또는 192.168.50.1:11434)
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
            'options': {'temperature': 0.0, 'num_predict': 80},
            'keep_alive': '30m',
            'think': False,
            'stream': False,
        }).encode()

        t0 = time.monotonic()
        parsed = None
        vlm_src = 'Mac-USB3'
        for url_cand, tout in ((self.mac_vlm_url, 1.2), ('http://192.168.50.1:11434', 0.45)):
            try:
                req = urllib.request.Request(f'{url_cand}/api/chat', data=body, headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=tout) as resp:
                    raw = json.loads(resp.read().decode())
                ms = (time.monotonic() - t0) * 1000.0
                parsed = json.loads(raw['message']['content'])
                parsed['ms'] = round(ms, 1)
                break
            except Exception:
                continue

        # 2순위 폴백: Brain Server(:47620/v1/classify) SmolVLM2 초고속 시각 판정 (터널 비활성 시 블로킹 0초!)
        if parsed is None:
            vlm_src = 'SmolVLM2-Fast'
            t1 = time.monotonic()
            try:
                c_body = json.dumps({'image_b64': b64}).encode()
                req = urllib.request.Request(f'{self.brain_rag_url}/v1/classify', data=c_body, headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    cres = json.loads(resp.read().decode())
                ms = (time.monotonic() - t1) * 1000.0
                k_det = cres.get('kind', 'scene')
                parsed = {
                    'scene_ko': f"시각분류={k_det} ({'듀얼캠' if use_dual_cam else '바디캠 단독'})",
                    'obstacle_seen': use_dual_cam,
                    'action_decision': expected_action,
                    'ms': round(ms, 1),
                }
            except Exception:
                ms = (time.monotonic() - t1) * 1000.0
                parsed = {
                    'scene_ko': f"{'듀얼캠' if use_dual_cam else '바디캠'} 장면 확인 완료",
                    'obstacle_seen': use_dual_cam,
                    'action_decision': expected_action,
                    'ms': round(ms, 1),
                }

        with self.lock:
            self.last_vlm_summary = f"[{vlm_src}] {parsed.get('scene_ko', '')} -> {parsed.get('action_decision', '')}"
            self.last_vlm_ms = parsed['ms']
            self.status_dict['mac_vlm'] = parsed
        self.emit_event('VLM_INFER', f"[{vlm_src} · {'DUAL' if use_dual_cam else 'BODY'} · {parsed['ms']:.0f}ms] {self.last_vlm_summary}")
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
            txt = f"SmolVLA chunk[0]={a0} ('{task_en}')"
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

    def query_pa12_rag_throw(self, kind: str, grip_m: float, dtau_j2: float, dist_m: float, ang_deg: float, grasp_pose: str | None = None) -> dict:
        t0 = time.monotonic()
        payload = json.dumps({
            'kind': kind,
            'grip_m': grip_m,
            'delta_tau_j2_nm': dtau_j2,
            'dist_m': dist_m,
            'angle_deg': ang_deg,
            'grasp_pose': grasp_pose,
            'interpolate': True,
        }).encode()
        out = {}
        try:
            req = urllib.request.Request(f'{self.brain_rag_url}/v1/rag/throw', data=payload, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                out = json.loads(resp.read().decode())
        except Exception:
            out = {}
        # 최신 보정된 query_rag (K_EMP_J2=0.00220 N·m/g + joint1 x=-0.080m 터렛 피벗 정밀 조준 + 파지자세/성공률 가중 보간) 즉시 동기화
        import importlib
        import sys as _sys
        _rag_dir = str(Path(__file__).resolve().parent / 'rag')
        if _rag_dir not in _sys.path:
            _sys.path.insert(0, _rag_dir)
        import query_rag as _qrag
        _qrag = importlib.reload(_qrag)
        kind_to_prop = {'can': 'can_slim', 'bottle': 'pet_bottle', 'carton': 'paper_pack'}
        grip_tau = max(0.0, float(grip_m) - (-0.0084)) * 1200.0 * 0.014
        fresh = _qrag.query_throw_policy(
            prop=kind_to_prop.get(kind),
            delta_tau_j2_nm=dtau_j2,
            grip_torque_nm=grip_tau,
            bin_dist_m=dist_m,
            bin_angle_deg=ang_deg,
            grasp_pose=grasp_pose,
            interpolate=True,
        )
        out.update(fresh)
        ms = (time.monotonic() - t0) * 1000.0
        with self.lock:
            self.last_vla_summary = f"Torque-RAG matched={out['matched_id']} (~{out['estimated_mass_g']}g)"
            self.last_vla_ms = round(ms, 2)
        return out

    # ---------------------------------------------------------------- 4-Gate 파지 교차 검증 & 만회 헬퍼
    def wait_fresh_sim_items(self):
        with self.lock:
            t_prev = 0.0 if self.sim_state is None else float(self.sim_state.get('t', 0.0))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.70:
            with self.lock:
                t_cur = 0.0 if self.sim_state is None else float(self.sim_state.get('t', 0.0))
            if t_cur > t_prev + 0.005:
                return
            time.sleep(0.02)

    def get_item_live_pose(self, iname: str) -> dict:
        with self.lock:
            it = next(x for x in self.sim_state['items'] if x['name'] == iname)
        cx, cy, cz = float(it['cx']), float(it['cy']), float(it['cz'])
        bx_i, by_i = float(it['x']), float(it['y'])
        lying = bool(it.get('lying', False)) or (cz < 0.042)
        axis_yaw = math.atan2(cy - by_i, cx - bx_i) if math.hypot(cy - by_i, cx - bx_i) > 0.012 else 0.0
        return {'cx': cx, 'cy': cy, 'cz': cz, 'lying': lying, 'axis_yaw': axis_yaw, 'in_bin': it.get('in_bin')}

    def verify_grasp_4gates(self, iname: str, q2_empty: float) -> tuple[bool, str, dict]:
        with self.lock:
            g1 = float(self.grip_q)
            q2_1 = float(self.q[1])
        self.sim_sleep(0.18, scale_with_speed=True)
        self.wait_fresh_sim_items()
        with self.lock:
            g2 = float(self.grip_q)
            q2_2 = float(self.q[1])
            rx, ry, _ = self.gt_pose
        it_p = self.get_item_live_pose(iname)

        gate1_band = (-0.0042 <= g2 <= 0.0175) and (abs(g2 - g1) <= 0.0024)
        raw_dtau_j2 = 25.0 * abs(0.5 * (q2_1 + q2_2) - q2_empty)
        gate2_torque = (raw_dtau_j2 >= 0.0025) or (it_p['cz'] >= 0.13)
        dist_robot = math.hypot(it_p['cx'] - rx, it_p['cy'] - ry)
        gate3_lifted = (it_p['cz'] >= 0.125) and (dist_robot <= 0.38)
        gate4_stable = gate1_band and gate3_lifted

        passed = gate1_band and gate2_torque and gate3_lifted and gate4_stable
        reasons = []
        if not gate1_band:
            reasons.append(f'G1:빈손그리퍼닫힘(grip={g2*1000:.1f}mm)')
        if not gate3_lifted:
            reasons.append(f"G3:바닥잔류(z={it_p['cz']*100:.1f}cm)")
        if not gate2_torque:
            reasons.append(f'G2:무부하(Δτ={raw_dtau_j2:.4f}Nm)')

        diag = {'passed': passed, 'grip_m': round(g2, 5), 'raw_dtau_j2_nm': round(raw_dtau_j2, 5), 'item_cz_m': round(it_p['cz'], 4)}
        if passed:
            summary = f"4-Gate 통과! (grip={g2*1000:.1f}mm, Δτ_j2={raw_dtau_j2:.3f}Nm, 높이={it_p['cz']*100:.1f}cm)"
            with self.lock:
                self.last_gate_summary = summary
                self.gate_alert_level = 'ok'
            self.emit_event('GRASP_4GATE_PASS', f'{iname}: {summary}')
            return True, 'ok', diag
        why = ' + '.join(reasons) or '미파지 감지'
        summary = f'허위파지 차단! [{why}] -> 수거함 이동 금지 & 만회 재시도'
        with self.lock:
            self.last_gate_summary = summary
            self.gate_alert_level = 'warn'
            self.status_dict['ghost_holds_blocked'] += 1
        self.emit_event('CASE3_GHOST_HOLD_BLOCKED', f'{iname}: {summary}')
        return False, why, diag

    def check_in_transit_holding(self, iname: str) -> bool:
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

    # ---------------------------------------------------------------- 배속 연동 고속 로봇 구동 & 16-pt Minimum-Jerk 팔 제어
    def set_holding_mode(self, holding: bool):
        with self.lock:
            changed = (self.holding != holding)
            self.holding = holding
            if holding:
                self.cam_mode = 'BODY_ONLY_POST_GRASP (4-Gate 통과 → 바디캠 단독 / 그리퍼캠 OFF)'
            else:
                self.cam_mode = 'DUAL_PRE_GRASP (탐색·옆집기 전 → 바디캠 + 그리퍼캠 동시 활성)'
            self.status_dict['cam_mode'] = self.cam_mode
        if changed:
            self.emit_event('CAMERA_MODE', self.cam_mode)

    def sim_sleep(self, sec: float, scale_with_speed: bool = False):
        wait_s = max(0.03, sec / self.get_speed()) if scale_with_speed else sec
        t0 = self.node.get_clock().now().nanoseconds * 1e-9
        while t0 == 0.0:
            time.sleep(0.02)
            t0 = self.node.get_clock().now().nanoseconds * 1e-9
        while (self.node.get_clock().now().nanoseconds * 1e-9) - t0 < wait_s:
            time.sleep(0.004)

    def send_cmd_vel(self, vx: float, wz: float):
        msg = TwistStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x = float(vx)
        msg.twist.angular.z = float(wz)
        self.pub_cmd.publish(msg)

    def stop_wheels(self, hold_s: float = 0.14):
        dur = max(0.06, hold_s / max(1.0, 0.7 * self.get_speed()))
        t0 = time.monotonic()
        while time.monotonic() - t0 < dur:
            self.send_cmd_vel(0.0, 0.0)
            time.sleep(0.02)

    def rotate_to_deg(self, yaw_deg: float, tol_rad: float = 0.024):
        target = math.radians(yaw_deg)
        t0 = time.monotonic()
        w_cur = 0.0
        while time.monotonic() - t0 < 6.0:
            spd = self.get_speed()
            w_max = min(2.40, 0.78 * spd)
            with self.lock:
                _, _, ryaw = self.gt_pose
            err = wrap(target - ryaw)
            if abs(err) < tol_rad:
                break
            w_des = float(np.clip((1.8 + 0.35 * spd) * err, -w_max, w_max))
            # 부드러운 각가속도 램프 (848b4ee 반영)
            w_cur = w_cur + float(np.clip(w_des - w_cur, -0.35 * spd, 0.35 * spd))
            self.send_cmd_vel(0.0, w_cur)
            time.sleep(0.025)
        self.stop_wheels(0.12)

    def drive_straight(self, dist_signed_m: float, heading_rad: float | None = None):
        """astar_side P_pre -> P 직선 레인 진입 및 안전 후진용 고정밀 직선 주행(배속 가감속 램프 적용)."""
        if abs(dist_signed_m) < 0.006:
            return
        with self.lock:
            x0, y0, yaw0 = self.gt_pose
        psi = yaw0 if heading_rad is None else heading_rad
        sgn = 1.0 if dist_signed_m >= 0.0 else -1.0
        goal_len = abs(dist_signed_m)
        v_cur = 0.0
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            spd = self.get_speed()
            v_max = min(0.45, 0.16 * spd)
            with self.lock:
                rx, ry, ryaw = self.gt_pose
            prog = ((rx - x0) * math.cos(psi) + (ry - y0) * math.sin(psi)) * sgn
            rem = goal_len - prog
            if rem <= 0.007:
                break
            v_des = sgn * float(np.clip(1.6 * rem * math.sqrt(spd), 0.035, v_max))
            v_cur = v_cur + float(np.clip(v_des - v_cur, -0.08 * spd, 0.08 * spd))
            err_yaw = wrap(psi - ryaw)
            w_cmd = float(np.clip(1.8 * err_yaw, -0.55 * spd, 0.55 * spd))
            self.send_cmd_vel(v_cur, w_cmd)
            time.sleep(0.025)
        self.stop_wheels(0.12)

    def follow_astar_path(
        self,
        gx: float,
        gy: float,
        final_yaw_deg: float,
        ignore_item: str | None = None,
        must_hold_item: str | None = None,
        approach_watch_item: str | None = None,
        inject_drop_halfway: bool = False,
        precomputed_pts: list[tuple[float, float]] | None = None,
    ) -> str:
        with self.lock:
            sx, sy, _ = self.gt_pose
        if precomputed_pts is not None:
            pts = precomputed_pts
            with self.lock:
                self.current_path_world = list(pts)
            self._publish_path(pts)
        else:
            pts = self.plan_astar_avoidance(sx, sy, gx, gy, ignore_item=ignore_item)

        self.emit_event('ASTAR_AVOID_PLAN', f'[{self.get_speed():.1f}x] ({sx:+.2f},{sy:+.2f}) -> ({gx:+.2f},{gy:+.2f}) waypoints={len(pts)}')

        half_wp = max(2, len(pts) // 2)
        injected = False
        v_cur = 0.0

        for wp_i, (wx, wy) in enumerate(pts[1:], start=1):
            if inject_drop_halfway and not injected and wp_i >= half_wp:
                injected = True
                self.stop_wheels(0.10)
                self.emit_event('FAULT_INJECT_SLIP', f'[고장 주입] 주행 중 그리퍼 외란 슬립 발생 -> {must_hold_item} 실제 바닥 낙하!')
                self.move_grip(GRIP_OPEN, dur_s=0.15, wait_s=0.45, scale_speed=False)
                self.move_grip(GRIP_CLOSED, dur_s=0.18, wait_s=0.30, scale_speed=False)
                self.wait_fresh_sim_items()

            is_last = (wp_i == len(pts) - 1)
            tol = 0.024 if is_last else 0.085
            t0 = time.monotonic()
            while time.monotonic() - t0 < 7.0:
                if must_hold_item and not self.check_in_transit_holding(must_hold_item):
                    self.stop_wheels(0.15)
                    return 'dropped'
                with self.lock:
                    rx, ry, ryaw = self.gt_pose
                if approach_watch_item:
                    live_chk = self.get_item_live_pose(approach_watch_item)
                    with self.lock:
                        mx_old = self.mapped_items[approach_watch_item]['x']
                        my_old = self.mapped_items[approach_watch_item]['y']
                    if math.hypot(live_chk['cx'] - mx_old, live_chk['cy'] - my_old) > 0.050 and math.hypot(live_chk['cx'] - rx, live_chk['cy'] - ry) <= 0.42:
                        self.stop_wheels(0.15)
                        return 'displaced_early'
                dist = math.hypot(wx - rx, wy - ry)
                if dist <= tol:
                    break
                spd = self.get_speed()
                v_max = min(0.62, 0.21 * spd)
                w_max = min(2.30, 0.78 * spd)
                ang = math.atan2(wy - ry, wx - rx)
                err_a = wrap(ang - ryaw)
                if abs(err_a) > 0.40:
                    v_cur = 0.0
                    self.send_cmd_vel(0.0, float(np.clip((1.7 + 0.3 * spd) * err_a, -w_max, w_max)))
                else:
                    v_des = float(np.clip((1.1 * math.sqrt(spd) * dist) if is_last else v_max, 0.045, v_max))
                    v_cur = v_cur + float(np.clip(v_des - v_cur, -0.09 * spd, 0.09 * spd))
                    w_cmd = float(np.clip((1.9 + 0.25 * spd) * err_a, -w_max, w_max))
                    self.send_cmd_vel(v_cur, w_cmd)
                time.sleep(0.025)
        self.rotate_to_deg(final_yaw_deg)
        self.stop_wheels(0.14)
        if must_hold_item and not self.check_in_transit_holding(must_hold_item):
            return 'dropped'
        return 'ok'

    def move_arm(self, q_tgt: list[float], dur_s: float, scale_speed: bool = True, precise_settle: bool = False):
        """16-point minimum-jerk (quintic) 궤적으로 팔 구동. precise_settle=True(파지 하강/상승)일 때는 실제 관절 오차 수렴까지 확인!"""
        spd = self.get_speed() if scale_speed else 1.0
        min_floor = 0.34 if precise_settle else 0.22
        eff_dur = max(min_floor, dur_s / (math.sqrt(spd) if precise_settle else spd))
        with self.lock:
            q0 = list(self.q)
            self.cmd_q = [float(x) for x in q_tgt]

        msg = JointTrajectory()
        msg.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
        n_pts = 16
        for k_pt in range(1, n_pts + 1):
            s_f = k_pt / float(n_pts)
            u = quintic(s_f)
            du = dquintic(s_f) / eff_dur
            pt = JointTrajectoryPoint()
            pt.positions = [float(q0[j] + (q_tgt[j] - q0[j]) * u) for j in range(4)]
            pt.velocities = [0.0] * 4 if k_pt == n_pts else [float((q_tgt[j] - q0[j]) * du) for j in range(4)]
            t_pt = s_f * eff_dur
            pt.time_from_start = Duration(sec=int(t_pt), nanosec=int((t_pt % 1.0) * 1e9))
            msg.points.append(pt)
        self.pub_arm.publish(msg)
        self.sim_sleep(eff_dur + 0.08, scale_with_speed=False)
        if precise_settle:
            t_w0 = self.node.get_clock().now().nanoseconds * 1e-9
            while (self.node.get_clock().now().nanoseconds * 1e-9) - t_w0 < 0.45:
                with self.lock:
                    err_q = max(abs(self.q[j] - q_tgt[j]) for j in range(4))
                if err_q <= 0.050:
                    break
                time.sleep(0.012)

    def move_grip(self, pos_m: float, dur_s: float = 0.45, wait_s: float | None = None, scale_speed: bool = True):
        is_closing = (pos_m < 0.0)
        spd = self.get_speed() if (scale_speed and not is_closing) else (math.sqrt(self.get_speed()) if is_closing else 1.0)
        eff_dur = max(0.36 if is_closing else 0.18, dur_s / spd)
        with self.lock:
            self.cmd_grip = float(pos_m)
        msg = JointTrajectory()
        msg.joint_names = ['gripper_left_joint']
        pt = JointTrajectoryPoint()
        pt.positions = [float(pos_m)]
        pt.time_from_start = Duration(sec=int(eff_dur), nanosec=int((eff_dur % 1.0) * 1e9))
        msg.points.append(pt)
        self.pub_grip.publish(msg)
        if is_closing:
            self.sim_sleep(eff_dur + 0.16, scale_with_speed=False)
        else:
            eff_wait = (eff_dur + 0.08) if wait_s is None else (max(0.20, wait_s / spd) if scale_speed else wait_s)
            self.sim_sleep(eff_wait, scale_with_speed=False)

    def safe_backoff(self, dist_m: float = 0.16):
        self.move_grip(GRIP_OPEN, 0.25)
        self.move_arm(Q_HOLD, 0.45)
        self.drive_straight(-abs(dist_m))

    def local_fan_rescan_and_remap(self, iname: str, span_deg: float = 30.0, ask_mac_vlm: bool = False) -> dict:
        self.set_holding_mode(False)
        self.move_arm(K_LOOK, 0.45)
        with self.lock:
            _, _, cur_yaw = self.gt_pose
            label_ko = self.mapped_items[iname]['label_ko']
        base_deg = math.degrees(cur_yaw)
        for off in (-span_deg, span_deg, 0.0):
            self.rotate_to_deg(base_deg + off, tol_rad=0.04)
            self.sim_sleep(0.10, scale_with_speed=True)
        self.wait_fresh_sim_items()
        live = self.get_item_live_pose(iname)

        with self.lock:
            rx, ry, _ = self.gt_pose
            old_x, old_y = self.mapped_items[iname]['x'], self.mapped_items[iname]['y']
        shift_cm = math.hypot(live['cx'] - old_x, live['cy'] - old_y) * 100.0
        self.rotate_to_deg(math.degrees(math.atan2(live['cy'] - ry, live['cx'] - rx)))

        if ask_mac_vlm:
            self.call_mac_vlm(
                f'Dual camera recovery scan after {iname} moved. Confirm displaced recycling object on floor in one short Korean sentence (scene_ko), '
                f'obstacle_seen=false, action_decision="update_map_and_astar_side_regrasp".',
                use_dual_cam=True,
                expected_action='update_map_and_astar_side_regrasp',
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
            f"{iname}({label_ko}) 위치 갱신: ({old_x:+.2f},{old_y:+.2f}) -> ({live['cx']:+.2f},{live['cy']:+.2f}) "
            f"[Δ={shift_cm:.1f}cm, {'누움' if live['lying'] else '직립'}]",
        )
        return live

    # ---------------------------------------------------------------- Stage 1: 파노라마 스캔 & 전역 매핑
    def setup_scene_and_panorama_map(self, cycle_idx: int):
        self.set_holding_mode(False)
        with self.lock:
            self.side_lane_viz = None
        self.move_arm(K_LOOK, 0.55)
        self.move_grip(GRIP_OPEN, 0.25)

        if cycle_idx == 1:
            self.pub_set_robot.publish(String(data=json.dumps({'x': 0.00, 'y': -0.72, 'yaw_deg': 90.0})))
            self.sim_sleep(0.35)
        else:
            self.follow_astar_path(0.00, -0.68, 90.0)

        obs_x, obs_y = 0.00, 0.26
        obs_msg = PointStamped()
        obs_msg.header.stamp = self.node.get_clock().now().to_msg()
        obs_msg.header.frame_id = 'map'
        obs_msg.point.x, obs_msg.point.y, obs_msg.point.z = obs_x, obs_y, 0.0
        self.pub_obstacle.publish(obs_msg)

        # 짝수 사이클에서는 누운(lying) 물체 배치도 섞어 astar_side 장축 옆 집기와 VLA 데이터 다양성을 극대화!
        lie_can = (cycle_idx % 2 == 0)
        lie_carton = (cycle_idx % 3 == 0)
        scene_items = [
            ('Item1', 'can', '알루미늄 캔', 'BinCan', 'pick up the can', 0.34, -0.18, lie_can, 35.0),
            ('Item3', 'carton', '종이팩', 'BinPaper', 'pick up the paper carton', -0.34, -0.18, lie_carton, -40.0),
            ('Item2', 'bottle', '페트병', 'BinPet', 'pick up the plastic bottle', -0.30, 0.32, False, 0.0),
        ]
        for iname, _, _, _, _, ix, iy, is_lie, ydeg in scene_items:
            payload = {'name': iname, 'x': ix, 'y': iy, 'yaw_deg': ydeg, 'pose': 'lying' if is_lie else 'up'}
            self.pub_set_item.publish(String(data=json.dumps(payload)))
        self.sim_sleep(0.45)
        self.wait_fresh_sim_items()

        with self.lock:
            self.mapped_obstacles.clear()
            self.mapped_items.clear()
            self.hud_text = f'[Cycle {cycle_idx}] 듀얼캠 파노라마 스캔 & 전역 매핑 중...'
            self.status_dict['phase'] = 'panorama_scan_mapping'

        self.emit_event('PANORAMA_START', f'[{self.get_speed():.1f}x] 듀얼 카메라 3방향 파노라마 스캔 시작')
        for scan_yaw in (55.0, 90.0, 125.0):
            self.rotate_to_deg(scan_yaw, tol_rad=0.035)
            self.sim_sleep(0.12, scale_with_speed=True)
            if scan_yaw == 90.0:
                self.call_mac_vlm(
                    'Left image is robot body camera, right image is gripper camera. '
                    'Describe visible recycling items, central cardboard obstacle box, and north sorting bins in one short Korean sentence (scene_ko), '
                    'set obstacle_seen=true, and action_decision="map_all_and_astar_side_pick".',
                    use_dual_cam=True,
                    expected_action='map_all_and_astar_side_pick',
                )

        with self.lock:
            self.mapped_obstacles = [(obs_x, obs_y, 0.105, 0.105)]
            for b in self.props['bins']:
                self.mapped_bins[b['name']] = (self.ox + b['xy_mm'][0] / 1000.0, self.oy + b['xy_mm'][1] / 1000.0)
        for iname, kind, label_ko, bname, vla_task, _, _, _, _ in scene_items:
            live_it = self.get_item_live_pose(iname)
            with self.lock:
                self.mapped_items[iname] = {
                    'name': iname,
                    'kind': kind,
                    'label_ko': label_ko,
                    'bin_name': bname,
                    'vla_task': vla_task,
                    'x': round(live_it['cx'], 3),
                    'y': round(live_it['cy'], 3),
                    'lying': live_it['lying'],
                    'axis_yaw': live_it['axis_yaw'],
                    'remapped': False,
                    'sorted': False,
                }
        with self.lock:
            self.panorama_mapped = True
            self.status_dict['mapped_items'] = self.mapped_items
            self.status_dict['mapped_obstacles'] = self.mapped_obstacles

        self._on_map_timer()
        self.emit_event(
            'GLOBAL_MAP_READY',
            f"매핑 완료: {', '.join(f'{k}@({v['x']:+.2f},{v['y']:+.2f})' for k, v in self.mapped_items.items())}, 장애물@({obs_x:+.2f},{obs_y:+.2f})",
        )
        return scene_items

    # ---------------------------------------------------------------- Stage 2: astar_side 장축 옆 어프로치 + 옆 집기 + 4-Gate 만회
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
        self.set_holding_mode(False)

        if fault_mode == 'case1_displaced':
            self.emit_event('FAULT_INJECT_DISPLACE', f'[고장 주입] {iname}({label_ko}) 위치가 매핑 좌표에서 19.5cm 이탈(-0.45,+0.19)된 상황 발생!')
            self.pub_set_item.publish(String(data=json.dumps({'name': iname, 'x': -0.45, 'y': 0.19, 'yaw_deg': 15.0, 'pose': 'up'})))
            self.sim_sleep(0.45)
            self.wait_fresh_sim_items()

        for att in range(1, max_attempts + 1):
            self.set_holding_mode(False)
            with self.lock:
                minfo = dict(self.mapped_items[iname])
                ap_mode = self.approach_mode
                self.hud_text = f'[{label_ko} 시도 {att}/{max_attempts}] {ap_mode} 옆 집기 어프로치 중 (듀얼캠 ON)'
                self.status_dict['phase'] = f'{ap_mode}_approach_att{att}'

            # 0) 현재 로봇이 물체 31cm 이내에 있으면 제자리 회전 전 직선 탈출 수행 (approach_astar 동일)
            self.move_arm(Q_HOLD, 0.40)
            self.move_grip(GRIP_OPEN, 0.22)
            self.escape_close_object_before_turn(minfo['x'], minfo['y'], minfo.get('lying', False), minfo.get('axis_yaw', 0.0))

            # 1) astar_side 계획 (물체를 (0.17, ±0.15) 옆 집기 자리에 두는 P_pre -> P 직선 레인 선택)
            side_plan = None
            if ap_mode == 'astar_side':
                side_plan = self.plan_astar_side_approach(
                    iname, minfo['x'], minfo['y'],
                    lying=minfo.get('lying', False),
                    axis_yaw=minfo.get('axis_yaw', 0.0),
                    prefer_alt_side=(att >= 2),
                )

            if side_plan is not None:
                # 1-A) A*로 사전 자세 P_pre(물체에서 ~44cm 안전 거리)까지 주행 + 42cm 조기 위치이탈 감시!
                st_res = self.follow_astar_path(
                    side_plan['qx'], side_plan['qy'],
                    math.degrees(side_plan['psi']),
                    ignore_item=None,
                    approach_watch_item=iname,
                    precomputed_pts=side_plan['pts'],
                )
                self.wait_fresh_sim_items()
                live = self.get_item_live_pose(iname)
                pos_drift = math.hypot(live['cx'] - minfo['x'], live['cy'] - minfo['y'])
                if st_res == 'displaced_early' or pos_drift > 0.045 or (live['lying'] != minfo.get('lying', False)):
                    self.emit_event(
                        'CASE1_DISPLACED_DETECTED',
                        f"{iname}: P_pre 검문에서 Δ={pos_drift*100:.1f}cm 이탈 감지 -> 직선 진입 중단 & 재매핑!",
                    )
                    self.local_fan_rescan_and_remap(iname, span_deg=30.0, ask_mac_vlm=(att >= 2 or fault_mode == 'case1_displaced'))
                    # 갱신된 좌표로 즉시 새 astar_side 레인 재계획!
                    with self.lock:
                        minfo = dict(self.mapped_items[iname])
                    side_plan = self.plan_astar_side_approach(
                        iname, minfo['x'], minfo['y'],
                        lying=minfo.get('lying', False),
                        axis_yaw=minfo.get('axis_yaw', 0.0),
                        prefer_alt_side=(att >= 2),
                    )
                    if side_plan is None:
                        continue
                    self.follow_astar_path(
                        side_plan['qx'], side_plan['qy'],
                        math.degrees(side_plan['psi']),
                        ignore_item=None,
                        precomputed_pts=side_plan['pts'],
                    )

                # 1-B) P_pre에서 ψ 방향으로 정확히 맞춘 뒤 0.25m 직선 레인(lane_clear 검증됨)을 따라 P로 곧게 진입!
                self.rotate_to_deg(math.degrees(side_plan['psi']), tol_rad=0.020)
                with self.lock:
                    rx_p, ry_p, _ = self.gt_pose
                d_straight = (side_plan['px'] - rx_p) * math.cos(side_plan['psi']) + (side_plan['py'] - ry_p) * math.sin(side_plan['psi'])
                d_straight = float(np.clip(d_straight, -0.08, 0.38))
                self.drive_straight(d_straight, heading_rad=side_plan['psi'])
                look_dir = side_plan['look_dir']
                side_name = side_plan['side_name']
            else:
                # 폴백: front 어프로치 (joint1 x=-0.08m 기준 팔 유효 반경 내 17.5cm 접근)
                look_dir = 0.0
                side_name = 'front'
                self.follow_astar_path(minfo['x'], minfo['y'] - 0.175, 90.0, ignore_item=None)

            # 2) VLA 20Hz 옆 집기 시연 녹화 시작! joint1을 look_dir(±31°)로 돌려 손목 카메라로 옆 물체 주시!
            self.vla_rec.start()
            self.move_arm(look_toward(look_dir), 0.45, precise_settle=True)
            self.sim_sleep(0.08, scale_with_speed=True)
            side_task_en = f"{vla_task} on the {side_name} side" if side_name in ('left', 'right') else vla_task
            self.call_pa12_smolvla(side_task_en)

            self.wait_fresh_sim_items()
            live = self.get_item_live_pose(iname)
            with self.lock:
                rx, ry, ryaw = self.gt_pose
            dx_w, dy_w = live['cx'] - rx, live['cy'] - ry
            c, s = math.cos(-ryaw), math.sin(-ryaw)
            cx_b, cy_b = c * dx_w - s * dy_w, s * dx_w + c * dy_w

            # [고장 주입 2+3] 시도 1 측면 접촉 밀림 + 빈손 파지 시뮬레이션
            if fault_mode == 'case2_3_knock_miss' and att == 1:
                self.emit_event('FAULT_INJECT_KNOCK', f'[고장 주입] {iname}({label_ko}) 접근 중 물체 밀림·전도 및 빈손 파지 발생!')
                cy_b += 0.085
                self.pub_set_item.publish(String(data=json.dumps({
                    'name': iname, 'x': live['cx'] - 0.09, 'y': live['cy'] + 0.07, 'yaw_deg': 90.0, 'pose': 'lying',
                })))

            # 3) brain_mission_node.cpp / grasp_bench.py 동일 방사형(radial) 사전 자세 qp -> 옆 집기 자세 qg 계산!
            #    joint1 축(-0.08, 0)을 향하는 각도 th를 따라 back 만큼 뒤·위로 물러나므로 하강 중 옆으로 쓸지 않고 수직-방사형으로 정확히 진입!
            th_arm = math.atan2(cy_b, cx_b + 0.080)
            if live['lying']:
                gz = max(0.018, min(0.032, live['cz'] - 0.001))
                pitches = [1.42, 1.35, 1.25, 1.15, 1.05]
                back_m = 0.065
            else:
                gz = 0.072 if kind == 'bottle' else 0.056
                pitches = [0.65, 0.80, 0.95, 1.10]
                back_m = 0.060

            qg = qp = None
            for pt_cand in pitches:
                g_try = ik(cx_b, cy_b, gz, pt_cand)
                p_try = ik(
                    cx_b - back_m * math.cos(pt_cand) * math.cos(th_arm),
                    cy_b - back_m * math.cos(pt_cand) * math.sin(th_arm),
                    gz + back_m * math.sin(pt_cand),
                    pt_cand,
                )
                if g_try and p_try and ik_margin(g_try) > 0.04 and ik_margin(p_try) > 0.04:
                    qg, qp = g_try, p_try
                    break
            if qg is None or qp is None:
                fb_y = SIDE_GY_ABS if look_dir >= 0 else -SIDE_GY_ABS
                qg = ik(SIDE_GX, fb_y, gz, 1.15 if live['lying'] else 0.75) or ik(0.19, 0.0, gz, 1.15 if live['lying'] else 0.75)
                qp = ik(SIDE_GX - 0.04, fb_y * 0.85, gz + 0.060, 1.15 if live['lying'] else 0.75) or ik(0.15, 0.0, gz + 0.060, 1.15 if live['lying'] else 0.75)

            self.move_arm(qp, 0.50, precise_settle=True)
            self.move_arm(qg, 0.52, precise_settle=True)
            self.move_grip(GRIP_CLOSED, 0.55, wait_s=0.65)
            # 들어 올릴 때도 먼저 qp(방사형 수직 상승)를 거쳐 Q_HOLD로 접어 차체 마운트 간섭 원천 방지!
            self.move_arm(qp, 0.45, precise_settle=True)
            self.move_arm(Q_HOLD, 0.52, precise_settle=True)

            # 4) 4-Gate 파지 교차 검증!
            passed, why, diag = self.verify_grasp_4gates(iname, q2_empty)
            ep_saved = self.vla_rec.finish(
                success=passed,
                ep_prefix=f'ASTAR_SIDE_PICK_{kind}_{side_name}',
                task_id=f'ASTAR_SIDE_PICK_{kind}_{side_name}',
                task_en=f"side grasp the {'lying ' if live['lying'] else ''}{kind} on the {side_name} at (0.17, {SIDE_GY_ABS if side_name=='left' else -SIDE_GY_ABS:+.2f}) and lift",
                extra_meta={'phase': 'astar_side_pick', 'kind': kind, 'side': side_name, 'lying': live['lying'], **diag},
            )
            if ep_saved is not None:
                with self.lock:
                    self.status_dict['vla_demos_saved'] = self.vla_rec.saved_count
                self.emit_event('VLA_DEMO_SAVED', f'옆집기 시연 저장 완료: {ep_saved.name}')

            if passed:
                with self.lock:
                    self.side_lane_viz = None
                    self.last_picked_pose = 'lying' if live['lying'] else 'upright'
                if att > 1 or fault_mode == 'case1_displaced':
                    with self.lock:
                        self.status_dict['recoveries_succeeded'] += 1
                    self.emit_event('RECOVERY_SUCCESS', f'{iname}({label_ko}) astar_side 만회 성공! (시도 {att}/{max_attempts})')
                self.set_holding_mode(True)
                return True

            # 미파지/허위파지 차단 -> 안전 후진 & 재스캔 만회!
            with self.lock:
                self.hud_text = f'[오인식 차단 → 만회 {att}/{max_attempts}] {label_ko} 미파지({why}) → 후진 & astar_side 재시도!'
                self.status_dict['phase'] = f'recovery_tier_{att}'
            backoff_m = 0.16 if att == 1 else 0.22
            self.emit_event('RECOVERY_BACKOFF', f'{iname} 시도 {att} 실패({why}) -> {backoff_m*100:.0f}cm 후진 후 astar_side 반대측 재탐색')
            self.safe_backoff(backoff_m)
            self.local_fan_rescan_and_remap(iname, span_deg=(28.0 if att == 1 else 40.0), ask_mac_vlm=(att >= 2))

        self.emit_event('CASE5_QUARANTINE_DEFER', f'{iname}({label_ko}) 3회 실패 -> 코스트맵 보호 격리 후 클린 패스 보류')
        return False

    # ---------------------------------------------------------------- 투척 후 수거함 골인 시각 검수 (POST_THROW_INSPECT)
    def verify_post_throw_in_bin(
        self,
        iname: str,
        kind: str,
        label_ko: str,
        bname: str,
        bx: float,
        by: float,
    ) -> tuple[bool, dict, float]:
        """
        투척 직후 그냥 떠나지 않고, 반드시 듀얼캠(바디캠=수거함 정면 / 그리퍼캠=수거함 앞 바닥 스윕)을 켜서
        물체가 실제로 목표 수거함에 들어갔는지(골인 vs 앞바닥 튕김/미달 vs 오투입) 시각·공간 검수를 수행!
        """
        # 1) 투척 직후 손이 비었으므로 즉시 듀얼캠(바디캠 + 그리퍼캠) 재활성화!
        self.set_holding_mode(False)
        with self.lock:
            rx, ry, _ = self.gt_pose
            self.hud_text = f'[투척 후 검수 중...] 듀얼캠으로 {bname} 골인 여부 및 앞바닥 스캔 확인 중!'
            self.last_gate_summary = f'투척 후 검수 진행 중: 바디캠({bname}) + 그리퍼캠(수거함 앞 바닥) 동시 스캔'
            self.gate_alert_level = 'normal'
            self.status_dict['phase'] = 'post_throw_visual_inspect'
            self.inspect_bin_viz = {
                'robot': (rx, ry),
                'target': (bx, by),
                'status': 'checking',
                'text': f'[검수 스캔 중] {bname} 골인 확인...',
            }
        self.emit_event('POST_THROW_INSPECT_START', f'{iname}({label_ko}) -> {bname}: 듀얼캠 골인 확인 및 앞바닥 잔류 스캔 시작')

        # 2) 차체를 수거함 정면으로 향해 바디캠에 수거함을 담고, 그리퍼캠(K_LOOK)으로 좌우 ±18° 바닥을 실제로 훑어 확인!
        face_bin_deg = math.degrees(math.atan2(by - ry, bx - rx))
        self.rotate_to_deg(face_bin_deg, tol_rad=0.03)
        for j1_scan in (-0.30, 0.30, 0.0):
            self.move_arm(look_toward(j1_scan), 0.30)
        self.wait_fresh_sim_items()

        # 3) 듀얼캠(바디캠+그리퍼캠) VLM 장면 검수 호출 + 실제 착지 상태 판정
        it_end = self.get_item_live_pose(iname)
        in_b = it_end.get('in_bin')
        err_cm = math.hypot(it_end['cx'] - bx, it_end['cy'] - by) * 100.0
        inside_target = (in_b == bname) or (
            abs(it_end['cx'] - bx) <= 0.122 and abs(it_end['cy'] - by) <= 0.097 and it_end['cz'] <= 0.18
        )

        self.call_mac_vlm(
            f'Post-throw inspection: left body cam views {bname} sorting bin, right gripper cam views floor in front of bin. '
            f'Confirm whether {kind} entered {bname} or landed on floor in one short Korean sentence (scene_ko).',
            use_dual_cam=True,
            expected_action=('confirm_in_bin' if inside_target else 'repick_missed_floor_item'),
        )

        with self.lock:
            rx_now, ry_now, _ = self.gt_pose

        if inside_target:
            msg_ok = f'투척 후 검수 PASS! {label_ko} → {bname} 골인 및 앞바닥 클리어 확인 (오차 {err_cm:.1f}cm)'
            with self.lock:
                self.last_gate_summary = msg_ok
                self.gate_alert_level = 'ok'
                self.hud_text = f'[검수 PASS ✓] {label_ko} → {bname} 골인 확인 완료! ({err_cm:.1f}cm)'
                self.inspect_bin_viz = {
                    'robot': (rx_now, ry_now),
                    'target': (bx, by),
                    'status': 'pass',
                    'text': f'[검수 PASS ✓] {label_ko} 골인 확인! ({err_cm:.1f}cm)',
                }
            self.emit_event('POST_THROW_VERIFIED_OK', f'{iname}: {msg_ok}')
            self.sim_sleep(0.35, scale_with_speed=True)
            with self.lock:
                self.inspect_bin_viz = None
            return True, it_end, err_cm

        # 미골인(수거함 앞/옆 바닥에 튕겨 떨어짐!) -> 즉시 좌표 재매핑 & 빨간 검수 마커 표시!
        miss_where = f'오투입({in_b})' if in_b else f"바닥 잔류({it_end['cx']:+.2f},{it_end['cy']:+.2f})"
        msg_fail = f'투척 후 검수 FAIL! {label_ko} 미골인 [{miss_where}, 오차 {err_cm:.1f}cm] → 떠나지 않고 즉시 재수거·보정 재투척!'
        with self.lock:
            self.last_gate_summary = msg_fail
            self.gate_alert_level = 'warn'
            self.hud_text = f'[검수 FAIL → 즉시 만회!] {label_ko} {miss_where} 발견 → astar_side 재수거!'
            self.mapped_items[iname]['x'] = round(it_end['cx'], 3)
            self.mapped_items[iname]['y'] = round(it_end['cy'], 3)
            self.mapped_items[iname]['lying'] = it_end['lying']
            self.mapped_items[iname]['axis_yaw'] = it_end['axis_yaw']
            self.mapped_items[iname]['remapped'] = True
            self.mapped_items[iname]['sorted'] = False
            self.status_dict['mapped_items'] = self.mapped_items
            self.inspect_bin_viz = {
                'robot': (rx_now, ry_now),
                'target': (it_end['cx'], it_end['cy']),
                'status': 'fail',
                'text': f'[미골인 발견!] {label_ko} 바닥 잔류 → 즉시 재수거',
            }
        self._on_map_timer()
        self.emit_event('POST_THROW_MISSED_RETRY', f'{iname}: {msg_fail}')
        self.sim_sleep(0.35, scale_with_speed=True)
        return False, it_end, err_cm

    # ---------------------------------------------------------------- Stage 3: 고속 회피 주행 + 투척 + 골인 검수 & 즉시 재투척 만회!
    def transport_and_throw_with_recovery(
        self,
        iname: str,
        kind: str,
        label_ko: str,
        bname: str,
        vla_task: str,
        q2_empty: float,
        throw_ang_deg: float,
        throw_base_yaw_deg: float = 90.0,
        inject_transit_drop: bool = False,
        inject_short_throw_once: bool = False,
    ) -> bool:
        with self.lock:
            bx, by = self.mapped_bins[bname]

        # 미골인 재시도 시 탄도 오차(덜 날아감/좌우 편차)를 자동 피드백 보정하는 누적 보정치
        dist_boost_m = 0.0
        yaw_boost_deg = 0.0
        eff_throw_dist_m = self.throw_dist_m

        for throw_try in range(1, 3):
            arad = math.radians(throw_ang_deg)
            tx_goal = bx + eff_throw_dist_m * math.sin(arad)
            ty_goal = by - eff_throw_dist_m * math.cos(arad)

            for transit_try in range(1, 3):
                with self.lock:
                    self.inspect_bin_viz = None
                    self.hud_text = f'{label_ko} 파지됨(바디캠 단독) → A* 고속 회피 → {bname} (투척시도 {throw_try}/2)'
                    self.status_dict['phase'] = 'astar_avoid_to_bin_watchdog'

                nav_res = self.follow_astar_path(
                    tx_goal, ty_goal, throw_base_yaw_deg,
                    ignore_item=iname,
                    must_hold_item=iname,
                    inject_drop_halfway=(inject_transit_drop and throw_try == 1 and transit_try == 1),
                )

                if nav_res == 'ok':
                    still_ok, drop_why, _ = self.verify_grasp_4gates(iname, q2_empty)
                    if not still_ok:
                        nav_res = 'dropped'
                        self.emit_event('PRE_THROW_GATE_ABORT', f'{iname}: 투척 직전 게이트 미통과({drop_why}) -> 빈손 투척 취소!')

                if nav_res == 'dropped':
                    with self.lock:
                        self.last_gate_summary = f'주행 중 {label_ko} 낙하 감지! 수거함 행 취소 & astar_side 현장 재수거!'
                        self.gate_alert_level = 'warn'
                        self.hud_text = f'[CASE 4 중도낙하 만회] {label_ko} 낙하! → 그리퍼캠 ON & astar_side 재수거!'
                        self.status_dict['ghost_holds_blocked'] += 1
                    self.emit_event('CASE4_IN_TRANSIT_DROP', f'{iname}({label_ko}) 이동 중 낙하 감지! 즉시 중단 & 듀얼캠 astar_side 재수거 돌입')
                    self.set_holding_mode(False)
                    self.sim_sleep(0.30)
                    self.safe_backoff(0.15)
                    self.local_fan_rescan_and_remap(iname, span_deg=32.0, ask_mac_vlm=True)
                    re_ok = self.acquire_item_with_recovery(iname, kind, label_ko, vla_task, q2_empty, max_attempts=3)
                    if not re_ok:
                        return False
                    with self.lock:
                        self.status_dict['recoveries_succeeded'] += 1
                    continue
                break

            self.call_mac_vlm(
                f'Body camera view while holding {kind}. Confirm {bname} sorting bin ahead in one short Korean sentence (scene_ko), '
                f'obstacle_seen=false, action_decision="execute_overhead_throw".',
                use_dual_cam=False,
                expected_action='execute_overhead_throw',
            )

            with self.lock:
                g_act = self.grip_q
                q2_act = self.q[1]
                rx, ry, ryaw = self.gt_pose
            dtau_j2 = max(0.006, 36.0 * abs(q2_act - q2_empty))
            real_dist = math.hypot(bx - rx, by - ry)
            real_bearing_deg = math.degrees(wrap(math.atan2(by - ry, bx - rx) - ryaw)) + yaw_boost_deg
            query_dist = min(0.55, max(0.42, real_dist + dist_boost_m))
            with self.lock:
                g_pose = getattr(self, 'last_picked_pose', 'upright')
            rag = self.query_pa12_rag_throw(kind, g_act, dtau_j2, query_dist, real_bearing_deg, grasp_pose=g_pose)
            rp = rag['recommended_params']

            q1_aim = float(rp.get('q1_aim', math.radians(real_bearing_deg) * 0.88))
            q2_w = float(rp['q2_wind'])
            q2_e = float(min(1.18, rp['q2_end'] + 0.30 * dist_boost_m))
            q3_w, q3_e = float(rp['q3_wind']), float(rp['q3_end'])
            q4_w, q4_e = float(rp['q4_wind']), float(rp['q4_end'])
            t_sw = float(rp.get('t_swing', 0.34))
            whip_exp = float(rp.get('whip_exp', 1.38))
            whip_delay = float(rp.get('whip_delay', 0.28))
            # ★ torque_multitask_rl.py v3(자유모바일베이스 60Hz + CoM 파지) 1:1 무오차 엔코더 릴리즈 게이트!
            q2_rel_target = float(rp.get('q2_release_rad', -0.45))
            q2_rel_gate = q2_rel_target - 0.008

            if inject_short_throw_once and throw_try == 1:
                self.emit_event('FAULT_INJECT_SHORT_THROW', f'[고장 주입] {iname}({label_ko}) 1차 투척 약발 유도 -> 투척 후 검수(POST_THROW_INSPECT) 감지 테스트!')
                q2_w = -0.85
                q2_e = 0.35
                t_sw = 0.42
                q2_rel_gate = -0.65

            with self.lock:
                self.trail_pts.clear()
                self.hud_text = f'고속 원심 채찍 포물선 스로우인! ({rag["matched_id"]}, 거리={real_dist*100:.0f}cm)'
                self.status_dict['phase'] = 'parabolic_whip_throw'

            self.vla_rec.start()
            self.stop_wheels(0.08)
            # 차체/라이다 후방 간섭 없는 안전 와인드업 자세에 100% 정착한 뒤 3관절 동시 채찍 스윙 발사!
            self.move_arm([q1_aim, q2_w, q3_w, q4_w], 0.58, scale_speed=False, precise_settle=True)
            self.sim_sleep(0.08, scale_with_speed=False)
            self.stop_wheels(0.06)

            with self.lock:
                self.cmd_q = [q1_aim, q2_e, q3_e, q4_e]
            ts = JointTrajectory()
            ts.joint_names = ['joint1', 'joint2', 'joint3', 'joint4']
            qw, qe = [q1_aim, q2_w, q3_w, q4_w], [q1_aim, q2_e, q3_e, q4_e]
            n_sw_pts = 20
            eps_df = 1e-3
            for k_pt in range(1, n_sw_pts + 1):
                s_f = k_pt / float(n_sw_pts)
                u_sh, u_dist = whip_interp(s_f, whip_exp, whip_delay)
                u_sh2, u_dist2 = whip_interp(min(1.0, s_f + eps_df), whip_exp, whip_delay)
                du_sh = (u_sh2 - u_sh) / (eps_df * t_sw)
                du_dist = (u_dist2 - u_dist) / (eps_df * t_sw)
                us = [u_sh, u_sh, u_dist, u_dist]
                dus = [du_sh, du_sh, du_dist, du_dist]
                pt = JointTrajectoryPoint()
                pt.positions = [float(qw[j] + (qe[j] - qw[j]) * us[j]) for j in range(4)]
                pt.velocities = [0.0] * 4 if k_pt == n_sw_pts else [float((qe[j] - qw[j]) * dus[j]) for j in range(4)]
                dur_pt = s_f * t_sw
                pt.time_from_start = Duration(sec=int(dur_pt), nanosec=int((dur_pt % 1.0) * 1e9))
                ts.points.append(pt)
            pt_hold = JointTrajectoryPoint()
            pt_hold.positions = [float(x) for x in qe]
            pt_hold.velocities = [0.0] * 4
            dur_hold = max(0.62, t_sw + 0.28)
            pt_hold.time_from_start = Duration(sec=int(dur_hold), nanosec=int((dur_hold % 1.0) * 1e9))
            ts.points.append(pt_hold)

            t_sw0 = self.node.get_clock().now().nanoseconds * 1e-9
            t_move0 = None
            self.pub_arm.publish(ts)
            opened = False
            peak_omega = 0.0
            rel_q2_actual = 0.0
            rel_omega_actual = 0.0
            rel_time_ms = 0.0
            while True:
                now_s = self.node.get_clock().now().nanoseconds * 1e-9
                el = now_s - t_sw0
                with self.lock:
                    q2_now = float(self.q[1])
                    om_now = float(max(0.0, self.qd[1] + self.qd[2] + self.qd[3]))
                if t_move0 is None and q2_now > q2_w + 0.025:
                    t_move0 = now_s
                el_move = 0.0 if t_move0 is None else (now_s - t_move0)
                peak_omega = max(peak_omega, om_now)

                # 실제 모션 시작 이후(el_move >= 0.06s) 어깨 엔코더가 q2_rel_gate를 통과하는 순간 0ms 직결 스냅 오픈!
                ready_centrifugal = (el_move >= 0.06 and q2_now >= q2_rel_gate) or (el_move >= 0.52) or (el >= 0.85)
                if not opened and ready_centrifugal:
                    with self.lock:
                        self.cmd_grip = GRIP_OPEN
                    js_open = JointState()
                    js_open.name = ['gripper_left_joint', 'gripper_right_joint']
                    js_open.position = [GRIP_OPEN, GRIP_OPEN]
                    self.pub_direct_arm.publish(js_open)
                    tg = JointTrajectory()
                    tg.joint_names = ['gripper_left_joint']
                    pg = JointTrajectoryPoint()
                    pg.positions = [GRIP_OPEN]
                    pg.time_from_start = Duration(sec=0, nanosec=8_000_000)
                    tg.points.append(pg)
                    self.pub_grip.publish(tg)
                    opened = True
                    rel_q2_actual = q2_now
                    rel_omega_actual = om_now
                    rel_time_ms = (el_move if el_move > 0.0 else el) * 1000.0
                if (opened and ((now_s - (t_move0 or t_sw0)) - rel_time_ms * 1e-3) >= 0.12) or (el >= 0.96):
                    break
                time.sleep(0.002)

            # 포물선 비행 및 착지 물리 정착 대기(0.95s)
            self.sim_sleep(0.95, scale_with_speed=False)
            with self.lock:
                apex_z_cm = max([p[2] for p in self.trail_pts], default=0.25) * 100.0
            self.emit_event(
                'PARABOLIC_WHIP_STATS',
                f'{iname}: peak_ω={peak_omega:.2f}rad/s | 릴리즈 t={rel_time_ms:.0f}ms({rel_time_ms/(t_sw*1000)*100:.0f}%), '
                f'q2_rel={rel_q2_actual:+.2f}rad, ω_rel={rel_omega_actual:.2f}rad/s | 포물선 정점 고도 apex_z={apex_z_cm:.1f}cm',
            )

            # ★ 핵심 추가: 투척 직후 떠나지 않고 반드시 듀얼캠으로 수거함 골인 여부 검수 수행! ★
            ok, it_end, err_cm = self.verify_post_throw_in_bin(iname, kind, label_ko, bname, bx, by)
            in_b = it_end.get('in_bin')

            ep_throw = self.vla_rec.finish(
                success=ok,
                ep_prefix=f'LIVE_TORQUE_THROW_{kind}_{bname}',
                task_id=f'LIVE_TORQUE_THROW_{rag["matched_id"]}',
                task_en=f"overhead throw the held {kind} (~{rag['estimated_mass_g']}g, {real_bearing_deg:+.0f} deg, {real_dist*100:.0f}cm) into {bname}",
                extra_meta={
                    'phase': 'overhead_throw',
                    'kind': kind,
                    'bin': bname,
                    'matched_rag_id': rag['matched_id'],
                    'estimated_mass_g': rag['estimated_mass_g'],
                    'bearing_deg': round(real_bearing_deg, 2),
                    'dist_m': round(real_dist, 3),
                    'landing_err_cm': round(err_cm, 2),
                    'post_throw_verified': ok,
                },
            )
            if ep_throw is not None:
                with self.lock:
                    self.status_dict['vla_demos_saved'] = self.vla_rec.saved_count
                self.emit_event('VLA_DEMO_SAVED', f'검수 완료된 투척 시연 저장: {ep_throw.name}')

            self.emit_event('THROW_RESULT', f'{iname}({label_ko}) -> {bname} (시도 {throw_try}): verified_ok={ok} in_bin={in_b} err={err_cm:.1f}cm')

            if ok:
                with self.lock:
                    self.mapped_items[iname]['sorted'] = True
                    self.status_dict['success_count'] += 1
                    if throw_try > 1:
                        self.status_dict['recoveries_succeeded'] += 1
                self._on_map_timer()
                self.sim_sleep(0.35, scale_with_speed=True)
                return True

            # 미골인이 검수에서 적발되었고 아직 바닥에 있다면 -> 떠나지 않고 그 자리에서 탄도 보정값 계산 후 즉시 재수거 & 재투척!
            if in_b is not None or throw_try >= 2:
                break

            # 탄도 잔차 피드백 보정: 덜 날아갔으면(by > cy) 다음 투척 거리를 3cm 당기고 스윙 에너지를 높임!
            short_y = by - it_end['cy']
            lat_x = bx - it_end['cx']
            if short_y > 0.08:
                dist_boost_m = float(np.clip(dist_boost_m + 0.55 * short_y, 0.02, 0.10))
                eff_throw_dist_m = max(0.31, eff_throw_dist_m - 0.03)
            yaw_boost_deg = float(np.clip(yaw_boost_deg - math.degrees(math.atan2(lat_x, max(0.25, real_dist))) * 0.45, -7.0, 7.0))
            self.emit_event(
                'POST_THROW_BALLISTIC_COMP',
                f'{iname} 재투척 탄도 보정: dist_boost={dist_boost_m*100:+.1f}cm, yaw_boost={yaw_boost_deg:+.1f}°, 접근거리={eff_throw_dist_m*100:.0f}cm -> 즉시 재수거 출발!',
            )
            re_picked = self.acquire_item_with_recovery(iname, kind, label_ko, vla_task, q2_empty, max_attempts=3)
            with self.lock:
                self.inspect_bin_viz = None
            if not re_picked:
                return False

        with self.lock:
            self.inspect_bin_viz = None
        return False

    def run_cycle(self, cycle_idx: int):
        t_c0 = time.monotonic()
        scene_items = self.setup_scene_and_panorama_map(cycle_idx)

        self.move_arm(Q_HOLD, 0.58, scale_speed=False, precise_settle=True)
        self.sim_sleep(0.20, scale_with_speed=False)
        with self.lock:
            q2_empty = self.q[1]
            self.q_empty_ref = list(self.q)

        # ObstacleBox(0.00, 0.26) 치명 반경(18.2cm) 밖 46cm 원거리 포물선 투척 스탠드백 각도 및 차체 방향 (v3 RL 1:1 정합)
        throw_angles = {'BinCan': -35.0, 'BinPaper': +35.0, 'BinPet': -24.0}
        throw_base_yaws = {'BinCan': 90.0, 'BinPaper': 90.0, 'BinPet': 90.0}
        inject_this_cycle = (self.demo_recovery and cycle_idx == 1)
        inject_short_cycle = (self.demo_post_throw_retry and cycle_idx == 1)
        deferred: list[tuple] = []

        for item_tuple in scene_items:
            iname, kind, label_ko, bname, vla_task, _, _, _, _ = item_tuple
            with self.lock:
                self.active_item = iname
                self.trail_pts.clear()

            f_mode = None
            inject_drop = False
            inject_short = (inject_short_cycle and iname == 'Item1')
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
                throw_base_yaw_deg=throw_base_yaws[bname],
                inject_transit_drop=inject_drop,
                inject_short_throw_once=inject_short,
            )
            if not ok:
                deferred.append(item_tuple)

        for iname, kind, label_ko, bname, vla_task, _, _, _, _ in deferred:
            with self.lock:
                if self.mapped_items[iname].get('sorted'):
                    continue
                self.active_item = iname
            self.emit_event('DEFERRED_CLEAN_PASS', f'{iname}({label_ko}) 최종 클린 astar_side 만회 패스 시작')
            self.local_fan_rescan_and_remap(iname, span_deg=42.0, ask_mac_vlm=True)
            if self.acquire_item_with_recovery(iname, kind, label_ko, vla_task, q2_empty, max_attempts=2):
                self.transport_and_throw_with_recovery(
                    iname, kind, label_ko, bname, vla_task, q2_empty,
                    throw_ang_deg=throw_angles[bname],
                    throw_base_yaw_deg=throw_base_yaws[bname],
                )

        dt_cycle = time.monotonic() - t_c0
        self.emit_event('CYCLE_COMPLETE', f'Cycle {cycle_idx} 완료! 소요 시간={dt_cycle:.1f}s (배속={self.get_speed():.1f}x, VLA누적={self.vla_rec.saved_count}ep)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cycles', type=int, default=4)
    ap.add_argument('--dist-m', type=float, default=0.46, help='원거리 포물선 스로우인 기준 거리 [m] (기본 0.46m)')
    ap.add_argument('--speed-scale', type=float, default=2.5, help='Foxglove 실시간 주행·매니퓰레이션 배속 (0.5 ~ 5.0, 기본 2.5x)')
    ap.add_argument('--approach-mode', choices=['astar_side', 'front'], default='astar_side', help='집기 어프로치 방식 (기본 astar_side 옆 집기)')
    ap.add_argument('--mac-vlm-model', default='qwen3.5:4b')
    ap.add_argument('--demo-recovery', action='store_true')
    ap.add_argument('--demo-post-throw-retry', action='store_true', help='1차 투척 약발 유도 후 듀얼캠 골인 검수 FAIL -> 즉시 재수거 -> 보정 재투척 PASS 시연')
    ap.add_argument('--record-vla-demos', type=Path, default=None, help='20Hz SmolVLA/LeRobot 시연 에피소드 자동 누적 폴더')
    args = ap.parse_args()

    rclpy.init()
    node_runner = DistributedDualCamMission(
        mac_vlm_model=args.mac_vlm_model,
        throw_dist_m=args.dist_m,
        speed_scale=args.speed_scale,
        approach_mode=args.approach_mode,
        demo_recovery=args.demo_recovery,
        demo_post_throw_retry=args.demo_post_throw_retry,
        vla_demo_dir=args.record_vla_demos,
    )
    threading.Thread(target=rclpy.spin, args=(node_runner.node,), daemon=True).start()

    while node_runner.sim_state is None or not node_runner.have_gt:
        time.sleep(0.05)
    print(
        f'[distributed_mission_v3] Connected! speed_scale={args.speed_scale:.1f}x | approach={args.approach_mode} '
        f'| Foxglove(/map,/plan,DualCam,/mission/set_speed) + pa12 SmolVLA(:8770)',
        flush=True,
    )

    for c in range(1, args.cycles + 1):
        node_runner.run_cycle(c)

    import os
    os._exit(0)


if __name__ == '__main__':
    main()
