#!/usr/bin/env python3
"""Direct, unguarded ROS 2 session backend for autonomous AI control.

Exposes raw sensors (RGB-D, LiDAR, joints, TF, AprilTags) and direct primitives
(drive, rotate, navigate_to, move_arm, move_joints, set_gripper, measure_pixel, stop).
Physical and collision safety remain enforced by ros2_control joint limits and Nav2 collision_monitor.
"""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

os.environ.setdefault('ROS_DOMAIN_ID', '82')
os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')
os.environ.setdefault('RCUTILS_LOGGING_USE_STDOUT', '0')

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration as BuiltinDuration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
try:
    from nav2_msgs.action import NavigateToPose
except ImportError:
    NavigateToPose = None
try:
    from isaac_ros_apriltag_interfaces.msg import AprilTagDetectionArray
except ImportError:
    AprilTagDetectionArray = None
try:
    from factrio_interfaces.msg import TrashTarget, TrashTargets
except ImportError:
    TrashTarget = TrashTargets = None
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rcl_interfaces.msg import Log as RosLog
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import Bool as RosBool, String as RosString
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

BASE_FRAME = 'base_footprint'
ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4']
GRIPPER_JOINT = 'gripper_left_joint'

BASE_X = -0.080
SHOULDER_Z = 0.1775
UPPER_X = 0.024
UPPER_Z = 0.128
FORE = 0.124
HAND = 0.126
UPPER = math.hypot(UPPER_X, UPPER_Z)
OFFSET = math.atan2(UPPER_X, UPPER_Z)
JOINT_LOWER = [-3.1416, -1.79, -0.94, -1.79]
JOINT_UPPER = [2.82, 1.57, 1.38, 2.04]

CAMERAS = {
    'pi': ('/pi_camera/image_raw', '/pi_camera/camera_info',
           '/pi_camera/depth/image_raw', '/pi_camera/depth/camera_info'),
    'wrist': ('/camera/color/image_raw', '/camera/color/camera_info',
              '/camera/aligned_depth_to_color/image_raw', '/camera/aligned_depth_to_color/camera_info'),
}
TAG_KINDS = {30: 'can', 31: 'pet', 32: 'paper'}


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_of_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def tf_to_matrix(tf) -> np.ndarray:
    t = tf.transform.translation
    q = tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4, dtype=float)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    m[0, 3], m[1, 3], m[2, 3] = t.x, t.y, t.z
    return m


def arm_link_points(q):
    j1, j2, j3, j4 = q
    a1 = j2 - math.pi / 2.0 + OFFSET
    a2 = j2 + j3
    a3 = j2 + j3 + j4
    c1, s1 = math.cos(j1), math.sin(j1)
    r_el = UPPER * math.cos(a1)
    z_el = SHOULDER_Z - UPPER * math.sin(a1)
    r_wr = r_el + FORE * math.cos(a2)
    z_wr = z_el - FORE * math.sin(a2)
    r_mid = r_wr + 0.5 * HAND * math.cos(a3)
    z_mid = z_wr - 0.5 * HAND * math.sin(a3)
    r_tip = r_wr + HAND * math.cos(a3)
    z_tip = z_wr - HAND * math.sin(a3)
    return {
        'elbow': (BASE_X + r_el * c1, r_el * s1, z_el),
        'wrist': (BASE_X + r_wr * c1, r_wr * s1, z_wr),
        'hand_mid': (BASE_X + r_mid * c1, r_mid * s1, z_mid),
        'ee': (BASE_X + r_tip * c1, r_tip * s1, z_tip),
    }


def arm_self_collision(q):
    """Reject poses where elbow, wrist/D435 camera, or hand enter the Waffle chassis, LiDAR tower, or floor."""
    pts = arm_link_points(q)
    for name, (px, py, pz) in pts.items():
        z_floor = 0.020 if name == 'ee' else 0.028
        if pz < z_floor:
            return f'{name} floor collision (z={pz:.3f}m < {z_floor:.3f}m)'
        # LDS-03 LiDAR tower keep-out (centered at x=-0.021, top z~0.155m)
        if -0.11 <= px <= 0.075 and abs(py) <= 0.095 and pz < 0.175:
            return f'{name} LiDAR self-collision (x={px:.3f}, y={py:.3f}, z={pz:.3f})'
        # TurtleBot3 Waffle chassis deck keep-out (front edge x~0.140m, top plate z~0.110m)
        z_deck = 0.135 if name in ('wrist', 'elbow') else 0.125
        if -0.24 <= px <= 0.142 and abs(py) <= 0.165 and pz < z_deck:
            return f'{name} chassis self-collision (x={px:.3f}, y={py:.3f}, z={pz:.3f})'
    return None


def arm_fk(q):
    j1, j2, j3, j4 = q
    a1 = j2 - math.pi / 2.0 + OFFSET
    a2 = j2 + j3
    a3 = j2 + j3 + j4
    r = UPPER * math.cos(a1) + FORE * math.cos(a2) + HAND * math.cos(a3)
    z = SHOULDER_Z - (UPPER * math.sin(a1) + FORE * math.sin(a2) + HAND * math.sin(a3))
    return {
        'x': round(BASE_X + r * math.cos(j1), 4),
        'y': round(r * math.sin(j1), 4),
        'z': round(z, 4),
        'yaw': round(j1, 4),
        'pitch': round(a3, 4),
    }


def arm_jacobian_rz(q):
    """Exact 2x3 planar Jacobian d(r, z)/d(q2, q3, q4) matching arm_fk, plus (r, z)."""
    _, j2, j3, j4 = q
    a1 = j2 - math.pi / 2.0 + OFFSET
    a2 = j2 + j3
    a3 = j2 + j3 + j4
    s1, c1 = math.sin(a1), math.cos(a1)
    s2, c2 = math.sin(a2), math.cos(a2)
    s3, c3 = math.sin(a3), math.cos(a3)
    r = UPPER * c1 + FORE * c2 + HAND * c3
    z = SHOULDER_Z - (UPPER * s1 + FORE * s2 + HAND * s3)
    jr2 = -(UPPER * s1 + FORE * s2 + HAND * s3)
    jr3 = -(FORE * s2 + HAND * s3)
    jr4 = -(HAND * s3)
    jz2 = -(UPPER * c1 + FORE * c2 + HAND * c3)
    jz3 = -(FORE * c2 + HAND * c3)
    jz4 = -(HAND * c3)
    return (jr2, jr3, jr4), (jz2, jz3, jz4), r, z


def arm_ik(x: float, y: float, z: float, pitch: float, check_collision: bool = True):
    r = math.hypot(x - BASE_X, y)
    wr = r - HAND * math.cos(pitch)
    wz = z - SHOULDER_Z + HAND * math.sin(pitch)
    c = (wr * wr + wz * wz - UPPER * UPPER - FORE * FORE) / (2.0 * UPPER * FORE)
    if abs(c) > 1.0:
        return None
    bend = math.acos(c)
    upper = math.atan2(-wz, wr) - math.atan2(FORE * math.sin(bend), UPPER + FORE * math.cos(bend))
    q = [
        math.atan2(y, x - BASE_X),
        upper + math.pi / 2.0 - OFFSET,
        upper + bend - (upper + math.pi / 2.0 - OFFSET),
        pitch - upper - bend,
    ]
    for i in range(4):
        if not (JOINT_LOWER[i] <= q[i] <= JOINT_UPPER[i]):
            return None
    if check_collision and arm_self_collision(q) is not None:
        return None
    return q


# Measured XM430 P-control gravity compliance [rad/(N*m)] from factrio_manipulation/config/jog.yaml
# Gives <0.5 mm residual EE error across workspace (look..flat) with Wrist-D435 mounted on link5.
K_SAG_RAD_PER_NM = (0.0, 0.0280, 0.0478, 0.0330)


def compensate_gravity_sag(q_desired, payload_kg: float = 0.0):
    """Pre-compensate XM430 P-control gravity droop on pitch joints (exact port of arm_fk.hpp)."""
    q1, q2, q3, q4 = [float(v) for v in q_desired]
    q23 = q2 + q3
    q234 = q2 + q3 + q4
    g = 9.81
    m3, m4, m5 = 0.13851, 0.13275, 0.271386
    r_j3 = 0.024 * math.cos(q2) + 0.128 * math.sin(q2)
    r_j4 = r_j3 + 0.124 * math.cos(q23)
    r_ee = r_j4 + 0.126 * math.cos(q234)
    r_c3 = 0.01031 * math.cos(q2) + 0.10170 * math.sin(q2)
    r_c4 = r_j3 + 0.09091 * math.cos(q23) + 0.00022 * math.sin(q23)
    r_c5 = r_j4 + 0.050279 * math.cos(q234) + 0.025440 * math.sin(q234)
    tau = (
        0.0,
        g * (m3 * r_c3 + m4 * r_c4 + m5 * r_c5 + payload_kg * r_ee),
        g * (m4 * (r_c4 - r_j3) + m5 * (r_c5 - r_j3) + payload_kg * (r_ee - r_j3)),
        g * (m5 * (r_c5 - r_j4) + payload_kg * (r_ee - r_j4)),
    )
    q_cmd = [q1, q2, q3, q4]
    for j in range(1, 4):
        q_cmd[j] = max(JOINT_LOWER[j], min(JOINT_UPPER[j], q_cmd[j] - K_SAG_RAD_PER_NM[j] * tau[j]))
    return q_cmd


def solve_arm_auto_pitch(x: float, y: float, z: float, pitch=None):
    if pitch is not None:
        p0 = float(pitch)
        q = arm_ik(x, y, z, p0)
        if q is not None:
            return q, p0
        # Fallback: search nearby collision-free pitches within +-1.20 rad of requested pitch
        for step in range(1, 25):
            for sign in (1, -1):
                p = round(p0 + sign * step * 0.05, 3)
                if -0.5 <= p <= 1.45:
                    q = arm_ik(x, y, z, p)
                    if q is not None:
                        return q, p
        return None, None
    preferred = 0.85 if z < 0.12 else 0.15
    candidates = sorted(
        [round(preferred + d * 0.05, 3) for d in range(-30, 31) if -0.5 <= preferred + d * 0.05 <= 1.45],
        key=lambda p: abs(p - preferred),
    )
    for p in candidates:
        q = arm_ik(x, y, z, p)
        if q is not None:
            return q, p
    return None, None


def decode_rgb(msg: Image) -> np.ndarray:
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc == 'rgb8':
        return np.ascontiguousarray(arr.reshape(msg.height, msg.width, 3))
    if enc == 'bgr8':
        return np.ascontiguousarray(arr.reshape(msg.height, msg.width, 3)[:, :, ::-1])
    if enc == 'rgba8':
        return np.ascontiguousarray(arr.reshape(msg.height, msg.width, 4)[:, :, :3])
    if enc == 'bgra8':
        return np.ascontiguousarray(arr.reshape(msg.height, msg.width, 4)[:, :, 2::-1])
    raise RuntimeError(f'unsupported rgb encoding {msg.encoding}')


def colorize_depth_b64(dep_msg: Image, width: int = 384, height: int = 288, d_min: float = 0.15, d_max: float = 0.90) -> str:
    """Render aligned wrist depth (meters) as a TURBO colormap JPEG (black=invalid/no-depth) for AI 3D pose reasoning."""
    dm = decode_depth_m(dep_msg)
    valid = np.isfinite(dm) & (dm > 0.05) & (dm < 3.0)
    norm = np.clip((dm - d_min) / max(1e-3, d_max - d_min), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    cm = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    cm[~valid] = (0, 0, 0)
    small = cv2.resize(cm, (width, height), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(small, (0, 0), (width, 18), (0, 0, 0), -1)
    cv2.putText(small, f'Depth {d_min:.2f}m(blue)->{d_max:.2f}m(red) | black=no depth', (6, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 240, 245), 1, cv2.LINE_AA)
    return encode_jpeg_b64(small, quality=75)


def decode_depth_m(msg: Image) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc in ('16uc1', 'mono16'):
        return np.ascontiguousarray(np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)).astype(np.float32) * 0.001
    if enc == '32fc1':
        return np.ascontiguousarray(np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width))
    raise RuntimeError(f'unsupported depth encoding {msg.encoding}')


def encode_jpeg_b64(rgb: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode('.jpg', np.ascontiguousarray(rgb[:, :, ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError('jpeg encode failed')
    return base64.b64encode(buf.tobytes()).decode('ascii')


def encode_depth_gray_b64(depth_m: np.ndarray, quality: int = 75) -> str:
    small = cv2.resize(depth_m, (224, 168), interpolation=cv2.INTER_NEAREST)
    valid = np.isfinite(small) & (small >= 0.10) & (small <= 2.2)
    gray = np.zeros(small.shape, dtype=np.uint8)
    if np.any(valid):
        # Clean monotonic high-contrast grayscale: close (0.15m) -> 255 (white), far (1.35m) -> 32 (dark gray), invalid -> 0 (black)
        clipped = np.clip((small[valid] - 0.15) / (1.35 - 0.15), 0.0, 1.0)
        gray[valid] = np.round(32.0 + (1.0 - clipped) * 223.0).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', gray, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError('depth jpeg encode failed')
    return base64.b64encode(buf.tobytes()).decode('ascii')


_TAG_DETECTOR = None
_PUPIL_DETECTOR = None
_PUPIL_TRIED = False


def _get_pupil_detector():
    global _PUPIL_DETECTOR, _PUPIL_TRIED
    if _PUPIL_TRIED:
        return _PUPIL_DETECTOR
    _PUPIL_TRIED = True
    try:
        from pupil_apriltags import Detector
        _PUPIL_DETECTOR = Detector(
            families='tag36h11',
            nthreads=2,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
        )
    except Exception:
        _PUPIL_DETECTOR = None
    return _PUPIL_DETECTOR


def _get_tag_detector():
    global _TAG_DETECTOR
    if _TAG_DETECTOR is not None:
        return _TAG_DETECTOR
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
    if hasattr(aruco, 'ArucoDetector'):
        params = aruco.DetectorParameters()
        params.minMarkerPerimeterRate = 0.015
        params.polygonalApproxAccuracyRate = 0.05
        if hasattr(aruco, 'CORNER_REFINE_SUBPIX'):
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        detector = aruco.ArucoDetector(dictionary, params)
        _TAG_DETECTOR = (detector, dictionary, params, lambda gray: detector.detectMarkers(gray)[:2])
    else:
        params = aruco.DetectorParameters_create()
        params.minMarkerPerimeterRate = 0.015
        params.polygonalApproxAccuracyRate = 0.05
        if hasattr(aruco, 'CORNER_REFINE_SUBPIX'):
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        _TAG_DETECTOR = (None, dictionary, params, lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)[:2])
    return _TAG_DETECTOR


def detect_tags(rgb: np.ndarray, info_msg=None, tag_size: float = 0.060):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pupil = _get_pupil_detector()
    if pupil is not None:
        cam_params = None
        if info_msg is not None and len(info_msg.k) >= 9 and float(info_msg.k[0]) > 1.0:
            cam_params = (float(info_msg.k[0]), float(info_msg.k[4]), float(info_msg.k[2]), float(info_msg.k[5]))
        try:
            dets = pupil.detect(
                gray,
                estimate_tag_pose=(cam_params is not None),
                camera_params=cam_params,
                tag_size=float(tag_size),
            )
            scale_used = 1.0
            if not dets:
                # Pass 2: CLAHE contrast boost + 2x upscale for small/distant/dimly-lit 60mm tags
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
                up2 = cv2.resize(clahe, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                cam2 = tuple(c * 2.0 for c in cam_params) if cam_params is not None else None
                dets = pupil.detect(
                    up2,
                    estimate_tag_pose=(cam2 is not None),
                    camera_params=cam2,
                    tag_size=float(tag_size),
                )
                scale_used = 2.0
            found = []
            for d in dets:
                tid = int(d.tag_id)
                cx, cy = float(d.center[0]) / scale_used, float(d.center[1]) / scale_used
                item = {
                    'id': tid,
                    'kind': TAG_KINDS.get(tid, 'unknown'),
                    'u': round(cx / max(1, w - 1), 4),
                    'v': round(cy / max(1, h - 1), 4),
                }
                if getattr(d, 'pose_t', None) is not None:
                    t = np.asarray(d.pose_t, dtype=float).ravel()
                    if t.size >= 3 and np.all(np.isfinite(t[:3])) and 0.05 < t[2] < 5.0:
                        item['point_camera'] = [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)]
                found.append(item)
            return found
        except Exception:
            pass
    # Fallback: OpenCV aruco with CLAHE contrast enhancement
    try:
        _, _, _, detect = _get_tag_detector()
        corners, ids = detect(gray)
        if ids is None or len(ids) == 0:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            corners, ids = detect(clahe.apply(gray))
    except Exception:
        return []
    found = []
    cam_k = None
    cam_d = np.zeros((5, 1), dtype=np.float64)
    if info_msg is not None and len(info_msg.k) >= 9 and float(info_msg.k[0]) > 1.0:
        cam_k = np.array(info_msg.k[:9], dtype=np.float64).reshape(3, 3)
        if getattr(info_msg, 'd', None):
            cam_d = np.array(info_msg.d, dtype=np.float64).reshape(-1, 1)
    half_s = float(tag_size) * 0.5
    obj_pts = np.array([
        [-half_s,  half_s, 0.0],
        [ half_s,  half_s, 0.0],
        [ half_s, -half_s, 0.0],
        [-half_s, -half_s, 0.0],
    ], dtype=np.float64)
    for quad, tid in zip(corners, np.asarray(ids if ids is not None else [], dtype=int).ravel()):
        pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
        if len(pts) != 4:
            continue
        cx, cy = pts.mean(axis=0)
        item = {
            'id': int(tid),
            'kind': TAG_KINDS.get(int(tid), 'unknown'),
            'u': round(float(cx) / (w - 1), 4),
            'v': round(float(cy) / (h - 1), 4),
        }
        if cam_k is not None:
            try:
                pnp_flag = getattr(cv2, 'SOLVEPNP_IPPE_SQUARE', cv2.SOLVEPNP_ITERATIVE)
                ok_pnp, _, tvec = cv2.solvePnP(obj_pts, pts.astype(np.float64), cam_k, cam_d, flags=pnp_flag)
                if ok_pnp and tvec is not None:
                    t = np.asarray(tvec, dtype=float).ravel()
                    if t.size >= 3 and np.all(np.isfinite(t[:3])) and 0.05 < t[2] < 5.0:
                        item['point_camera'] = [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)]
            except Exception:
                pass
        found.append(item)
    return found


def wait_future(future, timeout: float):
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    if not done.wait(max(0.0, timeout)):
        future.cancel()
        return None
    return future.result()


class FreeRobot(Node):
    def __init__(self, sim_time: bool = True):
        super().__init__('free_robot_session',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, sim_time)])
        self.group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.buf = Buffer(cache_time=Duration(seconds=15.0))
        self.tl = TransformListener(self.buf, self, spin_thread=False)

        self.cams = {c: {'rgb': None, 'rgb_rx': 0.0, 'rgb_info': None, 'depth': None, 'depth_rx': 0.0, 'depth_info': None} for c in CAMERAS}
        self.isaac_tags = {c: (None, 0.0) for c in CAMERAS}
        self.trash_registry = []
        self._next_trash_id = 1
        self.odom = None
        self.odom_wall_t = 0.0
        self.last_motion_t = 0.0
        self.scan = None
        self.joints = {}
        self.local_costmap = None
        self.local_costmap_rx = 0.0
        self.global_costmap = None
        self.global_costmap_rx = 0.0
        self.static_map = None

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        rel_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        cam_qos = sensor_qos if not sim_time else rel_qos
        self.sim_time = sim_time
        for cam, (rgb_t, rgb_i, dep_t, dep_i) in CAMERAS.items():
            self.create_subscription(Image, rgb_t, lambda m, c=cam: self._set_cam(c, 'rgb', m), cam_qos, callback_group=self.group)
            self.create_subscription(CameraInfo, rgb_i, lambda m, c=cam: self._set_cam(c, 'rgb_info', m), cam_qos, callback_group=self.group)
            self.create_subscription(Image, dep_t, lambda m, c=cam: self._set_cam(c, 'depth', m), cam_qos, callback_group=self.group)
            self.create_subscription(CameraInfo, dep_i, lambda m, c=cam: self._set_cam(c, 'depth_info', m), cam_qos, callback_group=self.group)

        self.create_subscription(Odometry, '/odom', self._on_odom, rel_qos, callback_group=self.group)
        self.create_subscription(LaserScan, '/scan', self._on_scan, sensor_qos, callback_group=self.group)
        self.create_subscription(JointState, '/joint_states', self._on_joints, rel_qos, callback_group=self.group)
        self._pi_estop_active = False
        self._pi_estop_rx = 0.0
        self.create_subscription(RosBool, '/pi_estop/active', self._on_pi_estop, rel_qos, callback_group=self.group)
        cm_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self._on_local_costmap, rel_qos, callback_group=self.group)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self._on_global_costmap, cm_qos, callback_group=self.group)
        self.create_subscription(OccupancyGrid, '/map', self._on_static_map, cm_qos, callback_group=self.group)
        if AprilTagDetectionArray is not None:
            for cam in CAMERAS:
                self.create_subscription(
                    AprilTagDetectionArray,
                    f'/apriltag/{cam}/detections',
                    lambda m, c=cam: self._on_isaac_tags(c, m),
                    sensor_qos,
                    callback_group=self.group,
                )

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        latched_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.trash_pub = self.create_publisher(TrashTargets, '/trash_search_node/targets', latched_qos) if TrashTargets is not None else None
        self.bin_pub = self.create_publisher(TrashTargets, '/mission/bin_marks', latched_qos) if TrashTargets is not None else None
        self.goal_checker_pub = self.create_publisher(RosString, '/goal_checker_selector', latched_qos)
        self.codex_log_pub = self.create_publisher(RosLog, '/astra/codex_log', 50)
        self.codex_state_pub = self.create_publisher(RosString, '/astra/codex_latest', latched_qos)
        self.marker_pub = self.create_publisher(MarkerArray, '/astra/mission_markers', latched_qos)
        self._codex_turn = 0
        self._last_codex_ai = ''
        self._last_rag = ''
        self._last_tokens = {}
        self._last_measure_map = None
        _bm = os.environ.get('ASTRA_BIN_MODE', 'place_first').strip().lower()
        self.bin_disposal_mode = _bm if _bm in ('throw_first', 'place_first', 'auto') else 'place_first'
        self.arm_client = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory', callback_group=self.group)
        self.gripper_client = ActionClient(self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory', callback_group=self.group)
        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose', callback_group=self.group) if NavigateToPose is not None else None
        self._active_nav_goal = None
        self._holding_item = False
        _rt_cand = Path(__file__).resolve().parents[4] / 'runtime'
        _mem_dir = _rt_cand if _rt_cand.parent.exists() else Path('/tmp')
        try:
            _mem_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            _mem_dir = Path('/tmp')
        self.bin_memory_path = _mem_dir / 'factrio_bin_memory.json'
        self.bin_memory: dict[int, dict] = {}
        self.item_memory_path = _mem_dir / 'factrio_item_memory.json'
        # Always start a new session with fresh item memory so old picked/stale coords never mislead the agent
        self.item_memory: dict[str, dict] = {}
        try:
            if self.item_memory_path.is_file():
                self.item_memory_path.unlink()
        except Exception:
            pass
        try:
            if self.bin_memory_path.is_file() and (time.time() - self.bin_memory_path.stat().st_mtime) <= 600.0:
                raw = json.loads(self.bin_memory_path.read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    self.bin_memory = {int(k): v for k, v in raw.items() if int(k) in TAG_KINDS}
        except Exception:
            self.bin_memory = {}
        if self.bin_memory:
            self._publish_bin_marks()
        self._publish_mission_markers()
        # 1 Hz republish so late-subscribing/reconnecting Foxglove 3D panels always receive bin & item labels
        self._marker_timer = self.create_timer(1.0, self._publish_mission_markers, callback_group=self.group)
        # ~3 Hz live D435 floor-obstacle scanner so Nav2 dynamically avoids low floor items even while driving!
        self._live_depth_timer = self.create_timer(0.35, self._live_d435_floor_scan, callback_group=self.group)
        self._publish_codex_log('session', 'Astra MCP session started — live Codex & mission telemetry ready')

    def _publish_codex_log(self, source: str, message: str, level: int = 20):
        try:
            msg = RosLog()
            msg.stamp = self.get_clock().now().to_msg()
            msg.level = int(level)
            msg.name = f'codex.{source}'
            msg.msg = str(message)[:1200]
            self.codex_log_pub.publish(msg)
        except Exception:
            pass

    def _publish_mission_markers(self):
        try:
            ma = MarkerArray()
            now = self.get_clock().now().to_msg()
            bin_colors = {
                30: (0.0, 0.96, 0.83, 0.90),   # CAN: neon cyan
                31: (0.35, 0.65, 1.0, 0.90),   # PET: electric blue
                32: (1.0, 0.82, 0.40, 0.90),   # PAPER: warm amber
            }
            mid = 1
            for tid, b in sorted(self.bin_memory.items()):
                mx, my = float(b['map_xy'][0]), float(b['map_xy'][1])
                r, g, bl, a = bin_colors.get(int(tid), (0.8, 0.8, 0.8, 0.9))
                m = Marker()
                m.header.frame_id = 'map'
                m.header.stamp = now
                m.ns = 'bins'
                m.id = mid; mid += 1
                m.type = Marker.CUBE
                m.action = Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = mx, my, 0.08
                m.pose.orientation.w = 1.0
                m.scale.x, m.scale.y, m.scale.z = 0.195, 0.14, 0.16
                m.color.r, m.color.g, m.color.b, m.color.a = r, g, bl, 0.55
                ma.markers.append(m)

                t = Marker()
                t.header.frame_id = 'map'
                t.header.stamp = now
                t.ns = 'bin_labels'
                t.id = mid; mid += 1
                t.type = Marker.TEXT_VIEW_FACING
                t.action = Marker.ADD
                t.pose.position.x, t.pose.position.y, t.pose.position.z = mx, my, 0.28
                t.pose.orientation.w = 1.0
                t.scale.z = 0.09
                t.color.r, t.color.g, t.color.b, t.color.a = r, g, bl, 1.0
                t.text = f'{TAG_KINDS.get(int(tid), "?").upper()} #{tid}'
                ma.markers.append(t)

            for kind, it in sorted(self.item_memory.items()):
                mx, my = float(it['map_xy'][0]), float(it['map_xy'][1])
                picked = it.get('status') == 'picked'
                r, g, bl, a = (0.25, 0.73, 0.31, 0.45) if picked else (0.97, 0.47, 0.73, 0.95)
                m = Marker()
                m.header.frame_id = 'map'
                m.header.stamp = now
                m.ns = 'items'
                m.id = mid; mid += 1
                m.type = Marker.SPHERE
                m.action = Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = mx, my, 0.05
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = 0.075
                m.color.r, m.color.g, m.color.b, m.color.a = r, g, bl, a
                ma.markers.append(m)

                t = Marker()
                t.header.frame_id = 'map'
                t.header.stamp = now
                t.ns = 'item_labels'
                t.id = mid; mid += 1
                t.type = Marker.TEXT_VIEW_FACING
                t.action = Marker.ADD
                t.pose.position.x, t.pose.position.y, t.pose.position.z = mx, my, 0.16
                t.pose.orientation.w = 1.0
                t.scale.z = 0.075
                t.color.r, t.color.g, t.color.b, t.color.a = r, g, bl, 1.0
                t.text = f'{kind.upper()} ({"OK" if picked else "TODO"})'
                ma.markers.append(t)

            if self._last_measure_map is not None:
                mx, my, mz = self._last_measure_map
                m = Marker()
                m.header.frame_id = 'map'
                m.header.stamp = now
                m.ns = 'measure_target'
                m.id = 999
                m.type = Marker.SPHERE
                m.action = Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = mx, my, max(0.02, mz)
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = 0.045
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.95, 0.20, 1.0
                ma.markers.append(m)

            self.marker_pub.publish(ma)
        except Exception:
            pass

    def _publish_codex_state(self, last_tool: str = '', last_ok=None, last_msg: str = '', extra: dict | None = None):
        try:
            payload = {
                'turn': self._codex_turn,
                'last_tool': last_tool,
                'last_ok': last_ok,
                'last_msg': str(last_msg)[:240],
                'holding': bool(self._holding_item),
                'bin_disposal_mode': self.bin_disposal_mode,
                'tokens': self._last_tokens,
                'latest_ai_text': self._last_codex_ai[:400],
                'known_items': {k: v.get('status') for k, v in self.item_memory.items()},
                'known_bins': sorted(int(k) for k in self.bin_memory.keys()),
            }
            if extra:
                payload.update(extra)
            s = RosString()
            s.data = json.dumps(payload, ensure_ascii=False)
            self.codex_state_pub.publish(s)
            self._publish_mission_markers()
        except Exception:
            pass

    def _set_cam(self, cam, key, msg):
        with self.lock:
            self.cams[cam][key] = msg
            if key in ('rgb', 'depth'):
                self.cams[cam][f'{key}_rx'] = time.monotonic()

    def _on_local_costmap(self, msg):
        with self.lock:
            self.local_costmap = msg
            self.local_costmap_rx = time.monotonic()

    def _on_global_costmap(self, msg):
        with self.lock:
            self.global_costmap = msg
            self.global_costmap_rx = time.monotonic()

    def _on_static_map(self, msg):
        with self.lock:
            self.static_map = msg

    def _map_xy_is_static_wall(self, wx: float, wy: float) -> bool:
        """Return True only if (wx, wy) is a permanent static arena wall/outside in /map (ignores dynamic LiDAR/trash costmap)."""
        with self.lock:
            msg = self.static_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return False
        w, h = int(msg.info.width), int(msg.info.height)
        res = float(msg.info.resolution)
        gx = int(round((wx - float(msg.info.origin.position.x)) / res))
        gy = int(round((wy - float(msg.info.origin.position.y)) / res))
        if gx < 1 or gy < 1 or gx >= w - 1 or gy >= h - 1:
            return True
        grid = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        patch = grid[gy - 1:gy + 2, gx - 1:gx + 2]
        # Static map: -1=unknown(outside), 0=free arena, 100=permanent wall
        return bool(np.all((patch < 0) | (patch >= 50)))

    def _render_costmap(self):
        with self.lock:
            msg = self.local_costmap or self.global_costmap
            source = 'local_costmap' if self.local_costmap is not None else ('global_costmap' if self.global_costmap is not None else None)
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None, None
        w, h = int(msg.info.width), int(msg.info.height)
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        grid = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        # RGB canvas: unknown(-1)=slate, free(0)=light gray, inflated(1..98)=yellow->orange, lethal(>=99)=red
        img = np.full((h, w, 3), (225, 225, 225), dtype=np.uint8)
        img[grid < 0] = (55, 60, 70)
        infl = (grid > 0) & (grid < 99)
        if np.any(infl):
            t = np.clip(grid[infl].astype(np.float32) / 98.0, 0.0, 1.0)
            img[infl, 0] = 255
            img[infl, 1] = np.round(235.0 - 155.0 * t).astype(np.uint8)
            img[infl, 2] = np.round(120.0 - 120.0 * t).astype(np.uint8)
        lethal = grid >= 99
        img[lethal] = (230, 40, 40)

        # Flip Y so +Y is up in the top-down image
        img = np.flipud(img)
        scale = max(2, int(round(240.0 / max(w, h))))
        canvas = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

        def world_to_px(wx: float, wy: float):
            gx = (wx - ox) / res
            gy = (wy - oy) / res
            px = int(round(gx * scale))
            py = int(round((h - 1 - gy) * scale))
            return px, py

        frame = msg.header.frame_id or 'odom'
        pose = self.lookup_pose(frame) or self.lookup_pose('map')
        robot_cell = None
        if pose is not None:
            rx, ry = world_to_px(pose['x'], pose['y'])
            robot_cell = [int(round((pose['x'] - ox) / res)), int(round((pose['y'] - oy) / res))]
            if 0 <= rx < canvas.shape[1] and 0 <= ry < canvas.shape[0]:
                cv2.circle(canvas, (rx, ry), max(4, scale * 2), (0, 220, 255), -1)
                hx = int(round(rx + math.cos(pose['yaw_rad']) * max(10, scale * 5)))
                hy = int(round(ry - math.sin(pose['yaw_rad']) * max(10, scale * 5)))
                cv2.arrowedLine(canvas, (rx, ry), (hx, hy), (0, 120, 255), 2, tipLength=0.35)

        if frame == 'map':
            for tid, b in self.bin_memory.items():
                if 'map_xy' in b:
                    bx, by = world_to_px(b['map_xy'][0], b['map_xy'][1])
                    if 0 <= bx < canvas.shape[1] and 0 <= by < canvas.shape[0]:
                        cv2.circle(canvas, (bx, by), max(4, scale * 2), (40, 200, 60), -1)
                        cv2.putText(canvas, str(tid), (bx + 4, by - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 110, 0), 1, cv2.LINE_AA)
            for tr in self.trash_registry:
                if tr.get('status') in ('candidate', 'approaching', 'obstacle'):
                    tx, ty = world_to_px(tr['x'], tr['y'])
                    if 0 <= tx < canvas.shape[1] and 0 <= ty < canvas.shape[0]:
                        col = (180, 70, 20) if tr.get('status') == 'obstacle' else (220, 40, 220)
                        cv2.circle(canvas, (tx, ty), max(3, scale * 2), col, -1)
                        cv2.putText(canvas, f"#{tr['id']}", (tx + 4, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

        summary = {
            'source': source,
            'frame': frame,
            'resolution_m': round(res, 4),
            'size_cells': [w, h],
            'origin_xy': [round(ox, 3), round(oy, 3)],
            'robot_cell': robot_cell,
            'lethal_cells': int(np.sum(lethal)),
            'free_pct': round(100.0 * float(np.sum(grid == 0)) / float(grid.size), 1),
            'age_s': round(max(0.0, time.monotonic() - (self.local_costmap_rx if source == 'local_costmap' else self.global_costmap_rx)), 2),
        }
        summary['stamp'] = round(time.time() - summary['age_s'], 3)
        return encode_jpeg_b64(canvas, quality=80), summary

    def _base_xy_to_map(self, bx: float, by: float):
        cur_map = self.lookup_pose('map')
        if cur_map is None:
            return None
        cyaw = cur_map['yaw_rad']
        mx = cur_map['x'] + bx * math.cos(cyaw) - by * math.sin(cyaw)
        my = cur_map['y'] + bx * math.sin(cyaw) + by * math.cos(cyaw)
        return mx, my

    def _publish_bin_marks(self):
        """Publish observed + inferred recycling bins to /mission/bin_marks for Nav2 bin_layer (real 14x19.5x16 cm boxes).

        AprilTag sits on the bin back wall, so the 19.5 cm deep bin body extends forward toward the robot
        (opposite face_yaw). We shift the box center by 0.0975 m toward the robot and set yaw_rad = face_yaw
        so TrashMarkLayer paints the exact 19.5 x 14.0 cm lethal rectangle inside the arena costmap.
        """
        if self.bin_pub is None or TrashTargets is None or TrashTarget is None:
            return
        msg = TrashTargets()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.label = 'bins'
        bin_depth_m = 0.195
        bin_width_m = 0.140
        half_depth_m = 0.5 * bin_depth_m
        for tid, b in sorted(self.bin_memory.items()):
            if 'map_xy' not in b:
                continue
            bx, by = float(b['map_xy'][0]), float(b['map_xy'][1])
            face_yaw = None
            if isinstance(b.get('approach_map'), dict) and 'yaw' in b['approach_map']:
                face_yaw = float(b['approach_map']['yaw'])
            elif isinstance(b.get('robot_xy'), (list, tuple)) and len(b['robot_xy']) >= 2:
                rx, ry = float(b['robot_xy'][0]), float(b['robot_xy'][1])
                if math.hypot(bx - rx, by - ry) > 0.05:
                    face_yaw = math.atan2(by - ry, bx - rx)
            if face_yaw is not None:
                # Shift center forward from back-wall AprilTag into the arena by half bin depth (9.75 cm)
                cx = bx - half_depth_m * math.cos(face_yaw)
                cy = by - half_depth_m * math.sin(face_yaw)
            else:
                face_yaw = 0.0
                cx, cy = bx, by
            item = TrashTarget()
            item.id = int(tid)
            item.status = 'bin'
            item.position.x = float(cx)
            item.position.y = float(cy)
            item.position.z = 0.08
            item.yaw_rad = float(face_yaw)
            item.length_m = bin_depth_m
            item.width_m = bin_width_m
            item.height_m = 0.160
            item.n_pts = 100
            msg.targets.append(item)
        self.bin_pub.publish(msg)

    def _save_bin_memory(self):
        try:
            tmp = self.bin_memory_path.with_suffix('.json.tmp')
            payload = {str(k): v for k, v in sorted(self.bin_memory.items())}
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
            tmp.replace(self.bin_memory_path)
        except Exception:
            pass
        self._publish_bin_marks()

    def _save_item_memory(self):
        try:
            tmp = self.item_memory_path.with_suffix('.json.tmp')
            payload = {str(k): v for k, v in sorted(self.item_memory.items())}
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
            tmp.replace(self.item_memory_path)
        except Exception:
            pass

    def _record_item_memory(self, label: str, mx: float, my: float, obs_dist_m: float = None, width_mm: float = None, pose_type: str = None):
        lbl = str(label or '').strip().lower()
        if lbl in ('pet_bottle', 'bottle'):
            lbl = 'pet'
        elif lbl in ('paper_pack', 'carton'):
            lbl = 'paper'
        if lbl not in ('can', 'pet', 'paper'):
            return
        entry = {
            'kind': lbl,
            'map_xy': [round(float(mx), 3), round(float(my), 3)],
            'status': 'pending',
        }
        if obs_dist_m is not None:
            entry['obs_dist_m'] = round(float(obs_dist_m), 3)
        if width_mm is not None:
            entry['width_mm'] = round(float(width_mm), 1)
        if pose_type:
            entry['pose_type'] = str(pose_type)
        self.item_memory[lbl] = entry
        self._save_item_memory()
        self._publish_mission_markers()
        self._publish_trash_targets()

    def _mark_item_picked_near_map(self, mx: float, my: float, radius: float = 0.30):
        best_k = None
        best_d = float(radius)
        for k, v in self.item_memory.items():
            if v.get('status') in ('picked', 'dropped') or 'map_xy' not in v:
                continue
            d = math.hypot(float(v['map_xy'][0]) - mx, float(v['map_xy'][1]) - my)
            if d <= best_d:
                best_d = d
                best_k = k
        if best_k is not None:
            self.item_memory[best_k]['status'] = 'picked'
            self._save_item_memory()
            self._publish_mission_markers()
            self._publish_trash_targets()

    def _known_items_summary(self):
        return {k: dict(v) for k, v in sorted(self.item_memory.items())}

    def _snap_bin_ray_to_static_map(self, rx: float, ry: float, est_x: float, est_y: float):
        """Raycast from robot (rx, ry) along AprilTag direction onto static /map arena wall.

        Because recycling bins sit flush against the arena wall in /map (project3_arena_real),
        snapping the camera tag ray onto the static /map wall eliminates far-range PnP depth
        drift (20-50 cm) and gives the exact inward wall normal for costmap box placement.
        Returns (wx, wy, wnx, wny, face_yaw) or None if static_map unavailable / no wall hit.
        """
        with self.lock:
            msg = self.static_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None
        dx, dy = est_x - rx, est_y - ry
        est_dist = math.hypot(dx, dy)
        if est_dist < 0.15:
            return None
        ux, uy = dx / est_dist, dy / est_dist
        w, h = int(msg.info.width), int(msg.info.height)
        res = float(msg.info.resolution)
        ox, oy = float(msg.info.origin.position.x), float(msg.info.origin.position.y)
        grid = np.asarray(msg.data, dtype=np.int16).reshape(h, w)

        # Raycast from 0.25 m out to min(3.2, est_dist + 0.65) m for first static wall cell (>= 65)
        max_s = min(3.2, est_dist + 0.65)
        hit = None
        s = 0.25
        while s <= max_s:
            px, py = rx + s * ux, ry + s * uy
            gx = int(round((px - ox) / res))
            gy = int(round((py - oy) / res))
            if gx < 0 or gy < 0 or gx >= w or gy >= h:
                break
            if grid[gy, gx] >= 65:
                # Only accept wall hit if within +/-0.65 m of camera estimate (or est is behind wall)
                if abs(s - est_dist) <= 0.65 or s <= est_dist:
                    hit = (px, py, gx, gy)
                break
            s += 0.015
        if hit is None:
            return None

        wx, wy, hgx, hgy = hit
        # Estimate local inward wall normal from occupied wall cells in +/-5 cell (+/-12.5 cm) patch
        x0, x1 = max(0, hgx - 5), min(w, hgx + 6)
        y0, y1 = max(0, hgy - 5), min(h, hgy + 6)
        patch = grid[y0:y1, x0:x1]
        occ_ys, occ_xs = np.where(patch >= 65)
        wnx, wny = -ux, -uy
        if occ_xs.size >= 3:
            pts = np.column_stack((occ_xs.astype(float), occ_ys.astype(float)))
            pts -= pts.mean(axis=0)
            cov = pts.T @ pts
            vals, vecs = np.linalg.eigh(cov)
            # Principal axis (largest eigenvalue) = wall tangent; normal is perpendicular
            tx, ty = float(vecs[0, 1]), float(vecs[1, 1])
            cand_nx, cand_ny = -ty, tx
            # Orient normal toward robot / free arena interior
            if (rx - wx) * cand_nx + (ry - wy) * cand_ny < 0.0:
                cand_nx, cand_ny = -cand_nx, -cand_ny
            nrm = math.hypot(cand_nx, cand_ny)
            if nrm > 1e-6:
                wnx, wny = cand_nx / nrm, cand_ny / nrm
        face_yaw = math.atan2(-wny, -wnx)
        return (wx, wy, wnx, wny, face_yaw)

    def _map_xy_is_free(self, wx: float, wy: float) -> bool | None:
        """Check whether (wx, wy) in map frame is inside valid free arena space in global_costmap."""
        with self.lock:
            msg = self.global_costmap
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None
        if (msg.header.frame_id or 'map') != 'map':
            return None
        w, h = int(msg.info.width), int(msg.info.height)
        res = float(msg.info.resolution)
        gx = int(round((wx - float(msg.info.origin.position.x)) / res))
        gy = int(round((wy - float(msg.info.origin.position.y)) / res))
        if gx < 2 or gy < 2 or gx >= w - 2 or gy >= h - 2:
            return False
        grid = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        patch = grid[gy - 2:gy + 3, gx - 2:gx + 3]
        return bool(np.any((patch >= 0) & (patch < 90)))

    def _map_xy_nav_score(self, wx: float, wy: float) -> float | None:
        """Return mean cost (< 85) if a 15x15cm patch around (wx, wy) in map is navigable; None if blocked/unknown."""
        with self.lock:
            msg = self.global_costmap
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None
        if (msg.header.frame_id or 'map') != 'map':
            return None
        w, h = int(msg.info.width), int(msg.info.height)
        res = float(msg.info.resolution)
        gx = int(round((wx - float(msg.info.origin.position.x)) / res))
        gy = int(round((wy - float(msg.info.origin.position.y)) / res))
        if gx < 2 or gy < 2 or gx >= w - 2 or gy >= h - 2:
            return None
        grid = np.asarray(msg.data, dtype=np.int16).reshape(h, w)
        patch = grid[gy - 1:gy + 2, gx - 1:gx + 2]
        if np.any((patch < 0) | (patch >= 85)):
            return None
        return float(patch.mean())

    def _infer_bins_and_approaches(self, robot_xy=None):
        obs_all = {tid: b for tid, b in self.bin_memory.items() if str(b.get('source', '')).startswith('observed') and 'map_xy' in b}
        obs_snapped = {tid: b for tid, b in obs_all.items() if b.get('source') == 'observed_map_snapped'}
        obs = obs_snapped if len(obs_snapped) >= 2 else obs_all
        # Clear stale inferred entries before re-inferring
        for tid in list(self.bin_memory.keys()):
            if self.bin_memory[tid].get('source', '').startswith('inferred'):
                del self.bin_memory[tid]
        if len(obs) == 2:
            tids = sorted(obs.keys())
            missing = next(iter({30, 31, 32} - set(tids)))
            pa, pb = obs[tids[0]]['map_xy'], obs[tids[1]]['map_xy']
            d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            # Real & sim arena adjacent bin spacing is ~0.49-0.52 m (outer pair ~0.97-1.05 m).
            # Case 1: Outer pair (>= 0.70 m) -> missing bin is ALWAYS the exact midpoint for ANY permutation!
            if 0.70 <= d <= 1.45:
                self.bin_memory[missing] = {
                    'tag_id': missing,
                    'kind': TAG_KINDS[missing],
                    'map_xy': [round(0.5 * (pa[0] + pb[0]), 3), round(0.5 * (pa[1] + pb[1]), 3)],
                    'source': f'inferred_midpoint_{tids[0]}_{tids[1]}',
                }
            # Case 2: Adjacent pair (0.25..0.70 m) -> extrapolate with step clamped to <= 0.52 m & disambiguate via arena map bounds!
            elif 0.25 <= d < 0.70:
                tx, ty = (pb[0] - pa[0]) / d, (pb[1] - pa[1]) / d
                step = min(d, 0.52)
                nx, ny = -ty, tx
                mid_x, mid_y = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
                ref = robot_xy or next((b['robot_xy'] for b in obs.values() if 'robot_xy' in b), None)
                if ref is not None and ((ref[0] - mid_x) * nx + (ref[1] - mid_y) * ny) < 0.0:
                    nx, ny = -nx, -ny
                c1 = [round(pb[0] + step * tx, 3), round(pb[1] + step * ty, 3)]
                c2 = [round(pa[0] - step * tx, 3), round(pa[1] - step * ty, 3)]
                ok1 = self._map_xy_is_free(c1[0] + 0.55 * nx, c1[1] + 0.55 * ny)
                ok2 = self._map_xy_is_free(c2[0] + 0.55 * nx, c2[1] + 0.55 * ny)
                if ok1 is True and ok2 is False:
                    self.bin_memory[missing] = {
                        'tag_id': missing, 'kind': TAG_KINDS[missing], 'map_xy': c1,
                        'source': f'inferred_map_bounds_{tids[0]}_{tids[1]}',
                    }
                elif ok2 is True and ok1 is False:
                    self.bin_memory[missing] = {
                        'tag_id': missing, 'kind': TAG_KINDS[missing], 'map_xy': c2,
                        'source': f'inferred_map_bounds_{tids[0]}_{tids[1]}',
                    }
        # Compute front staging pose (0.50 m in front of each bin, facing straight into the bin with ample turn clearance).
        # Prefer observed_map_snapped bins so an unsnapped/drifted mid-arena observation NEVER twists the bin-row normal!
        snapped_pts = [
            (tid, b['map_xy'], float(b.get('obs_dist_m', 0.5)))
            for tid, b in sorted(self.bin_memory.items())
            if b.get('source') == 'observed_map_snapped' and 'map_xy' in b
        ]
        all_pts = [(tid, b['map_xy'], float(b.get('obs_dist_m', 0.5))) for tid, b in sorted(self.bin_memory.items()) if 'map_xy' in b]
        if len(snapped_pts) >= 2:
            use_pts = snapped_pts
        else:
            good_pts = [p for p in all_pts if p[2] <= 1.80]
            use_pts = good_pts if len(good_pts) >= 2 else all_pts
        if len(use_pts) >= 2:
            best_pair = None
            best_d = -1.0
            for i in range(len(use_pts)):
                for j in range(i + 1, len(use_pts)):
                    dd = math.hypot(use_pts[j][1][0] - use_pts[i][1][0], use_pts[j][1][1] - use_pts[i][1][1])
                    if dd > best_d:
                        best_d = dd
                        best_pair = (use_pts[i][1], use_pts[j][1])
            if best_pair is not None and best_d > 0.18:
                p0, p1 = best_pair
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                tx, ty = dx / best_d, dy / best_d
                nx, ny = -ty, tx
                mid_x = sum(p[1][0] for p in use_pts) / len(use_pts)
                mid_y = sum(p[1][1] for p in use_pts) / len(use_pts)
                # Prefer the normal side that is FREE in global_costmap (toward arena interior, never into wall!)
                free_pos = self._map_xy_is_free(mid_x + 0.50 * nx, mid_y + 0.50 * ny)
                free_neg = self._map_xy_is_free(mid_x - 0.50 * nx, mid_y - 0.50 * ny)
                if free_neg is True and free_pos is False:
                    nx, ny = -nx, -ny
                elif not (free_pos is True and free_neg is False):
                    ref = robot_xy
                    if ref is None:
                        for b in obs.values():
                            if 'robot_xy' in b:
                                ref = b['robot_xy']
                                break
                    if ref is not None and ((ref[0] - mid_x) * nx + (ref[1] - mid_y) * ny) < 0.0:
                        nx, ny = -nx, -ny
                face_yaw = round(math.atan2(-ny, -nx), 3)
                for tid, b in self.bin_memory.items():
                    bx, by = b['map_xy']
                    b['approach_map'] = {
                        'x': round(bx + 0.50 * nx, 3),
                        'y': round(by + 0.50 * ny, 3),
                        'yaw': face_yaw,
                    }
        self._save_bin_memory()

    def _record_tags_to_bin_memory(self, cam: str, tags: list, dep_msg, info_msg):
        if not tags:
            return
        if not self.sim_time and not self._is_stationary(settle_s=0.40):
            return
        cur_map = self.lookup_pose('map')
        robot_xy = [round(cur_map['x'], 3), round(cur_map['y'], 3)] if cur_map is not None else None
        depth = decode_depth_m(dep_msg) if dep_msg is not None else None
        tf_map = None
        if dep_msg is not None and info_msg is not None:
            try:
                tf = self.buf.lookup_transform('map', dep_msg.header.frame_id, Time(), timeout=Duration(seconds=0.15))
                tf_map = tf_to_matrix(tf)
            except Exception:
                tf_map = None
        updated = False
        for t in tags:
            tid = int(t.get('id', -1))
            if tid not in TAG_KINDS:
                continue
            mx = my = None
            if 'point_base_footprint' in t and len(t['point_base_footprint']) >= 2:
                mp = self._base_xy_to_map(float(t['point_base_footprint'][0]), float(t['point_base_footprint'][1]))
                if mp is not None:
                    mx, my = mp
            elif depth is not None and info_msg is not None and tf_map is not None and 'u' in t and 'v' in t:
                h, w = depth.shape
                px = min(w - 1, max(0, int(round(float(t['u']) * (w - 1)))))
                py = min(h - 1, max(0, int(round(float(t['v']) * (h - 1)))))
                win = depth[max(0, py - 6):py + 7, max(0, px - 6):px + 7]
                valid = win[np.isfinite(win) & (win > 0.15) & (win < 3.5)]
                if valid.size > 0:
                    z = float(np.median(valid))
                    k = np.array(info_msg.k, dtype=float).reshape(3, 3)
                    xc = (float(t['u']) * (w - 1) - k[0, 2]) / k[0, 0] * z
                    yc = (float(t['v']) * (h - 1) - k[1, 2]) / k[1, 1] * z
                    pm = tf_map @ np.array([xc, yc, z, 1.0])
                    mx, my = float(pm[0]), float(pm[1])
            if mx is None or my is None:
                continue
            obs_dist = math.hypot(mx - robot_xy[0], my - robot_xy[1]) if robot_xy is not None else 1.5
            if obs_dist > 2.8:
                continue
            wall_snap = None
            if robot_xy is not None:
                wall_snap = self._snap_bin_ray_to_static_map(robot_xy[0], robot_xy[1], mx, my)
                if wall_snap is not None:
                    mx, my, wnx, wny, w_face_yaw = wall_snap
                    obs_dist = math.hypot(mx - robot_xy[0], my - robot_xy[1])
            elif obs_dist > 2.0:
                continue
            prev = self.bin_memory.get(tid)
            if prev is not None and prev.get('source') == 'observed_map_snapped' and wall_snap is None:
                # Never let a drifted/unsnapped mid-arena tag projection overwrite a valid wall-snapped bin coordinate
                continue
            if prev is not None and str(prev.get('source', '')).startswith('observed') and 'map_xy' in prev:
                prev_dist = float(prev.get('obs_dist_m', 1.5))
                if math.hypot(mx - prev['map_xy'][0], my - prev['map_xy'][1]) <= 0.45:
                    # Trust closer observations (< 1.0 m) much more strongly than noisy far-range (> 1.3 m) PnP
                    w_new = 0.85 if obs_dist < prev_dist - 0.20 else (0.15 if obs_dist > prev_dist + 0.30 else 0.45)
                    mx = (1.0 - w_new) * prev['map_xy'][0] + w_new * mx
                    my = (1.0 - w_new) * prev['map_xy'][1] + w_new * my
                    obs_dist = min(obs_dist, prev_dist)
            entry = {
                'tag_id': tid,
                'kind': TAG_KINDS[tid],
                'map_xy': [round(mx, 3), round(my, 3)],
                'obs_dist_m': round(obs_dist, 3),
                'source': 'observed_map_snapped' if wall_snap is not None else 'observed',
            }
            if wall_snap is not None:
                _, _, wnx, wny, w_face_yaw = wall_snap
                entry['wall_normal'] = [round(wnx, 4), round(wny, 4)]
                entry['approach_map'] = {
                    'x': round(mx + 0.50 * wnx, 3),
                    'y': round(my + 0.50 * wny, 3),
                    'yaw': round(w_face_yaw, 3),
                }
            if robot_xy is not None:
                entry['robot_xy'] = robot_xy
            self.bin_memory[tid] = entry
            updated = True
        if updated:
            self._infer_bins_and_approaches(robot_xy=robot_xy)

    def _lidar_wall_dist_along(self, ang_base: float, half_cone: float = 0.18):
        """Return median/20th-percentile LiDAR distance (in base_footprint, from origin) along ang_base to guard against hitting bin back wall."""
        with self.lock:
            s = self.scan
        if s is None:
            return None
        ranges = np.asarray(s.ranges, dtype=float)
        angles = s.angle_min + np.arange(len(ranges)) * s.angle_increment
        xb = -0.064 + ranges * np.cos(angles)
        yb = ranges * np.sin(angles)
        in_robot = (xb >= -0.195) & (xb <= 0.085) & (np.abs(yb) <= 0.150)
        ang_b = np.arctan2(yb, xb)
        d_ang = np.abs(np.arctan2(np.sin(ang_b - ang_base), np.cos(ang_b - ang_base)))
        r_b = np.hypot(xb, yb)
        valid = np.isfinite(ranges) & (ranges >= max(0.12, s.range_min)) & (ranges <= min(1.2, s.range_max)) & (~in_robot) & (d_ang <= half_cone)
        if int(valid.sum()) < 2:
            return None
        return float(np.percentile(r_b[valid], 25))

    def _compute_bin_drop_target_base(self, tid: int, live_tag_pb=None):
        """Compute exact IK-verified overhead drop target (x, y, z, pitch) in base_footprint for a bin's real position.

        Guards against hitting the back wall by capping radial reach using live LiDAR wall distance (-11 cm clearance).
        """
        cx = cy = None
        src = None
        half_depth_m = 0.105  # AprilTag sits on back wall of 19.5 cm deep bin -> shift 10.5 cm inward for safe center clearance
        if live_tag_pb is not None and len(live_tag_pb) >= 2:
            tx, ty = float(live_tag_pb[0]), float(live_tag_pb[1])
            rr = math.hypot(tx, ty)
            if rr > 0.12:
                ux, uy = tx / rr, ty / rr
                # Prefer true bin wall normal (face_yaw in base frame) so oblique approaches
                # do not shift (cx, cy) sideways by half_depth_m * sin(angle) onto the bin side wall.
                b_mem = self.bin_memory.get(tid)
                cur_m = self.lookup_pose('map')
                if (
                    isinstance(b_mem, dict)
                    and isinstance(b_mem.get('approach_map'), dict)
                    and 'yaw' in b_mem['approach_map']
                    and cur_m is not None
                ):
                    fy_base = wrap(float(b_mem['approach_map']['yaw']) - float(cur_m['yaw_rad']))
                    nx_b, ny_b = math.cos(fy_base), math.sin(fy_base)
                    if (nx_b * ux + ny_b * uy) > 0.5:
                        ux, uy = nx_b, ny_b
                cx = tx - half_depth_m * ux
                cy = ty - half_depth_m * uy
                src = 'live_apriltag'
        if cx is None and tid in self.bin_memory and 'map_xy' in self.bin_memory[tid]:
            b = self.bin_memory[tid]
            bx, by = float(b['map_xy'][0]), float(b['map_xy'][1])
            face_yaw = None
            if isinstance(b.get('approach_map'), dict) and 'yaw' in b['approach_map']:
                face_yaw = float(b['approach_map']['yaw'])
            if face_yaw is not None:
                mx = bx - half_depth_m * math.cos(face_yaw)
                my = by - half_depth_m * math.sin(face_yaw)
            else:
                mx, my = bx, by
            bp = self._map_xy_to_base(mx, my)
            if bp is not None:
                cx, cy = float(bp[0]), float(bp[1])
                src = 'known_bins_map'
        if cx is None or cy is None:
            return None
        # Live LiDAR back-wall guard: never extend EE closer than 11 cm to the physical wall along this bin's direction
        wall_guard_applied = False
        r_bin_base = math.hypot(cx, cy)
        ang_bin_base = math.atan2(cy, cx)
        wall_d = self._lidar_wall_dist_along(ang_bin_base, half_cone=0.18)
        if wall_d is not None and wall_d < 0.65:
            max_safe_base_r = max(0.16, wall_d - 0.11)
            if r_bin_base > max_safe_base_r:
                scale = max_safe_base_r / max(1e-6, r_bin_base)
                cx *= scale
                cy *= scale
                wall_guard_applied = True
        dx, dy = cx - BASE_X, cy
        r_arm = math.hypot(dx, dy)
        ang_arm = math.atan2(dy, dx)
        if r_arm < 0.14 or r_arm > 0.72 or ang_arm < -3.1416 or ang_arm > 2.82:
            return None
        # Clamp radial distance onto max-reach overhead ring while aiming at exact bin center; step back 1cm if right at IK boundary
        max_drop_r = 0.365
        base_r = min(r_arm, max_drop_r)
        for shrink in (0.0, 0.012, 0.025):
            r_drop = max(0.16, base_r - shrink)
            tx_d = BASE_X + r_drop * math.cos(ang_arm)
            ty_d = r_drop * math.sin(ang_arm)
            within_opening = (r_arm - r_drop) <= 0.035
            for cand_z, cand_p in ((0.27, -0.10), (0.28, 0.0), (0.25, 0.05)):
                q_d, p_d = solve_arm_auto_pitch(tx_d, ty_d, cand_z, cand_p)
                if q_d is not None:
                    return {
                        'x': round(tx_d, 3),
                        'y': round(ty_d, 3),
                        'z': round(cand_z, 3),
                        'pitch': round(p_d, 3),
                        'bin_center_base': [round(cx, 3), round(cy, 3)],
                        'ik_reachable': True,
                        'within_bin_opening': within_opening,
                        'wall_guard_applied': wall_guard_applied,
                        'wall_lidar_m': round(wall_d, 3) if wall_d is not None else None,
                        'source': src,
                    }
        return None

    def _known_bins_summary(self):
        out = {}
        for tid, b in sorted(self.bin_memory.items()):
            item = {k: v for k, v in b.items() if k != 'robot_xy'}
            dt = self._compute_bin_drop_target_base(tid)
            if dt is not None:
                item['drop_target_base'] = dt
            out[str(tid)] = item
        return out

    def _map_xy_to_base(self, mx: float, my: float):
        cur_map = self.lookup_pose('map')
        if cur_map is None:
            return None
        dx, dy = mx - cur_map['x'], my - cur_map['y']
        cyaw = cur_map['yaw_rad']
        bx = dx * math.cos(cyaw) + dy * math.sin(cyaw)
        by = -dx * math.sin(cyaw) + dy * math.cos(cyaw)
        return bx, by

    def _reconcile_visible_trash_with_depth(self, pts_b: np.ndarray, seen_ids: set[int]):
        """When an existing tracked trash/obstacle ID is squarely inside D435 FOV and shows bare floor twice, mark it 'gone' to clear costmap."""
        if not self.trash_registry or len(pts_b) < 20:
            return
        changed = False
        for tr in self.trash_registry:
            if tr.get('status') not in ('candidate', 'approaching', 'obstacle'):
                continue
            if tr['id'] in seen_ids:
                tr['miss_count'] = 0
                continue
            bp = self._map_xy_to_base(tr['x'], tr['y'])
            if bp is None:
                continue
            bx, by = bp
            # Only verify items squarely inside the high-confidence D435 FOV cone
            if not (0.25 <= bx <= 0.95 and abs(by) <= 0.42 * bx):
                continue
            near = np.hypot(pts_b[:, 0] - bx, pts_b[:, 1] - by) <= 0.10
            if int(near.sum()) < 8:
                continue
            near_z = pts_b[near, 2]
            floor_pts = int(np.sum(near_z <= 0.032))
            obj_pts = int(np.sum((near_z > 0.042) & (near_z < 0.24)))
            if floor_pts >= 8 and obj_pts < 5:
                tr['miss_count'] = int(tr.get('miss_count', 0)) + 1
                if tr['miss_count'] >= 2:
                    tr['status'] = 'gone'
                    changed = True
            elif obj_pts >= 8:
                tr['miss_count'] = 0
        if changed:
            self._publish_trash_targets()

    def _live_d435_floor_scan(self):
        """3 Hz background D435 depth scan while empty-handed so Nav2 TrashMarkLayer sees low floor obstacles in real time."""
        try:
            if getattr(self, '_holding_item', False):
                return
            with self.lock:
                d_msg = self.cams['wrist']['depth']
                d_rx = self.cams['wrist']['depth_rx']
                d_info = self.cams['wrist']['depth_info'] or self.cams['wrist']['rgb_info']
            if d_msg is None or d_info is None or (time.monotonic() - d_rx) > 0.6:
                return
            self._auto_scan_depth_to_costmap(d_msg, d_info, allow_moving=True)
        except Exception:
            pass

    def _auto_scan_depth_to_costmap(self, dep_msg=None, info_msg=None, allow_moving: bool = False):
        """Automatically detect floor trash/obstacles in D435 depth during observe()/scan_panorama()/driving and mark them in Nav2 TrashMarkLayer."""
        if dep_msg is None or info_msg is None:
            with self.lock:
                dep_msg = self.cams['wrist']['depth']
                info_msg = self.cams['wrist']['depth_info'] or self.cams['wrist']['rgb_info']
        if dep_msg is None or info_msg is None or len(info_msg.k) < 9:
            return 0
        if not self.sim_time and not allow_moving and not self._is_stationary(settle_s=0.40):
            return 0
        try:
            tf = self.buf.lookup_transform(BASE_FRAME, dep_msg.header.frame_id, Time(), timeout=Duration(seconds=0.10))
            tf_base = tf_to_matrix(tf)
        except Exception:
            return 0
        depth = decode_depth_m(dep_msg)
        h, w = depth.shape
        stride = 2
        roi = depth[::stride, ::stride]
        ys, xs = np.mgrid[0:h:stride, 0:w:stride]
        m = np.isfinite(roi) & (roi > 0.16) & (roi < 1.65)
        if int(m.sum()) < 25:
            return 0
        k = np.array(info_msg.k, dtype=float).reshape(3, 3)
        zv = roi[m].astype(float)
        xv = (xs[m].astype(float) - k[0, 2]) / k[0, 0] * zv
        yv = (ys[m].astype(float) - k[1, 2]) / k[1, 1] * zv
        pts_b = (tf_base @ np.vstack((xv, yv, zv, np.ones_like(zv))))[:3].T

        # Strict anti-phantom exclusion: never mark robot chassis/bumper/gripper (r < 0.30 m or chassis box) or tilted floor noise (z <= 0.048 m),
        # while allowing 360-deg side & rear depth detection during panorama/arm sweeps!
        rad_b = np.hypot(pts_b[:, 0], pts_b[:, 1])
        not_chassis = (rad_b >= 0.30) & ~((pts_b[:, 0] > -0.25) & (pts_b[:, 0] < 0.28) & (np.abs(pts_b[:, 1]) < 0.22))
        js = self.joint_summary()
        grip = js.get('gripper')
        # Skip auto-scanning while holding an object (gripper closed on item) to avoid false marks from carried item
        if grip is not None and -0.0065 < grip < 0.014:
            return 0
        ee = js.get('ee_base_footprint')
        if ee is not None:
            ee_xyz = np.array([ee['x'], ee['y'], ee['z']], dtype=float)
            not_ee = np.linalg.norm(pts_b - ee_xyz, axis=1) > 0.12
        else:
            not_ee = np.ones(len(pts_b), dtype=bool)
        # --- 1) Precompute near-field state.visible_objects (includes close grasp zone & low lying cans/packs!) ---
        not_chassis_near = ~((pts_b[:, 0] > -0.23) & (pts_b[:, 0] < 0.125) & (np.abs(pts_b[:, 1]) < 0.165))
        keep_near = (
            not_chassis_near
            & not_ee
            & (pts_b[:, 2] > 0.024)
            & (pts_b[:, 2] < 0.26)
            & (rad_b < 0.75)
        )
        obj_near = pts_b[keep_near]
        vis_objs = []
        if len(obj_near) >= 15:
            cell_n = 0.025
            xn_min, xn_max = -0.80, 0.80
            yn_min, yn_max = -0.80, 0.80
            gwn = int(math.ceil((xn_max - xn_min) / cell_n))
            ghn = int(math.ceil((yn_max - yn_min) / cell_n))
            gxn = np.clip(((obj_near[:, 0] - xn_min) / cell_n).astype(int), 0, gwn - 1)
            gyn = np.clip(((obj_near[:, 1] - yn_min) / cell_n).astype(int), 0, ghn - 1)
            grid_n = np.zeros((ghn, gwn), dtype=np.uint8)
            grid_n[gyn, gxn] = 255
            n_lbls, lbls_n, _, _ = cv2.connectedComponentsWithStats(grid_n, connectivity=8)
            pt_lbls_n = lbls_n[gyn, gxn]
            for lbl in range(1, n_lbls):
                cpts = obj_near[pt_lbls_n == lbl]
                if len(cpts) < 15:
                    continue
                lo = np.percentile(cpts, 5, axis=0)
                hi = np.percentile(cpts, 95, axis=0)
                dx = float(hi[0] - lo[0])
                dy = float(hi[1] - lo[1])
                dz = float(hi[2])
                if dx > 0.30 or dy > 0.30 or dx < 0.020 or dy < 0.020 or dz < 0.032:
                    continue
                if float(np.percentile(cpts[:, 2], 80)) < 0.035:
                    continue
                cx = float(0.5 * (lo[0] + hi[0]))
                cy = float(0.5 * (lo[1] + hi[1]))
                r_arm = math.hypot(cx - BASE_X, cy)
                if r_arm > 0.70:
                    continue
                mp = self._base_xy_to_map(cx, cy)
                if mp is not None:
                    if self._map_xy_is_static_wall(mp[0], mp[1]):
                        continue
                    if any(math.hypot(mp[0] - b['map_xy'][0], mp[1] - b['map_xy'][1]) < 0.28 for b in self.bin_memory.values() if 'map_xy' in b):
                        continue
                vis_objs.append({
                    'base_xy': [round(cx, 3), round(cy, 3)],
                    'map_xy': [round(mp[0], 3), round(mp[1], 3)] if mp is not None else None,
                    'r_arm_m': round(r_arm, 3),
                    'in_grasp_range': bool(r_arm <= 0.275),
                    'height_m': round(dz, 3),
                })
        vis_objs.sort(key=lambda o: o['r_arm_m'])
        self._last_visible_objects = vis_objs[:5]

        # --- 2) Arena-wide costmap trash/obstacle marks (excludes close chassis ring; catches flat 3.9cm paper packs too!) ---
        keep = (
            not_chassis
            & not_ee
            & (pts_b[:, 2] > 0.028)
            & (pts_b[:, 2] < 0.24)
            & (rad_b < 1.30)
        )
        obj = pts_b[keep]
        if len(obj) < 20:
            if not allow_moving:
                self._reconcile_visible_trash_with_depth(pts_b, set())
            return 0

        # 2D 4cm occupancy grid in base_footprint (360-deg front/side/rear) for fast connected-component clustering
        cell = 0.04
        x_min, x_max = -1.35, 1.35
        y_min, y_max = -1.35, 1.35
        gw = int(math.ceil((x_max - x_min) / cell))
        gh = int(math.ceil((y_max - y_min) / cell))
        gx = np.clip(((obj[:, 0] - x_min) / cell).astype(int), 0, gw - 1)
        gy = np.clip(((obj[:, 1] - y_min) / cell).astype(int), 0, gh - 1)
        grid = np.zeros((gh, gw), dtype=np.uint8)
        grid[gy, gx] = 255
        num_labels, labels, _, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)

        added = 0
        seen_ids: set[int] = set()
        pt_labels = labels[gy, gx]
        for lbl in range(1, num_labels):
            cpts = obj[pt_labels == lbl]
            if len(cpts) < 20:
                continue
            lo = np.percentile(cpts, 5, axis=0)
            hi = np.percentile(cpts, 95, axis=0)
            dx = float(hi[0] - lo[0])
            dy = float(hi[1] - lo[1])
            dz = float(hi[2])
            if dx > 0.35 or dy > 0.35 or dx < 0.022 or dy < 0.022 or dz < 0.032:
                continue
            if float(np.percentile(cpts[:, 2], 80)) < 0.035:
                continue
            cx = float(0.5 * (lo[0] + hi[0]))
            cy = float(0.5 * (lo[1] + hi[1]))
            mp = self._base_xy_to_map(cx, cy)
            if mp is None:
                continue
            # Skip permanent static arena walls in /map (do NOT reject dynamic obstacles in global_costmap!)
            if self._map_xy_is_static_wall(mp[0], mp[1]):
                continue
            # Skip known bins (already published to /mission/bin_marks)
            if any(math.hypot(mp[0] - b['map_xy'][0], mp[1] - b['map_xy'][1]) < 0.28 for b in self.bin_memory.values() if 'map_xy' in b):
                continue
            tid = self._register_trash_cluster(cx, cy, max(0.04, dx), max(0.04, dy), dz, int(len(cpts) * stride))
            if tid is not None:
                seen_ids.add(tid)
                if dx > 0.13 or dy > 0.13 or dz > 0.19:
                    for tr in self.trash_registry:
                        if tr['id'] == tid:
                            tr['status'] = 'obstacle'
                    self._publish_trash_targets()
                added += 1
        if not allow_moving:
            self._reconcile_visible_trash_with_depth(pts_b, seen_ids)
        return added

    def _publish_trash_targets(self):
        if self.trash_pub is None or TrashTargets is None or TrashTarget is None:
            return
        msg = TrashTargets()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.label = 'known_items'
        # Publish ONLY AI-verified pending known_items (max 3: can/pet/paper) to Nav2 TrashMarkLayer.
        # Raw D435 depth blobs in trash_registry accumulate 10-15 phantom noise discs across the arena floor.
        for idx, (kind, it) in enumerate(sorted(self.item_memory.items()), start=901):
            if not isinstance(it, dict) or it.get('status') in ('picked', 'dropped') or 'map_xy' not in it:
                continue
            item = TrashTarget()
            item.id = int(idx)
            item.status = 'candidate'
            item.position.x = float(it['map_xy'][0])
            item.position.y = float(it['map_xy'][1])
            item.position.z = 0.0
            item.height_m = 0.08
            item.length_m = 0.14
            item.width_m = 0.10
            item.yaw_rad = 0.0
            item.n_obs = 2
            item.n_pts = 40
            item.range_m = float(it.get('obs_dist_m', 0.8))
            item.seen_in = [f'known_item:{kind}']
            msg.targets.append(item)
        self.trash_pub.publish(msg)

    def _register_trash_cluster(self, cx: float, cy: float, depth_x: float, width_y: float, height: float, pts_n: int):
        mp = self._base_xy_to_map(cx, cy)
        if mp is None:
            return None
        mx, my = mp
        length_m = max(0.06, float(depth_x), float(width_y))
        width_m = max(0.05, min(float(depth_x), float(width_y)))
        rng = math.hypot(cx, cy)
        matched = None
        best_d = 0.28
        for t in self.trash_registry:
            if t['status'] in ('picked', 'gone'):
                continue
            d_m = math.hypot(t['x'] - mx, t['y'] - my)
            if d_m <= best_d:
                best_d = d_m
                matched = t
        if matched is not None:
            # Always snap strongly toward the newest/closer observation so moved or refined objects update immediately in costmap
            w_new = 0.90 if (rng <= matched['range_m'] + 0.08 or best_d > 0.04) else 0.70
            matched['x'] = (1.0 - w_new) * matched['x'] + w_new * mx
            matched['y'] = (1.0 - w_new) * matched['y'] + w_new * my
            matched['length_m'] = min(0.24, 0.35 * matched['length_m'] + 0.65 * length_m)
            matched['width_m'] = min(0.24, 0.35 * matched['width_m'] + 0.65 * width_m)
            matched['height_m'] = 0.35 * matched['height_m'] + 0.65 * float(height)
            matched['n_obs'] += 1
            matched['n_pts'] += int(pts_n)
            matched['range_m'] = rng
            matched['miss_count'] = 0
            if matched['status'] not in ('approaching', 'obstacle'):
                matched['status'] = 'candidate'
            tid = matched['id']
        else:
            tid = self._next_trash_id
            self._next_trash_id += 1
            self.trash_registry.append({
                'id': tid,
                'status': 'candidate',
                'x': mx,
                'y': my,
                'height_m': float(height),
                'length_m': length_m,
                'width_m': width_m,
                'n_obs': 1,
                'n_pts': int(pts_n),
                'range_m': rng,
                'miss_count': 0,
            })
        self._publish_trash_targets()
        return tid

    def _set_trash_status_near_map(self, mx: float, my: float, radius: float, status: str, revert_other_approaching: bool = False):
        changed = False
        for t in self.trash_registry:
            if t['status'] == 'picked':
                continue
            near = math.hypot(t['x'] - mx, t['y'] - my) <= radius
            if near and t['status'] != status:
                t['status'] = status
                changed = True
            elif revert_other_approaching and not near and t['status'] == 'approaching':
                t['status'] = 'candidate'
                changed = True
        if changed:
            self._publish_trash_targets()

    def _on_isaac_tags(self, cam, msg):
        with self.lock:
            self.isaac_tags[cam] = (msg, time.monotonic())

    def _get_tags(self, cam: str, rgb: np.ndarray, info_msg=None, max_age: float = 2.0):
        with self.lock:
            det_msg, det_t = self.isaac_tags.get(cam, (None, 0.0))
        if det_msg is not None and (time.monotonic() - det_t) <= max_age:
            h, w = rgb.shape[:2]
            iw = int(info_msg.width) if info_msg is not None and info_msg.width > 0 else w
            ih = int(info_msg.height) if info_msg is not None and info_msg.height > 0 else h
            frame_id = det_msg.header.frame_id or (info_msg.header.frame_id if info_msg is not None else '')
            tf_base = None
            if frame_id:
                try:
                    tf = self.buf.lookup_transform(BASE_FRAME, frame_id, Time(), timeout=Duration(seconds=0.1))
                    tf_base = tf_to_matrix(tf)
                except Exception:
                    tf_base = None
            found = []
            for det in det_msg.detections:
                tid = int(det.id)
                item = {
                    'id': tid,
                    'kind': TAG_KINDS.get(tid, 'unknown'),
                    'u': round(float(det.center.x) / max(1, iw - 1), 4),
                    'v': round(float(det.center.y) / max(1, ih - 1), 4),
                    'source': 'isaac_ros_apriltag',
                }
                pos = det.pose.pose.pose.position
                if math.isfinite(pos.x) and math.isfinite(pos.y) and math.isfinite(pos.z) and (pos.x or pos.y or pos.z):
                    p_cam = np.array([float(pos.x), float(pos.y), float(pos.z), 1.0])
                    item['point_camera'] = [round(float(c), 4) for c in p_cam[:3]]
                    if tf_base is not None:
                        pb = tf_base @ p_cam
                        item['point_base_footprint'] = [round(float(c), 4) for c in pb[:3]]
                found.append(item)
            return found
        dets = detect_tags(rgb, info_msg=info_msg, tag_size=0.060)
        if dets and info_msg is not None and info_msg.header.frame_id:
            try:
                tf = self.buf.lookup_transform(BASE_FRAME, info_msg.header.frame_id, Time(), timeout=Duration(seconds=0.1))
                tf_m = tf_to_matrix(tf)
                for item in dets:
                    if 'point_camera' in item and 'point_base_footprint' not in item:
                        pc = item['point_camera']
                        pb = tf_m @ np.array([pc[0], pc[1], pc[2], 1.0])
                        item['point_base_footprint'] = [round(float(pb[0]), 4), round(float(pb[1]), 4), round(float(pb[2]), 4)]
            except Exception:
                pass
        return dets

    def _on_odom(self, msg):
        now_m = time.monotonic()
        tw = msg.twist.twist
        moving = abs(float(tw.linear.x)) > 0.015 or abs(float(tw.angular.z)) > 0.04
        with self.lock:
            self.odom = msg
            self.odom_wall_t = now_m
            if moving:
                self.last_motion_t = now_m

    def _is_stationary(self, settle_s: float = 0.45) -> bool:
        if self.sim_time:
            return True
        with self.lock:
            dt = time.monotonic() - self.last_motion_t
        return dt >= float(settle_s)

    def _fresh_odom_pose(self, max_age: float = 0.45):
        if self.sim_time:
            return self.lookup_pose('odom')
        with self.lock:
            m = self.odom
            age = time.monotonic() - self.odom_wall_t if m is not None else 999.0
        if m is not None and age <= max_age:
            p = m.pose.pose.position
            return {'x': round(p.x, 4), 'y': round(p.y, 4), 'z': round(p.z, 4), 'yaw_rad': round(yaw_of_quat(m.pose.pose.orientation), 4)}
        return None

    def _on_scan(self, msg):
        with self.lock:
            self.scan = msg

    def _on_joints(self, msg):
        with self.lock:
            for name, pos in zip(msg.name, msg.position):
                self.joints[name] = float(pos)

    def _on_pi_estop(self, msg):
        self._pi_estop_active = bool(msg.data)
        self._pi_estop_rx = time.monotonic()

    def lookup_pose(self, parent: str, child: str = BASE_FRAME):
        try:
            tf = self.buf.lookup_transform(parent, child, Time(), timeout=Duration(seconds=0.5))
            p = tf.transform.translation
            return {'x': round(p.x, 4), 'y': round(p.y, 4), 'z': round(p.z, 4), 'yaw_rad': round(yaw_of_quat(tf.transform.rotation), 4)}
        except Exception:
            return None

    def scan_sectors(self):
        with self.lock:
            s = self.scan
        if s is None:
            return None
        ranges = np.asarray(s.ranges, dtype=float)
        angles = s.angle_min + np.arange(len(ranges)) * s.angle_increment
        xb = -0.064 + ranges * np.cos(angles)
        yb = ranges * np.sin(angles)
        in_robot = (xb >= -0.195) & (xb <= 0.085) & (np.abs(yb) <= 0.150)
        valid = np.isfinite(ranges) & (ranges >= max(0.105, s.range_min)) & (ranges <= s.range_max) & (~in_robot)
        sectors = [
            ('front', -0.39, 0.39), ('front_left', 0.39, 1.18), ('left', 1.18, 1.96),
            ('back_left', 1.96, 2.75), ('back_right', -2.75, -1.96), ('right', -1.96, -1.18),
            ('front_right', -1.18, -0.39),
        ]
        out = {}
        wrapped = np.arctan2(np.sin(angles), np.cos(angles))
        for name, lo, hi in sectors:
            m = valid & (wrapped >= lo) & (wrapped < hi)
            out[name] = round(float(ranges[m].min()), 3) if np.any(m) else None
        back_m = valid & ((wrapped >= 2.75) | (wrapped < -2.75))
        out['back'] = round(float(ranges[back_m].min()), 3) if np.any(back_m) else None
        return out

    def joint_summary(self):
        with self.lock:
            j = dict(self.joints)
        arm = [round(j[n], 4) for n in ARM_JOINTS] if all(n in j for n in ARM_JOINTS) else None
        grip = round(j[GRIPPER_JOINT], 4) if GRIPPER_JOINT in j else None
        return {'arm': arm, 'gripper': grip, 'ee_base_footprint': arm_fk(arm) if arm else None}

    def _is_holding_item(self) -> bool:
        if not self._holding_item:
            return False
        grip = self.joint_summary().get('gripper')
        if grip is None or not (-0.0065 < grip < 0.014):
            self._holding_item = False
            return False
        return True

    def observe(self, wait_sec: float = 10.0, include_images: bool = True, pi_only: bool = False):
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            with self.lock:
                if self.sim_time:
                    ready = all(self.cams[c]['rgb'] is not None and self.cams[c]['depth'] is not None for c in CAMERAS)
                else:
                    ready = (
                        self.cams['wrist']['rgb'] is not None
                        and self.cams['wrist']['depth'] is not None
                        and self.cams['pi']['rgb'] is not None
                        and bool(self.joints)
                        and self.scan is not None
                    )
            if ready:
                break
            time.sleep(0.05)
        images = []
        tags = {}
        with self.lock:
            snap = {c: dict(self.cams[c]) for c in CAMERAS}
        now_m = time.monotonic()
        now_w = time.time()
        img_ts = {}
        holding = (not self.sim_time) and self._is_holding_item()
        js_now = self.joint_summary()
        ee_now = js_now.get('ee_base_footprint') or {}
        looking_down = float(ee_now.get('pitch', 0.0)) >= 0.40
        # Always scan raw 640x480 depth -> costmap + state.visible_objects when not holding,
        # but omit redundant wrist_depth grayscale JPEG (AI has numeric visible_objects + measure_pixel).
        if not holding and snap['wrist']['depth'] is not None:
            self._auto_scan_depth_to_costmap(snap['wrist']['depth'], snap['wrist']['depth_info'] or snap['wrist']['rgb_info'])
        # Always decode tags from pi (and wrist when not holding), but attach ONLY 1 needed RGB image:
        # - holding or pi_only -> pi only
        # - looking_down (not holding) -> wrist only (saves 50% images during grasp approach!)
        # - otherwise (normal observe/stowed) -> pi only (unless wrist is explicitly needed)
        decode_cams = ('pi',) if (holding or pi_only) else ('wrist', 'pi')
        if holding or pi_only:
            tags['wrist'] = []
        attach_cam = 'pi' if (holding or pi_only or not looking_down) else 'wrist'
        for cam in decode_cams:
            if snap[cam]['rgb'] is not None:
                rgb = decode_rgb(snap[cam]['rgb'])
                tags[cam] = self._get_tags(cam, rgb, snap[cam]['rgb_info'])
                self._record_tags_to_bin_memory(cam, tags[cam], snap[cam]['depth'], snap[cam]['depth_info'] or snap[cam]['rgb_info'])
                age = round(max(0.0, now_m - snap[cam]['rgb_rx']), 2)
                st = round(now_w - age, 3)
                if include_images and cam == attach_cam:
                    small = cv2.resize(rgb, (384, 288), interpolation=cv2.INTER_AREA)
                    if cam == 'wrist':
                        self._last_wrist_img_wh = (384.0, 288.0)
                    images.append({'camera': cam, 'jpeg': encode_jpeg_b64(small, quality=78), 'stamp': st, 'age_s': age})
                    if cam == 'wrist' and snap['wrist']['depth'] is not None:
                        try:
                            dep_b64 = colorize_depth_b64(snap['wrist']['depth'], width=384, height=288)
                            images.append({'camera': 'wrist_depth', 'jpeg': dep_b64, 'stamp': st, 'age_s': age})
                        except Exception:
                            pass
            else:
                tags[cam] = []
        # Ultra-compact state JSON (drop empty lists/dicts to cut repeated text tokens)
        st_out = {
            'pose_map': self.lookup_pose('map'),
            'joints': self.joint_summary(),
            'scan_m': self.scan_sectors(),
            'bin_disposal_mode': self.bin_disposal_mode,
        }
        non_empty_tags = {k: v for k, v in tags.items() if v}
        if non_empty_tags:
            st_out['tags'] = non_empty_tags
        kb = self._known_bins_summary()
        if kb:
            st_out['known_bins'] = kb
        ki = self._known_items_summary()
        if ki:
            st_out['known_items'] = ki
        vo = getattr(self, '_last_visible_objects', [])
        if vo:
            st_out['visible_objects'] = vo
        return {
            'ok': True,
            'message': 'observed',
            'images': images,
            'state': st_out,
        }

    def _sample_depth_point(self, depth: np.ndarray, info_msg, tf_base, tf_map, u: float, v: float):
        h, w = depth.shape
        px = min(w - 1, max(0, int(round(u * (w - 1)))))
        py = min(h - 1, max(0, int(round(v * (h - 1)))))
        # Tight +-2px (5x5) core median avoids bleeding into floor when clicking near thin object edges
        win = depth[max(0, py - 2):py + 3, max(0, px - 2):px + 3]
        valid = win[np.isfinite(win) & (win > 0.05) & (win < 4.0)]
        eff_u, eff_v = u, v
        if valid.size == 0:
            win = depth[max(0, py - 6):py + 7, max(0, px - 6):px + 7]
            valid = win[np.isfinite(win) & (win > 0.05) & (win < 4.0)]
        if valid.size == 0:
            y0, y1 = max(0, py - 16), min(h, py + 17)
            x0, x1 = max(0, px - 16), min(w, px + 17)
            sub = depth[y0:y1, x0:x1]
            vm = np.isfinite(sub) & (sub > 0.05) & (sub < 1.8)
            if np.any(vm):
                sy, sx = np.nonzero(vm)
                gy, gx = sy + y0, sx + x0
                dists = (gx - px) ** 2 + (gy - py) ** 2
                z_fg = float(np.percentile(sub[vm], 20))
                fg_mask = sub[sy, sx] <= z_fg + 0.12
                cand_idx = np.nonzero(fg_mask)[0] if np.any(fg_mask) else np.arange(len(dists))
                best = cand_idx[int(np.argmin(dists[cand_idx]))]
                bpx, bpy = int(gx[best]), int(gy[best])
                bwin = depth[max(0, bpy - 2):bpy + 3, max(0, bpx - 2):bpx + 3]
                valid = bwin[np.isfinite(bwin) & (bwin > 0.05) & (bwin < 1.8)]
                eff_u = bpx / float(max(1, w - 1))
                eff_v = bpy / float(max(1, h - 1))
        if valid.size == 0:
            return None
        z = float(np.median(valid))
        k = np.array(info_msg.k, dtype=float).reshape(3, 3)
        xc = (eff_u * (w - 1) - k[0, 2]) / k[0, 0] * z
        yc = (eff_v * (h - 1) - k[1, 2]) / k[1, 1] * z
        p_cam = np.array([xc, yc, z, 1.0])
        res = {'u': round(u, 4), 'v': round(v, 4), 'depth_m': round(z, 4), 'point_camera': [round(float(c), 4) for c in p_cam[:3]]}
        if tf_base is not None:
            p = tf_base @ p_cam
            res[f'point_{BASE_FRAME}'] = [round(float(c), 4) for c in p[:3]]
        if tf_map is not None:
            pm = tf_map @ p_cam
            res['point_map'] = [round(float(c), 4) for c in pm[:3]]
        return res

    def measure_pixel(self, u: float, v: float, camera: str = 'wrist', label: str | None = None, points: list | None = None):
        if camera not in CAMERAS:
            return {'ok': False, 'message': f'unknown camera {camera}'}
        with self.lock:
            dep_msg = self.cams[camera]['depth']
            info_msg = self.cams[camera]['depth_info'] or self.cams[camera]['rgb_info']
        if dep_msg is None or info_msg is None:
            return {'ok': False, 'message': f'{camera} depth/camera_info not ready'}
        depth = decode_depth_m(dep_msg)
        tf_base = None
        tf_base_err = None
        try:
            tf = self.buf.lookup_transform(BASE_FRAME, dep_msg.header.frame_id, Time(), timeout=Duration(seconds=0.5))
            tf_base = tf_to_matrix(tf)
        except Exception as e:
            tf_base_err = str(e)
        tf_map = None
        try:
            tfm = self.buf.lookup_transform('map', dep_msg.header.frame_id, Time(), timeout=Duration(seconds=0.15))
            tf_map = tf_to_matrix(tfm)
        except Exception:
            pass

        def _norm_uv(uu: float, vv: float) -> tuple[float, float]:
            if uu > 1.0 or vv > 1.0:
                w_ref, h_ref = getattr(self, '_last_wrist_img_wh', (float(depth.shape[1]), float(depth.shape[0])))
                if uu > w_ref or vv > h_ref:
                    w_ref, h_ref = float(depth.shape[1]), float(depth.shape[0])
                uu = max(0.0, min(1.0, uu / max(1.0, w_ref)))
                vv = max(0.0, min(1.0, vv / max(1.0, h_ref)))
            return uu, vv

        u_n, v_n = _norm_uv(float(u), float(v))
        out = self._sample_depth_point(depth, info_msg, tf_base, tf_map, u_n, v_n)
        if out is None:
            return {'ok': False, 'message': f'no valid depth around ({u_n:.3f}, {v_n:.3f}) — object may be closer than D435 min depth (0.18m) or transparent; use move_arm(preset="look_down") or back up 0.10m and re-measure on opaque cap/label'}
        if tf_base_err is not None:
            out[f'point_{BASE_FRAME}_error'] = tf_base_err

        # Pure multi-point 3D geometry on AI-chosen pixels (zero heuristic clustering)
        if points and isinstance(points, list) and tf_base is not None:
            pts_out = []
            pts_bf = []
            if 'point_base_footprint' in out:
                pts_bf.append(out['point_base_footprint'])
            for item in points[:6]:
                if not isinstance(item, dict) or 'u' not in item or 'v' not in item:
                    continue
                pu, pv = _norm_uv(float(item['u']), float(item['v']))
                sp = self._sample_depth_point(depth, info_msg, tf_base, tf_map, pu, pv)
                if sp is not None:
                    pts_out.append(sp)
                    if 'point_base_footprint' in sp:
                        pts_bf.append(sp['point_base_footprint'])
            out['extra_points'] = pts_out
            if len(pts_bf) >= 2:
                arr = np.asarray(pts_bf, dtype=float)
                mid = arr.mean(axis=0)
                az = math.atan2(float(mid[1]), float(mid[0]) - BASE_X)
                ca, sa = math.cos(az), math.sin(az)
                rel = arr - mid
                along = rel[:, 0] * ca + rel[:, 1] * sa
                across = -rel[:, 0] * sa + rel[:, 1] * ca
                span_along_mm = float(along.max() - along.min()) * 1000.0
                span_across_mm = float(across.max() - across.min()) * 1000.0
                span_z_mm = float(arr[:, 2].max() - arr[:, 2].min()) * 1000.0
                best_d, best_yaw = 0.0, 0.0
                for i in range(len(arr)):
                    for j in range(i + 1, len(arr)):
                        dx, dy = float(arr[j, 0] - arr[i, 0]), float(arr[j, 1] - arr[i, 1])
                        d_ij = math.hypot(dx, dy)
                        if d_ij > best_d:
                            best_d = d_ij
                            best_yaw = math.degrees(math.atan2(dy, dx))
                # Angle [0..90 deg] between object long axis and arm radial approach ray (0=aligned, 90=sideways)
                az_deg = math.degrees(az)
                off_deg = abs(((best_yaw - az_deg + 180.0) % 360.0) - 180.0)
                if off_deg > 90.0:
                    off_deg = 180.0 - off_deg
                # Waist-slice width within +-30mm of midpoint along arm ray (real 20mm finger contact zone)
                waist_mask = np.abs(along) <= 0.030
                waist_across_mm = float(across[waist_mask].max() - across[waist_mask].min()) * 1000.0 if int(waist_mask.sum()) >= 2 else span_across_mm
                jaw_fit = (span_across_mm <= 68.0) or (off_deg <= 32.0 and waist_across_mm <= 68.0)
                out['geometry'] = {
                    'num_points': int(len(arr)),
                    'midpoint_base_footprint': [round(float(mid[0]), 4), round(float(mid[1]), 4), round(float(mid[2]), 4)],
                    'max_z_m': round(float(arr[:, 2].max()), 4),
                    'min_z_m': round(float(arr[:, 2].min()), 4),
                    'span_xy_mm': round(best_d * 1000.0, 1),
                    'span_along_mm': round(span_along_mm, 1),
                    'span_across_jaw_mm': round(span_across_mm, 1),
                    'waist_across_jaw_mm': round(waist_across_mm, 1),
                    'span_z_mm': round(span_z_mm, 1),
                    'axis_yaw_base_deg': round(best_yaw, 1),
                    'axis_off_arm_deg': round(off_deg, 1),
                    'jaw_fit_68mm': bool(jaw_fit),
                }

        # Lightweight single-point floor trash mark for Nav2 TrashMarkLayer avoidance
        if tf_base is not None and 'point_base_footprint' in out:
            seed = np.array(out['point_base_footprint'], dtype=float)
            js = self.joint_summary()
            ee = js.get('ee_base_footprint')
            ee_xyz = np.array([ee['x'], ee['y'], ee['z']], dtype=float) if ee is not None else None
            seed_near_ee = ee_xyz is not None and float(np.linalg.norm(seed - ee_xyz)) < 0.085
            seed_in_chassis = (-0.225 < seed[0] < 0.145) and (abs(seed[1]) < 0.165)
            if (not seed_in_chassis) and (not seed_near_ee) and (0.010 <= seed[2] <= 0.24):
                tid = self._register_trash_cluster(float(seed[0]), float(seed[1]), 0.06, 0.06, max(0.04, float(seed[2])), 20)
                if tid is not None:
                    out['trash_mark_id'] = tid
        if label and 'point_map' in out:
            mx, my = float(out['point_map'][0]), float(out['point_map'][1])
            obs_d = float(out.get('depth_m', 0.0))
            self._record_item_memory(label, mx, my, obs_dist_m=obs_d)
            out['known_items'] = self._known_items_summary()
        return {'ok': True, 'message': 'measured', 'images': [], 'state': out}

    def _pub_twist(self, vx: float, wz: float):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = BASE_FRAME
        msg.twist.linear.x = float(vx)
        msg.twist.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def stop(self):
        gh = self._active_nav_goal
        if gh is not None:
            try:
                wait_future(gh.cancel_goal_async(), 2.0)
            except Exception:
                pass
            self._active_nav_goal = None
        self._holding_item = False
        for _ in range(8):
            self._pub_twist(0.0, 0.0)
            time.sleep(0.04)
        res = self.observe(wait_sec=0.5)
        res['message'] = 'stopped'
        return res

    def _force_move_base_toward_map(self, gx: float, gy: float, gyaw: float, yaw_requested: bool = False):
        """Force direct /cmd_vel move_base recovery when Nav2 navigate_to fails/aborts/rejects."""
        cur = self.lookup_pose('map')
        if cur is None:
            return False, 'fallback skipped (map TF unavailable)', {}
        steps = []
        dx, dy = gx - cur['x'], gy - cur['y']
        dist = math.hypot(dx, dy)
        if dist > 0.08:
            ang = wrap(math.atan2(dy, dx) - cur['yaw_rad'])
            if abs(ang) > 0.08:
                _, rmsg = self._wheel_rotate(ang, speed=0.55, stop_dist=0.10, ignore_lidar=False)
                steps.append(f'rot({ang:+.2f})->{rmsg}')
            step_d = min(dist, 0.35)
            d_ok, dmsg = self._wheel_drive(step_d, speed=0.10, stop_dist=0.28, ignore_lidar=False)
            steps.append(f'drive({step_d:+.2f})->{dmsg}')
            # Never back up blindly on lidar_stop; instead turn slightly toward the more open side
            if not d_ok and 'lidar_stop' in dmsg:
                sec = self.scan_sectors() or {}
                l_d = sec.get('left') or 0.0
                r_d = sec.get('right') or 0.0
                turn_side = 0.65 if l_d >= r_d else -0.65
                _, smsg = self._wheel_rotate(turn_side, speed=0.50, stop_dist=0.10, ignore_lidar=False)
                steps.append(f'turn_open({turn_side:+.2f})->{smsg}')
        cur2 = self.lookup_pose('map')
        rem_dist = math.hypot(gx - cur2['x'], gy - cur2['y']) if cur2 else dist
        if yaw_requested and cur2 is not None and rem_dist <= 0.35:
            ang2 = wrap(gyaw - cur2['yaw_rad'])
            if abs(ang2) > 0.08:
                _, rmsg2 = self._wheel_rotate(ang2, speed=0.55, stop_dist=0.10, ignore_lidar=False)
                steps.append(f'final_rot({ang2:+.2f})->{rmsg2}')
        ok = rem_dist <= 0.25
        info = {'used': True, 'remaining_dist_m': round(rem_dist, 3), 'steps': steps}
        return ok, f'move_base fallback rem={rem_dist:.3f}m ({"; ".join(steps)})', info

    def _motion_now(self) -> float:
        """Wall monotonic seconds on real robot; ROS /clock sim seconds in Isaac Sim (RTF-independent)."""
        if self.sim_time:
            t_ns = self.get_clock().now().nanoseconds
            if t_ns > 0:
                return t_ns * 1e-9
        return time.monotonic()

    def navigate_to(self, x: float, y: float, yaw=None, frame: str = 'map', timeout: float = 45.0, precise: bool = False):
        if self.nav_client is None:
            return {'ok': False, 'message': 'nav2_msgs not installed in this container', 'images': [], 'state': {}}
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            return {'ok': False, 'message': 'Nav2 /navigate_to_pose action server unavailable (is factrio_navigation running?)', 'images': [], 'state': {}}
        gc_msg = RosString()
        gc_msg.data = 'precise_bin_goal_checker' if precise else 'general_goal_checker'
        self.goal_checker_pub.publish(gc_msg)
        time.sleep(0.05)
        tx, ty = float(x), float(y)
        frame = str(frame or 'map')
        yaw_requested = yaw is not None
        cur_map = self.lookup_pose('map')
        if frame == BASE_FRAME:
            if cur_map is None:
                return {'ok': False, 'message': 'map TF unavailable (AMCL not localized yet)', 'images': [], 'state': {}}
            cyaw = cur_map['yaw_rad']
            gx = cur_map['x'] + tx * math.cos(cyaw) - ty * math.sin(cyaw)
            gy = cur_map['y'] + tx * math.sin(cyaw) + ty * math.cos(cyaw)
            gyaw = wrap(cyaw + float(yaw)) if yaw is not None else math.atan2(gy - cur_map['y'], gx - cur_map['x'])
        else:
            gx, gy = tx, ty
            if yaw is not None:
                gyaw = float(yaw)
            elif cur_map is not None and math.hypot(gx - cur_map['x'], gy - cur_map['y']) > 0.05:
                gyaw = math.atan2(gy - cur_map['y'], gx - cur_map['x'])
            elif cur_map is not None:
                gyaw = cur_map['yaw_rad']
            else:
                gyaw = 0.0

        self._set_trash_status_near_map(gx, gy, radius=0.38, status='approaching', revert_other_approaching=True)
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = gx
        goal.pose.pose.position.y = gy
        goal.pose.pose.position.z = 0.0
        goal.pose.pose.orientation.z = math.sin(gyaw * 0.5)
        goal.pose.pose.orientation.w = math.cos(gyaw * 0.5)

        nav_fail_reason = None
        gh = wait_future(self.nav_client.send_goal_async(goal), 5.0)
        if gh is None or not gh.accepted:
            nav_fail_reason = 'rejected'
        else:
            self._active_nav_goal = gh
            res_fut = gh.get_result_async()
            t_nav0 = self._motion_now()
            max_nav_t = max(5.0, float(timeout))
            stall_limit_s = 7.0 if not self.sim_time else max_nav_t
            last_prog_t = t_nav0
            near_goal_since = None
            anchor_pose = self.lookup_pose('odom') or self.lookup_pose('map')
            result = None
            stalled_early = False
            arrived_early = False
            while (self._motion_now() - t_nav0) < max_nav_t:
                if res_fut.done():
                    result = res_fut.result()
                    break
                now = self._motion_now()
                cur_map = self.lookup_pose('map')
                if cur_map is not None:
                    rem_xy = math.hypot(gx - cur_map['x'], gy - cur_map['y'])
                    if rem_xy <= 0.10:
                        if near_goal_since is None:
                            near_goal_since = now
                        elif (now - near_goal_since) >= 2.5:
                            arrived_early = True
                            break
                    else:
                        near_goal_since = None
                cur_p = self.lookup_pose('odom') or cur_map
                if cur_p is not None and anchor_pose is not None:
                    d_xy = math.hypot(cur_p['x'] - anchor_pose['x'], cur_p['y'] - anchor_pose['y'])
                    d_yaw = abs(math.atan2(math.sin(cur_p['yaw_rad'] - anchor_pose['yaw_rad']),
                                           math.cos(cur_p['yaw_rad'] - anchor_pose['yaw_rad'])))
                    if d_xy >= 0.025 or d_yaw >= 0.12:
                        anchor_pose = cur_p
                        last_prog_t = now
                elif cur_p is not None:
                    anchor_pose = cur_p
                    last_prog_t = now
                if (now - t_nav0) >= 4.0 and (now - last_prog_t) >= stall_limit_s:
                    stalled_early = True
                    break
                time.sleep(0.25)
            self._active_nav_goal = None
            if result is None:
                try:
                    wait_future(gh.cancel_goal_async(), 2.0)
                except Exception:
                    pass
                self._pub_twist(0.0, 0.0)
                if arrived_early:
                    nav_fail_reason = None
                else:
                    nav_fail_reason = f'stalled({stall_limit_s:.0f}s_no_progress)' if stalled_early else f'timeout({timeout:.1f}s)'
            else:
                status = int(result.status)
                if status != 4:
                    status_names = {4: 'succeeded', 5: 'canceled', 6: 'aborted'}
                    nav_fail_reason = status_names.get(status, f'status={status}')

        fb_info = None
        if nav_fail_reason is not None:
            cur_after = self.lookup_pose('map')
            rem_d = math.hypot(gx - cur_after['x'], gy - cur_after['y']) if cur_after else 9.9
            front_d = self.lidar_min_in_cone('front')
            sec = self.scan_sectors()
            fl_d = sec.get('front_left')
            fr_d = sec.get('front_right')
            l_d = sec.get('left')
            r_d = sec.get('right')
            side_clear = (
                (fl_d is None or fl_d >= 0.28)
                and (fr_d is None or fr_d >= 0.28)
                and (l_d is None or l_d >= 0.24)
                and (r_d is None or r_d >= 0.24)
            )
            allow_fb = (
                side_clear
                and (
                    (nav_fail_reason == 'rejected' and (front_d is None or front_d >= 0.35))
                    or (rem_d <= 0.35 and (front_d is None or front_d >= 0.35))
                )
            )
            if allow_fb:
                fb_ok, fb_msg, fb_info = self._force_move_base_toward_map(gx, gy, gyaw, yaw_requested=yaw_requested)
                self._wait_fresh_wrist(timeout=2.6, settle_s=0.40)
                res = self.observe(wait_sec=1.0)
                res['ok'] = fb_ok
                res['state']['nav_fallback'] = fb_info
                res['message'] = f'navigate_to {nav_fail_reason} -> {fb_msg}'
                return res
            self._wait_fresh_wrist(timeout=2.6, settle_s=0.40)
            res = self.observe(wait_sec=1.0)
            res['ok'] = False
            res['state']['nav_fallback'] = {
                'used': False,
                'remaining_dist_m': round(rem_d, 3),
                'front_lidar_m': round(front_d, 3) if front_d is not None else None,
                'side_clear': side_clear,
                'front_left_m': fl_d,
                'front_right_m': fr_d,
                'left_m': l_d,
                'right_m': r_d,
            }
            try:
                from factrio_mcp import rag_engine
                hits = rag_engine.get_engine().search_docs('navigate_to aborted move_base 탈출', category='navigation', limit=1)
                if hits:
                    res['state']['rag_sources'] = [f"{Path(hits[0]['rel']).name} § {hits[0]['heading']}"]
                    res['state']['rag_recovery_hint'] = hits[0]['text'][:260]
            except Exception:
                pass
            res['message'] = f'navigate_to {nav_fail_reason} (skipped blind move_base fallback: rem={rem_d:.2f}m, front_lidar={front_d})'
            return res

        self._wait_fresh_wrist(timeout=2.6, settle_s=0.40)
        res = self.observe(wait_sec=1.0, pi_only=True)
        res['ok'] = True
        res['message'] = f'navigate_to succeeded target map=({gx:.3f}, {gy:.3f}, yaw={gyaw:.3f})'
        return res

    def lidar_min_in_cone(self, mode: str):
        with self.lock:
            s = self.scan
        if s is None:
            return None
        ranges = np.asarray(s.ranges, dtype=float)
        angles = s.angle_min + np.arange(len(ranges)) * s.angle_increment
        wrapped = np.arctan2(np.sin(angles), np.cos(angles))
        xb = -0.064 + ranges * np.cos(angles)
        yb = ranges * np.sin(angles)
        in_robot = (xb >= -0.195) & (xb <= 0.085) & (np.abs(yb) <= 0.150)
        valid = np.isfinite(ranges) & (ranges >= max(0.105, s.range_min)) & (ranges <= s.range_max) & (~in_robot)
        if mode == 'front':
            m = valid & (np.abs(wrapped) <= 0.61)
        elif mode == 'front_left':
            m = valid & (wrapped >= 0.39) & (wrapped <= 1.18)
        elif mode == 'front_right':
            m = valid & (wrapped >= -1.18) & (wrapped <= -0.39)
        elif mode == 'back_left':
            m = valid & (wrapped >= 1.96) & (wrapped <= 2.75)
        elif mode == 'back_right':
            m = valid & (wrapped >= -2.75) & (wrapped <= -1.96)
        elif mode == 'back':
            m = valid & (np.abs(wrapped) >= 2.53)
        else:
            m = valid
        return float(ranges[m].min()) if np.any(m) else None

    def _wait_fresh_wrist(self, timeout: float = 2.6, settle_s: float = 0.40, require_wrist: bool = False):
        """Wait until post-motion wrist RGB+Depth and Pi RGB frames arrive after robot/arm stops moving."""
        if self.sim_time:
            return
        holding = (not require_wrist) and self._is_holding_item()
        min_rx = max(time.monotonic(), self.last_motion_t) + float(settle_s)
        deadline = time.monotonic() + max(0.8, float(timeout))
        while time.monotonic() < deadline:
            with self.lock:
                got_pi = (self.cams['pi']['rgb'] is None) or (self.cams['pi']['rgb_rx'] >= min_rx)
                if holding:
                    got_w_rgb = True
                    got_w_dep = True
                else:
                    got_w_rgb = self.cams['wrist']['rgb_rx'] >= min_rx
                    got_w_dep = self.cams['wrist']['depth_rx'] >= min_rx
            if got_w_rgb and got_w_dep and got_pi:
                break
            time.sleep(0.04)

    def move_base(self, angle: float = 0.0, distance: float = 0.0, speed: float = 0.22, rot_speed: float = 0.95,
                  stop_dist: float = 0.20, ignore_lidar: bool = False):
        angle = float(angle)
        distance = float(distance)
        parts = []
        ok = True
        if abs(angle) > 0.02:
            rot_stop = 0.0 if ignore_lidar or float(stop_dist) <= 0.0 else min(0.14, float(stop_dist))
            r_ok, r_msg = self._wheel_rotate(angle, speed=float(rot_speed), stop_dist=rot_stop, ignore_lidar=ignore_lidar)
            parts.append(r_msg)
            if not r_ok:
                self._wait_fresh_wrist(timeout=2.6, settle_s=0.40)
                res = self.observe(wait_sec=1.0)
                res['ok'] = False
                res['message'] = f'move_base stopped during rotate: {r_msg}'
                return res
        if abs(distance) > 0.008:
            # Floor-object collision guard: LiDAR (17cm high) misses 4-7cm floor trash, so clamp/block forward drive into visible floor objects
            if distance > 0.008 and not ignore_lidar:
                vis_now = []
                try:
                    self._auto_scan_depth_to_costmap(allow_moving=True)
                    vis_now = list(getattr(self, '_last_visible_objects', None) or [])
                except Exception:
                    vis_now = []
                holding_now = bool(getattr(self, '_holding_item', False)) or self._is_holding_item()
                standoff_m = 0.22 if holding_now else 0.145  # wider 12.5cm bumper buffer while carrying; 5cm when empty-handed for grasp reach
                corridor_y = 0.21 if holding_now else 0.185  # covers full +-0.165m Waffle wheel track + object half-width
                block_x = None
                block_y = 0.0
                live_pts = []
                for vo in vis_now:
                    try:
                        bxy = vo.get('base_xy')
                        if isinstance(bxy, (list, tuple)) and len(bxy) >= 2:
                            ox, oy = float(bxy[0]), float(bxy[1])
                        else:
                            bpt = vo.get('base_m') or vo.get('recommended_grasp') or {}
                            ox, oy = float(bpt.get('x', 9.9)), float(bpt.get('y', 9.9))
                        live_pts.append((ox, oy))
                        if 0.05 < ox < (distance + standoff_m) and abs(oy) < corridor_y:
                            if block_x is None or ox < block_x:
                                block_x, block_y = ox, oy
                    except Exception:
                        continue
                # Also check known pending items in item_memory & trash_registry (protects transparent PET / carry / stowed-arm drives!)
                # Skip entries that were picked/dropped/nudged or are already superseded by a live D435 detection nearby.
                cur_mp = self.lookup_pose('map')
                if cur_mp is not None:
                    cyaw = float(cur_mp['yaw_rad'])
                    c_y, s_y = math.cos(cyaw), math.sin(cyaw)
                    pending_map_pts = []
                    for it_v in self.item_memory.values():
                        if (
                            not isinstance(it_v, dict)
                            or it_v.get('status') in ('picked', 'dropped')
                            or it_v.get('nudged')
                            or 'map_xy' not in it_v
                        ):
                            continue
                        pending_map_pts.append((float(it_v['map_xy'][0]), float(it_v['map_xy'][1])))
                    for mx_p, my_p in pending_map_pts:
                        try:
                            dx_m = mx_p - float(cur_mp['x'])
                            dy_m = my_p - float(cur_mp['y'])
                            ox = dx_m * c_y + dy_m * s_y
                            oy = -dx_m * s_y + dy_m * c_y
                            if any(math.hypot(ox - lx, oy - ly) < 0.18 for lx, ly in live_pts):
                                continue
                            if 0.05 < ox < (distance + standoff_m) and abs(oy) < corridor_y:
                                if block_x is None or ox < block_x:
                                    block_x, block_y = ox, oy
                        except Exception:
                            continue
                if block_x is not None:
                    safe_d = max(0.0, block_x - standoff_m)
                    if safe_d < 0.012:
                        self._wait_fresh_wrist(timeout=2.0, settle_s=0.25)
                        res = self.observe(wait_sec=0.8)
                        res['ok'] = False
                        res['message'] = (
                            f'move_base blocked: floor object ahead at base ({block_x:.2f},{block_y:.2f})m; '
                            f'do not drive into it (use grasp_at/nudge_object or back up).'
                        )
                        return res
                    parts.append(f'floor_guard clamped {distance:.2f}->{safe_d:.2f}m (obj@{block_x:.2f}m)')
                    distance = safe_d
            elif distance < -0.02 and not ignore_lidar and not self.sim_time:
                # Rear backup evidence guard:
                # - If holding an item: NEVER back up blindly (cannot look_back while holding); rotate and drive forward instead!
                # - If empty-handed: verify rear floor via look_back D435 depth + rear LiDAR
                want_back = abs(distance)
                holding_now = bool(getattr(self, '_holding_item', False)) or self._is_holding_item()
                if holding_now:
                    res = self.observe(wait_sec=0.6)
                    res['ok'] = False
                    res['message'] = (
                        'move_base backup blocked while holding an item (cannot look_back to verify rear floor); '
                        'rotate in place (move_base angle) toward open space and drive forward instead.'
                    )
                    return res
                rear_floor_clear = want_back
                rear_note = 'rear_floor=clear'
                with self.lock:
                    q_prev = [self.joints[n] for n in ARM_JOINTS] if all(n in self.joints for n in ARM_JOINTS) else None
                did_look_back = False
                if q_prev is None or q_prev[0] > -2.0:
                    self._send_smooth_arm([-2.80, -0.9173, 0.5952, 0.9403], duration=0.75)
                    self._wait_fresh_wrist(timeout=1.6, settle_s=0.25, require_wrist=True)
                    did_look_back = True
                try:
                    self._auto_scan_depth_to_costmap(allow_moving=True)
                    vis_rear = list(getattr(self, '_last_visible_objects', None) or [])
                    nearest_rx = None
                    for vo in vis_rear:
                        bxy = vo.get('base_xy')
                        if isinstance(bxy, (list, tuple)) and len(bxy) >= 2:
                            rx, ry = float(bxy[0]), float(bxy[1])
                        else:
                            bpt = vo.get('base_m') or vo.get('recommended_grasp') or {}
                            rx, ry = float(bpt.get('x', 0.0)), float(bpt.get('y', 9.9))
                        if -0.65 < rx < -0.14 and abs(ry) < 0.165:
                            if nearest_rx is None or rx > nearest_rx:
                                nearest_rx = rx
                    if nearest_rx is not None:
                        rear_floor_clear = max(0.0, (-0.20 - nearest_rx) - 0.05)
                        rear_note = f'rear_floor_obj@{abs(nearest_rx):.2f}m(cap={rear_floor_clear:.2f}m)'
                except Exception:
                    pass
                rear_cones = [self.lidar_min_in_cone(c) for c in ('back', 'back_left', 'back_right')]
                rear_vals = [v for v in rear_cones if v is not None]
                rear_lidar = min(rear_vals) if rear_vals else None
                safe_back = want_back if rear_lidar is None else max(0.0, min(want_back, rear_lidar - 0.26))
                safe_back = min(safe_back, rear_floor_clear)
                if safe_back < 0.015:
                    if did_look_back and q_prev is not None:
                        self._send_smooth_arm(q_prev, duration=0.70)
                    self._wait_fresh_wrist(timeout=1.8, settle_s=0.25)
                    res = self.observe(wait_sec=0.8)
                    res['ok'] = False
                    res['message'] = f'move_base backup blocked ({rear_note}, rear_lidar={rear_lidar}); rear path not clear.'
                    return res
                if safe_back < want_back - 0.005:
                    parts.append(f'rear_guard clamped {-want_back:.2f}->{-safe_back:.2f}m ({rear_note})')
                    distance = -safe_back
                else:
                    parts.append(rear_note)
                d_ok, d_msg = self._wheel_drive(distance, speed=float(speed), stop_dist=max(0.26, float(stop_dist)), ignore_lidar=ignore_lidar)
                if did_look_back and q_prev is not None:
                    self._send_smooth_arm(q_prev, duration=0.70)
                parts.append(d_msg)
                ok = d_ok
                distance = 0.0  # already driven above
            if abs(distance) > 0.008:
                d_ok, d_msg = self._wheel_drive(distance, speed=float(speed), stop_dist=float(stop_dist), ignore_lidar=ignore_lidar)
                parts.append(d_msg)
                ok = d_ok
        self._wait_fresh_wrist(timeout=2.6, settle_s=0.40)
        res = self.observe(wait_sec=1.0)
        res['ok'] = ok
        res['message'] = f'move_base ({" -> ".join(parts)})' if parts else 'move_base: no motion requested'
        return res

    def _wheel_rotate(self, angle: float, speed: float = 0.60, stop_dist: float = 0.14, ignore_lidar: bool = False):
        speed = max(0.1, min(1.00, abs(float(speed))))
        use_lidar = (not bool(ignore_lidar)) and float(stop_dist) > 0.0
        guard = max(0.08, float(stop_dist)) if use_lidar else 0.0
        start = self._fresh_odom_pose() or self.lookup_pose('odom')
        if start is None:
            return False, 'odom TF unavailable'
        target = float(angle)
        prev_yaw = start['yaw_rad']
        acc = 0.0
        t0 = self._motion_now()
        timeout = (abs(target) / max(speed, 0.15) * 1.65 + 0.80) if not self.sim_time else max(5.0, abs(target) / max(speed, 0.2) * 2.5 + 3.0)
        reason = 'reached'
        stop_detail = ''
        cur_w = 0.0
        dt_loop = 0.04
        dw_max = 1.00 * dt_loop
        lag_s = 0.14 if not self.sim_time else 0.0
        while self._motion_now() - t0 < timeout:
            if use_lidar:
                near = self.lidar_min_in_cone('all')
                if near is not None and near < guard:
                    reason = 'lidar_stop'
                    stop_detail = f'obstacle at {near:.3f} m (< {guard:.3f} m)'
                    break
            cur = self._fresh_odom_pose()
            if cur is None:
                cur_w = 0.0
                self._pub_twist(0.0, 0.0)
                time.sleep(dt_loop)
                continue
            acc += wrap(cur['yaw_rad'] - prev_yaw)
            prev_yaw = cur['yaw_rad']
            rem = target - acc
            eff_rem = abs(rem) - abs(cur_w) * lag_s
            if abs(rem) <= 0.025 or eff_rem <= 0.015:
                break
            w_des = speed if eff_rem > 0.40 else max(0.12, speed * math.sqrt(max(0.0, eff_rem) / 0.40))
            w_cmd = math.copysign(w_des, rem)
            if w_cmd > cur_w + dw_max:
                cur_w += dw_max
            elif w_cmd < cur_w - dw_max:
                cur_w -= dw_max
            else:
                cur_w = w_cmd
            self._pub_twist(0.0, cur_w)
            time.sleep(dt_loop)
        for _ in range(6):
            self._pub_twist(0.0, 0.0)
            time.sleep(0.03)
        time.sleep(0.25 if not self.sim_time else 0.12)
        msg = (
            f'lidar_stop: {stop_detail} after turning {acc:.3f} rad (requested {target:.3f} rad)'
            if reason == 'lidar_stop'
            else f'rotate {reason}: turned {acc:.3f} rad (requested {target:.3f} rad)'
        )
        return reason == 'reached', msg

    def _wheel_drive(self, distance: float, speed: float = 0.15, stop_dist: float = 0.20, ignore_lidar: bool = False):
        target = float(distance)
        speed = max(0.03, min(0.18, abs(float(speed))))
        if not self.sim_time and abs(target) < 0.06:
            speed = min(speed, 0.06)
        direction = 1.0 if target >= 0 else -1.0
        cone = 'front' if direction > 0 else 'back'
        use_lidar = (not bool(ignore_lidar)) and float(stop_dist) > 0.0
        guard = (max(0.10, float(stop_dist)) if direction > 0 else max(0.24, float(stop_dist))) if use_lidar else 0.0
        start = self._fresh_odom_pose() or self.lookup_pose('odom')
        if start is None:
            return False, 'odom TF unavailable'
        t0 = self._motion_now()
        timeout = (abs(target) / max(speed, 0.05) * 1.55 + 0.70) if not self.sim_time else max(5.0, abs(target) / max(speed, 0.1) * 2.5 + 3.0)
        reason = 'reached'
        stop_detail = ''
        cur_v = 0.0
        dt_loop = 0.04
        dv_max = 0.28 * dt_loop
        lag_s = 0.14 if not self.sim_time else 0.0
        last_prog_t = self._motion_now()
        last_prog_s = 0.0
        corner_guard = min(guard, 0.20) if use_lidar else 0.0
        corner_cones = ('front_left', 'front_right') if direction > 0 else ('back_left', 'back_right')
        while self._motion_now() - t0 < timeout:
            if use_lidar:
                if self._pi_estop_active and (time.monotonic() - self._pi_estop_rx) < 0.5:
                    reason = 'lidar_stop'
                    stop_detail = 'pi_lidar_estop active (Pi-local bumper guard)'
                    break
                near = self.lidar_min_in_cone(cone)
                if near is not None and near < guard:
                    reason = 'lidar_stop'
                    stop_detail = f'{cone} obstacle at {near:.3f} m (< {guard:.3f} m)'
                    break
                if corner_guard > 0.0:
                    for c_side in corner_cones:
                        c_near = self.lidar_min_in_cone(c_side)
                        if c_near is not None and c_near < corner_guard:
                            reason = 'lidar_stop'
                            stop_detail = f'{c_side} corner obstacle at {c_near:.3f} m (< {corner_guard:.3f} m)'
                            break
                    if reason == 'lidar_stop':
                        break
            cur = self._fresh_odom_pose()
            if cur is None:
                cur_v = 0.0
                self._pub_twist(0.0, 0.0)
                time.sleep(dt_loop)
                continue
            dx, dy = cur['x'] - start['x'], cur['y'] - start['y']
            signed = dx * math.cos(start['yaw_rad']) + dy * math.sin(start['yaw_rad'])
            prog = signed * direction
            now_m = self._motion_now()
            if prog - last_prog_s >= 0.004:
                last_prog_s = prog
                last_prog_t = now_m
            elif (now_m - last_prog_t) >= 0.85 and (now_m - t0) >= 0.90:
                reason = 'stall_stop'
                stop_detail = f'wheels stalled against obstacle/wall after {prog:.3f} m'
                break
            rem = abs(target) - prog
            eff_rem = rem - abs(cur_v) * lag_s
            if rem <= 0.010 or eff_rem <= 0.008:
                break
            v_des = direction * (speed if eff_rem > 0.14 else max(0.035, speed * math.sqrt(max(0.0, eff_rem) / 0.14)))
            if v_des > cur_v + dv_max:
                cur_v += dv_max
            elif v_des < cur_v - dv_max:
                cur_v -= dv_max
            else:
                cur_v = v_des
            self._pub_twist(cur_v, 0.0)
            time.sleep(dt_loop)
        for _ in range(6):
            self._pub_twist(0.0, 0.0)
            time.sleep(0.03)
        time.sleep(0.25 if not self.sim_time else 0.12)
        cur = self.lookup_pose('odom')
        moved = ((cur['x'] - start['x']) * math.cos(start['yaw_rad']) + (cur['y'] - start['y']) * math.sin(start['yaw_rad'])) if cur else 0.0
        msg = (
            f'{reason}: {stop_detail} after moving {moved:.3f} m (requested {target:.3f} m)'
            if reason in ('lidar_stop', 'stall_stop')
            else f'drive {reason}: moved {moved:.3f} m (requested {target:.3f} m)'
        )
        return reason == 'reached', msg

    def _send_smooth_arm(self, target_q, duration: float = 0.70, steps: int = 16):
        if not self.arm_client.wait_for_server(timeout_sec=10.0):
            return False, 'arm_controller unavailable'
        with self.lock:
            q0 = [self.joints[n] for n in ARM_JOINTS] if all(n in self.joints for n in ARM_JOINTS) else None
        q1 = [float(v) for v in target_q]
        dur = max(0.25, float(duration))
        if not self.sim_time:
            if q0 is not None:
                # Brisk yet silky minimum-jerk quintic scaling (16 pts): protect shoulder <=1.15 rad/s, other <=1.75 rad/s
                dq_j2 = abs(q1[1] - q0[1])
                dq_other = max(abs(q1[0] - q0[0]), abs(q1[2] - q0[2]), abs(q1[3] - q0[3]))
                dur = max(dur, 0.40, dq_j2 / 1.15, dq_other / 1.75)
            else:
                dur = max(dur, 0.90)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        goal.goal_tolerance = [
            JointTolerance(name='joint1', position=0.0873),
            JointTolerance(name='joint2', position=0.0873),
        ]
        if q0 is None or steps <= 1:
            pt = JointTrajectoryPoint()
            pt.positions = q1
            pt.velocities = [0.0] * 4
            pt.time_from_start = BuiltinDuration(sec=int(dur), nanosec=int((dur - int(dur)) * 1e9))
            goal.trajectory.points = [pt]
        else:
            pts = []
            for i in range(1, steps + 1):
                s = i / float(steps)
                u = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                du = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / dur
                t = dur * s
                pt = JointTrajectoryPoint()
                pt.positions = [q0[k] + (q1[k] - q0[k]) * u for k in range(4)]
                pt.velocities = [(q1[k] - q0[k]) * du for k in range(4)]
                pt.time_from_start = BuiltinDuration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
                pts.append(pt)
            goal.trajectory.points = pts
        gh = wait_future(self.arm_client.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            return False, 'rejected'
        result = wait_future(gh.get_result_async(), dur + 12.0)
        if result is not None and int(result.status) == 4:
            return True, 'status=4'
        # Over lossy/high-RTT Wi-Fi, FollowJointTrajectory result packets can drop even when the
        # Pi arm_controller completed the trajectory cleanly. Verify actual /joint_states before failing!
        deadline = time.monotonic() + 2.0
        max_err = 999.0
        while True:
            with self.lock:
                q_cur = [self.joints[n] for n in ARM_JOINTS] if all(n in self.joints for n in ARM_JOINTS) else None
            if q_cur is not None:
                max_err = max(abs(q_cur[k] - q1[k]) for k in range(4))
                if max_err <= 0.085:
                    return True, f'reached_via_joint_states(err={max_err:.3f}rad)'
            if time.monotonic() >= deadline:
                break
            time.sleep(0.10)
        return False, f'status={result.status if result else "timeout"} err={max_err:.3f}rad'

    def _send_gripper(self, position: float, duration: float = 0.55):
        max_open = 0.0185 if not self.sim_time else 0.020
        pos = max(-0.010, min(max_open, float(position)))
        if not self.gripper_client.wait_for_server(timeout_sec=10.0):
            return False, None
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [GRIPPER_JOINT]
        pt = JointTrajectoryPoint()
        pt.positions = [pos]
        dur = max(0.2, float(duration))
        pt.time_from_start = BuiltinDuration(sec=int(dur), nanosec=int((dur - int(dur)) * 1e9))
        goal.trajectory.points = [pt]
        gh = wait_future(self.gripper_client.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            return False, None
        wait_future(gh.get_result_async(), dur + 8.0)
        time.sleep(0.30 if not self.sim_time else 0.15)
        return True, self.joint_summary()['gripper']

    def move_joints(self, joints, duration: float = 0.85):
        if len(joints) != 4:
            return {'ok': False, 'message': 'joints must have 4 values [j1, j2, j3, j4]'}
        ok, detail = self._send_smooth_arm(joints, duration=duration)
        self._wait_fresh_wrist(timeout=2.4, settle_s=0.35, require_wrist=True)
        res = self.observe(wait_sec=1.0)
        res['ok'] = ok
        res['message'] = f'move_joints {detail} target={[round(float(v), 3) for v in joints]}'
        return res

    def move_arm(self, x=None, y=None, z=None, pitch=None, joints=None, preset=None, duration: float = 0.85):
        presets = {
            'stow': [0.0, -1.31, 1.05, 0.26],
            'carry': [0.0, -0.747, 0.648, 0.099],
            'look_down': [0.0, -0.50, -0.10, 1.15],
            'look_back': [-2.80, -0.9173, 0.5952, 0.9403],
        }
        if preset is not None:
            if preset not in presets:
                return {'ok': False, 'message': f'unknown preset {preset} (use stow, carry, or look_down)'}
            # Never fold to stow while holding an item (held item drops into LiDAR plane z=13.8cm and blocks Nav2!)
            eff_preset = 'carry' if (preset == 'stow' and getattr(self, '_holding_item', False)) else preset
            # Open gripper before look_down/look_back when not holding an item so closed jaws never block D435 RGB/Depth
            if eff_preset in ('look_down', 'look_back') and not getattr(self, '_holding_item', False):
                g_cur = (self.joint_summary() or {}).get('gripper')
                if g_cur is None or g_cur < 0.015:
                    self._send_gripper(0.0185, duration=0.45)
            res = self.move_joints(presets[eff_preset], duration=duration)
            if eff_preset != preset:
                res['message'] = f'move_arm(stow->carry kept while holding item): ' + str(res.get('message', ''))
            if eff_preset in ('stow', 'carry'):
                res['images'] = []
            res['message'] = f'move_arm preset={preset} -> ' + res['message']
            return res
        if joints is not None:
            return self.move_joints(joints, duration=duration)
        if x is None or y is None or z is None:
            return {'ok': False, 'message': 'move_arm requires either preset ("stow"|"carry"), joints[4], or (x, y, z)'}
        tx, ty, tz = float(x), float(y), float(z)
        wall_note = ''
        if self._holding_item and tz >= 0.18:
            r_req = math.hypot(tx, ty)
            if r_req > 0.16:
                wall_d = self._lidar_wall_dist_along(math.atan2(ty, tx), half_cone=0.18)
                if wall_d is not None and wall_d < 0.65:
                    max_r = max(0.16, wall_d - 0.11)
                    if r_req > max_r:
                        sc = max_r / r_req
                        tx, ty = tx * sc, ty * sc
                        wall_note = f' [wall_guard r={r_req:.3f}->{max_r:.3f}m, wall={wall_d:.3f}m]'
        q, solved_pitch = solve_arm_auto_pitch(tx, ty, tz, pitch)
        if q is None:
            return {'ok': False, 'message': f'IK unreachable for ({tx:.3f}, {ty:.3f}, {tz:.3f}) pitch={pitch}{wall_note}'}
        if not self.sim_time:
            q = compensate_gravity_sag(q, payload_kg=0.04 if self._holding_item else 0.0)
        # Dynamic 2-stage high-arc wall-clearing trajectory when carrying an item to an off-center/side overhead bin drop:
        # 1) Swing joint1 at high carry height (z~0.30 m > 16 cm bin wall) toward target bin direction
        # 2) Extend smoothly onto exact bin-center drop pose (x, y, z)
        cur_arm = self.joint_summary().get('arm')
        arc_note = ''
        if self._holding_item and tz >= 0.20 and cur_arm is not None and abs(q[0] - cur_arm[0]) > 0.22:
            q_high_swing = [float(q[0]), -0.747, 0.648, 0.099]
            if arm_self_collision(q_high_swing) is None:
                ok_sw, _ = self._send_smooth_arm(q_high_swing, duration=max(0.50, float(duration) * 0.70))
                if ok_sw:
                    arc_note = f' [high_arc_swing j1={q[0]:+.2f}rad]'
        res = self.move_joints(q, duration=duration)
        res['message'] = f'move_arm ({tx:.3f}, {ty:.3f}, {tz:.3f}, pitch={solved_pitch:.3f}){wall_note}{arc_note} -> ' + res['message']
        return res

    def set_gripper(self, position: float, duration: float = 0.55):
        ok, measured = self._send_gripper(position, duration=duration)
        if float(position) >= 0.012:
            self._holding_item = False
        elif float(position) < 0.0 and measured is not None and (-0.0065 < measured < 0.014):
            self._holding_item = True
        res = self.observe(wait_sec=0.5, include_images=False)
        res['ok'] = ok
        res['message'] = f'set_gripper target={float(position):.4f} measured={measured}'
        return res

    def move_robot(
        self,
        angle: float = 0.0,
        distance: float = 0.0,
        speed: float = 0.18,
        rot_speed: float = 0.75,
        stop_dist: float = 0.20,
        ignore_lidar: bool = False,
        arm_preset=None,
        arm_joints=None,
        arm_x=None,
        arm_y=None,
        arm_z=None,
        arm_pitch=None,
        arm_duration: float = 0.85,
        gripper=None,
        gripper_duration: float = 0.45,
    ):
        """Unified whole-body motion: move base (rotate/drive), arm (preset/joints/IK), and gripper CONCURRENTLY."""
        angle = float(angle)
        distance = float(distance)
        has_base = (abs(angle) > 0.02) or (abs(distance) > 0.008)
        has_arm = (arm_preset is not None) or (arm_joints is not None) or (arm_x is not None and arm_y is not None and arm_z is not None)
        has_grip = (gripper is not None)
        if not (has_base or has_arm or has_grip):
            res = self.observe(wait_sec=0.8)
            res['ok'] = True
            res['message'] = 'move_robot: no motion requested'
            return res

        # Pre-validate arm target synchronously so invalid IK fails fast without moving base
        arm_q = None
        arm_tag = ''
        if has_arm:
            presets = {
                'stow': [0.0, -1.31, 1.05, 0.26],
                'carry': [0.0, -0.747, 0.648, 0.099],
                'look_down': [0.0, -0.50, -0.10, 1.15],
                'look_back': [-2.80, -0.9173, 0.5952, 0.9403],
            }
            if arm_preset is not None:
                if arm_preset not in presets:
                    return {'ok': False, 'message': f'move_robot: unknown arm_preset {arm_preset}'}
                arm_q = presets[arm_preset]
                arm_tag = f'preset={arm_preset}'
            elif arm_joints is not None:
                if len(arm_joints) != 4:
                    return {'ok': False, 'message': 'move_robot: arm_joints must have 4 values'}
                arm_q = [float(v) for v in arm_joints]
                arm_tag = f'joints={[round(v, 3) for v in arm_q]}'
            else:
                tx, ty, tz = float(arm_x), float(arm_y), float(arm_z)
                if self._holding_item and tz >= 0.18:
                    r_req = math.hypot(tx, ty)
                    if r_req > 0.16:
                        wall_d = self._lidar_wall_dist_along(math.atan2(ty, tx), half_cone=0.18)
                        if wall_d is not None and wall_d < 0.65:
                            max_r = max(0.16, wall_d - 0.11)
                            if r_req > max_r:
                                sc = max_r / r_req
                                tx, ty = tx * sc, ty * sc
                q, solved_pitch = solve_arm_auto_pitch(tx, ty, tz, arm_pitch)
                if q is None:
                    return {'ok': False, 'message': f'move_robot: arm IK unreachable for ({tx:.3f}, {ty:.3f}, {tz:.3f}) pitch={arm_pitch}'}
                if not self.sim_time:
                    q = compensate_gravity_sag(q, payload_kg=0.04 if self._holding_item else 0.0)
                arm_q = q
                arm_tag = f'ik=({tx:.3f},{ty:.3f},{tz:.3f},p={solved_pitch:.2f})'

        results = {}
        threads = []

        if has_base:
            def _run_base():
                parts = []
                ok_b = True
                if abs(angle) > 0.02:
                    rot_stop = 0.0 if ignore_lidar or float(stop_dist) <= 0.0 else min(0.14, float(stop_dist))
                    r_ok, r_msg = self._wheel_rotate(angle, speed=float(rot_speed), stop_dist=rot_stop, ignore_lidar=ignore_lidar)
                    parts.append(r_msg)
                    if not r_ok:
                        results['base'] = (False, ' -> '.join(parts))
                        return
                if abs(distance) > 0.008:
                    d_ok, d_msg = self._wheel_drive(distance, speed=float(speed), stop_dist=float(stop_dist), ignore_lidar=ignore_lidar)
                    parts.append(d_msg)
                    ok_b = d_ok
                results['base'] = (ok_b, ' -> '.join(parts))
            threads.append(threading.Thread(target=_run_base, daemon=True))

        if has_arm:
            def _run_arm():
                ok_a, det_a = self._send_smooth_arm(arm_q, duration=float(arm_duration))
                results['arm'] = (ok_a, f'{arm_tag} ({det_a})')
            threads.append(threading.Thread(target=_run_arm, daemon=True))

        if has_grip:
            def _run_grip():
                g_pos = float(gripper)
                ok_g, measured = self._send_gripper(g_pos, duration=float(gripper_duration))
                if g_pos >= 0.012:
                    self._holding_item = False
                elif g_pos < 0.0 and measured is not None and (-0.0065 < measured < 0.014):
                    self._holding_item = True
                results['gripper'] = (ok_g, f'target={g_pos:.4f} measured={measured}')
            threads.append(threading.Thread(target=_run_grip, daemon=True))

        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self._wait_fresh_wrist(timeout=2.4, settle_s=0.35, require_wrist=has_arm)
        res = self.observe(wait_sec=0.9)
        all_ok = all(v[0] for v in results.values())
        summary = ' | '.join(f'{k}={v[1]}' for k, v in results.items())
        res['ok'] = all_ok
        res['message'] = f'move_robot ({summary})'
        return res

    def _plan_cartesian_line(self, p0, p1, pitch: float, steps: int = 8):
        qs = []
        cur_p = float(pitch)
        for i in range(1, steps + 1):
            s = i / float(steps)
            u = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            px = p0[0] + (p1[0] - p0[0]) * u
            py = p0[1] + (p1[1] - p0[1]) * u
            pz = p0[2] + (p1[2] - p0[2]) * u
            q, cur_p = solve_arm_auto_pitch(px, py, pz, cur_p)
            if q is None:
                return None, f'cartesian IK failed at step {i}/{steps}'
            if not self.sim_time:
                q = compensate_gravity_sag(q, payload_kg=0.04 if self._holding_item else 0.0)
            qs.append((s, q))
        return qs, 'ok'

    def _send_cartesian_line(self, p0, p1, pitch: float, duration: float = 0.65, steps: int = 8, preplanned=None):
        if not self.arm_client.wait_for_server(timeout_sec=10.0):
            return False, 'arm_controller unavailable'
        if preplanned is not None:
            qs = preplanned
        else:
            qs, err = self._plan_cartesian_line(p0, p1, pitch, steps=steps)
            if qs is None:
                return False, err
        dur = max(0.3, float(duration))
        if not self.sim_time:
            dur = max(dur, 0.85)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        goal.goal_tolerance = [
            JointTolerance(name='joint1', position=0.0873),
            JointTolerance(name='joint2', position=0.0873),
        ]
        pts = []
        for idx, (s, q) in enumerate(qs):
            t = dur * s
            pt = JointTrajectoryPoint()
            pt.positions = q
            if idx == len(qs) - 1:
                pt.velocities = [0.0] * 4
            else:
                q_next = qs[idx + 1][1]
                dt = dur / float(steps)
                pt.velocities = [(q_next[k] - q[k]) / dt for k in range(4)]
            pt.time_from_start = BuiltinDuration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            pts.append(pt)
        goal.trajectory.points = pts
        q_final = list(pts[-1].positions)
        gh = wait_future(self.arm_client.send_goal_async(goal), 10.0)
        if gh is None:
            time.sleep(0.25)
            gh = wait_future(self.arm_client.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            return False, 'rejected'
        result = wait_future(gh.get_result_async(), dur + 10.0)
        if result is not None and int(result.status) == 4:
            return True, 'status=4'
        # Over lossy/high-RTT Wi-Fi, FollowJointTrajectory result packets can drop even when the
        # Pi arm_controller completed the entry cleanly. Verify actual /joint_states before failing!
        deadline = time.monotonic() + 2.0
        max_err = 999.0
        while True:
            with self.lock:
                q_cur = [self.joints[n] for n in ARM_JOINTS] if all(n in self.joints for n in ARM_JOINTS) else None
            if q_cur is not None:
                max_err = max(abs(q_cur[k] - q_final[k]) for k in range(4))
                if max_err <= 0.085:
                    return True, f'reached_via_joint_states(err={max_err:.3f}rad)'
            if time.monotonic() >= deadline:
                break
            time.sleep(0.10)
        return False, f'status={result.status if result else "timeout"} err={max_err:.3f}rad'

    def _send_joint_waypoints(self, waypoints, duration: float = 1.45):
        """Send an explicit multi-waypoint joint trajectory (e.g. cuRobo 20Hz dome-arc keyframes)."""
        if not self.arm_client.wait_for_server(timeout_sec=10.0):
            return False, 'arm_controller unavailable'
        wps = [[float(v) for v in q] for q in waypoints]
        if not wps:
            return False, 'empty waypoints'
        cur = self.joint_summary().get('arm')
        if cur is not None:
            # Prepend current state if first waypoint is noticeably away
            if max(abs(wps[0][k] - cur[k]) for k in range(4)) > 0.04:
                wps = [[float(v) for v in cur]] + wps
        n = len(wps)
        dur = max(0.55, float(duration))
        if not self.sim_time:
            dur = max(dur, 0.95)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        goal.goal_tolerance = [
            JointTolerance(name='joint1', position=0.0873),
            JointTolerance(name='joint2', position=0.0873),
        ]
        pts = []
        dt = dur / float(max(1, n - 1))
        for idx, q in enumerate(wps):
            t = 0.0 if idx == 0 else dur * (idx / float(max(1, n - 1)))
            if idx == 0 and n > 1:
                continue  # controller starts from current state
            pt = JointTrajectoryPoint()
            pt.positions = q
            if idx == n - 1:
                pt.velocities = [0.0] * 4
            else:
                q_prev = wps[idx - 1]
                q_next = wps[idx + 1]
                pt.velocities = [(q_next[k] - q_prev[k]) / (2.0 * dt) for k in range(4)]
            pt.time_from_start = BuiltinDuration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            pts.append(pt)
        goal.trajectory.points = pts
        q_final = list(pts[-1].positions)
        gh = wait_future(self.arm_client.send_goal_async(goal), 10.0)
        if gh is None:
            time.sleep(0.25)
            gh = wait_future(self.arm_client.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            return False, 'rejected'
        result = wait_future(gh.get_result_async(), dur + 10.0)
        if result is not None and int(result.status) == 4:
            return True, 'status=4'
        # Over lossy/high-RTT Wi-Fi, FollowJointTrajectory result packets can drop even when the
        # Pi arm_controller completed the entry cleanly. Verify actual /joint_states before failing!
        deadline = time.monotonic() + 2.0
        max_err = 999.0
        while True:
            with self.lock:
                q_cur = [self.joints[n] for n in ARM_JOINTS] if all(n in self.joints for n in ARM_JOINTS) else None
            if q_cur is not None:
                max_err = max(abs(q_cur[k] - q_final[k]) for k in range(4))
                if max_err <= 0.085:
                    return True, f'reached_via_joint_states(err={max_err:.3f}rad)'
            if time.monotonic() >= deadline:
                break
            time.sleep(0.10)
        return False, f'status={result.status if result else "timeout"} err={max_err:.3f}rad'

    def grasp_at(self, x: float, y: float, z: float, pitch=None, pregrasp_back: float = 0.06, lift_z: float = 0.10):
        x, y, z = float(x), float(y), float(z)
        if self.sim_time and z <= 0.040:
            # Real XM430 gravity compliance droops ~11mm below nominal IK z;
            # Isaac Sim has stiff drives, so compensate low floor grasps for flat items (18.5mm paper).
            z = max(0.018, z - 0.011)
        r_arm = math.hypot(x - BASE_X, y)
        # Auto micro-backup if target is TOO CLOSE to front bumper (0.08 < x < 0.148, |y| < 0.165)
        auto_note = ''
        if 0.08 < x < 0.148 and abs(y) < 0.165:
            rear_d = self.lidar_min_in_cone('back')
            want_back = min(0.07, max(0.04, 0.165 - x))
            # Pre-check that backing up won't push target beyond 0.270m arm reach (avoids moving robot & invalidating coords!)
            if math.hypot((x + want_back) - BASE_X, y) > 0.270:
                want_back = 0.0
            if want_back >= 0.02 and (rear_d is None or rear_d >= want_back + 0.14):
                p0 = self.lookup_pose('odom')
                ok_b, _ = self._wheel_drive(-want_back, speed=0.08, stop_dist=0.14, ignore_lidar=False)
                p1 = self.lookup_pose('odom')
                backed = math.hypot(p1['x'] - p0['x'], p1['y'] - p0['y']) if (p0 and p1) else (want_back if ok_b else 0.0)
                if backed > 0.005:
                    x += backed
                    r_arm = math.hypot(x - BASE_X, y)
                    auto_note = f' [auto_back={backed:.3f}m]'
            elif want_back >= 0.02:
                return {'ok': False, 'message': f'grasp_at TOO CLOSE to chassis (x={x:.3f}m < 0.148m) and rear blocked ({rear_d:.2f}m); back up or pivot away before grasping.'}
        # Auto micro-approach for targets slightly out of reach (0.275 < r <= 0.365m) roughly in front:
        # Target r_arm=0.245m (x>=0.165m) so auto_step NEVER pushes target into chassis-close zone (x<0.148m)!
        if 0.275 < r_arm <= 0.365 and x > 0.175 and abs(y) <= 0.12:
            want_step = min(0.14, max(0.03, r_arm - 0.245), max(0.0, x - 0.165))
            if want_step >= 0.02:
                p0 = self.lookup_pose('odom')
                ok_d, d_msg = self._wheel_drive(want_step, speed=0.08, stop_dist=0.15, ignore_lidar=False)
                p1 = self.lookup_pose('odom')
                moved = math.hypot(p1['x'] - p0['x'], p1['y'] - p0['y']) if (p0 and p1) else (want_step if ok_d else 0.0)
                if moved > 0.005:
                    x -= moved
                    r_arm = math.hypot(x - BASE_X, y)
                    auto_note += f' [auto_step={moved:.3f}m]'
        if r_arm > 0.275:
            dist = round(max(0.04, r_arm - 0.220), 3)
            return {
                'ok': False,
                'message': (
                    f'grasp_at target too far (r={r_arm:.3f}m > 0.275m, x={x:.3f}m, y={y:.3f}m){auto_note} — '
                    f'move ~{int(round(dist*1000))}mm closer so r<=0.275m (target r~0.22m). '
                    'Grasping from ANY side/angle via joint1 (+-152 deg) is preferred!'
                ),
            }
        q_target, p_sol = solve_arm_auto_pitch(x, y, z, pitch)
        if q_target is None:
            if x < 0.15 and abs(y) < 0.17:
                return {'ok': False, 'message': f'grasp_at TOO CLOSE to chassis ({x:.3f}, {y:.3f}, {z:.3f}) pitch={pitch}. Back up ~60mm first!'}
            dist = round(max(0.04, r_arm - 0.220), 3)
            return {'ok': False, 'message': f'grasp_at IK unreachable for ({x:.3f}, {y:.3f}, {z:.3f}) pitch={pitch}. Move ~{int(round(dist*1000))}mm closer (any side/angle via joint1 is fine).'}

        mp_grasp = self._base_xy_to_map(x, y)
        if mp_grasp is not None:
            self._set_trash_status_near_map(mp_grasp[0], mp_grasp[1], radius=0.25, status='approaching')

        # Direct AI-specified Cartesian pregrasp + 8-step line entry (no hidden cuRobo Z/pitch override)
        az = math.atan2(y, x - BASE_X)
        back = max(0.03, min(0.10, float(pregrasp_back)))
        is_upright_front = (pitch is not None and float(pitch) <= 0.50) or (pitch is None and p_sol <= 0.50)
        if is_upright_front:
            # Prefer horizontal front entry; if target is very close to chassis (x~0.16-0.18m),
            # fall back to high-deck clearance pregrasp so pregrasp never collides with Waffle chassis (x<=0.142m)!
            candidates = [
                (x - back * math.cos(az), y - back * math.sin(az), z),
                (x - 0.04 * math.cos(az), y - 0.04 * math.sin(az), z),
                (x - 0.03 * math.cos(az), y - 0.03 * math.sin(az), z),
                (x - 0.02 * math.cos(az), y - 0.02 * math.sin(az), max(z, 0.145)),
                (x, y, z + 0.075),
            ]
        else:
            # Prefer straight vertical top-down entry for lying objects so fingers never scrape across the carpet
            candidates = [
                (x, y, z + 0.080),
                (x - 0.02 * math.cos(az), y - 0.02 * math.sin(az), z + 0.095),
                (x - 0.04 * math.cos(az), y - 0.04 * math.sin(az), z + 0.075),
                (x - back * math.cos(p_sol) * math.cos(az), y - back * math.cos(p_sol) * math.sin(az), z + back * math.sin(p_sol)),
            ]
        q_pre = None
        px = py = pz = 0.0
        entry_qs = None
        for cpx, cpy, cpz in candidates:
            cq, cp = solve_arm_auto_pitch(cpx, cpy, cpz, p_sol)
            if cq is None:
                continue
            plan_qs, _ = self._plan_cartesian_line((cpx, cpy, cpz), (x, y, z), cp, steps=8)
            if plan_qs is not None:
                px, py, pz, q_pre, entry_qs = cpx, cpy, cpz, cq, plan_qs
                break
        if q_pre is None or entry_qs is None:
            ang = round(math.atan2(y, max(0.05, x)), 3)
            dist = round(max(0.0, math.hypot(x, y) - 0.24), 3)
            return {'ok': False, 'message': f'grasp_at safe pregrasp/entry unreachable for ({x:.3f}, {y:.3f}, {z:.3f}). Move closer first: move_base(angle={ang}, distance={dist}).'}
        if not self.sim_time:
            q_pre = compensate_gravity_sag(q_pre, payload_kg=0.0)
        q_lift, _ = solve_arm_auto_pitch(x, y, z + max(0.05, float(lift_z)), p_sol)
        if q_lift is None:
            q_lift, _ = solve_arm_auto_pitch(0.10, 0.0, 0.30, 0.0)
        if q_lift is not None and not self.sim_time:
            q_lift = compensate_gravity_sag(q_lift, payload_kg=0.04)

        mp_grasp = self._base_xy_to_map(x, y)
        if mp_grasp is not None:
            self._set_trash_status_near_map(mp_grasp[0], mp_grasp[1], radius=0.25, status='approaching')

        # Full maximum jaw opening (skip if already open to save ~0.5s)
        cur_jaw = self.joint_summary().get('gripper')
        if cur_jaw is None or cur_jaw < 0.0175:
            self._send_gripper(0.0185, duration=0.35)
        ok_pre, det_pre = self._send_smooth_arm(q_pre, duration=0.55)
        if not ok_pre:
            res = self.observe(wait_sec=0.5)
            res['ok'] = False
            res['message'] = f'grasp_at pregrasp failed ({det_pre})'
            return res
        ok_in, det_in = self._send_cartesian_line((px, py, pz), (x, y, z), p_sol, duration=0.50, preplanned=entry_qs)
        if not ok_in:
            res = self.observe(wait_sec=0.5)
            res['ok'] = False
            res['message'] = f'grasp_at entry failed ({det_in})'
            return res
        # Smooth, firm grip close (0.65s) so lightweight bottles/cans are not kicked out
        _, measured = self._send_gripper(-0.0084, duration=0.65)
        # Empty closed gripper reads ~-0.0083..-0.0085m; -0.0070m (~2.8mm) catches true empty closes
        # without falsely dropping thin/crushed paper cartons or PET bottles (~4-6mm).
        min_jaw = -0.0070
        grasped = measured is not None and measured > min_jaw
        if grasped:
            if q_lift is not None:
                self._send_smooth_arm(q_lift, duration=0.65)
            # High Carry Tuck above LiDAR plane (base_scan z=0.138m) and Pi camera (z=0.081m)
            q_tuck, _ = solve_arm_auto_pitch(0.10, 0.0, 0.30, 0.0)
            if q_tuck is not None:
                self._send_smooth_arm(q_tuck, duration=0.75)
            post_jaw = self.joint_summary()['gripper']
            if post_jaw is not None and post_jaw <= min_jaw:
                grasped = False
                measured = post_jaw
        if not grasped:
            # Never leave closed gripper down on the floor blocking D435: open jaws and return to look_down for clean re-observation
            self._send_gripper(0.0185, duration=0.45)
            if q_lift is not None:
                self._send_smooth_arm(q_lift, duration=0.40)
            self._send_smooth_arm([0.0, -0.50, -0.10, 1.15], duration=0.70)
            self._wait_fresh_wrist(timeout=2.0, settle_s=0.30, require_wrist=True)
        if mp_grasp is not None:
            self._set_trash_status_near_map(mp_grasp[0], mp_grasp[1], radius=0.25, status='picked' if grasped else 'candidate')
            if grasped:
                self._mark_item_picked_near_map(mp_grasp[0], mp_grasp[1], radius=0.30)
        self._holding_item = bool(grasped)
        res = self.observe(wait_sec=0.4)
        res['ok'] = grasped
        res['message'] = (
            f'grasp_at {"grasped_and_tucked" if grasped else "empty_close (re-opened & returned to look_down)"} at ({x:.3f}, {y:.3f}, {z:.3f}, pitch={p_sol:.3f}) '
            f'gripper={measured}'
        )
        return res

    @staticmethod
    def _stitch_cylindrical_panorama(frames_with_angles, fx: float = 610.0, fy: float = 610.0, cx: float = 320.0, cy: float = 240.0):
        """Warp wrist frames onto a common cylinder using exact joint1 yaw + camera intrinsics and feather-blend overlaps."""
        if not frames_with_angles:
            return None
        if len(frames_with_angles) == 1:
            return frames_with_angles[0][1]

        # Scale frames to 480x360 for crisp, fast cylindrical stitching
        target_w, target_h = 480, 360
        orig_h, orig_w = frames_with_angles[0][1].shape[:2]
        sx, sy = target_w / float(orig_w), target_h / float(orig_h)
        f = float(fx) * sx
        fy_s = float(fy) * sy
        cx_s, cy_s = float(cx) * sx, float(cy) * sy

        # Precompute inverse cylindrical map (common for all frames)
        ys, xs = np.mgrid[0:target_h, 0:target_w].astype(np.float32)
        theta = (xs - cx_s) / f
        h_cyl = (ys - cy_s) / fy_s
        x_src = f * np.tan(theta) + cx_s
        y_src = (fy_s * h_cyl) / np.cos(theta) + cy_s
        valid_mask = (x_src >= 0) & (x_src <= target_w - 1) & (y_src >= 0) & (y_src <= target_h - 1)
        mask_f = valid_mask.astype(np.float32)

        # Sort left-to-right (descending joint1: +left -> 0 front -> -right)
        ordered = sorted(frames_with_angles, key=lambda item: -item[0])
        warped_list = []
        for j1, rgb, tags in ordered:
            small = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
            warped = cv2.remap(small, x_src, y_src, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            warped_list.append((j1, warped, tags))

        # Initial horizontal placement from exact servo angle delta (-f * delta_j1)
        j1_left = warped_list[0][0]
        offsets = []
        cum_dy = 0.0
        roi_y0 = 10
        roi_y1 = max(40, int(0.62 * target_h))  # Exclude stationary gripper at bottom 38%
        tpl_w = max(32, int(0.24 * target_w))
        tpl_x0 = max(0, target_w - tpl_w - 10)

        for idx, (j1, warped, tags) in enumerate(warped_list):
            if idx == 0:
                offsets.append((0, 0))
                continue

            prev_j1, prev_w, _ = warped_list[idx - 1]
            prev_x, prev_y = offsets[-1]
            nom_step_px = max(24, int(round(-f * (j1 - prev_j1))))
            step_px = nom_step_px

            try:
                gray_prev = cv2.cvtColor(prev_w[roi_y0:roi_y1, :], cv2.COLOR_RGB2GRAY)
                gray_cur = cv2.cvtColor(warped[roi_y0:roi_y1, :], cv2.COLOR_RGB2GRAY)
                tpl = gray_prev[:, tpl_x0:tpl_x0 + tpl_w]
                # Only refine shift when template has real visual texture (not uniform grey carpet)
                if tpl.shape[1] >= 24 and float(np.std(tpl)) > 14.0 and gray_cur.shape[1] > tpl.shape[1] + 8:
                    res = cv2.matchTemplate(gray_cur, tpl, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    cand_step = tpl_x0 - int(max_loc[0])
                    if max_val >= 0.55 and abs(cand_step - nom_step_px) <= 28:
                        step_px = cand_step
            except Exception:
                pass

            offsets.append((prev_x + int(round(step_px)), int(round(-cum_dy))))

        min_x = min(ox for ox, _ in offsets)
        min_y = min(oy for _, oy in offsets)
        max_x = max(ox + target_w for ox, _ in offsets)
        max_y = max(oy + target_h for _, oy in offsets)
        ruler_h = 26
        canvas_w = max(target_w, max_x - min_x)
        canvas_h = max(target_h, max_y - min_y)

        # Sharp winner-takes-all center priority (tiny 14px seam feather) so parallax overlap NEVER causes double-exposure ghosting!
        u_dist = np.abs(np.linspace(-1.0, 1.0, target_w, dtype=np.float32))
        wx = np.exp(-6.0 * (u_dist ** 4))[None, :] * np.ones((target_h, 1), dtype=np.float32)
        wx[:, :14] *= np.linspace(0.0, 1.0, 14, dtype=np.float32)[None, :]
        wx[:, -14:] *= np.linspace(1.0, 0.0, 14, dtype=np.float32)[None, :]
        weight_map = (wx * mask_f)[..., None]
        # Hard-winner blend (power 6 sharpening) keeps each pixel from a single crisp frame while feathering only the 12px seam
        weight_map = np.power(np.maximum(weight_map, 0.0), 6.0)

        acc = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
        wsum = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
        for (j1, warped, _), (ox, oy) in zip(warped_list, offsets):
            x0, y0 = ox - min_x, oy - min_y
            acc[y0:y0 + target_h, x0:x0 + target_w] += warped.astype(np.float32) * weight_map
            wsum[y0:y0 + target_h, x0:x0 + target_w] += weight_map

        stitched = np.clip(acc / np.maximum(wsum, 1e-5), 0, 255).astype(np.uint8)

        # Add compact angle ruler bar at the top (so Codex can read exact yaw angles across the seamless panorama)
        out = np.zeros((canvas_h + ruler_h, canvas_w, 3), dtype=np.uint8)
        out[:ruler_h, :] = (22, 24, 30)
        out[ruler_h:, :] = stitched
        for (j1, _, tags), (ox, oy) in zip(warped_list, offsets):
            cx_px = ox - min_x + target_w // 2
            deg = math.degrees(j1)
            txt = f'{deg:+.0f}deg' + (' FRONT' if abs(deg) < 5 else '')
            if tags:
                txt += ' [T:' + ','.join(str(t['id']) for t in tags) + ']'
            cv2.line(out, (cx_px, ruler_h - 6), (cx_px, ruler_h), (0, 220, 255), 2)
            tx = max(4, min(canvas_w - 110, cx_px - 36))
            cv2.putText(out, txt, (tx, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 255), 1, cv2.LINE_AA)

        # Cap max width to 3072 px so far items (paper pack, PET, AprilTags) stay sharp for vision models
        if out.shape[1] > 3072:
            scale = 3072.0 / out.shape[1]
            out = cv2.resize(out, (3072, max(200, int(round(out.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
        return out

    def scan_panorama(self, angles=None, stow_after: bool = True, sweep_speed_rad_s: float = 0.45):
        if not angles:
            # 12 dense views (~28 deg step << 55.6 deg HFOV) so occasional Wi-Fi frame drops never leave black gaps!
            angles = [round(2.68 - i * (5.36 / 11.0), 3) for i in range(12)]
        angles = [max(-2.72, min(2.72, float(a))) for a in angles]
        sweep_speed_rad_s = max(0.15, min(2.0, float(sweep_speed_rad_s)))
        if not self.arm_client.wait_for_server(timeout_sec=10.0):
            return {'ok': False, 'message': '/arm_controller/follow_joint_trajectory unavailable'}
        cur_grip = self.joint_summary().get('gripper')
        if (not self._holding_item) and (cur_grip is None or cur_grip < 0.015):
            # Empty closed/half-closed gripper blocks bottom-center camera view; open wide and wait to finish
            self._send_gripper(0.0185, duration=0.60)
            time.sleep(0.20)
        # Dual-tier continuous 360 panorama (non-stop sweep, 30 deg capture flags, zero blind spots):
        #  - Pass 1 (UPPER / FAR):  j2=-0.50, j3=-0.10, j4=+0.42 (+2.72 -> -2.72 rad continuous)
        #  - Pass 2 (LOWER / NEAR): j2=-0.9173, j3=+0.5952, j4=+0.9403 (-2.72 -> +2.72 rad continuous, reversed)
        fx, fy, cx, cy = 610.0, 610.0, 320.0, 240.0
        views = []

        def _capture_continuous_pass(j1_start, j1_end, milestones_rad, j2_p, j3_p, j4_p, tier_name, pass_speed=None):
            nonlocal fx, fy, cx, cy
            eff_speed = float(pass_speed) if pass_speed is not None else sweep_speed_rad_s
            with self.lock:
                rx_before_init = float(self.cams['wrist']['rgb_rx'])
            ok_init, det_init = self._send_smooth_arm([j1_start, j2_p, j3_p, j4_p], duration=1.60)
            if not ok_init:
                return None, f'panorama ({tier_name}) start move failed ({det_init})'
            # Wait for at least one fresh Wi-Fi frame AFTER reaching start pose so frame 0 is never stale
            if not self.sim_time:
                time.sleep(0.45)
                t_pre = time.monotonic()
                while time.monotonic() - t_pre < 1.50:
                    with self.lock:
                        if float(self.cams['wrist']['rgb_rx']) > rx_before_init:
                            break
                    time.sleep(0.03)
            else:
                time.sleep(0.10)
            with self.lock:
                cur_j1_0 = float(self.joints.get('joint1', j1_start))
            dq = abs(j1_end - cur_j1_0)
            total_t = max(0.8, dq / eff_speed)
            n_pts = 40
            v_sign = -1.0 if j1_end < cur_j1_0 else 1.0
            q_start = [cur_j1_0, j2_p, j3_p, j4_p]
            q_end = [j1_end, j2_p, j3_p, j4_p]

            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = ARM_JOINTS
            goal.goal_tolerance = [
                JointTolerance(name='joint1', position=0.15),
                JointTolerance(name='joint2', position=0.10),
            ]
            pts = []
            for i in range(1, n_pts + 1):
                frac = i / float(n_pts)
                pt = JointTrajectoryPoint()
                pt.positions = [q_start[k] + (q_end[k] - q_start[k]) * frac for k in range(4)]
                pt.velocities = [v_sign * eff_speed if i < n_pts else 0.0, 0.0, 0.0, 0.0]
                t_pt = total_t * frac
                pt.time_from_start = BuiltinDuration(sec=int(t_pt), nanosec=int((t_pt - int(t_pt)) * 1e9))
                pts.append(pt)
            goal.trajectory.points = pts
            gh = wait_future(self.arm_client.send_goal_async(goal), 5.0)
            if gh is None or not gh.accepted:
                return None, f'panorama ({tier_name}) continuous sweep rejected'

            # Record EVERY unique incoming Wi-Fi frame during the continuous sweep, with timestamped joint1
            # compensated for ~0.25s Wi-Fi camera pipeline latency so no frame is ever duplicated or misaligned.
            latency_comp_rad = (0.25 * eff_speed * v_sign) if not self.sim_time else 0.0
            raw_samples = []  # list of (j1_eff, rgb_msg, dep_msg, info_msg, dep_info, rx_now)
            last_rx = -1.0
            t_sweep = time.monotonic()
            max_wait = total_t + 1.5
            while (time.monotonic() - t_sweep) < max_wait:
                with self.lock:
                    cur_j1 = self.joints.get('joint1')
                    rx_now = float(self.cams['wrist']['rgb_rx'])
                    rgb_msg = self.cams['wrist']['rgb']
                    dep_msg = self.cams['wrist']['depth']
                    info_msg = self.cams['wrist']['rgb_info']
                    dep_info = self.cams['wrist']['depth_info'] or info_msg
                if cur_j1 is not None and rgb_msg is not None and rx_now > last_rx:
                    last_rx = rx_now
                    j1_eff = max(-2.75, min(2.75, float(cur_j1) - latency_comp_rad))
                    raw_samples.append((j1_eff, rgb_msg, dep_msg, info_msg, dep_info, rx_now))
                if cur_j1 is not None and abs(float(cur_j1) - j1_end) < 0.06 and (time.monotonic() - t_sweep) > total_t * 0.85:
                    # Wait 0.35s past motion end to catch final Wi-Fi frame at j1_end
                    t_tail = time.monotonic()
                    while time.monotonic() - t_tail < 0.35:
                        with self.lock:
                            rx_now = float(self.cams['wrist']['rgb_rx'])
                            rgb_msg = self.cams['wrist']['rgb']
                            dep_msg = self.cams['wrist']['depth']
                            info_msg = self.cams['wrist']['rgb_info']
                            dep_info = self.cams['wrist']['depth_info'] or info_msg
                        if rgb_msg is not None and rx_now > last_rx:
                            last_rx = rx_now
                            raw_samples.append((float(j1_end), rgb_msg, dep_msg, info_msg, dep_info, rx_now))
                        time.sleep(0.02)
                    break
                time.sleep(0.015)

            try:
                wait_future(gh.get_result_async(), 2.0)
            except Exception:
                pass
            time.sleep(0.10)

            # Pick the closest UNIQUE fresh frame for each target milestone (never duplicating a frame!)
            used_indices = set()
            pass_frames = []
            for target_j1 in milestones_rad:
                best_i = None
                best_err = 1e9
                for si, sample in enumerate(raw_samples):
                    if si in used_indices:
                        continue
                    err = abs(sample[0] - target_j1)
                    if err < best_err:
                        best_err = err
                        best_i = si
                if best_i is None:
                    continue
                used_indices.add(best_i)
                j1_val, rgb_msg, dep_msg, info_msg, dep_info, _ = raw_samples[best_i]
                if info_msg is not None and len(info_msg.k) >= 6 and float(info_msg.k[0]) > 10.0:
                    fx, fy = float(info_msg.k[0]), float(info_msg.k[4])
                    cx, cy = float(info_msg.k[2]), float(info_msg.k[5])
                rgb = decode_rgb(rgb_msg)
                tags = self._get_tags('wrist', rgb, info_msg)
                self._record_tags_to_bin_memory('wrist', tags, dep_msg, dep_info)
                self._auto_scan_depth_to_costmap(dep_msg, dep_info)
                pass_frames.append((j1_val, rgb, tags))
                views.append({'tier': tier_name, 'joint1_rad': round(j1_val, 3), 'deg': round(math.degrees(j1_val), 1), 'tags': tags})
            # Auto-patch any large angular gap (> 48 deg) caused by transient Wi-Fi frame drops
            if len(pass_frames) >= 2:
                sorted_j1 = sorted(f[0] for f in pass_frames)
                gap_targets = []
                for k in range(len(sorted_j1) - 1):
                    if (sorted_j1[k + 1] - sorted_j1[k]) > 0.84:
                        gap_targets.append(0.5 * (sorted_j1[k] + sorted_j1[k + 1]))
                for gt in gap_targets[:2]:
                    ok_g, _ = self._send_smooth_arm([gt, j2_p, j3_p, j4_p], duration=0.80)
                    if not ok_g:
                        continue
                    self._wait_fresh_wrist(timeout=1.4, settle_s=0.18, require_wrist=True)
                    with self.lock:
                        rgb_g = self.cams['wrist']['rgb']
                        dep_g = self.cams['wrist']['depth']
                        info_g = self.cams['wrist']['rgb_info']
                        dep_info_g = self.cams['wrist']['depth_info'] or info_g
                        j1_g = float(self.joints.get('joint1', gt))
                    if rgb_g is not None:
                        rgb_dec = decode_rgb(rgb_g)
                        tags_g = self._get_tags('wrist', rgb_dec, info_g)
                        self._record_tags_to_bin_memory('wrist', tags_g, dep_g, dep_info_g)
                        self._auto_scan_depth_to_costmap(dep_g, dep_info_g)
                        pass_frames.append((j1_g, rgb_dec, tags_g))
                        views.append({'tier': tier_name, 'joint1_rad': round(j1_g, 3), 'deg': round(math.degrees(j1_g), 1), 'tags': tags_g})
            return pass_frames, None

        # High-tucked 3-tier 360 panorama (ALL 3 tiers r_max=0.133m => rear=0.213m < 0.22m chassis, z_wr=0.347m zero deck occlusion):
        # - UPPER (-0.95, +0.30, +0.51): pitch=-8deg at slow 0.22 rad/s (minimal motion blur for far items & AprilTag bins)
        # - MID   (-0.95, +0.30, +0.82): pitch=+10deg at 0.45 rad/s (mid-range floor 0.55m..3.5m)
        # - LOWER (-0.9173, +0.5952, +0.9403): pitch=+35deg at 0.45 rad/s (near floor 0.19m..0.96m)
        frames_upper, err_u = _capture_continuous_pass(2.72, -2.72, angles, -0.95, 0.30, 0.51, 'upper_far', pass_speed=0.22)
        if err_u:
            return {'ok': False, 'message': err_u}
        frames_mid, err_m = _capture_continuous_pass(-2.72, 2.72, list(reversed(angles)), -0.95, 0.30, 0.82, 'mid_floor')
        if err_m:
            return {'ok': False, 'message': err_m}
        frames_lower, err_l = _capture_continuous_pass(2.72, -2.72, angles, -0.9173, 0.5952, 0.9403, 'lower_near')
        if err_l:
            return {'ok': False, 'message': err_l}
        if stow_after:
            self._send_smooth_arm([0.0, -1.31, 1.05, 0.26], duration=0.90)
            time.sleep(0.10)
        if not frames_upper and not frames_mid and not frames_lower:
            return {'ok': False, 'message': 'panorama failed: no wrist camera frames received', 'images': [], 'state': {}}

        rows = []
        for title, frs in (
            (f'UPPER (FAR: arena, partitions & bins) | {sweep_speed_rad_s:.2f} rad/s | pitch=-8deg',
             sorted(frames_upper, key=lambda x: x[0], reverse=True)),
            (f'MID (MID FLOOR: 0.55m..3.5m) | {sweep_speed_rad_s:.2f} rad/s | pitch=+10deg',
             sorted(frames_mid, key=lambda x: x[0], reverse=True)),
            (f'LOWER (NEAR FLOOR: 0.19m..0.96m) | {sweep_speed_rad_s:.2f} rad/s | pitch=+35deg',
             sorted(frames_lower, key=lambda x: x[0], reverse=True)),
        ):
            if not frs:
                continue
            p = self._stitch_cylindrical_panorama(frs, fx=fx, fy=fy, cx=cx, cy=cy)
            if p is None:
                continue
            bar = np.zeros((24, p.shape[1], 3), dtype=np.uint8)
            cv2.putText(bar, title, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
            rows.append(np.vstack([bar, p]))
        w_max = max(r.shape[1] for r in rows)
        aligned_rows = []
        for r in rows:
            if r.shape[1] < w_max:
                r = np.hstack([r, np.zeros((r.shape[0], w_max - r.shape[1], 3), dtype=np.uint8)])
            aligned_rows.append(r)
        pano = np.vstack(aligned_rows) if len(aligned_rows) > 1 else aligned_rows[0]
        pano_b64 = encode_jpeg_b64(pano, quality=92)
        return {
            'ok': True,
            'message': f'3-tier continuous 360 panorama stitched at {sweep_speed_rad_s:.2f} rad/s (upper={len(frames_upper)}, mid={len(frames_mid)}, lower={len(frames_lower)})',
            'images': [{'camera': 'wrist_panorama', 'jpeg': pano_b64}],
            'state': {
                'pose_map': self.lookup_pose('map'),
                'pose_odom': self.lookup_pose('odom'),
                'joints': self.joint_summary(),
                'scan_m': self.scan_sectors(),
                'views': views,
                'known_bins': self._known_bins_summary(),
            },
        }

    def inspect_bearing(self, yaw_deg: float, include_near: bool = True, stow_after: bool = False):
        """Aim motor 1 (joint1) directly at yaw_deg and take crisp stationary 640x480 FAR + NEAR (body-sweep) shots,
        updating Nav2 TrashMarkLayer costmap and AprilTag bin memory on both views."""
        if not self.arm_client.wait_for_server(timeout_sec=10.0):
            return {'ok': False, 'message': '/arm_controller/follow_joint_trajectory unavailable'}
        j1 = max(-2.75, min(2.75, math.radians(float(yaw_deg))))
        cur_grip = self.joint_summary().get('gripper')
        if (not self._holding_item) and (cur_grip is None or cur_grip < 0.015):
            self._send_gripper(0.0185, duration=0.40)

        poses = [('wrist_focus_far', (-0.95, 0.30, 0.65))]
        if include_near:
            # High-tucked near sweep (z_wr=0.31m clear of deck/LiDAR, r_max=0.133m inside chassis)
            poses.append(('wrist_focus_near', (-0.9173, 0.5952, 0.9403)))

        images = []
        costmap_added = 0
        all_tags = []
        for cam_label, (j2_p, j3_p, j4_p) in poses:
            ok_m, det_m = self._send_smooth_arm([j1, j2_p, j3_p, j4_p], duration=1.25 if cam_label.endswith('far') else 0.95)
            if not ok_m:
                return {'ok': False, 'message': f'inspect_bearing arm move failed ({cam_label}): {det_m}'}
            if not self.sim_time:
                t_arr = time.monotonic()
                prev_q = None
                still_hits = 0
                target_q = (j1, j2_p, j3_p, j4_p)
                while time.monotonic() - t_arr < 2.2:
                    with self.lock:
                        cur_q = [self.joints.get(n) for n in ARM_JOINTS]
                    if all(v is not None for v in cur_q):
                        cur_q = [float(v) for v in cur_q]
                        if all(abs(cur_q[k] - target_q[k]) <= 0.0873 for k in range(4)):
                            if prev_q is not None and all(abs(cur_q[k] - prev_q[k]) < 0.002 for k in range(4)):
                                still_hits += 1
                                if still_hits >= 3:
                                    break
                            else:
                                still_hits = 0
                        prev_q = cur_q
                    time.sleep(0.06)
                # Wait for a FRESH frame that arrives strictly AFTER arm motion has settled (zero Wi-Fi motion blur!)
                self._wait_fresh_wrist(timeout=2.5, settle_s=0.45, require_wrist=True)
            else:
                time.sleep(0.20)
            with self.lock:
                rgb_msg = self.cams['wrist']['rgb']
                dep_msg = self.cams['wrist']['depth']
                info_msg = self.cams['wrist']['rgb_info']
                dep_info = self.cams['wrist']['depth_info'] or info_msg
            if rgb_msg is None:
                continue
            rgb = decode_rgb(rgb_msg)
            tags = self._get_tags('wrist', rgb, info_msg)
            self._record_tags_to_bin_memory('wrist', tags, dep_msg, dep_info)
            costmap_added += int(self._auto_scan_depth_to_costmap(dep_msg, dep_info))
            all_tags.extend(tags)
            self._last_wrist_img_wh = (float(rgb.shape[1]), float(rgb.shape[0]))
            images.append({'camera': cam_label, 'jpeg': encode_jpeg_b64(rgb, quality=88)})
            if dep_msg is not None and (cam_label == 'wrist_focus_near' or not include_near):
                try:
                    images.append({'camera': f'{cam_label}_depth', 'jpeg': colorize_depth_b64(dep_msg, width=384, height=288)})
                except Exception:
                    pass

        if stow_after:
            self._send_smooth_arm([0.0, -1.31, 1.05, 0.26], duration=0.90)
            time.sleep(0.10)
        return {
            'ok': True,
            'message': f'inspected bearing {math.degrees(j1):+.1f} deg (far+near={include_near}, costmap_added={costmap_added}, total_marks={len(self.trash_registry)})',
            'images': images,
            'state': {
                'pose_map': self.lookup_pose('map'),
                'pose_odom': self.lookup_pose('odom'),
                'joints': self.joint_summary(),
                'tags': all_tags,
                'known_bins': self._known_bins_summary(),
                'trash_registry': list(self.trash_registry),
            },
        }

    def _find_live_tag(self, tag_id: int, cameras=('pi',)):
        """Return live detection dict for tag_id using fixed 3rd-floor pi camera (avoids wrist camera occlusion during bin drop)."""
        with self.lock:
            snap = {c: dict(self.cams[c]) for c in cameras if c in self.cams}
        best = None
        for cam in cameras:
            if cam not in snap or snap[cam]['rgb'] is None:
                continue
            rgb = decode_rgb(snap[cam]['rgb'])
            dets = self._get_tags(cam, rgb, snap[cam]['rgb_info'])
            for d in dets:
                if int(d.get('id', -1)) != int(tag_id):
                    continue
                d_copy = dict(d)
                d_copy['camera'] = cam
                if best is None or ('point_base_footprint' in d_copy and 'point_base_footprint' not in best):
                    best = d_copy
        return best

    def align_to_bin(self, tag_id: int, standoff_m: float = 0.39, auto_navigate: bool = True):
        """2-stage bin front alignment: (1) optional Nav2 precise staging at 0.55 m, (2) AprilTag visual-servo centering & straight approach.

        AprilTag is on the BACK wall of the 19.5 cm deep bin, so standoff_m=0.39 m to the tag
        places the bin front lip at ~0.195 m (~10 cm clear of the +9.5 cm front bumper) and the
        bin DEAD CENTER at ~0.292 m, right under max-reach arm top-drop (x=0.28, z=0.27, pitch=-0.10).
        """
        tag_id = int(tag_id)
        if tag_id not in TAG_KINDS:
            return {'ok': False, 'message': f'invalid bin tag_id={tag_id} (expected 30=can, 31=pet, 32=paper)', 'images': [], 'state': {}}
        standoff_m = max(0.37, min(0.55, float(standoff_m)))
        steps = []

        det = self._find_live_tag(tag_id)
        if det is None and auto_navigate:
            bm = self.bin_memory.get(tag_id)
            if bm and 'approach_map' in bm:
                ap = bm['approach_map']
                nav_res = self.navigate_to(ap['x'], ap['y'], yaw=ap['yaw'], frame='map', timeout=45.0, precise=True)
                steps.append(f'stage_nav2({ap["x"]},{ap["y"]},yaw={ap["yaw"]})->ok={nav_res.get("ok")}')
                self._wait_fresh_wrist(timeout=2.0, settle_s=0.45)
                det = self._find_live_tag(tag_id)

        if det is None:
            bm = self.bin_memory.get(tag_id)
            cur_map = self.lookup_pose('map')
            if bm and 'map_xy' in bm and cur_map is not None:
                # Tag was already recognized & saved in known_bins: no need to re-detect at close range!
                bx, by = float(bm['map_xy'][0]), float(bm['map_xy'][1])
                dx, dy = bx - float(cur_map['x']), by - float(cur_map['y'])
                dist_m = math.hypot(dx, dy)
                ang = wrap(math.atan2(dy, dx) - float(cur_map['yaw_rad']))
                if abs(ang) > 0.05:
                    _, r_msg = self._wheel_rotate(ang, speed=0.60, stop_dist=0.12, ignore_lidar=False)
                    steps.append(f'known_bin_rot({ang:+.3f}rad)->{r_msg}')
                drive_d = dist_m - standoff_m
                if drive_d > 0.04:
                    sec_b = self.scan_sectors()
                    if any(sec_b.get(k) is not None and sec_b[k] < thr for k, thr in (('front_left', 0.24), ('front_right', 0.24), ('left', 0.20), ('right', 0.20))):
                        steps.append(f'known_bin_drive_skipped_wall_guard(fl={sec_b.get("front_left")},fr={sec_b.get("front_right")},l={sec_b.get("left")},r={sec_b.get("right")})')
                    else:
                        drive_d = min(0.55, drive_d)
                        _, d_msg = self._wheel_drive(drive_d, speed=0.14, stop_dist=0.26, ignore_lidar=False)
                        steps.append(f'known_bin_drive({drive_d:+.3f}m)->{d_msg}')
                self._wait_fresh_wrist(timeout=1.8, settle_s=0.40)
                cur2 = self.lookup_pose('map')
                rem_d = round(math.hypot(bx - cur2['x'], by - cur2['y']), 3) if cur2 else round(dist_m, 3)
                aligned_kb = (rem_d <= 0.45) and (abs(rem_d - standoff_m) <= 0.11)
                res = self.observe(wait_sec=1.0, pi_only=True)
                res['ok'] = aligned_kb
                dyn_drop = self._compute_bin_drop_target_base(tag_id) or {
                    'x': 0.28, 'y': 0.0, 'z': 0.27, 'pitch': -0.10, 'source': 'default_front',
                }
                res['state']['bin_alignment'] = {
                    'aligned': aligned_kb,
                    'tag_id': tag_id,
                    'kind': TAG_KINDS[tag_id],
                    'source': 'known_bins_memory',
                    'standoff_target_m': standoff_m,
                    'dist_m': rem_d,
                    'steps': steps,
                    'recommended_drop': {
                        **dyn_drop,
                        'note': 'Dynamic bin-center overhead drop target computed from this bin position (AprilTag back wall shifted 9.75 cm inward). Use move_arm(x, y, z, pitch) directly -> set_gripper(0.0192).',
                    },
                }
                if aligned_kb:
                    res['message'] = f'align_to_bin(tag={tag_id} {TAG_KINDS[tag_id]}): aligned via known_bins (dist={rem_d}m) — ready to drop immediately without re-detecting tag'
                else:
                    res['message'] = f'align_to_bin(tag={tag_id} {TAG_KINDS[tag_id]}): NOT aligned via known_bins (dist={rem_d}m > 0.45m reach limit; move closer before dropping)'
                return res
            res = self.observe(wait_sec=1.0)
            res['ok'] = False
            res['state']['bin_alignment'] = {'aligned': False, 'tag_id': tag_id, 'steps': steps}
            res['message'] = (
                f'align_to_bin(tag={tag_id}): tag not yet in known_bins and not decoded in pi camera; '
                'inspect the returned pi camera RGB image directly to locate the open white bin front and align with move_base.'
            )
            return res

        # Visual-servo loop (up to 2 passes): center yaw -> straight drive to standoff_m -> final yaw trim
        final_det = det
        for it in range(2):
            det = self._find_live_tag(tag_id)
            if det is None:
                break
            final_det = det
            pb = det.get('point_base_footprint')
            if pb is not None:
                tx, ty = float(pb[0]), float(pb[1])
                ang = math.atan2(ty, max(0.08, tx))
                dist = tx
            else:
                ang = (0.5 - float(det.get('u', 0.5))) * 0.95
                dist = None
            if abs(ang) > 0.04:
                r_ok, r_msg = self._wheel_rotate(ang, speed=0.75, stop_dist=0.12, ignore_lidar=False)
                steps.append(f'pass{it+1}_rot({ang:+.3f}rad)->{r_msg}')
                self._wait_fresh_wrist(timeout=2.0, settle_s=0.45)
                det2 = self._find_live_tag(tag_id)
                if det2 is not None:
                    final_det = det2
                    pb2 = det2.get('point_base_footprint')
                    if pb2 is not None:
                        dist = float(pb2[0])
            if dist is not None:
                delta_x = dist - standoff_m
                if abs(delta_x) > 0.04:
                    drive_d = max(-0.20, min(0.55, delta_x))
                    sec_b = self.scan_sectors()
                    if drive_d > 0.0 and any(sec_b.get(k) is not None and sec_b[k] < thr for k, thr in (('front_left', 0.24), ('front_right', 0.24), ('left', 0.20), ('right', 0.20))):
                        steps.append(f'pass{it+1}_drive_skipped_wall_guard(fl={sec_b.get("front_left")},fr={sec_b.get("front_right")},l={sec_b.get("left")},r={sec_b.get("right")})')
                    else:
                        d_ok, d_msg = self._wheel_drive(drive_d, speed=0.14, stop_dist=0.26, ignore_lidar=False)
                        steps.append(f'pass{it+1}_drive({drive_d:+.3f}m)->{d_msg}')
                        self._wait_fresh_wrist(timeout=2.0, settle_s=0.45)
                else:
                    break
            else:
                break

        # Final yaw trim if still slightly off-center
        det_end = self._find_live_tag(tag_id) or final_det
        if det_end is not None:
            pb_e = det_end.get('point_base_footprint')
            ang_e = math.atan2(float(pb_e[1]), max(0.08, float(pb_e[0]))) if pb_e is not None else (0.5 - float(det_end.get('u', 0.5))) * 0.95
            if abs(ang_e) > 0.045:
                r_ok, r_msg = self._wheel_rotate(ang_e, speed=0.65, stop_dist=0.12, ignore_lidar=False)
                steps.append(f'final_rot({ang_e:+.3f}rad)->{r_msg}')
                time.sleep(0.20)
                det_end = self._find_live_tag(tag_id) or det_end

        pb_f = det_end.get('point_base_footprint') if det_end else None
        dist_f = round(float(pb_f[0]), 3) if pb_f is not None else None
        lat_f = round(float(pb_f[1]), 3) if pb_f is not None else None
        ang_f = round(math.atan2(float(pb_f[1]), max(0.08, float(pb_f[0]))), 3) if pb_f is not None else None
        dyn_drop = self._compute_bin_drop_target_base(tag_id, live_tag_pb=pb_f)
        aligned = (
            det_end is not None
            and (ang_f is None or abs(ang_f) <= 0.09)
            and (lat_f is None or abs(lat_f) <= 0.025)
            and (dist_f is None or abs(dist_f - standoff_m) <= 0.06)
            and (dyn_drop is not None and bool(dyn_drop.get('within_bin_opening', False)))
        )
        res = self.observe(wait_sec=1.0, pi_only=True)
        res['ok'] = aligned
        res['state']['bin_alignment'] = {
            'aligned': aligned,
            'tag_id': tag_id,
            'kind': TAG_KINDS[tag_id],
            'camera_used': 'pi',
            'standoff_target_m': standoff_m,
            'dist_m': dist_f,
            'lateral_y_m': lat_f,
            'angle_rad': ang_f,
            'within_bin_opening': bool(dyn_drop.get('within_bin_opening', False)) if dyn_drop else False,
            'steps': steps,
        }
        if aligned and dyn_drop is not None:
            res['state']['bin_alignment']['recommended_drop'] = {
                **dyn_drop,
                'note': 'Dynamic bin-center overhead drop target computed from live AprilTag pose (shifted 10.5 cm inward from back wall above 16 cm rim). Call move_arm(x, y, z, pitch) -> set_gripper(0.0192) immediately.',
            }
        res['message'] = (
            f'align_to_bin(tag={tag_id} {TAG_KINDS[tag_id]}): aligned={aligned}, '
            f'dist={dist_f}m, lateral_y={lat_f}m, angle={ang_f}rad'
        )
        return res

    def drop_in_bin(self, tag_id: int, standoff_m: float = 0.37, auto_navigate: bool = True, backup_dist: float = 0.24):
        """One-shot place_first bin drop: uses known_bins directly when already within arm reach (no Pi-tag re-alignment needed),
        extends arm over bin from any angle, releases, captures wrist RGB to verify item in bin, then look_back + safe backup + stow."""
        tag_id = int(tag_id)
        if tag_id not in TAG_KINDS:
            return {'ok': False, 'message': f'invalid tag_id {tag_id} (expected 30, 31, or 32)', 'images': [], 'state': {}}

        # Fast direct-drop path: ALWAYS prefer live Pi-camera AprilTag 3D pose (zero AMCL drift!)
        # over stale known_bins map coordinates when the tag is visible.
        rec = None
        direct_note = ''
        live_det = self._find_live_tag(tag_id)
        live_pb = live_det.get('point_base_footprint') if isinstance(live_det, dict) else None
        if live_pb is not None and len(live_pb) >= 2:
            dyn_live = self._compute_bin_drop_target_base(tag_id, live_tag_pb=live_pb)
            if dyn_live is not None and bool(dyn_live.get('within_bin_opening', False)):
                q_chk, _ = solve_arm_auto_pitch(float(dyn_live['x']), float(dyn_live['y']), float(dyn_live['z']), float(dyn_live.get('pitch', -0.10)))
                if q_chk is not None:
                    rec = dyn_live
                    direct_note = f'direct_live_tag(dist={math.hypot(float(live_pb[0]), float(live_pb[1])):.2f}m)'
        if rec is None and live_pb is None:
            binfo = self.bin_memory.get(tag_id)
            cur_m = self.lookup_pose('map')
            if binfo and 'map_xy' in binfo and cur_m is not None:
                bx, by = float(binfo['map_xy'][0]), float(binfo['map_xy'][1])
                dist_bin = math.hypot(bx - cur_m['x'], by - cur_m['y'])
                if dist_bin <= 0.39:
                    dyn = self._compute_bin_drop_target_base(tag_id)
                    if dyn is not None and bool(dyn.get('within_bin_opening', False)):
                        q_chk, _ = solve_arm_auto_pitch(float(dyn['x']), float(dyn['y']), float(dyn['z']), float(dyn.get('pitch', -0.10)))
                        if q_chk is not None:
                            rec = dyn
                            direct_note = f'direct_known_bin(dist={dist_bin:.2f}m)'

        if rec is None:
            al = self.align_to_bin(tag_id=tag_id, standoff_m=float(standoff_m), auto_navigate=bool(auto_navigate))
            if not al.get('ok'):
                al['message'] = f'drop_in_bin(tag={tag_id}) aborted at align: ' + str(al.get('message', ''))
                return al
            ba = (al.get('state') or {}).get('bin_alignment') or {}
            rec = ba.get('recommended_drop') or {'x': 0.255, 'y': 0.0, 'z': 0.275, 'pitch': -0.10, 'within_bin_opening': False}
            direct_note = 'aligned'

        if rec.get('within_bin_opening') is False:
            res = self.observe(wait_sec=0.6, pi_only=True)
            res['ok'] = False
            res['message'] = (
                f'drop_in_bin(tag={tag_id} {TAG_KINDS[tag_id]}) aborted: arm EE is short of bin opening '
                f'(too far from bin; move closer before dropping so item lands inside the bin).'
            )
            return res

        arm_res = self.move_arm(
            x=float(rec.get('x', 0.255)),
            y=float(rec.get('y', 0.0)),
            z=float(rec.get('z', 0.275)),
            pitch=float(rec.get('pitch', -0.10)),
            duration=0.75,
        )
        if not arm_res.get('ok'):
            arm_res['message'] = f'drop_in_bin(tag={tag_id}) aborted at move_arm: ' + str(arm_res.get('message', ''))
            return arm_res
        open_pos = 0.020 if self.sim_time else 0.0185
        g_ok, g_meas = self._send_gripper(open_pos, duration=0.40)
        if g_meas is None:
            g_meas = self.joint_summary().get('gripper')
        if self.sim_time:
            # Sim-only: PhysX rigid cartons held near max width (~0.0197) can stay wedged at 0.020;
            # briefly pitch wrist downward + lift so the item cleanly drops into the bin.
            self.move_arm(
                x=float(rec.get('x', 0.255)),
                y=float(rec.get('y', 0.0)),
                z=float(rec.get('z', 0.275)) + 0.03,
                pitch=min(1.15, float(rec.get('pitch', -0.10)) + 0.65),
                duration=0.35,
            )
        drop_ok = bool(g_ok) or (g_meas is not None and g_meas >= 0.014)
        self._holding_item = False
        if drop_ok:
            kind = TAG_KINDS.get(tag_id)
            if kind:
                entry = self.item_memory.get(kind)
                if isinstance(entry, dict):
                    entry['status'] = 'dropped'
                else:
                    self.item_memory[kind] = {'status': 'dropped'}
                self._save_item_memory()
                self._publish_mission_markers()
                self._publish_trash_targets()
        # Capture wrist camera snapshot right over the bin so AI visually verifies the dropped item inside the bin!
        wrist_verify_img = None
        self._wait_fresh_wrist(timeout=1.2, settle_s=0.20, require_wrist=True)
        with self.lock:
            w_msg = self.cams['wrist']['rgb']
            w_rx = self.cams['wrist']['rgb_rx']
        if w_msg is not None:
            try:
                w_rgb = decode_rgb(w_msg)
                w_small = cv2.resize(w_rgb, (384, 288), interpolation=cv2.INTER_AREA)
                w_age = round(max(0.0, time.monotonic() - w_rx), 2)
                wrist_verify_img = {'camera': 'wrist_drop_verify', 'jpeg': encode_jpeg_b64(w_small, quality=78), 'stamp': round(time.time() - w_age, 3), 'age_s': w_age}
            except Exception:
                pass
        # Automatic look_back D435 floor-depth check so backup NEVER runs over low floor items behind the robot
        rear_floor_note = 'clear'
        rear_floor_clear_m = None
        want_back = max(0.0, min(0.35, float(backup_dist)))
        if want_back >= 0.05 and not self.sim_time:
            self._send_smooth_arm([-2.80, -0.9173, 0.5952, 0.9403], duration=0.80)
            self._wait_fresh_wrist(timeout=1.6, settle_s=0.25, require_wrist=True)
            with self.lock:
                d_msg = self.cams['wrist']['depth']
                d_info = self.cams['wrist']['depth_info'] or self.cams['wrist']['rgb_info']
            if d_msg is not None and d_info is not None:
                try:
                    dep_b = decode_depth_m(d_msg)
                    tf_b = self.tf_buffer.lookup_transform(BASE_FRAME, d_msg.header.frame_id, Time())
                    T_b = tf_to_matrix(tf_b)
                    stride = 4
                    h_d, w_d = dep_b.shape
                    ys_d, xs_d = np.mgrid[0:h_d:stride, 0:w_d:stride]
                    z_d = dep_b[0:h_d:stride, 0:w_d:stride]
                    valid_d = np.isfinite(z_d) & (z_d >= 0.15) & (z_d <= 0.90)
                    if np.any(valid_d):
                        fx_d, fy_d = float(d_info.k[0]), float(d_info.k[4])
                        cx_d, cy_d = float(d_info.k[2]), float(d_info.k[5])
                        zc = z_d[valid_d]
                        xc = (xs_d[valid_d] - cx_d) * zc / fx_d
                        yc = (ys_d[valid_d] - cy_d) * zc / fy_d
                        pts_c = np.stack([xc, yc, zc], axis=1)
                        pts_r = (T_b[:3, :3] @ pts_c.T).T + T_b[:3, 3]
                        # Rear corridor behind Waffle Pi rear bumper (x = -0.195m): check -0.50..-0.20m, |y|<0.21m, z=2.4..22cm
                        in_rear = (pts_r[:, 0] < -0.20) & (pts_r[:, 0] > -0.52) & (np.abs(pts_r[:, 1]) < 0.21) & (pts_r[:, 2] > 0.024) & (pts_r[:, 2] < 0.22)
                        if int(np.sum(in_rear)) >= 18:
                            nearest_rear_x = float(np.percentile(pts_r[in_rear, 0], 90))  # closest to robot (least negative)
                            rear_floor_clear_m = max(0.0, (-0.20 - nearest_rear_x) - 0.05)
                            rear_floor_note = f'rear_floor_obj_at_{abs(nearest_rear_x):.2f}m(cap={rear_floor_clear_m:.2f}m)'
                except Exception:
                    pass
        # Combine rear LiDAR (walls/bins across back + corners) + rear D435 floor check (low items)
        rear_cones = [self.lidar_min_in_cone(c) for c in ('back', 'back_left', 'back_right')]
        rear_vals = [v for v in rear_cones if v is not None]
        rear_d = min(rear_vals) if rear_vals else None
        safe_back = want_back if rear_d is None else max(0.0, min(want_back, rear_d - 0.26))
        if rear_floor_clear_m is not None:
            safe_back = min(safe_back, rear_floor_clear_m)
        if safe_back >= 0.05:
            # Keep arm in look_back DURING the entire backup, then fold to stow AFTER stopping
            self._wheel_drive(-safe_back, speed=0.10, stop_dist=0.26, ignore_lidar=False)
        self.move_arm(preset='stow', duration=0.75)
        res = self.observe(wait_sec=0.8, pi_only=True)
        if wrist_verify_img is not None:
            res['images'] = [wrist_verify_img] + list(res.get('images') or [])
        res['ok'] = drop_ok
        res['message'] = (
            f'drop_in_bin(tag={tag_id} {TAG_KINDS[tag_id]}, {direct_note}): dropped (gripper={g_meas}) '
            f'rear_check={rear_floor_note} backed_up={safe_back:.2f}m + stowed'
        )
        return res

    def save_item(self, label: str, x: float, y: float):
        lbl = str(label or '').strip().lower()
        if lbl not in ('can', 'pet', 'paper'):
            return {'ok': False, 'message': f'save_item: invalid label {label} (use can|pet|paper)', 'images': [], 'state': {}}
        self._record_item_memory(lbl, float(x), float(y))
        return {
            'ok': True,
            'message': f'save_item: saved {lbl} at map ({float(x):.3f}, {float(y):.3f})',
            'images': [],
            'state': {'known_items': self._known_items_summary()},
        }

    def approach_and_grasp(self, x: float, y: float, yaw=None, standoff_m: float = 0.19, label: str | None = None):
        """Composite 1-turn skill: navigate to open-side standoff near map (x,y) -> aim joint1 look_down for AI RGB/Depth pose estimation."""
        tx, ty = float(x), float(y)
        if label:
            self._record_item_memory(label, tx, ty)
        standoff = max(0.17, min(0.40, float(standoff_m)))
        cur = self.lookup_pose('map')
        if cur is None:
            return {'ok': False, 'message': 'approach_and_grasp: map pose unavailable', 'images': [], 'state': {}}
        dx0, dy0 = tx - cur['x'], ty - cur['y']
        dist0 = math.hypot(dx0, dy0)
        if dist0 > 0.38:
            # Stage standoff_m before target along current open approach ray; NEVER force RotateToGoal yaw spin (arm joint1 aims +-140 deg!)
            ux, uy = dx0 / max(1e-6, dist0), dy0 / max(1e-6, dist0)
            ax, ay = tx - ux * standoff, ty - uy * standoff
            nav_res = self.navigate_to(ax, ay, yaw=None, frame='map', timeout=25.0, precise=False)
            cur2 = self.lookup_pose('map')
            rem_now = math.hypot(tx - cur2['x'], ty - cur2['y']) if cur2 else 9.9
            if not nav_res.get('ok') and rem_now > 0.55:
                nav_res['message'] = f'approach_and_grasp aborted at navigate (rem={rem_now:.2f}m): ' + str(nav_res.get('message', ''))
                return nav_res
        else:
            cur2 = cur

        # Compute bearing from current robot pose to target: use arm joint1 (+-140 deg) directly with ZERO wheel spin!
        j1_aim = 0.0
        if cur2 is not None:
            dx_c, dy_c = tx - cur2['x'], ty - cur2['y']
            bearing = wrap(math.atan2(dy_c, dx_c) - cur2['yaw_rad'])
            if abs(bearing) > 2.45:
                # Only if directly behind the robot (>140 deg), rotate wheels the minimum angle to bring inside +-110 deg
                min_turn = bearing - math.copysign(1.90, bearing)
                self._wheel_rotate(min_turn, speed=0.55, stop_dist=0.12, ignore_lidar=False)
                cur2 = self.lookup_pose('map') or cur2
                bearing = wrap(math.atan2(ty - cur2['y'], tx - cur2['x']) - cur2['yaw_rad'])
            j1_aim = max(-2.55, min(2.55, bearing))

        # Open gripper (if empty) + aim joint1 directly at item in look_down pose (no forced wheel spin to 0 deg)
        if not getattr(self, '_holding_item', False):
            g_cur = (self.joint_summary() or {}).get('gripper')
            if g_cur is None or g_cur < 0.015:
                self._send_gripper(0.0185, duration=0.45)
        self._send_smooth_arm([j1_aim, -0.50, -0.10, 1.15], duration=0.75)
        self._wait_fresh_wrist(timeout=2.0, settle_s=0.30, require_wrist=True)
        obs = self.observe(wait_sec=1.0)
        obs['ok'] = True
        obs['message'] = (
            f'approach_and_grasp: staged near ({tx:.2f},{ty:.2f}) and aimed joint1={math.degrees(j1_aim):+.0f}deg in look_down. '
            f'Inspect the wrist RGB image, estimate object pose/axis/grasp point via measure_pixel(u,v,points=[...]), then call grasp_at.'
        )
        return obs

    def nudge_object(self, x: float, y: float, side: str = 'right', sweep_m: float = 0.075):
        """One-shot closed-gripper sweep on one end of a wide (>68mm) object to rotate it into graspable orientation."""
        x = float(x)
        y = float(y)
        sweep_m = max(0.03, min(0.11, float(sweep_m)))
        sgn = -1.0 if str(side).lower().startswith('r') else 1.0
        # Start slightly to the outer side of one end, dip down to z=0.036, sweep across end to pivot object, lift & look_down
        y_start = y + sgn * 0.055
        y_end = y_start - sgn * sweep_m
        x_end = max(0.14, min(0.28, x + 0.025))
        pts = [
            (x, y_start, 0.095, 0.95, 0.65),
            (x, y_start, 0.036, 0.95, 0.55),
            (x_end, y_end, 0.036, 0.95, 0.65),
            (x_end, y_end, 0.105, 0.90, 0.55),
        ]
        self._send_gripper(-0.0084, duration=0.45)
        moved = 0
        for px, py, pz, pp, dur in pts:
            q, _ = solve_arm_auto_pitch(px, py, pz, pp)
            if q is None:
                continue
            self._send_smooth_arm(q, duration=dur)
            moved += 1
        self._send_smooth_arm([0.0, -0.50, -0.10, 1.15], duration=0.70)
        self._send_gripper(0.0185, duration=0.45)
        if moved >= 2:
            cur_mp = self.lookup_pose('map')
            if cur_mp is not None:
                cyaw = float(cur_mp['yaw_rad'])
                nx_m = float(cur_mp['x']) + x * math.cos(cyaw) - y * math.sin(cyaw)
                ny_m = float(cur_mp['y']) + x * math.sin(cyaw) + y * math.cos(cyaw)
                for it_v in self.item_memory.values():
                    if isinstance(it_v, dict) and it_v.get('status') != 'picked' and 'map_xy' in it_v:
                        if math.hypot(float(it_v['map_xy'][0]) - nx_m, float(it_v['map_xy'][1]) - ny_m) < 0.22:
                            it_v['nudged'] = True
        self._wait_fresh_wrist(timeout=2.0, settle_s=0.30, require_wrist=True)
        obs = self.observe(wait_sec=0.9)
        obs['ok'] = moved >= 2
        obs['message'] = f'nudge_object ({side}, {moved}/4 pts) at ({x:.2f},{y:.2f}) -> look_down'
        return obs

    def run_batch(self, steps: list):
        """Execute a sequence of up to 8 tool steps in a single LLM turn; stops immediately on first ok=False.
        Returns ONLY the final/failing step's images + state plus a compact batch_log."""
        if not isinstance(steps, list) or not steps:
            return {'ok': False, 'message': 'run_batch requires a non-empty steps list', 'images': [], 'state': {}}
        steps = steps[:8]
        batch_log = []
        last_res = {'ok': True, 'message': 'empty', 'images': [], 'state': {}}
        all_ok = True
        for idx, st in enumerate(steps, 1):
            if not isinstance(st, dict) or not st.get('op'):
                all_ok = False
                batch_log.append(f'{idx}. invalid_step')
                break
            op = str(st['op'])
            if op == 'run_batch':
                all_ok = False
                batch_log.append(f'{idx}. nested_run_batch_forbidden')
                break
            args = st.get('args') if isinstance(st.get('args'), dict) else {k: v for k, v in st.items() if k != 'op'}
            req = {'op': op, **args}
            last_res = self.dispatch(req)
            ok = bool(last_res.get('ok', False))
            msg = str(last_res.get('message', ''))[:120]
            batch_log.append(f'{idx}. {op}: {"OK" if ok else "FAIL"} ({msg})')
            if not ok:
                all_ok = False
                break
        last_res['ok'] = all_ok
        last_res['message'] = f'run_batch({len(batch_log)}/{len(steps)}): ' + ' | '.join(batch_log)
        return last_res

    def toss_item(
        self,
        q1_aim: float = 0.0,
        q2_wind: float = -1.38,
        q3_wind: float = -0.35,
        q4_wind: float = -0.75,
        q2_end: float = 0.55,
        q3_end: float = -0.25,
        q4_end: float = 0.55,
        t_swing: float = 0.27,
        q2_release_rad: float | None = -0.95,
        whip_exp: float = 1.25,
        whip_delay: float = 0.10,
        release_ratio: float | None = None,
        grip_lead_s: float = 0.050,
        dxl_vel_unit: float | None = None,
        dxl_acc_unit: float | None = None,
        release_arm_deg: float = 89.0,
    ):
        """Parabolic overhead whip throw (feat/throw-parabolic-v3) with AI-computed parameters & Pi-synced gripper release."""
        if not self.arm_client.wait_for_server(timeout_sec=5.0) or not self.gripper_client.wait_for_server(timeout_sec=5.0):
            return {'ok': False, 'message': 'arm_controller or gripper_controller unavailable', 'images': [], 'state': {}}

        def _clamp_q(q):
            return [
                max(JOINT_LOWER[0], min(JOINT_UPPER[0], float(q[0]))),
                *[max(JOINT_LOWER[i] + 0.02, min(JOINT_UPPER[i] - 0.02, float(q[i]))) for i in range(1, 4)],
            ]

        def _quintic(t: float) -> float:
            t = min(max(t, 0.0), 1.0)
            return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

        def _whip_interp(frac: float, w_exp: float, w_delay: float) -> tuple[float, float]:
            f = min(max(frac, 0.0), 1.0)
            u_sh = math.sin(0.5 * math.pi * (f ** 0.85))
            fd = min(max((f - w_delay) / max(0.22, 1.0 - w_delay), 0.0), 1.0)
            u_dist = _quintic(fd ** w_exp)
            return u_sh, u_dist

        q1_aim = max(-3.1416, min(2.82, float(q1_aim)))
        qw = _clamp_q([q1_aim, q2_wind, q3_wind, q4_wind])
        qe = _clamp_q([q1_aim, q2_end, q3_end, q4_end])
        t_swing = max(0.16, min(0.60, float(t_swing)))
        whip_exp = max(0.80, min(2.20, float(whip_exp)))
        whip_delay = max(0.0, min(0.45, float(whip_delay)))

        # Compute release time t_rel using REAL Dynamixel XL430 arm profile velocity/acceleration dynamics!
        # Default Pi profile: dxl_vel_unit=200 (4.80 rad/s), dxl_acc_unit=120 (44.9 rad/s^2)
        dxl_v_u = float(dxl_vel_unit if dxl_vel_unit is not None else os.environ.get('ASTRA_DXL_ARM_VEL', '200'))
        dxl_a_u = float(dxl_acc_unit if dxl_acc_unit is not None else os.environ.get('ASTRA_DXL_ARM_ACC', '120'))
        vmax = max(1.0, dxl_v_u * 0.02398)
        amax = max(4.0, dxl_a_u * 0.3745)
        release_mode = 'dxl_jacobian_vertical'
        jac_info = {'dxl_vel_unit': round(dxl_v_u, 1), 'dxl_acc_unit': round(dxl_a_u, 1)}
        if release_ratio is not None:
            release_mode = 'release_ratio'
            f_rel = max(0.05, min(0.95, float(release_ratio)))
            u_sh_r, _ = _whip_interp(f_rel, whip_exp, whip_delay)
            q2_rel_eff = qw[1] + (qe[1] - qw[1]) * u_sh_r
            t_rel = max(0.02, t_swing * f_rel)
        else:
            dt_sim = 0.002
            q_sim = list(qw)
            qd_sim = [0.0, 0.0, 0.0, 0.0]
            t_sim = 0.0
            best_t = None
            best_state = None
            best_abs_deg = 1e9
            prev_arm_deg = None
            prev_t = None
            target_arm_deg = max(45.0, min(115.0, float(release_arm_deg)))
            while t_sim <= max(0.65, t_swing + 0.35):
                sf = min(1.0, t_sim / t_swing)
                us, ud = _whip_interp(sf, whip_exp, whip_delay)
                q_des = [q1_aim, qw[1] + (qe[1] - qw[1]) * us, qw[2] + (qe[2] - qw[2]) * ud, qw[3] + (qe[3] - qw[3]) * ud]
                for j in range(1, 4):
                    err = q_des[j] - q_sim[j]
                    qd_cmd = max(-vmax, min(vmax, err * 30.0))
                    acc = max(-amax, min(amax, (qd_cmd - qd_sim[j]) / dt_sim))
                    qd_sim[j] += acc * dt_sim
                    q_sim[j] += qd_sim[j] * dt_sim
                (jr2, jr3, jr4), (jz2, jz3, jz4), rk, zk = arm_jacobian_rz(q_sim)
                vr = jr2 * qd_sim[1] + jr3 * qd_sim[2] + jr4 * qd_sim[3]
                vz = jz2 * qd_sim[1] + jz3 * qd_sim[2] + jz4 * qd_sim[3]
                arm_deg = math.degrees(math.atan2(zk - SHOULDER_Z, rk))
                if vr > 0.30 and t_sim >= 0.02:
                    # Exact real-DXL crossing at target_arm_deg (89.0 deg, sweeping from >90 deg down through 89 deg)
                    if prev_arm_deg is not None and prev_arm_deg >= target_arm_deg and arm_deg <= target_arm_deg:
                        frac_c = (prev_arm_deg - target_arm_deg) / max(1e-9, prev_arm_deg - arm_deg)
                        best_t = prev_t + frac_c * (t_sim - prev_t)
                        best_state = (q_sim[1], rk, zk, vr, vz, target_arm_deg)
                        break
                    diff_t = abs(arm_deg - target_arm_deg)
                    if diff_t < best_abs_deg:
                        best_abs_deg = diff_t
                        best_t = t_sim
                        best_state = (q_sim[1], rk, zk, vr, vz, arm_deg)
                prev_arm_deg = arm_deg
                prev_t = t_sim
                t_sim += dt_sim
            t_rel = float(best_t) if best_t is not None else max(0.04, t_swing * 0.5)
            f_rel = min(1.0, t_rel / max(0.05, t_swing))
            if best_state is not None:
                q2_rel_eff, r_r, z_r, vr_r, vz_r, arm_deg_r = best_state
                g = 9.81
                disc = vz_r * vz_r + 2.0 * g * max(0.0, z_r - 0.16)
                pred_x = (BASE_X + r_r) + vr_r * ((vz_r + math.sqrt(disc)) / g) if disc > 0 else (BASE_X + r_r)
                jac_info.update({
                    'jac_ee_rz_m': [round(r_r, 4), round(z_r, 4)],
                    'jac_vr_mps': round(vr_r, 3),
                    'jac_vz_mps': round(vz_r, 3),
                    'jac_vel_deg': round(math.degrees(math.atan2(vz_r, vr_r)), 2),
                    'jac_arm_deg': round(arm_deg_r, 2),
                    'pred_x_land_m': round(pred_x, 3),
                })
            else:
                q2_rel_eff = qw[1] + 0.5 * (qe[1] - qw[1])

        grip_lead_s = max(-0.25, min(0.15, float(grip_lead_s)))
        # With real-DXL t_rel (~270ms at 145/38, ~155ms at 260/120), subtract fast gripper open time (default +45ms)
        delta_s = t_rel - grip_lead_s
        if delta_s >= 0.0:
            t_rel_cmd = delta_s
            arm_delay_s = 0.0
        else:
            t_rel_cmd = 0.0
            arm_delay_s = min(0.15, -delta_s)
        t_open_cmd = t_rel_cmd + 0.025

        # 1. Smoothly move to overhead windup pose
        ok_w, msg_w = self._send_smooth_arm(qw, duration=0.65, steps=14)
        if not ok_w:
            res = self.observe(wait_sec=0.8)
            res['ok'] = False
            res['message'] = f'toss_item windup failed: {msg_w}'
            return res
        time.sleep(0.10)

        # 2. Build 20-point proximal-lead + distal-delayed parabolic whip trajectory + hold
        arm_goal = FollowJointTrajectory.Goal()
        arm_goal.trajectory.joint_names = ARM_JOINTS
        n_sw_pts = 20
        eps_df = 1e-3
        pts = []
        for k_pt in range(1, n_sw_pts + 1):
            s_f = k_pt / float(n_sw_pts)
            u_sh, u_dist = _whip_interp(s_f, whip_exp, whip_delay)
            u_sh2, u_dist2 = _whip_interp(min(1.0, s_f + eps_df), whip_exp, whip_delay)
            du_sh = (u_sh2 - u_sh) / (eps_df * t_swing)
            du_dist = (u_dist2 - u_dist) / (eps_df * t_swing)
            us = [u_sh, u_sh, u_dist, u_dist]
            dus = [du_sh, du_sh, du_dist, du_dist]
            pt = JointTrajectoryPoint()
            pt.positions = [float(qw[j] + (qe[j] - qw[j]) * us[j]) for j in range(4)]
            pt.velocities = [0.0] * 4 if k_pt == n_sw_pts else [float((qe[j] - qw[j]) * dus[j]) for j in range(4)]
            dur_pt = s_f * t_swing
            pt.time_from_start = BuiltinDuration(sec=int(dur_pt), nanosec=int((dur_pt % 1.0) * 1e9))
            pts.append(pt)
        pt_hold = JointTrajectoryPoint()
        pt_hold.positions = [float(x) for x in qe]
        pt_hold.velocities = [0.0] * 4
        dur_hold = max(0.55, t_swing + 0.25)
        pt_hold.time_from_start = BuiltinDuration(sec=int(dur_hold), nanosec=int((dur_hold % 1.0) * 1e9))
        pts.append(pt_hold)
        arm_goal.trajectory.points = pts

        # 3. Synchronized Pi-local lead-compensated snap-open trajectory (sent FIRST to avoid Wi-Fi lag behind arm)
        with self.lock:
            cur_g = float(self.joints.get(GRIPPER_JOINT, -0.005))
        grip_goal = FollowJointTrajectory.Goal()
        grip_goal.trajectory.joint_names = [GRIPPER_JOINT]
        if t_rel_cmd <= 0.010:
            gp2 = JointTrajectoryPoint()
            gp2.positions = [0.0185]
            gp2.time_from_start = BuiltinDuration(sec=0, nanosec=15_000_000)
            grip_goal.trajectory.points = [gp2]
        else:
            gp1 = JointTrajectoryPoint()
            gp1.positions = [cur_g]
            gp1.time_from_start = BuiltinDuration(sec=int(t_rel_cmd), nanosec=int((t_rel_cmd % 1.0) * 1e9))
            gp2 = JointTrajectoryPoint()
            gp2.positions = [0.0185]
            gp2.time_from_start = BuiltinDuration(sec=int(t_open_cmd), nanosec=int((t_open_cmd % 1.0) * 1e9))
            grip_goal.trajectory.points = [gp1, gp2]

        # Fire arm & gripper back-to-back without blocking wait_future in between (no hidden 40ms Wi-Fi head start!)
        if arm_delay_s > 0.002:
            grip_f = self.gripper_client.send_goal_async(grip_goal)
            time.sleep(arm_delay_s)
            arm_f = self.arm_client.send_goal_async(arm_goal)
        else:
            arm_f = self.arm_client.send_goal_async(arm_goal)
            grip_f = self.gripper_client.send_goal_async(grip_goal)
        arm_gh = wait_future(arm_f, 3.0)
        grip_gh = wait_future(grip_f, 3.0)
        arm_res = wait_future(arm_gh.get_result_async(), dur_hold + 4.0) if (arm_gh and arm_gh.accepted) else None
        if grip_gh and grip_gh.accepted:
            wait_future(grip_gh.get_result_async(), t_open_cmd + 3.0)
        self._holding_item = None

        # Wait for parabolic flight & bin landing settle, then stow smoothly
        time.sleep(0.55)
        self._send_smooth_arm([0.0, -0.747, 0.648, 0.099], duration=0.70, steps=12)
        self._wait_fresh_wrist(timeout=1.8, settle_s=0.35)
        res = self.observe(wait_sec=1.0)
        ok = arm_res is not None and int(arm_res.status) == 4
        res['ok'] = ok
        res['state']['throw_result'] = {
            'release_mode': release_mode,
            'q1_aim': round(q1_aim, 4),
            'qw': [round(v, 4) for v in qw],
            'qe': [round(v, 4) for v in qe],
            't_swing_s': round(t_swing, 4),
            'whip_exp': round(whip_exp, 3),
            'whip_delay': round(whip_delay, 3),
            'q2_release_rad': round(q2_rel_eff, 4),
            'release_ratio': round(f_rel, 4),
            't_rel_s': round(t_rel, 4),
            'grip_lead_s': round(grip_lead_s, 4),
            't_rel_cmd_s': round(t_rel_cmd, 4),
            'arm_delay_s': round(arm_delay_s, 4),
            **jac_info,
        }
        res['message'] = (
            f'toss_item({release_mode}, q1={q1_aim:+.2f}, t_swing={t_swing:.3f}s, '
            f'q2_rel={q2_rel_eff:+.2f}, t_rel={t_rel:.3f}s, pre_open={arm_delay_s*1000:.0f}ms, '
            f'arm_deg={jac_info.get("jac_arm_deg", 0):.1f}) ok={ok}'
        )
        return res

    def dispatch(self, req: dict):
        # Strip explicit JSON null values so optional float(req.get(k, default)) calls never raise TypeError
        req = {k: v for k, v in req.items() if v is not None}
        op = req.get('op')
        if op == 'codex_log':
            src = str(req.get('source', 'ai'))
            msg = str(req.get('msg', ''))
            lvl = int(req.get('level', 20))
            if req.get('ai_text'):
                self._last_codex_ai = str(req['ai_text'])
            if req.get('rag'):
                self._last_rag = str(req['rag'])
            if isinstance(req.get('tokens'), dict):
                self._last_tokens = req['tokens']
            if msg:
                self._publish_codex_log(src, msg, level=lvl)
            self._publish_codex_state(last_tool=src, last_ok=True, last_msg=msg[:160])
            return {'ok': True, 'message': 'logged', 'images': [], 'state': {}}

        self._codex_turn += 1
        arg_preview = {k: v for k, v in req.items() if k != 'op'}
        if op != 'observe':
            self._publish_codex_log('tool', f'#{self._codex_turn} CALL {op}({json.dumps(arg_preview, ensure_ascii=False)[:180]})', level=20)
        res = self._dispatch_inner(op, req)
        ok = res.get('ok')
        msg = str(res.get('message', ''))
        st = res.get('state') if isinstance(res.get('state'), dict) else {}
        if op == 'measure_pixel' and 'point_map' in st:
            pm = st['point_map']
            self._last_measure_map = (float(pm[0]), float(pm[1]), float(pm[2]))
        lvl = 20 if ok else 30
        if op != 'observe' or not ok:
            extra_txt = f' p_base={st["point_base_footprint"]}' if 'point_base_footprint' in st else ''
            self._publish_codex_log('tool', f'#{self._codex_turn} {"OK" if ok else "ERR"} {op}: {msg[:200]}{extra_txt}', level=lvl)
        extra_state = {}
        if 'throw_result' in st:
            extra_state['throw_result'] = st['throw_result']
        self._publish_codex_state(last_tool=str(op), last_ok=ok, last_msg=msg, extra=extra_state or None)
        return res

    def _dispatch_inner(self, op, req: dict):
        if op == 'observe':
            return self.observe()
        if op == 'measure_pixel':
            return self.measure_pixel(
                float(req['u']),
                float(req['v']),
                str(req.get('camera', 'wrist')),
                req.get('label'),
                req.get('points'),
            )
        if op == 'navigate_to':
            return self.navigate_to(
                x=float(req['x']),
                y=float(req['y']),
                yaw=req.get('yaw'),
                frame=str(req.get('frame', 'map')),
                timeout=float(req.get('timeout', 45.0)),
                precise=bool(req.get('precise', False)),
            )
        if op == 'align_to_bin':
            return self.align_to_bin(
                tag_id=int(req['tag_id']),
                standoff_m=float(req.get('standoff_m', 0.28)),
                auto_navigate=bool(req.get('auto_navigate', True)),
            )
        if op == 'drop_in_bin':
            return self.drop_in_bin(
                tag_id=int(req['tag_id']),
                standoff_m=float(req.get('standoff_m', 0.39)),
                auto_navigate=bool(req.get('auto_navigate', True)),
                backup_dist=float(req.get('backup_dist', 0.24)),
            )
        if op == 'save_item':
            return self.save_item(label=str(req['label']), x=float(req['x']), y=float(req['y']))
        if op == 'approach_and_grasp':
            return self.approach_and_grasp(
                x=float(req['x']),
                y=float(req['y']),
                yaw=req.get('yaw'),
                standoff_m=float(req.get('standoff_m', 0.19)),
                label=req.get('label'),
            )
        if op == 'nudge_object':
            return self.nudge_object(
                x=float(req['x']),
                y=float(req['y']),
                side=str(req.get('side', 'right')),
                sweep_m=float(req.get('sweep_m', 0.075)),
            )
        if op == 'run_batch':
            return self.run_batch(steps=req.get('steps') or [])
        if op == 'toss_item':
            return self.toss_item(
                q1_aim=float(req.get('q1_aim', req.get('yaw', 0.0))),
                q2_wind=float(req.get('q2_wind', -1.38)),
                q3_wind=float(req.get('q3_wind', -0.35)),
                q4_wind=float(req.get('q4_wind', -0.75)),
                q2_end=float(req.get('q2_end', 0.55)),
                q3_end=float(req.get('q3_end', -0.25)),
                q4_end=float(req.get('q4_end', 0.55)),
                t_swing=float(req.get('t_swing', 0.27)),
                q2_release_rad=req.get('q2_release_rad', -0.95),
                whip_exp=float(req.get('whip_exp', 1.25)),
                whip_delay=float(req.get('whip_delay', 0.10)),
                release_ratio=req.get('release_ratio'),
                grip_lead_s=float(req.get('grip_lead_s', 0.050)),
                dxl_vel_unit=req.get('dxl_vel_unit'),
                dxl_acc_unit=req.get('dxl_acc_unit'),
                release_arm_deg=float(req.get('release_arm_deg', 89.0)),
            )
        if op == 'move_base':
            return self.move_base(
                angle=float(req.get('angle', 0.0)),
                distance=float(req.get('distance', 0.0)),
                speed=float(req.get('speed', 0.14)),
                rot_speed=float(req.get('rot_speed', 0.55)),
                stop_dist=float(req.get('stop_dist', 0.20)),
                ignore_lidar=bool(req.get('ignore_lidar', False)),
            )
        if op == 'move_arm':
            return self.move_arm(
                x=req.get('x'),
                y=req.get('y'),
                z=req.get('z'),
                pitch=req.get('pitch'),
                joints=req.get('joints'),
                preset=req.get('preset'),
                duration=float(req.get('duration', 0.85)),
            )
        if op == 'move_robot':
            return self.move_robot(
                angle=float(req.get('angle', 0.0)),
                distance=float(req.get('distance', 0.0)),
                speed=float(req.get('speed', 0.18)),
                rot_speed=float(req.get('rot_speed', 0.75)),
                stop_dist=float(req.get('stop_dist', 0.20)),
                ignore_lidar=bool(req.get('ignore_lidar', False)),
                arm_preset=req.get('arm_preset'),
                arm_joints=req.get('arm_joints'),
                arm_x=req.get('arm_x'),
                arm_y=req.get('arm_y'),
                arm_z=req.get('arm_z'),
                arm_pitch=req.get('arm_pitch'),
                arm_duration=float(req.get('arm_duration', 0.85)),
                gripper=req.get('gripper'),
                gripper_duration=float(req.get('gripper_duration', 0.45)),
            )
        if op == 'set_gripper':
            return self.set_gripper(float(req['position']), float(req.get('duration', 0.55)))
        if op == 'grasp_at':
            return self.grasp_at(float(req['x']), float(req['y']), float(req['z']), req.get('pitch'),
                                 float(req.get('pregrasp_back', 0.06)), float(req.get('lift_z', 0.10)))
        if op == 'scan_panorama':
            return self.scan_panorama(req.get('angles'), bool(req.get('stow_after', True)))
        if op == 'inspect_bearing':
            return self.inspect_bearing(
                float(req['yaw_deg']),
                bool(req.get('include_near', True)),
                bool(req.get('stow_after', False)),
            )
        if op == 'stop':
            return self.stop()
        return {'ok': False, 'message': f'unknown op {op}'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--wall-time', action='store_true')
    args = p.parse_args()
    out = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))
    rclpy.init()
    node = FreeRobot(sim_time=not args.wall_time)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    print(f'[free_session] ready domain={os.environ["ROS_DOMAIN_ID"]}', file=sys.stderr, flush=True)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                req = json.loads(line)
                resp = node.dispatch(req)
            except Exception as e:
                resp = {'ok': False, 'message': f'{type(e).__name__}: {e}', 'images': [], 'state': {}}
            out.write(json.dumps(resp) + '\n')
            out.flush()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        ex.shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()
