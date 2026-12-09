#!/usr/bin/env python3
"""Autonomous MCP server for physical Astra TurtleBot3 Waffle + OpenManipulator-X robot."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any

_PKG_PARENT = str(Path(__file__).resolve().parents[1])
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from factrio_mcp.rag_engine import search as search_knowledge_rag

DEFAULT_SSH_TARGET = os.environ.get('ASTRA_SIM_SSH_TARGET', 'pa12@laptop.local')
DEFAULT_CONTAINER = os.environ.get('ASTRA_SIM_CONTAINER', 'astrav2-experiment')
DEFAULT_ROS_DOMAIN_ID = os.environ.get('ASTRA_SIM_ROS_DOMAIN_ID', '42')
LOCAL_DOCKER = os.environ.get('ASTRA_LOCAL_DOCKER', '0') == '1'
WALL_TIME = os.environ.get('ASTRA_WALL_TIME', '1') == '1'
ROS_LOCALHOST_ONLY = os.environ.get('ASTRA_ROS_LOCALHOST_ONLY', '0' if WALL_TIME else '1')
FASTDDS_FILE = os.environ.get('ASTRA_FASTDDS_FILE', '')
BIN_MODE = os.environ.get('ASTRA_BIN_MODE', 'place_first')
BACKEND_SCRIPT = '/astra/ros2_ws/src/factrio_mcp/factrio_mcp/session_node.py'

TOOLS = [
    {
        'name': 'observe',
        'description': 'Capture 3 fresh images in fixed order: wrist_depth (linear grayscale: bright=close, dark=far, black=invalid), wrist (wrist RGB), and pi (3rd-floor front RGB), plus map (AMCL) & odom pose, arm/gripper joints + end-effector FK, 8-sector LiDAR ranges, and decoded AprilTags.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
    },
    {
        'name': 'measure_pixel',
        'description': 'Pure 3D depth ruler at normalized wrist pixel (u, v) using tight +-2px median window (no black-box clustering). Returns {u, v, depth_m, point_camera, point_base_footprint, point_map}. Pass optional points=[{u,v}, ...] (2-4 AI-selected boundary pixels like left/right/top/bottom ends) to also compute exact pure-geometry {midpoint_base_footprint, span_xy_mm, span_along_mm, span_across_jaw_mm, span_z_mm, axis_yaw_base_deg, jaw_fit_68mm} without mental-math errors. Pass optional label ("can"|"pet"|"paper") to save map_xy into state.known_items.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'u': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'v': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'label': {'type': 'string', 'enum': ['can', 'pet', 'paper'], 'description': 'Optional recycling item class to save/update in state.known_items'},
                'points': {
                    'type': 'array',
                    'maxItems': 6,
                    'description': 'Optional extra AI-chosen pixels [{u, v}, ...] on the same object (e.g. left/right/top/bottom ends) to compute exact 3D span_across_jaw_mm, span_along_mm, span_z_mm, axis_yaw_base_deg, and jaw_fit_68mm.',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'u': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                            'v': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                        },
                        'required': ['u', 'v'],
                        'additionalProperties': False,
                    },
                },
            },
            'required': ['u', 'v'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'navigate_to',
        'description': 'Primary driving tool via Nav2 (/navigate_to_pose with AMCL, MPPI limited-reverse controller, TrashMarkLayer costmap, and collision_monitor). Navigate to (x, y) with optional yaw (rad) in "map" (default) or "base_footprint" (robot-relative) frame. Returns 3 post-nav images + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'yaw': {'type': 'number', 'minimum': -3.15, 'maximum': 3.15},
                'frame': {'type': 'string', 'enum': ['map', 'base_footprint']},
                'timeout': {'type': 'number', 'minimum': 5.0, 'maximum': 120.0},
                'precise': {'type': 'boolean', 'description': 'Use precise_bin_goal_checker (5 cm xy tolerance) when staging at bins'},
            },
            'required': ['x', 'y'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'move_base',
        'description': 'Short-range direct /cmd_vel micro-alignment or backup when visually docking close to an object/bin inside Nav2 costmap inflation (use navigate_to for all arena travel). Rotate by angle (rad, +left) and/or drive by distance (m, +forward). Default safe speeds: speed=0.14 m/s, rot_speed=0.55 rad/s. Returns 3 post-move images + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angle': {'type': 'number', 'minimum': -3.15, 'maximum': 3.15},
                'distance': {'type': 'number', 'minimum': -2.0, 'maximum': 2.0},
                'speed': {'type': 'number', 'minimum': 0.03, 'maximum': 0.26},
                'rot_speed': {'type': 'number', 'minimum': 0.1, 'maximum': 1.80},
                'stop_dist': {'type': 'number', 'minimum': 0.0, 'maximum': 0.60},
                'ignore_lidar': {'type': 'boolean'},
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'move_arm',
        'description': 'Move arm smoothly (minimum-jerk + self-collision guard) using ONE of: preset ("stow", "carry", "look_down" high top-down at z~0.39m pitch~31.5deg, or "look_back" rear view at joint1=-180 deg), direct joints [j1,j2,j3,j4] rad, or Cartesian (x, y, z) in base_footprint with optional pitch (rad, +down). Returns post-move images + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'preset': {'type': 'string', 'enum': ['stow', 'carry', 'look_down', 'look_back']},
                'joints': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'z': {'type': 'number'},
                'pitch': {'type': 'number'},
                'duration': {'type': 'number', 'minimum': 0.25, 'maximum': 6.0},
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'grasp_at',
        'description': 'One-shot grasp at your chosen target point (x, y, z) and pitch in base_footprint: opens gripper, moves to safe pre-grasp, enters along Cartesian line, closes gripper, verifies measured jaw width, and lifts into High Carry Tuck if grasped. Returns post-action images + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'z': {'type': 'number'},
                'pitch': {'type': 'number'},
                'pregrasp_back': {'type': 'number', 'minimum': 0.02, 'maximum': 0.10},
                'lift_z': {'type': 'number', 'minimum': 0.04, 'maximum': 0.16},
            },
            'required': ['x', 'y', 'z'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'move_robot',
        'description': 'Unified whole-body motion: move base (angle/distance), arm (arm_preset/arm_joints/arm_x,y,z), and gripper CONCURRENTLY in one call (e.g. back up 24 cm from a bin while stowing the arm, or approach a target while pre-aiming look_down).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angle': {'type': 'number', 'minimum': -3.14, 'maximum': 3.14, 'description': 'Base rotation in rad (+CCW)'},
                'distance': {'type': 'number', 'minimum': -1.0, 'maximum': 1.5, 'description': 'Base straight drive in m (+forward)'},
                'speed': {'type': 'number', 'minimum': 0.04, 'maximum': 0.25},
                'rot_speed': {'type': 'number', 'minimum': 0.15, 'maximum': 1.00},
                'stop_dist': {'type': 'number', 'minimum': 0.0, 'maximum': 0.50},
                'ignore_lidar': {'type': 'boolean'},
                'arm_preset': {'type': 'string', 'enum': ['stow', 'carry', 'look_down', 'look_back']},
                'arm_joints': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
                'arm_x': {'type': 'number'},
                'arm_y': {'type': 'number'},
                'arm_z': {'type': 'number'},
                'arm_pitch': {'type': 'number'},
                'arm_duration': {'type': 'number', 'minimum': 0.25, 'maximum': 3.0},
                'gripper': {'type': 'number', 'minimum': -0.010, 'maximum': 0.0195},
                'gripper_duration': {'type': 'number', 'minimum': 0.2, 'maximum': 2.0},
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'set_gripper',
        'description': 'Set gripper_left_joint position in meters (0.0192 = full open, -0.0084 = firm close, > -0.0065 = holding including squishable paper pack). Returns measured jaw width + 3 post-action images + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'position': {'type': 'number', 'minimum': -0.010, 'maximum': 0.020},
                'duration': {'type': 'number', 'minimum': 0.2, 'maximum': 3.0},
            },
            'required': ['position'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'scan_panorama',
        'description': 'Dual-tier continuous 360-deg panorama (44.5-deg 8 shots at 0.40 rad/s: UPPER far arena/bins + LOWER near floor around robot) without moving the base.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angles': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 16},
                'stow_after': {'type': 'boolean'},
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'inspect_bearing',
        'description': 'Aim motor 1 (joint1) directly at yaw_deg from the panorama and capture crisp stationary 640x480 FAR + NEAR (body-sweep) shots while updating Nav2 TrashMarkLayer costmap and AprilTag bin memory.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'yaw_deg': {'type': 'number', 'minimum': -158, 'maximum': 158},
                'include_near': {'type': 'boolean', 'description': 'Default true: also tilt down to sweep close near-body floor so nearby items are never missed.'},
                'stow_after': {'type': 'boolean'},
            },
            'required': ['yaw_deg'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'align_to_bin',
        'description': '2-stage recycling bin front alignment: (1) if tag not visible and known_bins has approach_map, stages at 0.55m with precise_bin_goal_checker (5cm tol); (2) runs AprilTag visual-servo centering & straight approach to standoff_m (default 0.28m) dead-ahead of the open bin front.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'tag_id': {'type': 'integer', 'enum': [30, 31, 32], 'description': '30=can, 31=pet, 32=paper'},
                'standoff_m': {'type': 'number', 'minimum': 0.20, 'maximum': 0.50},
                'auto_navigate': {'type': 'boolean'},
            },
            'required': ['tag_id'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'drop_in_bin',
        'description': 'One-shot place_first bin drop: aligns to tag_id (30=can, 31=pet, 32=paper) at standoff_m (default 0.39m), extends arm safely over bin center, opens gripper to release, then backs up safely (default 0.24m) while stowing arm concurrently. Replaces 5 separate tool turns.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'tag_id': {'type': 'integer', 'enum': [30, 31, 32], 'description': '30=can, 31=pet, 32=paper'},
                'standoff_m': {'type': 'number', 'minimum': 0.30, 'maximum': 0.50},
                'auto_navigate': {'type': 'boolean'},
                'backup_dist': {'type': 'number', 'minimum': 0.0, 'maximum': 0.35},
            },
            'required': ['tag_id'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'toss_item',
        'description': 'Parabolic overhead whip throw with real-DXL Jacobian vertical-zenith release (automatically computes [v_r, v_z] = J(q)*qd along the whip trajectory and releases where the arm is perpendicular 90 deg to the horizontal plane, v_z->0, v_r>0, with pre-open lead compensation). AI computes throw parameters from bin bearing/distance (q1_aim = atan2(y_bin, x_bin + 0.080)), weight, and pose.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'q1_aim': {'type': 'number', 'minimum': -3.142, 'maximum': 2.82, 'description': 'Joint1 turret aim yaw (rad): atan2(y_bin, x_bin + 0.080), supports down to -3.142 rad (-180 deg)'},
                'q2_wind': {'type': 'number', 'minimum': -1.75, 'maximum': 0.0, 'description': 'Shoulder windup angle (rad, typical -1.55..-1.20)'},
                'q3_wind': {'type': 'number', 'minimum': -0.92, 'maximum': 0.5, 'description': 'Elbow windup angle (rad, typical -0.80..-0.10)'},
                'q4_wind': {'type': 'number', 'minimum': -1.75, 'maximum': 0.5, 'description': 'Wrist windup angle (rad, typical -1.05..-0.15)'},
                'q2_end': {'type': 'number', 'minimum': -0.2, 'maximum': 1.50, 'description': 'Shoulder follow-through angle (rad, typical +0.25..+0.85)'},
                'q3_end': {'type': 'number', 'minimum': -0.92, 'maximum': 0.8, 'description': 'Elbow follow-through angle (rad, typical -0.65..+0.10)'},
                'q4_end': {'type': 'number', 'minimum': -0.5, 'maximum': 1.50, 'description': 'Wrist follow-through angle (rad, typical +0.10..+0.75)'},
                't_swing': {'type': 'number', 'minimum': 0.16, 'maximum': 0.60, 'description': 'Total whip swing duration in seconds (faster=farther, typical 0.18..0.35s)'},
                'q2_release_rad': {'type': 'number', 'minimum': -1.50, 'maximum': 0.80, 'description': 'Shoulder angle (rad) at which gripper snaps open (more negative=higher loft, typical -1.10..-0.75)'},
                'whip_exp': {'type': 'number', 'minimum': 0.80, 'maximum': 2.20, 'description': 'Distal whip exponent (typical 1.05..1.55)'},
                'whip_delay': {'type': 'number', 'minimum': 0.0, 'maximum': 0.45, 'description': 'Distal j3/j4 phase delay fraction (typical 0.02..0.25)'},
                'release_ratio': {'type': 'number', 'minimum': 0.10, 'maximum': 0.95, 'description': 'Optional explicit release time fraction of t_swing (overrides q2_release_rad if set)'},
                'grip_lead_s': {'type': 'number', 'minimum': -0.25, 'maximum': 0.15, 'description': 'Gripper open lead before real-DXL Jacobian 90 deg zenith (default -0.045s => opens ~319ms at 145/38, empirically bracketed between 309ms & 329ms; higher = earlier, lower = later)'},
                'dxl_vel_unit': {'type': 'number', 'minimum': 50.0, 'maximum': 400.0, 'description': 'Optional DXL arm profile velocity unit for real-dynamics zenith sim (default 145)'},
                'dxl_acc_unit': {'type': 'number', 'minimum': 15.0, 'maximum': 300.0, 'description': 'Optional DXL arm profile accel unit for real-dynamics zenith sim (default 38)'},
            },
            'additionalProperties': False,
        },
    },
    {
        'name': 'stop',
        'description': 'Cancel active Nav2 goal and wheel motion, publishing zero velocity immediately. Returns 3 images + state.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
    },
    {
        'name': 'search_knowledge',
        'description': 'Search the Unified Hybrid RAG: (1) modular real-robot rules/specs (SQLite FTS5 + vector, filterable by category: hardware|navigation|bins|grasp|safety|all) AND (2) cuRobo 3D smooth-arc trajectory DB (1,101 URDF + hardware sag-compensated trajectories) when xyz=[x,y,z] or category="trajectory" is given.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string'},
                'category': {'type': 'string', 'enum': ['all', 'hardware', 'navigation', 'bins', 'grasp', 'safety', 'trajectory']},
                'xyz': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
                'target_class': {'type': 'string', 'enum': ['any', 'can', 'pet_bottle', 'paper_pack']},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 6},
            },
            'required': ['query'],
            'additionalProperties': False,
        },
    },
]


class Backend:
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _ensure(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        flags = '--wall-time' if WALL_TIME else ''
        inner = (
            'source /opt/ros/lyrical/setup.bash && '
            '[ -f /astra/install-exp/setup.bash ] && source /astra/install-exp/setup.bash; '
            f'if ros2 pkg prefix factrio_mcp >/dev/null 2>&1; then exec ros2 run factrio_mcp session_node {flags}; '
            f'else exec python3 -u {shlex.quote(BACKEND_SCRIPT)} {flags}; fi'
        )
        docker_env = [
            '-e', f'ROS_DOMAIN_ID={DEFAULT_ROS_DOMAIN_ID}',
            '-e', f'ROS_LOCALHOST_ONLY={ROS_LOCALHOST_ONLY}',
            '-e', 'ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET',
            '-e', f'ASTRA_BIN_MODE={BIN_MODE}',
        ]
        if FASTDDS_FILE:
            docker_env += ['-e', f'FASTDDS_DEFAULT_PROFILES_FILE={FASTDDS_FILE}']
        if LOCAL_DOCKER:
            cmd = ['docker', 'exec', '-i', *docker_env, DEFAULT_CONTAINER, 'bash', '-c', inner]
        else:
            env_str = ' '.join(f'{docker_env[i]} {shlex.quote(docker_env[i+1])}' for i in range(0, len(docker_env), 2))
            remote_cmd = f'docker exec -i {env_str} {shlex.quote(DEFAULT_CONTAINER)} bash -c {shlex.quote(inner)}'
            cmd = [
                'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                '-o', 'HostKeyAlias=laptop.local', DEFAULT_SSH_TARGET, remote_cmd,
            ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self._ensure()
            assert self.proc and self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(json.dumps(payload) + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                self.proc = None
                return {'ok': False, 'message': 'backend closed connection', 'images': [], 'state': {}}
            return json.loads(line)

    def try_log(self, source: str, msg: str, level: int = 20, ai_text: str = '', rag: str = ''):
        if self.proc is None or self.proc.poll() is not None:
            return
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.proc is None or self.proc.poll() is not None:
                return
            assert self.proc.stdin and self.proc.stdout
            payload = {'op': 'codex_log', 'source': source, 'msg': msg, 'level': level}
            if ai_text:
                payload['ai_text'] = ai_text
            if rag:
                payload['rag'] = rag
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
            self.proc.stdin.flush()
            self.proc.stdout.readline()
        except Exception:
            pass
        finally:
            self.lock.release()


def _start_codex_rollout_tailer(backend: Backend):
    """Background daemon that tails the newest Codex rollout JSONL and streams AI reasoning to /astra/codex_log."""
    def _loop():
        cur_path = None
        cur_pos = 0
        while True:
            try:
                root = Path.home() / '.codex' / 'sessions'
                if root.is_dir():
                    files = sorted(glob.glob(str(root / '*' / '*' / '*' / 'rollout-*.jsonl')), key=os.path.getmtime, reverse=True)
                    if files:
                        newest = files[0]
                        if newest != cur_path:
                            cur_path = newest
                            cur_pos = os.path.getsize(cur_path)
                        sz = os.path.getsize(cur_path)
                        if sz > cur_pos:
                            with open(cur_path, 'r', encoding='utf-8', errors='ignore') as f:
                                f.seek(cur_pos)
                                chunk = f.read()
                                cur_pos = f.tell()
                            for line in chunk.splitlines():
                                if not line.strip():
                                    continue
                                try:
                                    d = json.loads(line)
                                except Exception:
                                    continue
                                p = d.get('payload') or {}
                                if p.get('type') == 'message' and p.get('role') == 'assistant':
                                    texts = [c.get('text', '') for c in (p.get('content') or []) if isinstance(c, dict) and c.get('type') == 'output_text']
                                    joined = ' | '.join(t.strip().replace('\n', ' ') for t in texts if t.strip())
                                    if joined:
                                        backend.try_log('ai', f'[Codex] {joined}', level=20, ai_text=joined)
            except Exception:
                pass
            time.sleep(0.8)
    threading.Thread(target=_loop, daemon=True).start()


def send(msg: dict[str, Any]):
    sys.stdout.write(json.dumps(msg) + '\n')
    sys.stdout.flush()


def main():
    backend = Backend()
    _start_codex_rollout_tailer(backend)
    for raw in sys.stdin:
        if not raw.strip():
            continue
        req = json.loads(raw)
        req_id = req.get('id')
        method = req.get('method')
        params = req.get('params') or {}

        if method == 'initialize':
            send({
                'jsonrpc': '2.0', 'id': req_id,
                'result': {
                    'protocolVersion': params.get('protocolVersion', '2024-11-05'),
                    'capabilities': {'tools': {}},
                    'serverInfo': {'name': 'astra_robot', 'version': '1.0.0'},
                },
            })
        elif method == 'notifications/initialized':
            continue
        elif method == 'tools/list':
            send({'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': TOOLS}})
        elif method == 'tools/call':
            name = params.get('name')
            args = params.get('arguments') or {}
            if name == 'search_knowledge':
                text = search_knowledge_rag(
                    query=str(args.get('query', '')),
                    limit=int(args.get('limit', 3)),
                    category=str(args.get('category', 'all')),
                    xyz=args.get('xyz'),
                    target_class=str(args.get('target_class', 'any')),
                )
                rag_hdr = text.splitlines()[0] if text else ''
                backend.try_log('rag', f'RAG({args.get("category", "all")}) "{str(args.get("query", ""))[:60]}" -> {rag_hdr[:140]}', level=20, rag=rag_hdr)
                send({'jsonrpc': '2.0', 'id': req_id, 'result': {'content': [{'type': 'text', 'text': text}], 'isError': False}})
                continue
            resp = backend.call({'op': name, **args})
            imgs = resp.get('images') or []
            viewed_images = [img.get('camera') for img in imgs if img.get('camera')]
            content: list[dict[str, Any]] = [
                {'type': 'text', 'text': json.dumps({'ok': resp.get('ok'), 'message': resp.get('message'), 'viewed_images': viewed_images, 'state': resp.get('state')}, ensure_ascii=False)}
            ]
            for img in imgs:
                ts_s = f' stamp={img["stamp"]:.3f}' if img.get('stamp') is not None else ''
                age_s = f' age={img["age_s"]:.2f}s' if img.get('age_s') is not None else ''
                content.append({'type': 'text', 'text': f'camera={img["camera"]}{ts_s}{age_s}'})
                content.append({'type': 'image', 'data': img['jpeg'], 'mimeType': 'image/jpeg'})
            send({'jsonrpc': '2.0', 'id': req_id, 'result': {'content': content, 'isError': not resp.get('ok', False)}})
        elif req_id is not None:
            send({'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32601, 'message': f'unknown method {method}'}})


if __name__ == '__main__':
    main()
