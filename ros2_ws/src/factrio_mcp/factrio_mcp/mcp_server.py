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
        'description': 'Capture RGB images + pose_map, joints, scan_m, tags, known_bins, known_items, visible_objects.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
    },
    {
        'name': 'measure_pixel',
        'description': '3D depth ruler at wrist pixel (u,v); optional points=[{u,v},...] for span/axis geometry and label (can|pet|paper) to save to known_items.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'u': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'v': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'label': {'type': 'string', 'enum': ['can', 'pet', 'paper']},
                'points': {
                    'type': 'array',
                    'maxItems': 6,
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
        'description': 'Nav2 goal to (x,y[,yaw]) in map (default) or base_footprint. Returns pi image + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'yaw': {'type': 'number', 'minimum': -3.15, 'maximum': 3.15},
                'frame': {'type': 'string', 'enum': ['map', 'base_footprint']},
                'timeout': {'type': 'number', 'minimum': 5.0, 'maximum': 120.0},
                'precise': {'type': 'boolean'},
            },
            'required': ['x', 'y'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'move_base',
        'description': 'Short-range direct /cmd_vel rotate (angle rad, +CCW) and/or drive (distance m, +fwd).',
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
        'description': 'Move arm via preset (stow|carry|look_down|look_back), joints[4], or Cartesian (x,y,z[,pitch]).',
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
        'description': 'One-shot grasp at base_footprint (x,y,z[,pitch]); auto-steps closer if 0.275<r<=0.365m in front, lifts to carry.',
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
        'description': 'Concurrent base (angle/distance) + arm (arm_preset/arm_joints/arm_x,y,z) + gripper motion in one call.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angle': {'type': 'number', 'minimum': -3.14, 'maximum': 3.14},
                'distance': {'type': 'number', 'minimum': -1.0, 'maximum': 1.5},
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
        'description': 'Set gripper position in m (0.0185=open, -0.0084=close).',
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
        'description': 'Continuous 2-tier 360-deg panorama (UPPER far + LOWER near floor) without moving base.',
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
        'description': 'Aim joint1 at yaw_deg for crisp FAR + NEAR floor shots and costmap/bin update.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'yaw_deg': {'type': 'number', 'minimum': -158, 'maximum': 158},
                'include_near': {'type': 'boolean'},
                'stow_after': {'type': 'boolean'},
            },
            'required': ['yaw_deg'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'approach_and_grasp',
        'description': 'One-shot composite skill: navigate to open-side standoff near map (x,y) -> look_down -> detect visible_objects -> grasp_at. Falls back with wrist RGB if transparent or sideways (>68mm).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'yaw': {'type': 'number', 'minimum': -3.15, 'maximum': 3.15},
                'standoff_m': {'type': 'number', 'minimum': 0.18, 'maximum': 0.40},
            },
            'required': ['x', 'y'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'drop_in_bin',
        'description': 'One-shot bin drop for tag_id (30=can,31=pet,32=paper): drops directly from known_bins if <=0.48m, captures wrist_drop_verify, look_back floor check, backs up + stows.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'tag_id': {'type': 'integer', 'enum': [30, 31, 32]},
                'standoff_m': {'type': 'number', 'minimum': 0.30, 'maximum': 0.50},
                'auto_navigate': {'type': 'boolean'},
                'backup_dist': {'type': 'number', 'minimum': 0.0, 'maximum': 0.35},
            },
            'required': ['tag_id'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'run_batch',
        'description': 'Run up to 8 tool steps sequentially in 1 LLM turn (e.g. approach_and_grasp -> navigate_to bin -> drop_in_bin). Stops immediately on first failure and returns only the final/failing step images + state.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'steps': {
                    'type': 'array',
                    'minItems': 1,
                    'maxItems': 8,
                    'items': {
                        'type': 'object',
                        'properties': {
                            'op': {'type': 'string'},
                            'args': {'type': 'object'},
                        },
                        'required': ['op'],
                    },
                },
            },
            'required': ['steps'],
            'additionalProperties': False,
        },
    },
    {
        'name': 'stop',
        'description': 'Stop Nav2 and wheels immediately.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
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
