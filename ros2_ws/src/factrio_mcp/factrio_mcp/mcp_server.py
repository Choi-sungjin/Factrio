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
        'description': 'RGB + robot/bin/object state.',
        'inputSchema': {'type': 'object', 'properties': {}},
    },
    {
        'name': 'measure_pixel',
        'description': '3D depth at wrist normalized (u,v) in [0..1]; pass label(can|pet|paper) to save map_xy, optional points=[{u,v}].',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'u': {'type': 'number'},
                'v': {'type': 'number'},
                'label': {'type': 'string', 'enum': ['can', 'pet', 'paper']},
                'points': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {'u': {'type': 'number'}, 'v': {'type': 'number'}},
                        'required': ['u', 'v'],
                    },
                },
            },
            'required': ['u', 'v'],
        },
    },
    {
        'name': 'navigate_to',
        'description': 'Nav2 goal (x,y[,yaw]) in map or base_footprint.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'yaw': {'type': 'number'},
                'frame': {'type': 'string', 'enum': ['map', 'base_footprint']},
                'timeout': {'type': 'number'},
                'precise': {'type': 'boolean'},
            },
            'required': ['x', 'y'],
        },
    },
    {
        'name': 'move_base',
        'description': 'Direct /cmd_vel rotate(angle rad) and/or drive(distance m).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angle': {'type': 'number'},
                'distance': {'type': 'number'},
                'speed': {'type': 'number'},
                'rot_speed': {'type': 'number'},
                'stop_dist': {'type': 'number'},
                'ignore_lidar': {'type': 'boolean'},
            },
        },
    },
    {
        'name': 'move_arm',
        'description': 'Move arm by preset, joints[4], or (x,y,z[,pitch]).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'preset': {'type': 'string', 'enum': ['stow', 'carry', 'look_down', 'look_back']},
                'joints': {'type': 'array', 'items': {'type': 'number'}},
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'z': {'type': 'number'},
                'pitch': {'type': 'number'},
                'duration': {'type': 'number'},
            },
        },
    },
    {
        'name': 'grasp_at',
        'description': 'Grasp at base_footprint (x,y,z[,pitch]) and lift to carry.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'z': {'type': 'number'},
                'pitch': {'type': 'number'},
                'pregrasp_back': {'type': 'number'},
                'lift_z': {'type': 'number'},
            },
            'required': ['x', 'y', 'z'],
        },
    },
    {
        'name': 'move_robot',
        'description': 'Concurrent base + arm + gripper move.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angle': {'type': 'number'},
                'distance': {'type': 'number'},
                'speed': {'type': 'number'},
                'rot_speed': {'type': 'number'},
                'stop_dist': {'type': 'number'},
                'ignore_lidar': {'type': 'boolean'},
                'arm_preset': {'type': 'string', 'enum': ['stow', 'carry', 'look_down', 'look_back']},
                'arm_joints': {'type': 'array', 'items': {'type': 'number'}},
                'arm_x': {'type': 'number'},
                'arm_y': {'type': 'number'},
                'arm_z': {'type': 'number'},
                'arm_pitch': {'type': 'number'},
                'arm_duration': {'type': 'number'},
                'gripper': {'type': 'number'},
                'gripper_duration': {'type': 'number'},
            },
        },
    },
    {
        'name': 'set_gripper',
        'description': 'Gripper m (0.0185=open, -0.0084=close).',
        'inputSchema': {
            'type': 'object',
            'properties': {'position': {'type': 'number'}, 'duration': {'type': 'number'}},
            'required': ['position'],
        },
    },
    {
        'name': 'scan_panorama',
        'description': '2-tier 360-deg panorama without moving base.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'angles': {'type': 'array', 'items': {'type': 'number'}},
                'stow_after': {'type': 'boolean'},
            },
        },
    },
    {
        'name': 'inspect_bearing',
        'description': 'Aim joint1 at yaw_deg for FAR+NEAR shots.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'yaw_deg': {'type': 'number'},
                'include_near': {'type': 'boolean'},
                'stow_after': {'type': 'boolean'},
            },
            'required': ['yaw_deg'],
        },
    },
    {
        'name': 'save_item',
        'description': 'Save spotted item map (x,y) under label(can|pet|paper) to known_items.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'label': {'type': 'string', 'enum': ['can', 'pet', 'paper']},
                'x': {'type': 'number'},
                'y': {'type': 'number'},
            },
            'required': ['label', 'x', 'y'],
        },
    },
    {
        'name': 'approach_and_grasp',
        'description': 'Nav to open standoff near map (x,y) and aim joint1 look_down for AI RGB/Depth pose measurement.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'yaw': {'type': 'number'},
                'standoff_m': {'type': 'number'},
                'label': {'type': 'string', 'enum': ['can', 'pet', 'paper']},
            },
            'required': ['x', 'y'],
        },
    },
    {
        'name': 'nudge_object',
        'description': 'One-shot closed-gripper sweep at base (x,y) to pivot >68mm object, then look_down.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number'},
                'y': {'type': 'number'},
                'side': {'type': 'string', 'enum': ['right', 'left']},
                'sweep_m': {'type': 'number'},
            },
            'required': ['x', 'y'],
        },
    },
    {
        'name': 'drop_in_bin',
        'description': 'Drop in bin tag_id(30/31/32), verify, backup+stow.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'tag_id': {'type': 'integer', 'enum': [30, 31, 32]},
                'standoff_m': {'type': 'number'},
                'auto_navigate': {'type': 'boolean'},
                'backup_dist': {'type': 'number'},
            },
            'required': ['tag_id'],
        },
    },
    {
        'name': 'run_batch',
        'description': 'Run up to 8 {op,args} steps sequentially; stops on fail.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'steps': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {'op': {'type': 'string'}, 'args': {'type': 'object'}},
                        'required': ['op'],
                    },
                },
            },
            'required': ['steps'],
        },
    },
    {
        'name': 'stop',
        'description': 'Stop Nav2 and wheels.',
        'inputSchema': {'type': 'object', 'properties': {}},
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
