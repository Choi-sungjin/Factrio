#!/usr/bin/env python3
"""서치 후보의 자세를 GPT 로 미리 받기: 서치 촬영 프레임에서 후보를 잘라 GPT 에 보내고, 받은 긴 축 양 끝 픽셀을
바닥 평면으로 투영해 지도 기준 긴 축 방향을 만든다. 숫자(각도·위치)는 기하 계산으로 구하고 GPT 는 픽셀·분류만 답한다.

받는 것: /rgbd/frame (factrio_interfaces/RgbdFrame, 서치 촬영 동안 버퍼), /trash_search_node/targets, /tf (map -> odom)
        새 후보가 registry 에 나타나는 즉시(또는 5 cm 넘게 옮겨지면) 바로 물어봄 -> 결과 저장
        /target_pose/request (std_msgs/String JSON {"ids": [..]}): 저장된 결과를 바로 다시 보냄, 없는 것만 새로 물어봄
보내는 것: /target_pose/result (std_msgs/String JSON, 후보마다 하나)
  {"id", "class", "posture": standing|lying|unknown, "axis_yaw_map" (rad, lying 일 때, (-pi/2, pi/2]),
   "ends_map": [[x,y],[x,y]], "frame_stamp", "range_m", "crop": 파일, "raw": GPT 원출력}
기록: out_dir/<stamp>_<id>.jpg (보낸 확대 사진), .json (원출력 + 변환 결과) -> bag 재계산 때 "기록된 원출력"으로 축 재계산
예) python3 tools/target_pose/target_pose_gpt.py --ros-args -p use_sim_time:=true -p out_dir:=logs/target_pose
"""
import base64
import json
import math
import os
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from factrio_interfaces.msg import RgbdFrame, TrashTargets

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "This is a zoomed camera crop of a floor in a small robot arena. The trash item to judge is at or near the image "
    "centre (there may be other items; judge the one nearest the centre). Answer ONLY a JSON object:\n"
    '{"class": "pet_bottle|can|paper_pack|other|none", "posture": "standing|lying|unknown", '
    '"end1": [x, y] or null, "end2": [x, y] or null, "note": "short"}\n'
    "standing = upright on its base (you see its top face / it looks tall); lying = on its side. "
    "When lying, end1/end2 are the pixel coordinates (x right, y down, in THIS image of size {w}x{h}) of the two "
    "ends of the item's long axis on its body centre line (cap end and bottom end for a bottle). When standing or "
    "unsure, end1/end2 = null."
)


def load_env():
    env = ROOT / '.env'
    if env.exists():
        for line in env.read_text().splitlines():
            if '=' in line and not line.strip().startswith('#'):
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def tf_mat(t):
    """geometry_msgs Transform -> 4x4"""
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return M


class TargetPoseGpt(Node):
    def __init__(self):
        super().__init__('target_pose_gpt')
        self.out_dir = Path(self.declare_parameter('out_dir', str(ROOT / 'logs' / 'target_pose')).value)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model = self.declare_parameter('model', '').value or os.environ.get('OPENAI_VLM_MODEL', 'gpt-4.1-mini')
        self.tier = os.environ.get('OPENAI_SERVICE_TIER', '')
        self.key = os.environ.get('OPENAI_API_KEY', '')
        self.frames = deque(maxlen=int(self.declare_parameter('max_frames', 600).value))
        self.targets = {}
        self.tfb = Buffer(cache_time=rclpy.duration.Duration(seconds=600))
        self.tfl = TransformListener(self.tfb, self)
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(RgbdFrame, '/rgbd/frame', self.on_frame, qos_profile_sensor_data)   # relay: best effort
        self.create_subscription(TrashTargets, '/trash_search_node/targets', self.on_targets, q)
        self.create_subscription(String, '/target_pose/request', self.on_request, 10)
        self.pub = self.create_publisher(String, '/target_pose/result', 10)
        self.busy = threading.Lock()
        self.cache = {}          # id -> result (published)
        self.asked_at = {}       # id -> (x, y) the query was made for
        self.queue = []          # ids to ask, in order
        self.qlock = threading.Lock()
        threading.Thread(target=self.worker, daemon=True).start()
        self.get_logger().info(f'target_pose_gpt ready: model {self.model}, out {self.out_dir}')

    def on_frame(self, m):
        self.frames.append(m)

    def on_targets(self, m):
        self.targets = {t.id: t for t in m.targets}
        for t in m.targets:   # seen during the search -> ask right away
            if t.status != 'candidate':
                continue
            prev = self.asked_at.get(t.id)
            failed = 'error' in self.cache.get(t.id, {})   # e.g. no frame showed it yet: try again with newer frames
            if prev is None or failed or math.hypot(prev[0] - t.position.x, prev[1] - t.position.y) > 0.05:
                self.enqueue(t.id)

    def enqueue(self, i, front=False):
        with self.qlock:
            if i in self.queue:
                return
            self.queue.insert(0, i) if front else self.queue.append(i)

    def on_request(self, m):
        try:
            ids = json.loads(m.data or '{}').get('ids', [])
        except json.JSONDecodeError:
            ids = []
        for i in ids or [t.id for t in self.targets.values() if t.status == 'candidate']:
            if i in self.cache and 'error' not in self.cache[i]:
                self.pub.publish(String(data=json.dumps(self.cache[i])))
            else:
                self.enqueue(i, front=True)

    def worker(self):
        while rclpy.ok():
            with self.qlock:
                i = self.queue.pop(0) if self.queue else None
            if i is None:
                time.sleep(0.1)
                continue
            t = self.targets.get(i)
            if t is None:
                continue
            self.asked_at[i] = (t.position.x, t.position.y)
            self.run_one(t)

    # ---- geometry
    def cam_in_map(self, f):
        """4x4 map <- camera at the frame time"""
        stamp = Time.from_msg(f.header.stamp)
        try:
            m2o = self.tfb.lookup_transform('map', 'odom', stamp, timeout=rclpy.duration.Duration(seconds=0.5))
        except Exception:  # noqa: BLE001
            m2o = self.tfb.lookup_transform('map', 'odom', Time())
        return tf_mat(m2o.transform) @ tf_mat(f.odom_to_base.transform) @ tf_mat(f.base_to_camera.transform)

    def best_frame(self, t):
        """frame where the target projects inside the image, closest in range"""
        best = None
        P = np.array([t.position.x, t.position.y, max(0.02, 0.5 * t.height_m), 1.0])
        for f in list(self.frames):
            try:
                T = self.cam_in_map(f)
            except Exception:  # noqa: BLE001
                continue
            pc = np.linalg.inv(T) @ P
            if pc[2] < 0.15:
                continue
            K = np.array(f.camera_info.k).reshape(3, 3)
            u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
            w, h = f.camera_info.width, f.camera_info.height
            # the whole item must be in the image: 12 cm (half of a 20 cm bottle + room) around the centre
            # (Isaac 20261209-163007: the closest frame cut the PET's base off -> GPT gave one end only)
            m = K[0, 0] * 0.12 / pc[2] + 8
            if not (m < u < w - m and m < v < h - m):
                continue
            if best is None or pc[2] < best[0]:
                best = (float(pc[2]), f, T, K, float(u), float(v))
        return best

    def floor_point(self, T, K, u, v, z_map):
        """pixel ray -> plane z = z_map in the map"""
        d_cam = np.linalg.inv(K) @ np.array([u, v, 1.0])
        o = T[:3, 3]
        d = T[:3, :3] @ d_cam
        if abs(d[2]) < 1e-6:
            return None
        s = (z_map - o[2]) / d[2]
        return None if s <= 0 else o + s * d

    # ---- GPT
    def ask(self, jpg, w, h):
        body = {
            'model': self.model,
            'input': [{'role': 'user', 'content': [
                {'type': 'input_text', 'text': PROMPT.replace('{w}', str(w)).replace('{h}', str(h))},
                {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode()}]}],
        }
        if self.tier:
            body['service_tier'] = self.tier
        req = urllib.request.Request('https://api.openai.com/v1/responses', data=json.dumps(body).encode(),
                                     headers={'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=40) as r:
            resp = json.loads(r.read())
        text = ''
        for o in resp.get('output', []):
            for c in o.get('content', []) or []:
                if c.get('type') in ('output_text', 'text'):
                    text += c.get('text', '')
        return text

    def run_one(self, t):
        with self.busy:
            res = {'id': t.id, 'class': 'unknown', 'posture': 'unknown', 'axis_yaw_map': None}
            try:
                res.update(self.one(t))
            except Exception as e:  # noqa: BLE001
                res['error'] = str(e)[:200]
            self.cache[t.id] = res
            self.pub.publish(String(data=json.dumps(res)))
            ax = res.get('axis_yaw_map')
            self.get_logger().info(f"#{t.id}: {res.get('class')} {res.get('posture')} axis "
                                   f"{None if ax is None else round(math.degrees(ax))} {res.get('error', '')}")

    def one(self, t):
        bf = self.best_frame(t)
        if bf is None:
            return {'error': 'no frame shows the target'}
        rng, f, T, K, u, v = bf
        img = cv2.imdecode(np.frombuffer(bytes(f.color.data), np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        half = int(max(70, K[0, 0] * 0.17 / rng))
        x0, y0 = max(0, int(u) - half), max(0, int(v) - half)
        x1, y1 = min(W, int(u) + half), min(H, int(v) + half)
        crop = img[y0:y1, x0:x1]
        sc = 512.0 / max(crop.shape[:2])
        crop_s = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        ok, jpg = cv2.imencode('.jpg', crop_s, [cv2.IMWRITE_JPEG_QUALITY, 90])
        stamp = f'{f.header.stamp.sec}_{f.header.stamp.nanosec // 1000000:03d}'
        name = f'{stamp}_{t.id}'
        (self.out_dir / f'{name}.jpg').write_bytes(jpg.tobytes())
        t0 = time.time()
        raw = self.ask(jpg.tobytes(), crop_s.shape[1], crop_s.shape[0])
        dt = time.time() - t0
        js = json.loads(raw[raw.find('{'):raw.rfind('}') + 1])
        out = {'class': js.get('class', 'unknown'), 'posture': js.get('posture', 'unknown'), 'raw': raw,
               'gpt_s': round(dt, 2), 'range_m': round(rng, 3), 'frame_stamp': stamp, 'crop': f'{name}.jpg',
               'depth_yaw_map': t.yaw_rad, 'depth_lw': [t.length_m, t.width_m, t.height_m]}
        e1, e2 = js.get('end1'), js.get('end2')
        if out['posture'] == 'lying' and (e1 or e2) and not (e1 and e2):
            # one end only (the other cut off / hidden): the depth centre of the item is the other point
            z = max(0.015, 0.5 * min(t.height_m, 0.08))
            ex, ey = e1 or e2
            p = self.floor_point(T, K, x0 + ex / sc, y0 + ey / sc, z)
            if p is not None and math.hypot(p[0] - t.position.x, p[1] - t.position.y) > 0.03:
                a = math.remainder(math.atan2(p[1] - t.position.y, p[0] - t.position.x), math.pi)
                out['axis_yaw_map'] = a + math.pi if a <= -math.pi / 2 else a
                out['ends_map'] = [[float(p[0]), float(p[1])], [t.position.x, t.position.y]]
                out['axis_from'] = 'one end + depth centre'
        if out['posture'] == 'lying' and e1 and e2:
            z = max(0.015, 0.5 * min(t.height_m, 0.08))
            pts = []
            for ex, ey in (e1, e2):
                fu, fv = x0 + ex / sc, y0 + ey / sc
                p = self.floor_point(T, K, fu, fv, z)
                if p is None:
                    break
                pts.append([float(p[0]), float(p[1])])
            if len(pts) == 2:
                a = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
                a = math.remainder(a, math.pi)
                if a <= -math.pi / 2:
                    a += math.pi
                out['axis_yaw_map'] = a
                out['ends_map'] = pts
                out['axis_len_m'] = round(math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]), 3)
        (self.out_dir / f'{name}.json').write_text(json.dumps(out, indent=1))
        return out


def main():
    load_env()
    rclpy.init()
    n = TargetPoseGpt()
    rclpy.spin(n)


if __name__ == '__main__':
    main()
