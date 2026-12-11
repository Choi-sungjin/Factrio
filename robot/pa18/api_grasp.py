#!/usr/bin/env python3
"""OpenAI 비전 API로 물체 위치를 받아 팔로 잡아 본다.

  흐름: 컬러+깊이 한 장 → API가 물체 픽셀(u,v) 반환 → 깊이로 3D → TF로 base_link → 역기구학 → 팔/그리퍼

사용법 (pa18, 로봇 launch가 떠 있는 상태):
  api_grasp.py "빨간 블록"                 # 연습: API 호출+계산만, 팔은 안 움직임 (기본)
  api_grasp.py "빨간 블록" --move pregrasp # 물체 앞 6 cm 지점까지만 간다 (팔이 움직인다)
  api_grasp.py "빨간 블록" --move grasp    # 열기→접근→닫기→들기 (팔이 움직인다)
  api_grasp.py --check-fk                  # 역기구학 모델과 TF가 맞는지 확인 (안 움직임)
  api_grasp.py --release                   # 그리퍼 열기
  api_grasp.py --ready                     # 팔을 준비 자세로

키: 환경변수 OPENAI_API_KEY 또는 ~/.config/robot_api/openai_key.txt (chmod 600)
결과: ~/api_grasp/runs/<시각>/ 에 view.jpg, annotated.jpg, result.json
"""
import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ---------------- 설정 ----------------
MODEL = os.environ.get('GRASP_MODEL', 'gpt-6.2-sol')
SERVICE_TIER = os.environ.get('GRASP_SERVICE_TIER', 'ultrafast')
API_URL = 'https://api.openai.com/v1/responses'
KEY_FILE = Path.home() / '.config/robot_api/openai_key.txt'
RUNS = Path.home() / 'api_grasp/runs'

COLOR_TOPIC = '/camera/color/image_raw'
DEPTH_TOPIC = '/camera/aligned_depth_to_color/image_raw'
INFO_TOPIC = '/camera/aligned_depth_to_color/camera_info'
BASE = 'base_link'

# 팔 치수 (URDF에서 읽음, base_link 기준)
SHOULDER_X = -0.092 + 0.012          # joint1 축 x
SHOULDER_Z = 0.091 + 0.017 + 0.0595  # joint2 높이
L1 = math.hypot(0.024, 0.128)         # joint2→joint3
L1_ANG = math.atan2(0.128, 0.024)     # 관절 0일 때 위팔 각도(수평 기준)
L2 = 0.124                            # joint3→joint4
LIMITS = [(-3.1415, 3.14), (-2.0755, 1.8545), (-2.0417, 1.5708), (-1.8239, 2.1813)]
MARGIN = 0.08                         # 관절 한계에서 남길 여유(rad)

GRIP_OPEN = 0.015    # m (한계 +0.019)
GRIP_CLOSE = -0.009  # m (전류 제한 걸린 위치 제어라 물체에서 멈춘다)
READY = [0.0, -0.6, 0.3, 0.9]  # 준비 자세: 팔을 앞쪽 위로 든 자세
ARM = ['joint1', 'joint2', 'joint3', 'joint4']

PROMPT = """You are the vision module of a small mobile manipulator (TurtleBot3 Waffle + 4-DOF arm).
The image is {w}x{h} pixels from the robot's front RGB camera.
Target object: "{target}".
Find that object. Return the pixel where the gripper should close (center of the graspable part),
and a tight bounding box. Pixel coordinates: x right, y down, origin top-left, integers within the image.
If the object is not clearly visible, set found=false and explain in note. Note must be short Korean."""

SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'properties': {
        'found': {'type': 'boolean'},
        'x': {'type': 'integer'},
        'y': {'type': 'integer'},
        'box': {'type': 'array', 'items': {'type': 'integer'}, 'description': '[x0,y0,x1,y1]'},
        'label': {'type': 'string'},
        'note': {'type': 'string'},
    },
    'required': ['found', 'x', 'y', 'box', 'label', 'note'],
}


# ---------------- API ----------------
def api_key():
    k = os.environ.get('OPENAI_API_KEY', '').strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text().strip()
    if not k:
        sys.exit(f'API 키 없음: OPENAI_API_KEY 또는 {KEY_FILE}')
    return k


def ask_api(jpeg, target, w, h):
    body = {
        'model': MODEL,
        'input': [{'role': 'user', 'content': [
            {'type': 'input_text', 'text': PROMPT.format(w=w, h=h, target=target)},
            {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()},
        ]}],
        'text': {'format': {'type': 'json_schema', 'name': 'grasp_point', 'strict': True, 'schema': SCHEMA}},
    }
    if SERVICE_TIER:
        body['service_tier'] = SERVICE_TIER
    req = urllib.request.Request(API_URL, json.dumps(body).encode(), {
        'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'})
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f'API 오류 {e.code}: {e.read().decode(errors="replace")[:600]}')
    dt = time.monotonic() - t
    text = resp.get('output_text')
    if not text:
        for item in resp.get('output', []):
            for c in item.get('content', []) or []:
                if c.get('type') == 'output_text':
                    text = c['text']
    if not text:
        sys.exit('API 응답에 텍스트 없음: ' + json.dumps(resp)[:600])
    return json.loads(text), dt, resp.get('model'), resp.get('service_tier'), resp.get('usage')


# ---------------- 역기구학 ----------------
def fk_plane(q2, q3, q4, tool):
    """어깨(joint2) 기준 평면 좌표 (r, z): 손목(joint4)과 도구점."""
    t2 = L1_ANG - q2
    t3 = -(q2 + q3)
    t4 = -(q2 + q3 + q4)
    wr = L1 * math.cos(t2) + L2 * math.cos(t3)
    wz = L1 * math.sin(t2) + L2 * math.sin(t3)
    return (wr, wz), (wr + tool * math.cos(t4), wz + tool * math.sin(t4))


def fk_base(q, tool):
    (_, _), (r, z) = fk_plane(q[1], q[2], q[3], tool)
    return SHOULDER_X + r * math.cos(q[0]), r * math.sin(q[0]), SHOULDER_Z + z


def within(q):
    return all(lo + MARGIN <= v <= hi - MARGIN for v, (lo, hi) in zip(q, LIMITS))


def ik(x, y, z, pitch, tool):
    """base_link 점(x,y,z)에 도구점을, 그리퍼를 수평에서 pitch(rad, 음수=아래) 만큼 숙여 맞춘다."""
    q1 = math.atan2(y, x - SHOULDER_X)
    r = math.hypot(x - SHOULDER_X, y)
    zr = z - SHOULDER_Z
    wr, wz = r - tool * math.cos(pitch), zr - tool * math.sin(pitch)
    d = math.hypot(wr, wz)
    if d > L1 + L2 - 1e-4 or d < abs(L1 - L2) + 1e-4:
        return None
    a = math.acos(max(-1, min(1, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d))))
    t2 = math.atan2(wz, wr) + a           # 팔꿈치 위로
    t3 = math.atan2(wz - L1 * math.sin(t2), wr - L1 * math.cos(t2))
    q2 = L1_ANG - t2
    q3 = -t3 - q2
    q4 = -pitch - q2 - q3
    q = [q1, q2, q3, q4]
    q = [math.atan2(math.sin(v), math.cos(v)) for v in q]
    if not within(q):
        return None
    # 손목·팔꿈치가 바닥에 닿지 않게
    elbow_z = SHOULDER_Z + L1 * math.sin(t2)
    wrist_z = SHOULDER_Z + wz
    if min(elbow_z, wrist_z) < 0.03:
        return None
    if hits_camera(q, tool):
        return None
    return q


# 카메라(D435+마운트) 차지 공간, base_link 기준 상자 (여유 포함)
CAM_BOX = ((0.07, 0.16), (-0.065, 0.075), (-0.01, 0.115))


def hits_camera(q, tool):
    """위팔·아래팔·그리퍼를 선분으로 보고 카메라 상자를 지나는지 본다."""
    t2, t3, t4 = L1_ANG - q[1], -(q[1] + q[2]), -(q[1] + q[2] + q[3])
    pts_rz = [(0.0, 0.0)]
    pts_rz.append((pts_rz[-1][0] + L1 * math.cos(t2), pts_rz[-1][1] + L1 * math.sin(t2)))
    pts_rz.append((pts_rz[-1][0] + L2 * math.cos(t3), pts_rz[-1][1] + L2 * math.sin(t3)))
    pts_rz.append((pts_rz[-1][0] + (tool + 0.02) * math.cos(t4), pts_rz[-1][1] + (tool + 0.02) * math.sin(t4)))
    c, s = math.cos(q[0]), math.sin(q[0])
    (x0, x1), (y0, y1), (z0, z1) = CAM_BOX
    for (ra, za), (rb, zb) in zip(pts_rz, pts_rz[1:]):
        for k in np.linspace(0, 1, 15):
            r, z = ra + k * (rb - ra), SHOULDER_Z + za + k * (zb - za)
            x, y = SHOULDER_X + r * c, r * s
            if x0 < x < x1 and y0 < y < y1 and z0 < z < z1:
                return True
    return False


def plan_grasp(p, tool, back):
    """가능한 한 아래로 숙인 자세부터 찾는다. 접근 경로 전체가 풀려야 채택."""
    x, y, z = p
    for deg in range(-90, 31, 5):
        pitch = math.radians(deg)
        horiz = math.hypot(x - SHOULDER_X, y)
        ux, uy = (x - SHOULDER_X) / horiz, y / horiz
        dr, dz = math.cos(pitch), math.sin(pitch)
        path = []
        for s in np.linspace(back, 0.0, 6):  # 접근: 그리퍼 축 방향으로 back→0
            q = ik(x - s * dr * ux, y - s * dr * uy, z - s * dz, pitch, tool)
            if q is None:
                break
            path.append(q)
        else:
            lift = ik(x, y, z + 0.06, pitch, tool)
            if lift is None:
                continue
            return dict(pitch_deg=deg, approach=path, lift=lift)
    return None


# ---------------- ROS ----------------
class Robot:
    def __init__(self):
        import rclpy
        from rclpy.action import ActionClient
        from control_msgs.action import FollowJointTrajectory
        from sensor_msgs.msg import Image, CameraInfo, JointState
        import tf2_ros
        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node('api_grasp')
        self.state, self.latest = {}, {}
        n = self.node
        n.create_subscription(JointState, '/joint_states', lambda m: self.state.update(zip(m.name, m.position)), 10)
        n.create_subscription(Image, COLOR_TOPIC, lambda m: self.latest.__setitem__('color', m), 2)
        n.create_subscription(Image, DEPTH_TOPIC, lambda m: self.latest.__setitem__('depth', m), 2)
        n.create_subscription(CameraInfo, INFO_TOPIC, lambda m: self.latest.__setitem__('info', m), 2)
        self.tf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tf, n)
        self.FJT = FollowJointTrajectory
        self.arm = ActionClient(n, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.grip = ActionClient(n, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')

    def spin(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def wait(self, cond, sec, what):
        end = time.monotonic() + sec
        while not cond():
            if time.monotonic() > end:
                sys.exit(f'{what} 시간 초과')
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def joints(self):
        self.wait(lambda: all(j in self.state for j in ARM), 5, '/joint_states')
        return [self.state[j] for j in ARM]

    def snapshot(self):
        self.latest.clear()
        self.wait(lambda: len(self.latest) == 3, 8, '카메라 토픽')
        c, d, info = self.latest['color'], self.latest['depth'], self.latest['info']
        img = np.frombuffer(bytes(c.data), np.uint8).reshape(c.height, c.step)[:, :c.width * 3].reshape(c.height, c.width, 3)
        if c.encoding == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        depth = np.frombuffer(bytes(d.data), np.uint16).reshape(d.height, d.step // 2)[:, :d.width]
        return img.copy(), depth.copy(), info

    def lookup(self, src, dst=BASE):
        from rclpy.time import Time
        self.wait(lambda: self.tf.can_transform(dst, src, Time()), 5, f'TF {dst}<-{src}')
        t = self.tf.lookup_transform(dst, src, Time()).transform
        q = t.rotation
        R = np.array([
            [1 - 2 * (q.y ** 2 + q.z ** 2), 2 * (q.x * q.y - q.z * q.w), 2 * (q.x * q.z + q.y * q.w)],
            [2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.x ** 2 + q.z ** 2), 2 * (q.y * q.z - q.x * q.w)],
            [2 * (q.x * q.z - q.y * q.w), 2 * (q.y * q.z + q.x * q.w), 1 - 2 * (q.x ** 2 + q.y ** 2)]])
        return R, np.array([t.translation.x, t.translation.y, t.translation.z])

    def _send(self, client, names, points, what):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint
        if not client.wait_for_server(timeout_sec=5.0):
            sys.exit(f'{what} 액션 서버 없음')
        g = self.FJT.Goal()
        g.trajectory.joint_names = names
        for pos, t in points:
            g.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(v) for v in pos], time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        g.trajectory.points[-1].velocities = [0.0] * len(names)
        f = client.send_goal_async(g)
        self.rclpy.spin_until_future_complete(self.node, f)
        h = f.result()
        if not h.accepted:
            sys.exit(f'{what} 목표 거절됨')
        r = h.get_result_async()
        self.rclpy.spin_until_future_complete(self.node, r, timeout_sec=points[-1][1] + 10)
        res = r.result()
        code = res.result.error_code if res else '시간 초과'
        print(f'  {what}: 결과 {code} {res.result.error_string if res else ""}')
        return code == 0

    def to_base(self, p_odom):
        """odom에 고정해 둔 점을 지금의 base_link 좌표로."""
        R, t = self.lookup('odom')  # base_link <- odom
        return R @ p_odom + t

    def drive_to(self, p_odom, standoff, max_travel=1.0):
        """물체 쪽으로 돌고, base_link x가 standoff가 될 때까지 천천히 전진. /odom TF로 피드백."""
        from geometry_msgs.msg import TwistStamped
        pub = self.node.create_publisher(TwistStamped, '/cmd_vel', 1)

        def send(v, w):
            m = TwistStamped()
            m.header.stamp = self.node.get_clock().now().to_msg()
            m.header.frame_id = BASE
            m.twist.linear.x, m.twist.angular.z = float(v), float(w)
            pub.publish(m)

        R0, t0 = self.lookup(BASE, 'odom')  # odom <- base_link (출발 위치)
        start = t0.copy()
        try:
            phase, end = 'turn', time.monotonic() + 40
            while time.monotonic() < end:
                self.rclpy.spin_once(self.node, timeout_sec=0.0)
                p = self.to_base(p_odom)
                yaw_err = math.atan2(p[1], p[0] - SHOULDER_X)
                _, tn = self.lookup(BASE, 'odom')
                if np.linalg.norm(tn[:2] - start[:2]) > max_travel:
                    print('  최대 이동 거리 도달, 멈춤')
                    break
                if phase == 'turn':
                    if abs(yaw_err) < math.radians(2):
                        phase = 'forward'
                        continue
                    send(0.0, max(-0.3, min(0.3, 1.2 * yaw_err)))
                else:
                    gap = p[0] - standoff
                    if gap < 0.004:
                        break
                    send(max(0.015, min(0.06, 0.8 * gap)), max(-0.2, min(0.2, 1.0 * yaw_err)))
                time.sleep(0.05)
        finally:
            for _ in range(5):
                send(0.0, 0.0)
                time.sleep(0.05)
        self.spin(0.5)
        _, tn = self.lookup(BASE, 'odom')
        print(f'  주행 끝: 이동 {np.linalg.norm(tn[:2] - start[:2]):.3f} m · 물체 base_link {np.round(self.to_base(p_odom), 3)}')

    def move_arm(self, waypoints, sec_each):
        pts = [(q, sec_each * (i + 1)) for i, q in enumerate(waypoints)]
        return self._send(self.arm, ARM, pts, '팔')

    def gripper(self, m, sec=2.0):
        return self._send(self.grip, ['gripper_left_joint'], [([m], sec)], f'그리퍼 {m:+.3f} m')


def pixel_depth(depth, u, v, box):
    h, w = depth.shape
    for r in (3, 6, 10):
        win = depth[max(0, v - r):min(h, v + r + 1), max(0, u - r):min(w, u + r + 1)]
        vals = win[win > 0]
        if vals.size >= 5:
            return float(np.median(vals)) / 1000.0
    x0, y0, x1, y1 = box
    win = depth[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    vals = win[win > 0]
    return float(np.percentile(vals, 30)) / 1000.0 if vals.size else None


def fmt(q):
    return '[' + ', '.join(f'{v:+.3f}' for v in q) + ']'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target', nargs='?', help='잡을 물체 (예: "빨간 블록")')
    ap.add_argument('--move', choices=['none', 'pregrasp', 'grasp'], default='none')
    ap.add_argument('--tool', type=float, default=0.105, help='joint4→잡는 점 거리(m), 손가락 사이 중앙')
    ap.add_argument('--back', type=float, default=0.06, help='접근 시작 거리(m)')
    ap.add_argument('--depth-offset', type=float, default=0.012, help='보이는 면→물체 중심 보정(m)')
    ap.add_argument('--min-z', type=float, default=0.012, help='잡는 점 최저 높이(base_link, m)')
    ap.add_argument('--standoff', type=float, default=0.20, help='주행 후 물체의 base_link x(m)')
    ap.add_argument('--max-drive', type=float, default=0.8, help='최대 주행 거리(m)')
    ap.add_argument('--no-drive', action='store_true', help='주행하지 않고 제자리에서 팔만 뻗어 잡기')
    ap.add_argument('--yes', action='store_true', help='움직이기 전 확인 생략')
    ap.add_argument('--check-fk', action='store_true')
    ap.add_argument('--release', action='store_true')
    ap.add_argument('--ready', action='store_true')
    a = ap.parse_args()

    rb = Robot()
    if a.check_fk:
        q = rb.joints()
        _, p = rb.lookup('end_effector_link')
        print('관절', fmt(q))
        print('TF  end_effector_link', np.round(p, 4))
        print('모델 FK(tool=0.126)  ', np.round(fk_base(q, 0.126), 4))
        print('차이 mm', round(float(np.linalg.norm(p - np.array(fk_base(q, 0.126)))) * 1000, 1))
        return
    if a.release:
        rb.gripper(GRIP_OPEN)
        return
    if a.ready:
        q = rb.joints()
        rb.move_arm([[q[0]] + READY[1:], READY], 3.0)
        return
    if not a.target:
        ap.error('잡을 물체를 적어 주세요')

    out = RUNS / time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    img, depth, info = rb.snapshot()
    h, w = img.shape[:2]
    cv2.imwrite(str(out / 'view.jpg'), img)
    ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])

    print(f'API 호출: {MODEL} (service_tier={SERVICE_TIER}) · 대상 "{a.target}"')
    ans, dt, model_used, tier_used, usage = ask_api(jpg.tobytes(), a.target, w, h)
    print(f'  응답 {dt:.2f}초 · 모델 {model_used} · tier {tier_used}')
    print('  ', json.dumps(ans, ensure_ascii=False))
    result = dict(target=a.target, api=ans, api_sec=round(dt, 3), model=model_used, tier=tier_used, usage=usage)

    def save():
        (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))

    if not ans['found']:
        save()
        sys.exit(f'물체를 못 찾음: {ans["note"]}  (사진: {out}/view.jpg)')
    u, v = min(max(ans['x'], 0), w - 1), min(max(ans['y'], 0), h - 1)
    box = (ans['box'] + [0, 0, w, h])[:4]

    ann = img.copy()
    cv2.rectangle(ann, tuple(box[:2]), tuple(box[2:]), (0, 255, 0), 2)
    cv2.drawMarker(ann, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(ann, ans['label'] if ans['label'].isascii() else 'target', (box[0], max(15, box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(out / 'annotated.jpg'), ann)

    zc = pixel_depth(depth, u, v, box)
    if not zc:
        save()
        sys.exit('그 위치에 깊이 값이 없음 (너무 가깝거나 반사)')
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    zc += a.depth_offset
    pc = np.array([(u - cx) * zc / fx, (v - cy) * zc / fy, zc])
    R, t = rb.lookup(info.header.frame_id)
    pb = R @ pc + t
    Ro, to = rb.lookup(BASE, 'odom')
    p_odom = Ro @ pb + to  # 주행해도 변하지 않게 odom에 고정
    print(f'  픽셀 ({u},{v}) 깊이 {zc:.3f} m → base_link x={pb[0]:.3f} y={pb[1]:.3f} z={pb[2]:.3f}')
    result.update(pixel=[u, v], depth_m=round(zc, 4), point_base=[round(float(c), 4) for c in pb])

    dist = math.hypot(pb[0], pb[1])
    if a.no_drive:
        need_drive = False
    else:
        need_drive = bool(pb[0] - a.standoff > 0.01) or bool(abs(math.atan2(pb[1], pb[0] - SHOULDER_X)) > math.radians(5))
    if need_drive and dist > a.standoff + a.max_drive:
        save()
        sys.exit(f'물체가 너무 멉니다 ({dist:.2f} m). {a.standoff + a.max_drive:.2f} m 안쪽에 두세요.')
    # 계획은 '주행 후' 위치로 미리 계산해 본다 (정면, x=standoff)
    exp = [a.standoff, 0.0, pb[2]] if need_drive else list(pb)
    exp[2] = max(exp[2], a.min_z)
    plan = plan_grasp(exp, a.tool, a.back)
    if plan is None:
        save()
        if a.no_drive:
            diff_cm = (pb[0] - 0.22) * 100
            move_msg = f"로봇 쪽으로 약 {diff_cm:.1f} cm 더 가까이" if diff_cm > 0 else f"로봇에서 약 {-diff_cm:.1f} cm 더 멀리"
            sys.exit(f'제자리 잡기 실패: 현재 위치(x={pb[0]:.3f}, y={pb[1]:.3f}, z={pb[2]:.3f})는 팔이 닿지 않습니다.\n'
                     f'팔이 닿는 최적 범위는 base_link 기준 x 0.20~0.25 m 입니다.\n'
                     f'물체를 {move_msg} 놓아주세요.')
        sys.exit(f'주행 후에도 팔이 닿지 않습니다 (예상 위치 {np.round(exp, 3)}). --standoff를 줄여 보세요.')
    print(f'  주행: {"물체 쪽으로 돌고 약 %.2f m 전진" % max(0.0, pb[0] - a.standoff) if need_drive else "필요 없음(제자리 모드)" if a.no_drive else "필요 없음"}')
    print(f'  예상 계획: 그리퍼 숙임 {plan["pitch_deg"]}° · 잡는 자세 {fmt(plan["approach"][-1])}')
    result.update(need_drive=need_drive, expected_plan=plan)
    save()
    print(f'  기록: {out}')

    if a.move == 'none':
        print('연습 모드라 로봇은 움직이지 않았습니다. annotated.jpg에서 표시 위치를 확인하세요.')
        return
    if not a.yes and input(f'로봇이 움직입니다 ({"주행+" if need_drive else ""}팔 {a.move}). 진행할까요? [y/N] ').strip().lower() != 'y':
        print('취소')
        return

    if need_drive:
        print('0) 물체 앞까지 주행')
        rb.drive_to(p_odom, a.standoff, a.max_drive)
        pb = rb.to_base(p_odom)
    grasp = [float(pb[0]), float(pb[1]), max(float(pb[2]), a.min_z)]
    plan = plan_grasp(grasp, a.tool, a.back)
    if plan is None:
        save()
        sys.exit(f'주행 후 위치 {np.round(grasp, 3)}에 팔이 닿지 않습니다. 멈춥니다.')
    print(f'  최종 계획: 숙임 {plan["pitch_deg"]}° · 잡는 점 {np.round(grasp, 3)}')
    result.update(grasp_point=grasp, plan=plan)
    save()
    q0 = rb.joints()
    pre = plan['approach'][0]
    via = [pre[0]] + READY[1:]
    print('1) 그리퍼 열기 · 준비 자세 경유 · 접근 시작점')
    if not rb.gripper(GRIP_OPEN):
        return
    if not rb.move_arm([[q0[0]] + READY[1:], via, pre], 3.0):
        return
    if a.move == 'pregrasp':
        print('접근 시작점에서 멈춤. 물체와 그리퍼 위치를 눈으로 확인하세요.')
        return
    print('2) 물체 쪽으로 천천히 접근')
    if not rb.move_arm(plan['approach'][1:], 0.8):
        return
    print('3) 닫기')
    rb.gripper(GRIP_CLOSE, 2.0)
    rb.spin(0.5)
    g = rb.state.get('gripper_left_joint', 0.0)
    held = g > GRIP_CLOSE + 0.003
    print(f'  그리퍼 {g:+.4f} m → {"무언가 잡힘" if held else "빈손으로 닫힘"}')
    print('4) 들기 · 준비 자세')
    rb.move_arm([plan['lift'], via], 2.0)
    rb.spin(0.3)
    g2 = rb.state.get('gripper_left_joint', 0.0)
    result['grip_after_close'] = g
    result['grip_after_lift'] = g2
    result['held'] = bool(g2 > GRIP_CLOSE + 0.003)
    save()
    print('결과:', '잡았습니다' if result['held'] else '놓쳤거나 못 잡았습니다', f'(그리퍼 {g2:+.4f} m)')
    print('놓으려면: api_grasp.py --release')


if __name__ == '__main__':
    main()
