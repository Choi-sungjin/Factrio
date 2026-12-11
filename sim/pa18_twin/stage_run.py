#!/usr/bin/env python3
"""단계 시험 반복·채점(트윈). 시뮬 정답(/sim/items)으로 채점하고, 미션의 자기 판단이 정답과 맞았는지도 본다.

  python3 sim/pa18_twin/stage_run.py pick --item Item1 --pose lying -n 10 --zone mid
  python3 sim/pa18_twin/stage_run.py pick_place --item Item1 --pose lying -n 10 --zone bin30
  python3 sim/pa18_twin/stage_run.py judge --item Item2 --pose up --dist 0.5,0.8,1.2

필요: run_isaac_arena.py(/sim/items, /sim/set_item), brain_mission_node(/brain_mission/stage_test).
결과: ~/.cache/factrio/twin/stage/<이름>/trials.jsonl, summary.json
"""
import argparse
import json
import math
import random
import threading
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import Empty, String

CLS_TO_KIND = {'can': 'can', 'pet_bottle': 'bottle', 'paper_pack': 'carton'}
KIND_TO_BIN = {'can': 'BinCan', 'bottle': 'BinPet', 'carton': 'BinPaper'}
KIND_TO_TAG = {'can': 30, 'bottle': 31, 'carton': 32}
# 시뮬 배치(mm, mission_props_twin.json)와 같은 좌표계. 원점은 수거함 정답 위치로 맞춘다.
BIN_MM = {'BinCan': (1419.0, 2083.0), 'BinPet': (933.0, 2083.0), 'BinPaper': (445.0, 2083.0)}
ZONES_MM = {
    'mid': ((750.0, 1550.0), (880.0, 1180.0)),        # 가운데 트인 바닥
    'bin30': ((1250.0, 1500.0), (1420.0, 1640.0)),    # 캔 수거함 앞(동쪽 칸막이 x 1670~ 피함)
}


class Rig:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node('stage_run')
        self.items = None
        self.result = None
        self.lock = threading.Lock()
        self.node.create_subscription(String, '/sim/items', self._on_items, 5)
        self.node.create_subscription(String, '/brain_mission/stage_result', self._on_result, 5)
        self.reply = None
        self.node.create_subscription(String, '/brain/reply', self._on_reply, 5)
        self.pub_instr = self.node.create_publisher(String, '/brain/instruction', 10)
        self.pub_cancel = self.node.create_publisher(Empty, '/brain_mission/cancel', 10)
        self.pub_set = self.node.create_publisher(String, '/sim/set_item', 10)
        self.pub_robot = self.node.create_publisher(String, '/sim/set_robot', 10)
        self.pub_init = self.node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.map = None
        self.need_reset = False
        self.pub_stage = self.node.create_publisher(String, '/brain_mission/stage_test', 10)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    # 지도(출발 자세 = 지도 원점)로 로봇 둘레 벽까지 거리
    def clearance(self):
        import cv2
        import numpy as np
        import yaml
        if self.map is None:
            d = Path.home() / '.cache/factrio/twin/maps'
            y = yaml.safe_load((d / 'arena_twin.yaml').read_text())
            im = cv2.imread(str(d / 'arena_twin.pgm'), cv2.IMREAD_GRAYSCALE)
            free = (im >= 250).astype(np.uint8) * 255
            self.map = (cv2.distanceTransform(free, cv2.DIST_L2, 5) * y['resolution'], y['resolution'], y['origin'][:2])
        dist, res, (mox, moy) = self.map
        sx, sy, syaw = self.start_pose()
        r = self.snap()['robot']
        dx, dy = r['x'] - sx, r['y'] - sy
        c, s = math.cos(syaw), math.sin(syaw)
        mx, my = c * dx + s * dy, -s * dx + c * dy
        H, W = dist.shape
        i, j = int((mx - mox) / res), int(H - 1 - (my - moy) / res)
        return float(dist[j, i]) if 0 <= i < W and 0 <= j < H else 0.0

    def start_pose(self):
        ox, oy = self.origin()
        return ox + 1.370, oy + 0.462, math.pi / 2              # mission_props_twin.json robot_start_mm_deg

    def amcl_truth(self):
        """AMCL에 시뮬 정답 위치(지도 = 출발 자세 기준)를 알린다. 단계 시험은 위치추정 오차를 빼고 그 단계만 본다
        (트윈: 시험 중 AMCL이 앞뒤 방향으로 0.6 m 틀려 지도 기준 판단·Nav2 경로가 어긋났다)."""
        sx, sy, syaw = self.start_pose()
        r = self.snap()['robot']
        dx, dy = r['x'] - sx, r['y'] - sy
        c, s = math.cos(syaw), math.sin(syaw)
        mx, my, myaw = c * dx + s * dy, -s * dx + c * dy, r['yaw'] - syaw
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.pose.pose.position.x, m.pose.pose.position.y = mx, my
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = 0.0025
        m.pose.covariance[35] = 0.003
        for _ in range(3):
            self.pub_init.publish(m)
            time.sleep(0.5)
        time.sleep(2.0)

    def reset_robot(self):
        """끼였거나 벽에 붙은 로봇을 출발 자리로 옮기고 AMCL에 출발 자세(지도 원점)를 다시 알린다."""
        sx, sy, syaw = self.start_pose()
        self.pub_robot.publish(String(data=json.dumps({'x': sx, 'y': sy, 'yaw_deg': math.degrees(syaw)})))
        time.sleep(3.0)
        self.amcl_truth()

    def cancel_and_wait(self, timeout=120.0):
        """시간 제한에 걸린 시험: 미션을 취소하고 결과(취소)가 나올 때까지 기다린다(다음 요청이 busy로 거절되지 않게)."""
        with self.lock:
            self.result = None
        self.pub_cancel.publish(Empty())
        t = time.time()
        while time.time() - t < timeout:
            time.sleep(0.5)
            with self.lock:
                if self.result is not None:
                    return True
        return False

    def _on_items(self, m):
        with self.lock:
            self.items = json.loads(m.data)

    def _on_result(self, m):
        with self.lock:
            self.result = json.loads(m.data)

    def _on_reply(self, m):
        with self.lock:
            self.reply = m.data

    def stage_call(self, req, timeout=60.0):
        with self.lock:
            self.result = None
        self.pub_stage.publish(String(data=json.dumps(req)))
        t = time.time()
        while time.time() - t < timeout:
            time.sleep(0.3)
            with self.lock:
                if self.result is not None:
                    return self.result
        return None

    def snap(self):
        with self.lock:
            return self.items

    def wait_items(self, timeout=90.0):
        t = time.time()
        while time.time() - t < timeout:
            if self.snap():
                return self.snap()
            time.sleep(0.2)
        raise RuntimeError('no /sim/items (run_isaac_arena.py with stage test support?)')

    def set_item(self, **kw):
        self.pub_set.publish(String(data=json.dumps(kw)))

    def item(self, name):
        s = self.snap()
        return next(i for i in s['items'] if i['name'] == name)

    def origin(self):
        """세트 원점(월드 m): 캔 수거함 범위 중심 − 배치 mm."""
        b = next(b for b in self.snap()['bins'] if b['name'] == 'BinCan')
        cx, cy = 0.5 * (b['min'][0] + b['max'][0]), 0.5 * (b['min'][1] + b['max'][1])
        return cx - BIN_MM['BinCan'][0] / 1000.0, cy - BIN_MM['BinCan'][1] / 1000.0


def rel_of(robot, x, y):
    dx, dy = x - robot['x'], y - robot['y']
    c, s = math.cos(robot['yaw']), math.sin(robot['yaw'])
    return [c * dx + s * dy, -s * dx + c * dy]


def pick_spot(rig, zone, rng, min_d=0.45, max_d=1.0):
    ox, oy = rig.origin()
    (x0, x1), (y0, y1) = ZONES_MM[zone]
    robot = rig.snap()['robot']
    # 거리 조건(로봇 밑에 놓지 않기)은 지키고, 못 찾으면 구역을 0.1 m씩 넓힌다(최대 0.4 m)
    for grow in (0.0, 100.0, 200.0, 300.0, 400.0):
        for _ in range(400):
            x = ox + rng.uniform(x0 - grow, x1 + grow) / 1000.0
            y = oy + rng.uniform(y0 - grow, y1 + grow) / 1000.0
            d = math.hypot(x - robot['x'], y - robot['y'])
            if min_d <= d <= max_d:
                return x, y
    raise RuntimeError(f'no spot {min_d:.2f}~{max_d:.2f} m from the robot near zone {zone}')


PLACEABLE = {('can', False), ('can', True), ('carton', False), ('carton', True), ('bottle', False)}   # 누운 페트병은 수거함보다 길다


def run_mission(rig, a, rng, k):
    """S5: 기억 초기화 → 물체 셋을 처음 배치(±8 cm, 방향 무작위)에 → "분리수거해줘" → 응답까지 → 정답 채점."""
    rig.stage_call({'stage': 'reset'})
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'config/mission_props_twin.json').read_text())
    ox, oy = rig.origin()
    for it in cfg['default_items']:
        x = ox + it['xy_mm'][0] / 1000.0 + rng.uniform(-0.08, 0.08)
        y = oy + it['xy_mm'][1] / 1000.0 + rng.uniform(-0.08, 0.08)
        rig.set_item(name=it['name'], x=x, y=y, yaw_deg=rng.uniform(-180.0, 180.0), pose=a.pose)
    time.sleep(8.0)
    start = {i['name']: i for i in rig.snap()['items']}
    with rig.lock:
        rig.reply = None
    t0 = time.time()
    rig.pub_instr.publish(String(data=a.instruction))
    reply = None
    while time.time() - t0 < a.timeout:
        time.sleep(1.0)
        with rig.lock:
            reply = rig.reply
        if reply is not None:
            break
    if reply is None:
        print('  timeout: cancelling the mission', flush=True)
        rig.pub_cancel.publish(Empty())
        time.sleep(30.0)
    time.sleep(3.0)
    fin = {i['name']: i for i in rig.snap()['items']}
    items = []
    ok_all = True
    for name, i0 in start.items():
        kind = CLS_TO_KIND[i0['cls']]
        placeable = (kind, i0['lying']) in PLACEABLE
        in_bin = fin[name]['in_bin']
        good = (in_bin == KIND_TO_BIN[kind]) if placeable else (in_bin is None)
        ok_all = ok_all and good
        items.append({'name': name, 'kind': kind, 'lying': i0['lying'], 'placeable': placeable, 'in_bin': in_bin, 'good': good})
    return {'trial': k, 'request': {'stage': 'mission', 'instruction': a.instruction}, 'items': items, 'reply': reply,
            'wall_s': round(time.time() - t0, 1), 'timeout': reply is None, 'mission': {'reply': reply}, 'pass': ok_all,
            'dist0_m': 0.0, 'lifted_m': 0.0, 'final_in_bin': [i['in_bin'] for i in items]}


def run_trial(rig, a, rng, k):
    moved_robot = False
    # 로봇 옮기기는 오도메트리 기준을 밀어 미션 A* 격자(오도메트리 원점 ±4 m)를 망가뜨린다 → --no-teleport면 하지 않는다
    if not a.no_reset_robot and not a.no_teleport and (rig.need_reset or rig.clearance() < 0.25):
        print(f'  reset robot to the start (clearance {rig.clearance():.2f} m, after {rig.need_reset})', flush=True)
        rig.reset_robot()
        moved_robot = True
    rig.need_reset = False
    if not a.no_reset_robot:
        rig.amcl_truth()
    if a.stage == 'mission':
        return run_mission(rig, a, rng, k)
    # 놓고 → 멈출 때까지(1초에 5 mm 안) 기다리고 → 거리 조건을 벗어나면(누운 캔이 굴러 로봇 밑으로 등) 다시 놓는다
    lo, hi = (0.40, 1.1)
    if a.stage == 'judge':
        d = a.dists[k % len(a.dists)]
        lo, hi = d - 0.15, d + 0.15
    for _ in range(4):
        yaw = rng.uniform(-180.0, 180.0)
        if a.stage == 'judge':
            x, y = pick_spot(rig, a.zone, rng, d - 0.08, d + 0.08)
        else:
            x, y = pick_spot(rig, a.zone, rng)
        rig.set_item(name=a.item, x=x, y=y, yaw_deg=yaw, pose=a.pose)
        # 옮긴 값이 /sim/items에 나올 때까지(몸통 중심이 명령한 자리 0.25 m 안). 옛 위치를 "멈춤"으로 읽지 않게
        moved = False
        for _ in range(20):
            time.sleep(0.5)
            cur = rig.item(a.item)
            if math.hypot(cur['cx'] - x, cur['cy'] - y) < 0.25:
                moved = True
                break
        if not moved:
            print('  re-place: /sim/items did not show the new spot', flush=True)
            continue
        # 멈춤: 시뮬 시각이 1초 넘게 차이 나는 두 메시지 사이에 5 mm 안(같은 메시지를 두 번 읽고 멈췄다고 보지 않게)
        prev, prev_t = rig.item(a.item), rig.snap()['t']
        for _ in range(60):
            time.sleep(0.5)
            snap = rig.snap()
            if snap['t'] - prev_t < 1.0:
                continue
            cur = next(i for i in snap['items'] if i['name'] == a.item)
            if math.hypot(cur['cx'] - prev['cx'], cur['cy'] - prev['cy']) < 0.005:
                break
            prev, prev_t = cur, snap['t']
        it0 = rig.item(a.item)
        robot = rig.snap()['robot']
        rel = rel_of(robot, it0['cx'], it0['cy'])
        if lo <= math.hypot(*rel) <= hi:
            break
        print(f'  re-place: settled {math.hypot(*rel):.2f} m from the robot (want {lo:.2f}~{hi:.2f})', flush=True)
    else:
        raise RuntimeError('item did not settle at a usable distance')
    kind = CLS_TO_KIND[it0['cls']]
    req = {'stage': a.stage, 'rel': [round(rel[0], 3), round(rel[1], 3)], 'kind': a.claim or kind, 'lying': it0['lying']}
    if a.stage == 'pick_place':
        req['tag'] = KIND_TO_TAG[kind]
        if a.forget_bins or moved_robot:                 # 로봇을 옮기면 오도메트리 기준 수거함 기억이 틀어진다
            req['forget_bins'] = True
    with rig.lock:
        rig.result = None
    t0 = time.time()
    rig.pub_stage.publish(String(data=json.dumps(req)))
    z0, zmax = it0['cz'], it0['cz']
    res = None
    while time.time() - t0 < a.timeout:
        time.sleep(0.5)
        cur = rig.item(a.item)
        zmax = max(zmax, cur['cz'])
        with rig.lock:
            res = rig.result
        if res is not None:
            break
    if res is None:
        print('  timeout: cancelling the mission', flush=True)
        rig.cancel_and_wait()
        time.sleep(3.0)
    time.sleep(1.5)
    fin = rig.item(a.item)
    sx, sy, syaw = rig.start_pose()
    c0, s0 = math.cos(syaw), math.sin(syaw)
    fdx, fdy = fin['cx'] - sx, fin['cy'] - sy
    row = {'trial': k, 'request': req, 'truth_kind': kind, 'truth_lying': it0['lying'], 'dist0_m': round(math.hypot(*rel), 3),
           'lifted_m': round(zmax - z0, 3), 'final_in_bin': fin['in_bin'], 'wall_s': round(time.time() - t0, 1),
           'final_map': [round(c0 * fdx + s0 * fdy, 3), round(-s0 * fdx + c0 * fdy, 3), round(fin['cz'], 3)],   # 출발 자세 기준
           'mission': res, 'timeout': res is None}
    m = res or {}
    if m.get('pick') in ('blocked', 'no_path', 'lost') or m.get('place') in ('blocked', 'no_path') or res is None:
        rig.need_reset = m.get('pick') or m.get('place') or 'timeout'
    row['robot_reset'] = moved_robot
    if a.stage == 'judge':
        row['pass'] = m.get('kind') == kind
    elif a.stage == 'pick':
        truth_held = (zmax - z0) > 0.05
        row['truth_held'] = truth_held
        row['claim_held'] = m.get('pick') == 'ok'
        row['claim_matches'] = row['claim_held'] == truth_held
        row['pass'] = truth_held and row['claim_held']
    else:
        truth_in = fin['in_bin'] == KIND_TO_BIN[kind]
        row['truth_in_bin'] = truth_in
        row['claim_placed'] = m.get('place') == 'ok'
        row['claim_matches'] = row['claim_placed'] == truth_in
        row['pass'] = truth_in
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['pick', 'pick_place', 'judge', 'mission'])
    ap.add_argument('--item', default='Item1', help='시뮬 물체 이름(Item1 캔, Item2 페트병, Item3 종이팩)')
    ap.add_argument('--pose', choices=['up', 'lying'], default='lying')
    ap.add_argument('-n', type=int, default=10)
    ap.add_argument('--zone', choices=list(ZONES_MM), default='mid')
    ap.add_argument('--dist', default='0.5,0.8,1.2', help='judge: 로봇에서 거리들(m)')
    ap.add_argument('--claim', default=None, help='미션에 알려 줄 종류(판정 오류 흉내, 예: 페트병을 can으로)')
    ap.add_argument('--timeout', type=float, default=None, help='시험 하나 제한(실제 초). 기본: pick 900, pick_place·mission 1800, judge 300')
    ap.add_argument('--forget-bins', action='store_true', help='pick_place: 시험마다 미션의 수거함 기억을 지운다(S4)')
    ap.add_argument('--no-reset-robot', action='store_true', help='끼였을 때 로봇을 출발 자리로 옮기지 않고 AMCL 정답 알림도 안 한다')
    ap.add_argument('--no-teleport', action='store_true', help='로봇은 옮기지 않고 AMCL 정답 알림만 한다')
    ap.add_argument('--instruction', default='분리수거해줘', help='mission: 보낼 지시')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    a.dists = [float(v) for v in a.dist.split(',')]
    if a.timeout is None:
        a.timeout = {'pick': 900.0, 'pick_place': 1800.0, 'mission': 1800.0, 'judge': 300.0}[a.stage]
    rng = random.Random(a.seed)
    name = a.name or f"{a.stage}_{a.item}_{a.pose}_{time.strftime('%H%M%S')}"
    out = Path.home() / '.cache/factrio/twin/stage' / name
    out.mkdir(parents=True, exist_ok=True)
    rig = Rig()
    rig.wait_items()
    for i, it in enumerate(rig.snap()['items']):          # 시험 안 하는 물체는 경기장 밖으로
        if it['name'] != a.item and a.stage != 'mission':
            rig.set_item(name=it['name'], x=9.0 + i, y=9.0, yaw_deg=0.0, pose='lying')
    rows = []
    with open(out / 'trials.jsonl', 'w') as f:
        for k in range(a.n):
            try:
                row = run_trial(rig, a, rng, k)
            except RuntimeError as e:
                print(f'[{k + 1}/{a.n}] skipped: {e}', flush=True)
                continue
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            m = row['mission'] or {}
            print(f"[{k + 1}/{a.n}] pass={row['pass']} wall={row['wall_s']}s lifted={row['lifted_m']} in_bin={row['final_in_bin']} "
                  f"mission={ {kk: m.get(kk) for kk in ('pick', 'place', 'kind', 'attempts', 'kind_after', 'error')} }", flush=True)
    n = len(rows)
    summ = {'name': name, 'stage': a.stage, 'item': a.item, 'pose': a.pose, 'n': n,
            'pass': sum(r['pass'] for r in rows),
            'claim_mismatch': sum(1 for r in rows if r.get('claim_matches') is False),
            'timeouts': sum(r['timeout'] for r in rows),
            'mean_wall_s': round(sum(r['wall_s'] for r in rows) / max(1, n), 1)}
    (out / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print('SUMMARY', json.dumps(summ, ensure_ascii=False), flush=True)
    import os
    os._exit(0)                                   # 수신 스레드가 도는 중이라 rclpy 종료 대신 바로 끝낸다


if __name__ == '__main__':
    main()
