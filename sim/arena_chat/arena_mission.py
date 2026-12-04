"""팀원 경기장(feat/sim-arena-map)에서 분리수거 한 회차: 계획기(상위 판단) + 정답 위치 주행(격자 A*) + IK 팔 집기·놓기.

run_isaac_arena.py 사본(_mission_episode.py, make_mission.py가 만듦)이 재생 전에 prepare(), 재생 뒤에 run()을 부른다.
- 인식: planner_layer.Perception 대역(재질 후보·확신도에 잡음, 어려운 물체 30%). 주행·팔은 정답 위치를 쓴다.
- 계획기: qwen(증류 학생) | rule | truth(정답 순서, 팔 시험용)
- 팔: 바닥에 선 물체를 위에서 비스듬히 내려와 윗부분(캔), 목(페트병), 몸통(종이팩)을 쥔다. 수거함은 앞 턱(25 mm) 너머로 넣는다.
- 로봇 보정(우리 trash_run과 같음): 바퀴 감쇠 2.0, 팔 최대 토크 3 Nm, 그리퍼 최대 3 N, 손끝 고무 패드(높이 24 mm).
"""
import heapq
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import omni.replicator.core as rep
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_REPO = Path(__file__).resolve().parents[2]          # 저장소 루트(Factrio): 다른 폴더의 모듈을 찾게 한다
for _d in ('learning/planner', 'learning/brain', 'sim/trash_compare', 'sim/arena_chat'):
    if (_REPO / _d).is_dir() and str(_REPO / _d) not in sys.path:
        sys.path.append(str(_REPO / _d))
import ik as K  # noqa: E402
import planner_layer as PL  # noqa: E402

ASSET_KIND = {'can_slim': 'can', 'pet_bottle': 'bottle', 'paper_pack': 'carton'}
KIND_KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
KIND_BINTYPE = {'can': 'can', 'bottle': 'pet', 'carton': 'paper'}
PLANNER_TAG = {1: 30, 2: 31, 3: 32}            # 계획기 태그(학습 때 1·2·3) → 경기장 AprilTag
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
VLA_NAMES = {'can': 'can', 'bottle': 'plastic bottle', 'carton': 'paper carton'}   # VLA 지시문 물체 이름(trash_compare와 같음)
OPEN, CLOSED = .019, -.0095                    # 패드 간격 60 mm / 다 닫음
# 쥘 높이(패드 중심, 바닥 기준), 기울기, 집을 때 물체 중심 ↔ 차체 중심, 운반 패드 (x, z), 놓을 패드 (x, z) — 차체 기준
GRASP = {'can': dict(z=.105, pitch=.75, stand=.20, carry=(.16, .25), place=(.24, .17)),
         'bottle': dict(z=.19, pitch=.35, stand=.20, carry=(.16, .28), place=(.24, .25)),
         'carton': dict(z=.068, pitch=.95, stand=.20, carry=(.16, .22), place=(.24, .14))}
HOME_P, HOME_PITCH = np.array([.10, 0., .27]), .5
# 프로젝트 3 모델(손목 D435·차체 Pi 카메라, project3_cameras:=true). 관절 한계가 joint2 ≤ 1.12, joint3 ≤ 0.25,
# joint4 −1.30~0.35로 좁아져 위 자세가 대부분 한계 밖이다. 새 한계에서 집기 거리 ±2 cm, 옆 ±2 cm,
# 높이 +9 cm까지 IK가 닿는 값을 계산으로 골랐다. 페트병은 몸통(Ø65)이 손가락 최대 간격(60 mm)보다 커서 목을 잡는다.
GRASP_P3 = {'can': dict(z=.075, pitch=.55, stand=.23, carry=(.19, .21), place=(.26, .125)),
            'bottle': dict(z=.19, pitch=.10, stand=.25, carry=(.17, .30), place=(.24, .25)),
            'carton': dict(z=.065, pitch=.55, stand=.23, carry=(.19, .20), place=(.26, .125))}
HOME_P3, HOME_PITCH_P3 = np.array([.16, 0., .34]), -.1
# 물체 크기·형상 변화: 높이·굵기 배율 범위(굵기는 그리퍼 최대 간격 60 mm 안). 종이팩은 가로·세로를 따로(직사각 단면).
NOMINAL = {'can': (.133, .0525, .0525), 'bottle': (.170, .0528, .0528), 'carton': (.118, .037, .050)}   # 높이, x폭, y폭(m) — 실물 스캔 소품
SCALE_RANGE = {'can': ((.80, 1.20), (.92, 1.08)), 'bottle': ((.80, 1.12), (.90, 1.05)), 'carton': ((.80, 1.25), (.90, .98))}
# 프로젝트 3 한계에서 높이(z)별로 IK가 닿는 집기 자세(집기 거리 ±2 cm·옆 ±2 cm·+9 cm 들기, 운반·놓기 경로까지 계산으로 확인)
# z: (집기 거리, 기울기, 운반 x, 놓기 x). 운반 높이 = z + DZ_CARRY, 놓기 높이 = z + DZ_PLACE
GRASP_TABLE_P3 = {
    'bottle': {.145: (.25, .10, .21, .28), .155: (.25, .10, .21, .27), .165: (.25, .10, .19, .27), .175: (.25, .10, .19, .26),
               .185: (.25, .10, .19, .26), .195: (.25, .05, .17, .26), .205: (.25, .05, .17, .26), .215: (.25, -.05, .17, .26),
               .225: (.25, -.10, .17, .26), .235: (.25, -.20, .17, .26)},
    'can': {.06: (.23, .55, .19, .27), .07: (.23, .55, .19, .27), .08: (.24, .50, .19, .27), .09: (.24, .45, .19, .27), .10: (.24, .40, .19, .27)},
    'carton': {.055: (.23, .60, .19, .27), .06: (.23, .55, .19, .27), .065: (.23, .55, .19, .27), .07: (.23, .55, .19, .27),
               .075: (.24, .50, .19, .27), .08: (.24, .50, .19, .27), .085: (.24, .50, .19, .27)}}
DZ_CARRY = {'bottle': .11, 'can': .135, 'carton': .135}
DZ_PLACE = {'bottle': .03, 'can': .03, 'carton': .03}   # 수거함 바닥 위 3 cm에서 놓기(키 큰 물체가 쓰러져 턱 밖으로 나가지 않게)


def grasp_p3(kind, h):
    """물체 높이 h(m)에 맞춘 집기 자세. 캔은 아래쪽, 종이팩은 윗부분 아래, 페트병은 목(꼭대기 2.2 cm 아래)을 잡는다."""
    if kind == 'can':          # 키 큰 캔은 꼭대기 6 cm 아래(위로 많이 튀어나오면 운반 중 손목 브래킷에 걸림)
        z = min(.10, max(.06, h - .06))
    elif kind == 'carton':     # 큰 종이팩은 꼭대기 5 cm 아래, 작은 것은 꼭대기 2 cm 아래까지
        z = min(.085, max(.055, min(max(.065, h - .05), h - .02)))
    else:
        z = min(.235, max(.145, h - .022))
    tab = GRASP_TABLE_P3[kind]
    zk = min(tab, key=lambda q: (abs(q - z), q))
    d, pitch, cx, px = tab[zk]
    return dict(z=z, pitch=pitch, stand=d, carry=(cx, z + DZ_CARRY[kind]), place=(px, z + DZ_PLACE[kind]))


# 누운 물체(패드 = 누운 두께의 가운데 높이): z: (집기 거리, 기울기, 운반 x, 놓기 x, 놓기 기울기). 놓을 때 기울기를 조금 더 숙여 낮게 놓는다.
LYING_TABLE_P3 = {.025: (.21, .70, .19, .24, .85), .03: (.21, .70, .19, .24, .85), .035: (.22, .65, .19, .25, .80),
                  .04: (.22, .65, .19, .26, .65)}


def grasp_lying_p3(rest):
    z = min(.04, max(.025, rest))
    zk = min(LYING_TABLE_P3, key=lambda q: (abs(q - z), q))
    d, pitch, cx, px, pp = LYING_TABLE_P3[zk]
    return dict(z=z, pitch=pitch, stand=d, carry=(cx, z + .135), place=(px, z + .03), place_pitch=pp, lying=True)


def lying_matrix(x, y, yaw_deg, h, rest, sx, sy, sz):
    """누운 물체: 크기 배율 → 가운데로 옮김 → Y축 90°(위쪽 축이 +x, 즉 뚜껑 방향) → 방향 → 바닥 위 rest 높이."""
    m = Gf.Matrix4d(1.).SetScale(Gf.Vec3d(sx, sy, sz))
    m = m * Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(0., 0., -h / 2))
    m = m * Gf.Matrix4d(1.).SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 90.))
    m = m * Gf.Matrix4d(1.).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_deg)))
    return m * Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(x, y, rest + .002))


def sample_scale(kind, rng, amount=1.):
    (h0, h1), (w0, w1) = SCALE_RANGE[kind]
    lerp = lambda a, b: 1. + (rng.uniform(a, b) - 1.) * amount     # noqa: E731
    sh = lerp(h0, h1)
    if kind == 'carton':
        return lerp(w0, w1), lerp(w0, w1), sh
    sw = lerp(w0, w1)
    return sw, sw, sh
PRE = .42               # 접근 전 대기 거리
BIN_STAND = .16         # 수거함 앞 턱 ↔ 차체 중심
BIN_PRE = (.45, .40, .35, .30, .25)   # 넣기 전 정렬 지점(수거함 턱에서): 앞에서부터 비어 있는 첫 지점을 쓴다
UPD = 3                 # 팔 목표 한 칸을 유지하는 갱신 수(60 Hz → 0.05 s)

S = {}


class Cancelled(Exception):
    """대화형 실행에서 사용자가 '멈춰'라고 하면 step()에서 던진다."""


def rot_from_quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ---------- 무작위 배치: 벽 비용(Nav2 팽창 비용처럼 벽에 가까울수록 커짐)이 기준을 넘는 자리는 버린다
WALL_LETHAL, WALL_DECAY, WALL_COST_MAX = .25, .08, .30     # d < 0.25 m면 1, 이후 exp(-(d-0.25)/0.08), 0.30 넘으면(≈ d < 0.35 m) 탈락
OBST_SIZE = (.07, .20, .20)                                 # 종이 상자 두께·폭·높이(m)
DYN_SIZE = (.07, .205, .205)                                # 동적 장애물 상자 두께·폭·높이(m) — 실물 종이 상자
# 도면(project3_closed_layout) 바닥 수거 위치 3곳. 시뮬 1세트 좌표(남서 기둥 기준, m). 도면은 이 경기장을 반시계 90° 돌린 것
SPOTS = ((.937, .720), (.457, 1.070), (1.097, 1.270))
SPOT_JITTER = .15
MAP_MEMORY_S = 20.                                          # 라이다로 본 동적 장애물을 사라진 뒤에도 지도에 남기는 시간
FOOT = (-.205, .125, -.16, .16)                             # 차체 바닥 사각형(x 뒤·앞, y 오른·왼, base_footprint 기준 m)
ESTOP_M = .04                                               # 벽·상자와 차체 앞(뒤) 모서리 거리가 이보다 가까우면 비상 정지
DYN_INFL = .22                                              # 경로 계획 때 동적 상자 팽창(m)


def wall_cost(d):
    return 1. if d < WALL_LETHAL else math.exp(-(d - WALL_LETHAL) / WALL_DECAY)


def rect_dist(px, py, cx, cy, yaw, hx, hy):
    c, s = math.cos(yaw), math.sin(yaw)
    u = (np.asarray(px) - cx) * c + (np.asarray(py) - cy) * s
    v = -(np.asarray(px) - cx) * s + (np.asarray(py) - cy) * c
    return np.hypot(np.maximum(np.abs(u) - hx, 0.), np.maximum(np.abs(v) - hy, 0.))


def cam_xsign(urdf_path, frame):
    """카메라 광학 좌표의 x축(화면 오른쪽)이 위쪽 몸체(차체·link5)의 오른쪽(−y)을 향하면 +1, 왼쪽이면 −1(뒤집힌 장착).
    URDF의 고정 관절만 따라 올라간다(움직이는 관절에서 멈춤)."""
    import xml.etree.ElementTree as _ET
    root = _ET.parse(str(urdf_path)).getroot()
    parent_of = {j.find('child').get('link'): j for j in root.findall('joint')}

    def rpy_mat(r, p, y):
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]])
    Rm, link = np.eye(3), frame
    while link in parent_of and parent_of[link].get('type') == 'fixed':
        j = parent_of[link]
        o = j.find('origin')
        rpy = [float(v) for v in o.get('rpy').split()] if o is not None and o.get('rpy') else [0., 0., 0.]
        Rm = rpy_mat(*rpy) @ Rm
        link = j.find('parent').get('link')
    return (1. if Rm[1, 0] < 0 else -1.), link


def spots_layout(seed, ox, oy, kinds):
    """도면의 바닥 수거 위치 3곳 근처(반경 SPOT_JITTER 안)에 쓰레기를 놓는다. 어느 자리에 무엇을 놓을지는 시드마다 무작위."""
    rng = np.random.default_rng(seed + 5151)
    order = [int(i) for i in rng.permutation(len(SPOTS))]
    out = {}
    for k, kind in enumerate(kinds):
        sx, sy = SPOTS[order[k % len(SPOTS)]]
        r, a = SPOT_JITTER * math.sqrt(rng.random()), rng.uniform(0, math.tau)
        out[kind] = (ox + sx + r * math.cos(a), oy + sy + r * math.sin(a), float(rng.uniform(-180, 180)), 0.)
    return out


def random_layout(seed, ox, oy, start, walls, bins, kinds, n_obst=2, lying=None):
    """벽·기둥·수거함과의 거리로 벽 비용을 매겨 물체 3개와 상자 n_obst개를 놓는다. 모든 물체와 수거함에 길이 닿는지 검사."""
    rng = np.random.default_rng(seed)
    R = .04
    gx = ox + np.arange(int(1.862 / R) + 1) * R
    gy = oy + np.arange(int(2.202 / R) + 1) * R
    GX, GY = np.meshgrid(gx, gy, indexing='ij')

    def d_static(px, py):
        d = min(float(rect_dist(px, py, cx, cy, 0., hx, hy)) for cx, cy, hx, hy in walls)
        return min(d, min(float(rect_dist(px, py, b['x'], b['y'], 0., .125, .10)) for b in bins.values()))

    def in_bin_zone(px, py):     # 수거함 앞(수거함 위치를 따라감)
        return (py - oy) > 1.40 and any(abs(px - b['x']) < .32 for b in bins.values())

    for attempt in range(400):
        obst = []
        for k in range(n_obst):
            for _ in range(200):
                x, y, yaw = ox + rng.uniform(.25, 1.61), oy + rng.uniform(.25, 1.95), rng.uniform(0, math.pi)
                corners = [(x + a * math.cos(yaw) * OBST_SIZE[0] / 2 - b * math.sin(yaw) * OBST_SIZE[1] / 2,
                            y + a * math.sin(yaw) * OBST_SIZE[0] / 2 + b * math.cos(yaw) * OBST_SIZE[1] / 2)
                           for a in (-1, 1) for b in (-1, 1)]
                if min(d_static(*c) for c in corners) < .30 or in_bin_zone(x, y) or math.hypot(x - start[0], y - start[1]) < .60:
                    continue
                if any(math.hypot(x - o[0], y - o[1]) < .55 for o in obst):
                    continue
                obst.append((x, y, yaw, OBST_SIZE[0] / 2, OBST_SIZE[1] / 2))
                break
        if len(obst) < n_obst:
            continue
        items = {}
        for kind in kinds:
            for _ in range(300):
                x, y = ox + rng.uniform(.20, 1.66), oy + rng.uniform(.20, 2.00)
                cst = wall_cost(d_static(x, y))
                if cst > WALL_COST_MAX or in_bin_zone(x, y) or math.hypot(x - start[0], y - start[1]) < .55:
                    continue
                if any(float(rect_dist(x, y, *o)) < .40 for o in obst):
                    continue
                if any(math.hypot(x - p[0], y - p[1]) < .45 for p in items.values()):
                    continue
                items[kind] = (x, y, float(rng.uniform(-180, 180)), round(cst, 3))
                break
        if len(items) < len(kinds):
            continue
        # 길 검사(주행 격자와 같은 팽창): 시작 → 각 수거함 앞, 각 물체 둘레(0.42 m)
        occ = np.zeros(GX.shape, bool)
        for cx, cy, hx, hy in walls:
            occ |= rect_dist(GX, GY, cx, cy, 0., hx, hy) <= .20
        for b in bins.values():
            occ |= rect_dist(GX, GY, b['x'], b['y'], 0., .125, .10) <= .22
        for o in obst:
            occ |= rect_dist(GX, GY, *o) <= .20
        free_base = ~occ
        for p in items.values():
            occ |= (GX - p[0]) ** 2 + (GY - p[1]) ** 2 <= .26 ** 2
        s = (round((start[0] - ox) / R), round((start[1] - oy) / R))
        seen = np.zeros(GX.shape, bool)
        stack = [s]
        seen[s] = True
        while stack:
            c = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                n = (c[0] + di, c[1] + dj)
                if 0 <= n[0] < GX.shape[0] and 0 <= n[1] < GX.shape[1] and not seen[n] and not occ[n]:
                    seen[n] = True
                    stack.append(n)
        # 수거함 앞 접근점: 0.45 m 앞이 칸막이 끝에 걸리는 칸(도면 남쪽 첫 칸)은 0.25 m까지 당겨서 본다(place와 같은 규칙)
        ok = all(any(bool((seen & ((GX - b['x']) ** 2 + (GY - (b['y'] - .0965 - d)) ** 2 <= .06 ** 2)).any()) for d in BIN_PRE)
                 for b in bins.values())
        def cell_of(px, py):
            return (min(GX.shape[0] - 1, max(0, round((px - ox) / R))), min(GX.shape[1] - 1, max(0, round((py - oy) / R))))
        for kind, p in items.items():
            ly = bool((lying or {}).get(kind))
            if kind == 'carton' or ly:   # 종이팩은 면에 수직인 네 방향, 누운 물체는 축 방향(페트병은 병목 쪽)으로만 다가갈 수 있다
                good = False
                ks = ([0] if kind == 'bottle' else [0, 2]) if ly else range(4)
                for k in ks:
                    a = math.radians(p[2]) + k * math.pi / 2
                    pre = cell_of(p[0] + .42 * math.cos(a), p[1] + .42 * math.sin(a))
                    fin = cell_of(p[0] + .20 * math.cos(a), p[1] + .20 * math.sin(a))
                    good |= bool(seen[pre] and free_base[fin])
                ok &= good
            else:
                ring = (np.abs(np.hypot(GX - p[0], GY - p[1]) - .42) <= .03) & free_base
                ok &= bool((ring & seen).any())
        if ok:
            return dict(items=items, obstacles=obst, attempts=attempt + 1)
    raise RuntimeError('무작위 배치 실패')


def prepare(stage, layout_data, set_key, base_path, urdf_path, props_cfg_path, look_at_matrix, fixed_transform, args,
            item_world_matrix=None):
    robot = stage.GetPrimAtPath('/World/Robot')
    rubber = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/FingerPadRubber')
    m = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    m.CreateStaticFrictionAttr(1.5)
    m.CreateDynamicFrictionAttr(1.3)
    fingers = {}
    for p in Usd.PrimRange(robot):
        n = p.GetName()
        if p.IsA(UsdPhysics.RevoluteJoint) and n.startswith('wheel_'):
            d = UsdPhysics.DriveAPI.Apply(p, 'angular')
            d.CreateStiffnessAttr(0.)
            d.CreateDampingAttr(float(args.wheel_damping))
            d.CreateMaxForceAttr().Set(5.)
        elif p.IsA(UsdPhysics.RevoluteJoint) and n in JOINTS[:4]:
            UsdPhysics.DriveAPI.Apply(p, 'angular').CreateMaxForceAttr().Set(3.)
        elif p.IsA(UsdPhysics.PrismaticJoint) and n in ('gripper_left_joint', 'gripper_right_joint'):
            UsdPhysics.DriveAPI.Apply(p, 'linear').CreateMaxForceAttr().Set(3.)
        for side, sign in (('left', 1), ('right', -1)):
            if n == f'gripper_{side}_link' and p.HasAPI(UsdPhysics.RigidBodyAPI):
                pad = UsdGeom.Cube.Define(stage, str(p.GetPath()) + '/FingerPad')
                pad.CreateSizeAttr(1.)
                pad.AddTranslateOp().Set(Gf.Vec3d(.055, -sign * .002, 0))
                pad.AddScaleOp().Set(Gf.Vec3f(.021, .016, .024))
                pad.CreateDisplayColorAttr([Gf.Vec3f(.12)])
                UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
                UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(rubber, materialPurpose='physics')
                fingers[side] = str(p.GetPath())
    S['fingers'] = [fingers['left'], fingers['right']]
    ox, oy = layout_data['sets'][set_key]['origin_sim_m']
    S['origin'] = (ox, oy)
    top = UsdGeom.Camera.Define(stage, '/World/Cameras/MissionTop')
    top.CreateHorizontalApertureAttr(20.955)
    top.CreateVerticalApertureAttr(20.955 * 720 / 1280)
    top.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
    top.CreateFocalLengthAttr(13.0)
    top.AddTransformOp().Set(look_at_matrix((ox + 0.93, oy - 1.05, 2.75), (ox + 0.93, oy + 1.12, 0.0)))
    # 관절 한계는 쓰는 URDF에서 읽는다(프로젝트 3 모델은 joint2~4 범위가 좁다)
    urdf = ET.parse(urdf_path).getroot()
    for i, name in enumerate(JOINTS[:4]):
        lim = urdf.find(f"joint[@name='{name}']/limit")
        K.LOW[i], K.HIGH[i] = float(lim.get('lower')), float(lim.get('upper'))
    S['p3'] = urdf.find("link[@name='pi_camera_optical_frame']") is not None
    S['cam_xsign'] = [cam_xsign(urdf_path, 'camera_color_optical_frame')[0],
                      cam_xsign(urdf_path, 'pi_camera_optical_frame')[0] if S['p3'] else 1.]
    print('[mission] camera x-sign (wrist, pi)', S['cam_xsign'], flush=True)
    print('[mission] model', 'project3(손목 D435·Pi 카메라)' if S['p3'] else 'default(차체 D435)', 'limits',
          np.round(K.LOW[:4], 3).tolist(), np.round(K.HIGH[:4], 3).tolist(), flush=True)
    flip = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), 180.0))
    cam_paths = []
    # 프로젝트 3에서는 D435가 link5 손목 브래킷에 달린다. fixed_transform은 첫 비고정 관절(joint4)에서 멈추므로 link5 기준 변환이 된다.
    mounts = [('camera_color_optical_frame', 'mission_color')] + ([('pi_camera_optical_frame', 'mission_pi')] if S['p3'] else [])
    wrist = next((str(p.GetPath()) for p in Usd.PrimRange(robot) if p.GetName() == 'link5' and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
    for frame, name in mounts:
        parent = wrist if S['p3'] and frame.startswith('camera_') else base_path
        cam = UsdGeom.Camera.Define(stage, f'{parent}/{name}')
        cam.AddTransformOp().Set(flip * fixed_transform(urdf_path, frame))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        cam.CreateHorizontalApertureAttr(20.0)
        cam.CreateVerticalApertureAttr(15.0)
        cam.CreateFocalLengthAttr(14.3)
        cam_paths.append(str(cam.GetPath()))
    S['anns'] = []
    for path, res in [('/World/Cameras/MissionTop', (1280, 720))] + [(p, (640, 480)) for p in cam_paths]:
        prod = rep.create.render_product(path, res)
        a = rep.AnnotatorRegistry.get_annotator('rgb')
        a.attach(prod)
        S['anns'].append(a)
    items = []
    for p in stage.GetPrimAtPath(f'/World/MissionProps/{set_key}/Items').GetChildren():
        refs = p.GetMetadata('references')
        asset = Path(refs.prependedItems[0].assetPath).stem if refs and refs.prependedItems else '?'
        t = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        items.append(dict(name=p.GetName(), asset=asset, kind=ASSET_KIND.get(asset, asset), xy0=(float(t[0]), float(t[1])),
                          path=str(p.GetPath())))
    S['items'] = items
    cfg = json.loads(Path(props_cfg_path).read_text())
    S['bins'] = {b['tag_id']: dict(x=ox + b['xy_mm'][0] / 1000., y=oy + b['xy_mm'][1] / 1000., name=b['name'],
                                   kind={v: k for k, v in KIND_BINTYPE.items()}[b['bin_type']]) for b in cfg['bins']}
    if not getattr(args, 'bin_random', False) and getattr(args, 'bin_shuffle', True):
        # 수거함 자리(도면의 동쪽 벽 = 시뮬 북쪽 벽 3칸)는 그대로, 어느 태그 수거함이 어느 자리인지만 에피소드마다 섞는다
        brng = np.random.default_rng((args.seed or 0) + 2468)
        tags = sorted(S['bins'], key=lambda t: S['bins'][t]['x'])
        xs = [S['bins'][t]['x'] for t in tags]
        for t, i in zip(tags, brng.permutation(len(tags))):
            S['bins'][t]['x'] = xs[int(i)]
            prim = stage.GetPrimAtPath(f"/World/MissionProps/{set_key}/Bins/{S['bins'][t]['name']}")
            op = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
            v = op.Get()
            op.Set(Gf.Vec3d(xs[int(i)], v[1], v[2]))
        print('[mission] bins', json.dumps({t: round((S['bins'][t]['x'] - ox) * 1000) for t in tags}), flush=True)
    if getattr(args, 'bin_random', False):
        # 12시 방향(북쪽 벽 앞)에 그대로 두고 좌우 위치·간격과 순서(--bin-shuffle)를 무작위.
        # 가운데 x 0.20~1.25 m: 동쪽 칸막이(y 1.468, x 1.475~) 근처는 수거함 앞 접근 자리가 막혀 비운다.
        brng = np.random.default_rng((args.seed or 0) + 2468)
        tags = sorted(S['bins'], key=lambda t: S['bins'][t]['x'])
        if getattr(args, 'bin_shuffle', True):         # 어느 태그 수거함이 어디 있는지도 무작위 → AprilTag를 읽어야 안다
            tags = [tags[i] for i in brng.permutation(len(tags))]
        W, GAP, LO, HI = .243, .03, .20 - .1215, 1.25 + .1215
        slack = (HI - LO) - len(tags) * W - (len(tags) - 1) * GAP
        parts = brng.dirichlet(np.ones(len(tags) + 1)) * slack
        x = LO + parts[0]
        for k, t in enumerate(tags):
            cx = x + W / 2
            S['bins'][t]['x'] = ox + cx
            prim = stage.GetPrimAtPath(f"/World/MissionProps/{set_key}/Bins/{S['bins'][t]['name']}")
            op = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
            v = op.Get()
            op.Set(Gf.Vec3d(ox + cx, v[1], v[2]))
            x += W + GAP + parts[k + 1]
        print('[mission] bins', json.dumps({t: round((S['bins'][t]['x'] - ox) * 1000) for t in tags}), flush=True)
    S['boxes'] = [(b['center'][0], b['center'][1], b['size'][0] / 2, b['size'][1] / 2) for b in layout_data['collision_boxes']]
    S['start'] = tuple(layout_data['sets'][set_key]['spawn_poses_sim_m_deg']['start'][:2])
    S['obstacles'], S['layout'] = [], None
    S['stage'], S['item_world_matrix'], S['box_root'] = stage, item_world_matrix, f'/World/MissionProps/{set_key}/RandomBoxes'
    brown = UsdShade.Material.Define(stage, '/World/Looks/Cardboard')
    sh = UsdShade.Shader.Define(stage, '/World/Looks/Cardboard/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.60, .43, .26))
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.9)
    brown.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    # 동적 장애물 상자(70×210×210 mm): kinematic 강체, 평소에는 경기장 밖 멀리 세워 둔다
    S['dyn_park'] = (ox + 20., oy + 20.)
    dyn = UsdGeom.Cube.Define(stage, f'/World/MissionProps/{set_key}/DynBox')
    dyn.CreateSizeAttr(1.)
    dyn.AddTranslateOp().Set(Gf.Vec3d(S['dyn_park'][0], S['dyn_park'][1], DYN_SIZE[2] / 2))
    dyn.AddOrientOp().Set(Gf.Quatf(1., 0., 0., 0.))
    dyn.AddScaleOp().Set(Gf.Vec3f(*DYN_SIZE))
    UsdPhysics.CollisionAPI.Apply(dyn.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(dyn.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdShade.MaterialBindingAPI.Apply(dyn.GetPrim()).Bind(brown)
    S['dyn_path'] = str(dyn.GetPath())
    if getattr(args, 'random_layout', False):
        walls = [b for b in S['boxes'] if ox - .1 < b[0] < ox + 1.97 and oy - .1 < b[1] < oy + 2.31]
        lrng = np.random.default_rng((args.seed or 0) + 999)
        lying = {it['kind']: bool(lrng.random() < getattr(args, 'lying_p', 0.)) for it in items}
        if getattr(args, 'lying_fixed', None):
            lying = {it['kind']: (args.lying_fixed == 'all' or it['kind'] in args.lying_fixed.split(',')) for it in items}
        lay = random_layout(args.seed or 0, ox, oy, S['start'], walls, S['bins'], [it['kind'] for it in items],
                            n_obst=getattr(args, 'static_boxes', 2), lying=lying)
        if getattr(args, 'spots', False):              # 도면의 수거 1·2·3 근처(±15 cm), 자리 배정은 무작위
            lay['items'] = spots_layout(args.seed or 0, ox, oy, [it['kind'] for it in items])
        srng = np.random.default_rng((args.seed or 0) + 7777)
        for it in items:
            x, y, yaw, cst = lay['items'][it['kind']]
            sx, sy, sz = sample_scale(it['kind'], srng, getattr(args, 'size_var', 1.))
            if getattr(args, 'size_fixed', None):            # 시험용: 범위 끝 크기로 고정
                (h0_, h1_), (w0_, w1_) = SCALE_RANGE[it['kind']]
                sx = sy = w0_ if args.size_fixed == 'min' else w1_
                sz = h0_ if args.size_fixed == 'min' else h1_
            ops = UsdGeom.Xformable(stage.GetPrimAtPath(it['path'])).GetOrderedXformOps()
            h0, wx0, wy0 = NOMINAL[it['kind']]
            if lying[it['kind']]:
                ops[0].Set(lying_matrix(x, y, yaw, h0 * sz, wx0 * sx / 2, sx, sy, sz))
            else:
                ops[0].Set(Gf.Matrix4d(1.).SetScale(Gf.Vec3d(sx, sy, sz)) * item_world_matrix(x, y, yaw, it['asset'], False))
            it['xy0'], it['wall_cost'], it['dims'] = (x, y), cst, (h0 * sz, wx0 * sx, wy0 * sy)
            it['lying0'] = lying[it['kind']]
        print('[mission] sizes', json.dumps({it['kind']: [round(v * 1000) for v in it['dims']] + (['누움'] if it['lying0'] else [])
                                             for it in items}, ensure_ascii=False), flush=True)
        root = S['box_root']
        UsdGeom.Scope.Define(stage, root)
        for k, (x, y, yaw, hx, hy) in enumerate(lay['obstacles'], 1):
            cube = UsdGeom.Cube.Define(stage, f'{root}/Box{k}')
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(x, y, OBST_SIZE[2] / 2))
            cube.AddRotateZOp().Set(math.degrees(yaw))
            cube.AddScaleOp().Set(Gf.Vec3f(*OBST_SIZE))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(brown)
        S['obstacles'], S['layout'] = lay['obstacles'], lay
        print('[mission] layout', json.dumps(dict(
            items={k: [round((v[0] - ox) * 1000), round((v[1] - oy) * 1000), round(v[2]), v[3]] for k, v in lay['items'].items()},
            boxes=[[round((o[0] - ox) * 1000), round((o[1] - oy) * 1000), round(math.degrees(o[2]))] for o in lay['obstacles']],
            attempts=lay['attempts']), ensure_ascii=False), flush=True)


def run(app, timeline, root_path, args, Articulation, RigidPrim):
    out = Path(args.mission_out).resolve()
    fr = out / 'frames'
    fr.mkdir(parents=True, exist_ok=True)
    ox, oy = S['origin']
    GR = GRASP_P3 if S['p3'] else GRASP
    HP, HPI = (HOME_P3, HOME_PITCH_P3) if S['p3'] else (HOME_P, HOME_PITCH)
    body = Articulation(root_path)

    def grasp_of(it):
        return grasp_p3(it['kind'], it['dims'][0]) if S['p3'] else GR[it['kind']]
    ctrl = body.get_dof_indices(JOINTS)
    right = body.get_dof_indices(['gripper_right_joint']) if 'gripper_right_joint' in body.dof_names else None
    wheels = body.get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
    WR, SEP = .033, .287
    fingers = [RigidPrim(p) for p in S['fingers']]
    for it in S['items']:
        it['rp'] = RigidPrim(it['path'])
        it['state'] = 'floor'
        it.setdefault('dims', NOMINAL[it['kind']])
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', 22, index=1)
    small = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', 17, index=1)
    st = dict(tick=0, nframe=0, caption='', note='', last=None, path=[])
    map_rev = [0]          # 로봇이 아는 지도가 바뀔 때마다 1씩(동적 상자 발견·사라짐)
    DYN = dict(present=False, rect=None, known=False, krect=None, t_next=None, t_vanish=None, n=0)
    st['dyn'] = DYN

    def dyn_wait_s():
        """길이 상자에 막혔을 때 기다리는 최대 시간: 상자가 보이는 시간 + 사라진 뒤 기억하는 시간 + 여유"""
        return float(getattr(args, 'dyn_on_s', 20.)) + MAP_MEMORY_S + 8.
    log = []
    t0w = time.monotonic()

    def dlog(kind, **kw):
        rec = dict(kind=kind, t_sim=round(timeline.get_current_time(), 2), **kw)
        log.append(rec)
        with open(out / 'decisions.jsonl', 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')

    # ---------- 상태
    def base():
        pos, quat = body.get_world_poses()
        return pos.numpy()[0].astype(float), quat.numpy()[0].astype(float)

    def pose():
        p, q = base()
        return float(p[0]), float(p[1]), yaw_of(q)

    def to_base(pw):
        p, q = base()
        return rot_from_quat(q).T @ (np.asarray(pw, float) - p)

    def item_pos(it):
        return it['rp'].get_world_poses()[0].numpy()[0].astype(float)

    def item_quat(it):
        return it['rp'].get_world_poses()[1].numpy()[0].astype(float)

    def item_axis(it):
        """물체의 위쪽 축(세웠을 때 위, 페트병이면 뚜껑 방향) 월드 벡터."""
        return rot_from_quat(item_quat(it))[:, 2]

    def is_lying(it):
        return abs(float(item_axis(it)[2])) < .5

    def item_center(it):
        """물체 가운데(누운 물체는 원점이 바닥 쪽 끝이라 축을 따라 반 길이 옮김)."""
        return item_pos(it) + item_axis(it) * it['dims'][0] / 2

    def pad_world():
        pts = []
        for f, sign in zip(fingers, (1, -1)):
            p, q = f.get_world_poses()
            pts.append(p.numpy()[0] + rot_from_quat(q.numpy()[0]) @ np.array([.055, -sign * .002, 0.]))
        return np.mean(pts, axis=0)

    def joints():
        return body.get_dof_positions(dof_indices=ctrl).numpy()[0].astype(float)

    # ---------- 한 갱신 + 영상
    def step():
        app.update()
        st['tick'] += 1
        if st['tick'] % 30 == 0 and st.get('dyn_update'):
            st['dyn_update']()
        if st.get('explore'):
            st['explore']()
        if st.get('read_tags') and st['tick'] % 10 == 0:     # 카메라 영상에서 수거함 AprilTag 읽기
            st['read_tags']()
        if st.get('lidar') and st['tick'] % 6 == 0:          # 라이다 한 바퀴 + 기억 층 갱신
            st['lidar']()
        if st.get('collide') and st['tick'] % 3 == 0:
            st['collide']()
        if st.get('poll') and st['tick'] % 6 == 0:
            st['poll']()
        if st.get('cancel'):
            st['cancel'] = False
            raise Cancelled()
        if st.get('record', True) and st['tick'] % args.mission_every == 0:
            imgs = [a.get_data() for a in S['anns']]
            if all(i is not None and getattr(i, 'size', 0) for i in imgs):
                top = Image.fromarray(np.asarray(imgs[0][:, :, :3], dtype=np.uint8)).resize((960, 540))
                cam = Image.fromarray(np.asarray(imgs[1][:, :, :3], dtype=np.uint8)).resize((720, 540))
                canvas = Image.new('RGB', (1680, 630), (18, 20, 26))
                canvas.paste(top, (0, 0))
                canvas.paste(cam, (960, 0))
                d = ImageDraw.Draw(canvas)
                d.rectangle((0, 0, 210, 26), fill=(0, 0, 0))
                d.text((6, 2), '위에서 본 1번 세트', font=small, fill=(230, 230, 230))
                d.rectangle((960, 0, 1200, 26), fill=(0, 0, 0))
                d.text((966, 2), '손목 카메라(D435)' if S['p3'] else '로봇 전방 카메라(D435)', font=small, fill=(230, 230, 230))
                if len(imgs) > 2:   # 프로젝트 3: 차체 Pi 카메라를 오른쪽 아래에 작게
                    pi = Image.fromarray(np.asarray(imgs[2][:, :, :3], dtype=np.uint8)).resize((256, 192))
                    canvas.paste(pi, (1680 - 256, 540 - 192))
                    d.rectangle((1680 - 256, 540 - 192 - 22, 1680, 540 - 192), fill=(0, 0, 0))
                    d.text((1680 - 250, 540 - 192 - 21), '차체 Pi 카메라', font=small, fill=(230, 230, 230))
                d.text((14, 546), st['caption'], font=font, fill=(240, 210, 110))
                d.text((14, 576), st['note'], font=small, fill=(200, 205, 215))
                ok = sum(1 for it in S['items'] if it.get('result') == 'correct')
                d.text((14, 602), f"명령 「{st.get('command', args.command)}」 · 시드 {st.get('seed', args.seed)} · 계획기 {st.get('planner', args.mission_planner)} · "
                                  f"찾음 {len(st.get('found', {}))}/3 · 분류 성공 {ok}/3 · 시뮬 {timeline.get_current_time():.1f} s",
                       font=small, fill=(170, 176, 190))
                canvas.save(st.get('frame_dir', fr) / f"{st['nframe']:05d}.jpg", quality=88)
                st['nframe'] += 1

    def hold(sec):
        t = timeline.get_current_time()
        while timeline.get_current_time() - t < sec:
            step()

    # ---------- 주행
    def drive(v, w):
        body.set_dof_velocity_targets([(v - .5 * SEP * w) / WR, (v + .5 * SEP * w) / WR], dof_indices=wheels)

    def go(wp, stop_r=.05, max_s=60., vmax=.20, watch=None):
        """watch=[지도 판, 남은 경로]를 주면 동적 상자로 남은 경로가 막히거나 바로 앞에 있을 때 멈추고 'changed'를 돌려준다."""
        t = timeline.get_current_time()
        while timeline.get_current_time() - t < max_s:
            x, y, th = pose()
            dx, dy = wp[0] - x, wp[1] - y
            dd = math.hypot(dx, dy)
            if dd < stop_r:
                break
            err = (math.atan2(dy, dx) - th + math.pi) % math.tau - math.pi
            w = max(-1., min(1., 2. * err))
            cl = clearance(True) if st.get('lidar') else 9.
            near = cl < ESTOP_M + .03
            v = 0. if abs(err) > (.15 if near else .45) else min(vmax, .6 * dd + .03)   # 벽 가까이에서는 방향부터 맞추고 나아간다
            if watch is not None and st['tick'] % 6 == 0:
                ahead = v > 0 and dyn_ahead()           # 제자리에서 돌아 다른 길로 갈 때는 지금 앞의 기억 층을 보지 않는다
                if ahead or map_rev[0] != watch[0]:
                    watch[0] = map_rev[0]
                    if ahead or path_hits_dyn([(x, y)] + list(watch[1])):
                        drive(0., 0.)
                        for _ in range(6):
                            step()
                        return 'changed'
            if v > 0 and st['tick'] % 3 == 0 and cl < ESTOP_M and clearance(True, ahead=.02) < cl - .002:
                drive(0., 0.)                                   # 벽·상자에 너무 가깝고 앞으로 가면 더 가까워짐 → 멈추고 조금 물러나 다시 계획
                st['estops'] += 1
                dlog('estop', n=st['estops'], clear_m=round(clearance(True), 3), xy_mm=[round((x - ox) * 1000), round((y - oy) * 1000)],
                     yaw_deg=round(math.degrees(th)))
                st['note'] = '벽에 너무 가까워 멈춤 → 물러나 다시 계획'
                backoff(.08)
                return 'changed' if watch is not None else False
            drive(v, w)
            step()
        drive(0., 0.)
        for _ in range(10):
            step()
        return timeline.get_current_time() - t < max_s

    def face(yaw, tol=.02, max_s=15.):
        t = timeline.get_current_time()
        while timeline.get_current_time() - t < max_s:
            err = (yaw - pose()[2] + math.pi) % math.tau - math.pi
            if abs(err) < tol:
                break
            drive(0., max(-.6, min(.6, 2. * err)) if abs(err) > .1 else math.copysign(.12, err))
            step()
        drive(0., 0.)
        for _ in range(10):
            step()

    def backoff(dist=.25):
        x0, y0, _ = pose()
        t = timeline.get_current_time()
        while math.hypot(pose()[0] - x0, pose()[1] - y0) < dist and timeline.get_current_time() - t < 6.:
            if st.get('lidar') and st['tick'] % 3 == 0 and clearance(False) < ESTOP_M:
                break                                           # 뒤가 막힘
            drive(-.12, 0.)
            step()
        drive(0., 0.)
        for _ in range(10):
            step()

    RES = .04
    gx = ox + np.arange(int(1.862 / RES) + 1) * RES
    gy = oy + np.arange(int(2.202 / RES) + 1) * RES
    X, Y = np.meshgrid(gx, gy, indexing='ij')

    def near_box(cx, cy, hx, hy, m):
        dx = np.maximum(np.abs(X - cx) - hx, 0.)
        dy = np.maximum(np.abs(Y - cy) - hy, 0.)
        return dx * dx + dy * dy <= m * m

    static = np.zeros(X.shape, bool)

    def rebuild_static():
        static[:] = False
        for cx, cy, hx, hy in S['boxes']:
            if ox - .3 < cx < ox + 2.2 and oy - .3 < cy < oy + 2.5:
                static[:] |= near_box(cx, cy, hx, hy, .20)
        for b in S['bins'].values():
            static[:] |= near_box(b['x'], b['y'], .125, .10, .22)
        for o in S['obstacles']:
            static[:] |= rect_dist(X, Y, *o) <= .20

    rebuild_static()

    def cell(p):
        return (min(len(gx) - 1, max(0, round((p[0] - ox) / RES))), min(len(gy) - 1, max(0, round((p[1] - oy) / RES))))

    # ---------- 가상 LDS-03 라이다(360°, 1° 간격, base_scan 높이 약 17 cm): 벽·기둥·칸막이·상자만 맞는다(수거함 16 cm·쓰레기는 아래로 지나감)
    #            지도(벽·칸막이)로 설명되지 않는 점 = 동적 장애물 → 격자에 마지막으로 맞은 시각을 적고 MAP_MEMORY_S초 동안 장애물로 둔다
    from scipy.ndimage import binary_dilation
    LID = dict(t=np.full(X.shape, -1e9), raw=np.zeros(X.shape, bool), infl=None, shrink=None, rev=-1, hits=0, last_scan=None)
    ray_a = np.radians(np.arange(360.))
    lid_walls = [(cx, cy, 0., hx, hy) for cx, cy, hx, hy in S['boxes'] if ox - .1 < cx < ox + 1.97 and oy - .1 < cy < oy + 2.31]

    def disk(r):
        n = int(math.ceil(r / RES))
        a = np.arange(-n, n + 1)
        return (a[:, None] ** 2 + a[None, :] ** 2) * RES * RES <= r * r
    DISK_I, DISK_S = disk(DYN_INFL), disk(DYN_INFL - .03)

    def ray_rects(o, d, rects, rmax=3.5):
        """광선(원점 o, 방향 d[N,2])이 사각형들에 처음 닿는 거리(N) — 슬랩 방법"""
        best = np.full(len(d), rmax)
        for cx, cy, yaw, hx, hy in rects:
            c, s_ = math.cos(yaw), math.sin(yaw)
            ox_, oy_ = (o[0] - cx) * c + (o[1] - cy) * s_, -(o[0] - cx) * s_ + (o[1] - cy) * c
            dx, dy = d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c
            with np.errstate(divide='ignore', invalid='ignore'):
                t1, t2 = (-hx - ox_) / dx, (hx - ox_) / dx
                t3, t4 = (-hy - oy_) / dy, (hy - oy_) / dy
            tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
            tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
            hit = (tmax >= np.maximum(tmin, 0.)) & (tmin > .02)
            best = np.where(hit & (tmin < best), tmin, best)
        return best

    def lidar_scan():
        x, y, th = pose()
        o = (x - .036 * math.cos(th), y - .036 * math.sin(th))
        d = np.stack([np.cos(th + ray_a), np.sin(th + ray_a)], 1)
        rects = list(lid_walls) + [(q[0], q[1], q[2], q[3] + .005, q[4] + .005) for q in S['obstacles']]
        if DYN['present'] and DYN['rect'] is not None:
            rects.append(DYN['rect'])
        r = ray_rects(o, d, rects)
        LID['last_scan'] = (o, th, r)
        m = r < 3.4
        hx_, hy_ = o[0] + d[m, 0] * r[m], o[1] + d[m, 1] * r[m]
        if not len(hx_):
            return
        # 지도(벽)로 설명되는 점은 버린다
        dmin = np.full(len(hx_), 9.)
        for w in rects[:len(lid_walls)] + [(q[0], q[1], q[2], q[3], q[4]) for q in S['obstacles']]:
            dmin = np.minimum(dmin, rect_dist(hx_, hy_, *w))
        dyn = dmin > .04
        now = timeline.get_current_time()
        for px, py in zip(hx_[dyn], hy_[dyn]):
            LID['t'][cell((px, py))] = now
        LID['hits'] = int(dyn.sum())

    def lidar_layer(shrink=False):
        now = timeline.get_current_time()
        raw = (now - LID['t']) < MAP_MEMORY_S
        if not np.array_equal(raw, LID['raw']) or LID['infl'] is None:
            LID['raw'] = raw
            LID['infl'] = binary_dilation(raw, DISK_I) if raw.any() else np.zeros(X.shape, bool)
            LID['shrink'] = binary_dilation(raw, DISK_S) if raw.any() else np.zeros(X.shape, bool)
            map_rev[0] += 1
            # 두뇌·대화에 알릴 동적 장애물 위치(기억 층의 가운데)
            if raw.any():
                DYN.update(known=True, krect=(float(X[raw].mean()), float(Y[raw].mean()), 0., DYN_SIZE[0] / 2, DYN_SIZE[1] / 2))
            else:
                DYN.update(known=False, krect=None)
        return LID['shrink'] if shrink else LID['infl']

    def foot_pts(n=6, ahead=0.):
        x, y, th = pose()
        c, s_ = math.cos(th), math.sin(th)
        x, y = x + ahead * c, y + ahead * s_
        x0, x1, y0, y1 = FOOT
        loc = [(a, y0) for a in np.linspace(x0, x1, n)] + [(a, y1) for a in np.linspace(x0, x1, n)] + \
              [(x1, b) for b in np.linspace(y0, y1, n)] + [(x0, b) for b in np.linspace(y0, y1, n)]
        return np.array([(x + a * c - b * s_, y + a * s_ + b * c, a) for a, b in loc])

    def clearance(front=True, ahead=0.):
        """차체 앞(뒤) 모서리와 벽·칸막이·상자 사이 가장 가까운 거리(m). ahead만큼 앞으로 간 자리에서 잴 수도 있다"""
        P = foot_pts(ahead=ahead)
        sel = P[:, 2] >= FOOT[1] - .01 if front else P[:, 2] <= FOOT[0] + .01
        rects = list(lid_walls) + ([DYN['rect']] if DYN['present'] and DYN['rect'] is not None else [])
        return min(float(rect_dist(P[sel, 0], P[sel, 1], *r).min()) for r in rects)

    st['collisions'], st['estops'] = 0, 0
    COL = dict(touch=False)

    def collision_check():
        """차체가 벽·칸막이·상자에 닿으면 충돌(감점) 한 번으로 센다(떨어졌다 다시 닿아야 다음 번)"""
        P = foot_pts(4)
        rects = list(lid_walls) + ([DYN['rect']] if DYN['present'] and DYN['rect'] is not None else [])
        d = min(float(rect_dist(P[:, 0], P[:, 1], *r).min()) for r in rects)
        if d <= .002 and not COL['touch']:
            st['collisions'] += 1
            x, y, th = pose()
            dlog('collision', n=st['collisions'], xy_mm=[round((x - ox) * 1000), round((y - oy) * 1000)])
            st['note'] = f"벽·상자에 닿음(감점 {st['collisions']}번)"
        COL['touch'] = d <= .01

    NO_DYN = [False]

    def occupancy(skip=None):
        occ = static.copy()
        for it in S['items']:
            if it['state'] == 'floor' and it['name'] != skip:
                q = item_center(it)
                occ |= (X - q[0]) ** 2 + (Y - q[1]) ** 2 <= .22 ** 2
        if not NO_DYN[0]:
            occ |= lidar_layer()
        return occ

    def free_without_dyn(plan):
        """동적 상자 기억 층을 빼면 길이 있는가 = 길을 막은 것이 상자인가(아니면 벽·칸막이 때문에 원래 길이 없음)"""
        NO_DYN[0] = True
        try:
            return plan() is not None
        finally:
            NO_DYN[0] = False

    def astar(frm, goal_mask, occ):
        s = cell(frm)
        occ = occ.copy()
        occ[(X - frm[0]) ** 2 + (Y - frm[1]) ** 2 <= .22 ** 2] = False   # 로봇이 지금 서 있는 자리는 지나갈 수 있다
        occ[goal_mask] = False
        dist, prev, pq, end = {s: 0.}, {}, [(0., s)], None
        while pq:
            d, c = heapq.heappop(pq)
            if d > dist.get(c, 1e9):
                continue
            if goal_mask[c]:
                end = c
                break
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = (c[0] + di, c[1] + dj)
                    if (di or dj) and 0 <= n[0] < len(gx) and 0 <= n[1] < len(gy) and not occ[n]:
                        nd = d + math.hypot(di, dj)
                        if nd < dist.get(n, 1e9):
                            dist[n], prev[n] = nd, c
                            heapq.heappush(pq, (nd, n))
        if end is None:
            return None, 1e9
        path = [end]
        while path[-1] in prev:
            path.append(prev[path[-1]])
        path = path[::-1]

        def clear(a, b):
            k = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
            return all(not occ[(round(a[0] + (b[0] - a[0]) * t / k), round(a[1] + (b[1] - a[1]) * t / k))] for t in range(k + 1))
        pts, i = [], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not clear(path[i], path[j]):
                j -= 1
            pts.append(path[j])
            i = j
        return [(float(gx[a]), float(gy[b])) for a, b in pts], dist[end]

    def plan_to(point, skip=None):
        occ = occupancy(skip)
        mask = (X - point[0]) ** 2 + (Y - point[1]) ** 2 <= .05 ** 2
        pts, _ = astar(pose()[:2], mask, occ)
        if pts:
            pts[-1] = tuple(point)
        return pts

    def ring_plan(c, skip=None, r=.45):
        occ = occupancy(skip=skip)
        mask = (np.abs(np.hypot(X - c[0], Y - c[1]) - r) <= .03) & ~occ
        pts, _ = astar(pose()[:2], mask, occ)
        return pts

    def path_hits_dyn(pts, infl=None):
        lay = lidar_layer(shrink=True)
        if not lay.any() or len(pts) < 1:
            return False
        x0, y0, _ = pose()
        for a, b in zip(pts, pts[1:] or pts):
            n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / .02))
            for t in np.linspace(0., 1., n + 1):
                q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                if math.hypot(q[0] - x0, q[1] - y0) <= .22:   # 로봇이 지금 서 있는 자리는 지나갈 수 있다(A*와 같은 반경)
                    continue
                if lay[cell(q)]:
                    return True
        return False

    def dyn_ahead():
        lay = LID['raw']
        if not lay.any():
            return False
        x, y, th = pose()
        px, py = x + .18 * math.cos(th), y + .18 * math.sin(th)
        return bool((((X - px) ** 2 + (Y - py) ** 2 <= .10 ** 2) & lay).any())

    def wait_path(replan, max_s=None):
        """길이 동적 상자(라이다 기억 층)에 막혔으면 사라지기를 기다리며 다시 계획한다.
        상자가 보이는 시간 + 사라진 뒤 기억하는 시간보다 길게 기다린다. 상자를 빼도 길이 없으면 기다리지 않는다."""
        if not DYN['known'] or not free_without_dyn(replan):
            return None
        max_s = max_s or dyn_wait_s()
        t = timeline.get_current_time()
        dlog('nav_wait')
        st['note'] = '길이 상자에 막혀 사라지기를 기다리는 중'
        while timeline.get_current_time() - t < max_s:
            hold(1.)
            new = replan()
            if new is not None:
                dlog('nav_wait_done', waited_s=round(timeline.get_current_time() - t, 1))
                return new
        dlog('nav_blocked')
        return None

    def follow(pts, replan=None):
        """경로를 따라가다 동적 상자로 남은 경로가 막히면 멈추고 다시 계획한다(최대 5번). 길이 없으면 기다린다."""
        st['blocked'] = False
        for attempt in range(6):
            watch = [map_rev[0], pts]
            res = True
            for i, p in enumerate(pts):
                watch[1] = pts[i:]
                st['path'] = pts[i:]
                r = go(p, .05, watch=watch)
                if r is not True:
                    res = r
                    break
            st['path'] = []
            if res is True:
                return True
            if res is False or replan is None or attempt == 5:
                return False
            dlog('nav_replan', attempt=attempt + 1)
            st['note'] = '동적 장애물을 보고 경로를 다시 계획'
            new = replan()
            if new is None:
                new = wait_path(replan)
                if new is None:
                    st['blocked'] = DYN['known'] and free_without_dyn(replan)
                    return False
            pts = new
        return False

    def nav_to(point, skip=None):
        pts = plan_to(point, skip)
        if pts is None:
            pts = wait_path(lambda: plan_to(point, skip))
            if pts is None:
                st['blocked'] = DYN['known'] and free_without_dyn(lambda: plan_to(point, skip))
                return False
        return follow(pts, lambda: plan_to(point, skip))

    # ---------- 팔
    last = [None]

    def solve(p, pitch):
        for pp in (pitch, pitch - .15, pitch + .15, pitch - .3, pitch + .3):
            q = K.ik(p, pp, K.SHOULDER)
            if q is not None:
                return q
        return None

    def arm_set(q, g):
        body.set_dof_position_targets(list(np.r_[q, g]), dof_indices=ctrl)
        if right is not None:
            body.set_dof_position_targets([g], dof_indices=right)

    def arm_go(p, pitch, g, n):
        p = np.asarray(p, float)
        if last[0] is None:
            q0 = joints()
            start, sp = K.fk(q0[:4], K.SHOULDER)[0], float(K.fk(q0[:4], K.SHOULDER)[1])
        else:
            start, sp = last[0]
        ok = True
        for k in range(1, n + 1):
            f = k / n
            q = solve(start + f * (p - start), sp + f * (pitch - sp))
            if q is None:
                ok = False
                continue
            rec(q, g)
            for _ in range(UPD):
                arm_set(q, g)
                step()
        last[0] = (p, pitch)
        return ok

    def arm_grip(g, n=6):
        p, pitch = last[0]
        q = solve(p, pitch)
        if q is None:                       # 그 자세에 IK 해가 없으면 지금 관절 그대로 쥔다(집기 실패로 이어지면 다시 계획해 재시도)
            q = joints()[:4]
        for _ in range(n):
            rec(q, g)
            for _ in range(UPD):
                arm_set(q, g)
                step()

    # ---------- 팔 동작 정책: --arm-policy vla면 집기·넣기 팔 동작을 로컬 VLA 작업 프로세스가 맡는다(주행·태그·판정은 그대로)
    #            --record-demos면 스크립트 팔 동작(교사)을 시연으로 저장한다(learning/smolvla/to_lerobot.py 입력 형식)
    import arm_policy as AP
    ARM = dict(vla=None, demo=None, policy=getattr(args, 'arm_policy', 'scripted'))
    if ARM['policy'] == 'vla':
        vcmd = getattr(args, 'vla_cmd', None) or (AP.default_cmd(args.vla_ckpt, getattr(args, 'vla_python', None))
                                                 if getattr(args, 'vla_ckpt', None) else None)
        if not vcmd:
            raise SystemExit('--arm-policy vla에는 --vla-cmd 또는 --vla-ckpt가 필요합니다')
        ARM['vla'] = AP.VlaClient(vcmd, log=lambda *a: print(*a, flush=True))
        print('[mission] vla', json.dumps(ARM['vla'].info, ensure_ascii=False, default=str), flush=True)
    if getattr(args, 'record_demos', False):
        ARM['demo'] = AP.DemoWriter(Path(args.mission_out) / 'demos', fps=60. / UPD)

    def wrist_rgb():
        """손목 D435 영상(RGB, 640x480). S['anns'] = [위에서 본 장면, 손목 D435, 차체 Pi]"""
        return np.asarray(S['anns'][1].get_data())[..., :3]

    def rec(q, g):
        d = ARM['demo']
        if d is not None and d.cur is not None:
            d.step(wrist_rgb(), joints(), np.r_[q, g])

    def vla_run(task, horizon):
        """VLA가 손목 영상·관절을 보고 낸 관절 목표를 UPD 갱신(0.05 s) 동안 유지하기를 horizon번. → 이상한 행동 없이 끝났는지"""
        V = ARM['vla']
        tmp = Path(args.mission_out) / 'vla_tmp'
        tmp.mkdir(parents=True, exist_ok=True)
        st['caption'] = f'VLA: {task}'
        reset, ok = True, True
        g_lo, g_hi = min(OPEN, CLOSED), max(OPEN, CLOSED)
        for n in range(horizon):
            Image.fromarray(wrist_rgb()).save(tmp / 'wrist.png')
            out = V(dict(rgb=str(tmp / 'wrist.png'), state=[round(float(v), 5) for v in joints()], task=task, reset=reset))
            reset = False
            a = np.asarray(out.get('action', []), float)
            if a.shape != (5,) or not np.isfinite(a).all():
                dlog('vla_bad_action', task=task, step=n, action=str(out.get('action'))[:120])
                ok = False
                break
            q = np.clip(a[:4], K.LOW[:4], K.HIGH[:4])
            if n % 4 == 0:
                dlog('vla_step', task=task, step=n, state=np.round(joints(), 4).tolist(), action=np.round(a, 4).tolist(),
                     inferred=out.get('inferred'), ms=out.get('ms'))
            for _ in range(UPD):
                arm_set(q, float(np.clip(a[4], g_lo, g_hi)))
                step()
        last[0] = None                      # 팔이 IK 경로 밖에 있으니 다음 arm_go는 지금 관절에서 시작한다
        return ok

    # ---------- 집기
    def grasp_target(it):
        """→ (잡을 점 xy, 자세, 다가갈 방향 목록 또는 None). 누운 캔·종이팩은 몸통 가운데를 축 방향에서,
        누운 페트병은 병목(뚜껑 2.2 cm 아래)을 뚜껑 쪽에서 잡는다."""
        if S['p3'] and is_lying(it):
            ax = item_axis(it)
            u = ax[:2] / max(1e-6, float(np.hypot(*ax[:2])))
            c = item_center(it)
            G = grasp_lying_p3(it['dims'][1] / 2)
            if it['kind'] == 'bottle':
                t = c[:2] + u * (it['dims'][0] / 2 - .022)
                return t, G, [tuple(u)]
            return c[:2], G, [tuple(u), tuple(-u)]
        c = item_center(it)
        return c[:2], grasp_of(it), None

    PICK_WHY_KO = {'pick_failed': '잡다가 놓침', 'no_path': '다가갈 경로가 안 나옴', 'blocked': '길이 상자에 막힘'}
    PICK_TRIES, SCAN_FROM = 10, 3
    DEFER_TRIES = 3                    # 다른 물체가 남아 있으면 이만큼만 시도하고 뒤로 미룬다(나중에 PICK_TRIES로 다시)
    drop_rng = np.random.default_rng((args.seed or 0) + 8642)       # 집기 기술 하나 안에서 최대 시도 수, 이 시도부터(2번 실패한 뒤) 손목 카메라 스캔

    def wrap(a):
        return (a + math.pi) % math.tau - math.pi

    def spin(rate, stop=lambda: False, full=math.tau - .05):
        """제자리에서 돈다. stop()이 참이 되거나 한 바퀴를 돌면 끝 → 돈 각도(rad).
        돌지 못하면(차체가 벽에 걸림) 조금 앞(앞이 막혔으면 뒤)으로 옮겨 다시 돌고, 그래도 안 되면 시간 제한으로 끝낸다."""
        turned, last = 0., pose()[2]
        t0 = t_prog = timeline.get_current_time()
        max_s, nudges = 2.5 * math.tau / abs(rate) + 6., 0
        while turned < full and not stop():
            now = timeline.get_current_time()
            if now - t0 > max_s or (now - t_prog > 3. and nudges >= 2):
                dlog('spin_stuck', turned_deg=round(math.degrees(turned)), waited_s=round(now - t0, 1))
                break
            if now - t_prog > 3.:
                nudges += 1
                dlog('spin_nudge', n=nudges, turned_deg=round(math.degrees(turned)))
                if clearance(True) > ESTOP_M + .03:
                    t1 = timeline.get_current_time()
                    while timeline.get_current_time() - t1 < 1.5 and clearance(True) > ESTOP_M + .02:
                        drive(.08, 0.)
                        step()
                    drive(0., 0.)
                else:
                    backoff(.08)
                t_prog, last = timeline.get_current_time(), pose()[2]
                continue
            drive(0., rate)
            step()
            th = pose()[2]
            d = abs(wrap(th - last))
            turned += d
            last = th
            if d > 2e-3:
                t_prog = now
        drive(0., 0.)
        for _ in range(6):
            step()
        return turned

    def wrist_sees(p, r_max=1.8):
        """손목 D435 시야(가로 ±35°, 1.8 m 안)에 있고 벽·수거함·상자에 가리지 않으면 True. 팔 기준 방향 = 차체 방향 + joint1."""
        x, y, th = pose()
        yaw = th + float(joints()[0])
        cx, cy = x + .20 * math.cos(yaw), y + .20 * math.sin(yaw)
        dx, dy = p[0] - cx, p[1] - cy
        dd = math.hypot(dx, dy)
        if dd > r_max or dd < .06 or abs(wrap(math.atan2(dy, dx) - yaw)) > .60:
            return False
        t = np.linspace(0., 1. - .06 / dd, max(2, int(dd / .01)))
        px, py = cx + dx * t, cy + dy * t
        return not any((rect_dist(px, py, *b) <= 0.).any() for b in blockers)

    def wrist_scan(it, rate=.55):
        """손목 카메라로 제자리를 한 바퀴 돌며 물체를 찾는다. 못 찾으면 가까운 관측 지점으로 옮겨 한 번 더. → 찾았는지"""
        kind = it['kind']
        for rnd in range(2):
            st['caption'] = f'손목 카메라로 둘러보며 {KIND_KO[kind]} 찾는 중' + (' (관측 지점 옮김)' if rnd else '')
            arm_go(HP, HPI, OPEN, 6)
            dlog('wrist_scan', item=kind, round=rnd + 1)
            flag = [wrist_sees(item_center(it))]

            def seen_now():
                flag[0] = flag[0] or wrist_sees(item_center(it))
                return flag[0]
            turned = spin(rate, seen_now)
            seen = flag[0]
            if seen:
                c = item_center(it)
                it['kxy'] = (float(c[0]), float(c[1]))
                dlog('wrist_scan_found', item=kind, round=rnd + 1, turned_deg=round(math.degrees(turned)),
                     xy_mm=[round((c[0] - ox) * 1000), round((c[1] - oy) * 1000)])
                st['note'] = f'손목 카메라로 {KIND_KO[kind]} 다시 찾음'
                return True
            if rnd == 0:                                   # 가장 가까운 비어 있는 관측 지점으로 옮겨 한 번 더
                x, y, _ = pose()
                vps = sorted(((ox + vx, oy + vy) for vx, vy in VIEWPOINTS), key=lambda v: math.hypot(v[0] - x, v[1] - y))
                vp = next((v for v in vps if math.hypot(v[0] - x, v[1] - y) > .3 and not occupancy()[cell(v)]), None)
                if vp is None or not nav_to(vp):
                    break
        dlog('wrist_scan_lost', item=kind)
        return False

    def pick(it, max_tries=None):
        """집기. 잡다가 놓치거나 다가갈 경로가 안 나오거나 상자에 막히면 물러나 다시 보고 다른 방향·출발점으로 경로를 다시 계획해
        최대 PICK_TRIES번 다시 잡는다. 2번 실패한 뒤부터는 시도 전에 손목 카메라로 제자리를 돌며 스캔해 튕겨 나간 물체를 찾는다.
        → dict(ok, why, attempts, …). why: pick_failed | no_path | blocked | lost(스캔해도 못 찾음)"""
        max_tries = max_tries or PICK_TRIES
        used, last, n_block = [], None, 0
        for k in range(max_tries):
            if k:
                why = last.get('why')
                dlog('pick_retry', item=it['kind'], attempt=k + 1, why=why)
                st['note'] = (f"{KIND_KO[it['kind']]} 집기 {k}번째 실패({PICK_WHY_KO.get(why, why)}) → "
                              + ('손목 카메라로 둘러보며 다시 찾기' if k + 1 >= SCAN_FROM else '다시 보고 경로를 다시 계획'))
                if why == 'no_path':
                    # 다가갈 경로가 없음(누운 물체는 몸통 축 방향으로만 집음): 뒤가 비었으면 후진해 출발점을 바꾸고,
                    # 뒤가 막혔으면 다른 관측 지점으로 돌아가 스캔하며 물체를 다시 찾는다
                    arm_go(HP, HPI, OPEN, 6)
                    if not st.get('lidar') or clearance(False) > .30:
                        st['note'] = f"{KIND_KO[it['kind']]}에 다가갈 경로 없음 → 후진해서 경로 다시 계획"
                        dlog('no_path_reverse', item=it['kind'], attempt=k + 1)
                        backoff(.25)
                    else:
                        x, y, _ = pose()
                        c0 = item_center(it)
                        vps = sorted(((ox + vx, oy + vy) for vx, vy in VIEWPOINTS),
                                     key=lambda v: -min(math.hypot(v[0] - x, v[1] - y), 1.2) + .5 * abs(math.hypot(v[0] - c0[0], v[1] - c0[1]) - .8))
                        vp = next((v for v in vps if not occupancy()[cell(v)]), None)
                        st['note'] = f"{KIND_KO[it['kind']]}에 다가갈 경로 없음, 뒤도 막힘 → 다른 경로로 돌아 스캔하며 다시 찾기"
                        dlog('no_path_patrol', item=it['kind'], attempt=k + 1, vp_mm=[round((vp[0] - ox) * 1000), round((vp[1] - oy) * 1000)] if vp else None)
                        if vp is not None:
                            nav_to(vp)
                        wrist_scan(it)
                elif why == 'pick_failed':                 # 출발점을 바꾸고 물체를 다시 본다
                    backoff(.2)
                    arm_go(HP, HPI, OPEN, 6)
                hold(.5)
                if it['state'] != 'floor':
                    break
                if visible(it):                            # 차체 카메라에 보이면 위치를 새로 안다
                    c = item_center(it)
                    it['kxy'] = (float(c[0]), float(c[1]))
                if k + 1 >= SCAN_FROM and not wrist_scan(it):
                    found.pop(it['name'], None)            # 어디 있는지 모름 → 다시 찾아야 함
                    return dict(ok=False, why='lost', attempts=k)
            r = pick_once(it, k, used)
            r['attempts'] = k + 1
            if r['ok']:
                return r
            if r.get('dir') is not None:
                used.append(r['dir'])
            if r.get('why') == 'blocked':
                n_block += 1
                if n_block >= 2:
                    return r
            last = r
        return last

    def pick_once(it, attempt=0, used=()):
        kind = it['kind']
        now = item_center(it)
        kxy = it.get('kxy') or (float(now[0]), float(now[1]))
        if math.hypot(now[0] - kxy[0], now[1] - kxy[1]) > .06:       # 로봇이 아는 자리에 물체가 없다(튕겨 나감)
            if not (visible(it) or wrist_sees(now)):
                st['caption'] = f"{KIND_KO[kind]}가 있던 자리로 가서 보기"
                pts = ring_plan(kxy, it['name'])
                if pts:
                    follow(pts, lambda: ring_plan(kxy, it['name']))
                    x, y, _ = pose()
                    face(math.atan2(kxy[1] - y, kxy[0] - x))
                hold(.5)
                now = item_center(it)
                if not (visible(it) or wrist_sees(now)):
                    dlog('pick_not_there', item=kind, attempt=attempt + 1)
                    return dict(ok=False, why='pick_failed', not_there=True)
            it['kxy'] = (float(now[0]), float(now[1]))
        c, G, ldirs = grasp_target(it)
        it['G'] = G
        # 접근 방향: 둥근 물체는 지금 위치에서 가까운 쪽, 종이팩은 면에 수직인 네 방향 중 길이 닿는 곳, 누운 물체는 축 방향
        if ldirs is not None:
            dirs = ldirs
        elif kind == 'carton':
            yaw = yaw_of(item_quat(it))
            dirs = [(math.cos(yaw + k * math.pi / 2), math.sin(yaw + k * math.pi / 2)) for k in range(4)]
        else:
            dirs = [(math.cos(a), math.sin(a)) for a in np.linspace(0, math.tau, 16, endpoint=False)]
        # 다시 시도할 때: 대기 거리를 바꿔 보고, 앞서 실패한 방향은 비용을 더 매겨 다른 방향을 먼저 고른다
        pres = (PRE,) if attempt == 0 else (PRE, PRE + .08, PRE - .06)

        def approach():
            occ = occupancy(skip=it['name'])
            best = None
            for d in dirs:
                fin = (c[0] + d[0] * G['stand'], c[1] + d[1] * G['stand'])
                if static[cell(fin)]:
                    continue
                pen = 25. * sum(1 for u in used if d[0] * u[0] + d[1] * u[1] > .9)    # 격자 칸(4 cm) 단위, 약 1 m
                for pd in pres:
                    pre = (c[0] + d[0] * pd, c[1] + d[1] * pd)
                    if occ[cell(pre)]:
                        continue
                    mask = (X - pre[0]) ** 2 + (Y - pre[1]) ** 2 <= .05 ** 2
                    pts, cost = astar(pose()[:2], mask, occ)
                    if pts:
                        pts[-1] = tuple(pre)
                    if pts is not None and (best is None or cost + pen < best[0]):
                        best = (cost + pen, pts, d, pre, fin)
                    if pts is not None:
                        break
            return best
        best = approach()
        if best is None and DYN['known'] and free_without_dyn(approach):   # 동적 상자에 막혔으면 사라지기를 기다린다
            t_w = timeline.get_current_time()
            dlog('nav_wait', why='pick_approach')
            st['note'] = '길이 상자에 막혀 사라지기를 기다리는 중'
            while best is None and timeline.get_current_time() - t_w < dyn_wait_s():
                hold(1.)
                best = approach()
            if best is None:
                dlog('nav_blocked', why='pick_approach')
                return dict(ok=False, why='blocked')
        if best is None:
            dlog('no_path', why='pick_approach', attempt=attempt + 1)
            return dict(ok=False, why='no_path')
        _, pts, d, pre, fin = best
        st['caption'] = f"{KIND_KO[kind]} 쪽으로 이동"
        arm_go(HP, HPI, OPEN, 10)
        pre_pt, skip_name = pre, it['name']
        if not follow(pts, lambda: plan_to(pre_pt, skip_name)):
            return dict(ok=False, why='blocked' if st.get('blocked') else 'no_path', dir=d)
        face(math.atan2(c[1] - pre[1], c[0] - pre[0]))
        st['caption'] = f"{KIND_KO[kind]} 앞으로 다가감"
        go(fin, .012, vmax=.08)
        c = grasp_target(it)[0]
        x, y, _ = pose()
        face(math.atan2(c[1] - y, c[0] - x), tol=.01)
        c = grasp_target(it)[0]
        pb = to_base((c[0], c[1], G['z']))
        st['caption'] = f"{KIND_KO[kind]} 집기"
        rec = dict(base_dist=round(float(np.hypot(*to_base((c[0], c[1], 0.))[:2])), 3), lying=bool(G.get('lying')))
        task = f"pick up the {VLA_NAMES[kind]}"
        if ARM['vla'] is not None:                       # VLA가 다가가 쥐고 들어 올린다
            ok = vla_run(task, getattr(args, 'vla_pick_steps', 46))
        else:
            if ARM['demo'] is not None:
                ARM['demo'].start('pick', kind, task)
            ok = arm_go((pb[0], pb[1], G['z'] + .06), G['pitch'], OPEN, 12)
            ok &= arm_go(pb, G['pitch'], OPEN, 8)
            arm_grip(CLOSED, 8)
            n_fail = it.get('forced_fail', 0)
            p_drop = getattr(args, 'pick_drop_p', 0.)
            if n_fail < getattr(args, 'pick_fail_test', 0) or (p_drop > 0 and drop_rng.random() < p_drop):
                # 놓침(시험 조건): 그리퍼를 열고 물체를 경기장 안 다른 곳(공중 포함)으로 튕겨 낸다 → 떨어지고 튀는 것은 물리 엔진
                it['forced_fail'] = n_fail + 1
                arm_grip(OPEN, 6)
                cnow = item_center(it)
                rx, ry, _ = pose()
                occ_now = occupancy(skip=it['name'])
                spot = None
                for _ in range(80):
                    ang, dd = drop_rng.uniform(0, math.tau), drop_rng.uniform(.30, .50)
                    nx, ny = cnow[0] + dd * math.cos(ang), cnow[1] + dd * math.sin(ang)
                    if (.18 < nx - ox < 1.862 - .18 and .18 < ny - oy < 2.202 - .18 and math.hypot(nx - rx, ny - ry) > .40
                            and not occ_now[cell((nx, ny))] and not any(abs(nx - b['x']) < .30 and ny > b['y'] - .45 for b in S['bins'].values())):
                        spot = (nx, ny, float(drop_rng.uniform(.04, .25)))
                        break
                if spot is not None:
                    p_, q_ = it['rp'].get_world_poses()
                    it['rp'].set_world_poses(positions=[[spot[0], spot[1], float(p_.numpy()[0][2]) + spot[2]]],
                                             orientations=[q_.numpy()[0].tolist()])
                    dlog('pick_drop', item=kind, n=it['forced_fail'], to_mm=[round((spot[0] - ox) * 1000), round((spot[1] - oy) * 1000)],
                         lift_m=round(spot[2], 2))
                    st['note'] = f'(놓침 {int(p_drop * 100)}%) {KIND_KO[kind]}를 놓쳐 {math.hypot(spot[0] - cnow[0], spot[1] - cnow[1]):.2f} m 튕겨 나감'
                else:
                    dlog('pick_drop', item=kind, n=it['forced_fail'], to_mm=None)
                    st['note'] = f'(놓침) {KIND_KO[kind]}를 놓침(제자리)'
                hold(.8)
            arm_go((pb[0], pb[1], G['z'] + .09), G['pitch'], CLOSED, 10)
        z = item_pos(it)[2]
        held = z > (.035 if not G.get('lying') else it['dims'][1] / 2 + .035)
        if ARM['demo'] is not None and ARM['vla'] is None:
            ARM['demo'].end(held, lying=bool(G.get('lying')), attempt=attempt + 1)
        rec.update(ik_ok=bool(ok), lift_z=round(float(z), 3), held=bool(held), arm=ARM['policy'])
        if held:
            arm_go((G['carry'][0], 0., G['carry'][1]), G['pitch'], CLOSED, 10)
            it['state'] = 'held'
        else:
            arm_go((pb[0], pb[1], G['z'] + .08), G['pitch'], OPEN, 6)
            arm_go(HP, HPI, OPEN, 10)
            rec['why'] = 'pick_failed'
        return dict(ok=held, dir=d, **rec)

    # ---------- 놓기
    def in_hand(it):
        """정말 손에 있는가: 바닥에서 들려 있고 로봇 가까이(0.6 m 안)에 있다"""
        p = item_pos(it)
        x, y, _ = pose()
        lying = bool((it.get('G') or {}).get('lying'))
        return p[2] > (it['dims'][1] / 2 + .035 if lying else .035) and math.hypot(p[0] - x, p[1] - y) < .6

    def place(it, tag):
        """→ dict(ok, why). why: nav_fail(수거함까지 못 감) | slipped(옮기는 중 손에서 빠져 바닥에 있음)"""
        kind = it['kind']
        if not in_hand(it):
            return dict(ok=False, why='slipped')
        G = it.get('G') or grasp_of(it)
        px, pz = G['place']
        pp = G.get('place_pitch', G['pitch'])
        b = S['bins'][tag]
        bx = st['bins_read'].get(tag, (b['x'], b['y']))[0]       # AprilTag로 읽은 위치(못 읽었으면 지도 위치)
        lip = b['y'] - .0965
        occ_ = occupancy(skip=it['name'])
        pre = next(((bx, lip - d) for d in BIN_PRE if not occ_[cell((bx, lip - d))]), (bx, lip - BIN_PRE[-1]))
        fin = (bx, lip - BIN_STAND)
        st['caption'] = f"{KIND_KO[kind]} 들고 {b['name']}(태그 {tag})로 이동"
        backoff(.15)
        if not nav_to(pre):
            return dict(ok=False, why='nav_fail' if in_hand(it) else 'slipped')
        face(math.pi / 2)
        go(fin, .012, vmax=.08)
        face(math.pi / 2, tol=.01)
        if not in_hand(it):
            return dict(ok=False, why='slipped')
        st['caption'] = f"{b['name']}(태그 {tag})에 넣기"
        task = f"put the {VLA_NAMES[kind]} in the bin"
        if ARM['vla'] is not None:                       # VLA가 수거함 위로 옮겨 놓고 팔을 뺀다
            vla_run(task, getattr(args, 'vla_place_steps', 36))
            hold(1.0)
        else:
            if ARM['demo'] is not None:
                ARM['demo'].start('place', kind, task)
            arm_go((px - .03, 0., pz + .04), pp, CLOSED, 8)
            arm_go((px, 0., pz), pp, CLOSED, 6)
            arm_grip(OPEN, 8)
            hold(1.0)
            arm_go((px - .06, 0., pz + .06), pp, OPEN, 6)
            if ARM['demo'] is not None:
                ARM['demo'].end(where(it) == tag, target_tag=tag)
        arm_go(HP, HPI, OPEN, 10)
        hold(1.0)
        backoff(.25)
        return dict(ok=True)

    def where(it):
        p = item_center(it)
        for tag, b in S['bins'].items():
            if abs(p[0] - b['x']) < .12 and abs(p[1] - b['y']) < .095 and p[2] < .2:
                return tag
        return None

    # ---------- 계획기
    planner_name = args.mission_planner
    client = None
    if args.mission_test:
        planner_name = 'test'
    elif planner_name == 'qwen':
        if args.planner_ckpt is None:
            raise SystemExit('--planner-ckpt(Qwen 어댑터 폴더)가 필요합니다')
        import qwen_planner
        bc = getattr(args, 'brain_ckpt', None) if getattr(args, 'chat', False) and getattr(args, 'brain', '') == 'qwen' else None
        client = qwen_planner.Client(Path(args.planner_ckpt), brain_ckpt=bc)

    st['planner'] = planner_name if planner_name != 'test' else '없음(시험: 정답 물체 하나)'

    def decide(inp):
        t = time.monotonic()
        if planner_name == 'qwen':
            o = client(inp)
            return o['action'], o['latency']
        return PL.rule_planner(inp), time.monotonic() - t

    def slot_of(x):
        a = (x - ox) * 1000
        return 'left' if a < 620 else ('middle' if a < 1240 else 'right')

    # ---------- 찾기: 카메라 시야(±31°, 2.6 m 안)에 들어오고 벽·수거함·상자에 가리지 않으면 찾은 것으로 본다(검출기 대역)
    blockers = []

    def rebuild_blockers():
        blockers[:] = [(cx, cy, 0., hx + .01, hy + .01) for cx, cy, hx, hy in S['boxes']
                       if ox - .1 < cx < ox + 1.97 and oy - .1 < cy < oy + 2.31]
        blockers.extend((b['x'], b['y'], 0., .125, .10) for b in S['bins'].values())
        blockers.extend((o[0], o[1], o[2], o[3] + .005, o[4] + .005) for o in S['obstacles'])

    rebuild_blockers()

    # ---------- 동적 장애물: 시뮬 dyn_every초마다(없을 때) dyn_p 확률로 1개 등장, dyn_life초 뒤 사라짐
    dyn_rp = RigidPrim(S['dyn_path']) if S.get('dyn_path') else None
    dyn_rng = np.random.default_rng(args.dyn_seed if getattr(args, 'dyn_seed', None) is not None else (args.seed or 0) + 4242)

    dyn_ops = UsdGeom.Xformable(S['stage'].GetPrimAtPath(S['dyn_path'])).GetOrderedXformOps() if S.get('dyn_path') else []

    def dyn_put(rect):
        x, y, yaw = (rect[0], rect[1], rect[2]) if rect else (S['dyn_park'][0], S['dyn_park'][1], 0.)
        dyn_rp.set_world_poses(positions=[[x, y, DYN_SIZE[2] / 2]], orientations=[[math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]])
        # kinematic 강체는 물리 위치만 바꾸면 렌더링은 USD(경기장 밖 대기 자리)에 남는다 → USD 변환도 같이 옮긴다
        if len(dyn_ops) >= 2:
            dyn_ops[0].Set(Gf.Vec3d(x, y, DYN_SIZE[2] / 2))
            dyn_ops[1].Set(Gf.Quatf(math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)))

    def dyn_spawn(force_ahead=False):
        x0, y0, _ = pose()
        path = [(x0, y0)] + [tuple(q) for q in (st.get('path') or [])]
        near, acc = [], 0.
        for a, b in zip(path, path[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            for t in np.linspace(0., 1., max(2, int(seg / .04) + 1)):
                if acc + t * seg <= .8:
                    near.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            acc += seg
            if acc > .8:
                break
        loose = [item_center(it)[:2] for it in S["items"] if it["state"] != "bin"]
        hx, hy = DYN_SIZE[0] / 2, DYN_SIZE[1] / 2
        # 앞길 후보: 로봇이 가려는 경로의 1.2~2.0 m 앞(앞 0.8 m 구간에서 0.30 m 넘게 떨어지게), 진행 방향을 가로질러
        ahead, acc = [], 0.
        for a, b in zip(path, path[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            for t in np.linspace(0., 1., max(2, int(seg / .05) + 1)):
                if 1.2 <= acc + t * seg <= 2.0:
                    ahead.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, math.atan2(b[1] - a[1], b[0] - a[0])))
            acc += seg
        on_path = bool(ahead) and (force_ahead or dyn_rng.random() < getattr(args, 'dyn_on_path', 0.))
        if force_ahead and not ahead:
            return None, None
        for k_try in range(80):
            if force_ahead and k_try >= 40:
                break
            if on_path and k_try < 40:
                px_, py_, hd = ahead[int(dyn_rng.integers(len(ahead)))]
                x, y = px_ + dyn_rng.normal(0, .04), py_ + dyn_rng.normal(0, .04)
                yaw = hd + float(dyn_rng.normal(0, .15))
            else:
                x, y, yaw = ox + dyn_rng.uniform(.15, 1.71), oy + dyn_rng.uniform(.15, 2.05), float(dyn_rng.uniform(0, math.pi))
            rect = (x, y, yaw, hx, hy)
            c, s_ = math.cos(yaw), math.sin(yaw)
            edge = [(x + a * c - b * s_, y + a * s_ + b * c)
                    for a in np.linspace(-hx, hx, 8) for b in np.linspace(-hy, hy, 22)]
            ex, ey = np.array([e[0] for e in edge]), np.array([e[1] for e in edge])
            d_wall = min(float(rect_dist(ex, ey, *bl).min()) for bl in blockers)
            if d_wall < .05:
                continue
            if any(abs(x - b['x']) < .125 + .11 and b['y'] - .0965 - .35 < y < b['y'] + .15 for b in S['bins'].values()):
                continue
            d_robot = float(rect_dist(x0, y0, *rect))
            if d_robot < .55:
                continue
            d_path = min((float(rect_dist(px, py, *rect)) for px, py in near), default=9.)
            if d_path < .30:
                continue
            d_item = min((float(rect_dist(p[0], p[1], *rect)) for p in loose), default=9.)
            if d_item < .25:
                continue
            return rect, dict(robot=round(d_robot, 3), path=round(d_path, 3), item=round(d_item, 3), wall=round(d_wall, 3),
                              on_path=bool(on_path and k_try < 40))
        return None, None

    def dyn_los(px, py):
        x, y, _ = pose()
        dx, dy = px - x, py - y
        dd = math.hypot(dx, dy)
        if dd > 3.5:
            return False
        if dd < .1:
            return True
        t = np.linspace(0., 1. - .05 / dd, max(2, int(dd / .01)))
        return not any((rect_dist(x + dx * t, y + dy * t, *b) <= 0.).any() for b in blockers)

    def dyn_arm():
        """새 미션(대화 한 메시지의 작업) 시작: 이번 미션에 동적 상자를 한 번 경로 전방에 세울 준비"""
        DYN.update(armed=True, spawned=False, cycle_t0=None, rect_plan=None)

    def dyn_disarm():
        if DYN.get('present'):
            dyn_put(None)
            dlog('dyn_vanish', n=DYN['n'], why='mission_end')
        DYN.update(armed=False, spawned=False, present=False, rect=None, cycle_t0=None, rect_plan=None)

    def dyn_update():
        if dyn_rp is None:
            return
        t = timeline.get_current_time()
        mode = getattr(args, 'dyn_mode', 'random')
        if mode == 'mission':
            # 미션마다 한 번: 로봇이 경로를 따라가는 중에 1.2~2.0 m 앞을 가로막게 세우고, 그 자리에서 on초 있음 ↔ off초 없음 반복
            on_s, off_s = getattr(args, 'dyn_on_s', 20.), getattr(args, 'dyn_off_s', 60.)
            if DYN.get('armed') and not DYN.get('spawned') and len(st.get('path') or []) and t >= DYN.get('t_ready', 0.):
                rect, dist = dyn_spawn(force_ahead=True)
                if rect is not None:
                    DYN.update(spawned=True, rect_plan=rect, cycle_t0=t, t_on=t, t_off=None)
                    dlog('dyn_plan', xy_mm=[round((rect[0] - ox) * 1000), round((rect[1] - oy) * 1000)],
                         yaw_deg=round(math.degrees(rect[2])), on_s=on_s, off_s=off_s, min_dist_m=dist)
            if DYN.get('spawned'):
                # 나타날 때마다 on초를 꽉 채우고, 사라진 뒤 off초가 지나면 다시 나타난다(로봇이 그 자리에 있으면 등장만 미룸)
                if not DYN['present'] and t >= DYN['t_on']:
                    x, y, _ = pose()
                    if float(rect_dist(x, y, *DYN['rect_plan'])) > .30:
                        dyn_put(DYN['rect_plan'])
                        DYN.update(present=True, rect=DYN['rect_plan'], t_off=t + on_s)
                        DYN['n'] += 1
                        r = DYN['rect']
                        dlog('dyn_appear', n=DYN['n'], xy_mm=[round((r[0] - ox) * 1000), round((r[1] - oy) * 1000)], life_s=on_s)
                        st['note'] = f"동적 장애물 등장({DYN['n']}번째, {on_s:.0f}초 뒤 사라짐)"
                elif DYN['present'] and t >= DYN['t_off']:
                    dyn_put(None)
                    DYN.update(present=False, rect=None, t_on=t + off_s)
                    dlog('dyn_vanish', n=DYN['n'])
            return
        if mode == 'none':
            return
        if DYN['t_next'] is None:
            DYN['t_next'] = t + getattr(args, 'dyn_first', args.dyn_every)
        if not DYN['present'] and t >= DYN['t_next']:
            DYN['t_next'] = t + args.dyn_every
            if args.dyn_p > 0 and dyn_rng.random() < args.dyn_p:
                rect, dist = dyn_spawn()
                if rect is not None:
                    dyn_put(rect)
                    life = float(dyn_rng.uniform(*args.dyn_life))
                    DYN.update(present=True, rect=rect, t_vanish=t + life)
                    DYN['n'] += 1
                    dlog('dyn_appear', n=DYN['n'], xy_mm=[round((rect[0] - ox) * 1000), round((rect[1] - oy) * 1000)],
                         yaw_deg=round(math.degrees(rect[2])), life_s=round(life, 1), min_dist_m=dist)
                    st['note'] = f"동적 장애물 등장({DYN['n']}번째, {life:.0f}초 뒤 사라짐)"
                else:
                    dlog('dyn_skip', why='no_safe_spot')
        elif DYN['present'] and t >= DYN['t_vanish']:
            dyn_put(None)
            DYN.update(present=False, rect=None, t_next=t + args.dyn_every)
            dlog('dyn_vanish', n=DYN['n'])
        # 감지는 라이다(lidar_scan → 기억 층)가 맡는다

    st['lidar'], st['collide'] = lidar_scan, collision_check
    st['dyn_update'] = dyn_update
    found = {}
    st['found'] = found
    st['seen_boxes'] = set()

    # ---------- 수거함 AprilTag(tag36h11): 손목 D435·차체 Pi 카메라 영상에서 검출하고, 화면 가로 위치로 방위각을 구해
    #            지도에 있는 수거함 3개 중 어느 통의 태그인지 짝짓는다. 태그 번호 → 재질은 정책 표(30 캔, 31 페트병, 32 종이팩).
    import cv2
    _tag_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, 'ArucoDetector'):          # OpenCV 4.7+
        tag_det = cv2.aruco.ArucoDetector(_tag_dict, cv2.aruco.DetectorParameters())
    else:                                            # Isaac에서 먼저 잡히는 시스템 OpenCV(4.6 이하) 예전 API
        _tag_par = cv2.aruco.DetectorParameters_create()
        tag_det = SimpleNamespace(detectMarkers=lambda g: cv2.aruco.detectMarkers(g, _tag_dict, parameters=_tag_par))
    print('[mission] apriltag', cv2.__version__, flush=True)
    st['bins_read'] = {}                 # 태그 → (x, y) 세계 좌표(로봇이 읽어 알게 된 수거함)

    def read_tags():
        anns = S['anns'][1:]
        x, y, th = pose()
        q0 = float(joints()[0])
        for k, a in enumerate(anns):
            d = a.get_data()
            if d is None or not getattr(d, 'size', 0):
                continue
            im = np.asarray(d)[:, :, :3].astype(np.uint8)
            corners, ids, _ = tag_det.detectMarkers(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))
            if ids is None:
                continue
            wrist_cam = k == 0 and S['p3']
            yaw = th + (q0 if wrist_cam else 0.)
            off = .20 if wrist_cam else .10
            cx, cy = x + off * math.cos(yaw), y + off * math.sin(yaw)
            w = im.shape[1]
            f_px = (w / 2) / (10. / 14.3)                # 가로 조리개 20 mm, 초점 14.3 mm
            for tid, cn in zip(ids.ravel().tolist(), corners):
                if tid not in S['bins'] or tid in st['bins_read']:
                    continue
                u = float(cn[0][:, 0].mean())
                bearing = yaw - S['cam_xsign'][0 if wrist_cam else 1] * math.atan((u - w / 2) / f_px)
                errs = {t: abs(wrap(math.atan2(b['y'] + .09 - cy, b['x'] - cx) - bearing)) for t, b in S['bins'].items()}
                best = min(errs, key=errs.get)
                if errs[best] > .15:
                    continue
                b = S['bins'][best]
                st['bins_read'][tid] = (b['x'], b['y'])
                dlog('tag_read', tag=tid, cam='wrist' if wrist_cam else ('pi' if k else 'front'), px=round(u),
                     bearing_err_deg=round(math.degrees(errs[best]), 1), bin_x_mm=round((b['x'] - ox) * 1000), match=bool(best == tid))
                st['note'] = 'AprilTag 읽음: ' + ', '.join(f'{t}({KIND_KO[S["bins"][t]["kind"]]})' for t in sorted(st['bins_read']))

    st['read_tags'] = read_tags

    def scan_bins(want=None):
        """수거함 앞(북쪽 벽에서 약 0.8 m)으로 가서 카메라로 AprilTag를 찍어 읽는다. want(태그)를 읽으면 멈춘다.
        → 읽은 태그 집합, 길이 막혀 못 가면 None"""
        done = lambda: (want in st['bins_read']) if want else len(st['bins_read']) == len(S['bins'])   # noqa: E731
        if done():
            return set(st['bins_read'])
        xs = [b['x'] for b in S['bins'].values()]
        lip = next(iter(S['bins'].values()))['y'] - .0965
        st['caption'] = '수거함 AprilTag 찍어 읽는 중'
        dlog('scan_bins_start', want=want, read=sorted(st['bins_read']))
        tgt = None
        for back in (.80, .70, .90, .60):
            p = (sum(xs) / len(xs), lip - back)
            if not occupancy()[cell(p)]:
                tgt = p
                break
        if tgt is None or not nav_to(tgt):
            dlog('scan_bins_blocked')
            return None
        face(math.pi / 2)
        if not any(i['state'] == 'held' for i in S['items']):      # 들고 있으면 손목 카메라가 가려 차체 카메라로 읽는다
            arm_go(HP, HPI, OPEN, 6)
        hold(1.)
        for dyaw in (.35, -.35, .6, -.6):
            if done():
                break
            face(math.pi / 2 + dyaw)
            hold(.8)
        face(math.pi / 2)
        dlog('scan_bins', read=sorted(st['bins_read']))
        return set(st['bins_read'])

    def sees(p, skip=None):
        """차체 카메라 시야(±31°, 2.6 m 안)에 있고 벽·수거함·상자에 가리지 않으면 True."""
        x, y, th = pose()
        cx, cy = x + .12 * math.cos(th), y + .12 * math.sin(th)
        dx, dy = p[0] - cx, p[1] - cy
        dd = math.hypot(dx, dy)
        if dd > 2.6 or dd < .15 or abs((math.atan2(dy, dx) - th + math.pi) % math.tau - math.pi) > .55:
            return False
        t = np.linspace(0., 1. - .06 / dd, max(2, int(dd / .01)))
        px, py = cx + dx * t, cy + dy * t
        return not any((rect_dist(px, py, *b) <= 0.).any() for k, b in enumerate(blockers) if k != skip)

    def visible(it):
        return sees(item_center(it))

    def detect():
        for it in S['items']:
            if it['name'] not in found and visible(it):
                found[it['name']] = round(timeline.get_current_time(), 1)
                p = item_pos(it)
                it['kxy'] = (float(item_center(it)[0]), float(item_center(it)[1]))
                dlog('found', item=it['kind'], xy_mm=[round((p[0] - ox) * 1000), round((p[1] - oy) * 1000)])
                st['note'] = '찾음: ' + ', '.join(KIND_KO[i['kind']] for i in S['items'] if i['name'] in found)
        nb = len(blockers) - len(S['obstacles'])
        for k, o in enumerate(S['obstacles']):
            if k not in st['seen_boxes'] and sees((o[0], o[1]), skip=nb + k):
                st['seen_boxes'].add(k)
                dlog('found_box', box=k, xy_mm=[round((o[0] - ox) * 1000), round((o[1] - oy) * 1000)])

    def scan(full=False, rate=.7):
        spin(rate, stop=lambda: not full and len(found) >= len(S['items']))

    VIEWPOINTS = ((1.10, .45), (.95, 1.10), (.45, 1.15), (1.35, 1.10), (.70, 1.70), (1.45, 1.60), (.35, .40))

    def explore(want=None):
        """못 찾은 쓰레기를 찾는다(제자리 둘러보기 → 관측 지점). want(종류 집합)가 있으면 그 종류를 다 찾으면 멈춘다.
        반환: (원하는 것을 다 찾았는지, 관측 지점을 끝까지 돌았는지)"""
        def done():
            got = {i['kind'] for i in S['items'] if i['name'] in found}
            return want <= got if want else len(found) == len(S['items'])
        if done():
            return True, False
        st['explore'] = detect
        try:
            st['caption'] = '쓰레기 찾는 중: 제자리에서 둘러보기'
            scan()
            for vx, vy in VIEWPOINTS:
                if done():
                    return True, False
                vp = (ox + vx, oy + vy)
                if occupancy()[cell(vp)]:
                    continue
                st['caption'] = f'쓰레기 찾는 중: 다음 관측 지점으로 이동 ({len(found)}/3)'
                nav_to(vp)
                st['caption'] = f'쓰레기 찾는 중: 둘러보기 ({len(found)}/3)'
                scan()
        finally:
            st['explore'] = None
        return done(), True

    stats = dict(calls=0, wait_s=0., look_again=0, retries=0, skips=0, invalid=0)
    sort_round = [0]

    def sort_items(kinds=None, test=None, instruction='Sort the three kinds of trash'):
        """찾은 바닥 쓰레기를 계획기 판단대로 집어 수거함에 넣는다.
        kinds(종류 집합)가 있으면 인식 후보에 그 재질이 있는 물체만 계획기에 보여 주고, 계획기가 다른 재질로 판단하면 넣지 않는다."""
        sort_round[0] += 1
        rng = np.random.default_rng((args.seed or 0) * 1000 + 17 + 7919 * (sort_round[0] - 1))
        cand = [it for it in S['items'] if it['name'] in found and it['state'] == 'floor']
        if kinds:
            cand = [it for it in cand if it['kind'] in kinds or PL.CONFUSE.get(it['kind']) in kinds]
        by_kind = {it['kind']: it for it in cand}
        real = getattr(args, 'real_sizes', False)
        percep = PL.Perception({k: (it['xy0'][0] * 1000, it['xy0'][1] * 1000) for k, it in by_kind.items()}, rng,
                               sizes={k: (it['dims'][0] * 1000, (it['dims'][1] + it['dims'][2]) * 500) for k, it in by_kind.items()}
                               if real else None,
                               lying={k: is_lying(it) for k, it in by_kind.items()} if real else None)
        id_item = {n: by_kind[v['kind']] for n, v in percep.items.items()}

        def scene(remaining, close_ids):
            sc = percep.scene(remaining, close_ids)
            for s in sc:
                p = item_pos(id_item[s['id']])
                s['slot'] = slot_of(p[0])
                s['position_mm'] = [round((p[0] - ox) * 1000), round((p[1] - oy) * 1000)]
            return sc

        remaining, close_ids, history, res = set(percep.items), set(), [], []
        tries_now, att_now = {}, {}                    # 이번 분리수거 안에서 물체별 pick 호출 수·실제 시도 수
        deferred = set()                               # 짧게(DEFER_TRIES번) 시도해 못 집은 물체: 다른 물체를 먼저 하고 나중에 다시
        t_start = timeline.get_current_time()
        def path_cost(n):
            """로봇 → 물체(0.3 m 고리) A* 길이 + 물체 → 수거함 앞 가운데까지 직선 거리"""
            c = item_center(id_item[n])
            occ = occupancy(skip=id_item[n]['name'])
            mask = (np.abs(np.hypot(X - c[0], Y - c[1]) - .30) <= .03) & ~occ
            _, d1 = astar(pose()[:2], mask, occ)
            bx = float(np.mean([b['x'] for b in S['bins'].values()]))      # 재질을 아직 모르므로 수거함 3개 앞 가운데까지
            by = next(iter(S['bins'].values()))['y']
            return d1 * RES + math.hypot(c[0] - bx, c[1] - (by - .55))

        for n_dec in range(16):
            if not remaining or timeline.get_current_time() - t_start > args.mission_max_s:
                break
            pool = (remaining - deferred) or remaining
            show = pool
            if not test and len(pool) > 1 and getattr(args, 'cost_order', True):
                costs = {n: path_cost(n) for n in pool}
                nxt = min(costs, key=costs.get)
                show = {nxt}
                dlog('cost_order', costs={percep.items[n]['kind']: round(v, 2) for n, v in costs.items()}, next=percep.items[nxt]['kind'])
            inp = PL.planner_input(instruction, scene(show, close_ids), history)
            if test:
                n = next((k for k in remaining if percep.items[k]['kind'] == test), None)
                if n is None:
                    break
                dec, lat = dict(action='pick_place', item_id=n, material=test, bin_tag={'can': 1, 'bottle': 2, 'carton': 3}[test]), 0.
            else:
                st['caption'] = '계획기 판단 중'
                dec, lat = decide(inp)
            stats['calls'] += 1
            stats['wait_s'] += lat
            act, n = dec.get('action'), dec.get('item_id')
            truth = {str(k): v['kind'] for k, v in percep.items.items()}
            dlog('plan_call', step=n_dec, input=inp, decision=dec, latency_s=lat, truth=truth, kinds=sorted(kinds) if kinds else None)
            mat = dec.get('material')
            st['note'] = (f"계획기({planner_name}, {lat:.2f} s): {act} 물체 {n}"
                          + (f" → {KIND_KO.get(mat, mat)}, 태그 {PLANNER_TAG.get(dec.get('bin_tag'), '-')}" if act in ('pick_place', 'retry') else ''))
            if act == 'finish':
                break
            if n not in remaining or act not in ('pick_place', 'look_again', 'retry', 'skip'):
                stats['invalid'] += 1
                history.append(dict(event='invalid_decision', detail=f'{act} {n}'))
                continue
            it = id_item[n]
            if act == 'look_again':
                stats['look_again'] += 1
                st['caption'] = f'물체 {n} 가까이 다시 보기'
                c = item_center(it)
                pts = ring_plan(c, it['name'])
                if pts:
                    follow(pts, lambda c=c, nm=it['name']: ring_plan(c, nm))
                    x, y, _ = pose()
                    face(math.atan2(c[1] - y, c[0] - x))
                hold(1.5)
                close_ids.add(n)
                history.append(dict(event='looked_again', item_id=n))
                continue
            if act == 'skip':
                stats['skips'] += 1
                remaining.discard(n)
                history.append(dict(event='skipped', item_id=n))
                # 누운 페트병을 건너뛰었으면 이유(수거함보다 길어 못 넣음)를 결과에 남긴다 — 두뇌가 이유를 지어내지 않게
                too_long = it['kind'] == 'bottle' and S['p3'] and is_lying(it)
                res.append(dict(kind=it['kind'], result='too_long' if too_long else 'skipped'))
                it['result'] = 'too_long' if too_long else 'skipped'
                continue
            if kinds and mat not in kinds:
                remaining.discard(n)
                history.append(dict(event='skipped', item_id=n))
                res.append(dict(kind=it['kind'], judged=mat, result='not_target'))
                dlog('not_target', item=it['kind'], judged=mat)
                continue
            if act == 'retry':
                stats['retries'] += 1
            if it['kind'] == 'bottle' and S['p3'] and is_lying(it):      # 누운 페트병은 수거함 깊이보다 길어 넣지 못함
                remaining.discard(n)
                history.append(dict(event='cannot_place', item_id=n, reason='lying bottle is longer than the bin is deep'))
                res.append(dict(kind=it['kind'], judged=mat, result='too_long'))
                it['result'] = 'too_long'                # 회차 요약(summary.json)에도 이유가 남게
                dlog('too_long', item=it['kind'])
                continue
            tag = PLANNER_TAG.get(dec.get('bin_tag')) or PLANNER_TAG[{'can': 1, 'bottle': 2, 'carton': 3}.get(mat, 1)]
            it['tries'] = it.get('tries', 0) + 1
            tries_now[n] = tries_now.get(n, 0) + 1
            short = n not in deferred and len(remaining) > 1
            pr = pick(it, max_tries=DEFER_TRIES if short else None)
            att_now[n] = att_now.get(n, 0) + pr.get('attempts', 1)
            dlog('pick', item=it['kind'], tries=it['tries'], **{k: v for k, v in pr.items() if k != 'dir'})
            if not pr['ok'] and short and pr.get('why') != 'lost':
                # 짧게 시도해 못 집음(다른 물체에 접근 경로가 막혔을 수 있음) → 다른 물체를 먼저 하고 나중에 다시
                deferred.add(n)
                history.append(dict(event='pick_deferred', item_id=n, why=pr.get('why')))
                dlog('pick_deferred', item=it['kind'], why=pr.get('why'), attempts=pr.get('attempts'))
                st['note'] = f"{KIND_KO[it['kind']]}는 나중에 다시(다른 쓰레기 먼저)"
                continue
            if not pr['ok']:
                # pick 안에서 이미 경로를 다시 계획해 3번 시도했다. 이 분리수거 안에서 한 번 더(다른 물체를 먼저 할 수 있게) 기회를 주고,
                # 그래도 안 되면 이유와 시도 횟수를 두뇌에 알린다(두뇌가 기다리거나 출발점을 바꿔 다시 시킬 수 있음).
                history.append(dict(event='pick_failed', item_id=n, tries=it['tries']))
                if tries_now[n] >= 1:                     # pick 안에서 이미 10번(스캔 포함) 시도
                    remaining.discard(n)
                    res.append(dict(kind=it['kind'], result=pr.get('why') or 'pick_failed', attempts=att_now[n]))
                continue
            if tag not in st['bins_read']:
                scan_bins(want=tag)
            pl = place(it, tag)
            hold(1.)
            if pl.get('why') == 'slipped':             # 옮기는 중 손에서 빠짐 → 바닥에 있으니 한 번 더 집게 남겨 둔다
                it['state'] = 'floor'
                c = item_center(it)
                it['kxy'] = (float(c[0]), float(c[1]))
                dlog('place', item=it['kind'], target_tag=tag, landed_tag=None, result='slipped', **pl)
                history.append(dict(event='slipped_while_carrying', item_id=n))
                st['note'] = f"{KIND_KO[it['kind']]}가 옮기는 중 손에서 빠짐 → 다시 집기"
                if tries_now[n] >= 2:
                    remaining.discard(n)
                    res.append(dict(kind=it['kind'], judged=mat, result='slipped', target_tag=tag, attempts=att_now.get(n, 1)))
                continue
            got = where(it)
            it['state'] = 'bin' if got else ('held' if not pl['ok'] else 'floor')
            it['result'] = 'place_failed' if not pl['ok'] else ('correct' if got is not None and S['bins'][got]['kind'] == it['kind']
                            else ('wrong_bin' if got is not None else 'dropped'))
            dlog('place', item=it['kind'], target_tag=tag, landed_tag=got, result=it['result'], **pl)
            st['caption'] = f"{KIND_KO[it['kind']]}: " + {'correct': '맞는 수거함에 들어감', 'wrong_bin': '다른 수거함에 들어감',
                                                         'dropped': '수거함 밖으로 떨어짐', 'place_failed': '수거함까지 못 감'}[it['result']]
            res.append(dict(kind=it['kind'], judged=mat, result=it['result'], target_tag=tag, landed_tag=got, attempts=att_now.get(n, 1)))
            hold(1.5)
            remaining.discard(n)
            history.append(dict(event='placed', item_id=n, bin_tag=dec.get('bin_tag'), dropped_before_bin=it['result'] == 'dropped'))
            if test:
                break
        return res

    if getattr(args, 'dyn_test', False):
        # 1) 상자가 단단한지: 로봇 정면 0.55 m에 넓은 면이 보이게 세우고 그냥 직진한다.
        # 2) 돌아가는지: 상자 너머 0.5 m 지점으로 nav_to, 그동안 로봇 중심과 상자 사이 최소 거리를 잰다.
        args.dyn_p = 0.
        for _ in range(30):
            arm_go(HP, HPI, OPEN, 1)
        x, y, th = pose()
        rect = (x + .55 * math.cos(th), y + .55 * math.sin(th), th, DYN_SIZE[0] / 2, DYN_SIZE[1] / 2)
        dyn_put(rect)
        DYN.update(present=True, rect=rect, t_vanish=1e9)
        hold(1.)
        st['caption'] = '충돌 시험: 상자 쪽으로 그냥 직진'
        b0 = dyn_rp.get_world_poses()[0].numpy()[0].astype(float)
        t = timeline.get_current_time()
        while timeline.get_current_time() - t < 6.:
            drive(.15, 0.)
            step()
        drive(0., 0.)
        hold(1.)
        x1, y1, _ = pose()
        b1 = dyn_rp.get_world_poses()[0].numpy()[0].astype(float)
        r1 = dict(advanced_m=round(math.hypot(x1 - x, y1 - y), 3), center_to_box_face_m=round(float(rect_dist(x1, y1, *rect)), 3),
                  box_moved_m=round(float(np.linalg.norm(b1 - b0)), 4))
        dlog('dyn_test_collision', **r1)
        st['caption'] = '우회 시험: 가는 길 위에 상자가 갑자기 나타남'
        dyn_put(None)
        DYN.update(present=False, rect=None, known=False, krect=None)
        map_rev[0] += 1
        backoff(.35)
        # 관측 지점들 가운데, 가는 길 0.6~1.6 m 앞에 상자를 세워도 돌아갈 길이 남는 곳을 고른다
        rect, goal, pts0 = None, None, None
        for vx, vy in sorted(VIEWPOINTS, key=lambda v: -math.hypot(ox + v[0] - pose()[0], oy + v[1] - pose()[1])):
            g = (ox + vx, oy + vy)
            pg = plan_to(g)
            if not pg:
                continue
            poly = [pose()[:2]] + list(pg)
            cand, acc = [], 0.
            for a, b in zip(poly, poly[1:]):
                seg = math.hypot(b[0] - a[0], b[1] - a[1])
                for t in np.linspace(0., 1., max(2, int(seg / .05) + 1)):
                    d = acc + t * seg
                    if .6 <= d <= 1.6:
                        cand.append(((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), math.atan2(b[1] - a[1], b[0] - a[0])))
                acc += seg
            n_none = 0
            for (cx, cy), hd in cand:
                r = (cx, cy, hd, DYN_SIZE[0] / 2, DYN_SIZE[1] / 2)
                DYN.update(known=True, krect=r)
                alt = plan_to(g)
                DYN.update(known=False, krect=None)
                if alt is not None:
                    rect, goal, pts0 = r, g, pg
                    break
                n_none += 1
            dlog('dyn_test_goal', goal_mm=[round((g[0] - ox) * 1000), round((g[1] - oy) * 1000)], path_pts=len(pg), cand=len(cand),
                 alt_none=n_none, path_len=round(acc, 2))
            if rect is not None:
                break
        if goal is None:
            goal = (ox + 1.10, oy + .45)
            pts0 = plan_to(goal)
        mind, placed = [9.], [False]
        t_go = timeline.get_current_time()

        def hook():
            if rect is None:
                return
            if not placed[0] and timeline.get_current_time() - t_go > 1.0:
                dyn_put(rect)
                DYN.update(present=True, rect=rect, t_vanish=1e9)
                placed[0] = True
                dlog('dyn_test_place', xy_mm=[round((rect[0] - ox) * 1000), round((rect[1] - oy) * 1000)])
            if placed[0]:
                px, py, _ = pose()
                mind[0] = min(mind[0], float(rect_dist(px, py, *rect)))
        st['explore'] = hook
        ok = follow(pts0, lambda: plan_to(goal)) if pts0 else False
        st['explore'] = None
        x2, y2, _ = pose()
        n_rep = sum(1 for r_ in log if r_['kind'] == 'nav_replan')
        r2 = dict(spot_found=rect is not None, reached=bool(ok), goal_err_m=round(math.hypot(x2 - goal[0], y2 - goal[1]), 3),
                  min_center_to_box_m=round(mind[0], 3), replans=n_rep, known=DYN['known'])
        dlog('dyn_test_detour', **r2)
        print('[mission] DYNTEST', json.dumps(dict(collision=r1, detour=r2)), flush=True)
        return

    if getattr(args, 'chat', False):
        import arena_chat
        try:
            arena_chat.serve(app, timeline, args, out, SimpleNamespace(**locals()))
        finally:
            if client:
                client.close()
        return

    for _ in range(30):
        arm_go(HP, HPI, OPEN, 1)
    if getattr(args, 'dyn_mode', 'random') == 'mission':
        dyn_arm()
        DYN['t_ready'] = timeline.get_current_time() + 2.
    st['caption'] = f'명령: 「{args.command}」'
    st['note'] = '쓰레기 3종(캔·페트병·종이팩)을 찾아 맞는 수거함에 넣습니다'
    hold(2.5)
    st['note'] = ''
    explore()
    st['caption'] = f'찾기 끝: {len(found)}/3'
    hold(1.5)
    dlog('search_done', found={i['kind']: found.get(i['name']) for i in S['items']})
    dlog('episode_start', command=args.command, layout=S['layout'] and dict(
             items={k: list(v) for k, v in S['layout']['items'].items()}, obstacles=[list(o) for o in S['layout']['obstacles']]), seed=args.seed, planner=planner_name,
         items=[dict(name=it['name'], kind=it['kind'], xy=it['xy0']) for it in S['items']],
         bins={t: dict(name=b['name'], kind=b['kind']) for t, b in S['bins'].items()})
    test = args.mission_test
    sort_items(test=test)
    st['caption'] = '회차 끝'
    hold(2.)
    res = [dict(kind=it['kind'], result=it.get('result') or ('not_done' if it['name'] in found else 'not_found'),
                tries=it.get('tries', 0), found_t=found.get(it['name']), wall_cost=it.get('wall_cost'))
           for it in S['items']]
    summary = dict(seed=args.seed, command=args.command, planner=planner_name, test=test, results=res, layout=S['layout'],
                   correct=sum(r['result'] == 'correct' for r in res), planner_stats=stats,
                   sim_s=round(timeline.get_current_time(), 1), wall_s=round(time.monotonic() - t0w, 1),
                   frames=st['nframe'], fps_sim=round(60. / args.mission_every, 1),
                   arm_policy=ARM['policy'], vla=ARM['vla'].stats() if ARM['vla'] else None)
    if ARM['vla']:
        ARM['vla'].close()
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    print('[mission] RESULT', json.dumps(summary, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)), flush=True)
    if client:
        client.close()
