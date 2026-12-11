"""종이팩 집기 최적화(Isaac Sim, 방 N개 한 프로세스, ROS 없음).

미션 노드(brain_mission_node)의 IK 집기와 같은 순서·같은 식으로 집는다:
  측정 자세(lk) → 사전 자세 qp(손 방향으로 back m 뒤) → 내려가기 qg → 쥐기 → 들기(qp) → 들고 있기
값을 바꿔 가며 빠르게 확실히 잡는 조합을 찾는다(교차 엔트로피 탐색).
  점수: 성공 1 + (기준 시간 - 걸린 시간)/기준 시간, 못 잡음 -1, 들다 놓침 -1
  걸린 시간 = 측정 자세에서 출발해 들기를 마칠 때까지(관절 정착 대기 포함). 들고 있기 1 s는 판정에만 쓴다.
물체 위치는 정답 위치에 측정 잡음(가로·세로 6 mm, 윗면 4 mm)을 더해서 준다.
로봇 모델·관절 구동·손가락 마찰은 트윈(run_isaac_arena.py)과 같다.

  ~/pa-course/IsaacLab-6.1/.venv/bin/python sim/grasp_opt/grasp_bench.py OUT --envs 16 --episodes 300
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('out', type=Path)
p.add_argument('--envs', type=int, default=16)
p.add_argument('--episodes', type=int, default=300)
p.add_argument('--validate', type=int, default=76, help='마지막 확인 회수(최적 값과 기준 값). 나머지가 탐색')
p.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
p.add_argument('--seed', type=int, default=7)
p.add_argument('--gui', action='store_true')
p.add_argument('--record', type=Path, default=None, help='영상 모드: 방 4개(찾은 값/기준 x 누운/선 팩)를 mp4로')
p.add_argument('--params-json', type=Path, default=None, help='영상 모드의 찾은 값(summary.json의 best_params)')
p.add_argument('--record-rounds', type=int, default=3)
args = p.parse_args()

from isaacsim import SimulationApp  # noqa: E402

if args.record:
    args.envs = 4
app = SimulationApp({'headless': not args.gui, 'width': 1280, 'height': 960})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

carb.settings.get_settings().set('/app/runLoops/main/rateLimitEnabled', False)

# ------------------------------------------------------------------ 미션 노드와 같은 IK(arm_ik.cpp)
J1X, J1Y, SH_Z = -0.080, 0.0, 0.1675
UP_F, UP_U, FORE, TOOL = 0.024, 0.128, 0.124, 0.126
L1 = math.hypot(UP_F, UP_U)
UP_EL = math.atan2(UP_U, UP_F)
LIM = [(-3.1032, 3.0986), (-2.0985, 1.5064), (-1.5324, 1.5064), (-1.1965, 1.9313)]
K_LOOK = [0.0, -0.7197, 0.6073, 0.8019]
GRIP_OPEN, GRIP_CLOSED, GRIP_EMPTY = 0.019, -0.0084, -0.003


def ik(px, py, pz, pitch):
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


def margin(q):
    return min(min(v - lo, hi - v) for v, (lo, hi) in zip(q, LIM))


# ------------------------------------------------------------------ 탐색할 값(기준 = 지금 미션 노드)
SPACE = {  # 이름: (하한, 상한, 기준)
    't_pre': (0.35, 2.0, 1.5),     # lk → 사전 자세 [s]
    't_desc': (0.25, 2.0, 1.5),    # 사전 자세 → 집기 자세
    't_close': (0.15, 1.5, 1.5),   # 그리퍼 닫기(미션 gripper_close_s)
    't_lift': (0.25, 2.0, 1.5),    # 들기(집기 → 사전 자세)
    'back': (0.03, 0.10, 0.07),    # 사전 자세 후퇴 거리 [m]
    'pitch_lying': (1.0, 1.45, 1.45),
    'pitch_stand': (0.6, 1.2, 0.6),
    'frac_lying': (0.45, 0.85, 0.65),
    'frac_stand': (0.35, 0.75, 0.55),
}
NAMES = list(SPACE)
LO = np.array([SPACE[k][0] for k in NAMES])
HI = np.array([SPACE[k][1] for k in NAMES])
BASE = np.array([SPACE[k][2] for k in NAMES])
SETTLE_TOL, SETTLE_MAX = 0.03, 0.6   # 미션 arm_settle_tol_rad, 도착 대기 상한 [s]
HOLD_S, LIFT_OK, CARRY_UP, CARRY_S = 1.0, 0.08, 0.12, 1.0   # 운반: 12 cm 위로 1 s(시간 제외), 8 cm 이상 들려 있어야 성공


def plan(obj, prm):
    """미션 plan_grasp와 같은 식. 손 기울기는 탐색값을 먼저, 안 되면 미션 후보 순서."""
    h = obj['top']
    lying = h < 0.075
    if lying:
        gz = min(max(h * prm['frac_lying'], 0.02), max(0.02, h - 0.01))
        pitches = [prm['pitch_lying'], 1.45, 1.3, 1.15, 1.0]
    else:
        gz = min(max(h * prm['frac_stand'], 0.04), 0.09)
        pitches = [prm['pitch_stand'], 0.6, 0.8, 0.9, 1.0, 1.1, 1.2]
    th = math.atan2(obj['cy'], obj['cx'] + 0.080)
    for pt in pitches:
        b = prm['back']
        qg = ik(obj['cx'], obj['cy'], gz, pt)
        qp = ik(obj['cx'] - b * math.cos(pt) * math.cos(th), obj['cy'] - b * math.cos(pt) * math.sin(th),
                gz + b * math.sin(pt), pt)
        if qg and qp and margin(qg) > 0.05 and margin(qp) > 0.05:
            qc = None   # 운반 자세: 손 기울기는 따로(위로 12 cm면 1.45 rad로는 안 닿는다)
            for pc in (pt, 1.2, 1.0, 0.8, 0.6):
                qc = ik(obj['cx'] - 0.02 * math.cos(th), obj['cy'] - 0.02 * math.sin(th), gz + CARRY_UP, pc)
                if qc is not None and margin(qc) > 0.02:
                    break
                qc = None
            if qc is None:
                continue
            return {'qg': qg, 'qp': qp, 'qc': qc, 'pitch': pt, 'gz': gz, 'lying': lying}
    return None


def quintic(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


# ------------------------------------------------------------------ 장면
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
scene = UsdPhysics.Scene.Define(stage, '/World/physicsScene')
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
px.CreateTimeStepsPerSecondAttr(120)
px.CreateSolverTypeAttr('TGS')
UsdLux.DistantLight.Define(stage, '/World/Sun').CreateIntensityAttr(2000)


def contact_mat(name, friction, combine):
    mat = UsdShade.Material.Define(stage, f'/World/PhysicsMaterials/{name}')
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction)
    pm.CreateDynamicFrictionAttr(friction)
    pm.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return mat


floor_mat = contact_mat('floor', 0.6, 'average')
ground = UsdGeom.Cube.Define(stage, '/World/Ground')
ground.CreateSizeAttr(1.0)
UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(200, 200, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(floor_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

tire = contact_mat('tire', 1.0, 'max')
caster = contact_mat('caster', 0.0, 'min')
finger = contact_mat('finger_rubber', 1.4, 'max')


def bind_robot(rprim):
    """트윈 bind_robot_contacts와 같은 마찰·관절 구동."""
    prims = list(Usd.PrimRange(rprim))
    base = next(q for q in prims if q.HasAPI(UsdPhysics.RigidBodyAPI) and q.GetName() == 'base_footprint')
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    for q in prims:
        if not q.HasAPI(UsdPhysics.CollisionAPI):
            continue
        par = q.GetParent()
        if par.GetName().startswith('wheel_'):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(tire, UsdShade.Tokens.weakerThanDescendants, 'physics')
        elif par.GetName() in ('gripper_left_link', 'gripper_right_link'):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(finger, UsdShade.Tokens.weakerThanDescendants, 'physics')
        elif par.GetPath() == base.GetPath():
            if bounds.ComputeLocalBound(q).ComputeAlignedRange().GetMin()[2] < 0.012:
                UsdShade.MaterialBindingAPI.Apply(q).Bind(caster, UsdShade.Tokens.weakerThanDescendants, 'physics')
    UsdPhysics.MassAPI.Apply(base).CreateCenterOfMassAttr(Gf.Vec3f(-0.064, 0.0, 0.057))
    for jp in prims:
        if jp.IsA(UsdPhysics.RevoluteJoint) and jp.GetName() in ('joint1', 'joint2', 'joint3', 'joint4'):
            d = UsdPhysics.DriveAPI.Apply(jp, 'angular')
            d.CreateStiffnessAttr(25.0)
            d.CreateDampingAttr(1.5)
        elif jp.IsA(UsdPhysics.PrismaticJoint) and jp.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
            d = UsdPhysics.DriveAPI.Apply(jp, 'linear')
            d.CreateStiffnessAttr(1200.0)
            d.CreateDampingAttr(12.0)
    return str(next(q for q in prims if q.HasAPI(UsdPhysics.ArticulationRootAPI)).GetPath())


N = args.envs
SPACING = 1.5
origins = [((i % 4) * SPACING, (i // 4) * SPACING) for i in range(N)]
roots, packs = [], []
for i, (ox, oy) in enumerate(origins):
    r = stage.DefinePrim(f'/World/Env_{i}/Robot', 'Xform')
    r.GetReferences().AddReference(str(args.robot_usd.resolve()))
    UsdGeom.Xformable(r).AddTranslateOp().Set(Gf.Vec3d(ox, oy, 0.002))
    roots.append(bind_robot(r))
    # 팔 집기만 보는 시험: 차체를 바닥에 고정(바퀴 자유·캐스터 마찰 0이라 팔 반작용에 차체가 밀리고 돈다)
    fj = UsdPhysics.FixedJoint.Define(stage, f'/World/Env_{i}/Anchor')
    fj.CreateBody1Rel().SetTargets([Sdf.Path(roots[-1])])
    fj.CreateLocalPos0Attr(Gf.Vec3f(ox, oy, 0.002))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    k = stage.DefinePrim(f'/World/Env_{i}/Pack', 'Xform')
    k.GetReferences().AddReference(str((SIM_DIR / 'models/props/paper_pack.usda').resolve()))
    vs = k.GetVariantSets()
    if vs.HasVariantSet('deform'):
        vs.GetVariantSet('deform').SetVariantSelection('clean')
    UsdGeom.Xformable(k).AddTranslateOp().Set(Gf.Vec3d(ox + 0.6, oy + 0.6, 0.1))
    packs.append(str(k.GetPath()))

# 종이팩 크기(로컬 경계 상자): 섬 높이 H, 바닥 단면 A x B
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeUntransformedBound(
    stage.GetPrimAtPath(packs[0])).ComputeAlignedRange()  # 아래 UntransformedBound로 대체
PMIN, PMAX = np.array(bb.GetMin()), np.array(bb.GetMax())
DIM = PMAX - PMIN
print(f'[bench] paper_pack local bounds {PMIN.round(4)} .. {PMAX.round(4)} size {DIM.round(4)}', flush=True)

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(10):
    app.update()
body = Articulation(roots)
packv = RigidPrim(packs)
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
CTRL = ARM + GRIP
print(f'[bench] {N} envs, dofs {names}', flush=True)


def sim_t():
    return tl.get_current_time()


FRAME_CB = None
LIVE = {}


def step():
    app.update()
    if FRAME_CB:
        FRAME_CB()


def quat_wxyz(rot: Gf.Rotation):
    q = rot.GetQuat()
    return [q.GetReal(), *q.GetImaginary()]


rng = np.random.default_rng(args.seed)


def sample_pose():
    """로봇 base_link 기준 물체 중심과 자세. 누운 팩은 긴 축이 팔 방향과 25° 안(미션 어프로치가 맞춰 줌)."""
    lying = bool(rng.random() < 0.5)
    # 미션 어프로치가 물체를 집기 자리(grasp_x_m 0.22)에 맞춘다. 누운 팩은 0.245 m 넘으면 낮은 높이에 팔이 안 닿는다
    cx = rng.uniform(0.17, 0.235) if lying else rng.uniform(0.19, 0.25)
    cy = rng.uniform(-0.05, 0.05)
    arm_dir = math.atan2(cy, cx + 0.080)
    yaw = arm_dir + math.radians(rng.uniform(-25, 25)) if lying else rng.uniform(-math.pi, math.pi)
    return cx, cy, lying, yaw


def place_packs(poses, idx):
    """poses[i] = (cx, cy, lying, yaw) → 월드 자세. 로봇 루트(base_footprint) 기준."""
    rpos, rquat = body.get_world_poses()
    rpos, rquat = rpos.numpy(), rquat.numpy()
    P, Q = [], []
    for i in idx:
        cx, cy, lying, yaw = poses[i]
        w, x, y, z = rquat[i]
        ryaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        # base_link 기준 (cx, cy) → 월드
        wx = rpos[i][0] + cx * math.cos(ryaw) - cy * math.sin(ryaw)
        wy = rpos[i][1] + cx * math.sin(ryaw) + cy * math.cos(ryaw)
        c_loc = 0.5 * (PMIN + PMAX)
        if lying:  # 로컬 z(긴 축)를 눕혀 월드 yaw 방향으로
            rot = Gf.Rotation(Gf.Vec3d(0, 1, 0), 90.0) * Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(ryaw + yaw))
            half = 0.5 * DIM[0]
        else:
            rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(ryaw + yaw))
            half = 0.5 * DIM[2]
        m = Gf.Matrix4d(1.0).SetRotate(rot)
        cw = m.Transform(Gf.Vec3d(*c_loc))
        P.append([wx - cw[0], wy - cw[1], half + 0.003 - cw[2]])
        Q.append(quat_wxyz(rot))
    packv.set_world_poses(positions=np.array(P), orientations=np.array(Q), indices=list(idx))
    packv.set_velocities(linear_velocities=np.zeros((len(idx), 3)), angular_velocities=np.zeros((len(idx), 3)),
                         indices=list(idx))


def pack_state():
    pos, _ = packv.get_world_poses()
    return pos.numpy()


EE_PATHS = []
for r in roots:
    base = r.rsplit('/', 1)[0] if not r.endswith('Robot') else r
    for q in Usd.PrimRange(stage.GetPrimAtPath('/'.join(r.split('/')[:3]))):
        if q.GetName() in ('gripper_left_link', 'gripper_right_link'):
            EE_PATHS.append(str(q.GetPath()))
print(f'[bench] roots {roots[:1]} ee {EE_PATHS[:1]}', flush=True)
DEBUG = []


FORCED_POSES = None


def run_round(params: list[dict], idx: list[int]):
    """idx 방에서 한 번씩 집기. params[i]: 방 idx[i]의 값. 결과 목록."""
    n = len(idx)
    poses = FORCED_POSES if FORCED_POSES else {i: sample_pose() for i in idx}
    # 준비: 팔 lk, 그리퍼 열림, 팩 놓고 1 s 안정(시간 제외)
    tgt = np.tile(np.array(K_LOOK + [GRIP_OPEN, GRIP_OPEN]), (N, 1))
    body.set_dof_positions(tgt[idx], indices=idx, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((n, 6)), indices=idx, dof_indices=CTRL)
    body.set_dof_position_targets(tgt[idx], indices=idx, dof_indices=CTRL)
    place_packs(poses, idx)
    t0 = sim_t()
    while sim_t() - t0 < 1.0:
        step()
    z0 = pack_state()[:, 2].copy()
    rpos = body.get_world_poses()[0].numpy()

    # 측정(정답 + 잡음) → 계획
    st = {}
    for k, i in enumerate(idx):
        cx, cy, lying, yaw = poses[i]
        top = DIM[0] if lying else DIM[2]
        obj = {'cx': cx + rng.normal(0, 0.006), 'cy': cy + rng.normal(0, 0.006), 'top': top + rng.normal(0, 0.004)}
        pl = plan(obj, params[k])
        st[i] = {'prm': params[k], 'plan': pl, 'phase': 'pre' if pl else 'fail', 'pose': poses[i],
                 'q_from': list(K_LOOK), 'grip': GRIP_OPEN, 't_phase': sim_t(), 'lifted_max': 0.0,
                 'done_t': None, 'why': None if pl else 'no IK'}
    seq = [('pre', 'qp', 't_pre'), ('desc', 'qg', 't_desc'), ('close', None, 't_close'), ('lift', 'qp', 't_lift'),
           ('carry', 'qc', None)]
    order = [s[0] for s in seq] + ['hold', 'end']
    t_start = sim_t()
    LIVE.clear()
    LIVE.update({'st': st, 't_start': t_start})
    while any(s['phase'] not in ('end', 'fail') for s in st.values()):
        now = sim_t()
        q_now = body.get_dof_positions().numpy()
        pz = pack_state()[:, 2]
        T = np.zeros((n, 6))
        for k, i in enumerate(idx):
            s = st[i]
            s['lifted_max'] = max(s['lifted_max'], pz[i] - z0[i])
            ph = s['phase']
            if ph in ('end', 'fail'):
                q = s['q_from'] if ph == 'end' else K_LOOK
                T[k] = q + [s['grip']] * 2
                continue
            el = now - s['t_phase']
            if ph == 'hold':
                q = s['plan']['qc']
                T[k] = q + [GRIP_CLOSED] * 2
                if el >= HOLD_S:
                    s['phase'] = 'end'
                    s['q_from'] = q
                    s['grip'] = GRIP_CLOSED
                continue
            name, key, tkey = next(x for x in seq if x[0] == ph)
            dur = s['prm'][tkey] if tkey else CARRY_S
            if key is None:  # 쥐기: 그리퍼만
                g = GRIP_OPEN + (GRIP_CLOSED - GRIP_OPEN) * quintic(el / dur)
                q = s['plan']['qg']
                T[k] = q + [g, g]
                if el >= dur:
                    s['grip'] = GRIP_CLOSED
                    s['phase'], s['t_phase'], s['q_from'] = 'lift', now, q
                continue
            qa, qb = np.array(s['q_from']), np.array(s['plan'][key])
            q = (qa + (qb - qa) * quintic(el / dur)).tolist()
            gv = s['grip']
            T[k] = q + [gv, gv]
            # 도착: 궤적 끝 + 정착(오차 tol 안, 최대 SETTLE_MAX)
            err = np.max(np.abs(q_now[i][ARM] - qb))
            if el >= dur and (err < SETTLE_TOL or el >= dur + SETTLE_MAX):
                nxt = order[order.index(ph) + 1]
                if ph == 'desc' and EE_PATHS:
                    ee = 0.5 * (RigidPrim(EE_PATHS[2 * i]).get_world_poses()[0].numpy()[0] + RigidPrim(EE_PATHS[2 * i + 1]).get_world_poses()[0].numpy()[0])
                    pk = pack_state()[i]
                    rp = body.get_world_poses()[0].numpy()[i]
                    DEBUG.append({'env': i, 'ee': ee.round(4).tolist(), 'pack': pk.round(4).tolist(), 'root': rp.round(4).tolist(),
                                  'q': q_now[i][ARM].round(3).tolist(), 'qg': [round(v, 3) for v in qb], 'pose': s['pose']})
                    print('[bench] DBG ' + json.dumps(DEBUG[-1]), flush=True)
                if ph == 'lift':
                    s['done_t'] = now - t_start
                s['phase'], s['t_phase'], s['q_from'] = nxt, now, list(qb)
        body.set_dof_position_targets(T, indices=idx, dof_indices=CTRL)
        step()
        if sim_t() - t_start > 15.0:
            for s in st.values():
                if s['phase'] not in ('end', 'fail'):
                    s['phase'], s['why'] = 'fail', 'timeout'
            break
    # 판정
    pz = pack_state()[:, 2]
    qf = body.get_dof_positions().numpy()
    out = []
    for k, i in enumerate(idx):
        s = st[i]
        rise = float(pz[i] - z0[i])
        grip = float(qf[i][GRIP[0]])
        if s['plan'] is None:
            res, score = 'no_plan', -1.0
        elif rise >= LIFT_OK and grip > GRIP_EMPTY:
            res = 'success'
            score = 1.0 + (BASE_T - s['done_t']) / BASE_T
        elif s['lifted_max'] >= LIFT_OK:
            res, score = 'drop', -1.0
        else:
            res, score = 'miss', -1.0
        cx, cy, lying, yaw = s['pose']
        out.append({'env': i, 'result': res, 'score': round(score, 4), 'time_s': s['done_t'], 'rise_m': round(rise, 4),
                    'grip_m': round(grip, 4), 'lifted_max_m': round(float(s['lifted_max']), 4),
                    'pose': {'cx': round(cx, 4), 'cy': round(cy, 4), 'lying': lying, 'yaw_deg': round(math.degrees(yaw), 1)},
                    'pitch': s['plan']['pitch'] if s['plan'] else None,
                    'params': {kk: round(float(v), 4) for kk, v in s['prm'].items()}})
    return out


def vec2prm(v):
    return {k: float(x) for k, x in zip(NAMES, v)}


# 기준 시간: 기준 값의 명령 시간 합(정착 대기 제외)
BASE_T = BASE[NAMES.index('t_pre')] + BASE[NAMES.index('t_desc')] + BASE[NAMES.index('t_close')] + BASE[NAMES.index('t_lift')]

if args.record:
    import omni.replicator.core as rep
    import subprocess
    from PIL import Image, ImageDraw, ImageFont
    best_p = json.loads(args.params_json.read_text())['best_params']
    W, H = 640, 400
    anns = []
    for i, (ox, oy) in enumerate(origins):
        cp = f'/World/Cam_{i}'
        cam = UsdGeom.Camera.Define(stage, cp)
        cam.CreateFocalLengthAttr(16.0)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * H / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
        eye, tgt = Gf.Vec3d(ox + 0.30, oy - 0.48, 0.30), Gf.Vec3d(ox + 0.17, oy, 0.06)
        m = Gf.Matrix4d(1.0).SetLookAt(eye, tgt, Gf.Vec3d(0, 0, 1)).GetInverse()
        UsdGeom.Xformable(cam).AddTransformOp().Set(m)
        prod = rep.create.render_product(cp, (W, H))
        a = rep.AnnotatorRegistry.get_annotator('rgb')
        a.attach(prod)
        anns.append(a)
    for _ in range(20):
        app.update()
    fdir = args.record.parent / (args.record.stem + '_frames')
    fdir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 22)
    small = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 18)
    PH_KO = {'pre': '사전 자세로', 'desc': '내려가기', 'close': '쥐기', 'lift': '들기', 'carry': '운반(시간 제외)',
             'hold': '들고 있기', 'end': '끝', 'fail': '계획 실패'}
    TAGS = ['찾은 값 · 누운 팩', '찾은 값 · 선 팩', '지금 미션 값 · 누운 팩', '지금 미션 값 · 선 팩']
    fr = {'n': 0, 'next': 0.0, 'banner': None}

    def tile(extra=None):
        im = Image.new('RGB', (2 * W, 2 * H))
        for i, a in enumerate(anns):
            d = a.get_data()
            if d is None or not getattr(d, 'size', 0):
                continue
            t = Image.fromarray(np.asarray(d[:, :, :3], dtype=np.uint8))
            dr = ImageDraw.Draw(t)
            dr.rectangle([0, 0, W, 34], fill=(0, 0, 0))
            dr.text((10, 6), TAGS[i], font=font, fill=(255, 255, 255) if i < 2 else (255, 210, 120))
            s_ = LIVE.get('st', {}).get(i)
            if s_ is not None:
                el = (s_['done_t'] if s_['done_t'] is not None else sim_t() - LIVE['t_start'])
                dr.text((10, H - 30), f"{PH_KO.get(s_['phase'], s_['phase'])}   집기 시간 {el:4.2f} s", font=small, fill=(255, 255, 0))
            if extra:
                col = (80, 255, 80) if extra[i].startswith('성공') else (255, 90, 90)
                dr.rectangle([0, H // 2 - 24, W, H // 2 + 24], fill=(0, 0, 0))
                dr.text((20, H // 2 - 14), extra[i], font=font, fill=col)
            im.paste(t, ((i % 2) * W, (i // 2) * H))
        return im

    def grab():
        if sim_t() + 1e-6 < fr['next']:
            return
        fr['next'] = sim_t() + 1.0 / 30
        tile().save(fdir / f'{fr["n"]:05d}.png')
        fr['n'] += 1

    FRAME_CB = grab
    for rr in range(args.record_rounds):
        L, S = sample_pose(), sample_pose()
        while not L[2]:
            L = sample_pose()
        while S[2]:
            S = sample_pose()
        FORCED_POSES = {0: L, 1: S, 2: L, 3: S}
        fr['next'] = sim_t()
        res = run_round([best_p, best_p, vec2prm(BASE), vec2prm(BASE)], [0, 1, 2, 3])
        KO = {'success': '성공', 'miss': '못 잡음', 'drop': '놓침', 'no_plan': '계획 실패'}
        extra = [f"{KO[r['result']]}  " + (f"{r['time_s']:.2f} s" if r['result'] == 'success' else '') for r in res]
        last = tile(extra)
        for _ in range(45):
            last.save(fdir / f'{fr["n"]:05d}.png')
            fr['n'] += 1
        print('[bench] REC round', rr, [(r['result'], r['time_s']) for r in res], flush=True)
    FRAME_CB = None
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fdir / '%05d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(args.record)], check=True)
    print(f'[bench] video {args.record} ({fr["n"]} frames)', flush=True)
    app.close()
    raise SystemExit(0)
args.out.mkdir(parents=True, exist_ok=True)
log = (args.out / 'episodes.jsonl').open('a')
n_search = max(0, args.episodes - args.validate)
mu = BASE.copy()
sd = (HI - LO) / 3.0
all_eps = []
rnd = 0
t_wall = time.time()
done = 0
while done < n_search:
    m = min(N, n_search - done)
    cands = np.clip(rng.normal(mu, sd, size=(m, len(NAMES))), LO, HI)
    if rnd == 0:
        cands[0] = BASE
    res = run_round([vec2prm(c) for c in cands], list(range(m)))
    for r, c in zip(res, cands):
        r.update({'round': rnd, 'stage': 'search'})
        log.write(json.dumps(r, ensure_ascii=False) + '\n')
        all_eps.append((r['score'], c))
    log.flush()
    done += m
    # 교차 엔트로피: 지금까지 전체에서 상위 20%(최소 4개)로 평균·분산 갱신(분산 하한으로 탐색 유지)
    ranked = sorted(all_eps, key=lambda x: -x[0])
    elite = np.array([c for _, c in ranked[:max(4, len(ranked) // 5)]])
    mu = 0.7 * elite.mean(0) + 0.3 * mu
    sd = np.maximum(0.7 * elite.std(0) + 0.3 * sd, (HI - LO) * 0.04)
    ok = sum(1 for r in res if r['result'] == 'success')
    ts = [r['time_s'] for r in res if r['result'] == 'success']
    print(f'[bench] round {rnd}: {ok}/{m} success, mean t {np.mean(ts) if ts else float("nan"):.2f}s, '
          f'best so far {ranked[0][0]:.3f}, mu {dict(zip(NAMES, mu.round(3)))}  ({time.time() - t_wall:.0f}s)', flush=True)
    rnd += 1

# 확인: 최종 평균값(mu) vs 기준값, 같은 방식으로 섞어서
best = np.clip(mu, LO, HI)
n_val = args.episodes - done
n_base = n_val // 4
val = [('best', best)] * (n_val - n_base) + [('base', BASE)] * n_base
rng.shuffle(val)
summary = {'best': {}, 'base': {}}
for s0 in range(0, len(val), N):
    chunk = val[s0:s0 + N]
    res = run_round([vec2prm(c) for _, c in chunk], list(range(len(chunk))))
    for r, (tag, _) in zip(res, chunk):
        r.update({'round': rnd, 'stage': 'validate', 'arm': tag})
        log.write(json.dumps(r, ensure_ascii=False) + '\n')
        summary[tag].setdefault('eps', []).append(r)
    log.flush()
    rnd += 1
for tag in ('best', 'base'):
    eps = summary[tag].pop('eps', [])
    for kind in ('all', 'lying', 'standing'):
        sel = [e for e in eps if kind == 'all' or (e['pose']['lying'] == (kind == 'lying'))]
        if not sel:
            continue
        cnt = {k: sum(1 for e in sel if e['result'] == k) for k in ('success', 'miss', 'drop', 'no_plan')}
        ts = [e['time_s'] for e in sel if e['result'] == 'success']
        summary[tag][kind] = {'n': len(sel), **cnt, 'success_rate': round(cnt['success'] / len(sel), 3),
                              'mean_time_s': round(float(np.mean(ts)), 3) if ts else None,
                              'mean_score': round(float(np.mean([e['score'] for e in sel])), 3)}
summary['best_params'] = vec2prm(best)
summary['base_params'] = vec2prm(BASE)
summary['episodes'] = done + len(val)
summary['pack_size_m'] = DIM.round(4).tolist()
summary['wall_s'] = round(time.time() - t_wall, 1)
(args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print('[bench] SUMMARY ' + json.dumps(summary, ensure_ascii=False), flush=True)
log.close()
app.close()
