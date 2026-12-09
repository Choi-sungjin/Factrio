"""이동 중 45도 측면 40 cm 수거함 던져 넣기 강화학습(Isaac Sim, 방 N개 병렬, CEM 정책 탐색).

들고 있는 상태에서 차체가 이동함과 동시에 매니퓰레이터를 회전·스윙하고
절묘한 타이밍(rel_frac)에 그리퍼를 놓아 45도 측면 40 cm 거리의 수거함(recycle_bin)에
종이팩(paper_pack)을 던져 넣는 최적 조건을 찾는다.

보상:
  - 성공(수거함 내부 안착): +2.0 + 중심 근접 가산점(최대 +0.5) + 속도 가산점(최대 +0.3)
  - 실패(수거함 밖): -1.0 - 수거함 중심 거리 비례 감점(최대 -1.5)
  - 스윙 전 낙하: -2.0

실행:
  ~/pa-course/IsaacLab-6.1/.venv/bin/python sim/throw_opt/throw_bench.py /home/pa12/factory/throw_opt_result --envs 16 --episodes 240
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
p.add_argument('--episodes', type=int, default=240)
p.add_argument('--validate', type=int, default=64, help='마지막 검증 에피소드 수')
p.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--bin-dist', type=float, default=0.40, help='수거함까지 거리 [m] (기본 0.40 m = 40 cm)')
p.add_argument('--bin-angle-deg', type=float, default=-45.0, help='로봇 기준 수거함 방향 [deg] (기본 -45도 = 우측 전방)')
p.add_argument('--bin-yaw-deg', type=float, default=180.0, help='수거함 자체 회전각 [deg] (180도 = -X 방향 개구, 로봇과 45도 틀어짐)')
p.add_argument('--prop', type=str, default='paper_pack', choices=['paper_pack', 'can_slim', 'pet_bottle'], help='던질 객체 종류')
p.add_argument('--mass-g', type=float, default=35.0, help='객체 무게 [g]')
p.add_argument('--bin-type', type=str, default='paper', choices=['paper', 'can', 'pet'], help='수거함 라벨 종류')
p.add_argument('--gui', action='store_true')
p.add_argument('--record', type=Path, default=None, help='비교 영상(mp4) 저장 경로')
p.add_argument('--params-json', type=Path, default=None, help='summary.json 경로')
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

# ------------------------------------------------------------------ 로봇 기구학 / 파라미터
WHEEL_RADIUS = 0.033
WHEEL_TRACK = 0.287
LIM = [(-3.1032, 3.0986), (-2.0985, 1.5064), (-1.5324, 1.5064), (-1.1965, 1.9313)]
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084

# 수거함 내부 판정 치수 (recycle_bin.usda: 외경 196 x 246 mm, 벽 3 mm, 높이 160 mm)
BIN_HALF_X = 0.095
BIN_HALF_Y = 0.120
BIN_HEIGHT = 0.160

# 초기 들고 있는 자세 (안정적으로 종이팩을 쥐고 있는 상태)
Q_HOLD = [0.0, -0.35, 0.25, 0.30]

# 탐색 공간: (하한, 상한, 기준값)
# 바퀴 고정 상태에서 팔 yaw(q1)를 우측(-45도)으로 틀어 조준한 뒤,
# 축구 스로우인처럼 머리 위로 뒤로 젖혔다가 앞으로 휘두르며 릴리즈
BIN_ANG = math.radians(args.bin_angle_deg)
SIGN = -1.0 if args.bin_angle_deg < 0 else 1.0
Q1_NOM = BIN_ANG
SPACE = {
    'q1_aim': (Q1_NOM - 0.25, Q1_NOM + 0.25, Q1_NOM),    # 수거함 방향 팔 조준각 [rad]
    'q2_wind': (-1.85, -0.75, -1.35),                     # 머리 위로 뒤로 젖힘 [rad]
    'q2_end': (-0.15, 0.95, 0.45),                        # 앞으로 휘두름 [rad]
    'q3_wind': (-0.80, 0.65, -0.15),                      # 팔꿈치 머리 위 준비 [rad]
    'q3_end': (-1.15, 0.25, -0.55),                       # 팔꿈치 앞으로 폄 [rad]
    'q4_wind': (-0.95, 0.60, -0.25),                      # 손목 뒤로 젖힘 [rad]
    'q4_end': (-0.80, 0.80, 0.15),                        # 손목 앞으로 스냅 [rad]
    't_swing': (0.14, 0.45, 0.24),                        # 스로우인 스윙 시간 [s]
    'rel_frac': (0.20, 0.80, 0.48),                       # 그리퍼 놓는 타이밍 비율 (0~1)
}
NAMES = list(SPACE)
LO = np.array([SPACE[k][0] for k in NAMES])
HI = np.array([SPACE[k][1] for k in NAMES])
BASE = np.array([SPACE[k][2] for k in NAMES])


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def vec2prm(v) -> dict[str, float]:
    return {k: float(x) for k, x in zip(NAMES, v)}


# ------------------------------------------------------------------ 장면 구성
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
    pm.CreateRestitutionAttr(0.05)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return mat


floor_mat = contact_mat('floor', 0.7, 'average')
ground = UsdGeom.Cube.Define(stage, '/World/Ground')
ground.CreateSizeAttr(1.0)
UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(200, 200, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(floor_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

tire = contact_mat('tire', 1.1, 'max')
caster = contact_mat('caster', 0.0, 'min')
finger = contact_mat('finger_rubber', 1.4, 'max')


def bind_robot(rprim):
    """바퀴(속도 제어) + 팔(강한 위치 제어로 빠른 스윙) + 그리퍼 마찰 설정."""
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
            d.CreateStiffnessAttr(45.0)
            d.CreateDampingAttr(1.8)
        elif jp.IsA(UsdPhysics.RevoluteJoint) and jp.GetName() in ('wheel_left_joint', 'wheel_right_joint'):
            d = UsdPhysics.DriveAPI.Apply(jp, 'angular')
            d.CreateStiffnessAttr(0.0)
            d.CreateDampingAttr(2.0)
        elif jp.IsA(UsdPhysics.PrismaticJoint) and jp.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
            d = UsdPhysics.DriveAPI.Apply(jp, 'linear')
            d.CreateStiffnessAttr(1200.0)
            d.CreateDampingAttr(12.0)
    return str(next(q for q in prims if q.HasAPI(UsdPhysics.ArticulationRootAPI)).GetPath())


N = args.envs
SPACING = 2.4
origins = [((i % 4) * SPACING, (i // 4) * SPACING) for i in range(N)]
roots, packs, bins_xy = [], [], []

# 수거함: 로봇 초기 위치 기준 우측 전방(-45도), 거리 40 cm (0.40 m)
# 수거함 자체는 벽과 나란히(BIN_YAW_DEG=180도, -X 개구) 놓여 있어 로봇과 45도 틀어져 있음
BIN_DX = args.bin_dist * math.cos(BIN_ANG)
BIN_DY = args.bin_dist * math.sin(BIN_ANG)
BIN_YAW_DEG = args.bin_yaw_deg

for i, (ox, oy) in enumerate(origins):
    r = stage.DefinePrim(f'/World/Env_{i}/Robot', 'Xform')
    r.GetReferences().AddReference(str(args.robot_usd.resolve()))
    UsdGeom.Xformable(r).AddTranslateOp().Set(Gf.Vec3d(ox, oy, 0.002))
    roots.append(bind_robot(r))
    # 바퀴 고정 상태: 팔 스윙 반작용으로 차체가 밀리지 않도록 바닥에 고정
    fj = UsdPhysics.FixedJoint.Define(stage, f'/World/Env_{i}/Anchor')
    fj.CreateBody1Rel().SetTargets([Sdf.Path(roots[-1])])
    fj.CreateLocalPos0Attr(Gf.Vec3f(ox, oy, 0.002))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

    # 던질 객체 (재질/종류별 USD 로드 + 무게 오버라이드)
    k = stage.DefinePrim(f'/World/Env_{i}/Pack', 'Xform')
    k.GetReferences().AddReference(str((SIM_DIR / f'models/props/{args.prop}.usda').resolve()))
    vs = k.GetVariantSets()
    if vs.HasVariantSet('deform'):
        vs.GetVariantSet('deform').SetVariantSelection('clean')
    UsdPhysics.MassAPI.Apply(k).CreateMassAttr(args.mass_g / 1000.0)
    UsdGeom.Xformable(k).AddTranslateOp().Set(Gf.Vec3d(ox + 0.20, oy, 0.25))
    packs.append(str(k.GetPath()))

    # 수거함 (고정)
    b = stage.DefinePrim(f'/World/Env_{i}/Bin', 'Xform')
    b.GetReferences().AddReference(str((SIM_DIR / 'models/props/recycle_bin.usda').resolve()))
    bvs = b.GetVariantSets()
    if bvs.HasVariantSet('binType'):
        bvs.GetVariantSet('binType').SetVariantSelection(args.bin_type)
    bx, by = ox + BIN_DX, oy + BIN_DY
    xf = UsdGeom.Xformable(b)
    xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.0))
    xf.AddRotateZOp().Set(BIN_YAW_DEG)
    bins_xy.append((bx, by))

    # 수거함 우측 벽 (인플레이션 때문에 정면 어프로치가 불가한 실제 지도 조건 반영)
    wall = UsdGeom.Cube.Define(stage, f'/World/Env_{i}/SideWall')
    wall.CreateSizeAttr(1.0)
    wall_y = by + (0.145 if SIGN > 0 else -0.145)
    UsdGeom.Xformable(wall).AddTranslateOp().Set(Gf.Vec3d(ox + 0.25, wall_y, 0.18))
    UsdGeom.Xformable(wall).AddScaleOp().Set(Gf.Vec3f(0.90, 0.03, 0.36))
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(10):
    app.update()

body = Articulation(roots)
packv = RigidPrim(packs)
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
WHEELS = [names.index(n) for n in ('wheel_left_joint', 'wheel_right_joint')]
CTRL = ARM + GRIP
print(f'[throw] {N} envs, bin at ({BIN_DX:.3f}, {BIN_DY:.3f}) dist={args.bin_dist:.2f}m ang={args.bin_angle_deg:.1f}deg', flush=True)

# 그리퍼 핑거 경로 (팩을 그리퍼 사이에 정확히 배치하기 위함)
EE_L, EE_R = [], []
for r in roots:
    env_root = '/'.join(r.split('/')[:3])
    fl = fr_ = None
    for q in Usd.PrimRange(stage.GetPrimAtPath(env_root)):
        if q.GetName() == 'gripper_left_link':
            fl = str(q.GetPath())
        elif q.GetName() == 'gripper_right_link':
            fr_ = str(q.GetPath())
    EE_L.append(fl)
    EE_R.append(fr_)
ee_l_view = RigidPrim(EE_L)
ee_r_view = RigidPrim(EE_R)


def sim_t() -> float:
    return tl.get_current_time()


FRAME_CB = None
LIVE = {}


def step():
    app.update()
    if FRAME_CB:
        FRAME_CB()


rng = np.random.default_rng(args.seed)


def in_bin(px_w: float, py_w: float, pz_w: float, bx: float, by: float) -> tuple[bool, float]:
    """월드 좌표 (px_w, py_w, pz_w)가 수거함 내부에 안착했는지와 중심까지 XY 거리 반환."""
    dx, dy = px_w - bx, py_w - by
    # 수거함 로컬 좌표로 회전 (-BIN_YAW_DEG)
    rad = -math.radians(BIN_YAW_DEG)
    lx = dx * math.cos(rad) - dy * math.sin(rad)
    ly = dx * math.sin(rad) + dy * math.cos(rad)
    dist = math.hypot(dx, dy)
    inside = (abs(lx) <= BIN_HALF_X - 0.008) and (abs(ly) <= BIN_HALF_Y - 0.008) and (0.002 <= pz_w <= BIN_HEIGHT)
    return inside, dist


# 빈 팔 기준 모터 부하(joint2 정적 중력 토크) 측정: τ = K_p * (q_target - q_actual)
ARM_KP = 45.0
def measure_j2_torque(idx: list[int]) -> float:
    q_act = body.get_dof_positions().numpy()[idx, ARM[1]]
    return float(np.mean(ARM_KP * (Q_HOLD[1] - q_act)))


def calibrate_empty_load() -> tuple[float, float]:
    """빈 손으로 Q_HOLD 자세를 유지할 때의 joint2 기본 토크와 수평 레버암(L_eff) 측정."""
    all_idx = list(range(N))
    tgt = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1))
    body.set_dof_positions(tgt, indices=all_idx, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((N, 6)), indices=all_idx, dof_indices=CTRL)
    body.set_dof_position_targets(tgt, indices=all_idx, dof_indices=CTRL)
    # 팩을 멀리 치워둠
    far = np.array([[origins[i][0] + 0.9, origins[i][1] + 0.9, 0.05] for i in all_idx])
    packv.set_world_poses(positions=far, orientations=np.tile([1, 0, 0, 0], (N, 1)), indices=all_idx)
    t0 = sim_t()
    while sim_t() - t0 < 0.30:
        app.update()
    tau_empty = measure_j2_torque(all_idx)
    pl = ee_l_view.get_world_poses()[0].numpy()[0]
    pr = ee_r_view.get_world_poses()[0].numpy()[0]
    mid_x = 0.5 * (pl[0] + pr[0]) - origins[0][0]
    l_eff = float(max(0.05, abs(mid_x - (-0.080))))  # joint2(sh) x = -0.080 m 기준 수평 모멘트암
    return float(tau_empty), l_eff


TAU_EMPTY, L_EFF = calibrate_empty_load()
MEASURED_LOADS = []
print(f'[throw] prop={args.prop} mass={args.mass_g:.1f}g, empty_j2_tau={TAU_EMPTY:.4f}Nm, L_eff={L_EFF:.3f}m', flush=True)


def reset_holding(idx: list[int]):
    """로봇을 원점으로 리셋하고 그리퍼 사이에 종이팩을 쥔 상태로 안정화."""
    n = len(idx)
    rpos = np.array([[origins[i][0], origins[i][1], 0.002] for i in idx])
    rquat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
    body.set_world_poses(positions=rpos, orientations=rquat, indices=idx)
    body.set_velocities(linear_velocities=np.zeros((n, 3)), angular_velocities=np.zeros((n, 3)), indices=idx)

    # 팔을 준비 자세(Q_HOLD)로, 그리퍼 열고 잠시 스텝
    tgt_open = np.tile(np.array(Q_HOLD + [GRIP_OPEN, GRIP_OPEN]), (n, 1))
    body.set_dof_positions(tgt_open, indices=idx, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((n, 6)), indices=idx, dof_indices=CTRL)
    body.set_dof_position_targets(tgt_open, indices=idx, dof_indices=CTRL)
    body.set_dof_velocity_targets(np.zeros((n, 2)), indices=idx, dof_indices=WHEELS)
    for _ in range(5):
        app.update()

    # 그리퍼 중심 계산 후 종이팩을 그 사이에 배치하고 그리퍼 닫기
    pl = ee_l_view.get_world_poses()[0].numpy()
    pr = ee_r_view.get_world_poses()[0].numpy()
    P_pack = []
    Q_pack = []
    for i in idx:
        mid = 0.5 * (pl[i] + pr[i])
        P_pack.append([mid[0] + 0.012, mid[1], mid[2]])
        Q_pack.append([1.0, 0.0, 0.0, 0.0])
    packv.set_world_poses(positions=np.array(P_pack), orientations=np.array(Q_pack), indices=idx)
    packv.set_velocities(linear_velocities=np.zeros((n, 3)), angular_velocities=np.zeros((n, 3)), indices=idx)

    tgt_close = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (n, 1))
    body.set_dof_position_targets(tgt_close, indices=idx, dof_indices=CTRL)
    t0 = sim_t()
    while sim_t() - t0 < 0.35:
        app.update()
    # 객체 파지 상태의 joint2 모터 부하(토크) 변화량 측정 → 무게 환산
    tau_hold = measure_j2_torque(idx)
    delta_tau = max(0.0, tau_hold - TAU_EMPTY)
    est_mass_g = (delta_tau / (9.81 * L_EFF)) * 1000.0
    MEASURED_LOADS.append((tau_hold, delta_tau, est_mass_g))


def run_round(params: list[dict], idx: list[int]):
    """idx 방에서 들고 있는 상태 -> 와인드업(이동 시작) -> 스윙 & 릴리즈 -> 비행 & 안착 판정."""
    n = len(idx)
    reset_holding(idx)

    t_start = sim_t()
    T_WIND = 0.65
    T_FLIGHT = 1.60  # 릴리즈 후 비행 및 수거함 안착 대기

    st = {}
    for k, i in enumerate(idx):
        prm = params[k]
        q_wind = [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']]
        q_end = [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']]
        st[i] = {
            'prm': prm,
            'q_wind': q_wind,
            'q_end': q_end,
            'phase': 'wind',
            't_phase': t_start,
            'released': False,
            'rel_t': None,
            'rel_vel': None,
            'dropped_early': False,
            'max_z': 0.0,
        }

    LIVE.clear()
    LIVE.update({'st': st, 't_start': t_start})

    while any(s['phase'] != 'done' for s in st.values()):
        now = sim_t()
        ppos = packv.get_world_poses()[0].numpy()
        pvel = packv.get_velocities()[0].numpy()
        T_arm = np.zeros((n, 6))
        W_vel = np.zeros((n, 2))

        for k, i in enumerate(idx):
            s = st[i]
            prm = s['prm']
            ph = s['phase']
            el = now - s['t_phase']
            s['max_z'] = max(s['max_z'], float(ppos[i][2]))

            if ph == 'wind':
                # 팔을 45도 방향으로 틀면서 머리 위 뒤쪽으로 부드럽게 와인드업
                u = quintic(el / T_WIND)
                q = [Q_HOLD[j] + (s['q_wind'][j] - Q_HOLD[j]) * u for j in range(4)]
                T_arm[k] = q + [GRIP_CLOSED, GRIP_CLOSED]
                if ppos[i][2] < 0.08:
                    s['dropped_early'] = True
                if el >= T_WIND:
                    s['phase'] = 'swing'
                    s['t_phase'] = now

            elif ph == 'swing':
                # 머리 위에서 앞으로 스로우인 스윙 + 절묘한 그리퍼 릴리즈
                dur = prm['t_swing']
                frac = min(el / dur, 1.0)
                u = quintic(frac)
                q = [s['q_wind'][j] + (s['q_end'][j] - s['q_wind'][j]) * u for j in range(4)]

                if frac >= prm['rel_frac']:
                    grip = GRIP_OPEN
                    if not s['released']:
                        s['released'] = True
                        s['rel_t'] = now - t_start
                        s['rel_vel'] = pvel[i].round(3).tolist()
                else:
                    grip = GRIP_CLOSED

                T_arm[k] = q + [grip, grip]

                if el >= dur:
                    s['phase'] = 'flight'
                    s['t_phase'] = now

            elif ph == 'flight':
                # 던진 뒤 팔 유지, 차체 감속 정지, 팩 비행 및 안착 관찰
                T_arm[k] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]
                W_vel[k] = [0.0, 0.0]
                if el >= T_FLIGHT:
                    s['phase'] = 'done'

            else:
                T_arm[k] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]
                W_vel[k] = [0.0, 0.0]

        body.set_dof_position_targets(T_arm, indices=idx, dof_indices=CTRL)
        body.set_dof_velocity_targets(W_vel, indices=idx, dof_indices=WHEELS)
        step()

    # 최종 판정
    ppos = packv.get_world_poses()[0].numpy()
    out = []
    for k, i in enumerate(idx):
        s = st[i]
        bx, by = bins_xy[i]
        inside, dist = in_bin(float(ppos[i][0]), float(ppos[i][1]), float(ppos[i][2]), bx, by)
        if s['dropped_early']:
            res = 'drop_early'
            score = -2.0
        elif inside:
            res = 'success'
            center_bonus = 0.5 * max(0.0, 1.0 - dist / 0.12)
            speed_bonus = 0.3 * max(0.0, (0.65 - s['prm']['t_swing']) / 0.50)
            score = 2.0 + center_bonus + speed_bonus
        else:
            res = 'miss'
            score = -1.0 - min(1.5, dist)
        out.append({
            'env': i,
            'result': res,
            'score': round(float(score), 4),
            'dist_m': round(float(dist), 4),
            'pack_final': [round(float(v), 4) for v in ppos[i]],
            'rel_vel': s['rel_vel'],
            'max_z': round(float(s['max_z']), 4),
            'params': {kk: round(float(v), 4) for kk, v in s['prm'].items()},
        })
    return out


# ------------------------------------------------------------------ 영상 녹화 모드
if args.record:
    import subprocess
    import omni.replicator.core as rep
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
        # 로봇과 우측 45도 틀어진 40cm 수거함·벽이 모두 잘 보이는 사선 시점
        eye = Gf.Vec3d(ox - 0.35, oy + 0.55 * (-SIGN), 0.58)
        tgt = Gf.Vec3d(ox + 0.22, oy + 0.18 * SIGN, 0.10)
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
    font = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 20)
    small = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 16)
    PH_KO = {'wind': '와인드업 + 가속', 'swing': '스윙 & 릴리즈', 'flight': '비행 & 안착', 'done': '판정 완료'}
    TAGS = ['학습 최적값 #1 (45° · 40cm)', '학습 최적값 #2 (45° · 40cm)',
            '초기 기준값 #1 (45° · 40cm)', '초기 기준값 #2 (45° · 40cm)']
    fr = {'n': 0, 'next': 0.0}

    def tile(extra=None):
        im = Image.new('RGB', (2 * W, 2 * H))
        for i, a in enumerate(anns):
            d = a.get_data()
            if d is None or not getattr(d, 'size', 0):
                continue
            t = Image.fromarray(np.asarray(d[:, :, :3], dtype=np.uint8))
            dr = ImageDraw.Draw(t)
            dr.rectangle([0, 0, W, 32], fill=(0, 0, 0))
            dr.text((10, 6), TAGS[i], font=font, fill=(100, 255, 160) if i < 2 else (255, 210, 120))
            s_ = LIVE.get('st', {}).get(i)
            if s_ is not None:
                el = sim_t() - LIVE['t_start']
                dr.text((10, H - 28), f"{PH_KO.get(s_['phase'], s_['phase'])}   {el:4.2f} s", font=small, fill=(255, 255, 0))
            if extra:
                col = (80, 255, 80) if extra[i].startswith('성공') else (255, 90, 90)
                dr.rectangle([0, H // 2 - 22, W, H // 2 + 22], fill=(0, 0, 0))
                dr.text((18, H // 2 - 12), extra[i], font=font, fill=col)
            im.paste(t, ((i % 2) * W, (i // 2) * H))
        return im

    def grab():
        if sim_t() + 1e-6 < fr['next']:
            return
        fr['next'] = sim_t() + 1.0 / 30.0
        tile().save(fdir / f'{fr["n"]:05d}.png')
        fr['n'] += 1

    FRAME_CB = grab
    for rr in range(args.record_rounds):
        fr['next'] = sim_t()
        res = run_round([best_p, best_p, vec2prm(BASE), vec2prm(BASE)], [0, 1, 2, 3])
        KO = {'success': '성공 (+가산점)', 'miss': '실패 (-감점)', 'drop_early': '조기 낙하 (-감점)'}
        extra = [f"{KO[r['result']]}  점수 {r['score']:+.2f}  오차 {r['dist_m']*100:.1f}cm" for r in res]
        last = tile(extra)
        for _ in range(45):
            last.save(fdir / f'{fr["n"]:05d}.png')
            fr['n'] += 1
        print('[throw] REC round', rr, [(r['result'], r['score'], r['dist_m']) for r in res], flush=True)
    FRAME_CB = None
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fdir / '%05d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(args.record)], check=True)
    print(f'[throw] video {args.record} ({fr["n"]} frames)', flush=True)
    app.close()
    raise SystemExit(0)

# ------------------------------------------------------------------ CEM 강화학습 루프
args.out.mkdir(parents=True, exist_ok=True)
log = (args.out / 'episodes.jsonl').open('w')
n_search = max(0, args.episodes - args.validate)
mu = BASE.copy()
sd = (HI - LO) / 2.8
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
    ranked = sorted(all_eps, key=lambda x: -x[0])
    elite = np.array([c for _, c in ranked[:max(6, len(ranked) // 5)]])
    mu = 0.7 * elite.mean(0) + 0.3 * mu
    sd = np.maximum(0.7 * elite.std(0) + 0.3 * sd, (HI - LO) * 0.05)
    ok = sum(1 for r in res if r['result'] == 'success')
    mean_d = np.mean([r['dist_m'] for r in res]) * 100.0
    print(f'[throw] round {rnd}: {ok}/{m} success, mean_dist {mean_d:.1f}cm, '
          f'best_score {ranked[0][0]:+.3f}, mean_score {np.mean([r["score"] for r in res]):+.3f} '
          f'({time.time() - t_wall:.0f}s)', flush=True)
    rnd += 1

# 검증: 엘리트 평균(mu) vs 기준값 (단일 운 좋은 샘플 대신 재현성 높은 평균 정책 사용)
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
    if not eps:
        continue
    cnt = {k: sum(1 for e in eps if e['result'] == k) for k in ('success', 'miss', 'drop_early')}
    summary[tag] = {
        'n': len(eps),
        **cnt,
        'success_rate': round(cnt['success'] / len(eps), 3),
        'mean_dist_cm': round(float(np.mean([e['dist_m'] for e in eps])) * 100.0, 2),
        'mean_score': round(float(np.mean([e['score'] for e in eps])), 3),
    }

summary['best_params'] = vec2prm(best)
summary['base_params'] = vec2prm(BASE)
summary['prop'] = args.prop
summary['bin_type'] = args.bin_type
summary['true_mass_g'] = args.mass_g
if MEASURED_LOADS:
    summary['motor_load'] = {
        'empty_j2_torque_nm': round(TAU_EMPTY, 5),
        'hold_j2_torque_nm': round(float(np.mean([x[0] for x in MEASURED_LOADS])), 5),
        'delta_j2_torque_nm': round(float(np.mean([x[1] for x in MEASURED_LOADS])), 5),
        'lever_arm_m': round(L_EFF, 4),
        'estimated_mass_g': round(float(np.mean([x[2] for x in MEASURED_LOADS])), 2),
    }
summary['bin_dist_m'] = args.bin_dist
summary['bin_angle_deg'] = args.bin_angle_deg
summary['bin_yaw_deg'] = args.bin_yaw_deg
summary['episodes'] = done + len(val)
summary['wall_s'] = round(time.time() - t_wall, 1)
(args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print('[throw] SUMMARY ' + json.dumps(summary, ensure_ascii=False), flush=True)
log.close()
app.close()
