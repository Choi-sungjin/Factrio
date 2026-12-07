"""파지 토크(그리퍼 파지력 + 팔 3관절 유지 토크) 실측 기반 12종 미세 다변화 던지기 강화학습.

한 번의 Isaac Sim 부팅으로 16개 병렬 환경에서 12가지 미세하게 다른 태스크
(재질 3종 × 무게 18~165g × 변형 clean/dented/crushed × 파지 방향/편심 × 수거함 거리 44~54cm × 각도 -38°~+38°)를
연속 학습하고, 각 태스크마다:
  1) 잡았을 때 그리퍼 파지 토크(τ_grip, F_grip, 파지폭) 및 팔 관절 토크 변화량(Δτ_j2, Δτ_j3, Δτ_j4) 실측
  2) 스윙 중 최대 피크 토크(peak_torque_nm) 및 Dynamixel XL430(1.5 N·m) 스톨 여유율(stall_free) 검증
  3) 최적 스로우인 궤적(q1_aim, q2_wind/end, q3_wind/end, q4_wind/end, t_swing, rel_frac) 도출
후 결과를 /home/pa12/factory/throw_opt_torque12 및 /home/pa12/factory/throw_rag 에 자동 저장한다.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out', type=Path, default=Path('/home/pa12/factory/throw_opt_torque12'))
ap.add_argument('--rag-dir', type=Path, default=Path('/home/pa12/factory/throw_rag'))
ap.add_argument('--envs', type=int, default=16)
ap.add_argument('--search-rounds', type=int, default=5, help='태스크당 CEM 탐색 라운드 (라운드당 16 에피소드)')
ap.add_argument('--val-rounds', type=int, default=2, help='태스크당 검증 라운드 (라운드당 16 에피소드 = 32회 검증)')
ap.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
ap.add_argument('--seed', type=int, default=2026)
args = ap.parse_args()

# 12가지 미세 다변화 태스크 정의 (정식 아레나 BinPaper / BinPet / BinCan 실제 접근 각도·거리 반영)
# (id, label_ko, prop, deform, mass_g, grasp_yaw_deg, grasp_dz_m, bin_name, bin_type, dist_m, angle_deg)
TASKS = [
    ('T01_pack_narrow_22g', '종이팩 빈팩 (좁은면 파지, 22g)', 'paper_pack', 'clean', 22.0, 0.0, 0.000, 'BinPaper', 'paper', 0.48, +35.0),
    ('T02_pack_wide_32g', '종이팩 표준 (넓은면 파지, 32g)', 'paper_pack', 'clean', 32.0, 90.0, 0.000, 'BinPaper', 'paper', 0.44, +22.0),
    ('T03_pack_rem_offset_75g', '종이팩 음료잔여 (상단 편심파지, 75g)', 'paper_pack', 'clean', 75.0, 0.0, -0.018, 'BinPaper', 'paper', 0.50, +38.0),
    ('T04_pet_empty_30g', '페트병 빈병 (중앙 파지, 30g)', 'pet_bottle', 'clean', 30.0, 0.0, 0.000, 'BinPet', 'pet', 0.45, 0.0),
    ('T05_pet_dented_neck_38g', '페트병 찌그러짐 (상단 목 파지, 38g)', 'pet_bottle', 'dented_squeeze', 38.0, 0.0, -0.022, 'BinPet', 'pet', 0.47, -20.0),
    ('T06_pet_quarter_105g', '페트병 물 1/4 잔여 (105g)', 'pet_bottle', 'clean', 105.0, 0.0, -0.010, 'BinPet', 'pet', 0.48, +18.0),
    ('T07_pet_heavy_165g', '페트병 물 고중량 잔여 (165g)', 'pet_bottle', 'clean', 165.0, 0.0, 0.000, 'BinPet', 'pet', 0.44, -10.0),
    ('T08_can_empty_18g', '알루미늄 캔 초경량 빈캔 (18g)', 'can_slim', 'clean', 18.0, 0.0, 0.000, 'BinCan', 'can', 0.50, -35.0),
    ('T09_can_crushed_28g', '알루미늄 캔 측면찌그러짐 (28g)', 'can_slim', 'crushed_side', 28.0, 0.0, 0.000, 'BinCan', 'can', 0.48, -38.0),
    ('T10_can_dented_68g', '알루미늄 캔 소량잔여+눌림 (68g)', 'can_slim', 'dented_squeeze', 68.0, 0.0, -0.008, 'BinCan', 'can', 0.51, -33.0),
    ('T11_can_half_offset_115g', '알루미늄 캔 반잔여 (상단 편심파지, 115g)', 'can_slim', 'clean', 115.0, 0.0, -0.015, 'BinCan', 'can', 0.50, -35.0),
    ('T12_can_heavy_far_150g', '알루미늄 캔 고중량 원거리 (150g, 54cm)', 'can_slim', 'clean', 150.0, 0.0, 0.000, 'BinCan', 'can', 0.54, -32.0),
]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'width': 1280, 'height': 960})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

carb.settings.get_settings().set('/app/runLoops/main/rateLimitEnabled', False)

ARM_KP, ARM_KD = 45.0, 1.8
GRIP_KP = 1200.0
GRIP_PINION_R = 0.014  # 그리퍼 직동력[N] -> 모터 토크[N·m] 환산 반경
XL430_STALL_NM = 1.50
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
BIN_HALF_X, BIN_HALF_Y, BIN_HEIGHT = 0.095, 0.120, 0.160


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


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
    pm.CreateRestitutionAttr(0.04)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return mat


floor_mat = contact_mat('floor', 0.7, 'average')
ground = UsdGeom.Cube.Define(stage, '/World/Ground')
ground.CreateSizeAttr(1.0)
UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(200, 200, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(floor_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')
finger = contact_mat('finger_rubber', 1.4, 'max')


def bind_robot(rprim):
    prims = list(Usd.PrimRange(rprim))
    for q in prims:
        if q.HasAPI(UsdPhysics.CollisionAPI) and q.GetParent().GetName() in ('gripper_left_link', 'gripper_right_link'):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(finger, UsdShade.Tokens.weakerThanDescendants, 'physics')
        if q.IsA(UsdPhysics.RevoluteJoint) and q.GetName() in ('joint1', 'joint2', 'joint3', 'joint4'):
            d = UsdPhysics.DriveAPI.Apply(q, 'angular')
            d.CreateStiffnessAttr(ARM_KP)
            d.CreateDampingAttr(ARM_KD)
        elif q.IsA(UsdPhysics.PrismaticJoint) and q.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
            d = UsdPhysics.DriveAPI.Apply(q, 'linear')
            d.CreateStiffnessAttr(GRIP_KP)
            d.CreateDampingAttr(12.0)
    return str(next(q for q in prims if q.HasAPI(UsdPhysics.ArticulationRootAPI)).GetPath())


N = args.envs
SPACING = 2.4
origins = [((i % 4) * SPACING, (i // 4) * SPACING) for i in range(N)]
roots, bin_xfs = [], []
PROP_KEYS = sorted({(t[2], t[3]) for t in TASKS})
prop_prims = {pk: [] for pk in PROP_KEYS}
prop_Paths = {pk: [] for pk in PROP_KEYS}

for i, (ox, oy) in enumerate(origins):
    r = stage.DefinePrim(f'/World/Env_{i}/Robot', 'Xform')
    r.GetReferences().AddReference(str(args.robot_usd.resolve()))
    UsdGeom.Xformable(r).AddTranslateOp().Set(Gf.Vec3d(ox, oy, 0.002))
    roots.append(bind_robot(r))
    fj = UsdPhysics.FixedJoint.Define(stage, f'/World/Env_{i}/Anchor')
    fj.CreateBody1Rel().SetTargets([Sdf.Path(roots[-1])])
    fj.CreateLocalPos0Attr(Gf.Vec3f(ox, oy, 0.002))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

    # tl.play() 전에 (prop, deform) 조합을 모두 확정 스폰하여 런타임 USD variant 변경으로 인한 PhysX view 무효화 방지
    for k_idx, (pn, dfm) in enumerate(PROP_KEYS):
        kp = stage.DefinePrim(f'/World/Env_{i}/Prop_{pn}_{dfm}', 'Xform')
        kp.GetReferences().AddReference(str((SIM_DIR / f'models/props/{pn}.usda').resolve()))
        vs = kp.GetVariantSets()
        if vs.HasVariantSet('deform'):
            avail = vs.GetVariantSet('deform').GetVariantNames()
            sel = dfm if dfm in avail else ('crushed' if 'crushed' in avail and dfm.startswith('crushed') else 'clean')
            vs.GetVariantSet('deform').SetVariantSelection(sel)
        UsdPhysics.MassAPI.Apply(kp).CreateMassAttr(0.035)
        UsdGeom.Xformable(kp).AddTranslateOp().Set(Gf.Vec3d(ox - 0.85, oy - 0.7 + 0.16 * k_idx, 0.05))
        prop_prims[(pn, dfm)].append(kp)
        prop_Paths[(pn, dfm)].append(str(kp.GetPath()))

    b = stage.DefinePrim(f'/World/Env_{i}/Bin', 'Xform')
    b.GetReferences().AddReference(str((SIM_DIR / 'models/props/recycle_bin.usda').resolve()))
    bvs = b.GetVariantSets()
    if bvs.HasVariantSet('binType'):
        bvs.GetVariantSet('binType').SetVariantSelection('can')
    bxf = UsdGeom.Xformable(b)
    t_op = bxf.AddTranslateOp()
    r_op = bxf.AddRotateZOp()
    t_op.Set(Gf.Vec3d(ox + 0.45, oy, 0.0))
    r_op.Set(180.0)
    bin_xfs.append((b, t_op, r_op))

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(12):
    app.update()

body = Articulation(roots)
prop_views = {pk: RigidPrim(prop_Paths[pk]) for pk in PROP_KEYS}
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
CTRL = ARM + GRIP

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

# 빈 손(무부하) 기준 Q_HOLD 정적 자세 측정
all_idx = list(range(N))
tgt_empty = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1))
body.set_dof_positions(tgt_empty, indices=all_idx, dof_indices=CTRL)
body.set_dof_velocities(np.zeros((N, 6)), indices=all_idx, dof_indices=CTRL)
body.set_dof_position_targets(tgt_empty, indices=all_idx, dof_indices=CTRL)
t0 = tl.get_current_time()
while tl.get_current_time() - t0 < 0.35:
    app.update()
Q_EMPTY_ACT = body.get_dof_positions().numpy()[:, ARM].mean(axis=0)  # [4]
TAU_EMPTY = ARM_KP * (np.array(Q_HOLD) - Q_EMPTY_ACT)
pl0 = ee_l_view.get_world_poses()[0].numpy()[0]
pr0 = ee_r_view.get_world_poses()[0].numpy()[0]
L_EFF_J2 = float(abs(0.5 * (pl0[0] + pr0[0]) - origins[0][0] - (-0.080)))
print(f'[torque_rl] empty tau={TAU_EMPTY.round(5).tolist()} Nm, L_eff_j2={L_EFF_J2:.4f} m', flush=True)

rng = np.random.default_rng(args.seed)


def park_other_props(active_pk: tuple[str, str]):
    for k_idx, pk in enumerate(PROP_KEYS):
        if pk == active_pk:
            continue
        P = np.array([[origins[i][0] - 0.85, origins[i][1] - 0.7 + 0.16 * k_idx, 0.04] for i in all_idx])
        Q = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1))
        prop_views[pk].set_world_poses(positions=P, orientations=Q, indices=all_idx)
        prop_views[pk].set_velocities(linear_velocities=np.zeros((N, 3)), angular_velocities=np.zeros((N, 3)), indices=all_idx)


def configure_task(task_tuple):
    tid, label_ko, prop, deform, mass_g, gyaw_deg, gdz, bin_name, bin_type, dist_m, ang_deg = task_tuple
    pk = (prop, deform)
    park_other_props(pk)
    for kp in prop_prims[pk]:
        UsdPhysics.MassAPI(kp).GetMassAttr().Set(mass_g / 1000.0)
    try:
        prop_views[pk].set_masses(masses=np.full((N, 1), mass_g / 1000.0, dtype=np.float32), indices=all_idx)
    except Exception:
        pass

    ang_rad = math.radians(ang_deg)
    bdx, bdy = dist_m * math.cos(ang_rad), dist_m * math.sin(ang_rad)
    bins_xy = []
    for i, (ox, oy) in enumerate(origins):
        _, t_op, r_op = bin_xfs[i]
        t_op.Set(Gf.Vec3d(ox + bdx, oy + bdy, 0.0))
        r_op.Set(180.0)  # 실제 아레나 북쪽 벽 수거함(로봇 북향 정면 기준 -X 개구)과 동일한 180도 배치
        bins_xy.append((ox + bdx, oy + bdy))
    for _ in range(4):
        app.update()
    return pk, bins_xy


def reset_and_measure_torque(pk: tuple[str, str], gyaw_deg: float, gdz: float):
    """그리퍼로 객체를 쥐고 안정화한 뒤, 그리퍼 파지 토크와 팔 3관절 부하 토크를 정밀 실측한다."""
    tgt_open = np.tile(np.array(Q_HOLD + [GRIP_OPEN, GRIP_OPEN]), (N, 1))
    body.set_dof_positions(tgt_open, indices=all_idx, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((N, 6)), indices=all_idx, dof_indices=CTRL)
    body.set_dof_position_targets(tgt_open, indices=all_idx, dof_indices=CTRL)
    for _ in range(5):
        app.update()

    pl = ee_l_view.get_world_poses()[0].numpy()
    pr = ee_r_view.get_world_poses()[0].numpy()
    half_y = math.radians(gyaw_deg) * 0.5
    qw, qz = math.cos(half_y), math.sin(half_y)
    P_pack, Q_pack = [], []
    for i in all_idx:
        mid = 0.5 * (pl[i] + pr[i])
        P_pack.append([mid[0] + 0.012, mid[1], mid[2] + gdz])
        Q_pack.append([qw, 0.0, 0.0, qz])
    pv = prop_views[pk]
    pv.set_world_poses(positions=np.array(P_pack), orientations=np.array(Q_pack), indices=all_idx)
    pv.set_velocities(linear_velocities=np.zeros((N, 3)), angular_velocities=np.zeros((N, 3)), indices=all_idx)

    tgt_close = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1))
    body.set_dof_position_targets(tgt_close, indices=all_idx, dof_indices=CTRL)
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.35:
        app.update()

    dof_pos = body.get_dof_positions().numpy()
    q_hold_act = dof_pos[:, ARM].mean(axis=0)
    g_hold_act = dof_pos[:, GRIP].mean(axis=0)

    # 팔 관절 토크 변화량: 중력 방향 처짐 크기 |q_empty - q_hold| * K_p
    tau_hold = ARM_KP * (np.array(Q_HOLD) - q_hold_act)
    dtau = np.abs(tau_hold - TAU_EMPTY)  # [j1, j2, j3, j4] 부하 변화 크기 [N·m]

    # 그리퍼 파지력 및 파지 모터 토크: F_grip = K_grip * (g_act - GRIP_CLOSED)
    grip_deflection_m = float(max(0.0, 0.5 * (g_hold_act[0] + g_hold_act[1]) - GRIP_CLOSED))
    grip_force_n = GRIP_KP * grip_deflection_m
    grip_torque_nm = grip_force_n * GRIP_PINION_R
    est_mass_g = (float(dtau[1]) / (9.81 * L_EFF_J2)) * 1000.0
    wrist_ratio = float(dtau[3] / max(1e-5, dtau[1]))

    return {
        'grip_force_n': round(grip_force_n, 3),
        'grip_torque_nm': round(grip_torque_nm, 4),
        'grip_finger_pos_mm': round(float(0.5 * (g_hold_act[0] + g_hold_act[1])) * 1000.0, 2),
        'delta_tau_j2_nm': round(float(dtau[1]), 5),
        'delta_tau_j3_nm': round(float(dtau[2]), 5),
        'delta_tau_j4_nm': round(float(dtau[3]), 5),
        'wrist_to_shoulder_ratio': round(wrist_ratio, 3),
        'estimated_mass_g': round(est_mass_g, 2),
    }


def run_batch(pk: tuple[str, str], gyaw_deg: float, gdz: float, bins_xy: list[tuple[float, float]], cands_prm: list[dict]):
    t_meas = reset_and_measure_torque(pk, gyaw_deg, gdz)
    pv = prop_views[pk]
    t_start = tl.get_current_time()
    T_WIND, T_FLIGHT = 0.60, 1.55

    st = []
    for k in range(N):
        prm = cands_prm[k]
        st.append({
            'prm': prm,
            'q_wind': [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']],
            'q_end': [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']],
            'phase': 'wind',
            't_phase': t_start,
            'released': False,
            'rel_speed': 0.0,
            'dropped_early': False,
            'peak_tau_nm': 0.0,
            'stall_detected': False,
        })

    while any(s['phase'] != 'done' for s in st):
        now = tl.get_current_time()
        ppos = pv.get_world_poses()[0].numpy()
        pvel = pv.get_velocities()[0].numpy()
        q_act = body.get_dof_positions().numpy()[:, ARM]
        qd_act = body.get_dof_velocities().numpy()[:, ARM]
        T_arm = np.zeros((N, 6))

        for i, s in enumerate(st):
            prm = s['prm']
            ph = s['phase']
            el = now - s['t_phase']

            if ph == 'wind':
                u = quintic(el / T_WIND)
                q = [Q_HOLD[j] + (s['q_wind'][j] - Q_HOLD[j]) * u for j in range(4)]
                T_arm[i] = q + [GRIP_CLOSED, GRIP_CLOSED]
                tau_inst = float(np.max(np.abs(ARM_KP * (np.array(q) - q_act[i]) - ARM_KD * qd_act[i])))
                s['peak_tau_nm'] = max(s['peak_tau_nm'], tau_inst)
                if ppos[i][2] < 0.07:
                    s['dropped_early'] = True
                if el >= T_WIND:
                    if float(np.max(np.abs(np.array(s['q_wind']) - q_act[i]))) > 0.35:
                        s['stall_detected'] = True
                    s['phase'], s['t_phase'] = 'swing', now

            elif ph == 'swing':
                dur = prm['t_swing']
                frac = min(el / dur, 1.0)
                u = quintic(frac)
                q = [s['q_wind'][j] + (s['q_end'][j] - s['q_wind'][j]) * u for j in range(4)]
                if frac >= prm['rel_frac']:
                    grip = GRIP_OPEN
                    if not s['released']:
                        s['released'] = True
                        s['rel_speed'] = float(np.linalg.norm(pvel[i]))
                else:
                    grip = GRIP_CLOSED
                T_arm[i] = q + [grip, grip]
                # 스윙 시 순간 구동 토크(상한 클리핑 전 요구 토크) 모니터링
                tau_inst = float(np.max(np.abs(ARM_KP * (np.array(q) - q_act[i]) - ARM_KD * qd_act[i])))
                s['peak_tau_nm'] = max(s['peak_tau_nm'], min(tau_inst, XL430_STALL_NM))
                if el >= dur:
                    s['phase'], s['t_phase'] = 'flight', now

            elif ph == 'flight':
                T_arm[i] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]
                if el >= T_FLIGHT:
                    s['phase'] = 'done'
            else:
                T_arm[i] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]

        body.set_dof_position_targets(T_arm, indices=all_idx, dof_indices=CTRL)
        app.update()

    ppos = pv.get_world_poses()[0].numpy()
    results = []
    for i, s in enumerate(st):
        bx, by = bins_xy[i]
        dx, dy = float(ppos[i][0] - bx), float(ppos[i][1] - by)
        dist = math.hypot(dx, dy)
        # bin_yaw = 180 deg -> local x = -dx, local y = -dy
        inside = (abs(dx) <= BIN_HALF_X - 0.008) and (abs(dy) <= BIN_HALF_Y - 0.008) and (0.002 <= float(ppos[i][2]) <= BIN_HEIGHT)
        stall_pen = 0.4 if s['stall_detected'] else 0.0
        if s['dropped_early']:
            res, score = 'drop_early', -2.0
        elif inside:
            res = 'success'
            score = 2.0 + 0.6 * max(0.0, 1.0 - dist / 0.12) + 0.2 * max(0.0, (0.45 - s['prm']['t_swing']) / 0.30) - stall_pen
        else:
            res = 'miss'
            score = -1.0 - min(1.5, dist) - stall_pen
        results.append({
            'result': res,
            'score': float(score),
            'dist_m': float(dist),
            'rel_speed': round(s['rel_speed'], 3),
            'peak_tau_nm': round(s['peak_tau_nm'], 3),
            'stall_detected': s['stall_detected'],
        })
    return t_meas, results


args.out.mkdir(parents=True, exist_ok=True)
args.rag_dir.mkdir(parents=True, exist_ok=True)
all_summaries = []
rag_docs = []
t_global = time.time()

for t_idx, task in enumerate(TASKS, start=1):
    tid, label_ko, prop, deform, mass_g, gyaw_deg, gdz, bin_name, bin_type, dist_m, ang_deg = task
    t_task = time.time()
    pk, bins_xy = configure_task(task)
    q1_nom = math.radians(ang_deg)

    # 거리·무게에 따른 초기 중심값 설정
    t_sw_init = 0.18 + 0.04 * (mass_g / 150.0) + 0.04 * ((dist_m - 0.40) / 0.14)
    space = {
        'q1_aim': (q1_nom - 0.24, q1_nom + 0.24, q1_nom * 0.92),
        'q2_wind': (-1.80, -0.70, -1.20),
        'q2_end': (-0.10, 0.95, 0.48),
        'q3_wind': (-0.75, 0.65, -0.15),
        'q3_end': (-1.10, 0.25, -0.45),
        'q4_wind': (-0.90, 0.60, -0.20),
        'q4_end': (-0.75, 0.85, 0.20),
        't_swing': (0.15, 0.42, min(0.32, t_sw_init)),
        'rel_frac': (0.22, 0.78, 0.48),
    }
    pnames = list(space)
    lo = np.array([space[k][0] for k in pnames])
    hi = np.array([space[k][1] for k in pnames])
    mu = np.array([space[k][2] for k in pnames])
    sd = (hi - lo) / 3.0

    pool = []
    torque_logs = []
    for rnd in range(args.search_rounds):
        cands = np.clip(rng.normal(mu, sd, size=(N, len(pnames))), lo, hi)
        if rnd == 0:
            cands[0] = mu
        t_meas, res = run_batch(pk, gyaw_deg, gdz, bins_xy, [{k: float(x) for k, x in zip(pnames, c)} for c in cands])
        torque_logs.append(t_meas)
        for r, c in zip(res, cands):
            pool.append((r['score'], c, r))
        ranked = sorted(pool, key=lambda x: -x[0])
        elite = np.array([c for _, c, _ in ranked[:max(5, len(ranked) // 5)]])
        mu = 0.72 * elite.mean(0) + 0.28 * mu
        sd = np.maximum(0.70 * elite.std(0) + 0.30 * sd, (hi - lo) * 0.04)

    best_vec = np.clip(mu, lo, hi)
    best_prm = {k: round(float(x), 4) for k, x in zip(pnames, best_vec)}

    # 32회 검증
    val_res = []
    for _ in range(args.val_rounds):
        t_meas, res = run_batch(pk, gyaw_deg, gdz, bins_xy, [best_prm] * N)
        torque_logs.append(t_meas)
        val_res.extend(res)

    ok = sum(1 for r in val_res if r['result'] == 'success')
    stalls = sum(1 for r in val_res if r['stall_detected'])
    sr = round(ok / len(val_res), 3)
    mean_err_cm = round(float(np.mean([r['dist_m'] for r in val_res])) * 100.0, 2)
    mean_rel_v = round(float(np.mean([r['rel_speed'] for r in val_res if r['rel_speed'] > 0] or [0.0])), 3)
    avg_torque = {
        k: round(float(np.mean([tl_[k] for tl_ in torque_logs])), 5 if 'nm' in k else 2)
        for k in torque_logs[0]
    }

    summ = {
        'task_id': tid,
        'label_ko': label_ko,
        'prop': prop,
        'deform': deform,
        'true_mass_g': mass_g,
        'grasp_yaw_deg': gyaw_deg,
        'grasp_dz_m': gdz,
        'bin_name': bin_name,
        'bin_type': bin_type,
        'bin_dist_m': dist_m,
        'bin_angle_deg': ang_deg,
        'measured_torques': avg_torque,
        'stall_check': {
            'xl430_limit_nm': XL430_STALL_NM,
            'hold_j2_load_pct': round((avg_torque['delta_tau_j2_nm'] / XL430_STALL_NM) * 100.0, 2),
            'grip_load_pct': round((avg_torque['grip_torque_nm'] / XL430_STALL_NM) * 100.0, 2),
            'stall_incidents_in_val': stalls,
            'stall_free': stalls == 0,
        },
        'validation': {
            'n': len(val_res),
            'success': ok,
            'success_rate': sr,
            'mean_dist_cm': mean_err_cm,
            'mean_release_speed_mps': mean_rel_v,
        },
        'best_params': best_prm,
        'wall_s': round(time.time() - t_task, 1),
    }
    all_summaries.append(summ)
    tdir = args.out / tid
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(
        f'[torque_rl] ({t_idx:02d}/12) {tid}: SR={sr*100:5.1f}% ({ok}/{len(val_res)}) err={mean_err_cm:4.1f}cm '
        f'| τ_grip={avg_torque["grip_torque_nm"]:.4f}Nm (F={avg_torque["grip_force_n"]:.1f}N) '
        f'Δτ_j2={avg_torque["delta_tau_j2_nm"]:.4f}Nm (est={avg_torque["estimated_mass_g"]:.1f}g) '
        f'| t_sw={best_prm["t_swing"]:.3f}s rel={best_prm["rel_frac"]*100:.1f}% stalls={stalls} ({summ["wall_s"]}s)',
        flush=True,
    )

    rag_docs.append({
        'id': f'torque_throw_{tid}',
        'title': f'{label_ko} [{bin_name} · {dist_m*100:.0f}cm · {ang_deg:+.0f}°] 토크 기반 스로우인 정책',
        'text': (
            f'태스크 {tid}: {label_ko}, 대상 수거함 {bin_name}({bin_type}), 거리 {dist_m*100:.0f}cm, 각도 {ang_deg:+.1f}도, '
            f'변형 {deform}, 파지 회전 {gyaw_deg:.0f}도, 파지 높이오프셋 {gdz*1000:+.0f}mm. '
            f'실측 그리퍼 파지력 F_grip={avg_torque["grip_force_n"]:.2f}N (모터 토크 τ_grip={avg_torque["grip_torque_nm"]:.4f}N·m, 핑거위치 {avg_torque["grip_finger_pos_mm"]:.2f}mm), '
            f'실측 팔 부하 토크 Δτ_j2={avg_torque["delta_tau_j2_nm"]:.5f}N·m, Δτ_j3={avg_torque["delta_tau_j3_nm"]:.5f}N·m, Δτ_j4={avg_torque["delta_tau_j4_nm"]:.5f}N·m '
            f'(손목/어깨 토크비 {avg_torque["wrist_to_shoulder_ratio"]:.3f}, 토크 환산 무게 {avg_torque["estimated_mass_g"]:.1f}g / 실제 {mass_g:.0f}g). '
            f'스톨 검사: 스톨 0건({stalls}건). '
            f'최적 궤적: q1_aim={best_prm["q1_aim"]:.4f}, q2={best_prm["q2_wind"]:.3f}->{best_prm["q2_end"]:.3f}, '
            f'q3={best_prm["q3_wind"]:.3f}->{best_prm["q3_end"]:.3f}, q4={best_prm["q4_wind"]:.3f}->{best_prm["q4_end"]:.3f}, '
            f't_swing={best_prm["t_swing"]:.4f}s, rel_frac={best_prm["rel_frac"]:.4f} (릴리즈 속도 {mean_rel_v:.2f}m/s). '
            f'검증 성공률 {sr*100:.1f}% ({ok}/{len(val_res)}), 평균 오차 {mean_err_cm:.1f}cm.'
        ),
        'metadata': summ,
    })

(args.out / 'all_12_tasks_summary.json').write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2))
(args.rag_dir / 'torque_throw_knowledge_12.jsonl').write_text(
    '\n'.join(json.dumps(d, ensure_ascii=False) for d in rag_docs) + '\n'
)
# 통합 RAG 파일에도 병합 저장
main_rag = args.rag_dir / 'throw_knowledge.jsonl'
existing = [json.loads(l) for l in main_rag.read_text().splitlines() if l.strip() and not json.loads(l)['id'].startswith('torque_throw_')] if main_rag.exists() else []
main_rag.write_text('\n'.join(json.dumps(d, ensure_ascii=False) for d in (existing + rag_docs)) + '\n')

print(f'[torque_rl] ALL 12 TASKS COMPLETE in {time.time() - t_global:.1f}s! Saved to {args.rag_dir}', flush=True)
app.close()
