"""12종 미세 다변화 태스크에서 실제 물리 시뮬레이션 성공(PLACED_IN_BIN) 에피소드만 수집하여
VLA(Vision-Language-Action) 및 두뇌 서버(GraspRag SQLite + FTS5)가 즉시 실행할 수 있는
정밀 RAG 성공 데이터셋을 생성·적재한다.

각 성공 에피소드에 포함되는 VLA 필수 물리량:
  1. 투척 위치(throw_base_pose): 정식 아레나 월드 좌표(sim_m), 남서 코너 원점 좌표(arena_m), 수거함 거리·방위각, 바퀴 고정 상태
  2. 관절 각도(joint_angles): 파지(q_hold) → 와인드업(q_windup) → 릴리즈 순간 실측 각도(q_release_actual) → 팔로우스루(q_follow_through)
  3. 관절 각속도(joint_angular_velocities): 스윙 최대 각속도(qd_peak_actual_rad_s), 그리퍼 오픈 순간 실측 각속도(qd_release_actual_rad_s)
  4. 그리퍼·팔 토크 및 개방 조건(gripper_and_torque_release):
     - 파지 시 실측 그리퍼 위치(m), 압축 변위(m), 파지력(N), 그리퍼 모터 토크(τ_grip N·m)
     - 팔 3관절 중력 부하 토크 변화량(Δτ_j2, Δτ_j3, Δτ_j4 N·m) 및 토크 환산 무게(g)
     - 개방 트리거: 시간 기준(release_time_s, rel_frac) + 관절 위치/속도 트리거(q2 >= q2_release_rad & qd2 >= 0.8*qd2_release) + 즉시 스텝 오픈(-0.0084m -> +0.0190m)
  5. VLA 50Hz 시계열 액션 청크(vla_action_chunk_50hz): 20ms 간격 [t_s, q1, q2, q3, q4, grip_cmd_m, qd1, qd2, qd3, qd4]
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(REPO_DIR / 'learning/brain'))
import grasp_rag  # noqa: E402

SUMMARIES_PATH = Path('/home/pa12/factory/throw_opt_torque12/all_12_tasks_summary.json')
RAG_DIR = Path('/home/pa12/factory/throw_rag')
ROBOT_USD = Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda'

all_tasks = json.loads(SUMMARIES_PATH.read_text())
layout_data = json.loads((SIM_DIR / 'config/project3_arena_single_layout.json').read_text())
props_cfg = json.loads((SIM_DIR / 'config/mission_props.json').read_text())
OX_M, OY_M = layout_data['sets']['set_1']['origin_sim_m']  # [-0.931, -1.101]
BIN_MAP = {
    b['name']: {
        'tag_id': b['tag_id'],
        'bin_type': b['bin_type'],
        'xy_sim_m': [round(OX_M + b['xy_mm'][0] / 1000.0, 4), round(OY_M + b['xy_mm'][1] / 1000.0, 4)],
        'xy_arena_m': [round(b['xy_mm'][0] / 1000.0, 4), round(b['xy_mm'][1] / 1000.0, 4)],
        'yaw_deg': float(b['yaw_deg']),
    }
    for b in props_cfg['bins']
}
PROP_TO_KIND = {'can_slim': 'can', 'pet_bottle': 'bottle', 'paper_pack': 'carton'}
K_EMP_J2 = 0.000320

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'width': 1280, 'height': 960})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

carb.settings.get_settings().set('/app/runLoops/main/rateLimitEnabled', False)

ARM_KP, ARM_KD = 45.0, 1.8
GRIP_KP, GRIP_PINION_R = 1200.0, 0.014
XL430_STALL_NM = 1.50
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
BIN_HALF_X, BIN_HALF_Y, BIN_HEIGHT = 0.095, 0.120, 0.160
N = 16


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def dquintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 30.0 * s * s * (1.0 - 2.0 * s + s * s)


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

floor_mat = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/floor')
UsdPhysics.MaterialAPI.Apply(floor_mat.GetPrim()).CreateStaticFrictionAttr(0.7)
UsdPhysics.MaterialAPI.Apply(floor_mat.GetPrim()).CreateDynamicFrictionAttr(0.7)
ground = UsdGeom.Cube.Define(stage, '/World/Ground')
ground.CreateSizeAttr(1.0)
UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(200, 200, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(floor_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

finger = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/finger')
UsdPhysics.MaterialAPI.Apply(finger.GetPrim()).CreateStaticFrictionAttr(1.4)
UsdPhysics.MaterialAPI.Apply(finger.GetPrim()).CreateDynamicFrictionAttr(1.4)
PhysxSchema.PhysxMaterialAPI.Apply(finger.GetPrim()).CreateFrictionCombineModeAttr('max')

SPACING = 2.4
origins = [((i % 4) * SPACING, (i // 4) * SPACING) for i in range(N)]
PROP_KEYS = sorted({(t['prop'], t['deform']) for t in all_tasks})
roots, bin_xfs = [], []
prop_prims = {pk: [] for pk in PROP_KEYS}
prop_paths = {pk: [] for pk in PROP_KEYS}

for i, (ox, oy) in enumerate(origins):
    r = stage.DefinePrim(f'/World/Env_{i}/Robot', 'Xform')
    r.GetReferences().AddReference(str(ROBOT_USD.resolve()))
    UsdGeom.Xformable(r).AddTranslateOp().Set(Gf.Vec3d(ox, oy, 0.002))
    prims = list(Usd.PrimRange(r))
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
    roots.append(str(next(q for q in prims if q.HasAPI(UsdPhysics.ArticulationRootAPI)).GetPath()))
    fj = UsdPhysics.FixedJoint.Define(stage, f'/World/Env_{i}/Anchor')
    fj.CreateBody1Rel().SetTargets([Sdf.Path(roots[-1])])
    fj.CreateLocalPos0Attr(Gf.Vec3f(ox, oy, 0.002))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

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
        prop_paths[(pn, dfm)].append(str(kp.GetPath()))

    b = stage.DefinePrim(f'/World/Env_{i}/Bin', 'Xform')
    b.GetReferences().AddReference(str((SIM_DIR / 'models/props/recycle_bin.usda').resolve()))
    bxf = UsdGeom.Xformable(b)
    t_op = bxf.AddTranslateOp()
    r_op = bxf.AddRotateZOp()
    t_op.Set(Gf.Vec3d(ox + 0.45, oy, 0.0))
    r_op.Set(180.0)
    bin_xfs.append((t_op, r_op))

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(12):
    app.update()

body = Articulation(roots)
prop_views = {pk: RigidPrim(prop_paths[pk]) for pk in PROP_KEYS}
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
CTRL = ARM + GRIP
all_idx = list(range(N))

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

# 무부하 기준 토크 계측
tgt_empty = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1))
body.set_dof_positions(tgt_empty, indices=all_idx, dof_indices=CTRL)
body.set_dof_velocities(np.zeros((N, 6)), indices=all_idx, dof_indices=CTRL)
body.set_dof_position_targets(tgt_empty, indices=all_idx, dof_indices=CTRL)
t0 = tl.get_current_time()
while tl.get_current_time() - t0 < 0.35:
    app.update()
TAU_EMPTY = ARM_KP * (np.array(Q_HOLD) - body.get_dof_positions().numpy()[:, ARM].mean(axis=0))

rng = np.random.default_rng(777)
vla_records = []
grasp_rag_records = []
ts_now = datetime.now().strftime('%Y-%m-%dT%H:%M:%S')


def build_50hz_vla_chunk(prm: dict) -> list[dict]:
    """VLA(SmolVLA / ACT / ActionAdapter)가 직접 추종 가능한 50Hz(dt=0.02s) 명령 시퀀스 생성."""
    q_w = [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']]
    q_e = [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']]
    T_HOLD, T_WIND, T_SW, T_POST = 0.20, 0.60, prm['t_swing'], 0.30
    total_t = T_HOLD + T_WIND + T_SW + T_POST
    chunk = []
    t = 0.0
    while t <= total_t + 1e-6:
        if t < T_HOLD:
            ph = 'hold_measure_torque'
            q = list(Q_HOLD)
            qd = [0.0, 0.0, 0.0, 0.0]
            g = GRIP_CLOSED
        elif t < T_HOLD + T_WIND:
            ph = 'aim_and_overhead_windup'
            s = (t - T_HOLD) / T_WIND
            u, du = quintic(s), dquintic(s) / T_WIND
            q = [Q_HOLD[j] + (q_w[j] - Q_HOLD[j]) * u for j in range(4)]
            qd = [(q_w[j] - Q_HOLD[j]) * du for j in range(4)]
            g = GRIP_CLOSED
        elif t < T_HOLD + T_WIND + T_SW:
            s = (t - T_HOLD - T_WIND) / T_SW
            u, du = quintic(s), dquintic(s) / T_SW
            q = [q_w[j] + (q_e[j] - q_w[j]) * u for j in range(4)]
            qd = [(q_e[j] - q_w[j]) * du for j in range(4)]
            if s >= prm['rel_frac']:
                ph = 'swing_gripper_snap_open'
                g = GRIP_OPEN
            else:
                ph = 'swing_accelerate_closed'
                g = GRIP_CLOSED
        else:
            ph = 'follow_through_hold'
            q = list(q_e)
            qd = [0.0, 0.0, 0.0, 0.0]
            g = GRIP_OPEN
        chunk.append({
            't_s': round(t, 3),
            'phase': ph,
            'q_cmd_rad': [round(v, 4) for v in q],
            'qd_ref_rad_s': [round(v, 3) for v in qd],
            'gripper_cmd_m': round(g, 4),
        })
        t += 0.02
    return chunk


for tinfo in all_tasks:
    tid = tinfo['task_id']
    prop = tinfo['prop']
    deform = tinfo['deform']
    pk = (prop, deform)
    mass_g = tinfo['true_mass_g']
    gyaw_deg = tinfo['grasp_yaw_deg']
    gdz = tinfo['grasp_dz_m']
    bname = tinfo['bin_name']
    bmeta = BIN_MAP[bname]
    base_dist = tinfo['bin_dist_m']
    base_ang = tinfo['bin_angle_deg']
    prm = tinfo['best_params']

    # 비활성 소품 대기
    for k_idx, opk in enumerate(PROP_KEYS):
        if opk != pk:
            P = np.array([[origins[i][0] - 0.85, origins[i][1] - 0.7 + 0.16 * k_idx, 0.04] for i in all_idx])
            prop_views[opk].set_world_poses(positions=P, orientations=np.tile([1, 0, 0, 0], (N, 1)), indices=all_idx)
            prop_views[opk].set_velocities(linear_velocities=np.zeros((N, 3)), angular_velocities=np.zeros((N, 3)), indices=all_idx)

    # 16개 병렬 환경마다 미세 위치·무게·파지편차(±1.5cm, ±1.5°, ±4% 무게, ±2mm 파지오프셋)를 주어 다양한 실전 성공 에피소드 수확!
    env_specs = []
    bins_xy = []
    masses = []
    for i, (ox, oy) in enumerate(origins):
        d_jit = base_dist if i == 0 else float(base_dist + rng.uniform(-0.015, 0.015))
        a_jit = base_ang if i == 0 else float(base_ang + rng.uniform(-1.8, 1.8))
        m_jit = mass_g if i == 0 else float(mass_g * rng.uniform(0.96, 1.04))
        dz_jit = gdz if i == 0 else float(gdz + rng.uniform(-0.002, 0.002))
        # 각도 미세 변화만큼 q1_aim 자동 보정
        p_env = dict(prm)
        p_env['q1_aim'] = round(float(prm['q1_aim'] + math.radians(a_jit - base_ang) * 0.92), 4)

        arad = math.radians(a_jit)
        bdx, bdy = d_jit * math.cos(arad), d_jit * math.sin(arad)
        t_op, r_op = bin_xfs[i]
        t_op.Set(Gf.Vec3d(ox + bdx, oy + bdy, 0.0))
        r_op.Set(180.0)
        bins_xy.append((ox + bdx, oy + bdy))
        masses.append(m_jit / 1000.0)
        UsdPhysics.MassAPI(prop_prims[pk][i]).GetMassAttr().Set(m_jit / 1000.0)
        env_specs.append({'dist_m': d_jit, 'ang_deg': a_jit, 'mass_g': m_jit, 'gdz_m': dz_jit, 'prm': p_env})

    try:
        prop_views[pk].set_masses(masses=np.array(masses, dtype=np.float32).reshape(N, 1), indices=all_idx)
    except Exception:
        pass

    # 파지 및 환경별 개별 토크 실측
    tgt_open = np.tile(np.array(Q_HOLD + [GRIP_OPEN, GRIP_OPEN]), (N, 1))
    body.set_dof_positions(tgt_open, indices=all_idx, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((N, 6)), indices=all_idx, dof_indices=CTRL)
    body.set_dof_position_targets(tgt_open, indices=all_idx, dof_indices=CTRL)
    for _ in range(6):
        app.update()

    pl = ee_l_view.get_world_poses()[0].numpy()
    pr = ee_r_view.get_world_poses()[0].numpy()
    hy = math.radians(gyaw_deg) * 0.5
    P_pack = np.array([[0.5 * (pl[i][0] + pr[i][0]) + 0.012, 0.5 * (pl[i][1] + pr[i][1]), 0.5 * (pl[i][2] + pr[i][2]) + env_specs[i]['gdz_m']] for i in all_idx])
    Q_pack = np.tile([math.cos(hy), 0.0, 0.0, math.sin(hy)], (N, 1))
    pv = prop_views[pk]
    pv.set_world_poses(positions=P_pack, orientations=Q_pack, indices=all_idx)
    pv.set_velocities(linear_velocities=np.zeros((N, 3)), angular_velocities=np.zeros((N, 3)), indices=all_idx)

    body.set_dof_position_targets(np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1)), indices=all_idx, dof_indices=CTRL)
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.35:
        app.update()

    dof_hold = body.get_dof_positions().numpy()
    per_env_torque = []
    for i in all_idx:
        tau_h = ARM_KP * (np.array(Q_HOLD) - dof_hold[i, ARM])
        dtau = np.abs(tau_h - TAU_EMPTY)
        g_pos = float(0.5 * (dof_hold[i, GRIP[0]] + dof_hold[i, GRIP[1]]))
        g_def = max(0.0, g_pos - GRIP_CLOSED)
        f_grip = GRIP_KP * g_def
        tau_grip = f_grip * GRIP_PINION_R
        per_env_torque.append({
            'gripper_measured_pos_m': round(g_pos, 5),
            'gripper_squeeze_deflection_m': round(g_def, 5),
            'gripper_holding_force_n': round(f_grip, 2),
            'gripper_motor_torque_nm': round(tau_grip, 4),
            'delta_tau_j2_nm': round(float(dtau[1]), 5),
            'delta_tau_j3_nm': round(float(dtau[2]), 5),
            'delta_tau_j4_nm': round(float(dtau[3]), 5),
            'torque_estimated_mass_g': round(float(dtau[1]) / K_EMP_J2, 1),
        })

    # 투척 시뮬레이션 및 릴리즈 순간 실측 각도·각속도·손끝 위치·비행 속도 캡처
    t_start = tl.get_current_time()
    T_WIND, T_FLIGHT = 0.60, 1.55
    st = []
    for i in all_idx:
        pe = env_specs[i]['prm']
        st.append({
            'q_wind': [pe['q1_aim'], pe['q2_wind'], pe['q3_wind'], pe['q4_wind']],
            'q_end': [pe['q1_aim'], pe['q2_end'], pe['q3_end'], pe['q4_end']],
            'phase': 'wind',
            't_phase': t_start,
            'released': False,
            'q_rel_act': None,
            'qd_rel_act': None,
            'qd_peak_act': np.zeros(4),
            'ee_rel_local': None,
            'item_rel_vel': None,
            'rel_time_in_swing_s': None,
            'peak_tau_nm': 0.0,
            'stall': False,
        })

    while any(s['phase'] != 'done' for s in st):
        now = tl.get_current_time()
        q_act = body.get_dof_positions().numpy()[:, ARM]
        qd_act = body.get_dof_velocities().numpy()[:, ARM]
        pvel = pv.get_velocities()[0].numpy()
        el_pos = ee_l_view.get_world_poses()[0].numpy()
        er_pos = ee_r_view.get_world_poses()[0].numpy()
        T_arm = np.zeros((N, 6))

        for i, s in enumerate(st):
            pe = env_specs[i]['prm']
            el = now - s['t_phase']
            s['qd_peak_act'] = np.maximum(s['qd_peak_act'], np.abs(qd_act[i]))
            if s['phase'] == 'wind':
                u = quintic(el / T_WIND)
                q = [Q_HOLD[j] + (s['q_wind'][j] - Q_HOLD[j]) * u for j in range(4)]
                T_arm[i] = q + [GRIP_CLOSED, GRIP_CLOSED]
                tau_i = float(np.max(np.abs(ARM_KP * (np.array(q) - q_act[i]) - ARM_KD * qd_act[i])))
                s['peak_tau_nm'] = max(s['peak_tau_nm'], min(tau_i, XL430_STALL_NM))
                if el >= T_WIND:
                    if float(np.max(np.abs(np.array(s['q_wind']) - q_act[i]))) > 0.35:
                        s['stall'] = True
                    s['phase'], s['t_phase'] = 'swing', now
            elif s['phase'] == 'swing':
                dur = pe['t_swing']
                frac = min(el / dur, 1.0)
                u = quintic(frac)
                q = [s['q_wind'][j] + (s['q_end'][j] - s['q_wind'][j]) * u for j in range(4)]
                if frac >= pe['rel_frac']:
                    g = GRIP_OPEN
                    if not s['released']:
                        s['released'] = True
                        s['rel_time_in_swing_s'] = round(el, 4)
                        s['q_rel_act'] = [round(float(v), 4) for v in q_act[i]]
                        s['qd_rel_act'] = [round(float(v), 3) for v in qd_act[i]]
                        mid_ee = 0.5 * (el_pos[i] + er_pos[i]) - np.array([origins[i][0], origins[i][1], 0.002])
                        s['ee_rel_local'] = [round(float(v), 4) for v in mid_ee]
                        s['item_rel_vel'] = [round(float(v), 3) for v in pvel[i]]
                else:
                    g = GRIP_CLOSED
                T_arm[i] = q + [g, g]
                tau_i = float(np.max(np.abs(ARM_KP * (np.array(q) - q_act[i]) - ARM_KD * qd_act[i])))
                s['peak_tau_nm'] = max(s['peak_tau_nm'], min(tau_i, XL430_STALL_NM))
                if el >= dur:
                    s['phase'], s['t_phase'] = 'flight', now
            elif s['phase'] == 'flight':
                T_arm[i] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]
                if el >= T_FLIGHT:
                    s['phase'] = 'done'
            else:
                T_arm[i] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]

        body.set_dof_position_targets(T_arm, indices=all_idx, dof_indices=CTRL)
        app.update()

    ppos = pv.get_world_poses()[0].numpy()
    saved_cnt = 0
    chunk_50hz = build_50hz_vla_chunk(prm)

    for i, s in enumerate(st):
        bx_e, by_e = bins_xy[i]
        dx, dy = float(ppos[i][0] - bx_e), float(ppos[i][1] - by_e)
        err_m = math.hypot(dx, dy)
        inside = (abs(dx) <= BIN_HALF_X - 0.008) and (abs(dy) <= BIN_HALF_Y - 0.008) and (0.002 <= float(ppos[i][2]) <= BIN_HEIGHT)
        if not inside or s['stall'] or s['q_rel_act'] is None:
            continue

        saved_cnt += 1
        esp = env_specs[i]
        pe = esp['prm']
        mt = per_env_torque[i]

        # 정식 아레나 맵 좌표로 변환 (로봇 북향 yaw = +90도 = pi/2 rad)
        bx_sim, by_sim = bmeta['xy_sim_m']
        arad = math.radians(esp['ang_deg'])
        rx_sim = round(bx_sim + esp['dist_m'] * math.sin(arad), 4)
        ry_sim = round(by_sim - esp['dist_m'] * math.cos(arad), 4)
        rx_arena = round(rx_sim - OX_M, 4)
        ry_arena = round(ry_sim - OY_M, 4)
        ryaw_rad = round(math.pi / 2.0, 4)

        vx_l, vy_l, vz_l = s['item_rel_vel']
        v_horiz = math.hypot(vx_l, vy_l)
        v_speed = round(math.sqrt(vx_l**2 + vy_l**2 + vz_l**2), 3)
        elev_deg = round(math.degrees(math.atan2(vz_l, max(1e-5, v_horiz))), 1)

        ep_id = f'throw-{tid}-s{saved_cnt:02d}'
        kind = PROP_TO_KIND[prop]

        instruction_ko = (
            f"{tinfo['label_ko']} 수거함({bname}, 태그 {bmeta['tag_id']}) 오버헤드 스로우인 투입: "
            f"아레나 위치 ({rx_sim:+.3f}, {ry_sim:+.3f})m yaw=90°(바퀴 고정, 거리 {esp['dist_m']*100:.1f}cm, 방위각 {esp['ang_deg']:+.1f}°)에서 "
            f"그리퍼 파지 토크 {mt['gripper_motor_torque_nm']:.4f}N·m({mt['gripper_holding_force_n']:.1f}N, 핑거 {mt['gripper_measured_pos_m']*1000:.2f}mm) 및 "
            f"joint2 부하 토크 Δτ={mt['delta_tau_j2_nm']:.5f}N·m(추정 무게 {mt['torque_estimated_mass_g']:.1f}g) 확인 후, "
            f"팔 조준 q1={pe['q1_aim']:+.4f}rad, 백스윙 [{pe['q1_aim']:+.3f}, {pe['q2_wind']:+.3f}, {pe['q3_wind']:+.3f}, {pe['q4_wind']:+.3f}]rad에서 "
            f"{pe['t_swing']:.3f}s 동안 [{pe['q1_aim']:+.3f}, {pe['q2_end']:+.3f}, {pe['q3_end']:+.3f}, {pe['q4_end']:+.3f}]rad로 휘두르며 "
            f"스윙 {pe['rel_frac']*100:.1f}%({s['rel_time_in_swing_s']*1000:.1f}ms, 실측 q_rel={s['q_rel_act']}, 각속도 qd_rel={s['qd_rel_act']}rad/s) 시점에 "
            f"그리퍼를 -0.0084m에서 +0.0190m로 즉시 스텝 개방하여 발사(속도 {v_speed:.2f}m/s, 발사각 {elev_deg:.1f}°)."
        )

        full_record = {
            'episode_id': ep_id,
            'timestamp': ts_now,
            'action_type': 'OVERHEAD_THROW_IN_BIN',
            'grasp_result': 'PLACED_IN_BIN',
            'arm_mode': 'vla_torque_overhead_throw',
            'target_kind': kind,
            'prop_asset': prop,
            'deform_variant': deform,
            'pose_type': 'upright' if gyaw_deg == 0.0 else 'lying',
            'matched_bin_tag': bmeta['tag_id'],
            'matched_bin_name': bname,
            'attempts': 1,
            'estops': 0,
            'dry_run': False,
            'instruction': instruction_ko,
            # GraspRag 호환 필드
            'odom_pose': {'x': rx_arena, 'y': ry_arena, 'yaw': ryaw_rad},
            'approach_base_xyzyaw': [round(esp['dist_m'], 4), round(math.radians(esp['ang_deg']), 4), round(s['ee_rel_local'][2], 4), ryaw_rad],
            'gripper_m': mt['gripper_measured_pos_m'],
            'height_m': round(s['ee_rel_local'][2], 4),
            'joint_waypoints': [
                list(Q_HOLD),
                [round(v, 4) for v in s['q_wind']],
                s['q_rel_act'],
                [round(v, 4) for v in s['q_end']],
            ],
            # 1) 어디 위치에서 던지는지
            'throw_base_pose': {
                'arena_sim_xy_yaw': {'x_m': rx_sim, 'y_m': ry_sim, 'yaw_rad': ryaw_rad, 'yaw_deg': 90.0},
                'arena_sw_origin_xy_yaw': {'x_m': rx_arena, 'y_m': ry_arena, 'yaw_rad': ryaw_rad, 'yaw_deg': 90.0},
                'bin_xy_sim_m': bmeta['xy_sim_m'],
                'bin_xy_arena_m': bmeta['xy_arena_m'],
                'throw_distance_m': round(esp['dist_m'], 4),
                'relative_bearing_deg': round(esp['ang_deg'], 2),
                'relative_bearing_rad': round(arad, 4),
                'wheel_velocity_cmd_rad_s': [0.0, 0.0],
                'wheel_locked_stationary': True,
            },
            # 2) 어떤 각도로 던지는지
            'throw_joint_angles': {
                'q_hold_rad': list(Q_HOLD),
                'q_windup_rad': [round(v, 4) for v in s['q_wind']],
                'q_windup_deg': [round(math.degrees(v), 2) for v in s['q_wind']],
                'q_release_actual_rad': s['q_rel_act'],
                'q_release_actual_deg': [round(math.degrees(v), 2) for v in s['q_rel_act']],
                'q_follow_through_rad': [round(v, 4) for v in s['q_end']],
                'q_follow_through_deg': [round(math.degrees(v), 2) for v in s['q_end']],
                'ee_release_pos_base_link_m': s['ee_rel_local'],
            },
            # 3) 어떤 각속도로 던지는지
            'throw_angular_velocities': {
                'swing_duration_s': pe['t_swing'],
                'trajectory_profile': 'quintic_minimum_jerk',
                'qd_release_actual_rad_s': s['qd_rel_act'],
                'qd_peak_actual_rad_s': [round(float(v), 3) for v in s['qd_peak_act']],
                'projectile_release_vel_base_mps': s['item_rel_vel'],
                'projectile_release_speed_mps': v_speed,
                'projectile_launch_elevation_deg': elev_deg,
                'peak_motor_torque_nm': round(s['peak_tau_nm'], 3),
                'xl430_stall_limit_nm': XL430_STALL_NM,
                'stall_free': True,
            },
            # 4) 어떤 그리퍼·팔 토크에서 어떻게 열어서 던지는지
            'gripper_and_torque_release': {
                **mt,
                'true_mass_g': round(esp['mass_g'], 1),
                'grasp_yaw_deg': gyaw_deg,
                'grasp_vertical_offset_m': round(esp['gdz_m'], 4),
                'gripper_closed_cmd_m': GRIP_CLOSED,
                'gripper_open_cmd_m': GRIP_OPEN,
                'open_mode': 'instant_step_open_at_release_trigger',
                'release_phase_fraction': pe['rel_frac'],
                'release_time_from_swing_start_s': s['rel_time_in_swing_s'],
                'vla_joint2_position_trigger_rad': s['q_rel_act'][1],
                'vla_joint2_min_vel_trigger_rad_s': round(0.80 * s['qd_rel_act'][1], 3),
            },
            # 5) 착탄 검증 결과
            'landing_verification': {
                'placed_in_bin': True,
                'landing_error_from_bin_center_cm': round(err_m * 100.0, 2),
                'landing_offset_xy_m': [round(dx, 4), round(dy, 4)],
            },
            # 6) VLA 50Hz 시계열 액션 청크 (대표 에피소드 i==0에는 전체 포함, 나머지는 파라미터 공유)
            'vla_action_chunk_50hz': chunk_50hz if saved_cnt == 1 else f'ref:throw-{tid}-s01',
        }
        vla_records.append(full_record)
        grasp_rag_records.append(full_record)

    print(f'[harvest] {tid}: harvested {saved_cnt}/{N} verified physical PLACED_IN_BIN episodes', flush=True)

# 1. VLA 전용 정밀 성공 RAG JSONL 저장
RAG_DIR.mkdir(parents=True, exist_ok=True)
vla_jsonl = RAG_DIR / 'vla_throw_rag_success.jsonl'
vla_jsonl.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in vla_records) + '\n')

# 2. 3개 SQLite GraspRag DB에 모두 정식 Ingest (독립 DB + PC 두뇌 서버 기본 DB + 디지털 트윈 미션 DB)
target_dbs = [
    RAG_DIR / 'grasp_rag_throw_success.db',
    Path.home() / 'waffle_mpx/learning_runs/grasp_rag/grasp_rag.db',
    Path.home() / '.cache/factrio/twin/rag/grasp_rag.db',
]
for db_p in target_dbs:
    store = grasp_rag.GraspRag(db_p)
    cnt = store.ingest_jsonl(vla_jsonl)
    print(f'[harvest] Ingested {cnt} records into SQLite FTS5+Vector DB: {db_p} (total rows={store.count()})', flush=True)

# 트윈 grasp_rag_index.jsonl 에도 중복 없이 추가
twin_jsonl = Path.home() / '.cache/factrio/twin/rag/grasp_rag_index.jsonl'
if twin_jsonl.exists():
    old_lines = [l for l in twin_jsonl.read_text().splitlines() if l.strip() and '"episode_id": "throw-' not in l and '"episode_id":"throw-' not in l]
else:
    old_lines = []
twin_jsonl.parent.mkdir(parents=True, exist_ok=True)
twin_jsonl.write_text('\n'.join(old_lines + [json.dumps(r, ensure_ascii=False) for r in grasp_rag_records]) + '\n')

print(f'[harvest] DONE! Total verified physical VLA success episodes saved: {len(vla_records)}', flush=True)
app.close()
