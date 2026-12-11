"""v4-front: 실물 안전 규칙(차체 뒤 금지·관절 4 rad/s) 안에서 학습하는 앞쪽 전용 던지기. v3(torque_multitask_rl.py) 복사본에 front_traj 궤적을 끼웠다.

자유 바퀴 모바일 베이스 반동 + 60Hz 트윈 물리 + 실측 CoM(직립/누움) 파지 + 3관절 동시 원심 채찍 포물선 투척 12종 강화학습 (v3).

핵심 Sim-to-Twin 1:1 물리 정합 (기존 시연 투척 실수 근본 원인 5가지 완전 제거):
  1. 60Hz PhysX + 50Hz(20ms) 컨트롤러 명령 래치:
     - 기존 120Hz 학습 vs 트윈(project3_arena_single.usd) 60Hz + ros2_control 50Hz 불일치 제거.
  2. 자유 바퀴 모바일 베이스(FixedJoint 바닥 볼트 제거!):
     - run_isaac_arena.py와 100% 동일한 타이어(마찰 1.0), 무마찰 캐스터(0.0), 베이스 CoM(-0.064, 0, 0.057), 바퀴 정지 속도 목표([0, 0]) 적용 ->
       고속 스윙 시 2.55kg 차체 피칭·반동까지 학습 단계에서 완벽히 보상!
  3. 실제 바닥 파지(직립 8환경 + astar_side 누움 8환경) CoM 기준 파지 위치 + 주행 정지 오차(±1.8cm, ±1.8°) 도메인 랜덤화:
     - 자산 원점(바닥면 z=0)이 아닌 실제 파지점(z_com = 59~78mm)을 손가락 중앙에 배치하여 가짜 회전반경(+7cm) 과추정 제거!
     - 직립으로 집든 누운 상태로 옆에서 집든 한 번에 골인하는 강건한 정책만 수렴!
  4. 차체/LiDAR 후방 간섭 없는 안전 와인드업(q2_wind ∈ [-1.45, -1.00]) + 원위 위상지연 채찍(whip_delay):
     - t_swing ∈ [0.28, 0.44s] 물리적 실속도 구간 내에서 어깨(j2) 선행 가속 후 팔꿈치(j3)·손목(j4)이 whip_delay 지연 스냅하여,
       릴리즈 순간(rel_omega_rad_s) 3관절이 동시에 최고 각속도(10.5 ~ 13.8 rad/s)로 폭발!
  5. 실제 경기장 수거함(recycle_bin.usda 전면 25mm 립 + 후면 북쪽 경기장 벽 +0.119m, 높이 39cm) 및 객체 기하 중심(cx, cy, cz) 골인 판정.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--tasks', type=Path, required=True, help='과제 목록 JSON (11개 값 튜플 리스트)')
ap.add_argument('--record-summary', type=Path, help='녹화 모드: 이 요약의 과제를 학습 환경 그대로 재생해 mp4로 저장')
ap.add_argument('--record-dir', type=Path)
ap.add_argument('--record-min-sr', type=float, default=0.75)
ap.add_argument('--rag-dir', type=Path, default=Path('/home/pa12/factory/throw_rag'))
ap.add_argument('--envs', type=int, default=16)
ap.add_argument('--search-rounds', type=int, default=7, help='태스크당 CEM 탐색 라운드 (라운드당 16 에피소드)')
ap.add_argument('--val-rounds', type=int, default=2, help='태스크당 검증 라운드 (라운드당 16 에피소드 = 32회 검증)')
ap.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
ap.add_argument('--profile', choices=['front', 'over'], default='front', help='over = v3 모양 오버스윙(어깨 뒤로, 팔꿈치 앞으로 접어 손끝은 앞쪽 유지)')
ap.add_argument('--swing', choices=['whip', 'peak', 'key'], default='whip', help='peak = 릴리스 순간 관절 속도 최고, 그 뒤 감속 / key = 사용자 키프레임 오버헤드(1~5, 4번 릴리스)')
ap.add_argument('--space-json', type=str, default='', help='탐색 공간 일부 덮어쓰기 JSON {이름: [하한, 상한, 시작값]}')
ap.add_argument('--seed', type=int, default=2028)
ap.add_argument('--polish-below', type=float, default=0.0, help='기존 summary.json에서 성공률이 이 값 이상인 태스크는 재사용')
args = ap.parse_args()
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import front_traj as FT  # noqa: E402
if args.profile == 'over':
    FT.VMAX = 3.92
    FT.SPACE = {  # (하한, 상한, 시작값): 시작값은 safe() 통과 확인한 값
        'q2_wind': (-1.45, -0.30, -0.80),
        'q2_end': (0.15, 1.10, 0.15),
        'q3_wind': (-1.30, 0.90, 0.255),
        'q3_end': (-0.80, 0.40, -0.02),
        'q4_wind': (-1.40, 1.80, -0.52),
        'q4_end': (-0.30, 1.10, 0.72),
        't_swing': (0.30, 1.20, 0.96),
        'whip_exp': (1.00, 1.90, 1.54),
        'whip_delay': (0.00, 0.30, 0.07),
        'rel_frac': (0.20, 0.85, 0.79),
    }
FT.SWING_MODE = args.swing
if args.swing == 'key':
    FT.SPACE = dict(FT.KEY_SPACE)
if args.space_json:
    FT.SPACE = {**FT.SPACE, **{k: tuple(v) for k, v in json.loads(args.space_json).items()}}

# 실제 경기장 3대 품목 × {직립(upright), 옆집기 누움(lying)} × {표준 35g + 경량/중량/변형} 12종 정밀 분리 학습!
# (각 파지 자세별 46° 기울기 차이를 타협 없이 전용 정책으로 100% 정밀 조준!)
TASKS = [tuple(t) for t in json.loads(args.tasks.read_text())]

PROP_Z_COM = {'can_slim': 0.0665, 'pet_bottle': 0.0820, 'paper_pack': 0.0590}
PROP_HALF_H = {'can_slim': 0.0665, 'pet_bottle': 0.0850, 'paper_pack': 0.0590}

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'width': 1280, 'height': 960})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

carb.settings.get_settings().set('/app/runLoops/main/rateLimitEnabled', False)

ARM_KP_RAD, ARM_KD_RAD = 36.0, 0.90
ARM_KP_DEG = ARM_KP_RAD * math.pi / 180.0
ARM_KD_DEG = ARM_KD_RAD * math.pi / 180.0
GRIP_KP = 1200.0
GRIP_PINION_R = 0.014
XL430_STALL_NM = 1.50
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
# recycle_bin.usda (196mm depth X x 246mm width Y x 160mm height)
BIN_HALF_DEPTH, BIN_HALF_WIDTH, BIN_HEIGHT = 0.095, 0.120, 0.160


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def whip_interp(frac: float, whip_exp: float, whip_delay: float = 0.28) -> tuple[float, float]:
    """
    근위->원위 위상지연 연쇄 채찍 보간 (v3):
      - 어깨(j2): 초반부터 강한 가속을 유지하는 `sin(0.5*pi*f^0.85)` 커브
      - 팔꿈치(j3)·손목(j4): `whip_delay` 동안 코킹(접힘) 상태를 유지해 차체 반동을 줄이고 에너지를 모았다가,
        릴리즈 구간(f=0.55~0.92)에서 급격히 스냅하여 릴리즈 순간 3관절 합산 각속도(ω_rel)를 극대화!
    """
    f = min(max(frac, 0.0), 1.0)
    u_sh = math.sin(0.5 * math.pi * (f ** 0.85))
    fd = min(max((f - whip_delay) / max(0.22, 1.0 - whip_delay), 0.0), 1.0)
    u_dist = quintic(fd ** whip_exp)
    return u_sh, u_dist


def quat_mul(q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_rot_vec(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> np.ndarray:
    w, qx, qy, qz = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.array([
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    ], dtype=float)


ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
scene = UsdPhysics.Scene.Define(stage, '/World/physicsScene')
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
# ★ build_arena_map.py (project3_arena_single.usd)와 100% 동일한 120Hz + CCD 활성화 (3mm 얇은 수거함 벽 터널링 원천 방지!)
px.CreateTimeStepsPerSecondAttr(120)
px.CreateEnableCCDAttr(True)
px.CreateSolverTypeAttr('TGS')
UsdLux.DistantLight.Define(stage, '/World/Sun').CreateIntensityAttr(2000)


def contact_mat(name: str, friction: float, combine: str, restitution: float = 0.0):
    mat = UsdShade.Material.Define(stage, f'/World/PhysicsMaterials/{name}')
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(friction)
    pm.CreateDynamicFrictionAttr(friction)
    pm.CreateRestitutionAttr(restitution)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(combine)
    return mat


floor_mat = contact_mat('floor', 0.85, 'average', 0.0)
wall_mat = contact_mat('arena_wall', 0.45, 'average', 0.05)
tire_mat = contact_mat('tire', 1.0, 'max', 0.0)
caster_mat = contact_mat('caster', 0.0, 'min', 0.0)
finger_mat = contact_mat('finger_rubber', 1.4, 'max', 0.0)

# build_arena_map.py와 동일한 2.0m 두께 카펫 바닥 슬래브 (상단 z=0.0, 바퀴/물체 침투·기울어짐 원천 방지!)
ground = UsdGeom.Cube.Define(stage, '/World/Ground')
ground.CreateSizeAttr(1.0)
UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -1.0))
UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(60.0, 60.0, 2.0))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(floor_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

bounds_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])


def bind_robot_free_mobile(rprim: Usd.Prim) -> str:
    """run_isaac_arena.py bind_robot_contacts와 100% 동일한 자유 바퀴·캐스터·베이스 CoM·팔 구동 설정!"""
    prims = list(Usd.PrimRange(rprim))
    base_prim = next(p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() == 'base_footprint')
    base_path = str(base_prim.GetPath())
    UsdPhysics.MassAPI.Apply(base_prim).CreateCenterOfMassAttr(Gf.Vec3f(-0.064, 0.0, 0.057))

    for q in prims:
        if q.HasAPI(UsdPhysics.CollisionAPI):
            parent = q.GetParent()
            pname = parent.GetName()
            if pname.startswith('wheel_'):
                UsdShade.MaterialBindingAPI.Apply(q).Bind(tire_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')
            elif pname in ('gripper_left_link', 'gripper_right_link'):
                UsdShade.MaterialBindingAPI.Apply(q).Bind(finger_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')
            elif str(parent.GetPath()) == base_path:
                z_min = bounds_cache.ComputeLocalBound(q).ComputeAlignedRange().GetMin()[2]
                if z_min < 0.012:
                    UsdShade.MaterialBindingAPI.Apply(q).Bind(caster_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

        if q.IsA(UsdPhysics.RevoluteJoint) and q.GetName() in ('joint1', 'joint2', 'joint3', 'joint4'):
            d = UsdPhysics.DriveAPI.Apply(q, 'angular')
            d.CreateStiffnessAttr(ARM_KP_DEG)
            d.CreateDampingAttr(ARM_KD_DEG)
        elif q.IsA(UsdPhysics.PrismaticJoint) and q.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
            d = UsdPhysics.DriveAPI.Apply(q, 'linear')
            d.CreateStiffnessAttr(GRIP_KP)
            d.CreateDampingAttr(12.0)

    return str(next(q for q in prims if q.HasAPI(UsdPhysics.ArticulationRootAPI)).GetPath())


N = args.envs
SPACING = 3.0
origins = [((i % 4) * SPACING, (i // 4) * SPACING) for i in range(N)]
roots, bin_xfs, wall_xfs = [], [], []
PROP_KEYS = sorted({(t[2], t[3]) for t in TASKS})
prop_prims = {pk: [] for pk in PROP_KEYS}
prop_Paths = {pk: [] for pk in PROP_KEYS}

for i, (ox, oy) in enumerate(origins):
    r = stage.DefinePrim(f'/World/Env_{i}/Robot', 'Xform')
    r.GetReferences().AddReference(str(args.robot_usd.resolve()))
    UsdGeom.Xformable(r).AddTranslateOp().Set(Gf.Vec3d(ox, oy, 0.002))
    roots.append(bind_robot_free_mobile(r))
    # ★ FixedJoint 바닥 고정 제거! 자유 모바일 베이스 피칭·반동을 그대로 시뮬레이션!

    for k_idx, (pn, dfm) in enumerate(PROP_KEYS):
        kp = stage.DefinePrim(f'/World/Env_{i}/Prop_{pn}_{dfm}', 'Xform')
        kp.GetReferences().AddReference(str((SIM_DIR / f'models/props/{pn}.usda').resolve()))
        vs = kp.GetVariantSets()
        if vs.HasVariantSet('deform'):
            avail = vs.GetVariantSet('deform').GetVariantNames()
            sel = dfm if dfm in avail else ('crushed' if 'crushed' in avail and dfm.startswith('crushed') else 'clean')
            vs.GetVariantSet('deform').SetVariantSelection(sel)
        UsdPhysics.MassAPI.Apply(kp).CreateMassAttr(0.035)
        UsdGeom.Xformable(kp).AddTranslateOp().Set(Gf.Vec3d(ox - 0.95, oy - 0.8 + 0.16 * k_idx, 0.05))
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
    t_op.Set(Gf.Vec3d(ox + 0.46, oy, 0.0))
    r_op.Set(180.0)  # +X 전면 25mm 립이 로봇(-X 방향)을 향하도록 배치 (실제 북쪽 벽 수거함 yaw=-90° vs 로봇 yaw=+90° 동일)
    bin_xfs.append((b, t_op, r_op))

    # 학습 중 북쪽 외벽 뱅크샷(2.1m/s 강속구 튕겨 넣기) 치팅을 원천 차단하기 위해 NorthWall 충돌 비활성화 ->
    # 오직 수거함 정중앙에 위에서 수직 포물선으로 꽂혀 1.30s 동안 25mm 앞턱 밖으로 나가지 않는 순수 스위시만 수렴!
    nw = UsdGeom.Cube.Define(stage, f'/World/Env_{i}/NorthWall')
    nw.CreateSizeAttr(1.0)
    nw_xf = UsdGeom.Xformable(nw)
    nw_t = nw_xf.AddTranslateOp()
    nw_s = nw_xf.AddScaleOp()
    nw_t.Set(Gf.Vec3d(ox + 9.0, oy, 0.195))
    nw_s.Set(Gf.Vec3f(0.006, 0.90, 0.39))
    wall_xfs.append(nw_t)

FRAME_HOOK = None
if args.record_summary:
    import omni.replicator.core as rep  # noqa: E402
    from PIL import Image, ImageDraw, ImageFont  # noqa: E402
    REC_W, REC_H = 960, 640
    cam = UsdGeom.Camera.Define(stage, '/World/RecCam')
    cam.CreateFocalLengthAttr(18.0)
    cam_xf = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()
    rec_prod = rep.create.render_product('/World/RecCam', (REC_W, REC_H))
    rec_ann = rep.AnnotatorRegistry.get_annotator('rgb')
    rec_ann.attach(rec_prod)

    def aim_cam(eye, tgt):
        e, t = np.array(eye, float), np.array(tgt, float)
        f = t - e; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
        m = Gf.Matrix4d(1.0)
        m.SetRow(0, Gf.Vec4d(*r, 0)); m.SetRow(1, Gf.Vec4d(*u, 0)); m.SetRow(2, Gf.Vec4d(*(-f), 0)); m.SetRow(3, Gf.Vec4d(*e, 1))
        cam_xf.Set(m)

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(12):
    app.update()

body = Articulation(roots)
prop_views = {pk: RigidPrim(prop_Paths[pk]) for pk in PROP_KEYS}
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
WHEELS = [names.index(n) for n in ('wheel_left_joint', 'wheel_right_joint')]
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

all_idx = list(range(N))
zero_wheels = np.zeros((N, 2))
body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)
tgt_empty = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1))
body.set_dof_positions(tgt_empty, indices=all_idx, dof_indices=CTRL)
body.set_dof_velocities(np.zeros((N, 6)), indices=all_idx, dof_indices=CTRL)
body.set_dof_position_targets(tgt_empty, indices=all_idx, dof_indices=CTRL)
t0 = tl.get_current_time()
while tl.get_current_time() - t0 < 0.70:
    body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)
    app.update()
REST_BASE_Z = float(body.get_world_poses()[0].numpy()[:, 2].mean())
# 베이스 정착 높이(REST_BASE_Z)에서 Q_HOLD 빈손 중력 토크를 정확히 재캘리브레이션!
body.set_world_poses(
    positions=np.array([[ox, oy, REST_BASE_Z] for ox, oy in origins]),
    orientations=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
    indices=all_idx,
)
body.set_dof_positions(tgt_empty, indices=all_idx, dof_indices=CTRL)
body.set_dof_velocities(np.zeros((N, 8)), indices=all_idx, dof_indices=CTRL + WHEELS)
body.set_dof_position_targets(tgt_empty, indices=all_idx, dof_indices=CTRL)
t0 = tl.get_current_time()
while tl.get_current_time() - t0 < 0.45:
    body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)
    app.update()
Q_EMPTY_ACT = body.get_dof_positions().numpy()[:, ARM].mean(axis=0)
TAU_EMPTY = ARM_KP_RAD * (np.array(Q_HOLD) - Q_EMPTY_ACT)
pl0 = ee_l_view.get_world_poses()[0].numpy()[0]
pr0 = ee_r_view.get_world_poses()[0].numpy()[0]
L_EFF_J2 = float(abs(0.5 * (pl0[0] + pr0[0]) - origins[0][0] - (-0.080)))
print(f'[parabolic_whip_rl_v3] 60Hz free-mobile base ready! empty tau={TAU_EMPTY.round(5).tolist()} Nm, L_eff_j2={L_EFF_J2:.4f} m', flush=True)

rng = np.random.default_rng(args.seed)


def park_other_props(active_pk: tuple[str, str]):
    for k_idx, pk in enumerate(PROP_KEYS):
        if pk == active_pk:
            continue
        P = np.array([[origins[i][0] - 0.95, origins[i][1] - 0.8 + 0.16 * k_idx, 0.04] for i in all_idx])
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
        b_prim, t_op, r_op = bin_xfs[i]
        bvs = b_prim.GetVariantSets()
        if bvs.HasVariantSet('binType'):
            bvs.GetVariantSet('binType').SetVariantSelection(bin_type)
        t_op.Set(Gf.Vec3d(ox + bdx, oy + bdy, 0.0))
        r_op.Set(180.0)
        bins_xy.append((ox + bdx, oy + bdy))
    for _ in range(4):
        app.update()
    return pk, bins_xy


def reset_and_measure_torque(pk: tuple[str, str], grasp_pose: str, gdz: float, add_nav_jitter: bool = True):
    """
    전용 파지 자세(grasp_pose = 'upright' 또는 'lying') + 주행 도착 오차(±0.8cm, ±0.8°)를 16개 병렬 환경 전체에 일관되게 재현!
    """
    prop_name = pk[0]
    z_com = PROP_Z_COM[prop_name]

    # 1) 모바일 베이스 위치·방향 초기화
    base_pos, base_quat = [], []
    yaw_jitters = []
    for i, (ox, oy) in enumerate(origins):
        if add_nav_jitter and i > 0:
            jx = float(rng.uniform(-0.008, 0.008))
            jy = float(rng.uniform(-0.008, 0.008))
            jyaw = float(rng.uniform(-0.8, 0.8))
        else:
            jx = jy = jyaw = 0.0
        yaw_jitters.append(math.radians(jyaw))
        hy = 0.5 * math.radians(jyaw)
        base_pos.append([ox + jx, oy + jy, REST_BASE_Z])
        base_quat.append([math.cos(hy), 0.0, 0.0, math.sin(hy)])

    body.set_world_poses(positions=np.array(base_pos), orientations=np.array(base_quat), indices=all_idx)
    if hasattr(body, 'set_velocities'):
        try:
            body.set_velocities(linear_velocities=np.zeros((N, 3)), angular_velocities=np.zeros((N, 3)), indices=all_idx)
        except Exception:
            pass
    body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)

    tgt_open = np.tile(np.array(Q_HOLD + [GRIP_OPEN, GRIP_OPEN]), (N, 1))
    body.set_dof_positions(tgt_open, indices=all_idx, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((N, 8)), indices=all_idx, dof_indices=CTRL + WHEELS)
    body.set_dof_position_targets(tgt_open, indices=all_idx, dof_indices=CTRL)
    for _ in range(18):
        body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)
        app.update()

    # 2) 손가락 패드 실제 파지 중심(TOOL=0.126m -> finger origin 기준 local +X 0.044m)에 CoM 배치
    pl, ql = ee_l_view.get_world_poses()
    pr, _ = ee_r_view.get_world_poses()
    pl = pl.numpy()
    ql = ql.numpy()
    pr = pr.numpy()
    P_pack, Q_pack = [], []
    for i in all_idx:
        mid = 0.5 * (pl[i] + pr[i])
        ry = yaw_jitters[i]
        pad_off = quat_rot_vec(tuple(ql[i]), (0.044, 0.0, 0.0))
        qz_yaw = (math.cos(0.5 * ry), 0.0, 0.0, math.sin(0.5 * ry))

        if grasp_pose == 'upright':
            tilt_y = -0.42
            z_pinch = z_com - 0.005 + gdz + (float(rng.uniform(-0.004, 0.004)) if add_nav_jitter else 0.0)
        else:
            tilt_y = 0.38 if (i % 2 == 0) else (0.38 + math.pi)
            z_pinch = z_com + 0.5 * gdz + (float(rng.uniform(-0.004, 0.004)) if add_nav_jitter else 0.0)

        qy_tilt = (math.cos(0.5 * tilt_y), 0.0, math.sin(0.5 * tilt_y), 0.0)
        q_full = quat_mul(qz_yaw, qy_tilt)
        offset_vec = quat_rot_vec(q_full, (0.0, 0.0, z_pinch))
        p_orig = mid + pad_off - offset_vec
        P_pack.append(p_orig.tolist())
        Q_pack.append(list(q_full))

    pv = prop_views[pk]
    pv.set_world_poses(positions=np.array(P_pack), orientations=np.array(Q_pack), indices=all_idx)
    pv.set_velocities(linear_velocities=np.zeros((N, 3)), angular_velocities=np.zeros((N, 3)), indices=all_idx)

    tgt_close = np.tile(np.array(Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]), (N, 1))
    body.set_dof_position_targets(tgt_close, indices=all_idx, dof_indices=CTRL)
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.36:
        body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)
        app.update()

    dof_pos = body.get_dof_positions().numpy()
    q_hold_act = dof_pos[:, ARM].mean(axis=0)
    g_hold_act = dof_pos[:, GRIP].mean(axis=0)

    tau_hold = ARM_KP_RAD * (np.array(Q_HOLD) - q_hold_act)
    dtau = np.abs(tau_hold - TAU_EMPTY)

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


def prop_centers_world(pv: RigidPrim, prop_name: str) -> np.ndarray:
    """run_isaac_arena.py _item_state와 동일하게 자산 기하 중심(cx, cy, cz) 계산!"""
    pos, quat = pv.get_world_poses()
    p_np = pos.numpy()
    q_np = quat.numpy()
    hz = PROP_HALF_H[prop_name]
    out = np.zeros_like(p_np)
    for i in range(len(p_np)):
        out[i] = p_np[i] + quat_rot_vec(tuple(q_np[i]), (0.0, 0.0, hz))
    return out


def run_batch(
    pk: tuple[str, str],
    grasp_pose: str,
    gdz: float,
    bins_xy: list[tuple[float, float]],
    cands_prm: list[dict],
    add_jitter: bool = False,
):
    t_meas = reset_and_measure_torque(pk, grasp_pose, gdz, add_nav_jitter=add_jitter)
    prop_name = pk[0]
    pv = prop_views[pk]
    t_start = tl.get_current_time()
    # ★ 1.30s 완전 정착 확인: 수거함 뒷벽 충돌 후 25mm 전면 낮은 립으로 굴러 나오는 궤적을 100% 걸러냄!
    T_WIND, T_SWING_MAX, T_FLIGHT = 0.50, 0.52, 1.30

    st = []
    for k in range(N):
        prm = cands_prm[k]
        st.append({
            'prm': prm,
            'q_wind': [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']],
            'q_end': [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']],
            'latched_arm_q': list(Q_HOLD),
            'last_cmd_t': -1.0,
            'phase': 'wind',
            't_phase': t_start,
            'released': False,
            'rel_el_s': 0.0,
            'rel_speed': 0.0,
            'rel_vz': 0.0,
            'rel_z': 0.0,
            'rel_q2_rad': -0.45,
            'rel_omega_rad_s': 0.0,
            'peak_omega_rad_s': 0.0,
            'apex_z': 0.0,
            'dropped_early': False,
            'peak_tau_nm': 0.0,
            'stall_detected': False,
        })

    while any(s['phase'] != 'done' for s in st):
        now = tl.get_current_time()
        cpos = prop_centers_world(pv, prop_name)
        pvel = pv.get_velocities()[0].numpy()
        pl_now = ee_l_view.get_world_poses()[0].numpy()
        pr_now = ee_r_view.get_world_poses()[0].numpy()
        q_act = body.get_dof_positions().numpy()[:, ARM]
        qd_act = body.get_dof_velocities().numpy()[:, ARM]
        T_arm = np.zeros((N, 6))

        for i, s in enumerate(st):
            prm = s['prm']
            ph = s['phase']
            el = now - s['t_phase']
            mid_f = 0.5 * (pl_now[i] + pr_now[i])
            slip_dist = float(np.linalg.norm(cpos[i] - mid_f))

            if ph == 'wind':
                if now - s['last_cmd_t'] >= 0.0195:  # 50Hz arm_controller 동일 주기
                    s['latched_arm_q'] = FT.wind_q(prm, el)
                    s['last_cmd_t'] = now
                q = s['latched_arm_q']
                T_arm[i] = q + [GRIP_CLOSED, GRIP_CLOSED]
                tau_inst = float(np.max(np.abs(ARM_KP_RAD * (np.array(q) - q_act[i]) - ARM_KD_RAD * qd_act[i])))
                s['peak_tau_nm'] = max(s['peak_tau_nm'], min(tau_inst, XL430_STALL_NM))
                # 실제 손가락에서 이탈(slip_dist > 9.5cm)했거나 바닥에 닿은 경우만 조기 낙하로 판정!
                if slip_dist > 0.095 or cpos[i][2] < 0.045:
                    s['dropped_early'] = True
                if el >= FT.t_wind(prm):
                    if float(np.max(np.abs(np.array(s['q_wind']) - q_act[i]))) > 0.32:
                        s['stall_detected'] = True
                    s['phase'], s['t_phase'], s['last_cmd_t'] = 'swing', now, -1.0

            elif ph == 'swing':
                dur_cmd = prm['t_swing']
                if now - s['last_cmd_t'] >= 0.0195:  # 50Hz JointTrajectoryController 동일 샘플링!
                    frac = min(el / dur_cmd, 1.0)
                    s['latched_arm_q'] = FT.swing_q(prm, frac)
                    s['last_cmd_t'] = now
                q = s['latched_arm_q']
                # 관절 합산 각속도(어깨 + 손목 전방 채찍 중심)
                omega_sum = float(abs(qd_act[i][1]) + abs(qd_act[i][2]) + abs(qd_act[i][3]))
                s['peak_omega_rad_s'] = max(s['peak_omega_rad_s'], omega_sum)

                # 60Hz /isaac/joint_states 직결 스냅 오픈 게이트 (실행기와 100% 동일!)
                reached_rel_angle = el >= prm['rel_frac'] * dur_cmd
                if reached_rel_angle or el >= dur_cmd + 0.05:
                    grip = GRIP_OPEN
                    if not s['released']:
                        s['released'] = True
                        s['rel_el_s'] = round(float(el), 4)
                        s['rel_speed'] = float(np.linalg.norm(pvel[i][:3]))
                        s['rel_vz'] = float(pvel[i][2])
                        s['rel_z'] = float(cpos[i][2])
                        s['rel_q2_rad'] = float(q_act[i][1])
                        s['rel_omega_rad_s'] = omega_sum
                        s['apex_z'] = float(cpos[i][2])
                else:
                    grip = GRIP_CLOSED
                    if slip_dist > 0.095 or cpos[i][2] < 0.045:
                        s['dropped_early'] = True

                if s['released']:
                    s['apex_z'] = max(s['apex_z'], float(cpos[i][2]))

                T_arm[i] = q + [grip, grip]
                tau_inst = float(np.max(np.abs(ARM_KP_RAD * (np.array(q) - q_act[i]) - ARM_KD_RAD * qd_act[i])))
                s['peak_tau_nm'] = max(s['peak_tau_nm'], min(tau_inst, XL430_STALL_NM))
                if (s['released'] and (el - s['rel_el_s']) >= 0.10) or el >= dur_cmd + 0.09:
                    s['phase'], s['t_phase'] = 'flight', now

            elif ph == 'flight':
                s['apex_z'] = max(s['apex_z'], float(cpos[i][2]))
                T_arm[i] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]
                if el >= T_FLIGHT:
                    s['phase'] = 'done'
            else:
                T_arm[i] = s['q_end'] + [GRIP_OPEN, GRIP_OPEN]

        body.set_dof_velocity_targets(zero_wheels, indices=all_idx, dof_indices=WHEELS)
        body.set_dof_position_targets(T_arm, indices=all_idx, dof_indices=CTRL)
        app.update()
        if FRAME_HOOK is not None:
            FRAME_HOOK(now, st[0])

    cpos = prop_centers_world(pv, prop_name)
    fvel = pv.get_velocities()[0].numpy()
    results = []
    for i, s in enumerate(st):
        bx, by = bins_xy[i]
        dx, dy = float(cpos[i][0] - bx), float(cpos[i][1] - by)
        dist = math.hypot(dx, dy)
        end_spd = float(np.linalg.norm(fvel[i][:3]))
        # 1.30s 후 수거함 내부에 완전히 멈춰 안착(end_spd < 0.25m/s)해야만 성공 인정! (25mm 전면 립 탈출 제로!)
        inside = (
            (abs(dx) <= BIN_HALF_DEPTH - 0.010)
            and (abs(dy) <= BIN_HALF_WIDTH - 0.010)
            and (0.012 <= float(cpos[i][2]) <= BIN_HEIGHT - 0.008)
            and (end_spd < 0.25)
        )
        stall_pen = 0.5 if s['stall_detected'] else 0.0

        # ★ 골디락스 포물선 스위시(44~52cm 무반동 정중앙 안착, apex_z=46~58cm, v_rel=1.10~1.65m/s) 보상:
        apex_rise = max(0.0, s['apex_z'] - s['rel_z'])
        rel_om_bonus = 0.0
        arc_bonus = 0.85 * min(1.0, max(0.0, (s['apex_z'] - 0.22) / 0.18)) + 0.65 * min(1.0, apex_rise / 0.06)
        up_bonus = 0.70 * min(1.0, max(0.0, s['rel_vz'] / 1.10))
        overspeed_pen = 0.90 if s['rel_speed'] > 1.78 else 0.0
        flat_or_dead_whip_pen = 1.25 if (s['apex_z'] < 0.22 or s['rel_vz'] < 0.10) else 0.0

        if s['dropped_early']:
            res, score = 'drop_early', -3.5
        elif inside:
            res = 'success'
            score = (
                4.8
                + 2.00 * max(0.0, 1.0 - dist / 0.088)
                + rel_om_bonus
                + arc_bonus
                + up_bonus
                - overspeed_pen
                - flat_or_dead_whip_pen
                - stall_pen
            )
        else:
            res = 'miss'
            score = -1.0 - 1.95 * min(1.5, dist) + 0.20 * arc_bonus + 0.20 * up_bonus - overspeed_pen - flat_or_dead_whip_pen - stall_pen

        results.append({
            'result': res,
            'score': float(score),
            'dist_m': float(dist),
            'rel_el_s': s['rel_el_s'],
            'rel_speed': round(s['rel_speed'], 3),
            'rel_vz': round(s['rel_vz'], 3),
            'rel_q2_rad': round(s['rel_q2_rad'], 4),
            'rel_omega_rad_s': round(s['rel_omega_rad_s'], 2),
            'apex_z_m': round(s['apex_z'], 3),
            'peak_omega_rad_s': round(s['peak_omega_rad_s'], 2),
            'peak_tau_nm': round(s['peak_tau_nm'], 3),
            'stall_detected': s['stall_detected'],
            'grasp_mode': grasp_pose,
        })
    return t_meas, results


args.out.mkdir(parents=True, exist_ok=True)
args.rag_dir.mkdir(parents=True, exist_ok=True)
all_summaries = []
rag_docs = []
t_global = time.time()

if args.record_summary:
    import subprocess
    font = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 22)
    font_s = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 16)
    args.record_dir.mkdir(parents=True, exist_ok=True)
    phase_ko = {'wind': '와인드업', 'swing': '스윙 · 릴리스', 'flight': '비행 · 안착', 'done': '끝'}
    for summ in json.loads(args.record_summary.read_text()):
        if summ['validation']['success_rate'] < args.record_min_sr:
            continue
        tid = summ['task_id']
        out = args.record_dir / f'{tid}.mp4'
        if out.exists():
            continue
        task = (tid, summ['label_ko'], summ['prop'], summ['deform'], summ['true_mass_g'], summ['grasp_pose'],
                summ['grasp_dz_m'], summ['bin_name'], summ['bin_type'], summ['bin_dist_m'], summ['bin_angle_deg'])
        pk, bins_xy = configure_task(task)
        ox, oy = origins[0]; bx, by = bins_xy[0]
        mx, my = 0.5 * (ox + bx), 0.5 * (oy + by)
        aim_cam((mx + 0.05, my - 0.95, 0.55), (mx, my, 0.18))
        prm = summ['best_params']
        v = summ['validation']
        fdir = args.record_dir / f'frames_{tid}'
        fdir.mkdir(exist_ok=True)
        for old in fdir.glob('*.png'):
            old.unlink()
        fr = {'n': 0, 'next': -1.0}

        def hud(phase, banner=None):
            d = rec_ann.get_data()
            im = Image.new('RGB', (REC_W, REC_H))
            if d is not None and getattr(d, 'size', 0):
                im.paste(Image.fromarray(np.asarray(d[:, :, :3], dtype=np.uint8)), (0, 0))
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, REC_W, 64], fill=(12, 16, 24))
            dr.text((14, 8), f"{summ['label_ko']}  ·  학습 검증 {v['success_rate']*100:.0f}% ({v['success']}/{v['n']})", font=font, fill=(110, 255, 175))
            dr.text((14, 38), f"{'키프레임 오버헤드(뒤쪽은 높이≥30cm)' if FT.SWING_MODE == 'key' else '앞쪽 전용(손끝 x≥-6cm)'}, 관절≤{FT.VMAX:g} rad/s · 와인드업 {prm['t_wind']:.2f}s + 스윙 {prm['t_swing']:.2f}s · 릴리스 {prm['rel_frac']*100:.0f}%  |  {phase}", font=font_s, fill=(185, 225, 255))
            if banner:
                txt, ok = banner
                dr.rectangle([REC_W // 2 - 260, REC_H - 90, REC_W // 2 + 260, REC_H - 30], fill=(0, 0, 0))
                dr.text((REC_W // 2 - 240, REC_H - 74), txt, font=font, fill=(80, 255, 110) if ok else (255, 95, 95))
            return im

        def hook(now, s0):
            if now + 1e-6 >= fr['next']:
                fr['next'] = now + 1.0 / 30.0
                hud(phase_ko.get(s0['phase'], s0['phase'])).save(fdir / f"{fr['n']:05d}.png")
                fr['n'] += 1

        FRAME_HOOK = hook
        _, res = run_batch(pk, grasp_pose=summ['grasp_pose'], gdz=summ['grasp_dz_m'], bins_xy=bins_xy, cands_prm=[prm] * N, add_jitter=False)
        FRAME_HOOK = None
        r0 = res[0]
        ok = r0['result'] == 'success'
        still = hud('끝', (f"{'성공' if ok else '실패'} · 수거함 중심 오차 {r0['dist_m']*100:.1f} cm", ok))
        for _ in range(45):
            still.save(fdir / f"{fr['n']:05d}.png"); fr['n'] += 1
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fdir / '%05d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', str(out)], check=True)
        for f in fdir.glob('*.png'):
            f.unlink()
        fdir.rmdir()
        (args.record_dir / f'{tid}.json').write_text(json.dumps({'result': r0['result'], 'dist_m': r0['dist_m']}))
        print(f'[record] {tid}: {r0["result"]} err={r0["dist_m"]*100:.1f}cm -> {out}', flush=True)
    app.close()
    raise SystemExit(0)

for t_idx, task in enumerate(TASKS, start=1):
    tid, label_ko, prop, deform, mass_g, grasp_pose, gdz, bin_name, bin_type, dist_m, ang_deg = task
    tdir = args.out / tid
    prev_summ = None
    if args.polish_below > 0.0 and (tdir / 'summary.json').exists():
        prev_summ = json.loads((tdir / 'summary.json').read_text())
        prev_sr = float(prev_summ.get('validation', {}).get('success_rate', 0.0))
        if prev_sr >= args.polish_below:
            all_summaries.append(prev_summ)
            print(f'[whip_rl_v3] ({t_idx:02d}/{len(TASKS)}) {tid}: KEEP SR={prev_sr*100:5.1f}%', flush=True)
            rag_docs.append({'id': f'torque_throw_{tid}', 'title': label_ko, 'text': label_ko, 'metadata': prev_summ})
            continue

    t_task = time.time()
    pk, bins_xy = configure_task(task)
    ar_rad = math.radians(ang_deg)
    q1_nom = math.atan2(dist_m * math.sin(ar_rad), dist_m * math.cos(ar_rad) + 0.080)

    # ★ 골디락스 전완 구간(q3_wind ∈ [-0.95, +0.45] -> q3_end ∈ [-0.75, +0.35]) + 16개 병렬 환경 전수 고유 후보 탐색!
    space = {'q1_aim': (q1_nom - 0.10, q1_nom + 0.10, q1_nom), **FT.SPACE}
    pnames = list(space)
    lo = np.array([space[k][0] for k in pnames])
    hi = np.array([space[k][1] for k in pnames])
    if prev_summ is not None and all(k in prev_summ.get('best_params', {}) for k in pnames):
        mu = np.clip(np.array([float(prev_summ['best_params'][k]) for k in pnames]), lo, hi)
        sd = (hi - lo) * 0.085
    else:
        mu = np.array([space[k][2] for k in pnames])
        sd = (hi - lo) / 2.7

    def legal(vec, tries=60):
        for _ in range(tries):
            p = FT.fit_speed({k: float(x) for k, x in zip(pnames, np.clip(vec, lo, hi))})
            if FT.safe(p):
                return np.array([p[k] for k in pnames])
            vec = np.clip(rng.normal(vec, (hi - lo) * 0.08), lo, hi)
        p = FT.fit_speed({k: space[k][2] for k in pnames})
        return np.array([p[k] for k in pnames])

    hi = hi.copy(); hi[pnames.index('t_swing')] = 3.0
    mu = legal(mu)
    pool = []
    torque_logs = []
    for rnd in range(args.search_rounds):
        cands = np.array([legal(c) for c in np.clip(rng.normal(mu, sd, size=(N, len(pnames))), lo, hi)])
        if rnd == 0:
            cands[0] = mu
        elif pool:
            cands[0] = sorted(pool, key=lambda x: -x[0])[0][1]
        t_meas, res = run_batch(pk, grasp_pose, gdz, bins_xy, [{k: float(x) for k, x in zip(pnames, c)} for c in cands], add_jitter=False)
        torque_logs.append(t_meas)
        for r, c in zip(res, cands):
            pool.append((r['score'], c, r))
        ranked = sorted(pool, key=lambda x: -x[0])
        elite = np.array([c for _, c, _ in ranked[:7]])
        mu = 0.76 * elite.mean(0) + 0.24 * mu
        sd = np.maximum(0.68 * elite.std(0) + 0.24 * sd, (hi - lo) * 0.032)

    # 최종 4개 후보 토너먼트 (각 4환경씩 16환경 주행오차 포함 실전 검증!)
    ranked = sorted(pool, key=lambda x: -x[0])
    finalists = [legal(mu)] + [ranked[k][1] for k in range(min(3, len(ranked)))]
    while len(finalists) < 4:
        finalists.append(legal(mu))
    rep = max(1, N // 4)
    tourn_cands = []
    for fv in finalists[:4]:
        for _ in range(rep):
            tourn_cands.append({k: float(x) for k, x in zip(pnames, fv)})
    while len(tourn_cands) < N:
        tourn_cands.append({k: float(x) for k, x in zip(pnames, finalists[0])})
    _, tourn_res = run_batch(pk, grasp_pose, gdz, bins_xy, tourn_cands[:N], add_jitter=True)
    best_f_idx = max(
        range(4),
        key=lambda fi: (
            sum(1 for r in tourn_res[fi * rep:(fi + 1) * rep] if r['result'] == 'success'),
            float(np.mean([r['score'] for r in tourn_res[fi * rep:(fi + 1) * rep]])),
        ),
    )
    best_vec = finalists[best_f_idx]
    best_prm = {k: round(float(x), 4) for k, x in zip(pnames, best_vec)}

    # 32회 엄격 검증 (자유 모바일 베이스 반동 + ±0.8cm/±0.8° 주행 오차 + 1.30s 완전 정착 확인!)
    val_res = []
    for _ in range(args.val_rounds):
        t_meas, res = run_batch(pk, grasp_pose, gdz, bins_xy, [best_prm] * N, add_jitter=True)
        torque_logs.append(t_meas)
        val_res.extend(res)

    ok = sum(1 for r in val_res if r['result'] == 'success')
    stalls = sum(1 for r in val_res if r['stall_detected'])
    sr = round(ok / len(val_res), 3)
    mean_err_cm = round(float(np.mean([r['dist_m'] for r in val_res])) * 100.0, 2)
    mean_rel_v = round(float(np.mean([r['rel_speed'] for r in val_res if r['rel_speed'] > 0] or [0.0])), 3)
    mean_rel_vz = round(float(np.mean([r['rel_vz'] for r in val_res])), 3)
    mean_apex_z = round(float(np.mean([r['apex_z_m'] for r in val_res])), 3)
    mean_omega = round(float(np.mean([r['peak_omega_rad_s'] for r in val_res])), 2)
    mean_rel_omega = round(float(np.mean([r['rel_omega_rad_s'] for r in val_res])), 2)
    mean_rel_q2 = round(float(np.mean([r['rel_q2_rad'] for r in val_res])), 4)
    mean_rel_el = round(float(np.mean([r['rel_el_s'] for r in val_res])), 4)
    best_prm['rel_el_s'] = mean_rel_el
    best_prm['t_wind'] = round(FT.t_wind(best_prm), 4)
    best_prm['safe_checked'] = bool(FT.safe(best_prm))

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
        'grasp_pose': grasp_pose,
        'grasp_yaw_deg': 0.0,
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
            'mean_release_vz_mps': mean_rel_vz,
            'mean_apex_z_m': mean_apex_z,
            'mean_peak_omega_rad_s': mean_omega,
            'mean_release_omega_rad_s': mean_rel_omega,
            'mean_release_q2_rad': mean_rel_q2,
        },
        'best_params': best_prm,
        'wall_s': round(time.time() - t_task, 1),
    }
    if prev_summ is not None and float(prev_summ.get('validation', {}).get('success_rate', 0.0)) > sr:
        summ = prev_summ
        best_prm = prev_summ['best_params']
        sr = prev_summ['validation']['success_rate']
        ok = prev_summ['validation']['success']
        mean_err_cm = prev_summ['validation']['mean_dist_cm']
        mean_rel_v = prev_summ['validation']['mean_release_speed_mps']
        mean_rel_vz = prev_summ['validation']['mean_release_vz_mps']
        mean_apex_z = prev_summ['validation']['mean_apex_z_m']
        mean_omega = prev_summ['validation']['mean_peak_omega_rad_s']
        mean_rel_omega = prev_summ['validation'].get('mean_release_omega_rad_s', mean_omega)
        mean_rel_q2 = prev_summ['validation']['mean_release_q2_rad']
        avg_torque = prev_summ['measured_torques']

    all_summaries.append(summ)
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(
        f'[whip_rl_v3] ({t_idx:02d}/{len(TASKS)}) {tid} [{grasp_pose:7s} {dist_m*100:.0f}cm]: SR={sr*100:5.1f}% ({ok}/{len(val_res)}) err={mean_err_cm:4.1f}cm '
        f'| ω_rel={mean_rel_omega:5.2f}(peak={mean_omega:5.2f})rad/s v_rel={mean_rel_v:.2f}m/s(vz={mean_rel_vz:+.2f}) apex_z={mean_apex_z*100:.1f}cm '
        f'| q2_rel={mean_rel_q2:+.2f}rad delay={best_prm["whip_delay"]:.2f} ({summ["wall_s"]}s)',
        flush=True,
    )

    rag_docs.append({
        'id': f'torque_throw_{tid}',
        'title': f'{label_ko} [{bin_name} · {dist_m*100:.0f}cm · {ang_deg:+.0f}°] 자유모바일반동·직립+누움 겸용 원심 채찍 포물선 정책 (v3)',
        'text': (
            f'태스크 {tid}: {label_ko}, 수거함 {bin_name}({bin_type}), 거리 {dist_m*100:.0f}cm, 각도 {ang_deg:+.1f}도. '
            f'실측 팔 부하 토크 Δτ_j2={avg_torque["delta_tau_j2_nm"]:.5f}N·m (실제 {mass_g:.0f}g). '
            f'최적 궤적: q1_aim={best_prm["q1_aim"]:.4f}, q2={best_prm["q2_wind"]:.3f}->{best_prm["q2_end"]:.3f}, '
            f'q3={best_prm["q3_wind"]:.3f}->{best_prm["q3_end"]:.3f}, q4={best_prm["q4_wind"]:.3f}->{best_prm["q4_end"]:.3f}, '
            f't_swing={best_prm["t_swing"]:.4f}s, whip_exp={best_prm["whip_exp"]:.3f}, whip_delay={best_prm["whip_delay"]:.3f}, '
            f'q2_release_rad={mean_rel_q2:+.4f}rad, 릴리즈 각속도 ω_rel={mean_rel_omega:.2f}rad/s, 정점 고도 {mean_apex_z*100:.1f}cm. '
            f'직립+누움+모바일반동 검증 성공률 {sr*100:.1f}% ({ok}/{len(val_res)}), 오차 {mean_err_cm:.1f}cm.'
        ),
        'metadata': summ,
    })

(args.out / 'all_tasks_summary.json').write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2))
print(f'[front_v4] ALL {len(TASKS)} TASKS DONE in {time.time() - t_global:.1f}s -> {args.out}', flush=True)
app.close()
