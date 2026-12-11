"""정식 아레나 월드(sim/worlds/project3_arena_single.usd + origin_sim_m=[-0.931, -1.101])에서
URDF 풋프린트 및 Nav2 인플레이션(>=30cm)을 완벽히 통과하는 투척 위치(+0.201, +0.572, yaw=90°)에
로봇을 배치하고 우측 수거함(BinCan: +0.488, +0.982)으로 오버헤드 스로우인을 수행하는 정식 GUI 데모.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--prop', type=str, default='can_slim', choices=['paper_pack', 'can_slim', 'pet_bottle'])
ap.add_argument('--mass-g', type=float, default=120.0)
ap.add_argument('--bin-name', type=str, default='BinCan', choices=['BinCan', 'BinPet', 'BinPaper'])
ap.add_argument('--params-json', type=Path, default=Path('/home/pa12/factory/throw_opt_nav2_spot/summary.json'))
ap.add_argument('--dist-m', type=float, default=0.50, help='수거함 중심까지 투척 거리 [m] (Nav2 인플레이션 통과 최적값 0.50m)')
ap.add_argument('--sw-angle-deg', type=float, default=35.0, help='수거함 남서쪽 진입 각도 [deg] (최적값 35도 -> 로봇 기준 우측 -35도)')
ap.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
ap.add_argument('--rounds', type=int, default=30)
ap.add_argument('--headless', action='store_true')
args = ap.parse_args()

# 1. 정식 레이아웃 & 미션 소품 좌표 로드 (run_isaac_arena.py와 100% 동일한 좌표 변환)
layout_data = json.loads((SIM_DIR / 'config/project3_arena_single_layout.json').read_text())
props_cfg = json.loads((SIM_DIR / 'config/mission_props.json').read_text())
ox_m, oy_m = layout_data['sets']['set_1']['origin_sim_m']  # [-0.931, -1.101]

target_bin = next(b for b in props_cfg['bins'] if b['name'] == args.bin_name)
BX = ox_m + target_bin['xy_mm'][0] / 1000.0  # +0.488 m
BY = oy_m + target_bin['xy_mm'][1] / 1000.0  # +0.982 m

# Nav2 인플레이션(global 0.30m, local 0.27m) 및 URDF 풋프린트([ -0.205..0.125, -0.16..0.16 ]) 검증 위치:
# BinCan(+0.488, +0.982) 기준 남서쪽 35도, 거리 0.50 m -> (+0.201, +0.572), 북쪽(+90도) 조향
rad_sw = math.radians(args.sw_angle_deg)
RX = BX - args.dist_m * math.sin(rad_sw)
RY = BY - args.dist_m * math.cos(rad_sw)
RYAW_DEG = 90.0

prm = json.loads(args.params_json.read_text())['best_params']
print(f'[arena_demo] Authentic Arena origin=({ox_m}, {oy_m}), {args.bin_name}=({BX:.3f}, {BY:.3f})', flush=True)
print(f'[arena_demo] Robot throw pose=({RX:.3f}, {RY:.3f}, yaw={RYAW_DEG}deg), dist={args.dist_m:.2f}m, right_angle=-{args.sw_angle_deg:.1f}deg', flush=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': args.headless, 'width': 1440, 'height': 920})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402


def look_at_matrix(eye, target, up=(0.0, 0.0, 1.0)) -> Gf.Matrix4d:
    eye_v = np.array(eye, dtype=float)
    tgt_v = np.array(target, dtype=float)
    up_v = np.array(up, dtype=float)
    fwd = tgt_v - eye_v
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up_v)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    mat = Gf.Matrix4d(1.0)
    mat.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    mat.SetRow(1, Gf.Vec4d(true_up[0], true_up[1], true_up[2], 0.0))
    mat.SetRow(2, Gf.Vec4d(-fwd[0], -fwd[1], -fwd[2], 0.0))
    mat.SetRow(3, Gf.Vec4d(eye_v[0], eye_v[1], eye_v[2], 1.0))
    return mat


# 2. 정식 월드(sim/worlds/project3_arena_single.usd) 오픈!
world_usd = SIM_DIR / 'worlds/project3_arena_single.usd'
ctx = omni.usd.get_context()
ctx.open_stage(str(world_usd.resolve()))
stage = ctx.get_stage()

# run_isaac_arena.py와 동일한 전체 맵 카메라 시점 설정
if not args.headless:
    persp = stage.GetPrimAtPath('/OmniverseKit_Persp')
    if persp:
        xf = UsdGeom.Xformable(persp)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(look_at_matrix((-0.55, -2.35, 1.95), (0.05, 0.10, 0.10)))

# 3. 정식 수거함 3개 + 기본 바닥 쓰레기 소품 배치 (origin_sim_m 반영!)
props_dir = SIM_DIR / 'models/props'
UsdGeom.Scope.Define(stage, '/World/MissionProps/set_1/Bins')
for bn in props_cfg['bins']:
    bx = ox_m + bn['xy_mm'][0] / 1000.0
    by = oy_m + bn['xy_mm'][1] / 1000.0
    p = stage.DefinePrim(f"/World/MissionProps/set_1/Bins/{bn['name']}", 'Xform')
    p.GetReferences().AddReference(str((props_dir / 'recycle_bin.usda').resolve()))
    xf = UsdGeom.Xformable(p)
    xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.0))
    xf.AddRotateZOp().Set(float(bn['yaw_deg']))
    p.GetVariantSets().GetVariantSet('binType').SetVariantSelection(bn['bin_type'])

# 4. 로봇 스폰 (검증된 투척 위치 RX, RY, RYAW_DEG)
finger = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/finger')
pm = UsdPhysics.MaterialAPI.Apply(finger.GetPrim())
pm.CreateStaticFrictionAttr(1.4)
pm.CreateDynamicFrictionAttr(1.4)
pm.CreateRestitutionAttr(0.05)

r = stage.DefinePrim('/World/Robot', 'Xform')
r.GetReferences().AddReference(str(args.robot_usd.resolve()))
rxf = UsdGeom.Xformable(r)
rxf.AddTranslateOp().Set(Gf.Vec3d(RX, RY, 0.002))
rxf.AddRotateZOp().Set(RYAW_DEG)

root_path = ee_l_path = ee_r_path = None
for q in Usd.PrimRange(r):
    if q.HasAPI(UsdPhysics.ArticulationRootAPI):
        root_path = str(q.GetPath())
    if q.GetName() == 'gripper_left_link':
        ee_l_path = str(q.GetPath())
    elif q.GetName() == 'gripper_right_link':
        ee_r_path = str(q.GetPath())
    if q.HasAPI(UsdPhysics.CollisionAPI) and q.GetParent().GetName() in ('gripper_left_link', 'gripper_right_link'):
        UsdShade.MaterialBindingAPI.Apply(q).Bind(finger, UsdShade.Tokens.weakerThanDescendants, 'physics')
    if q.IsA(UsdPhysics.RevoluteJoint) and q.GetName() in ('joint1', 'joint2', 'joint3', 'joint4'):
        d = UsdPhysics.DriveAPI.Apply(q, 'angular')
        d.CreateStiffnessAttr(45.0)
        d.CreateDampingAttr(1.8)
    elif q.IsA(UsdPhysics.PrismaticJoint) and q.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
        d = UsdPhysics.DriveAPI.Apply(q, 'linear')
        d.CreateStiffnessAttr(1200.0)
        d.CreateDampingAttr(12.0)

fj = UsdPhysics.FixedJoint.Define(stage, '/World/Anchor')
fj.CreateBody1Rel().SetTargets([Sdf.Path(root_path)])
fj.CreateLocalPos0Attr(Gf.Vec3f(RX, RY, 0.002))
fj.CreateLocalRot0Attr(Gf.Quatf(math.cos(math.radians(RYAW_DEG) / 2), 0, 0, math.sin(math.radians(RYAW_DEG) / 2)))
fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

# 던질 아이템 스폰
k = stage.DefinePrim('/World/ThrowItem', 'Xform')
k.GetReferences().AddReference(str((props_dir / f'{args.prop}.usda').resolve()))
UsdPhysics.MassAPI.Apply(k).CreateMassAttr(args.mass_g / 1000.0)
UsdGeom.Xformable(k).AddTranslateOp().Set(Gf.Vec3d(RX, RY + 0.20, 0.25))

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(15):
    app.update()
carb.settings.get_settings().set('/rtx/reflections/enabled', True)

body = Articulation([root_path])
item = RigidPrim(['/World/ThrowItem'])
ee_l = RigidPrim([ee_l_path])
ee_r = RigidPrim([ee_r_path])
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
CTRL = ARM + GRIP

Q_HOLD = [0.0, -0.35, 0.25, 0.30]
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
q_wind = [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']]
q_end = [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']]


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


for rr in range(args.rounds):
    tgt_open = np.array([Q_HOLD + [GRIP_OPEN, GRIP_OPEN]])
    body.set_dof_positions(tgt_open, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((1, 6)), dof_indices=CTRL)
    body.set_dof_position_targets(tgt_open, dof_indices=CTRL)
    for _ in range(5):
        app.update()
    mid = 0.5 * (ee_l.get_world_poses()[0].numpy()[0] + ee_r.get_world_poses()[0].numpy()[0])
    item.set_world_poses(positions=np.array([[mid[0], mid[1] + 0.012, mid[2]]]), orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
    item.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
    body.set_dof_position_targets(np.array([Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]]), dof_indices=CTRL)
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.40:
        app.update()

    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.65:
        u = quintic((tl.get_current_time() - t0) / 0.65)
        q = [Q_HOLD[j] + (q_wind[j] - Q_HOLD[j]) * u for j in range(4)]
        body.set_dof_position_targets(np.array([q + [GRIP_CLOSED, GRIP_CLOSED]]), dof_indices=CTRL)
        app.update()

    t0 = tl.get_current_time()
    dur = prm['t_swing']
    while tl.get_current_time() - t0 < dur:
        frac = min((tl.get_current_time() - t0) / dur, 1.0)
        u = quintic(frac)
        q = [q_wind[j] + (q_end[j] - q_wind[j]) * u for j in range(4)]
        g = GRIP_OPEN if frac >= prm['rel_frac'] else GRIP_CLOSED
        body.set_dof_position_targets(np.array([q + [g, g]]), dof_indices=CTRL)
        app.update()

    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 2.2:
        body.set_dof_position_targets(np.array([q_end + [GRIP_OPEN, GRIP_OPEN]]), dof_indices=CTRL)
        app.update()

    pos = item.get_world_poses()[0].numpy()[0]
    dist = math.hypot(pos[0] - BX, pos[1] - BY)
    inside = (abs(pos[0] - BX) <= 0.115) and (abs(pos[1] - BY) <= 0.090) and (0.002 <= pos[2] <= 0.16)
    print(f'[arena_demo] round {rr+1}/{args.rounds}: inside={inside} item=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f}) err={dist*100:.1f}cm', flush=True)

app.close()
