"""정식 아레나 월드(sim/worlds/project3_arena_single.usd)에서 12종 토크 다변화 태스크별로
실제 로봇 전면 카메라(observation.images.front, 384x288)와 손목 카메라(observation.images.wrist, 384x288),
5자유도 관절 상태(observation.state), 8차원 토크·각속도(observation.torque_vel), 5자유도 목표 액션(action)을
20 Hz로 수집하여 SmolVLA / LeRobotDataset 변환용 시연 폴더를 생성한다 (성공 에피소드만 저장).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--summaries', type=Path, default=Path('/home/pa12/factory/throw_opt_torque12/all_12_tasks_summary.json'))
ap.add_argument('--out-demos', type=Path, default=Path('/home/pa12/factory/smolvla_throw_raw_demos'))
ap.add_argument('--eps-per-task', type=int, default=3, help='태스크당 수집할 변이 에피소드 수 (기본 12 x 3 = 36 에피소드)')
ap.add_argument('--fps', type=int, default=20)
ap.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'width': 800, 'height': 600})

import carb  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

carb.settings.get_settings().set('/app/runLoops/main/rateLimitEnabled', False)

W, H = 384, 288
ARM_KP = 45.0
GRIP_KP, GRIP_PINION_R = 1200.0, 0.014
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
PROP_EN = {'can_slim': 'can', 'pet_bottle': 'PET bottle', 'paper_pack': 'paper carton'}


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def look_at_local(eye, target, up=(0.0, 0.0, 1.0)) -> Gf.Matrix4d:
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


layout_data = json.loads((SIM_DIR / 'config/project3_arena_single_layout.json').read_text())
props_cfg = json.loads((SIM_DIR / 'config/mission_props.json').read_text())
ox_m, oy_m = layout_data['sets']['set_1']['origin_sim_m']
all_tasks = json.loads(args.summaries.read_text())

ctx = omni.usd.get_context()
ctx.open_stage(str((SIM_DIR / 'worlds/project3_arena_single.usd').resolve()))
stage = ctx.get_stage()

props_dir = SIM_DIR / 'models/props'
UsdGeom.Scope.Define(stage, '/World/MissionProps/set_1/Bins')
bin_coords = {}
for bn in props_cfg['bins']:
    bx = ox_m + bn['xy_mm'][0] / 1000.0
    by = oy_m + bn['xy_mm'][1] / 1000.0
    bin_coords[bn['name']] = (bx, by)
    p = stage.DefinePrim(f"/World/MissionProps/set_1/Bins/{bn['name']}", 'Xform')
    p.GetReferences().AddReference(str((props_dir / 'recycle_bin.usda').resolve()))
    xf = UsdGeom.Xformable(p)
    xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.0))
    xf.AddRotateZOp().Set(float(bn['yaw_deg']))
    p.GetVariantSets().GetVariantSet('binType').SetVariantSelection(bn['bin_type'])

finger = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/finger')
pm = UsdPhysics.MaterialAPI.Apply(finger.GetPrim())
pm.CreateStaticFrictionAttr(1.4)
pm.CreateDynamicFrictionAttr(1.4)

RYAW_DEG = 90.0
r = stage.DefinePrim('/World/Robot', 'Xform')
r.GetReferences().AddReference(str(args.robot_usd.resolve()))
rxf = UsdGeom.Xformable(r)
rxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.50, 0.002))
rxf.AddRotateZOp().Set(RYAW_DEG)

root_path = base_fp_path = link5_path = ee_l_path = ee_r_path = None
for q in Usd.PrimRange(r):
    if q.HasAPI(UsdPhysics.ArticulationRootAPI):
        root_path = str(q.GetPath())
    if q.GetName() == 'base_footprint' and q.HasAPI(UsdPhysics.RigidBodyAPI):
        base_fp_path = str(q.GetPath())
    elif q.GetName() == 'link5' and q.HasAPI(UsdPhysics.RigidBodyAPI):
        link5_path = str(q.GetPath())
    elif q.GetName() == 'gripper_left_link':
        ee_l_path = str(q.GetPath())
    elif q.GetName() == 'gripper_right_link':
        ee_r_path = str(q.GetPath())
    if q.HasAPI(UsdPhysics.CollisionAPI) and q.GetParent().GetName() in ('gripper_left_link', 'gripper_right_link'):
        UsdShade.MaterialBindingAPI.Apply(q).Bind(finger, UsdShade.Tokens.weakerThanDescendants, 'physics')
    if q.IsA(UsdPhysics.RevoluteJoint) and q.GetName() in ('joint1', 'joint2', 'joint3', 'joint4'):
        d = UsdPhysics.DriveAPI.Apply(q, 'angular')
        d.CreateStiffnessAttr(ARM_KP)
        d.CreateDampingAttr(1.8)
    elif q.IsA(UsdPhysics.PrismaticJoint) and q.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
        d = UsdPhysics.DriveAPI.Apply(q, 'linear')
        d.CreateStiffnessAttr(GRIP_KP)
        d.CreateDampingAttr(12.0)

fj = UsdPhysics.FixedJoint.Define(stage, '/World/Anchor')
fj.CreateBody1Rel().SetTargets([Sdf.Path(root_path)])
fj_pos_attr = fj.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.50, 0.002))
fj.CreateLocalRot0Attr(Gf.Quatf(math.cos(math.radians(RYAW_DEG) / 2), 0, 0, math.sin(math.radians(RYAW_DEG) / 2)))
fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

# 로봇 전면 차체 카메라(front: 수거함과 팔이 함께 보이는 시점) + 손목 카메라(wrist) 부착
cam_front = UsdGeom.Camera.Define(stage, f'{base_fp_path}/smolvla_front_cam')
cam_front.CreateFocalLengthAttr(13.5)
cam_front.CreateHorizontalApertureAttr(20.955)
cam_front.CreateVerticalApertureAttr(20.955 * H / W)
cam_front.CreateClippingRangeAttr(Gf.Vec2f(0.02, 15.0))
cam_front.AddTransformOp().Set(look_at_local((0.06, 0.0, 0.16), (0.60, 0.0, 0.14)))

wrist_parent = link5_path or base_fp_path
cam_wrist = UsdGeom.Camera.Define(stage, f'{wrist_parent}/smolvla_wrist_cam')
cam_wrist.CreateFocalLengthAttr(13.5)
cam_wrist.CreateHorizontalApertureAttr(20.955)
cam_wrist.CreateVerticalApertureAttr(20.955 * H / W)
cam_wrist.CreateClippingRangeAttr(Gf.Vec2f(0.01, 15.0))
cam_wrist.AddTransformOp().Set(look_at_local((0.02, 0.0, 0.055), (0.22, 0.0, 0.01)))

prod_front = rep.create.render_product(str(cam_front.GetPath()), (W, H))
ann_front = rep.AnnotatorRegistry.get_annotator('rgb')
ann_front.attach(prod_front)

prod_wrist = rep.create.render_product(str(cam_wrist.GetPath()), (W, H))
ann_wrist = rep.AnnotatorRegistry.get_annotator('rgb')
ann_wrist.attach(prod_wrist)

PROP_KEYS = sorted({(t['prop'], t['deform']) for t in all_tasks})
prop_prims = {}
for idx_p, (pn, dfm) in enumerate(PROP_KEYS):
    kp = stage.DefinePrim(f'/World/Prop_{pn}_{dfm}', 'Xform')
    kp.GetReferences().AddReference(str((props_dir / f'{pn}.usda').resolve()))
    vs = kp.GetVariantSets()
    if vs.HasVariantSet('deform'):
        avail = vs.GetVariantSet('deform').GetVariantNames()
        sel = dfm if dfm in avail else ('crushed' if 'crushed' in avail and dfm.startswith('crushed') else 'clean')
        vs.GetVariantSet('deform').SetVariantSelection(sel)
    UsdPhysics.MassAPI.Apply(kp).CreateMassAttr(0.035)
    UsdGeom.Xformable(kp).AddTranslateOp().Set(Gf.Vec3d(-0.75 + 0.18 * idx_p, -1.55, 0.04))
    prop_prims[(pn, dfm)] = kp

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(18):
    app.update()
carb.settings.get_settings().set('/rtx/reflections/enabled', False)

body = Articulation([root_path])
prop_views = {pk: RigidPrim([f'/World/Prop_{pk[0]}_{pk[1]}']) for pk in PROP_KEYS}
ee_l = RigidPrim([ee_l_path])
ee_r = RigidPrim([ee_r_path])
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
CTRL = ARM + GRIP

# 무부하 토크 기준
tgt_e = np.array([Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]])
body.set_dof_positions(tgt_e, dof_indices=CTRL)
body.set_dof_velocities(np.zeros((1, 6)), dof_indices=CTRL)
body.set_dof_position_targets(tgt_e, dof_indices=CTRL)
t0 = tl.get_current_time()
while tl.get_current_time() - t0 < 0.30:
    app.update()
TAU_EMPTY = ARM_KP * (np.array(Q_HOLD) - body.get_dof_positions().numpy()[0, ARM])

rng = np.random.default_rng(1234)
args.out_demos.mkdir(parents=True, exist_ok=True)
dt_rec = 1.0 / args.fps
saved_eps = 0

for tinfo in all_tasks:
    tid = tinfo['task_id']
    prop = tinfo['prop']
    deform = tinfo['deform']
    pk = (prop, deform)
    base_mass = tinfo['true_mass_g']
    gyaw_deg = tinfo['grasp_yaw_deg']
    gdz = tinfo['grasp_dz_m']
    bname = tinfo['bin_name']
    bx, by = bin_coords[bname]
    base_dist = tinfo['bin_dist_m']
    base_ang = tinfo['bin_angle_deg']
    prm0 = tinfo['best_params']

    for idx_p, opk in enumerate(PROP_KEYS):
        if opk != pk:
            prop_views[opk].set_world_poses(
                positions=np.array([[-0.75 + 0.18 * idx_p, -1.55, 0.04]]),
                orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
            )
            prop_views[opk].set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    for ep_k in range(args.eps_per_task):
        dist_m = base_dist if ep_k == 0 else float(base_dist + rng.uniform(-0.012, 0.012))
        ang_deg = base_ang if ep_k == 0 else float(base_ang + rng.uniform(-1.5, 1.5))
        mass_g = base_mass if ep_k == 0 else float(base_mass * rng.uniform(0.97, 1.03))
        prm = dict(prm0)
        prm['q1_aim'] = float(prm0['q1_aim'] + math.radians(ang_deg - base_ang) * 0.92)

        UsdPhysics.MassAPI(prop_prims[pk]).GetMassAttr().Set(mass_g / 1000.0)
        try:
            prop_views[pk].set_masses(masses=np.array([[mass_g / 1000.0]], dtype=np.float32))
        except Exception:
            pass

        arad = math.radians(ang_deg)
        rx = bx + dist_m * math.sin(arad)
        ry = by - dist_m * math.cos(arad)
        rq = np.array([[math.cos(math.radians(RYAW_DEG) / 2), 0.0, 0.0, math.sin(math.radians(RYAW_DEG) / 2)]])
        fj_pos_attr.Set(Gf.Vec3f(rx, ry, 0.002))
        body.set_world_poses(positions=np.array([[rx, ry, 0.002]]), orientations=rq)
        body.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

        tgt_open = np.array([Q_HOLD + [GRIP_OPEN, GRIP_OPEN]])
        body.set_dof_positions(tgt_open, dof_indices=CTRL)
        body.set_dof_velocities(np.zeros((1, 6)), dof_indices=CTRL)
        body.set_dof_position_targets(tgt_open, dof_indices=CTRL)
        for _ in range(6):
            app.update()

        mid = 0.5 * (ee_l.get_world_poses()[0].numpy()[0] + ee_r.get_world_poses()[0].numpy()[0])
        wyaw = math.radians(RYAW_DEG + gyaw_deg) * 0.5
        pv = prop_views[pk]
        pv.set_world_poses(
            positions=np.array([[mid[0], mid[1] + 0.012, mid[2] + gdz]]),
            orientations=np.array([[math.cos(wyaw), 0.0, 0.0, math.sin(wyaw)]]),
        )
        pv.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
        body.set_dof_position_targets(np.array([Q_HOLD + [GRIP_CLOSED, GRIP_CLOSED]]), dof_indices=CTRL)
        t0 = tl.get_current_time()
        while tl.get_current_time() - t0 < 0.35:
            app.update()

        # 파지 토크 실측
        dof_h = body.get_dof_positions().numpy()[0]
        dtau = np.abs(ARM_KP * (np.array(Q_HOLD) - dof_h[ARM]) - TAU_EMPTY)
        g_pos = float(0.5 * (dof_h[GRIP[0]] + dof_h[GRIP[1]]))
        tau_grip = max(0.0, g_pos - GRIP_CLOSED) * GRIP_KP * GRIP_PINION_R
        est_m = float(dtau[1]) / 0.000320

        frames_f, frames_w, steps = [], [], []
        q_wind = [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']]
        q_end = [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']]

        t_ep0 = tl.get_current_time()
        next_cap = t_ep0
        T_HOLD_REC, T_WIND, T_SW, T_POST = 0.15, 0.60, prm['t_swing'], 0.35
        T_TOTAL = T_HOLD_REC + T_WIND + T_SW + T_POST

        while tl.get_current_time() - t_ep0 < T_TOTAL:
            el = tl.get_current_time() - t_ep0
            if el < T_HOLD_REC:
                q_cmd = list(Q_HOLD)
                g_cmd = GRIP_CLOSED
            elif el < T_HOLD_REC + T_WIND:
                u = quintic((el - T_HOLD_REC) / T_WIND)
                q_cmd = [Q_HOLD[j] + (q_wind[j] - Q_HOLD[j]) * u for j in range(4)]
                g_cmd = GRIP_CLOSED
            elif el < T_HOLD_REC + T_WIND + T_SW:
                frac = min((el - T_HOLD_REC - T_WIND) / T_SW, 1.0)
                u = quintic(frac)
                q_cmd = [q_wind[j] + (q_end[j] - q_wind[j]) * u for j in range(4)]
                g_cmd = GRIP_OPEN if frac >= prm['rel_frac'] else GRIP_CLOSED
            else:
                q_cmd = list(q_end)
                g_cmd = GRIP_OPEN

            body.set_dof_position_targets(np.array([q_cmd + [g_cmd, g_cmd]]), dof_indices=CTRL)
            app.update()

            now = tl.get_current_time()
            if now + 1e-6 >= next_cap:
                next_cap = now + dt_rec
                df = ann_front.get_data()
                dw = ann_wrist.get_data()
                if df is not None and getattr(df, 'size', 0) and dw is not None and getattr(dw, 'size', 0):
                    q_now = body.get_dof_positions().numpy()[0]
                    qd_now = body.get_dof_velocities().numpy()[0, ARM]
                    g_now = float(0.5 * (q_now[GRIP[0]] + q_now[GRIP[1]]))
                    frames_f.append(np.asarray(df[:, :, :3], dtype=np.uint8).copy())
                    frames_w.append(np.asarray(dw[:, :, :3], dtype=np.uint8).copy())
                    steps.append({
                        't': len(steps),
                        'state': [round(float(q_now[ARM[j]]), 5) for j in range(4)] + [round(g_now, 5)],
                        'torque_vel': [
                            round(float(tau_grip), 5),
                            round(float(dtau[1]), 5),
                            round(float(dtau[2]), 5),
                            round(float(dtau[3]), 5),
                            *[round(float(qd_now[j]), 4) for j in range(4)],
                        ],
                        'action': [round(float(q_cmd[j]), 5) for j in range(4)] + [round(float(g_cmd), 5)],
                    })

        # 비행 완료 후 실제 수거함 안착 확인
        t_f0 = tl.get_current_time()
        while tl.get_current_time() - t_f0 < 1.25:
            app.update()

        pos = pv.get_world_poses()[0].numpy()[0]
        inside = (abs(pos[0] - bx) <= 0.118) and (abs(pos[1] - by) <= 0.092) and (0.001 <= pos[2] <= 0.165)
        err_cm = math.hypot(pos[0] - bx, pos[1] - by) * 100.0
        if not inside or len(steps) < 10:
            print(f'[vla_render] SKIP {tid} ep{ep_k}: inside={inside} err={err_cm:.1f}cm', flush=True)
            continue

        ep_dir = args.out_demos / f'{tid}_ep{ep_k:02d}'
        (ep_dir / 'frames_front').mkdir(parents=True, exist_ok=True)
        (ep_dir / 'frames_wrist').mkdir(parents=True, exist_ok=True)
        for k_f, (im_f, im_w) in enumerate(zip(frames_f, frames_w)):
            Image.fromarray(im_f).save(ep_dir / 'frames_front' / f'{k_f:03d}.jpg', quality=92)
            Image.fromarray(im_w).save(ep_dir / 'frames_wrist' / f'{k_f:03d}.jpg', quality=92)
        (ep_dir / 'steps.jsonl').write_text('\n'.join(json.dumps(s) for s in steps) + '\n')
        task_str = (
            f"Overhead throw {PROP_EN[prop]} ({est_m:.0f}g, grip_tau={tau_grip:.3f}Nm) into {bname} "
            f"at {dist_m:.2f}m {ang_deg:+.0f}deg"
        )
        meta = {
            'episode_dir': ep_dir.name,
            'task_id': tid,
            'task': task_str,
            'task_ko': f'{tinfo["label_ko"]} 객체를 {bname}({dist_m*100:.0f}cm, {ang_deg:+.0f}°)에 오버헤드 스로우인으로 던져 넣어라',
            'prop': prop,
            'bin_name': bname,
            'dist_m': round(dist_m, 4),
            'angle_deg': round(ang_deg, 2),
            'grip_torque_nm': round(tau_grip, 4),
            'estimated_mass_g': round(est_m, 1),
            'landing_err_cm': round(err_cm, 2),
            'num_frames': len(steps),
            'fps': args.fps,
            'success': True,
        }
        (ep_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        saved_eps += 1
        print(f'[vla_render] SAVED ({saved_eps}) {ep_dir.name}: {len(steps)} frames @ {args.fps}Hz, err={err_cm:.1f}cm', flush=True)

print(f'[vla_render] COMPLETE: {saved_eps} verified visual+torque episodes saved to {args.out_demos}', flush=True)
app.close()
