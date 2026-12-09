"""정식 아레나 월드(sim/worlds/project3_arena_single.usd)에서
종이팩(paper_pack), 페트병(pet_bottle), 알루미늄 캔(can_slim) 3종 쓰레기의 다양한 무게·변형·파지토크 조건별
오버헤드 스로우인 성공 장면을 2분할(전체 지도 뷰 + 투척 클로즈업 뷰 + 실시간 토크 HUD) mp4 영상으로 녹화한다.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--summaries', type=Path, default=Path('/home/pa12/factory/throw_opt_torque12/all_12_tasks_summary.json'))
ap.add_argument('--out-mp4', type=Path, default=Path('/home/pa12/factory/throw_opt_torque12/arena_all_props_success.mp4'))
ap.add_argument('--robot-usd', type=Path, default=Path.home() / 'waffle_mpx/simulation/factrio_dev/waffle.usda')
ap.add_argument('--gui', action='store_true')
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': not args.gui, 'width': 1440, 'height': 900})

import carb  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

carb.settings.get_settings().set('/app/runLoops/main/rateLimitEnabled', False)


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


def quintic(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


layout_data = json.loads((SIM_DIR / 'config/project3_arena_single_layout.json').read_text())
props_cfg = json.loads((SIM_DIR / 'config/mission_props.json').read_text())
ox_m, oy_m = layout_data['sets']['set_1']['origin_sim_m']  # [-0.931, -1.101]

all_tasks = {t['task_id']: t for t in json.loads(args.summaries.read_text())}
# 종이팩 2종 + 페트병 2종 + 알루미늄 캔 2종 = 총 6개 대표 태스크 연속 시연
SHOWCASE_IDS = [
    'T01_pack_narrow_22g',
    'T03_pack_rem_offset_75g',
    'T04_pet_empty_30g',
    'T06_pet_quarter_105g',
    'T09_can_crushed_28g',
    'T11_can_half_offset_115g',
]

# 정식 아레나 오픈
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

# 로봇 스폰 (FixedJoint의 LocalPos0를 매 태스크마다 옮겨 정확한 투척 위치에 고정)
finger = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/finger')
pm = UsdPhysics.MaterialAPI.Apply(finger.GetPrim())
pm.CreateStaticFrictionAttr(1.4)
pm.CreateDynamicFrictionAttr(1.4)
pm.CreateRestitutionAttr(0.04)

RYAW_DEG = 90.0
r = stage.DefinePrim('/World/Robot', 'Xform')
r.GetReferences().AddReference(str(args.robot_usd.resolve()))
rxf = UsdGeom.Xformable(r)
rxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.50, 0.002))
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
fj_pos_attr = fj.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.50, 0.002))
fj.CreateLocalRot0Attr(Gf.Quatf(math.cos(math.radians(RYAW_DEG) / 2), 0, 0, math.sin(math.radians(RYAW_DEG) / 2)))
fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

# 6개 시연용 (prop, deform) 조합을 tl.play() 전에 미리 스폰하여 PhysX SimulationView 무효화 방지
PROP_KEYS = sorted({(all_tasks[tid]['prop'], all_tasks[tid]['deform']) for tid in SHOWCASE_IDS})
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
    UsdGeom.Xformable(kp).AddTranslateOp().Set(Gf.Vec3d(-0.7 + 0.18 * idx_p, -1.5, 0.04))
    prop_prims[(pn, dfm)] = kp

# 카메라 2대: 좌측 = 전체 아레나 맵 조감도, 우측 = 로봇 & 대상 수거함 클로즈업
W, H = 640, 720
cam_full = UsdGeom.Camera.Define(stage, '/World/CamFull')
cam_full.CreateFocalLengthAttr(15.0)
cam_full.CreateHorizontalApertureAttr(20.955)
cam_full.CreateVerticalApertureAttr(20.955 * H / W)
cam_full.CreateClippingRangeAttr(Gf.Vec2f(0.02, 30.0))
cam_full.AddTransformOp().Set(look_at_matrix((0.0, -2.15, 2.25), (0.0, 0.08, 0.05)))

cam_close = UsdGeom.Camera.Define(stage, '/World/CamClose')
cam_close.CreateFocalLengthAttr(17.0)
cam_close.CreateHorizontalApertureAttr(20.955)
cam_close.CreateVerticalApertureAttr(20.955 * H / W)
cam_close.CreateClippingRangeAttr(Gf.Vec2f(0.02, 30.0))
close_xf_op = cam_close.AddTransformOp()
close_xf_op.Set(look_at_matrix((0.0, -0.2, 0.75), (0.0, 0.85, 0.12)))

prod_full = rep.create.render_product('/World/CamFull', (W, H))
ann_full = rep.AnnotatorRegistry.get_annotator('rgb')
ann_full.attach(prod_full)

prod_close = rep.create.render_product('/World/CamClose', (W, H))
ann_close = rep.AnnotatorRegistry.get_annotator('rgb')
ann_close.attach(prod_close)

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(20):
    app.update()
carb.settings.get_settings().set('/rtx/reflections/enabled', True)

body = Articulation([root_path])
prop_views = {pk: RigidPrim([f'/World/Prop_{pk[0]}_{pk[1]}']) for pk in PROP_KEYS}
ee_l = RigidPrim([ee_l_path])
ee_r = RigidPrim([ee_r_path])
names = list(body.dof_names)
ARM = [names.index(n) for n in ('joint1', 'joint2', 'joint3', 'joint4')]
GRIP = [names.index(n) for n in ('gripper_left_joint', 'gripper_right_joint')]
CTRL = ARM + GRIP
Q_HOLD = [0.0, -0.35, 0.25, 0.30]
GRIP_OPEN, GRIP_CLOSED = 0.019, -0.0084

fdir = args.out_mp4.parent / 'arena_showcase_frames'
if fdir.exists():
    for old in fdir.glob('*.png'):
        old.unlink()
fdir.mkdir(parents=True, exist_ok=True)
font_b = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 21)
font_m = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 17)
font_s = ImageFont.truetype('/usr/share/fonts/truetype/nanum/NanumSquareB.ttf', 15)

fr = {'n': 0, 'next': 0.0}
hud = {'title': '', 'torque_line': '', 'traj_line': '', 'phase': '', 'banner': None}


def render_frame():
    im = Image.new('RGB', (2 * W, H))
    d1, d2 = ann_full.get_data(), ann_close.get_data()
    if d1 is not None and getattr(d1, 'size', 0):
        im.paste(Image.fromarray(np.asarray(d1[:, :, :3], dtype=np.uint8)), (0, 0))
    if d2 is not None and getattr(d2, 'size', 0):
        im.paste(Image.fromarray(np.asarray(d2[:, :, :3], dtype=np.uint8)), (W, 0))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 2 * W, 92], fill=(12, 16, 24))
    dr.text((16, 10), f"정식 아레나 전체 맵 & 토크 기반 투척 — {hud['title']}", font=font_b, fill=(110, 255, 175))
    dr.text((16, 40), hud['torque_line'], font=font_s, fill=(255, 225, 130))
    dr.text((16, 64), hud['traj_line'], font=font_s, fill=(185, 225, 255))

    dr.rectangle([0, H - 36, 2 * W, H], fill=(12, 16, 24))
    dr.text((16, H - 28), "[좌] 정식 아레나 전체 지도 (1862×2202mm · Nav2 안전 위치)", font=font_s, fill=(220, 220, 220))
    dr.text((W + 16, H - 28), f"[우] 오버헤드 스로우인 클로즈업  |  상태: {hud['phase']}", font=font_m, fill=(255, 255, 100))
    dr.line([(W, 92), (W, H - 36)], fill=(80, 90, 110), width=2)

    if hud['banner']:
        txt, ok = hud['banner']
        col = (80, 255, 110) if ok else (255, 95, 95)
        dr.rectangle([W + 40, H // 2 - 30, 2 * W - 40, H // 2 + 30], fill=(0, 0, 0))
        dr.text((W + 65, H // 2 - 14), txt, font=font_b, fill=col)
    return im


def step_sim():
    app.update()
    now = tl.get_current_time()
    if now + 1e-6 >= fr['next']:
        fr['next'] = now + 1.0 / 30.0
        render_frame().save(fdir / f'{fr["n"]:05d}.png')
        fr['n'] += 1


for idx_s, tid in enumerate(SHOWCASE_IDS, start=1):
    tinfo = all_tasks[tid]
    prop = tinfo['prop']
    deform = tinfo['deform']
    mass_g = tinfo['true_mass_g']
    gyaw_deg = tinfo['grasp_yaw_deg']
    gdz = tinfo['grasp_dz_m']
    bname = tinfo['bin_name']
    dist_m = tinfo['bin_dist_m']
    ang_deg = tinfo['bin_angle_deg']
    prm = tinfo['best_params']
    mt = tinfo['measured_torques']

    pk = (prop, deform)
    # 비활성 소품은 화면 밖으로 이동
    for idx_p, opk in enumerate(PROP_KEYS):
        if opk != pk:
            prop_views[opk].set_world_poses(
                positions=np.array([[-0.75 + 0.18 * idx_p, -1.55, 0.04]]),
                orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
            )
            prop_views[opk].set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    UsdPhysics.MassAPI(prop_prims[pk]).GetMassAttr().Set(mass_g / 1000.0)
    try:
        prop_views[pk].set_masses(masses=np.array([[mass_g / 1000.0]], dtype=np.float32))
    except Exception:
        pass

    # 로봇 위치 계산 (로봇 북향 +90도 기준: ang_deg > 0 이면 좌측(-X), ang_deg < 0 이면 우측(+X))
    bx, by = bin_coords[bname]
    ang_rad = math.radians(ang_deg)
    rx = bx + dist_m * math.sin(ang_rad)
    ry = by - dist_m * math.cos(ang_rad)
    rq = np.array([[math.cos(math.radians(RYAW_DEG) / 2), 0.0, 0.0, math.sin(math.radians(RYAW_DEG) / 2)]])
    fj_pos_attr.Set(Gf.Vec3f(rx, ry, 0.002))
    body.set_world_poses(positions=np.array([[rx, ry, 0.002]]), orientations=rq)
    body.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))

    # 클로즈업 카메라를 현재 로봇-수거함 사선 구도로 이동
    cam_x = rx + (-0.48 if ang_deg <= 0 else 0.48)
    close_xf_op.Set(look_at_matrix((cam_x, ry - 0.52, 0.64), (0.5 * (rx + bx), 0.5 * (ry + by) + 0.05, 0.14)))

    hud['title'] = f"[{idx_s}/6] {tinfo['label_ko']} → {bname} (거리 {dist_m*100:.0f}cm, 각도 {ang_deg:+.0f}°)"
    hud['torque_line'] = (
        f"실측 파지 토크: τ_grip={mt['grip_torque_nm']:.4f} N·m (F={mt['grip_force_n']:.1f} N)  |  "
        f"팔 유지 토크: Δτ_j2={mt['delta_tau_j2_nm']:.4f} N·m, Δτ_j4={mt['delta_tau_j4_nm']:.4f} N·m  →  토크 환산 무게 {mt['estimated_mass_g']:.1f} g"
    )
    hud['traj_line'] = (
        f"계산된 궤적: q1={prm['q1_aim']:+.3f} rad, q2={prm['q2_wind']:+.2f}→{prm['q2_end']:+.2f} rad, "
        f"스윙 t_swing={prm['t_swing']:.3f} s, 그리퍼 개방 rel_frac={prm['rel_frac']*100:.1f}%  (스톨 0건)"
    )
    hud['banner'] = None
    hud['phase'] = '파지 & 토크 계측'

    # 파지 초기화
    tgt_open = np.array([Q_HOLD + [GRIP_OPEN, GRIP_OPEN]])
    body.set_dof_positions(tgt_open, dof_indices=CTRL)
    body.set_dof_velocities(np.zeros((1, 6)), dof_indices=CTRL)
    body.set_dof_position_targets(tgt_open, dof_indices=CTRL)
    for _ in range(8):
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

    fr['next'] = tl.get_current_time()
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.45:
        step_sim()

    q_wind = [prm['q1_aim'], prm['q2_wind'], prm['q3_wind'], prm['q4_wind']]
    q_end = [prm['q1_aim'], prm['q2_end'], prm['q3_end'], prm['q4_end']]

    hud['phase'] = '조준 & 오버헤드 와인드업'
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 0.60:
        u = quintic((tl.get_current_time() - t0) / 0.60)
        q = [Q_HOLD[j] + (q_wind[j] - Q_HOLD[j]) * u for j in range(4)]
        body.set_dof_position_targets(np.array([q + [GRIP_CLOSED, GRIP_CLOSED]]), dof_indices=CTRL)
        step_sim()

    hud['phase'] = '스로우인 스윙 & 릴리즈!'
    t0 = tl.get_current_time()
    dur = prm['t_swing']
    while tl.get_current_time() - t0 < dur:
        frac = min((tl.get_current_time() - t0) / dur, 1.0)
        u = quintic(frac)
        q = [q_wind[j] + (q_end[j] - q_wind[j]) * u for j in range(4)]
        g = GRIP_OPEN if frac >= prm['rel_frac'] else GRIP_CLOSED
        body.set_dof_position_targets(np.array([q + [g, g]]), dof_indices=CTRL)
        step_sim()

    hud['phase'] = '포물선 비행 & 수거함 안착'
    t0 = tl.get_current_time()
    while tl.get_current_time() - t0 < 1.55:
        body.set_dof_position_targets(np.array([q_end + [GRIP_OPEN, GRIP_OPEN]]), dof_indices=CTRL)
        step_sim()

    pos = pv.get_world_poses()[0].numpy()[0]
    err_cm = math.hypot(pos[0] - bx, pos[1] - by) * 100.0
    inside = (abs(pos[0] - bx) <= 0.118) and (abs(pos[1] - by) <= 0.092) and (0.001 <= pos[2] <= 0.165)
    hud['phase'] = '투척 완료'
    hud['banner'] = (f"{'성공!' if inside else '실패'}  {bname} 안착 (중심 오차 {err_cm:.1f} cm)", inside)
    still = render_frame()
    for _ in range(36):
        still.save(fdir / f'{fr["n"]:05d}.png')
        fr['n'] += 1
    print(f'[showcase] {tid} -> {bname}: inside={inside}, err={err_cm:.1f}cm', flush=True)

subprocess.run([
    'ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fdir / '%05d.png'),
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21', str(args.out_mp4),
], check=True)
print(f'[showcase] saved video: {args.out_mp4} ({fr["n"]} frames)', flush=True)
app.close()
