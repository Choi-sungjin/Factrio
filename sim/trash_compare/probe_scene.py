"""장면 측정: 그리퍼 패드 간격, 바퀴 주행, 카메라 내부 파라미터, 방 크기 (헤드리스, 로봇 1대).
사용: ~/pa-course/IsaacLab-6.1/.venv/bin/python probe_scene.py ~/waffle_mpx/simulation/scene.usda out.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

scene, out = Path(sys.argv[1]), Path(sys.argv[2])
from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({'headless': True})
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

sys.path.insert(0, str(Path.home() / 'waffle_mpx/src/learning'))
from actions import JOINTS  # noqa: E402

ctx = omni.usd.get_context()
assert ctx.open_stage(str(scene.resolve()))
stage = ctx.get_stage()
report = {}

# 평가기와 같은 손끝 패드·게인
material = UsdShade.Material.Define(stage, '/World/FingerRubber')
fr = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
fr.CreateStaticFrictionAttr(1.2)
fr.CreateDynamicFrictionAttr(1.0)
pads = {}
for p in list(stage.Traverse()):
    for side, sign in [('left', 1), ('right', -1)]:
        if p.GetName() == f'gripper_{side}_link' and p.HasAPI(UsdPhysics.RigidBodyAPI):
            pad = UsdGeom.Cube.Define(stage, str(p.GetPath()) + '/FingerPad')
            pad.CreateSizeAttr(1.)
            pad.AddTranslateOp().Set(Gf.Vec3d(.055, -sign * .002, 0))
            pad.AddScaleOp().Set(Gf.Vec3f(.021, .016, .016))
            UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(material, materialPurpose='physics')
            pads[side] = (str(p.GetPath()), sign)
    if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in JOINTS[:4]:
        d = UsdPhysics.DriveAPI.Apply(p, 'angular')
        d.CreateStiffnessAttr(1.75)
        d.CreateDampingAttr(.085)
    if p.GetName() in ('gripper_left_joint', 'gripper_right_joint') and p.IsA(UsdPhysics.PrismaticJoint):
        d = UsdPhysics.DriveAPI.Apply(p, 'linear')
        d.CreateStiffnessAttr(1200.)
        d.CreateDampingAttr(12.)

prims = list(stage.Traverse())
root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
cam = next(p for p in prims if p.GetName() == 'sensor_color')
c = UsdGeom.Camera(cam)
f, ha, va = c.GetFocalLengthAttr().Get(), c.GetHorizontalApertureAttr().Get(), c.GetVerticalApertureAttr().Get()
report['camera'] = dict(path=str(cam.GetPath()), focal=f, h_aperture=ha, v_aperture=va,
                        fx_640=640 * f / ha, hfov_deg=math.degrees(2 * math.atan(ha / (2 * f))))
cache = UsdGeom.XformCache()
for name in ('Floor', 'Front', 'Back', 'Left', 'Right', 'Block'):
    prim = stage.GetPrimAtPath(f'/World/{name}')
    if prim:
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(prim).ComputeAlignedRange()
        report[f'bbox_{name}'] = [list(bb.GetMin()), list(bb.GetMax())]

# 드라이브 종류(바퀴)
drives = {}
for p in prims:
    if p.GetName() in ('wheel_left_joint', 'wheel_right_joint'):
        drives[p.GetName()] = dict(type=p.GetTypeName(), apis=[str(a) for a in p.GetAppliedSchemas()])
        for kind in ('angular', 'linear'):
            d = UsdPhysics.DriveAPI.Get(p, kind)
            if d:
                drives[p.GetName()][kind] = dict(stiffness=d.GetStiffnessAttr().Get(), damping=d.GetDampingAttr().Get(),
                                                 max_force=d.GetMaxForceAttr().Get())
report['wheel_drives'] = drives

clock = omni.timeline.get_timeline_interface()
clock.play()


def advance(seconds):
    end = clock.get_current_time() + seconds
    for _ in range(math.ceil(seconds * 240) + 120):
        app.update()
        if clock.get_current_time() >= end - 1e-6:
            return
    raise RuntimeError('clock stuck')


advance(.5)
body = Articulation(str(root.GetPath()))
report['dof_names'] = list(body.dof_names)
ctrl = body.get_dof_indices(JOINTS)
wheels = body.get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
right = body.get_dof_indices('gripper_right_joint') if 'gripper_right_joint' in body.dof_names else None
links = {s: (RigidPrim(path), sign) for s, (path, sign) in pads.items()}


def pad_center(side):
    prim, sign = links[side]
    p, q = prim.get_world_poses()
    p, (w, x, y, z) = p.numpy()[0], q.numpy()[0]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return p + R @ np.array([.055, -sign * .002, 0.])



def pose():
    p, q = body.get_world_poses()
    p, q = p.numpy()[0], q.numpy()[0]
    w, x, y, z = q
    return p, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


report['base_start'] = dict(xyz=pose()[0].tolist(), yaw=pose()[1])
# 그리퍼 간격
gaps = {}
for g in (-.010, -.0095, 0., .012, .019):
    body.set_dof_position_targets([0., 0., 0., 0., g], dof_indices=ctrl)
    if right is not None:
        body.set_dof_position_targets([g], dof_indices=right)
    advance(1.)
    a, b = pad_center('left'), pad_center('right')
    gaps[str(g)] = dict(center_dist=float(np.linalg.norm(a - b)), inner_gap=float(np.linalg.norm(a - b) - .016),
                        measured=float(body.get_dof_positions(dof_indices=ctrl).numpy()[0][-1]))
report['gripper_gap_m'] = gaps
# 손끝 위치(관절 0)
report['pad_mid_at_zero'] = ((pad_center('left') + pad_center('right')) / 2).tolist()

# 주행: 바퀴 속도 목표
tests = {}
for name, (wl, wr) in {'forward_3rad_s': (3., 3.), 'turn_3rad_s': (-3., 3.)}.items():
    p0, y0 = pose()
    t0 = clock.get_current_time()
    body.set_dof_velocity_targets([wl, wr], dof_indices=wheels)
    advance(2.)
    body.set_dof_velocity_targets([0., 0.], dof_indices=wheels)
    p1, y1 = pose()
    advance(.5)
    p2, y2 = pose()
    tests[name] = dict(seconds=2., dxy=float(np.linalg.norm(p1[:2] - p0[:2])), dyaw=float(math.remainder(y1 - y0, 2 * math.pi)),
                       coast_dxy=float(np.linalg.norm(p2[:2] - p1[:2])), dz=float(p1[2] - p0[2]))
report['drive'] = tests
report['wheel_vel_measured'] = body.get_dof_velocities(dof_indices=wheels).numpy()[0].tolist()
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=1))
clock.stop()
app.close()
