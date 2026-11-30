"""팔 링크 프레임 측정: 관절값 몇 개에서 link1~5·그리퍼 링크의 차체 기준 위치·자세를 찍어 URDF와 비교."""
import json
import math
import sys
from pathlib import Path

import numpy as np

from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
ctx = omni.usd.get_context()
assert ctx.open_stage(sys.argv[1])
stage = ctx.get_stage()
for p in list(stage.Traverse()):
    if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in JOINTS[:4]:
        d = UsdPhysics.DriveAPI.Apply(p, 'angular')
        d.CreateStiffnessAttr(200.)
        d.CreateDampingAttr(5.)
prims = list(stage.Traverse())
root = next(p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI))
names = ['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'gripper_left_link', 'gripper_right_link', 'end_effector_link']
paths = {}
for p in prims:
    if p.GetName() in names and p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() not in paths:
        paths[p.GetName()] = str(p.GetPath())
print('ROOT', root.GetPath(), 'LINKS', paths, flush=True)
clock = omni.timeline.get_timeline_interface()
clock.play()


def adv(s):
    end = clock.get_current_time() + s
    while clock.get_current_time() < end - 1e-6:
        app.update()


adv(.3)
body = Articulation(str(root.GetPath()))
ctrl = body.get_dof_indices(JOINTS)
bodies = {n: RigidPrim(p) for n, p in paths.items()}


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


out = []
for q in ([0, 0, 0, 0, 0], [0, .5, 0, 0, 0], [0, 0, .5, 0, 0], [0, 0, 0, .5, 0], [.4, .3, .2, .4, .01]):
    body.set_dof_positions(q, dof_indices=ctrl)
    body.set_dof_position_targets(q, dof_indices=ctrl)
    adv(1.)
    bp, bq = body.get_world_poses()
    bp, Rb = bp.numpy()[0], quat_mat(bq.numpy()[0])
    row = dict(q_cmd=q, q_meas=np.round(body.get_dof_positions(dof_indices=ctrl).numpy()[0], 4).tolist(), links={})
    for n, b in bodies.items():
        p, r = b.get_world_poses()
        p, R = p.numpy()[0], quat_mat(r.numpy()[0])
        row['links'][n] = dict(pos=np.round(Rb.T @ (p - bp), 4).tolist(), x_axis=np.round(Rb.T @ R[:, 0], 3).tolist())
    out.append(row)
    print(json.dumps(row), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
app.close()
