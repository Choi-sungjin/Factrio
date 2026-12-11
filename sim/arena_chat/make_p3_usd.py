"""프로젝트 3 URDF(손목 D435·차체 Pi 카메라)를 Isaac 로봇 USD로 바꾼다. 변환 설정은 waffle-mpx-lyrical의 sim/scene.py와 같다.

사용: python make_p3_usd.py ~/waffle_mpx/simulation/project3/waffle.urdf ~/waffle_mpx/simulation/project3
결과: <출력>/waffle.usda (+ converted/)
"""
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({'headless': True})

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402

urdf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
usd = URDFImporter(URDFImporterConfig(
    urdf_path=str(urdf), usd_path=str(out / 'converted'),
    merge_fixed_joints=True, fix_base=False, run_asset_transformer=False,
    joint_target_type={'wheel_.*': 'velocity', 'joint[1-4]': 'position', 'gripper_left_joint': 'position'},
    override_joint_stiffness={'wheel_.*': 0., 'joint[1-4]': 20., 'gripper_left_joint': 150.},
    override_joint_damping={'wheel_.*': 1., 'joint[1-4]': 1., 'gripper_left_joint': 5.})).import_urdf()
asset = out / 'waffle.usda'
Sdf.Layer.FindOrOpen(usd).Export(str(asset))
stage = Usd.Stage.Open(str(asset))
bodies = [p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
joints = [(p.GetName(), p.GetTypeName()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
print('[p3usd] asset', asset, flush=True)
print('[p3usd] bodies', bodies, flush=True)
print('[p3usd] joints', [j for j in joints if j[1] != 'PhysicsFixedJoint'], flush=True)
for p in stage.Traverse():
    if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in ('joint2', 'joint3', 'joint4'):
        j = UsdPhysics.RevoluteJoint(p)
        print('[p3usd] limit', p.GetName(), j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get(), flush=True)
app.close()
