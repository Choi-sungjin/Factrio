#!/usr/bin/env python3
"""Check the built Factrio asset (needs pxr, e.g. Isaac Sim's python; no simulation is started).

  <python with pxr and xacro> sim/robot/tools/check_factrio.py [--asset sim/robot] [--description DIR] [--urdf F]

The reference URDF is expanded independently from the original factrio_description xacro (use_sim:=true, via
build_factrio.expand_xacro), or read from --urdf; no generated URDF file is needed. Works with stock usd-core: the
PhysX / Isaac / RTX sensor schemas are not registered there, so applied API schemas are read from the raw authored
apiSchemas list ops and their attributes by name.

Checks: every asset path in every layer is relative and stays inside the asset directory; the stage composes without
errors in each Physics variant; URDF links, bodies, masses and movable joints are all present; every URDF frame's
pose relative to base_footprint (zero joint positions) matches the USD world transforms; cameras, lidar, IMU and the
gripper mimic (PhysxMimicJointAPI:rotX) exist. Exit code 1 on any failure.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_factrio as B  # noqa: E402  (pure helpers; main() is not run)
from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--asset', type=Path, default=B.ROBOT_DIR)
ap.add_argument('--description', type=Path, default=B.ROBOT_DIR.parent.parent / 'factrio_description',
                help='factrio_description package whose xacro is expanded for reference')
ap.add_argument('--urdf', type=Path, help='expanded URDF to check against instead of the xacro')
args = ap.parse_args()
asset = args.asset.resolve()
urdf = args.urdf if args.urdf else B.expand_xacro(args.description.resolve())
fails = []


def check(ok, msg):
    print(('ok    ' if ok else 'FAIL  ') + msg)
    if not ok:
        fails.append(msg)


# 1. portability: walk the layer graph from the entry
seen, todo = set(), [asset / 'factrio.usda']
while todo:
    p = todo.pop().resolve()
    if p in seen:
        continue
    seen.add(p)
    layer = Sdf.Layer.FindOrOpen(str(p))
    check(layer is not None, f'opens {p.relative_to(asset)}')
    if layer is None:
        continue
    for ref in layer.GetCompositionAssetDependencies():
        bad = ref.startswith('/') or '://' in ref or '..' in Path(ref).parts or not ref.startswith('./')
        target = (p.parent / ref).resolve()
        check(not bad and asset in target.parents and target.exists(), f'{p.name}: asset path {ref}')
        todo.append(target)
for p in asset.rglob('*.usd*'):
    check(p.resolve() in seen, f'layer used: {p.relative_to(asset)}')

# 2. composition per variant
for variant in ('none', 'physics', 'physx'):
    st = Usd.Stage.Open(str(asset / 'factrio.usda'))
    st.GetDefaultPrim().GetVariantSet('Physics').SetVariantSelection(variant)
    errs = st.GetCompositionErrors() if hasattr(st, 'GetCompositionErrors') else []
    check(not errs, f'variant {variant}: composition errors {[str(e) for e in errs][:3]}')

def raw_apis(prim):
    """Applied API schema names as authored (list ops composed strongest-first), registered or not."""
    names = []
    for spec in reversed(prim.GetPrimStack()):  # weakest first
        op = spec.GetInfo('apiSchemas') if spec.HasInfo('apiSchemas') else None
        if op is not None:
            names = list(op.ApplyOperations(names))
    return set(names) | set(prim.GetAppliedSchemas())


# 3. structure against the URDF
colors, links, joints = B.parse_urdf(urdf)
st = Usd.Stage.Open(str(asset / 'factrio.usda'))  # default variant: physx
root = st.GetDefaultPrim()
check(root.GetName() == 'factrio' and st.GetMetadata('metersPerUnit') == 1.0, 'default prim factrio, metres')
prims = {p.GetName(): p for p in Usd.PrimRange(root.GetChild('Geometry'))}
check(all(n in prims for n in links), f'all {len(links)} URDF links are prims: missing {[n for n in links if n not in prims]}')
bodies = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
urdf_bodies = [n for n, l in links.items() if l['inertial'] and l['inertial'][1] > 0]
check(sorted(p.GetName() for p in bodies) == sorted(urdf_bodies), f'{len(urdf_bodies)} rigid bodies = URDF links with mass')
total = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in bodies)
check(abs(total - sum(links[n]['inertial'][1] for n in urdf_bodies)) < 1e-6, f'total mass {total:.6f} kg')
roots = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
check(len(roots) == 1, f'one articulation root: {[str(p.GetPath()) for p in roots]}')
movable = [j['name'] for j in joints if j['type'] in ('revolute', 'continuous', 'prismatic')]
phys = root.GetChild('Physics')
check(all(phys.GetChild(n) for n in movable), f'movable joints {movable}')
for j in joints:
    jp = phys.GetChild(j['name'])
    if j['type'] in ('revolute', 'prismatic') and jp:
        unit = 1.0 if j['type'] == 'prismatic' else B.DEG
        lo, hi = jp.GetAttribute('physics:lowerLimit').Get(), jp.GetAttribute('physics:upperLimit').Get()
        check(abs(lo * unit - j['limit']['lower']) < 1e-5 and abs(hi * unit - j['limit']['upper']) < 1e-5,
              f'{j["name"]} limits {lo:.4f}..{hi:.4f}')
mimic = phys.GetChild('gripper_right_joint')
mapis = raw_apis(mimic) if mimic else set()
check('PhysxMimicJointAPI:rotX' in mapis and not any(a.startswith('PhysxMimicJointAPI:trans') for a in mapis),
      f'gripper_right_joint PhysxMimicJointAPI:rotX (physx): {sorted(a for a in mapis if "Mimic" in a)}')
if mimic:
    tg = mimic.GetRelationship('physxMimicJoint:rotX:referenceJoint').GetTargets()
    axis = mimic.GetAttribute('physxMimicJoint:rotX:referenceJointAxis').Get()
    gearing = mimic.GetAttribute('physxMimicJoint:rotX:gearing').Get()
    mj = next(j for j in joints if j['name'] == 'gripper_right_joint')['mimic']
    check([t.name for t in tg] == [mj[0]] and axis in (None, 'rotX') and gearing is not None
          and abs(gearing + mj[1]) < 1e-6, f'mimic -> {[str(t) for t in tg]}, axis {axis}, gearing {gearing}')
xapis = {a for p in st.Traverse() for a in raw_apis(p)}
for api in ('PhysxArticulationAPI', 'PhysxJointAPI', 'PhysxMaterialAPI', 'IsaacRobotAPI', 'IsaacLinkAPI',
            'IsaacJointAPI'):
    check(api in xapis, f'{api} authored (raw apiSchemas)')

# 4. frames: URDF forward kinematics at zero vs USD world transforms, relative to base_footprint
parent = {j['child']: j for j in joints}


def urdf_pose(n):
    pose = B.IDENT
    while n in parent:
        pose = B.compose(parent[n]['origin'], pose)
        n = parent[n]['parent']
    return pose


cache = UsdGeom.XformCache()
ref = cache.GetLocalToWorldTransform(prims['base_footprint']).GetInverse()
worst = 0.0
for n in links:
    m = cache.GetLocalToWorldTransform(prims[n]) * ref  # row-vector: link -> base_footprint
    t, q = urdf_pose(n)
    r = B.qmat(q)
    err = max(abs(m[3][i] - t[i]) for i in range(3))
    err = max(err, max(abs(m.GetRow3(k)[i] - r[i][k]) for k in range(3) for i in range(3)))
    worst = max(worst, err)
    if err > 1e-6:
        check(False, f'frame {n} differs by {err:.2e}')
check(worst <= 1e-6, f'all frame poses match the URDF (worst {worst:.1e})')

# 5. cameras
for frame, cam in B.CAMERAS.items():
    p = prims.get(frame)
    c = p.GetChild(cam['prim']) if p else None
    check(bool(c) and c.IsA(UsdGeom.Camera), f'camera {cam["prim"]} under {frame}')
lidar = prims[B.LIDAR_FRAME].GetChild(B.LIDAR_PRIM) if B.LIDAR_FRAME in prims else None
check(bool(lidar) and lidar.GetTypeName() == 'OmniLidar' and set(B.LIDAR_APIS) <= raw_apis(lidar)
      and all(lidar.GetAttribute(n).HasAuthoredValue() for _, n, _ in B.LIDAR),
      f'OmniLidar {B.LIDAR_PRIM} under {B.LIDAR_FRAME} with {B.LIDAR_APIS}')
imu = prims[B.IMU_FRAME].GetChild(B.IMU_PRIM) if B.IMU_FRAME in prims else None
check(bool(imu) and imu.GetTypeName() == 'IsaacImuSensor'
      and all(imu.GetAttribute(n).HasAuthoredValue() for _, n, _ in B.IMU), f'IsaacImuSensor {B.IMU_PRIM} under {B.IMU_FRAME}')
for s in (lidar, imu):  # sensors sit at their URDF frame: no local transform of their own
    if s:
        check(not s.GetAttribute('xformOpOrder').HasAuthoredValue(), f'{s.GetName()} at its URDF frame origin')

print(f'\n{len(fails)} failure(s)')
sys.exit(1 if fails else 0)
