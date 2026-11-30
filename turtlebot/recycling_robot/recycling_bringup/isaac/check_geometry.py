"""Compare the default stationary Isaac capture against the nominal URDF and scene geometry."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics


def urdf_pose(joints, link):
    if link == "base_footprint":
        return np.eye(4)
    joint = joints[link]
    origin = joint.find("origin")
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    r, p, y = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    pose = np.eye(4)
    pose[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                    [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]
    pose[:3, 3] = xyz
    return urdf_pose(joints, joint.find("parent").get("link")) @ pose


def box_distance(origin, direction, bounds):
    near, far = 0., math.inf
    for lo, hi, x, v in zip(*bounds, origin, direction):
        if abs(v) < 1e-12:
            if not lo <= x <= hi:
                return math.inf
        else:
            a, b = sorted(((lo-x)/v, (hi-x)/v))
            near, far = max(near, a), min(far, b)
    return near if near <= far else math.inf


def evaluate(capture, scene_file):
    here = Path(__file__).resolve().parent
    scene = Usd.Stage.Open(str(scene_file.resolve()))
    joints = {j.find("child").get("link"): j for j in
              ET.parse(here.parents[2] / "model/waffle.urdf").getroot().findall("joint")}
    cache = UsdGeom.XformCache()
    def matrix(prim):
        return np.asarray(cache.GetLocalToWorldTransform(prim)).T
    base = scene.GetPrimAtPath("/World/Robot/Geometry/base_footprint")
    frames = {}
    for child, link in (("sensor_color", "camera_color_optical_frame"),
                        ("sensor_depth", "camera_depth_optical_frame"),
                        ("wheel_left_link", "wheel_left_link"), ("wheel_right_link", "wheel_right_link")):
        expected = urdf_pose(joints, link)
        actual = np.linalg.inv(matrix(base)) @ matrix(base.GetChild(child))
        if child.startswith("sensor_"):
            actual = actual @ np.diag([1, -1, -1, 1])
        result = dict(urdf_xyz_m=expected[:3, 3].tolist(), usd_xyz_m=actual[:3, 3].tolist(),
                      position_error_mm=float(np.linalg.norm(actual[:3, 3]-expected[:3, 3])*1000))
        if child.startswith("sensor_"):
            cosine = (np.trace(actual[:3, :3].T @ expected[:3, :3])-1)/2
            result["optical_rotation_error_deg"] = math.degrees(math.acos(np.clip(cosine, -1, 1)))
        frames[child] = result
    # Only static blockers at the nominal scan height. All are axis-aligned in this fixture.
    origin = urdf_pose(joints, "base_scan")[:3, 3]
    boxes = {}
    for prim in scene.GetPrimAtPath("/World").GetChildren():
        if not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        xf = matrix(prim)
        if not np.allclose(xf[:3, :3], np.diag(np.diag(xf[:3, :3]))):
            raise ValueError(f"Expected an axis-aligned fixture at {prim.GetPath()}")
        half = np.abs(xf.diagonal()[:3]) * UsdGeom.Cube(prim).GetSizeAttr().Get()/2
        lo, hi = xf[:3, 3]-half, xf[:3, 3]+half
        if lo[2] <= origin[2] <= hi[2]:
            boxes[prim.GetName()] = (lo[:2], hi[:2])
    observation = json.loads((capture / "observation.json").read_text())
    scan = np.asarray(observation["scan_m"], dtype=float)
    bearings = observation["angle_min"] + np.arange(len(scan))*observation["angle_increment"]
    expected = np.array([min(box_distance(origin[:2], (math.cos(a), math.sin(a)), b)
                             for b in boxes.values()) for a in bearings])
    valid = np.isfinite(scan) & np.isfinite(expected)
    errors = np.abs(scan[valid]-expected[valid])*1000
    front = int(np.argmin(abs(bearings)))
    depth = np.asarray(Image.open(capture / "depth_mm.png"))
    depth_ref_mm = (boxes["Front"][0][0]-frames["sensor_depth"]["urdf_xyz_m"][0])*1000
    return dict(reference="Nominal stationary start pose and URDF; no physical measurements",
                scene=scene_file.name,
                mounts=frames, scan_origin_urdf_m=origin.tolist(), static_blockers=list(boxes),
                scan=dict(count=len(scan), paired=int(valid.sum()), mean_abs_mm=float(errors.mean()),
                          p95_abs_mm=float(np.percentile(errors, 95)), max_abs_mm=float(errors.max()),
                          forward_observed_m=scan[front], forward_expected_m=expected[front]),
                depth_center=dict(observed_mm=int(depth[depth.shape[0]//2, depth.shape[1]//2]),
                                  expected_mm=depth_ref_mm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("recycling.usda"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.capture, args.scene), indent=2, allow_nan=False))
