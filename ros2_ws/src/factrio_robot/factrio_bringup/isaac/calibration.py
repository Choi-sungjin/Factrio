"""Apply measured Real2Sim parameters to this run's anonymous session layer."""
import json
import math
from pathlib import Path
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade


def finite_vector(values, size):
    if len(values) != size or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid measured vector")
    return values


def mount(measured):
    xyz = finite_vector(measured["translation_m"], 3)
    x, y, z, w = finite_vector(measured["quaternion_xyzw"], 4)
    if abs(math.sqrt(x*x+y*y+z*z+w*w)-1) > .001:
        raise ValueError("Extrinsic quaternion must have unit norm")
    result = Gf.Matrix4d(1)
    result.SetRotate(Gf.Quatd(w, Gf.Vec3d(x,y,z)))
    result.SetTranslateOnly(Gf.Vec3d(*xyz))
    return result


def apply_profile(stage, base, filename):
    data = json.loads(Path(filename).read_text(encoding="utf-8")) if filename else {}
    stage.SetEditTarget(stage.GetSessionLayer())
    for stream, values in data.get("cameras", {}).items():
        if stream not in ("color", "depth"):
            raise ValueError("Unsupported camera stream")
        p = stage.GetPrimAtPath(f"{base}/sensor_{stream}")
        if "optical_to_base" in values:
            flip = Gf.Matrix4d(1)
            flip.SetScale(Gf.Vec3d(1,-1,-1))
            p.GetAttribute("xformOp:transform").Set(flip * mount(values["optical_to_base"]))
        if "intrinsics" in values:
            i = values["intrinsics"]
            w,h = i["width"],i["height"]
            fx,fy,cx,cy = finite_vector([i[k] for k in ("fx","fy","cx","cy")],4)
            if min(w,h,fx,fy)<=0 or not 0<=cx<w or not 0<=cy<h:
                raise ValueError("Invalid camera intrinsics")
            # Rectified pinhole streams. CameraInfo K is in pixels at the measured resolution.
            cam = UsdGeom.Camera(p)
            f = cam.GetFocalLengthAttr().Get()
            cam.GetHorizontalApertureAttr().Set(f*w/fx)
            cam.GetVerticalApertureAttr().Set(f*h/fy)
            cam.GetHorizontalApertureOffsetAttr().Set((w/2-cx)*f/fx)
            cam.GetVerticalApertureOffsetAttr().Set((cy-h/2)*f/fy)
    for name, values in data.get("objects", {}).items():
        if name not in ("PaperCarton","Can","Floor"):
            raise ValueError("Unsupported calibration object")
        p = stage.GetPrimAtPath("/World/"+name)
        if "mass_kg" in values:
            mass = values["mass_kg"]
            if name=="Floor" or not 0<mass<2:
                raise ValueError("Invalid movable object mass")
            UsdPhysics.MassAPI.Apply(p).CreateMassAttr(mass)
        if "static_friction" in values or "dynamic_friction" in values:
            static, dynamic = finite_vector([values["static_friction"],values["dynamic_friction"]],2)
            if not 0<=dynamic<=static<=3:
                raise ValueError("Invalid friction coefficients")
            material = UsdShade.Material.Define(stage,"/World/CalibrationMaterials/"+name)
            physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physics.CreateStaticFrictionAttr(static)
            physics.CreateDynamicFrictionAttr(dynamic)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")
    lidar = data.get("scan_to_base", {"translation_m":[-.0212,0,.138], "quaternion_xyzw":[0,0,0,1]})
    return mount(lidar)
