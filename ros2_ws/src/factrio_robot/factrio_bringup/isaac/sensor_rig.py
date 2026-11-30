"""Isaac-only capture glue. Camera models and attachment transforms come from the composed USD."""
import math
import numpy as np
import omni.physx
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom


class SensorRig:
    # Nominal LDS-03 at 10 Hz (4 kHz sampling). Rays share one simulation pose.
    scan_count = 400
    range_min = 0.05
    range_max = 12.0

    def __init__(self, stage, base, resolution=(320, 240), calibration=None):
        from calibration import apply_profile
        self.lidar_mount = apply_profile(stage, base, calibration)
        self.base = stage.GetPrimAtPath(base)
        self.products = []
        for suffix, annotator in [("color", "rgb"), ("depth", "distance_to_image_plane")]:
            path = f"{base}/sensor_{suffix}"
            if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
                raise RuntimeError(f"Missing {path}")
            camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
            if suffix == "depth":
                focal = camera.GetFocalLengthAttr().Get()
                self.depth_k = (focal * resolution[0] / camera.GetHorizontalApertureAttr().Get(),
                                focal * resolution[1] / camera.GetVerticalApertureAttr().Get(),
                                resolution[0] * (.5-camera.GetHorizontalApertureOffsetAttr().Get()/camera.GetHorizontalApertureAttr().Get()),
                                resolution[1] * (.5+camera.GetVerticalApertureOffsetAttr().Get()/camera.GetVerticalApertureAttr().Get()))
            product = rep.create.render_product(path, resolution)
            sensor = rep.AnnotatorRegistry.get_annotator(annotator)
            sensor.attach([product])
            self.products.append((sensor, product))

    def sample(self):
        rgb = np.asarray(self.products[0][0].get_data())[..., :3]
        depth = np.asarray(self.products[1][0].get_data())
        if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or not depth.size:
            raise RuntimeError("RGB-D render products are unavailable")
        xf = omni.usd.get_world_transform_matrix(self.base)
        xf = self.lidar_mount * xf
        origin = xf.ExtractTranslation()
        query = omni.physx.get_physx_scene_query_interface()
        scan = []
        for i in range(self.scan_count):
            angle = -math.pi + math.tau * i / self.scan_count
            direction = xf.TransformDir(Gf.Vec3d(math.cos(angle), math.sin(angle), 0)).GetNormalized()
            distances = []

            def hit(result):
                if not str(result.rigid_body).startswith("/World/Robot/"):
                    distances.append(float(result.distance))
                return True

            query.raycast_all(tuple(origin), tuple(direction), self.range_max, hit)
            nearest = min(distances, default=math.inf)
            # A surface in the blind zone still occludes everything behind it.
            scan.append(nearest if nearest >= self.range_min else math.nan)
        return np.ascontiguousarray(rgb), np.ascontiguousarray(depth, dtype="<f4"), scan
