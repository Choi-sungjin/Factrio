"""Capture a calibrated-frame observation of the recycling scene using Isaac Sim's Python."""
import argparse
import json
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("recycling.usda"))
parser.add_argument("--calibration", type=Path)
args = parser.parse_args()
app = SimulationApp({"headless": True})
try:
    import numpy as np
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import UsdPhysics
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sensor_rig import SensorRig

    context = omni.usd.get_context()
    if not context.open_stage(str(args.scene.resolve())):
        raise RuntimeError("Could not open scene")
    stage = context.get_stage()
    base = "/World/Robot/Geometry/base_footprint"
    root = stage.GetPrimAtPath(base)
    if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError("Missing Waffle articulation")
    rig = SensorRig(stage, base, calibration=args.calibration)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(100):
        app.update()
    rgb, depth, scan = rig.sample()
    if rgb.shape != (240, 320, 3) or rgb.max() == rgb.min() or depth.shape != (240, 320):
        raise RuntimeError(f"Invalid RGB-D frame {rgb.shape}, {depth.shape}")
    good = np.isfinite(depth) & (depth > 0) & (depth < 10)
    if good.mean() < 0.05:
        raise RuntimeError("Insufficient metric depth returns")
    scan = [r if math.isfinite(r) else None for r in scan]
    if sum(v is not None for v in scan) < len(scan)/2:
        raise RuntimeError("Insufficient LiDAR returns")
    args.output.mkdir(exist_ok=True, parents=True)
    Image.fromarray(rgb).save(args.output / "rgb.png")
    Image.fromarray(np.where(good, depth * 1000, 0).astype(np.uint16)).save(args.output / "depth_mm.png")
    carton_z = omni.usd.get_world_transform_matrix(stage.GetPrimAtPath("/World/PaperCarton")).ExtractTranslation()[2]
    data = dict(scan_m=scan, angle_min=-math.pi, angle_increment=math.tau/len(scan),
                range_min_m=rig.range_min, range_max_m=rig.range_max,
                valid_depth_fraction=float(good.mean()), carton_z_m=carton_z,
                sensor_model="ideal planar PhysX raycast; RGB and depth have distinct optical frames")
    (args.output / "observation.json").write_text(json.dumps(data))
    if not 0.005 < carton_z < 0.05:
        raise RuntimeError(f"Unexpected settled carton height {carton_z}")
    print("ISAAC_OBSERVATION_OK", args.output, flush=True)
finally:
    app.close()
