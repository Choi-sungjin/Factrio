"""Export an occupancy map for localization in the supplied axis-aligned Isaac maze (meters)."""
import argparse
import math
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics


def export_map(scene, output):
    stage = Usd.Stage.Open(str(scene))
    floor = stage.GetPrimAtPath("/World/Floor")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(floor).ComputeAlignedRange()
    x0, y0, _ = bounds.GetMin()
    x1, y1, _ = bounds.GetMax()
    step = .025
    width, height = math.ceil((x1-x0)/step), math.ceil((y1-y0)/step)
    cells = bytearray([254]) * (width*height)
    for p in stage.GetPrimAtPath("/World").GetChildren():
        if p == floor or not p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        box = cache.ComputeWorldBound(p).ComputeAlignedRange()
        left, bottom, _ = box.GetMin()
        right, top, _ = box.GetMax()
        for j in range(max(0, math.floor((bottom-y0)/step)), min(height, math.ceil((top-y0)/step))):
            row = (height-1-j)*width
            start, end = max(0, math.floor((left-x0)/step)), min(width, math.ceil((right-x0)/step))
            cells[row+start:row+end] = bytes(end-start)
    output.mkdir(parents=True, exist_ok=True)
    (output / "maze.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode()+cells)
    (output / "maze.yaml").write_text(f"image: maze.pgm\nmode: trinary\nresolution: {step}\norigin: [{x0}, {y0}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("recycling.usda"))
    args = parser.parse_args()
    export_map(args.scene, args.output)
