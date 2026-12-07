import argparse
import json
import math
import os
import random
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTS = HERE.parents[1] / 'waffle-rmx52' / 'exts'
LAYOUT = HERE.parents[1] / 'sim' / 'config' / 'project3_arena_quad_layout.json'
PROPS_CFG = HERE.parents[1] / 'sim' / 'config' / 'mission_props.json'

parser = argparse.ArgumentParser(description='AstraV2 Isaac Sim: mission map + robot + virtual OpenCR + sensors')
parser.add_argument('--scene', type=Path, default=HERE / 'scene.usda')
parser.add_argument('--pose', default=None, help='x,y,yaw_deg in the world frame (default: set_1 start)')
parser.add_argument('--seed', type=int, default=None, help='randomize Item1/2/3 XY+yaw inside floor_drop_zones_mm')
parser.add_argument('--obstacle', choices=['none', 'bypass', 'blocking'], default='none')
parser.add_argument('--headless', action='store_true')
parser.add_argument('--window', default='1280x800', help='GUI window WxH')
parser.add_argument('--fast', action='store_true', help='no real-time cap')
parser.add_argument('--command-delay', type=float, default=0.0, metavar='S')
parser.add_argument('--render-hz', type=float, default=None, metavar='HZ',
                    help='render rate in sim time (default 30 headless, 40 GUI)')
parser.add_argument('--renderer', choices=['textured', 'full'], default=None,
                    help='textured: MinimalRendering, full: RealTimePathTracing (default textured headless, full GUI)')
parser.add_argument('--pet-collision', choices=['profile', 'original'], default='profile',
                    help='PET collision mode: profile (exact convex frusta) or original (source asset)')
args = parser.parse_args()
if args.renderer is None:
    args.renderer = 'textured' if args.headless else 'full'
if args.render_hz is None:
    args.render_hz = 30.0 if args.headless else 40.0
if not args.scene.is_file():
    parser.error(f'no scene {args.scene}')
if not 0.0 < args.render_hz < float('inf'):
    parser.error(f'--render-hz must be a positive finite rate, got {args.render_hz}')
width, height = (int(v) for v in args.window.lower().split('x'))
port = os.environ.get('ASTRA_OPENCR_PORT') or '/tmp/astrav2-opencr'

from isaacsim import SimulationApp

app_config = {'headless': args.headless, 'disable_viewport_updates': args.headless,
              'window_width': width, 'window_height': height, 'width': width, 'height': height - 120}
if args.renderer == 'textured':
    app_config.update(renderer='MinimalRendering', minimal_shading_mode=2)
else:
    app_config.update(renderer='RealTimePathTracing')
app = SimulationApp(app_config)

import carb.settings
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

settings = carb.settings.get_settings()
settings.set_string('/exts/waffle.vopencr/port', port)
settings.set_float('/exts/waffle.vopencr/command_delay_s', args.command_delay)
manager = omni.kit.app.get_app().get_extension_manager()
manager.add_path(str(EXTS))
for ext in ('waffle.vopencr', 'waffle.sensors'):
    manager.set_extension_enabled_immediate(ext, True)
if settings.get('/exts/waffle.vopencr/port') != port:
    app.close()
    raise SystemExit(f'[astra] waffle.vopencr port is {settings.get("/exts/waffle.vopencr/port")}, expected {port}')


PAPER_PACK_SCALE = 40.0 / 55.0


def apply_paper_pack_scale(stage: Usd.Stage, scale: float = PAPER_PACK_SCALE) -> tuple[int, tuple[float, float, float] | None]:
    expected = tuple(d * scale for d in (0.055, 0.055, 0.095))
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    candidates = [
        p for p in stage.Traverse() if not p.IsInstanceProxy() and any(
            s.path == Sdf.Path('/PaperPack')
            and ('/' + (s.layer.realPath or s.layer.identifier).replace('\\', '/').lower()).endswith('/sim/models/props/paper_pack.usda')
            for s in p.GetPrimStack()
        )
    ]
    patched, measured = 0, None
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for pack_prim in candidates:
            body = pack_prim.GetChild('Body')
            if not body.IsValid():
                raise RuntimeError(f'paper_pack missing Body child at {pack_prim.GetPath()}')
            pre = bbox_cache.ComputeLocalBound(body).ComputeAlignedRange()
            measured = tuple(float(v) for v in pre.GetSize())
            if all(abs(s - e) <= 1e-5 for s, e in zip(measured, expected)) and abs(float(pre.GetMin()[2])) <= 1e-5:
                continue
            # New develop sim/models/props/paper_pack.usda is already real-size (37x50x118 mm); only scale legacy 55x55x95 mm placeholder.
            if not (abs(measured[0] - 0.055) < 0.005 and abs(measured[1] - 0.055) < 0.005):
                continue
            if pack_prim.IsInstance():
                pack_prim.SetInstanceable(False)
            for child in pack_prim.GetChildren():
                if not child.IsA(UsdGeom.Xformable):
                    continue
                xf = UsdGeom.Xformable(child)
                ops = [op for op in xf.GetOrderedXformOps() if op.GetOpType() in (UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeScale)]
                for op in ops:
                    if (val := op.Get()) is not None:
                        op.Set(type(val)(*(float(c) * scale for c in val)))
                if not any(op.GetOpType() == UsdGeom.XformOp.TypeScale for op in ops):
                    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(scale, scale, scale))
            com_attr = UsdPhysics.MassAPI(pack_prim).GetCenterOfMassAttr()
            if com_attr and com_attr.HasAuthoredValue() and (com := com_attr.Get()) is not None:
                com_attr.Set(type(com)(*(float(c) * scale for c in com)))
            bbox_cache.Clear()
            post = bbox_cache.ComputeLocalBound(pack_prim.GetChild('Body')).ComputeAlignedRange()
            measured, min_z = tuple(float(v) for v in post.GetSize()), float(post.GetMin()[2])
            if any(abs(s - e) > 1e-5 for s, e in zip(measured, expected)) or abs(min_z) > 1e-5:
                raise RuntimeError(f'paper_pack {pack_prim.GetPath()} composed Body size={measured} min_z={min_z}, expected {expected} min_z=0')
            patched += 1
    return patched, measured


def randomize_items(stage: Usd.Stage, seed: int, robot_xy: tuple[float, float]) -> dict[str, tuple[float, float, float]]:
    layout = json.loads(LAYOUT.read_text())
    props = json.loads(PROPS_CFG.read_text())
    ox_m, oy_m = layout['sets']['set_1']['origin_sim_m']
    zones = props['floor_drop_zones_mm']
    items_cfg = props['default_items']
    rng = random.Random(seed)
    placed: list[tuple[float, float]] = []
    summary: dict[str, tuple[float, float, float]] = {}
    zone_order = list(zones)
    rng.shuffle(zone_order)
    for idx, it in enumerate(items_cfg):
        prim_path = f"/World/MissionProps/set_1/Items/{it['name']}"
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise RuntimeError(f'missing item prim {prim_path}')
        chosen = None
        for attempt in range(300):
            z = zone_order[idx % len(zone_order)] if attempt < 120 else rng.choice(zones)
            x_m = ox_m + rng.uniform(z['x_range'][0], z['x_range'][1]) / 1000.0
            y_m = oy_m + rng.uniform(z['y_range'][0], z['y_range'][1]) / 1000.0
            if math.hypot(x_m - robot_xy[0], y_m - robot_xy[1]) < 0.48:
                continue
            if any(math.hypot(x_m - px, y_m - py) < 0.34 for px, py in placed):
                continue
            chosen = (x_m, y_m, round(rng.uniform(-180.0, 180.0), 1))
            break
        if chosen is None:
            raise RuntimeError(f'failed to sample non-overlapping pose for {it["name"]} with seed={seed}')
        x_m, y_m, yaw_deg = chosen
        placed.append((x_m, y_m))
        t_attr = prim.GetAttribute('xformOp:translate')
        cur_t = t_attr.Get() if t_attr and t_attr.HasAuthoredValue() else Gf.Vec3d(0.0, 0.0, 0.002)
        z_m = float(cur_t[2]) if cur_t is not None else 0.002
        t_attr.Set(Gf.Vec3d(x_m, y_m, z_m))
        r_attr = prim.GetAttribute('xformOp:rotateZ')
        if r_attr:
            r_attr.Set(float(yaw_deg))
        summary[f"{it['name']}:{it['asset']}"] = (round(x_m, 4), round(y_m, 4), yaw_deg)
    return summary


def frame_arena():
    sx, sy = json.loads(LAYOUT.read_text())['size_m'][:2]
    size = max(sx, sy)
    try:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[0.0, -0.75 * size, 1.1 * size], target=[0.0, -0.05 * size, 0.0])
    except Exception as e:
        print(f'[astra] arena camera not set: {e}', flush=True)


def announce_obstacle(variant):
    try:
        import rclpy
        import rclpy.signals
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
    except ImportError as e:
        print(f'[astra] /astra/sim_obstacle not published, the grasp server will refuse to plan: {e}', flush=True)
        return None
    if not rclpy.ok():
        rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = rclpy.create_node('astra_sim')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    publisher = node.create_publisher(String, '/astra/sim_obstacle', qos)
    publisher.publish(String(data=variant))
    return node, publisher


measure = None
try:
    context = omni.usd.get_context()
    if not context.open_stage(str(args.scene)):
        raise RuntimeError(f'cannot open {args.scene}')
    stage = context.get_stage()
    app.reset_render_settings()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        robot_xy = (-1.442, -1.822)
        if args.pose:
            x, y, yaw = (float(v) for v in args.pose.split(','))
            robot_xy = (x, y)
            robot = stage.GetPrimAtPath('/World/Robot')
            robot.GetAttribute('xformOp:translate').Set(Gf.Vec3d(x, y, 0.0))
            robot.GetAttribute('xformOp:rotateZ').Set(yaw)
        if args.seed is not None:
            rand_info = randomize_items(stage, args.seed, robot_xy)
            print(f'[astra] seed={args.seed} randomized items: {json.dumps(rand_info)}', flush=True)
        if args.obstacle != 'none':
            obstacles = stage.GetPrimAtPath('/World/MissionProps/set_1/Obstacles')
            obstacles.GetVariantSets().GetVariantSet('obstacle').SetVariantSelection(args.obstacle)
        if args.pet_collision == 'profile':
            from pet_collision import apply_pet_profile_collision

            n_pet = apply_pet_profile_collision(stage)
            print(f'[astra] pet_collision=profile patched {n_pet} PET item(s)', flush=True)
        n_pack, pack_size = apply_paper_pack_scale(stage, PAPER_PACK_SCALE)
        if n_pack and pack_size is not None:
            print(
                f'[astra] paper_pack patched {n_pack} carton item(s) at scale={PAPER_PACK_SCALE:.6f} '
                f'({pack_size[0] * 1e3:.2f}x{pack_size[1] * 1e3:.2f}x{pack_size[2] * 1e3:.2f} mm)',
                flush=True,
            )
    if not args.headless:
        frame_arena()

    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager

    RenderingManager.set_dt(1.0 / args.render_hz)
    SimulationManager.enable_fabric(True)
    if os.environ.get('ASTRA_MEASURE'):
        from measure import Measure

        measure = Measure.start(stage, os.environ['ASTRA_MEASURE'])
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    announced = announce_obstacle(args.obstacle)
    print(f'[astra] scene {args.scene.name} playing, obstacle={args.obstacle}, pet_collision={args.pet_collision}, opencr={port}, renderer={args.renderer}, render={args.render_hz:g}Hz', flush=True)

    start = time.monotonic()
    last = (0.0, 0.0)
    while app.is_running():
        app.update()
        sim = settings.get('/waffle/sim_time')
        sim = float(sim if sim is not None else timeline.get_current_time())
        wall = time.monotonic() - start
        if sim > wall and not args.fast:
            time.sleep(sim - wall)
        if wall - last[1] >= 10.0:
            print(f'[astra] real-time factor {(sim - last[0]) / (wall - last[1]):.2f}', flush=True)
            last = (sim, wall)
except BaseException as e:
    if measure:
        measure.error('run', e)
    raise
finally:
    if measure:
        measure.close()
    app.close()
