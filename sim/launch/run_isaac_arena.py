#!/usr/bin/env python3
"""Launch Project 3 Arena ('quad' 4-set or 'single' 1-set) in Isaac Sim 6.1/6.2 with mission props & ROS 2 Lyrical bridge.

Features:
  - '--layout single|quad'  : 1-set isolated arena (default) or 4-set 2x2 shared-wall classroom block
  - '--set 1|2|3|4'         : Choose active set (1:SW, 2:SE, 3:NW, 4:NE)
  - '--props default|all-sets|none' : Spawn official Project 3 stands (tags 21-23), 3 White PLA bins (tags 30-32),
                                      and 3 trash items (can_slim, pet_bottle, paper_pack) from sim/config/mission_props.json
  - '--seed INT'            : Randomize item-to-stand assignment, offset, and yaw (like draw_round.py)
  - '--vlm-case ...'        : Unit-test presets on Space3 ('normal', 'multi_normal', 'ambiguous', 'absent')
  - '--obstacle ...'        : 'none' (default), 'bypass', or 'blocking', plus live ROS topic '/sim/obstacle'
  - ROS 2 Lyrical bridge    : Compatible with waffle_mpx (mode:=isaac) AND '--direct-cmd-vel'
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIM_DIR.parent


def sim_log(level: str, message: str) -> None:
    """Short Korean status line; keep detailed Isaac/Kit diagnostics in its native log."""
    colors = {'시작': '\033[34m', '완료': '\033[32m', '주의': '\033[33m', '오류': '\033[1;31m'}
    color = colors.get(level, '\033[36m') if (sys.stdout.isatty() and 'NO_COLOR' not in os.environ) else ''
    reset = '\033[0m' if color else ''
    print(f"{color}{datetime.now().strftime('%H:%M:%S')} [{level}] [Isaac] {message}{reset}", flush=True)


def korean_choice(value: str, mapping: dict[str, str]) -> str:
    return mapping.get(value, value)

SET_ALIASES = {
    '1': 'set_1', 'sw': 'set_1', 'set_1': 'set_1',
    '2': 'set_2', 'se': 'set_2', 'set_2': 'set_2',
    '3': 'set_3', 'nw': 'set_3', 'set_3': 'set_3',
    '4': 'set_4', 'ne': 'set_4', 'set_4': 'set_4',
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--layout', choices=['single', 'quad'], default='single',
                   help='single = 1-set isolated arena (default), quad = 4-set 2x2 classroom block')
    p.add_argument('--set', dest='arena_set', default='1',
                   help='Active set in quad mode: 1(SW), 2(SE), 3(NW), 4(NE)')
    p.add_argument('--slot', choices=['start', 'south', 'center', 'north'], default='start',
                   help='Preset robot spawn slot inside the chosen set (default: start = SW start zone facing +X)')
    p.add_argument('--pose', default=None,
                   help='Override robot spawn pose as "x_m,y_m,yaw_deg" in world frame')
    p.add_argument('--start-jitter', action='store_true',
                   help='--slot start: sample the spawn inside the whole green start area (seeded by --seed) instead of '
                        'the saved map start mark (mission_props.json robot_start_map_xyyaw_deg); the printed map pose '
                        'must then be given to AMCL (init_x/y/yaw_deg) and mission_node (start_xyyaw)')
    p.add_argument('--shuffle-bins', action='store_true',
                   help='Shuffle which bin (tag 30/31/32) stands in which slot, seeded by --seed (the field draws it per run)')
    p.add_argument('--cam-hz', type=float, default=0.0,
                   help='Wrist color + aligned depth publish rate in sim time (0 = every 2nd update, the old behaviour)')
    p.add_argument('--pi-hz', type=float, default=0.0,
                   help='Front Pi camera publish rate in sim time (0 = every 2nd update)')
    p.add_argument('--render-on-demand', action='store_true',
                   help='Render each camera only for --render-warmup updates before it publishes (needs --cam-hz / '
                        '--pi-hz > 0); otherwise every render product renders on every update')
    p.add_argument('--render-warmup', type=int, default=2,
                   help='Updates a paused camera renders before its image is read (render pipeline latency)')
    p.add_argument('--profile', action='store_true',
                   help='Print the real-time factor and per-stage main-loop times every 10 s of wall time')
    p.add_argument('--raw-depth', action='store_true',
                   help='Also render /camera/depth/image_rect_raw (an extra render product nothing in the stack reads)')
    p.add_argument('--all-sets', action='store_true',
                   help='In quad mode, spawn 4 robots (one in each of the 4 sets)')
    p.add_argument('--props', choices=['default', 'all-sets', 'none'], default='default',
                   help='default = mission props in active set (or all sets with --all-sets); all-sets = all 4 sets; none = walls only')
    p.add_argument('--props-config', type=Path, default=SIM_DIR / 'config' / 'mission_props.json',
                   help='JSON file defining stand/bin/item/obstacle coordinates inside each set')
    p.add_argument('--seed', type=int, default=None,
                   help='Randomize scattered floor positions & yaw of the 3 trash items')
    p.add_argument('--item-pose', choices=['random', 'mixed', 'upright', 'fallen'], default='random',
                   help='Floor trash orientation: random (default, standing/lying sampled per item), upright, fallen, or mixed')
    p.add_argument('--trash-pool', choices=['real', 'extra', 'mixed'], default='real',
                   help='Trash asset pool: real = classroom real props only (default), extra = sim/models/props/extra_scans/, mixed = real + extra')
    p.add_argument('--item-deform', choices=['random', 'clean', 'dented_squeeze', 'crushed_axial', 'crushed_kink', 'crushed_side', 'crushed'],
                   default='random', help='Trash mesh deformation variant: random (default) or fixed mode')
    p.add_argument('--vlm-case', choices=['normal', 'multi_normal', 'ambiguous', 'absent'], default='normal',
                   help='VLM unit-test floor item arrangement preset (normal, multi_normal, ambiguous=2 cans, absent=no can)')
    p.add_argument('--item-xy', default=None,
                   help='Scenario: place the default items (can, PET, paper in mission_props order) at set-frame mm '
                        '"x,y[,yaw];x,y[,yaw];..." (fewer entries = fewer items), e.g. one behind the east divider')
    p.add_argument('--bin-jitter-mm', type=float, default=0.0,
                   help='Scenario: move each bin off its slot by up to this (x +-J, y 0..-J away from the wall), '
                        'drawn from --seed; the mission must use the tag poses, not the slots')
    p.add_argument('--bin-yaw-jitter-deg', type=float, default=0.0,
                   help='Scenario: turn each bin by up to +- this many degrees (with --seed)')
    p.add_argument('--obstacle-xy', default=None,
                   help='Scenario: put the obstacle box at set-frame mm "x,y[,yaw]" (overrides --obstacle presets; '
                        'with --obstacle dynamic it cycles there), e.g. between the start and a bin tag')
    p.add_argument('--obstacle', choices=['none', 'bypass', 'blocking', 'dynamic'], default='none',
                   help='Nav2 test obstacle box (205x205x70 mm): static preset, dynamic appear/disappear cycle, or live /sim/obstacle')
    p.add_argument('--obstacle-period', type=float, default=15.0,
                   help='In --obstacle dynamic mode, seconds each appear/disappear phase lasts (default: 15s on, 15s off)')
    p.add_argument('--no-robot', action='store_true',
                   help='Load arena (+ props) without spawning a robot')
    p.add_argument('--no-ros', action='store_true',
                   help='Run Isaac Sim without starting the ROS 2 Lyrical bridge')
    p.add_argument('--direct-cmd-vel', action='store_true',
                   help='Also accept /cmd_vel directly and publish /odom + TF odom->base_footprint')
    p.add_argument('--robot-usd', type=Path, default=None,
                   help='Path to robot waffle.usda (auto-detected or converted from URDF if omitted)')
    p.add_argument('--urdf', type=Path, default=None,
                   help='Path to turtlebot3_manipulation URDF')
    p.add_argument('--render', choices=['rt', 'pt'], default='rt',
                   help='rt = Real-Time with RTX reflections (default), pt = PathTracing (spp 16 + OptiX denoiser)')
    p.add_argument('--panel-ior', type=float, default=2.6,
                   help='Glossy wall panel index of refraction (Turtle_Ninja --real default: 2.6)')
    p.add_argument('--panel-rough', type=float, default=0.08,
                   help='Glossy wall panel roughness (Turtle_Ninja --real default: 0.08)')
    p.add_argument('--dome-yaw', type=float, default=0.0,
                   help='Classroom panorama Z rotation in degrees')
    p.add_argument('--headless', action='store_true', help='Run without GUI window')
    p.add_argument('--steps', type=int, default=0, help='Stop after N simulation steps (0 = run until closed)')
    p.add_argument('--snapshot', type=Path, default=None,
                   help='Render verification screenshots into this directory and exit')
    p.add_argument('--record-mp4', type=Path, default=None,
                   help='Record 3D RTX overhead overview video directly via Replicator -> ffmpeg MP4')
    return p.parse_args()


args = parse_args()
if args.snapshot is not None and args.steps == 0:
    args.headless = True

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': args.headless, 'width': 1280, 'height': 960})

import omni.physx  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402


def look_at_matrix(eye: tuple[float, float, float], target: tuple[float, float, float],
                   up: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> Gf.Matrix4d:
    eye_v = np.array(eye, dtype=float)
    tgt_v = np.array(target, dtype=float)
    up_v = np.array(up, dtype=float)
    fwd = tgt_v - eye_v
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up_v)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    m = Gf.Matrix4d(1.0)
    m.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    m.SetRow(1, Gf.Vec4d(cam_up[0], cam_up[1], cam_up[2], 0.0))
    m.SetRow(2, Gf.Vec4d(-fwd[0], -fwd[1], -fwd[2], 0.0))
    m.SetRow(3, Gf.Vec4d(eye_v[0], eye_v[1], eye_v[2], 1.0))
    return m


def resolve_urdf_and_robot_usd() -> tuple[Path | None, Path | None]:
    cache_dir = REPO_DIR / 'logs' / 'sim_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    desc_dir = REPO_DIR / 'ros2_ws' / 'src' / 'factrio_description'
    xacro_file = desc_dir / 'urdf' / 'turtlebot3_manipulation.urdf.xacro'

    src_mtime = 0.0
    if desc_dir.exists():
        src_files = (list(desc_dir.rglob('*.xacro')) + list(desc_dir.rglob('*.stl'))
                     + list(desc_dir.rglob('*.obj')) + list(desc_dir.rglob('*.mtl')))
        if src_files:
            src_mtime = max(p.stat().st_mtime for p in src_files)

    urdf_path = args.urdf if (args.urdf and args.urdf.exists()) else None
    if urdf_path is None and xacro_file.exists():
        out_urdf = cache_dir / 'waffle.urdf'
        if not out_urdf.exists() or out_urdf.stat().st_mtime < src_mtime:
            raw_urdf = cache_dir / 'waffle_raw.urdf'
            cmd = (
                f'source /opt/ros/lyrical/setup.bash && '
                f'[ -f "{REPO_DIR}/ros2_ws/install/setup.bash" ] && source "{REPO_DIR}/ros2_ws/install/setup.bash"; '
                f'xacro "{xacro_file}" use_sim:=true > "{raw_urdf}"'
            )
            r = subprocess.run(['bash', '-lc', cmd], capture_output=True, text=True)
            if r.returncode == 0 and raw_urdf.exists() and raw_urdf.stat().st_size > 100:
                root = ET.parse(raw_urdf).getroot()
                for tag in ('ros2_control', 'mujoco'):
                    for elem in list(root.findall(tag)):
                        root.remove(elem)
                for mesh in root.findall('.//mesh'):
                    fn = mesh.get('filename', '')
                    if fn.startswith('package://factrio_description/'):
                        rel = fn.removeprefix('package://factrio_description/')
                        mesh.set('filename', str((desc_dir / rel).resolve()))
                ET.ElementTree(root).write(out_urdf, encoding='utf-8', xml_declaration=True)
                raw_urdf.unlink(missing_ok=True)
        if out_urdf.exists():
            urdf_path = out_urdf

    if urdf_path is None:
        fallback = Path.home() / 'waffle_mpx' / 'simulation' / 'waffle.urdf'
        if fallback.exists():
            urdf_path = fallback

    robot_usd = args.robot_usd if (args.robot_usd and args.robot_usd.exists()) else None
    if robot_usd is None and urdf_path is not None:
        out_usd = cache_dir / 'waffle.usda'
        if not out_usd.exists() or out_usd.stat().st_mtime < urdf_path.stat().st_mtime:
            imported = URDFImporter(URDFImporterConfig(
                urdf_path=str(urdf_path.resolve()),
                usd_path=str((cache_dir / 'converted').resolve()),
                merge_fixed_joints=True,
                fix_base=False,
                run_asset_transformer=False,
                joint_target_type={'wheel_.*': 'velocity', 'joint[1-4]': 'position', 'gripper_left_joint': 'position'},
                override_joint_stiffness={'wheel_.*': 0.0, 'joint[1-4]': 20.0, 'gripper_left_joint': 150.0},
                override_joint_damping={'wheel_.*': 1.0, 'joint[1-4]': 1.0, 'gripper_left_joint': 5.0},
            )).import_urdf()
            Sdf.Layer.FindOrOpen(imported).Export(str(out_usd))
        if out_usd.exists():
            robot_usd = out_usd

    if robot_usd is None:
        fallback_usd = Path.home() / 'waffle_mpx' / 'simulation' / 'waffle.usda'
        if fallback_usd.exists():
            robot_usd = fallback_usd
    return urdf_path, robot_usd


def fixed_transform(urdf_path: Path | None, frame: str, stop: str | None = None) -> Gf.Matrix4d:
    if urdf_path is None or not urdf_path.exists():
        defaults = {
            'base_scan': (0.0, 0.0, 0.0, -0.036, 0.0, 0.142),
            'camera_color_optical_frame': (-90.0, 0.0, -90.0, 0.1167547, 0.0325, 0.0875),
            'camera_depth_optical_frame': (-90.0, 0.0, -90.0, 0.1167547, 0.0175, 0.0875),
        }
        rx, ry, rz, tx, ty, tz = defaults.get(frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.10))
        m = Gf.Matrix4d(1.0)
        m.SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), rx) * Gf.Rotation(Gf.Vec3d.YAxis(), ry) * Gf.Rotation(Gf.Vec3d.ZAxis(), rz))
        m.SetTranslateOnly(Gf.Vec3d(tx, ty, tz))
        return m

    joints = {j.find('child').get('link'): j for j in ET.parse(urdf_path).findall('joint')}
    matrix = Gf.Matrix4d(1.0)
    cur = frame
    while cur in joints and cur != stop:
        joint = joints[cur]
        if joint.get('type') != 'fixed':
            break
        origin = joint.find('origin')
        xyz = [float(v) for v in (origin.get('xyz', '0 0 0') if origin is not None else '0 0 0').split()]
        r, p, y = [math.degrees(float(v)) for v in (origin.get('rpy', '0 0 0') if origin is not None else '0 0 0').split()]
        tf = Gf.Matrix4d(1.0)
        rot = Gf.Rotation(Gf.Vec3d.XAxis(), r) * Gf.Rotation(Gf.Vec3d.YAxis(), p) * Gf.Rotation(Gf.Vec3d.ZAxis(), y)
        tf.SetRotate(rot)
        tf.SetTranslateOnly(Gf.Vec3d(*xyz))
        matrix = matrix * tf
        cur = joint.find('parent').get('link')
    return matrix


def bind_robot_contacts(stage: Usd.Stage, robot_prim: Usd.Prim):
    """Apply tire grip, frictionless caster slides, realistic base CoM, and full-60mm-aperture high-grip fingers."""
    def contact_mat(name: str, friction: float, combine: str):
        mat = UsdShade.Material.Define(stage, f'/World/PhysicsMaterials/{name}')
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(friction)
        pm.CreateDynamicFrictionAttr(friction)
        pm.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(combine)
        return mat

    tire = contact_mat('tire', 1.0, 'max')
    caster = contact_mat('caster', 0.0, 'min')
    finger = contact_mat('finger_rubber', 1.4, 'max')

    prims = list(Usd.PrimRange(robot_prim))
    base_prim = next((p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() in ('base_footprint', 'base_link')), None)
    if base_prim is None:
        return None
    base_path = str(base_prim.GetPath())

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    for prim in prims:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        parent = prim.GetParent()
        pname = parent.GetName()
        if pname.startswith('wheel_'):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(tire, UsdShade.Tokens.weakerThanDescendants, 'physics')
        elif pname in ('gripper_left_link', 'gripper_right_link'):
            # Bind rubber friction directly to OMX fingers so full 60 mm opening stays available for 53-55 mm items
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(finger, UsdShade.Tokens.weakerThanDescendants, 'physics')
        elif str(parent.GetPath()) == base_path:
            z_min = bounds.ComputeLocalBound(prim).ComputeAlignedRange().GetMin()[2]
            if z_min < 0.012:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(caster, UsdShade.Tokens.weakerThanDescendants, 'physics')

    UsdPhysics.MassAPI.Apply(base_prim).CreateCenterOfMassAttr(Gf.Vec3f(-0.064, 0.0, 0.057))

    # OMX URDF end_effector_link: a red 10 mm TCP marker box between the fingers (RViz aid, nothing on the real
    # robot). Rendered in front of the wrist camera it read as an object to GPT: "bottle or red block?" HOLDs and
    # a bin place "confirmed" by the marker (Isaac 2026-12-05). Hide it in the sim renders only.
    # The importer merges the fixed end_effector_link into link5: the marker is a Cube bound to the "red" material.
    for prim in prims:
        rel = prim.GetRelationship('material:binding')
        if prim.IsA(UsdGeom.Cube) and rel and any(str(t).endswith('/red') for t in rel.GetTargets()):
            UsdGeom.Imageable(prim).MakeInvisible()

    for jp in prims:
        if jp.IsA(UsdPhysics.RevoluteJoint) and jp.GetName() in ('joint1', 'joint2', 'joint3', 'joint4'):
            drv = UsdPhysics.DriveAPI.Apply(jp, 'angular')
            drv.CreateStiffnessAttr(25.0)
            drv.CreateDampingAttr(1.5)
        elif jp.IsA(UsdPhysics.PrismaticJoint) and jp.GetName() in ('gripper_left_joint', 'gripper_right_joint'):
            drv = UsdPhysics.DriveAPI.Apply(jp, 'linear')
            drv.CreateStiffnessAttr(1200.0)
            drv.CreateDampingAttr(12.0)

    return base_path


ITEM_HEIGHT_M = {'can_slim': 0.133, 'pet_bottle': 0.170, 'paper_pack': 0.118}
ITEM_FALLEN_Z_M = {'can_slim': 0.02625, 'pet_bottle': 0.0264, 'paper_pack': 0.0185}
ASSET_TO_CLASS = {'can_slim': 'can', 'pet_bottle': 'pet_bottle', 'paper_pack': 'paper_pack'}


def item_world_matrix(ix: float, iy: float, yaw_deg: float, asset: str, is_fallen: bool,
                      h_override: float | None = None, rz_override: float | None = None) -> Gf.Matrix4d:
    if not is_fallen:
        m = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_deg)))
        m.SetTranslateOnly(Gf.Vec3d(ix, iy, 0.002))
        return m
    h = h_override if h_override is not None else ITEM_HEIGHT_M.get(asset, 0.10)
    rz = rz_override if rz_override is not None else ITEM_FALLEN_Z_M.get(asset, 0.03)
    t_c = Gf.Matrix4d(1.0); t_c.SetTranslateOnly(Gf.Vec3d(0.0, 0.0, -0.5 * h))
    r_tip = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 90.0))
    r_yaw = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_deg)))
    t_w = Gf.Matrix4d(1.0); t_w.SetTranslateOnly(Gf.Vec3d(ix, iy, rz + 0.002))
    return t_c * r_tip * r_yaw * t_w


class MapFrame:
    """Saved Nav2 map frame <-> Isaac world for one arena set (mission_props.json map_from_set)."""

    def __init__(self, cfg: dict, set_origin_m: tuple[float, float]):
        self.tx, self.ty = float(cfg['x_m']), float(cfg['y_m'])
        self.yaw = math.radians(float(cfg['yaw_deg']))
        self.ox, self.oy = set_origin_m

    def to_map(self, x: float, y: float, yaw: float = 0.0) -> tuple[float, float, float]:
        px, py = x - self.ox, y - self.oy
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * px - s * py + self.tx, s * px + c * py + self.ty,
                math.atan2(math.sin(yaw + self.yaw), math.cos(yaw + self.yaw)))

    def to_world(self, mx: float, my: float, myaw: float = 0.0) -> tuple[float, float, float]:
        dx, dy = mx - self.tx, my - self.ty
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        return (c * dx - s * dy + self.ox, s * dx + c * dy + self.oy,
                math.atan2(math.sin(myaw - self.yaw), math.cos(myaw - self.yaw)))


def spawn_mission_props(stage: Usd.Stage, layout_data: dict, props_cfg: dict, target_sets: list[str]) -> str | None:
    """Spawn 3 White PLA bins (tags 30-32), 3 trash items scattered directly on the floor (no stand boxes), and obstacle box."""
    props_dir = SIM_DIR / 'models' / 'props'
    UsdGeom.Scope.Define(stage, '/World/MissionProps')
    active_obs_path = None

    for sid in target_sets:
        sinfo = layout_data['sets'][sid]
        ox_m, oy_m = sinfo['origin_sim_m']
        prefix = f'/World/MissionProps/{sid}'
        UsdGeom.Scope.Define(stage, prefix)
        UsdGeom.Scope.Define(stage, f'{prefix}/Bins')
        UsdGeom.Scope.Define(stage, f'{prefix}/Items')

        bin_types = [bn['bin_type'] for bn in props_cfg['bins']]
        if args.shuffle_bins:
            # the field draws which tag stands in which slot per run: same seed -> same draw
            random.Random((args.seed or 0) + 4243 + int(sid.split('_')[-1])).shuffle(bin_types)
        jit_rng = random.Random((args.seed or 0) + 7919 + int(sid.split('_')[-1]))
        for bn, btype in zip(props_cfg['bins'], bin_types):
            jx = jit_rng.uniform(-args.bin_jitter_mm, args.bin_jitter_mm) / 1000.0
            jy = -jit_rng.uniform(0.0, args.bin_jitter_mm) / 1000.0   # bins stand against the north wall
            jyaw = jit_rng.uniform(-args.bin_yaw_jitter_deg, args.bin_yaw_jitter_deg)
            bx = ox_m + bn['xy_mm'][0] / 1000.0 + jx
            by = oy_m + bn['xy_mm'][1] / 1000.0 + jy
            p = stage.DefinePrim(f"{prefix}/Bins/{bn['name']}", 'Xform')
            p.GetReferences().AddReference(str((props_dir / 'recycle_bin.usda').resolve()))
            xf = UsdGeom.Xformable(p)
            xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.0))
            xf.AddRotateZOp().Set(float(bn['yaw_deg']) + jyaw)
            p.GetVariantSets().GetVariantSet('binType').SetVariantSelection(btype)
        if sid == target_sets[0]:
            sim_log('정보', f"수거함 3개 배치 완료{' (위치 순서 섞음)' if args.shuffle_bins else ''}")

        # Build floor-scattered item placements according to --vlm-case and --seed (no stand boxes)
        placements = []
        if args.item_xy:
            for idx, (spec, it) in enumerate(zip(args.item_xy.split(';'), props_cfg['default_items']), start=1):
                v = [float(t) for t in spec.split(',')]
                placements.append((f'Item{idx}', it['asset'], round(ox_m + v[0] / 1000.0, 4),
                                   round(oy_m + v[1] / 1000.0, 4), v[2] if len(v) > 2 else 0.0))
        elif args.vlm_case == 'multi_normal':
            # Two distinct items in the SE floor view ahead of robot start (0.42, 0.38)
            placements = [
                ('Item1', 'can_slim', ox_m + 1.05, oy_m + 0.31, 25.0),
                ('Item2', 'paper_pack', ox_m + 1.12, oy_m + 0.48, -30.0),
                ('Item3', 'pet_bottle', ox_m + 1.34, oy_m + 1.06, -50.0),
            ]
        elif args.vlm_case == 'ambiguous':
            # Two identical cans in the SE floor view -> VLM must HOLD
            placements = [
                ('Item1', 'can_slim', ox_m + 1.05, oy_m + 0.30, 15.0),
                ('Item2', 'can_slim', ox_m + 1.10, oy_m + 0.47, -40.0),
                ('Item3', 'pet_bottle', ox_m + 1.34, oy_m + 1.06, 0.0),
            ]
        elif args.vlm_case == 'absent':
            # Target 'can' absent from the arena -> VLM must HOLD
            placements = [
                ('Item1', 'paper_pack', ox_m + 1.08, oy_m + 0.39, 20.0),
                ('Item2', 'pet_bottle', ox_m + 1.34, oy_m + 1.06, -50.0),
            ]
        elif args.seed is not None:
            rng = random.Random(args.seed + int(sid.split('_')[-1]) * 1000 * (0 if len(target_sets) == 1 else 1))
            zones = list(props_cfg['floor_drop_zones_mm'])
            rng.shuffle(zones)
            for idx, (it, zn) in enumerate(zip(props_cfg['default_items'], zones), start=1):
                xr, yr = zn['x_range'], zn['y_range']
                x_mm = rng.uniform(xr[0], xr[1])
                y_mm = rng.uniform(yr[0], yr[1])
                yaw = rng.uniform(-180.0, 180.0)
                placements.append((f'Item{idx}', it['asset'], round(ox_m + x_mm / 1000.0, 4), round(oy_m + y_mm / 1000.0, 4), round(yaw, 1)))
        else:
            for it in props_cfg['default_items']:
                ix = ox_m + it['xy_mm'][0] / 1000.0
                iy = oy_m + it['xy_mm'][1] / 1000.0
                placements.append((it['name'], it['asset'], ix, iy, float(it.get('yaw_deg', 0.0))))

        pool_rng = (random.Random(args.seed + int(sid.split('_')[-1]) * 313)
                    if args.seed is not None else random.Random())
        extra_catalog = None
        if args.trash_pool in ('extra', 'mixed'):
            cat_p = props_dir / 'extra_scans' / 'catalog.json'
            if cat_p.exists():
                extra_catalog = json.loads(cat_p.read_text(encoding='utf-8'))
            else:
                sim_log('주의', '추가 물품 목록이 없어 기본 물품을 사용합니다.')

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        spawned_labels = []
        for idx, (iname, asset, ix, iy, iyaw) in enumerate(placements):
            if args.item_pose == 'fallen':
                is_fallen = True
            elif args.item_pose == 'upright':
                is_fallen = False
            else:
                is_fallen = pool_rng.random() < 0.55

            cls_key = ASSET_TO_CLASS.get(asset, asset)
            use_extra = False
            if extra_catalog and extra_catalog.get(cls_key):
                use_extra = (args.trash_pool == 'extra') or (args.trash_pool == 'mixed' and pool_rng.random() < 0.5)

            ip = stage.DefinePrim(f'{prefix}/Items/{iname}', 'Xform')
            if use_extra:
                chosen = pool_rng.choice(extra_catalog[cls_key])
                usd_file = (props_dir / chosen['usda']).resolve()
                ip.GetReferences().AddReference(str(usd_file))
                label_tag = chosen['name']
            else:
                usd_file = (props_dir / f'{asset}.usda').resolve()
                ip.GetReferences().AddReference(str(usd_file))
                label_tag = asset
                vsets = ip.GetVariantSets()
                if vsets.HasVariantSet('packType'):
                    pt = pool_rng.choice(['choco_emong', 'matcha_emong'])
                    vsets.GetVariantSet('packType').SetVariantSelection(pt)
                    label_tag = f'{asset}({pt})'
                elif vsets.HasVariantSet('bottleType'):
                    bt = pool_rng.choice(['pokemon_labeled', 'pokemon_clear'])
                    vsets.GetVariantSet('bottleType').SetVariantSelection(bt)
                    label_tag = f'{asset}({bt})'

            pick_d = 'clean'
            vsets = ip.GetVariantSets()
            if vsets.HasVariantSet('deform'):
                ds = vsets.GetVariantSet('deform')
                avail = ds.GetVariantNames()
                if args.item_deform == 'random':
                    # Upright items choose from flat-bottom-stable modes; fallen items can take any crumple mode
                    upright_ok = [m for m in avail if m in ('clean', 'dented_squeeze', 'crushed_axial')]
                    cands = avail if is_fallen or not upright_ok else upright_ok
                    pick_d = pool_rng.choice(cands)
                elif args.item_deform in avail:
                    pick_d = args.item_deform
                elif 'crushed' in avail and args.item_deform.startswith('crushed'):
                    pick_d = 'crushed'
                else:
                    pick_d = 'clean'
                ds.SetVariantSelection(pick_d)

            # Compute exact mesh-aligned floor transform so deformed/fallen/upright meshes sit 2 mm above floor
            bbox_cache.Clear()
            rng_box = bbox_cache.ComputeLocalBound(ip).ComputeAlignedRange()
            bmin, bmax = rng_box.GetMin(), rng_box.GetMax()
            if not is_fallen:
                yaw_r = iyaw if args.seed is not None else pool_rng.uniform(-180.0, 180.0)
                m = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_r)))
                m.SetTranslateOnly(Gf.Vec3d(ix, iy, max(0.0, -float(bmin[2])) + 0.002))
            else:
                yaw_r = iyaw if args.seed is not None else pool_rng.uniform(-180.0, 180.0)
                roll_deg = (pool_rng.choice([0.0, 90.0, 180.0, 270.0]) if cls_key == 'paper_pack'
                            else pool_rng.uniform(0.0, 360.0))
                cz = 0.5 * float(bmin[2] + bmax[2])
                t_c = Gf.Matrix4d(1.0); t_c.SetTranslateOnly(Gf.Vec3d(0.0, 0.0, -cz))
                r_roll = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(roll_deg)))
                r_tip = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 90.0))
                r_yaw = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_r)))
                rot_m = t_c * r_roll * r_tip * r_yaw
                min_z = min(
                    rot_m.Transform(Gf.Vec3d(cx, cy, cz_c))[2]
                    for cx in (bmin[0], bmax[0])
                    for cy in (bmin[1], bmax[1])
                    for cz_c in (bmin[2], bmax[2])
                )
                t_w = Gf.Matrix4d(1.0); t_w.SetTranslateOnly(Gf.Vec3d(ix, iy, -float(min_z) + 0.002))
                m = rot_m * t_w

            xf = UsdGeom.Xformable(ip)
            xf.AddTransformOp().Set(m)
            pose_str = 'lying' if is_fallen else 'up'
            spawned_labels.append((iname, f'{label_tag}[{pose_str},{pick_d}]', ix, iy))

        if sid == target_sets[0]:
            case_label = korean_choice(args.vlm_case, {
                'normal': '정상', 'multi_normal': '여러 물품', 'ambiguous': '모호', 'absent': '부재',
            })
            pose_label = korean_choice(args.item_pose, {
                'fallen': '넘어짐', 'upright': '세움', 'mixed': '혼합', 'random': '무작위',
            })
            sim_log('정보', f"바닥 물품 {len(spawned_labels)}개 배치 | 장면={case_label} | 자세={pose_label} | 배치 번호={args.seed if args.seed is not None else '무작위'}")

        # Spawn obstacle box (parked outside at (9.0, 9.0) when 'none', movable live via /sim/obstacle)
        obs_path = f'{prefix}/ObstacleBox'
        op = stage.DefinePrim(obs_path, 'Xform')
        op.GetReferences().AddReference(str((props_dir / 'obstacle_box.usda').resolve()))
        oxf = UsdGeom.Xformable(op)
        obs_preset = 'bypass' if args.obstacle == 'dynamic' else args.obstacle
        if args.obstacle_xy:
            v = [float(t) for t in args.obstacle_xy.split(',')]
            obs_xy = (ox_m + v[0] / 1000.0, oy_m + v[1] / 1000.0, 0.0005)
            obs_yaw = v[2] if len(v) > 2 else 0.0
        elif obs_preset in props_cfg['obstacles']:
            ocfg = props_cfg['obstacles'][obs_preset]
            obs_xy = (ox_m + ocfg['xy_mm'][0] / 1000.0, oy_m + ocfg['xy_mm'][1] / 1000.0, 0.0005)
            obs_yaw = float(ocfg['yaw_deg'])
        else:
            obs_xy = (9.0, 9.0 + 0.5 * int(sid.split('_')[-1]), 0.0005)
            obs_yaw = 0.0
        oxf.AddTranslateOp().Set(Gf.Vec3d(*obs_xy))
        oxf.AddRotateZOp().Set(obs_yaw)
        if sid == target_sets[0]:
            active_obs_path = obs_path

    return active_obs_path


def attach_d435_cameras(stage: Usd.Stage, robot_prim: Usd.Prim, base_path: str, urdf_path: Path | None) -> dict:
    cameras = {}
    flip = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), 180.0))
    dual = (urdf_path is not None and urdf_path.exists()
            and ET.parse(urdf_path).find("link[@name='pi_camera_optical_frame']") is not None)
    wrist_prim = next((p for p in Usd.PrimRange(robot_prim)
                       if p.GetName() == 'link5' and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
    d435_parent = str(wrist_prim.GetPath()) if (dual and wrist_prim is not None) else base_path
    d435_stop = 'link5' if (dual and wrist_prim is not None) else None

    streams = ['color'] + (['depth'] if args.raw_depth else []) + (['pi'] if dual else [])
    for stream in streams:
        frame = 'pi_camera_optical_frame' if stream == 'pi' else f'camera_{stream}_optical_frame'
        parent = base_path if stream == 'pi' else d435_parent
        stop = None if stream == 'pi' else d435_stop
        cam = UsdGeom.Camera.Define(stage, f'{parent}/sensor_{stream}')
        cam.AddTransformOp().Set(flip * fixed_transform(urdf_path, frame, stop))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        cam.CreateHorizontalApertureAttr(20.0)
        cam.CreateVerticalApertureAttr(15.0)
        # pi: 16.55 mm on the 20 mm aperture = fx 529.6 px at 640 px, the IMX219 intrinsics pi_camera_relay_node
        # uses for the AprilTag solvePnP (14.3 gave fx 457.6 -> bin distances 16% long)
        cam.CreateFocalLengthAttr({'color': 14.3, 'pi': 16.55}.get(stream, 10.5))
        prod = rep.create.render_product(str(cam.GetPath()), (640, 480))
        ann = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane' if stream == 'depth' else 'rgb')
        ann.attach(prod)
        cameras[stream] = (prod, ann, float(cam.GetFocalLengthAttr().Get()) * 640.0 / 20.0)

    color_prod, _, f_col = cameras['color']
    aligned = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
    aligned.attach(color_prod)
    cameras['aligned_depth_to_color'] = (color_prod, aligned, f_col)
    return cameras


class ArenaRosBridge:
    """Self-contained ROS 2 Lyrical bridge compatible with waffle_mpx (mode:=isaac), /sim/obstacle, and direct /cmd_vel."""

    WHEEL_R = 0.033
    WHEEL_SEP = 0.287

    def __init__(self, body: Articulation, cameras: dict, scan_tf: Gf.Matrix4d,
                 robot_path: str = '/World/Robot', direct_cmd_vel: bool = False,
                 obstacle_prim: RigidPrim | None = None,
                 dynamic_obs_cfg: tuple[float, float, float, float] | None = None,
                 item_prims: dict | None = None, map_frame: MapFrame | None = None):
        import rclpy
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import PointStamped, PoseWithCovarianceStamped, TransformStamped, Twist, TwistStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
        from tf2_msgs.msg import TFMessage

        self._Time = Time
        self._Clock = Clock
        self._Image = Image
        self._CameraInfo = CameraInfo
        self._JointState = JointState
        self._LaserScan = LaserScan
        self._Odometry = Odometry
        self._TransformStamped = TransformStamped
        self._TFMessage = TFMessage
        self._rclpy = rclpy

        self.body = body
        self.cameras = cameras
        self.scan_tf = scan_tf
        self.robot_prefix = robot_path.rstrip('/') + '/'
        self.direct_cmd_vel = direct_cmd_vel
        self.obstacle_prim = obstacle_prim
        self._dynamic_obs_cfg = dynamic_obs_cfg
        self._dynamic_obs_visible: bool | None = None

        rclpy.init()
        self.node = rclpy.create_node('factrio_isaac_arena')
        self.pub_clock = self.node.create_publisher(Clock, '/clock', 10)
        self.pub_js = self.node.create_publisher(JointState, '/isaac/joint_states', 10)
        self.pub_scan = self.node.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        # robot ground truth: in the saved Nav2 map frame ("map") when mission_props.json gives map_from_set, else
        # in the Isaac world frame ("world")
        self.map_frame = map_frame
        self.pub_gt = self.node.create_publisher(Odometry, '/sim/ground_truth', 10)
        self.pub_initialpose = self.node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        self._PoseWithCovarianceStamped = PoseWithCovarianceStamped
        # Ground truth of the floor trash items (sim only, for diagnosis: where did a released item go?):
        # std_msgs/String JSON {"stamp": s, "items": {name: [x, y, z, yaw_deg]}} in the world frame, 5 Hz, plus
        # "items_map" (same, saved Nav2 map frame) when the map transform is known
        from std_msgs.msg import String
        self._String = String
        self.item_prims = item_prims or {}
        self.pub_items = self.node.create_publisher(String, '/sim/items', 10)
        self.last_items = -1.0

        self.pub_images, self.pub_infos = {}, {}
        for stream in cameras:
            prefix = '/pi_camera/' if stream == 'pi' else f'/camera/{stream}/'
            topic = 'image_raw' if stream in ('color', 'pi', 'aligned_depth_to_color') else 'image_rect_raw'
            self.pub_images[stream] = self.node.create_publisher(Image, prefix + topic, 5)
            self.pub_infos[stream] = self.node.create_publisher(CameraInfo, prefix + 'camera_info', 5)

        self.node.create_subscription(JointState, '/isaac/arm_commands', self._on_arm, 5)
        self.node.create_subscription(JointState, '/isaac/wheel_commands', self._on_wheel, 5)
        self.node.create_subscription(PointStamped, '/sim/obstacle', self._on_obstacle, 5)
        # /sim/reset_robot (std_msgs/Empty): robot back to its spawn pose, at rest (repeatable nav trials)
        from std_msgs.msg import Empty
        pos0, quat0 = body.get_world_poses()
        self._spawn_pose = (pos0.numpy()[0].tolist(), quat0.numpy()[0].tolist())
        self.node.create_subscription(Empty, '/sim/reset_robot', self._on_reset_robot, 5)

        if direct_cmd_vel:
            self.pub_odom = self.node.create_publisher(Odometry, '/odom', 10)
            self.pub_tf = self.node.create_publisher(TFMessage, '/tf', 20)
            self.pub_js_std = self.node.create_publisher(JointState, '/joint_states', 10)
            self.node.create_subscription(TwistStamped, '/cmd_vel', self._on_twist_stamped, 10)
            self.node.create_subscription(Twist, '/cmd_vel_unstamped', self._on_twist, 10)

        self.cam_period = {s: (1.0 / args.pi_hz if args.pi_hz > 0 else 0.0) if s == 'pi'
                           else (1.0 / args.cam_hz if args.cam_hz > 0 else 0.0) for s in cameras}
        self.cam_last = {s: -1.0 for s in cameras}
        # --render-on-demand: one entry per render product (color + aligned depth share the color product)
        self.groups = {}
        if args.render_on_demand:
            for stream, (prod, _, _) in cameras.items():
                if self.cam_period[stream] <= 0.0:
                    continue
                key = str(prod.path) if hasattr(prod, 'path') else str(id(prod))
                g = self.groups.setdefault(key, {'prod': prod, 'streams': [], 'period': self.cam_period[stream],
                                                 'last': -1.0, 'warm': 0})
                g['streams'].append(stream)
            for g in self.groups.values():
                g['prod'].hydra_texture.set_updates_enabled(False)
            sim_log('정보', '카메라 렌더를 필요한 시점에만 수행합니다.')
        self.prof = {} if args.profile else None
        self.query = omni.physx.get_physx_scene_query_interface()
        self.wheels = body.get_dof_indices(['wheel_left_joint', 'wheel_right_joint'])
        self.wheel_ids = [body.dof_names.index(n) for n in ('wheel_left_joint', 'wheel_right_joint')]
        self.wheel_raw = None
        self.wheel_angle = None
        self.last_scan = -1.0
        self.last_drive = -1.0
        self.now = 0.0

    def _set_obstacle_pose(self, ox: float, oy: float, yaw_deg: float = 90.0):
        if self.obstacle_prim is None:
            return
        half_rad = 0.5 * math.radians(yaw_deg)
        quat_wxyz = [[math.cos(half_rad), 0.0, 0.0, math.sin(half_rad)]]
        self.obstacle_prim.set_world_poses(positions=[[ox, oy, 0.001]], orientations=quat_wxyz)
        if hasattr(self.obstacle_prim, 'set_velocities'):
            self.obstacle_prim.set_velocities([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    def _on_obstacle(self, msg):
        if self.obstacle_prim is None:
            return
        self._dynamic_obs_cfg = None  # Manual /sim/obstacle command takes over from auto-cycling
        if msg.point.z < 0.0:
            self._set_obstacle_pose(9.0, 9.0, 0.0)
            sim_log('정보', '동적 장애물을 경기장 밖으로 이동했습니다.')
        else:
            ox, oy, yaw_deg = float(msg.point.x), float(msg.point.y), float(msg.point.z)
            self._set_obstacle_pose(ox, oy, yaw_deg)
            sim_log('정보', f'동적 장애물 위치 변경 | ({ox:.2f}, {oy:.2f}) m')

    def _on_reset_robot(self, _msg):
        # an exception here would leave the sim loop (spin_once runs inside it): report and keep running
        try:
            pos, quat = self._spawn_pose
            self.body.set_dof_velocity_targets([0.0, 0.0], dof_indices=self.wheels)
            self.body.set_world_poses(positions=[pos], orientations=[quat])
            self.body.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
            sim_log('정보', f'로봇 시작 자세로 초기화 | ({pos[0]:.2f}, {pos[1]:.2f}) m')
            if self.map_frame is not None:
                # odom keeps counting from where the robot was: re-seed AMCL at the spawn's map pose
                w, _, _, z = quat
                mx, my, myaw = self.map_frame.to_map(pos[0], pos[1], 2.0 * math.atan2(z, w))
                ip = self._PoseWithCovarianceStamped()
                ip.header.frame_id = 'map'
                ip.header.stamp = self._Time(sec=int(self.now), nanosec=int((self.now % 1.0) * 1e9))
                ip.pose.pose.position.x, ip.pose.pose.position.y = mx, my
                ip.pose.pose.orientation.z, ip.pose.pose.orientation.w = math.sin(0.5 * myaw), math.cos(0.5 * myaw)
                cov = [0.0] * 36
                cov[0] = cov[7] = 0.0025
                cov[35] = 0.003
                ip.pose.covariance = cov
                self.pub_initialpose.publish(ip)
                sim_log('정보', '초기 위치를 지도 좌표계에 전달했습니다.')
        except Exception as e:  # noqa: BLE001
            sim_log('오류', f'로봇 초기화 실패: {e!r}')

    def _on_arm(self, msg):
        if msg.name and len(msg.position) == len(msg.name) and np.isfinite(msg.position).all():
            names, pos = list(msg.name), list(msg.position)
            if 'gripper_left_joint' in names and 'gripper_right_joint' not in names:
                names.append('gripper_right_joint')
                pos.append(pos[names.index('gripper_left_joint')])
            self.body.set_dof_position_targets(pos, dof_indices=self.body.get_dof_indices(names))

    def _on_wheel(self, msg):
        if msg.name and len(msg.velocity) == len(msg.name) and np.isfinite(msg.velocity).all():
            self.body.set_dof_velocity_targets(list(msg.velocity), dof_indices=self.body.get_dof_indices(msg.name))
            self.last_drive = self.now

    def _apply_vw(self, v: float, w: float):
        wl = (v - 0.5 * self.WHEEL_SEP * w) / self.WHEEL_R
        wr = (v + 0.5 * self.WHEEL_SEP * w) / self.WHEEL_R
        self.body.set_dof_velocity_targets([wl, wr], dof_indices=self.wheels)
        self.last_drive = self.now

    def _on_twist_stamped(self, msg):
        self._apply_vw(float(msg.twist.linear.x), float(msg.twist.angular.z))

    def _on_twist(self, msg):
        self._apply_vw(float(msg.linear.x), float(msg.angular.z))

    def _publish_scan(self, stamp):
        pos, quat = self.body.get_world_poses()
        w, x, y, z = map(float, quat.numpy()[0])
        pose = Gf.Matrix4d(1.0).SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        pose.SetTranslateOnly(Gf.Vec3d(*map(float, pos.numpy()[0])))
        sensor = self.scan_tf * pose
        origin = sensor.ExtractTranslation()
        fwd = sensor.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
        yaw = math.atan2(fwd[1], fwd[0])

        scan = self._LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp, 'base_scan'
        scan.angle_min, scan.angle_increment = -math.pi, math.tau / 400.0
        scan.angle_max = scan.angle_min + 399.0 * scan.angle_increment
        scan.range_min, scan.range_max, scan.scan_time = 0.05, 12.0, 0.10
        ranges = []
        for i in range(400):
            ang = scan.angle_min + i * scan.angle_increment
            direction = Gf.Vec3d(math.cos(ang + yaw), math.sin(ang + yaw), 0.0)
            start = origin + scan.range_min * direction
            nearest = [math.inf]

            def report(hit):
                if not (hit.rigid_body + '/').startswith(self.robot_prefix):
                    nearest[0] = min(nearest[0], hit.distance)
                return True

            self.query.raycast_all(tuple(start), tuple(direction), scan.range_max - scan.range_min, report)
            ranges.append(nearest[0] + scan.range_min)
        scan.ranges = ranges
        self.pub_scan.publish(scan)

    def _publish_camera(self, stream: str, stamp):
        _, annotator, f = self.cameras[stream]
        data = annotator.get_data()
        if data is None or not data.size:
            return
        if stream in ('color', 'pi'):
            pixels, enc = np.ascontiguousarray(data[:, :, :3], dtype=np.uint8), 'rgb8'
        elif stream == 'aligned_depth_to_color':
            valid = np.isfinite(data) & (data > 0) & (data < 65.535)
            pixels, enc = np.ascontiguousarray(np.where(valid, data, 0.0) * 1000.0, dtype='<u2'), '16UC1'
        else:
            pixels, enc = np.ascontiguousarray(data, dtype='<f4'), '32FC1'
        h, w = pixels.shape[:2]
        img = self._Image(height=h, width=w, encoding=enc, step=pixels.strides[0], data=pixels.tobytes())
        if stream == 'pi':
            img.header.stamp, img.header.frame_id = stamp, 'pi_camera_optical_frame'
        else:
            frame_stream = 'color' if stream == 'aligned_depth_to_color' else stream
            img.header.stamp, img.header.frame_id = stamp, f'camera_{frame_stream}_optical_frame'
        info = self._CameraInfo(
            header=img.header, width=w, height=h, distortion_model='plumb_bob',
            d=[0.0] * 5, k=[f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0],
            r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            p=[f, 0.0, w / 2.0, 0.0, 0.0, f, h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )
        self.pub_images[stream].publish(img)
        self.pub_infos[stream].publish(info)

    def step(self, now: float, tick: int):
        self.now = now
        sec, nsec = divmod(round(now * 1e9), 10**9)
        stamp = self._Time(sec=sec, nanosec=nsec)
        self.pub_clock.publish(self._Clock(clock=stamp))
        for _ in range(2):
            self._rclpy.spin_once(self.node, timeout_sec=0.0)

        if self._dynamic_obs_cfg is not None and self.obstacle_prim is not None:
            dx, dy, dyaw, period_s = self._dynamic_obs_cfg
            vis = (int(now / period_s) % 2) == 0
            if vis != self._dynamic_obs_visible:
                self._dynamic_obs_visible = vis
                if vis:
                    self._set_obstacle_pose(dx, dy, dyaw)
                    sim_log('주의', f'동적 장애물 출현 | ({dx:.2f}, {dy:.2f}) m')
                else:
                    self._set_obstacle_pose(9.0, 9.0, 0.0)
                    sim_log('정보', '동적 장애물 제거')

        if now - self.last_drive > 0.5:
            self.body.set_dof_velocity_targets([0.0, 0.0], dof_indices=self.wheels)

        positions = np.array(self.body.get_dof_positions().numpy()[0], dtype=float)
        raw = positions[self.wheel_ids]
        if self.wheel_raw is None:
            self.wheel_angle = raw.copy()
        else:
            delta = raw - self.wheel_raw
            self.wheel_angle += delta - np.round(delta / math.tau) * math.tau
        self.wheel_raw = raw
        positions[self.wheel_ids] = self.wheel_angle

        js = self._JointState(
            name=self.body.dof_names,
            position=positions.tolist(),
            velocity=self.body.get_dof_velocities().numpy()[0].tolist(),
        )
        js.header.stamp = stamp
        self.pub_js.publish(js)

        pos, quat = self.body.get_world_poses()
        px, py, pz = map(float, pos.numpy()[0])
        qw, qx, qy, qz = map(float, quat.numpy()[0])
        gt = self._Odometry()
        if self.map_frame is not None:
            # rotate about z by the map yaw: q_map = q_yaw * q_world
            mx, my, _ = self.map_frame.to_map(px, py)
            hw, hz = math.cos(0.5 * self.map_frame.yaw), math.sin(0.5 * self.map_frame.yaw)
            gt.header.stamp, gt.header.frame_id, gt.child_frame_id = stamp, 'map', 'base_footprint'
            gt.pose.pose.position.x, gt.pose.pose.position.y, gt.pose.pose.position.z = mx, my, pz
            gt.pose.pose.orientation.w = hw * qw - hz * qz
            gt.pose.pose.orientation.x = hw * qx - hz * qy
            gt.pose.pose.orientation.y = hw * qy + hz * qx
            gt.pose.pose.orientation.z = hw * qz + hz * qw
        else:
            gt.header.stamp, gt.header.frame_id, gt.child_frame_id = stamp, 'world', 'base_footprint'
            gt.pose.pose.position.x, gt.pose.pose.position.y, gt.pose.pose.position.z = px, py, pz
            gt.pose.pose.orientation.x, gt.pose.pose.orientation.y = qx, qy
            gt.pose.pose.orientation.z, gt.pose.pose.orientation.w = qz, qw
        self.pub_gt.publish(gt)

        if self.direct_cmd_vel:
            odom = self._Odometry()   # world pose as odometry (odom = world)
            odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, 'odom', 'base_footprint'
            odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = px, py, pz
            odom.pose.pose.orientation.x, odom.pose.pose.orientation.y = qx, qy
            odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = qz, qw
            self.pub_odom.publish(odom)
            tf = self._TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, 'odom', 'base_footprint'
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = px, py, pz
            tf.transform.rotation = odom.pose.pose.orientation
            self.pub_tf.publish(self._TFMessage(transforms=[tf]))
            self.pub_js_std.publish(js)

        t_sec = time.perf_counter()
        if now - self.last_scan >= 0.0999:
            self._publish_scan(stamp)
            self.last_scan = now
            t_sec = self._prof('scan', t_sec)
        if self.item_prims and now - self.last_items >= 0.2:
            self.last_items = now
            out, out_map, out_c = {}, {}, {}
            for name, rp in self.item_prims.items():
                try:
                    ipos, iquat = rp.get_world_poses()
                    x, y, z = map(float, ipos.numpy()[0])
                    w_, xq, yq, zq = map(float, iquat.numpy()[0])
                    yaw = math.atan2(2 * (w_ * zq + xq * yq), 1 - 2 * (yq * yq + zq * zq))
                    out[name] = [round(x, 4), round(y, 4), round(z, 4), round(math.degrees(yaw), 1)]
                    if self.map_frame is not None:
                        mx, my, myaw = self.map_frame.to_map(x, y, yaw)
                        out_map[name] = [round(mx, 4), round(my, 4), round(z, 4), round(math.degrees(myaw), 1)]
                    cl = getattr(self, 'item_centre_local', {}).get(name)
                    if cl is not None:
                        # rotate the local mesh centre by the body quaternion (w, x, y, z)
                        vx, vy, vz = cl
                        tx_ = 2 * (yq * vz - zq * vy); ty_ = 2 * (zq * vx - xq * vz); tz_ = 2 * (xq * vy - yq * vx)
                        cx = x + vx + w_ * tx_ + (yq * tz_ - zq * ty_)
                        cy = y + vy + w_ * ty_ + (zq * tx_ - xq * tz_)
                        cz = z + vz + w_ * tz_ + (xq * ty_ - yq * tx_)
                        if self.map_frame is not None:
                            cx, cy, _ = self.map_frame.to_map(cx, cy, 0.0)
                        out_c[name] = [round(cx, 4), round(cy, 4), round(cz, 4)]
                except Exception:
                    continue
            msg = {'stamp': round(now, 2), 'items': out}
            if out_map:
                msg['items_map'] = out_map
            if out_c:
                msg['items_centre_map' if self.map_frame is not None else 'items_centre'] = out_c
            self.pub_items.publish(self._String(data=json.dumps(msg)))
        t_sec = self._prof('state', t_sec)
        on_demand = set()
        for g in self.groups.values():
            on_demand.update(g['streams'])
            if now - g['last'] < g['period'] - 1e-6:
                continue
            if not any(self.pub_images[st].get_subscription_count() for st in g['streams']):
                g['last'] = now   # nobody listens: stay paused
                continue
            if g['warm'] < args.render_warmup:
                if g['warm'] == 0:
                    g['prod'].hydra_texture.set_updates_enabled(True)
                g['warm'] += 1   # rendered in the next app.update; read after the pipeline caught up
                continue
            for st in g['streams']:
                if self.pub_images[st].get_subscription_count():
                    self._publish_camera(st, stamp)
            g['prod'].hydra_texture.set_updates_enabled(False)
            g['last'], g['warm'] = now, 0
            t_sec = self._prof('cam_' + '+'.join(g['streams']), t_sec)
        for stream in self.cameras:
            if stream in on_demand:
                continue
            period = self.cam_period[stream]
            due = (tick % 2 == 0) if period <= 0.0 else (now - self.cam_last[stream] >= period - 1e-6)
            if not due:
                continue
            self.cam_last[stream] = now
            if self.pub_images[stream].get_subscription_count() == 0:
                continue   # nobody listens: skip the GPU -> CPU copy and the message
            self._publish_camera(stream, stamp)
            t_sec = self._prof('cam_' + stream, t_sec)

    def _prof(self, name: str, t_start: float) -> float:
        """Add the time since t_start to stage `name` (with --profile); returns now for the next stage."""
        t = time.perf_counter()
        if self.prof is not None:
            n, total = self.prof.get(name, (0, 0.0))
            self.prof[name] = (n + 1, total + t - t_start)
        return t

    def close(self):
        self.node.destroy_node()
        self._rclpy.try_shutdown()


def render_snapshots(stage: Usd.Stage, layout_data: dict, out_dir: Path, set_key: str):
    """Render clean verification images sequentially with 1 RenderProduct (8 GB VRAM friendly)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = layout_data['mode']
    ox, oy = layout_data['sets'][set_key]['origin_sim_m']

    if mode == 'quad':
        views = [
            ('mission_quad_north_bins.png', (-1.35, -3.55, 2.05), (-0.50, -0.80, 0.10), 15.0),
            ('mission_north_bins_front.png', (ox + 0.933, oy + 1.00, 0.48), (ox + 0.933, oy + 2.083, 0.10), 14.0),
        ]
    else:
        views = [
            ('mission_single_north_bins.png', (-0.30, -2.35, 1.85), (0.0, -0.05, 0.10), 15.0),
        ]

    res = (1280, 720)
    cpath = '/World/Cameras/SnapCam'
    cam = UsdGeom.Camera.Define(stage, cpath)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * res[1] / res[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
    xf_op = cam.AddTransformOp()
    prod = rep.create.render_product(cpath, res)
    ann = rep.AnnotatorRegistry.get_annotator('rgb')
    ann.attach(prod)

    for fname, eye, tgt, fl in views:
        cam.GetFocalLengthAttr().Set(fl)
        xf_op.Set(look_at_matrix(eye, tgt))
        for _ in range(16):
            app.update()
        arr = ann.get_data()
        if arr is not None and arr.size:
            PILImage.fromarray(np.asarray(arr[:, :, :3], dtype=np.uint8)).save(out_dir / fname)
            sim_log('완료', f'화면 저장 완료: {fname}')


def main():
    world_usd = SIM_DIR / 'worlds' / f'project3_arena_{args.layout}.usd'
    layout_json = SIM_DIR / 'config' / f'project3_arena_{args.layout}_layout.json'
    if not world_usd.exists() or not layout_json.exists():
        raise FileNotFoundError(f'{world_usd} not found. Run sim/tools/build_arena_map.py first.')

    layout_data = json.loads(layout_json.read_text())
    ctx = omni.usd.get_context()
    ctx.open_stage(str(world_usd.resolve()))
    stage = ctx.get_stage()

    panel_sh = stage.GetPrimAtPath('/World/Arena/Looks/panel/Surface')
    if panel_sh:
        panel_sh.CreateAttribute('inputs:ior', Sdf.ValueTypeNames.Float).Set(float(args.panel_ior))
        panel_sh.CreateAttribute('inputs:roughness', Sdf.ValueTypeNames.Float).Set(float(args.panel_rough))

    if args.dome_yaw:
        dome_prim = stage.GetPrimAtPath('/World/Lights/DomeLight')
        if dome_prim:
            UsdGeom.XformCommonAPI(dome_prim).SetRotate(Gf.Vec3f(0.0, 0.0, float(args.dome_yaw)))

    set_key = 'set_1' if args.layout == 'single' else SET_ALIASES.get(args.arena_set.lower(), 'set_1')
    if set_key not in layout_data['sets']:
        raise ValueError(f"Unknown --set {args.arena_set!r}; choose from 1(SW), 2(SE), 3(NW), 4(NE)")

    if not args.headless:
        persp = stage.GetPrimAtPath('/OmniverseKit_Persp')
        if persp:
            eye = (-1.6, -3.8, 2.4) if args.layout == 'quad' else (-0.8, -2.5, 1.8)
            tgt = (-0.4, -0.6, 0.1) if args.layout == 'quad' else (0.0, 0.0, 0.1)
            xf = UsdGeom.Xformable(persp)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(look_at_matrix(eye, tgt))

    # Spawn mission props (stands + 3 White PLA bins + 3 trash items + obstacle). The config also holds the start
    # pose and the map transform, so it is read with --props none too.
    obs_prim_path = None
    dyn_obs_cfg = None
    props_cfg = json.loads(args.props_config.read_text())
    map_frame = (MapFrame(props_cfg['map_from_set'], tuple(layout_data['sets'][set_key]['origin_sim_m']))
                 if 'map_from_set' in props_cfg else None)
    if args.props != 'none':
        if args.seed is None and args.vlm_case == 'normal':
            sim_log('주의', 'seed가 없어 물품 배치가 무작위입니다. 같은 장면 재현에는 --seed를 지정하세요.')
        if args.props == 'all-sets' or args.all_sets:
            prop_sets = [set_key] + [k for k in layout_data['sets'] if k != set_key]
        else:
            prop_sets = [set_key]
        obs_prim_path = spawn_mission_props(stage, layout_data, props_cfg, prop_sets)
        if args.obstacle == 'dynamic' and 'bypass' in props_cfg.get('obstacles', {}):
            ox_m, oy_m = layout_data['sets'][set_key]['origin_sim_m']
            ocfg = props_cfg['obstacles']['bypass']
            if args.obstacle_xy:
                v = [float(t) for t in args.obstacle_xy.split(',')]
                ocfg = {'xy_mm': v[:2], 'yaw_deg': v[2] if len(v) > 2 else 0.0}
            dyn_obs_cfg = (
                ox_m + ocfg['xy_mm'][0] / 1000.0,
                oy_m + ocfg['xy_mm'][1] / 1000.0,
                float(ocfg['yaw_deg']),
                max(1.0, float(args.obstacle_period)),
            )

    # Determine robot spawn pose(s)
    if args.pose:
        px, py, pyaw = [float(v) for v in args.pose.split(',')]
        spawn_list = [('/World/Robot', px, py, pyaw)]
    elif args.all_sets and args.layout == 'quad':
        spawn_list = []
        for idx, sk in enumerate(('set_1', 'set_2', 'set_3', 'set_4'), start=1):
            sx, sy, syaw = layout_data['sets'][sk]['spawn_poses_sim_m_deg'][args.slot]
            rpath = '/World/Robot' if sk == set_key else f'/World/Robot_{idx}'
            spawn_list.append((rpath, sx, sy, syaw))
    else:
        sx, sy, syaw = layout_data['sets'][set_key]['spawn_poses_sim_m_deg'][args.slot]
        start_map = props_cfg.get('robot_start_map_xyyaw_deg')
        if args.slot == 'start' and map_frame is not None and start_map:
            # the taped start mark of the saved Nav2 map: AMCL init / mission start_xyyaw need no sim numbers
            wx, wy, wyaw = map_frame.to_world(start_map[0], start_map[1], math.radians(start_map[2]))
            sx, sy, syaw = round(wx, 4), round(wy, 4), round(math.degrees(wyaw), 2)
        zone = props_cfg.get('robot_start_zone_mm_deg')
        if args.slot == 'start' and args.start_jitter and zone:
            srng = random.Random((args.seed or 0) + 7919)
            ox_m, oy_m = layout_data['sets'][set_key]['origin_sim_m']
            (ax0, ax1), (ay0, ay1) = zone['area_mm']['x'], zone['area_mm']['y']
            (fx0, fy0), (fx1, fy1) = zone['footprint_m']
            corners = [(fx0, fy0), (fx0, fy1), (fx1, fy0), (fx1, fy1)]
            for _ in range(10000):  # rejection-sample until the whole footprint is inside the start area
                cx, cy = srng.uniform(ax0, ax1), srng.uniform(ay0, ay1)
                yaw_deg = srng.uniform(*zone['yaw_range_deg'])
                c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
                if all(ax0 <= cx + 1000.0 * (c * u - s * v) <= ax1 and ay0 <= cy + 1000.0 * (s * u + c * v) <= ay1
                       for u, v in corners):
                    break
            sx = round(ox_m + cx / 1000.0, 4)
            sy = round(oy_m + cy / 1000.0, 4)
            syaw = round(yaw_deg, 1)
            sim_log('정보', f'시작 위치 무작위 조정 | seed={args.seed}')
        spawn_list = [('/World/Robot', sx, sy, syaw)]
        if map_frame is not None:
            mx, my, myaw = map_frame.to_map(sx, sy, math.radians(syaw))
            # machine-readable for sim/launch/isaac_mission.sh (AMCL init + mission start_xyyaw)
            sim_log('정보', f'로봇 시작점 {mx:.4f} {my:.4f} {math.degrees(myaw):.2f}')

    urdf_path, robot_usd = (None, None) if args.no_robot else resolve_urdf_and_robot_usd()
    primary_root_path = None
    cameras = {}

    if not args.no_robot:
        if robot_usd is None:
            raise RuntimeError('Could not find or convert waffle.usda. Pass --robot-usd or --no-robot.')
        for rpath, rx, ry, ryaw in spawn_list:
            rprim = stage.DefinePrim(rpath, 'Xform')
            rprim.GetReferences().AddReference(str(robot_usd.resolve()))
            base_path = bind_robot_contacts(stage, rprim)
            xf = UsdGeom.Xformable(rprim)
            xf.AddTranslateOp().Set(Gf.Vec3d(rx, ry, 0.002))
            xf.AddRotateZOp().Set(float(ryaw))
            if rpath == '/World/Robot':
                art_root = next(p for p in Usd.PrimRange(rprim) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
                primary_root_path = str(art_root.GetPath())
                if not args.no_ros and args.snapshot is None and base_path is not None:
                    cameras = attach_d435_cameras(stage, rprim, base_path, urdf_path)
        obstacle_label = korean_choice(args.obstacle, {'none': '없음', 'bypass': '우회', 'blocking': '경로 차단'})
        sim_log('시작', f"경기장 준비 | 배치={'1세트' if args.layout == 'single' else '4세트'} | 로봇 {len(spawn_list)}대 | 장애물={obstacle_label}")
    else:
        sim_log('시작', f"경기장 미리보기 | 배치={args.layout} | 로봇 없음")

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(12):
        app.update()

    # Apply renderer & glossy panel reflection settings AFTER renderer warmup (same as Turtle_Ninja view_maze.py)
    import carb
    cs = carb.settings.get_settings()
    if args.render == 'pt':
        for k, v in (
            ('/rtx/rendermode', 'PathTracing'),
            ('/rtx/pathtracing/spp', 16),
            ('/rtx/pathtracing/totalSpp', 64),
            ('/rtx/pathtracing/optixDenoiser/enabled', True),
        ):
            cs.set(k, v)
    else:
        cs.set('/rtx/reflections/enabled', True)

    if args.snapshot is not None:
        render_snapshots(stage, layout_data, args.snapshot.resolve(), set_key)
        timeline.stop()
        return

    bridge = None
    obs_rp = RigidPrim(obs_prim_path) if obs_prim_path is not None else None
    if not args.no_robot and not args.no_ros and primary_root_path is not None:
        body = Articulation(primary_root_path)
        item_rps, item_paths = {}, {}
        for prim in stage.Traverse():
            par = prim.GetParent()
            if par and par.GetName() == 'Items' and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                item_rps[prim.GetName()] = RigidPrim(str(prim.GetPath()))
                item_paths[prim.GetName()] = prim.GetPath()
        # mesh centre in each item's own frame: the item origin is the bottom centre, so a lying can's pose is one end
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        item_centres = {}
        for name, rp in item_rps.items():
            try:
                c = bbc.ComputeUntransformedBound(stage.GetPrimAtPath(item_paths[name])).ComputeCentroid()
                item_centres[name] = (float(c[0]), float(c[1]), float(c[2]))
            except Exception as e:
                sim_log('주의', f'물품 기준점 계산 생략: {name}')
        bridge = ArenaRosBridge(
            body, cameras, fixed_transform(urdf_path, 'base_scan'),
            robot_path='/World/Robot', direct_cmd_vel=args.direct_cmd_vel,
            obstacle_prim=obs_rp, dynamic_obs_cfg=dyn_obs_cfg, item_prims=item_rps, map_frame=map_frame,
        )
        bridge.item_centre_local = item_centres
        sim_log('완료', 'ROS 2 연결 활성화 | 시계·라이다·카메라·관절 상태 수신')

    rec_ann = None
    rec_proc = None
    rec_next_t = 0.0
    if args.record_mp4 is not None:
        import subprocess as _sp
        ov_cam = UsdGeom.Camera.Define(stage, '/World/OverviewCam')
        look_mat = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(0.0, -2.05, 2.45),
            Gf.Vec3d(0.0, 0.05, 0.05),
            Gf.Vec3d(0.0, 0.0, 1.0),
        ).GetInverse()
        ov_cam.AddTransformOp().Set(look_mat)
        ov_cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 30.0))
        ov_cam.CreateHorizontalApertureAttr(24.0)
        ov_cam.CreateVerticalApertureAttr(13.5)
        ov_cam.CreateFocalLengthAttr(18.0)
        ov_prod = rep.create.render_product('/World/OverviewCam', (1280, 720))
        rec_ann = rep.AnnotatorRegistry.get_annotator('rgb')
        rec_ann.attach(ov_prod)
        args.record_mp4.parent.mkdir(parents=True, exist_ok=True)
        rec_proc = _sp.Popen(
            ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
             '-s', '1280x720', '-r', '24', '-i', '-',
             '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
             '-movflags', '+faststart', str(args.record_mp4)],
            stdin=_sp.PIPE, stderr=_sp.DEVNULL,
        )
        sim_log('정보', f'3D RTX 오버뷰 영상 녹화 시작 -> {args.record_mp4}')

    tick = 0
    no_ros_vis: bool | None = None
    try:
        prof_w0, prof_s0, prof_upd = time.perf_counter(), timeline.get_current_time(), {}
        while app.is_running() and (args.steps == 0 or tick < args.steps):
            t_u = time.perf_counter()
            app.update()
            if args.profile:
                n, tot = prof_upd.get('app.update', (0, 0.0))
                prof_upd['app.update'] = (n + 1, tot + time.perf_counter() - t_u)
            now_t = timeline.get_current_time()
            if bridge is not None:
                t_b = time.perf_counter()
                bridge.step(now_t, tick)
                if args.profile:
                    n, tot = prof_upd.get('bridge.step', (0, 0.0))
                    prof_upd['bridge.step'] = (n + 1, tot + time.perf_counter() - t_b)
            if args.profile and time.perf_counter() - prof_w0 >= 10.0:
                wall = time.perf_counter() - prof_w0
                n_upd = prof_upd.get('app.update', (1, 0.0))[0]
                stages = dict(prof_upd, **(bridge.prof if bridge is not None else {}))
                # ms per main-loop update (stage total / updates) and how often the stage ran
                top = sorted(stages.items(), key=lambda kv: -kv[1][1])[:3]
                stage_names = {'app.update': '시뮬', 'bridge.step': 'ROS연결', 'render': '렌더', 'physics': '물리'}
                txt = ' | '.join(f"{stage_names.get(k, '기타')} {1000.0 * tot / max(1, n_upd):.1f}ms"
                                 for k, (_n, tot) in top)
                sim_log('성능', f"RTF={(now_t - prof_s0) / wall:.2f} | 업데이트={n_upd / wall:.1f}/초 | {txt}")
                prof_w0, prof_s0, prof_upd = time.perf_counter(), now_t, {}
                if bridge is not None:
                    bridge.prof = {}
            elif dyn_obs_cfg is not None and obs_rp is not None:
                dx, dy, dyaw, period_s = dyn_obs_cfg
                vis = (int(now_t / period_s) % 2) == 0
                if vis != no_ros_vis:
                    no_ros_vis = vis
                    half_rad = 0.5 * math.radians(dyaw if vis else 0.0)
                    quat = [[math.cos(half_rad), 0.0, 0.0, math.sin(half_rad)]]
                    obs_rp.set_world_poses(
                        positions=[[dx, dy, 0.001]] if vis else [[9.0, 9.0, 0.001]],
                        orientations=quat,
                    )
            if rec_ann is not None and rec_proc is not None and now_t >= rec_next_t:
                rgba = rec_ann.get_data()
                if rgba is not None and getattr(rgba, 'ndim', 0) == 3 and rgba.shape[0] == 720 and rgba.shape[1] == 1280:
                    try:
                        rec_proc.stdin.write(np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8).tobytes())
                        rec_next_t = now_t + 0.25
                    except Exception:
                        pass
            tick += 1
    finally:
        if rec_proc is not None:
            try:
                rec_proc.stdin.close()
                rec_proc.wait(timeout=15)
            except Exception:
                pass
        if bridge is not None:
            bridge.close()


if __name__ == '__main__':
    try:
        main()
    finally:
        app.close()
