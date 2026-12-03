#!/usr/bin/env python3
"""Build Project 3 simulation arena maps (1-set 'single' & 4-set 'quad') from Project 2 maze parts.

Parts & geometry match Project2_Turtle_Ninja (maze_parts_R3_R5_M4 / layout_to_maze_usd.py):
  - Long panel  : 720 x 380 x 3 mm (post center-to-center pitch = 734 mm, 7 mm end gap)
  - Short panel : 380 x 380 x 3 mm (post center-to-center pitch = 394 mm, 7 mm end gap)
  - 3030 post   : DNF 3030-6 aluminum profile (30 x 30 x 380 mm) + D60 blue PLA mounts (dia 60 x 25 mm top/bottom)
  - R3 post     : Printed blue PLA split splice (36 x 9.5 x 380 mm + 6x M3 bolts) + R5 blue PLA mounts (dia 60, h 73.55 mm)
  - Total height: 390 mm (panel z = 5..385 mm, mounts z = 0..25 mm & 365..390 mm)
  - Cardboard boxes seen during classroom setup are intentionally excluded.

Single arena (1 set, 180-deg point-symmetric):
  - Width (X) : 734 + 394 + 734 = 1862 mm post-to-post (outer bbox 1922 mm with dia 60 mounts)
  - Depth (Y) : 734 + 734 + 734 = 2202 mm post-to-post (outer bbox 2262 mm with dia 60 mounts)
  - Stubs     : West stub (0, 734) -> (394, 734) [380 mm panel], East stub (1468, 1468) -> (1862, 1468) [380 mm panel]

Quad arena (4 identical sets in a 2x2 shared-wall block, as installed in the classroom):
  - Set 1 (SW): x in [0, 1862],    y in [0, 2202]
  - Set 2 (SE): x in [1862, 3724], y in [0, 2202]
  - Set 3 (NW): x in [0, 1862],    y in [2202, 4404]
  - Set 4 (NE): x in [1862, 3724], y in [2202, 4404]
  - Total size : 3724 x 4404 mm post-to-post (outer bbox 3784 x 4464 x 390 mm), 44 panels, 41 posts.

Usage:
  ~/env_isaacsim62/bin/python sim/tools/build_arena_map.py
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIM_DIR.parent
PARTS_DIR = SIM_DIR / 'models' / 'maze_parts'
STL_DIR = PARTS_DIR / 'stl'
TEX_DIR = PARTS_DIR / 'textures'
MODELS_DIR = SIM_DIR / 'models'
WORLDS_DIR = SIM_DIR / 'worlds'
CONFIG_DIR = SIM_DIR / 'config'
NAV_MAPS_DIR = REPO_DIR / 'ros2_ws' / 'src' / 'factrio_navigation' / 'maps'

# Exact millimeter & meter part constants (from Project2_Turtle_Ninja)
SPAN_LONG_MM = 734
SPAN_SHORT_MM = 394
GAP_MM = 7

ARENA_W_MM = SPAN_LONG_MM + SPAN_SHORT_MM + SPAN_LONG_MM   # 1862 mm
ARENA_H_MM = SPAN_LONG_MM * 3                              # 2202 mm

PANEL_T = 0.003
PANEL_H = 0.380
PANEL_Z0 = 0.005
POST_H = 0.390
MOUNT_R = 0.030
MOUNT_H = 0.025
R5_H = 0.07355
BOLT_ZS_MM = (60.0, 140.0, 185.0, 195.0, 240.0, 320.0)

# Calibrated classroom material reflectance & lighting (exact match to Project2_Turtle_Ninja --real)
VGAIN = 2.4
PANEL_ROUGH = 0.08
PANEL_IOR = 2.6
DOME_INTENSITY = 1800.0
CEIL_LIGHT_XY = [(x, y) for x in (-1.2, 1.2) for y in (-2.0, 0.0, 2.0)]
CEIL_LIGHT_SIZE = (0.6, 1.2)
CEIL_LIGHT_Z = 2.6
CEIL_LIGHT_INT = 10000.0
CEIL_LIGHT_COLOR = (1.0, 0.97, 0.92)


def load_colors() -> tuple[dict[str, tuple[float, float, float]], float]:
    rc_path = TEX_DIR / 'real_colors.json'
    if rc_path.exists():
        raw = json.loads(rc_path.read_text())
        rc = raw['colors']
        gain = lambda c: tuple(min(1.0, float(v) * VGAIN) for v in c)
        cols = {
            'panel': gain(rc['panel']['linear']),
            'post_3030': gain(rc['aluminum']['linear']),
            'blue_pla': gain(rc['blue_print']['linear']),
            'steel_bolt': (0.62, 0.64, 0.67),
        }
        tile_m = float(raw.get('carpet', {}).get('tile_m', 0.4))
        return cols, tile_m
    return {
        'panel': (0.1735, 0.2026, 0.2930),
        'post_3030': (0.3742, 0.3816, 0.3391),
        'blue_pla': (0.0192, 0.0422, 0.3670),
        'steel_bolt': (0.62, 0.64, 0.67),
    }, 0.4


def read_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read binary STL (mm) and return deduplicated (vertices_m, face_indices) in meters."""
    data = path.read_bytes()
    n_tri = struct.unpack('<I', data[80:84])[0]
    dtype = np.dtype([('normal', '<3f'), ('verts', '<9f'), ('attr', '<H')])
    recs = np.frombuffer(data, dtype=dtype, count=n_tri, offset=84)
    tris_mm = recs['verts'].reshape(-1, 3)
    # Quantize at 1 um to weld shared vertices cleanly
    q = np.round(tris_mm * 1000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    verts_m = (uniq.astype(np.float32) * 1e-6)  # um -> m
    return verts_m, inv.astype(np.int32)


def make_preview_material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    ior: float | None = None,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f'{path}/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
    if ior is not None:
        sh.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(float(ior))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    return mat


def define_stl_mesh(
    stage: Usd.Stage,
    prim_path: str,
    verts_m: np.ndarray,
    indices: np.ndarray,
    material: UsdShade.Material,
    color: tuple[float, float, float],
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in verts_m])
    n_tri = len(indices) // 3
    mesh.CreateFaceVertexCountsAttr([3] * n_tri)
    mesh.CreateFaceVertexIndicesAttr(indices.tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def build_parts_library(cols: dict[str, tuple[float, float, float]]) -> Path:
    """Create sim/models/maze_parts/parts.usd with reusable CAD prototypes for 3030+D60 and R3+R5 posts."""
    out_path = PARTS_DIR / 'parts.usd'
    out_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Parts')
    stage.SetDefaultPrim(root.GetPrim())

    v_d60, i_d60 = read_binary_stl(STL_DIR / 'bracket-90-D60-3030-pin-A1-print-mm.stl')
    v_r5, i_r5 = read_binary_stl(STL_DIR / 'R5-mount-only-print-mm.stl')
    v_r3a, i_r3a = read_binary_stl(STL_DIR / 'splice-A1-R3-A-L199p7-print-mm.stl')
    v_r3b, i_r3b = read_binary_stl(STL_DIR / 'splice-A1-R3-B-L180-print-mm.stl')

    # Transform R3 split plates into assembled post coordinates (wide 36 mm face along X, 9.5 mm along Y, z = 5..385 mm)
    def transform_r3_plate(v: np.ndarray, flip_z: bool, side_sign: int, flip_x: bool) -> tuple[np.ndarray, np.ndarray]:
        # STL: x in [0, 36] mm, y in [0, L] mm (narrow end at y=0), z in [0, 4.75] mm (outer flat at z=0, rib at z=4.75)
        x = v[:, 0] - 0.018
        if flip_x:
            x = -x
        z = (0.385 - v[:, 1]) if flip_z else (0.005 + v[:, 1])
        # side_sign = -1 -> outer face at y = -4.75 mm, rib at y = 0; side_sign = +1 -> outer face at y = +4.75 mm, rib at y = 0
        y = (-0.00475 + v[:, 2]) if side_sign < 0 else (0.00475 - v[:, 2])
        pts = np.stack([x, y, z], axis=-1)
        det_neg = (1 if not flip_x else -1) * (-1 if flip_z else 1) * (1 if side_sign < 0 else -1) < 0
        idx = indices_flip(i_r3a if len(v) == len(v_r3a) else i_r3b) if det_neg else (i_r3a if len(v) == len(v_r3a) else i_r3b)
        return pts, idx

    def indices_flip(idx: np.ndarray) -> np.ndarray:
        t = idx.reshape(-1, 3).copy()
        t[:, [1, 2]] = t[:, [2, 1]]
        return t.reshape(-1)

    # 1) Assembled Post_3030 (3030 aluminum profile + bottom/top D60 blue PLA mounts)
    UsdGeom.Xform.Define(stage, '/Parts/Post_3030')
    mat_3030 = make_preview_material(stage, '/Parts/Post_3030/Looks/post_3030', cols['post_3030'], roughness=0.38, metallic=0.45)
    mat_d60 = make_preview_material(stage, '/Parts/Post_3030/Looks/blue_pla', cols['blue_pla'], roughness=0.42, metallic=0.0)
    slot_mat = make_preview_material(stage, '/Parts/Post_3030/Looks/slot_dark', (0.06, 0.06, 0.07), roughness=0.6)

    shaft = UsdGeom.Cube.Define(stage, '/Parts/Post_3030/Shaft')
    shaft.CreateSizeAttr(1.0)
    shaft.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, POST_H / 2.0))
    shaft.AddScaleOp().Set(Gf.Vec3f(0.030, 0.030, 0.380))
    shaft.CreateDisplayColorAttr([Gf.Vec3f(*cols['post_3030'])])
    UsdShade.MaterialBindingAPI.Apply(shaft.GetPrim()).Bind(mat_3030)

    for axis_idx, (sx, sy) in enumerate(((0.0306, 0.006), (0.006, 0.0306))):
        groove = UsdGeom.Cube.Define(stage, f'/Parts/Post_3030/Slot_{axis_idx}')
        groove.CreateSizeAttr(1.0)
        groove.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, POST_H / 2.0))
        groove.AddScaleOp().Set(Gf.Vec3f(sx, sy, 0.340))
        groove.CreateDisplayColorAttr([Gf.Vec3f(0.06, 0.06, 0.07)])
        UsdShade.MaterialBindingAPI.Apply(groove.GetPrim()).Bind(slot_mat)

    define_stl_mesh(stage, '/Parts/Post_3030/MountBottom', v_d60, i_d60, mat_d60, cols['blue_pla'])
    d60_top = UsdGeom.Xform.Define(stage, '/Parts/Post_3030/MountTop')
    d60_top.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, POST_H))
    d60_top.AddRotateXOp().Set(180.0)
    define_stl_mesh(stage, '/Parts/Post_3030/MountTop/Mesh', v_d60, i_d60, mat_d60, cols['blue_pla'])

    # 2) Assembled Post_R3 (4x R3 split plates + 6x M3 bolts/washers + bottom/top R5 blue PLA mounts, wide 36 mm along X)
    UsdGeom.Xform.Define(stage, '/Parts/Post_R3')
    mat_r3 = make_preview_material(stage, '/Parts/Post_R3/Looks/blue_pla', cols['blue_pla'], roughness=0.42, metallic=0.0)
    mat_bolt = make_preview_material(stage, '/Parts/Post_R3/Looks/steel_bolt', cols['steel_bolt'], roughness=0.30, metallic=0.70)

    pieces = [
        ('Plate_NegY_BotA', *transform_r3_plate(v_r3a, flip_z=False, side_sign=-1, flip_x=False)),
        ('Plate_NegY_TopB', *transform_r3_plate(v_r3b, flip_z=True, side_sign=-1, flip_x=True)),
        ('Plate_PosY_BotB', *transform_r3_plate(v_r3b, flip_z=False, side_sign=+1, flip_x=True)),
        ('Plate_PosY_TopA', *transform_r3_plate(v_r3a, flip_z=True, side_sign=+1, flip_x=False)),
    ]
    for pname, pv, pi in pieces:
        define_stl_mesh(stage, f'/Parts/Post_R3/{pname}', pv, pi, mat_r3, cols['blue_pla'])

    for bi, bz_mm in enumerate(BOLT_ZS_MM):
        bolt = UsdGeom.Cylinder.Define(stage, f'/Parts/Post_R3/Bolt_{bi}')
        bolt.CreateRadiusAttr(0.0045)
        bolt.CreateHeightAttr(0.013)
        bolt.CreateAxisAttr('Y')
        bolt.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, PANEL_Z0 + bz_mm / 1000.0))
        bolt.CreateDisplayColorAttr([Gf.Vec3f(*cols['steel_bolt'])])
        UsdShade.MaterialBindingAPI.Apply(bolt.GetPrim()).Bind(mat_bolt)

    define_stl_mesh(stage, '/Parts/Post_R3/MountBottom', v_r5, i_r5, mat_r3, cols['blue_pla'])
    r5_top = UsdGeom.Xform.Define(stage, '/Parts/Post_R3/MountTop')
    r5_top.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, POST_H))
    r5_top.AddRotateXOp().Set(180.0)
    define_stl_mesh(stage, '/Parts/Post_R3/MountTop/Mesh', v_r5, i_r5, mat_r3, cols['blue_pla'])

    stage.GetRootLayer().Save()
    return out_path


def build_carpet_usda(tile_m: float) -> Path:
    """Create sim/models/maze_parts/floor_carpet.usda with repeating classroom carpet texture."""
    out_path = PARTS_DIR / 'floor_carpet.usda'
    out_path.unlink(missing_ok=True)
    S = 30.0
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Floor')
    stage.SetDefaultPrim(root.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, '/Floor/Carpet')
    mesh.CreatePointsAttr([
        Gf.Vec3f(-S / 2, -S / 2, 0.0),
        Gf.Vec3f(S / 2, -S / 2, 0.0),
        Gf.Vec3f(S / 2, S / 2, 0.0),
        Gf.Vec3f(-S / 2, S / 2, 0.0),
    ])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation('vertex')
    rep_n = S / tile_m
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(rep_n, 0), Gf.Vec2f(rep_n, rep_n), Gf.Vec2f(0, rep_n)])

    mat = UsdShade.Material.Define(stage, '/Floor/Looks/Carpet')
    sh = UsdShade.Shader.Define(stage, '/Floor/Looks/Carpet/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.95)
    rd = UsdShade.Shader.Define(stage, '/Floor/Looks/Carpet/st')
    rd.CreateIdAttr('UsdPrimvarReader_float2')
    rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tx = UsdShade.Shader.Define(stage, '/Floor/Looks/Carpet/Tex')
    tx.CreateIdAttr('UsdUVTexture')
    tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./textures/carpet_tile.jpg')
    tx.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    tx.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    stage.GetRootLayer().Save()
    return out_path


def generate_topology(mode: str) -> dict:
    """Return exact panel segments, post nodes, and set metadata in mm & center-origin meters."""
    assert mode in ('single', 'quad')
    nx_sets = 1 if mode == 'single' else 2
    ny_sets = 1 if mode == 'single' else 2
    total_w_mm = nx_sets * ARENA_W_MM
    total_h_mm = ny_sets * ARENA_H_MM
    cx_mm, cy_mm = total_w_mm / 2.0, total_h_mm / 2.0

    to_sim = lambda x_mm, y_mm: (round((x_mm - cx_mm) / 1000.0, 5), round((y_mm - cy_mm) / 1000.0, 5))

    # Deduplicated wall segments ((x0, y0), (x1, y1)) in arena-block mm (bottom-left post = (0, 0))
    seg_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def add_seg(p0: tuple[int, int], p1: tuple[int, int]):
        seg_set.add((min(p0, p1), max(p0, p1)))

    sets_info = {}
    set_names_quad = {(0, 0): ('set_1', 'SW'), (1, 0): ('set_2', 'SE'), (0, 1): ('set_3', 'NW'), (1, 1): ('set_4', 'NE')}

    for row in range(ny_sets):
        for col in range(nx_sets):
            ox = col * ARENA_W_MM
            oy = row * ARENA_H_MM
            xs = [ox, ox + 734, ox + 1128, ox + 1862]
            ys = [oy, oy + 734, oy + 1468, oy + 2202]

            # South & North horizontal walls: 720 + 380 + 720
            for yw in (ys[0], ys[3]):
                for i in range(3):
                    add_seg((xs[i], yw), (xs[i + 1], yw))

            # West & East vertical walls: 720 + 720 + 720
            for xw in (xs[0], xs[3]):
                for j in range(3):
                    add_seg((xw, ys[j]), (xw, ys[j + 1]))

            # Interior short stubs (380 mm panel -> 394 mm post pitch):
            # 1) West stub at y = oy + 734 sticking East (+X)
            add_seg((ox, oy + 734), (ox + 394, oy + 734))
            # 2) East stub at y = oy + 1468 sticking West (-X)
            add_seg((ox + 1862 - 394, oy + 1468), (ox + 1862, oy + 1468))

            sid, label = ('set_1', 'SINGLE') if mode == 'single' else set_names_quad[(col, row)]
            c_sim = to_sim(ox + ARENA_W_MM / 2.0, oy + ARENA_H_MM / 2.0)
            # Clean default robot spawn poses (start = project3_closed_layout.png start arrow facing +Y, south/center/north)
            sp_start = (*to_sim(ox + 1370.0, oy + 462.0), 90.0)
            sp_south = (*to_sim(ox + 931.0, oy + 380.0), 90.0)
            sp_center = (*c_sim, 90.0)
            sp_north = (*to_sim(ox + 931.0, oy + 1822.0), -90.0)
            sets_info[sid] = {
                'label': label,
                'grid_rc': [row, col],
                'origin_arena_mm': [ox, oy],
                'origin_sim_m': list(to_sim(ox, oy)),
                'bounds_arena_mm': [ox, oy, ox + ARENA_W_MM, oy + ARENA_H_MM],
                'bounds_sim_m': [*to_sim(ox, oy), *to_sim(ox + ARENA_W_MM, oy + ARENA_H_MM)],
                'center_sim_m': list(c_sim),
                'spawn_poses_sim_m_deg': {
                    'start': [sp_start[0], sp_start[1], sp_start[2]],
                    'south': [sp_south[0], sp_south[1], sp_south[2]],
                    'center': [sp_center[0], sp_center[1], sp_center[2]],
                    'north': [sp_north[0], sp_north[1], sp_north[2]],
                },
            }

    segs = sorted(seg_set, key=lambda ab: (ab[0][1], ab[0][0], ab[1][1], ab[1][0]))

    # Collect post nodes and incident directions
    post_dirs: dict[tuple[int, int], set[str]] = {}
    for a, b in segs:
        if a[1] == b[1]:
            post_dirs.setdefault(a, set()).add('E')
            post_dirs.setdefault(b, set()).add('W')
        else:
            post_dirs.setdefault(a, set()).add('N')
            post_dirs.setdefault(b, set()).add('S')

    # Determine exact support type ('aluminum' 3030+D60 vs 'splice' R3+R5) matching the photographed build:
    # - All arena corners / 4-way cross ((x % 1862 == 0) and (y % 2202 == 0)) -> 3030 aluminum
    # - All degree-1 stub tips -> 3030 aluminum
    # - Middle stiffening posts on horizontal shared/north wall at x % 1862 == 1128 and y >= 2202 -> 3030 aluminum (seen in Photo 1 & 4)
    # - All other straight / T-junction wall posts -> R3 blue PLA splice + R5 mount
    nodes = []
    collision_boxes = []
    mounts = []

    panels_out = []
    for idx, (a, b) in enumerate(segs):
        span_mm = abs(b[0] - a[0]) + abs(b[1] - a[1])
        length_mm = span_mm - 2 * GAP_MM  # 720 or 380 mm
        horiz = a[1] == b[1]
        mx, my = to_sim((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        L_m = length_mm / 1000.0
        sx, sy = (L_m, PANEL_T) if horiz else (PANEL_T, L_m)
        pname = f'P{idx + 1:02d}_{length_mm}'
        panels_out.append({
            'id': pname,
            'a_mm': list(a),
            'b_mm': list(b),
            'length_mm': length_mm,
            'orientation': 'horizontal' if horiz else 'vertical',
            'center_sim_m': [mx, my, round(PANEL_Z0 + PANEL_H / 2.0, 5)],
        })
        collision_boxes.append({
            'name': pname,
            'kind': 'panel',
            'center': [mx, my, round(PANEL_Z0 + PANEL_H / 2.0, 5)],
            'size': [round(sx, 5), round(sy, 5), PANEL_H],
        })

    for n_idx, (pt, dirs) in enumerate(sorted(post_dirs.items(), key=lambda kv: (kv[0][1], kv[0][0]))):
        x_mm, y_mm = pt
        sx, sy = to_sim(x_mm, y_mm)
        is_arena_corner = (x_mm % ARENA_W_MM == 0) and (y_mm % ARENA_H_MM == 0)
        is_stub_tip = len(dirs) == 1
        is_north_stiffener = (x_mm % ARENA_W_MM == 1128) and (y_mm > 0) and ('E' in dirs and 'W' in dirs)
        support = 'aluminum' if (is_arena_corner or is_stub_tip or is_north_stiffener) else 'splice'

        # For R3 splice posts, orient the 36 mm wide face along the continuous straight wall:
        # horizontal straight wall has {'E', 'W'} subset; vertical straight wall (including stub T-junctions) has {'N', 'S'} subset
        has_ns = ('N' in dirs) and ('S' in dirs)
        along_x = not has_ns
        yaw_deg = 0.0 if along_x else 90.0

        nid = f'N{n_idx + 1:02d}'
        nodes.append({
            'id': nid,
            'xy_mm': [x_mm, y_mm],
            'xy_sim_m': [sx, sy],
            'dirs': sorted(dirs),
            'support': support,
            'mount': 'D60' if support == 'aluminum' else 'R5',
            'yaw_deg': yaw_deg,
        })

        if support == 'aluminum':
            collision_boxes.append({
                'name': f'post_{nid}',
                'kind': 'post_3030',
                'center': [sx, sy, POST_H / 2.0],
                'size': [0.030, 0.030, POST_H],
            })
            mtype = 'D60'
        else:
            collision_boxes.append({
                'name': f'post_{nid}',
                'kind': 'post_R3',
                'center': [sx, sy, POST_H / 2.0],
                'size': [0.036, 0.0095, POST_H] if along_x else [0.0095, 0.036, POST_H],
            })
            mtype = 'R5'

        mounts.append({
            'node': nid,
            'type': mtype,
            'xy': [sx, sy],
            'r': MOUNT_R,
            'h': MOUNT_H,
            'top_h': R5_H if mtype == 'R5' else MOUNT_H,
            'yaw_deg': yaw_deg,
        })

    n_long = sum(1 for p in panels_out if p['length_mm'] == 720)
    n_short = sum(1 for p in panels_out if p['length_mm'] == 380)
    n_3030 = sum(1 for n in nodes if n['support'] == 'aluminum')
    n_r3 = sum(1 for n in nodes if n['support'] == 'splice')

    return {
        'name': f'project3_arena_{mode}',
        'mode': mode,
        'source': 'Factrio sim/tools/build_arena_map.py (classroom photos + Project2_Turtle_Ninja R3/R5/D60/3030 parts, boxes excluded)',
        'units': 'sim_m = meters (Z-up, block center = origin, floor z = 0); xy_mm = millimeters from SW outer corner post center',
        'num_sets': nx_sets * ny_sets,
        'single_arena_post_span_mm': [ARENA_W_MM, ARENA_H_MM],
        'block_post_span_mm': [total_w_mm, total_h_mm],
        'size_m': [round((total_w_mm + 60) / 1000.0, 4), round((total_h_mm + 60) / 1000.0, 4), POST_H],
        'inner_half_m': [round(cx_mm / 1000.0, 5), round(cy_mm / 1000.0, 5)],
        'post_half_m': MOUNT_R,
        'wall_thickness_m': PANEL_T,
        'recommended_env_spacing_m': 3.2 if mode == 'single' else 5.5,
        'sets': sets_info,
        'counts': {
            'panels_total': len(panels_out),
            'panels_long_720': n_long,
            'panels_short_380': n_short,
            'nodes_total': len(nodes),
            'posts_3030_D60': n_3030,
            'posts_R3_R5': n_r3,
        },
        'nodes': nodes,
        'panels': panels_out,
        'collision_boxes': collision_boxes,
        'mounts': mounts,
    }


def write_arena_asset_usd(layout: dict, cols: dict[str, tuple[float, float, float]], out_path: Path):
    """Write reusable /Arena USD asset (CAD visual posts/mounts + glossy panels + primitive physics colliders)."""
    out_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, '/Arena')
    stage.SetDefaultPrim(root.GetPrim())

    # Physics material (PLA / acrylic-PVC panel friction matching Project2_Turtle_Ninja)
    phys_mat = UsdShade.Material.Define(stage, '/Arena/PhysicsMaterial_Wall')
    pm = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
    pm.CreateStaticFrictionAttr(0.35)
    pm.CreateDynamicFrictionAttr(0.30)
    pm.CreateRestitutionAttr(0.0)

    panel_look = make_preview_material(
        stage, '/Arena/Looks/panel', cols['panel'], roughness=PANEL_ROUGH, metallic=0.0, ior=PANEL_IOR
    )
    bolt_look = make_preview_material(
        stage, '/Arena/Looks/steel_bolt', cols['steel_bolt'], roughness=0.30, metallic=0.70
    )

    UsdGeom.Scope.Define(stage, '/Arena/Panels')
    UsdGeom.Scope.Define(stage, '/Arena/PostsVisual')
    col_scope = UsdGeom.Scope.Define(stage, '/Arena/Collision')
    # Guide purpose hides primitive proxy colliders from camera renders while keeping PhysX + LiDAR raycasts active
    col_scope.CreatePurposeAttr(UsdGeom.Tokens.guide)

    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/Arena/Panels')).Bind(
        phys_mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants, materialPurpose='physics'
    )
    UsdShade.MaterialBindingAPI.Apply(col_scope.GetPrim()).Bind(
        phys_mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants, materialPurpose='physics'
    )

    # 1) Panels: both visible AND physical colliders (exact 3 mm boxes) + M4 corner fastener heads
    panel_boxes = [b for b in layout['collision_boxes'] if b['kind'] == 'panel']
    for b in panel_boxes:
        cube = UsdGeom.Cube.Define(stage, f"/Arena/Panels/{b['name']}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*b['center']))
        cube.AddScaleOp().Set(Gf.Vec3f(*b['size']))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*cols['panel'])])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(panel_look)

    # M4 panel corner bolts (visible detail at +/-15 mm from panel ends, z = 20 mm & 370 mm)
    for p in layout['panels']:
        cx, cy, _ = p['center_sim_m']
        half_span = (p['length_mm'] / 2.0 - 15.0) / 1000.0
        horiz = p['orientation'] == 'horizontal'
        for sgn in (-1.0, 1.0):
            for z_b in (0.020, 0.370):
                bx = cx + (sgn * half_span if horiz else 0.0)
                by = cy + (0.0 if horiz else sgn * half_span)
                bprim = UsdGeom.Cylinder.Define(
                    stage, f"/Arena/PostsVisual/{p['id']}_m4_{'p' if sgn > 0 else 'n'}_{int(z_b * 1000)}"
                )
                bprim.CreateRadiusAttr(0.0045)
                bprim.CreateHeightAttr(0.014)
                bprim.CreateAxisAttr('Y' if horiz else 'X')
                bprim.AddTranslateOp().Set(Gf.Vec3d(bx, by, z_b))
                bprim.CreateDisplayColorAttr([Gf.Vec3f(*cols['steel_bolt'])])
                UsdShade.MaterialBindingAPI.Apply(bprim.GetPrim()).Bind(bolt_look)

    # 2) Visual CAD posts + mounts referencing ./maze_parts/parts.usd
    for n in layout['nodes']:
        px, py = n['xy_sim_m']
        xf = UsdGeom.Xform.Define(stage, f"/Arena/PostsVisual/{n['id']}")
        xf.AddTranslateOp().Set(Gf.Vec3d(px, py, 0.0))
        if n['yaw_deg']:
            xf.AddRotateZOp().Set(float(n['yaw_deg']))
        target_prim = '/Parts/Post_3030' if n['support'] == 'aluminum' else '/Parts/Post_R3'
        xf.GetPrim().GetReferences().AddReference('./maze_parts/parts.usd', target_prim)

    # 3) Fast, exact primitive colliders for posts & mounts (same as Project2_Turtle_Ninja)
    for b in layout['collision_boxes']:
        if b['kind'] == 'panel':
            continue
        cube = UsdGeom.Cube.Define(stage, f"/Arena/Collision/{b['name']}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*b['center']))
        cube.AddScaleOp().Set(Gf.Vec3f(*b['size']))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    for k, m in enumerate(layout['mounts']):
        for tag, z0 in (('bot', 0.0), ('top', POST_H - MOUNT_H)):
            cy = UsdGeom.Cylinder.Define(stage, f'/Arena/Collision/mount_{tag}_{k:02d}')
            cy.CreateRadiusAttr(MOUNT_R)
            cy.CreateHeightAttr(MOUNT_H)
            cy.CreateAxisAttr('Z')
            cy.AddTranslateOp().Set(Gf.Vec3d(m['xy'][0], m['xy'][1], z0 + MOUNT_H / 2.0))
            UsdPhysics.CollisionAPI.Apply(cy.GetPrim())

    stage.GetRootLayer().Save()


def write_world_usd(layout: dict, asset_rel_path: str, carpet_rel_path: str, out_path: Path):
    """Write standalone Isaac Sim world USD with PhysicsScene, Floor collider, Carpet texture, and Classroom lighting."""
    out_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(1000000.0)
    stage.SetTimeCodesPerSecond(60.0)

    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())

    # Physics scene (120 Hz + CCD) + high-grip thick floor collider (2 m slab so tunneling is impossible)
    phys = UsdPhysics.Scene.Define(stage, '/World/Physics')
    phys.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    phys.CreateGravityMagnitudeAttr(9.81)
    phys.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.UInt).Set(120)
    phys.GetPrim().CreateAttribute('physxScene:enableCCD', Sdf.ValueTypeNames.Bool).Set(True)

    floor_mat = UsdShade.Material.Define(stage, '/World/PhysicsMaterials/CarpetFloor')
    fpm = UsdPhysics.MaterialAPI.Apply(floor_mat.GetPrim())
    fpm.CreateStaticFrictionAttr(0.90)
    fpm.CreateDynamicFrictionAttr(0.80)
    fpm.CreateRestitutionAttr(0.0)

    # Invisible 2.0 m thick floor collider box (top surface exactly at z = 0.0, bottom at z = -2.0)
    floor_col = UsdGeom.Cube.Define(stage, '/World/FloorCollider')
    floor_col.CreateSizeAttr(1.0)
    floor_col.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -1.0))
    floor_col.AddScaleOp().Set(Gf.Vec3f(30.0, 30.0, 2.0))
    floor_col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(floor_col.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(floor_col.GetPrim()).Bind(
        floor_mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants, materialPurpose='physics'
    )

    # Visual carpet plane at z = 0.0002 m
    carpet_xf = UsdGeom.Xform.Define(stage, '/World/Carpet')
    carpet_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0002))
    carpet_xf.GetPrim().GetReferences().AddReference(carpet_rel_path)

    # Classroom lighting: exact Project2_Turtle_Ninja --real setup
    # 1) 360 latlong classroom panorama DomeLight (intensity 1800) so real room & reflections appear on glossy walls
    dome = UsdLux.DomeLight.Define(stage, '/World/Lights/DomeLight')
    dome.CreateIntensityAttr(DOME_INTENSITY)
    dome.CreateTextureFileAttr('../models/maze_parts/textures/classroom_pano.jpg')
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)

    # 2) 6x overhead warm-white LED RectLights (0.6x1.2 m at z=2.6 m, intensity 10000, color (1.0, 0.97, 0.92))
    for idx, (lx, ly) in enumerate(CEIL_LIGHT_XY):
        rl = UsdLux.RectLight.Define(stage, f'/World/Lights/Ceiling_{idx}')
        rl.CreateWidthAttr(CEIL_LIGHT_SIZE[0])
        rl.CreateHeightAttr(CEIL_LIGHT_SIZE[1])
        rl.CreateIntensityAttr(CEIL_LIGHT_INT)
        rl.CreateColorAttr(Gf.Vec3f(*CEIL_LIGHT_COLOR))
        UsdGeom.XformCommonAPI(rl.GetPrim()).SetTranslate(Gf.Vec3d(lx, ly, CEIL_LIGHT_Z))

    # Reference the Arena asset at /World/Arena
    arena_xf = UsdGeom.Xform.Define(stage, '/World/Arena')
    arena_xf.GetPrim().GetReferences().AddReference(asset_rel_path)

    # Useful named cameras for quick inspection in Isaac Sim GUI
    cam_top = UsdGeom.Camera.Define(stage, '/World/Cameras/TopOrtho')
    cam_z = 4.2 if layout['mode'] == 'single' else 6.8
    cam_top.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, cam_z))

    stage.GetRootLayer().Save()


def write_occupancy_map(layout: dict, out_dir: Path, res: float = 0.02, scan_z: float = 0.142, pad: float = 0.30):
    """Write Nav2 simulation test occupancy map (PGM + YAML) sliced at TurtleBot3 LDS-03 scan height."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sx, sy = layout['size_m'][:2]
    x0, y0 = -sx / 2.0 - pad, -sy / 2.0 - pad
    W = int(math.ceil((sx + 2.0 * pad) / res))
    H = int(math.ceil((sy + 2.0 * pad) / res))
    xs = x0 + (np.arange(W) + 0.5) * res
    ys = y0 + (np.arange(H) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    half_cell = res / 2.0

    occ = np.zeros((H, W), dtype=bool)
    for b in layout['collision_boxes']:
        cz, hz = b['center'][2], b['size'][2] / 2.0
        if not (cz - hz <= scan_z <= cz + hz):
            continue
        dx, dy = X - b['center'][0], Y - b['center'][1]
        occ |= (np.abs(dx) <= b['size'][0] / 2.0 + half_cell) & (np.abs(dy) <= b['size'][1] / 2.0 + half_cell)

    for m in layout['mounts']:
        if m.get('top_h', m['h']) < scan_z:
            continue
        occ |= np.hypot(X - m['xy'][0], Y - m['xy'][1]) <= m['r'] + half_cell

    name = f"{layout['name']}_sim"
    img = np.where(occ, 0, 254).astype(np.uint8)[::-1]
    pgm_path = out_dir / f'{name}.pgm'
    yaml_path = out_dir / f'{name}.yaml'
    with open(pgm_path, 'wb') as f:
        f.write(f'P5\n# {layout["name"]} SIM TEST ONLY (scan_z={scan_z}m)\n{W} {H}\n255\n'.encode())
        f.write(img.tobytes())
    yaml_path.write_text(
        f'# SIM TEST ONLY: generated from {layout["name"]}_layout.json (LDS-03 scan_z={scan_z} m).\n'
        f'# Do NOT use as evaluation SLAM map — drive Cartographer/SLAM to build real/eval maps.\n'
        f'image: {name}.pgm\n'
        f'mode: trinary\n'
        f'resolution: {res}\n'
        f'origin: [{x0:.4f}, {y0:.4f}, 0.0]\n'
        f'negate: 0\n'
        f'occupied_thresh: 0.65\n'
        f'free_thresh: 0.25\n'
    )
    return pgm_path, yaml_path, W, H


def write_mission_world_usd(layout: dict, arena_world_rel: str, props_cfg: dict, out_path: Path):
    """Write pre-assembled mission world USD (arena + white PLA bins + stands + 3 trash items + obstacle variant)."""
    out_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(1000000.0)
    stage.SetTimeCodesPerSecond(60.0)

    stage.GetRootLayer().subLayerPaths.append(arena_world_rel)
    stage.SetDefaultPrim(stage.OverridePrim('/World'))

    def place_prop(prim_path: str, ref_rel: str, xyz_m: tuple[float, float, float],
                   yaw_deg: float = 0.0, variants: dict | None = None):
        prim = stage.DefinePrim(prim_path, 'Xform')
        prim.GetReferences().AddReference(ref_rel)
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp().Set(Gf.Vec3d(*xyz_m))
        xf.AddRotateZOp().Set(float(yaw_deg))
        for vk, vv in (variants or {}).items():
            prim.GetVariantSets().GetVariantSet(vk).SetVariantSelection(vv)
        return prim

    UsdGeom.Scope.Define(stage, '/World/MissionProps')
    for sid, sinfo in layout['sets'].items():
        ox_m, oy_m = sinfo['origin_sim_m']
        prefix = f'/World/MissionProps/{sid}'
        UsdGeom.Scope.Define(stage, prefix)
        UsdGeom.Scope.Define(stage, f'{prefix}/Bins')
        UsdGeom.Scope.Define(stage, f'{prefix}/Items')

        for bn in props_cfg['bins']:
            bx = ox_m + bn['xy_mm'][0] / 1000.0
            by = oy_m + bn['xy_mm'][1] / 1000.0
            place_prop(
                f"{prefix}/Bins/{bn['name']}", '../models/props/recycle_bin.usda',
                (bx, by, 0.0), bn['yaw_deg'], {'binType': bn['bin_type']},
            )

        for it in props_cfg['default_items']:
            ix = ox_m + it['xy_mm'][0] / 1000.0
            iy = oy_m + it['xy_mm'][1] / 1000.0
            place_prop(
                f"{prefix}/Items/{it['name']}", f"../models/props/{it['asset']}.usda",
                (ix, iy, 0.002), it.get('yaw_deg', 0.0),
            )

        obs_xf = UsdGeom.Xform.Define(stage, f'{prefix}/Obstacles')
        vs = obs_xf.GetPrim().GetVariantSets().AddVariantSet('obstacle')
        vs.AddVariant('none')
        for oname, ocfg in props_cfg['obstacles'].items():
            vs.AddVariant(oname)
            vs.SetVariantSelection(oname)
            with vs.GetVariantEditContext():
                place_prop(
                    f'{prefix}/Obstacles/Box', '../models/props/obstacle_box.usda',
                    (ox_m + ocfg['xy_mm'][0] / 1000.0, oy_m + ocfg['xy_mm'][1] / 1000.0, 0.0005),
                    ocfg['yaw_deg'],
                )
        vs.SetVariantSelection('none')

    stage.GetRootLayer().Save()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--res', type=float, default=0.02, help='Sim occupancy map resolution [m/px]')
    ap.add_argument('--scan-z', type=float, default=0.142, help='LDS-03 scan plane height [m]')
    args = ap.parse_args()

    for d in (MODELS_DIR, WORLDS_DIR, CONFIG_DIR, NAV_MAPS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cols, tile_m = load_colors()
    parts_usd = build_parts_library(cols)
    carpet_usda = build_carpet_usda(tile_m)
    props_cfg_path = CONFIG_DIR / 'mission_props.json'
    props_cfg = json.loads(props_cfg_path.read_text()) if props_cfg_path.exists() else None
    if (SIM_DIR / 'tools' / 'build_props_usd.py').exists() and not (SIM_DIR / 'models' / 'props' / 'recycle_bin.usda').exists():
        import build_props_usd
        build_props_usd.main()
    print(f'[1/3] Built CAD part library: {parts_usd.relative_to(REPO_DIR)} & {carpet_usda.relative_to(REPO_DIR)}')

    for mode in ('single', 'quad'):
        layout = generate_topology(mode)
        json_path = CONFIG_DIR / f"project3_arena_{mode}_layout.json"
        asset_path = MODELS_DIR / f"project3_arena_{mode}.usd"
        world_path = WORLDS_DIR / f"project3_arena_{mode}.usd"
        mission_world_path = WORLDS_DIR / f"project3_mission_{mode}.usd"

        json_path.write_text(json.dumps(layout, indent=2, ensure_ascii=False) + '\n')
        write_arena_asset_usd(layout, cols, asset_path)
        write_world_usd(
            layout,
            asset_rel_path=f'../models/project3_arena_{mode}.usd',
            carpet_rel_path='../models/maze_parts/floor_carpet.usda',
            out_path=world_path,
        )
        if props_cfg is not None:
            write_mission_world_usd(
                layout,
                arena_world_rel=f'./project3_arena_{mode}.usd',
                props_cfg=props_cfg,
                out_path=mission_world_path,
            )
        pgm, yml, w, h = write_occupancy_map(layout, NAV_MAPS_DIR, res=args.res, scan_z=args.scan_z)
        c = layout['counts']
        print(
            f"[2/3] {mode.upper():6s} ({layout['num_sets']} set): "
            f"span {layout['block_post_span_mm'][0]}x{layout['block_post_span_mm'][1]} mm "
            f"(outer {layout['size_m'][0]:.3f}x{layout['size_m'][1]:.3f}x{layout['size_m'][2]:.3f} m), "
            f"panels={c['panels_total']} (720:{c['panels_long_720']}, 380:{c['panels_short_380']}), "
            f"posts={c['nodes_total']} (3030+D60:{c['posts_3030_D60']}, R3+R5:{c['posts_R3_R5']}) "
            f"-> {world_path.relative_to(REPO_DIR)}, map {w}x{h} ({yml.relative_to(REPO_DIR)})"
        )

    print('[3/3] Done.')


if __name__ == '__main__':
    main()
