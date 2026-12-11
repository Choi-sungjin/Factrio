#!/usr/bin/env python3
"""Build Project 3 mission props USD assets in sim/models/props/.

Based on official project3_isaac_assets/tools/build_usd.py with real-hardware updates:
  - recycle_bin.usda : ALL 3 bins ('can', 'pet', 'paper') are White PLA (matching physical 3D-printed bins),
                       distinguished by inner back-wall AprilTag 36h11 IDs 30 (can), 31 (pet), 32 (paper).
                       Outside 196(X, depth) x 246(Y, width) x 160(Z) mm, 3 mm wall, 25 mm front lip on +X,
                       tag centered at z = 100 mm.
  - item_stand.usda  : 205 x 205 x 70 mm stand, front (+X) AprilTag 36h11 variants id21, id22, id23, none (z = 35 mm).
  - can_slim.usda    : Real Coca-Cola Original 250 mL slim aluminum can (52.5 x 133 mm, 3D stay-on-tab + concave dome, variants: deform)
  - pet_bottle.usda  : Real Pokemon Soda 220 mL 5-gon PET bottle (52.8 x 170 mm, 35 g, variants: pokemon_labeled, pokemon_clear)
  - paper_pack.usda  : Real Choco/Matcha Emong 190 mL carton (37 x 50 x 118 mm, variants: packType x deform)
  - obstacle_box.usda: 300 x 200 x 200 mm (~0.3 kg)
  - apriltag_60mm.usda: standalone 60 mm tag36h11 (48 mm black square + white border)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIM_DIR.parent
PROPS_DIR = SIM_DIR / 'models' / 'props'
MESHES_DIR = PROPS_DIR / 'meshes'
TEXTURES_DIR = PROPS_DIR / 'textures'
LEGS_ASSETS_DIR = REPO_DIR / 'logs' / 'opensource_trash_assets'

BIN_TAG = {'can': 30, 'pet': 31, 'paper': 32}

COLORS = {
    'white_pla': (0.92, 0.92, 0.90),    # Real 3D-printed White PLA recycle bins & stands
    'stand': (0.88, 0.87, 0.84),        # White/ivory PLA stand
    'can': (0.75, 0.77, 0.80),
    'pet': (0.70, 0.85, 0.95),
    'pet_cap': (0.10, 0.35, 0.80),
    'paper': (0.96, 0.96, 0.93),
    'paper_band': (0.20, 0.55, 0.30),
    'obstacle': (0.72, 0.55, 0.35),
}


def new_stage(path: Path, default_name: str) -> tuple[Usd.Stage, UsdGeom.Xform]:
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f'/{default_name}')
    stage.SetDefaultPrim(root.GetPrim())
    Usd.ModelAPI(root.GetPrim()).SetKind(Kind.Tokens.component)
    return stage, root


def material(stage: Usd.Stage, scope: str, name: str, rgb: tuple[float, float, float],
             opacity: float = 1.0, roughness: float = 0.5, metallic: float = 0.0) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, f'{scope}/{name}')
    sh = UsdShade.Shader.Define(stage, f'{scope}/{name}/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    if opacity < 1.0:
        sh.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    return mat


def physics_material(stage: Usd.Stage, path: str, static_f: float, dynamic_f: float, restitution: float = 0.0):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_f)
    api.CreateDynamicFrictionAttr(dynamic_f)
    api.CreateRestitutionAttr(restitution)
    return mat


def bind(prim: Usd.Prim, mat: UsdShade.Material, purpose: str | None = None):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(mat, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(mat)


def box(stage: Usd.Stage, path: str, center: tuple[float, float, float],
        size: tuple[float, float, float], mat=None, collide: bool = True) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    if mat:
        bind(cube.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def tex_path(tid: int) -> str:
    return f'./textures/tag36h11_{tid:05d}.png'


def tag_quad(stage: Usd.Stage, path: str, center: tuple[float, float, float],
             normal_axis: str, tex_rel: str, side: float = 0.060) -> UsdGeom.Mesh:
    """Textured 60 mm AprilTag square (48 mm black square + white quiet border)."""
    h = side / 2.0
    right = {'+X': (0, 1, 0), '-X': (0, -1, 0), '+Y': (-1, 0, 0), '-Y': (1, 0, 0)}[normal_axis]
    nvec = {'+X': (1, 0, 0), '-X': (-1, 0, 0), '+Y': (0, 1, 0), '-Y': (0, -1, 0)}[normal_axis]
    c, r, u = Gf.Vec3f(*center), Gf.Vec3f(*right), Gf.Vec3f(0, 0, 1)
    pts = [c - r * h - u * h, c + r * h - u * h, c + r * h + u * h, c - r * h + u * h]

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(*nvec)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)])

    mat = UsdShade.Material.Define(stage, f'{path}_Mat')
    reader = UsdShade.Shader.Define(stage, f'{path}_Mat/St')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex = UsdShade.Shader.Define(stage, f'{path}_Mat/Tex')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(tex_rel)
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    surf = UsdShade.Shader.Define(stage, f'{path}_Mat/Surface')
    surf.CreateIdAttr('UsdPreviewSurface')
    surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.95)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')
    bind(mesh.GetPrim(), mat)
    return mesh


def rigid_root(stage: Usd.Stage, root: UsdGeom.Xform, mass: float, com_z: float):
    prim = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(mass)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, com_z))
    # PhysX rigid-body stabilization (prevents rim precession spin & contact ejection on light items)
    prim.CreateAttribute('physxRigidBody:linearDamping', Sdf.ValueTypeNames.Float).Set(0.4)
    prim.CreateAttribute('physxRigidBody:angularDamping', Sdf.ValueTypeNames.Float).Set(1.5)
    prim.CreateAttribute('physxRigidBody:maxDepenetrationVelocity', Sdf.ValueTypeNames.Float).Set(0.5)
    prim.CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(16)
    prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(4)
    prim.CreateAttribute('physxRigidBody:enableCCD', Sdf.ValueTypeNames.Bool).Set(True)


def build_stand():
    stage, root = new_stage(PROPS_DIR / 'item_stand.usda', 'ItemStand')
    root.GetPrim().SetDocumentation('Item stand 205 x 205 x 70 mm (static). Origin: bottom centre. Front face (tag) = +X.')
    mat = material(stage, '/ItemStand/Looks', 'Stand', COLORS['stand'], roughness=0.55)
    pm = physics_material(stage, '/ItemStand/Looks/StandPhysics', 0.65, 0.55)
    body = box(stage, '/ItemStand/Body', (0.0, 0.0, 0.035), (0.205, 0.205, 0.070), mat)
    bind(body.GetPrim(), pm, 'physics')

    vs = root.GetPrim().GetVariantSets().AddVariantSet('tagId')
    for tid in (21, 22, 23):
        vs.AddVariant(f'id{tid}')
        vs.SetVariantSelection(f'id{tid}')
        with vs.GetVariantEditContext():
            tag_quad(stage, '/ItemStand/Tag', (0.1025 + 0.0005, 0.0, 0.035), '+X', tex_path(tid))
    vs.AddVariant('none')
    vs.SetVariantSelection('id21')
    stage.GetRootLayer().Save()


def build_bin():
    stage, root = new_stage(PROPS_DIR / 'recycle_bin.usda', 'RecycleBin')
    root.GetPrim().SetDocumentation(
        'All-White PLA sorting bin: outside 196 (X, depth) x 246 (Y, width) mm, walls/floor 3 mm, back/side walls 160 mm, '
        'front lip 25 mm on +X. Origin: bottom centre. Inner back-wall tag36h11 (30=can, 31=pet, 32=paper) at z = 100 mm.'
    )
    pm = physics_material(stage, '/RecycleBin/Looks/BinPhysics', 0.55, 0.45)

    # Keep exact original 5-box + Tag structure, binding clean shadow-free All-White PLA micro-grain texture!
    white_mat = UsdShade.Material.Define(stage, '/RecycleBin/Looks/WhitePLA')
    st_r = UsdShade.Shader.Define(stage, '/RecycleBin/Looks/WhitePLA/St')
    st_r.CreateIdAttr('UsdPrimvarReader_float2')
    st_r.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex = UsdShade.Shader.Define(stage, '/RecycleBin/Looks/WhitePLA/Tex')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./textures/pla_white_grain.png')
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), 'result')
    tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    surf = UsdShade.Shader.Define(stage, '/RecycleBin/Looks/WhitePLA/Surface')
    surf.CreateIdAttr('UsdPreviewSurface')
    surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.48)
    surf.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    white_mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')

    D, Wd, T, H, HF = 0.196, 0.246, 0.003, 0.160, 0.025
    parts = {
        'Floor': ((0.0, 0.0, T / 2.0), (D, Wd, T)),
        'Back': ((-D / 2.0 + T / 2.0, 0.0, H / 2.0), (T, Wd, H)),
        'Left': ((0.0, Wd / 2.0 - T / 2.0, H / 2.0), (D, T, H)),
        'Right': ((0.0, -Wd / 2.0 + T / 2.0, H / 2.0), (D, T, H)),
        'FrontLip': ((D / 2.0 - T / 2.0, 0.0, HF / 2.0), (T, Wd - 2.0 * T, HF)),
    }
    for name, (c, s) in parts.items():
        b = box(stage, f'/RecycleBin/{name}', c, s, white_mat)
        bind(b.GetPrim(), pm, 'physics')

    vs = root.GetPrim().GetVariantSets().AddVariantSet('binType')
    for kind in ('can', 'pet', 'paper'):
        vs.AddVariant(kind)
        vs.SetVariantSelection(kind)
        with vs.GetVariantEditContext():
            # `ROTATE_180`st mapping `[(1,1),(0,1),(0,0),(1,0)]` matches physical classroom tag orientation (`corner[0]`=TL)!
            tq = tag_quad(stage, '/RecycleBin/Tag', (-D / 2.0 + T + 0.0005, 0.0, 0.100), '+X', tex_path(BIN_TAG[kind]))
            UsdGeom.PrimvarsAPI(tq).GetPrimvar('st').Set([(1, 1), (0, 1), (0, 0), (1, 0)])
    vs.SetVariantSelection('can')
    stage.GetRootLayer().Save()


def build_can():
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
    geom_usdc = MESHES_DIR / 'can_slim_geom.usdc'
    tex_name = 'can_coke_250ml.jpg'
    deform_modes = ('clean', 'dented_squeeze', 'crushed_axial', 'crushed_kink', 'crushed_side')
    coke_dir = LEGS_ASSETS_DIR / 'real_coke_can_250ml'

    if (coke_dir / 'model_clean.obj').exists() and (coke_dir / 'texture.png').exists():
        im_rgb = Image.open(coke_dir / 'texture.png').convert('RGB')
        im_1k = im_rgb.resize((1024, 1024), Image.Resampling.LANCZOS)
        im_1k.save(TEXTURES_DIR / tex_name, format='JPEG', quality=96, subsampling=0)

        geom_usdc.unlink(missing_ok=True)
        gstage = Usd.Stage.CreateNew(str(geom_usdc))
        UsdGeom.SetStageMetersPerUnit(gstage, 1.0)
        UsdGeom.SetStageUpAxis(gstage, UsdGeom.Tokens.z)
        groot = UsdGeom.Scope.Define(gstage, '/Geom')
        gstage.SetDefaultPrim(groot.GetPrim())

        for mode in deform_modes:
            obj_p = coke_dir / f'model_{mode}.obj'
            if not obj_p.exists():
                obj_p = coke_dir / 'model_clean.obj'
            verts, vts, vns, fvi, fti, fni = parse_obj_mesh(obj_p)
            # Split unpainted brushed aluminum (top lid/3D tab/bottom dome u>=0.781, top chime v>=0.984, bottom foot v<=0.015)
            # from glossy crimson Coca-Cola lacquer sidewall so white Spencerian script stays pure bright white!
            tri_uv = vts[fti.reshape(-1, 3)]  # (F, 3, 2)
            cen_uv = tri_uv.mean(axis=1)
            alu_mask = (cen_uv[:, 0] >= 0.781) | (cen_uv[:, 1] >= 0.984) | (cen_uv[:, 1] <= 0.015)

            UsdGeom.Scope.Define(gstage, f'/Geom/{mode}')
            write_usd_submesh(gstage, f'/Geom/{mode}/Lacquer', verts, vts, vns, fvi, fti, fni, ~alu_mask)
            write_usd_submesh(gstage, f'/Geom/{mode}/Aluminum', verts, vts, vns, fvi, fti, fni, alu_mask)
            if mode != 'clean':
                col_m = UsdGeom.Mesh.Define(gstage, f'/Geom/{mode}/Collider')
                col_m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
                col_m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(fvi) // 3, 3, dtype=np.int32)))
                col_m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(fvi))
                col_m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

        # Clean 36-sided closed revolved cylinder collider (52.5 x 133.0 mm) without protruding stay-on-tab snag
        pts, counts, idx = revolve(
            [(0.0216, 0.0), (0.02625, 0.0085), (0.02625, 0.1185), (0.0238, 0.1310), (0.0248, 0.1330)], n=36
        )
        clean_col = UsdGeom.Mesh.Define(gstage, '/Geom/clean/Collider')
        clean_col.CreatePointsAttr(pts)
        clean_col.CreateFaceVertexCountsAttr(counts)
        clean_col.CreateFaceVertexIndicesAttr(idx)
        clean_col.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        gstage.GetRootLayer().Save()
    elif not geom_usdc.exists():
        raise FileNotFoundError(f'Missing {geom_usdc} and source {coke_dir}')

    stage, root = new_stage(PROPS_DIR / 'can_slim.usda', 'CanSlim')
    root.GetPrim().SetDocumentation(
        'Real 250 mL Coca-Cola Original slim aluminum can: diameter 52.5 mm, rim height 133.0 mm '
        '(3D stay-on-tab 135.6 mm, ~35 g sim-stabilized). Origin: bottom centre. '
        'Variants: deform = clean (default) | dented_squeeze | crushed_axial | crushed_kink | crushed_side.'
    )
    rigid_root(stage, root, 0.035, com_z=0.0665)
    pm = physics_material(stage, '/CanSlim/Looks/CanPhysics', 1.0, 0.85)
    lacquer_mat = textured_material(
        stage, '/CanSlim/Looks', 'Lacquer', f'./textures/{tex_name}',
        roughness=0.16, metallic=0.05, use_alpha=False, ior=1.52, clearcoat=0.65, clearcoat_roughness=0.08,
    )
    alu_mat = textured_material(
        stage, '/CanSlim/Looks', 'Aluminum', f'./textures/{tex_name}',
        roughness=0.24, metallic=0.72, use_alpha=False,
    )

    vs_def = root.GetPrim().GetVariantSets().AddVariantSet('deform')
    for mode in deform_modes:
        vs_def.AddVariant(mode)
        vs_def.SetVariantSelection(mode)
        with vs_def.GetVariantEditContext():
            body = UsdGeom.Mesh.Define(stage, '/CanSlim/Body')
            body.GetPrim().GetReferences().AddReference('./meshes/can_slim_geom.usdc', f'/Geom/{mode}/Lacquer')
            bind(body.GetPrim(), lacquer_mat)

            ends = UsdGeom.Mesh.Define(stage, '/CanSlim/AluminumEnds')
            ends.GetPrim().GetReferences().AddReference('./meshes/can_slim_geom.usdc', f'/Geom/{mode}/Aluminum')
            bind(ends.GetPrim(), alu_mat)

            col = UsdGeom.Mesh.Define(stage, '/CanSlim/Collider')
            col.GetPrim().GetReferences().AddReference('./meshes/can_slim_geom.usdc', f'/Geom/{mode}/Collider')
            UsdGeom.Imageable(col).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(col.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr('convexHull')
            bind(col.GetPrim(), pm, 'physics')

    vs_def.SetVariantSelection('clean')
    stage.GetRootLayer().Save()


def textured_material(stage: Usd.Stage, scope: str, name: str, tex_rel: str,
                      roughness: float = 0.45, metallic: float = 0.0,
                      use_alpha: bool = False, ior: float | None = None,
                      clearcoat: float | None = None, clearcoat_roughness: float = 0.08) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, f'{scope}/{name}')
    st_r = UsdShade.Shader.Define(stage, f'{scope}/{name}/St')
    st_r.CreateIdAttr('UsdPrimvarReader_float2')
    st_r.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')

    tex = UsdShade.Shader.Define(stage, f'{scope}/{name}/Tex')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(tex_rel)
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('clamp')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), 'result')
    tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)

    surf = UsdShade.Shader.Define(stage, f'{scope}/{name}/Surface')
    surf.CreateIdAttr('UsdPreviewSurface')
    surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    surf.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    if ior is not None:
        surf.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(ior)
    if clearcoat is not None:
        surf.CreateInput('clearcoat', Sdf.ValueTypeNames.Float).Set(clearcoat)
        surf.CreateInput('clearcoatRoughness', Sdf.ValueTypeNames.Float).Set(clearcoat_roughness)
    if use_alpha:
        tex.CreateOutput('a', Sdf.ValueTypeNames.Float)
        surf.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), 'a')
        surf.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')
    return mat


def parse_obj_mesh(obj_path: Path):
    verts, vts, vns = [], [], []
    fvi, fti, fni = [], [], []
    with obj_path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('v '):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('vt '):
                p = line.split()
                vts.append((float(p[1]), float(p[2])))
            elif line.startswith('vn '):
                p = line.split()
                vns.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('f '):
                toks = line.split()[1:]
                tri_list = [(toks[0], toks[i], toks[i + 1]) for i in range(1, len(toks) - 1)]
                for tri in tri_list:
                    for tok in tri:
                        sp = tok.split('/')
                        fvi.append(int(sp[0]) - 1)
                        fti.append(int(sp[1]) - 1 if len(sp) > 1 and sp[1] else 0)
                        fni.append(int(sp[2]) - 1 if len(sp) > 2 and sp[2] else 0)
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(vts, dtype=np.float32),
        np.asarray(vns, dtype=np.float32) if vns else None,
        np.asarray(fvi, dtype=np.int32),
        np.asarray(fti, dtype=np.int32),
        np.asarray(fni, dtype=np.int32) if vns else None,
    )


def write_usd_submesh(stage: Usd.Stage, path: str, verts: np.ndarray, vts: np.ndarray,
                      vns: np.ndarray | None, fvi: np.ndarray, fti: np.ndarray,
                      fni: np.ndarray | None, face_mask: np.ndarray | None) -> UsdGeom.Mesh:
    fvi_tri = fvi.reshape(-1, 3)
    fti_tri = fti.reshape(-1, 3)
    fni_tri = fni.reshape(-1, 3) if fni is not None else None
    if face_mask is not None:
        fvi_tri = fvi_tri[face_mask]
        fti_tri = fti_tri[face_mask]
        if fni_tri is not None:
            fni_tri = fni_tri[face_mask]

    used_v, remapped_fvi = np.unique(fvi_tri.ravel(), return_inverse=True)
    sub_verts = np.ascontiguousarray(verts[used_v], dtype=np.float32)
    used_vt, remapped_fti = np.unique(fti_tri.ravel(), return_inverse=True)
    sub_vts = np.ascontiguousarray(vts[used_vt], dtype=np.float32)
    counts = np.full(len(fvi_tri), 3, dtype=np.int32)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(sub_verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(remapped_fvi.astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(sub_vts))
    st.SetIndices(Vt.IntArray.FromNumpy(remapped_fti.astype(np.int32)))

    if vns is not None and fni_tri is not None and len(fni_tri) > 0:
        fv_normals = np.ascontiguousarray(vns[fni_tri.ravel()], dtype=np.float32)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(fv_normals))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    return mesh


def build_pokemon_pet_collider(n_seg: int = 30):
    """Compact watertight 5-gon prism + dome + cap + overcap collider (52.8 x 170 mm)."""
    r_circum = 0.0264
    profile = [
        (0.0, r_circum * 0.86, 0.25),
        (0.006, r_circum, 1.0),
        (0.095, r_circum, 1.0),
        (0.110, 0.0215, 0.2),
        (0.1205, 0.0148, 0.0),
        (0.1455, 0.0150, 0.0),
        (0.1508, 0.0115, 0.0),
        (0.1700, 0.0115, 0.0),
    ]
    pts, counts, idx = [], [], []
    sector = 2.0 * math.pi / 5.0
    for z, r_base, w_pent in profile:
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            u = ((ang % sector) / sector) - 0.5
            p_ratio = 0.914 + 0.086 * ((2.0 * abs(u)) ** 2.4)
            r = r_base * (1.0 - w_pent * (1.0 - p_ratio))
            pts.append(Gf.Vec3f(r * math.cos(ang), r * math.sin(ang), z))
    rings = len(profile)
    for i in range(rings - 1):
        for k in range(n_seg):
            a, b = i * n_seg + k, i * n_seg + (k + 1) % n_seg
            counts.append(4)
            idx += [a, b, b + n_seg, a + n_seg]
    bottom = len(pts)
    pts.append(Gf.Vec3f(0.0, 0.0, profile[0][0]))
    top = len(pts)
    pts.append(Gf.Vec3f(0.0, 0.0, profile[-1][0]))
    for k in range(n_seg):
        counts.append(3)
        idx += [bottom, (k + 1) % n_seg, k]
        base = (rings - 1) * n_seg
        counts.append(3)
        idx += [top, base + k, base + (k + 1) % n_seg]
    return pts, counts, idx


def revolve(profile: list[tuple[float, float]], n: int = 48):
    pts, counts, idx = [], [], []
    for r, z in profile:
        for k in range(n):
            a = 2.0 * math.pi * k / n
            pts.append(Gf.Vec3f(r * math.cos(a), r * math.sin(a), z))
    rings = len(profile)
    for i in range(rings - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            counts.append(4)
            idx += [a, b, b + n, a + n]
    bottom = len(pts)
    pts.append(Gf.Vec3f(0.0, 0.0, profile[0][1]))
    top = len(pts)
    pts.append(Gf.Vec3f(0.0, 0.0, profile[-1][1]))
    for k in range(n):
        counts.append(3)
        idx += [bottom, (k + 1) % n, k]
        base = (rings - 1) * n
        counts.append(3)
        idx += [top, base + k, base + (k + 1) % n]
    return pts, counts, idx


def build_pet():
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
    geom_usdc = MESHES_DIR / 'pet_bottle_geom.usdc'

    variants_src = [
        ('pokemon_labeled', 'real_pokemon_soda_labeled', 'pet_pokemon_labeled.png'),
        ('pokemon_clear', 'real_pokemon_soda_clear', 'pet_pokemon_clear.png'),
    ]
    if all((LEGS_ASSETS_DIR / src_dir / 'model_clean.obj').exists() for _, src_dir, _ in variants_src):
        geom_usdc.unlink(missing_ok=True)
        gstage = Usd.Stage.CreateNew(str(geom_usdc))
        UsdGeom.SetStageMetersPerUnit(gstage, 1.0)
        UsdGeom.SetStageUpAxis(gstage, UsdGeom.Tokens.z)
        groot = UsdGeom.Scope.Define(gstage, '/Geom')
        gstage.SetDefaultPrim(groot.GetPrim())

        for vkey, src_dir, tex_name in variants_src:
            src_folder = LEGS_ASSETS_DIR / src_dir
            im_rgba = Image.open(src_folder / 'texture.png').convert('RGBA')
            im_1k = im_rgba.resize((1024, 1024), Image.Resampling.LANCZOS)
            im_1k.save(TEXTURES_DIR / tex_name, format='PNG', optimize=True)
            alpha_np = np.asarray(im_rgba)[:, :, 3]
            ah, aw = alpha_np.shape

            verts, vts, vns, fvi, fti, fni = parse_obj_mesh(src_folder / 'model_clean.obj')
            # Classify each triangle by sampling texel alpha at its 3 UV corners + centroid
            tri_uv = vts[fti.reshape(-1, 3)]  # (F, 3, 2)
            cen_uv = tri_uv.mean(axis=1, keepdims=True)
            samp_uv = np.concatenate([tri_uv, cen_uv], axis=1)  # (F, 4, 2)
            px = np.clip(np.round(samp_uv[:, :, 0] * (aw - 1)).astype(np.int32), 0, aw - 1)
            py = np.clip(np.round((1.0 - samp_uv[:, :, 1]) * (ah - 1)).astype(np.int32), 0, ah - 1)
            min_alpha = alpha_np[py, px].min(axis=1)
            opaque_mask = min_alpha >= 250

            UsdGeom.Scope.Define(gstage, f'/Geom/{vkey}')
            write_usd_submesh(gstage, f'/Geom/{vkey}/Opaque', verts, vts, vns, fvi, fti, fni, opaque_mask)
            write_usd_submesh(gstage, f'/Geom/{vkey}/Translucent', verts, vts, vns, fvi, fti, fni, ~opaque_mask)

        # Clean watertight outer collider silhouette (5-gon 52.8 mm body + dome + 30 mm cap + 23 mm overcap, H = 170 mm)
        col_pts, col_counts, col_idx = build_pokemon_pet_collider()
        col_mesh = UsdGeom.Mesh.Define(gstage, '/Geom/Collider')
        col_mesh.CreatePointsAttr(col_pts)
        col_mesh.CreateFaceVertexCountsAttr(col_counts)
        col_mesh.CreateFaceVertexIndicesAttr(col_idx)
        col_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        gstage.GetRootLayer().Save()
    elif not geom_usdc.exists():
        raise FileNotFoundError(f'Missing {geom_usdc} and source {LEGS_ASSETS_DIR}/real_pokemon_soda_*')

    stage, root = new_stage(PROPS_DIR / 'pet_bottle.usda', 'PetBottle')
    root.GetPrim().SetDocumentation(
        'Real 220 mL Pokemon Soda 5-sided PET bottle: body circumdia 52.8 mm, height 170 mm, cap dia 30 mm, '
        'overcap dia 23 mm (35 g). Variants: bottleType = pokemon_labeled (default) | pokemon_clear.'
    )
    rigid_root(stage, root, 0.035, com_z=0.078)
    pm = physics_material(stage, '/PetBottle/Looks/PetPhysics', 1.0, 0.85)

    collider = UsdGeom.Mesh.Define(stage, '/PetBottle/Collider')
    collider.GetPrim().GetReferences().AddReference('./meshes/pet_bottle_geom.usdc', '/Geom/Collider')
    UsdGeom.Imageable(collider).CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr('convexDecomposition')
    bind(collider.GetPrim(), pm, 'physics')

    vs = root.GetPrim().GetVariantSets().AddVariantSet('bottleType')
    for vkey, _, tex_name in variants_src:
        vs.AddVariant(vkey)
        vs.SetVariantSelection(vkey)
        with vs.GetVariantEditContext():
            op_mat = textured_material(stage, '/PetBottle/Looks', 'OpaqueMat', f'./textures/{tex_name}',
                                       roughness=0.22, metallic=0.0, use_alpha=False)
            tr_mat = textured_material(stage, '/PetBottle/Looks', 'TranslucentMat', f'./textures/{tex_name}',
                                       roughness=0.16, metallic=0.0, use_alpha=True, ior=1.52)
            op_mesh = UsdGeom.Mesh.Define(stage, '/PetBottle/Body')
            op_mesh.GetPrim().GetReferences().AddReference('./meshes/pet_bottle_geom.usdc', f'/Geom/{vkey}/Opaque')
            bind(op_mesh.GetPrim(), op_mat)

            tr_mesh = UsdGeom.Mesh.Define(stage, '/PetBottle/TranslucentShell')
            tr_mesh.GetPrim().GetReferences().AddReference('./meshes/pet_bottle_geom.usdc', f'/Geom/{vkey}/Translucent')
            bind(tr_mesh.GetPrim(), tr_mat)

    vs.SetVariantSelection('pokemon_labeled')
    stage.GetRootLayer().Save()


def build_paper():
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
    geom_usdc = MESHES_DIR / 'paper_pack_geom.usdc'
    deform_modes = ('clean', 'dented_squeeze', 'crushed_axial', 'crushed_kink', 'crushed_side')
    pack_variants = [
        ('choco_emong', 'real_choco_emong_pack', 'paper_choco_emong.jpg'),
        ('matcha_emong', 'real_matcha_emong_pack', 'paper_matcha_emong.jpg'),
    ]

    if all((LEGS_ASSETS_DIR / src_dir / 'model_clean.obj').exists() for _, src_dir, _ in pack_variants):
        for _, src_dir, tex_name in pack_variants:
            im_rgb = Image.open(LEGS_ASSETS_DIR / src_dir / 'texture.png').convert('RGB')
            im_1k = im_rgb.resize((1024, 1024), Image.Resampling.LANCZOS)
            im_1k.save(TEXTURES_DIR / tex_name, format='JPEG', quality=95, subsampling=0)

        geom_usdc.unlink(missing_ok=True)
        gstage = Usd.Stage.CreateNew(str(geom_usdc))
        UsdGeom.SetStageMetersPerUnit(gstage, 1.0)
        UsdGeom.SetStageUpAxis(gstage, UsdGeom.Tokens.z)
        groot = UsdGeom.Scope.Define(gstage, '/Geom')
        gstage.SetDefaultPrim(groot.GetPrim())

        choco_dir = LEGS_ASSETS_DIR / 'real_choco_emong_pack'
        for mode in deform_modes:
            obj_p = choco_dir / f'model_{mode}.obj'
            if not obj_p.exists():
                obj_p = choco_dir / 'model_clean.obj'
            verts, vts, vns, fvi, fti, fni = parse_obj_mesh(obj_p)
            write_usd_submesh(gstage, f'/Geom/{mode}', verts, vts, vns, fvi, fti, fni, None)
        gstage.GetRootLayer().Save()
    elif not geom_usdc.exists():
        raise FileNotFoundError(f'Missing {geom_usdc} and source {LEGS_ASSETS_DIR}/real_*_emong_pack')

    stage, root = new_stage(PROPS_DIR / 'paper_pack.usda', 'PaperPack')
    root.GetPrim().SetDocumentation(
        'Real 190 mL Tetra Brik paper carton (Choco/Matcha Emong): 37 (X) x 50 (Y) x 118 (Z) mm (~35 g sim-stabilized). '
        'Origin: bottom centre. Variants: packType = choco_emong (default) | matcha_emong; '
        'deform = clean (default) | dented_squeeze | crushed_axial | crushed_kink | crushed_side.'
    )
    rigid_root(stage, root, 0.035, com_z=0.059)
    pm = physics_material(stage, '/PaperPack/Looks/PaperPhysics', 1.0, 0.85)

    vs_pack = root.GetPrim().GetVariantSets().AddVariantSet('packType')
    for pkey, _, tex_name in pack_variants:
        vs_pack.AddVariant(pkey)
        vs_pack.SetVariantSelection(pkey)
        with vs_pack.GetVariantEditContext():
            textured_material(stage, '/PaperPack/Looks', 'Paper', f'./textures/{tex_name}',
                              roughness=0.62, metallic=0.0, use_alpha=False)
    vs_pack.SetVariantSelection('choco_emong')

    carton_mat = UsdShade.Material.Get(stage, '/PaperPack/Looks/Paper')
    vs_def = root.GetPrim().GetVariantSets().AddVariantSet('deform')
    for mode in deform_modes:
        vs_def.AddVariant(mode)
        vs_def.SetVariantSelection(mode)
        with vs_def.GetVariantEditContext():
            body = UsdGeom.Mesh.Define(stage, '/PaperPack/Body')
            body.GetPrim().GetReferences().AddReference('./meshes/paper_pack_geom.usdc', f'/Geom/{mode}')
            bind(body.GetPrim(), carton_mat)
            UsdPhysics.CollisionAPI.Apply(body.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(body.GetPrim()).CreateApproximationAttr('convexHull')
            bind(body.GetPrim(), pm, 'physics')
    vs_def.SetVariantSelection('clean')

    stage.GetRootLayer().Save()


def build_obstacle():
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
    obj_up = MESHES_DIR / 'obstacle_box.obj'
    obj_flat = MESHES_DIR / 'obstacle_box_flat.obj'
    tex_jpg = TEXTURES_DIR / 'obstacle_box.jpg'
    geom_usdc = MESHES_DIR / 'obstacle_box_geom.usdc'

    if obj_up.exists() and tex_jpg.exists():
        geom_usdc.unlink(missing_ok=True)
        gstage = Usd.Stage.CreateNew(str(geom_usdc))
        UsdGeom.SetStageMetersPerUnit(gstage, 1.0)
        UsdGeom.SetStageUpAxis(gstage, UsdGeom.Tokens.z)
        groot = UsdGeom.Scope.Define(gstage, '/Geom')
        gstage.SetDefaultPrim(groot.GetPrim())

        for vname, op in (('upright', obj_up), ('flat', obj_flat if obj_flat.exists() else obj_up)):
            verts, vts, vns, fvi, fti, fni = parse_obj_mesh(op)
            write_usd_submesh(gstage, f'/Geom/{vname}', verts, vts, vns, fvi, fti, fni, None)
        gstage.GetRootLayer().Save()
    elif not (geom_usdc.exists() and tex_jpg.exists()):
        import build_real_obstacle_box
        build_real_obstacle_box.main()
        geom_usdc.unlink(missing_ok=True)
        gstage = Usd.Stage.CreateNew(str(geom_usdc))
        UsdGeom.SetStageMetersPerUnit(gstage, 1.0)
        UsdGeom.SetStageUpAxis(gstage, UsdGeom.Tokens.z)
        groot = UsdGeom.Scope.Define(gstage, '/Geom')
        gstage.SetDefaultPrim(groot.GetPrim())
        for vname, op in (('upright', obj_up), ('flat', obj_flat if obj_flat.exists() else obj_up)):
            verts, vts, vns, fvi, fti, fni = parse_obj_mesh(op)
            write_usd_submesh(gstage, f'/Geom/{vname}', verts, vts, vns, fvi, fti, fni, None)
        gstage.GetRootLayer().Save()

    stage, root = new_stage(PROPS_DIR / 'obstacle_box.usda', 'ObstacleBox')
    root.GetPrim().SetDocumentation(
        'Real Bambu Lab 1kg cardboard box dynamic navigation obstacle: 70 (X) x 205 (Y) x 205 (Z) mm upright '
        '(or 205 x 205 x 70 mm flat via pose variant), ~0.18 kg rigid body. Origin: bottom centre.'
    )
    rigid_root(stage, root, 0.18, com_z=0.1025)
    pm = physics_material(stage, '/ObstacleBox/Looks/BoxPhysics', 0.70, 0.60)
    card_mat = textured_material(
        stage, '/ObstacleBox/Looks', 'Cardboard', './textures/obstacle_box.jpg',
        roughness=0.82, metallic=0.0, use_alpha=False,
    )

    vs_pose = root.GetPrim().GetVariantSets().AddVariantSet('pose')
    for vname, col_sz, col_cz in (
        ('upright', (0.070, 0.205, 0.205), 0.1025),
        ('flat',    (0.205, 0.205, 0.070), 0.0350),
    ):
        vs_pose.AddVariant(vname)
        vs_pose.SetVariantSelection(vname)
        with vs_pose.GetVariantEditContext():
            vis = UsdGeom.Mesh.Define(stage, '/ObstacleBox/Visual')
            vis.GetPrim().GetReferences().AddReference('./meshes/obstacle_box_geom.usdc', f'/Geom/{vname}')
            bind(vis.GetPrim(), card_mat)

            # Exact primitive box collider for fast, crisp PhysX contact & 2D LiDAR (`/scan` at z=0.142 m) raycasts
            col = UsdGeom.Cube.Define(stage, '/ObstacleBox/Collider')
            col.CreateSizeAttr(1.0)
            col.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, col_cz))
            col.AddScaleOp().Set(Gf.Vec3f(*col_sz))
            col.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(col.GetPrim())
            bind(col.GetPrim(), pm, 'physics')

    vs_pose.SetVariantSelection('upright')
    stage.GetRootLayer().Save()


def build_tag():
    stage, root = new_stage(PROPS_DIR / 'apriltag_60mm.usda', 'AprilTag60mm')
    root.GetPrim().SetDocumentation('tag36h11, 48 mm black square, 60 mm with white border. Face = +X.')
    vs = root.GetPrim().GetVariantSets().AddVariantSet('tagId')
    for tid in (21, 22, 23, 30, 31, 32):
        vs.AddVariant(f'id{tid}')
        vs.SetVariantSelection(f'id{tid}')
        with vs.GetVariantEditContext():
            tag_quad(stage, '/AprilTag60mm/Tag', (0.0, 0.0, 0.0), '+X', tex_path(tid))
    vs.SetVariantSelection('id21')
    stage.GetRootLayer().Save()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', default=None,
                    help='Comma-separated targets to build (stand,bin,can,pet,paper,obstacle,tag,extra_scans). Default: core props')
    ap.add_argument('--skip-can', action='store_true',
                    help='Skip rebuilding can_slim.usda')
    ap.add_argument('--extra-scans', action='store_true',
                    help='Also build 36 optional external scan USDs into sim/models/props/extra_scans/')
    args = ap.parse_args()

    builders = [
        ('stand', build_stand),
        ('bin', build_bin),
        ('can', build_can),
        ('pet', build_pet),
        ('paper', build_paper),
        ('obstacle', build_obstacle),
        ('tag', build_tag),
    ]
    selected = {s.strip() for s in args.only.split(',') if s.strip()} if args.only else {k for k, _ in builders}
    if args.skip_can:
        selected.discard('can')

    PROPS_DIR.mkdir(parents=True, exist_ok=True)
    for key, fn in builders:
        if key not in selected:
            continue
        fn()
        print(f'[props] built {fn.__name__}')

    if args.extra_scans or 'extra_scans' in selected:
        import build_extra_scans_usd
        build_extra_scans_usd.main([])


if __name__ == '__main__':
    main()
