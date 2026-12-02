#!/usr/bin/env python3
"""Build Project 3 mission props USD assets in sim/models/props/.

Based on official project3_isaac_assets/tools/build_usd.py with real-hardware updates:
  - recycle_bin.usda : ALL 3 bins ('can', 'pet', 'paper') are White PLA (matching physical 3D-printed bins),
                       distinguished by inner back-wall AprilTag 36h11 IDs 30 (can), 31 (pet), 32 (paper).
                       Outside 196(X, depth) x 246(Y, width) x 160(Z) mm, 3 mm wall, 25 mm front lip on +X,
                       tag centered at z = 100 mm.
  - item_stand.usda  : 205 x 205 x 70 mm stand, front (+X) AprilTag 36h11 variants id21, id22, id23, none (z = 35 mm).
  - can_slim.usda    : dia 53 x 134 mm (~11 g)
  - pet_bottle.usda  : body dia 65 mm, neck dia 28 mm, height 210 mm (~15 g, convexDecomposition collision)
  - paper_pack.usda  : 55 x 55 x 95 mm (~10 g)
  - obstacle_box.usda: 300 x 200 x 200 mm (~0.3 kg)
  - apriltag_60mm.usda: standalone 60 mm tag36h11 (48 mm black square + white border)
"""
from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

SIM_DIR = Path(__file__).resolve().parents[1]
PROPS_DIR = SIM_DIR / 'models' / 'props'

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
        'White PLA sorting bin: outside 196 (X, depth) x 246 (Y, width) mm, walls/floor 3 mm, back/side walls 160 mm, '
        'front lip 25 mm on +X. Origin: bottom centre. Inner back-wall tag36h11 (30=can, 31=pet, 32=paper) at z = 100 mm.'
    )
    pm = physics_material(stage, '/RecycleBin/Looks/BinPhysics', 0.55, 0.45)
    white_mat = material(stage, '/RecycleBin/Looks', 'WhitePLA', COLORS['white_pla'], roughness=0.45)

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
            tag_quad(stage, '/RecycleBin/Tag', (-D / 2.0 + T + 0.0005, 0.0, 0.100), '+X', tex_path(BIN_TAG[kind]))
    vs.SetVariantSelection('can')
    stage.GetRootLayer().Save()


def build_can():
    stage, root = new_stage(PROPS_DIR / 'can_slim.usda', 'CanSlim')
    root.GetPrim().SetDocumentation('Empty slim can: diameter 53 mm, height 134 mm (~35 g sim-stabilized). Origin: bottom centre.')
    rigid_root(stage, root, 0.035, com_z=0.067)
    pm = physics_material(stage, '/CanSlim/Looks/CanPhysics', 1.0, 0.85)
    # Use a 36-sided closed revolved mesh + convexHull collider instead of analytical UsdGeom.Cylinder
    # to eliminate PhysX analytical cylinder rim-spin precession while keeping exact 53x134 mm geometry.
    pts, counts, idx = revolve([(0.0255, 0.0), (0.0265, 0.004), (0.0265, 0.130), (0.0255, 0.134)], n=36)
    body = UsdGeom.Mesh.Define(stage, '/CanSlim/Body')
    body.CreatePointsAttr(pts)
    body.CreateFaceVertexCountsAttr(counts)
    body.CreateFaceVertexIndicesAttr(idx)
    body.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    bind(body.GetPrim(), material(stage, '/CanSlim/Looks', 'Aluminium', COLORS['can'], roughness=0.30, metallic=0.80))
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(body.GetPrim()).CreateApproximationAttr('convexHull')
    bind(body.GetPrim(), pm, 'physics')
    stage.GetRootLayer().Save()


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
    stage, root = new_stage(PROPS_DIR / 'pet_bottle.usda', 'PetBottle')
    root.GetPrim().SetDocumentation('Empty 500 mL PET bottle: body dia 65 mm, height 210 mm, neck dia 28 mm (~40 g sim-stabilized).')
    rigid_root(stage, root, 0.040, com_z=0.090)
    pm = physics_material(stage, '/PetBottle/Looks/PetPhysics', 1.0, 0.85)
    profile = [
        (0.0300, 0.0), (0.0325, 0.006), (0.0325, 0.140), (0.0220, 0.160),
        (0.0140, 0.175), (0.0140, 0.192), (0.0150, 0.192), (0.0150, 0.210),
    ]
    pts, counts, idx = revolve(profile)
    mesh = UsdGeom.Mesh.Define(stage, '/PetBottle/Body')
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(idx)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    bind(mesh.GetPrim(), material(stage, '/PetBottle/Looks', 'Plastic', COLORS['pet'], opacity=0.55, roughness=0.15))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexDecomposition')
    bind(mesh.GetPrim(), pm, 'physics')

    cap = UsdGeom.Cylinder.Define(stage, '/PetBottle/CapLook')
    cap.CreateRadiusAttr(0.0152)
    cap.CreateHeightAttr(0.017)
    cap.CreateAxisAttr('Z')
    cap.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.2015))
    bind(cap.GetPrim(), material(stage, '/PetBottle/Looks', 'Cap', COLORS['pet_cap'], roughness=0.4))
    stage.GetRootLayer().Save()


def build_paper():
    stage, root = new_stage(PROPS_DIR / 'paper_pack.usda', 'PaperPack')
    root.GetPrim().SetDocumentation('Empty 200 mL paper carton: 55 x 55 x 95 mm (~35 g sim-stabilized). Origin: bottom centre.')
    rigid_root(stage, root, 0.035, com_z=0.0475)
    pm = physics_material(stage, '/PaperPack/Looks/PaperPhysics', 1.0, 0.85)
    body = box(stage, '/PaperPack/Body', (0.0, 0.0, 0.0475), (0.055, 0.055, 0.095),
               material(stage, '/PaperPack/Looks', 'Paper', COLORS['paper'], roughness=0.80))
    bind(body.GetPrim(), pm, 'physics')
    box(stage, '/PaperPack/Band', (0.0, 0.0, 0.060), (0.0556, 0.0556, 0.020),
        material(stage, '/PaperPack/Looks', 'Band', COLORS['paper_band'], roughness=0.75), collide=False)
    stage.GetRootLayer().Save()


def build_obstacle():
    stage, root = new_stage(PROPS_DIR / 'obstacle_box.usda', 'ObstacleBox')
    root.GetPrim().SetDocumentation('Obstacle box 300 x 200 x 200 mm, ~0.3 kg, rigid body. Origin: bottom centre.')
    rigid_root(stage, root, 0.30, com_z=0.100)
    pm = physics_material(stage, '/ObstacleBox/Looks/BoxPhysics', 0.65, 0.55)
    body = box(stage, '/ObstacleBox/Body', (0.0, 0.0, 0.100), (0.300, 0.200, 0.200),
               material(stage, '/ObstacleBox/Looks', 'Cardboard', COLORS['obstacle'], roughness=0.90))
    bind(body.GetPrim(), pm, 'physics')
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
    PROPS_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (build_stand, build_bin, build_can, build_pet, build_paper, build_obstacle, build_tag):
        fn()
        print(f'[props] built {fn.__name__}')


if __name__ == '__main__':
    main()
