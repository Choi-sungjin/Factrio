#!/usr/bin/env python3
"""Build optional external 3D-scanned trash USD props in sim/models/props/extra_scans/.

Converts the 36 external open-source / AI-Hub 3D scans (HOPE, YCB, AI-Hub 71924 KR scans)
from logs/opensource_trash_assets/manifest.json into standalone OpenUSD props isolated from
the core classroom real props:
  - sim/models/props/extra_scans/<name>.usda
  - sim/models/props/extra_scans/meshes/<name>_geom.usdc
  - sim/models/props/extra_scans/textures/<name>.jpg
  - sim/models/props/extra_scans/catalog.json

Ultra-dense photogrammetry meshes (>12k triangles) are automatically simplified to ~10k triangles
with UV-seam border preservation (pyfqmr) so Isaac Sim loads all 36 assets fast and cleanly.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pyfqmr
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIM_DIR.parent
EXTRA_DIR = SIM_DIR / 'models' / 'props' / 'extra_scans'
MESHES_DIR = EXTRA_DIR / 'meshes'
TEXTURES_DIR = EXTRA_DIR / 'textures'
MANIFEST_PATH = REPO_DIR / 'logs' / 'opensource_trash_assets' / 'manifest.json'


def pascal_name(snake: str) -> str:
    s = ''.join(part.capitalize() for part in snake.replace('-', '_').split('_') if part)
    return ('Prop' + s) if (not s or s[0].isdigit()) else s


def parse_obj_fast(obj_path: Path):
    verts, vts = [], []
    fvi, fti = [], []
    with obj_path.open('r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('vt '):
                p = line.split()
                vts.append((float(p[1]), float(p[2])))
            elif line.startswith('f '):
                toks = line.split()[1:]
                for i in range(1, len(toks) - 1):
                    for tok in (toks[0], toks[i], toks[i + 1]):
                        sp = tok.split('/')
                        fvi.append(int(sp[0]) - 1)
                        fti.append(int(sp[1]) - 1 if len(sp) > 1 and sp[1] else 0)
    v_arr = np.asarray(verts, dtype=np.float64)
    vt_arr = np.asarray(vts, dtype=np.float64) if vts else np.zeros((1, 2), dtype=np.float64)
    fvi_arr = np.asarray(fvi, dtype=np.int32).reshape(-1, 3)
    fti_arr = np.asarray(fti, dtype=np.int32).reshape(-1, 3)
    return v_arr, vt_arr, fvi_arr, fti_arr


def weld_and_simplify_uv(v_arr: np.ndarray, vt_arr: np.ndarray,
                         fvi_arr: np.ndarray, fti_arr: np.ndarray,
                         target_faces: int = 10000):
    """Welds duplicate triangle-soup corners and simplifies >12k-tri scans while preserving UV seams."""
    c_pos = v_arr[fvi_arr.ravel()]
    c_uv = vt_arr[np.clip(fti_arr.ravel(), 0, len(vt_arr) - 1)]

    # Quantized key welds unindexed duplicate triangle soup vertices cleanly
    q_key = np.column_stack([np.round(c_pos * 1e5), np.round(c_uv * 1e4)])
    _, first_idx, inv = np.unique(q_key, axis=0, return_index=True, return_inverse=True)
    P = c_pos[first_idx]
    UV = c_uv[first_idx]
    F = inv.reshape(-1, 3).astype(np.int32)
    non_deg = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = F[non_deg]

    if len(F) > int(target_faces * 1.25):
        n_u = len(P)
        rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
        cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
        _, labels = connected_components(
            coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_u, n_u)),
            directed=False,
        )
        simp = pyfqmr.Simplify()
        simp.setMesh(P, F)
        simp.simplify_mesh(
            target_count=target_faces, aggressiveness=7.0, max_iterations=140,
            preserve_border=True, verbose=False,
        )
        V_out, F_out, _ = simp.getMesh()
        non_deg2 = (F_out[:, 0] != F_out[:, 1]) & (F_out[:, 1] != F_out[:, 2]) & (F_out[:, 0] != F_out[:, 2])
        F_out = F_out[non_deg2]

        orig_cent = (P[F[:, 0]] + P[F[:, 1]] + P[F[:, 2]]) / 3.0
        orig_isl = labels[F[:, 0]]
        out_cent = (V_out[F_out[:, 0]] + V_out[F_out[:, 1]] + V_out[F_out[:, 2]]) / 3.0
        _, nearest_f = cKDTree(orig_cent).query(out_cent, k=1, workers=-1)
        tri_isl = orig_isl[nearest_f]

        P_key = np.column_stack([P, labels.astype(np.float64) * 10.0])
        tree = cKDTree(P_key)
        flat_vi = F_out.ravel()
        flat_isl = np.repeat(tri_isl, 3).astype(np.float64) * 10.0
        q_pts = np.column_stack([V_out[flat_vi], flat_isl])
        dists, nn = tree.query(q_pts, k=3, workers=-1)
        same = np.abs(P_key[nn, 3] - flat_isl[:, None]) < 1.0
        w = np.where(same, 1.0 / np.maximum(dists, 1e-9), 0.0)
        w_sum = w.sum(axis=1, keepdims=True)
        fallback = (w_sum[:, 0] <= 1e-12)
        if np.any(fallback):
            w[fallback, 0] = 1.0
            w_sum[fallback, 0] = 1.0
        w /= w_sum
        corner_uv = (w[:, :, None] * UV[nn]).sum(axis=1)

        # Weld 3D positions for compact USD points array
        _, v_first, v_inv = np.unique(np.round(V_out * 1e5), axis=0, return_index=True, return_inverse=True)
        pts_f32 = np.ascontiguousarray(V_out[v_first], dtype=np.float32)
        fvi_out = v_inv[F_out]
        uv_uniq, uv_inv = np.unique(np.round(corner_uv, 5), axis=0, return_inverse=True)
        vts_f32 = np.ascontiguousarray(uv_uniq, dtype=np.float32)
        fti_out = uv_inv.astype(np.int32)
    else:
        _, v_first, v_inv = np.unique(np.round(P * 1e5), axis=0, return_index=True, return_inverse=True)
        pts_f32 = np.ascontiguousarray(P[v_first], dtype=np.float32)
        fvi_out = v_inv[F]
        corner_uv = UV[F.ravel()]
        uv_uniq, uv_inv = np.unique(np.round(corner_uv, 5), axis=0, return_inverse=True)
        vts_f32 = np.ascontiguousarray(uv_uniq, dtype=np.float32)
        fti_out = uv_inv.astype(np.int32)

    # Shift Z so bottom sits exactly at z = 0.0
    pts_f32[:, 2] -= float(pts_f32[:, 2].min())

    # Compute smooth vertex-averaged normals per face corner (with crease split at 42 deg)
    p0 = pts_f32[fvi_out[:, 0]]
    p1 = pts_f32[fvi_out[:, 1]]
    p2 = pts_f32[fvi_out[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = fn / np.maximum(fn_len, 1e-12)

    v_sum = np.zeros_like(pts_f32)
    np.add.at(v_sum, fvi_out[:, 0], fn)
    np.add.at(v_sum, fvi_out[:, 1], fn)
    np.add.at(v_sum, fvi_out[:, 2], fn)
    v_norm = v_sum / np.maximum(np.linalg.norm(v_sum, axis=1, keepdims=True), 1e-12)

    cos_thr = math.cos(math.radians(42.0))
    fv_n = np.empty((len(fvi_out), 3, 3), dtype=np.float32)
    for c in range(3):
        vn_c = v_norm[fvi_out[:, c]]
        dot = (vn_c * fn_unit).sum(axis=1)
        fv_n[:, c, :] = np.where(dot[:, None] >= cos_thr, vn_c, fn_unit)

    return pts_f32, vts_f32, fvi_out.ravel().astype(np.int32), fti_out, fv_n.reshape(-1, 3)


def write_mesh_prim(stage: Usd.Stage, path: str, pts: np.ndarray, vts: np.ndarray,
                    fvi: np.ndarray, fti: np.ndarray, fv_normals: np.ndarray) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(fvi) // 3, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(fvi))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(vts))
    st.SetIndices(Vt.IntArray.FromNumpy(fti))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(fv_normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    return mesh


def build_proxy_collider(stage: Usd.Stage, path: str, pts: np.ndarray, cls_name: str):
    """Lightweight closed convex collider matching the scan's exact bounding box / cylinder."""
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    cx, cy = float(0.5 * (mn[0] + mx[0])), float(0.5 * (mn[1] + mx[1]))
    rx, ry = float(0.5 * (mx[0] - mn[0])), float(0.5 * (mx[1] - mn[1]))
    z0, z1 = float(max(0.0, mn[2])), float(mx[2])

    if cls_name == 'paper_pack':
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 0.5 * (z0 + z1)))
        cube.AddScaleOp().Set(Gf.Vec3f(max(0.01, 2.0 * rx), max(0.01, 2.0 * ry), max(0.01, z1 - z0)))
        return cube

    # 24-sided elliptical prism for cans & bottles (prevents analytical cylinder precession)
    n = 24
    c_pts, counts, idx = [], [], []
    for z in (z0, z1):
        for k in range(n):
            a = 2.0 * math.pi * k / n
            c_pts.append(Gf.Vec3f(cx + rx * math.cos(a), cy + ry * math.sin(a), z))
    for k in range(n):
        a, b = k, (k + 1) % n
        counts.append(4)
        idx += [a, b, b + n, a + n]
    bot_i = len(c_pts)
    c_pts.append(Gf.Vec3f(cx, cy, z0))
    top_i = len(c_pts)
    c_pts.append(Gf.Vec3f(cx, cy, z1))
    for k in range(n):
        counts.append(3)
        idx += [bot_i, (k + 1) % n, k]
        counts.append(3)
        idx += [top_i, n + k, n + (k + 1) % n]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(c_pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return m


def build_single_extra_scan(cls_name: str, entry: dict, target_faces: int = 10000) -> dict:
    vname = entry['name']
    root_name = pascal_name(vname)
    geom_usdc = MESHES_DIR / f'{vname}_geom.usdc'
    usda_path = EXTRA_DIR / f'{vname}.usda'
    tex_name = f'{vname}.jpg'
    tex_out = TEXTURES_DIR / tex_name

    src_tex = Path(entry['texture_path'])
    if src_tex.exists():
        im = Image.open(src_tex).convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
        im.save(tex_out, format='JPEG', quality=92, subsampling=0)

    mode_sources = [
        ('clean', Path(entry['meshes']['clean'])),
        ('crushed', Path(entry['meshes'].get('crushed_axial', entry['meshes']['clean']))),
    ]

    bounds_clean = None
    if all(p.exists() for _, p in mode_sources):
        geom_usdc.unlink(missing_ok=True)
        gstage = Usd.Stage.CreateNew(str(geom_usdc))
        UsdGeom.SetStageMetersPerUnit(gstage, 1.0)
        UsdGeom.SetStageUpAxis(gstage, UsdGeom.Tokens.z)
        groot = UsdGeom.Scope.Define(gstage, '/Geom')
        gstage.SetDefaultPrim(groot.GetPrim())

        for mkey, obj_p in mode_sources:
            v_arr, vt_arr, fvi_arr, fti_arr = parse_obj_fast(obj_p)
            pts, vts, fvi, fti, fvn = weld_and_simplify_uv(v_arr, vt_arr, fvi_arr, fti_arr, target_faces=target_faces)
            UsdGeom.Scope.Define(gstage, f'/Geom/{mkey}')
            write_mesh_prim(gstage, f'/Geom/{mkey}/Visual', pts, vts, fvi, fti, fvn)
            build_proxy_collider(gstage, f'/Geom/{mkey}/Collider', pts, cls_name)
            if mkey == 'clean':
                bounds_clean = (pts.min(axis=0), pts.max(axis=0))
        gstage.GetRootLayer().Save()
    elif geom_usdc.exists():
        gst = Usd.Stage.Open(str(geom_usdc))
        vis = UsdGeom.Mesh.Get(gst, '/Geom/clean/Visual')
        pts = np.asarray(vis.GetPointsAttr().Get(), dtype=np.float32)
        bounds_clean = (pts.min(axis=0), pts.max(axis=0))
    else:
        raise FileNotFoundError(f'Missing source OBJ and {geom_usdc} for {vname}')

    mn, mx = bounds_clean
    height_m = round(float(mx[2] - mn[2]), 4)
    rx_m = round(float(0.5 * (mx[0] - mn[0])), 4)
    ry_m = round(float(0.5 * (mx[1] - mn[1])), 4)
    minor_w_m = round(float(min(mx[0] - mn[0], mx[1] - mn[1])), 4)
    mass_kg = max(0.025, round(float(entry.get('mass_kg', 0.030)), 4))

    usda_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(usda_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f'/{root_name}')
    stage.SetDefaultPrim(root.GetPrim())
    Usd.ModelAPI(root.GetPrim()).SetKind(Kind.Tokens.component)
    root.GetPrim().SetDocumentation(
        f"External 3D scan '{vname}' ({cls_name}, source={entry.get('source', 'scan')}): "
        f"height={height_m*1000:.1f} mm, minor_width={minor_w_m*1000:.1f} mm. Variants: deform = clean | crushed."
    )
    root.GetPrim().CreateAttribute('factrio:trashClass', Sdf.ValueTypeNames.String).Set(cls_name)

    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(mass_kg)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, round(0.5 * height_m, 4)))
    root.GetPrim().CreateAttribute('physxRigidBody:linearDamping', Sdf.ValueTypeNames.Float).Set(0.4)
    root.GetPrim().CreateAttribute('physxRigidBody:angularDamping', Sdf.ValueTypeNames.Float).Set(1.5)
    root.GetPrim().CreateAttribute('physxRigidBody:maxDepenetrationVelocity', Sdf.ValueTypeNames.Float).Set(0.5)
    root.GetPrim().CreateAttribute('physxRigidBody:solverPositionIterationCount', Sdf.ValueTypeNames.Int).Set(16)
    root.GetPrim().CreateAttribute('physxRigidBody:solverVelocityIterationCount', Sdf.ValueTypeNames.Int).Set(4)
    root.GetPrim().CreateAttribute('physxRigidBody:enableCCD', Sdf.ValueTypeNames.Bool).Set(True)

    pm = UsdShade.Material.Define(stage, f'/{root_name}/Looks/PhysicsMat')
    pm_api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    pm_api.CreateStaticFrictionAttr(1.0)
    pm_api.CreateDynamicFrictionAttr(0.85)
    pm_api.CreateRestitutionAttr(0.0)

    shine = float(entry.get('shininess', 0.45))
    rough = round(max(0.18, min(0.85, 1.0 - 0.75 * shine)), 3)
    metallic = 0.25 if cls_name == 'can' else 0.0

    mat = UsdShade.Material.Define(stage, f'/{root_name}/Looks/SurfaceMat')
    st_r = UsdShade.Shader.Define(stage, f'/{root_name}/Looks/SurfaceMat/St')
    st_r.CreateIdAttr('UsdPrimvarReader_float2')
    st_r.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex = UsdShade.Shader.Define(stage, f'/{root_name}/Looks/SurfaceMat/Tex')
    tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(f'./textures/{tex_name}')
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('clamp')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), 'result')
    tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    surf = UsdShade.Shader.Define(stage, f'/{root_name}/Looks/SurfaceMat/Surface')
    surf.CreateIdAttr('UsdPreviewSurface')
    surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
    surf.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')

    vs = root.GetPrim().GetVariantSets().AddVariantSet('deform')
    for mkey, _ in mode_sources:
        vs.AddVariant(mkey)
        vs.SetVariantSelection(mkey)
        with vs.GetVariantEditContext():
            body = UsdGeom.Mesh.Define(stage, f'/{root_name}/Body')
            body.GetPrim().GetReferences().AddReference(f'./meshes/{vname}_geom.usdc', f'/Geom/{mkey}/Visual')
            UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(mat)

            col_type = 'Cube' if cls_name == 'paper_pack' else 'Mesh'
            col_prim = stage.DefinePrim(f'/{root_name}/Collider', col_type)
            col_prim.GetReferences().AddReference(f'./meshes/{vname}_geom.usdc', f'/Geom/{mkey}/Collider')
            UsdGeom.Imageable(col_prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(col_prim)
            if col_type == 'Mesh':
                UsdPhysics.MeshCollisionAPI.Apply(col_prim).CreateApproximationAttr('convexHull')
            UsdShade.MaterialBindingAPI.Apply(col_prim).Bind(pm, UsdShade.Tokens.weakerThanDescendants, 'physics')

    vs.SetVariantSelection('clean')
    stage.GetRootLayer().Save()

    return {
        'name': vname,
        'class': cls_name,
        'source': entry.get('source', 'scan'),
        'usda': f'extra_scans/{vname}.usda',
        'height_m': height_m,
        'fallen_z_m': rx_m,
        'radius_m': max(rx_m, ry_m),
        'minor_width_m': minor_w_m,
        'mass_kg': mass_kg,
        'deform_modes': ['clean', 'crushed'],
    }


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, default=MANIFEST_PATH)
    ap.add_argument('--target-faces', type=int, default=10000,
                    help='Max triangle count after UV-preserving quadric simplification (default: 10000)')
    args = ap.parse_args(argv)

    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)

    catalog_path = EXTRA_DIR / 'catalog.json'
    if not args.manifest.exists():
        if catalog_path.exists():
            print(f'[extra_scans] manifest missing; keeping prebuilt {catalog_path}')
            return
        raise FileNotFoundError(f'Missing {args.manifest}')

    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    catalog: dict[str, list[dict]] = {'can': [], 'pet_bottle': [], 'paper_pack': []}
    seen = set()

    for cls_name in ('can', 'pet_bottle', 'paper_pack'):
        for entry in manifest.get(cls_name, []):
            vname = entry['name']
            if vname.startswith('real_') or vname in seen:
                continue
            seen.add(vname)
            meta = build_single_extra_scan(cls_name, entry, target_faces=args.target_faces)
            catalog[cls_name].append(meta)
            print(f"[extra_scans] built {cls_name:10s} -> {meta['usda']} (H={meta['height_m']*1000:.0f}mm)")

    catalog_path.write_text(json.dumps(catalog, indent=2), encoding='utf-8')
    total = sum(len(v) for v in catalog.values())
    print(f'[extra_scans] DONE: {total} external scan USDs written to {EXTRA_DIR}')


if __name__ == '__main__':
    main()
