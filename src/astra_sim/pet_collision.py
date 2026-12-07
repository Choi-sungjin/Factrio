from __future__ import annotations

import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

try:
    from pxr import PhysxSchema
except ImportError:
    PhysxSchema = None

_N = 48
_TOL = 1e-5
_DZ_MIN = 1e-6
_PROFILE = (
    (0.0300, 0.0), (0.0325, 0.006), (0.0325, 0.140), (0.0220, 0.160),
    (0.0140, 0.175), (0.0140, 0.192), (0.0150, 0.192), (0.0150, 0.210),
)


def _expected_topology() -> tuple[list[int], list[int]]:
    r = len(_PROFILE)
    counts = [4] * ((r - 1) * _N) + [3] * (2 * _N)
    idx = [v for i in range(r - 1) for k in range(_N) for v in (i * _N + k, i * _N + (k + 1) % _N, i * _N + (k + 1) % _N + _N, i * _N + k + _N)]
    for k in range(_N):
        idx.extend((r * _N, (k + 1) % _N, k, r * _N + 1, (r - 1) * _N + k, (r - 1) * _N + (k + 1) % _N))
    return counts, idx


_EXPECTED_COUNTS, _EXPECTED_INDICES = _expected_topology()


def _is_authentic_pet(prim: Usd.Prim) -> bool:
    for spec in prim.GetPrimStack():
        if spec.path == Sdf.Path('/PetBottle'):
            path = (spec.layer.realPath or spec.layer.identifier).replace('\\', '/').lower()
            if path == 'sim/models/props/pet_bottle.usda' or path.endswith('/sim/models/props/pet_bottle.usda'):
                return True
    return False


def _extract_frusta(body_prim: Usd.Prim) -> list[tuple[list[Gf.Vec3f], list[Gf.Vec3f]]] | None:
    mesh = UsdGeom.Mesh(body_prim)
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices or len(points) != len(_PROFILE) * _N + 2:
        return None
    if list(counts) != _EXPECTED_COUNTS or list(indices) != _EXPECTED_INDICES:
        return None

    rings = [[Gf.Vec3f(p) for p in points[i * _N : (i + 1) * _N]] for i in range(len(_PROFILE))]
    for (r, z), ring in zip(_PROFILE, rings):
        for k, p in enumerate(ring):
            a = 2.0 * math.pi * k / _N
            if abs(float(p[0]) - r * math.cos(a)) > _TOL or abs(float(p[1]) - r * math.sin(a)) > _TOL or abs(float(p[2]) - z) > _TOL:
                return None

    for cap_pt, cap_z in ((points[-2], _PROFILE[0][1]), (points[-1], _PROFILE[-1][1])):
        if abs(float(cap_pt[0])) > _TOL or abs(float(cap_pt[1])) > _TOL or abs(float(cap_pt[2]) - cap_z) > _TOL:
            return None

    return [(rings[i], rings[i + 1]) for i in range(len(rings) - 1) if float(rings[i + 1][0][2]) - float(rings[i][0][2]) > _DZ_MIN] or None


def _build_frustum_mesh(stage: Usd.Stage, path: str, pts_a: list[Gf.Vec3f], pts_b: list[Gf.Vec3f]) -> UsdGeom.Mesh:
    n = len(pts_a)
    pts = pts_a + pts_b
    idx = [v for k in range(n) for kn in ((k + 1) % n,) for v in (k, kn, n + kn, n + k)]
    idx.extend(range(n - 1, -1, -1))
    idx.extend(range(n, 2 * n))

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4] * n + [n, n])
    mesh.CreateFaceVertexIndicesAttr(idx)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo = Gf.Vec3f(*(min(float(p[c]) for p in pts) for c in range(3)))
    hi = Gf.Vec3f(*(max(float(p[c]) for p in pts) for c in range(3)))
    mesh.CreateExtentAttr([lo, hi])
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return mesh


def apply_pet_profile_collision(stage: Usd.Stage) -> int:
    candidates: list[tuple[Usd.Prim, Usd.Prim, list[tuple[list[Gf.Vec3f], list[Gf.Vec3f]]]]] = []
    for prim in stage.Traverse():
        if prim.IsInstanceProxy() or not _is_authentic_pet(prim):
            continue
        body_prim, cap_prim = prim.GetChild('Body'), prim.GetChild('CapLook')
        if not (body_prim.IsValid() and body_prim.IsA(UsdGeom.Mesh) and cap_prim.IsValid() and cap_prim.IsA(UsdGeom.Cylinder)):
            continue
        if not body_prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(body_prim).GetCollisionEnabledAttr().Get() is False:
            continue
        if prim.GetChild('PetCollision').IsValid() or body_prim.GetChild('PetCollision').IsValid():
            continue
        frusta = _extract_frusta(body_prim)
        if not frusta:
            print(f'[astra] pet_collision: unrecognized Body profile on {body_prim.GetPath()}; keeping original collision', flush=True)
            continue
        candidates.append((prim, body_prim, frusta))

    patched = 0
    for pet_prim, body_prim, frusta in candidates:
        if pet_prim.IsInstance():
            pet_prim.SetInstanceable(False)
        col_path = f'{pet_prim.GetPath()}/PetCollision'
        col_xf = UsdGeom.Xform.Define(stage, col_path)
        col_xf.CreatePurposeAttr(UsdGeom.Tokens.guide)
        col_xf.CreateVisibilityAttr(UsdGeom.Tokens.invisible)

        phys_mat, _ = UsdShade.MaterialBindingAPI(body_prim).ComputeBoundMaterial(materialPurpose='physics')
        has_mat = bool(phys_mat and phys_mat.GetPrim().IsValid())
        if has_mat:
            UsdShade.MaterialBindingAPI.Apply(col_xf.GetPrim()).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

        for idx, (pts_a, pts_b) in enumerate(frusta):
            fp = _build_frustum_mesh(stage, f'{col_path}/Frustum_{idx}', pts_a, pts_b).GetPrim()
            UsdPhysics.CollisionAPI.Apply(fp).CreateCollisionEnabledAttr().Set(True)
            UsdPhysics.MeshCollisionAPI.Apply(fp).CreateApproximationAttr().Set('convexHull')
            if PhysxSchema is not None and hasattr(PhysxSchema, 'PhysxConvexHullCollisionAPI'):
                PhysxSchema.PhysxConvexHullCollisionAPI.Apply(fp).CreateHullVertexLimitAttr().Set(2 * _N)
            if has_mat:
                UsdShade.MaterialBindingAPI.Apply(fp).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, 'physics')

        UsdPhysics.CollisionAPI.Apply(body_prim).CreateCollisionEnabledAttr().Set(False)
        patched += 1

    return patched
