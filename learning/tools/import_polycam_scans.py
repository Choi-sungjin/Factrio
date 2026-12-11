#!/usr/bin/env python3
"""Imports Polycam / Scaniverse 3DGS Arena `.ply` and Real Trash Prop `.glb`/`.obj` (even `.glb.txt`!) into LEGS.

Features:
  - Auto-detects binary `glTF` magic header even if KakaoTalk/browser appended `.txt` (`*.glb.txt`).
  - Removes stray floating background/table scraps via spatial DBSCAN/proximity component filtering.
  - Uses 3D Minimum-Volume Oriented Bounding Box (`trimesh.bounds.oriented_bounds`) so props scanned
    lying down or at any diagonal angle are automatically aligned dead-straight to Z-up meters!
  - Generates all 5 thin-shell states (`clean`, `dented_squeeze`, `crushed_axial`, `crushed_kink`, `crushed_side`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.crumple_physics import (
    deform_thin_shell,
    subdivide_coarse_mesh_uv,
    write_obj_with_crease_normals,
)
from learning.synth.fetch_opensource_trash_assets import (
    ALL_DEFORM_MODES,
    parse_obj_preserve_uv,
    simplify_uv_preserving,
)


def _clean_and_obb_orient_z_up(
    verts: np.ndarray,
    face_lines: List[str],
    target_h_m: float,
    max_w_m: float = 0.058,
    flip_z: bool = False,
) -> tuple[np.ndarray, List[str]]:
    """1) Strips disconnected background/desk scraps using spatial proximity clustering,
       2) Rotates arbitrary diagonal scan axes to exact Z-up via 3D Minimum-Volume OBB,
       3) Scales to exact `target_h_m` height (clamping minor grasp width <= `max_w_m`).
    """
    # Build triangle vertex indices (0-based)
    f_v = np.array(
        [[int(t.split("/")[0]) - 1 for t in fl.split()[1:4]] for fl in face_lines],
        dtype=np.int32,
    )
    tri_cents = (verts[f_v[:, 0]] + verts[f_v[:, 1]] + verts[f_v[:, 2]]) / 3.0

    # Spatial proximity graph across triangle centroids (bridges UV-split seams < 2.5% of bbox diag!)
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    eps = max(1e-5, 0.022 * diag)
    pairs = cKDTree(tri_cents).query_pairs(r=eps, output_type="ndarray")
    if len(pairs) > 0:
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        n_t = len(f_v)
        n_comp, labels = connected_components(
            coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_t, n_t)),
            directed=False,
        )
        counts = np.bincount(labels)
        main_cid = int(np.argmax(counts))
        keep_mask = labels == main_cid
        if int(keep_mask.sum()) >= 100 and int(keep_mask.sum()) < len(face_lines):
            face_lines = [fl for fl, kp in zip(face_lines, keep_mask) if kp]
            f_v = f_v[keep_mask]

    used_v = np.unique(f_v.ravel())
    v_used = verts[used_v]

    # Trim extreme 0.3% outlier corner whiskers before fitting OBB so thin scan burrs don't skew axes!
    med = np.median(v_used, axis=0)
    rad = np.linalg.norm(v_used - med, axis=1)
    core = v_used[rad <= np.percentile(rad, 99.5)]

    # 3D Minimum-Volume Oriented Bounding Box (`to_origin` maps mesh into orthogonal OBB frame!)
    to_obb, extents = trimesh.bounds.oriented_bounds(core)
    rot_obb = to_obb[:3, :3].copy()
    if np.linalg.det(rot_obb) < 0:
        rot_obb[0, :] *= -1.0  # Keep strictly proper right-handed rotation (`det = +1`)!

    v_rot = (verts @ rot_obb.T) + to_obb[:3, 3]
    v_core_rot = v_rot[used_v]

    # Sort OBB axes so smallest extent -> X (minor grasp width), middle -> Y, largest -> Z (height)!
    spans = np.percentile(v_core_rot, 99.5, axis=0) - np.percentile(v_core_rot, 0.5, axis=0)
    order = np.argsort(spans)  # [min_ax, mid_ax, max_ax]
    perm = np.zeros((3, 3), dtype=np.float64)
    perm[0, order[0]] = 1.0
    perm[1, order[1]] = 1.0
    perm[2, order[2]] = 1.0
    if np.linalg.det(perm) < 0:
        perm[0, :] *= -1.0

    v_aligned = v_rot @ perm.T
    if flip_z:
        v_aligned = np.column_stack([-v_aligned[:, 0], v_aligned[:, 1], -v_aligned[:, 2]])

    # Clamp outlier burrs (0.2%..99.8%) softly and scale to exact real-world `target_h_m`!
    v_u = v_aligned[used_v]
    lo = np.percentile(v_u, 0.2, axis=0)
    hi = np.percentile(v_u, 99.8, axis=0)
    v_aligned = np.clip(v_aligned, lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo))
    v_u = v_aligned[used_v]

    mid = 0.5 * (v_u.max(axis=0) + v_u.min(axis=0))
    v_aligned -= mid
    v_u = v_aligned[used_v]
    cur_h = max(1e-6, float(v_u[:, 2].max() - v_u[:, 2].min()))
    v_aligned *= target_h_m / cur_h

    v_u = v_aligned[used_v]
    xy_spans = v_u[:, :2].max(axis=0) - v_u[:, :2].min(axis=0)
    min_w = float(min(xy_spans))
    if min_w > max_w_m:
        s = max_w_m / min_w
        v_aligned[:, 0] *= s
        v_aligned[:, 1] *= s

    v_u = v_aligned[used_v]
    v_aligned[:, 2] -= float(v_u[:, 2].min())
    return v_aligned, face_lines


def import_polycam_prop(
    cls_name: str,
    src_mesh_path: Path,
    out_root: Path,
    custom_name: Optional[str] = None,
    target_h_m: Optional[float] = None,
    flip_z: bool = False,
    seed_base: int = 900,
) -> Dict:
    """Converts a Polycam / Scaniverse `.glb` (or `.glb.txt` / `.obj`) scan into 5 Z-up meter-scale variants!"""
    clean_stem = src_mesh_path.name.replace(".glb.txt", "").replace(".glb", "").replace(" ", "_")
    name = custom_name or f"real_scan_{cls_name}_{clean_stem}"
    sub = out_root / name
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True, exist_ok=True)
    dst_tex = sub / "texture.png"
    tmp_obj = sub / "raw_polycam.obj"

    head = src_mesh_path.read_bytes()[:4]
    if head == b"glTF":
        scene_or_mesh = trimesh.load(src_mesh_path, file_type="glb", force="mesh")
    else:
        scene_or_mesh = trimesh.load(str(src_mesh_path), force="mesh")

    obj_text = trimesh.exchange.obj.export_obj(scene_or_mesh, include_texture=True, include_normals=False)
    tmp_obj.write_text(obj_text, encoding="utf-8")

    vis = getattr(scene_or_mesh, "visual", None)
    img_saved = False
    if vis is not None and getattr(vis, "material", None) is not None:
        pil_im = getattr(vis.material, "baseColorTexture", None) or getattr(vis.material, "image", None)
        if pil_im is not None:
            rgb = np.asarray(pil_im.convert("RGB"))
            # Keep crisp 2048x2048 texture for real classroom prop scans!
            res = 2048 if max(rgb.shape[:2]) >= 1500 else 1024
            cv2.imwrite(str(dst_tex), cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (res, res), interpolation=cv2.INTER_AREA))
            img_saved = True

    if not img_saved:
        for ext in (".png", ".jpg", ".jpeg"):
            cand = src_mesh_path.with_suffix(ext)
            if cand.exists():
                cv2.imwrite(str(dst_tex), cv2.resize(cv2.imread(str(cand)), (1024, 1024)))
                img_saved = True
                break
    if not img_saved:
        cv2.imwrite(str(dst_tex), np.full((512, 512, 3), 220, dtype=np.uint8))

    v_raw, vts, faces = parse_obj_preserve_uv(tmp_obj)
    tmp_obj.unlink(missing_ok=True)
    v_raw, vts, faces = simplify_uv_preserving(v_raw, vts, faces, target_faces=45000)

    default_h = {"can": 0.128, "pet_bottle": 0.195, "paper_pack": 0.115}.get(cls_name, 0.125)
    h_use = float(target_h_m) if target_h_m is not None else default_h

    v_norm, faces = _clean_and_obb_orient_z_up(v_raw, faces, target_h_m=h_use, max_w_m=0.056, flip_z=flip_z)
    xy_sp = v_norm[:, :2].max(axis=0) - v_norm[:, :2].min(axis=0)
    minor_w = float(min(xy_sp))

    v_dense, vt_dense, f_dense = subdivide_coarse_mesh_uv(v_norm, vts, faces, max_edge_m=0.0050, max_faces=38000)
    paths: Dict[str, str] = {}
    for idx, mode in enumerate(ALL_DEFORM_MODES):
        if mode == "clean":
            p = sub / "model_clean.obj"
            write_obj_with_crease_normals(p, v_norm, vts, faces, crease_deg=52.0)
        else:
            vd = deform_thin_shell(v_dense, mode, cls_name=cls_name, seed=seed_base + idx * 17)
            p = sub / f"model_{mode}.obj"
            write_obj_with_crease_normals(p, vd, vt_dense, f_dense, crease_deg=24.0)
        paths[mode] = str(p)

    shine = {"can": 0.80, "pet_bottle": 0.78, "paper_pack": 0.22}.get(cls_name, 0.5)
    return {
        "name": name,
        "source": "User_Real_Classroom_Scan",
        "meshes": paths,
        "texture_path": str(dst_tex),
        "height_m": h_use,
        "minor_width_m": minor_w,
        "rgba": [1.0, 1.0, 1.0, 1.0],
        "specular": shine,
        "shininess": shine,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Polycam/Scaniverse 3DGS arena .ply and trash prop .glb scans")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "learning/configs/recycling_legs_config.yaml")
    parser.add_argument("--arena-ply", type=Path, default=None, help="3DGS .ply of physical arena")
    parser.add_argument(
        "--prop",
        action="append",
        default=[],
        help="Format `<class>:<path>[:<name>[:<height_m>[:flip]]]`, e.g. `paper_pack:/path/scan.glb.txt:real_matcha_emong:0.112`",
    )
    args = parser.parse_args()

    cfg_path: Path = args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if args.arena_ply is not None:
        dst_ply = REPO_ROOT / "logs/polycam_scans" / args.arena_ply.name
        dst_ply.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.arena_ply.expanduser(), dst_ply)
        cfg["camera"]["gsplat_ply_path"] = str(dst_ply.relative_to(REPO_ROOT))
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[OK] Registered 3DGS arena `.ply` -> {cfg['camera']['gsplat_ply_path']}")

    if args.prop:
        out_root = REPO_ROOT / "logs/opensource_trash_assets"
        manifest_p = out_root / "manifest.json"
        manifest: Dict[str, List[Dict]] = json.loads(manifest_p.read_text(encoding="utf-8"))
        for idx, spec in enumerate(args.prop):
            parts = spec.split(":")
            cls_name = parts[0].strip()
            src_p = Path(parts[1]).expanduser().resolve()
            c_name = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
            h_m = float(parts[3]) if len(parts) >= 4 and parts[3].strip() else None
            flip_z = (len(parts) >= 5 and "flip" in parts[4].lower())

            entry = import_polycam_prop(
                cls_name, src_p, out_root, custom_name=c_name, target_h_m=h_m, flip_z=flip_z, seed_base=900 + idx * 50
            )
            # Remove any old entry with same name, then prepend 3x weight so VLA prioritizes real props!
            manifest[cls_name] = [e for e in manifest[cls_name] if e["name"] != entry["name"]]
            for _ in range(3):
                manifest[cls_name].insert(0, entry)
            print(
                f"[OK] Imported `{entry['name']}` -> `{cls_name}` "
                f"(height={entry['height_m']*1000:.0f}mm, width={entry['minor_width_m']*1000:.0f}mm, 5 states)"
            )
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
