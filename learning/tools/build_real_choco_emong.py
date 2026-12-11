#!/usr/bin/env python3
"""Builds a 100% Watertight 6-Face Photographic 3D Model of Real `남양 초코에몽 (190mL)`.

Measured Physical Dimensions (matched identically with `real_matcha_emong_pack`):
  - Height (`dz` / `height_m`)      : 11.8 cm = 0.118 m
  - Width  (`dy`, front/back width) :  5.0 cm = 0.050 m
  - Depth  (`dx` / `minor_width_m`) :  3.7 cm = 0.037 m

Perspective-rectifies all 6 12MP real photos in `/home/jje5976/Downloads/assets/choco_pack`:
  - Front  (`+X`, 50x118mm): `20261203_142923.jpg` (초콜릿 조각 + 190mL 앞면)
  - Back   (`-X`, 50x118mm): `20261203_142915.jpg` (영양정보 표 뒷면)
  - Left   (`+Y`, 37x118mm): `20261203_142928.jpg` (FSC + 원재료명 + Doraemon/HACCP 측면)
  - Right  (`-Y`, 37x118mm): `20261203_142919.jpg` (Tetra Pak 원형 로고 + 바코드 8801069171067 측면)
  - Top    (`+Z`, 50x37mm) : `20261203_142937.jpg` (윗면 빨대 구멍 + 소비기한 `2027.01.30 천안`)
  - Bottom (`-Z`, 50x37mm) : `20261203_142941.jpg` (아랫면 Tetra Brik Aseptic 접합부)

Generates all 5 `aseptic_brick_carton` physical states (`clean` + 4 thin-shell crumple modes)
and registers `real_choco_emong_pack` alongside `real_matcha_emong_pack` in `manifest.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Dict

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.crumple_physics import (
    crease_angle_for_profile,
    deform_thin_shell,
    write_obj_with_crease_normals,
)
from learning.synth.fetch_opensource_trash_assets import ALL_DEFORM_MODES
from learning.tools.build_real_matcha_emong import build_watertight_beveled_carton, warp_quad

DEPTH_DX_M = 0.037   # 세로(측면 두께): 3.7 cm
WIDTH_DY_M = 0.050   # 가로(정면 폭)  : 5.0 cm
HEIGHT_DZ_M = 0.118  # 높이          : 11.8 cm


def main() -> None:
    src_dir = Path("/home/jje5976/Downloads/assets/choco_pack")
    out_root = REPO_ROOT / "logs/opensource_trash_assets"
    sub = out_root / "real_choco_emong_pack"
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True, exist_ok=True)

    im_back = cv2.imread(str(src_dir / "20261203_142915.jpg"), cv2.IMREAD_COLOR)
    im_right = cv2.imread(str(src_dir / "20261203_142919.jpg"), cv2.IMREAD_COLOR)
    im_front = cv2.imread(str(src_dir / "20261203_142923.jpg"), cv2.IMREAD_COLOR)
    im_left = cv2.imread(str(src_dir / "20261203_142928.jpg"), cv2.IMREAD_COLOR)
    im_top = cv2.imread(str(src_dir / "20261203_142937.jpg"), cv2.IMREAD_COLOR)
    im_bot = cv2.imread(str(src_dir / "20261203_142941.jpg"), cv2.IMREAD_COLOR)
    for name, arr in [
        ("142915", im_back),
        ("142919", im_right),
        ("142923", im_front),
        ("142928", im_left),
        ("142937", im_top),
        ("142941", im_bot),
    ]:
        if arr is None:
            raise FileNotFoundError(f"Missing photo 20261203_{name}.jpg in {src_dir}")

    # 1. Perspective-rectify all 6 12MP faces to exact physical aspect ratios (zero desk/background bleed!)
    # Front (+X, 50 x 118 mm): chocolate chunks + 190 mL (170 kcal)
    patch_front = warp_quad(im_front, [(918, 1662), (1725, 1648), (1764, 3392), (1062, 3405)], 640, 1510)
    # Back (-X, 50 x 118 mm): nutrition facts table
    patch_back = warp_quad(im_back, [(1112, 1742), (1792, 1756), (1735, 3308), (1130, 3322)], 640, 1510)
    # Left (+Y, 37 x 118 mm, x: +hx -> -hx): FSC + ingredients + Doraemon/HACCP (straw hole on +X left)
    patch_left = warp_quad(im_left, [(902, 1682), (1548, 1666), (1554, 3472), (1055, 3478)], 474, 1510)
    # Right (-Y, 37 x 118 mm, x: -hx -> +hx): Tetra Pak circle + barcode (straw hole on +X right)
    patch_right = warp_quad(im_right, [(992, 1712), (1592, 1696), (1686, 3440), (1182, 3448)], 474, 1510)
    # Top (+Z, 50 x 37 mm): u=(-Y -> +Y) reads `2027.01.30 천안` left-to-right; top row=-X Back, bottom row=+X Front straw hole
    patch_top = warp_quad(im_top, [(1756, 1988), (1822, 2862), (1192, 2906), (1135, 2022)], 960, 710)
    # Bottom (-Z, 50 x 37 mm): Tetra Brik Aseptic folded bottom
    patch_bottom = warp_quad(im_bot, [(1616, 1358), (1676, 2406), (978, 2456), (898, 1425)], 960, 710)

    # Gently harmonize overhead top-shot exposure with front brown header band
    front_top_band = patch_front[:180, :, :]
    target_luma = float(cv2.cvtColor(front_top_band, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
    lab_top = cv2.cvtColor(patch_top, cv2.COLOR_BGR2LAB).astype(np.float32)
    cur_l = max(1.0, float(lab_top[:, :, 0].mean()))
    lab_top[:, :, 0] = np.clip(lab_top[:, :, 0] * (0.45 + 0.55 * (target_luma / cur_l)), 0, 255)
    patch_top = cv2.cvtColor(lab_top.astype(np.uint8), cv2.COLOR_Lab2BGR)

    # 2. Build 100% watertight beveled 3D mesh (`37mm x 50mm x 118mm`) & pack `2048x2048` UV atlas
    v_norm, vts, faces, uv_boxes = build_watertight_beveled_carton(
        dx=DEPTH_DX_M, dy=WIDTH_DY_M, dz=HEIGHT_DZ_M
    )

    atlas_size = 2048
    atlas = np.full((atlas_size, atlas_size, 3), (48, 68, 108), dtype=np.uint8)  # Choco brown bleed margin

    face_imgs = {
        "front": patch_front,
        "back": patch_back,
        "left": patch_left,
        "right": patch_right,
        "top": patch_top,
        "bottom": patch_bottom,
    }
    pad_bleed = 8
    for fname, p_img in face_imgs.items():
        u0, v0, u1, v1 = uv_boxes[fname]
        c0 = int(round(u0 * atlas_size))
        c1 = int(round(u1 * atlas_size))
        r0 = int(round((1.0 - v1) * atlas_size))
        r1 = int(round((1.0 - v0) * atlas_size))
        resized = cv2.resize(p_img, (c1 - c0, r1 - r0), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(resized, pad_bleed, pad_bleed, pad_bleed, pad_bleed, cv2.BORDER_REPLICATE)
        atlas[
            max(0, r0 - pad_bleed) : min(atlas_size, r1 + pad_bleed),
            max(0, c0 - pad_bleed) : min(atlas_size, c1 + pad_bleed),
        ] = padded

    tex_path = sub / "texture.png"
    cv2.imwrite(str(tex_path), atlas)

    # 3. Generate all 5 physical states (`clean` + 4 `aseptic_brick_carton` thin-shell crumple modes)
    paths: Dict[str, str] = {}
    for idx, mode in enumerate(ALL_DEFORM_MODES):
        if mode == "clean":
            p = sub / "model_clean.obj"
            write_obj_with_crease_normals(p, v_norm, vts, faces, crease_deg=34.0)
        else:
            vd = deform_thin_shell(
                v_norm,
                mode=mode,
                cls_name="paper_pack",
                seed=1429 + idx * 23,
                variant_name="real_choco_emong_pack",
            )
            p = sub / f"model_{mode}.obj"
            write_obj_with_crease_normals(
                p, vd, vts, faces, crease_deg=crease_angle_for_profile("aseptic_brick_carton", mode)
            )
        paths[mode] = str(p)

    # 4. Clear any stale CoACD cache for Matcha & Choco Emong so physics verifier uses exact 37x50x118mm hulls
    for d in (sub, out_root / "real_matcha_emong_pack"):
        if d.exists():
            for cache_d in d.glob("*_coacd"):
                shutil.rmtree(cache_d, ignore_errors=True)

    # 5. Update `manifest.json` (3x weight alongside `real_matcha_emong_pack`)
    manifest_p = out_root / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    entry = {
        "name": "real_choco_emong_pack",
        "source": "User_6Face_Photo_12MP",
        "material_profile": "aseptic_brick_carton",
        "meshes": paths,
        "texture_path": str(tex_path),
        "height_m": HEIGHT_DZ_M,
        "minor_width_m": DEPTH_DX_M,
        "mass_kg": 0.009,
        "friction": 0.50,
        "restitution": 0.08,
        "contact_stiffness_npm": 18000.0,
        "contact_damping_nspm": 220.0,
        "rgba": [1.0, 1.0, 1.0, 1.0],
        "specular": 0.22,
        "shininess": 0.22,
    }
    manifest["paper_pack"] = [e for e in manifest["paper_pack"] if e["name"] != "real_choco_emong_pack"]
    for _ in range(3):
        manifest["paper_pack"].insert(0, entry)
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[OK] Built 100% watertight 6-sided `real_choco_emong_pack` "
        f"({DEPTH_DX_M*100:.1f}x{WIDTH_DY_M*100:.1f}x{HEIGHT_DZ_M*100:.1f} cm, {len(faces)} tris, 2048x2048 atlas)!"
    )


if __name__ == "__main__":
    main()
