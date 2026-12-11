#!/usr/bin/env python3
"""Builds a 6-Face Photographic 3D Obstacle Model (`205 x 205 x 70 mm`) for Dynamic Nav Blocking.

Source (`/home/jje5976/Downloads/assets/box_obstacle`):
  - Reference Front (`+X`, 205 x 205 mm): `20261203_085705 (1).jpg` (Bambu Lab logo at top-left)
  - Turning box rightward (`+X -> -Y -> -X -> +Y` in view):
      1) `-Y` Right-turn 1st (`70 x 205 mm`): `20261203_085713 (1).jpg` (QR code + 3D Printing Filament)
      2) `-X` Back 2nd      (`205 x 205 mm`): `20261203_085717 (1).jpg` (SKU barcode + white top seal edge)
      3) `+Y` Right-turn 3rd (`70 x 205 mm`): `20261203_085721 (1).jpg` (Manufacturer / RoHS / ECO FRIENDLY)
  - Top    (`+Z`, 205 x 70 mm): `20261203_085726 (1).jpg` (Bambu Lab PLA Basic white seal + QC PASS 47)
  - Bottom (`-Z`, 205 x 70 mm): `20261203_085732 (1).jpg` (H-glued cardboard base)

NOTE: This asset is a DYNAMIC NAVIGATION OBSTACLE (appears/disappears to test robot stop/replan/detour),
NOT a pickable trash item — it is intentionally NOT added to `logs/opensource_trash_assets/manifest.json`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SIM_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.crumple_physics import write_obj_with_crease_normals
from learning.tools.build_real_matcha_emong import build_watertight_beveled_carton, warp_quad

PROPS_DIR = SIM_DIR / "models" / "props"
MESHES_DIR = PROPS_DIR / "meshes"
TEXTURES_DIR = PROPS_DIR / "textures"

# Standing upright (`z = 0..205 mm`) so LDS-03 2D LiDAR (`scan_z = 142 mm`) & cameras detect it reliably!
BOX_DEPTH_X_M = 0.070   # 70 mm thickness along X
BOX_WIDTH_Y_M = 0.205   # 205 mm width along Y
BOX_HEIGHT_Z_M = 0.205  # 205 mm height along Z


def _harmonize_cardboard_luma(patch_bgr: np.ndarray, ref_median_l: float, strength: float = 0.55) -> np.ndarray:
    """Normalizes subtle camera auto-exposure differences across the 6 shots while keeping white labels crisp."""
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    # Measure median luminance on kraft cardboard pixels (exclude bright white stickers `L > 215` & dark ink `L < 85`)
    kraft_mask = (l_ch > 85.0) & (l_ch < 215.0)
    cur_med = float(np.median(l_ch[kraft_mask])) if int(kraft_mask.sum()) > 500 else float(np.median(l_ch))
    gain = 1.0 + strength * ((ref_median_l / max(1.0, cur_med)) - 1.0)
    # Taper gain near white (`L > 210`) so white barcode/PLA stickers never clip
    white_w = np.clip((242.0 - l_ch) / 45.0, 0.0, 1.0)
    effective_gain = 1.0 + (gain - 1.0) * white_w
    lab[:, :, 0] = np.clip(l_ch * effective_gain, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2BGR)


def build_flat_variant_from_upright(
    v_upright: np.ndarray, dz_up: float = BOX_HEIGHT_Z_M, dx_up: float = BOX_DEPTH_X_M
) -> np.ndarray:
    """Rotates the upright `70(X) x 205(Y) x 205(Z)` mesh `-90 deg` about Y so `+X` (기준면) faces `+Z` up (`z = 0..70mm`)."""
    # Center Z at 0, rotate `(x, y, zc) -> (-zc, y, x)`, then lift `z` so bottom sits at `z = 0`
    zc = v_upright[:, 2] - 0.5 * dz_up
    x_new = -zc
    y_new = v_upright[:, 1].copy()
    z_new = v_upright[:, 0] + 0.5 * dx_up
    out = np.stack([x_new, y_new, z_new], axis=-1)
    out[:, 2] -= float(out[:, 2].min())
    return out


def main() -> None:
    src_dir = Path("/home/jje5976/Downloads/assets/box_obstacle")
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)

    im_05 = cv2.imread(str(src_dir / "20261203_085705 (1).jpg"), cv2.IMREAD_COLOR)
    im_13 = cv2.imread(str(src_dir / "20261203_085713 (1).jpg"), cv2.IMREAD_COLOR)
    im_17 = cv2.imread(str(src_dir / "20261203_085717 (1).jpg"), cv2.IMREAD_COLOR)
    im_21 = cv2.imread(str(src_dir / "20261203_085721 (1).jpg"), cv2.IMREAD_COLOR)
    im_26 = cv2.imread(str(src_dir / "20261203_085726 (1).jpg"), cv2.IMREAD_COLOR)
    im_32 = cv2.imread(str(src_dir / "20261203_085732 (1).jpg"), cv2.IMREAD_COLOR)
    for tag, arr in [("085705", im_05), ("085713", im_13), ("085717", im_17), ("085721", im_21), ("085726", im_26), ("085732", im_32)]:
        if arr is None:
            raise FileNotFoundError(f"Missing 20261203_{tag} (1).jpg in {src_dir}")

    # 1. Perspective-rectify all 6 faces (upright: `+Z` = tuck-lid `085726`, `-Z` = glued base `085732`)
    # Front (`+X`, 205 x 205 mm): `085705` rotated 90 deg CCW -> Bambu Lab logo horizontal at top-left!
    patch_front = warp_quad(im_05, [(2678, 760), (2686, 2348), (1026, 2418), (1020, 712)], 1024, 1024)

    # 1st rightward turn (`right` key = `-Y` face, 70 x 205 mm, x: -hx -> +hx): `085713` (QR + 3D Printing Filament)
    patch_right = warp_quad(im_13, [(3304, 816), (3312, 1692), (550, 1764), (546, 758)], 350, 1024)

    # 2nd rightward turn (`back` key = `-X` face, 205 x 205 mm, y: +hy -> -hy): `085717` (SKU barcode + white top seal)
    patch_back = warp_quad(im_17, [(3044, 524), (3032, 2358), (1166, 2436), (1148, 466)], 1024, 1024)

    # 3rd rightward turn (`left` key = `+Y` face, 70 x 205 mm, x: +hx -> -hx): `085721` (Manufacturer / RoHS)
    patch_left = warp_quad(im_21, [(3300, 902), (3328, 1702), (844, 1726), (824, 834)], 350, 1024)

    # Top (`+Z`, 205 x 70 mm): `085726` aligned so white `Bambu Lab PLA Basic` seal meets `-X` (`back`) top edge!
    patch_top = warp_quad(im_26, [(3434, 1768), (750, 1774), (758, 804), (3432, 912)], 1024, 350)

    # Bottom (`-Z`, 205 x 70 mm): `085732` H-glued cardboard base
    patch_bottom = warp_quad(im_32, [(418, 738), (3628, 938), (3560, 1970), (364, 1860)], 1024, 350)

    # Harmonize cardboard luminance across the 6 shots to `patch_front`
    ref_l = float(np.median(cv2.cvtColor(patch_front, cv2.COLOR_BGR2LAB)[:, :, 0]))
    patch_back = _harmonize_cardboard_luma(patch_back, ref_l, strength=0.60)
    patch_left = _harmonize_cardboard_luma(patch_left, ref_l, strength=0.60)
    patch_right = _harmonize_cardboard_luma(patch_right, ref_l, strength=0.60)
    patch_top = _harmonize_cardboard_luma(patch_top, ref_l, strength=0.60)
    patch_bottom = _harmonize_cardboard_luma(patch_bottom, ref_l, strength=0.60)

    # 2. Build 100% watertight beveled cardboard box mesh (`70 x 205 x 205 mm`, `bevel = 2.0 mm`, `step = 8.5 mm`)
    v_up, vts, faces, uv_boxes = build_watertight_beveled_carton(
        dx=BOX_DEPTH_X_M,
        dy=BOX_WIDTH_Y_M,
        dz=BOX_HEIGHT_Z_M,
        bevel_r=0.0020,
        step_m=0.0085,
    )
    v_flat = build_flat_variant_from_upright(v_up)

    # 3. Pack `2048 x 2048` UV atlas (with 8px border replication so zero seam bleed at any mipmap level)
    atlas_size = 2048
    kraft_bgr = tuple(int(v) for v in np.median(patch_front.reshape(-1, 3), axis=0))
    atlas = np.full((atlas_size, atlas_size, 3), kraft_bgr, dtype=np.uint8)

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

    png_path = TEXTURES_DIR / "obstacle_box_atlas.png"
    jpg_path = TEXTURES_DIR / "obstacle_box.jpg"
    cv2.imwrite(str(png_path), atlas)
    cv2.imwrite(str(jpg_path), atlas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    mtl_path = MESHES_DIR / "obstacle_box.mtl"
    mtl_path.write_text(
        "newmtl Cardboard\n"
        "Ka 1.000 1.000 1.000\n"
        "Kd 1.000 1.000 1.000\n"
        "Ks 0.060 0.060 0.060\n"
        "Ns 18.0\n"
        "d 1.0\n"
        "illum 2\n"
        "map_Kd ../textures/obstacle_box.jpg\n",
        encoding="utf-8",
    )

    obj_up_path = MESHES_DIR / "obstacle_box.obj"
    obj_flat_path = MESHES_DIR / "obstacle_box_flat.obj"
    write_obj_with_crease_normals(obj_up_path, v_up, vts, faces, crease_deg=35.0)
    write_obj_with_crease_normals(obj_flat_path, v_flat, vts, faces, crease_deg=35.0)
    for op in (obj_up_path, obj_flat_path):
        txt = op.read_text(encoding="utf-8")
        txt = txt.replace("\nf ", "\nmtllib obstacle_box.mtl\nusemtl Cardboard\nf ", 1)
        op.write_text(txt, encoding="utf-8")

    print(
        f"[OK] Built 6-face real obstacle box: upright={obj_up_path.name} (70x205x205 mm), "
        f"flat={obj_flat_path.name} (205x205x70 mm), tris={len(faces)}, atlas={png_path.name}"
    )


if __name__ == "__main__":
    main()
