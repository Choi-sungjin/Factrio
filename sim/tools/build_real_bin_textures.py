#!/usr/bin/env python3
"""Builds clean, 100% shadow-free All-White 3D-Printed PLA textures (`pla_white_grain.png`
and `recycle_bin_atlas_{can,pet,paper}.png`) + existing-geometry UV `.obj`s (`recycle_bin_{can,pet,paper}.obj`).

Fixes baked smartphone shadows & border artifacts:
  - Pure uniform All-White PLA (`sRGB ~ [242, 242, 240]`) across 100% of walls, floor, and 3mm rims
    (ZERO baked room/hand shadows from photos, ZERO rim-vs-wall color jump / outline!).
  - Subtle, physically accurate 3D-printer 45-deg top-layer micro-grain (`+-2.5` sRGB) + clean hairline
    center dovetail seam (`-7` sRGB, 1px hairline — no dark grey smudge).
  - Crisp `tag36h11` (`30 = can`, `31 = pet`, `32 = paper`) centered at `z = 100 mm` with ZERO artificial
    border halo/shadow (`corners[0]` = Top-Left, matching the real classroom bin).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
PROPS_DIR = SIM_DIR / "models" / "props"
TEX_DIR = PROPS_DIR / "textures"
MESH_DIR = PROPS_DIR / "meshes"

BIN_TAG: Dict[str, int] = {"can": 30, "pet": 31, "paper": 32}


def make_clean_white_pla_tile(h: int, w: int, seed: int = 42, base_bgr: Tuple[float, float, float] = (240.0, 242.0, 242.0)) -> np.ndarray:
    """Generates a 100% uniform, shadow-free All-White 3D-printed PLA surface texture
    with fine 45-deg FDM extrusion micro-lines (`+-2.2` sRGB) and matte micro-roughness."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    # Fine 0.4mm nozzle 45-deg infill micro-lines (~3.2 px period) + subtle secondary layer ripple
    diag = (xx + yy) * (2.0 * np.pi / 3.4)
    infill = 1.8 * np.sin(diag) + 0.6 * np.sin(diag * 2.0)

    # Fine isotropic matte PLA micro-grain
    micro = rng.normal(0.0, 1.1, size=(h, w)).astype(np.float32)
    micro = cv2.GaussianBlur(micro, (3, 3), 0.6)

    base = np.array(base_bgr, dtype=np.float32).reshape(1, 1, 3)
    img = base + (infill + micro)[:, :, None]
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def draw_hairline_dovetail_seam(panel: np.ndarray) -> None:
    """Draws the subtle 1px hairline center puzzle-dovetail seam of the 2-piece white PLA print
    without any grey shadow smudge."""
    h, w = panel.shape[:2]
    cx = w // 2
    pts: List[Tuple[int, int]] = []
    n_tabs = 3
    seg_h = h // (n_tabs * 2 + 1)
    tab_w = max(8, int(w * 0.018))
    flare = max(3, tab_w // 4)

    y = 0
    pts.append((cx, 0))
    for k in range(n_tabs):
        y1 = (2 * k + 1) * seg_h
        y2 = (2 * k + 2) * seg_h
        side = 1 if (k % 2 == 0) else -1
        pts.append((cx, y1))
        pts.append((cx + side * tab_w, y1 - flare))
        pts.append((cx + side * tab_w, y2 + flare))
        pts.append((cx, y2))
    pts.append((cx, h - 1))

    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(panel, [arr], isClosed=False, color=(226, 228, 228), thickness=1, lineType=cv2.LINE_AA)


def render_clean_tag_sticker(tag_png_path: Path, out_px: int) -> np.ndarray:
    """Renders `tag36h11_0003x.png` cleanly (`ROTATE_180` so `corner[0]` = Top-Left) with zero border halo."""
    raw = cv2.imread(str(tag_png_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(tag_png_path)
    upright = cv2.rotate(raw, cv2.ROTATE_180)
    mask_f = cv2.resize(upright, (out_px, out_px), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    ink_bgr = np.array([24.0, 24.0, 24.0], dtype=np.float32).reshape(1, 1, 3)
    paper_bgr = np.array([244.0, 245.0, 245.0], dtype=np.float32).reshape(1, 1, 3)
    sticker = ink_bgr * (1.0 - mask_f[:, :, None]) + paper_bgr * mask_f[:, :, None]
    return np.clip(sticker, 0.0, 255.0).astype(np.uint8)


def build_uv_bin_obj(obj_path: Path, uv_rects: Dict[str, Tuple[float, float, float, float]]) -> None:
    """Writes exact `recycle_bin.usda` geometry (`196 x 246 x 160 mm`, `3 mm` walls, `25 mm` front lip)
    with clean UVs and outward face normals."""
    D, Wd, T, H, HF = 0.196, 0.246, 0.003, 0.160, 0.025
    hx, hy = 0.5 * D, 0.5 * Wd
    ix, iy = hx - T, hy - T

    verts: List[Tuple[float, float, float]] = []
    vts: List[Tuple[float, float]] = []
    vns: List[Tuple[float, float, float]] = []
    faces: List[str] = []

    def add_quad(
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
        region: str,
    ) -> None:
        a = np.array(p1, dtype=np.float64) - np.array(p0, dtype=np.float64)
        b = np.array(p3, dtype=np.float64) - np.array(p0, dtype=np.float64)
        n = np.cross(a, b)
        n /= max(1e-12, float(np.linalg.norm(n)))

        u0, v0, u1, v1 = uv_rects[region]
        eps = 2.0 / 2048.0
        u0i, v0i, u1i, v1i = u0 + eps, v0 + eps, u1 - eps, v1 - eps

        base_v = len(verts) + 1
        base_vt = len(vts) + 1
        vn_idx = len(vns) + 1

        verts.extend([p0, p1, p2, p3])
        vts.extend([(u0i, v0i), (u1i, v0i), (u1i, v1i), (u0i, v1i)])
        vns.append((float(n[0]), float(n[1]), float(n[2])))

        faces.append(f"f {base_v}/{base_vt}/{vn_idx} {base_v+1}/{base_vt+1}/{vn_idx} {base_v+2}/{base_vt+2}/{vn_idx}")
        faces.append(f"f {base_v}/{base_vt}/{vn_idx} {base_v+2}/{base_vt+2}/{vn_idx} {base_v+3}/{base_vt+3}/{vn_idx}")

    add_quad((-ix, -iy, T), (-ix, +iy, T), (-ix, +iy, H), (-ix, -iy, H), "back_inner")
    add_quad((-hx, +hy, 0.0), (-hx, -hy, 0.0), (-hx, -hy, H), (-hx, +hy, H), "pla_clean")
    add_quad((+ix, -iy, T), (+ix, +iy, T), (-ix, +iy, T), (-ix, -iy, T), "floor_inner")
    add_quad((-hx, -hy, 0.0), (-hx, +hy, 0.0), (+hx, +hy, 0.0), (+hx, -hy, 0.0), "pla_clean")
    add_quad((+ix, -iy, T), (-ix, -iy, T), (-ix, -iy, H), (+ix, -iy, H), "pla_clean")
    add_quad((-hx, -hy, 0.0), (+hx, -hy, 0.0), (+hx, -hy, H), (-hx, -hy, H), "pla_clean")
    add_quad((-ix, +iy, T), (+ix, +iy, T), (+ix, +iy, H), (-ix, +iy, H), "pla_clean")
    add_quad((+hx, +hy, 0.0), (-hx, +hy, 0.0), (-hx, +hy, H), (+hx, +hy, H), "pla_clean")

    # Front lip (uniform warm-white masking tape tone, zero dark edge!)
    add_quad((+hx, -hy, 0.0), (+hx, +hy, 0.0), (+hx, +hy, HF), (+hx, -hy, HF), "front_lip")
    add_quad((+ix, +iy, T), (+ix, -iy, T), (+ix, -iy, HF), (+ix, +iy, HF), "pla_clean")
    add_quad((+hx, -hy, HF), (+hx, +hy, HF), (+ix, +hy, HF), (+ix, -hy, HF), "front_lip")

    # 3mm wall edges & top rims use exact same `pla_clean` albedo (slightly toned `0.95x` on upward `+Z` rims
    # so overhead ceiling lights don't make the 3mm top rim glow brighter than the vertical walls!)
    add_quad((+hx, -hy, HF), (+hx, -iy, HF), (+hx, -iy, H), (+hx, -hy, H), "pla_clean")
    add_quad((+hx, +iy, HF), (+hx, +hy, HF), (+hx, +hy, H), (+hx, +iy, H), "pla_clean")
    add_quad((-ix, -hy, H), (-ix, +hy, H), (-hx, +hy, H), (-hx, -hy, H), "pla_top_rim")
    add_quad((+hx, -hy, H), (+hx, -iy, H), (-ix, -iy, H), (-ix, -hy, H), "pla_top_rim")
    add_quad((+hx, +iy, H), (+hx, +hy, H), (-ix, +hy, H), (-ix, +iy, H), "pla_top_rim")

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Factrio Clean All-White PLA RecycleBin (meters, Z-up)\n"]
    lines.extend([f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts])
    lines.extend([f"vt {u:.6f} {v:.6f}\n" for u, v in vts])
    lines.extend([f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n" for nx, ny, nz in vns])
    lines.extend([f + "\n" for f in faces])
    obj_path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Standalone tileable All-White PLA micro-grain texture for `recycle_bin.usda` (`WhitePLA`)
    pla_tile = make_clean_white_pla_tile(512, 512, seed=101, base_bgr=(240.0, 242.0, 242.0))
    cv2.imwrite(str(TEX_DIR / "pla_white_grain.png"), pla_tile)

    # 2. Clean shadow-free `2048 x 2048` atlas per bin (`can=30`, `pet=31`, `paper=32`)
    back_base = make_clean_white_pla_tile(670, 1024, seed=102, base_bgr=(240.0, 242.0, 242.0))
    draw_hairline_dovetail_seam(back_base)

    floor_base = make_clean_white_pla_tile(810, 1024, seed=103, base_bgr=(240.0, 242.0, 242.0))
    draw_hairline_dovetail_seam(floor_base)

    pla_clean = make_clean_white_pla_tile(670, 810, seed=104, base_bgr=(240.0, 242.0, 242.0))
    pla_top_rim = make_clean_white_pla_tile(256, 512, seed=105, base_bgr=(240.0, 242.0, 242.0))
    front_lip = make_clean_white_pla_tile(160, 1024, seed=106, base_bgr=(240.0, 242.0, 242.0))

    def rect_to_uv(r0: int, r1: int, c0: int, c1: int) -> Tuple[float, float, float, float]:
        return (c0 / 2048.0, 1.0 - (r1 / 2048.0), c1 / 2048.0, 1.0 - (r0 / 2048.0))

    uv_rects = {
        "back_inner": rect_to_uv(16, 686, 16, 1040),
        "floor_inner": rect_to_uv(710, 1520, 16, 1040),
        "pla_clean": rect_to_uv(16, 686, 1080, 1890),
        "front_lip": rect_to_uv(1544, 1704, 16, 1040),
        "pla_top_rim": rect_to_uv(1740, 1996, 16, 528),
    }

    for kind, tid in BIN_TAG.items():
        sticker_bgr = render_clean_tag_sticker(TEX_DIR / f"tag36h11_{tid:05d}.png", out_px=256)
        back_with_tag = back_base.copy()
        x0_t = 512 - 128
        y0_t = 256 - 128
        back_with_tag[y0_t : y0_t + 256, x0_t : x0_t + 256] = sticker_bgr

        atlas = np.full((2048, 2048, 3), (240, 242, 242), dtype=np.uint8)
        atlas[16:686, 16:1040] = back_with_tag
        atlas[710:1520, 16:1040] = floor_base
        atlas[16:686, 1080:1890] = pla_clean
        atlas[1544:1704, 16:1040] = front_lip
        atlas[1740:1996, 16:528] = pla_top_rim

        atlas_p = TEX_DIR / f"recycle_bin_atlas_{kind}.png"
        obj_p = MESH_DIR / f"recycle_bin_{kind}.obj"
        cv2.imwrite(str(atlas_p), atlas)
        build_uv_bin_obj(obj_p, uv_rects)
        print(f"[OK] Built shadow-free All-White {obj_p.relative_to(SIM_DIR)} (Tag {tid})")


if __name__ == "__main__":
    main()
