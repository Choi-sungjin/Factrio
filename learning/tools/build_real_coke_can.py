#!/usr/bin/env python3
"""Builds Real Classroom `코카콜라 오리지널 250mL` Slim Glossy Aluminum Can (`real_coke_can_250ml`):
  - Height: `13.30 cm` (`0.1330 m`)
  - Diameter: `52.5 mm` (`0.0525 m`, cylinder `r = 0.02625 m`)
  - Material: Glossy Thin Drawn-and-Ironed Aluminum (`thin_alu_can`, `11.5 g`, `shininess = 0.92`, `specular = 0.94`)
  - Replaces legacy synthetic cola cans (`can_cola_red`, `kr_cocacola_can`) in `manifest.json`!

Photorealistic Top (`윗부분`) & Bottom (`아랫부분`) Architecture (Matched to `/home/jje5976/Downloads/assets/coke_can`):
  1. Top (`20261203_122838.jpg`, `20261203_122852.jpg`):
     - Zero Polycam dark/grey scan smear on the crimson necked-in shoulder (`z = 11.85 .. 12.96 cm`).
     - Crisp 3D rolled brushed-silver double-seam chime bead (`z = 12.96 .. 13.30 cm`) + recessed `2.4 mm` countersink groove.
     - Smooth flat lid mapped from exact outer-rim circle (`cx=1535, cy=1971, rad=643` on `122852.jpg`) showing Braille dots & dark drink opening, PLUS a true 3D raised `15°`-tilted Stay-On-Tab ring (`z` up to `134.8 mm`, protruding subtly above the chime rim just like `122838.jpg`!).
  2. Bottom (`20261203_122838.jpg`, `20261203_122828.jpg`):
     - Clean crimson lower body seamlessly meeting the unpainted brushed-silver aluminum `45°` bottom bevel (`z = 0.0 .. 6.0 mm`, matching `122838.jpg`!).
     - Sub-pixel concentric 3D concave bottom dome (`cx=1216, cy=2585, rad=492` on `122828.jpg`, rotated `180°` upright) with crisp `2028.08.26 / P1C 05:22` inkjet lot stamp.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.crumple_physics import (
    crease_angle_for_profile,
    deform_thin_shell,
    write_obj_with_crease_normals,
)
from learning.synth.fetch_opensource_trash_assets import ALL_DEFORM_MODES, parse_obj_preserve_uv

HEIGHT_M = 0.1330     # 13.3 cm
DIAM_M = 0.0525       # 52.5 mm (5.25 cm)
MASS_KG = 0.0115      # ~11.5 g empty 250mL slim aluminum can


def extract_circular_disc(
    img_path: Path, cx: float, cy: float, rad: float, out_size: int = 512, rot180: bool = False
) -> np.ndarray:
    im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(img_path)
    # Sub-pixel bilinear remap so concentric rings have zero 1-px shift
    grid = np.linspace(-rad, rad, out_size, dtype=np.float32)
    gx, gy = np.meshgrid(grid + cx, grid + cy)
    disc = cv2.remap(im, gx, gy, interpolation=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    if rot180:
        disc = cv2.rotate(disc, cv2.ROTATE_180)

    yy, xx = np.meshgrid(np.arange(out_size, dtype=np.float32), np.arange(out_size, dtype=np.float32), indexing="ij")
    c = 0.5 * (out_size - 1)
    rr = np.hypot(xx - c, yy - c) / (0.5 * out_size)
    outside = rr > 0.990
    # Sample perimeter silver color at `rr in [0.95, 0.985]` so corners never bleed white
    ring_med = np.median(disc[(rr >= 0.94) & (rr <= 0.985)], axis=0).astype(np.uint8)
    disc[outside] = ring_med
    return disc


def unwrap_coke_sidewall_exact_uv(coke_dir: Path, out_w: int, out_h: int) -> np.ndarray:
    """Unwraps `2026. 12. 3.glb` to `(out_h, out_w, 3)` and reconstructs clean top crimson shoulder,
    top silver rolled double-seam bead, clean bottom crimson edge, and unpainted silver bottom bevel."""
    tm_raw = trimesh.load(coke_dir / "2026. 12. 3.glb", file_type="glb", force="mesh")
    pil_tex = tm_raw.visual.material.baseColorTexture.convert("RGB")
    tex_bgr = cv2.cvtColor(np.asarray(pil_tex), cv2.COLOR_RGB2BGR)
    tex_bgr = cv2.resize(tex_bgr, (2048, 2048), interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip((lab[:, :, 0] - 122.0) * 1.14 + 126.0, 0, 255)
    lab[:, :, 1] = np.clip((lab[:, :, 1] - 128.0) * 1.12 + 128.0, 0, 255)
    lab[:, :, 2] = np.clip((lab[:, :, 2] - 128.0) * 1.08 + 128.0, 0, 255)
    tex_bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
    th, tw = tex_bgr.shape[:2]

    tmp_obj = Path("/tmp/_tmp_coke_exact.obj")
    tmp_obj.write_text(trimesh.exchange.obj.export_obj(tm_raw, include_texture=True, include_normals=False), encoding="utf-8")
    v_raw, vts, faces = parse_obj_preserve_uv(tmp_obj)
    tmp_obj.unlink(missing_ok=True)

    v = np.column_stack([v_raw[:, 0], -v_raw[:, 2], v_raw[:, 1]])
    v -= 0.5 * (v.max(axis=0) + v.min(axis=0))
    v *= HEIGHT_M / max(1e-6, float(v[:, 2].max() - v[:, 2].min()))
    v[:, 2] -= float(v[:, 2].min())
    mid_m = (v[:, 2] >= 0.020) & (v[:, 2] <= 0.112)
    v[:, 0] -= 0.5 * (float(v[mid_m, 0].max()) + float(v[mid_m, 0].min()))
    v[:, 1] -= 0.5 * (float(v[mid_m, 1].max()) + float(v[mid_m, 1].min()))

    vt_arr = np.array([[float(l.split()[1]), float(l.split()[2])] for l in vts], dtype=np.float32)
    uv_buf = np.full((out_h, out_w, 2), -1.0, dtype=np.float32)

    for fl in faces:
        toks = fl.split()[1:4]
        if len(toks) < 3:
            continue
        vis = [int(t.split("/")[0]) - 1 for t in toks]
        tis = [int(t.split("/")[1]) - 1 for t in toks]
        pts = v[vis]
        if np.min(np.hypot(pts[:, 0], pts[:, 1])) < 0.018:
            continue
        fn = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        c_pt = pts.mean(axis=0)
        if (fn[0] * c_pt[0] + fn[1] * c_pt[1]) <= 0.0 or abs(fn[2]) > 0.75 * max(1e-9, float(np.linalg.norm(fn))):
            continue

        angs = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * math.pi)
        if float(angs.max() - angs.min()) > math.pi:
            angs_hi = np.where(angs < math.pi, angs + 2.0 * math.pi, angs)
            tri_sets = [angs_hi, angs_hi - 2.0 * math.pi]
        else:
            tri_sets = [angs]

        uvs = vt_arr[tis]
        zs = pts[:, 2]

        for a_tri in tri_sets:
            px = a_tri / (2.0 * math.pi) * (out_w - 1)
            py = (1.0 - zs / HEIGHT_M) * (out_h - 1)
            x0 = max(0, int(math.floor(float(px.min()))))
            x1 = min(out_w - 1, int(math.ceil(float(px.max()))))
            y0 = max(0, int(math.floor(float(py.min()))))
            y1 = min(out_h - 1, int(math.ceil(float(py.max()))))
            if x1 < x0 or y1 < y0:
                continue

            denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
            if abs(denom) < 1e-6:
                continue

            gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
            w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / denom
            w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            u_interp = w0 * uvs[0, 0] + w1 * uvs[1, 0] + w2 * uvs[2, 0]
            v_interp = w0 * uvs[0, 1] + w1 * uvs[1, 1] + w2 * uvs[2, 1]
            sub_buf = uv_buf[y0 : y1 + 1, x0 : x1 + 1]
            sub_buf[inside, 0] = u_interp[inside]
            sub_buf[inside, 1] = v_interp[inside]

    valid = uv_buf[:, :, 0] >= 0.0
    if not np.all(valid):
        vy, vx = np.nonzero(valid)
        my, mx = np.nonzero(~valid)
        tree = cKDTree(np.column_stack([vx, vy]))
        _, idx = tree.query(np.column_stack([mx, my]), k=1, workers=-1)
        uv_buf[my, mx] = uv_buf[vy[idx], vx[idx]]

    map_x = np.clip(uv_buf[:, :, 0] * (tw - 1), 0, tw - 1).astype(np.float32)
    map_y = np.clip((1.0 - uv_buf[:, :, 1]) * (th - 1), 0, th - 1).astype(np.float32)
    unwrapped = cv2.remap(tex_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

    blur = cv2.GaussianBlur(unwrapped, (0, 0), sigmaX=1.2)
    unwrapped = np.clip(unwrapped.astype(np.float32) * 1.28 - blur.astype(np.float32) * 0.28, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # 1. Clean Top Shoulder (`rows 48..245`):
    #    Eliminates 100% of the dark/black/grey Polycam shoulder ring (`rows 110..200`)
    #    by smoothly matching each column to the clean upper-body crimson lacquer (`rows 245..320`),
    #    while preserving any bright white `Coca-Cola` script pixels below `row 205`!
    # ------------------------------------------------------------------
    ref_top_band = unwrapped[250:340].astype(np.float32)
    red_mask_top = (ref_top_band[:, :, 2] > 115.0) & (ref_top_band[:, :, 1] < 65.0)
    global_coke_top = np.median(ref_top_band[red_mask_top], axis=0) if np.any(red_mask_top) else np.array([22.0, 18.0, 168.0], dtype=np.float32)
    # Build smooth per-column crimson reference so vertical studio lighting matches seamlessly!
    col_red_top = np.tile(global_coke_top[None, :], (out_w, 1))
    for c in range(out_w):
        m_c = red_mask_top[:, c]
        if np.count_nonzero(m_c) >= 8:
            col_red_top[c] = 0.55 * np.median(ref_top_band[m_c, c], axis=0) + 0.45 * global_coke_top
    col_red_top = cv2.GaussianBlur(col_red_top[None, :, :], (1, 0), sigmaX=45.0, borderType=cv2.BORDER_WRAP)[0]

    for r in range(28, 255):
        if r <= 195:
            w_base = 1.0
        else:
            s = (r - 195.0) / (255.0 - 195.0)
            w_base = 0.5 * (1.0 + math.cos(math.pi * s))
        row_f = unwrapped[r].astype(np.float32)
        min_bg = np.minimum(row_f[:, 0], row_f[:, 1])
        white_keep = np.clip((min_bg - 115.0) / 45.0, 0.0, 1.0) if r >= 198 else np.zeros(out_w, dtype=np.float32)
        pink_glare = np.clip((row_f[:, 1] - 34.0) / 30.0, 0.0, 1.0) * (1.0 - white_keep)
        fade_pink = 1.0 - np.clip((r - 225.0) / 30.0, 0.0, 1.0)
        w = np.maximum(w_base * (1.0 - white_keep), pink_glare * fade_pink)[:, None]
        neck_sheen = 1.0 + 0.12 * math.exp(-0.5 * ((r - 135.0) / 26.0) ** 2)
        target = np.clip(col_red_top * neck_sheen, 0.0, 255.0)
        unwrapped[r] = np.clip(row_f * (1.0 - w) + target * w, 0.0, 255.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # 2. Clean Lower Crimson Skirt (`rows 1825..2022` — extends ALL the way down the side curve so there is
    #    ZERO white/bright band at the bottom of the side!)
    # ------------------------------------------------------------------
    ref_bot_band = unwrapped[1550:1720].astype(np.float32)
    red_mask_bot = (ref_bot_band[:, :, 2] > 105.0) & (ref_bot_band[:, :, 1] < 45.0)
    global_coke_bot = np.median(ref_bot_band[red_mask_bot], axis=0) if np.any(red_mask_bot) else np.array([22.0, 18.0, 158.0], dtype=np.float32)
    col_red_bot = np.tile(global_coke_bot[None, :], (out_w, 1))
    for c in range(out_w):
        m_c = red_mask_bot[:, c]
        if np.count_nonzero(m_c) >= 8:
            col_red_bot[c] = 0.55 * np.median(ref_bot_band[m_c, c], axis=0) + 0.45 * global_coke_bot
    col_red_bot = cv2.GaussianBlur(col_red_bot[None, :, :], (1, 0), sigmaX=45.0, borderType=cv2.BORDER_WRAP)[0]

    for r in range(1825, 2024):
        row_f = unwrapped[r].astype(np.float32)
        redness = row_f[:, 2] - np.maximum(row_f[:, 0], row_f[:, 1])
        min_bg = np.minimum(row_f[:, 0], row_f[:, 1])
        if r >= 1908:
            # Darken slightly (`0.98 -> 0.82`) as the red curve tucks underneath toward `z = 1.6 mm`
            curve_shade = 1.0 - 0.18 * np.clip((r - 1965.0) / 58.0, 0.0, 1.0)
            w_row = np.full(out_w, min(1.0, (r - 1904.0) / 10.0), dtype=np.float32)
            tgt_bot = col_red_bot * curve_shade
        else:
            is_white_text = np.clip((min_bg - 122.0) / 38.0, 0.0, 1.0)
            smear = np.maximum(
                np.clip((68.0 - redness) / 38.0, 0.0, 1.0),
                np.clip((row_f[:, 1] - 36.0) / 30.0, 0.0, 1.0),
            ) * (1.0 - is_white_text)
            fade_in = np.clip((r - 1825.0) / 28.0, 0.0, 1.0)
            w_row = smear * fade_in
            tgt_bot = col_red_bot
        unwrapped[r] = np.clip(row_f * (1.0 - w_row[:, None]) + tgt_bot * w_row[:, None], 0.0, 255.0).astype(np.uint8)

    # 3. Match Top `1.9 mm` Double-Seam Lip (`rows 0..29`) & Bottom `1.6 mm` Standing Chime (`rows 2023..2048`)
    #    EXACTLY to the measured metallic aluminum grey of `top_disc` (`BGR median [96..134]`, NEVER bright white!):
    #    Notice `top_disc` (`20261203_122852.jpg`) outer rim has `BGR ~ [93, 97, 96]`..`[136, 140, 139]`!
    u_ang = np.linspace(0.0, 2.0 * math.pi, out_w, endpoint=True)
    aniso = 18.0 * np.cos(2.0 * u_ang - 0.55) + 9.0 * np.cos(3.0 * u_ang + 0.8) + 5.0 * np.cos(7.0 * u_ang)

    for r in range(32):
        if r < 28:
            t = r / 27.0
            # Dark-to-medium brushed gunmetal aluminum (`82 .. 128`, matching `top_disc` outer rim `[93, 97, 96]`!)
            bead = 94.0 + 28.0 * math.sin(math.pi * (0.15 + 0.72 * t))
            if r >= 24:
                bead = 74.0 + 8.0 * (27 - r)  # Crisp under-lip shadow above crimson neck
            col = np.clip(bead + aniso, 68.0, 152.0)
            silver = np.stack([col, np.clip(col + 4.0, 0, 255), np.clip(col + 3.0, 0, 255)], axis=-1)
            unwrapped[r] = silver.astype(np.uint8)
        else:
            a = (r - 28) / 4.0
            seam_dark = np.stack([72 + 0.35 * aniso, 74 + 0.35 * aniso, 88 + 0.35 * aniso], axis=-1)
            unwrapped[r] = np.clip(seam_dark * (1.0 - a) + unwrapped[r].astype(np.float32) * a, 0, 255).astype(np.uint8)

    for r in range(2021, out_h):
        if r < 2025:
            a = (r - 2021) / 4.0
            alu_edge = np.stack([96 + 0.5 * aniso, 100 + 0.5 * aniso, 102 + 0.5 * aniso], axis=-1)
            unwrapped[r] = np.clip(unwrapped[r].astype(np.float32) * (1.0 - a) + alu_edge * a, 0, 255).astype(np.uint8)
        else:
            t = (r - 2025) / float(max(1, out_h - 1 - 2025))
            base_l = 92.0 + 26.0 * math.sin(math.pi * (0.15 + 0.75 * t))
            col = np.clip(base_l + 0.9 * aniso, 68.0, 146.0)
            unwrapped[r] = np.stack([col, np.clip(col + 4.0, 0, 255), np.clip(col + 3.0, 0, 255)], axis=-1).astype(np.uint8)

    return unwrapped


def _append_3d_stay_on_tab(
    verts: List[List[float]],
    vts: List[str],
    faces: List[str],
    tu_c: float,
    tv_c: float,
    tu_r: float,
    r_lid_ref: float,
    tab_yaw_rad: float,
) -> None:
    """Appends a realistic 3D `16°`-tilted stamped aluminum Stay-On-Tab (`0.55 mm` thick) above the flat lid (`z=0.1307m`),
    with a solid central rivet tongue on `[x=-6.2..+2.8mm]` and a D-shaped finger hole on `[x=-14.0..-6.6mm]`,
    rotated to `tab_yaw_rad` (`162 deg`, so finger ring points to `342 deg` matching `122838.jpg` & `122845.jpg`!).
    """
    n_loop = 32
    outer_xy: List[Tuple[float, float]] = []
    hole_xy: List[Tuple[float, float]] = []
    # Hole center at `(-10.4 mm, 0.0 mm)` inside the left finger ring; outer stadium centered at `(-6.6 mm, 0.0 mm)`
    # Both parameterized around `(-10.4 mm, 0.0 mm)` so radial rays connect `hole_xy[k] -> outer_xy[k]` cleanly without self-intersection!
    pivot_cx = -0.0104
    for k in range(n_loop):
        a = 2.0 * math.pi * (k / float(n_loop))
        ca, sa = math.cos(a), math.sin(a)
        # D-shaped finger hole (`rx = 3.3 mm`, `ry = 3.9 mm`, slightly flatter on right rivet bridge `ca > 0`)
        rx_h = 0.0028 if ca > 0.0 else 0.0035
        hx = pivot_cx + rx_h * ca
        hy = 0.0039 * sa
        hole_xy.append((hx, hy))

        # Ray from `(pivot_cx, 0)` along `(ca, sa)` to outer rounded stadium `(center=-0.0066, half_x=0.0096, half_y=0.0068)`
        # Solve `| (pivot_cx + t*ca + 0.0066)/0.0096 |^2.4 + | (t*sa)/0.0068 |^2.4 = 1` via 12-step bisection
        lo_t, hi_t = 0.003, 0.022
        for _ in range(14):
            mid_t = 0.5 * (lo_t + hi_t)
            qx = (pivot_cx + mid_t * ca + 0.0066) / 0.0096
            qy = (mid_t * sa) / 0.0068
            if (abs(qx) ** 2.4 + abs(qy) ** 2.4) <= 1.0:
                lo_t = mid_t
            else:
                hi_t = mid_t
        outer_xy.append((pivot_cx + lo_t * ca, lo_t * sa))

    def tab_z(x_m: float) -> float:
        # Strictly above flat lid (`zo_min = 0.13145 m`, `zo_min - thick = 0.1309 m > 0.1307 m` -> ZERO Z-fighting!),
        # tilting upward `~15°` to `z = 0.1356 m` (`+2.6 mm` above the `133.0 mm` rim, matching `122838.jpg`!)
        t = float(np.clip((0.0030 - x_m) / 0.0192, 0.0, 1.0))
        return 0.13145 + 0.00415 * t

    def xy_to_top_uv(x_m: float, y_m: float) -> Tuple[float, float]:
        # In `top_disc` (`122852.jpg`), `+X` = right (`+u`), `+Y` (Braille) = image top (`smaller row` -> `+v` in OpenGL!)
        u = tu_c + (x_m / r_lid_ref) * tu_r
        v = tv_c + (y_m / r_lid_ref) * tu_r
        return u, v

    cy_t, sy_t = math.cos(tab_yaw_rad), math.sin(tab_yaw_rad)

    def rot_xy(x_m: float, y_m: float) -> Tuple[float, float]:
        return (cy_t * x_m - sy_t * y_m, sy_t * x_m + cy_t * y_m)

    thick = 0.00055
    top_out_vi, top_in_vi, bot_out_vi, bot_in_vi = [], [], [], []
    top_out_ti, top_in_ti = [], []

    for k in range(n_loop + 1):
        ox_l, oy_l = outer_xy[k % n_loop]
        ix_l, iy_l = hole_xy[k % n_loop]
        zo = tab_z(ox_l)
        zi = tab_z(ix_l)
        uo, vo = xy_to_top_uv(ox_l, oy_l)
        ui, vi_uv = xy_to_top_uv(ix_l, iy_l)
        ox, oy = rot_xy(ox_l, oy_l)
        ix, iy = rot_xy(ix_l, iy_l)

        verts.append([ox, oy, zo])
        vts.append(f"vt {uo:.6f} {vo:.6f}")
        top_out_vi.append(len(verts))
        top_out_ti.append(len(vts))

        verts.append([ix, iy, zi])
        vts.append(f"vt {ui:.6f} {vi_uv:.6f}")
        top_in_vi.append(len(verts))
        top_in_ti.append(len(vts))

        verts.append([ox, oy, zo - thick])
        bot_out_vi.append(len(verts))

        verts.append([ix, iy, zi - thick])
        bot_in_vi.append(len(verts))

    for k in range(n_loop):
        faces.append(f"f {top_in_vi[k]}/{top_in_ti[k]} {top_out_vi[k]}/{top_out_ti[k]} {top_out_vi[k+1]}/{top_out_ti[k+1]}")
        faces.append(f"f {top_in_vi[k]}/{top_in_ti[k]} {top_out_vi[k+1]}/{top_out_ti[k+1]} {top_in_vi[k+1]}/{top_in_ti[k+1]}")
        faces.append(f"f {bot_in_vi[k]}/{top_in_ti[k]} {bot_out_vi[k+1]}/{top_out_ti[k+1]} {bot_out_vi[k]}/{top_out_ti[k]}")
        faces.append(f"f {bot_in_vi[k]}/{top_in_ti[k]} {bot_in_vi[k+1]}/{top_in_ti[k+1]} {bot_out_vi[k+1]}/{top_out_ti[k+1]}")
        faces.append(f"f {bot_out_vi[k]}/{top_out_ti[k]} {bot_out_vi[k+1]}/{top_out_ti[k+1]} {top_out_vi[k+1]}/{top_out_ti[k+1]}")
        faces.append(f"f {bot_out_vi[k]}/{top_out_ti[k]} {top_out_vi[k+1]}/{top_out_ti[k+1]} {top_out_vi[k]}/{top_out_ti[k]}")
        faces.append(f"f {bot_in_vi[k]}/{top_in_ti[k]} {top_in_vi[k]}/{top_in_ti[k]} {top_in_vi[k+1]}/{top_in_ti[k+1]}")
        faces.append(f"f {bot_in_vi[k]}/{top_in_ti[k]} {top_in_vi[k+1]}/{top_in_ti[k+1]} {bot_in_vi[k+1]}/{top_in_ti[k+1]}")


def main() -> None:
    coke_dir = Path("/home/jje5976/Downloads/assets/coke_can")
    out_root = REPO_ROOT / "logs/opensource_trash_assets"
    sub = out_root / "real_coke_can_250ml"
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True, exist_ok=True)

    coacd_dir = out_root / "_coacd_cache"
    if coacd_dir.exists():
        for old_p in coacd_dir.glob("*real_coke_can*"):
            if old_p.is_dir():
                shutil.rmtree(old_p)
            else:
                old_p.unlink(missing_ok=True)

    # 1. Sub-pixel concentric Top Lid (`cx=1535, cy=1971, rad=643`) & Upright Bottom Dome (`cx=1212, cy=2572, rad=492`, rot180)!
    top_disc = extract_circular_disc(coke_dir / "20261203_122852.jpg", cx=1535.0, cy=1971.0, rad=643.0, out_size=512, rot180=False)
    bot_disc = extract_circular_disc(coke_dir / "20261203_122828.jpg", cx=1212.0, cy=2572.0, rad=492.0, out_size=512, rot180=True)
    # Match outer standing chime ring (`rr >= 0.86`) of `bot_disc` to the same metallic aluminum tone (`<= 148`, never bright white!)
    yy_b, xx_b = np.meshgrid(np.arange(512, dtype=np.float32), np.arange(512, dtype=np.float32), indexing="ij")
    rr_b = np.hypot(xx_b - 255.5, yy_b - 255.5) / 256.0
    outer_b = np.clip((rr_b - 0.85) / 0.08, 0.0, 1.0)[:, :, None]
    bf = bot_disc.astype(np.float32)
    bf_toned = np.minimum(bf, 118.0 + 0.22 * np.maximum(bf - 118.0, 0.0))
    bot_disc = np.clip(bf * (1.0 - outer_b) + bf_toned * outer_b, 0.0, 255.0).astype(np.uint8)

    # Create `top_lid_disc` for the flat recessed lid underneath the raised 3D Stay-On-Tab (`-X` finger ring)
    # so oblique views see clean brushed silver aluminum underneath the raised tab instead of a double shadow!
    top_lid_disc = top_disc.copy()
    mask_under_tab = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(mask_under_tab, (172, 258), (82, 68), 0.0, 0.0, 360.0, 255, -1)
    # Keep central rivet (`x >= 236`) and dark drink hole (`x >= 265`) 100% intact!
    mask_under_tab[:, 236:] = 0
    # Smoothly fill with brushed silver sampled from the clean lower lid (`rows 342..412, cols 140..250`)
    clean_silver_patch = cv2.resize(top_disc[345:408, 155:265], (180, 150), interpolation=cv2.INTER_CUBIC)
    alpha_u = cv2.GaussianBlur(mask_under_tab.astype(np.float32) / 255.0, (25, 25), 7.0)[:, :, None]
    sub_l = top_lid_disc[183:333, 82:262].astype(np.float32)
    top_lid_disc[183:333, 82:262] = np.clip(
        sub_l * (1.0 - alpha_u[183:333, 82:262]) + clean_silver_patch.astype(np.float32) * alpha_u[183:333, 82:262],
        0,
        255,
    ).astype(np.uint8)

    # 2. Unwrap clean, smear-free 360-deg Coca-Cola sidewall + silver top seam + silver bottom bevel
    wrap_w = 1598
    side_bgr = unwrap_coke_sidewall_exact_uv(coke_dir, out_w=wrap_w, out_h=2048)

    atlas = np.full((2048, 2048, 3), (196, 200, 204), dtype=np.uint8)
    atlas[:, :wrap_w] = side_bgr
    b_sz = 410
    atlas[40 : 40 + b_sz, 1620 : 1620 + b_sz] = cv2.resize(top_disc, (b_sz, b_sz), interpolation=cv2.INTER_AREA)
    atlas[520 : 520 + b_sz, 1620 : 1620 + b_sz] = cv2.resize(top_lid_disc, (b_sz, b_sz), interpolation=cv2.INTER_AREA)
    atlas[1600 : 1600 + b_sz, 1620 : 1620 + b_sz] = cv2.resize(bot_disc, (b_sz, b_sz), interpolation=cv2.INTER_AREA)

    tex_path = sub / "texture.png"
    cv2.imwrite(str(tex_path), atlas)

    # 3. Exact 250mL Slim Aluminum Can 3D Geometry (`13.30 cm x 52.5 mm`)
    r_body = 0.5 * DIAM_M  # 0.02625 m (26.25 mm)
    r_chime_bot = 0.0216   # Standing bottom chime ring (`Ø 43.2 mm`)
    r_neck_top = 0.0238    # Necked-in top throat (`Ø 47.6 mm`)
    r_chime_top = 0.0248   # Rolled top double-seam bead (`Ø 49.6 mm`)

    n_seg = 128
    cols = n_seg + 1
    verts: List[List[float]] = []
    vts: List[str] = []
    faces: List[str] = []

    z_side = np.linspace(0.0, HEIGHT_M, 128)
    side_base_vi = 1
    for z in z_side:
        zf = float(z / HEIGHT_M)
        if z < 0.0017:
            # Thin standing bottom chime foot (`z = 0..1.7 mm`, gunmetal/silver aluminum)
            r = r_chime_bot + 0.0005 * math.sin(0.5 * math.pi * (z / 0.0017))
        elif z < 0.0105:
            # Smooth crimson lower curve (`z = 1.7..10.5 mm`, `22.1 -> 26.25 mm`, ZERO white bottom band!)
            s = (z - 0.0017) / (0.0105 - 0.0017)
            r = (r_chime_bot + 0.0005) + (r_body - (r_chime_bot + 0.0005)) * math.sin(0.5 * math.pi * s)
        elif z < 0.1185:
            r = r_body
        elif z < 0.1310:
            # Smooth crimson necked-in shoulder (`z = 11.85 .. 13.10 cm`, `26.25 -> 23.8 mm`)
            s = (z - 0.1185) / (0.1310 - 0.1185)
            r = r_body + (r_neck_top - r_body) * (0.5 - 0.5 * math.cos(math.pi * s))
        else:
            # Crisp `2.0 mm` rolled aluminum double-seam chime bead (`z = 13.10 .. 13.30 cm`)
            s = (z - 0.1310) / (HEIGHT_M - 0.1310)
            r = r_neck_top + (r_chime_top - r_neck_top) * math.sin(math.pi * (0.10 + 0.80 * s))

        for ic in range(cols):
            frac_u = ic / float(n_seg)
            ang = 2.0 * math.pi * frac_u
            verts.append([r * math.cos(ang), r * math.sin(ang), float(z)])
            vts.append(f"vt {frac_u * (1597.0 / 2047.0):.6f} {zf:.6f}")

    n_rings = len(z_side)
    for ir in range(n_rings - 1):
        for ic in range(n_seg):
            i00 = side_base_vi + ir * cols + ic
            i01 = side_base_vi + ir * cols + ic + 1
            i10 = side_base_vi + (ir + 1) * cols + ic
            i11 = side_base_vi + (ir + 1) * cols + ic + 1
            faces.append(f"f {i00}/{i00} {i01}/{i01} {i11}/{i11}")
            faces.append(f"f {i00}/{i00} {i11}/{i11} {i10}/{i10}")

    # 4. Smooth Radially Symmetric Recessed Top Lid (`z = 0.1330 -> 0.1304 -> 0.1307 m`) + True 3D Tilted Stay-On-Tab!
    #    `tab_yaw_rad = 162 deg` aligns the drink opening (`local +X` of lid) above the main `Coca-Cola` front script (`168 deg`)
    #    and points the raised finger ring (`local -X`) toward `342 deg` — matching BOTH `122838.jpg` AND `122845.jpg`!
    tab_yaw_rad = math.radians(162.0)
    tu_tab_c, tv_tab_c = 1825.0 / 2048.0, 1.0 - (245.0 / 2048.0)
    tu_c, tv_c, tu_r = 1825.0 / 2048.0, 1.0 - (725.0 / 2048.0), 0.0985
    top_rim_v0 = (n_rings - 1) * cols + 1
    top_prof = [
        (0.0236, 0.1328, 0.952),
        (0.0223, 0.1304, 0.900),
        (0.0206, 0.1307, 0.832),
        (0.0150, 0.1307, 0.605),
        (0.0095, 0.1307, 0.383),
        (0.0045, 0.1307, 0.181),
    ]
    t_ring_vis: List[int] = [top_rim_v0]
    t_ring_tis: List[List[int]] = []

    tr0 = []
    for ic in range(cols):
        ang = 2.0 * math.pi * (ic / float(n_seg))
        ang_uv = ang - tab_yaw_rad
        vts.append(f"vt {tu_c + math.cos(ang_uv) * tu_r:.6f} {tv_c + math.sin(ang_uv) * tu_r:.6f}")
        tr0.append(len(vts))
    t_ring_tis.append(tr0)

    for rp_m, zp_m, uv_scale in top_prof:
        v0_r = len(verts) + 1
        tr_k = []
        for ic in range(cols):
            ang = 2.0 * math.pi * (ic / float(n_seg))
            ang_uv = ang - tab_yaw_rad
            ca, sa = math.cos(ang), math.sin(ang)
            ca_uv, sa_uv = math.cos(ang_uv), math.sin(ang_uv)
            px_u, py_u = rp_m * ca_uv, rp_m * sa_uv
            # Subtle 3D recess (`-2.4 mm`) inside the opened `+X_uv` drink hole (`cx=+9.2mm, cy=-0.3mm, rx=6.8mm, ry=5.6mm`)
            hole_d2 = ((px_u - 0.0092) / 0.0068) ** 2 + ((py_u + 0.0003) / 0.0056) ** 2
            z_lid = zp_m - 0.0024 * max(0.0, 1.0 - hole_d2) if (rp_m <= 0.0180 and hole_d2 < 1.0) else zp_m
            verts.append([rp_m * ca, rp_m * sa, float(z_lid)])
            vts.append(f"vt {tu_c + ca_uv * (tu_r * uv_scale):.6f} {tv_c + sa_uv * (tu_r * uv_scale):.6f}")
            tr_k.append(len(vts))
        t_ring_vis.append(v0_r)
        t_ring_tis.append(tr_k)

    for kr in range(len(t_ring_vis) - 1):
        va0, vb0 = t_ring_vis[kr], t_ring_vis[kr + 1]
        ta, tb = t_ring_tis[kr], t_ring_tis[kr + 1]
        for ic in range(n_seg):
            faces.append(f"f {va0+ic}/{ta[ic]} {va0+ic+1}/{ta[ic+1]} {vb0+ic+1}/{tb[ic+1]}")
            faces.append(f"f {va0+ic}/{ta[ic]} {vb0+ic+1}/{tb[ic+1]} {vb0+ic}/{tb[ic]}")

    top_center_vi = len(verts) + 1
    verts.append([0.0, 0.0, 0.1307])
    vts.append(f"vt {tu_c:.6f} {tv_c:.6f}")
    top_center_ti = len(vts)
    tv_last = t_ring_vis[-1]
    tt_last = t_ring_tis[-1]
    for ic in range(n_seg):
        faces.append(f"f {top_center_vi}/{top_center_ti} {tv_last+ic}/{tt_last[ic]} {tv_last+ic+1}/{tt_last[ic+1]}")

    # Append crisp 3D raised Stay-On-Tab (`15°` upward tilt protruding `+2.6 mm` above rim!)
    _append_3d_stay_on_tab(
        verts, vts, faces, tu_c=tu_tab_c, tv_c=tv_tab_c, tu_r=tu_r, r_lid_ref=0.0248, tab_yaw_rad=tab_yaw_rad
    )

    # 5. Sub-pixel Concentric 3D Concave Aluminum Bottom Dome (`z = 0.0 -> +0.0068 m`, un-mirrored `2028.08.26 / P1C 05:22`!)
    #    Note: looking from `-Z` upward toward `+Z` with `+Y` up puts `-X` on viewer RIGHT (`+u`), hence `bu_c - math.cos(ang)`!
    bu_c, bv_c, bu_r = 1825.0 / 2048.0, 1.0 - (1805.0 / 2048.0), 0.0985
    dome_prof = [
        (1.00, 0.0000),
        (0.93, 0.0005),
        (0.84, 0.0034),
        (0.58, 0.0056),
        (0.28, 0.0065),
    ]
    dome_ring_vis: List[int] = [1]
    dome_ring_tis: List[List[int]] = []

    br0 = []
    for ic in range(cols):
        ang = 2.0 * math.pi * (ic / float(n_seg))
        vts.append(f"vt {bu_c - math.cos(ang) * bu_r:.6f} {bv_c + math.sin(ang) * bu_r:.6f}")
        br0.append(len(vts))
    dome_ring_tis.append(br0)

    for rf, rz in dome_prof[1:]:
        r_d = r_chime_bot * rf
        v0_ring = len(verts) + 1
        t_ring = []
        for ic in range(cols):
            ang = 2.0 * math.pi * (ic / float(n_seg))
            verts.append([r_d * math.cos(ang), r_d * math.sin(ang), rz])
            vts.append(f"vt {bu_c - math.cos(ang) * (bu_r * rf):.6f} {bv_c + math.sin(ang) * (bu_r * rf):.6f}")
            t_ring.append(len(vts))
        dome_ring_vis.append(v0_ring)
        dome_ring_tis.append(t_ring)

    for kr in range(len(dome_ring_vis) - 1):
        va0, vb0 = dome_ring_vis[kr], dome_ring_vis[kr + 1]
        ta, tb = dome_ring_tis[kr], dome_ring_tis[kr + 1]
        for ic in range(n_seg):
            faces.append(f"f {va0+ic}/{ta[ic]} {vb0+ic+1}/{tb[ic+1]} {va0+ic+1}/{ta[ic+1]}")
            faces.append(f"f {va0+ic}/{ta[ic]} {vb0+ic}/{tb[ic]} {vb0+ic+1}/{tb[ic+1]}")

    bot_center_vi = len(verts) + 1
    verts.append([0.0, 0.0, 0.0068])
    vts.append(f"vt {bu_c:.6f} {bv_c:.6f}")
    bot_center_ti = len(vts)
    last_v0 = dome_ring_vis[-1]
    last_t = dome_ring_tis[-1]
    for ic in range(n_seg):
        faces.append(f"f {bot_center_vi}/{bot_center_ti} {last_v0+ic+1}/{last_t[ic+1]} {last_v0+ic}/{last_t[ic]}")

    # 6. Generate `clean` + 4 `thin_alu_can` crumpled meshes (`upper/lower rigid zones` keep rim & tab 100% rigid!)
    v_arr = np.array(verts, dtype=np.float64)
    paths: Dict[str, str] = {}
    for idx_m, mode in enumerate(ALL_DEFORM_MODES):
        if mode == "clean":
            p = sub / "model_clean.obj"
            write_obj_with_crease_normals(p, v_arr, vts, faces, crease_deg=38.0)
        else:
            vd = deform_thin_shell(
                v_arr, mode=mode, cls_name="can", seed=3100 + idx_m * 31, variant_name="real_coke_can_250ml"
            )
            p = sub / f"model_{mode}.obj"
            write_obj_with_crease_normals(p, vd, vts, faces, crease_deg=crease_angle_for_profile("thin_alu_can", mode))
        paths[mode] = str(p)

    coke_entry = {
        "name": "real_coke_can_250ml",
        "source": "User_Real_CocaCola_250mL_Aluminum",
        "material_profile": "thin_alu_can",
        "meshes": paths,
        "texture_path": str(tex_path),
        "height_m": HEIGHT_M,
        "minor_width_m": DIAM_M,
        "mass_kg": MASS_KG,
        "friction": 0.38,
        "restitution": 0.18,
        "contact_stiffness_npm": 24000.0,
        "contact_damping_nspm": 210.0,
        "rgba": [1.0, 1.0, 1.0, 1.0],
        "specular": 0.94,
        "shininess": 0.92,
    }

    manifest_path = out_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    removed_names = {"can_cola_red", "kr_cocacola_can", "real_coke_can_250ml"}
    kept_cans = [e for e in manifest.get("can", []) if e.get("name") not in removed_names]
    manifest["can"] = [coke_entry] + kept_cans
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] Rebuilt `real_coke_can_250ml` with clean crimson shoulder, 3D tilted Stay-On-Tab, silver bottom bevel & concentric dome!")


if __name__ == "__main__":
    main()
