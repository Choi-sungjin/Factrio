#!/usr/bin/env python3
"""Builds Both Rigid Versions of Real `포켓몬스터 몬스터볼 소다맛 220mL` (`35g`, `17.0cm x 5.28cm`, 5각 기둥):
  1) `real_pokemon_soda_labeled` (바깥 수축 비닐 라벨 있는 버전 — `friction = 0.42`, `rigid_only = True`)
  2) `real_pokemon_soda_clear`   (바깥 비닐 없는 투명 5각 기둥 버전 — `friction = 0.30`, `rigid_only = True`)

Physical & Structural Accuracy:
  - Thick blow-molded 35g 5-sided pentagonal prism (`5각 기둥`) + 10-ribbed thick PET dome shoulder (`윗 부분`)
    + rigid `OTHER` crimson knurled cap + rigid `Ø 2.30 cm` clear `PVC` dust overcap enclosing the 3D white
    inner push-pull spout -> **100% Rigid (`rigid_only = True`)**: neither body nor upper part crushes!
  - Unwraps the seamless 360-deg Pokéball shrink-label (`z = 0.007 .. 0.102 m`) from `2026. 12. 2.glb` onto the
    exact millimeter-accurate molded 3D geometry so the upper dome, red cap, and `2.3 cm` PVC overcap have
    ZERO photogrammetry melting/warping!
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.crumple_physics import write_obj_with_crease_normals
from learning.synth.fetch_opensource_trash_assets import ALL_DEFORM_MODES, parse_obj_preserve_uv

# Exact user-specified physical dimensions & mass
HEIGHT_M = 0.1700         # 17.0 cm (including cap)
BODY_DIAM_M = 0.0528      # 5.28 cm circumdiameter of 5-sided prism
OVERCAP_DIAM_M = 0.0230   # 2.30 cm PVC outer dust overcap diameter
MASS_KG = 0.0350          # 35 g empty rigid thick-walled bottle


def extract_bottom_star_disc(pet_dir: Path, out_size: int = 512) -> np.ndarray:
    """Extracts the circular 10-petal molded clear PET bottom from `아랫면2.jpg` (`3000x4000`)."""
    im = cv2.imread(str(pet_dir / "아랫면2.jpg"), cv2.IMREAD_COLOR)
    cx, cy, rad = 1280, 2412, 616
    patch = im[cy - rad : cy + rad, cx - rad : cx + rad]
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA)


def unwrap_label_from_glb(pet_dir: Path, out_w: int, out_h: int) -> np.ndarray:
    """Unwraps a seamless 360-deg `(out_h, out_w, 3)` BGR texture of `2026. 12. 2.glb` across `z in [0, HEIGHT_M]`
    in ~0.15s using dense subdivided triangle sampling + C++ `cKDTree`."""
    from scipy.spatial import cKDTree
    from learning.synth.crumple_physics import subdivide_coarse_mesh_uv

    tm_raw = trimesh.load(pet_dir / "2026. 12. 2.glb", file_type="glb", force="mesh")
    pil_tex = tm_raw.visual.material.baseColorTexture.convert("RGB")
    tex_bgr = cv2.cvtColor(np.asarray(pil_tex), cv2.COLOR_RGB2BGR)
    tex_bgr = cv2.resize(tex_bgr, (2048, 2048), interpolation=cv2.INTER_AREA)

    # Match crisp label contrast/vividness of `IMG_9990.jpg`
    lab = cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip((lab[:, :, 0] - 128.0) * 1.10 + 133.0, 0, 255)
    lab[:, :, 1] = np.clip((lab[:, :, 1] - 128.0) * 1.06 + 128.0, 0, 255)
    lab[:, :, 2] = np.clip((lab[:, :, 2] - 128.0) * 1.06 + 128.0, 0, 255)
    tex_bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
    th, tw = tex_bgr.shape[:2]

    tmp_obj = Path("/tmp/_tmp_pokemon_unwrap.obj")
    tmp_obj.write_text(trimesh.exchange.obj.export_obj(tm_raw, include_texture=True, include_normals=False), encoding="utf-8")
    v_raw, vts, faces = parse_obj_preserve_uv(tmp_obj)
    tmp_obj.unlink(missing_ok=True)

    # Convert Y-up -> Z-up (`x, -z, y`) and normalize height & center
    v = np.column_stack([v_raw[:, 0], -v_raw[:, 2], v_raw[:, 1]])
    v -= 0.5 * (v.max(axis=0) + v.min(axis=0))
    v *= HEIGHT_M / max(1e-6, float(v[:, 2].max() - v[:, 2].min()))
    v[:, 2] -= float(v[:, 2].min())
    body_m = (v[:, 2] >= 0.018) & (v[:, 2] <= 0.095)
    v[:, 0] -= 0.5 * (float(v[body_m, 0].max()) + float(v[body_m, 0].min()))
    v[:, 1] -= 0.5 * (float(v[body_m, 1].max()) + float(v[body_m, 1].min()))
    cur_r = float(np.percentile(np.hypot(v[body_m, 0], v[body_m, 1]), 98.5))
    v[:, :2] *= (0.5 * BODY_DIAM_M) / max(1e-5, cur_r)

    # Densify scan mesh to ~90k triangles (`max_edge_m=0.0012`) so surface sample spacing is < 0.8 mm!
    v_d, vts_d, faces_d = subdivide_coarse_mesh_uv(v, vts, faces, max_edge_m=0.0012, max_faces=110000)
    vt_arr = np.array([[float(l.split()[1]), float(l.split()[2])] for l in vts_d], dtype=np.float32)

    # Gather unique `(xyz, bgr)` corner samples across all triangles
    c_vi = np.empty(len(faces_d) * 3, dtype=np.int32)
    c_ti = np.empty(len(faces_d) * 3, dtype=np.int32)
    for i, fl in enumerate(faces_d):
        for j, tok in enumerate(fl.split()[1:4]):
            sp = tok.split("/")
            c_vi[3 * i + j] = int(sp[0]) - 1
            c_ti[3 * i + j] = int(sp[1]) - 1

    pts_3d = v_d[c_vi]
    uvs = vt_arr[c_ti]
    ix = np.clip(np.round(uvs[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
    iy = np.clip(np.round((1.0 - uvs[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
    sample_bgr = tex_bgr[iy, ix].astype(np.float32)

    # Project surface points into cylindrical coordinates `(r*theta, z)` with periodic wrap in `theta`!
    r_cyl = 0.0255
    ang_s = np.mod(np.arctan2(pts_3d[:, 1], pts_3d[:, 0]), 2.0 * math.pi)
    z_s = pts_3d[:, 2]
    # Replicate +-2*pi wrap strips near seam so `0 <-> 2*pi` has zero discontinuity
    seam_lo = ang_s < 0.25
    seam_hi = ang_s > (2.0 * math.pi - 0.25)
    ang_all = np.concatenate([ang_s, ang_s[seam_lo] + 2.0 * math.pi, ang_s[seam_hi] - 2.0 * math.pi])
    z_all = np.concatenate([z_s, z_s[seam_lo], z_s[seam_hi]])
    bgr_all = np.concatenate([sample_bgr, sample_bgr[seam_lo], sample_bgr[seam_hi]], axis=0)

    tree = cKDTree(np.column_stack([ang_all * r_cyl, z_all]))

    gh, gw = 1024, 1024
    thetas = np.linspace(0.0, 2.0 * math.pi, gw, endpoint=True)
    zs = np.linspace(HEIGHT_M, 0.0, gh, endpoint=True)
    tt, zz = np.meshgrid(thetas, zs)
    dists, idxs = tree.query(np.column_stack([tt.ravel() * r_cyl, zz.ravel()]), k=4, workers=-1)
    w = 1.0 / np.maximum(dists, 1e-5)
    w /= w.sum(axis=1, keepdims=True)
    unwrapped = np.sum(bgr_all[idxs] * w[:, :, None], axis=1).reshape(gh, gw, 3)
    unwrapped_u8 = np.clip(unwrapped, 0, 255).astype(np.uint8)
    return cv2.resize(unwrapped_u8, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def build_bottle_geometry_and_atlas(
    pet_dir: Path,
    sub: Path,
    bottom_bgr: np.ndarray,
    labeled: bool,
    unwrapped_label_bgr: np.ndarray | None = None,
) -> Tuple[Path, Path]:
    """Constructs the exact rigid 3D mesh (`model_clean.obj`) + 4-channel RGBA `texture.png` (`2048x2048`)
    with crisp 10-ribbed dome shoulder (`윗 부분`), 48-tooth knurled red `OTHER` cap, inner 3D white push-pull
    spout, and outer `Ø 2.30 cm` clear `PVC` dust overcap!"""
    im_bare = cv2.imread(str(pet_dir / "IMG_9996.jpg"), cv2.IMREAD_COLOR)
    h_im, w_im = im_bare.shape[:2]
    sx, sy = w_im / 750.0, h_im / 1000.0

    atlas_bgra = np.zeros((2048, 2048, 4), dtype=np.uint8)
    wrap_w = 1598
    u_cols = np.linspace(0.0, 5.0, wrap_w, endpoint=True)
    u_sector = np.abs((u_cols % 1.0) - 0.5)
    rib_rim = np.clip((u_sector - 0.24) / 0.26, 0.0, 1.0) ** 1.4

    # 10-rib shoulder highlight pattern (`z = 0.097 .. 0.1205 m`) matching `IMG_9996.jpg` & `IMG_9990.jpg`!
    u_10 = np.linspace(0.0, 10.0, wrap_w, endpoint=True)
    dome_rib_10 = np.clip((np.abs((u_10 % 1.0) - 0.5) - 0.30) / 0.20, 0.0, 1.0) ** 1.3

    for row_out in range(2048):
        z_frac = 1.0 - (row_out / 2047.0)
        z_m = z_frac * HEIGHT_M
        y_src = int(round((824.0 - z_frac * (824.0 - 58.0)) * sy))
        y_src = max(0, min(h_im - 1, y_src))

        if z_m >= 0.1508:
            # Outer `Ø 2.30 cm` clear `PVC` dust overcap (`겉뚜껑 PVC`): crystal-clear cylindrical sleeve (`A = 88`, rim `A = 145`)
            rim_boost = 55.0 if z_m >= 0.1682 else 0.0
            atlas_bgra[row_out, :wrap_w, :3] = (232, 234, 236)
            atlas_bgra[row_out, :wrap_w, 3] = int(min(165.0, 86.0 + rim_boost))
        elif z_m >= 0.1240:
            # Crimson-red knurled screw cap (`내부뚜껑 OTHER`, `z = 12.40..15.08 cm`) — 100% OPAQUE!
            x0, x1 = int(318 * sx), int(432 * sx)
            strip = im_bare[y_src : y_src + 1, x0:x1]
            sym_tile = np.hstack([strip, strip[:, ::-1]])
            row_bgr = cv2.resize(np.tile(sym_tile, (1, 6, 1)), (wrap_w, 1), interpolation=cv2.INTER_LINEAR)[0]
            atlas_bgra[row_out, :wrap_w, :3] = row_bgr
            atlas_bgra[row_out, :wrap_w, 3] = 255
        elif z_m >= 0.1202:
            # White tamper-evident collar (`z = 12.02..12.40 cm`) — 100% OPAQUE crisp white!
            atlas_bgra[row_out, :wrap_w, :3] = (232, 235, 238)
            atlas_bgra[row_out, :wrap_w, 3] = 255
        elif z_m >= 0.1022 or (not labeled):
            # Thick slightly-translucent frosted PET (`용기 PET`, "살~짝 반투명 느낌" matching `IMG_9996.jpg`!):
            #   ~77..89% milky-frosted opacity (`A = 196..228`) so background only faintly shows through,
            #   preserving the thick molded silvery-white plastic body & recessed 5-gon flutes of `IMG_9996.jpg`!
            if z_m >= 0.0970:
                alpha_row = np.clip(198.0 + 28.0 * dome_rib_10, 192.0, 232.0).astype(np.uint8)
                c_rib = (206.0 + 26.0 * dome_rib_10)[:, None] * np.array([[1.01, 1.01, 1.00]], dtype=np.float32)
            else:
                ring_boost = 0.55 if (z_m < 0.0150 or (0.091 < z_m < 0.098)) else 0.0
                alpha_row = np.clip(194.0 + 28.0 * rib_rim + 18.0 * ring_boost, 190.0, 234.0).astype(np.uint8)
                c_rib = (200.0 + 30.0 * rib_rim + 12.0 * ring_boost)[:, None] * np.array([[1.01, 1.01, 1.00]], dtype=np.float32)
            atlas_bgra[row_out, :wrap_w, :3] = np.clip(c_rib, 0, 255).astype(np.uint8)
            atlas_bgra[row_out, :wrap_w, 3] = alpha_row
        elif z_m >= 0.0065:
            # Labeled version (`z = 0.65 .. 10.22 cm`): 100% OPAQUE 360-deg Pokéball shrink-label (`라벨 PET`)!
            assert unwrapped_label_bgr is not None
            atlas_bgra[row_out, :wrap_w, :3] = unwrapped_label_bgr[row_out, :wrap_w]
            atlas_bgra[row_out, :wrap_w, 3] = 255
        else:
            # Bottom frosted-translucent PET heel below the shrink sleeve (`z < 0.65 cm`)!
            atlas_bgra[row_out, :wrap_w, :3] = (208, 212, 212)
            atlas_bgra[row_out, :wrap_w, 3] = 212

    # Region B (`cols 1620..2030, rows 1620..2030`): Real 10-petal star frosted-translucent PET bottom (`아랫면2.jpg`)!
    b_sz = 410
    bot_resized = cv2.resize(bottom_bgr, (b_sz, b_sz)).astype(np.float32)
    bot_luma = bot_resized.mean(axis=2)
    bot_alpha = np.clip(195.0 + 0.25 * (bot_luma - 105.0), 188.0, 232.0).astype(np.uint8)
    atlas_bgra[1620 : 1620 + b_sz, 1620 : 1620 + b_sz, :3] = bot_resized.astype(np.uint8)
    atlas_bgra[1620 : 1620 + b_sz, 1620 : 1620 + b_sz, 3] = bot_alpha

    # Region C (`cols 1620..2030, rows 40..450`): Top disc of clear `PVC` overcap (`A = 96` glass-clear lid)!
    top_pvc = np.full((b_sz, b_sz, 4), (232, 234, 238, 96), dtype=np.uint8)
    cv2.circle(top_pvc, (b_sz // 2, b_sz // 2), int(b_sz * 0.46), (238, 240, 242, 155), 14, cv2.LINE_AA)
    atlas_bgra[40 : 40 + b_sz, 1620 : 1620 + b_sz] = top_pvc

    # Region D (`cols 1620..2030, rows 500..910`): 100% OPAQUE inner white push-pull spout side & top (`내부 흰색 스파우트`)!
    spout_patch = np.full((b_sz, b_sz, 4), (236, 238, 240, 255), dtype=np.uint8)
    # Subtle red inner valve ring visible at the very tip of the white spout (as seen in `IMG_9990.jpg` & `IMG_9991.jpg`)!
    cv2.circle(spout_patch, (b_sz // 2, b_sz // 2), int(b_sz * 0.34), (85, 78, 205, 255), 22, cv2.LINE_AA)
    cv2.circle(spout_patch, (b_sz // 2, b_sz // 2), int(b_sz * 0.16), (225, 228, 232, 255), -1, cv2.LINE_AA)
    atlas_bgra[500 : 500 + b_sz, 1620 : 1620 + b_sz] = spout_patch

    # Region E (`cols 1620..2030, rows 960..1200`): Pure opaque white sidewall for the 3D inner spout cylinder!
    atlas_bgra[960:1200, 1620 : 1620 + b_sz] = (234, 236, 238, 255)

    tex_path = sub / "texture.png"
    cv2.imwrite(str(tex_path), atlas_bgra)

    # ------------------------------------------------------------------
    # Build Exact Rigid 3D Mesh (`model_clean.obj`)
    # IMPORTANT: Emit the 100% OPAQUE inner 3D white push-pull spout cylinder FIRST in `faces`
    # so the outer translucent `Ø 2.30 cm` `PVC` overcap blends cleanly over it from every angle!
    # ------------------------------------------------------------------
    verts: List[List[float]] = []
    vts: List[str] = []
    faces: List[str] = []

    # Part 1: Inner 3D Opaque White Push-Pull Spout (`r = 0.0081 m`, `z = 0.1505 .. 0.1666 m`)
    n_sp = 40
    r_spout = 0.0081
    z_sp_bot, z_sp_top = 0.1505, 0.1666
    sp_u0, sp_u1 = 1640.0 / 2048.0, 2010.0 / 2048.0
    sp_v_bot, sp_v_top = 1.0 - (1180.0 / 2048.0), 1.0 - (980.0 / 2048.0)

    sp_base_vi = len(verts) + 1
    for z_sp, v_uv in [(z_sp_bot, sp_v_bot), (z_sp_top, sp_v_top)]:
        for k in range(n_sp + 1):
            ang = 2.0 * math.pi * k / float(n_sp)
            verts.append([r_spout * math.cos(ang), r_spout * math.sin(ang), z_sp])
            vts.append(f"vt {sp_u0 + (sp_u1 - sp_u0) * (k / float(n_sp)):.6f} {v_uv:.6f}")

    sp_cols = n_sp + 1
    for k in range(n_sp):
        i00 = sp_base_vi + k
        i01 = sp_base_vi + k + 1
        i10 = sp_base_vi + sp_cols + k
        i11 = sp_base_vi + sp_cols + k + 1
        faces.append(f"f {i00}/{i00} {i01}/{i01} {i11}/{i11}")
        faces.append(f"f {i00}/{i00} {i11}/{i11} {i10}/{i10}")

    # Spout top disc mapped to Region D (`cols 1620..2030, rows 500..910` -> `du_c = 1825/2048, dv_c = 1 - 705/2048`)
    du_c, dv_c, du_r = 1825.0 / 2048.0, 1.0 - (705.0 / 2048.0), 0.092
    sp_top_c_vi = len(verts) + 1
    verts.append([0.0, 0.0, z_sp_top])
    vts.append(f"vt {du_c:.6f} {dv_c:.6f}")
    sp_top_c_ti = len(vts)
    sp_ring_ti: List[int] = []
    for k in range(sp_cols):
        vx, vy, _ = verts[(sp_base_vi - 1) + sp_cols + k]
        vts.append(f"vt {du_c + (vx / r_spout) * du_r:.6f} {dv_c + (vy / r_spout) * du_r:.6f}")
        sp_ring_ti.append(len(vts))
    for k in range(n_sp):
        t0_v = sp_base_vi + sp_cols + k
        t1_v = sp_base_vi + sp_cols + k + 1
        faces.append(f"f {sp_top_c_vi}/{sp_top_c_ti} {t0_v}/{sp_ring_ti[k]} {t1_v}/{sp_ring_ti[k+1]}")

    # Part 2: Main Outer Shell (`z = 0.0000 .. 0.1700 m`, `n_seg = 100`, `n_rings = 104`)
    n_seg = 100
    cols = n_seg + 1
    r_circum = 0.5 * BODY_DIAM_M      # 0.0264 m (5.28 cm)
    r_overcap = 0.5 * OVERCAP_DIAM_M  # 0.0115 m (2.30 cm)
    z_grid = np.linspace(0.0, HEIGHT_M, 104)
    shell_base_vi = len(verts) + 1

    def pentagonal_factor(theta: float) -> Tuple[float, float]:
        sector = 2.0 * math.pi / 5.0
        u = ((theta % sector) / sector) - 0.5
        corner_prox = (2.0 * abs(u)) ** 2.4
        r_ratio = 0.914 + 0.086 * corner_prox
        flute_in = max(0.0, 1.0 - (abs(u) / 0.30) ** 4.0)
        # Shrink-film sleeve bridges tautly across the 5 recessed flutes (`0.35 mm` taut film dip vs `2.0 mm` bare flute!)
        flute_depth = (0.00035 if labeled else 0.0020) * flute_in
        return r_ratio, flute_depth

    for z in z_grid:
        zf = float(z / HEIGHT_M)
        w_dome_rib = 0.0
        if z < 0.005:
            t = z / 0.005
            r_base = r_circum * (0.82 + 0.18 * math.sqrt(max(0.0, t)))
            w_pent, w_flute, w_knurl = 0.25 * t, 0.0, 0.0
        elif z < 0.015:
            groove = math.exp(-0.5 * ((z - 0.0135) / 0.0018) ** 2)
            r_base = r_circum * (1.0 - (0.010 if labeled else 0.035) * groove)
            w_pent, w_flute, w_knurl = 0.65, 0.0, 0.0
        elif z < 0.093:
            r_base = r_circum * (1.004 if labeled else 1.0)
            w_pent = 1.0
            f_bot = 1.0 / (1.0 + math.exp(-(z - 0.021) / 0.0015))
            f_top = 1.0 / (1.0 + math.exp((z - 0.087) / 0.0015))
            w_flute = f_bot * f_top
            w_knurl = 0.0
        elif z < 0.097:
            groove = math.exp(-0.5 * ((z - 0.095) / 0.0016) ** 2)
            r_base = r_circum * (0.99 - (0.012 if labeled else 0.030) * groove)
            w_pent, w_flute, w_knurl = 0.6 * (0.097 - z) / 0.004, 0.0, 0.0
        elif z < 0.1205:
            # Rigid thick clear PET dome shoulder (`윗 부분`) with 10 subtle vertical structural ribs!
            s = (z - 0.097) / (0.1205 - 0.097)
            r_base = 0.0138 + (r_circum * 0.98 - 0.0138) * math.cos(0.5 * math.pi * s) ** 0.78
            w_pent, w_flute, w_knurl = 0.0, 0.0, 0.0
            w_dome_rib = math.sin(math.pi * max(0.0, min(1.0, (z - 0.098) / 0.019)))
        elif z < 0.1240:
            # Crisp white tamper collar ring (`Ø 2.96 cm`)
            r_base = 0.0148
            w_pent, w_flute, w_knurl = 0.0, 0.0, 0.0
        elif z < 0.1455:
            # Rigid crimson-red knurled screw cap (`내부뚜껑 OTHER`, `Ø 3.00 cm`)
            r_base = 0.0150
            w_pent, w_flute, w_knurl = 0.0, 0.0, 1.0
        elif z < 0.1508:
            # Stepped red ratchet ring (`Ø 2.54 cm`)
            s = (z - 0.1455) / (0.1508 - 0.1455)
            r_base = 0.0150 * (1.0 - math.pow(s, 0.6)) + 0.0126 * math.pow(s, 0.6)
            w_pent, w_flute, w_knurl = 0.0, 0.0, 0.55 * (1.0 - 0.5 * s)
        else:
            # Exact `Ø 2.30 cm` (`r = 0.0115 m`) rigid cylindrical clear `PVC` dust overcap (`겉뚜껑 PVC`)!
            r_base = r_overcap
            w_pent, w_flute, w_knurl = 0.0, 0.0, 0.0

        for ic in range(cols):
            frac_u = ic / float(n_seg)
            ang = 2.0 * math.pi * frac_u
            p_ratio, fl_depth = pentagonal_factor(ang)
            r = r_base * (1.0 - w_pent * (1.0 - p_ratio)) - w_flute * fl_depth
            if w_dome_rib > 0.0:
                r += 0.00035 * w_dome_rib * math.cos(10.0 * ang)
            if w_knurl > 0.0:
                r += 0.00030 * w_knurl * math.cos(50.0 * ang)
            verts.append([r * math.cos(ang), r * math.sin(ang), float(z)])
            vts.append(f"vt {frac_u * (1597.0 / 2047.0):.6f} {zf:.6f}")

    n_rings = len(z_grid)
    for ir in range(n_rings - 1):
        for ic in range(n_seg):
            i00 = shell_base_vi + ir * cols + ic
            i01 = shell_base_vi + ir * cols + ic + 1
            i10 = shell_base_vi + (ir + 1) * cols + ic
            i11 = shell_base_vi + (ir + 1) * cols + ic + 1
            faces.append(f"f {i00}/{i00} {i01}/{i01} {i11}/{i11}")
            faces.append(f"f {i00}/{i00} {i11}/{i11} {i10}/{i10}")

    # Bottom 10-petal star disc mapped to Region B
    bu_c, bv_c, bu_r = 1825.0 / 2048.0, 1.0 - (1825.0 / 2048.0), 0.094
    bot_center_vi = len(verts) + 1
    verts.append([0.0, 0.0, 0.0])
    vts.append(f"vt {bu_c:.6f} {bv_c:.6f}")
    bot_center_ti = len(vts)
    bot_ring_ti: List[int] = []
    r_b0 = max(1e-5, math.hypot(verts[shell_base_vi - 1][0], verts[shell_base_vi - 1][1]))
    for ic in range(cols):
        vx, vy, _ = verts[(shell_base_vi - 1) + ic]
        vts.append(f"vt {bu_c + (vx / r_b0) * bu_r:.6f} {bv_c + (vy / r_b0) * bu_r:.6f}")
        bot_ring_ti.append(len(vts))
    for ic in range(n_seg):
        b0_v = shell_base_vi + ic
        b1_v = shell_base_vi + ic + 1
        faces.append(f"f {bot_center_vi}/{bot_center_ti} {b1_v}/{bot_ring_ti[ic+1]} {b0_v}/{bot_ring_ti[ic]}")

    # Outer `PVC` overcap top disc mapped to Region C
    tu_c, tv_c, tu_r = 1825.0 / 2048.0, 1.0 - (245.0 / 2048.0), 0.094
    top_center_vi = len(verts) + 1
    verts.append([0.0, 0.0, HEIGHT_M])
    vts.append(f"vt {tu_c:.6f} {tv_c:.6f}")
    top_center_ti = len(vts)
    top_ring_ti: List[int] = []
    top_ring_v0 = (shell_base_vi - 1) + (n_rings - 1) * cols
    for ic in range(cols):
        vx, vy, _ = verts[top_ring_v0 + ic]
        vts.append(f"vt {tu_c + (vx / r_overcap) * tu_r:.6f} {tv_c + (vy / r_overcap) * tu_r:.6f}")
        top_ring_ti.append(len(vts))
    for ic in range(n_seg):
        t0_v = top_ring_v0 + 1 + ic
        t1_v = top_ring_v0 + 2 + ic
        faces.append(f"f {top_center_vi}/{top_center_ti} {t0_v}/{top_ring_ti[ic]} {t1_v}/{top_ring_ti[ic+1]}")

    v_arr = np.array(verts, dtype=np.float64)
    clean_obj = sub / "model_clean.obj"
    write_obj_with_crease_normals(clean_obj, v_arr, vts, faces, crease_deg=40.0)
    return clean_obj, tex_path


def main() -> None:
    pet_dir = Path("/home/jje5976/Downloads/assets/pet")
    out_root = REPO_ROOT / "logs/opensource_trash_assets"
    bottom_bgr = extract_bottom_star_disc(pet_dir, out_size=512)
    unwrapped_label = unwrap_label_from_glb(pet_dir, out_w=1598, out_h=2048)

    # Clear any stale CoACD cache for old deformed Pokemon meshes
    coacd_dir = out_root / "_coacd_cache"
    if coacd_dir.exists():
        for old_p in coacd_dir.glob("*real_pokemon_soda*"):
            if old_p.is_dir():
                shutil.rmtree(old_p)
            else:
                old_p.unlink(missing_ok=True)

    entries = []
    for name, source_tag, labeled, friction_val in [
        ("real_pokemon_soda_labeled", "User_Real_Pokemon_PET_Labeled_Rigid", True, 0.42),
        ("real_pokemon_soda_clear", "User_Real_Pokemon_PET_Clear_Rigid", False, 0.30),
    ]:
        sub = out_root / name
        if sub.exists():
            shutil.rmtree(sub)
        sub.mkdir(parents=True, exist_ok=True)
        clean_obj, tex_path = build_bottle_geometry_and_atlas(
            pet_dir, sub, bottom_bgr, labeled=labeled, unwrapped_label_bgr=(unwrapped_label if labeled else None)
        )
        # Thick 35g rigid molded container: ALL deformation slots point strictly to `model_clean.obj`!
        paths = {mode: str(clean_obj) for mode in ALL_DEFORM_MODES}
        entries.append(
            {
                "name": name,
                "source": source_tag,
                "meshes": paths,
                "texture_path": str(tex_path),
                "height_m": HEIGHT_M,
                "minor_width_m": 0.0502 if labeled else 0.0495,
                "mass_kg": MASS_KG,
                "friction": friction_val,
                "restitution": 0.25,
                "contact_stiffness_npm": 38000.0,  # Stiff 3.8e4 N/m (within 1e4..5e4 N/m spec) for thick rigid PET!
                "contact_damping_nspm": 280.0,
                "rgba": [1.0, 1.0, 1.0, 1.0],
                "alpha_blend": True,               # Enables translucent bare shoulder + clear 2.3cm PVC overcap over 3D white spout!
                "rigid_only": True,                # Thick 35g 5-gon PET + rigid dome/cap: NEVER crushes!
                "specular": 0.90,
                "shininess": 0.86,
            }
        )

    manifest_p = out_root / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["pet_bottle"] = [
        e for e in manifest["pet_bottle"] if e["name"] not in ("real_pokemon_soda_labeled", "real_pokemon_soda_clear")
    ]
    for _ in range(3):
        manifest["pet_bottle"].insert(0, entries[1])
        manifest["pet_bottle"].insert(0, entries[0])

    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[OK] Rebuilt rigid `real_pokemon_soda_labeled` & `real_pokemon_soda_clear` (100% rigid body + crisp 3D upper cap)!")


if __name__ == "__main__":
    main()
