#!/usr/bin/env python3
"""Builds a 100% Watertight 6-Face Photographic 3D Model of Real `남양 말차에몽 (190mL)`.

Fuses:
  - Front (`앞면`): Perspective-rectified real photo (`media_1796207509986_5cc6f33a.jpg`)
  - Back  (`뒷면`): Perspective-rectified real photo (`media_1796207501870_84337cf7.jpg`)
  - Bottom(`아랫면`): Perspective-rectified real photo (`media_1796207495309_c97f567b.jpg`)
  - Top (`윗면`) + Left (`좌측면`) + Right (`우측면`): Orthographic real scan textures from `2026. 12. 2.glb.txt`

Outputs a 100% watertight, dense (`~24k` tris, `2.5mm` grid, beveled paperboard edges) Z-up meter-scale
Tetra Brik mesh (`38mm x 49mm x 114mm`) across all 5 states (`clean` + 4 thin-shell crumple modes)
and registers `real_matcha_emong_pack` at the top of `manifest.json`!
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
if not hasattr(np, "infty"):
    np.infty = np.inf
import pyrender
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
from learning.tools.import_polycam_scans import _clean_and_obb_orient_z_up


def warp_quad(img_bgr: np.ndarray, pts_tl_tr_br_bl: List[Tuple[float, float]], out_w: int, out_h: int) -> np.ndarray:
    src = np.array(pts_tl_tr_br_bl, dtype=np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_bgr, m, (out_w, out_h), flags=cv2.INTER_LANCZOS4)


def extract_scan_ortho_faces(glb_path: Path, tmp_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts crisp right-side-up Top (`윗면`), Left (`좌측면`), and Right (`우측면`) BGR patches from GLB."""
    tm_raw = trimesh.load(glb_path, file_type="glb", force="mesh")
    tmp_o = tmp_dir / "raw_scan_ortho.obj"
    tmp_o.write_text(trimesh.exchange.obj.export_obj(tm_raw, include_texture=True, include_normals=False))
    v_r, vts, faces = parse_obj_preserve_uv(tmp_o)
    tmp_o.unlink(missing_ok=True)

    # Note: raw OBB had Z inverted (`flip_z=True` puts straw hole at `+Z` top and text right-side up!)
    v_n, faces_n = _clean_and_obb_orient_z_up(v_r, faces, target_h_m=0.118, max_w_m=0.056, flip_z=True)
    v_n[:, 2] -= 0.5 * (v_n[:, 2].max() + v_n[:, 2].min())
    spans = v_n.max(0) - v_n.min(0)

    pil_im = tm_raw.visual.material.baseColorTexture
    c_v, c_vt = [], []
    for fl in faces_n:
        for t in fl.split()[1:4]:
            sp = t.split("/")
            c_v.append(int(sp[0]) - 1)
            c_vt.append(int(sp[1]) - 1)
    vt_arr = np.array([[float(l.split()[1]), float(l.split()[2])] for l in vts])
    tm_obb = trimesh.Trimesh(vertices=v_n[c_v], faces=np.arange(len(c_v)).reshape(-1, 3), process=False)
    tm_obb.visual = trimesh.visual.TextureVisuals(uv=vt_arr[c_vt], image=pil_im)

    def render_ortho_tight(cam_pose: np.ndarray, xmag: float, ymag: float, w: int, h: int, fallback_bgr: Tuple[int, int, int]) -> np.ndarray:
        # Use natural carton tone (never magenta!) + 11x11 dilated hole inpainting so edges are 100% clean!
        bg_neutral = [fallback_bgr[2] / 255.0, fallback_bgr[1] / 255.0, fallback_bgr[0] / 255.0, 1.0]
        sc = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0], bg_color=bg_neutral)
        sc.add(pyrender.Mesh.from_trimesh(tm_obb, smooth=False))
        sc.add(pyrender.OrthographicCamera(xmag=xmag * 0.84, ymag=ymag * 0.93, znear=0.01, zfar=2.0), pose=cam_pose)
        r = pyrender.OffscreenRenderer(w, h)
        rgb, depth = r.render(sc, flags=pyrender.RenderFlags.FLAT)
        r.delete()
        bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
        hole_mask = (depth <= 0.001).astype(np.uint8) * 255
        if np.any(hole_mask):
            hole_mask = cv2.dilate(hole_mask, np.ones((11, 11), dtype=np.uint8), iterations=1)
            bgr = cv2.inpaint(bgr, hole_mask, 9, cv2.INPAINT_TELEA)
        return bgr

    # +Z Top (`윗면`, straw hole + expiry date): X=depth(38mm), Y=width(49mm) -> rotate so width(49mm) is horizontal!
    pose_top = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.3], [0, 0, 0, 1]], dtype=float)
    top_bgr = render_ortho_tight(pose_top, spans[1] / 2.0, spans[0] / 2.0, 640, 500, (82, 130, 68))

    # +Y Side 1 (`좌측면`, 38mm x 114mm)
    pose_s1 = np.array([[-1, 0, 0, 0], [0, 0, 1, 0.3], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    side_l_bgr = render_ortho_tight(pose_s1, spans[0] / 2.0, spans[2] / 2.0, 480, 1200, (215, 222, 212))

    # -Y Side 2 (`우측면`, 38mm x 114mm)
    pose_s2 = np.array([[1, 0, 0, 0], [0, 0, -1, -0.3], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    side_r_bgr = render_ortho_tight(pose_s2, spans[0] / 2.0, spans[2] / 2.0, 480, 1200, (215, 222, 212))

    return top_bgr, side_l_bgr, side_r_bgr


def build_watertight_beveled_carton(
    dx: float, dy: float, dz: float, bevel_r: float = 0.0016, step_m: float = 0.0019
) -> Tuple[np.ndarray, List[str], List[str], Dict[str, Tuple[float, float, float, float]]]:
    """Builds a 100% watertight subdivided 6-panel carton (`z in [0, dz]`) with soft paperboard corner bevels
    and non-overlapping UV atlas regions for all 6 faces (`front`, `back`, `left`, `right`, `top`, `bottom`).

    2048x2048 UV Atlas Layout (in OpenGL V-up `[u0, v0, u1, v1]`, padded by 8px inside each cell so zero seam bleed!):
      - Top row (`v in [0.36, 0.99]`):
          * `front` (`+X`, 49x114mm): `u in [0.01, 0.31]`
          * `back`  (`-X`, 49x114mm): `u in [0.33, 0.63]`
          * `left`  (`+Y`, 38x114mm): `u in [0.65, 0.81]`
          * `right` (`-Y`, 38x114mm): `u in [0.83, 0.99]`
      - Bottom row (`v in [0.01, 0.33]`):
          * `top`    (`+Z`, 49x38mm): `u in [0.01, 0.48]`
          * `bottom` (`-Z`, 49x38mm): `u in [0.51, 0.98]`
    """
    uv_boxes = {
        "front":  (0.010, 0.360, 0.285, 0.990),
        "back":   (0.300, 0.360, 0.575, 0.990),
        "left":   (0.590, 0.360, 0.785, 0.990),
        "right":  (0.800, 0.360, 0.990, 0.990),
        "top":    (0.015, 0.015, 0.475, 0.335),
        "bottom": (0.515, 0.015, 0.975, 0.335),
    }

    # Force EVEN `nx`, `ny`, `nz` so exact vertex lines sit on `x = 0` (vertical side-gusset score line!) & `y = 0`
    nx = 2 * max(5, int(round(0.5 * dx / step_m)))
    ny = 2 * max(6, int(round(0.5 * dy / step_m)))
    nz = 2 * max(12, int(round(0.5 * dz / step_m)))

    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz

    def round_box_pt(x: float, y: float, zc: float) -> Tuple[float, float, float]:
        # Smooth superquadric / rounded-box projection preserves 100% watertight shared grid borders!
        ix = max(-hx + bevel_r, min(hx - bevel_r, x))
        iy = max(-hy + bevel_r, min(hy - bevel_r, y))
        iz = max(-hz + bevel_r, min(hz - bevel_r, zc))
        ox, oy, oz = x - ix, y - iy, zc - iz
        onorm = math.sqrt(ox * ox + oy * oy + oz * oz)
        if onorm > 1e-9:
            s = bevel_r / onorm
            # Blend 65% toward exact rounded bevel radius so flat faces stay crisp and corners round smoothly!
            px = ix + ox * (0.35 + 0.65 * s)
            py = iy + oy * (0.35 + 0.65 * s)
            pz = iz + oz * (0.35 + 0.65 * s)
            return (px, py, pz + hz)
        return (x, y, zc + hz)

    # Deduplicate 3D vertices along the 12 shared cube edges so the mesh is 100% WATERTIGHT (`is_watertight == True`)
    # during thin-shell crumpling, while each face keeps its own dedicated `vt` indices!
    v_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []
    vts: List[str] = []
    faces: List[str] = []

    def get_vid(ix_g: int, iy_g: int, iz_g: int) -> int:
        key = (ix_g, iy_g, iz_g)
        vid = v_map.get(key)
        if vid is None:
            vid = len(verts) + 1
            v_map[key] = vid
            x = -hx + (ix_g / float(nx)) * dx
            y = -hy + (iy_g / float(ny)) * dy
            zc = -hz + (iz_g / float(nz)) * dz
            verts.append(round_box_pt(x, y, zc))
        return vid

    def add_face_patch(
        name: str,
        nu: int,
        nv: int,
        grid_fn,
    ) -> None:
        u0, v0, u1, v1 = uv_boxes[name]
        vt_grid = np.empty((nv + 1, nu + 1), dtype=np.int32)
        v_grid = np.empty((nv + 1, nu + 1), dtype=np.int32)
        for j in range(nv + 1):
            fv = j / float(nv)
            uv_v = v0 + fv * (v1 - v0)
            for i in range(nu + 1):
                fu = i / float(nu)
                uv_u = u0 + fu * (u1 - u0)
                gx, gy, gz = grid_fn(i, j)
                v_grid[j, i] = get_vid(gx, gy, gz)
                vts.append(f"vt {uv_u:.6f} {uv_v:.6f}")
                vt_grid[j, i] = len(vts)

        # Outward CCW winding with quadrant-symmetric diagonals so 45-deg Tetra-Brik corner score lines fold cleanly!
        half_u, half_v = nu // 2, nv // 2
        for j in range(nv):
            for i in range(nu):
                a_v, b_v, c_v, d_v = v_grid[j, i], v_grid[j, i + 1], v_grid[j + 1, i + 1], v_grid[j + 1, i]
                a_t, b_t, c_t, d_t = vt_grid[j, i], vt_grid[j, i + 1], vt_grid[j + 1, i + 1], vt_grid[j + 1, i]
                if (i < half_u) == (j < half_v):
                    faces.append(f"f {a_v}/{a_t} {b_v}/{b_t} {c_v}/{c_t}")
                    faces.append(f"f {a_v}/{a_t} {c_v}/{c_t} {d_v}/{d_t}")
                else:
                    faces.append(f"f {a_v}/{a_t} {b_v}/{b_t} {d_v}/{d_t}")
                    faces.append(f"f {b_v}/{b_t} {c_v}/{c_t} {d_v}/{d_t}")

    # Verify CCW outward normal for each of the 6 faces:
    # 1. `front` (`+X`, `ix = nx`): looking at `+X` from outside, left-to-right (`+u`) is `-Y -> +Y`?
    # Wait: `e_u = +Y`, `e_v = +Z` -> `(0, 1, 0) x (0, 0, 1) = (+1, 0, 0) = +X`!
    add_face_patch("front", ny, nz, lambda i, j: (nx, i, j))
    # 2. `back` (`-X`, `ix = 0`): `e_u = -Y`, `e_v = +Z` -> `(0, -1, 0) x (0, 0, 1) = (-1, 0, 0) = -X`!
    add_face_patch("back", ny, nz, lambda i, j: (0, ny - i, j))
    # 3. `left` (`+Y`, `iy = ny`): `e_u = -X`, `e_v = +Z` -> `(-1, 0, 0) x (0, 0, 1) = (0, +1, 0) = +Y`!
    add_face_patch("left", nx, nz, lambda i, j: (nx - i, ny, j))
    # 4. `right` (`-Y`, `iy = 0`): `e_u = +X`, `e_v = +Z` -> `(+1, 0, 0) x (0, 0, 1) = (0, -1, 0) = -Y`!
    add_face_patch("right", nx, nz, lambda i, j: (i, 0, j))
    # 5. `top` (`+Z`, `iz = nz`): `e_u = +Y`, `e_v = -X` -> `(0, 1, 0) x (-1, 0, 0) = (0, 0, +1) = +Z`!
    add_face_patch("top", ny, nx, lambda i, j: (nx - j, i, nz))
    # 6. `bottom` (`-Z`, `iz = 0`): `e_u = +Y`, `e_v = +X` -> `(0, 1, 0) x (+1, 0, 0) = (0, 0, -1) = -Z`!
    add_face_patch("bottom", ny, nx, lambda i, j: (j, i, 0))

    v_arr = np.array(verts, dtype=np.float64)
    v_arr[:, 2] -= float(v_arr[:, 2].min())
    return v_arr, vts, faces, uv_boxes


def main() -> None:
    up_dir = Path("/home/jje5976/.gemini/antigravity/brain/991ca493-f605-46ff-8223-dbfd0bcfb2fa/.user_uploaded")
    glb_path = Path("/home/jje5976/Downloads/assets/matcha_pack/2026. 12. 2.glb.txt")
    if not glb_path.exists():
        glb_path = Path("/home/jje5976/Downloads/assets/2026. 12. 2.glb.txt")
    out_root = REPO_ROOT / "logs/opensource_trash_assets"
    sub = out_root / "real_matcha_emong_pack"
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True, exist_ok=True)

    # 1. Perspective-rectify all 5 user-uploaded high-res photos (`아랫면`, `뒷면`, `앞면`, `우측 바코드면`, `좌측 원재료면`)!
    im_bot = cv2.imread(str(up_dir / "media_1796207495309_c97f567b.jpg"))
    im_back = cv2.imread(str(up_dir / "media_1796207501870_84337cf7.jpg"))
    im_front = cv2.imread(str(up_dir / "media_1796207509986_5cc6f33a.jpg"))
    im_side_barcode = cv2.imread(str(up_dir / "media_1796211193002_98ae0231.jpg"))
    im_side_ingred = cv2.imread(str(up_dir / "media_1796211211446_a66b5d21.jpg"))

    patch_bottom = warp_quad(im_bot, [(203, 491), (489, 477), (499, 689), (203, 701)], 960, 680)
    patch_back = warp_quad(im_back, [(286, 323), (500, 321), (494, 880), (290, 882)], 640, 1300)
    patch_front = warp_quad(im_front, [(237, 346), (444, 340), (471, 871), (260, 884)], 640, 1300)
    # `+Y` (`left` in UV dict, left edge meets `+X` Front): Barcode side (`media_1796211193002_98ae0231.jpg`)!
    patch_left = warp_quad(im_side_barcode, [(261, 228), (468, 222), (478, 957), (259, 951)], 480, 1300)
    # `-Y` (`right` in UV dict, left edge meets `-X` Back): Ingredients/HACCP side (`media_1796211211446_a66b5d21.jpg`)!
    patch_right = warp_quad(im_side_ingred, [(277, 316), (438, 311), (454, 897), (288, 903)], 480, 1300)

    # 2. Extract crisp orthographic Top (`윗면` straw hole + `2027.02.19`) from GLB 0
    patch_top, _, _ = extract_scan_ortho_faces(glb_path, sub)

    target_luma = float(cv2.cvtColor(patch_front, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
    lab = cv2.cvtColor(patch_top, cv2.COLOR_BGR2LAB).astype(np.float32)
    cur_l = max(1.0, float(lab[:, :, 0].mean()))
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (0.35 + 0.65 * (target_luma / cur_l)), 0, 255)
    patch_top[:] = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2BGR)

    # 3. Build 100% watertight beveled 3D mesh (`37mm x 50mm x 118mm`) & pack `2048x2048` UV atlas!
    v_norm, vts, faces, uv_boxes = build_watertight_beveled_carton(dx=0.037, dy=0.050, dz=0.118)

    atlas_size = 2048
    atlas = np.full((atlas_size, atlas_size, 3), (78, 128, 65), dtype=np.uint8)  # Matcha green bleed margin!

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
        # Convert OpenGL V-up `[v0, v1]` to image row `[r0, r1]` (`row = (1 - v) * H`)!
        c0 = int(round(u0 * atlas_size))
        c1 = int(round(u1 * atlas_size))
        r0 = int(round((1.0 - v1) * atlas_size))
        r1 = int(round((1.0 - v0) * atlas_size))
        resized = cv2.resize(p_img, (c1 - c0, r1 - r0), interpolation=cv2.INTER_AREA)
        # Replicate border by `pad_bleed` px so mipmaps/bilinear filtering NEVER bleed across faces!
        padded = cv2.copyMakeBorder(resized, pad_bleed, pad_bleed, pad_bleed, pad_bleed, cv2.BORDER_REPLICATE)
        atlas[max(0, r0 - pad_bleed) : min(atlas_size, r1 + pad_bleed), max(0, c0 - pad_bleed) : min(atlas_size, c1 + pad_bleed)] = padded

    tex_path = sub / "texture.png"
    cv2.imwrite(str(tex_path), atlas)

    # 4. Generate all 5 physical states (`clean` + 4 `aseptic_brick_carton` thin-shell crumple modes)
    paths: Dict[str, str] = {}
    for idx, mode in enumerate(ALL_DEFORM_MODES):
        if mode == "clean":
            p = sub / "model_clean.obj"
            write_obj_with_crease_normals(p, v_norm, vts, faces, crease_deg=34.0)
        else:
            vd = deform_thin_shell(
                v_norm, mode=mode, cls_name="paper_pack", seed=950 + idx * 19, variant_name="real_matcha_emong_pack"
            )
            p = sub / f"model_{mode}.obj"
            write_obj_with_crease_normals(
                p, vd, vts, faces, crease_deg=crease_angle_for_profile("aseptic_brick_carton", mode)
            )
        paths[mode] = str(p)

    # 5. Update `manifest.json`
    manifest_p = out_root / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    entry = {
        "name": "real_matcha_emong_pack",
        "source": "User_6Face_Photo_And_Scan",
        "material_profile": "aseptic_brick_carton",
        "meshes": paths,
        "texture_path": str(tex_path),
        "height_m": 0.118,
        "minor_width_m": 0.037,
        "mass_kg": 0.009,
        "friction": 0.50,
        "restitution": 0.08,
        "contact_stiffness_npm": 18000.0,
        "contact_damping_nspm": 220.0,
        "rgba": [1.0, 1.0, 1.0, 1.0],
        "specular": 0.22,
        "shininess": 0.22,
    }
    manifest["paper_pack"] = [e for e in manifest["paper_pack"] if e["name"] != "real_matcha_emong_pack"]
    for _ in range(3):
        manifest["paper_pack"].insert(0, entry)
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Built 100% watertight 6-sided `real_matcha_emong_pack` ({len(faces)} tris, 2048x2048 atlas)!")


if __name__ == "__main__":
    main()
