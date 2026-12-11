#!/usr/bin/env python3
"""Isaac Sim 6.2 GUI + PhysX Verification Demo for V7 `P4: Wall/Divider-Constrained Pick`.

Demonstrates and quantitatively verifies all 3 physical regimes of wall-adjacent floor trash in the
Project 3 Arena (380 mm walls) under 100% sensor-driven control (Wrist-D435 3D Depth + Wheel Encoder Odometry)
and full per-physics-step URDF/STL geometry, reverse-grant safety, and stability auditing:
  - P4-1 (Perpendicular / Oblique to Wall) : Depth-localized PCA axis + Free-End Grasp Shift + Shallow Pitch (46 deg)
                                             keeping the URDF Wrist-D435 housing >90 mm off the wall and full-STL
                                             finger vertices >15 mm off the floor.
  - P4-2 (Parallel Near-Wall, gap ~35 mm)  : Depth-localized Along-Wall Open-Ray Approach (wall on `-Y_base` right,
                                             camera inward of carton), shallow 44-deg wrist pitch pulling `link5` +
                                             90 mm D435 housing behind TCP for collision-free jaw entry.
  - P4-3 (Flush Parallel Wall-Hug, gap 2mm): Unified `ReverseGrant`-Gated Arm-Fixed + Chassis-Move 2-Stage Policy:
                                             * Adversarial Guard Subtests: persistent blockage -> `HOLD_BLOCKED` with
                                               0 reverse wheel commands; 7 mm micro-reverse blocked; occluded-track hold.
                                             * Step 0: Empty-gripper tucked Rear 3D Depth check (`LOOK_REAR_Q` inside
                                               rear bumper -> zero self-finger occlusion/phantom) detects 70 mm low
                                               box at ~36 mm: holds 0.000 m/s at exact 1.000 s sim-time cadence, then
                                               authorizes clamped `ReverseGrant` honoring full >=55.0 mm standstill reserve.
                                             * Step 1: Forward-depth-gated horizontal chassis glide (arm locked) ->
                                               bit-identical non-wrist lock (`0.000 deg` target delta) wrist-only curl ->
                                               `ReverseGrant`-enforced arm-fixed reverse pull.
                                             * Step 2: 1.000 s rear-depth clear wait -> forward-depth-gated L-path
                                               (exact segment-to-OBB wheel/chassis clearance) -> full 3D `(X, Y, Z)`
                                               depth point-cloud re-localization -> ray-aligned arm-fixed glide ->
                                               post-settle lift retention check!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIM_DIR.parent
sys.path.insert(0, str(REPO_DIR / "learning" / "synth"))
from arm_ik_py import ArmIk  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="Run without GUI window")
    ap.add_argument("--keep-open", action="store_true", help="Keep GUI window open until manually closed")
    ap.add_argument("--hold-end-s", type=float, default=3.0, help="Seconds to hold GUI open at end (when not --keep-open)")
    ap.add_argument("--out-dir", type=Path, default=REPO_DIR / "logs" / "p4_wall_demo", help="Directory for snapshots & metrics")
    ap.add_argument("--no-video", action="store_true", help="Disable 30 FPS H.264 MP4 recording")
    return ap.parse_args()


def atomic_write_json(target_path: Path, payload: dict) -> None:
    """Crash-safe atomic JSON write (`tmp -> flush + fsync -> os.replace`) preventing truncated/corrupt JSON."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target_path.stem + "_", suffix=".tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        data = json.dumps(payload, indent=2).encode("utf-8")
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def classify_suite_status(res: dict) -> str:
    if res.get("exception") or res.get("decision_exposures_archive_error"):
        return "FAILED_WITH_EXCEPTION"
    arc_file_str = str(res.get("decision_exposures_archive_file", "")).strip()
    arc_path = Path(arc_file_str) if arc_file_str else None
    arc_on_disk_ok = bool(arc_path is not None and arc_path.is_file() and arc_path.stat().st_size > 256)
    ok = (
        res.get("P4_1_perpendicular_free_end", {}).get("success") is True
        and res.get("P4_2_parallel_along_wall", {}).get("success") is True
        and res.get("P4_3a_guard_adversarial_subtests", {}).get("all_passed") is True
        and res.get("P4_3_flush_wedge_then_pick", {}).get("success") is True
        and arc_on_disk_ok
        and len(res.get("decision_exposures_archived_arrays", [])) >= 20
    )
    return "COMPLETED_OK" if ok else "COMPLETED_CHECK_FAILED"


def finalize_and_persist_suite_results(
    target_path: Path, res: dict, exc: BaseException | None = None, tb_str: str | None = None
) -> str:
    """Shared crash-safe production finalizer used by BOTH `main()`/`_run_p4_suite()` AND lifecycle overwrite tests."""
    if exc is not None:
        res["status"] = "FAILED_WITH_EXCEPTION"
        res["exception"] = repr(exc)
        if tb_str:
            res["traceback"] = tb_str
    elif res.get("status") not in ("FAILED_WITH_EXCEPTION",):
        res["status"] = classify_suite_status(res)
    atomic_write_json(target_path, res)
    return str(res["status"])


args = parse_args()
BOOT_RUN_ID = f"p4_{int(time.time() * 1000)}"
BOOT_OUT_DIR = args.out_dir.resolve()
BOOT_OUT_DIR.mkdir(parents=True, exist_ok=True)
# Write crash-safe IN_PROGRESS marker FIRST so even a purge failure or Kit startup crash overwrites any prior success!
atomic_write_json(
    BOOT_OUT_DIR / "results.json",
    {
        "run_id": BOOT_RUN_ID,
        "status": "IN_PROGRESS",
        "P4_3_live_trace": {
            "terminal_phase": "booting_simulation_app",
            "rear_depth_poll_log": [],
            "adv_rear_depth_poll_log": [],
            "forward_depth_gate_log": [],
            "turn_grant_log": [],
            "wheel_cmd_trace_summary": {"reverse_ticks": 0, "turn_ticks": 0, "forward_ticks": 0},
            "adversarial_wheel_cmd_trace_summary": {"reverse_ticks": 0, "turn_ticks": 0, "forward_ticks": 0},
            "stage1c_hold_correction_ticks": {"reverse_ticks": 0, "forward_ticks": 0, "zero_ticks": 0, "yaw_ticks": 0},
        },
    },
)
# Purge ALL stale visual/archive artifacts (*.png, *.mp4, *.npz) BEFORE SimulationApp starts (failing closed on unlink error)!
for _stale_pat in ("*.png", "*.mp4", "*.npz"):
    for _stale_f in BOOT_OUT_DIR.glob(_stale_pat):
        try:
            _stale_f.unlink()
        except FileNotFoundError:
            pass

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1360, "height": 840})

import carb  # noqa: E402
import omni.physx  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

LOOK_Q = [0.0169, -0.9173, 0.5952, 0.9403]
# Calibrated rear-observation posture (`j1=+3.04 <= +3.0686` controller limit, `j4=1.03` pitching near-bumper floor above
# `link5` bottom bracket) covering +5 mm .. +285 mm behind `-0.212 m` rear bumper across ALL 3 bands (both wheel tracks + center)!
LOOK_REAR_Q = [3.04, -0.82, 0.52, 1.03]
GRIP_OPEN = 0.0192
GRIP_CLOSED = -0.0084
K_SAG = (0.0, 0.0280, 0.0478, 0.0330)
WHEEL_RADIUS_M = 0.033
WHEEL_TRACK_M = 0.287


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def sag_compensated(q, payload_kg: float = 0.0) -> list[float]:
    """Gravity-sag compensation for compliant 25 N*m/rad (0.4363 N*m/deg) arm drives."""
    g = 9.81
    m3, m4, m5 = 0.13851, 0.13275, 0.271386
    q2, q23, q234 = float(q[1]), float(q[1] + q[2]), float(q[1] + q[2] + q[3])
    r_j3 = 0.024 * math.cos(q2) + 0.128 * math.sin(q2)
    r_j4 = r_j3 + 0.124 * math.cos(q23)
    r_ee = r_j4 + 0.126 * math.cos(q234)
    r_c3 = 0.01031 * math.cos(q2) + 0.10170 * math.sin(q2)
    r_c4 = r_j3 + 0.09091 * math.cos(q23) + 0.00022 * math.sin(q23)
    r_c5 = r_j4 + 0.050279 * math.cos(q234) + 0.025440 * math.sin(q234)
    tau = (
        0.0,
        g * (m3 * r_c3 + m4 * r_c4 + m5 * r_c5 + payload_kg * r_ee),
        g * (m4 * (r_c4 - r_j3) + m5 * (r_c5 - r_j3) + payload_kg * (r_ee - r_j3)),
        g * (m5 * (r_c5 - r_j4) + payload_kg * (r_ee - r_j4)),
    )
    return [float(q[0])] + [float(q[j] - K_SAG[j] * tau[j]) for j in (1, 2, 3)]


def fixed_transform(urdf_path: Path, frame: str, stop: str | None = None) -> Gf.Matrix4d:
    """Walks fixed URDF joints from `frame` up to `stop` (asserting `stop` is actually reached!)."""
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf_path).findall("joint")}
    matrix = Gf.Matrix4d(1.0)
    cur = frame
    while cur in joints and cur != stop:
        joint = joints[cur]
        if joint.get("type") != "fixed":
            break
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        r, p, y = [math.degrees(float(v)) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        tf = Gf.Matrix4d(1.0)
        rot = Gf.Rotation(Gf.Vec3d.XAxis(), r) * Gf.Rotation(Gf.Vec3d.YAxis(), p) * Gf.Rotation(Gf.Vec3d.ZAxis(), y)
        tf.SetRotate(rot)
        tf.SetTranslateOnly(Gf.Vec3d(*xyz))
        matrix = matrix * tf
        cur = joint.find("parent").get("link")
    if stop is not None and cur != stop:
        raise RuntimeError(f"URDF fixed-joint chain from '{frame}' terminated at '{cur}' instead of '{stop}'")
    return matrix


def load_urdf_finger_stl_vertices_homog(urdf_path: Path, link_name: str) -> tuple[np.ndarray, Path]:
    """Parses `<collision>` origin & mesh scale from `urdf_path` for `link_name` and loads ALL unique STL vertices losslessly."""
    root = ET.parse(urdf_path).getroot()
    link_el = next(l for l in root.findall("link") if l.get("name") == link_name)
    col = link_el.find("collision")
    if col is None:
        raise RuntimeError(f"Missing <collision> on URDF link {link_name}")
    orig = col.find("origin")
    mesh_el = col.find("geometry/mesh")
    if mesh_el is None:
        raise RuntimeError(f"Missing <geometry><mesh> on URDF link {link_name}")
    stl_path = Path(mesh_el.get("filename")).resolve()
    scale_vals = [float(v) for v in mesh_el.get("scale", "1 1 1").split()]
    xyz = [float(v) for v in (orig.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()]
    r, p, y = [math.degrees(float(v)) for v in (orig.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()]
    tf_col = Gf.Matrix4d(1.0)
    tf_col.SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), r) * Gf.Rotation(Gf.Vec3d.YAxis(), p) * Gf.Rotation(Gf.Vec3d.ZAxis(), y))
    tf_col.SetTranslateOnly(Gf.Vec3d(*xyz))
    tf_col_np = np.array(tf_col, dtype=np.float64)

    data = stl_path.read_bytes()
    n_tri = struct.unpack("<I", data[80:84])[0]
    raw_verts = np.empty((n_tri * 3, 3), dtype=np.float32)
    idx = 0
    for i in range(n_tri):
        off = 84 + i * 50
        for k in range(3):
            raw_verts[idx] = struct.unpack("<3f", data[off + 12 + k * 12 : off + 24 + k * 12])
            idx += 1
    # Lossless exact-coordinate deduplication: preserves 100% of extremal surface vertices!
    uniq_verts = np.unique(raw_verts, axis=0).astype(np.float64)
    uniq_verts *= np.array(scale_vals, dtype=np.float64)[None, :]
    verts_h = np.hstack([uniq_verts, np.ones((uniq_verts.shape[0], 1), dtype=np.float64)])
    return verts_h @ tf_col_np, stl_path


def parse_urdf_d435_collision(urdf_path: Path) -> tuple[Gf.Matrix4d, np.ndarray]:
    """Extracts exact URDF `T_camera_collision_from_link5` (USD row-vector Matrix4d) and half-extents `h[3]` [m]."""
    tf_camlink_from_link5 = fixed_transform(urdf_path, "camera_link", "link5")
    root = ET.parse(urdf_path).getroot()
    cam_link = next(l for l in root.findall("link") if l.get("name") == "camera_link")
    col = cam_link.find("collision")
    orig = col.find("origin")
    box = col.find("geometry/box")
    xyz = [float(v) for v in (orig.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()]
    r, p, y = [math.degrees(float(v)) for v in (orig.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()]
    size = [float(v) for v in box.get("size").split()]
    tf_col = Gf.Matrix4d(1.0)
    tf_col.SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), r) * Gf.Rotation(Gf.Vec3d.YAxis(), p) * Gf.Rotation(Gf.Vec3d.ZAxis(), y))
    tf_col.SetTranslateOnly(Gf.Vec3d(*xyz))
    return tf_col * tf_camlink_from_link5, 0.5 * np.array(size, dtype=np.float64)


def signed_obb_plane_clearance(tf_world_box: np.ndarray, half_extents: np.ndarray, wall_pt: np.ndarray, wall_inward_normal: np.ndarray) -> float:
    """Exact signed clearance `n . (c - p) - |R^T n| . h` for an oriented box with USD row-vector transform `tf_world_box`."""
    center_w = tf_world_box[3, :3]
    axes_rows = tf_world_box[:3, :3]
    proj_radius = (
        abs(float(np.dot(axes_rows[0], wall_inward_normal))) * float(half_extents[0])
        + abs(float(np.dot(axes_rows[1], wall_inward_normal))) * float(half_extents[1])
        + abs(float(np.dot(axes_rows[2], wall_inward_normal))) * float(half_extents[2])
    )
    return float(np.dot(wall_inward_normal, center_w - wall_pt)) - proj_radius


def point_to_segment_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    denom = abx * abx + aby * aby
    t = 0.0 if denom < 1e-12 else max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def segment_to_segment_2d(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float) -> float:
    """Exact minimum Euclidean distance between two closed 2D line segments `AB` and `CD`."""
    def cross(ux, uy, vx, vy):
        return ux * vy - uy * vx

    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    acx, acy = cx - ax, cy - ay
    denom = cross(abx, aby, cdx, cdy)
    if abs(denom) > 1e-12:
        t = cross(acx, acy, cdx, cdy) / denom
        u = cross(acx, acy, abx, aby) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return 0.0
    return min(
        point_to_segment_2d(ax, ay, cx, cy, dx, dy),
        point_to_segment_2d(bx, by, cx, cy, dx, dy),
        point_to_segment_2d(cx, cy, ax, ay, bx, by),
        point_to_segment_2d(dx, dy, ax, ay, bx, by),
    )


def oriented_rect_to_segment_clearance_2d(
    rx: float,
    ry: float,
    ryaw: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    seg_radius: float,
) -> float:
    """Exact signed clearance between an oriented 2D chassis rectangle and a capsule (`AB`, `seg_radius`)."""
    c, s = math.cos(ryaw), math.sin(ryaw)

    def to_local(wx, wy):
        dx, dy = wx - rx, wy - ry
        return c * dx + s * dy, -s * dx + c * dy

    for wx, wy in ((ax, ay), (bx, by)):
        lx, ly = to_local(wx, wy)
        if x_min <= lx <= x_max and y_min <= ly <= y_max:
            return -seg_radius

    corners_local = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
    corners_w = [(rx + lx * c - ly * s, ry + lx * s + ly * c) for lx, ly in corners_local]
    best = 1e9
    for i in range(4):
        p0 = corners_w[i]
        p1 = corners_w[(i + 1) % 4]
        d = segment_to_segment_2d(p0[0], p0[1], p1[0], p1[1], ax, ay, bx, by)
        if d < best:
            best = d
    return best - seg_radius


def oriented_rect_to_aabb_clearance_2d(
    rx: float,
    ry: float,
    ryaw: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    bx_cx: float,
    bx_cy: float,
    bx_hx: float,
    bx_hy: float,
) -> float:
    """Exact 2D signed clearance between oriented robot rectangle and axis-aligned obstacle box."""
    c, s = math.cos(ryaw), math.sin(ryaw)
    r_corners = [
        (rx + lx * c - ly * s, ry + lx * s + ly * c)
        for lx, ly in ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
    ]
    b_corners = [
        (bx_cx - bx_hx, bx_cy - bx_hy),
        (bx_cx + bx_hx, bx_cy - bx_hy),
        (bx_cx + bx_hx, bx_cy + bx_hy),
        (bx_cx - bx_hx, bx_cy + bx_hy),
    ]
    # Check containment either way
    for wx, wy in r_corners:
        if (bx_cx - bx_hx) <= wx <= (bx_cx + bx_hx) and (bx_cy - bx_hy) <= wy <= (bx_cy + bx_hy):
            return 0.0
    for wx, wy in b_corners:
        dx, dy = wx - rx, wy - ry
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        if x_min <= lx <= x_max and y_min <= ly <= y_max:
            return 0.0
    best = 1e9
    for i in range(4):
        r0, r1 = r_corners[i], r_corners[(i + 1) % 4]
        for j in range(4):
            b0, b1 = b_corners[j], b_corners[(j + 1) % 4]
            d = segment_to_segment_2d(r0[0], r0[1], r1[0], r1[1], b0[0], b0[1], b1[0], b1[1])
            if d < best:
                best = d
    return best


def points_3d_to_cylinder_clearance(pts_xyz: np.ndarray, c_xyz: np.ndarray, ax_yaw: float, half_len: float, radius: float) -> float:
    """Exact minimum 3D Euclidean clearance from point set `pts_xyz (N,3)` to horizontal cylinder `(c_xyz, ax_yaw)`."""
    u = np.array([math.cos(ax_yaw), math.sin(ax_yaw), 0.0], dtype=np.float64)
    rel = pts_xyz - c_xyz[None, :]
    s_proj = rel @ u
    s_clamped = np.clip(s_proj, -half_len, half_len)
    perp = rel - s_proj[:, None] * u[None, :]
    radial_dist = np.linalg.norm(perp, axis=1)
    axial_excess = np.abs(s_proj - s_clamped)
    # Distance to finite solid cylinder surface
    d_rad = np.maximum(0.0, radial_dist - radius)
    dists = np.hypot(d_rad, axial_excess)
    return float(np.min(dists))


def compute_3band_continuous_clear_span(
    long_dists_m: np.ndarray,
    lat_y_m: np.ndarray,
    max_span_m: float,
    slab_step_m: float = 0.040,
    wheel_band_inner_m: float = 0.105,
    wheel_band_outer_m: float = 0.194,
    min_pts_per_band: int = 3,
) -> tuple[float, int, int, int]:
    """Computes continuously observed 3-band free range requiring LEFT wheel track `[+105,+194] mm`,
    CENTER chassis `(-105,+105) mm`, AND RIGHT wheel track `[-194,-105] mm` in every consecutive slab from 0."""
    left_track = (lat_y_m >= wheel_band_inner_m) & (lat_y_m <= wheel_band_outer_m)
    center_band = np.abs(lat_y_m) < wheel_band_inner_m
    right_track = (lat_y_m <= -wheel_band_inner_m) & (lat_y_m >= -wheel_band_outer_m)
    n_left = int(np.sum(left_track))
    n_center = int(np.sum(center_band))
    n_right = int(np.sum(right_track))

    cont_clear = 0.0
    s0 = 0.0
    while s0 < max_span_m - 1e-6:
        s1 = min(max_span_m, s0 + slab_step_m)
        if max_span_m - s1 < 0.008:
            s1 = max_span_m
        in_slab = (long_dists_m >= s0) & (long_dists_m <= s1 if s1 >= max_span_m - 1e-9 else long_dists_m < s1)
        req = max(1, int(round(min_pts_per_band * ((s1 - s0) / slab_step_m))))
        if (
            int(np.sum(in_slab & left_track)) >= req
            and int(np.sum(in_slab & center_band)) >= req
            and int(np.sum(in_slab & right_track)) >= req
        ):
            cont_clear = s1
            s0 = s1
        else:
            break
    return cont_clear, n_left, n_center, n_right


def look_at_matrix(eye, target, up=(0.0, 0.0, 1.0)) -> Gf.Matrix4d:
    eye_v = np.array(eye, dtype=float)
    tgt_v = np.array(target, dtype=float)
    up_v = np.array(up, dtype=float)
    fwd = tgt_v - eye_v
    fwd /= np.linalg.norm(fwd) + 1e-9
    right = np.cross(fwd, up_v)
    right = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(right) < 1e-6 else (right / np.linalg.norm(right))
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up) + 1e-9
    m = Gf.Matrix4d(1.0)
    m.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    m.SetRow(1, Gf.Vec4d(cam_up[0], cam_up[1], cam_up[2], 0.0))
    m.SetRow(2, Gf.Vec4d(-fwd[0], -fwd[1], -fwd[2], 0.0))
    m.SetRow(3, Gf.Vec4d(eye_v[0], eye_v[1], eye_v[2], 1.0))
    return m


def resolve_robot_usd() -> tuple[Path, Path]:
    cache_dir = REPO_DIR / "logs" / "sim_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    desc_dir = REPO_DIR / "ros2_ws" / "src" / "factrio_description"
    xacro_file = desc_dir / "urdf" / "turtlebot3_manipulation.urdf.xacro"
    out_urdf = cache_dir / "waffle.urdf"
    out_usd = cache_dir / "waffle.usda"
    if not out_urdf.exists() or out_urdf.stat().st_mtime < xacro_file.stat().st_mtime:
        raw_urdf = cache_dir / "waffle_raw.urdf"
        cmd = (
            f"source /opt/ros/lyrical/setup.bash && "
            f'[ -f "{REPO_DIR}/ros2_ws/install/setup.bash" ] && source "{REPO_DIR}/ros2_ws/install/setup.bash"; '
            f'xacro "{xacro_file}" use_sim:=true > "{raw_urdf}"'
        )
        subprocess.run(["bash", "-lc", cmd], check=True)
        root = ET.parse(raw_urdf).getroot()
        for tag in ("ros2_control", "mujoco"):
            for elem in list(root.findall(tag)):
                root.remove(elem)
        for mesh in root.findall(".//mesh"):
            fn = mesh.get("filename", "")
            if fn.startswith("package://factrio_description/"):
                rel = fn.removeprefix("package://factrio_description/")
                mesh.set("filename", str((desc_dir / rel).resolve()))
        ET.ElementTree(root).write(out_urdf, encoding="utf-8", xml_declaration=True)
        raw_urdf.unlink(missing_ok=True)
        out_usd.unlink(missing_ok=True)
    if not out_usd.exists():
        imported = URDFImporter(
            URDFImporterConfig(
                urdf_path=str(out_urdf.resolve()),
                usd_path=str((cache_dir / "converted").resolve()),
                merge_fixed_joints=True,
                fix_base=False,
                run_asset_transformer=False,
                joint_target_type={"wheel_.*": "velocity", "joint[1-4]": "position", "gripper_left_joint": "position"},
                override_joint_stiffness={"wheel_.*": 0.0, "joint[1-4]": 25.0, "gripper_left_joint": 150.0},
                override_joint_damping={"wheel_.*": 1.0, "joint[1-4]": 1.5, "gripper_left_joint": 5.0},
            )
        ).import_urdf()
        Sdf.Layer.FindOrOpen(imported).Export(str(out_usd))
    return out_urdf, out_usd


def bind_robot_contacts(stage: Usd.Stage, robot_prim: Usd.Prim) -> str:
    def contact_mat(name: str, friction: float, combine: str):
        mat = UsdShade.Material.Define(stage, f"/World/PhysicsMaterials/{name}")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(friction)
        pm.CreateDynamicFrictionAttr(friction)
        pm.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(combine)
        return mat

    tire = contact_mat("tire", 1.0, "max")
    caster = contact_mat("caster", 0.0, "min")
    finger = contact_mat("finger_rubber", 1.5, "max")

    prims = list(Usd.PrimRange(robot_prim))
    base_prim = next(p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() == "base_footprint")
    base_path = str(base_prim.GetPath())
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    for prim in prims:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        parent = prim.GetParent()
        pname = parent.GetName()
        if pname.startswith("wheel_"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(tire, UsdShade.Tokens.weakerThanDescendants, "physics")
        elif pname in ("gripper_left_link", "gripper_right_link"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(finger, UsdShade.Tokens.weakerThanDescendants, "physics")
        elif str(parent.GetPath()) == base_path:
            z_min = bounds.ComputeLocalBound(prim).ComputeAlignedRange().GetMin()[2]
            if z_min < 0.012:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(caster, UsdShade.Tokens.weakerThanDescendants, "physics")

    UsdPhysics.MassAPI.Apply(base_prim).CreateCenterOfMassAttr(Gf.Vec3f(-0.064, 0.0, 0.057))

    for prim in prims:
        rel = prim.GetRelationship("material:binding")
        if prim.IsA(UsdGeom.Cube) and rel and any(str(t).endswith("/red") for t in rel.GetTargets()):
            UsdGeom.Imageable(prim).MakeInvisible()

    for jp in prims:
        if jp.IsA(UsdPhysics.RevoluteJoint) and jp.GetName() in ("joint1", "joint2", "joint3", "joint4"):
            drv = UsdPhysics.DriveAPI.Apply(jp, "angular")
            drv.CreateStiffnessAttr(25.0 * math.pi / 180.0)
            drv.CreateDampingAttr(1.5 * math.pi / 180.0)
        elif jp.IsA(UsdPhysics.RevoluteJoint) and jp.GetName() in ("wheel_left_joint", "wheel_right_joint"):
            drv = UsdPhysics.DriveAPI.Apply(jp, "angular")
            drv.CreateStiffnessAttr(0.0)
            drv.CreateDampingAttr(48.0)
            drv.CreateMaxForceAttr(10.0)
        elif jp.IsA(UsdPhysics.PrismaticJoint) and jp.GetName() in ("gripper_left_joint", "gripper_right_joint"):
            drv = UsdPhysics.DriveAPI.Apply(jp, "linear")
            drv.CreateStiffnessAttr(1200.0)
            drv.CreateDampingAttr(12.0)
    return base_path


def is_active_collider_prim(prim: Usd.Prim) -> bool:
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        return False
    enabled_attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
    if enabled_attr and enabled_attr.HasValue() and enabled_attr.Get() is False:
        return False
    return True


def measure_stage_wall_inner_planes(stage: Usd.Stage) -> tuple[float, float]:
    """Queries live USD COLLIDER-ONLY bounds (`UsdPhysics.CollisionAPI` enabled!) of South & East arena walls."""
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, "collider"])
    south_inner_ys: list[float] = []
    east_inner_xs: list[float] = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World")):
        p_str = str(prim.GetPath())
        if p_str.startswith(("/World/Robot", "/World/P4Items", "/World/Cameras")):
            continue
        # STRICT COLLIDER REQUIREMENT: visual-only Gprims without active `UsdPhysics.CollisionAPI` are rejected!
        if not is_active_collider_prim(prim):
            continue
        rng = bbc.ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            continue
        bmin, bmax = rng.GetMin(), rng.GetMax()
        dz = float(bmax[2] - bmin[2])
        dx = float(bmax[0] - bmin[0])
        dy = float(bmax[1] - bmin[1])
        if dz < 0.25 or dx > 1.95 or dy > 2.30:
            continue
        if dy < 0.045 and dx > 0.20 and -1.14 < 0.5 * (bmin[1] + bmax[1]) < -1.06:
            south_inner_ys.append(float(bmax[1]))
        if dx < 0.045 and dy > 0.20 and 0.89 < 0.5 * (bmin[0] + bmax[0]) < 0.97:
            east_inner_xs.append(float(bmin[0]))
    if not south_inner_ys or not east_inner_xs:
        raise ValueError(
            f"Arena wall collider audit FAILED: south_colliders={len(south_inner_ys)}, east_colliders={len(east_inner_xs)}"
        )
    return float(np.median(south_inner_ys)), float(np.median(east_inner_xs))


def verify_imported_usd_colliders(
    left_finger_prim: Usd.Prim,
    right_finger_prim: Usd.Prim,
    wrist_prim: Usd.Prim,
    left_stl_verts_h: np.ndarray,
    right_stl_verts_h: np.ndarray,
    tf_d435_col_from_link5: np.ndarray,
    d435_half_extents: np.ndarray,
    tol_mm: float = 0.5,
) -> dict:
    """Strictly validates imported USD `UsdPhysics.CollisionAPI` child Gprims for left jaw, right jaw, AND D435 box."""
    xfc = UsdGeom.XformCache(Usd.TimeCode.Default())
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, "collider"])

    def link_collider_aabb_in_link_frame(link_p: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
        inv_link = np.linalg.inv(np.array(xfc.GetLocalToWorldTransform(link_p), dtype=np.float64))
        mins, maxs = [], []
        for child in Usd.PrimRange(link_p):
            if child == link_p or not is_active_collider_prim(child):
                continue
            lrng = bbc.ComputeUntransformedBound(child).ComputeAlignedRange()
            if lrng.IsEmpty():
                continue
            tf_c_in_link = np.array(xfc.GetLocalToWorldTransform(child), dtype=np.float64) @ inv_link
            lmin, lmax = lrng.GetMin(), lrng.GetMax()
            corners = np.array(
                [[x, y, z, 1.0] for x in (lmin[0], lmax[0]) for y in (lmin[1], lmax[1]) for z in (lmin[2], lmax[2])],
                dtype=np.float64,
            )
            pts = (corners @ tf_c_in_link)[:, :3]
            mins.append(np.min(pts, axis=0))
            maxs.append(np.max(pts, axis=0))
        if not mins:
            raise ValueError(f"No active UsdPhysics.CollisionAPI prims under {link_p.GetPath()}")
        return np.min(np.vstack(mins), axis=0), np.max(np.vstack(maxs), axis=0)

    u_l_min, u_l_max = link_collider_aabb_in_link_frame(left_finger_prim)
    u_r_min, u_r_max = link_collider_aabb_in_link_frame(right_finger_prim)

    s_l_min, s_l_max = np.min(left_stl_verts_h[:, :3], axis=0), np.max(left_stl_verts_h[:, :3], axis=0)
    s_r_min, s_r_max = np.min(right_stl_verts_h[:, :3], axis=0), np.max(right_stl_verts_h[:, :3], axis=0)
    left_diff_mm = float(max(np.max(np.abs(u_l_min - s_l_min)), np.max(np.abs(u_l_max - s_l_max))) * 1000.0)
    right_diff_mm = float(max(np.max(np.abs(u_r_min - s_r_min)), np.max(np.abs(u_r_max - s_r_max))) * 1000.0)

    # Find imported D435 Cube collider under `link5` (`UsdGeom.Cube` with `UsdPhysics.CollisionAPI`)
    inv_w = np.linalg.inv(np.array(xfc.GetLocalToWorldTransform(wrist_prim), dtype=np.float64))
    d435_cubes = [
        c for c in Usd.PrimRange(wrist_prim)
        if c != wrist_prim and is_active_collider_prim(c) and c.IsA(UsdGeom.Cube)
    ]
    if not d435_cubes:
        raise ValueError(f"Missing imported D435 Cube collider under {wrist_prim.GetPath()}")
    hx, hy, hz = float(d435_half_extents[0]), float(d435_half_extents[1]), float(d435_half_extents[2])
    urdf_corners = np.array(
        [[sx, sy, sz, 1.0] for sx in (-hx, hx) for sy in (-hy, hy) for sz in (-hz, hz)],
        dtype=np.float64,
    )
    urdf_pts = (urdf_corners @ tf_d435_col_from_link5)[:, :3]
    urdf_d_min, urdf_d_max = np.min(urdf_pts, axis=0), np.max(urdf_pts, axis=0)

    best_d435_diff_mm = 1e9
    for dc in d435_cubes:
        lrng = bbc.ComputeUntransformedBound(dc).ComputeAlignedRange()
        lmin, lmax = lrng.GetMin(), lrng.GetMax()
        tf_dc = np.array(xfc.GetLocalToWorldTransform(dc), dtype=np.float64) @ inv_w
        cc = np.array(
            [[x, y, z, 1.0] for x in (lmin[0], lmax[0]) for y in (lmin[1], lmax[1]) for z in (lmin[2], lmax[2])],
            dtype=np.float64,
        )
        cpts = (cc @ tf_dc)[:, :3]
        diff_mm = float(
            max(np.max(np.abs(np.min(cpts, axis=0) - urdf_d_min)), np.max(np.abs(np.max(cpts, axis=0) - urdf_d_max)))
            * 1000.0
        )
        if diff_mm < best_d435_diff_mm:
            best_d435_diff_mm = diff_mm

    max_all_mm = max(left_diff_mm, right_diff_mm, best_d435_diff_mm)
    if max_all_mm > tol_mm:
        raise ValueError(
            f"Collider audit FAILED (>{tol_mm} mm): left={left_diff_mm:.3f}mm, right={right_diff_mm:.3f}mm, d435={best_d435_diff_mm:.3f}mm"
        )
    return {
        "left_jaw_collider_aabb_diff_mm": round(left_diff_mm, 4),
        "right_jaw_collider_aabb_diff_mm": round(right_diff_mm, 4),
        "d435_cube_collider_aabb_diff_mm": round(best_d435_diff_mm, 4),
        "max_all_collider_aabb_diff_mm": round(max_all_mm, 4),
    }


def spawn_fallen_prop(stage: Usd.Stage, path: str, asset: str, cx: float, cy: float, yaw_deg: float, roll_deg: float = 0.0):
    props_dir = SIM_DIR / "models" / "props"
    ip = stage.DefinePrim(path, "Xform")
    ip.GetReferences().AddReference(str((props_dir / f"{asset}.usda").resolve()))
    vsets = ip.GetVariantSets()
    if vsets.HasVariantSet("packType"):
        vsets.GetVariantSet("packType").SetVariantSelection("choco_emong")
    elif vsets.HasVariantSet("bottleType"):
        vsets.GetVariantSet("bottleType").SetVariantSelection("pokemon_labeled")
    if vsets.HasVariantSet("deform"):
        vsets.GetVariantSet("deform").SetVariantSelection("clean")

    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, "render"])
    rng_box = bbc.ComputeUntransformedBound(ip).ComputeAlignedRange()
    bmin, bmax = rng_box.GetMin(), rng_box.GetMax()
    local_centroid = (
        0.5 * float(bmin[0] + bmax[0]),
        0.5 * float(bmin[1] + bmax[1]),
        0.5 * float(bmin[2] + bmax[2]),
    )
    t_c = Gf.Matrix4d(1.0)
    t_c.SetTranslateOnly(Gf.Vec3d(-local_centroid[0], -local_centroid[1], -local_centroid[2]))
    r_roll = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(roll_deg)))
    r_tip = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), 90.0))
    r_yaw = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_deg)))
    rot_m = t_c * r_roll * r_tip * r_yaw
    min_z = min(
        rot_m.Transform(Gf.Vec3d(x0, y0, z0))[2]
        for x0 in (bmin[0], bmax[0])
        for y0 in (bmin[1], bmax[1])
        for z0 in (bmin[2], bmax[2])
    )
    t_w = Gf.Matrix4d(1.0)
    t_w.SetTranslateOnly(Gf.Vec3d(cx, cy, -float(min_z) + 0.002))
    xf = UsdGeom.Xformable(ip)
    xf.AddTransformOp().Set(rot_m * t_w)
    return ip, local_centroid


def main() -> str:
    out_dir = BOOT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rear_depth_poll_log: list[dict] = []
    adv_poll_log: list[dict] = []
    forward_depth_gate_log: list[dict] = []
    turn_grant_log: list[dict] = []
    wheel_cmd_trace_summary = {"reverse_ticks": 0, "turn_ticks": 0, "forward_ticks": 0}
    adv_wheel_cmd_trace_summary = {"reverse_ticks": 0, "turn_ticks": 0, "forward_ticks": 0}
    stage1c_hold_counts = {"reverse_ticks": 0, "forward_ticks": 0, "zero_ticks": 0, "yaw_ticks": 0}
    decision_exposures_archive: dict[str, np.ndarray] = {}
    results: dict = {
        "run_id": BOOT_RUN_ID,
        "status": "IN_PROGRESS",
        "P4_3_live_trace": {
            "terminal_phase": "initializing_stage_and_assets",
            "rear_depth_poll_log": rear_depth_poll_log,
            "adv_rear_depth_poll_log": adv_poll_log,
            "forward_depth_gate_log": forward_depth_gate_log,
            "turn_grant_log": turn_grant_log,
            "wheel_cmd_trace_summary": wheel_cmd_trace_summary,
            "adversarial_wheel_cmd_trace_summary": adv_wheel_cmd_trace_summary,
            "stage1c_hold_correction_ticks": stage1c_hold_counts,
        },
    }
    # Atomic write (`tmp -> flush + fsync -> os.replace`) BEFORE stage/asset loading or video startup!
    atomic_write_json(out_dir / "results.json", results)
    try:
        _run_p4_suite(
            out_dir,
            results,
            rear_depth_poll_log,
            adv_poll_log,
            forward_depth_gate_log,
            turn_grant_log,
            wheel_cmd_trace_summary,
            adv_wheel_cmd_trace_summary,
            stage1c_hold_counts,
            decision_exposures_archive,
        )
    except Exception as exc:
        finalize_and_persist_suite_results(out_dir / "results.json", results, exc=exc, tb_str=traceback.format_exc())
        raise
    return str(results.get("status", "UNKNOWN"))


def _run_p4_suite(
    out_dir: Path,
    results: dict,
    rear_depth_poll_log: list[dict],
    adv_poll_log: list[dict],
    forward_depth_gate_log: list[dict],
    turn_grant_log: list[dict],
    wheel_cmd_trace_summary: dict,
    adv_wheel_cmd_trace_summary: dict,
    stage1c_hold_counts: dict,
    decision_exposures_archive: dict[str, np.ndarray],
):
    results_json_path = out_dir / "results.json"
    live_trace_dirty_ticks = [0]
    inject_next_persist_error: list[str | None] = [None]
    inject_next_target_write_error: list[str | None] = [None]

    def persist_live_trace(force: bool = True):
        if force or live_trace_dirty_ticks[0] >= 15:
            live_trace_dirty_ticks[0] = 0
            if inject_next_persist_error[0] is not None:
                err_msg = inject_next_persist_error[0]
                inject_next_persist_error[0] = None
                raise OSError(err_msg)
            atomic_write_json(results_json_path, results)

    def set_terminal_phase(phase_str: str):
        results["P4_3_live_trace"]["terminal_phase"] = phase_str
        persist_live_trace(force=True)
    ik = ArmIk()

    world_usd = SIM_DIR / "worlds" / "project3_arena_single.usd"
    ctx = omni.usd.get_context()
    ctx.open_stage(str(world_usd.resolve()))
    stage = ctx.get_stage()

    urdf_path, robot_usd = resolve_robot_usd()
    tf_d435_col_from_link5_gf, d435_half_extents = parse_urdf_d435_collision(urdf_path)
    tf_d435_col_from_link5 = np.array(tf_d435_col_from_link5_gf, dtype=np.float64)
    left_stl_verts_h, left_stl_path = load_urdf_finger_stl_vertices_homog(urdf_path, "gripper_left_link")
    right_stl_verts_h, right_stl_path = load_urdf_finger_stl_vertices_homog(urdf_path, "gripper_right_link")
    SOUTH_WALL_Y, EAST_WALL_X = measure_stage_wall_inner_planes(stage)

    rprim = stage.DefinePrim("/World/Robot", "Xform")
    rprim.GetReferences().AddReference(str(robot_usd.resolve()))
    bind_robot_contacts(stage, rprim)
    xf_r = UsdGeom.Xformable(rprim)
    xf_r.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.002))
    xf_r.AddRotateZOp().Set(0.0)

    art_root = next(p for p in Usd.PrimRange(rprim) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    base_prim = next(p for p in Usd.PrimRange(rprim) if p.GetName() == "base_footprint" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    wrist_prim = next(p for p in Usd.PrimRange(rprim) if p.GetName() == "link5" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    left_finger_prim = next(p for p in Usd.PrimRange(rprim) if p.GetName() == "gripper_left_link" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    right_finger_prim = next(p for p in Usd.PrimRange(rprim) if p.GetName() == "gripper_right_link" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    tcp_urdf_from_link5 = np.array(fixed_transform(urdf_path, "end_effector_link", "link5"), dtype=np.float64)

    # Strictly cross-check ALL THREE imported USD colliders (left jaw, right jaw, AND D435 cube) vs URDF/STL!
    collider_audit = verify_imported_usd_colliders(
        left_finger_prim,
        right_finger_prim,
        wrist_prim,
        left_stl_verts_h,
        right_stl_verts_h,
        tf_d435_col_from_link5,
        d435_half_extents,
    )
    stl_vs_usd_max_aabb_diff_mm = collider_audit["max_all_collider_aabb_diff_mm"]

    # Live USD stage collider mutation audits (executed on the loaded USD stage BEFORE `timeline.play()` creates PhysX tensor views,
    # keeping all visual meshes/panels 100% intact and restoring exact 0.0 mm baseline before physics simulation begins!):
    right_jaw_3mm_rejected = False
    mutated_right_jaw_diff_mm = 0.0
    right_col_children = [c for c in Usd.PrimRange(right_finger_prim) if c != right_finger_prim and is_active_collider_prim(c)]
    assert len(right_col_children) >= 1
    rc_prim = right_col_children[0]
    rc_xf = UsdGeom.Xformable(rc_prim)
    orig_ops = list(rc_xf.GetOrderedXformOps())
    mut_op = rc_xf.AddTranslateOp(opSuffix="advTest3mm")
    mut_op.Set(Gf.Vec3d(0.0, 0.003, 0.0))
    rc_xf.SetXformOpOrder([mut_op, *orig_ops])
    try:
        mut_probe = verify_imported_usd_colliders(
            left_finger_prim, right_finger_prim, wrist_prim,
            left_stl_verts_h, right_stl_verts_h, tf_d435_col_from_link5, d435_half_extents,
            tol_mm=999.0,
        )
        mutated_right_jaw_diff_mm = float(mut_probe["right_jaw_collider_aabb_diff_mm"])
        verify_imported_usd_colliders(
            left_finger_prim, right_finger_prim, wrist_prim,
            left_stl_verts_h, right_stl_verts_h, tf_d435_col_from_link5, d435_half_extents,
            tol_mm=0.5,
        )
    except ValueError:
        right_jaw_3mm_rejected = True
    finally:
        rc_xf.SetXformOpOrder(orig_ops)
        rc_prim.RemoveProperty(mut_op.GetName())
    restored_jaw_audit = verify_imported_usd_colliders(
        left_finger_prim, right_finger_prim, wrist_prim,
        left_stl_verts_h, right_stl_verts_h, tf_d435_col_from_link5, d435_half_extents,
    )
    assert restored_jaw_audit["max_all_collider_aabb_diff_mm"] < 0.05

    bbc_adv = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, "collider"])
    south_col_prims: list[tuple[Usd.Prim, bool | None]] = []
    for prim_w in Usd.PrimRange(stage.GetPrimAtPath("/World")):
        p_str = str(prim_w.GetPath())
        if p_str.startswith(("/World/Robot", "/World/P4Items", "/World/Cameras")) or not is_active_collider_prim(prim_w):
            continue
        rng_w = bbc_adv.ComputeWorldBound(prim_w).ComputeAlignedRange()
        if rng_w.IsEmpty():
            continue
        bmin_w, bmax_w = rng_w.GetMin(), rng_w.GetMax()
        if float(bmax_w[2] - bmin_w[2]) >= 0.25 and float(bmax_w[1] - bmin_w[1]) < 0.045 and float(bmax_w[0] - bmin_w[0]) > 0.20:
            if -1.14 < 0.5 * (bmin_w[1] + bmax_w[1]) < -1.06:
                c_attr = UsdPhysics.CollisionAPI(prim_w).GetCollisionEnabledAttr()
                prev_val = c_attr.Get() if (c_attr and c_attr.HasValue()) else None
                south_col_prims.append((prim_w, prev_val))
                UsdPhysics.CollisionAPI(prim_w).CreateCollisionEnabledAttr(False)
    assert len(south_col_prims) >= 1
    missing_wall_col_rejected = False
    try:
        measure_stage_wall_inner_planes(stage)
    except ValueError:
        missing_wall_col_rejected = True
    finally:
        for pw_s, prev_v in south_col_prims:
            UsdPhysics.CollisionAPI(pw_s).CreateCollisionEnabledAttr(True if prev_v is None else bool(prev_v))
    restored_sy, restored_ex = measure_stage_wall_inner_planes(stage)
    assert abs(restored_sy - SOUTH_WALL_Y) < 1e-6 and abs(restored_ex - EAST_WALL_X) < 1e-6

    # Attach Wrist-D435 camera (exact real 424x240 intrinsics: fx=302.95 -> focal_length = 20.0 * 302.95 / 424 = 14.29 mm)
    flip = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), 180.0))
    wcam_path = f"{wrist_prim.GetPath()}/sensor_wrist"
    wcam = UsdGeom.Camera.Define(stage, wcam_path)
    wcam.AddTransformOp().Set(flip * fixed_transform(urdf_path, "camera_color_optical_frame", "link5"))
    wcam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    wcam.CreateHorizontalApertureAttr(20.0)
    wcam.CreateVerticalApertureAttr(20.0 * 240.0 / 424.0)
    wcam.CreateFocalLengthAttr(14.29)
    w_prod = rep.create.render_product(wcam_path, (424, 240))
    w_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    w_ann.attach(w_prod)
    w_depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    w_depth_ann.attach(w_prod)

    scam_path = "/World/Cameras/P4DemoCam"
    scam = UsdGeom.Camera.Define(stage, scam_path)
    scam.CreateHorizontalApertureAttr(20.955)
    scam.CreateVerticalApertureAttr(20.955 * 720.0 / 1280.0)
    scam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 30.0))
    scam.CreateFocalLengthAttr(18.0)
    scam_xf = scam.AddTransformOp()
    s_prod = rep.create.render_product(scam_path, (1280, 720))
    s_ann = rep.create.render_product if False else rep.AnnotatorRegistry.get_annotator("rgb")
    s_ann.attach(s_prod)

    persp = stage.GetPrimAtPath("/OmniverseKit_Persp")
    persp_op = None
    if persp and not args.headless:
        pxf = UsdGeom.Xformable(persp)
        pxf.ClearXformOpOrder()
        persp_op = pxf.AddTransformOp()

    # Spawn 3 wall-adjacent items (0 pose writes after spawn!) and enable PhysX solver contact reporting
    UsdGeom.Scope.Define(stage, "/World/P4Items")
    _, c_pet = spawn_fallen_prop(stage, "/World/P4Items/PetPerp", "pet_bottle", 0.420, -1.002, yaw_deg=-90.0)
    _, c_pack = spawn_fallen_prop(stage, "/World/P4Items/PackParallel", "paper_pack", 0.875, -0.600, yaw_deg=90.0, roll_deg=90.0)
    _, c_can = spawn_fallen_prop(stage, "/World/P4Items/CanFlush", "can_slim", -0.360, -1.071, yaw_deg=0.0)

    wheel_rb_prims = [
        p for p in Usd.PrimRange(rprim)
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and ("wheel_left" in p.GetName() or "wheel_right" in p.GetName())
    ]
    for cp_report in (
        stage.GetPrimAtPath("/World/P4Items/PetPerp"),
        stage.GetPrimAtPath("/World/P4Items/PackParallel"),
        stage.GetPrimAtPath("/World/P4Items/CanFlush"),
        left_finger_prim,
        right_finger_prim,
        wrist_prim,
        base_prim,
        *wheel_rb_prims,
    ):
        if cp_report and cp_report.IsValid():
            cr_api = PhysxSchema.PhysxContactReportAPI.Apply(cp_report)
            cr_api.CreateThresholdAttr(0.0)

    # Build exact USD `UsdPhysics.CollisionAPI` Sdf.Path sets so PhysX solver contacts are attributed by exact collider prim
    # (never conflating `/link5/gripper_right_link/...` or `/link5/rmx52_link5` with the D435 housing `/link5/box_1`!)
    left_jaw_col_paths = {
        str(c.GetPath()) for c in Usd.PrimRange(left_finger_prim) if c != left_finger_prim and is_active_collider_prim(c)
    }
    right_jaw_col_paths = {
        str(c.GetPath()) for c in Usd.PrimRange(right_finger_prim) if c != right_finger_prim and is_active_collider_prim(c)
    }
    jaw_col_paths = left_jaw_col_paths | right_jaw_col_paths
    d435_cube_col_paths = {
        str(c.GetPath())
        for c in Usd.PrimRange(wrist_prim)
        if c != wrist_prim and is_active_collider_prim(c) and c.IsA(UsdGeom.Cube) and str(c.GetPath()) not in jaw_col_paths
    }
    wrist_link5_mesh_col_paths = {
        str(c.GetPath())
        for c in Usd.PrimRange(wrist_prim)
        if c != wrist_prim
        and is_active_collider_prim(c)
        and str(c.GetPath()) not in jaw_col_paths
        and str(c.GetPath()) not in d435_cube_col_paths
    }
    wheel_col_paths = {
        str(c.GetPath()) for wp in wheel_rb_prims for c in Usd.PrimRange(wp) if is_active_collider_prim(c)
    }
    all_arm_and_wheel_subtrees = tuple(
        str(p.GetPath())
        for p in (
            left_finger_prim,
            right_finger_prim,
            wrist_prim,
            *wheel_rb_prims,
            *(p2 for p2 in Usd.PrimRange(rprim) if p2.GetName() in ("link2", "link3", "link4")),
        )
    )
    chassis_col_paths = {
        str(c.GetPath())
        for c in Usd.PrimRange(base_prim)
        if c != base_prim and is_active_collider_prim(c) and not str(c.GetPath()).startswith(all_arm_and_wheel_subtrees)
    }
    can_flush_col_paths = {
        str(c.GetPath())
        for c in Usd.PrimRange(stage.GetPrimAtPath("/World/P4Items/CanFlush"))
        if is_active_collider_prim(c)
    }
    bbc_stage_cols = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, "collider"])
    arena_wall_and_mount_col_paths: set[str] = set()
    arena_floor_col_paths: set[str] = set()
    for prim_ac in Usd.PrimRange(stage.GetPrimAtPath("/World")):
        p_ac = str(prim_ac.GetPath())
        if p_ac.startswith(("/World/Robot", "/World/P4Items", "/World/Cameras")) or not is_active_collider_prim(prim_ac):
            continue
        rng_ac = bbc_stage_cols.ComputeWorldBound(prim_ac).ComputeAlignedRange()
        if rng_ac.IsEmpty():
            continue
        if float(rng_ac.GetMax()[2]) >= 0.020:
            arena_wall_and_mount_col_paths.add(p_ac)
        else:
            arena_floor_col_paths.add(p_ac)
    assert left_jaw_col_paths and right_jaw_col_paths and d435_cube_col_paths and wrist_link5_mesh_col_paths
    assert arena_wall_and_mount_col_paths and arena_floor_col_paths and can_flush_col_paths
    assert left_jaw_col_paths.isdisjoint(right_jaw_col_paths)
    assert jaw_col_paths.isdisjoint(d435_cube_col_paths | wrist_link5_mesh_col_paths | chassis_col_paths | wheel_col_paths)
    assert d435_cube_col_paths.isdisjoint(wrist_link5_mesh_col_paths | chassis_col_paths | wheel_col_paths)
    assert arena_wall_and_mount_col_paths.isdisjoint(arena_floor_col_paths | can_flush_col_paths)

    # Scripted dynamic test stimulus: Low 70mm Floor Obstacle Box (blind to 142mm 2D LiDAR, visible to Wrist-D435 3D Depth)
    obs_prim = UsdGeom.Cube.Define(stage, "/World/P4Items/RearObstacleBox")
    obs_prim.CreateSizeAttr(1.0)
    obs_xf = UsdGeom.Xformable(obs_prim.GetPrim())
    obs_translate_op = obs_xf.AddTranslateOp()
    obs_translate_op.Set(Gf.Vec3d(9.0, 9.0, 0.036))
    obs_xf.AddScaleOp().Set(Gf.Vec3f(0.205, 0.205, 0.070))
    obs_prim.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.45, 0.08)])
    UsdPhysics.CollisionAPI.Apply(obs_prim.GetPrim())

    # Enforce 100% deterministic 1/60 s PhysX fixed-timestepping per `app.update()` (independent of wall-clock CPU load!)
    settings_iface = carb.settings.get_settings()
    settings_iface.set("/app/player/useFixedTimeStepping", True)
    settings_iface.set("/app/runLoops/main/rateLimitEnabled", False)
    for prim_s in Usd.PrimRange(stage.GetPrimAtPath("/World")):
        if prim_s.IsA(UsdPhysics.Scene):
            p_api = PhysxSchema.PhysxSceneAPI.Apply(prim_s)
            p_api.CreateTimeStepsPerSecondAttr(60)
            settings_iface.set("/physics/minFrameRate", 60)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_play_every_frame(True)
    timeline.set_time_codes_per_second(60.0)
    timeline.play()
    for _ in range(18):
        app.update()
    carb.settings.get_settings().set("/rtx/reflections/enabled", True)

    body = Articulation(str(art_root.GetPath()))
    rp_pet = RigidPrim("/World/P4Items/PetPerp")
    rp_pack = RigidPrim("/World/P4Items/PackParallel")
    rp_can = RigidPrim("/World/P4Items/CanFlush")

    arm_idx = body.get_dof_indices(["joint1", "joint2", "joint3", "joint4"])
    grip_idx = body.get_dof_indices(["gripper_left_joint", "gripper_right_joint"])
    wheel_idx = body.get_dof_indices(["wheel_left_joint", "wheel_right_joint"])
    dof_names = list(body.dof_names)
    wl_dof_i = dof_names.index("wheel_left_joint")
    wr_dof_i = dof_names.index("wheel_right_joint")

    # Runtime audit counters (never hardcoded literals!)
    audit_counters = {
        "case_boundary_robot_resets": 0,
        "within_case_robot_pose_writes": 0,
        "post_spawn_item_pose_writes": 0,
        "scripted_stimulus_obstacle_writes": 0,
        "physics_attachments_or_welds_used": 0,
        "unauthorized_reverse_attempts_blocked": 0,
        "expired_reverse_grants_blocked": 0,
        "unauthorized_turn_attempts_blocked": 0,
        "total_reverse_wheel_cmd_ticks": 0,
        "total_app_updates": 18,
        "unmonitored_active_case_app_updates": 0,
    }
    in_active_case = [False]
    stimulus_log: list[dict] = []
    live_stimulus_obs_xy = [9.0, 9.0]

    def advance_app_only(n: int = 1):
        for _ in range(n):
            if active_mon[0] is not None or in_active_case[0]:
                # Never advance physics unmonitored during an active case: route 100% through `step_sim()`!
                step_sim()
            else:
                app.update()
                tick_counter[0] += 1
                audit_counters["total_app_updates"] += 1

    def set_stimulus_obstacle_pos(wx: float, wy: float, wz: float, reason: str, flush_render: bool = False):
        obs_translate_op.Set(Gf.Vec3d(float(wx), float(wy), float(wz)))
        live_stimulus_obs_xy[0], live_stimulus_obs_xy[1] = float(wx), float(wy)
        audit_counters["scripted_stimulus_obstacle_writes"] += 1
        stimulus_log.append(
            {
                "sim_time_s": round(float(timeline.get_current_time()), 4),
                "pos_xyz_m": [round(wx, 4), round(wy, 4), round(wz, 4)],
                "reason": reason,
            }
        )
        if flush_render:
            advance_app_only(8)

    def set_view(eye, tgt, flush_render: bool = True):
        m = look_at_matrix(eye, tgt)
        scam_xf.Set(m)
        if persp_op is not None:
            persp_op.Set(m)
        if flush_render:
            advance_app_only(6)

    def item_center_world(rp: RigidPrim, c_local: tuple[float, float, float]) -> tuple[np.ndarray, float]:
        pos, quat = rp.get_world_poses()
        x, y, z = map(float, pos.numpy()[0])
        w_, xq, yq, zq = map(float, quat.numpy()[0])
        vx, vy, vz = c_local
        tx_ = 2 * (yq * vz - zq * vy)
        ty_ = 2 * (zq * vx - xq * vz)
        tz_ = 2 * (xq * vy - yq * vx)
        cx = x + vx + w_ * tx_ + (yq * tz_ - zq * ty_)
        cy = y + vy + w_ * ty_ + (zq * tx_ - xq * tz_)
        cz = z + vz + w_ * tz_ + (xq * ty_ - yq * tx_)
        ax_x = 2 * (xq * zq + w_ * yq)
        ax_y = 2 * (yq * zq - w_ * xq)
        return np.array([cx, cy, cz], dtype=np.float64), math.atan2(ax_y, ax_x)

    def robot_pose_and_tilt_world() -> tuple[float, float, float, float, float, float, float]:
        pos, quat = body.get_world_poses()
        px, py, _ = map(float, pos.numpy()[0])
        qw, qx, qy, qz = map(float, quat.numpy()[0])
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        lin_v = body.get_velocities()[0].numpy()[0]
        vx_b = math.cos(yaw) * float(lin_v[0]) + math.sin(yaw) * float(lin_v[1])
        return px, py, yaw, math.degrees(roll), math.degrees(pitch), vx_b, float(lin_v[2])

    def robot_pose_world() -> tuple[float, float, float]:
        px, py, yaw, _, _, _, _ = robot_pose_and_tilt_world()
        return px, py, yaw

    def world_to_base_gt(wx: float, wy: float) -> tuple[float, float]:
        rx, ry, ryaw = robot_pose_world()
        c, s = math.cos(ryaw), math.sin(ryaw)
        dx, dy = wx - rx, wy - ry
        return c * dx + s * dy, -s * dx + c * dy

    def current_arm_q() -> list[float]:
        pos = body.get_dof_positions().numpy()[0]
        return [float(pos[dof_names.index(f"joint{i}")]) for i in (1, 2, 3, 4)]

    def live_tcp_base() -> np.ndarray:
        xfc = UsdGeom.XformCache(Usd.TimeCode.Default())
        tf_w_link5 = np.array(xfc.GetLocalToWorldTransform(wrist_prim), dtype=np.float64)
        p_w = (tcp_urdf_from_link5 @ tf_w_link5)[3, :3]
        rx, ry, ryaw = robot_pose_world()
        c, s = math.cos(ryaw), math.sin(ryaw)
        dx, dy = float(p_w[0]) - rx, float(p_w[1]) - ry
        return np.array([c * dx + s * dy, -s * dx + c * dy, float(p_w[2])], dtype=np.float64)

    # Pure wheel-encoder differential-drive odometry state `(x, y, yaw, prev_wl_rad, prev_wr_rad)`
    odom_state = [0.0, 0.0, 0.0, 0.0, 0.0]

    def odom_pose() -> tuple[float, float, float]:
        return odom_state[0], odom_state[1], odom_state[2]

    def odom_to_base(ox: float, oy: float) -> tuple[float, float]:
        rx, ry, ryaw = odom_pose()
        c, s = math.cos(ryaw), math.sin(ryaw)
        dx, dy = ox - rx, oy - ry
        return c * dx + s * dy, -s * dx + c * dy

    def base_to_odom(bx: float, by: float) -> tuple[float, float]:
        rx, ry, ryaw = odom_pose()
        c, s = math.cos(ryaw), math.sin(ryaw)
        return rx + c * bx - s * by, ry + s * bx + c * by

    # Unified immutable ReverseGrant + TurnGrant safety gate!
    active_reverse_grant: list[MappingProxyType | dict | None] = [None]
    grant_first_rev_tick: list[int | None] = [None]
    active_turn_grant: list[dict | None] = [None]
    require_turn_grant = [False]
    in_production_p4_3 = [False]
    phase_reverse_cmd_ticks = [0]
    phase_turn_cmd_ticks = [0]

    def _record_wheel_trace_tick(kind: str, flush: bool = True):
        target_summary = wheel_cmd_trace_summary if in_production_p4_3[0] else adv_wheel_cmd_trace_summary
        target_summary[kind] = int(target_summary[kind]) + 1
        if flush:
            # Flush live trace immediately after EVERY counted wheel actuation (both adversarial & production)!
            persist_live_trace(force=True)

    def command_wheels(wl_rad_s: float, wr_rad_s: float, hold_counts: dict | None = None):
        wl_exec = float(wl_rad_s)
        wr_exec = float(wr_rad_s)
        v_lin = 0.5 * WHEEL_RADIUS_M * (wl_exec + wr_exec)
        w_ang = (WHEEL_RADIUS_M / WHEEL_TRACK_M) * (wr_exec - wl_exec)
        is_rev_cmd = False
        is_turn_cmd = False
        if v_lin < 0.0:
            if w_ang != 0.0:
                audit_counters["unauthorized_reverse_attempts_blocked"] += 1
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                raise RuntimeError(
                    f"CRITICAL GUARD VIOLATION: combined reverse-and-turn command forbidden (v={v_lin:.6f} m/s, wz={w_ang:.6f} rad/s)!"
                )
            grant = active_reverse_grant[0]
            if grant is None:
                audit_counters["unauthorized_reverse_attempts_blocked"] += 1
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                raise RuntimeError(f"CRITICAL GUARD VIOLATION: reverse wheel command v={v_lin:.6f} m/s without active ReverseGrant!")
            age_ticks = tick_counter[0] - int(grant["grant_sim_tick"])
            max_start_ticks = int(grant.get("max_start_delay_ticks", grant.get("max_age_ticks", 95)))
            max_total_ticks = int(grant.get("max_total_exec_ticks", 240))
            if grant_first_rev_tick[0] is None:
                if age_ticks > max_start_ticks:
                    audit_counters["expired_reverse_grants_blocked"] += 1
                    active_reverse_grant[0] = None
                    body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                    raise RuntimeError(
                        f"CRITICAL GUARD VIOLATION: expired ReverseGrant before reverse start (age={age_ticks} > max_start={max_start_ticks})!"
                    )
            elif age_ticks > max_total_ticks:
                audit_counters["expired_reverse_grants_blocked"] += 1
                active_reverse_grant[0] = None
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                raise RuntimeError(
                    f"CRITICAL GUARD VIOLATION: ReverseGrant exceeded execution lifetime (age={age_ticks} > max_total={max_total_ticks})!"
                )
            ox, oy, _ = odom_pose()
            # Measure net rearward travel strictly relative to the IMMUTABLE granting-poll odometry pose!
            cx_g = float(grant["check_odom_x"])
            cy_g = float(grant["check_odom_y"])
            cyaw_g = float(grant["check_odom_yaw"])
            net_rearward_from_grant = -((ox - cx_g) * math.cos(cyaw_g) + (oy - cy_g) * math.sin(cyaw_g))
            rem_rev_m = float(grant["permitted_net_offset_m"]) - net_rearward_from_grant
            if rem_rev_m <= 0.0:
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                return
            # Unconditional predictive 1-tick (`dt = 1/60 s`) rearward cap so no reverse command can ever step past `permitted_net_offset_m`!
            if (-v_lin) / 60.0 > rem_rev_m:
                v_lin = -rem_rev_m * 60.0
                wl_exec = wr_exec = v_lin / WHEEL_RADIUS_M
            if grant_first_rev_tick[0] is None:
                grant_first_rev_tick[0] = tick_counter[0]
            is_rev_cmd = True
        if require_turn_grant[0] and w_ang != 0.0:
            tg = active_turn_grant[0]
            if tg is None:
                audit_counters["unauthorized_turn_attempts_blocked"] += 1
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                raise RuntimeError(f"CRITICAL GUARD VIOLATION: turn command wz={w_ang:.6f} rad/s without verified TurnClearanceGrant!")
            age_t = tick_counter[0] - int(tg["grant_sim_tick"])
            if age_t > int(tg["max_exec_ticks"]):
                audit_counters["unauthorized_turn_attempts_blocked"] += 1
                active_turn_grant[0] = None
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                raise RuntimeError(f"CRITICAL GUARD VIOLATION: expired TurnClearanceGrant ({age_t} > {tg['max_exec_ticks']} ticks)!")
            _, _, oyaw_cur = odom_pose()
            rot_so_far = math.atan2(math.sin(oyaw_cur - float(tg["start_yaw_rad"])), math.cos(oyaw_cur - float(tg["start_yaw_rad"])))
            dyaw_g = float(tg["dyaw_rad"])
            sign_g = 1.0 if dyaw_g >= 0.0 else -1.0
            signed_rot = rot_so_far * sign_g
            pred_signed_rot = signed_rot + (w_ang * sign_g) / 60.0
            # Zero deadband, zero wrong-direction tolerance (`w_ang * dyaw_g <= 0.0`), AND hard predictive pre-command `<= 0.015 rad` cap!
            if (
                abs(dyaw_g) <= 1e-6
                or (w_ang * dyaw_g) <= 0.0
                or signed_rot < -0.015
                or signed_rot > abs(dyaw_g) + 0.015
                or pred_signed_rot > abs(dyaw_g) + 0.015
            ):
                audit_counters["unauthorized_turn_attempts_blocked"] += 1
                body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
                raise RuntimeError(
                    f"CRITICAL GUARD VIOLATION: turn command wz={w_ang:.4f} outside TurnClearanceGrant sweep "
                    f"(rot={rot_so_far:.4f}, pred_signed={pred_signed_rot:.4f}, grant={dyaw_g:.4f})!"
                )
            is_turn_cmd = True
        # Actuate wheels FIRST: if `set_dof_velocity_targets` raises, neither wheel summary nor `hold_counts` is incremented!
        # Once `set_dof_velocity_targets` succeeds, BOTH counts are committed in memory and RETAINED even if a checkpoint fails!
        if inject_next_target_write_error[0] is not None:
            tw_msg = inject_next_target_write_error[0]
            inject_next_target_write_error[0] = None
            raise RuntimeError(tw_msg)
        body.set_dof_velocity_targets([wl_exec, wr_exec], dof_indices=wheel_idx)
        mon = active_mon[0]
        if mon is not None:
            if wl_exec != 0.0 or wr_exec != 0.0:
                mon["wheels_stopped_ticks"] = 0
                mon["stat_tilt_ref"] = None
        need_flush = False
        if is_rev_cmd:
            phase_reverse_cmd_ticks[0] += 1
            audit_counters["total_reverse_wheel_cmd_ticks"] += 1
            _record_wheel_trace_tick("reverse_ticks", flush=False)
            if hold_counts is not None:
                hold_counts["reverse_ticks"] = int(hold_counts["reverse_ticks"]) + 1
            need_flush = True
        if is_turn_cmd or w_ang != 0.0:
            if is_turn_cmd:
                phase_turn_cmd_ticks[0] += 1
            _record_wheel_trace_tick("turn_ticks", flush=False)
            if hold_counts is not None:
                hold_counts["yaw_ticks"] = int(hold_counts["yaw_ticks"]) + 1
            need_flush = True
        elif v_lin > 0.0:
            _record_wheel_trace_tick("forward_ticks", flush=False)
            if hold_counts is not None:
                hold_counts["forward_ticks"] = int(hold_counts["forward_ticks"]) + 1
            need_flush = True
        elif hold_counts is not None and not is_rev_cmd:
            hold_counts["zero_ticks"] = int(hold_counts["zero_ticks"]) + 1
            need_flush = True
        if need_flush:
            persist_live_trace(force=True)

    def execute_longitudinal_pose_hold_tick(grant_ref: MappingProxyType | dict, counts_dict: dict):
        """Shared equal-wheel (`wl == wr`, `w_ang == 0.0`) longitudinal hold step used by BOTH Stage-1c AND P4-3a tests."""
        ox_h, oy_h, _ = odom_pose()
        fwd_drift = (ox_h - float(grant_ref["check_odom_x"])) * math.cos(float(grant_ref["check_odom_yaw"])) + (
            oy_h - float(grant_ref["check_odom_y"])
        ) * math.sin(float(grant_ref["check_odom_yaw"]))
        if abs(fwd_drift) > 0.00002:
            age_h = tick_counter[0] - int(grant_ref["grant_sim_tick"])
            if active_reverse_grant[0] is not grant_ref or age_h > int(grant_ref["max_start_delay_ticks"]):
                command_wheels(0.0, 0.0)
                raise RuntimeError(
                    f"CRITICAL GUARD VIOLATION: Stage-1c pose-hold correction denied (grant active={active_reverse_grant[0] is grant_ref}, age={age_h})!"
                )
            v_corr = max(-0.035, min(0.035, -54.0 * fwd_drift))
            w_rad_s = v_corr / WHEEL_RADIUS_M
            command_wheels(w_rad_s, w_rad_s, hold_counts=counts_dict)
        else:
            command_wheels(0.0, 0.0, hold_counts=counts_dict)

    def scan_turn_sweep_depth_base(q_return_hold: list[float] = LOOK_Q, grip_hold: float = GRIP_OPEN) -> dict:
        """Stationary (`0.00 m/s, 0.00 rad/s` via `command_wheels`) 6-azimuth turret scan registered to post-scan grant pose."""
        command_wheels(0.0, 0.0)
        ox_s0, oy_s0, oyaw_s0 = odom_pose()
        wx_s0, wy_s0, wyaw_s0 = robot_pose_world()
        pose_pairs = [((ox_s0, oy_s0, oyaw_s0), (wx_s0, wy_s0, wyaw_s0))]
        scan_j1s = (0.0, 1.05, 2.10, 3.04, -2.10, -1.05)
        ox_parts, oy_parts, bz_parts = [], [], []
        shas = []
        last_fid = -1
        any_dup = False
        for j1_s in scan_j1s:
            q_s = [j1_s, -0.82, 0.52, 1.03]
            q_cur_s = current_arm_q()
            q_tgt_s = sag_compensated(q_s)
            dj1 = abs(q_tgt_s[0] - q_cur_s[0])
            n_pan = max(8, int(round(max(0.16, 0.22 * dj1) * 60.0)))
            for kp in range(1, n_pan + 1):
                u = kp / n_pan
                sc = u * u * (3.0 - 2.0 * u)
                command_wheels(0.0, 0.0)
                command_arm([q_cur_s[j] + sc * (q_tgt_s[j] - q_cur_s[j]) for j in range(4)], grip_hold)
                step_sim()
            for _ in range(3):
                command_wheels(0.0, 0.0)
                command_arm(q_tgt_s, grip_hold)
                step_sim()
            obs_s = unproject_wrist_depth_base(stride=2, advance_for_fresh_render=True)
            ox_k, oy_k, oyaw_k = odom_pose()
            pose_pairs.append(((ox_k, oy_k, oyaw_k), robot_pose_world()))
            if obs_s.get("duplicate_exposure", False):
                any_dup = True
            if obs_s["bx"].size > 0:
                bx_s, by_s, bz_s = obs_s["bx"], obs_s["by"], obs_s["bz"]
                # Filter robot self-body/tires in THIS exposure's own `base_footprint` frame before rigid pose registration!
                self_s = (
                    ((bx_s >= -0.215) & (bx_s <= 0.090) & (np.abs(by_s) <= 0.156))
                    | ((np.abs(bx_s) <= 0.052) & (np.abs(by_s) <= 0.178) & (bz_s <= 0.082))
                    | ((bx_s >= -0.085) & (bx_s <= 0.105) & (np.abs(by_s) <= 0.095) & (bz_s > 0.080))
                )
                ext_s = ~self_s
                if np.any(ext_s):
                    ck, sk = math.cos(oyaw_k), math.sin(oyaw_k)
                    ox_parts.append(ox_k + ck * bx_s[ext_s] - sk * by_s[ext_s])
                    oy_parts.append(oy_k + sk * bx_s[ext_s] + ck * by_s[ext_s])
                    bz_parts.append(bz_s[ext_s])
            shas.append(str(obs_s.get("depth_sha16", "none")))
            last_fid = int(obs_s["frame_id"])
        # Return arm smoothly to `q_return_hold` while chassis remains stationary before minting TurnClearanceGrant!
        q_cur_e = current_arm_q()
        q_tgt_e = sag_compensated(q_return_hold)
        n_ret = max(10, int(round(max(0.20, 0.22 * abs(q_tgt_e[0] - q_cur_e[0])) * 60.0)))
        for kr in range(1, n_ret + 1):
            u = kr / n_ret
            sc = u * u * (3.0 - 2.0 * u)
            command_wheels(0.0, 0.0)
            command_arm([q_cur_e[j] + sc * (q_tgt_e[j] - q_cur_e[j]) for j in range(4)], grip_hold)
            step_sim()
        ox_g, oy_g, oyaw_g = odom_pose()
        wx_g, wy_g, wyaw_g = robot_pose_world()
        pose_pairs.append(((ox_g, oy_g, oyaw_g), (wx_g, wy_g, wyaw_g)))
        cg_o, sg_o = math.cos(oyaw_g), math.sin(oyaw_g)
        cg_w, sg_w = math.cos(wyaw_g), math.sin(wyaw_g)
        max_raw_xy_drift_mm = 0.0
        max_raw_yaw_drift_deg = 0.0
        max_reg_xy_err_mm = 0.0
        max_reg_yaw_err_deg = 0.0
        for (ox_i, oy_i, oyaw_i), (wx_i, wy_i, wyaw_i) in pose_pairs:
            max_raw_xy_drift_mm = max(max_raw_xy_drift_mm, math.hypot(wx_i - wx_g, wy_i - wy_g) * 1000.0)
            dyaw_w = math.atan2(math.sin(wyaw_i - wyaw_g), math.cos(wyaw_i - wyaw_g))
            dyaw_o = math.atan2(math.sin(oyaw_i - oyaw_g), math.cos(oyaw_i - oyaw_g))
            max_raw_yaw_drift_deg = max(max_raw_yaw_drift_deg, abs(math.degrees(dyaw_w)))
            rel_ox = cg_o * (ox_i - ox_g) + sg_o * (oy_i - oy_g)
            rel_oy = -sg_o * (ox_i - ox_g) + cg_o * (oy_i - oy_g)
            rel_wx = cg_w * (wx_i - wx_g) + sg_w * (wy_i - wy_g)
            rel_wy = -sg_w * (wx_i - wx_g) + cg_w * (wy_i - wy_g)
            max_reg_xy_err_mm = max(max_reg_xy_err_mm, math.hypot(rel_ox - rel_wx, rel_oy - rel_wy) * 1000.0)
            max_reg_yaw_err_deg = max(
                max_reg_yaw_err_deg,
                abs(math.degrees(math.atan2(math.sin(dyaw_o - dyaw_w), math.cos(dyaw_o - dyaw_w)))),
            )
        z0 = np.zeros(0, dtype=np.float64)
        if ox_parts:
            ox_all = np.concatenate(ox_parts)
            oy_all = np.concatenate(oy_parts)
            dx_all = ox_all - ox_g
            dy_all = oy_all - oy_g
            bx_reg = cg_o * dx_all + sg_o * dy_all
            by_reg = -sg_o * dx_all + cg_o * dy_all
            bz_reg = np.concatenate(bz_parts)
        else:
            bx_reg, by_reg, bz_reg = z0, z0, z0
        return {
            "bx": bx_reg,
            "by": by_reg,
            "bz": bz_reg,
            "grant_odom_pose": (ox_g, oy_g, oyaw_g),
            "registered_to_grant_pose": True,
            # Keep full unrounded float64 precision for exact threshold testing before logging!
            "max_raw_scan_xy_drift_mm": float(max_raw_xy_drift_mm),
            "max_raw_scan_yaw_drift_deg": float(max_raw_yaw_drift_deg),
            "max_post_registration_xy_err_mm": float(max_reg_xy_err_mm),
            "max_post_registration_yaw_err_deg": float(max_reg_yaw_err_deg),
            "frame_id": last_fid,
            "depth_sha16": hashlib.sha256("|".join(shas).encode("utf-8")).hexdigest()[:16],
            "scan_view_shas": shas,
            "duplicate_exposure": any_dup,
        }

    def acquire_turn_clearance_grant(
        target_yaw_rad: float,
        required_exit_y_odom: float | None = None,
        achieved_y_odom: float | None = None,
        obs_cloud_base: dict | None = None,
        q_return_hold: list[float] = LOOK_Q,
        max_exec_ticks: int = 210,
    ) -> dict:
        """Verifies full exit arrival BOTH pre-scan AND at post-scan grant pose, full-precision drift bounds, fresh observed
        floor INSIDE every quartile (front & rear-deck) of `[-0.227, +0.100] x [-0.168, +0.168]` for ALL nonzero turns, AND 0 obstacles."""
        active_turn_grant[0] = None
        phase_turn_cmd_ticks[0] = 0
        if required_exit_y_odom is not None and achieved_y_odom is not None:
            if achieved_y_odom < required_exit_y_odom - 1e-4:
                return {
                    "granted": False,
                    "reason": "INCOMPLETE_EXIT_SHORT_OF_SAFE_POSE",
                    "required_exit_y_odom": round(required_exit_y_odom, 4),
                    "achieved_y_odom": round(achieved_y_odom, 4),
                    "turn_cmds_issued": 0,
                }
        obs = obs_cloud_base if obs_cloud_base is not None else scan_turn_sweep_depth_base(q_return_hold=q_return_hold)
        max_raw_xy_mm = float(obs.get("max_raw_scan_xy_drift_mm", 0.0))
        max_raw_yaw_deg = float(obs.get("max_raw_scan_yaw_drift_deg", 0.0))
        max_reg_xy_mm = float(obs.get("max_post_registration_xy_err_mm", 0.0))
        max_reg_yaw_deg = float(obs.get("max_post_registration_yaw_err_deg", 0.0))
        if max_raw_xy_mm > 15.0 or max_raw_yaw_deg > 2.0 or max_reg_xy_mm > 2.5 or max_reg_yaw_deg > 0.6:
            return {
                "granted": False,
                "reason": "EXCESS_CHASSIS_DRIFT_DURING_SCAN_HOLD",
                "max_raw_scan_xy_drift_mm": round(max_raw_xy_mm, 6),
                "max_raw_scan_yaw_drift_deg": round(max_raw_yaw_deg, 6),
                "max_post_registration_xy_err_mm": round(max_reg_xy_mm, 6),
                "max_post_registration_yaw_err_deg": round(max_reg_yaw_deg, 6),
                "turn_cmds_issued": 0,
            }
        if "grant_odom_pose" in obs:
            _, post_scan_y, cur_yaw = map(float, obs["grant_odom_pose"])
        else:
            _, post_scan_y, cur_yaw = odom_pose()
            if achieved_y_odom is not None:
                post_scan_y = float(achieved_y_odom)
        if required_exit_y_odom is not None and post_scan_y < required_exit_y_odom - 1e-4:
            return {
                "granted": False,
                "reason": "POST_SCAN_DRIFT_BELOW_EXIT_SAFE_POSE",
                "required_exit_y_odom": round(required_exit_y_odom, 6),
                "post_scan_y_odom": round(post_scan_y, 6),
                "turn_cmds_issued": 0,
            }
        dyaw = math.atan2(math.sin(target_yaw_rad - cur_yaw), math.cos(target_yaw_rad - cur_yaw))
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        dup_exp = bool(obs.get("duplicate_exposure", False))
        if bx.size < 40 or dup_exp:
            return {
                "granted": False,
                "reason": "EMPTY_OR_DUPLICATE_TURN_DEPTH_HOLD",
                "cloud_pts": int(bx.size),
                "duplicate_exposure": dup_exp,
                "turn_cmds_issued": 0,
            }
        # Exclude points strictly inside the robot's own stationary chassis deck/Pi-Cam (`[-0.215, +0.090] x [-0.156, +0.156]`)
        # AND its own stationary left/right drive tires (`|bx| <= 0.052`, `|by| <= 0.178`, `bz <= 0.082`) & turret column!
        is_self_chassis = (
            ((bx >= -0.215) & (bx <= 0.090) & (np.abs(by) <= 0.156))
            | ((np.abs(bx) <= 0.052) & (np.abs(by) <= 0.178) & (bz <= 0.082))
            | ((bx >= -0.085) & (bx <= 0.105) & (np.abs(by) <= 0.095) & (bz > 0.080))
        )
        floor_mask = (~is_self_chassis) & (bz <= 0.024)
        fx_pts, fy_pts = bx[floor_mask], by[floor_mask]
        hit_floor_all = np.zeros(fx_pts.shape[0], dtype=bool)
        q_front_pts: list[int] = []
        q_rear_pts: list[int] = []
        for q_i in range(4):
            hf_q = np.zeros(fx_pts.shape[0], dtype=bool)
            hr_q = np.zeros(fx_pts.shape[0], dtype=bool)
            for k_s in range(q_i * 4 + 1, (q_i + 1) * 4 + 1):
                a = (k_s / 16.0) * dyaw
                ca, sa = math.cos(a), math.sin(a)
                lx = ca * fx_pts + sa * fy_pts
                ly = -sa * fx_pts + ca * fy_pts
                in_obb = (lx >= -0.227) & (lx <= 0.100) & (np.abs(ly) <= 0.168)
                hit_floor_all |= in_obb
                hf_q |= in_obb & (lx >= -0.060)
                hr_q |= in_obb & (lx < -0.060)
            q_front_pts.append(int(np.sum(hf_q)))
            q_rear_pts.append(int(np.sum(hr_q)))
        n_in_sweep_floor = int(np.sum(hit_floor_all))
        min_q_req = 4 if abs(dyaw) >= 0.20 else 2
        min_tot_req = 24 if abs(dyaw) >= 0.20 else 16
        sweep_covered = bool(
            abs(dyaw) > 1e-6
            and n_in_sweep_floor >= min_tot_req
            and min(q_front_pts) >= min_q_req
            and min(q_rear_pts) >= min_q_req
        )
        if not sweep_covered:
            return {
                "granted": False,
                "reason": "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD",
                "in_sweep_floor_pts": n_in_sweep_floor,
                "quartile_front_sweep_floor_pts": q_front_pts,
                "quartile_rear_sweep_floor_pts": q_rear_pts,
                "turn_cmds_issued": 0,
            }
        obs_3d = (~is_self_chassis) & (bz > 0.024) & (bz < 0.340)
        if np.any(obs_3d):
            ox_pts, oy_pts = bx[obs_3d], by[obs_3d]
            hit_sweep = np.zeros(ox_pts.shape[0], dtype=bool)
            # Sweep chassis OBB `[-0.212, +0.085] x [-0.153, +0.153]` (+15 mm margin) across 17 intermediate yaw steps!
            for k_s in range(17):
                a = (k_s / 16.0) * dyaw
                ca, sa = math.cos(a), math.sin(a)
                lx = ca * ox_pts + sa * oy_pts
                ly = -sa * ox_pts + ca * oy_pts
                hit_sweep |= (lx >= -0.227) & (lx <= 0.100) & (np.abs(ly) <= 0.168)
            n_sweep_obs = int(np.sum(hit_sweep))
            if n_sweep_obs >= 3:
                return {
                    "granted": False,
                    "reason": "ROTATION_CORNER_SWEEP_OBSTRUCTED",
                    "sweep_obs_pts": n_sweep_obs,
                    "turn_cmds_issued": 0,
                }
        grant_t = MappingProxyType(
            {
                "granted": True,
                "reason": "EXIT_REACHED_AND_SWEEP_CLEAR",
                "start_yaw_rad": cur_yaw,
                "target_yaw_rad": target_yaw_rad,
                "dyaw_rad": dyaw,
                "delta_yaw_deg": round(math.degrees(dyaw), 1),
                "in_sweep_floor_pts": n_in_sweep_floor,
                "quartile_front_sweep_floor_pts": q_front_pts,
                "quartile_rear_sweep_floor_pts": q_rear_pts,
                "registered_to_grant_pose": bool(obs.get("registered_to_grant_pose", False)),
                "post_scan_y_odom": round(post_scan_y, 6),
                "max_raw_scan_xy_drift_mm": round(max_raw_xy_mm, 6),
                "max_raw_scan_yaw_drift_deg": round(max_raw_yaw_deg, 6),
                "max_post_registration_xy_err_mm": round(max_reg_xy_mm, 6),
                "max_post_registration_yaw_err_deg": round(max_reg_yaw_deg, 6),
                "frame_id": obs["frame_id"],
                "depth_sha16": obs.get("depth_sha16", "synth"),
                "grant_sim_tick": tick_counter[0],
                "max_exec_ticks": max_exec_ticks,
            }
        )
        active_turn_grant[0] = grant_t
        return dict(grant_t)

    def reset_robot_for_independent_case(x: float, y: float, yaw_deg: float, q_arm=LOOK_Q, grip: float = GRIP_OPEN):
        if in_active_case[0]:
            audit_counters["within_case_robot_pose_writes"] += 1
            raise RuntimeError("Forbidden robot pose write inside active case!")
        audit_counters["case_boundary_robot_resets"] += 1
        active_reverse_grant[0] = None
        grant_first_rev_tick[0] = None
        active_turn_grant[0] = None
        require_turn_grant[0] = False
        hy = 0.5 * math.radians(yaw_deg)
        quat = [math.cos(hy), 0.0, 0.0, math.sin(hy)]
        body.set_dof_velocity_targets([0.0, 0.0], dof_indices=wheel_idx)
        body.set_world_poses(positions=[[x, y, 0.002]], orientations=[quat])
        body.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        qc = sag_compensated(q_arm)
        body.set_dof_positions(qc, dof_indices=arm_idx)
        body.set_dof_position_targets(qc, dof_indices=arm_idx)
        body.set_dof_positions([grip, grip], dof_indices=grip_idx)
        body.set_dof_position_targets([grip, grip], dof_indices=grip_idx)
        advance_app_only(130)
        rx_s, ry_s, ryaw_s = robot_pose_world()
        dofs = body.get_dof_positions().numpy()[0]
        odom_state[:] = [rx_s, ry_s, ryaw_s, float(dofs[wl_dof_i]), float(dofs[wr_dof_i])]

    def new_case_monitor(wall_pt_xy: tuple[float, float], wall_inward_n_xy: tuple[float, float]) -> dict:
        _, _, _, r0, p0, _, _ = robot_pose_and_tilt_world()
        c_can0, _ = item_center_world(rp_can, c_can)
        return {
            "wall_pt": np.array([wall_pt_xy[0], wall_pt_xy[1], 0.0], dtype=np.float64),
            "wall_n": np.array([wall_inward_n_xy[0], wall_inward_n_xy[1], 0.0], dtype=np.float64),
            "base_roll0_deg": r0,
            "base_pitch0_deg": p0,
            "whole_case_min_d435_wall_m": 999.0,
            "whole_case_min_left_jaw_wall_m": 999.0,
            "whole_case_min_right_jaw_wall_m": 999.0,
            "manip_phase_min_d435_wall_m": 999.0,
            "manip_phase_min_left_jaw_wall_m": 999.0,
            "manip_phase_min_right_jaw_wall_m": 999.0,
            "in_manip_phase": True,
            "min_left_finger_floor_m": 999.0,
            "min_right_finger_floor_m": 999.0,
            "max_chassis_tilt_excursion_deg": 0.0,
            "low_arm_max_chassis_tilt_excursion_deg": 0.0,
            "wheels_stopped_ticks": 20,
            "stat_tilt_ref": (r0, p0),
            "peak_chassis_abs_vz_mps": 0.0,
            "track_can_sep": False,
            "in_nav_only_subphase": False,
            "nav_min_wheel_can_sep_m": 999.0,
            "nav_min_chassis_can_sep_m": 999.0,
            "min_wheel_can_sep_m": 999.0,
            "min_chassis_can_sep_m": 999.0,
            "min_jaw_stl_can_sep_m": 999.0,
            "track_rear_obs_obb": False,
            "min_live_obb_rear_obs_gap_m": 999.0,
            "can_ref_xy": c_can0[:2].copy(),
            "current_phase_name": "init",
            "first_can_motion_over_2mm_nav_phase": None,
            "first_can_motion_attribution": None,
            "lock_q_ref": None,
            "lock_cmd_ref": None,
            "lock_non_wrist_only": False,
            "max_lock_err_deg": 0.0,
            "max_cmd_lock_delta_deg": 0.0,
            "last_cmd_q": None,
            "physx_contact_counts": {
                "jaw_can": 0,
                "chassis_can": 0,
                "wheel_can": 0,
                "jaw_wall": 0,
                "d435_wall": 0,
                "wrist_link5_wall": 0,
                "finger_floor": 0,
            },
            "wall_contact_collider_pairs": [],
            "first_physx_can_contact": None,
            "start_sim_tick": tick_counter[0],
            "monitored_sim_ticks": 0,
        }

    active_mon: list[dict | None] = [None]
    hud_state = {"banner": "P4 Wall-Constrained Grasp Demo", "subtitle": "Initializing PhysX...", "depth_pip": False}
    tick_counter = [0]
    depth_frame_counter = [0]
    mp4_path = out_dir / "p4_wall_demo.mp4"
    ffmpeg_proc = None
    if not args.no_video:
        ffmpeg_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "1280x720",
                "-r",
                "30",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def compose_hud_frame(
        banner: str,
        subtitle: str,
        show_depth_pip: bool,
        frozen_w_rgb: np.ndarray | None = None,
        frozen_w_depth: np.ndarray | None = None,
    ) -> np.ndarray | None:
        s_rgb = s_ann.get_data()
        w_rgb = frozen_w_rgb if frozen_w_rgb is not None else w_ann.get_data()
        if s_rgb is None or not s_rgb.size:
            return None
        main_bgr = cv2.cvtColor(np.asarray(s_rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
        if w_rgb is not None and w_rgb.size:
            pip = cv2.cvtColor(np.asarray(w_rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
            ph, pw = pip.shape[:2]
            x0, y0 = main_bgr.shape[1] - pw - 20, 28
            cv2.rectangle(main_bgr, (x0 - 3, y0 - 26), (x0 + pw + 3, y0 + ph + 3), (20, 20, 24), -1)
            cv2.rectangle(main_bgr, (x0 - 3, y0 - 26), (x0 + pw + 3, y0 + ph + 3), (80, 220, 255), 2)
            cv2.putText(main_bgr, "Wrist D435 RGB (424x240)", (x0 + 6, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 220, 255), 1, cv2.LINE_AA)
            main_bgr[y0 : y0 + ph, x0 : x0 + pw] = pip

            if show_depth_pip:
                d_raw = frozen_w_depth if frozen_w_depth is not None else w_depth_ann.get_data()
                if d_raw is not None and d_raw.size:
                    d_arr = np.asarray(d_raw, dtype=np.float32)
                    d_norm = np.clip((d_arr - 0.12) / 0.78, 0.0, 1.0)
                    d_u8 = (255.0 * (1.0 - d_norm)).astype(np.uint8)
                    d_col = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                    d_col[~np.isfinite(d_arr) | (d_arr <= 0.05)] = (18, 18, 22)
                    yd = y0 + ph + 34
                    cv2.rectangle(main_bgr, (x0 - 3, yd - 26), (x0 + pw + 3, yd + ph + 3), (20, 20, 24), -1)
                    cv2.rectangle(main_bgr, (x0 - 3, yd - 26), (x0 + pw + 3, yd + ph + 3), (120, 255, 150), 2)
                    cv2.putText(main_bgr, "Wrist D435 3D Depth (Decision Frame)", (x0 + 6, yd - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (120, 255, 150), 1, cv2.LINE_AA)
                    main_bgr[yd : yd + ph, x0 : x0 + pw] = d_col

        overlay = main_bgr.copy()
        cv2.rectangle(overlay, (16, main_bgr.shape[0] - 88), (925, main_bgr.shape[0] - 16), (18, 20, 26), -1)
        cv2.addWeighted(overlay, 0.78, main_bgr, 0.22, 0, main_bgr)
        cv2.putText(main_bgr, banner, (28, main_bgr.shape[0] - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.61, (100, 245, 160), 2, cv2.LINE_AA)
        cv2.putText(main_bgr, subtitle, (28, main_bgr.shape[0] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 235, 240), 1, cv2.LINE_AA)
        return main_bgr

    def command_arm(qk: list[float], grip: float):
        body.set_dof_position_targets(qk, dof_indices=arm_idx)
        body.set_dof_position_targets([grip, grip], dof_indices=grip_idx)
        mon = active_mon[0]
        if mon is not None:
            mon["last_cmd_q"] = list(qk)
            if mon["lock_cmd_ref"] is not None:
                j_range = (0, 1, 2) if mon["lock_non_wrist_only"] else (0, 1, 2, 3)
                cdelta = max(math.degrees(abs(qk[j] - mon["lock_cmd_ref"][j])) for j in j_range)
                if cdelta > mon["max_cmd_lock_delta_deg"]:
                    mon["max_cmd_lock_delta_deg"] = cdelta

    last_depth_sha16: list[str | None] = [None]

    def match_world_point_to_collider_prim(wx: float, wy: float, wz: float, pad_m: float = 0.015) -> str:
        """Identifies the exact USD `UsdPhysics.CollisionAPI` prim whose world AABB contains `(wx, wy, wz)`."""
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, "collider"])
        best_path = "unmatched"
        best_vol = 1e18
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World")):
            p_str = str(prim.GetPath())
            if p_str.startswith(("/World/Robot", "/World/Cameras")) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            rng = bbc.ComputeWorldBound(prim).ComputeAlignedRange()
            if rng.IsEmpty():
                continue
            bmin, bmax = rng.GetMin(), rng.GetMax()
            if (
                (bmin[0] - pad_m) <= wx <= (bmax[0] + pad_m)
                and (bmin[1] - pad_m) <= wy <= (bmax[1] + pad_m)
                and (bmin[2] - pad_m) <= wz <= (bmax[2] + pad_m)
            ):
                vol = float((bmax[0] - bmin[0]) * (bmax[1] - bmin[1]) * (bmax[2] - bmin[2]))
                if vol < best_vol:
                    best_vol = vol
                    best_path = p_str
        return best_path

    def step_sim():
        app.update()
        tick_counter[0] += 1
        audit_counters["total_app_updates"] += 1

        # Update wheel-encoder differential-drive odometry
        dofs = body.get_dof_positions().numpy()[0]
        wl_pos, wr_pos = float(dofs[wl_dof_i]), float(dofs[wr_dof_i])
        d_wl = math.atan2(math.sin(wl_pos - odom_state[3]), math.cos(wl_pos - odom_state[3]))
        d_wr = math.atan2(math.sin(wr_pos - odom_state[4]), math.cos(wr_pos - odom_state[4]))
        ds_l = d_wl * WHEEL_RADIUS_M
        ds_r = d_wr * WHEEL_RADIUS_M
        odom_state[3], odom_state[4] = wl_pos, wr_pos
        ds = 0.5 * (ds_l + ds_r)
        dyaw = (ds_r - ds_l) / WHEEL_TRACK_M
        mid_yaw = odom_state[2] + 0.5 * dyaw
        odom_state[0] += ds * math.cos(mid_yaw)
        odom_state[1] += ds * math.sin(mid_yaw)
        odom_state[2] = math.atan2(math.sin(odom_state[2] + dyaw), math.cos(odom_state[2] + dyaw))

        mon = active_mon[0]
        if mon is not None:
            mon["monitored_sim_ticks"] += 1
            xfc = UsdGeom.XformCache(Usd.TimeCode.Default())
            tf_w_link5 = np.array(xfc.GetLocalToWorldTransform(wrist_prim), dtype=np.float64)
            tf_w_d435 = tf_d435_col_from_link5 @ tf_w_link5
            d435_clear = signed_obb_plane_clearance(tf_w_d435, d435_half_extents, mon["wall_pt"], mon["wall_n"])
            if d435_clear < mon["whole_case_min_d435_wall_m"]:
                mon["whole_case_min_d435_wall_m"] = d435_clear
            if mon["in_manip_phase"] and d435_clear < mon["manip_phase_min_d435_wall_m"]:
                mon["manip_phase_min_d435_wall_m"] = d435_clear

            tf_w_L = np.array(xfc.GetLocalToWorldTransform(left_finger_prim), dtype=np.float64)
            tf_w_R = np.array(xfc.GetLocalToWorldTransform(right_finger_prim), dtype=np.float64)
            pts_L = (left_stl_verts_h @ tf_w_L)[:, :3]
            pts_R = (right_stl_verts_h @ tf_w_R)[:, :3]

            # Query live PhysX solver contact report pairs for this simulation tick using exact leaf USD collider Sdf.Path membership!
            def _in_col_set(col_path: str, pset: set[str]) -> bool:
                return col_path in pset

            active_can_physx_pairs: list[dict] = []
            c_headers, c_data = omni.physx.get_physx_simulation_interface().get_contact_report()[:2]
            for hdr in c_headers:
                n_cd = int(hdr.num_contact_data)
                if n_cd <= 0 or "CONTACT_LOST" in str(hdr.type):
                    continue
                c_off = int(hdr.contact_data_offset)
                pts_cd = [c_data[c_off + k_cd] for k_cd in range(n_cd)]
                min_sep = min(float(cd.separation) for cd in pts_cd)
                max_imp = max(
                    math.sqrt(float(cd.impulse[0]) ** 2 + float(cd.impulse[1]) ** 2 + float(cd.impulse[2]) ** 2)
                    for cd in pts_cd
                )
                if min_sep > 0.0015 and max_imp <= 1e-7:
                    continue
                a0 = str(PhysicsSchemaTools.intToSdfPath(hdr.actor0))
                a1 = str(PhysicsSchemaTools.intToSdfPath(hdr.actor1))
                col0 = str(PhysicsSchemaTools.intToSdfPath(hdr.collider0))
                col1 = str(PhysicsSchemaTools.intToSdfPath(hdr.collider1))

                def _record_wall_pair():
                    pair_entry = [col0, col1]
                    if len(mon["wall_contact_collider_pairs"]) < 20 and pair_entry not in mon["wall_contact_collider_pairs"]:
                        mon["wall_contact_collider_pairs"].append(pair_entry)

                col_syms = ((col0, col1), (col1, col0))
                if any(_in_col_set(u, jaw_col_paths) and _in_col_set(v, arena_wall_and_mount_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["jaw_wall"] += 1
                    _record_wall_pair()
                if any(_in_col_set(u, d435_cube_col_paths) and _in_col_set(v, arena_wall_and_mount_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["d435_wall"] += 1
                    _record_wall_pair()
                if any(_in_col_set(u, wrist_link5_mesh_col_paths) and _in_col_set(v, arena_wall_and_mount_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["wrist_link5_wall"] += 1
                    _record_wall_pair()
                if any(_in_col_set(u, jaw_col_paths) and _in_col_set(v, arena_floor_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["finger_floor"] += 1
                if any(_in_col_set(u, chassis_col_paths) and _in_col_set(v, can_flush_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["chassis_can"] += 1
                if any(_in_col_set(u, wheel_col_paths) and _in_col_set(v, can_flush_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["wheel_can"] += 1
                if any(_in_col_set(u, jaw_col_paths) and _in_col_set(v, can_flush_col_paths) for u, v in col_syms):
                    mon["physx_contact_counts"]["jaw_can"] += 1
                    cd0 = min(pts_cd, key=lambda cd: float(cd.separation))
                    pw = np.array([float(cd0.position[0]), float(cd0.position[1]), float(cd0.position[2]), 1.0], dtype=np.float64)
                    is_left_jaw = _in_col_set(col0, left_jaw_col_paths) or _in_col_set(col1, left_jaw_col_paths)
                    jaw_side = "gripper_left_link" if is_left_jaw else "gripper_right_link"
                    tf_jaw_w = tf_w_L if is_left_jaw else tf_w_R
                    jaw_ctr_w = np.mean(pts_L, axis=0) if is_left_jaw else np.mean(pts_R, axis=0)
                    other_ctr_w = np.mean(pts_R, axis=0) if is_left_jaw else np.mean(pts_L, axis=0)
                    p_local = (pw @ np.linalg.inv(tf_jaw_w))[:3]
                    # Signed finger-local inward gripping face test + signed world projection from jaw STL centroid toward opposing jaw:
                    #   - `gripper_left_link` (+Y side of link5): inward gripping face is `y_local <= +0.002 m` (outward actuator back is `+0.010..+0.0276 m`)
                    #   - `gripper_right_link` (-Y side of link5): inward gripping face is `y_local >= -0.002 m` (outward actuator back is `-0.0276..-0.010 m`)
                    signed_local_y_ok = (-0.016 <= float(p_local[1]) <= 0.002) if is_left_jaw else (-0.002 <= float(p_local[1]) <= 0.016)
                    inward_vec = other_ctr_w - jaw_ctr_w
                    inward_unit = inward_vec / (float(np.linalg.norm(inward_vec)) + 1e-12)
                    signed_inward_proj_mm = float(np.dot(pw[:3] - jaw_ctr_w, inward_unit)) * 1000.0
                    inner_pad_ok = bool(float(p_local[0]) >= 0.015 and signed_local_y_ok and signed_inward_proj_mm > 0.0)
                    c_rec = {
                        "sim_tick": tick_counter[0],
                        "phase": mon["current_phase_name"],
                        "jaw_link": jaw_side,
                        "actor_pair": [a0, a1],
                        "collider_pair": [col0, col1],
                        "contact_world_xyz_m": [round(float(pw[0]), 4), round(float(pw[1]), 4), round(float(pw[2]), 4)],
                        "contact_finger_local_xyz_m": [round(float(p_local[0]), 4), round(float(p_local[1]), 4), round(float(p_local[2]), 4)],
                        "signed_inward_projection_toward_opposing_jaw_mm": round(signed_inward_proj_mm, 3),
                        "separation_mm": round(min_sep * 1000.0, 3),
                        "impulse_ns": round(max_imp, 6),
                        "inner_jaw_surface_verified": inner_pad_ok,
                    }
                    active_can_physx_pairs.append(c_rec)
                    if mon["first_physx_can_contact"] is None and (max_imp > 1e-6 or min_sep <= 0.0):
                        mon["first_physx_can_contact"] = {
                            **c_rec,
                            "physx_counts_at_first_contact": dict(mon["physx_contact_counts"]),
                        }

            min_z_L = float(np.min(pts_L[:, 2]))
            min_z_R = float(np.min(pts_R[:, 2]))
            if min_z_L < mon["min_left_finger_floor_m"]:
                mon["min_left_finger_floor_m"] = min_z_L
            if min_z_R < mon["min_right_finger_floor_m"]:
                mon["min_right_finger_floor_m"] = min_z_R

            w_L = float(np.min((pts_L - mon["wall_pt"]) @ mon["wall_n"]))
            w_R = float(np.min((pts_R - mon["wall_pt"]) @ mon["wall_n"]))
            if w_L < mon["whole_case_min_left_jaw_wall_m"]:
                mon["whole_case_min_left_jaw_wall_m"] = w_L
            if w_R < mon["whole_case_min_right_jaw_wall_m"]:
                mon["whole_case_min_right_jaw_wall_m"] = w_R
            if mon["in_manip_phase"]:
                if w_L < mon["manip_phase_min_left_jaw_wall_m"]:
                    mon["manip_phase_min_left_jaw_wall_m"] = w_L
                if w_R < mon["manip_phase_min_right_jaw_wall_m"]:
                    mon["manip_phase_min_right_jaw_wall_m"] = w_R

            rx, ry, ryaw, r_deg, p_deg, _, vz_w = robot_pose_and_tilt_world()
            tilt_exc = math.hypot(r_deg - mon["base_roll0_deg"], p_deg - mon["base_pitch0_deg"])
            if tilt_exc > mon["max_chassis_tilt_excursion_deg"]:
                mon["max_chassis_tilt_excursion_deg"] = tilt_exc
            mon["wheels_stopped_ticks"] += 1
            if mon["wheels_stopped_ticks"] == 10 and mon["stat_tilt_ref"] is None:
                mon["stat_tilt_ref"] = (r_deg, p_deg)
            if mon["stat_tilt_ref"] is not None and min(min_z_L, min_z_R) < 0.085:
                sr0, sp0 = mon["stat_tilt_ref"]
                stat_exc = math.hypot(r_deg - sr0, p_deg - sp0)
                if stat_exc > mon["low_arm_max_chassis_tilt_excursion_deg"]:
                    mon["low_arm_max_chassis_tilt_excursion_deg"] = stat_exc
            if abs(vz_w) > mon["peak_chassis_abs_vz_mps"]:
                mon["peak_chassis_abs_vz_mps"] = abs(vz_w)

            if mon["track_rear_obs_obb"]:
                d_robb = oriented_rect_to_aabb_clearance_2d(
                    rx,
                    ry,
                    ryaw,
                    -0.212,
                    0.085,
                    -0.153,
                    0.153,
                    live_stimulus_obs_xy[0],
                    live_stimulus_obs_xy[1],
                    0.1025,
                    0.1025,
                )
                if d_robb < mon["min_live_obb_rear_obs_gap_m"]:
                    mon["min_live_obb_rear_obs_gap_m"] = d_robb

            if mon["lock_q_ref"] is not None:
                q_live = current_arm_q()
                q_ref = mon["lock_q_ref"]
                j_range = (0, 1, 2) if mon["lock_non_wrist_only"] else (0, 1, 2, 3)
                err_deg = max(math.degrees(abs(q_live[j] - q_ref[j])) for j in j_range)
                if err_deg > mon["max_lock_err_deg"]:
                    mon["max_lock_err_deg"] = err_deg

            if mon["track_can_sep"]:
                c_can_w, ax_yaw = item_center_world(rp_can, c_can)
                ca, sa = math.cos(ax_yaw), math.sin(ax_yaw)
                ax0, ay0 = float(c_can_w[0]) - 0.0665 * ca, float(c_can_w[1]) - 0.0665 * sa
                bx0, by0 = float(c_can_w[0]) + 0.0665 * ca, float(c_can_w[1]) + 0.0665 * sa
                cr, sr = math.cos(ryaw), math.sin(ryaw)
                d_tire_tick = 1e9
                for wy_local in (-0.144, 0.144):
                    wx_w = rx - wy_local * sr
                    wy_w = ry + wy_local * cr
                    d_tire = point_to_segment_2d(wx_w, wy_w, ax0, ay0, bx0, by0) - WHEEL_RADIUS_M - 0.02625
                    if d_tire < d_tire_tick:
                        d_tire_tick = d_tire
                d_ch = oriented_rect_to_segment_clearance_2d(
                    rx, ry, ryaw, -0.212, 0.085, -0.153, 0.153, ax0, ay0, bx0, by0, 0.02625
                )
                d_jaw = min(
                    points_3d_to_cylinder_clearance(pts_L, c_can_w, ax_yaw, 0.0665, 0.02625),
                    points_3d_to_cylinder_clearance(pts_R, c_can_w, ax_yaw, 0.0665, 0.02625),
                )
                if d_tire_tick < mon["min_wheel_can_sep_m"]:
                    mon["min_wheel_can_sep_m"] = d_tire_tick
                if d_ch < mon["min_chassis_can_sep_m"]:
                    mon["min_chassis_can_sep_m"] = d_ch
                if d_jaw < mon["min_jaw_stl_can_sep_m"]:
                    mon["min_jaw_stl_can_sep_m"] = d_jaw
                if mon["in_nav_only_subphase"]:
                    if d_tire_tick < mon["nav_min_wheel_can_sep_m"]:
                        mon["nav_min_wheel_can_sep_m"] = d_tire_tick
                    if d_ch < mon["nav_min_chassis_can_sep_m"]:
                        mon["nav_min_chassis_can_sep_m"] = d_ch

                can_shift_m = float(np.linalg.norm(c_can_w[:2] - mon["can_ref_xy"]))
                if can_shift_m > 0.002:
                    if mon["in_nav_only_subphase"] and mon["first_can_motion_over_2mm_nav_phase"] is None:
                        mon["first_can_motion_over_2mm_nav_phase"] = mon["current_phase_name"]
                    if mon["first_can_motion_attribution"] is None:
                        nearest_body = min(
                            (
                                (d_jaw, "open_gripper_jaw_inner_surface"),
                                (d_ch, "chassis_obb"),
                                (d_tire_tick, "wheel_tire"),
                            ),
                            key=lambda kv: kv[0],
                        )[1]
                        mon["first_can_motion_attribution"] = {
                            "phase": mon["current_phase_name"],
                            "sim_tick": tick_counter[0],
                            "can_xy_disp_mm": round(can_shift_m * 1000.0, 2),
                            "jaw_stl_to_can_mm": round(d_jaw * 1000.0, 2),
                            "chassis_obb_to_can_mm": round(d_ch * 1000.0, 2),
                            "wheel_tire_to_can_mm": round(d_tire_tick * 1000.0, 2),
                            "attributed_contact_surface": nearest_body,
                            "physx_active_jaw_can_contacts": active_can_physx_pairs,
                            "first_physx_can_contact": mon["first_physx_can_contact"],
                            "physx_contact_counts_at_motion": dict(mon["physx_contact_counts"]),
                        }
        elif in_active_case[0]:
            audit_counters["unmonitored_active_case_app_updates"] += 1

        if ffmpeg_proc is not None and ffmpeg_proc.stdin is not None and (tick_counter[0] % 2 == 0):
            frm = compose_hud_frame(hud_state["banner"], hud_state["subtitle"], hud_state["depth_pip"])
            if frm is not None:
                try:
                    ffmpeg_proc.stdin.write(frm.tobytes())
                except BrokenPipeError:
                    pass

    def capture_combo(
        fname: str,
        banner: str,
        subtitle: str,
        show_depth_pip: bool = False,
        advance_steps: int = 0,
        frozen_w_rgb: np.ndarray | None = None,
        frozen_w_depth: np.ndarray | None = None,
    ):
        """Renders HUD snapshot with `0` extra simulation steps by default so decision-frame timestamps stay exact."""
        hud_state["banner"] = banner
        hud_state["subtitle"] = subtitle
        hud_state["depth_pip"] = show_depth_pip
        for _ in range(advance_steps):
            step_sim()
        main_bgr = compose_hud_frame(banner, subtitle, show_depth_pip, frozen_w_rgb=frozen_w_rgb, frozen_w_depth=frozen_w_depth)
        if main_bgr is None:
            return
        cv2.imwrite(str(out_dir / fname), main_bgr)
        print(f"[snapshot] saved {out_dir / fname}", flush=True)

    def unproject_wrist_depth_base(
        stride: int = 2,
        advance_for_fresh_render: bool = True,
        override_raw_depth: np.ndarray | None = None,
    ) -> dict:
        """Captures Wrist-D435 depth + RGB at the exact current tick (with SHA-256 duplicate-exposure detection) & unprojects into `base_footprint`."""
        if advance_for_fresh_render and override_raw_depth is None:
            step_sim()
        depth_frame_counter[0] += 1
        fid = depth_frame_counter[0]
        sim_t = float(timeline.get_current_time())
        d_raw = override_raw_depth if override_raw_depth is not None else w_depth_ann.get_data()
        rgb_raw = w_ann.get_data()
        d_copy = np.asarray(d_raw, dtype=np.float32).copy() if (d_raw is not None and d_raw.size) else None
        rgb_copy = np.asarray(rgb_raw, dtype=np.uint8).copy() if (rgb_raw is not None and rgb_raw.size) else None
        if d_copy is None:
            z = np.zeros(0, dtype=np.float64)
            return {
                "bx": z,
                "by": z,
                "bz": z,
                "frame_id": fid,
                "sim_time_s": sim_t,
                "sim_tick": tick_counter[0],
                "depth_sha16": "none",
                "duplicate_exposure": True,
                "raw_rgb": rgb_copy,
                "raw_depth": None,
            }
        d_sha16 = hashlib.sha256(d_copy.tobytes()).hexdigest()[:16]
        dup_exp = (last_depth_sha16[0] == d_sha16)
        last_depth_sha16[0] = d_sha16

        d = d_copy[::stride, ::stride]
        vh, vw = np.mgrid[0:240:stride, 0:424:stride]
        valid = np.isfinite(d) & (d > 0.08) & (d < 1.45)
        if not np.any(valid):
            z = np.zeros(0, dtype=np.float64)
            return {
                "bx": z,
                "by": z,
                "bz": z,
                "frame_id": fid,
                "sim_time_s": sim_t,
                "sim_tick": tick_counter[0],
                "depth_sha16": d_sha16,
                "duplicate_exposure": dup_exp,
                "raw_rgb": rgb_copy,
                "raw_depth": d_copy,
            }

        dv = d[valid]
        uv = vw[valid].astype(np.float32)
        vv = vh[valid].astype(np.float32)
        xc = (uv - 212.0) / 302.95 * dv
        yc = (120.0 - vv) / 302.70 * dv
        zc = -dv
        pts_c = np.stack([xc, yc, zc, np.ones_like(dv)], axis=1)

        # Transform camera->base using kinematic URDF chain (`base_prim` = live `base_footprint` rigid body!)
        xfc = UsdGeom.XformCache(Usd.TimeCode.Default())
        tf_w_cam = np.array(xfc.GetLocalToWorldTransform(wcam.GetPrim()), dtype=np.float64)
        tf_w_base = np.array(xfc.GetLocalToWorldTransform(base_prim), dtype=np.float64)
        tf_cam_to_base = tf_w_cam @ np.linalg.inv(tf_w_base)
        pts_b = pts_c @ tf_cam_to_base

        # Mask out self-robot `link5` wrist palm + STL finger bounding boxes (+18 mm margin)
        tf_w_link5 = np.array(xfc.GetLocalToWorldTransform(wrist_prim), dtype=np.float64)
        pts_l5 = pts_c @ (tf_w_cam @ np.linalg.inv(tf_w_link5))
        in_link5_palm = (
            (pts_l5[:, 0] >= -0.030)
            & (pts_l5[:, 0] <= 0.112)
            & (np.abs(pts_l5[:, 1]) <= 0.052)
            & (pts_l5[:, 2] >= -0.045)
            & (pts_l5[:, 2] <= 0.055)
        )
        tf_L_b = np.array(xfc.GetLocalToWorldTransform(left_finger_prim), dtype=np.float64) @ np.linalg.inv(tf_w_base)
        tf_R_b = np.array(xfc.GetLocalToWorldTransform(right_finger_prim), dtype=np.float64) @ np.linalg.inv(tf_w_base)
        pL_b = (left_stl_verts_h @ tf_L_b)[:, :3]
        pR_b = (right_stl_verts_h @ tf_R_b)[:, :3]
        keep = ~in_link5_palm
        for finger_pts in (pL_b, pR_b):
            fmin = np.min(finger_pts, axis=0) - 0.018
            fmax = np.max(finger_pts, axis=0) + 0.018
            in_finger = (
                (pts_b[:, 0] >= fmin[0])
                & (pts_b[:, 0] <= fmax[0])
                & (pts_b[:, 1] >= fmin[1])
                & (pts_b[:, 1] <= fmax[1])
                & (pts_b[:, 2] >= fmin[2])
                & (pts_b[:, 2] <= fmax[2])
            )
            keep &= ~in_finger
        pts_b = pts_b[keep]
        pts_w = pts_b @ tf_w_base
        uv_k = uv[keep]
        vv_k = vv[keep]
        dv_k = dv[keep]
        return {
            "bx": pts_b[:, 0],
            "by": pts_b[:, 1],
            "bz": pts_b[:, 2] + float(tf_w_base[3, 2]),
            "wx": pts_w[:, 0],
            "wy": pts_w[:, 1],
            "wz": pts_w[:, 2],
            "uv": uv_k,
            "vv": vv_k,
            "dv": dv_k,
            "tf_cam_to_base": tf_cam_to_base,
            "tf_w_base": tf_w_base,
            "intrinsics_fx_fy_cx_cy": np.array([302.95, 302.70, 212.0, 120.0], dtype=np.float64),
            "frame_id": fid,
            "sim_time_s": sim_t,
            "sim_tick": tick_counter[0],
            "depth_sha16": d_sha16,
            "duplicate_exposure": dup_exp,
            "raw_rgb": rgb_copy,
            "raw_depth": d_copy,
        }

    def check_rear_depth_clearance(
        max_scan_m: float = 0.48,
        reserve_m: float = 0.055,
        y_half_b: float = 0.194,
        override_obs: dict | None = None,
        override_raw_depth: np.ndarray | None = None,
    ) -> dict:
        """Evaluates rear swept footprint (`bx <= -0.212 m`, `|by| <= 0.194 m`) requiring continuous 3-band floor coverage:
        LEFT wheel track `[+105,+194] mm`, CENTER `(-105,+105) mm`, AND RIGHT wheel track `[-194,-105] mm`."""
        obs = (
            override_obs
            if override_obs is not None
            else unproject_wrist_depth_base(stride=2, advance_for_fresh_render=False, override_raw_depth=override_raw_depth)
        )
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        dup_exp = bool(obs.get("duplicate_exposure", False))
        REAR_BUMPER_X = -0.212
        START_OFFSET_M = 0.005
        if bx.size == 0 or dup_exp:
            return {
                "avail_rev_m": 0.0,
                "nearest_obs_m": 0.0,
                "cont_3band_clear_m": 0.0,
                "obs_pts": -1,
                "left_track_floor_pts": 0,
                "center_floor_pts": 0,
                "right_track_floor_pts": 0,
                "tracks_covered": False,
                "duplicate_exposure": dup_exp,
                "nearest_obs_world_xyz_m": None,
                "selected_obs_pixel_uvd": None,
                "nearest_obs_matched_collider_prim": "duplicate_or_empty_hold",
                "frame_id": obs["frame_id"],
                "depth_sha16": obs.get("depth_sha16", "synth"),
                "sim_tick": obs["sim_tick"],
                "sim_time_s": round(obs["sim_time_s"], 4),
                "raw_rgb": obs["raw_rgb"],
                "raw_depth": obs["raw_depth"],
                "tf_cam_to_base": obs.get("tf_cam_to_base"),
                "tf_w_base": obs.get("tf_w_base"),
                "intrinsics_fx_fy_cx_cy": obs.get("intrinsics_fx_fy_cx_cy"),
            }
        in_lane = (bx <= REAR_BUMPER_X - START_OFFSET_M) & (bx >= REAR_BUMPER_X - max_scan_m) & (np.abs(by) <= y_half_b)
        floor_mask = in_lane & (bz <= 0.022)
        long_floor = (REAR_BUMPER_X - START_OFFSET_M) - bx[floor_mask]
        lat_floor = by[floor_mask]
        cont_span, n_left_tr, n_center, n_right_tr = compute_3band_continuous_clear_span(
            long_floor, lat_floor, max_span_m=max_scan_m - START_OFFSET_M, wheel_band_outer_m=y_half_b
        )
        cont_clear_from_bumper_m = (START_OFFSET_M + cont_span) if cont_span > 0.0 else 0.0
        tracks_covered = cont_span >= 0.040

        obs_mask = in_lane & (bz > 0.023) & (bz < 0.340)
        obs_pts = int(np.sum(obs_mask))
        nearest_world_xyz = None
        selected_obs_pixel_uvd = None
        matched_prim = "clear_floor"
        # Nearest 3-point 45 mm sliding-window obstacle cluster (never a global percentile where 1,000 far returns mask 4 close corner points!)
        if obs_pts >= 3:
            obs_bx = bx[obs_mask]
            rear_dists_all = REAR_BUMPER_X - obs_bx
            order_d = np.argsort(rear_dists_all)
            sorted_d = rear_dists_all[order_d]
            k_pick_sorted = 0
            for i_c in range(len(sorted_d) - 2):
                if float(sorted_d[i_c + 2] - sorted_d[i_c]) <= 0.045:
                    k_pick_sorted = i_c
                    break
            k_obs_local = int(order_d[k_pick_sorted])
            nearest_obs_m = max(0.0, float(sorted_d[k_pick_sorted]))
            idx_obs = np.where(obs_mask)[0]
            k_best = int(idx_obs[k_obs_local])
            if "uv" in obs and obs["uv"].size == bx.size:
                selected_obs_pixel_uvd = [
                    int(round(float(obs["uv"][k_best]))),
                    int(round(float(obs["vv"][k_best]))),
                    round(float(obs["dv"][k_best]), 5),
                ]
            if "wx" in obs and obs["wx"].size == bx.size:
                wx_o, wy_o, wz_o = float(obs["wx"][k_best]), float(obs["wy"][k_best]), float(obs["wz"][k_best])
                nearest_world_xyz = [round(wx_o, 6), round(wy_o, 6), round(wz_o, 6)]
                matched_prim = match_world_point_to_collider_prim(wx_o, wy_o, wz_o)
            # Allowed travel must lie strictly within BOTH continuously observed 3-band free floor AND obstacle standoff!
            eff_clear_m = min(cont_clear_from_bumper_m, nearest_obs_m) if tracks_covered else 0.0
            avail_rev_m = max(0.0, eff_clear_m - reserve_m)
        elif tracks_covered:
            nearest_obs_m = cont_clear_from_bumper_m
            avail_rev_m = max(0.0, cont_clear_from_bumper_m - reserve_m)
        else:
            nearest_obs_m = 0.0
            avail_rev_m = 0.0
            matched_prim = "unobserved_wheel_track_hold"
        return {
            "avail_rev_m": avail_rev_m,
            "nearest_obs_m": nearest_obs_m,
            "cont_3band_clear_m": round(cont_clear_from_bumper_m, 4),
            "obs_pts": obs_pts,
            "left_track_floor_pts": n_left_tr,
            "center_floor_pts": n_center,
            "right_track_floor_pts": n_right_tr,
            "tracks_covered": tracks_covered,
            "duplicate_exposure": dup_exp,
            "nearest_obs_world_xyz_m": nearest_world_xyz,
            "selected_obs_pixel_uvd": selected_obs_pixel_uvd,
            "nearest_obs_matched_collider_prim": matched_prim,
            "frame_id": obs["frame_id"],
            "depth_sha16": obs.get("depth_sha16", "synth"),
            "sim_tick": obs["sim_tick"],
            "sim_time_s": round(obs["sim_time_s"], 4),
            "raw_rgb": obs["raw_rgb"],
            "raw_depth": obs["raw_depth"],
            "tf_cam_to_base": obs.get("tf_cam_to_base"),
            "tf_w_base": obs.get("tf_w_base"),
            "intrinsics_fx_fy_cx_cy": obs.get("intrinsics_fx_fy_cx_cy"),
        }

    def acquire_rear_reverse_grant(
        phase_name: str,
        requested_net_rev_m: float,
        min_useful_rev_m: float,
        reserve_m: float,
        max_polls: int,
        poll_log: list[dict],
        braking_buf_m: float = 0.006,
        max_age_ticks: int = 95,
        on_wait_tick=None,
        on_blocked_first_poll_snapshot: str | None = None,
        on_granted_snapshot: str | None = None,
        override_raw_depth_for_test: np.ndarray | None = None,
    ) -> dict:
        """Unified 1.000 s (`60`-tick) empty-gripper rear depth guard returning an immutable grant or `HOLD_BLOCKED`."""
        active_reverse_grant[0] = None
        grant_first_rev_tick[0] = None
        phase_reverse_cmd_ticks[0] = 0
        rx_gt0, ry_gt0, ryaw_gt0 = robot_pose_world()

        # Render 1 fresh tick right after arriving at `LOOK_REAR_Q` before Poll #1 exposure (unless replaying a raw buffer in unit test)
        if override_raw_depth_for_test is None:
            step_sim()

        for poll_idx in range(max_polls):
            # Sample odometry pose at the EXACT granting/polling exposure tick!
            ox_poll, oy_poll, oyaw_poll = odom_pose()
            rc = check_rear_depth_clearance(
                max_scan_m=0.48, reserve_m=reserve_m, override_raw_depth=override_raw_depth_for_test
            )
            eff_avail_m = max(0.0, rc["avail_rev_m"] - braking_buf_m)
            granted_net_m = min(requested_net_rev_m, eff_avail_m) if eff_avail_m >= min_useful_rev_m else 0.0
            is_last_poll = poll_idx == (max_polls - 1)
            if granted_net_m > 0.0:
                decision = "PROCEED_CLAMPED" if granted_net_m < requested_net_rev_m - 1e-4 else "PROCEED_CLEAR"
            else:
                decision = "HOLD_BLOCKED_TERMINAL" if is_last_poll else "HOLD_WAIT_1HZ"

            exp_key = f"{phase_name}_poll{poll_idx + 1}_f{rc['frame_id']}"
            if rc["raw_depth"] is not None and not phase_name.startswith("adv_"):
                decision_exposures_archive[f"{exp_key}_depth_m"] = rc["raw_depth"]
                if rc.get("tf_cam_to_base") is not None:
                    decision_exposures_archive[f"{exp_key}_tf_cam_to_base"] = rc["tf_cam_to_base"]
                if rc.get("tf_w_base") is not None:
                    decision_exposures_archive[f"{exp_key}_tf_w_base"] = rc["tf_w_base"]
                if rc.get("intrinsics_fx_fy_cx_cy") is not None:
                    decision_exposures_archive[f"{exp_key}_intrinsics_fx_fy_cx_cy"] = rc["intrinsics_fx_fy_cx_cy"]
                if rc.get("selected_obs_pixel_uvd") is not None:
                    decision_exposures_archive[f"{exp_key}_selected_pixel_uvd"] = np.asarray(
                        rc["selected_obs_pixel_uvd"], dtype=np.float64
                    )

            entry = {
                "phase": phase_name,
                "poll_id": poll_idx + 1,
                "sim_tick": rc["sim_tick"],
                "sim_time_s": rc["sim_time_s"],
                "depth_frame_id": rc["frame_id"],
                "depth_sha16": rc["depth_sha16"],
                "duplicate_exposure": rc["duplicate_exposure"],
                "archived_exposure_key": exp_key if (rc["raw_depth"] is not None and not phase_name.startswith("adv_")) else None,
                "grant_exposure_odom_xyyaw": [round(ox_poll, 4), round(oy_poll, 4), round(oyaw_poll, 4)],
                "nearest_obs_mm": round(rc["nearest_obs_m"] * 1000.0, 1),
                "cont_3band_clear_mm": round(rc["cont_3band_clear_m"] * 1000.0, 1),
                "obs_pts": rc["obs_pts"],
                "left_track_floor_pts": rc["left_track_floor_pts"],
                "center_floor_pts": rc["center_floor_pts"],
                "right_track_floor_pts": rc["right_track_floor_pts"],
                "tracks_covered": rc["tracks_covered"],
                "selected_obs_pixel_uvd": rc["selected_obs_pixel_uvd"],
                "nearest_obs_world_xyz_m": rc["nearest_obs_world_xyz_m"],
                "nearest_obs_matched_collider_prim": rc["nearest_obs_matched_collider_prim"],
                "reserve_mm": round(reserve_m * 1000.0, 1),
                "braking_buffer_mm": round(braking_buf_m * 1000.0, 1),
                "requested_rev_mm": round(requested_net_rev_m * 1000.0, 1),
                "permitted_net_rev_mm": round(granted_net_m * 1000.0, 1),
                "decision": decision,
                "issued_cmd_vx_mps": 0.0,
                "reverse_wheel_cmds_issued": 0,
                "measured_max_abs_vx_during_wait_mps": 0.0,
            }
            print(
                f"[RearDepth 1Hz {phase_name} #{poll_idx+1}/{max_polls}] t={entry['sim_time_s']:.3f}s "
                f"(tick={entry['sim_tick']}) nearest={entry['nearest_obs_mm']:.1f}mm "
                f"3band={entry['cont_3band_clear_mm']:.1f}mm -> permitted={entry['permitted_net_rev_mm']:.1f}mm ({decision})",
                flush=True,
            )

            if granted_net_m > 0.0:
                poll_log.append(entry)
                if poll_log is rear_depth_poll_log:
                    persist_live_trace(force=True)
                if on_granted_snapshot is not None:
                    capture_combo(
                        on_granted_snapshot,
                        f"P4-3 Rear Depth ({phase_name} #{poll_idx+1}): Grant {requested_net_rev_m*1000:.0f}->{granted_net_m*1000:.0f} mm",
                        f"Nearest={rc['nearest_obs_m']*1000:.0f} mm ({rc['nearest_obs_matched_collider_prim'].split('/')[-1]}) | 3-band clear={rc['cont_3band_clear_m']*1000:.0f} mm",
                        show_depth_pip=True,
                        advance_steps=0,
                        frozen_w_rgb=rc["raw_rgb"],
                        frozen_w_depth=rc["raw_depth"],
                    )
                grant = MappingProxyType(
                    {
                        "phase": phase_name,
                        "granted": True,
                        "terminal_state": decision,
                        "check_odom_x": ox_poll,
                        "check_odom_y": oy_poll,
                        "check_odom_yaw": oyaw_poll,
                        "permitted_net_offset_m": granted_net_m,
                        "grant_frame_id": rc["frame_id"],
                        "grant_depth_sha16": rc["depth_sha16"],
                        "grant_sim_tick": rc["sim_tick"],
                        "grant_sim_time_s": rc["sim_time_s"],
                        "max_start_delay_ticks": max_age_ticks,
                        "max_total_exec_ticks": max_age_ticks + 150,
                        "nearest_obs_at_grant_m": rc["nearest_obs_m"],
                    }
                )
                active_reverse_grant[0] = grant
                return grant

            if poll_idx == 0 and on_blocked_first_poll_snapshot is not None:
                capture_combo(
                    on_blocked_first_poll_snapshot,
                    f"P4-3 Rear Depth Poll #1 BLOCKED ({rc['nearest_obs_m']*1000:.0f} mm) -> 0.00 m/s & 1.000s Wait",
                    f"70mm floor obstacle at {rc['nearest_obs_m']*1000:.1f} mm (<55mm reserve) | 0 reverse wheel cmds (1.000 Hz)",
                    show_depth_pip=True,
                    advance_steps=0,
                    frozen_w_rgb=rc["raw_rgb"],
                    frozen_w_depth=rc["raw_depth"],
                )

            if is_last_poll:
                command_wheels(0.0, 0.0)
                poll_log.append(entry)
                persist_live_trace(force=True)
                rx_gt1, ry_gt1, _ = robot_pose_world()
                fwd_drift_m = (rx_gt1 - rx_gt0) * math.cos(ryaw_gt0) + (ry_gt1 - ry_gt0) * math.sin(ryaw_gt0)
                return {
                    "phase": phase_name,
                    "granted": False,
                    "terminal_state": "HOLD_BLOCKED",
                    "permitted_net_offset_m": 0.0,
                    "permitted_stroke_m": 0.0,
                    "reverse_wheel_cmds_issued": phase_reverse_cmd_ticks[0],
                    "rearward_displacement_toward_obstacle_mm": round(max(0.0, -fwd_drift_m) * 1000.0, 3),
                    "net_displacement_during_hold_mm": round(math.hypot(rx_gt1 - rx_gt0, ry_gt1 - ry_gt0) * 1000.0, 3),
                }

            # Persist blocked decision IMMEDIATELY before entering 60-tick wait (for BOTH adversarial & production polls)!
            entry["wait_status"] = "IN_WAIT_60_TICKS"
            entry["measured_max_abs_vx_during_wait_mps"] = 0.0
            entry["reverse_wheel_cmds_issued"] = phase_reverse_cmd_ticks[0]
            poll_log.append(entry)
            persist_live_trace(force=True)

            # Exact 1.000 s (60 physics ticks @ 60 Hz) stationary hold before next poll exposure!
            max_wait_vx = 0.0
            qc_rear = sag_compensated(LOOK_REAR_Q)
            for tick_w in range(60):
                if on_wait_tick is not None:
                    on_wait_tick(poll_idx, tick_w)
                command_wheels(0.0, 0.0)
                command_arm(qc_rear, GRIP_OPEN)
                step_sim()
                _, _, _, _, _, vx_b_live, _ = robot_pose_and_tilt_world()
                if abs(vx_b_live) > max_wait_vx:
                    max_wait_vx = abs(vx_b_live)
            entry["wait_status"] = "COMPLETED_60_TICKS"
            entry["measured_max_abs_vx_during_wait_mps"] = round(max_wait_vx, 5)
            entry["reverse_wheel_cmds_issued"] = phase_reverse_cmd_ticks[0]
            persist_live_trace(force=True)

        raise RuntimeError("Unreachable")

    def revalidate_rear_grant_before_pull(
        grant: MappingProxyType | dict,
        reserve_m: float,
        braking_buf_m: float = 0.006,
        override_obs: dict | None = None,
    ) -> dict:
        """Re-verifies a prior ReverseGrant against a genuinely FRESH (+1 physics tick) rear observation; revokes immediately on intrusion!"""
        fresh_obs = (
            override_obs
            if override_obs is not None
            else unproject_wrist_depth_base(stride=2, advance_for_fresh_render=True)
        )
        rc = check_rear_depth_clearance(max_scan_m=0.48, reserve_m=reserve_m, override_obs=fresh_obs)
        eff_avail_m = max(0.0, rc["avail_rev_m"] - braking_buf_m)
        grant_sha = str(grant.get("grant_depth_sha16", ""))
        reval_sha = str(rc.get("depth_sha16", ""))
        distinct_from_grant = bool(reval_sha and reval_sha != grant_sha)
        if (not distinct_from_grant and override_obs is None) or eff_avail_m + 1e-4 < float(grant["permitted_net_offset_m"]):
            active_reverse_grant[0] = None
            return {
                "valid": False,
                "reason": "POST_GRANT_REAR_INTRUSION_DETECTED" if distinct_from_grant else "DUPLICATE_GRANT_EXPOSURE_REJECTED",
                "new_avail_mm": round(eff_avail_m * 1000.0, 1),
                "prior_permitted_mm": round(float(grant["permitted_net_offset_m"]) * 1000.0, 1),
                "reval_sim_tick": rc["sim_tick"],
                "reval_frame_id": rc["frame_id"],
                "reval_depth_sha16": reval_sha,
                "grant_depth_sha16": grant_sha,
                "distinct_exposure_from_grant": distinct_from_grant,
            }
        return {
            "valid": True,
            "reason": "STILL_CLEAR",
            "new_avail_mm": round(eff_avail_m * 1000.0, 1),
            "reval_sim_tick": rc["sim_tick"],
            "reval_frame_id": rc["frame_id"],
            "reval_depth_sha16": reval_sha,
            "grant_depth_sha16": grant_sha,
            "distinct_exposure_from_grant": distinct_from_grant,
        }

    def check_forward_depth_corridor(
        leg_name: str,
        dist_m: float,
        exclude_target_beyond_m: float | None = None,
        y_half_b: float = 0.194,
        override_obs: dict | None = None,
    ) -> dict:
        """Verifies fresh Wrist-D435 depth covers ALL 3 bands (LEFT wheel track `[+105,+194] mm`, CENTER `(-105,+105) mm`, RIGHT wheel track `[-194,-105] mm`)."""
        obs = override_obs if override_obs is not None else unproject_wrist_depth_base(stride=2, advance_for_fresh_render=True)
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        dup_exp = bool(obs.get("duplicate_exposure", False))
        # True Waffle deck (-0.064 + 0.1405 = 0.0765 m) + Front Pi-Cam V2 bracket = +0.085 m physical front bumper!
        FRONT_BUMPER_X = 0.085
        START_OFFSET_M = 0.005
        max_x = FRONT_BUMPER_X + max(0.11, dist_m + 0.02)
        if exclude_target_beyond_m is not None:
            max_x = min(max_x, FRONT_BUMPER_X + max(0.025, exclude_target_beyond_m))
        req_span = max(0.018, (max_x - (FRONT_BUMPER_X + START_OFFSET_M)))
        in_lane = (bx >= FRONT_BUMPER_X + START_OFFSET_M) & (bx <= max_x) & (np.abs(by) <= y_half_b)
        floor_mask = in_lane & (bz <= 0.022)
        long_floor = bx[floor_mask] - (FRONT_BUMPER_X + START_OFFSET_M)
        lat_floor = by[floor_mask]
        slab_w = min(0.040, req_span)
        cont_span, n_left_tr, n_center, n_right_tr = compute_3band_continuous_clear_span(
            long_floor,
            lat_floor,
            max_span_m=req_span,
            slab_step_m=slab_w,
            min_pts_per_band=2 if req_span < 0.045 else 3,
            wheel_band_outer_m=y_half_b,
        )
        obs_pts = int(np.sum(in_lane & (bz > 0.024) & (bz < 0.300)))
        clear = bool((not dup_exp) and (cont_span >= req_span - 1e-4) and (obs_pts <= 1))
        return {
            "leg": leg_name,
            "clear": clear,
            "checked_x_span_mm": [round((FRONT_BUMPER_X + START_OFFSET_M) * 1000.0, 1), round(max_x * 1000.0, 1)],
            "required_3band_span_mm": round(req_span * 1000.0, 1),
            "cont_3band_clear_span_mm": round(cont_span * 1000.0, 1),
            "left_track_floor_pts": n_left_tr,
            "center_floor_pts": n_center,
            "right_track_floor_pts": n_right_tr,
            "obs_pts": obs_pts,
            "duplicate_exposure": dup_exp,
            "frame_id": obs["frame_id"],
            "depth_sha16": obs.get("depth_sha16", "synth"),
            "sim_time_s": round(obs["sim_time_s"], 3),
        }

    def measure_perpendicular_bottle_from_depth() -> dict:
        """Localizes P4-1 perpendicular/oblique bottle centroid, PCA axis, and wall face purely from Wrist-D435 3D depth."""
        obs = unproject_wrist_depth_base(stride=1, advance_for_fresh_render=True)
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        wall_mask = (bx >= 0.16) & (bx <= 0.45) & (np.abs(by) <= 0.22) & (bz > 0.068) & (bz < 0.36)
        if np.sum(wall_mask) < 30:
            raise RuntimeError("P4-1 wall not visible in Wrist-D435 3D depth")
        wall_bx = float(np.median(bx[wall_mask]))
        item_mask = (bx >= 0.11) & (bx <= wall_bx - 0.016) & (np.abs(by) <= 0.10) & (bz >= 0.016) & (bz <= 0.062)
        pts_xy = np.stack([bx[item_mask], by[item_mask]], axis=1)
        if pts_xy.shape[0] < 40:
            raise RuntimeError(f"P4-1 bottle insufficient depth points ({pts_xy.shape[0]})")
        mean_xy = np.mean(pts_xy, axis=0)
        cov = np.cov((pts_xy - mean_xy).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis_u = eigvecs[:, int(np.argmax(eigvals))]
        # Orient axis unit vector `axis_away_from_wall` to point strictly AWAY from wall (`-X_base`)
        if axis_u[0] > 0.0:
            axis_u = -axis_u
        return {
            "wall_bx_m": wall_bx,
            "center_bx_m": float(mean_xy[0]),
            "center_by_m": float(mean_xy[1]),
            "center_bz_m": 0.5 * float(np.percentile(bz[item_mask], 95)),
            "axis_away_from_wall_xy": [float(axis_u[0]), float(axis_u[1])],
            "cluster_pts": int(pts_xy.shape[0]),
        }

    def measure_parallel_pack_from_depth() -> dict:
        """Localizes P4-2 parallel carton 3D center from its flat top horizontal face in Wrist-D435 3D depth."""
        obs = unproject_wrist_depth_base(stride=1, advance_for_fresh_render=True)
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        wall_mask = (bx >= 0.10) & (bx <= 0.44) & (by < -0.08) & (bz > 0.060) & (bz < 0.36)
        wall_by = float(np.median(by[wall_mask])) if np.sum(wall_mask) >= 20 else -0.1615
        pack_mask = (bx >= 0.10) & (bx <= 0.35) & (by >= wall_by + 0.022) & (by <= -0.03) & (bz >= 0.016) & (bz <= 0.058)
        if np.sum(pack_mask) < 30:
            raise RuntimeError(f"P4-2 carton insufficient depth points ({int(np.sum(pack_mask))})")
        # Isolate flat 52 mm horizontal top plateau (`bz >= 82nd pct - 4 mm`) so oblique side faces do not bias XY center!
        z_top_cut = float(np.percentile(bz[pack_mask], 82)) - 0.004
        top_mask = pack_mask & (bz >= z_top_cut)
        bx_top = bx[top_mask]
        by_top = by[top_mask]
        cx_est = 0.5 * (float(np.percentile(bx_top, 5)) + float(np.percentile(bx_top, 95)))
        cy_est = 0.5 * (float(np.percentile(by_top, 4)) + float(np.percentile(by_top, 96)))
        return {
            "wall_by_m": wall_by,
            "center_bx_m": cx_est,
            "center_by_m": cy_est,
            "center_bz_m": 0.5 * float(np.percentile(bz[top_mask], 90)),
            "cluster_pts": int(np.sum(pack_mask)),
        }

    def measure_front_wall_and_can_from_depth() -> tuple[float, float, float]:
        obs = unproject_wrist_depth_base(stride=1, advance_for_fresh_render=True)
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        wall_mask = (bx >= 0.12) & (bx <= 0.45) & (np.abs(by) <= 0.22) & (bz > 0.062) & (bz < 0.36)
        if np.sum(wall_mask) < 20:
            raise RuntimeError(f"Front wall not visible in Wrist-D435 3D depth (pts={int(np.sum(wall_mask))})")
        wall_bx = float(np.median(bx[wall_mask]))
        can_mask = (bx >= 0.10) & (bx <= wall_bx - 0.012) & (np.abs(by) <= 0.20) & (bz >= 0.016) & (bz <= 0.058)
        if np.sum(can_mask) < 15:
            raise RuntimeError(f"Wall-hugging can not visible in Wrist-D435 3D depth (pts={int(np.sum(can_mask))})")
        return wall_bx, float(np.median(bx[can_mask])), float(np.median(by[can_mask]))

    def relocalize_can_3d_from_wrist_depth(override_obs: dict | None = None) -> tuple[float, float, float, int]:
        """Estimates pulled can full 3D centroid `(bx_m, by_m, bz_m)` in `base_footprint`, rejecting ambiguous multi-object scenes!"""
        obs = override_obs if override_obs is not None else unproject_wrist_depth_base(stride=1, advance_for_fresh_render=True)
        bx, by, bz = obs["bx"], obs["by"], obs["bz"]
        # `0.075 < bz < 0.195` strictly matches 380mm arena wall panels (impossible for <=58mm floor trash or `bz > 0.21`
        # raised self-fingers to match!), including near-corner wall panels at `bx >= 0.10`, while `dists > 0.062` strips
        # wall baseboard & 60mm semicircular 3D-printed `mount_bot` wall-post floor flanges!
        wall_mask = (bx >= 0.10) & (bx <= 0.62) & (np.abs(by) <= 0.46) & (bz > 0.075) & (bz < 0.195)
        cand_mask = (bx >= 0.11) & (bx <= 0.36) & (np.abs(by) <= 0.22) & (bz >= 0.016) & (bz <= 0.058)
        cx_pts = np.stack([bx[cand_mask], by[cand_mask], bz[cand_mask]], axis=1)
        if np.any(wall_mask) and cx_pts.shape[0] > 0:
            wx_pts = np.stack([bx[wall_mask], by[wall_mask]], axis=1)[::4]
            dists = np.min(np.linalg.norm(cx_pts[:, None, :2] - wx_pts[None, :, :], axis=2), axis=1)
            cx_pts = cx_pts[dists > 0.058]
        if cx_pts.shape[0] < 20:
            raise RuntimeError(f"Insufficient depth points on pulled can ({cx_pts.shape[0]} pts)")
        # Connected-component clustering (32 mm single-linkage adjacency) + PCA minor-axis pile check:
        #   - A single contiguous 133x53 mm horizontal slim can forms ONE connected component (`minor_span <= 85 mm`).
        #   - Two separated low objects (e.g., Subtest 10) form >= 2 disconnected components -> rejected!
        #   - Two touching side-by-side low objects exceed 85 mm minor-axis width -> rejected!
        sub_idx = np.arange(0, cx_pts.shape[0], max(1, cx_pts.shape[0] // 350))
        sub_xy = cx_pts[sub_idx, :2]
        sub_z = cx_pts[sub_idx, 2]
        adj = np.linalg.norm(sub_xy[:, None, :] - sub_xy[None, :, :], axis=2) <= 0.032
        visited = np.zeros(sub_xy.shape[0], dtype=bool)
        comps: list[np.ndarray] = []
        for i0 in range(sub_xy.shape[0]):
            if visited[i0]:
                continue
            stack = [i0]
            visited[i0] = True
            members = [i0]
            while stack:
                cur_i = stack.pop()
                nbrs = np.where(adj[cur_i] & (~visited))[0]
                for nb in nbrs:
                    visited[int(nb)] = True
                    stack.append(int(nb))
                    members.append(int(nb))
            comp_arr = np.asarray(members, dtype=np.int64)
            # Discard <=25 mm flat floor-fixture remnants (`mount_bot` flange); all recyclable items & Subtest 10 are >=35 mm tall
            if comp_arr.size >= 4 and float(np.percentile(sub_z[comp_arr], 90)) < 0.029:
                continue
            comps.append(comp_arr)
        if not comps:
            raise RuntimeError("No object cluster above 29 mm crown height found in Wrist-D435 depth")
        comps.sort(key=lambda c_arr: c_arr.size, reverse=True)
        # Re-unify colinear halves of a single 133x53 mm horizontal cylinder bisected by the <=98 mm perspective palm/finger
        # occlusion shadow in `LOOK_Q` (strictly requires combined PCA envelope `major <= 148 mm` AND `minor <= 66 mm`, so two
        # side-by-side cans, two end-to-end cans, two 60mm blocks, and Subtest 10 all remain strictly rejected!):
        merged_halves = True
        while merged_halves and len(comps) >= 2:
            merged_halves = False
            c0_m = comps[0]
            for j_m in range(1, len(comps)):
                cj_m = comps[j_m]
                gap_m = float(np.min(np.linalg.norm(sub_xy[c0_m, None, :] - sub_xy[None, cj_m, :], axis=2)))
                if gap_m <= 0.098:
                    u_idx = np.concatenate([c0_m, cj_m])
                    u_xy = sub_xy[u_idx]
                    if u_xy.shape[0] >= 10:
                        u_ctr = u_xy - np.mean(u_xy, axis=0, keepdims=True)
                        ev_u, evec_u = np.linalg.eigh(np.cov(u_ctr.T))
                        maj_u = u_ctr @ evec_u[:, int(np.argmax(ev_u))]
                        min_u = u_ctr @ evec_u[:, int(np.argmin(ev_u))]
                        maj_span_u = float(np.percentile(maj_u, 98) - np.percentile(maj_u, 2))
                        min_span_u = float(np.percentile(min_u, 96) - np.percentile(min_u, 4))
                        if maj_span_u <= 0.148 and min_span_u <= 0.066:
                            comps[0] = u_idx
                            comps.pop(j_m)
                            merged_halves = True
                            break
        comps.sort(key=lambda c_arr: c_arr.size, reverse=True)
        primary_comp = comps[0]
        primary_density = int(primary_comp.size)
        if len(comps) >= 2:
            second_density = int(comps[1].size)
            if second_density >= max(10, int(0.28 * primary_density)):
                c0_mu = np.round(np.mean(sub_xy[comps[0]], axis=0), 3).tolist()
                c1_mu = np.round(np.mean(sub_xy[comps[1]], axis=0), 3).tolist()
                g01 = float(np.min(np.linalg.norm(sub_xy[comps[0], None, :] - sub_xy[None, comps[1], :], axis=2)))
                raise RuntimeError(
                    f"AMBIGUOUS_LOW_OBJECT_CLUSTERS: primary_density={primary_density}@{c0_mu}, "
                    f"secondary_density={second_density}@{c1_mu}, gap_m={g01:.3f}"
                )
        prim_xy = sub_xy[primary_comp]
        if prim_xy.shape[0] >= 12:
            centered = prim_xy - np.mean(prim_xy, axis=0, keepdims=True)
            eigvals_c, eigvecs_c = np.linalg.eigh(np.cov(centered.T))
            minor_vec = eigvecs_c[:, int(np.argmin(eigvals_c))]
            minor_proj = centered @ minor_vec
            minor_span_m = float(np.percentile(minor_proj, 95) - np.percentile(minor_proj, 5))
            if minor_span_m > 0.088:
                raise RuntimeError(f"AMBIGUOUS_LOW_OBJECT_CLUSTERS: merged_pile_minor_span_m={minor_span_m:.3f}")
        d_to_prim = np.min(np.linalg.norm(cx_pts[:, None, :2] - prim_xy[None, :, :], axis=2), axis=1)
        cx_pts = cx_pts[d_to_prim <= 0.014]
        top_bz = float(np.percentile(cx_pts[:, 2], 96))
        # Fit XY centroid on upper cylinder crown (`z >= max(29mm, 0.58*top_bz)`), immune to <=25mm `mount_bot` floor flanges & 1-sided base occlusion!
        r_est = 0.5 * top_bz
        upper_pts = cx_pts[cx_pts[:, 2] >= max(0.029, 0.58 * top_bz)]
        fit_pts = upper_pts if upper_pts.shape[0] >= 25 else cx_pts
        med_bx = 0.5 * (float(np.percentile(fit_pts[:, 0], 10)) + float(np.percentile(fit_pts[:, 0], 90)))
        med_by = 0.5 * (float(np.percentile(fit_pts[:, 1], 12)) + float(np.percentile(fit_pts[:, 1], 88)))
        ray_ang = math.atan2(med_by, med_bx + 0.080)
        return (
            med_bx + 0.08 * r_est * math.cos(ray_ang),
            med_by + 0.04 * r_est * math.sin(ray_ang),
            r_est,
            int(cx_pts.shape[0]),
        )

    def step_arm_smooth(q_goal: list[float], grip: float, duration_s: float, payload_kg: float = 0.0):
        q_start = current_arm_q()
        q_target_sag = sag_compensated(q_goal, payload_kg=payload_kg)
        n_steps = max(6, int(round(duration_s * 60.0)))
        for k in range(1, n_steps + 1):
            u = k / n_steps
            s = u * u * (3.0 - 2.0 * u)
            qk = [q_start[j] + s * (q_target_sag[j] - q_start[j]) for j in range(4)]
            command_arm(qk, grip)
            step_sim()

    def solve_ik_robust(p_xyz: tuple[float, float, float], pref_pitch_deg: float) -> list[float]:
        for dp in (0.0, -4.0, 4.0, -8.0, 8.0, -12.0, 12.0, -16.0):
            q = ik.inverse(p_xyz, math.radians(pref_pitch_deg + dp))
            if q is not None:
                return list(q)
        raise RuntimeError(f"IK unreachable at {p_xyz} around pitch={pref_pitch_deg} deg")

    try:
        # =====================================================================
        # CASE P4-1: Perpendicular to Wall -> Depth PCA Axis + Free-End Shift + 46-deg Pitch
        # =====================================================================
        print("\n=== [P4-1] Perpendicular PET Bottle -> Depth Axis Free-End Shift + 46-deg Pitch ===", flush=True)
        reset_robot_for_independent_case(0.420, -0.775, yaw_deg=-90.0, q_arm=LOOK_Q, grip=GRIP_OPEN)
        mon1 = new_case_monitor(wall_pt_xy=(0.420, SOUTH_WALL_Y), wall_inward_n_xy=(0.0, 1.0))
        active_mon[0] = mon1
        in_active_case[0] = True
        set_view(eye=(0.92, -0.58, 0.44), tgt=(0.40, -0.96, 0.07))

        c0_pet, pet_axis_yaw_gt = item_center_world(rp_pet, c_pet)
        tip_gap_mm = (c0_pet[1] - 0.085 - SOUTH_WALL_Y) * 1000.0

        # Slightly raise wrist (`q4=0.70`) for 1 frame to observe both wall & full bottle cylinder in 3D depth
        step_arm_smooth([LOOK_Q[0], LOOK_Q[1], LOOK_Q[2], 0.70], GRIP_OPEN, 0.25)
        pet_obs = measure_perpendicular_bottle_from_depth()
        bx_pet_s, by_pet_s = pet_obs["center_bx_m"], pet_obs["center_by_m"]
        wbx_1_s = pet_obs["wall_bx_m"]
        ax_u = np.array(pet_obs["axis_away_from_wall_xy"], dtype=np.float64)

        # Shift grasp along observed bottle axis away from wall so `wbx_1_s - gx >= 112 mm` (>= 20 mm free-end shift)
        need_shift_m = max(0.022, (bx_pet_s - (wbx_1_s - 0.114)) / max(0.35, abs(float(ax_u[0]))))
        grasp_xy_1 = np.array([bx_pet_s, by_pet_s], dtype=np.float64) + need_shift_m * ax_u
        gx_1, gy_1 = float(grasp_xy_1[0]), float(grasp_xy_1[1])
        cmd_axis_shift_mm = float(np.dot(grasp_xy_1 - np.array([bx_pet_s, by_pet_s]), ax_u)) * 1000.0
        grasp_wall_standoff_mm = (wbx_1_s - gx_1) * 1000.0
        pitch_1 = math.radians(46.0)

        capture_combo(
            "p4_1_start.png",
            "P4-1: Perpendicular to Wall (Depth Axis Free-End + 46 deg Pitch)",
            f"Cap {tip_gap_mm:.0f} mm from wall | Cmd axis shift = +{cmd_axis_shift_mm:.1f} mm ({grasp_wall_standoff_mm:.0f} mm off wall)",
            advance_steps=2,
        )

        q_pre_1 = solve_ik_robust((gx_1 - 0.025, gy_1, 0.105), 46.0)
        q_grasp_1 = solve_ik_robust((gx_1, gy_1, 0.028), 46.0)
        q_lift_1 = solve_ik_robust((gx_1 - 0.030, gy_1, 0.155), 40.0)

        step_arm_smooth(q_pre_1, GRIP_OPEN, 0.60)
        step_arm_smooth(q_grasp_1, GRIP_OPEN, 0.55)
        tcp_touch_1 = live_tcp_base()
        achieved_axis_shift_mm = float(np.dot(tcp_touch_1[:2] - np.array([bx_pet_s, by_pet_s]), ax_u)) * 1000.0
        min_floor_1_mm = min(mon1["min_left_finger_floor_m"], mon1["min_right_finger_floor_m"]) * 1000.0
        capture_combo(
            "p4_1_grasp.png",
            "P4-1: Shallow 46-deg Touchdown (Wall & Floor Clear)",
            f"URDF D435-wall = {mon1['whole_case_min_d435_wall_m']*1000:.1f} mm | Achieved shift = +{achieved_axis_shift_mm:.1f} mm | Floor = +{min_floor_1_mm:.1f} mm",
            advance_steps=2,
        )
        step_arm_smooth(q_grasp_1, GRIP_CLOSED, 0.45)
        step_arm_smooth(q_lift_1, GRIP_CLOSED, 0.65, payload_kg=0.025)
        for _ in range(25):
            step_sim()
        c1_pet, _ = item_center_world(rp_pet, c_pet)
        lift_1_mm = (c1_pet[2] - c0_pet[2]) * 1000.0
        min_floor_1_mm = min(mon1["min_left_finger_floor_m"], mon1["min_right_finger_floor_m"]) * 1000.0
        capture_combo(
            "p4_1_lifted.png",
            f"P4-1 RESULT: Lifted +{lift_1_mm:.0f} mm Retained After Settle!",
            f"D435-wall = {mon1['whole_case_min_d435_wall_m']*1000:.1f} mm | Finger-floor = +{min_floor_1_mm:.1f} mm | Tilt = {mon1['max_chassis_tilt_excursion_deg']:.3f} deg (<=0.50)",
            advance_steps=1,
        )
        case1_total_ticks = tick_counter[0] - int(mon1["start_sim_tick"])
        case1_skipped_ticks = case1_total_ticks - int(mon1["monitored_sim_ticks"])
        active_mon[0] = None
        in_active_case[0] = False

        bx_pet_gt, by_pet_gt = world_to_base_gt(c0_pet[0], c0_pet[1])
        results["P4_1_perpendicular_free_end"] = {
            "control_localization_source": "wrist_d435_3d_depth_pca",
            "total_case_sim_ticks": case1_total_ticks,
            "monitored_case_sim_ticks": int(mon1["monitored_sim_ticks"]),
            "skipped_unmonitored_ticks": case1_skipped_ticks,
            "depth_cluster_pts": pet_obs["cluster_pts"],
            "depth_xy_localization_err_mm": round(math.hypot(bx_pet_s - bx_pet_gt, by_pet_s - by_pet_gt) * 1000.0, 1),
            "initial_tip_wall_gap_mm": round(tip_gap_mm, 1),
            "observed_bottle_axis_away_unit_base": [round(float(ax_u[0]), 4), round(float(ax_u[1]), 4)],
            "bottle_axis_world_gt_deg": round(math.degrees(pet_axis_yaw_gt), 1),
            "commanded_free_end_axis_shift_mm": round(cmd_axis_shift_mm, 1),
            "achieved_tcp_free_end_axis_shift_mm": round(achieved_axis_shift_mm, 1),
            "grasp_point_wall_standoff_mm": round(grasp_wall_standoff_mm, 1),
            "min_d435_wall_clearance_mm": round(mon1["whole_case_min_d435_wall_m"] * 1000.0, 1),
            "min_left_jaw_wall_clearance_mm": round(mon1["whole_case_min_left_jaw_wall_m"] * 1000.0, 1),
            "min_right_jaw_wall_clearance_mm": round(mon1["whole_case_min_right_jaw_wall_m"] * 1000.0, 1),
            "min_left_finger_floor_clearance_mm": round(mon1["min_left_finger_floor_m"] * 1000.0, 1),
            "min_right_finger_floor_clearance_mm": round(mon1["min_right_finger_floor_m"] * 1000.0, 1),
            "max_chassis_tilt_excursion_deg": round(mon1["max_chassis_tilt_excursion_deg"], 3),
            "peak_chassis_abs_vz_mps": round(mon1["peak_chassis_abs_vz_mps"], 4),
            "physx_solver_contact_counts": dict(mon1["physx_contact_counts"]),
            "lift_dz_after_settle_mm": round(lift_1_mm, 1),
            "success": bool(
                lift_1_mm > 65.0
                and case1_skipped_ticks == 0
                and achieved_axis_shift_mm >= 15.0
                and mon1["whole_case_min_d435_wall_m"] > 0.020
                and min_floor_1_mm > 2.0
                and mon1["max_chassis_tilt_excursion_deg"] < 0.50
                and mon1["physx_contact_counts"]["jaw_wall"] == 0
                and mon1["physx_contact_counts"]["d435_wall"] == 0
                and mon1["physx_contact_counts"]["wrist_link5_wall"] == 0
                and mon1["physx_contact_counts"]["finger_floor"] == 0
            ),
        }
        persist_live_trace(force=True)

        # =====================================================================
        # CASE P4-2: Parallel Near-Wall (gap ~35 mm) -> Depth-Localized Shallow Along-Wall Ray
        # =====================================================================
        print("\n=== [P4-2] Parallel Near-Wall Paper Pack -> Along-Wall Shallow-Pitch Open-Ray ===", flush=True)
        GRIP_OPEN_P4_2 = 0.0135  # ~59 mm inner blade span; z=0.040 keeps 39.8 mm palm knuckle above 51.5 mm carton top!
        # Fixed arena map parking pose in mid-workspace (`q2 ~ 0.96 rad`, `link3` 29 mm above top deck; 0 object-truth read!)
        reset_robot_for_independent_case(0.745, -0.758, yaw_deg=92.5, q_arm=[-0.46, -0.92, 0.56, 0.76], grip=GRIP_OPEN_P4_2)
        c0_pack, _ = item_center_world(rp_pack, c_pack)
        mon2 = new_case_monitor(wall_pt_xy=(EAST_WALL_X, c0_pack[1]), wall_inward_n_xy=(-1.0, 0.0))
        active_mon[0] = mon2
        in_active_case[0] = True
        set_view(eye=(0.34, -0.22, 0.44), tgt=(0.82, -0.64, 0.06))

        pack_gap_mm = (EAST_WALL_X - (c0_pack[0] + 0.0185)) * 1000.0
        _, wall_y_in_base_gt = world_to_base_gt(EAST_WALL_X, c0_pack[1])
        bx_pk_gt, by_pk_gt = world_to_base_gt(c0_pack[0], c0_pack[1])

        pack_obs = measure_parallel_pack_from_depth()
        bx_pk_s, by_pk_s = pack_obs["center_bx_m"], pack_obs["center_by_m"]
        gx_2 = max(0.135, min(0.220, bx_pk_s))

        q_pre_2 = solve_ik_robust((gx_2 - 0.020, by_pk_s + 0.0060, 0.110), 48.0)
        q_grasp_2 = solve_ik_robust((gx_2, by_pk_s + 0.0060, 0.040), 48.0)
        q_lift_2 = solve_ik_robust((gx_2 - 0.020, by_pk_s + 0.032, 0.160), 42.0)

        capture_combo(
            "p4_2_start.png",
            "P4-2: Parallel Near-Wall (Along-Wall Shallow 44-deg Ray)",
            f"Gap = {pack_gap_mm:.1f} mm | Wall y_base = {wall_y_in_base_gt*1000:.0f} mm (RIGHT) | Depth pts = {pack_obs['cluster_pts']}",
            advance_steps=2,
        )

        step_arm_smooth(q_pre_2, GRIP_OPEN_P4_2, 0.60)
        step_arm_smooth(q_grasp_2, GRIP_OPEN_P4_2, 0.55)

        # Compute both camera optical origin AND optical forward axis unit vector in `base_footprint`
        xfc_now = UsdGeom.XformCache(Usd.TimeCode.Default())
        tf_w_cam2 = np.array(xfc_now.GetLocalToWorldTransform(wcam.GetPrim()), dtype=np.float64)
        tf_w_base2 = np.array(xfc_now.GetLocalToWorldTransform(base_prim), dtype=np.float64)
        tf_cam_b2 = tf_w_cam2 @ np.linalg.inv(tf_w_base2)
        cam_pos_b2 = tf_cam_b2[3, :3]
        # USD camera looks along local `-Z` (`-row 2`)
        opt_axis_b2 = -tf_cam_b2[2, :3]
        opt_axis_b2 /= np.linalg.norm(opt_axis_b2) + 1e-12

        min_floor_2_mm = min(mon2["min_left_finger_floor_m"], mon2["min_right_finger_floor_m"]) * 1000.0
        capture_combo(
            "p4_2_grasp.png",
            "P4-2: Right Jaw Enters 36mm Gap | Tilt <= 0.05 deg",
            f"Wall-jaw = +{mon2['whole_case_min_right_jaw_wall_m']*1000:.1f} mm | D435-wall = +{mon2['whole_case_min_d435_wall_m']*1000:.1f} mm | Floor = +{min_floor_2_mm:.1f} mm",
            advance_steps=2,
        )
        step_arm_smooth(q_grasp_2, -0.0108, 0.45)
        step_arm_smooth(q_lift_2, -0.0108, 0.65, payload_kg=0.015)
        for _ in range(25):
            step_sim()
        c1_pack, _ = item_center_world(rp_pack, c_pack)
        lift_2_mm = (c1_pack[2] - c0_pack[2]) * 1000.0
        min_floor_2_mm = min(mon2["min_left_finger_floor_m"], mon2["min_right_finger_floor_m"]) * 1000.0
        capture_combo(
            "p4_2_lifted.png",
            f"P4-2 RESULT: Lifted +{lift_2_mm:.0f} mm Along Wall (Tilt {mon2['max_chassis_tilt_excursion_deg']:.3f} deg <= 0.50)!",
            f"Wall-jaw min = +{mon2['whole_case_min_right_jaw_wall_m']*1000:.1f} mm | D435-wall = +{mon2['whole_case_min_d435_wall_m']*1000:.1f} mm | vz_max = {mon2['peak_chassis_abs_vz_mps']:.4f} m/s",
            advance_steps=1,
        )
        case2_total_ticks = tick_counter[0] - int(mon2["start_sim_tick"])
        case2_skipped_ticks = case2_total_ticks - int(mon2["monitored_sim_ticks"])
        active_mon[0] = None
        in_active_case[0] = False

        results["P4_2_parallel_along_wall"] = {
            "control_localization_source": "wrist_d435_3d_depth_cluster",
            "total_case_sim_ticks": case2_total_ticks,
            "monitored_case_sim_ticks": int(mon2["monitored_sim_ticks"]),
            "skipped_unmonitored_ticks": case2_skipped_ticks,
            "depth_cluster_pts": pack_obs["cluster_pts"],
            "depth_xy_localization_err_mm": round(math.hypot(bx_pk_s - bx_pk_gt, by_pk_s - by_pk_gt) * 1000.0, 1),
            "initial_side_wall_gap_mm": round(pack_gap_mm, 1),
            "wall_y_in_base_mm": round(wall_y_in_base_gt * 1000.0, 1),
            "d435_optical_origin_base_mm": [round(float(v) * 1000.0, 1) for v in cam_pos_b2],
            "d435_optical_inward_of_pack_mm": round((float(cam_pos_b2[1]) - by_pk_gt) * 1000.0, 1),
            "d435_optical_axis_unit_base": [round(float(v), 4) for v in opt_axis_b2],
            "min_d435_wall_clearance_mm": round(mon2["whole_case_min_d435_wall_m"] * 1000.0, 1),
            "min_wall_side_right_jaw_clearance_mm": round(mon2["whole_case_min_right_jaw_wall_m"] * 1000.0, 1),
            "min_room_side_left_jaw_clearance_mm": round(mon2["whole_case_min_left_jaw_wall_m"] * 1000.0, 1),
            "min_left_finger_floor_clearance_mm": round(mon2["min_left_finger_floor_m"] * 1000.0, 1),
            "min_right_finger_floor_clearance_mm": round(mon2["min_right_finger_floor_m"] * 1000.0, 1),
            "max_chassis_tilt_excursion_deg": round(mon2["max_chassis_tilt_excursion_deg"], 3),
            "declared_tilt_limit_deg": 0.50,
            "peak_chassis_abs_vz_mps": round(mon2["peak_chassis_abs_vz_mps"], 4),
            "physx_solver_contact_counts": dict(mon2["physx_contact_counts"]),
            "wall_contact_collider_pairs": list(mon2["wall_contact_collider_pairs"]),
            "lift_dz_after_settle_mm": round(lift_2_mm, 1),
            "success": bool(
                lift_2_mm > 65.0
                and case2_skipped_ticks == 0
                and wall_y_in_base_gt < 0.0
                and float(cam_pos_b2[1]) > by_pk_gt
                and mon2["whole_case_min_d435_wall_m"] > 0.006
                and mon2["whole_case_min_right_jaw_wall_m"] > 0.002
                and min_floor_2_mm > 2.0
                and mon2["max_chassis_tilt_excursion_deg"] < 0.50
                and mon2["physx_contact_counts"]["jaw_wall"] == 0
                and mon2["physx_contact_counts"]["d435_wall"] == 0
                and mon2["physx_contact_counts"]["wrist_link5_wall"] == 0
                and mon2["physx_contact_counts"]["finger_floor"] == 0
            ),
        }
        persist_live_trace(force=True)

        # Production Stage-2 re-observation exit helper (shared by BOTH adversarial Subtest 8 AND live P4-3 Stage 2a!)
        def execute_stage2_exit_with_reobservation(
            phase_prefix: str,
            y_safe_target: float,
            reserve_m: float,
            poll_log: list[dict],
            max_cycles: int = 3,
            max_polls_per_cycle: int = 4,
            braking_buf_m: float = 0.005,
            min_partial_step_m: float = 0.008,
            on_wait_tick=None,
            on_granted_snapshot: str | None = None,
        ) -> dict:
            """Executes reverse exit in grant-bounded legs; whenever a partial grant or drive loop ends short of
            `y_safe_target`, automatically stops, re-observes Rear 3D Depth at 1.000 s cadence, and refuses to report
            `exit_complete = True` unless `oy_now >= y_safe_target - 1e-4`."""
            qc_rear_loop = sag_compensated(LOOK_REAR_Q)
            cycles_run = 0
            grants_used: list[dict] = []
            wait_cb_fired = [False]

            def _wrapped_wait_cb(poll_i: int, tick_w: int):
                if on_wait_tick is not None and not wait_cb_fired[0]:
                    on_wait_tick(poll_i, tick_w)
                    if poll_i == 0 and tick_w == 30:
                        wait_cb_fired[0] = True

            for cyc in range(max_cycles):
                _, oy_c, _ = odom_pose()
                rem_m = y_safe_target - oy_c
                if rem_m <= 1e-4:
                    return {
                        "exit_complete": True,
                        "required_exit_y_odom": round(y_safe_target, 4),
                        "achieved_y_odom": round(oy_c, 4),
                        "cycles_executed": cycles_run,
                        "grants_used": grants_used,
                    }
                cycles_run += 1
                g_cyc = acquire_rear_reverse_grant(
                    phase_name=f"{phase_prefix}_c{cyc+1}" if cyc > 0 else phase_prefix,
                    requested_net_rev_m=rem_m + 0.012,
                    min_useful_rev_m=min(min_partial_step_m, max(0.005, rem_m)),
                    reserve_m=reserve_m,
                    max_polls=max_polls_per_cycle,
                    poll_log=poll_log,
                    braking_buf_m=braking_buf_m,
                    max_age_ticks=95,
                    on_wait_tick=_wrapped_wait_cb if on_wait_tick is not None else None,
                    on_granted_snapshot=on_granted_snapshot,
                )
                if not g_cyc["granted"]:
                    _, oy_end_b, _ = odom_pose()
                    return {
                        "exit_complete": bool(oy_end_b >= y_safe_target - 1e-4),
                        "required_exit_y_odom": round(y_safe_target, 4),
                        "achieved_y_odom": round(oy_end_b, 4),
                        "cycles_executed": cycles_run,
                        "terminal_reason": g_cyc["terminal_state"],
                        "grants_used": grants_used,
                    }
                grants_used.append(dict(g_cyc))
                y_cap_this_grant = min(
                    y_safe_target + 0.003,
                    float(g_cyc["check_odom_y"]) + max(0.0, float(g_cyc["permitted_net_offset_m"]) - 0.001),
                )
                for _ in range(140):
                    _, oy_now, _ = odom_pose()
                    if oy_now >= y_cap_this_grant:
                        break
                    vx_cmd = -max(0.04, min(0.14, 2.4 * (y_cap_this_grant - oy_now)))
                    wl = wr = vx_cmd / WHEEL_RADIUS_M
                    command_wheels(wl, wr)
                    command_arm(qc_rear_loop, GRIP_OPEN)
                    step_sim()
                command_wheels(0.0, 0.0)
                active_reverse_grant[0] = None
                for _ in range(8):
                    command_wheels(0.0, 0.0)
                    command_arm(qc_rear_loop, GRIP_OPEN)
                    step_sim()
                _, oy_after_c, _ = odom_pose()
                if oy_after_c >= y_safe_target - 1e-4:
                    return {
                        "exit_complete": True,
                        "required_exit_y_odom": round(y_safe_target, 4),
                        "achieved_y_odom": round(oy_after_c, 4),
                        "cycles_executed": cycles_run,
                        "grants_used": grants_used,
                    }
            _, oy_fin, _ = odom_pose()
            return {
                "exit_complete": bool(oy_fin >= y_safe_target - 1e-4),
                "required_exit_y_odom": round(y_safe_target, 4),
                "achieved_y_odom": round(oy_fin, 4),
                "cycles_executed": cycles_run,
                "terminal_reason": "MAX_REOBSERVATION_CYCLES_SHORT_OF_EXIT",
                "grants_used": grants_used,
            }

        # =====================================================================
        # ADVERSARIAL GUARD SUBTESTS (Verifies ALL Round-2..Round-4 Counterexamples!)
        # =====================================================================
        print("\n=== [P4-3a] Adversarial Guard, 3-Band +-194mm Coverage, Driven Partial-Exit & Live USD Audits ===", flush=True)
        START_X_3 = -0.360
        START_Y_3 = -0.838
        RESERVE_M = 0.055
        set_terminal_phase("p4_3a_adversarial_subtests")
        reset_robot_for_independent_case(START_X_3, START_Y_3, yaw_deg=-90.0, q_arm=LOOK_REAR_Q, grip=GRIP_OPEN)
        mon_adv = new_case_monitor(wall_pt_xy=(START_X_3, SOUTH_WALL_Y), wall_inward_n_xy=(0.0, 1.0))
        active_mon[0] = mon_adv
        adv_case_start_tick = tick_counter[0]
        in_active_case[0] = True
        adv_poll_log.clear()
        set_stimulus_obstacle_pos(START_X_3, -0.4875, 0.036, "adversarial_subtest_36mm_behind_bumper", flush_render=True)

        # Subtest 1: Persistent blockage across all polls -> `HOLD_BLOCKED`, 0 reverse wheel commands!
        g_persist = acquire_rear_reverse_grant(
            phase_name="adv_persistent_block",
            requested_net_rev_m=0.165,
            min_useful_rev_m=0.050,
            reserve_m=RESERVE_M,
            max_polls=3,
            poll_log=adv_poll_log,
        )
        # Subtest 2: 7.0 mm micro-reverse request while blocked -> must NOT bypass rear check!
        g_micro7 = acquire_rear_reverse_grant(
            phase_name="adv_7mm_micro_reverse_request",
            requested_net_rev_m=0.007,
            min_useful_rev_m=0.005,
            reserve_m=RESERVE_M,
            max_polls=1,
            poll_log=adv_poll_log,
        )

        def make_synth_cloud(bx_a, by_a, bz_a, dup: bool = False) -> dict:
            return {
                "bx": np.asarray(bx_a, dtype=np.float64),
                "by": np.asarray(by_a, dtype=np.float64),
                "bz": np.asarray(bz_a, dtype=np.float64),
                "duplicate_exposure": dup,
                "depth_sha16": "synth_test",
                "frame_id": -1,
                "sim_tick": tick_counter[0],
                "sim_time_s": float(timeline.get_current_time()),
                "raw_rgb": None,
                "raw_depth": None,
            }

        # Subtest 3: Two narrow strips at `y = +-20 mm` (`30` pts each, both wheel tracks `+-144 mm` unseen!)
        xs_r = np.concatenate([np.linspace(-0.220, -0.400, 30), np.linspace(-0.220, -0.400, 30)])
        ys_2strip = np.concatenate([np.full(30, +0.020), np.full(30, -0.020)])
        two_strip_rear = check_rear_depth_clearance(
            max_scan_m=0.48, reserve_m=RESERVE_M, override_obs=make_synth_cloud(xs_r, ys_2strip, np.zeros(60))
        )
        xs_f = np.concatenate([np.linspace(0.092, 0.118, 30), np.linspace(0.092, 0.118, 30)])
        two_strip_fwd = check_forward_depth_corridor(
            "adv_two_strip_fwd",
            dist_m=0.020,
            exclude_target_beyond_m=0.035,
            override_obs=make_synth_cloud(xs_f, ys_2strip, np.zeros(60)),
        )

        # Subtest 4: Distal left wheel track occluded beyond 120 mm -> caps within continuously observed `125 mm`!
        d_bx_list, d_by_list = [], []
        for s_mid in (0.020, 0.060, 0.100):
            for y_band in (+0.145, 0.0, -0.145):
                d_bx_list.append(np.full(6, -0.217 - s_mid))
                d_by_list.append(np.full(6, y_band))
        for s_mid in (0.140, 0.180, 0.220):
            for y_band in (0.0, -0.145):
                d_bx_list.append(np.full(6, -0.217 - s_mid))
                d_by_list.append(np.full(6, y_band))
        d_bx_arr = np.concatenate(d_bx_list)
        d_by_arr = np.concatenate(d_by_list)
        distal_occ_rear = check_rear_depth_clearance(
            max_scan_m=0.48, reserve_m=RESERVE_M, override_obs=make_synth_cloud(d_bx_arr, d_by_arr, np.zeros_like(d_bx_arr))
        )

        # Subtest 5: 4 close outer-edge corner returns at `y = +185 mm` (`bx = -0.242 m`, `30 mm` behind bumper) mixed with
        # 1,000 farther obstacle returns at `280 mm` (`bx = -0.492 m`) + full 3-band floor! Verifies BOTH `+-194 mm` lane width
        # AND immunity to the old 99.5th-percentile dilution bug!
        full_bx, full_by = [], []
        for s_mid in np.arange(0.020, 0.300, 0.040):
            for y_band in (+0.145, 0.0, -0.145):
                full_bx.append(np.full(6, -0.217 - s_mid))
                full_by.append(np.full(6, y_band))
        fbx_r = np.concatenate(full_bx + [np.full(4, -0.242), np.full(1000, -0.492)])
        fby_r = np.concatenate(full_by + [np.full(4, +0.185), np.linspace(-0.120, +0.120, 1000)])
        fbz_r = np.concatenate([np.zeros(len(full_bx) * 6), np.full(1004, 0.060)])
        corner_obs_rear = check_rear_depth_clearance(
            max_scan_m=0.52, reserve_m=RESERVE_M, override_obs=make_synth_cloud(fbx_r, fby_r, fbz_r)
        )
        fbx_f = np.concatenate([np.full(8, 0.102), np.full(8, 0.102), np.full(8, 0.102), np.full(4, 0.108)])
        fby_f = np.concatenate([np.full(8, +0.145), np.full(8, 0.0), np.full(8, -0.145), np.full(4, -0.185)])
        fbz_f = np.concatenate([np.zeros(24), np.full(4, 0.055)])
        corner_obs_fwd = check_forward_depth_corridor(
            "adv_corner_obs_fwd_185mm",
            dist_m=0.020,
            exclude_target_beyond_m=0.035,
            override_obs=make_synth_cloud(fbx_f, fby_f, fbz_f),
        )

        # Subtest 6: End-to-end raw `240x424` float32 depth buffer replay through SHA-256 hashing & `acquire_rear_reverse_grant`!
        set_stimulus_obstacle_pos(9.0, 9.0, 0.036, "adv_sub6_temp_clear_for_raw_depth_capture", flush_render=True)
        live_clear_obs = unproject_wrist_depth_base(stride=2, advance_for_fresh_render=True)
        raw_depth_snapshot = live_clear_obs["raw_depth"].copy()
        assert not live_clear_obs["duplicate_exposure"] and raw_depth_snapshot is not None
        # Immediately replay the exact same raw float32 buffer into `acquire_rear_reverse_grant` AND `check_forward_depth_corridor`:
        dup_grant_rear = acquire_rear_reverse_grant(
            phase_name="adv_raw_sha256_duplicate_replay",
            requested_net_rev_m=0.100,
            min_useful_rev_m=0.020,
            reserve_m=RESERVE_M,
            max_polls=1,
            poll_log=adv_poll_log,
            override_raw_depth_for_test=raw_depth_snapshot,
        )
        dup_obs_2 = unproject_wrist_depth_base(stride=2, advance_for_fresh_render=False, override_raw_depth=raw_depth_snapshot)
        dup_fwd = check_forward_depth_corridor(
            "adv_raw_sha256_dup_fwd",
            dist_m=0.020,
            exclude_target_beyond_m=0.035,
            override_obs=dup_obs_2,
        )

        # Subtest 7: Post-grant rear intrusion before hooked pull AND expired grant -> 0 reverse wheel commands!
        ox_now_a, oy_now_a, oyaw_now_a = odom_pose()
        temp_grant = MappingProxyType(
            {
                "phase": "adv_intrusion_test",
                "granted": True,
                "check_odom_x": ox_now_a,
                "check_odom_y": oy_now_a,
                "check_odom_yaw": oyaw_now_a,
                "permitted_net_offset_m": 0.125,
                "grant_sim_tick": tick_counter[0],
                "max_start_delay_ticks": 65,
                "max_total_exec_ticks": 210,
            }
        )
        active_reverse_grant[0] = temp_grant
        grant_first_rev_tick[0] = None
        reval_intrusion = revalidate_rear_grant_before_pull(
            temp_grant, reserve_m=RESERVE_M, override_obs=make_synth_cloud(fbx_r, fby_r, fbz_r)
        )
        intrusion_rev_blocked = False
        try:
            command_wheels(-1.0, -1.0)
        except RuntimeError:
            intrusion_rev_blocked = True

        expired_grant = MappingProxyType(
            {**dict(temp_grant), "grant_sim_tick": tick_counter[0] - 90, "max_start_delay_ticks": 65}
        )
        active_reverse_grant[0] = expired_grant
        grant_first_rev_tick[0] = None
        expired_rev_blocked = False
        try:
            command_wheels(-1.0, -1.0)
        except RuntimeError:
            expired_rev_blocked = True
        active_reverse_grant[0] = None

        # Subtest 8: DRIVEN partial-exit loop (`32 mm` needed, obstacle at `73 mm` behind bumper grants ONLY `~13 mm` on Cycle 1,
        # robot drives `~12 mm`, stops short, re-observes on Cycle 2 -> `HOLD_BLOCKED`, `exit_complete == False`) +
        # empty/duplicate turn depth denial AT an accepted exit pose + rotating corner-sweep denial + expired turn grant!
        require_turn_grant[0] = True
        _, ry_sub8_gt, _ = robot_pose_world()
        _, oy_sub8_0, _ = odom_pose()
        y_safe_sub8 = oy_sub8_0 + 0.032
        set_stimulus_obstacle_pos(
            START_X_3, ry_sub8_gt + 0.212 + 0.073 + 0.1025, 0.036, "adv_sub8_partial_13_of_32mm_box", flush_render=True
        )
        driven_partial_exit = execute_stage2_exit_with_reobservation(
            phase_prefix="adv_driven_partial_exit",
            y_safe_target=y_safe_sub8,
            reserve_m=RESERVE_M,
            poll_log=adv_poll_log,
            max_cycles=2,
            max_polls_per_cycle=1,
            braking_buf_m=0.005,
            min_partial_step_m=0.008,
        )
        driven_partial_travel_mm = (driven_partial_exit["achieved_y_odom"] - oy_sub8_0) * 1000.0
        tg_partial = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=y_safe_sub8,
            achieved_y_odom=driven_partial_exit["achieved_y_odom"],
        )
        partial_turn_blocked = False
        try:
            command_wheels(-1.2, +1.2)
        except RuntimeError:
            partial_turn_blocked = True

        # Empty depth cloud AT accepted exit pose (`achieved == required`) -> MUST deny turn!
        tg_empty_at_exit = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base=make_synth_cloud(np.zeros(0), np.zeros(0), np.zeros(0)),
        )
        empty_turn_blocked = False
        try:
            command_wheels(-1.2, +1.2)
        except RuntimeError:
            empty_turn_blocked = True

        # Build synthetic full-360 rotating-footprint floor grid (`[-0.25, +0.25] x [-0.25, +0.25]` outside `self_chassis`)
        _gx_m, _gy_m = np.meshgrid(np.linspace(-0.25, 0.25, 22), np.linspace(-0.25, 0.25, 22))
        _gx_f, _gy_f = _gx_m.ravel(), _gy_m.ravel()
        _non_self = ~((_gx_f >= -0.212) & (_gx_f <= 0.089) & (np.abs(_gy_f) <= 0.156))
        full_turn_floor_bx = _gx_f[_non_self]
        full_turn_floor_by = _gy_f[_non_self]

        # Duplicate depth cloud AT accepted exit pose -> MUST deny turn!
        tg_dup_at_exit = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base=make_synth_cloud(full_turn_floor_bx, full_turn_floor_by, np.zeros_like(full_turn_floor_bx), dup=True),
        )

        # Counterexample: 60 fresh floor points around `x = 0.50 m` leaving the entire rotating footprint unseen -> MUST deny turn!
        far_floor_bx = np.linspace(0.46, 0.54, 60)
        far_floor_by = np.tile([-0.16, 0.0, 0.16], 20)
        tg_far_floor_only = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base=make_synth_cloud(far_floor_bx, far_floor_by, np.zeros(60)),
        )
        far_floor_turn_blocked = False
        try:
            command_wheels(-1.2, +1.2)
        except RuntimeError:
            far_floor_turn_blocked = True

        # Counterexample: 48 fresh floor points ONLY in front (`bx in [0.10, 0.22]`), leaving rear-deck sweep unseen -> MUST deny turn!
        front_only_bx = np.linspace(0.10, 0.22, 48)
        front_only_by = np.tile([-0.14, 0.0, 0.14], 16)
        tg_front_only_floor = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base=make_synth_cloud(front_only_bx, front_only_by, np.zeros(48)),
        )
        front_only_turn_blocked = False
        try:
            command_wheels(-1.2, +1.2)
        except RuntimeError:
            front_only_turn_blocked = True

        # Rotating corner-sweep obstacle `(bx=-0.160, by=+0.185)` WITH valid full-sweep floor coverage -> MUST deny with ROTATION_CORNER_SWEEP_OBSTRUCTED!
        sweep_cloud = make_synth_cloud(
            np.concatenate([full_turn_floor_bx, np.full(5, -0.160)]),
            np.concatenate([full_turn_floor_by, np.full(5, +0.185)]),
            np.concatenate([np.zeros_like(full_turn_floor_bx), np.full(5, 0.060)]),
        )
        tg_sweep_obs = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi, required_exit_y_odom=-0.500, achieved_y_odom=-0.500, obs_cloud_base=sweep_cloud
        )
        sweep_turn_blocked = False
        try:
            command_wheels(-1.2, +1.2)
        except RuntimeError:
            sweep_turn_blocked = True

        # Expired TurnClearanceGrant -> blocked by `command_wheels` interceptor!
        _, _, cur_yaw_t = odom_pose()
        active_turn_grant[0] = MappingProxyType(
            {
                "granted": True,
                "start_yaw_rad": cur_yaw_t,
                "target_yaw_rad": math.pi,
                "dyaw_rad": -0.5 * math.pi,
                "grant_sim_tick": tick_counter[0] - 250,
                "max_exec_ticks": 210,
            }
        )
        expired_turn_blocked = False
        try:
            command_wheels(-1.2, +1.2)
        except RuntimeError:
            expired_turn_blocked = True

        # Small `<0.20 rad` (`+0.10 rad`) turn with 8 front returns near `(0.095, 0)` + 40 far returns at `(0.50, 0)` and ZERO rear returns -> MUST deny!
        _, _, cur_yaw_sm = odom_pose()
        small_turn_bx = np.concatenate([np.full(8, 0.095), np.linspace(0.48, 0.54, 40)])
        small_turn_by = np.concatenate([np.linspace(-0.04, 0.04, 8), np.tile([-0.12, 0.0, 0.12, 0.05], 10)])
        tg_small_010_no_rear = acquire_turn_clearance_grant(
            target_yaw_rad=cur_yaw_sm + 0.10,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base=make_synth_cloud(small_turn_bx, small_turn_by, np.zeros(48)),
        )
        small_010_turn_blocked = False
        try:
            command_wheels(-0.4, +0.4)
        except RuntimeError:
            small_010_turn_blocked = True

        # Wrong-direction micro-turn (`wz = -0.05 rad/s` AND `wz = -0.00005 rad/s` inside old `1e-4` deadband on `+1.0 rad` grant) -> BOTH MUST block!
        active_turn_grant[0] = MappingProxyType(
            {
                "granted": True,
                "start_yaw_rad": cur_yaw_t,
                "target_yaw_rad": cur_yaw_t + 1.0,
                "dyaw_rad": +1.0,
                "grant_sim_tick": tick_counter[0],
                "max_exec_ticks": 210,
            }
        )
        wrong_dir_neg005_blocked = False
        try:
            wz_bad = -0.05
            wl_bad = (-0.5 * WHEEL_TRACK_M * wz_bad) / WHEEL_RADIUS_M
            wr_bad = (+0.5 * WHEEL_TRACK_M * wz_bad) / WHEEL_RADIUS_M
            command_wheels(wl_bad, wr_bad)
        except RuntimeError:
            wrong_dir_neg005_blocked = True

        micro_wrong_dir_neg00005_blocked = False
        try:
            wz_micro = -0.00005
            wl_micro = (-0.5 * WHEEL_TRACK_M * wz_micro) / WHEEL_RADIUS_M
            wr_micro = (+0.5 * WHEEL_TRACK_M * wz_micro) / WHEEL_RADIUS_M
            command_wheels(wl_micro, wr_micro)
        except RuntimeError:
            micro_wrong_dir_neg00005_blocked = True

        # Predictive pre-command overshoot starting INSIDE cap (`rot_so_far = +0.505 <= +0.515` on `+0.50` grant, `wz = +1.20 -> pred = +0.525 > +0.515`) -> MUST block!
        active_turn_grant[0] = MappingProxyType(
            {
                "granted": True,
                "start_yaw_rad": cur_yaw_t - 0.505,
                "target_yaw_rad": cur_yaw_t - 0.005,
                "dyaw_rad": +0.50,
                "grant_sim_tick": tick_counter[0],
                "max_exec_ticks": 210,
            }
        )
        predictive_pre_cmd_overshoot_blocked = False
        try:
            wz_pred = +1.20
            wl_pred = (-0.5 * WHEEL_TRACK_M * wz_pred) / WHEEL_RADIUS_M
            wr_pred = (+0.5 * WHEEL_TRACK_M * wz_pred) / WHEEL_RADIUS_M
            command_wheels(wl_pred, wr_pred)
        except RuntimeError:
            predictive_pre_cmd_overshoot_blocked = True

        # Excess overshoot (`rot_so_far = +0.53 rad` on `+0.50 rad` grant, `> 0.015 rad` margin) -> MUST block!
        active_turn_grant[0] = MappingProxyType(
            {
                "granted": True,
                "start_yaw_rad": cur_yaw_t - 0.53,
                "target_yaw_rad": cur_yaw_t - 0.03,
                "dyaw_rad": +0.50,
                "grant_sim_tick": tick_counter[0],
                "max_exec_ticks": 210,
            }
        )
        overshoot_turn_blocked = False
        try:
            wz_ov = +0.20
            wl_ov = (-0.5 * WHEEL_TRACK_M * wz_ov) / WHEEL_RADIUS_M
            wr_ov = (+0.5 * WHEEL_TRACK_M * wz_ov) / WHEEL_RADIUS_M
            command_wheels(wl_ov, wr_ov)
        except RuntimeError:
            overshoot_turn_blocked = True

        # Combined reverse-and-turn (`v_lin = -0.12 m/s` + `wz = +0.05 rad/s`) even WITH BOTH valid `ReverseGrant` AND `TurnClearanceGrant` -> MUST block!
        ox_comb, oy_comb, oyaw_comb = odom_pose()
        active_reverse_grant[0] = MappingProxyType(
            {
                "phase": "adv_combined_rev_turn_test",
                "granted": True,
                "check_odom_x": ox_comb,
                "check_odom_y": oy_comb,
                "check_odom_yaw": oyaw_comb,
                "permitted_net_offset_m": 0.010,
                "grant_sim_tick": tick_counter[0],
                "max_start_delay_ticks": 65,
                "max_total_exec_ticks": 210,
            }
        )
        grant_first_rev_tick[0] = None
        active_turn_grant[0] = MappingProxyType(
            {
                "granted": True,
                "start_yaw_rad": oyaw_comb,
                "target_yaw_rad": oyaw_comb + 0.50,
                "dyaw_rad": +0.50,
                "grant_sim_tick": tick_counter[0],
                "max_exec_ticks": 210,
            }
        )
        combined_rev_and_turn_blocked = False
        try:
            v_c, wz_c = -0.12, +0.05
            wl_c = (v_c - 0.5 * WHEEL_TRACK_M * wz_c) / WHEEL_RADIUS_M
            wr_c = (v_c + 0.5 * WHEEL_TRACK_M * wz_c) / WHEEL_RADIUS_M
            command_wheels(wl_c, wr_c)
        except RuntimeError:
            combined_rev_and_turn_blocked = True
        active_reverse_grant[0] = None

        # Unrounded float scan-drift boundary (`max_raw_scan_yaw_drift_deg = 2.00004 > 2.0`, where 4-decimal rounding `2.0000` would pass!) -> MUST deny!
        tg_unrounded_yaw_drift = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base={
                **make_synth_cloud(full_turn_floor_bx, full_turn_floor_by, np.zeros_like(full_turn_floor_bx)),
                "max_raw_scan_yaw_drift_deg": 2.00004,
            },
        )
        unrounded_drift_turn_blocked = False
        try:
            command_wheels(-1.0, +1.0)
        except RuntimeError:
            unrounded_drift_turn_blocked = True

        # Post-scan Y drift below exit boundary (`achieved_y_odom = -0.500 >= -0.500`, but `grant_odom_pose` drifted to `y = -0.502 < -0.500 - 1e-4` within 15mm drift limit) -> MUST deny!
        tg_post_scan_y_drift = acquire_turn_clearance_grant(
            target_yaw_rad=math.pi,
            required_exit_y_odom=-0.500,
            achieved_y_odom=-0.500,
            obs_cloud_base={
                **make_synth_cloud(full_turn_floor_bx, full_turn_floor_by, np.zeros_like(full_turn_floor_bx)),
                "grant_odom_pose": (0.0, -0.502, -0.5 * math.pi),
                "max_raw_scan_xy_drift_mm": 2.0,
            },
        )
        post_scan_y_drift_turn_blocked = False
        try:
            command_wheels(-1.0, +1.0)
        except RuntimeError:
            post_scan_y_drift_turn_blocked = True

        active_turn_grant[0] = None
        require_turn_grant[0] = False

        # Subtest 9b: Hold-counter & wheel-summary durability across (A) failed target write AND (B) one-time post-actuation checkpoint OSError!
        ox_hc, oy_hc, oyaw_hc = odom_pose()
        # Reference pose shifted +2.0 mm forward along `oyaw_hc` so `fwd_drift = -2.0 mm < 0` -> requests positive forward hold correction!
        hold_probe_grant = MappingProxyType(
            {
                "phase": "adv_hold_checkpoint_durability_probe",
                "granted": True,
                "check_odom_x": ox_hc + 0.002 * math.cos(oyaw_hc),
                "check_odom_y": oy_hc + 0.002 * math.sin(oyaw_hc),
                "check_odom_yaw": oyaw_hc,
                "permitted_net_offset_m": 0.020,
                "grant_sim_tick": tick_counter[0],
                "max_start_delay_ticks": 65,
                "max_total_exec_ticks": 210,
            }
        )
        active_reverse_grant[0] = hold_probe_grant
        probe_hold_counts = {"reverse_ticks": 0, "forward_ticks": 0, "zero_ticks": 0, "yaw_ticks": 0}
        adv_fwd_0 = int(adv_wheel_cmd_trace_summary["forward_ticks"])

        # (A) Target write fails BEFORE controller receives target -> NEITHER wheel summary NOR hold_counts increments!
        inject_next_target_write_error[0] = "Simulated wheel target write failure"
        failed_target_write_both_unchanged = False
        try:
            execute_longitudinal_pose_hold_tick(hold_probe_grant, probe_hold_counts)
        except RuntimeError:
            failed_target_write_both_unchanged = (
                int(adv_wheel_cmd_trace_summary["forward_ticks"]) == adv_fwd_0
                and int(probe_hold_counts["forward_ticks"]) == 0
            )

        # (B) Target write succeeds, then one-time checkpoint OSError raises immediately after actuation -> BOTH counts RETAINED (`+1`)!
        inject_next_persist_error[0] = "Simulated one-time post-actuation checkpoint OSError"
        post_actuation_ckpt_err_retained_both = False
        try:
            execute_longitudinal_pose_hold_tick(hold_probe_grant, probe_hold_counts)
        except OSError:
            post_actuation_ckpt_err_retained_both = (
                int(adv_wheel_cmd_trace_summary["forward_ticks"]) == adv_fwd_0 + 1
                and int(probe_hold_counts["forward_ticks"]) == 1
            )
        active_reverse_grant[0] = None
        command_wheels(0.0, 0.0)
        persist_live_trace(force=True)

        # Subtest 10: Two dense low object clusters -> `relocalize_can_3d_from_wrist_depth` rejects ambiguity!
        amb_bx = np.concatenate([np.full(60, 0.220), np.full(55, 0.230)])
        amb_by = np.concatenate([np.full(60, -0.065), np.full(55, +0.075)])
        amb_bz = np.full(115, 0.042)
        two_obj_amb_rejected = False
        try:
            relocalize_can_3d_from_wrist_depth(override_obs=make_synth_cloud(amb_bx, amb_by, amb_bz))
        except RuntimeError as exc_amb:
            two_obj_amb_rejected = "AMBIGUOUS_LOW_OBJECT_CLUSTERS" in str(exc_amb)

        # Subtest 11: `prior_success_overwritten_on_failure_sim` across all 4 required failure modes exercising the SHARED production finalizer!
        def run_prior_success_overwrite_trial(mode_name: str) -> dict:
            with tempfile.TemporaryDirectory(prefix="p4_lifecycle_") as td:
                tp = Path(td) / "results.json"
                atomic_write_json(tp, {"run_id": "prior_completed_ok_run", "status": "COMPLETED_OK", "P4_3_flush_wedge_then_pick": {"success": True}})
                trial_res: dict = {"run_id": f"sim_fail_{mode_name}", "status": "IN_PROGRESS", "mode": mode_name}
                atomic_write_json(tp, trial_res)
                in_progress_seen = json.loads(tp.read_text(encoding="utf-8"))["status"] == "IN_PROGRESS"
                captured_exc: BaseException | None = None
                captured_tb: str | None = None
                try:
                    if mode_name == "asset_collider_failure":
                        raise ValueError("Simulated +3mm right-jaw USD collider mismatch at startup")
                    elif mode_name == "stage1_persistent_rear_denial":
                        if not g_persist["granted"]:
                            raise RuntimeError(f"Stage-1 reverse denied ({g_persist['terminal_state']})")
                    elif mode_name == "stage2_persistent_exit_denial":
                        if not driven_partial_exit["exit_complete"]:
                            raise RuntimeError(f"Stage-2 exit incomplete ({driven_partial_exit.get('terminal_reason')})")
                    elif mode_name == "below_threshold_lift_18mm":
                        sim_lift_mm = 18.0
                        dummy_arc = Path(td) / "decision_exposures.npz"
                        dummy_arc.write_bytes(b"NPZ_DUMMY_ARCHIVE" * 32)
                        trial_res["P4_1_perpendicular_free_end"] = {"success": True}
                        trial_res["P4_2_parallel_along_wall"] = {"success": True}
                        trial_res["P4_3a_guard_adversarial_subtests"] = {"all_passed": True}
                        trial_res["P4_3_flush_wedge_then_pick"] = {
                            "lift_dz_after_settle_mm": sim_lift_mm,
                            "success": bool(sim_lift_mm > 65.0),
                        }
                        trial_res["decision_exposures_archive_file"] = str(dummy_arc)
                        trial_res["decision_exposures_archived_arrays"] = [f"k{i}" for i in range(25)]
                    elif mode_name == "missing_archive_file_on_disk":
                        trial_res["P4_1_perpendicular_free_end"] = {"success": True}
                        trial_res["P4_2_parallel_along_wall"] = {"success": True}
                        trial_res["P4_3a_guard_adversarial_subtests"] = {"all_passed": True}
                        trial_res["P4_3_flush_wedge_then_pick"] = {"lift_dz_after_settle_mm": 120.0, "success": True}
                        trial_res["decision_exposures_archive_file"] = str(Path(td) / "missing_on_disk.npz")
                        trial_res["decision_exposures_archived_arrays"] = [f"k{i}" for i in range(25)]
                    elif mode_name == "archive_write_failure":
                        trial_res["P4_1_perpendicular_free_end"] = {"success": True}
                        trial_res["P4_2_parallel_along_wall"] = {"success": True}
                        trial_res["P4_3a_guard_adversarial_subtests"] = {"all_passed": True}
                        trial_res["P4_3_flush_wedge_then_pick"] = {"lift_dz_after_settle_mm": 120.0, "success": True}
                        trial_res["decision_exposures_archive_error"] = "OSError('Simulated decision_exposures.npz write failure')"
                except Exception as exc_sim:
                    captured_exc = exc_sim
                    captured_tb = traceback.format_exc()
                finally:
                    finalize_and_persist_suite_results(tp, trial_res, exc=captured_exc, tb_str=captured_tb)
                persisted = json.loads(tp.read_text(encoding="utf-8"))
                return {
                    "in_progress_overwrote_prior_ok": in_progress_seen,
                    "final_run_id": persisted["run_id"],
                    "final_status": persisted["status"],
                    "prior_ok_overwritten": persisted["run_id"] != "prior_completed_ok_run" and persisted["status"] != "COMPLETED_OK",
                }

        lifecycle_overwrite_trials = {
            m_name: run_prior_success_overwrite_trial(m_name)
            for m_name in (
                "asset_collider_failure",
                "stage1_persistent_rear_denial",
                "stage2_persistent_exit_denial",
                "below_threshold_lift_18mm",
                "missing_archive_file_on_disk",
                "archive_write_failure",
            )
        }

        adv_total_ticks = tick_counter[0] - adv_case_start_tick
        adv_skipped_ticks = adv_total_ticks - int(mon_adv["monitored_sim_ticks"])
        active_mon[0] = None
        in_active_case[0] = False
        set_stimulus_obstacle_pos(9.0, 9.0, 0.036, "clear_after_adversarial_subtests", flush_render=True)

        results["P4_3a_guard_adversarial_subtests"] = {
            "total_case_sim_ticks": adv_total_ticks,
            "monitored_case_sim_ticks": int(mon_adv["monitored_sim_ticks"]),
            "skipped_unmonitored_ticks": adv_skipped_ticks,
            "persistent_block_result": g_persist,
            "micro_7mm_request_result": g_micro7,
            "two_strips_pm20mm_rear_avail_mm": round(two_strip_rear["avail_rev_m"] * 1000.0, 1),
            "two_strips_pm20mm_fwd_clear": two_strip_fwd["clear"],
            "distal_track_occluded_beyond_120mm_cont_clear_mm": round(distal_occ_rear["cont_3band_clear_m"] * 1000.0, 1),
            "distal_track_occluded_beyond_120mm_avail_mm": round(distal_occ_rear["avail_rev_m"] * 1000.0, 1),
            "outer_185mm_corner_with_1000_far_pts_rear_nearest_mm": round(corner_obs_rear["nearest_obs_m"] * 1000.0, 1),
            "outer_185mm_corner_with_1000_far_pts_rear_avail_mm": round(corner_obs_rear["avail_rev_m"] * 1000.0, 1),
            "outer_185mm_corner_obs_fwd_clear": corner_obs_fwd["clear"],
            "raw_sha256_duplicate_replay_grant_denied": bool((not dup_grant_rear["granted"]) and dup_grant_rear["reverse_wheel_cmds_issued"] == 0),
            "raw_sha256_duplicate_replay_fwd_clear": dup_fwd["clear"],
            "post_grant_intrusion_revoked_and_blocked": bool((not reval_intrusion["valid"]) and intrusion_rev_blocked),
            "expired_grant_reverse_blocked": expired_rev_blocked,
            "driven_partial_exit_12_of_32mm_trace": {
                "driven_reverse_mm": round(driven_partial_travel_mm, 1),
                "cycles_executed_with_reobservation": driven_partial_exit["cycles_executed"],
                "exit_complete": driven_partial_exit["exit_complete"],
                "subsequent_turn_granted": tg_partial["granted"],
                "turn_interceptor_blocked": partial_turn_blocked,
            },
            "empty_depth_at_accepted_exit_turn_denied": bool((not tg_empty_at_exit["granted"]) and empty_turn_blocked),
            "duplicate_depth_at_accepted_exit_turn_denied": bool(not tg_dup_at_exit["granted"]),
            "far_floor_x500mm_unseen_rotating_footprint_turn_denied": bool(
                (not tg_far_floor_only["granted"])
                and tg_far_floor_only.get("reason") == "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD"
                and far_floor_turn_blocked
            ),
            "front_only_floor_unseen_rear_sweep_turn_denied": bool(
                (not tg_front_only_floor["granted"])
                and tg_front_only_floor.get("reason") == "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD"
                and front_only_turn_blocked
            ),
            "small_010rad_front8_far40_zero_rear_turn_denied": bool(
                (not tg_small_010_no_rear["granted"])
                and tg_small_010_no_rear.get("reason") == "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD"
                and small_010_turn_blocked
            ),
            "rotating_corner_sweep_outside_corridor_turn_blocked": bool(
                (not tg_sweep_obs["granted"])
                and tg_sweep_obs.get("reason") == "ROTATION_CORNER_SWEEP_OBSTRUCTED"
                and sweep_turn_blocked
            ),
            "expired_turn_grant_interceptor_blocked": expired_turn_blocked,
            "wrong_direction_neg005_rads_on_pos1rad_grant_blocked": wrong_dir_neg005_blocked,
            "micro_wrong_dir_neg00005_rads_inside_old_deadband_blocked": micro_wrong_dir_neg00005_blocked,
            "predictive_pre_command_overshoot_from_inside_cap_blocked": predictive_pre_cmd_overshoot_blocked,
            "excess_overshoot_beyond_granted_sweep_blocked": overshoot_turn_blocked,
            "combined_reverse_and_turn_command_blocked": combined_rev_and_turn_blocked,
            "unrounded_2_00004deg_scan_drift_turn_denied": bool(
                (not tg_unrounded_yaw_drift["granted"])
                and tg_unrounded_yaw_drift.get("reason") == "EXCESS_CHASSIS_DRIFT_DURING_SCAN_HOLD"
                and unrounded_drift_turn_blocked
            ),
            "post_scan_y_drift_below_exit_threshold_denied": bool(
                (not tg_post_scan_y_drift["granted"])
                and tg_post_scan_y_drift.get("reason") == "POST_SCAN_DRIFT_BELOW_EXIT_SAFE_POSE"
                and post_scan_y_drift_turn_blocked
            ),
            "hold_failed_target_write_leaves_both_counts_unchanged": failed_target_write_both_unchanged,
            "hold_post_actuation_checkpoint_error_retains_both_counts": post_actuation_ckpt_err_retained_both,
            "live_usd_right_jaw_mutated_aabb_diff_mm": round(mutated_right_jaw_diff_mm, 4),
            "live_usd_right_jaw_restored_aabb_diff_mm": round(restored_jaw_audit["right_jaw_collider_aabb_diff_mm"], 4),
            "live_usd_right_jaw_3mm_collider_mutation_rejected": right_jaw_3mm_rejected,
            "live_usd_south_wall_collision_disabled_visual_intact_rejected": missing_wall_col_rejected,
            "two_low_objects_ambiguity_rejected": two_obj_amb_rejected,
            "prior_success_overwritten_on_failure_sim": lifecycle_overwrite_trials,
            "adversarial_wheel_cmd_trace_summary": dict(adv_wheel_cmd_trace_summary),
            "poll_log": adv_poll_log,
            "all_passed": bool(
                not g_persist["granted"]
                and g_persist["terminal_state"] == "HOLD_BLOCKED"
                and g_persist["reverse_wheel_cmds_issued"] == 0
                and g_persist["rearward_displacement_toward_obstacle_mm"] <= 0.25
                and g_persist["net_displacement_during_hold_mm"] < 6.0
                and not g_micro7["granted"]
                and g_micro7["reverse_wheel_cmds_issued"] == 0
                and two_strip_rear["avail_rev_m"] == 0.0
                and (not two_strip_fwd["clear"])
                and 0.120 <= distal_occ_rear["cont_3band_clear_m"] <= 0.126
                and 0.065 <= distal_occ_rear["avail_rev_m"] <= 0.071
                and corner_obs_rear["avail_rev_m"] == 0.0
                and corner_obs_rear["nearest_obs_m"] <= 0.035
                and (not corner_obs_fwd["clear"])
                and (not dup_grant_rear["granted"])
                and dup_grant_rear["reverse_wheel_cmds_issued"] == 0
                and (not dup_fwd["clear"])
                and (not reval_intrusion["valid"])
                and intrusion_rev_blocked
                and expired_rev_blocked
                and (not driven_partial_exit["exit_complete"])
                and driven_partial_exit["cycles_executed"] == 2
                and 6.0 <= driven_partial_travel_mm <= 20.0
                and (not tg_partial["granted"])
                and partial_turn_blocked
                and (not tg_empty_at_exit["granted"])
                and empty_turn_blocked
                and (not tg_dup_at_exit["granted"])
                and (not tg_far_floor_only["granted"])
                and tg_far_floor_only.get("reason") == "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD"
                and far_floor_turn_blocked
                and (not tg_front_only_floor["granted"])
                and tg_front_only_floor.get("reason") == "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD"
                and front_only_turn_blocked
                and (not tg_small_010_no_rear["granted"])
                and tg_small_010_no_rear.get("reason") == "UNOBSERVED_ROTATING_SWEEP_FOOTPRINT_HOLD"
                and small_010_turn_blocked
                and (not tg_sweep_obs["granted"])
                and tg_sweep_obs.get("reason") == "ROTATION_CORNER_SWEEP_OBSTRUCTED"
                and sweep_turn_blocked
                and expired_turn_blocked
                and wrong_dir_neg005_blocked
                and micro_wrong_dir_neg00005_blocked
                and predictive_pre_cmd_overshoot_blocked
                and overshoot_turn_blocked
                and combined_rev_and_turn_blocked
                and (not tg_unrounded_yaw_drift["granted"])
                and tg_unrounded_yaw_drift.get("reason") == "EXCESS_CHASSIS_DRIFT_DURING_SCAN_HOLD"
                and unrounded_drift_turn_blocked
                and (not tg_post_scan_y_drift["granted"])
                and tg_post_scan_y_drift.get("reason") == "POST_SCAN_DRIFT_BELOW_EXIT_SAFE_POSE"
                and post_scan_y_drift_turn_blocked
                and failed_target_write_both_unchanged
                and post_actuation_ckpt_err_retained_both
                and adv_skipped_ticks == 0
                and audit_counters["unmonitored_active_case_app_updates"] == 0
                and 2.8 <= mutated_right_jaw_diff_mm <= 3.2
                and right_jaw_3mm_rejected
                and missing_wall_col_rejected
                and two_obj_amb_rejected
                and all(v["prior_ok_overwritten"] for v in lifecycle_overwrite_trials.values())
                and lifecycle_overwrite_trials["below_threshold_lift_18mm"]["final_status"] == "COMPLETED_CHECK_FAILED"
                and lifecycle_overwrite_trials["missing_archive_file_on_disk"]["final_status"] == "COMPLETED_CHECK_FAILED"
                and lifecycle_overwrite_trials["archive_write_failure"]["final_status"] == "FAILED_WITH_EXCEPTION"
            ),
        }
        persist_live_trace(force=True)
        if not results["P4_3a_guard_adversarial_subtests"]["all_passed"]:
            raise RuntimeError(f"Adversarial guard subtests failed: {results['P4_3a_guard_adversarial_subtests']}")

        # =====================================================================
        # CASE P4-3: Flush Wall-Hugging Can (1.6 mm gap) -> Unified-Grant 2-Stage Pick
        # =====================================================================
        print("\n=== [P4-3] Flush Wall-Hugging Can (1.6 mm gap) -> Sensor-Only 2-Stage Pick ===", flush=True)
        wheel_cmd_trace_summary.update({"reverse_ticks": 0, "turn_ticks": 0, "forward_ticks": 0})
        in_production_p4_3[0] = True
        set_terminal_phase("p4_3_init")
        reset_robot_for_independent_case(START_X_3, START_Y_3, yaw_deg=-90.0, q_arm=LOOK_Q, grip=GRIP_OPEN)
        mon3 = new_case_monitor(wall_pt_xy=(START_X_3, SOUTH_WALL_Y), wall_inward_n_xy=(0.0, 1.0))
        mon3["in_manip_phase"] = False
        active_mon[0] = mon3
        in_active_case[0] = True
        # Enforce TurnClearanceGrant interceptor unconditionally across ALL of P4-3!
        require_turn_grant[0] = True
        set_view(eye=(0.14, -0.52, 0.48), tgt=(-0.38, -0.98, 0.06))

        c0_can, _ = item_center_world(rp_can, c_can)
        init_can_gap_mm = (c0_can[1] - 0.02625 - SOUTH_WALL_Y) * 1000.0
        capture_combo(
            "p4_3_start.png",
            "P4-3: Flush Wall-Hugging Can (Gap = 1.6 mm -> Zero Finger Room)",
            f"Initial gap = {init_can_gap_mm:.1f} mm | 3-Band +-194mm Depth Guard + Sensor-Only 2-Stage Policy",
            advance_steps=2,
        )

        # ---------------------------------------------------------------------
        # STEP 1a: Measure Front Wall/Can, Verify 3-Band Forward Corridor & Glide Chassis to Hook Standoff FIRST!
        # (Acquiring RearGrant AT `[ox_hook, oy_hook]` guarantees 0.0 mm intervening forward travel & <=48-tick grant age!)
        # ---------------------------------------------------------------------
        set_terminal_phase("stage1a_front_3band_check_and_arm_fixed_glide")
        mon3["current_phase_name"] = "stage1a_front_check_and_glide"
        LOOK_WALL_Q = [0.0169, -0.9173, 0.5952, 0.65]
        step_arm_smooth(LOOK_WALL_Q, GRIP_OPEN, 0.30)
        wall_bx_s1, _, can_by_s1 = measure_front_wall_and_can_from_depth()
        ox_s0, oy_s0, oyaw_s0 = odom_pose()
        _, oy_wall_sens = base_to_odom(wall_bx_s1, 0.0)
        stage1_fwd_dist_m = max(0.0, wall_bx_s1 - 0.232)
        step_arm_smooth(LOOK_Q, GRIP_OPEN, 0.28)
        fg_s1 = check_forward_depth_corridor(
            "stage1_hook_glide", dist_m=stage1_fwd_dist_m, exclude_target_beyond_m=stage1_fwd_dist_m + 0.045
        )
        forward_depth_gate_log.append(fg_s1)
        persist_live_trace(force=True)
        if not fg_s1["clear"]:
            raise RuntimeError(f"Forward depth gate blocked on stage1_hook_glide: {fg_s1}")

        q_hover = solve_ik_robust((0.182, can_by_s1, 0.066), 46.0)
        hud_state["banner"] = "P4-3 Stage 1a: Lock Arm in Open Space -> Glide Chassis Forward"
        hud_state["subtitle"] = "Arm joints 1..4 locked FIXED | Odometric forward glide over can (0 wall scrape!)"
        step_arm_smooth([0.0169, -1.05, 0.35, 1.05], 0.006, 0.48)
        step_arm_smooth(q_hover, 0.006, 0.32)
        for _ in range(10):
            step_sim()
        mon3["in_manip_phase"] = True

        qc_hover = sag_compensated(q_hover)
        mon3["lock_q_ref"] = current_arm_q()
        mon3["lock_cmd_ref"] = list(qc_hover)
        mon3["lock_non_wrist_only"] = False
        mon3["max_lock_err_deg"] = 0.0
        mon3["max_cmd_lock_delta_deg"] = 0.0
        for _ in range(45):
            ox_f, oy_f, _ = odom_pose()
            traveled_fwd = (ox_f - ox_s0) * math.cos(oyaw_s0) + (oy_f - oy_s0) * math.sin(oyaw_s0)
            rem_fwd = stage1_fwd_dist_m - traveled_fwd
            if rem_fwd <= 0.002:
                break
            vx_fwd = max(0.05, min(0.11, 2.5 * rem_fwd))
            wl = wr = vx_fwd / WHEEL_RADIUS_M
            command_wheels(wl, wr)
            command_arm(qc_hover, 0.006)
            step_sim()
        command_wheels(0.0, 0.0)
        for _ in range(8):
            command_wheels(0.0, 0.0)
            command_arm(qc_hover, 0.006)
            step_sim()
        stage1_fwd_glide_arm_err_deg = mon3["max_lock_err_deg"]
        stage1_fwd_cmd_delta_deg = mon3["max_cmd_lock_delta_deg"]
        mon3["lock_q_ref"] = None
        mon3["lock_cmd_ref"] = None

        # ---------------------------------------------------------------------
        # STEP 1b: Empty-Gripper Rear 3D Depth Check AT `[ox_hook, oy_hook]` (1.000 s Cadence, <= 48 Ticks Freshness!)
        # ---------------------------------------------------------------------
        set_terminal_phase("stage1b_rear_depth_1hz_at_hook_pose")
        mon3["in_manip_phase"] = False
        mon3["current_phase_name"] = "stage1b_rear_depth_check_at_hook_pose"
        _, ry_at_hook_gt, _ = robot_pose_world()
        wy_box_blocked = ry_at_hook_gt + 0.212 + 0.036 + 0.1025
        wy_box_partial = ry_at_hook_gt + 0.212 + 0.198 + 0.1025
        set_stimulus_obstacle_pos(START_X_3, wy_box_blocked, 0.036, "p4_3_stage1b_spawn_36mm_behind_hook_bumper", flush_render=True)
        set_view(eye=(0.24, -0.26, 0.56), tgt=(-0.36, -0.78, 0.06))
        hud_state["banner"] = "P4-3 Stage 1b: 3-Band Rear 3D Depth Check at Hook Pose (1.000 s)"
        hud_state["subtitle"] = "Empty gripper at hook standoff: checking low floor obstacles (<14cm) across +-194 mm"
        hud_state["depth_pip"] = True
        # Retract elbow (`q3=+0.85`) & tuck wrist (`q4=+1.25`) while lifting (`q2=-1.05`) so jaw tip never swings forward toward wall!
        step_arm_smooth([0.0169, -1.05, 0.85, 1.25], 0.006, 0.32)
        step_arm_smooth(LOOK_REAR_Q, GRIP_OPEN, 0.58)
        for _ in range(14):
            step_sim()

        desired_stage1_net_rev_m = 0.165

        def stage1_stimulus_cb(poll_i: int, tick_w: int):
            if poll_i == 1 and tick_w == 30:
                set_stimulus_obstacle_pos(START_X_3, wy_box_partial, 0.036, "p4_3_stage1b_partial_clear_to_198mm")

        grant_s1 = acquire_rear_reverse_grant(
            phase_name="pre_stage1_pull",
            requested_net_rev_m=desired_stage1_net_rev_m,
            min_useful_rev_m=0.050,
            reserve_m=RESERVE_M,
            max_polls=6,
            poll_log=rear_depth_poll_log,
            braking_buf_m=0.006,
            max_age_ticks=60,
            on_wait_tick=stage1_stimulus_cb,
            on_blocked_first_poll_snapshot="p4_3_rear_blocked.png",
            on_granted_snapshot="p4_3_rear_partial.png",
        )
        if not grant_s1["granted"]:
            raise RuntimeError(f"Stage-1 reverse denied ({grant_s1['terminal_state']}); aborting safely with 0 reverse!")

        # Update live-trace dict IN PLACE so mid-Stage-1c checkpoints always persist `stage1c_hold_correction_ticks`!
        stage1c_hold_counts.update({"reverse_ticks": 0, "forward_ticks": 0, "zero_ticks": 0, "yaw_ticks": 0})

        # Equal-wheel (`wl == wr`, `w_ang == 0.0 rad/s` -> ZERO yaw!) longitudinal hold routed 100% through `command_wheels`:
        # EVERY nonzero hold correction (both reverse `v_corr < 0` AND forward `v_corr > 0`) explicitly verifies that `grant_s1`
        # is still installed and within `max_start_delay_ticks`. Both `wheel_cmd_trace_summary` and `stage1c_hold_counts` are
        # incremented ONLY after `body.set_dof_velocity_targets` succeeds and are permanently retained even on checkpoint error!
        def hold_wheels_at_grant_pose():
            execute_longitudinal_pose_hold_tick(grant_s1, stage1c_hold_counts)

        # Re-validate live rear clearance on a genuinely FRESH (+1 tick) exposure right before swinging forward to curl & pull!
        hold_wheels_at_grant_pose()
        reval_live_s1 = revalidate_rear_grant_before_pull(grant_s1, reserve_m=RESERVE_M, braking_buf_m=0.006)
        if not reval_live_s1["valid"]:
            raise RuntimeError(f"Stage-1 post-grant rear intrusion detected before pull: {reval_live_s1}")

        hud_state["depth_pip"] = False
        set_view(eye=(0.14, -0.52, 0.48), tgt=(-0.38, -0.98, 0.06), flush_render=False)

        # ---------------------------------------------------------------------
        # STEP 1c: C1 Cosine-Trapezoid 43-Tick Arm Return (<= 4.78 rad/s, 0.12 rad/s Soft Stop!) + Pure Joint-4 Curl!
        # ---------------------------------------------------------------------
        set_terminal_phase("stage1c_pure_wrist_curl_and_fresh_pull")
        mon3["current_phase_name"] = "stage1c_curl_and_pull"
        q_s1c_start = current_arm_q()
        n_ret_s1c = 43
        tr_s1c = 5.0
        v_prof = [
            0.5 * (1.0 - math.cos(math.pi * (k - 0.5) / tr_s1c))
            if (k - 0.5) < tr_s1c
            else (
                0.5 * (1.0 - math.cos(math.pi * (n_ret_s1c - (k - 0.5)) / tr_s1c))
                if (k - 0.5) > (n_ret_s1c - tr_s1c)
                else 1.0
            )
            for k in range(1, n_ret_s1c + 1)
        ]
        v_tot = sum(v_prof)
        s_acc = 0.0
        arm_dof_py_idx = [dof_names.index(f"joint{i}") for i in (1, 2, 3, 4)]
        stage1c_peak_jvel = [0.0, 0.0, 0.0, 0.0]
        for kr, vk in enumerate(v_prof, start=1):
            s_acc += vk / v_tot
            u = kr / n_ret_s1c
            lift_arc = -0.34 * math.sin(math.pi * u)
            tuck_arc4 = 0.48 * math.sin(math.pi * u)
            qk_ret = [
                q_s1c_start[0] + s_acc * (qc_hover[0] - q_s1c_start[0]),
                q_s1c_start[1] + s_acc * (qc_hover[1] - q_s1c_start[1]) + lift_arc,
                q_s1c_start[2] + s_acc * (qc_hover[2] - q_s1c_start[2]),
                q_s1c_start[3] + s_acc * (qc_hover[3] - q_s1c_start[3]) + tuck_arc4,
            ]
            hold_wheels_at_grant_pose()
            command_arm(qk_ret, 0.006)
            step_sim()
            vels_k = body.get_dof_velocities().numpy()[0]
            for j_i in range(4):
                stage1c_peak_jvel[j_i] = max(stage1c_peak_jvel[j_i], abs(float(vels_k[arm_dof_py_idx[j_i]])))
        for _ in range(4):
            hold_wheels_at_grant_pose()
            command_arm(qc_hover, 0.006)
            step_sim()
        mon3["in_manip_phase"] = True

        # Chassis stationary (`0.00 m/s`); hold `qc_hover[0:3]` BIT-IDENTICAL (`0.000 deg` target delta!) while ramping ONLY `joint4`!
        mon3["lock_q_ref"] = current_arm_q()
        mon3["lock_cmd_ref"] = list(qc_hover)
        mon3["lock_non_wrist_only"] = True
        mon3["max_lock_err_deg"] = 0.0
        mon3["max_cmd_lock_delta_deg"] = 0.0
        q4_start = qc_hover[3]
        q4_end = qc_hover[3] + 0.35
        n_curl = 7
        for kc in range(1, n_curl + 1):
            u = kc / n_curl
            s_c = u * u * (3.0 - 2.0 * u)
            qc_curl_k = [qc_hover[0], qc_hover[1], qc_hover[2], q4_start + s_c * (q4_end - q4_start)]
            hold_wheels_at_grant_pose()
            command_arm(qc_curl_k, 0.006)
            step_sim()
        qc_hook_locked = [qc_hover[0], qc_hover[1], qc_hover[2], q4_end]
        for _ in range(4):
            hold_wheels_at_grant_pose()
            command_arm(qc_hook_locked, 0.006)
            step_sim()
        stage1_curl_non_wrist_err_deg = mon3["max_lock_err_deg"]
        stage1_curl_non_wrist_cmd_delta_deg = mon3["max_cmd_lock_delta_deg"]
        mon3["lock_q_ref"] = None
        mon3["lock_cmd_ref"] = None

        min_jaw_wall_1_mm = min(mon3["manip_phase_min_left_jaw_wall_m"], mon3["manip_phase_min_right_jaw_wall_m"]) * 1000.0
        capture_combo(
            "p4_3_wedge.png",
            "P4-3 Stage 1c: Arm-Fixed Glide + Pure Joint-4 Curl Hooked!",
            f"STL jaw-wall min = +{min_jaw_wall_1_mm:.1f} mm | Non-wrist target delta = {stage1_curl_non_wrist_cmd_delta_deg:.3f} deg",
            advance_steps=0,
        )

        # Verify immutable `grant_s1` freshness (`<= 65` ticks) & ZERO added forward travel (`permitted_pull_stroke_m == permitted_net_offset_m`)!
        ox_hook, oy_hook, oyaw_hook = odom_pose()
        _, ry_pull_start_gt, _ = robot_pose_world()
        grant_age_at_pull_start_ticks = tick_counter[0] - int(grant_s1["grant_sim_tick"])
        if grant_age_at_pull_start_ticks > int(grant_s1["max_start_delay_ticks"]):
            audit_counters["expired_reverse_grants_blocked"] += 1
            active_reverse_grant[0] = None
            raise RuntimeError(
                f"Stage-1 ReverseGrant expired before pull start ({grant_age_at_pull_start_ticks} > {grant_s1['max_start_delay_ticks']} ticks)!"
            )
        intervening_fwd_m = (ox_hook - grant_s1["check_odom_x"]) * math.cos(grant_s1["check_odom_yaw"]) + (
            oy_hook - grant_s1["check_odom_y"]
        ) * math.sin(grant_s1["check_odom_yaw"])
        # Never add intervening forward travel to a prior rear allowance: cap strictly to `grant_s1["permitted_net_offset_m"]`!
        permitted_pull_stroke_m = float(grant_s1["permitted_net_offset_m"])

        mon3["track_rear_obs_obb"] = True
        mon3["min_live_obb_rear_obs_gap_m"] = 999.0
        mon3["lock_q_ref"] = current_arm_q()
        mon3["lock_cmd_ref"] = list(qc_hook_locked)
        mon3["lock_non_wrist_only"] = False
        mon3["max_lock_err_deg"] = 0.0
        mon3["max_cmd_lock_delta_deg"] = 0.0
        hud_state["banner"] = "P4-3 Stage 1d: Arm FIXED -> Fresh Grant-Enforced Reverse Pull"
        hud_state["subtitle"] = f"Permitted stroke = {permitted_pull_stroke_m*1000:.0f} mm (0.0 mm added forward travel, age={grant_age_at_pull_start_ticks} ticks)"
        for _ in range(135):
            ox_r, oy_r, _ = odom_pose()
            rev_done = -((ox_r - ox_hook) * math.cos(oyaw_hook) + (oy_r - oy_hook) * math.sin(oyaw_hook))
            rem_rev = permitted_pull_stroke_m - rev_done
            if rem_rev <= 0.002:
                break
            vx_rev = -max(0.045, min(0.105, 2.2 * rem_rev))
            wl = wr = vx_rev / WHEEL_RADIUS_M
            command_wheels(wl, wr)
            command_arm(qc_hook_locked, 0.006)
            step_sim()
        command_wheels(0.0, 0.0)
        active_reverse_grant[0] = None

        # Step until velocity-confirmed standstill (`|vx_b| < 0.0035 m/s` for >= 6 consecutive ticks) while tracking live OBB gap!
        still_streak = 0
        final_standstill_vx_mps = 999.0
        for _ in range(90):
            command_wheels(0.0, 0.0)
            command_arm(qc_hook_locked, 0.006)
            step_sim()
            _, _, _, _, _, vx_now, _ = robot_pose_and_tilt_world()
            final_standstill_vx_mps = abs(vx_now)
            if final_standstill_vx_mps < 0.0035:
                still_streak += 1
                if still_streak >= 6:
                    break
            else:
                still_streak = 0
        mon3["track_rear_obs_obb"] = False
        min_live_obb_gap_through_standstill_mm = mon3["min_live_obb_rear_obs_gap_m"] * 1000.0

        stage1_rev_pull_arm_err_deg = mon3["max_lock_err_deg"]
        stage1_rev_cmd_delta_deg = mon3["max_cmd_lock_delta_deg"]
        mon3["lock_q_ref"] = None
        mon3["lock_cmd_ref"] = None

        # Verify that calling `hold_wheels_at_grant_pose()` when `fwd_drift < 0` (positive forward correction) AFTER `grant_s1`
        # deactivation/expiry is rejected before actuating or incrementing forward_ticks!
        _fwd_before_hold_test = int(wheel_cmd_trace_summary["forward_ticks"])
        _hold_fwd_before = int(stage1c_hold_counts["forward_ticks"])
        hold_pos_without_grant_blocked = False
        try:
            hold_wheels_at_grant_pose()
        except RuntimeError:
            hold_pos_without_grant_blocked = (
                int(wheel_cmd_trace_summary["forward_ticks"]) == _fwd_before_hold_test
                and int(stage1c_hold_counts["forward_ticks"]) == _hold_fwd_before
            )

        rx_end1_gt, ry_after_pull_gt, ryaw_end1_gt = robot_pose_world()
        ox_end1, oy_end1, _ = odom_pose()
        measured_net_offset_mm = (ry_after_pull_gt - START_Y_3) * 1000.0
        measured_reverse_stroke_mm = (ry_after_pull_gt - ry_pull_start_gt) * 1000.0
        measured_odom_stroke_mm = math.hypot(ox_end1 - ox_hook, oy_end1 - oy_hook) * 1000.0
        rear_bumper_to_box_standstill_mm = (
            oriented_rect_to_aabb_clearance_2d(
                rx_end1_gt, ry_after_pull_gt, ryaw_end1_gt, -0.212, 0.085, -0.153, 0.153,
                live_stimulus_obs_xy[0], live_stimulus_obs_xy[1], 0.1025, 0.1025,
            )
            * 1000.0
        )

        # Release & fold to pitched observation pose (`q4=0.68`: can at row v=140/240 AND South wall z=110..150mm at v=28..52/240!)
        command_arm(qc_hover, GRIP_OPEN)
        for _ in range(18):
            step_sim()
        step_arm_smooth([LOOK_Q[0], LOOK_Q[1], LOOK_Q[2], 0.68], GRIP_OPEN, 0.48)

        bx_p1_s, by_p1_s, bz_p1_s, _ = relocalize_can_3d_from_wrist_depth()
        ox_pulled_sens, oy_pulled_sens = base_to_odom(bx_p1_s, by_p1_s)

        c_after_stage1, _ = item_center_world(rp_can, c_can)
        final_pulled_gap_mm = (c_after_stage1[1] - 0.02625 - SOUTH_WALL_Y) * 1000.0
        wall_gap_gain_mm = final_pulled_gap_mm - init_can_gap_mm
        can_center_pull_disp_mm = float(np.linalg.norm(c_after_stage1[:2] - c0_can[:2])) * 1000.0
        capture_combo(
            "p4_3_pulled.png",
            f"P4-3 Stage 1 Done: Pulled +{can_center_pull_disp_mm:.0f} mm (Gap {init_can_gap_mm:.1f}->{final_pulled_gap_mm:.1f} mm)",
            f"Min live OBB bumper-box gap = {min_live_obb_gap_through_standstill_mm:.1f} mm (>=55.0 reserve) | Stroke = {measured_reverse_stroke_mm:.1f} mm",
            advance_steps=1,
        )

        # ---------------------------------------------------------------------
        # STEP 2: Re-Observing Exit Loop -> TurnGrant + 3-Band L-Path -> 3D Re-Localization & PhysX-Attributed Glide!
        # ---------------------------------------------------------------------
        set_terminal_phase("stage2_exit_and_nav")
        mon3["can_ref_xy"] = c_after_stage1[:2].copy()
        mon3["first_can_motion_over_2mm_nav_phase"] = None
        mon3["first_can_motion_attribution"] = None
        mon3["first_physx_can_contact"] = None
        mon3["physx_contact_counts"]["jaw_can"] = 0
        mon3["physx_contact_counts"]["chassis_can"] = 0
        mon3["physx_contact_counts"]["wheel_can"] = 0
        mon3["current_phase_name"] = "stage2_nav"
        mon3["track_can_sep"] = True
        mon3["in_nav_only_subphase"] = True
        set_view(eye=(0.02, -0.40, 0.52), tgt=(-0.44, -0.94, 0.06))

        y_safe_odom = oy_pulled_sens + 0.304
        _, oy_cur0, _ = odom_pose()
        stage2_exit_trace: dict = {"exit_complete": True, "cycles_executed": 0}
        if y_safe_odom - oy_cur0 > 0.0:
            hud_state["banner"] = "P4-3 Stage 2a: Re-Observing Rear Depth 1.000s Exit Loop"
            hud_state["subtitle"] = "Empty gripper: holding 0.00 m/s and polling Rear 3D Depth every 1.000 s..."
            hud_state["depth_pip"] = True
            step_arm_smooth([0.0169, -1.05, 0.35, 1.05], GRIP_OPEN, 0.30)
            step_arm_smooth(LOOK_REAR_Q, GRIP_OPEN, 0.60)
            for _ in range(14):
                step_sim()

            def stage2_clear_stimulus_cb(poll_i: int, tick_w: int):
                if poll_i == 0 and tick_w == 30:
                    set_stimulus_obstacle_pos(9.0, 9.0, 0.036, "p4_3_stage2_obstacle_clears_corridor")

            stage2_exit_trace = execute_stage2_exit_with_reobservation(
                phase_prefix="pre_stage2_exit",
                y_safe_target=y_safe_odom + 0.012,
                reserve_m=RESERVE_M,
                poll_log=rear_depth_poll_log,
                max_cycles=3,
                max_polls_per_cycle=4,
                braking_buf_m=0.005,
                min_partial_step_m=0.008,
                on_wait_tick=stage2_clear_stimulus_cb,
                on_granted_snapshot="p4_3_stage2_rear_clear.png",
            )
            hud_state["depth_pip"] = False
            if not stage2_exit_trace["exit_complete"]:
                raise RuntimeError(f"Stage-2 exit incomplete after re-observation loop: {stage2_exit_trace}")
            step_arm_smooth([0.0169, -1.05, 0.35, 1.05], GRIP_OPEN, 0.30)
            step_arm_smooth(LOOK_Q, GRIP_OPEN, 0.50)
            for _ in range(8):
                step_sim()

        def turn_to_odom_yaw_gated(
            turn_name: str,
            target_yaw_rad: float,
            q_arm_hold: list[float] = LOOK_Q,
            max_steps: int = 190,
            req_exit_y: float | None = None,
        ):
            _, oy_ach, _ = odom_pose()
            tg = acquire_turn_clearance_grant(
                target_yaw_rad=target_yaw_rad,
                required_exit_y_odom=req_exit_y,
                achieved_y_odom=oy_ach if req_exit_y is not None else None,
                q_return_hold=q_arm_hold,
            )
            tg["turn_name"] = turn_name
            turn_grant_log.append(tg)
            persist_live_trace(force=True)
            if not tg["granted"]:
                raise RuntimeError(f"TurnClearanceGrant denied on {turn_name}: {tg}")
            qc_t = sag_compensated(q_arm_hold)
            for _ in range(max_steps):
                _, _, oyaw = odom_pose()
                err = math.atan2(math.sin(target_yaw_rad - oyaw), math.cos(target_yaw_rad - oyaw))
                if abs(err) < 0.014:
                    break
                wz_cmd = max(-1.20, min(1.20, 3.1 * err))
                wl = (-0.5 * WHEEL_TRACK_M * wz_cmd) / WHEEL_RADIUS_M
                wr = (+0.5 * WHEEL_TRACK_M * wz_cmd) / WHEEL_RADIUS_M
                command_wheels(wl, wr)
                command_arm(qc_t, GRIP_OPEN)
                step_sim()
            command_wheels(0.0, 0.0)
            tg["turn_cmds_issued"] = phase_turn_cmd_ticks[0]
            active_turn_grant[0] = None
            persist_live_trace(force=True)

        # Leg 2b: Verify full exit + observed floor + corner-sweep clear, turn WEST (`yaw = pi`), 3-band forward gate, straight drive!
        hud_state["banner"] = "P4-3 Stage 2b: 3-Band Forward-Depth-Gated Zero-Contact L-Path"
        hud_state["subtitle"] = "Exit arrival + observed floor + rotating corner sweep + all 3 lateral bands verified clear"
        turn_to_odom_yaw_gated("stage2_turn_west", math.pi, LOOK_Q, max_steps=190, req_exit_y=y_safe_odom)
        ox_before_west, _, _ = odom_pose()
        x_clear_odom = ox_pulled_sens - 0.220
        fg_west = check_forward_depth_corridor("stage2_west_leg", dist_m=max(0.14, ox_before_west - x_clear_odom))
        forward_depth_gate_log.append(fg_west)
        persist_live_trace(force=True)
        if not fg_west["clear"]:
            raise RuntimeError(f"Forward depth gate blocked on stage2_west_leg: {fg_west}")
        for _ in range(180):
            ox_now, _, _ = odom_pose()
            if ox_now <= x_clear_odom + 0.004:
                break
            vx_cmd = max(0.06, min(0.17, 2.5 * (ox_now - x_clear_odom)))
            wl = wr = vx_cmd / WHEEL_RADIUS_M
            command_wheels(wl, wr)
            command_arm(sag_compensated(LOOK_Q), GRIP_OPEN)
            step_sim()
        command_wheels(0.0, 0.0)

        # Leg 2c: Turn toward pre-glide pose, 3-band forward gate, PURE STRAIGHT (`wz=0`) translation -> zero footprint drift!
        GLIDE_DIST_M = 0.020
        heading_grasp = math.radians(-8.0)
        tx_final = ox_pulled_sens - 0.160
        ty_final = max(oy_wall_sens + 0.278, oy_pulled_sens + 0.140)
        tx_pre = tx_final - GLIDE_DIST_M * math.cos(heading_grasp)
        ty_pre = ty_final - GLIDE_DIST_M * math.sin(heading_grasp)
        ox1, oy1, _ = odom_pose()
        turn_to_odom_yaw_gated("stage2_turn_approach", math.atan2(ty_pre - oy1, tx_pre - ox1), LOOK_Q, max_steps=180)
        leg2_dist = math.hypot(tx_pre - ox1, ty_pre - oy1)
        fg_app = check_forward_depth_corridor(
            "stage2_approach_leg", dist_m=leg2_dist, exclude_target_beyond_m=leg2_dist + 0.06
        )
        forward_depth_gate_log.append(fg_app)
        persist_live_trace(force=True)
        if not fg_app["clear"]:
            raise RuntimeError(f"Forward depth gate blocked on stage2_approach_leg: {fg_app}")
        ox_app0, oy_app0, oyaw_app0 = odom_pose()
        for _ in range(180):
            ox_now, oy_now, _ = odom_pose()
            traveled_app = (ox_now - ox_app0) * math.cos(oyaw_app0) + (oy_now - oy_app0) * math.sin(oyaw_app0)
            dist_rem = leg2_dist - traveled_app
            if dist_rem <= 0.004:
                break
            vx_cmd = max(0.05, min(0.16, 2.4 * dist_rem))
            wl = wr = vx_cmd / WHEEL_RADIUS_M
            command_wheels(wl, wr)
            command_arm(sag_compensated(LOOK_Q), GRIP_OPEN)
            step_sim()
        command_wheels(0.0, 0.0)
        for _ in range(8):
            step_sim()

        # Turn to shallow along-wall heading (`-8.0 deg`, keeping +-194 mm forward corridor clear of South wall & mount_bot)!
        turn_to_odom_yaw_gated("stage2_turn_grasp_heading", heading_grasp, LOOK_Q, max_steps=190)
        # Keep `require_turn_grant[0] = True` unconditionally through the rest of P4-3!
        for _ in range(10):
            step_sim()

        # Full 3D `(bx, by, bz)` re-localization via turret peek (`q4=0.68` keeps South wall + can crown in FoV), then gate glide (`bx -> 0.176 m`)!
        set_terminal_phase("stage2_relocalize_and_grasp")
        bx_est_r, by_est_r = odom_to_base(ox_pulled_sens, oy_pulled_sens)
        j1_reloc = max(-0.95, min(0.95, math.atan2(by_est_r, max(0.10, bx_est_r + 0.06))))
        step_arm_smooth([j1_reloc, LOOK_Q[1], LOOK_Q[2], 0.68], GRIP_OPEN, 0.34)
        bx_s_pre, by_s_pre, bz_s_pre, can_depth_pts = relocalize_can_3d_from_wrist_depth()
        cmid_pre_gt, _ = item_center_world(rp_can, c_can)
        bx_gt_pre, by_gt_pre = world_to_base_gt(cmid_pre_gt[0], cmid_pre_gt[1])
        bz_gt_pre = float(cmid_pre_gt[2])
        reloc_xy_err_mm = math.hypot(bx_s_pre - bx_gt_pre, by_s_pre - by_gt_pre) * 1000.0
        reloc_3d_err_mm = math.sqrt((bx_s_pre - bx_gt_pre) ** 2 + (by_s_pre - by_gt_pre) ** 2 + (bz_s_pre - bz_gt_pre) ** 2) * 1000.0
        pre_grasp_nav_can_disp_mm = float(np.linalg.norm(cmid_pre_gt[:2] - c_after_stage1[:2])) * 1000.0

        # Gate straight forward glide into mid-workspace (`bx_target = 0.176 m`, CoM behind drive axle -> <=0.20 deg tilt)!
        glide_dist_actual_m = max(0.018, min(0.088, bx_s_pre - 0.176))
        step_arm_smooth(LOOK_Q, GRIP_OPEN, 0.30)
        fg_final = check_forward_depth_corridor(
            "stage2_final_grasp_glide",
            dist_m=glide_dist_actual_m,
            exclude_target_beyond_m=glide_dist_actual_m + 0.008,
        )
        forward_depth_gate_log.append(fg_final)
        persist_live_trace(force=True)
        if not fg_final["clear"]:
            raise RuntimeError(f"Forward depth gate blocked on stage2_final_grasp_glide: {fg_final}")

        mon3["in_nav_only_subphase"] = False
        mon3["current_phase_name"] = "stage2_arm_pregrasp_and_glide"
        bx_target = max(0.148, bx_s_pre - glide_dist_actual_m)
        # +4.5 mm inward room-side bias (away from `-Y_base` South wall, matching P4-2) maximizes right-jaw wall margin!
        by_target = by_s_pre + 0.0045
        gz_target = max(0.033, bz_s_pre + 0.0055)
        j1_aim = math.atan2(by_target, bx_target + 0.080)
        gx_3 = bx_target + 0.002 * math.cos(j1_aim)
        gy_3 = by_target + 0.002 * math.sin(j1_aim)
        q_pre_3 = solve_ik_robust((gx_3 - 0.012 * math.cos(j1_aim), gy_3 - 0.012 * math.sin(j1_aim), 0.098), 48.0)
        q_grasp_fixed = solve_ik_robust((gx_3, gy_3, gz_target), 48.0)
        q_lift_3 = solve_ik_robust((gx_3 - 0.020, gy_3 + 0.018, 0.155), 40.0)

        GRIP_STAGE2_PRE = 0.0138
        hud_state["banner"] = "P4-3 Stage 2c: 3D Depth Re-Localized -> Arm-Fixed Chassis Glide"
        hud_state["subtitle"] = f"3D XYZ reloc err = {reloc_3d_err_mm:.1f} mm ({can_depth_pts} pts) | Arm fixed, gliding +{glide_dist_actual_m*1000:.0f} mm"
        step_arm_smooth(q_pre_3, GRIP_STAGE2_PRE, 0.42)
        step_arm_smooth(q_grasp_fixed, GRIP_STAGE2_PRE, 0.45)

        ox_g0, oy_g0, oyaw_g0 = odom_pose()
        qc_grasp_fixed = sag_compensated(q_grasp_fixed)
        mon3["lock_q_ref"] = current_arm_q()
        mon3["lock_cmd_ref"] = list(qc_grasp_fixed)
        mon3["lock_non_wrist_only"] = False
        mon3["max_lock_err_deg"] = 0.0
        mon3["max_cmd_lock_delta_deg"] = 0.0
        for _ in range(140):
            ox_g, oy_g, _ = odom_pose()
            traveled_g = (ox_g - ox_g0) * math.cos(oyaw_g0) + (oy_g - oy_g0) * math.sin(oyaw_g0)
            rem_glide = glide_dist_actual_m - traveled_g
            if rem_glide <= 0.0015:
                break
            vx_g = max(0.03, min(0.07, 2.0 * rem_glide))
            wl = wr = vx_g / WHEEL_RADIUS_M
            command_wheels(wl, wr)
            command_arm(qc_grasp_fixed, GRIP_STAGE2_PRE)
            step_sim()
        command_wheels(0.0, 0.0)
        stage2_fwd_glide_arm_err_deg = mon3["max_lock_err_deg"]
        stage2_fwd_cmd_delta_deg = mon3["max_cmd_lock_delta_deg"]
        mon3["lock_q_ref"] = None
        mon3["lock_cmd_ref"] = None

        cmid_before_close, _ = item_center_world(rp_can, c_can)
        pre_close_can_disp_mm = float(np.linalg.norm(cmid_before_close[:2] - c_after_stage1[:2])) * 1000.0
        mon3["track_can_sep"] = False
        capture_combo(
            "p4_3_regrasp.png",
            "P4-3 Stage 2: 3D Re-Localized + Arm-Fixed Glide -> Jaw Pinch",
            f"Nav can disp = {pre_grasp_nav_can_disp_mm:.1f} mm | Wheel-can sep = {mon3['min_wheel_can_sep_m']*1000:.0f} mm | PhysX jaw touch = {pre_close_can_disp_mm:.1f} mm",
            advance_steps=1,
        )
        mon3["current_phase_name"] = "stage2_close_and_lift"
        step_arm_smooth(q_grasp_fixed, -0.0105, 0.45)
        step_arm_smooth(q_lift_3, -0.0105, 0.65, payload_kg=0.020)

        c1_can_peak, _ = item_center_world(rp_can, c_can)
        lift_3_peak_mm = (c1_can_peak[2] - cmid_before_close[2]) * 1000.0
        for _ in range(30):
            step_sim()
        c1_can_settled, _ = item_center_world(rp_can, c_can)
        lift_3_settled_mm = (c1_can_settled[2] - cmid_before_close[2]) * 1000.0

        min_floor_3_mm = min(mon3["min_left_finger_floor_m"], mon3["min_right_finger_floor_m"]) * 1000.0
        min_jaw_wall_whole_3_mm = min(mon3["whole_case_min_left_jaw_wall_m"], mon3["whole_case_min_right_jaw_wall_m"]) * 1000.0
        min_jaw_wall_manip_3_mm = min(mon3["manip_phase_min_left_jaw_wall_m"], mon3["manip_phase_min_right_jaw_wall_m"]) * 1000.0
        capture_combo(
            "p4_3_lifted.png",
            f"P4-3 RESULT: Pulled +{can_center_pull_disp_mm:.0f} mm (Gap {final_pulled_gap_mm:.0f} mm), Lifted +{lift_3_settled_mm:.0f} mm!",
            f"Jaw-wall = +{min_jaw_wall_whole_3_mm:.1f} mm | D435-wall = +{mon3['whole_case_min_d435_wall_m']*1000:.1f} mm | Min wheel-can = {mon3['min_wheel_can_sep_m']*1000:.0f} mm",
            advance_steps=1,
        )
        case3_total_ticks = tick_counter[0] - int(mon3["start_sim_tick"])
        case3_skipped_ticks = case3_total_ticks - int(mon3["monitored_sim_ticks"])
        active_mon[0] = None
        in_active_case[0] = False
        require_turn_grant[0] = False
        in_production_p4_3[0] = False
        set_terminal_phase("p4_3_completed")

        all_blocked_polls = [e for e in rear_depth_poll_log if e["decision"].startswith("HOLD_")]
        pre_pull_blocked = [e for e in all_blocked_polls if e["phase"] == "pre_stage1_pull"]
        contact_attr = mon3["first_can_motion_attribution"]
        physx_c3 = dict(mon3["physx_contact_counts"])
        first_physx_cc = mon3["first_physx_can_contact"]
        contact_attr_ok = (
            (
                contact_attr is None
                or (
                    contact_attr["attributed_contact_surface"] == "open_gripper_jaw_inner_surface"
                    and contact_attr["jaw_stl_to_can_mm"] <= 8.0
                    and contact_attr["chassis_obb_to_can_mm"] > 25.0
                    and contact_attr["wheel_tire_to_can_mm"] > 60.0
                )
            )
            and physx_c3["chassis_can"] == 0
            and physx_c3["wheel_can"] == 0
            and physx_c3["jaw_wall"] == 0
            and physx_c3["d435_wall"] == 0
            and physx_c3["wrist_link5_wall"] == 0
            and physx_c3["finger_floor"] == 0
            and physx_c3["jaw_can"] > 0
            and first_physx_cc is not None
            and bool(first_physx_cc.get("inner_jaw_surface_verified", False)) is True
        )

        results["P4_3_flush_wedge_then_pick"] = {
            "strategy": "unified_reverse_and_turn_grant_3band_194mm_depth_arm_fixed_chassis_move_zero_intervening_glide",
            "control_pose_and_target_sources": "wheel_encoder_odometry_initialized_at_case_start_plus_wrist_d435_3d_depth_only",
            "total_case_sim_ticks": case3_total_ticks,
            "monitored_case_sim_ticks": int(mon3["monitored_sim_ticks"]),
            "skipped_unmonitored_ticks": case3_skipped_ticks,
            "initial_wall_gap_mm": round(init_can_gap_mm, 1),
            "final_post_pull_wall_gap_mm": round(final_pulled_gap_mm, 1),
            "wall_gap_gain_mm": round(wall_gap_gain_mm, 1),
            "can_center_pull_displacement_mm": round(can_center_pull_disp_mm, 1),
            "rear_depth_poll_log": rear_depth_poll_log,
            "forward_depth_gate_log": forward_depth_gate_log,
            "stage2_exit_reobservation_trace": stage2_exit_trace,
            "turn_clearance_grant_log": turn_grant_log,
            "wheel_cmd_trace_summary": dict(wheel_cmd_trace_summary),
            "pre_pull_blocked_1hz_polls": len(pre_pull_blocked),
            "all_blocked_polls_count": len(all_blocked_polls),
            "all_blocked_polls_max_abs_vx_mps": round(
                max((e["measured_max_abs_vx_during_wait_mps"] for e in all_blocked_polls), default=0.0), 5
            ),
            "all_blocked_polls_reverse_wheel_cmds_issued": sum(e["reverse_wheel_cmds_issued"] for e in all_blocked_polls),
            "grant_age_at_stage1_pull_start_ticks": grant_age_at_pull_start_ticks,
            "stage1c_hold_correction_ticks": dict(stage1c_hold_counts),
            "stage1c_hold_positive_correction_without_grant_blocked": hold_pos_without_grant_blocked,
            "stage1c_return_measured_peak_joint_vel_rads": [round(v, 3) for v in stage1c_peak_jvel],
            "stage1c_return_urdf_vel_limit_rads": 4.8,
            "stage1_pre_pull_revalidation": reval_live_s1,
            "requested_stage1_net_rev_mm": round(desired_stage1_net_rev_m * 1000.0, 1),
            "permitted_stage1_net_offset_mm": round(grant_s1["permitted_net_offset_m"] * 1000.0, 1),
            "intervening_stage1_forward_glide_after_grant_mm": round(intervening_fwd_m * 1000.0, 2),
            "permitted_stage1_reverse_stroke_mm": round(permitted_pull_stroke_m * 1000.0, 1),
            "measured_stage1_net_offset_gt_mm": round(measured_net_offset_mm, 1),
            "measured_stage1_reverse_stroke_gt_mm": round(measured_reverse_stroke_mm, 1),
            "measured_stage1_reverse_stroke_odom_mm": round(measured_odom_stroke_mm, 1),
            "min_live_obb_bumper_obstacle_gap_through_standstill_mm": round(min_live_obb_gap_through_standstill_mm, 1),
            "rear_bumper_to_obstacle_standstill_mm": round(rear_bumper_to_box_standstill_mm, 1),
            "standstill_consecutive_low_speed_ticks": still_streak,
            "velocity_at_confirmed_standstill_mps": round(final_standstill_vx_mps, 6),
            "declared_rear_reserve_mm": round(RESERVE_M * 1000.0, 1),
            "whole_case_min_jaw_wall_clearance_mm": round(min_jaw_wall_whole_3_mm, 1),
            "manip_phase_min_jaw_wall_clearance_mm": round(min_jaw_wall_manip_3_mm, 1),
            "whole_case_min_d435_wall_clearance_mm": round(mon3["whole_case_min_d435_wall_m"] * 1000.0, 1),
            "manip_phase_min_d435_wall_clearance_mm": round(mon3["manip_phase_min_d435_wall_m"] * 1000.0, 1),
            "min_left_finger_floor_clearance_mm": round(mon3["min_left_finger_floor_m"] * 1000.0, 1),
            "min_right_finger_floor_clearance_mm": round(mon3["min_right_finger_floor_m"] * 1000.0, 1),
            "stage1_fwd_glide_cmd_lock_delta_deg": round(stage1_fwd_cmd_delta_deg, 4),
            "stage1_fwd_glide_max_arm_lock_err_deg": round(stage1_fwd_glide_arm_err_deg, 3),
            "stage1_curl_non_wrist_cmd_lock_delta_deg": round(stage1_curl_non_wrist_cmd_delta_deg, 4),
            "stage1_curl_max_non_wrist_err_deg": round(stage1_curl_non_wrist_err_deg, 3),
            "stage1_rev_pull_cmd_lock_delta_deg": round(stage1_rev_cmd_delta_deg, 4),
            "stage1_rev_pull_max_arm_lock_err_deg": round(stage1_rev_pull_arm_err_deg, 3),
            "stage2_fwd_glide_cmd_lock_delta_deg": round(stage2_fwd_cmd_delta_deg, 4),
            "stage2_fwd_glide_max_arm_lock_err_deg": round(stage2_fwd_glide_arm_err_deg, 3),
            "declared_arm_lock_compliance_limit_deg": 5.0,
            "nav_only_min_wheel_can_separation_mm": round(mon3["nav_min_wheel_can_sep_m"] * 1000.0, 1),
            "nav_only_min_chassis_can_exact_obb_separation_mm": round(mon3["nav_min_chassis_can_sep_m"] * 1000.0, 1),
            "through_preclose_min_wheel_can_separation_mm": round(mon3["min_wheel_can_sep_m"] * 1000.0, 1),
            "through_preclose_min_chassis_can_exact_obb_separation_mm": round(mon3["min_chassis_can_sep_m"] * 1000.0, 1),
            "first_can_motion_over_2mm_during_nav_phase": mon3["first_can_motion_over_2mm_nav_phase"],
            "first_can_motion_attribution": contact_attr,
            "first_physx_can_contact": first_physx_cc,
            "physx_solver_contact_counts": physx_c3,
            "pre_grasp_nav_can_displacement_mm": round(pre_grasp_nav_can_disp_mm, 2),
            "pre_close_can_displacement_mm": round(pre_close_can_disp_mm, 2),
            "sensor_relocalized_can_3d_base_mm": [
                round(bx_s_pre * 1000.0, 1),
                round(by_s_pre * 1000.0, 1),
                round(bz_s_pre * 1000.0, 1),
            ],
            "gt_can_3d_base_at_reloc_mm": [
                round(bx_gt_pre * 1000.0, 1),
                round(by_gt_pre * 1000.0, 1),
                round(bz_gt_pre * 1000.0, 1),
            ],
            "sensor_relocalization_xy_err_mm": round(reloc_xy_err_mm, 1),
            "sensor_relocalization_3d_xyz_err_mm": round(reloc_3d_err_mm, 1),
            "sensor_can_depth_cluster_pts": can_depth_pts,
            "max_chassis_tilt_excursion_deg": round(mon3["max_chassis_tilt_excursion_deg"], 3),
            "declared_tilt_limit_deg": 1.0,
            "peak_chassis_abs_vz_mps": round(mon3["peak_chassis_abs_vz_mps"], 4),
            "lift_dz_peak_mm": round(lift_3_peak_mm, 1),
            "lift_dz_after_settle_mm": round(lift_3_settled_mm, 1),
            "success": bool(
                init_can_gap_mm < 5.0
                and case3_skipped_ticks == 0
                and audit_counters["unmonitored_active_case_app_updates"] == 0
                and len(pre_pull_blocked) >= 2
                and all(e["measured_max_abs_vx_during_wait_mps"] < 0.006 for e in all_blocked_polls)
                and all(e["reverse_wheel_cmds_issued"] == 0 for e in all_blocked_polls)
                and grant_age_at_pull_start_ticks <= 60
                and hold_pos_without_grant_blocked
                and reval_live_s1["valid"] is True
                and reval_live_s1["distinct_exposure_from_grant"] is True
                and abs(intervening_fwd_m) <= 0.0005
                and abs(permitted_pull_stroke_m - float(grant_s1["permitted_net_offset_m"])) < 1e-6
                and 60.0 <= grant_s1["permitted_net_offset_m"] * 1000.0 < desired_stage1_net_rev_m * 1000.0
                and min_live_obb_gap_through_standstill_mm >= RESERVE_M * 1000.0
                and rear_bumper_to_box_standstill_mm >= RESERVE_M * 1000.0
                and still_streak >= 6
                and final_standstill_vx_mps < 0.0035
                and final_pulled_gap_mm > 35.0
                and min_jaw_wall_whole_3_mm > 5.0
                and mon3["whole_case_min_d435_wall_m"] > 0.015
                and min_floor_3_mm > 2.0
                and stage1_curl_non_wrist_cmd_delta_deg == 0.0
                and max(
                    stage1_fwd_glide_arm_err_deg,
                    stage1_curl_non_wrist_err_deg,
                    stage1_rev_pull_arm_err_deg,
                    stage2_fwd_glide_arm_err_deg,
                )
                < 5.0
                and stage2_exit_trace["exit_complete"]
                and all(g["clear"] for g in forward_depth_gate_log)
                and len(forward_depth_gate_log) == 4
                and all(tg["granted"] for tg in turn_grant_log)
                and len(turn_grant_log) == 3
                and mon3["min_wheel_can_sep_m"] > 0.050
                and mon3["min_chassis_can_sep_m"] > 0.025
                and mon3["first_can_motion_over_2mm_nav_phase"] is None
                and contact_attr_ok
                and pre_grasp_nav_can_disp_mm < 1.5
                and reloc_3d_err_mm < 15.0
                and mon3["max_chassis_tilt_excursion_deg"] < 1.0
                and lift_3_settled_mm > 65.0
            ),
        }
        results["status"] = classify_suite_status(results)

    except Exception as exc:
        results["status"] = "FAILED_WITH_EXCEPTION"
        results["exception"] = repr(exc)
        results["traceback"] = traceback.format_exc()
        raise

    finally:
        if ffmpeg_proc is not None:
            try:
                if ffmpeg_proc.stdin is not None:
                    ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait(timeout=15)
                print(f"[video] saved 30 FPS H.264 MP4 -> {mp4_path}", flush=True)
            except Exception as exc_v:
                print(f"[video] warning finalizing mp4: {exc_v}", flush=True)

        if decision_exposures_archive:
            try:
                np.savez_compressed(str(out_dir / "decision_exposures.npz"), **decision_exposures_archive)
                results["decision_exposures_archive_file"] = str(out_dir / "decision_exposures.npz")
                results["decision_exposures_archived_arrays"] = sorted(decision_exposures_archive.keys())
            except Exception as exc_npz:
                results["decision_exposures_archive_error"] = repr(exc_npz)

        asset_hashes = {}
        for k_h, p_h in (
            ("waffle.urdf", urdf_path),
            ("waffle.usda", robot_usd),
            (left_stl_path.name, left_stl_path),
            (right_stl_path.name, right_stl_path),
        ):
            try:
                asset_hashes[k_h] = sha256_file(p_h)
            except Exception as exc_h:
                asset_hashes[k_h] = f"hash_error:{exc_h}"

        results["integrity_checks"] = {
            **audit_counters,
            "measured_stage_south_wall_inner_y_m": round(SOUTH_WALL_Y, 5),
            "measured_stage_east_wall_inner_x_m": round(EAST_WALL_X, 5),
            "left_finger_stl_unique_vertices": int(left_stl_verts_h.shape[0]),
            "right_finger_stl_unique_vertices": int(right_stl_verts_h.shape[0]),
            "imported_usd_collider_audit": collider_audit,
            "stl_vs_imported_usd_collider_max_aabb_diff_mm": round(stl_vs_usd_max_aabb_diff_mm, 3),
            "asset_sha256_16": asset_hashes,
            "d435_collision_model": "exact_urdf_camera_link_box_0.02505x0.090x0.025_validated_vs_imported_usd_cube_collider",
            "finger_collision_model": "lossless_all_unique_binary_stl_vertices_validated_vs_imported_left_and_right_usd_colliders",
            "scripted_stimulus_obstacle_log": stimulus_log,
        }
        finalize_and_persist_suite_results(out_dir / "results.json", results)
        print("\n=== P4 ISAAC SIM VERIFICATION SUMMARY ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)

    if not args.headless:
        if args.keep_open:
            print("[demo_p4_wall] --keep-open active: close Isaac Sim window to exit.", flush=True)
            while app.is_running():
                app.update()
        else:
            t_end = time.time() + max(0.0, float(args.hold_end_s))
            while app.is_running() and time.time() < t_end:
                app.update()

    timeline.stop()


if __name__ == "__main__":
    suite_status = "FAILED_WITH_EXCEPTION"
    try:
        suite_status = main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if suite_status != "COMPLETED_OK":
        print(f"[demo_p4_wall] Exiting non-zero due to suite_status={suite_status}", file=sys.stderr, flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
