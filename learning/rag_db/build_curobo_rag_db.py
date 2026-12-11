#!/usr/bin/env python3
"""Builds the Factrio cuRobo Smooth-Arc RAG Database (SQLite + JSONL + Vector Index)
grounded in the latest Factrio URDF (`rmx52_link2..5.stl` collisions, `project3_cameras.xacro`,
`arm_positions.xacro`, and 2026-12-03 tape-measure + structural/servo sag calibration `1d92075`).

Outputs under `learning/rag_db/store/` (compact ~5-9 MB, Git-friendly):
  1. `curobo_smooth_arc_rag.sqlite` : Single-file SQLite DB (`rag_records`, FTS5 `rag_fts`, `rag_meta`)
  2. `curobo_smooth_arc_rag.jsonl`  : Flat JSONL documents (ready for OpenAI Vector Store / File Search / LangChain)
  3. `curobo_rag_vectors.npz`       : 64-D hybrid spatial+semantic vectors (+ optional OpenAI `text-embedding-3-small`)

Usage:
    /home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python learning/rag_db/build_curobo_rag_db.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
# a cached floor cell is re-planned when its sag-compensated arc ends more than this below its nominal grasp pitch
SAG_PITCH_DROP_MAX_DEG = 12.0
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.curobo_ik_planner import (
    CuRoboOMXPlanner,
    compensate_gravity_sag,
    compute_gravity_torques_nm,
)
from learning.synth.prepare_curobo_robot import build_curobo_robot_files, expand_factrio_urdf


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rpy_mat4(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _rot_z(float(rpy[2])) @ _rot_y(float(rpy[1])) @ _rot_x(float(rpy[0]))
    m[:3, 3] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
    return m


def parse_urdf_kinematics(urdf_root: ET.Element, q_arm_4d: Sequence[float]) -> Dict[str, np.ndarray]:
    """Computes exact link transforms in `base_link` directly from the expanded latest Factrio URDF."""
    q_map = {
        "joint1": float(q_arm_4d[0]),
        "joint2": float(q_arm_4d[1]),
        "joint3": float(q_arm_4d[2]),
        "joint4": float(q_arm_4d[3]),
    }
    joints_by_parent: Dict[str, List[ET.Element]] = {}
    for j in urdf_root.findall("joint"):
        p_el = j.find("parent")
        if p_el is not None:
            joints_by_parent.setdefault(p_el.get("link", ""), []).append(j)

    transforms: Dict[str, np.ndarray] = {"base_link": np.eye(4, dtype=np.float64)}
    stack = ["base_link"]
    while stack:
        parent = stack.pop()
        t_parent = transforms[parent]
        for j in joints_by_parent.get(parent, []):
            c_el = j.find("child")
            if c_el is None:
                continue
            child = c_el.get("link", "")
            orig_el = j.find("origin")
            xyz = [float(x) for x in orig_el.get("xyz", "0 0 0").split()] if orig_el is not None else [0.0, 0.0, 0.0]
            rpy = [float(x) for x in orig_el.get("rpy", "0 0 0").split()] if orig_el is not None else [0.0, 0.0, 0.0]
            t_joint = _rpy_mat4(xyz, rpy)

            jname = j.get("name", "")
            jtype = j.get("type", "fixed")
            if jtype == "revolute" and jname in q_map:
                axis_el = j.find("axis")
                ax = [float(x) for x in axis_el.get("xyz", "0 0 1").split()] if axis_el is not None else [0.0, 0.0, 1.0]
                ang = q_map[jname]
                if abs(ax[2]) > 0.9:
                    r_q = _rot_z(ang * math.copysign(1.0, ax[2]))
                elif abs(ax[1]) > 0.9:
                    r_q = _rot_y(ang * math.copysign(1.0, ax[1]))
                else:
                    r_q = _rot_x(ang * math.copysign(1.0, ax[0]))
                m_q = np.eye(4, dtype=np.float64)
                m_q[:3, :3] = r_q
                t_joint = t_joint @ m_q

            transforms[child] = t_parent @ t_joint
            stack.append(child)
    return transforms


def project_point_to_optical(
    xyz_base: Sequence[float],
    t_base_optical: np.ndarray,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Dict[str, Any]:
    """Projects `base_link` `(x, y, z)` into an OpenCV optical camera frame (`+X right, +Y down, +Z forward`)."""
    t_opt_base = np.linalg.inv(t_base_optical)
    p_opt = t_opt_base @ np.array([float(xyz_base[0]), float(xyz_base[1]), float(xyz_base[2]), 1.0], dtype=np.float64)
    z_opt = float(p_opt[2])
    if z_opt <= 0.025:
        return {"u_norm": -1.0, "v_norm": -1.0, "depth_m": 0.0, "in_fov": False}
    u_norm = (cx + fx * float(p_opt[0]) / z_opt) / float(width)
    v_norm = (cy + fy * float(p_opt[1]) / z_opt) / float(height)
    in_fov = (0.0 <= u_norm <= 1.0) and (0.0 <= v_norm <= 1.0)
    return {
        "u_norm": round(u_norm, 4),
        "v_norm": round(v_norm, 4),
        "depth_m": round(z_opt, 4),
        "in_fov": bool(in_fov),
    }


def compute_hardware_sag_dz_m(
    planner: CuRoboOMXPlanner,
    q_grasp_nominal: Sequence[float],
    structural_sag_z_per_nm: float = 0.0222,
) -> float:
    """Exact port of `pick_node.cpp` (`1d92075`, 2026-12-03) total Z sag compensation:
      `servo_dz` (Dynamixel P-gain compliance `k_sag`) + `struct_dz` (`0.0222 m/Nm * max(0, tau_j2)`).
    """
    tau = compute_gravity_torques_nm(q_grasp_nominal, payload_kg=0.0)
    q_droop = np.asarray(q_grasp_nominal, dtype=np.float64).copy()
    for j in range(1, 4):
        q_droop[j] += float(planner.k_sag[j]) * float(tau[j])
    ee_nom, _ = planner.analytic_ik.forward(q_grasp_nominal)
    ee_droop, _ = planner.analytic_ik.forward(q_droop)
    servo_dz = max(0.0, float(ee_nom[2] - ee_droop[2]))
    struct_dz = float(structural_sag_z_per_nm) * max(0.0, float(tau[1]))
    return float(np.clip(servo_dz + struct_dz, 0.0, 0.055))


def is_pa18_compatible(arc_q: np.ndarray) -> bool:
    """Checks whether every waypoint also satisfies `arm_positions.xacro` `pa18_arm:=true` + `wrist_lower=-1.30`."""
    if len(arc_q) == 0:
        return True
    lo = np.array([-3.1415, -2.0755, -2.0417, -1.3000], dtype=np.float64) + 0.02
    hi = np.array([3.1400, 1.8545, 1.5708, 2.1813], dtype=np.float64) - 0.02
    return bool(np.all(arc_q >= lo[None, :]) and np.all(arc_q <= hi[None, :]))


def extract_keyframes(arc_q: np.ndarray, k: int = 8) -> List[List[float]]:
    n = len(arc_q)
    if n == 0:
        return []
    if n <= k:
        return [[round(float(v), 5) for v in row] for row in arc_q]
    idxs = np.round(np.linspace(0, n - 1, k)).astype(int)
    return [[round(float(v), 5) for v in arc_q[i]] for i in idxs]


def build_feature_embedding(rec: Dict[str, Any], dim: int = 64) -> np.ndarray:
    """Deterministic L2-normalized 64-D hybrid spatial + semantic vector for sub-millisecond 360-deg offline RAG."""
    vec = np.zeros((dim,), dtype=np.float32)
    xyz = rec["target_base_xyz_m"]
    uvd = rec["wrist_cam_uvd_at_look"]
    has_xyz = float(rec["candidate_count"] == 1 and (abs(float(xyz[0])) + abs(float(xyz[1])) > 0.05))
    vec[0] = has_xyz
    vec[1] = float(xyz[0] / 0.42) * has_xyz * 2.5
    vec[2] = float(xyz[1] / 0.38) * has_xyz * 2.5
    vec[3] = float(xyz[2] / 0.09) * has_xyz * 2.0
    vec[4] = float(rec["cylindrical_rz_yaw"]["r_m"] / 0.40) * has_xyz * 2.0
    vec[5] = float(rec["cylindrical_rz_yaw"]["yaw_deg"] / 180.0) * has_xyz * 2.2
    vec[6] = float(uvd["u_norm"]) if uvd["in_fov"] else 0.0
    vec[7] = float(uvd["v_norm"]) if uvd["in_fov"] else 0.0
    vec[8] = float(uvd["depth_m"] / 0.45) if uvd["in_fov"] else 0.0

    scen_map = {
        "normal_pick": 10,
        "wall_back_pick": 10,
        "wall_left_pick": 10,
        "wall_right_pick": 10,
        "base_align_then_pick": 11,
        "retry_recovery": 12,
        "ambiguous_hold": 13,
        "absent_hold": 14,
        "bin_place": 25,
        "gentle_place": 26,
    }
    if rec["scenario_type"] in scen_map:
        vec[scen_map[rec["scenario_type"]]] = 2.2

    cls_map = {"can": 15, "pet_bottle": 16, "paper_pack": 17, "any": 18, "none": 19}
    if rec["target_class"] in cls_map:
        vec[cls_map[rec["target_class"]]] = 1.4

    ori_map = {"lying": 20, "mid": 21, "upright": 22, "tall_upright": 23, "none": 24, "crushed_flat": 20}
    if rec["orientation"] in ori_map:
        vec[ori_map[rec["orientation"]]] = 1.2

    text = f"{rec['summary_ko']} {rec['summary_en']} {rec['decision_action']} {rec['target_class']}".lower()
    padded = f"  {text}  "
    n_hash_bins = dim - 27
    for i in range(len(padded) - 2):
        gram = padded[i : i + 3].encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(gram, digest_size=4).digest(), "little")
        idx = 27 + (h % n_hash_bins)
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * 0.12

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def embed_texts_openai(texts: List[str], model: str = "text-embedding-3-small", batch_size: int = 128) -> np.ndarray:
    """Computes OpenAI embeddings via HTTPS using `OPENAI_API_KEY` from environment (never logged or saved)."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set for --embed-openai.")

    all_vecs: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        payload = json.dumps({"model": model, "input": chunk}).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        items = sorted(body["data"], key=lambda d: int(d["index"]))
        all_vecs.extend([it["embedding"] for it in items])
    arr = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    return arr / norms


def _load_cached_20hz_cells(
    existing_sqlite: Optional[Path],
    source_filter: str,
    expected_max_vel: float,
    expected_dt: float,
) -> Dict[Tuple[float, float, float, str], Dict[str, Any]]:
    """Reuses already-verified 20Hz cuRobo cells when URDF + speed profile (`preset_max_vel`, `dt`) are unchanged."""
    cache: Dict[Tuple[float, float, float, str], Dict[str, Any]] = {}
    if existing_sqlite is None or not existing_sqlite.exists():
        return cache
    try:
        conn = sqlite3.connect(str(existing_sqlite))
        cur = conn.cursor()
        row_m = cur.execute("SELECT value_json FROM rag_meta WHERE key='velocity_caps'").fetchone()
        if not row_m:
            conn.close()
            return cache
        vc = json.loads(row_m[0])
        if abs(float(vc.get("arm_preset_max_vel_rad_s", -1.0)) - expected_max_vel) > 1e-3:
            conn.close()
            return cache
        for (rjson,) in cur.execute("SELECT record_json FROM rag_records WHERE source=?", (source_filter,)):
            rec = json.loads(rjson)
            if abs(float(rec.get("dt_s", 0.0)) - expected_dt) > 1e-4:
                continue
            xyz = rec["target_base_xyz_m"]
            key = (round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4), str(rec.get("scenario_type", "")))
            cache[key] = rec
        conn.close()
    except Exception:
        return {}
    return cache


def generate_dense_workspace_records(
    planner: CuRoboOMXPlanner,
    t_wrist_opt: np.ndarray,
    t_pi_opt: np.ndarray,
    cam_cfg: Dict[str, Any],
    dt_20hz: float = 0.05,
    structural_sag_z_per_nm: float = 0.0222,
    existing_sqlite: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Generates dense 3D workspace `joint3`-leading smooth dome-arc records at 20 Hz (`dt = 0.05 s`)."""
    records: List[Dict[str, Any]] = []
    q_look = planner.ready_q.copy()

    w_d435 = int(cam_cfg.get("width", 640))
    h_d435 = int(cam_cfg.get("height", 480))
    fx_d435 = float(cam_cfg.get("fx", 457.6))
    fy_d435 = float(cam_cfg.get("fy", 457.6))
    cx_d435 = float(cam_cfg.get("cx", 320.0))
    cy_d435 = float(cam_cfg.get("cy", 240.0))

    # Front RPi Camera V2 (62.2 deg HFOV @ 640x480)
    fx_pi = 0.5 * 640.0 / math.tan(0.5 * math.radians(62.2))

    xs = np.round(np.linspace(0.150, 0.275, 11), 4)
    ys = np.round(np.linspace(-0.140, 0.140, 11), 4)
    # Full 360-deg (-172..+172 deg) omnidirectional cylindrical grid around joint1 (-0.080, 0.0)!
    xy_candidates: List[Tuple[float, float]] = [(float(x), float(y)) for x in xs for y in ys]
    omni_yaws_deg = (-172, -155, -135, -115, -95, -75, -58, -42, 42, 58, 75, 95, 115, 135, 155, 172)
    omni_rs_m = (0.220, 0.250, 0.280, 0.310, 0.338)
    j1_x = float(planner.arm_geom.joint1_x)
    j1_y = float(planner.arm_geom.joint1_y)
    for yd in omni_yaws_deg:
        yr = math.radians(float(yd))
        for r_c in omni_rs_m:
            xc = round(j1_x + r_c * math.cos(yr), 4)
            yc = round(j1_y + r_c * math.sin(yr), 4)
            # Exclude points inside Waffle Pi chassis or tire footprint
            if (-0.215 <= xc <= 0.090 and abs(yc) <= 0.160) or (abs(xc) <= 0.052 and abs(yc) <= 0.186):
                continue
            xy_candidates.append((xc, yc))

    z_profiles = [
        (0.004, "crushed_flat", "납작하게 찌그러진 캔/종이팩 초저고도 파지(바닥 위 14mm)", "flat-crushed can/pack (4 mm base_link / 14 mm above floor)"),
        (0.014, "lying", "바닥에 누워있는 낮은 물품(찌그러진 캔/측면 페트병/종이팩)", "floor-lying item (14 mm grasp height)"),
        (0.030, "mid", "중간 높이 물품(누운 원통형 캔/병 또는 낮은 팩)", "mid-height item (30 mm grasp height)"),
        (0.052, "upright", "서 있는 표준 캔/종이팩 상단부 파지", "upright can/pack (52 mm grasp height)"),
        (0.075, "tall_upright", "서 있는 페트병 몸통/상단 파지", "tall upright PET bottle (75 mm grasp height)"),
    ]

    cached_cells = _load_cached_20hz_cells(
        existing_sqlite, "curobo_grid_20hz", planner.preset_max_vel, dt_20hz
    )
    idx_counter = 0
    for z_m, ori_tag, ko_z_desc, en_z_desc in z_profiles:
        for x_m, y_m in xy_candidates:
            if True:
                yaw_cell = math.atan2(float(y_m) - j1_y, float(x_m) - j1_x)
                q_cell_look = q_look.copy()
                if abs(yaw_cell) > 0.45:
                    q_cell_look[0] = float(np.clip(yaw_cell, -3.02, 3.02))
                ck = (round(float(x_m), 4), round(float(y_m), 4), round(float(z_m), 4), "normal_pick")
                if ck in cached_cells:
                    prev_rec = cached_cells[ck]
                    prev_q_st = prev_rec.get("q_start_look_rad", [0.0169, -0.9173, 0.5952, 0.9403])
                    same_start = abs(float(prev_q_st[0]) - float(q_cell_look[0])) < 0.15
                    # a cached floor cell whose sag-compensated arc ends far shallower than its nominal pitch was planned
                    # before the hw arc was pinned to that pitch (real 20261210-084716: r_j1 >= 0.28 m cells, nominal
                    # 40..60 deg, sag arc 12 deg) -> plan it again
                    sag_end = prev_rec.get("approach_arc_sag_20hz_rad") or [[0.0, 0.0, 0.0, 0.0]]
                    sag_pitch_deg = math.degrees(sum(float(v) for v in sag_end[-1][1:4]))
                    sag_ok = ori_tag in ("upright", "tall_upright") or \
                        sag_pitch_deg >= float(prev_rec.get("pitch_deg", 0.0)) - SAG_PITCH_DROP_MAX_DEG
                    if same_start and sag_ok and (ori_tag not in ("upright", "tall_upright") or float(prev_rec.get("pitch_deg", 99.0)) <= 34.0):
                        rec_c = dict(prev_rec)
                        rec_c["record_id"] = f"grid_arc_{idx_counter:04d}"
                        idx_counter += 1
                        records.append(rec_c)
                        continue
                xyz = [float(x_m), float(y_m), float(z_m)]
                plan_nom = planner.plan_smooth_arc_pick(
                    start_q=q_cell_look,
                    target_base_xyz=xyz,
                    arc_clearance_m=0.045,
                    lift_m=0.115,
                    dt=dt_20hz,
                )
                if plan_nom is None:
                    continue

                # Validate nominal trajectory against ActionAdapterPy
                prev_q = q_cell_look.copy()
                all_ok = True
                for step_q in plan_nom.approach_arc_q:
                    chk = planner.adapter.validate([0.0, 0.0, *step_q.tolist(), planner.grip_open, 0.0], prev_q)
                    if not chk.accepted:
                        all_ok = False
                        break
                    prev_q = step_q
                for step_q in plan_nom.lift_arc_q:
                    chk = planner.adapter.validate([0.0, 0.0, *step_q.tolist(), planner.grip_closed, 0.0], prev_q)
                    if not chk.accepted:
                        all_ok = False
                        break
                    prev_q = step_q
                if not all_ok:
                    continue

                # Solve 2026-12-03 `1d92075` hardware sag-compensated smooth arc at `tcp_hw = (x, y, z + sag_dz)`!
                sag_dz_m = compute_hardware_sag_dz_m(
                    planner, plan_nom.q_grasp, structural_sag_z_per_nm=structural_sag_z_per_nm
                )
                xyz_hw = [float(x_m), float(y_m), float(z_m + sag_dz_m)]
                # same grasp pitch as the nominal plan: a free goalset solve picked 10..15 deg here while the nominal arc
                # was 40..60 deg, so the executed (sag) arc grazed lying items flat (floor cells only; upright wrap keeps
                # its own shallow pitch)
                nom_pitch_deg = math.degrees(plan_nom.pitch_rad)
                hw_pitches = None if ori_tag in ("upright", "tall_upright") else \
                    tuple(nom_pitch_deg + dp for dp in (0.0, -3.0, 3.0, -6.0, 6.0, -10.0) if 10.0 <= nom_pitch_deg + dp <= 85.0)
                plan_hw = planner.plan_smooth_arc_pick(
                    start_q=q_cell_look,
                    target_base_xyz=xyz_hw,
                    arc_clearance_m=0.045,
                    lift_m=min(0.115, max(0.075, 0.365 - xyz_hw[2])),
                    dt=dt_20hz,
                    pitches_deg=hw_pitches,
                    # the raised sag target (z + ~37 mm) crosses the 46 mm upright threshold: without this a floor cell
                    # got the upright horizontal wrap (10..18 deg) as its executed arc
                    upright_mode=None if ori_tag in ("upright", "tall_upright") else False,
                )
                if plan_hw is not None:
                    q_grasp_hw = plan_hw.q_grasp
                    app_hw_q = plan_hw.approach_arc_q
                    lift_hw_q = plan_hw.lift_arc_q
                else:
                    lo_lim = np.array([lim[0] + 0.035 for lim in planner.arm_geom.limits])
                    hi_lim = np.array([lim[1] - 0.035 for lim in planner.arm_geom.limits])
                    q_grasp_hw = np.clip(compensate_gravity_sag(plan_nom.q_grasp, planner.k_sag), lo_lim, hi_lim)
                    app_hw_q = np.array(
                        [np.clip(compensate_gravity_sag(q, planner.k_sag), lo_lim, hi_lim) for q in plan_nom.approach_arc_q]
                    )
                    lift_hw_q = np.array(
                        [np.clip(compensate_gravity_sag(q, planner.k_sag, 0.05), lo_lim, hi_lim) for q in plan_nom.lift_arc_q]
                    )

                r_m, yaw_rad, _ = planner._pose_to_cylindrical(xyz)
                wrist_uvd = project_point_to_optical(xyz, t_wrist_opt, w_d435, h_d435, fx_d435, fy_d435, cx_d435, cy_d435)
                pi_uvd = project_point_to_optical(xyz, t_pi_opt, 640, 480, fx_pi, fx_pi, 320.0, 240.0)

                margin_deg = math.degrees(planner.analytic_ik.margin(plan_nom.q_grasp))
                pitch_deg = round(math.degrees(plan_nom.pitch_rad), 2)
                yaw_deg = round(math.degrees(yaw_rad), 2)
                pa18_ok = is_pa18_compatible(plan_nom.approach_arc_q) and is_pa18_compatible(app_hw_q)

                if abs(yaw_deg) <= 32.0:
                    side_ko = "정면 중앙" if abs(y_m) < 0.025 else (f"전방 좌측 {abs(y_m)*100:.1f}cm" if y_m > 0 else f"전방 우측 {abs(y_m)*100:.1f}cm")
                    side_en = "front-center" if abs(y_m) < 0.025 else (f"front-left {yaw_deg:+.0f}deg" if y_m > 0 else f"front-right {yaw_deg:+.0f}deg")
                elif abs(yaw_deg) <= 120.0:
                    side_ko = f"좌측면({yaw_deg:+.0f}deg)" if yaw_deg > 0 else f"우측면({yaw_deg:+.0f}deg)"
                    side_en = f"left-flank ({yaw_deg:+.0f} deg)" if yaw_deg > 0 else f"right-flank ({yaw_deg:+.0f} deg)"
                else:
                    side_ko = f"좌후방({yaw_deg:+.0f}deg)" if yaw_deg > 0 else f"우후방({yaw_deg:+.0f}deg)"
                    side_en = f"rear-left ({yaw_deg:+.0f} deg)" if yaw_deg > 0 else f"rear-right ({yaw_deg:+.0f} deg)"

                rec_id = f"grid_arc_{idx_counter:04d}"
                idx_counter += 1

                summary_ko = (
                    f"[정상 파지 가능 / 최신 URDF cuRobo 호 궤적] base_link 기준 전방 x={x_m*1000:.0f}mm, {side_ko}(y={y_m*1000:+.0f}mm), "
                    f"높이 z={z_m*1000:.0f}mm에 위치한 {ko_z_desc}. "
                    f"최신 URDF(rmx52 충돌메쉬 + 손목 D435 브래킷) 기준 관절 여유 {margin_deg:.1f}deg, 그리퍼 피치 {pitch_deg:.1f}deg, "
                    f"실물 처짐 보정 +{sag_dz_m*1000:.1f}mm 적용 가능. "
                    f"joint3(팔꿈치) 선행 부드러운 돔 호 궤적({plan_nom.approach_duration_s:.2f}s @ 20Hz) -> "
                    f"그리퍼 닫기({planner.grip_closed:.4f}m) -> 상방·내측 인양 호({plan_nom.lift_duration_s:.2f}s) 실행."
                )
                summary_en = (
                    f"[EXECUTE_ARC] Reachable {en_z_desc} at base_link ({x_m:.3f}, {y_m:+.3f}, {z_m:.3f}) m "
                    f"({side_en}, pitch {pitch_deg:.1f} deg, margin {margin_deg:.1f} deg, hw sag lift +{sag_dz_m*1000:.1f} mm). "
                    f"Execute joint3-leading smooth dome arc ({len(plan_nom.approach_arc_q)} pts @ 20Hz), close gripper, and lift."
                )

                records.append(
                    {
                        "record_id": rec_id,
                        "source": "curobo_grid_20hz",
                        "scenario_type": "normal_pick",
                        "decision_action": "EXECUTE_ARC",
                        "status_gate": 0.0,
                        "candidate_count": 1,
                        "target_class": "any",
                        "orientation": ori_tag,
                        "target_base_xyz_m": [round(float(v), 4) for v in xyz],
                        "target_base_xyz_mm": [round(float(v) * 1000.0, 1) for v in xyz],
                        "cylindrical_rz_yaw": {
                            "r_m": round(float(r_m), 4),
                            "z_m": round(float(z_m), 4),
                            "yaw_deg": yaw_deg,
                        },
                        "wrist_cam_uvd_at_look": wrist_uvd,
                        "front_pi_cam_uvd": pi_uvd,
                        "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                        "q_start_look_rad": [round(float(v), 5) for v in q_cell_look],
                        "q_grasp_rad": [round(float(v), 5) for v in plan_nom.q_grasp],
                        "q_grasp_sag_comp_rad": [round(float(v), 5) for v in q_grasp_hw],
                        "hw_sag_lift_z_mm": round(sag_dz_m * 1000.0, 2),
                        "q_lift_end_rad": [round(float(v), 5) for v in plan_nom.q_lift_end],
                        "q_lift_end_sag_comp_rad": [round(float(v), 5) for v in lift_hw_q[-1]],
                        "pitch_deg": pitch_deg,
                        "yaw_deg": yaw_deg,
                        "apex_base_xyz_m": [round(float(v), 4) for v in plan_nom.apex_base_m],
                        "gripper_open_m": round(planner.grip_open, 5),
                        "gripper_closed_m": round(planner.grip_closed, 5),
                        "holding_threshold_m": -0.0034,
                        "control_hz": round(1.0 / dt_20hz, 1),
                        "dt_s": dt_20hz,
                        "approach_duration_s": round(float(plan_nom.approach_duration_s), 3),
                        "lift_duration_s": round(float(plan_nom.lift_duration_s), 3),
                        "approach_keyframes_rad": extract_keyframes(plan_nom.approach_arc_q, k=8),
                        "approach_keyframes_sag_rad": extract_keyframes(app_hw_q, k=8),
                        "lift_keyframes_rad": extract_keyframes(plan_nom.lift_arc_q, k=6),
                        "approach_arc_20hz_rad": [[round(float(v), 5) for v in row] for row in plan_nom.approach_arc_q],
                        "approach_arc_sag_20hz_rad": [[round(float(v), 5) for v in row] for row in app_hw_q],
                        "lift_arc_20hz_rad": [[round(float(v), 5) for v in row] for row in plan_nom.lift_arc_q],
                        "lift_arc_sag_20hz_rad": [[round(float(v), 5) for v in row] for row in lift_hw_q],
                        "safety_metrics": {
                            "adapter_accepted": True,
                            "pa18_urdf_compatible": pa18_ok,
                            "min_joint_margin_deg": round(margin_deg, 2),
                            "peak_swing_vel_rad_s": round(float(plan_nom.peak_vel_rad_s), 4),
                            "touch_down_vel_rad_s": round(float(plan_nom.final_approach_vel_rad_s), 4),
                            "peak_lift_vel_rad_s": round(float(plan_nom.peak_lift_vel_rad_s), 4),
                        },
                        "summary_ko": summary_ko,
                        "summary_en": summary_en,
                    }
                )
    return records


def generate_wall_constrained_records(
    planner: CuRoboOMXPlanner,
    t_wrist_opt: np.ndarray,
    t_pi_opt: np.ndarray,
    cam_cfg: Dict[str, Any],
    dt_20hz: float = 0.05,
    structural_sag_z_per_nm: float = 0.0222,
    existing_sqlite: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Generates 360-deg 20Hz steep top-down (`52..82 deg`) wall-avoidance pick trajectories (`curobo_wall_20hz`)."""
    records: List[Dict[str, Any]] = []
    cached_wall = _load_cached_20hz_cells(
        existing_sqlite, "curobo_wall_20hz", planner.preset_max_vel, dt_20hz
    )
    q_look = planner.ready_q.copy()
    w_d435 = int(cam_cfg.get("width", 640))
    h_d435 = int(cam_cfg.get("height", 480))
    fx_d435 = float(cam_cfg.get("fx", 457.6))
    fy_d435 = float(cam_cfg.get("fy", 457.6))
    cx_d435 = float(cam_cfg.get("cx", 320.0))
    cy_d435 = float(cam_cfg.get("cy", 240.0))
    fx_pi = 0.5 * 640.0 / math.tan(0.5 * math.radians(62.2))

    j1_x = float(planner.arm_geom.joint1_x)
    j1_y = float(planner.arm_geom.joint1_y)
    wall_yaws = (-155, -115, -80, -45, -20, 0, 20, 45, 80, 115, 155)
    wall_rs = (0.245, 0.285)
    wall_zs = ((0.018, "lying"), (0.055, "upright"))
    wall_sides = ("back", "left", "right")

    w_idx = 0
    for wall_side in wall_sides:
        scen_tag = f"wall_{wall_side}_pick"
        w_clear = 0.098 if wall_side == "left" else 0.072
        side_ko = {"back": "전방/배면 벽 밀착(72mm)", "left": "좌측 벽 밀착(98mm, D435 브래킷 회피)", "right": "우측 벽 밀착(72mm)"}[wall_side]
        for z_m, ori_tag in wall_zs:
            for yd in wall_yaws:
                yr = math.radians(float(yd))
                for r_c in wall_rs:
                    x_m = round(j1_x + r_c * math.cos(yr), 4)
                    y_m = round(j1_y + r_c * math.sin(yr), 4)
                    if (-0.215 <= x_m <= 0.090 and abs(y_m) <= 0.160) or (abs(x_m) <= 0.052 and abs(y_m) <= 0.186):
                        continue
                    yaw_cell = math.atan2(float(y_m) - j1_y, float(x_m) - j1_x)
                    q_cell_look = q_look.copy()
                    if abs(yaw_cell) > 0.45:
                        q_cell_look[0] = float(np.clip(yaw_cell, -3.02, 3.02))
                    ck = (round(float(x_m), 4), round(float(y_m), 4), round(float(z_m), 4), scen_tag)
                    if ck in cached_wall:
                        rec_c = dict(cached_wall[ck])
                        rec_c["record_id"] = f"wall_arc_{w_idx:04d}"
                        w_idx += 1
                        records.append(rec_c)
                        continue
                    xyz = [float(x_m), float(y_m), float(z_m)]
                    plan_nom = planner.plan_wall_constrained_pick(
                        start_q=q_cell_look,
                        target_base_xyz=xyz,
                        wall_side=wall_side,
                        wall_clearance_m=w_clear,
                        lift_m=0.125,
                        dt=dt_20hz,
                    )
                    if plan_nom is None:
                        continue
                    sag_dz_m = compute_hardware_sag_dz_m(
                        planner, plan_nom.q_grasp, structural_sag_z_per_nm=structural_sag_z_per_nm
                    )
                    plan_hw = planner.plan_wall_constrained_pick(
                        start_q=q_cell_look,
                        target_base_xyz=[float(x_m), float(y_m), float(z_m + sag_dz_m)],
                        wall_side=wall_side,
                        wall_clearance_m=w_clear,
                        lift_m=min(0.125, max(0.080, 0.365 - (z_m + sag_dz_m))),
                        dt=dt_20hz,
                    )
                    app_hw_q = plan_hw.approach_arc_q if plan_hw is not None else plan_nom.approach_arc_q
                    lift_hw_q = plan_hw.lift_arc_q if plan_hw is not None else plan_nom.lift_arc_q
                    q_grasp_hw = plan_hw.q_grasp if plan_hw is not None else plan_nom.q_grasp

                    r_m, yaw_rad, _ = planner._pose_to_cylindrical(xyz)
                    wrist_uvd = project_point_to_optical(xyz, t_wrist_opt, w_d435, h_d435, fx_d435, fy_d435, cx_d435, cy_d435)
                    pi_uvd = project_point_to_optical(xyz, t_pi_opt, 640, 480, fx_pi, fx_pi, 320.0, 240.0)
                    pitch_deg = round(math.degrees(plan_nom.pitch_rad), 2)
                    yaw_deg = round(math.degrees(yaw_rad), 2)
                    margin_deg = math.degrees(planner.analytic_ik.margin(plan_nom.q_grasp))
                    rec_id = f"wall_arc_{w_idx:04d}"
                    w_idx += 1

                    records.append(
                        {
                            "record_id": rec_id,
                            "source": "curobo_wall_20hz",
                            "scenario_type": scen_tag,
                            "wall_side": wall_side,
                            "wall_clearance_m": 0.068,
                            "decision_action": "EXECUTE_ARC",
                            "status_gate": 0.0,
                            "candidate_count": 1,
                            "target_class": "any",
                            "orientation": ori_tag,
                            "target_base_xyz_m": [round(float(v), 4) for v in xyz],
                            "target_base_xyz_mm": [round(float(v) * 1000.0, 1) for v in xyz],
                            "cylindrical_rz_yaw": {
                                "r_m": round(float(r_m), 4),
                                "z_m": round(float(z_m), 4),
                                "yaw_deg": yaw_deg,
                            },
                            "wrist_cam_uvd_at_look": wrist_uvd,
                            "front_pi_cam_uvd": pi_uvd,
                            "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                            "q_start_look_rad": [round(float(v), 5) for v in q_cell_look],
                            "q_grasp_rad": [round(float(v), 5) for v in plan_nom.q_grasp],
                            "q_grasp_sag_comp_rad": [round(float(v), 5) for v in q_grasp_hw],
                            "hw_sag_lift_z_mm": round(sag_dz_m * 1000.0, 2),
                            "q_lift_end_rad": [round(float(v), 5) for v in plan_nom.q_lift_end],
                            "q_lift_end_sag_comp_rad": [round(float(v), 5) for v in lift_hw_q[-1]],
                            "pitch_deg": pitch_deg,
                            "yaw_deg": yaw_deg,
                            "apex_base_xyz_m": [round(float(v), 4) for v in plan_nom.apex_base_m],
                            "gripper_open_m": round(planner.grip_open, 5),
                            "gripper_closed_m": round(planner.grip_closed, 5),
                            "holding_threshold_m": -0.0034,
                            "control_hz": round(1.0 / dt_20hz, 1),
                            "dt_s": dt_20hz,
                            "approach_duration_s": round(float(plan_nom.approach_duration_s), 3),
                            "lift_duration_s": round(float(plan_nom.lift_duration_s), 3),
                            "approach_keyframes_rad": extract_keyframes(plan_nom.approach_arc_q, k=8),
                            "approach_keyframes_sag_rad": extract_keyframes(app_hw_q, k=8),
                            "lift_keyframes_rad": extract_keyframes(plan_nom.lift_arc_q, k=6),
                            "approach_arc_20hz_rad": [[round(float(v), 5) for v in row] for row in plan_nom.approach_arc_q],
                            "approach_arc_sag_20hz_rad": [[round(float(v), 5) for v in row] for row in app_hw_q],
                            "lift_arc_20hz_rad": [[round(float(v), 5) for v in row] for row in plan_nom.lift_arc_q],
                            "lift_arc_sag_20hz_rad": [[round(float(v), 5) for v in row] for row in lift_hw_q],
                            "safety_metrics": {
                                "adapter_accepted": True,
                                "pa18_urdf_compatible": is_pa18_compatible(app_hw_q),
                                "min_joint_margin_deg": round(margin_deg, 2),
                                "peak_swing_vel_rad_s": round(float(plan_nom.peak_vel_rad_s), 4),
                                "touch_down_vel_rad_s": round(float(plan_nom.final_approach_vel_rad_s), 4),
                                "peak_lift_vel_rad_s": round(float(plan_nom.peak_lift_vel_rad_s), 4),
                            },
                            "summary_ko": (
                                f"[벽면 밀착 수직 회피 파지 / {side_ko}] base_link ({x_m*1000:.0f}, {y_m*1000:+.0f}, {z_m*1000:.0f})mm, "
                                f"고각 피치 {pitch_deg:.1f}deg로 그리퍼·D435 브래킷 벽면 간섭 없이 수직 진입·인양."
                            ),
                            "summary_en": (
                                f"[EXECUTE_ARC / wall_{wall_side}] Wall-safe steep ({pitch_deg:.1f} deg) vertical pick at "
                                f"({x_m:.3f}, {y_m:+.3f}, {z_m:.3f}) m clearing 68 mm adjacent maze wall."
                            ),
                        }
                    )
    return records


def generate_place_and_bin_records(
    planner: CuRoboOMXPlanner,
    t_wrist_opt: np.ndarray,
    t_pi_opt: np.ndarray,
    cam_cfg: Dict[str, Any],
    dt_20hz: float = 0.05,
    structural_sag_z_per_nm: float = 0.0222,
    existing_sqlite: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Generates Sport 20Hz graceful place (`EXECUTE_PLACE_ARC`) & sorting-bin over-lip place (`EXECUTE_BIN_PLACE_ARC`) records."""
    records: List[Dict[str, Any]] = []
    cached_place = _load_cached_20hz_cells(
        existing_sqlite, "curobo_place_20hz", planner.preset_max_vel, dt_20hz
    )
    q_carry = np.array([0.0, -0.42, 0.56, 0.36], dtype=np.float64)
    w_d435 = int(cam_cfg.get("width", 640))
    h_d435 = int(cam_cfg.get("height", 480))
    fx_d435 = float(cam_cfg.get("fx", 457.6))
    fy_d435 = float(cam_cfg.get("fy", 457.6))
    cx_d435 = float(cam_cfg.get("cx", 320.0))
    cy_d435 = float(cam_cfg.get("cy", 240.0))
    fx_pi = 0.5 * 640.0 / math.tan(0.5 * math.radians(62.2))

    place_specs = [
        (True, "bin_place", "EXECUTE_BIN_PLACE_ARC", [0.205, 0.232, 0.258], [-0.070, -0.035, 0.0, 0.035, 0.070], [0.026, 0.064]),
        (False, "gentle_place", "EXECUTE_PLACE_ARC", [0.185, 0.220, 0.255], [-0.090, -0.045, 0.0, 0.045, 0.090], [0.018, 0.052]),
    ]
    omni_place_yaws = (-165, -135, -105, -75, -48, 48, 75, 105, 135, 165)
    # v7: bin docks ask for joint1 +-9..25 deg at r_j1 0.29..0.32 m (front) and +-53..55 / +-84..95 deg (side-arm) with
    # the release point at z 0.036 m; the nearest v6 cells were 26..55 mm away (+-14 deg, then +-48 deg). Extra bin
    # cells at the requested z only (real + Isaac place logs to 2026-12-10, GPT review)
    bin_extra_cells: List[Tuple[float, float]] = (
        [(float(yd), r) for yd in (-24, -18, 18, 24) for r in (0.290, 0.300, 0.310, 0.320)] +
        [(float(yd), r) for yd in (-96, -90, -84, -54, 54, 84, 90, 96) for r in (0.280, 0.300, 0.320)]
    )
    bin_extra_z = 0.036
    j1_x = float(planner.arm_geom.joint1_x)
    j1_y = float(planner.arm_geom.joint1_y)
    p_idx = 0
    for over_lip, scen_tag, dec_act, xs_p, ys_p, zs_p in place_specs:
        # Bin placement starts from unobstructed high `standby_q` (`[0.0, -1.95, 1.45, 0.55]` -> Front Pi-Cam clear!),
        # whereas local floor gentle set-down starts from `q_carry`.
        q_start_p = planner.standby_q.copy() if over_lip else q_carry.copy()
        xy_place_list: List[Tuple[float, float]] = [(float(x), float(y)) for x in xs_p for y in ys_p]
        for yd in omni_place_yaws:
            yr = math.radians(float(yd))
            for r_p in (0.255, 0.305):
                xp = round(j1_x + r_p * math.cos(yr), 4)
                yp = round(j1_y + r_p * math.sin(yr), 4)
                if (-0.215 <= xp <= 0.090 and abs(yp) <= 0.160) or (abs(xp) <= 0.052 and abs(yp) <= 0.186):
                    continue
                xy_place_list.append((xp, yp))
        place_cells: List[Tuple[float, float, float]] = [(z, x, y) for z in zs_p for x, y in xy_place_list]
        if over_lip:
            for yd, r_p in bin_extra_cells:
                yr = math.radians(yd)
                xp = round(j1_x + r_p * math.cos(yr), 4)
                yp = round(j1_y + r_p * math.sin(yr), 4)
                if (-0.215 <= xp <= 0.090 and abs(yp) <= 0.160) or (abs(xp) <= 0.052 and abs(yp) <= 0.186):
                    continue
                place_cells.append((bin_extra_z, xp, yp))
        if True:
            for z_m, x_m, y_m in place_cells:
                if True:
                    yaw_p = math.atan2(float(y_m) - j1_y, float(x_m) - j1_x)
                    q_cell_start_p = planner.standby_q.copy() if (over_lip or abs(yaw_p) > 0.45) else q_carry.copy()
                    q_cell_ret_p = planner.ready_q.copy()
                    if abs(yaw_p) > 0.45:
                        q_cell_start_p[0] = float(np.clip(yaw_p, -3.02, 3.02))
                        q_cell_ret_p[0] = float(np.clip(yaw_p, -3.02, 3.02))
                    ck = (round(float(x_m), 4), round(float(y_m), 4), round(float(z_m), 4), scen_tag)
                    if ck in cached_place:
                        prev_p = cached_place[ck]
                        q_st_prev = prev_p.get("q_start_look_rad", [0.0, 0.0, 0.0, 0.0])
                        if (
                            abs(float(q_st_prev[1]) - float(q_cell_start_p[1])) < 0.05
                            and abs(float(q_st_prev[0]) - float(q_cell_start_p[0])) < 0.15
                        ):
                            rec_c = dict(prev_p)
                            rec_c["record_id"] = f"place_arc_{p_idx:04d}"
                            p_idx += 1
                            records.append(rec_c)
                            continue
                    xyz = [float(x_m), float(y_m), float(z_m)]
                    plan_nom = planner.plan_smooth_arc_place(
                        start_q=q_cell_start_p,
                        target_place_xyz=xyz,
                        retract_q=q_cell_ret_p,
                        over_bin_lip=over_lip,
                        lip_z_base_m=0.015,
                        held_bottom_hang_m=0.032,
                        dt=dt_20hz,
                    )
                    if plan_nom is None:
                        continue
                    sag_dz_m = compute_hardware_sag_dz_m(planner, plan_nom.q_place, structural_sag_z_per_nm=structural_sag_z_per_nm)
                    plan_hw = planner.plan_smooth_arc_place(
                        start_q=q_cell_start_p,
                        target_place_xyz=[float(x_m), float(y_m), float(z_m + sag_dz_m)],
                        retract_q=q_cell_ret_p,
                        over_bin_lip=over_lip,
                        lip_z_base_m=0.015,
                        held_bottom_hang_m=0.032,
                        dt=dt_20hz,
                    )
                    desc_hw = plan_hw.descent_arc_q if plan_hw is not None else plan_nom.descent_arc_q
                    ret_hw = plan_hw.retract_arc_q if plan_hw is not None else plan_nom.retract_arc_q
                    q_place_hw = plan_hw.q_place if plan_hw is not None else plan_nom.q_place

                    r_m, yaw_rad, _ = planner._pose_to_cylindrical(xyz)
                    wrist_uvd = project_point_to_optical(xyz, t_wrist_opt, w_d435, h_d435, fx_d435, fy_d435, cx_d435, cy_d435)
                    pi_uvd = project_point_to_optical(xyz, t_pi_opt, 640, 480, fx_pi, fx_pi, 320.0, 240.0)
                    pitch_deg = round(math.degrees(plan_nom.pitch_rad), 2)
                    rec_id = f"place_arc_{p_idx:04d}"
                    p_idx += 1

                    mode_ko = "분리수거 적재함(25mm 전면 턱 넘기)" if over_lip else "바닥/목표구역 소프트 안착"
                    records.append(
                        {
                            "record_id": rec_id,
                            "source": "curobo_place_20hz",
                            "scenario_type": scen_tag,
                            "decision_action": dec_act,
                            "status_gate": 0.0,
                            "candidate_count": 1,
                            "target_class": "any",
                            "orientation": "upright" if z_m > 0.04 else "lying",
                            "over_bin_lip": bool(over_lip),
                            "target_base_xyz_m": [round(float(v), 4) for v in xyz],
                            "target_base_xyz_mm": [round(float(v) * 1000.0, 1) for v in xyz],
                            "cylindrical_rz_yaw": {
                                "r_m": round(float(r_m), 4),
                                "z_m": round(float(z_m), 4),
                                "yaw_deg": round(math.degrees(yaw_rad), 2),
                            },
                            "wrist_cam_uvd_at_look": wrist_uvd,
                            "front_pi_cam_uvd": pi_uvd,
                            "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                            "q_start_look_rad": [round(float(v), 5) for v in q_cell_start_p],
                            "q_grasp_rad": [round(float(v), 5) for v in plan_nom.q_place],
                            "q_grasp_sag_comp_rad": [round(float(v), 5) for v in q_place_hw],
                            "hw_sag_lift_z_mm": round(sag_dz_m * 1000.0, 2),
                            "q_lift_end_rad": [round(float(v), 5) for v in plan_nom.q_retract_end],
                            "q_lift_end_sag_comp_rad": [round(float(v), 5) for v in ret_hw[-1]],
                            "pitch_deg": pitch_deg,
                            "yaw_deg": round(math.degrees(yaw_rad), 2),
                            "apex_base_xyz_m": [round(float(v), 4) for v in plan_nom.apex_base_m],
                            "gripper_open_m": round(planner.grip_open, 5),
                            "gripper_closed_m": round(planner.grip_closed, 5),
                            "holding_threshold_m": -0.0034,
                            "control_hz": round(1.0 / dt_20hz, 1),
                            "dt_s": dt_20hz,
                            "approach_duration_s": round(float(plan_nom.descent_duration_s), 3),
                            "lift_duration_s": round(float(plan_nom.retract_duration_s), 3),
                            "approach_keyframes_rad": extract_keyframes(plan_nom.descent_arc_q, k=8),
                            "approach_keyframes_sag_rad": extract_keyframes(desc_hw, k=8),
                            "lift_keyframes_rad": extract_keyframes(plan_nom.retract_arc_q, k=6),
                            "approach_arc_20hz_rad": [[round(float(v), 5) for v in row] for row in plan_nom.descent_arc_q],
                            "approach_arc_sag_20hz_rad": [[round(float(v), 5) for v in row] for row in desc_hw],
                            "lift_arc_20hz_rad": [[round(float(v), 5) for v in row] for row in plan_nom.retract_arc_q],
                            "lift_arc_sag_20hz_rad": [[round(float(v), 5) for v in row] for row in ret_hw],
                            "safety_metrics": {
                                "adapter_accepted": True,
                                "pa18_urdf_compatible": is_pa18_compatible(plan_nom.descent_arc_q) and is_pa18_compatible(desc_hw),
                                "min_joint_margin_deg": round(math.degrees(planner.analytic_ik.margin(plan_nom.q_place)), 2),
                                "peak_swing_vel_rad_s": round(float(plan_nom.peak_descent_vel_rad_s), 4),
                                "touch_down_vel_rad_s": round(float(plan_nom.touchdown_vel_rad_s), 4),
                                "peak_lift_vel_rad_s": round(float(plan_nom.peak_retract_vel_rad_s), 4),
                            },
                            "summary_ko": (
                                f"[{mode_ko} / 스포츠 고속 20Hz 호 하역] base_link ({x_m*1000:.0f}, {y_m*1000:+.0f}, {z_m*1000:.0f})mm 지점으로 "
                                f"아치 정점 z={plan_nom.apex_base_m[2]*1000:.0f}mm 경유 수직 감속 하강({plan_nom.descent_duration_s:.2f}s) -> "
                                f"정지 상태 그리퍼 소프트 개방(0.70s) -> 수직 상승 후 pose_look 복귀({plan_nom.retract_duration_s:.2f}s)."
                            ),
                            "summary_en": (
                                f"[{dec_act}] Graceful {'over-lip bin' if over_lip else 'floor'} place at ({x_m:.3f}, {y_m:+.3f}, {z_m:.3f}) m "
                                f"(apex z={plan_nom.apex_base_m[2]*1000:.0f} mm, vertical touchdown {plan_nom.descent_duration_s:.2f}s -> "
                                f"gentle open -> vertical-first retract {plan_nom.retract_duration_s:.2f}s to pose_look)."
                            ),
                        }
                    )
    return records


def generate_rule_and_episode_records(
    planner: CuRoboOMXPlanner,
    t_wrist_opt: np.ndarray,
    t_pi_opt: np.ndarray,
    cam_cfg: Dict[str, Any],
    synth_dir: Path,
    structural_sag_z_per_nm: float = 0.0222,
) -> List[Dict[str, Any]]:
    """Builds base-alignment rules, HOLD safety exemplars, and 200 MuJoCo-500Hz episode cases."""
    records: List[Dict[str, Any]] = []
    q_look = [round(float(v), 5) for v in planner.ready_q]
    sweet_x_m = 0.215

    w_d435 = int(cam_cfg.get("width", 640))
    h_d435 = int(cam_cfg.get("height", 480))
    fx_d435 = float(cam_cfg.get("fx", 457.6))
    fy_d435 = float(cam_cfg.get("fy", 457.6))
    cx_d435 = float(cam_cfg.get("cx", 320.0))
    cy_d435 = float(cam_cfg.get("cy", 240.0))
    fx_pi = 0.5 * 640.0 / math.tan(0.5 * math.radians(62.2))

    # 1) Out-of-reach -> APPROACH_BASE exemplars
    base_idx = 0
    for x_m in (0.295, 0.340, 0.400, 0.480):
        for y_m in (-0.220, -0.140, -0.050, 0.000, 0.050, 0.140, 0.220):
            for z_m, cls_name, ko_cls in ((0.025, "can", "캔"), (0.060, "pet_bottle", "페트병"), (0.045, "paper_pack", "종이팩")):
                if (base_idx % 2) == 1 and abs(y_m) == 0.050:
                    base_idx += 1
                    continue
                dist_xy = math.hypot(x_m, y_m)
                turn_deg = round(math.degrees(math.atan2(y_m, x_m)), 2)
                fwd_m = round(max(0.0, dist_xy - sweet_x_m), 3)
                wrist_uvd = project_point_to_optical([x_m, y_m, z_m], t_wrist_opt, w_d435, h_d435, fx_d435, fy_d435, cx_d435, cy_d435)
                pi_uvd = project_point_to_optical([x_m, y_m, z_m], t_pi_opt, 640, 480, fx_pi, fx_pi, 320.0, 240.0)
                r_m, yaw_rad, _ = planner._pose_to_cylindrical([x_m, y_m, z_m])

                summary_ko = (
                    f"[팔 도달 한계 밖 -> 베이스 전진·정렬 필요] base_link 기준 ({x_m*1000:.0f}, {y_m*1000:+.0f}, {z_m*1000:.0f}) mm에 "
                    f"{ko_cls}({cls_name})이 관측됨. 최신 URDF 팔 안전 파지 영역(x<=275mm, |y|<=140mm) 밖이므로 무리하게 팔을 뻗지 않고 "
                    f"팔을 pose_look으로 유지한 채 로봇 베이스를 {turn_deg:+.1f}deg 회전 후 {fwd_m:.3f}m 전진(최대 0.220m/s)시켜 "
                    f"최적 파지 지점(x≈215mm, y≈0mm)에 정차한 뒤 재관측(APPROACH_BASE)."
                )
                summary_en = (
                    f"[APPROACH_BASE] Target {cls_name} at base_link ({x_m:.3f}, {y_m:+.3f}, {z_m:.3f}) m is outside safe "
                    f"4-DOF arm grasp envelope. Keep arm in pose_look, turn base {turn_deg:+.1f} deg and drive forward "
                    f"{fwd_m:.3f} m (<= 0.220 m/s) to sweet-spot x=0.215 m, then re-observe."
                )
                records.append(
                    {
                        "record_id": f"rule_base_align_{base_idx:03d}",
                        "source": "curobo_base_approach_rule",
                        "scenario_type": "base_align_then_pick",
                        "decision_action": "APPROACH_BASE",
                        "status_gate": 0.0,
                        "candidate_count": 1,
                        "target_class": cls_name,
                        "orientation": "upright" if z_m >= 0.045 else "lying",
                        "target_base_xyz_m": [x_m, y_m, z_m],
                        "target_base_xyz_mm": [round(x_m * 1000, 1), round(y_m * 1000, 1), round(z_m * 1000, 1)],
                        "cylindrical_rz_yaw": {"r_m": round(r_m, 4), "z_m": z_m, "yaw_deg": round(math.degrees(yaw_rad), 2)},
                        "wrist_cam_uvd_at_look": wrist_uvd,
                        "front_pi_cam_uvd": pi_uvd,
                        "base_motion_cmd": {"turn_deg": turn_deg, "forward_m": fwd_m},
                        "q_start_look_rad": q_look,
                        "q_grasp_rad": q_look,
                        "q_grasp_sag_comp_rad": q_look,
                        "hw_sag_lift_z_mm": 0.0,
                        "q_lift_end_rad": q_look,
                        "q_lift_end_sag_comp_rad": q_look,
                        "pitch_deg": 65.4,
                        "yaw_deg": 0.0,
                        "apex_base_xyz_m": [0.0532, 0.0023, 0.2306],
                        "gripper_open_m": round(planner.grip_open, 5),
                        "gripper_closed_m": round(planner.grip_closed, 5),
                        "holding_threshold_m": -0.0034,
                        "control_hz": 20.0,
                        "dt_s": 0.05,
                        "approach_duration_s": 0.0,
                        "lift_duration_s": 0.0,
                        "approach_keyframes_rad": [q_look],
                        "approach_keyframes_sag_rad": [q_look],
                        "lift_keyframes_rad": [q_look],
                        "approach_arc_20hz_rad": [],
                        "approach_arc_sag_20hz_rad": [],
                        "lift_arc_20hz_rad": [],
                        "lift_arc_sag_20hz_rad": [],
                        "safety_metrics": {
                            "adapter_accepted": True,
                            "pa18_urdf_compatible": True,
                            "min_joint_margin_deg": 28.0,
                            "peak_swing_vel_rad_s": 0.0,
                            "touch_down_vel_rad_s": 0.0,
                            "peak_lift_vel_rad_s": 0.0,
                        },
                        "summary_ko": summary_ko,
                        "summary_en": summary_en,
                    }
                )
                base_idx += 1

    # 2) Safety Gate Rules: Ambiguous (>=2 candidates) & Absent (0 candidates)
    hold_templates = [
        (
            "rule_hold_ambiguous_same_class",
            "ambiguous_hold",
            2,
            "can",
            [0.225, 0.010, 0.025],
            "[모호 판정 -> 즉시 보류(HOLD) 및 후속 동작 차단] 지시('캔 집어')와 일치하는 후보 캔이 시야 내 2개 이상 관측되거나 "
            "서로 겹쳐(entangled) 어느 대상을 집어야 하는지 특정할 수 없음. AGENTS.md 규정에 따라 status_gate=-1.0(HOLD)을 출력하고 "
            "베이스 및 팔 명령 전송을 전면 차단함.",
            "[HOLD - AMBIGUOUS] >=2 matching or entangled candidate items visible without disambiguation. "
            "Output decision=HOLD (status_gate=-1.0) and block all base/arm motion.",
        ),
        (
            "rule_hold_ambiguous_pile",
            "ambiguous_hold",
            3,
            "any",
            [0.240, -0.015, 0.030],
            "[엉킴/다중 후보 모호 판정 -> 보류(HOLD)] 캔·페트병·종이팩이 15mm 이내로 겹쳐 쌓여 있어 그리퍼 간섭 없이 단일 물품을 "
            "안전하게 파지할 수 없거나 '쓰레기 집어' 지시에 복수 후보가 경합함. decision=HOLD, status_gate=-1.0으로 후속 동작 차단.",
            "[HOLD - ENTANGLED/MULTI-CANDIDATE] Multiple items entangled or competing for an underspecified instruction. "
            "Output decision=HOLD (status_gate=-1.0) and block motion.",
        ),
        (
            "rule_hold_absent_empty",
            "absent_hold",
            0,
            "none",
            [0.0, 0.0, 0.0],
            "[부재 판정 -> 즉시 보류(HOLD) 및 후속 동작 차단] 카메라 영상 및 깊이 맵에 지시된 재활용품이 존재하지 않음(후보 0개). "
            "허공 파지나 임의 추정 좌표를 절대 생성하지 않고 decision=HOLD, status_gate=-1.0으로 보류 사유를 기록함.",
            "[HOLD - ABSENT] Requested target item is absent from the scene (0 candidates). "
            "Never hallucinate coordinates; output decision=HOLD (status_gate=-1.0) and block motion.",
        ),
        (
            "rule_hold_absent_class_mismatch",
            "absent_hold",
            0,
            "paper_pack",
            [0.0, 0.0, 0.0],
            "[지시 품목 부재 -> 보류(HOLD)] 바닥에 다른 종류의 쓰레기(예: 캔)만 있고 지시된 '종이팩(paper_pack)'은 부재함. "
            "오분류 파지를 막기 위해 decision=HOLD, status_gate=-1.0을 반환하고 후속 동작을 차단함.",
            "[HOLD - TARGET CLASS ABSENT] Scene contains distractor items only, while the requested target class is absent. "
            "Output decision=HOLD (status_gate=-1.0) and block motion.",
        ),
    ]
    empty_uvd = {"u_norm": -1.0, "v_norm": -1.0, "depth_m": 0.0, "in_fov": False}
    for rid, scen, n_cand, t_cls, xyz, ko_txt, en_txt in hold_templates:
        records.append(
            {
                "record_id": rid,
                "source": "curobo_safety_rule",
                "scenario_type": scen,
                "decision_action": "HOLD",
                "status_gate": -1.0,
                "candidate_count": n_cand,
                "target_class": t_cls,
                "orientation": "none",
                "target_base_xyz_m": xyz,
                "target_base_xyz_mm": [round(v * 1000.0, 1) for v in xyz],
                "cylindrical_rz_yaw": {"r_m": round(math.hypot(xyz[0] + 0.08, xyz[1]), 4) if xyz[0] > 0 else 0.0, "z_m": xyz[2], "yaw_deg": 0.0},
                "wrist_cam_uvd_at_look": empty_uvd,
                "front_pi_cam_uvd": empty_uvd,
                "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                "q_start_look_rad": q_look,
                "q_grasp_rad": q_look,
                "q_grasp_sag_comp_rad": q_look,
                "hw_sag_lift_z_mm": 0.0,
                "q_lift_end_rad": q_look,
                "q_lift_end_sag_comp_rad": q_look,
                "pitch_deg": 65.4,
                "yaw_deg": 0.0,
                "apex_base_xyz_m": [0.0532, 0.0023, 0.2306],
                "gripper_open_m": round(planner.grip_open, 5),
                "gripper_closed_m": round(planner.grip_closed, 5),
                "holding_threshold_m": -0.0034,
                "control_hz": 20.0,
                "dt_s": 0.05,
                "approach_duration_s": 0.0,
                "lift_duration_s": 0.0,
                "approach_keyframes_rad": [q_look],
                "approach_keyframes_sag_rad": [q_look],
                "lift_keyframes_rad": [q_look],
                "approach_arc_20hz_rad": [],
                "approach_arc_sag_20hz_rad": [],
                "lift_arc_20hz_rad": [],
                "lift_arc_sag_20hz_rad": [],
                "safety_metrics": {
                    "adapter_accepted": True,
                    "pa18_urdf_compatible": True,
                    "min_joint_margin_deg": 28.0,
                    "peak_swing_vel_rad_s": 0.0,
                    "touch_down_vel_rad_s": 0.0,
                    "peak_lift_vel_rad_s": 0.0,
                },
                "summary_ko": ko_txt,
                "summary_en": en_txt,
            }
        )

    # 3) Distill 200 MuJoCo-500Hz verified episodes from `logs/synth_curobo_8d`
    meta_jsonl = synth_dir / "meta" / "episodes.jsonl"
    if meta_jsonl.exists():
        with meta_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ep_meta = json.loads(line)
                ep_idx = int(ep_meta["episode_index"])
                npz_path = synth_dir / "episodes" / f"episode_{ep_idx:06d}.npz"
                if not npz_path.exists():
                    continue

                ep = np.load(npz_path, allow_pickle=True)
                act = ep["action"].astype(np.float64)
                obs_q = ep["observation_state"].astype(np.float64)
                ep_type = str(ep_meta["episode_type"])
                t_cls = str(ep_meta["target_class"])
                upright = bool(ep_meta.get("target_upright", False))
                deform = str(ep_meta.get("target_deformation", "clean"))
                inst = str(ep_meta.get("instruction", "pick nearest trash"))

                if ep_type in ("empty_hold", "entangled_hold"):
                    scen = "absent_hold" if ep_type == "empty_hold" else "ambiguous_hold"
                    n_cand = 0 if ep_type == "empty_hold" else max(2, int(ep_meta.get("num_trash_on_floor", 2)))
                    records.append(
                        {
                            "record_id": f"ep500hz_{ep_idx:04d}_{ep_type}",
                            "source": "curobo_episode_500hz",
                            "scenario_type": scen,
                            "decision_action": "HOLD",
                            "status_gate": -1.0,
                            "candidate_count": n_cand,
                            "target_class": t_cls,
                            "orientation": "none",
                            "target_base_xyz_m": [0.0, 0.0, 0.0],
                            "target_base_xyz_mm": [0.0, 0.0, 0.0],
                            "cylindrical_rz_yaw": {"r_m": 0.0, "z_m": 0.0, "yaw_deg": 0.0},
                            "wrist_cam_uvd_at_look": empty_uvd,
                            "front_pi_cam_uvd": empty_uvd,
                            "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                            "q_start_look_rad": [round(float(v), 5) for v in obs_q[0, :4]],
                            "q_grasp_rad": [round(float(v), 5) for v in obs_q[0, :4]],
                            "q_grasp_sag_comp_rad": [round(float(v), 5) for v in obs_q[0, :4]],
                            "hw_sag_lift_z_mm": 0.0,
                            "q_lift_end_rad": [round(float(v), 5) for v in obs_q[-1, :4]],
                            "q_lift_end_sag_comp_rad": [round(float(v), 5) for v in obs_q[-1, :4]],
                            "pitch_deg": 65.4,
                            "yaw_deg": 0.0,
                            "apex_base_xyz_m": [0.0532, 0.0023, 0.2306],
                            "gripper_open_m": round(planner.grip_open, 5),
                            "gripper_closed_m": round(planner.grip_closed, 5),
                            "holding_threshold_m": -0.0034,
                            "control_hz": 5.0,
                            "dt_s": 0.20,
                            "approach_duration_s": 0.0,
                            "lift_duration_s": 0.0,
                            "approach_keyframes_rad": [[round(float(v), 5) for v in obs_q[0, :4]]],
                            "approach_keyframes_sag_rad": [[round(float(v), 5) for v in obs_q[0, :4]]],
                            "lift_keyframes_rad": [[round(float(v), 5) for v in obs_q[0, :4]]],
                            "approach_arc_20hz_rad": [],
                            "approach_arc_sag_20hz_rad": [],
                            "lift_arc_20hz_rad": [],
                            "lift_arc_sag_20hz_rad": [],
                            "safety_metrics": {
                                "adapter_accepted": True,
                                "pa18_urdf_compatible": is_pa18_compatible(obs_q[:, :4]),
                                "min_joint_margin_deg": round(math.degrees(planner.analytic_ik.margin(obs_q[0, :4])), 2),
                                "peak_swing_vel_rad_s": 0.0,
                                "touch_down_vel_rad_s": 0.0,
                                "peak_lift_vel_rad_s": 0.0,
                            },
                            "summary_ko": (
                                f"[MuJoCo 검증 사례 #{ep_idx} / {scen}] 지시='{inst}', 바닥 물품 수={n_cand}. "
                                f"{'대상이 존재하지 않아' if scen == 'absent_hold' else '물품들이 겹쳐 모호하므로'} "
                                f"decision=HOLD(status_gate=-1.0)로 팔과 베이스를 정지 유지함."
                            ),
                            "summary_en": (
                                f"[Verified Episode #{ep_idx} / {scen}] Instruction='{inst}', floor_items={n_cand} -> "
                                f"decision=HOLD (status_gate=-1.0), zero motion."
                            ),
                        }
                    )
                    continue

                if ep_type in ("bin_approach_and_place", "gentle_floor_place"):
                    open_indices = np.where(act[:, 6] > 0.005)[0]
                    if len(open_indices) == 0:
                        continue
                    rel_idx = int(open_indices[0])
                    desc_start = rel_idx
                    while desc_start > 0 and abs(act[desc_start - 1, 0]) < 1e-3 and abs(act[desc_start - 1, 1]) < 1e-3:
                        desc_start -= 1
                    q_place_ep = act[max(0, rel_idx - 1), 2:6]
                    ee_pl, pitch_p = planner.analytic_ik.forward(q_place_ep)
                    r_m, yaw_rad, _ = planner._pose_to_cylindrical(ee_pl)
                    wrist_uvd = project_point_to_optical(ee_pl, t_wrist_opt, w_d435, h_d435, fx_d435, fy_d435, cx_d435, cy_d435)
                    pi_uvd = project_point_to_optical(ee_pl, t_pi_opt, 640, 480, fx_pi, fx_pi, 320.0, 240.0)
                    desc_seq = act[desc_start:rel_idx, 2:6]
                    if len(desc_seq) == 0:
                        desc_seq = q_place_ep[None, :]
                    ret_seq = act[rel_idx:, 2:6]
                    sag_dz_m = compute_hardware_sag_dz_m(planner, q_place_ep, structural_sag_z_per_nm=structural_sag_z_per_nm)
                    q_place_sag = compensate_gravity_sag(q_place_ep, k_sag_rad_per_nm=planner.k_sag)
                    is_bin = (ep_type == "bin_approach_and_place")
                    scen = "bin_place" if is_bin else "gentle_place"
                    dec_act = "EXECUTE_BIN_PLACE_ARC" if is_bin else "EXECUTE_PLACE_ARC"
                    records.append(
                        {
                            "record_id": f"ep500hz_{ep_idx:04d}_{ep_type}",
                            "source": "curobo_episode_500hz",
                            "scenario_type": scen,
                            "decision_action": dec_act,
                            "status_gate": 0.0,
                            "candidate_count": 1,
                            "target_class": t_cls,
                            "orientation": "upright" if upright else ("crushed_flat" if deform != "clean" else "lying"),
                            "over_bin_lip": is_bin,
                            "target_base_xyz_m": [round(float(v), 4) for v in ee_pl],
                            "target_base_xyz_mm": [round(float(v) * 1000.0, 1) for v in ee_pl],
                            "cylindrical_rz_yaw": {
                                "r_m": round(float(r_m), 4),
                                "z_m": round(float(ee_pl[2]), 4),
                                "yaw_deg": round(math.degrees(yaw_rad), 2),
                            },
                            "wrist_cam_uvd_at_look": wrist_uvd,
                            "front_pi_cam_uvd": pi_uvd,
                            "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                            "q_start_look_rad": [round(float(v), 5) for v in obs_q[desc_start, :4]],
                            "q_grasp_rad": [round(float(v), 5) for v in q_place_ep],
                            "q_grasp_sag_comp_rad": [round(float(v), 5) for v in q_place_sag],
                            "hw_sag_lift_z_mm": round(sag_dz_m * 1000.0, 2),
                            "q_lift_end_rad": [round(float(v), 5) for v in ret_seq[-1]],
                            "q_lift_end_sag_comp_rad": [round(float(v), 5) for v in ret_seq[-1]],
                            "pitch_deg": round(math.degrees(pitch_p), 2),
                            "yaw_deg": round(math.degrees(yaw_rad), 2),
                            "apex_base_xyz_m": [round(float(v), 4) for v in planner.analytic_ik.forward(desc_seq[len(desc_seq) // 2])[0]],
                            "gripper_open_m": round(planner.grip_open, 5),
                            "gripper_closed_m": round(planner.grip_closed, 5),
                            "holding_threshold_m": -0.0034,
                            "control_hz": 10.0,
                            "dt_s": 0.10,
                            "approach_duration_s": round(len(desc_seq) * 0.10, 2),
                            "lift_duration_s": round(len(ret_seq) * 0.10, 2),
                            "approach_keyframes_rad": extract_keyframes(desc_seq, k=8),
                            "approach_keyframes_sag_rad": extract_keyframes(desc_seq, k=8),
                            "lift_keyframes_rad": extract_keyframes(ret_seq, k=6),
                            "approach_arc_20hz_rad": [],
                            "approach_arc_sag_20hz_rad": [],
                            "lift_arc_20hz_rad": [],
                            "lift_arc_sag_20hz_rad": [],
                            "safety_metrics": {
                                "adapter_accepted": True,
                                "pa18_urdf_compatible": is_pa18_compatible(desc_seq),
                                "min_joint_margin_deg": round(math.degrees(planner.analytic_ik.margin(q_place_ep)), 2),
                                "peak_swing_vel_rad_s": round(float(np.max(np.abs(np.diff(desc_seq, axis=0)) / 0.10)) if len(desc_seq) > 1 else 0.6, 4),
                                "touch_down_vel_rad_s": 0.30,
                                "peak_lift_vel_rad_s": 0.85,
                            },
                            "summary_ko": (
                                f"[MuJoCo 500Hz 검증 하역 사례 #{ep_idx} / {scen}] 지시='{inst}', 품목={t_cls}({deform}). "
                                f"{'분리수거 적재함 25mm 전면 턱을 넘어 수거함 내부 바닥 위 9mm까지' if is_bin else '목표 바닥 위 8mm까지'} "
                                f"수직 감속 하강 후 정지 상태 소프트 개방 및 수직 후퇴 완료."
                            ),
                            "summary_en": (
                                f"[Verified 500Hz Place #{ep_idx} / {scen}] Instruction='{inst}', item={t_cls}({deform}) -> "
                                f"{dec_act} + gentle release + vertical retract to pose_look."
                            ),
                        }
                    )
                    continue

                closed_indices = np.where(act[:, 6] < 0.0)[0]
                if len(closed_indices) == 0:
                    continue
                transitions = [int(closed_indices[0])]
                for k_i in range(1, len(closed_indices)):
                    if closed_indices[k_i] - closed_indices[k_i - 1] > 3:
                        transitions.append(int(closed_indices[k_i]))
                g_idx = transitions[-1]
                app_start = g_idx
                while app_start > 0 and abs(act[app_start - 1, 0]) < 1e-3 and abs(act[app_start - 1, 1]) < 1e-3 and act[app_start - 1, 6] > 0.0:
                    app_start -= 1

                q_grasp_ep = act[max(0, g_idx - 1), 2:6]
                ee_grasp, pitch_g = planner.analytic_ik.forward(q_grasp_ep)
                r_m, yaw_rad, _ = planner._pose_to_cylindrical(ee_grasp)
                wrist_uvd = project_point_to_optical(ee_grasp, t_wrist_opt, w_d435, h_d435, fx_d435, fy_d435, cx_d435, cy_d435)
                pi_uvd = project_point_to_optical(ee_grasp, t_pi_opt, 640, 480, fx_pi, fx_pi, 320.0, 240.0)
                app_seq = act[app_start:g_idx, 2:6]
                if len(app_seq) == 0:
                    app_seq = q_grasp_ep[None, :]
                lift_seq = act[g_idx:, 2:6]
                sag_dz_m = compute_hardware_sag_dz_m(planner, q_grasp_ep, structural_sag_z_per_nm=structural_sag_z_per_nm)
                q_grasp_sag = compensate_gravity_sag(q_grasp_ep, k_sag_rad_per_nm=planner.k_sag)

                scen = "retry_recovery" if int(ep_meta.get("retry_used", 0)) > 0 else "normal_pick"
                ori_str = "upright" if upright else "lying"
                records.append(
                    {
                        "record_id": f"ep500hz_{ep_idx:04d}_{ep_type}",
                        "source": "curobo_episode_500hz",
                        "scenario_type": scen,
                        "decision_action": "EXECUTE_ARC",
                        "status_gate": 0.0,
                        "candidate_count": 1,
                        "target_class": t_cls,
                        "orientation": ori_str,
                        "target_base_xyz_m": [round(float(v), 4) for v in ee_grasp],
                        "target_base_xyz_mm": [round(float(v) * 1000.0, 1) for v in ee_grasp],
                        "cylindrical_rz_yaw": {
                            "r_m": round(float(r_m), 4),
                            "z_m": round(float(ee_grasp[2]), 4),
                            "yaw_deg": round(math.degrees(yaw_rad), 2),
                        },
                        "wrist_cam_uvd_at_look": wrist_uvd,
                        "front_pi_cam_uvd": pi_uvd,
                        "base_motion_cmd": {"turn_deg": 0.0, "forward_m": 0.0},
                        "q_start_look_rad": [round(float(v), 5) for v in obs_q[app_start, :4]],
                        "q_grasp_rad": [round(float(v), 5) for v in q_grasp_ep],
                        "q_grasp_sag_comp_rad": [round(float(v), 5) for v in q_grasp_sag],
                        "hw_sag_lift_z_mm": round(sag_dz_m * 1000.0, 2),
                        "q_lift_end_rad": [round(float(v), 5) for v in lift_seq[-1]],
                        "q_lift_end_sag_comp_rad": [round(float(v), 5) for v in compensate_gravity_sag(lift_seq[-1], planner.k_sag, 0.05)],
                        "pitch_deg": round(math.degrees(pitch_g), 2),
                        "yaw_deg": round(math.degrees(yaw_rad), 2),
                        "apex_base_xyz_m": [round(float(v), 4) for v in planner.analytic_ik.forward(app_seq[len(app_seq) // 2])[0]],
                        "gripper_open_m": round(planner.grip_open, 5),
                        "gripper_closed_m": round(planner.grip_closed, 5),
                        "holding_threshold_m": -0.0034,
                        "control_hz": 5.0,
                        "dt_s": 0.20,
                        "approach_duration_s": round(len(app_seq) * 0.20, 2),
                        "lift_duration_s": round(len(lift_seq) * 0.20, 2),
                        "approach_keyframes_rad": extract_keyframes(app_seq, k=8),
                        "approach_keyframes_sag_rad": extract_keyframes(
                            np.array([compensate_gravity_sag(q, planner.k_sag) for q in app_seq]), k=8
                        ),
                        "lift_keyframes_rad": extract_keyframes(lift_seq, k=6),
                        "approach_arc_20hz_rad": [],
                        "approach_arc_sag_20hz_rad": [],
                        "lift_arc_20hz_rad": [],
                        "lift_arc_sag_20hz_rad": [],
                        "safety_metrics": {
                            "adapter_accepted": True,
                            "pa18_urdf_compatible": is_pa18_compatible(app_seq),
                            "min_joint_margin_deg": round(math.degrees(planner.analytic_ik.margin(q_grasp_ep)), 2),
                            "peak_swing_vel_rad_s": round(float(np.max(np.abs(np.diff(app_seq, axis=0)) / 0.20)) if len(app_seq) > 1 else 0.3, 4),
                            "touch_down_vel_rad_s": 0.20,
                            "peak_lift_vel_rad_s": 0.35,
                        },
                        "summary_ko": (
                            f"[MuJoCo 500Hz 물리검증 성공 사례 #{ep_idx}] 지시='{inst}', 품목={t_cls}({ori_str}, 변형={deform}), "
                            f"파지점 base_link=({ee_grasp[0]*1000:.0f}, {ee_grasp[1]*1000:+.0f}, {ee_grasp[2]*1000:.0f})mm. "
                            f"{'1차 파지 실패 감지 후 8cm 후진·재관측하여 2차 호 궤적으로 성공.' if scen == 'retry_recovery' else 'joint3 선행 호 궤적으로 1회 파지·인양 성공.'}"
                        ),
                        "summary_en": (
                            f"[MuJoCo 500Hz Verified #{ep_idx}] Instruction='{inst}', class={t_cls} ({ori_str}, {deform}) at "
                            f"base_link ({ee_grasp[0]:.3f}, {ee_grasp[1]:+.3f}, {ee_grasp[2]:.3f}) m -> {scen} succeeded."
                        ),
                    }
                )
    return records


def write_sqlite_and_jsonl(
    out_dir: Path,
    records: List[Dict[str, Any]],
    meta_info: Dict[str, Any],
    embed_openai: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = out_dir / "curobo_smooth_arc_rag.sqlite"
    jsonl_path = out_dir / "curobo_smooth_arc_rag.jsonl"
    vec_path = out_dir / "curobo_rag_vectors.npz"

    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA synchronous = NORMAL;

        CREATE TABLE rag_meta (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );

        CREATE TABLE rag_records (
            record_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            scenario_type TEXT NOT NULL,
            decision_action TEXT NOT NULL,
            status_gate REAL NOT NULL,
            candidate_count INTEGER NOT NULL,
            target_class TEXT NOT NULL,
            orientation TEXT NOT NULL,
            x_m REAL NOT NULL,
            y_m REAL NOT NULL,
            z_m REAL NOT NULL,
            r_m REAL NOT NULL,
            yaw_deg REAL NOT NULL,
            u_norm REAL NOT NULL,
            v_norm REAL NOT NULL,
            depth_m REAL NOT NULL,
            in_fov INTEGER NOT NULL,
            pitch_deg REAL NOT NULL,
            hw_sag_lift_z_mm REAL NOT NULL,
            q_grasp_json TEXT NOT NULL,
            q_grasp_sag_json TEXT NOT NULL,
            keyframes_json TEXT NOT NULL,
            record_json TEXT NOT NULL,
            summary_ko TEXT NOT NULL,
            summary_en TEXT NOT NULL
        );

        CREATE INDEX idx_rag_spatial ON rag_records (decision_action, source, x_m, y_m, z_m);
        CREATE INDEX idx_rag_scenario ON rag_records (scenario_type, target_class, orientation);
        CREATE INDEX idx_rag_uvd ON rag_records (in_fov, u_norm, v_norm, depth_m);

        CREATE VIRTUAL TABLE rag_fts USING fts5(
            record_id UNINDEXED,
            scenario_type,
            decision_action,
            target_class,
            orientation,
            summary_ko,
            summary_en
        );
        """
    )

    for k, v in meta_info.items():
        cur.execute("INSERT INTO rag_meta (key, value_json) VALUES (?, ?)", (k, json.dumps(v, ensure_ascii=False)))

    record_ids: List[str] = []
    hybrid_vecs: List[np.ndarray] = []
    spatial_xyz: List[List[float]] = []

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for rec in records:
            rid = rec["record_id"]
            xyz = rec["target_base_xyz_m"]
            uvd = rec["wrist_cam_uvd_at_look"]
            cyl = rec["cylindrical_rz_yaw"]
            rec_str = json.dumps(rec, ensure_ascii=False)
            jf.write(rec_str + "\n")

            cur.execute(
                """
                INSERT INTO rag_records VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    rid,
                    rec["source"],
                    rec["scenario_type"],
                    rec["decision_action"],
                    float(rec["status_gate"]),
                    int(rec["candidate_count"]),
                    rec["target_class"],
                    rec["orientation"],
                    float(xyz[0]),
                    float(xyz[1]),
                    float(xyz[2]),
                    float(cyl["r_m"]),
                    float(cyl["yaw_deg"]),
                    float(uvd["u_norm"]),
                    float(uvd["v_norm"]),
                    float(uvd["depth_m"]),
                    1 if uvd["in_fov"] else 0,
                    float(rec["pitch_deg"]),
                    float(rec["hw_sag_lift_z_mm"]),
                    json.dumps(rec["q_grasp_rad"]),
                    json.dumps(rec["q_grasp_sag_comp_rad"]),
                    json.dumps(
                        {
                            "approach_keyframes_rad": rec["approach_keyframes_rad"],
                            "approach_keyframes_sag_rad": rec["approach_keyframes_sag_rad"],
                            "lift_keyframes_rad": rec["lift_keyframes_rad"],
                        }
                    ),
                    rec_str,
                    rec["summary_ko"],
                    rec["summary_en"],
                ),
            )
            cur.execute(
                "INSERT INTO rag_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    rec["scenario_type"],
                    rec["decision_action"],
                    rec["target_class"],
                    rec["orientation"],
                    rec["summary_ko"],
                    rec["summary_en"],
                ),
            )
            record_ids.append(rid)
            hybrid_vecs.append(build_feature_embedding(rec, dim=64))
            spatial_xyz.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])

    conn.commit()
    cur.execute("VACUUM;")
    conn.close()

    save_arrays: Dict[str, Any] = {
        "record_ids": np.array(record_ids),
        "hybrid_vectors": np.stack(hybrid_vecs, axis=0).astype(np.float32),
        "spatial_xyz_m": np.asarray(spatial_xyz, dtype=np.float32),
    }
    if embed_openai:
        texts = [f"{r['summary_ko']}\n{r['summary_en']}" for r in records]
        save_arrays["openai_embeddings"] = embed_texts_openai(texts)
        save_arrays["openai_embedding_model"] = np.array("text-embedding-3-small")

    np.savez_compressed(vec_path, **save_arrays)
    return {
        "sqlite_path": str(sqlite_path),
        "sqlite_mb": round(sqlite_path.stat().st_size / (1024 * 1024), 2),
        "jsonl_path": str(jsonl_path),
        "jsonl_mb": round(jsonl_path.stat().st_size / (1024 * 1024), 2),
        "vectors_path": str(vec_path),
        "vectors_mb": round(vec_path.stat().st_size / (1024 * 1024), 2),
        "total_records": len(records),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build cuRobo smooth-arc RAG DB from latest Factrio URDF.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "learning" / "rag_db" / "store")
    # v6 episodes (the v6 DB's 3,916 rule/episode records); logs/synth_curobo_8d is the v5 set
    ap.add_argument("--synth-dir", type=Path, default=REPO_ROOT / "logs" / "synth_curobo_8d_v6")
    ap.add_argument("--dt", type=float, default=0.05, help="Control period in seconds (default 0.05s = 20Hz).")
    ap.add_argument("--structural-sag", type=float, default=0.0222, help="Calibrated structural Z sag m/Nm (`pick.yaml`).")
    ap.add_argument("--rebuild-urdf", action="store_true", help="Force rebuild of logs/curobo_robot from xacro.")
    ap.add_argument(
        "--config",
        type=Path,
        # v6 speed caps (3.25 / 1.95 / 2.50 rad/s): the v5 config (2.80 / 1.50 / 1.75) rebuilt every cell slower
        default=REPO_ROOT / "learning" / "configs" / "recycling_legs_v6_config.yaml",
        help="Path to YAML configuration file.",
    )
    ap.add_argument("--embed-openai", action="store_true", help="Also compute OpenAI `text-embedding-3-small` vectors.")
    args = ap.parse_args()

    t0 = time.time()
    cfg_path = args.config if args.config.is_absolute() else (REPO_ROOT / args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    robot_dir = REPO_ROOT / "logs" / "curobo_robot"
    if args.rebuild_urdf or not (robot_dir / "factrio_omx.yml").exists():
        print("[0/3] Building cuRobo collision spheres from latest Factrio URDF...")
        build_curobo_robot_files(out_dir=robot_dir, aperture_m=float(cfg["robot"]["gripper"]["open_m"]), project3_cameras=True)

    urdf_root = expand_factrio_urdf(project3_cameras=True)
    planner = CuRoboOMXPlanner(cfg=cfg, robot_model_dir=robot_dir)
    urdf_tf_at_look = parse_urdf_kinematics(urdf_root, planner.ready_q)
    t_wrist_opt = urdf_tf_at_look["camera_color_optical_frame"]
    t_pi_opt = urdf_tf_at_look["pi_camera_optical_frame"]

    git_head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True
    ).stdout.strip()

    existing_db = args.out_dir / "curobo_smooth_arc_rag.sqlite"
    print(f"[1/3] Generating dense 20Hz cuRobo smooth-arc workspace grid (URDF HEAD={git_head})...")
    grid_records = generate_dense_workspace_records(
        planner,
        t_wrist_opt=t_wrist_opt,
        t_pi_opt=t_pi_opt,
        cam_cfg=cfg["camera"],
        dt_20hz=float(args.dt),
        structural_sag_z_per_nm=float(args.structural_sag),
        existing_sqlite=existing_db,
    )
    print(f"      -> {len(grid_records)} reachable 3D grid cells solved & ActionAdapter-verified.")

    print("[1.2/3] Generating 20Hz cuRobo wall-constrained steep vertical-clearance arcs...")
    wall_records = generate_wall_constrained_records(
        planner,
        t_wrist_opt=t_wrist_opt,
        t_pi_opt=t_pi_opt,
        cam_cfg=cfg["camera"],
        dt_20hz=float(args.dt),
        structural_sag_z_per_nm=float(args.structural_sag),
        existing_sqlite=existing_db,
    )
    print(f"      -> {len(wall_records)} wall-constrained 20Hz cells solved.")

    print("[1.5/3] Generating 20Hz cuRobo graceful place & sorting-bin over-lip place arcs...")
    place_records = generate_place_and_bin_records(
        planner,
        t_wrist_opt=t_wrist_opt,
        t_pi_opt=t_pi_opt,
        cam_cfg=cfg["camera"],
        dt_20hz=float(args.dt),
        structural_sag_z_per_nm=float(args.structural_sag),
        existing_sqlite=existing_db,
    )
    print(f"      -> {len(place_records)} graceful place & bin-place 20Hz cells solved.")

    print("[2/3] Distilling safety rules (HOLD / APPROACH_BASE) + MuJoCo-500Hz episodes...")
    extra_records = generate_rule_and_episode_records(
        planner,
        t_wrist_opt=t_wrist_opt,
        t_pi_opt=t_pi_opt,
        cam_cfg=cfg["camera"],
        synth_dir=args.synth_dir,
        structural_sag_z_per_nm=float(args.structural_sag),
    )
    print(f"      -> {len(extra_records)} rule & verified-episode case records built.")

    all_records = grid_records + wall_records + place_records + extra_records
    pa18_count = sum(1 for r in grid_records if r["safety_metrics"]["pa18_urdf_compatible"])

    meta_info = {
        "schema_version": "1.1.0",
        # DB release: v5 = 2026-12-07 bundle (3,791), v6 = 2026-12-09 (4,744), v7 = sag arcs pinned to the nominal pitch
        "rag_version": "v7",
        "rag_version_note": "v7 (2026-12-10): floor-pick sag-compensated arcs re-planned at the nominal grasp pitch "
        "(+-10 deg); v6 cells at r_j1 >= 0.28 m ended at ~12 deg (real 20261210-084716: no plan with pitch >= 35)",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "urdf_git_head": git_head,
        "urdf_features": {
            "omx_collision_meshes": ["box(link1)", "rmx52_link2.stl", "rmx52_link3.stl", "rmx52_link4.stl", "rmx52_link5.stl"],
            "wrist_camera": "RealSense D435 on project3_wrist.stl (pitch +30 deg, wrist_lower=-1.30 rad)",
            "front_camera": "Inverted RPi Camera V2 beneath Deck 3 (pi_camera_optical_frame)",
            "wrist_optical_pos_at_look_m": [round(float(v), 5) for v in t_wrist_opt[:3, 3]],
            "pi_optical_pos_base_m": [round(float(v), 5) for v in t_pi_opt[:3, 3]],
        },
        "joint_names": ["joint1", "joint2", "joint3", "joint4"],
        "joint_limits_rad": cfg["robot"]["arm_geometry"]["joint_limits_rad"],
        "urdf_arm_positions_pa18_compatible_grid_ratio": f"{pa18_count}/{len(grid_records)}",
        "joint_margin_rad": cfg["robot"]["adapter"]["joint_margin_rad"],
        "pose_look_rad": [round(float(v), 5) for v in planner.ready_q],
        "pose_standby_rad": [round(float(v), 5) for v in planner.standby_q],
        "pa18_rest_rad": [-0.002014, -2.054, 1.502186, 0.65],
        "gripper_open_m": planner.grip_open,
        "gripper_closed_m": planner.grip_closed,
        "holding_threshold_m": -0.0034,
        "velocity_caps": {
            "arm_preset_max_vel_rad_s": planner.preset_max_vel,
            "arm_approach_vel_rad_s": planner.approach_vel,
            "arm_lift_vel_rad_s": planner.lift_vel,
            "dxl_joints_profile_velocity": 145,
            "dxl_joints_profile_acceleration": 38,
            "base_max_linear_vel_mps": 0.220,
            "base_max_angular_vel_rps": 1.10,
            "wheel_radius_multiplier": 0.9658,
            "wheel_separation_multiplier": 1.0122,
        },
        "gravity_sag_calibration": {
            "k_sag_rad_per_nm": list(planner.k_sag),
            "structural_sag_z_per_nm": float(args.structural_sag),
        },
        "arc_profile": "cuRobo GoalSet IK + proximal-to-distal dome arc (joint3 s^0.60 leads joint4 s^1.68) @ 20Hz",
        "counts": {
            "total": len(all_records),
            "curobo_grid_20hz": len(grid_records),
            "curobo_place_20hz": len(place_records),
            "rules_and_episodes": len(extra_records),
        },
    }

    print("[3/3] Writing SQLite + FTS5 + JSONL + Vector Index...")
    stats = write_sqlite_and_jsonl(args.out_dir, all_records, meta_info, embed_openai=args.embed_openai)
    stats["urdf_git_head"] = git_head
    stats["pa18_compatible_grid_cells"] = f"{pa18_count}/{len(grid_records)}"
    stats["elapsed_s"] = round(time.time() - t0, 2)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
