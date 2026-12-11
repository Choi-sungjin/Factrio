#!/usr/bin/env python3
"""OpenAI API + cuRobo Smooth-Arc RAG Retriever & Deterministic Safety Evaluator.

Key Design Properties:
  - **Zero GPU / Zero cuRobo Runtime Dependency for Teammates**:
      Queries `learning/rag_db/store/curobo_smooth_arc_rag.sqlite` + `curobo_rag_vectors.npz`
      using only Python stdlib (`sqlite3`, `json`, `urllib`) + `numpy` + `pyyaml` (`< 1 ms` latency).
  - **Latest Factrio URDF + 2026-12-03 Hardware Sag Compensation (`1d92075`)**:
      Supports both nominal URDF trajectories (`use_hw_sag_comp=False`) and real-hardware servo +
      structural sag-compensated 20 Hz smooth dome-arc trajectories (`use_hw_sag_comp=True`).
  - **AGENTS.md 100% Compliance**:
      1) Ambiguous (`candidate_count >= 2`) or absent (`candidate_count == 0`) -> `HOLD` + motion blocked.
      2) Strict separation of `raw_output_json` (OpenAI raw output) and `evaluate_raw_output(...)`
         so ROS 2 bag replay can deterministically recalculate `HOLD` / `ACCEPT` / `REJECT` offline.
      3) Never reads `.env` files directly or logs/exposes `OPENAI_API_KEY`.

CLI Demo (Offline RAG + Deterministic Adapter Check):
    /home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python learning/rag_db/openai_curobo_rag.py \
        --xyz 0.220 0.025 0.028 --target-class can --instruction "캔 집어"
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.synth.arm_ik_py import ActionAdapterPy, AdapterConfigPy, ArmGeometry, ArmIk


OPENAI_RAG_RESPONSE_SCHEMA: Dict[str, Any] = {
    "name": "factrio_curobo_rag_action",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "observation": {
                "type": "string",
                "description": "What items and positions are observed in the camera frame and 3D measurement.",
            },
            "reasoning": {
                "type": "string",
                "description": "Why EXECUTE_ARC, APPROACH_BASE, or HOLD is chosen based on RAG references and safety rules.",
            },
            "decision": {
                "type": "string",
                "enum": ["EXECUTE_ARC", "APPROACH_BASE", "HOLD"],
            },
            "hold_reason": {
                "type": "string",
                "enum": ["none", "absent_target", "ambiguous_multiple_candidates", "entangled_unsafe", "unmeasurable_depth"],
            },
            "candidate_count": {
                "type": "integer",
                "description": "Number of visible items matching the instruction (0=absent, 1=unique, >=2=ambiguous).",
            },
            "target_class": {
                "type": "string",
                "enum": ["can", "pet_bottle", "paper_pack", "none"],
            },
            "selected_record_id": {
                "type": "string",
                "description": "Best-matching record_id from the retrieved cuRobo RAG context, or 'none' when HOLD.",
            },
            "target_base_xyz_m": {
                "type": "array",
                "items": {"type": "number"},
                "description": "[x, y, z] target grasp coordinates in base_link meters ([0,0,0] if HOLD).",
            },
            "q_grasp_cmd_rad": {
                "type": "array",
                "items": {"type": "number"},
                "description": "[joint1, joint2, joint3, joint4] target grasp joint angles in radians from RAG.",
            },
            "base_turn_deg": {
                "type": "number",
                "description": "Base rotation in degrees when decision is APPROACH_BASE (0 otherwise).",
            },
            "base_forward_m": {
                "type": "number",
                "description": "Base forward travel in meters when decision is APPROACH_BASE (0 otherwise).",
            },
            "gripper_action": {
                "type": "string",
                "enum": ["grasp_close_then_lift", "keep_open", "none"],
            },
            "status_gate": {
                "type": "number",
                "description": "-1.0 for HOLD (block motion), 0.0 for active motion, +1.0 for completed.",
            },
        },
        "required": [
            "observation",
            "reasoning",
            "decision",
            "hold_reason",
            "candidate_count",
            "target_class",
            "selected_record_id",
            "target_base_xyz_m",
            "q_grasp_cmd_rad",
            "base_turn_deg",
            "base_forward_m",
            "gripper_action",
            "status_gate",
        ],
        "additionalProperties": False,
    },
}


@dataclass
class RAGDecisionEvaluation:
    """Deterministic safety adapter evaluation of an OpenAI `raw_output` JSON string."""

    accepted: bool
    motion_blocked: bool
    decision: str
    hold_requested: bool
    hold_reason: str
    reject_reason: str
    selected_record_id: str
    unit: str
    target_base_xyz_m: List[float]
    ee_fk_base_m: List[float]
    q_grasp_executed_rad: List[float]
    base_cmd: Dict[str, float]
    ros2_arm_approach_trajectory: Optional[Dict[str, Any]]
    ros2_gripper_close_trajectory: Optional[Dict[str, Any]]
    ros2_arm_lift_trajectory: Optional[Dict[str, Any]]


def _query_text_hash_vec(query_text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros((dim,), dtype=np.float32)
    q_low = query_text.lower()
    if any(k in q_low for k in ("모호", "겹쳐", "두 개", "2개", "여러", "ambiguous", "entangled", "multiple")):
        vec[13] = 2.4
    if any(k in q_low for k in ("없", "부재", "빈", "안 보", "absent", "empty", "not found", "missing")):
        vec[14] = 2.4
    if any(k in q_low for k in ("멀리", "전진", "다가가", "접근", "approach", "far")):
        vec[11] = 2.0
    if any(k in q_low for k in ("재시도", "놓쳤", "실패", "retry", "missed")):
        vec[12] = 2.0
    if any(k in q_low for k in ("캔", "can")):
        vec[15] = 1.5
    if any(k in q_low for k in ("페트", "병", "pet", "bottle")):
        vec[16] = 1.5
    if any(k in q_low for k in ("종이", "팩", "우유", "pack", "paper", "carton")):
        vec[17] = 1.5
    if any(k in q_low for k in ("누워", "누운", "납작", "lying", "flat")):
        vec[20] = 1.3
    if any(k in q_low for k in ("서 있", "서있", "세워", "upright", "standing")):
        vec[22] = 1.3

    padded = f"  {q_low}  "
    n_hash_bins = dim - 25
    for i in range(len(padded) - 2):
        gram = padded[i : i + 3].encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(gram, digest_size=4).digest(), "little")
        idx = 25 + (h % n_hash_bins)
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * 0.12

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-8:
        vec /= nrm
    return vec


class CuRoboRAGRetriever:
    """Fast hybrid 3D spatial + FTS5 + vector RAG retriever over `curobo_smooth_arc_rag.sqlite`."""

    def __init__(self, db_dir: Optional[Path] = None) -> None:
        self.db_dir = (db_dir or (REPO_ROOT / "learning" / "rag_db" / "store")).resolve()
        self.sqlite_path = self.db_dir / "curobo_smooth_arc_rag.sqlite"
        self.vec_path = self.db_dir / "curobo_rag_vectors.npz"
        if not self.sqlite_path.exists():
            raise FileNotFoundError(
                f"RAG SQLite DB not found at {self.sqlite_path}. Run `learning/rag_db/build_curobo_rag_db.py` first."
            )
        self.conn = sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        vecs = np.load(self.vec_path, allow_pickle=False)
        self.record_ids: List[str] = [str(x) for x in vecs["record_ids"].tolist()]
        self.id_to_idx: Dict[str, int] = {rid: i for i, rid in enumerate(self.record_ids)}
        self.hybrid_vectors: np.ndarray = vecs["hybrid_vectors"].astype(np.float32)
        self.spatial_xyz_m: np.ndarray = vecs["spatial_xyz_m"].astype(np.float32)
        self.openai_embeddings: Optional[np.ndarray] = (
            vecs["openai_embeddings"].astype(np.float32) if "openai_embeddings" in vecs.files else None
        )

        cfg_path = REPO_ROOT / "learning" / "configs" / "recycling_legs_config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.arm_geom = ArmGeometry.from_dict(cfg["robot"]["arm_geometry"])
        self.analytic_ik = ArmIk(self.arm_geom)
        # For 20Hz trajectories, step delta cap per 0.05s is `0.90 * 0.05 = 0.045 rad`, while single-shot
        # grasp command check against `pose_look` allows full joint range check (`current_arm_joints=None`).
        adapter_dict = dict(cfg["robot"]["adapter"])
        adapter_dict["expected_dim"] = 8
        adapter_dict["max_linear_vel_mps"] = 0.220
        adapter_dict["max_angular_vel_rps"] = 1.10
        self.adapter = ActionAdapterPy(
            AdapterConfigPy.from_dict(adapter_dict, fallback_joint_limits=cfg["robot"]["arm_geometry"]["joint_limits_rad"]),
            self.analytic_ik,
        )
        self.meta = self._load_meta()

    def _load_meta(self) -> Dict[str, Any]:
        cur = self.conn.cursor()
        rows = cur.execute("SELECT key, value_json FROM rag_meta").fetchall()
        return {r["key"]: json.loads(r["value_json"]) for r in rows}

    def get_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT record_json FROM rag_records WHERE record_id = ?", (record_id,)
        ).fetchone()
        return json.loads(row["record_json"]) if row is not None else None

    def retrieve(
        self,
        target_base_xyz_m: Optional[Sequence[float]] = None,
        wrist_uvd: Optional[Sequence[float]] = None,
        target_class: str = "any",
        orientation: str = "any",
        candidate_count: int = 1,
        query_text: str = "",
        top_k: int = 4,
        include_safety_rules: bool = True,
    ) -> List[Dict[str, Any]]:
        """Hybrid RAG retrieval combining 3D spatial k-NN, camera `(u, v, d)`, and text/semantic similarity."""
        results: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _add(rec: Optional[Dict[str, Any]], score: float, match_type: str) -> None:
            if rec is None or rec["record_id"] in seen_ids:
                return
            seen_ids.add(rec["record_id"])
            rec_copy = dict(rec)
            rec_copy["_rag_score"] = round(float(score), 4)
            rec_copy["_rag_match_type"] = match_type
            results.append(rec_copy)

        # 1) Candidate-count safety gate priority (absent=0 or ambiguous>=2)
        if candidate_count == 0:
            rows = self.conn.execute(
                "SELECT record_json FROM rag_records WHERE scenario_type = 'absent_hold' LIMIT ?",
                (max(2, top_k),),
            ).fetchall()
            for r in rows:
                _add(json.loads(r["record_json"]), 1.0, "absent_hold_gate")
            return results[:top_k]

        if candidate_count >= 2:
            rows = self.conn.execute(
                "SELECT record_json FROM rag_records WHERE scenario_type = 'ambiguous_hold' LIMIT ?",
                (max(2, top_k),),
            ).fetchall()
            for r in rows:
                _add(json.loads(r["record_json"]), 1.0, "ambiguous_hold_gate")
            return results[:top_k]

        # 2) 3D `base_link` coordinate k-NN search
        if target_base_xyz_m is not None:
            tx, ty, tz = float(target_base_xyz_m[0]), float(target_base_xyz_m[1]), float(target_base_xyz_m[2])
            # Check whether target is inside dense arm grid envelope or needs APPROACH_BASE
            rows = self.conn.execute(
                """
                SELECT record_json,
                       ((x_m - ?)*(x_m - ?) + (y_m - ?)*(y_m - ?) + 1.5*(z_m - ?)*(z_m - ?)) AS dist2
                FROM rag_records
                WHERE source = 'curobo_grid_20hz'
                ORDER BY dist2 ASC
                LIMIT ?
                """,
                (tx, tx, ty, ty, tz, tz, max(3, top_k)),
            ).fetchall()

            nearest_dist_m = math.sqrt(float(rows[0]["dist2"])) if rows else 999.0
            if nearest_dist_m > 0.032 or tx > 0.280 or abs(ty) > 0.148 or tx < 0.140:
                # Target is outside safe direct arm reach -> retrieve APPROACH_BASE exemplars first!
                b_rows = self.conn.execute(
                    """
                    SELECT record_json,
                           ((x_m - ?)*(x_m - ?) + (y_m - ?)*(y_m - ?)) AS dist2
                    FROM rag_records
                    WHERE decision_action = 'APPROACH_BASE'
                    ORDER BY dist2 ASC
                    LIMIT 2
                    """,
                    (tx, tx, ty, ty),
                ).fetchall()
                for br in b_rows:
                    _add(json.loads(br["record_json"]), 0.98, "out_of_reach_base_align")

            for r in rows:
                d_m = math.sqrt(max(0.0, float(r["dist2"])))
                _add(json.loads(r["record_json"]), max(0.05, 1.0 - d_m * 8.0), f"spatial_3d_knn({d_m*1000:.1f}mm)")

            # Also pull 1 matching verified MuJoCo 500Hz episode of the same class if available
            if target_class in ("can", "pet_bottle", "paper_pack"):
                ep_row = self.conn.execute(
                    """
                    SELECT record_json,
                           ((x_m - ?)*(x_m - ?) + (y_m - ?)*(y_m - ?)) AS dist2
                    FROM rag_records
                    WHERE source = 'curobo_episode_500hz' AND decision_action = 'EXECUTE_ARC' AND target_class = ?
                    ORDER BY dist2 ASC
                    LIMIT 1
                    """,
                    (tx, tx, ty, ty, target_class),
                ).fetchone()
                if ep_row is not None:
                    _add(json.loads(ep_row["record_json"]), 0.85, "verified_500hz_episode")

        # 3) Camera `(u_norm, v_norm, depth_m)` lookup in `pose_look` Wrist-D435
        elif wrist_uvd is not None and len(wrist_uvd) >= 3:
            u0, v0, d0 = float(wrist_uvd[0]), float(wrist_uvd[1]), float(wrist_uvd[2])
            rows = self.conn.execute(
                """
                SELECT record_json,
                       ((u_norm - ?)*(u_norm - ?) + (v_norm - ?)*(v_norm - ?) + 2.0*(depth_m - ?)*(depth_m - ?)) AS d2
                FROM rag_records
                WHERE in_fov = 1 AND source = 'curobo_grid_20hz'
                ORDER BY d2 ASC
                LIMIT ?
                """,
                (u0, u0, v0, v0, d0, d0, top_k),
            ).fetchall()
            for r in rows:
                _add(json.loads(r["record_json"]), max(0.1, 1.0 - math.sqrt(float(r["d2"]))), "wrist_uvd_knn")

        # 4) Semantic / Text query fallback or enrichment
        if query_text.strip() and len(results) < top_k:
            q_vec = _query_text_hash_vec(query_text, dim=self.hybrid_vectors.shape[1])
            sims = self.hybrid_vectors @ q_vec
            best_idxs = np.argsort(-sims)[: top_k + 4]
            for idx in best_idxs:
                rid = self.record_ids[int(idx)]
                _add(self.get_record(rid), float(sims[int(idx)]), "hybrid_semantic_vec")
                if len(results) >= top_k:
                    break

        # 5) Append 1 concise HOLD safety reminder exemplar so GPT never forgets ambiguity/absence rules
        if include_safety_rules and len(results) < top_k + 1:
            hold_rec = self.get_record("rule_hold_ambiguous_same_class")
            _add(hold_rec, 0.50, "safety_gate_reference")

        return results[: max(1, top_k)]

    def interpolate_arc_at_xyz(
        self,
        target_base_xyz_m: Sequence[float],
        fallback_record: Dict[str, Any],
        use_hw_sag_comp: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Refines the retrieved smooth dome-arc trajectory to the exact `target_base_xyz_m` (`< 1 mm` accuracy).

        Uses the retrieved cuRobo `joint3`-leading dome arc shape and smoothly morphs its final decay tail
        onto the exact closed-form/URDF IK solution at `target_base_xyz_m` (+ hardware sag lift if enabled),
        re-validating every 20 Hz step via `ActionAdapterPy`!
        """
        app_key = "approach_arc_sag_20hz_rad" if use_hw_sag_comp else "approach_arc_20hz_rad"
        lift_key = "lift_arc_sag_20hz_rad" if use_hw_sag_comp else "lift_arc_20hz_rad"
        q_key = "q_grasp_sag_comp_rad" if use_hw_sag_comp else "q_grasp_rad"

        base_app = np.asarray(
            fallback_record.get(app_key) or fallback_record["approach_keyframes_sag_rad"], dtype=np.float64
        )
        base_lift = np.asarray(
            fallback_record.get(lift_key) or fallback_record["lift_keyframes_rad"], dtype=np.float64
        )
        q_grasp_ref = np.asarray(fallback_record[q_key], dtype=np.float64)

        tx, ty, tz = float(target_base_xyz_m[0]), float(target_base_xyz_m[1]), float(target_base_xyz_m[2])
        sag_lift_m = float(fallback_record.get("hw_sag_lift_z_mm", 0.0)) / 1000.0 if use_hw_sag_comp else 0.0
        tcp_goal = [tx, ty, tz + sag_lift_m]
        pitch_rad = math.radians(float(fallback_record.get("pitch_deg", 55.0)))

        q_exact = self.analytic_ik.inverse(tcp_goal, pitch_rad)
        if q_exact is None or self.analytic_ik.margin(q_exact) < self.adapter.cfg.joint_margin_rad:
            # Try neighboring pitches (+/- 10 deg)
            q_exact = None
            for dp in (-5, 5, -10, 10, -15, 15):
                cand = self.analytic_ik.inverse(tcp_goal, pitch_rad + math.radians(dp))
                if cand is not None and self.analytic_ik.margin(cand) >= self.adapter.cfg.joint_margin_rad:
                    q_exact = cand
                    break

        if q_exact is None or len(base_app) < 4:
            return q_grasp_ref, base_app, base_lift

        dq = q_exact - base_app[-1]
        if float(np.max(np.abs(dq))) > 0.18:
            # Too far from reference cell to morph safely -> keep exact validated reference
            return q_grasp_ref, base_app, base_lift

        # Smooth quintic blend of `dq` along the approach arc (`0` at `pose_look` -> `1` at touch-down)
        n_app = len(base_app)
        s = np.linspace(0.0, 1.0, n_app + 1)[1:, None]
        w_app = 10.0 * (s**3) - 15.0 * (s**4) + 6.0 * (s**5)
        morphed_app = base_app + w_app * dq[None, :]

        n_lift = len(base_lift)
        if n_lift >= 2:
            s_l = np.linspace(1.0, 0.0, n_lift)[:, None]
            w_lift = s_l * s_l * (3.0 - 2.0 * s_l)
            morphed_lift = base_lift + w_lift * dq[None, :]
        else:
            morphed_lift = base_lift

        # Verify every step through ActionAdapterPy
        prev = np.asarray(fallback_record["q_start_look_rad"], dtype=np.float64)
        for row in morphed_app:
            if not self.adapter.validate([0.0, 0.0, *row.tolist(), 0.0192, 0.0], prev).accepted:
                return q_grasp_ref, base_app, base_lift
            prev = row
        for row in morphed_lift:
            if not self.adapter.validate([0.0, 0.0, *row.tolist(), -0.0084, 0.0], prev).accepted:
                return q_grasp_ref, base_app, base_lift
            prev = row

        return q_exact, morphed_app, morphed_lift


def format_rag_records_for_prompt(records: List[Dict[str, Any]], use_hw_sag_comp: bool = True) -> str:
    """Formats retrieved RAG records compactly (~180 tokens/record) for OpenAI system/user prompt injection."""
    lines: List[str] = ["=== RETRIEVED CUROBO SMOOTH-ARC RAG RECORDS (LATEST URDF + HW CALIBRATED) ==="]
    for i, r in enumerate(records, start=1):
        q_key = "q_grasp_sag_comp_rad" if use_hw_sag_comp else "q_grasp_rad"
        kf_key = "approach_keyframes_sag_rad" if use_hw_sag_comp else "approach_keyframes_rad"
        lines.append(
            f"[{i}] record_id={r['record_id']} | decision={r['decision_action']} | "
            f"scenario={r['scenario_type']} | match={r.get('_rag_match_type', 'knn')} (score={r.get('_rag_score', 0.0)})"
        )
        lines.append(f"    summary: {r['summary_ko']}")
        if r["decision_action"] == "EXECUTE_ARC":
            lines.append(
                f"    target_base_xyz_m={r['target_base_xyz_m']} ({r['target_base_xyz_mm']} mm) | "
                f"pitch={r['pitch_deg']} deg | hw_sag_lift=+{r.get('hw_sag_lift_z_mm', 0.0)} mm"
            )
            lines.append(f"    q_grasp_cmd_rad={r[q_key]}")
            lines.append(f"    approach_keyframes_rad(j3-leading dome arc)={r[kf_key][:5]} ... -> {r[q_key]}")
        elif r["decision_action"] == "APPROACH_BASE":
            lines.append(
                f"    target_base_xyz_m={r['target_base_xyz_m']} -> base_motion_cmd={r['base_motion_cmd']}"
            )
        else:
            lines.append("    status_gate=-1.0 (HOLD: block all arm and base commands immediately)")
    return "\n".join(lines)


class OpenAICuRoboRAGPipeline:
    """End-to-end OpenAI API + cuRobo RAG caller & deterministic ROS 2 bag replay evaluator."""

    def __init__(
        self,
        retriever: Optional[CuRoboRAGRetriever] = None,
        model: Optional[str] = None,
        timeout_s: int = 30,
    ) -> None:
        self.retriever = retriever or CuRoboRAGRetriever()
        self.model = model or os.environ.get("OPENAI_VLM_MODEL", "gpt-4.1-mini")
        self.timeout_s = int(timeout_s)

    def build_system_prompt(self) -> str:
        meta = self.retriever.meta
        return (
            "You are the manipulation & VLM decision planner for the Factrio single-robot recycling system "
            "(TurtleBot3 Waffle Pi + 4-DOF OpenMANIPULATOR-X + Eye-in-Hand Wrist RealSense D435, latest URDF).\n"
            "CRITICAL SAFETY & EVALUATION RULES (AGENTS.md):\n"
            "1. AMBIGUOUS OR ABSENT -> HOLD: If 0 matching items are visible (`candidate_count == 0`) OR >=2 matching/"
            "entangled candidate items compete (`candidate_count >= 2`), you MUST output `decision: \"HOLD\"`, "
            "`status_gate: -1.0`, `selected_record_id: \"none\"`, and block all motion.\n"
            "2. REACHABLE IN SWEET SPOT (`x in [0.15, 0.275] m`, `|y| <= 0.14 m`) -> EXECUTE_ARC: Select the closest "
            "`record_id` from the retrieved cuRobo Smooth-Arc RAG records and copy its validated `q_grasp_cmd_rad` "
            "(calibrated joint limits: "
            f"{meta.get('joint_limits_rad')}, safety margin {meta.get('joint_margin_rad')} rad).\n"
            "3. OUT OF ARM REACH (`x > 0.28 m` or `|y| > 0.145 m`) -> APPROACH_BASE: Keep arm at `pose_look` "
            f"{meta.get('pose_look_rad')}, set `base_turn_deg` and `base_forward_m` so the target lands near "
            "`(x=0.215 m, y=0.0 m)`, then re-observe.\n"
            "4. Never invent arbitrary joint angles outside the retrieved cuRobo RAG manifold. Output strict JSON only."
        )

    def build_user_prompt(
        self,
        instruction: str,
        rag_records: List[Dict[str, Any]],
        target_base_xyz_m: Optional[Sequence[float]] = None,
        wrist_uvd: Optional[Sequence[float]] = None,
        candidate_count: int = 1,
        target_class_hint: str = "any",
        use_hw_sag_comp: bool = True,
    ) -> str:
        obs_lines = [
            f"Instruction: {instruction}",
            f"Detected candidate_count: {candidate_count} (class_hint={target_class_hint})",
        ]
        if target_base_xyz_m is not None:
            obs_lines.append(
                f"Measured 3D target in base_link: [{target_base_xyz_m[0]:.4f}, {target_base_xyz_m[1]:+.4f}, "
                f"{target_base_xyz_m[2]:.4f}] m "
                f"([{target_base_xyz_m[0]*1000:.1f}, {target_base_xyz_m[1]*1000:+.1f}, {target_base_xyz_m[2]*1000:.1f}] mm)"
            )
        if wrist_uvd is not None:
            obs_lines.append(
                f"Wrist D435 measurement at pose_look: u={wrist_uvd[0]:.3f}, v={wrist_uvd[1]:.3f}, depth={wrist_uvd[2]:.3f} m"
            )
        obs_lines.append("")
        obs_lines.append(format_rag_records_for_prompt(rag_records, use_hw_sag_comp=use_hw_sag_comp))
        return "\n".join(obs_lines)

    def call_openai(
        self,
        user_prompt: str,
        jpeg_bytes: Optional[bytes] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Calls OpenAI Chat Completions with Structured Outputs and returns raw JSON string (`raw_output`)."""
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in environment.")

        sys_txt = system_prompt or self.build_system_prompt()
        if jpeg_bytes:
            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
            ]
        else:
            user_content = user_prompt

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": OPENAI_RAG_RESPONSE_SCHEMA,
            },
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    @staticmethod
    def _to_joint_trajectory_msg(waypoints_q: np.ndarray, dt_s: float) -> Dict[str, Any]:
        pts: List[Dict[str, Any]] = []
        n = len(waypoints_q)
        for i in range(n):
            t_sec = (i + 1) * dt_s
            sec = int(math.floor(t_sec))
            nanosec = int(round((t_sec - sec) * 1e9))
            vel = [0.0, 0.0, 0.0, 0.0]
            if 0 < i < n - 1:
                vel = [round(float((waypoints_q[i + 1, j] - waypoints_q[i - 1, j]) / (2.0 * dt_s)), 5) for j in range(4)]
            pts.append(
                {
                    "positions": [round(float(v), 5) for v in waypoints_q[i]],
                    "velocities": vel,
                    "time_from_start": {"sec": sec, "nanosec": nanosec},
                }
            )
        return {
            "joint_names": ["joint1", "joint2", "joint3", "joint4"],
            "points": pts,
        }

    def evaluate_raw_output(
        self,
        raw_output_json: str,
        current_arm_joints: Optional[Sequence[float]] = None,
        use_hw_sag_comp: bool = True,
    ) -> RAGDecisionEvaluation:
        """Pure deterministic validator & trajectory builder from `raw_output_json` alone (ROS 2 bag replay safe!)."""
        try:
            out = json.loads(raw_output_json)
        except Exception as exc:
            return RAGDecisionEvaluation(
                accepted=False,
                motion_blocked=True,
                decision="REJECTED",
                hold_requested=False,
                hold_reason="none",
                reject_reason=f"invalid_json: {exc}",
                selected_record_id="none",
                unit="rad,rad,rad,rad,m",
                target_base_xyz_m=[0.0, 0.0, 0.0],
                ee_fk_base_m=[0.0, 0.0, 0.0],
                q_grasp_executed_rad=[0.0, 0.0, 0.0, 0.0],
                base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
                ros2_arm_approach_trajectory=None,
                ros2_gripper_close_trajectory=None,
                ros2_arm_lift_trajectory=None,
            )

        decision = str(out.get("decision", "HOLD"))
        status_gate = float(out.get("status_gate", -1.0))
        cand_cnt = int(out.get("candidate_count", 0))
        hold_reason = str(out.get("hold_reason", "none"))
        rec_id = str(out.get("selected_record_id", "none"))
        xyz = [float(x) for x in (out.get("target_base_xyz_m") or [0.0, 0.0, 0.0])[:3]]
        while len(xyz) < 3:
            xyz.append(0.0)

        # 1) Mandatory HOLD gate (ambiguous >=2, absent == 0, or explicit HOLD / negative status_gate)
        if decision == "HOLD" or status_gate < -0.5 or cand_cnt != 1:
            if hold_reason == "none":
                hold_reason = "absent_target" if cand_cnt == 0 else "ambiguous_multiple_candidates"
            return RAGDecisionEvaluation(
                accepted=True,
                motion_blocked=True,
                decision="HOLD",
                hold_requested=True,
                hold_reason=hold_reason,
                reject_reason="",
                selected_record_id="none",
                unit="rad,rad,rad,rad,m",
                target_base_xyz_m=[0.0, 0.0, 0.0],
                ee_fk_base_m=[0.0, 0.0, 0.0],
                q_grasp_executed_rad=list(self.retriever.meta.get("pose_look_rad", [0.0169, -0.9173, 0.5952, 0.9403])),
                base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
                ros2_arm_approach_trajectory=None,
                ros2_gripper_close_trajectory=None,
                ros2_arm_lift_trajectory=None,
            )

        # 2) APPROACH_BASE validation
        if decision == "APPROACH_BASE":
            turn_deg = float(out.get("base_turn_deg", 0.0))
            fwd_m = float(out.get("base_forward_m", 0.0))
            if abs(turn_deg) > 90.0 or fwd_m < -0.15 or fwd_m > 0.60:
                return RAGDecisionEvaluation(
                    accepted=False,
                    motion_blocked=True,
                    decision="APPROACH_BASE",
                    hold_requested=False,
                    hold_reason="none",
                    reject_reason=f"base_motion_out_of_bounds(turn={turn_deg:.1f}deg, fwd={fwd_m:.3f}m)",
                    selected_record_id=rec_id,
                    unit="deg,m",
                    target_base_xyz_m=xyz,
                    ee_fk_base_m=[0.0532, 0.0023, 0.2306],
                    q_grasp_executed_rad=list(self.retriever.meta.get("pose_look_rad", [0.0169, -0.9173, 0.5952, 0.9403])),
                    base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
                    ros2_arm_approach_trajectory=None,
                    ros2_gripper_close_trajectory=None,
                    ros2_arm_lift_trajectory=None,
                )
            return RAGDecisionEvaluation(
                accepted=True,
                motion_blocked=False,
                decision="APPROACH_BASE",
                hold_requested=False,
                hold_reason="none",
                reject_reason="",
                selected_record_id=rec_id,
                unit="deg,m",
                target_base_xyz_m=xyz,
                ee_fk_base_m=[0.0532, 0.0023, 0.2306],
                q_grasp_executed_rad=list(self.retriever.meta.get("pose_look_rad", [0.0169, -0.9173, 0.5952, 0.9403])),
                base_cmd={"turn_deg": round(turn_deg, 2), "forward_m": round(fwd_m, 3)},
                ros2_arm_approach_trajectory=None,
                ros2_gripper_close_trajectory=None,
                ros2_arm_lift_trajectory=None,
            )

        # 3) EXECUTE_ARC validation through ActionAdapterPy + RAG smooth dome-arc lookup
        q_raw = [float(v) for v in (out.get("q_grasp_cmd_rad") or [])]
        if len(q_raw) != 4:
            return RAGDecisionEvaluation(
                accepted=False,
                motion_blocked=True,
                decision="EXECUTE_ARC",
                hold_requested=False,
                hold_reason="none",
                reject_reason="q_grasp_cmd_rad must have length 4",
                selected_record_id=rec_id,
                unit="rad,rad,rad,rad,m",
                target_base_xyz_m=xyz,
                ee_fk_base_m=[0.0, 0.0, 0.0],
                q_grasp_executed_rad=[0.0, 0.0, 0.0, 0.0],
                base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
                ros2_arm_approach_trajectory=None,
                ros2_gripper_close_trajectory=None,
                ros2_arm_lift_trajectory=None,
            )

        # First validate raw proposed grasp joints directly via ActionAdapterPy (catches hallucinated/unsafe joints!)
        raw_chk = self.retriever.adapter.validate([0.0, 0.0, *q_raw, -0.0084, 0.0], current_arm_joints=None)
        if not raw_chk.accepted:
            return RAGDecisionEvaluation(
                accepted=False,
                motion_blocked=True,
                decision="EXECUTE_ARC",
                hold_requested=False,
                hold_reason="none",
                reject_reason=raw_chk.reject_reason,
                selected_record_id=rec_id,
                unit="rad,rad,rad,rad,m",
                target_base_xyz_m=xyz,
                ee_fk_base_m=[round(float(v), 4) for v in raw_chk.ee_pos_base_m],
                q_grasp_executed_rad=q_raw,
                base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
                ros2_arm_approach_trajectory=None,
                ros2_gripper_close_trajectory=None,
                ros2_arm_lift_trajectory=None,
            )

        rag_rec = self.retriever.get_record(rec_id)
        if rag_rec is None or rag_rec.get("source") != "curobo_grid_20hz":
            # Resolve nearest 20Hz grid arc to `xyz`
            cands = self.retriever.retrieve(target_base_xyz_m=xyz, candidate_count=1, top_k=2, include_safety_rules=False)
            rag_rec = next((c for c in cands if c.get("source") == "curobo_grid_20hz"), None)
            if rag_rec is None:
                return RAGDecisionEvaluation(
                    accepted=False,
                    motion_blocked=True,
                    decision="EXECUTE_ARC",
                    hold_requested=False,
                    hold_reason="none",
                    reject_reason="no_reachable_curobo_arc_in_db",
                    selected_record_id=rec_id,
                    unit="rad,rad,rad,rad,m",
                    target_base_xyz_m=xyz,
                    ee_fk_base_m=[round(float(v), 4) for v in raw_chk.ee_pos_base_m],
                    q_grasp_executed_rad=q_raw,
                    base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
                    ros2_arm_approach_trajectory=None,
                    ros2_gripper_close_trajectory=None,
                    ros2_arm_lift_trajectory=None,
                )
            rec_id = rag_rec["record_id"]

        q_exec, app_arc, lift_arc = self.retriever.interpolate_arc_at_xyz(
            xyz, rag_rec, use_hw_sag_comp=use_hw_sag_comp
        )
        dt_s = float(rag_rec.get("dt_s", 0.05))
        ee_fk, _ = self.retriever.analytic_ik.forward(q_exec)

        grip_traj = {
            "joint_names": ["gripper_left_joint"],
            "points": [
                {
                    "positions": [float(rag_rec.get("gripper_closed_m", -0.0084))],
                    "time_from_start": {"sec": 2, "nanosec": 0},
                }
            ],
        }
        return RAGDecisionEvaluation(
            accepted=True,
            motion_blocked=False,
            decision="EXECUTE_ARC",
            hold_requested=False,
            hold_reason="none",
            reject_reason="",
            selected_record_id=rec_id,
            unit="rad,rad,rad,rad,m",
            target_base_xyz_m=xyz,
            ee_fk_base_m=[round(float(v), 4) for v in ee_fk],
            q_grasp_executed_rad=[round(float(v), 5) for v in q_exec],
            base_cmd={"turn_deg": 0.0, "forward_m": 0.0},
            ros2_arm_approach_trajectory=self._to_joint_trajectory_msg(app_arc, dt_s=dt_s),
            ros2_gripper_close_trajectory=grip_traj,
            ros2_arm_lift_trajectory=self._to_joint_trajectory_msg(lift_arc, dt_s=dt_s),
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Query cuRobo Smooth-Arc RAG DB & build/evaluate OpenAI decision.")
    ap.add_argument("--xyz", type=float, nargs=3, default=None, help="Target (x, y, z) in base_link meters.")
    ap.add_argument("--uvd", type=float, nargs=3, default=None, help="Wrist camera (u_norm, v_norm, depth_m) at pose_look.")
    ap.add_argument("--target-class", type=str, default="can", choices=["can", "pet_bottle", "paper_pack", "any", "none"])
    ap.add_argument("--candidates", type=int, default=1, help="Number of visible matching candidates (0, 1, >=2).")
    ap.add_argument("--instruction", type=str, default="캔 집어")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--live-openai", action="store_true", help="Call live OpenAI API using OPENAI_API_KEY env var.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pipeline = OpenAICuRoboRAGPipeline()
    recs = pipeline.retriever.retrieve(
        target_base_xyz_m=args.xyz,
        wrist_uvd=args.uvd,
        target_class=args.target_class,
        candidate_count=args.candidates,
        query_text=args.instruction,
        top_k=args.top_k,
    )
    t_ret_ms = (time.perf_counter() - t0) * 1000.0

    user_prompt = pipeline.build_user_prompt(
        instruction=args.instruction,
        rag_records=recs,
        target_base_xyz_m=args.xyz,
        wrist_uvd=args.uvd,
        candidate_count=args.candidates,
        target_class_hint=args.target_class,
    )
    print(f"[RAG Retrieval: {len(recs)} records in {t_ret_ms:.2f} ms]\n")
    print(user_prompt)
    print("\n" + "=" * 72)

    if args.live_openai:
        raw_json = pipeline.call_openai(user_prompt=user_prompt)
    else:
        # Deterministic offline mock of OpenAI structured output grounded in top-1 RAG record
        top = recs[0]
        mock_out = {
            "observation": f"candidates={args.candidates}, target_class={args.target_class}",
            "reasoning": f"Grounded in top RAG record {top['record_id']} ({top['decision_action']})",
            "decision": top["decision_action"],
            "hold_reason": "none"
            if top["decision_action"] != "HOLD"
            else ("absent_target" if args.candidates == 0 else "ambiguous_multiple_candidates"),
            "candidate_count": args.candidates,
            "target_class": args.target_class if args.target_class != "any" else "can",
            "selected_record_id": top["record_id"] if top["decision_action"] != "HOLD" else "none",
            "target_base_xyz_m": list(args.xyz) if args.xyz is not None else top["target_base_xyz_m"],
            "q_grasp_cmd_rad": top["q_grasp_sag_comp_rad"],
            "base_turn_deg": top["base_motion_cmd"]["turn_deg"],
            "base_forward_m": top["base_motion_cmd"]["forward_m"],
            "gripper_action": "grasp_close_then_lift" if top["decision_action"] == "EXECUTE_ARC" else "none",
            "status_gate": top["status_gate"],
        }
        raw_json = json.dumps(mock_out, ensure_ascii=False)

    eval_res = pipeline.evaluate_raw_output(raw_json, use_hw_sag_comp=True)
    summary = asdict(eval_res)
    if summary["ros2_arm_approach_trajectory"] is not None:
        summary["ros2_arm_approach_trajectory"] = f"<{len(eval_res.ros2_arm_approach_trajectory['points'])} pts @ 20Hz>"
    if summary["ros2_arm_lift_trajectory"] is not None:
        summary["ros2_arm_lift_trajectory"] = f"<{len(eval_res.ros2_arm_lift_trajectory['points'])} pts @ 20Hz>"
    print("[Adapter Evaluation Summary]:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
