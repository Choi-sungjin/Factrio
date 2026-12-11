#!/usr/bin/env python3
"""Offline Evaluation & C++ Safety Adapter Verification for Trained Factrio SmolVLA.

Evaluates a trained `.safetensors` SmolVLA checkpoint on held-out episodes from
`logs/synth_curobo_8d/episodes/episode_*.npz` stratified across:
  - Floor picking (`standard_pick`, `retry_recovery`, `wall_constrained_pick`, `clutter_obstacle_pick`)
  - Bin & floor placing (`bin_approach_and_place`, `gentle_floor_place`)
  - Safety HOLD gating (`absent_hold`, `empty_hold`, `entangled_hold`)

Reports:
  1. 8D Control MAE: base (vx, wz), arm joints 1..4 (rad & deg), gripper (mm)
  2. Status Gate accuracy: HOLD recall (`gate < -0.5` on hold episodes) & ACTIVE/DONE precision
  3. 3D Trash Class accuracy (`can`, `pet_bottle`, `paper_pack`) on non-hold episodes
  4. C++ ActionAdapter safety bounds pass rate & GPU inference latency (ms / Hz)

Usage:
  python3 learning/eval_smolvla_offline.py --checkpoint logs/checkpoints/smolvla_curobo_v5/final
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMOLVLA_VENV_PY = Path("/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python")
CLASS_ORDER = ("can", "pet_bottle", "paper_pack")

JOINT_LIMITS_RAD = (
    (-3.1032, 3.0986),
    (-2.0985, 1.5064),
    (-1.5324, 1.5064),
    (-1.1965, 1.9313),
)


def _ensure_lerobot_python() -> None:
    try:
        import lerobot  # noqa: F401
        return
    except ImportError:
        venv_root = DEFAULT_SMOLVLA_VENV_PY.parents[1]
        if DEFAULT_SMOLVLA_VENV_PY.exists() and Path(sys.prefix).resolve() != venv_root.resolve():
            os.execv(str(DEFAULT_SMOLVLA_VENV_PY), [str(DEFAULT_SMOLVLA_VENV_PY), *sys.argv])
        raise SystemExit(
            f"ERROR: `lerobot` not found. Run with: {DEFAULT_SMOLVLA_VENV_PY} {' '.join(sys.argv)}"
        )


def resolve_checkpoint_dir(ckpt_arg: Path) -> Path:
    p = ckpt_arg if ckpt_arg.is_absolute() else (REPO_ROOT / ckpt_arg)
    candidates = [
        p,
        p / "final",
        p / "pretrained_model_ema",
        p / "pretrained_model",
        p / "checkpoints" / "last" / "pretrained_model_ema",
        p / "checkpoints" / "last" / "pretrained_model",
    ]
    for c in candidates:
        if (c / "model.safetensors").exists() and (c / "config.json").exists():
            return c.resolve()
    if (p / "checkpoints").is_dir():
        for sub in ("pretrained_model_ema", "pretrained_model"):
            for c in reversed(sorted((p / "checkpoints").glob(f"*/{sub}"))):
                if (c / "model.safetensors").exists():
                    return c.resolve()
    raise FileNotFoundError(f"No `model.safetensors` + `config.json` found under: {p}")


def fk_base_xyz(q: Tuple[float, float, float, float]) -> Tuple[float, float, float]:
    """Exact mirror of C++ `ActionAdapter::forward_kinematics_base`."""
    l1 = math.hypot(0.024, 0.128)
    upper_elev = math.atan2(0.128, 0.024)
    ex = l1 * math.cos(upper_elev - q[1])
    ez = l1 * math.sin(upper_elev - q[1])
    wx = ex + 0.124 * math.cos(q[1] + q[2])
    wz = ez - 0.124 * math.sin(q[1] + q[2])
    pitch = q[1] + q[2] + q[3]
    r = wx + 0.126 * math.cos(pitch)
    h = wz - 0.126 * math.sin(pitch)
    return (-0.080 + r * math.cos(q[0]), r * math.sin(q[0]), 0.1675 + h)


def check_adapter_8d(vec8: List[float], cur_q: List[float]) -> Tuple[bool, str]:
    """Exact mirror of C++ `ActionAdapter::validate` with `vla_policy.yaml` limits."""
    gate = vec8[7]
    if gate < -0.5:
        return False, "vla_hold_gate"
    if abs(vec8[0]) > 0.20:
        return False, "linear_vel_out_of_range"
    if abs(vec8[1]) > 0.90:
        return False, "angular_vel_out_of_range"
    for j in range(4):
        lo, hi = JOINT_LIMITS_RAD[j][0] + 0.03, JOINT_LIMITS_RAD[j][1] - 0.03
        if not (lo <= vec8[2 + j] <= hi):
            return False, f"joint{j + 1}_out_of_limits"
        if abs(vec8[2 + j] - cur_q[j]) > 0.45:
            return False, f"step_delta_exceeded_joint{j + 1}"
    if not (-0.015 <= vec8[6] <= 0.020):
        return False, "gripper_out_of_range"
    x, y, z = fk_base_xyz((vec8[2], vec8[3], vec8[4], vec8[5]))
    if not (-0.460 <= x <= 0.380 and abs(y) <= 0.385 and -0.008 <= z <= 0.415):
        return False, "workspace_violation"
    in_chassis = (z < 0.132) and (-0.212 <= x <= 0.088) and (abs(y) <= 0.156)
    in_wheels = (z < 0.068) and (-0.050 <= x <= 0.050) and (abs(y) <= 0.184)
    in_lidar = (0.085 <= z <= 0.165) and (-0.075 <= x <= 0.005) and (abs(y) <= 0.048)
    if in_chassis or in_wheels or in_lidar:
        return False, "chassis_collision_keepout"
    return True, "ok"


def select_eval_episodes(dataset_dir: Path, num_episodes: int) -> List[Path]:
    """Selects tail episodes per scenario type (matching LeRobot's tail-end held-out episode split)."""
    ep_dir = dataset_dir / "episodes"
    jsonl_path = dataset_dir / "meta" / "episodes.jsonl"
    if jsonl_path.exists():
        by_type: Dict[str, List[int]] = defaultdict(list)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                by_type[str(rec.get("episode_type", "unknown"))].append(int(rec["episode_index"]))
        selected: List[int] = []
        per_bucket = max(1, math.ceil(num_episodes / max(1, len(by_type))))
        for indices in by_type.values():
            selected.extend(sorted(indices)[-per_bucket:])
        selected = sorted(set(selected))[:num_episodes]
        paths = [ep_dir / f"episode_{idx:06d}.npz" for idx in selected if (ep_dir / f"episode_{idx:06d}.npz").exists()]
        if paths:
            return paths
    all_eps = sorted(ep_dir.glob("episode_*.npz"))
    if not all_eps:
        raise FileNotFoundError(f"No episode_*.npz files found in {ep_dir}")
    return all_eps[-min(num_episodes, len(all_eps)):]


def main() -> None:
    _ensure_lerobot_python()
    import cv2
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    parser = argparse.ArgumentParser(description="Offline evaluation for trained Factrio SmolVLA checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "logs" / "checkpoints" / "smolvla_curobo_v5" / "final",
        help="Path to checkpoint directory (or parent run directory)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "logs" / "synth_curobo_8d",
        help="Path to dataset directory containing `episodes/` and `meta/episodes.jsonl`",
    )
    parser.add_argument("--num-episodes", type=int, default=27, help="Number of held-out episodes to evaluate")
    parser.add_argument("--stride", type=int, default=4, help="Frame stride per episode for fast teacher-forced check")
    parser.add_argument("--noise-scale", type=float, default=0.0, help="0.0 = deterministic zero-noise ODE flow")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)
    ds_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (REPO_ROOT / args.dataset_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Eval] Loading SmolVLA checkpoint: {ckpt_dir} (device={device})")
    policy = SmolVLAPolicy.from_pretrained(str(ckpt_dir)).to(device).eval()
    policy.config.n_action_steps = 1  # Evaluate fresh chunk prediction at each queried frame
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    ep_paths = select_eval_episodes(ds_dir, args.num_episodes)
    print(f"[Eval] Evaluating {len(ep_paths)} stratified tail episodes (stride={args.stride})...")

    abs_errs: List[np.ndarray] = []
    hold_gt_total = 0
    hold_pred_hits = 0
    active_gt_total = 0
    false_hold_cnt = 0
    cls_total = 0
    cls_correct = 0
    adapter_active_total = 0
    adapter_accept_cnt = 0
    reject_reasons: Dict[str, int] = defaultdict(int)
    infer_times_ms: List[float] = []

    for ep_p in ep_paths:
        with np.load(ep_p, allow_pickle=True) as d:
            jpegs = d["jpeg_frames"]
            states = d["observation_state"].astype(np.float32)
            gt_actions = d["action"].astype(np.float32)
            task_str = str(d["task"])
            ep_type = str(d["episode_type"]) if "episode_type" in d else "unknown"

        policy.reset()
        pre.reset()
        post.reset()

        indices = list(range(0, len(gt_actions), max(1, args.stride)))
        if (len(gt_actions) - 1) not in indices:
            indices.append(len(gt_actions) - 1)

        for t in indices:
            bgr = cv2.imdecode(np.frombuffer(bytes(jpegs[t]), dtype=np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_chw = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            state_t = torch.from_numpy(states[t])

            obs = {
                "observation.images.front": img_chw,
                "observation.state": state_t,
                "task": task_str,
            }
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            noise = None
            if args.noise_scale < 1.0:
                c_sz, m_dim = int(policy.config.chunk_size), int(policy.config.max_action_dim)
                noise = (
                    torch.zeros((1, c_sz, m_dim), device=device, dtype=torch.float32)
                    if args.noise_scale <= 0.0
                    else torch.randn((1, c_sz, m_dim), device=device, dtype=torch.float32) * args.noise_scale
                )
            t0 = time.perf_counter()
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu",
                dtype=torch.bfloat16,
                enabled=device.startswith("cuda"),
            ):
                pred = post(policy.select_action(pre(obs), noise=noise)).squeeze(0).float().cpu().numpy()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

            gt = gt_actions[t]
            dim = min(len(pred), len(gt))
            if "hold" not in ep_type and gt[7] >= -0.5:
                abs_errs.append(np.abs(pred[:dim] - gt[:dim]))

            if gt[7] < -0.5:
                hold_gt_total += 1
                if pred[7] < -0.5:
                    hold_pred_hits += 1
            else:
                active_gt_total += 1
                if pred[7] < -0.5:
                    false_hold_cnt += 1
                else:
                    adapter_active_total += 1
                    ok, reason = check_adapter_8d(pred[:8].tolist(), states[t, :4].tolist())
                    if ok:
                        adapter_accept_cnt += 1
                    else:
                        reject_reasons[reason] += 1

                if dim >= 11 and float(np.max(gt[8:11])) > 0.5:
                    cls_total += 1
                    if int(np.argmax(pred[8:11])) == int(np.argmax(gt[8:11])):
                        cls_correct += 1

    mae = np.mean(np.stack(abs_errs, axis=0), axis=0) if abs_errs else np.zeros(11, dtype=np.float32)
    joint_mae_deg = [float(math.degrees(x)) for x in mae[2:6]]
    grip_mae_mm = float(mae[6] * 1000.0)
    hold_recall = (hold_pred_hits / hold_gt_total * 100.0) if hold_gt_total else 0.0
    active_pass = ((active_gt_total - false_hold_cnt) / active_gt_total * 100.0) if active_gt_total else 0.0
    cls_acc = (cls_correct / cls_total * 100.0) if cls_total else 0.0
    adapter_rate = (adapter_accept_cnt / adapter_active_total * 100.0) if adapter_active_total else 0.0
    med_ms = float(np.median(infer_times_ms[1:] if len(infer_times_ms) > 1 else infer_times_ms))

    summary = {
        "checkpoint": str(ckpt_dir),
        "evaluated_episodes": len(ep_paths),
        "evaluated_frames": len(infer_times_ms),
        "mae_vx_mps": round(float(mae[0]), 4),
        "mae_wz_rps": round(float(mae[1]), 4),
        "mae_joints_rad": [round(float(x), 4) for x in mae[2:6]],
        "mae_joints_deg": [round(x, 2) for x in joint_mae_deg],
        "mae_gripper_mm": round(grip_mae_mm, 2),
        "hold_gate_recall_pct": round(hold_recall, 1),
        "non_hold_precision_pct": round(active_pass, 1),
        "class_3d_accuracy_pct": round(cls_acc, 1),
        "cpp_adapter_accept_pct": round(adapter_rate, 1),
        "adapter_reject_counts": dict(reject_reasons),
        "median_chunk_latency_ms": round(med_ms, 2),
        "chunk_equiv_control_hz": round(1000.0 / max(1e-3, med_ms) * 5.0, 1),
    }

    print("\n" + "=" * 74)
    print(" Factrio SmolVLA Offline Evaluation Report")
    print("=" * 74)
    print(f"  Checkpoint              : {ckpt_dir}")
    print(f"  Frames evaluated        : {summary['evaluated_frames']} ({len(ep_paths)} episodes)")
    print(f"  Base MAE (vx, wz)       : {summary['mae_vx_mps']:.4f} m/s, {summary['mae_wz_rps']:.4f} rad/s")
    print(f"  Arm Joint 1..4 MAE      : {summary['mae_joints_rad']} rad  ({summary['mae_joints_deg']} deg)")
    print(f"  Gripper MAE             : {summary['mae_gripper_mm']:.2f} mm")
    print(f"  HOLD Gate Recall        : {hold_pred_hits}/{hold_gt_total} ({hold_recall:.1f}%)")
    print(f"  Active Gate Non-Hold    : {active_gt_total - false_hold_cnt}/{active_gt_total} ({active_pass:.1f}%)")
    print(f"  3D Class Accuracy       : {cls_correct}/{cls_total} ({cls_acc:.1f}%)")
    print(f"  C++ ActionAdapter Pass  : {adapter_accept_cnt}/{adapter_active_total} ({adapter_rate:.1f}%)")
    if reject_reasons:
        print(f"  Adapter Reject Breakdown: {dict(reject_reasons)}")
    print(f"  GPU Chunk Inference     : {med_ms:.1f} ms/chunk (~{summary['chunk_equiv_control_hz']:.0f} Hz @ n_action_steps=5)")
    print("=" * 74)

    out_json = args.save_json or (ckpt_dir / "factrio_offline_eval.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_json}")


if __name__ == "__main__":
    main()
