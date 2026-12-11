#!/usr/bin/env python3
"""Official LeRobot 0.7+ SmolVLA Fine-Tuning Launcher for Factrio V5 11D Dataset.

Features:
  - Tailored to `logs/synth_curobo_8d/lerobot` (3,000 episodes, 164,226 frames, 10 Hz, 12 tasks, 5D -> 11D)
  - Real-time Validation & Train Metric Tracking during training:
      * `<output-dir>/logs/val_metrics.csv`   : periodic held-out episode `eval_loss` at every `eval_steps`
      * `<output-dir>/logs/train_metrics.csv` : periodic `train_loss`, `grad_norm`, `lr`, `step_s`, `mem_gb`
      * `<output-dir>/logs/val_summary.json`  : best validation step/loss & convergence diagnosis
      * `<output-dir>/logs/loss_curve.png`    : live Train vs Validation loss curve plot (updated every eval step!)
      * `<output-dir>/best`                   : symlink auto-updated to the lowest-`eval_loss` EMA checkpoint
      * `<output-dir>/final`                  : symlink auto-updated to the latest saved EMA checkpoint

Usage:
  # Recommended default (validates every 1,000 steps ~6 min, saves checkpoint every 2,000 steps ~12 min)
  python3 learning/train_smolvla.py

  # Custom validation / checkpoint interval (e.g. validate every 500 steps, save every 1,000 steps)
  python3 learning/train_smolvla.py --eval-steps 500 --save-freq 1000

  # Check validation progress anytime from another terminal while training runs:
  python3 learning/check_train_status.py
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMOLVLA_VENV_PY = Path("/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python")

RE_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
RE_TRAIN_STEP = re.compile(
    r"step:([0-9.]+[KMB]?)\s+smpl:[0-9.]+[KMB]?\s+ep:[0-9.]+[KMB]?\s+epch:([0-9.]+)\s+loss:([0-9.eE+-]+)\s+grdn:([0-9.eE+-]+)\s+lr:([0-9.eE+-]+)"
)
RE_STEP_S = re.compile(r"step_s:([0-9.]+)")
RE_MEM_GB = re.compile(r"mem_gb:([0-9.]+)")
RE_EVAL_LOSS = re.compile(r"step\s+(\d+):\s*eval_loss=([0-9.eE+-]+)")
RE_CKPT_SAVED = re.compile(r"Model weights successfully saved to\s+(.+?)!")


def _parse_human_int(tok: str) -> int:
    s = tok.strip().upper()
    mult = 1
    if s.endswith("K"):
        mult, s = 1_000, s[:-1]
    elif s.endswith("M"):
        mult, s = 1_000_000, s[:-1]
    elif s.endswith("B"):
        mult, s = 1_000_000_000, s[:-1]
    return int(round(float(s) * mult))


def _ensure_lerobot_python() -> None:
    """Re-exec seamlessly into the smolvla venv if invoked from system Python without lerobot."""
    try:
        import lerobot  # noqa: F401
        import yaml  # noqa: F401
        return
    except ImportError:
        venv_root = DEFAULT_SMOLVLA_VENV_PY.parents[1]
        if DEFAULT_SMOLVLA_VENV_PY.exists() and Path(sys.prefix).resolve() != venv_root.resolve():
            os.execv(str(DEFAULT_SMOLVLA_VENV_PY), [str(DEFAULT_SMOLVLA_VENV_PY), *sys.argv])
        raise SystemExit(
            "ERROR: `lerobot` is not installed in the current Python environment.\n"
            f"Run with: {DEFAULT_SMOLVLA_VENV_PY} {' '.join(sys.argv)}"
        )


def _hf_models_cached() -> bool:
    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    need = (
        "models--lerobot--smolvla_base",
        "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct",
    )
    return all((hf_hub / d).is_dir() for d in need)


def _resolve_lerobot_root(dataset_arg: Path) -> Path:
    cand = dataset_arg if dataset_arg.is_absolute() else (REPO_ROOT / dataset_arg)
    if (cand / "meta" / "info.json").exists() and (cand / "meta" / "tasks.parquet").exists():
        return cand.resolve()
    if (cand / "lerobot" / "meta" / "info.json").exists():
        return (cand / "lerobot").resolve()
    raise FileNotFoundError(
        f"Could not find LeRobot v3 dataset (`meta/info.json` + `meta/tasks.parquet`) under: {cand}"
    )


def _load_merged_config(config_path: Path, profile_override: str | None) -> Dict[str, Any]:
    import yaml

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if "model" not in raw:
        tr = raw.get("training", {})
        ds_gen = raw.get("dataset_generation", {})
        return {
            "dataset": {
                "repo_id": "factrio/recycling_curobo_8d",
                "root": "logs/synth_curobo_8d/lerobot",
                "fps": float(ds_gen.get("fps", 10.0)),
                "video_backend": "pyav",
                "return_uint8": True,
                "use_imagenet_stats": False,
                "enable_image_transforms": False,
                "eval_split": float(tr.get("eval_split", 0.05)),
                "rename_map": {"observation.images.front": "observation.images.camera1"},
            },
            "model": {
                "base_model": tr.get("base_model", "lerobot/smolvla_base"),
                "reset_input_features": True,
                "empty_cameras": 0,
                "chunk_size": int(tr.get("chunk_size", 16)),
                "n_action_steps": int(tr.get("n_action_steps", 3)),
                "num_steps": 20,
                "tokenizer_max_length": 48,
                "pad_language_to": "longest",
                "freeze_vision_encoder": bool(tr.get("freeze_vision_encoder", True)),
                "train_expert_only": bool(tr.get("train_expert_only", True)),
                "train_state_proj": bool(tr.get("train_state_proj", True)),
            },
            "training": {
                "batch_size": int(tr.get("batch_size", 16)),
                "grad_accum_steps": int(tr.get("grad_accum_steps", 4)),
                "steps": int(tr.get("steps", 30000)),
                "learning_rate": float(tr.get("learning_rate", 1e-4)),
                "decay_lr": float(tr.get("decay_lr", 1.0e-6)),
                "warmup_steps": int(tr.get("warmup_steps", 1000)),
                "weight_decay": 1e-10,
                "grad_clip_norm": 1.0,
                "use_ema": True,
                "ema_type": "warmup",
                "ema_max_decay": 0.999,
                "mixed_precision": "bf16" if tr.get("use_bf16", True) else "no",
                "tf32": True,
                "num_workers": 4,
                "seed": 1000,
                "log_freq": 100,
                "save_freq": int(tr.get("save_freq", 2000)),
                "eval_steps": int(tr.get("eval_steps", 1000)),
                "max_eval_samples": 512,
                "trackio_enable": False,
                "output_dir": "logs/checkpoints/smolvla_curobo_v5",
                "job_name": "factrio_smolvla_v5_11d",
            },
            "runtime": {
                "rate_hz": float(ds_gen.get("fps", 10.0)),
                "inference_noise_scale": 0.0,
                "model_action_dim": 11,
                "adapter_expected_dim": 8,
                "move_time_s": 0.15,
                "class_order": ["can", "pet_bottle", "paper_pack"],
            },
        }

    tr = dict(raw.get("training", {}))
    profiles = raw.get("profiles", {})
    prof_name = profile_override or tr.get("active_profile")
    if prof_name:
        if prof_name not in profiles:
            raise ValueError(f"Unknown profile {prof_name!r}. Available: {sorted(profiles)}")
        tr.update(profiles[prof_name])
        tr["active_profile"] = prof_name
    raw["training"] = tr
    return raw


def _build_meta_payload(lerobot_root: Path, cfg: Dict[str, Any], ds_info: Dict[str, Any]) -> Dict[str, Any]:
    tasks_list: List[str] = []
    tasks_pq = lerobot_root / "meta" / "tasks.parquet"
    if tasks_pq.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(tasks_pq)
            if "task_index" in df.columns:
                df = df.sort_values("task_index")
            tasks_list = [str(idx) for idx in df.index.tolist()]
        except Exception:
            tasks_list = []

    rt = cfg.get("runtime", {})
    md = cfg["model"]
    ds = cfg["dataset"]
    crop_4_3 = bool(rt.get("camera_aspect_crop_4_3", True))
    schema_ver = "factrio_vla_v7" if not crop_4_3 else "factrio_vla_v5"
    payload: Dict[str, Any] = {
        "schema_version": schema_ver,
        "base_model": md["base_model"],
        "dataset_root": str(lerobot_root),
        "fps": float(ds_info.get("fps", ds.get("fps", 10.0))),
        "rate_hz": float(rt.get("rate_hz", ds_info.get("fps", 10.0))),
        "model_action_dim": int(ds_info["features"]["action"]["shape"][0]),
        "expected_dim": int(rt.get("adapter_expected_dim", 8)),
        "state_dim": int(ds_info["features"]["observation.state"]["shape"][0]),
        "action_names": ds_info["features"]["action"].get("names", []),
        "state_names": ds_info["features"]["observation.state"].get("names", []),
        "chunk_size": int(md["chunk_size"]),
        "n_action_steps": int(md["n_action_steps"]),
        "num_steps": int(md.get("num_steps", 20)),
        "camera_aspect_crop_4_3": crop_4_3,
        "inference_noise_scale": float(rt.get("inference_noise_scale", 0.0)),
        "move_time_s": float(rt.get("move_time_s", 0.15)),
        "rename_map": ds.get("rename_map", {"observation.images.front": "observation.images.camera1"}),
        "class_order": rt.get("class_order", ["can", "pet_bottle", "paper_pack"]),
        "hold_gate_threshold": float(rt.get("hold_gate_threshold", -0.5)),
        "done_gate_threshold": float(rt.get("done_gate_threshold", 0.5)),
        "class_conf_threshold": float(rt.get("class_conf_threshold", 0.35)),
        "trained_tasks": tasks_list,
    }
    if "runtime_n_action_steps" in rt:
        payload["runtime_n_action_steps"] = int(rt["runtime_n_action_steps"])
    if "runtime_num_steps" in rt:
        payload["runtime_num_steps"] = int(rt["runtime_num_steps"])
    return payload


def _update_symlink(link_path: Path, target_dir: Path) -> None:
    if not target_dir.is_dir():
        return
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    rel_target = os.path.relpath(target_dir.resolve(), link_path.parent.resolve())
    link_path.symlink_to(rel_target)


def _preferred_pm_dir(step_dir: Path) -> Optional[Path]:
    for sub in ("pretrained_model_ema", "pretrained_model"):
        cand = step_dir / sub
        if (cand / "model.safetensors").exists():
            return cand
    return None


def _prune_old_checkpoints(output_dir: Path, keep_last_n: int, best_ckpt_step: Optional[int]) -> None:
    """Prunes older intermediate checkpoints while ALWAYS preserving `best`, `last`, and newest `keep_last_n`."""
    if keep_last_n <= 0:
        return
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return
    protected_dirs = set()
    for link_p in (output_dir / "best", output_dir / "final", ckpt_root / "last"):
        if link_p.exists():
            res_p = link_p.resolve()
            protected_dirs.add(res_p if res_p.parent == ckpt_root else res_p.parent)
    if best_ckpt_step is not None:
        protected_dirs.add((ckpt_root / f"{best_ckpt_step:06d}").resolve())

    step_dirs = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit())
    if len(step_dirs) <= keep_last_n:
        return
    for old_d in step_dirs[:-keep_last_n]:
        if old_d.resolve() not in protected_dirs:
            shutil.rmtree(old_d, ignore_errors=True)
            print(f"[DiskGuard] Pruned old intermediate checkpoint: {old_d.name}")


def _prepare_resume_checkpoint(output_dir: Path, keep_last_n: int, dry_run: bool) -> Path:
    """Finds highest valid checkpoint, heals missing `ema_state.safetensors` from `pretrained_model_ema`, & checks disk."""
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"No `checkpoints/` directory found under {output_dir} to --resume.")

    step_dirs = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and not p.is_symlink() and p.name.isdigit())
    valid_dirs: List[Path] = []
    for d in step_dirs:
        has_pm = (d / "pretrained_model" / "model.safetensors").exists() and (
            d / "pretrained_model" / "train_config.json"
        ).exists()
        has_ts = (d / "training_state" / "training_step.json").exists() and (
            d / "training_state" / "optimizer_state.safetensors"
        ).exists()
        if has_pm and has_ts:
            valid_dirs.append(d)

    if not valid_dirs:
        raise FileNotFoundError(f"No valid resumable checkpoint with `training_state` found under {ckpt_root}.")

    chosen = valid_dirs[-1]
    if not dry_run:
        if keep_last_n > 0:
            _prune_old_checkpoints(output_dir, keep_last_n, None)

        free_gb = shutil.disk_usage(output_dir).free / (1024**3)
        if free_gb < 3.5:
            raise RuntimeError(
                f"Insufficient free disk space ({free_gb:.2f} GB < 3.50 GB) on {output_dir}.\n"
                "  -> Free disk space (or pass `--keep-last-n 3`) before resuming."
            )

        # Heal `training_state/ema_state.safetensors` from `pretrained_model_ema/model.safetensors` if truncated by disk-full
        ema_state_p = chosen / "training_state" / "ema_state.safetensors"
        pm_ema_p = chosen / "pretrained_model_ema" / "model.safetensors"
        if not ema_state_p.exists() and pm_ema_p.exists():
            prev_emas = [d / "training_state" / "ema_state.safetensors" for d in valid_dirs[:-1] if (d / "training_state" / "ema_state.safetensors").exists()]
            if prev_emas:
                import torch
                from safetensors import safe_open
                from safetensors.torch import save_file

                with safe_open(prev_emas[-1], framework="pt") as ref_f:
                    ema_keys = list(ref_f.keys())
                ts_meta = json.loads((chosen / "training_state" / "training_step.json").read_text(encoding="utf-8"))
                grad_acc = max(1, int(ts_meta.get("grad_accum_steps") or 1))
                num_upd = int(ts_meta["step"]) // grad_acc
                tensors = {}
                with safe_open(pm_ema_p, framework="pt") as ema_f:
                    avail = set(ema_f.keys())
                    for k in ema_keys:
                        if k in avail:
                            tensors[k] = ema_f.get_tensor(k).to(torch.float32).contiguous()
                if len(tensors) == len(ema_keys):
                    save_file(tensors, str(ema_state_p), metadata={"num_updates": str(num_upd)})
                    print(f"[ResumeHeal] Reconstructed {ema_state_p.name} ({len(tensors)} float32 EMA tensors, updates={num_upd}).")

        last_link = ckpt_root / "last"
        if last_link.is_symlink() or last_link.is_file():
            last_link.unlink()
        last_link.symlink_to(chosen.name)

    return chosen / "pretrained_model" / "train_config.json"


def _render_loss_curve_png(
    png_path: Path,
    train_pts: List[Tuple[int, float]],
    val_pts: List[Tuple[int, float]],
    max_steps: int,
) -> None:
    """Draws a crisp Train vs Validation loss curve PNG using OpenCV (no matplotlib dependency needed)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return

    if not train_pts and not val_pts:
        return

    w, h = 960, 540
    pad_l, pad_r, pad_t, pad_b = 88, 36, 56, 64
    img = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)

    all_vals = [v for _, v in train_pts] + [v for _, v in val_pts]
    y_min = max(0.0, min(all_vals) * 0.90)
    y_max = max(y_min + 1e-3, np.percentile(all_vals, 98) * 1.08 if len(all_vals) > 8 else max(all_vals) * 1.08)
    x_max = max(max_steps, max([s for s, _ in train_pts] + [s for s, _ in val_pts] + [1]))

    def to_px(step_v: int, loss_v: float) -> Tuple[int, int]:
        clamped = min(max(loss_v, y_min), y_max)
        px = int(pad_l + (step_v / max(1, x_max)) * (w - pad_l - pad_r))
        py = int(h - pad_b - ((clamped - y_min) / (y_max - y_min)) * (h - pad_t - pad_b))
        return px, py

    # Grid & axes
    for i in range(6):
        gy = int(pad_t + i * (h - pad_t - pad_b) / 5)
        yv = y_max - i * (y_max - y_min) / 5
        cv2.line(img, (pad_l, gy), (w - pad_r, gy), (48, 52, 62), 1)
        cv2.putText(img, f"{yv:.3f}", (12, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 186, 196), 1, cv2.LINE_AA)

    for i in range(6):
        sv = int(round(i * x_max / 5))
        gx, _ = to_px(sv, y_min)
        cv2.line(img, (gx, pad_t), (gx, h - pad_b), (42, 46, 56), 1)
        cv2.putText(img, f"{sv}", (gx - 18, h - pad_b + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 186, 196), 1, cv2.LINE_AA)

    cv2.rectangle(img, (pad_l, pad_t), (w - pad_r, h - pad_b), (110, 118, 132), 1)

    # Train loss polyline (cyan-blue)
    if len(train_pts) >= 2:
        pts = np.array([to_px(s, v) for s, v in train_pts], dtype=np.int32)
        cv2.polylines(img, [pts], False, (235, 175, 70), 2, cv2.LINE_AA)
    elif len(train_pts) == 1:
        cv2.circle(img, to_px(*train_pts[0]), 4, (235, 175, 70), -1, cv2.LINE_AA)

    # Validation loss polyline + markers (bright green / gold best)
    if val_pts:
        v_px = [to_px(s, v) for s, v in val_pts]
        if len(v_px) >= 2:
            cv2.polylines(img, [np.array(v_px, dtype=np.int32)], False, (100, 235, 130), 2, cv2.LINE_AA)
        for p in v_px:
            cv2.circle(img, p, 5, (100, 235, 130), -1, cv2.LINE_AA)
        best_s, best_v = min(val_pts, key=lambda x: x[1])
        bp = to_px(best_s, best_v)
        cv2.circle(img, bp, 8, (60, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(
            img,
            f"BEST val={best_v:.4f} @ step {best_s}",
            (min(w - 270, max(pad_l + 8, bp[0] - 80)), max(pad_t + 20, bp[1] - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (80, 230, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        img,
        "Factrio SmolVLA — Train vs Held-Out Validation Loss",
        (pad_l, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (240, 244, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(img, "Train Loss", (w - 250, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 175, 70), 2, cv2.LINE_AA)
    cv2.putText(img, "Val Loss", (w - 130, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 235, 130), 2, cv2.LINE_AA)
    cv2.putText(img, "Training Steps (micro-batches)", (w // 2 - 90, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 196, 205), 1, cv2.LINE_AA)

    tmp_png = png_path.with_suffix(".tmp.png")
    cv2.imwrite(str(tmp_png), img)
    tmp_png.replace(png_path)


def _run_with_live_validation_monitor(
    cmd: List[str],
    env: Dict[str, str],
    output_dir: Path,
    meta_payload: Dict[str, Any],
    max_steps: int,
    keep_last_n: int = 4,
) -> None:
    """Streams `lerobot-train` while persisting train/val CSVs, loss_curve.png, and `best`/`final` symlinks."""
    run_env = dict(env)
    run_env["PYTHONUNBUFFERED"] = "1"

    log_dir = output_dir / "logs"
    raw_log_buffer: List[str] = []
    log_initialized = False
    passed_validate = False

    train_pts: List[Tuple[int, float]] = []
    val_pts: List[Tuple[int, float]] = []
    eval_by_step: Dict[int, float] = {}
    latest_train_loss: Optional[float] = None
    latest_epoch: str = "0.00"
    best_eval_loss = float("inf")
    best_eval_step: Optional[int] = None
    best_ckpt_eval_loss = float("inf")
    best_ckpt_step: Optional[int] = None

    # Preload prior CSV history if `--resume`
    if (log_dir / "train_metrics.csv").exists():
        with (log_dir / "train_metrics.csv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                train_pts.append((int(r["step"]), float(r["train_loss"])))
    if (log_dir / "val_metrics.csv").exists():
        with (log_dir / "val_metrics.csv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s_i, v_f = int(r["step"]), float(r["eval_loss"])
                val_pts.append((s_i, v_f))
                eval_by_step[s_i] = v_f
                if v_f < best_eval_loss:
                    best_eval_loss, best_eval_step = v_f, s_i

    def ensure_log_files() -> bool:
        nonlocal log_initialized
        if log_initialized:
            return True
        if not output_dir.is_dir() and not passed_validate:
            return False
        log_dir.mkdir(parents=True, exist_ok=True)
        train_csv = log_dir / "train_metrics.csv"
        if not train_csv.exists():
            train_csv.write_text("step,epoch,train_loss,grad_norm,lr,step_s,mem_gb,timestamp\n", encoding="utf-8")
        val_csv = log_dir / "val_metrics.csv"
        if not val_csv.exists():
            val_csv.write_text(
                "step,epoch,train_loss,eval_loss,best_eval_loss,is_best,checkpoint_saved,timestamp\n",
                encoding="utf-8",
            )
        if raw_log_buffer:
            with (log_dir / "train.log").open("a", encoding="utf-8") as lf:
                lf.writelines(raw_log_buffer)
            raw_log_buffer.clear()
        log_initialized = True
        return True

    def write_val_summary(checkpoint_note: str = "") -> None:
        if not ensure_log_files():
            return
        if len(val_pts) >= 2:
            first_v, last_v = val_pts[0][1], val_pts[-1][1]
            if last_v <= best_eval_loss * 1.03:
                note = f"CONVERGING WELL (val_loss {first_v:.4f} -> {last_v:.4f})"
            else:
                note = f"VAL LOSS ABOVE BEST ({last_v:.4f} vs best {best_eval_loss:.4f} @ step {best_eval_step}); prefer `best` link"
        elif len(val_pts) == 1:
            note = f"INITIAL VALIDATION RECORDED (val_loss={val_pts[0][1]:.4f})"
        else:
            note = "WAITING FOR FIRST VALIDATION STEP"
        payload = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "num_validations": len(val_pts),
            "best_eval_loss": round(best_eval_loss, 6) if best_eval_step is not None else None,
            "best_eval_step": best_eval_step,
            "best_checkpoint_eval_loss": round(best_ckpt_eval_loss, 6) if best_ckpt_step is not None else None,
            "best_checkpoint_step": best_ckpt_step,
            "latest_eval_loss": round(val_pts[-1][1], 6) if val_pts else None,
            "latest_eval_step": val_pts[-1][0] if val_pts else None,
            "last_checkpoint": checkpoint_note or None,
            "status_note": note,
        }
        (log_dir / "val_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    proc = subprocess.Popen(
        cmd,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None

    for raw_line in proc.stdout:
        sys.stdout.write(raw_line)
        sys.stdout.flush()

        clean = RE_ANSI.sub("", raw_line)
        if not passed_validate and ("Creating dataset" in clean or "Logs will be saved locally" in clean):
            passed_validate = True

        if ensure_log_files():
            with (log_dir / "train.log").open("a", encoding="utf-8") as lf:
                lf.write(raw_line)
        else:
            raw_log_buffer.append(raw_line)

        now_iso = datetime.now().isoformat(timespec="seconds")

        m_tr = RE_TRAIN_STEP.search(clean)
        if m_tr:
            step_i = _parse_human_int(m_tr.group(1))
            latest_epoch = m_tr.group(2)
            latest_train_loss = float(m_tr.group(3))
            grdn = m_tr.group(4)
            lr_s = m_tr.group(5)
            m_ss = RE_STEP_S.search(clean)
            m_mb = RE_MEM_GB.search(clean)
            step_s = m_ss.group(1) if m_ss else ""
            mem_gb = m_mb.group(1) if m_mb else ""
            train_pts.append((step_i, latest_train_loss))
            if ensure_log_files():
                with (log_dir / "train_metrics.csv").open("a", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerow(
                        [step_i, latest_epoch, f"{latest_train_loss:.4f}", grdn, lr_s, step_s, mem_gb, now_iso]
                    )

        m_ev = RE_EVAL_LOSS.search(clean)
        if m_ev:
            ev_step = int(m_ev.group(1))
            ev_loss = float(m_ev.group(2))
            is_best = ev_loss < best_eval_loss
            if is_best:
                best_eval_loss = ev_loss
                best_eval_step = ev_step
            val_pts.append((ev_step, ev_loss))
            eval_by_step[ev_step] = ev_loss
            if ensure_log_files():
                tr_str = f"{latest_train_loss:.4f}" if latest_train_loss is not None else ""
                step_ckpt_dir = output_dir / "checkpoints" / f"{ev_step:06d}"
                ckpt_tag = f"checkpoints/{ev_step:06d}" if step_ckpt_dir.exists() else ""
                with (log_dir / "val_metrics.csv").open("a", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerow(
                        [ev_step, latest_epoch, tr_str, f"{ev_loss:.4f}", f"{best_eval_loss:.4f}", is_best, ckpt_tag, now_iso]
                    )
                _render_loss_curve_png(log_dir / "loss_curve.png", train_pts, val_pts, max_steps)
                write_val_summary()

        m_ck = RE_CKPT_SAVED.search(clean)
        if m_ck:
            saved_pm = Path(m_ck.group(1).strip())
            if saved_pm.is_dir():
                (saved_pm / "factrio_adapter_meta.json").write_text(
                    json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                step_parent = saved_pm.parent
                pref_pm = _preferred_pm_dir(step_parent) or saved_pm
                _update_symlink(output_dir / "final", pref_pm)
                try:
                    ck_step = int(step_parent.name)
                except ValueError:
                    ck_step = -1
                if ck_step in eval_by_step and eval_by_step[ck_step] <= best_ckpt_eval_loss:
                    best_ckpt_eval_loss = eval_by_step[ck_step]
                    best_ckpt_step = ck_step
                    _update_symlink(output_dir / "best", pref_pm)
                    # Annotate checkpoint path in val_metrics.csv last matching row
                    val_csv_p = log_dir / "val_metrics.csv"
                    if val_csv_p.exists():
                        rows = list(csv.reader(val_csv_p.open("r", encoding="utf-8")))
                        for r in reversed(rows[1:]):
                            if int(r[0]) == ck_step:
                                r[6] = str(pref_pm.relative_to(output_dir))
                                break
                        with val_csv_p.open("w", encoding="utf-8", newline="") as wf:
                            csv.writer(wf).writerows(rows)
                    write_val_summary(str(pref_pm.relative_to(output_dir)))
                if keep_last_n > 0:
                    _prune_old_checkpoints(output_dir, keep_last_n, best_ckpt_step)

    rc = proc.wait()
    if ensure_log_files() and (train_pts or val_pts):
        _render_loss_curve_png(log_dir / "loss_curve.png", train_pts, val_pts, max_steps)
        write_val_summary()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _finalize_checkpoint_links(output_dir: Path, meta_payload: Dict[str, Any]) -> Tuple[Optional[Path], Optional[Path]]:
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return None, None

    for sub in ("pretrained_model", "pretrained_model_ema"):
        for pm_dir in sorted(ckpt_root.glob(f"*/{sub}")):
            if pm_dir.is_dir():
                (pm_dir / "factrio_adapter_meta.json").write_text(
                    json.dumps(meta_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

    last_pm = _preferred_pm_dir(ckpt_root / "last")
    if last_pm is None:
        step_dirs = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name != "last")
        if step_dirs:
            last_pm = _preferred_pm_dir(step_dirs[-1])

    final_link = output_dir / "final"
    if last_pm is not None:
        _update_symlink(final_link, last_pm)

    best_link = output_dir / "best"
    if not best_link.exists() and last_pm is not None:
        _update_symlink(best_link, last_pm)

    return (best_link if best_link.exists() else None), (final_link if final_link.exists() else None)


def main() -> None:
    _ensure_lerobot_python()
    import torch

    parser = argparse.ArgumentParser(
        description="Fine-tune SmolVLA (.safetensors) on Factrio V5 3,000-ep 11D dataset (LeRobot 0.7+)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "learning" / "configs" / "smolvla_train.yaml",
        help="Path to SmolVLA training YAML config",
    )
    parser.add_argument(
        "--profile",
        choices=["rtx5060_8gb", "rtx5060_fast", "workstation_64gb"],
        default=None,
        help="Hardware preset override from smolvla_train.yaml",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override dataset directory (either `logs/synth_curobo_8d` or `logs/synth_curobo_8d/lerobot`)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override checkpoint output directory (default: logs/checkpoints/smolvla_curobo_v5)",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Override base model repo or local checkpoint path (e.g. lerobot/smolvla_base or logs/checkpoints/smolvla_curobo_v5/final)",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override total training micro-batch steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-step micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override action chunk horizon (default: 16)")
    parser.add_argument("--n-action-steps", type=int, default=None, help="Override closed-loop steps per chunk (default: 3)")
    parser.add_argument("--eval-split", type=float, default=None, help="Override held-out episode fraction (default: 0.05)")
    parser.add_argument("--eval-steps", type=int, default=None, help="Run & save validation loss every N steps (default: 1000)")
    parser.add_argument("--save-freq", type=int, default=None, help="Save checkpoint every N steps (default: 2000)")
    parser.add_argument(
        "--keep-last-n",
        type=int,
        default=4,
        help="Keep only newest N checkpoints (+ best) to prevent disk-full (0 = keep all)",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader worker count")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (auto-detected if omitted)")
    parser.add_argument("--resume", action="store_true", help="Resume from <output-dir>/checkpoints/last/pretrained_model")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing <output-dir> before starting fresh")
    parser.add_argument("--online", action="store_true", help="Force online HuggingFace Hub checks even when cached")
    parser.add_argument("--trackio", action="store_true", help="Enable local Trackio metrics database")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 4-step end-to-end GPU + validation + checkpoint test")
    parser.add_argument("--dry-run", action="store_true", help="Print validated lerobot-train command without executing")
    args = parser.parse_args()

    cfg_path = args.config if args.config.is_absolute() else (REPO_ROOT / args.config)
    cfg = _load_merged_config(cfg_path, args.profile)
    ds_cfg = cfg["dataset"]
    md_cfg = cfg["model"]
    tr_cfg = cfg["training"]

    lerobot_root = _resolve_lerobot_root(args.dataset_dir or Path(ds_cfg["root"]))
    ds_info = json.loads((lerobot_root / "meta" / "info.json").read_text(encoding="utf-8"))

    raw_out = args.output_dir or Path(tr_cfg["output_dir"])
    output_dir = (raw_out if raw_out.is_absolute() else (REPO_ROOT / raw_out)).resolve()
    if args.smoke_test and args.output_dir is None:
        output_dir = (REPO_ROOT / "logs" / "checkpoints" / "_smoke_test_smolvla").resolve()
        if output_dir.exists():
            shutil.rmtree(output_dir)

    if args.overwrite and output_dir.exists() and not args.resume:
        print(f"[Train] Removing existing output directory (--overwrite): {output_dir}")
        shutil.rmtree(output_dir)

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    batch_size = int(args.batch_size or tr_cfg["batch_size"])
    grad_accum = int(args.grad_accum or tr_cfg["grad_accum_steps"])
    steps = 4 if args.smoke_test else int(args.steps or tr_cfg["steps"])
    lr = float(args.lr or tr_cfg["learning_rate"])
    decay_lr = float(tr_cfg.get("decay_lr", 1.0e-6))
    warmup_steps = 0 if args.smoke_test else min(int(tr_cfg.get("warmup_steps", 1000)), max(1, steps // 5))
    chunk_size = int(args.chunk_size or md_cfg["chunk_size"])
    n_action_steps = int(args.n_action_steps or md_cfg["n_action_steps"])
    eval_split = float(args.eval_split if args.eval_split is not None else ds_cfg.get("eval_split", 0.05))
    save_freq = 2 if args.smoke_test else int(args.save_freq if args.save_freq is not None else tr_cfg.get("save_freq", 2000))
    if args.smoke_test:
        eval_steps = 2 if eval_split > 0.0 else 0
        max_eval_samples = 32
    else:
        eval_steps = (
            0
            if eval_split <= 0.0
            else int(args.eval_steps if args.eval_steps is not None else tr_cfg.get("eval_steps", 1000))
        )
        max_eval_samples = int(tr_cfg.get("max_eval_samples", 512))
    log_freq = 2 if args.smoke_test else int(tr_cfg.get("log_freq", 100))
    num_workers = 2 if args.smoke_test else int(args.num_workers if args.num_workers is not None else tr_cfg.get("num_workers", 4))

    mixed_precision = str(tr_cfg.get("mixed_precision", "bf16"))
    if device != "cuda" and mixed_precision in ("fp16", "bf16"):
        mixed_precision = "no"

    lerobot_train_bin = Path(sys.executable).parent / "lerobot-train"
    cmd_bin = str(lerobot_train_bin) if lerobot_train_bin.exists() else "lerobot-train"

    if args.resume:
        resume_cfg = _prepare_resume_checkpoint(output_dir, args.keep_last_n, args.dry_run)
        cmd = [
            cmd_bin,
            "--resume=true",
            f"--config_path={resume_cfg}",
            f"--steps={steps}",
        ]
    else:
        if output_dir.exists() and any(output_dir.iterdir()) and not args.dry_run:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}\n"
                "  -> Pass `--resume` to continue training, `--overwrite` to start fresh, or `--output-dir <new_path>`."
            )
        base_model_path = str(args.base_model or md_cfg["base_model"])
        reset_in_feat = (
            (base_model_path == "lerobot/smolvla_base")
            if args.base_model
            else bool(md_cfg.get("reset_input_features", True))
        )
        rename_json = json.dumps(ds_cfg.get("rename_map", {"observation.images.front": "observation.images.camera1"}))
        cmd = [
            cmd_bin,
            f"--policy.path={base_model_path}",
            f"--dataset.repo_id={ds_cfg['repo_id']}",
            f"--dataset.root={lerobot_root}",
            f"--dataset.video_backend={ds_cfg.get('video_backend', 'pyav')}",
            f"--dataset.return_uint8={'true' if ds_cfg.get('return_uint8', True) else 'false'}",
            f"--dataset.use_imagenet_stats={'true' if ds_cfg.get('use_imagenet_stats', False) else 'false'}",
            f"--dataset.image_transforms.enable={'true' if ds_cfg.get('enable_image_transforms', False) else 'false'}",
            f"--dataset.eval_split={eval_split}",
            f"--rename_map={rename_json}",
            *(["--policy.input_features=null"] if reset_in_feat else []),
            f"--policy.empty_cameras={int(md_cfg.get('empty_cameras', 0))}",
            f"--policy.device={device}",
            f"--policy.chunk_size={chunk_size}",
            f"--policy.n_action_steps={n_action_steps}",
            f"--policy.num_steps={int(md_cfg.get('num_steps', 20))}",
            f"--policy.tokenizer_max_length={int(md_cfg.get('tokenizer_max_length', 48))}",
            f"--policy.pad_language_to={md_cfg.get('pad_language_to', 'longest')}",
            f"--policy.freeze_vision_encoder={'true' if md_cfg.get('freeze_vision_encoder', True) else 'false'}",
            f"--policy.train_expert_only={'true' if md_cfg.get('train_expert_only', True) else 'false'}",
            f"--policy.train_state_proj={'true' if md_cfg.get('train_state_proj', True) else 'false'}",
            f"--policy.optimizer_lr={lr}",
            f"--policy.optimizer_weight_decay={float(tr_cfg.get('weight_decay', 1e-10))}",
            f"--policy.optimizer_grad_clip_norm={float(tr_cfg.get('grad_clip_norm', 1.0))}",
            f"--policy.scheduler_warmup_steps={warmup_steps}",
            f"--policy.scheduler_decay_steps={steps}",
            f"--policy.scheduler_decay_lr={decay_lr}",
            "--policy.push_to_hub=false",
            "--save_checkpoint_to_hub=false",
            # Quoted: draccus parses a bare `no` as YAML bool False.
            f'--accelerator.mixed_precision="{mixed_precision}"',
            f"--accelerator.gradient_accumulation.steps={grad_accum}",
            *(
                [
                    f"--ema.type={tr_cfg.get('ema_type', 'warmup')}",
                    f"--ema.max_decay={float(tr_cfg.get('ema_max_decay', 0.999))}",
                ]
                if tr_cfg.get("use_ema", True)
                else []
            ),
            f"--tf32={'true' if tr_cfg.get('tf32', True) and device == 'cuda' else 'false'}",
            f"--batch_size={batch_size}",
            f"--num_workers={num_workers}",
            f"--steps={steps}",
            f"--log_freq={log_freq}",
            f"--save_freq={save_freq}",
            f"--eval_steps={eval_steps}",
            f"--max_eval_samples={max_eval_samples}",
            "--env_eval_freq=0",
            f"--trackio.enable={'true' if (args.trackio or tr_cfg.get('trackio_enable', False)) else 'false'}",
            f"--seed={int(tr_cfg.get('seed', 1000))}",
            f"--job_name={tr_cfg.get('job_name', 'factrio_smolvla_v5_11d')}",
            f"--output_dir={output_dir}",
        ]

    total_frames = int(ds_info.get("total_frames", 0))
    train_frames_est = max(1, int(round(total_frames * (1.0 - eval_split))))
    eff_batch = batch_size * grad_accum
    opt_updates = max(1, steps // grad_accum)
    est_epochs = (steps * batch_size) / train_frames_est

    env = os.environ.copy()
    offline_cached = (not args.online) and _hf_models_cached()
    if offline_cached:
        env["HF_HUB_OFFLINE"] = "1"

    print("=" * 78)
    print(" Factrio SmolVLA Fine-Tuning (Official LeRobot 0.7+ Pipeline)")
    print("=" * 78)
    print(f"  Profile         : {tr_cfg.get('active_profile', 'custom')}{' [SMOKE-TEST]' if args.smoke_test else ''}")
    print(f"  Device / AMP    : {device} (mixed_precision={mixed_precision}, EMA={tr_cfg.get('use_ema', True)}, HF_HUB_OFFLINE={int(offline_cached)})")
    print(
        f"  Dataset         : {lerobot_root}\n"
        f"                    {ds_info.get('total_episodes')} eps | {total_frames} frames @ {ds_info.get('fps')} Hz | "
        f"{ds_info.get('total_tasks')} tasks | eval_split={eval_split:.2f}"
    )
    print(
        f"  Batch / Steps   : batch_size={batch_size} x grad_accum={grad_accum} = eff_batch {eff_batch} | "
        f"steps={steps} ({opt_updates} optimizer updates, ~{est_epochs:.2f} epochs)"
    )
    print(
        f"  Validation/Save : eval_steps={eval_steps} (max_samples={max_eval_samples}) | save_freq={save_freq}\n"
        f"                    -> {output_dir / 'logs' / 'val_metrics.csv'} & loss_curve.png"
    )
    print(f"  Output Dir      : {output_dir}")
    print("=" * 78)
    print("[Command]\n  " + " \\\n    ".join(cmd) + "\n")

    if args.dry_run:
        return

    meta_payload = _build_meta_payload(lerobot_root, cfg, ds_info)
    _run_with_live_validation_monitor(cmd, env, output_dir, meta_payload, steps, keep_last_n=args.keep_last_n)
    best_link, final_link = _finalize_checkpoint_links(output_dir, meta_payload)
    ckpt_target = best_link or final_link or (output_dir / "checkpoints" / "last" / "pretrained_model")

    print("\n" + "=" * 78)
    print(f"[DONE] Best Validation Checkpoint : {best_link}")
    print(f"[DONE] Latest Final Checkpoint    : {final_link}")
    print(f"[DONE] Validation History & Plot  : {output_dir / 'logs' / 'val_metrics.csv'} | {output_dir / 'logs' / 'loss_curve.png'}")
    print("  1) Inspect validation summary table:")
    print(f"       python3 learning/check_train_status.py --output-dir {output_dir}")
    print("  2) Offline physical error (deg/mm) & safety gate check:")
    print(f"       python3 learning/eval_smolvla_offline.py --checkpoint {ckpt_target}")
    print("  3) Launch live ROS 2 VLA inference + C++ ActionAdapter right away:")
    print(f"       bash scripts/vla_policy.sh checkpoint:={ckpt_target} dry_run:=false")
    print("=" * 78)


if __name__ == "__main__":
    main()
