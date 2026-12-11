#!/usr/bin/env python3
"""Live Training & Validation Progress Checker for Factrio SmolVLA.

Reads `<output-dir>/logs/val_metrics.csv`, `train_metrics.csv`, and `val_summary.json` while
`train_smolvla.py` is running (or after completion) to confirm convergence & check for overfitting.

Usage:
  python3 learning/check_train_status.py
  python3 learning/check_train_status.py --output-dir logs/checkpoints/smolvla_curobo_v5
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect live SmolVLA train/validation logs and checkpoints")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "logs" / "checkpoints" / "smolvla_curobo_v5",
        help="Training run output directory",
    )
    parser.add_argument("--tail", type=int, default=15, help="Number of recent validation rows to print")
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    log_dir = out_dir / "logs"
    train_csv = log_dir / "train_metrics.csv"
    val_csv = log_dir / "val_metrics.csv"
    summary_json = log_dir / "val_summary.json"
    curve_png = log_dir / "loss_curve.png"

    if not out_dir.exists():
        raise SystemExit(f"Run directory not found yet: {out_dir}")

    print("=" * 78)
    print(f" Factrio SmolVLA Training & Validation Status: {out_dir}")
    print("=" * 78)

    if train_csv.exists():
        with train_csv.open("r", encoding="utf-8") as f:
            t_rows = list(csv.DictReader(f))
        if t_rows:
            last_t = t_rows[-1]
            first_t = t_rows[0]
            print(
                f"  Latest Train Step : {last_t['step']} (epoch {last_t['epoch']}) | "
                f"train_loss: {first_t['train_loss']} -> {last_t['train_loss']} | "
                f"lr={last_t['lr']} | step_s={last_t['step_s']}s | VRAM={last_t['mem_gb']} GB"
            )
    else:
        print("  Latest Train Step : (waiting for first log_freq step...)")

    if summary_json.exists():
        s = json.loads(summary_json.read_text(encoding="utf-8"))
        print(
            f"  Best Validation   : eval_loss={s.get('best_eval_loss')} at step {s.get('best_eval_step')} | "
            f"best_ckpt_step={s.get('best_checkpoint_step')} (eval_loss={s.get('best_checkpoint_eval_loss')})"
        )
        print(f"  Trend Diagnosis   : {s.get('status_note', 'n/a')}")

    if val_csv.exists():
        with val_csv.open("r", encoding="utf-8") as f:
            v_rows = list(csv.DictReader(f))
        if v_rows:
            print("\n  [Validation History]")
            print(f"  {'Step':>7}  {'Epoch':>6}  {'TrainLoss':>10}  {'ValLoss':>10}  {'Best?':>6}  {'Saved Checkpoint'}")
            print("  " + "-" * 72)
            for r in v_rows[-args.tail :]:
                mark = "★ BEST" if r.get("is_best") in ("True", "1", "true") else ""
                ckpt = r.get("checkpoint_saved", "") or "-"
                print(
                    f"  {r['step']:>7}  {r['epoch']:>6}  {r['train_loss']:>10}  "
                    f"{r['eval_loss']:>10}  {mark:>6}  {ckpt}"
                )
    else:
        print("\n  [Validation History] (waiting for first eval_steps checkpoint...)")

    best_link = out_dir / "best"
    final_link = out_dir / "final"
    print("\n  [Artifacts]")
    if best_link.exists():
        print(f"    Best Val Checkpoint : {best_link} -> {best_link.resolve()}")
    if final_link.exists():
        print(f"    Latest Checkpoint   : {final_link} -> {final_link.resolve()}")
    if curve_png.exists():
        print(f"    Loss Curve Plot PNG : {curve_png}")
    print("=" * 78)


if __name__ == "__main__":
    main()
