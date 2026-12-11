#!/usr/bin/env python3
"""LEGS-Style Deterministic Color Calibration Matrix Fitter (3x3 + bias).

Fits an affine color-correction matrix mapping synthetic/iPhone rendered RGB colors
to the robot's Intel RealSense deployment camera RGB colors (with AE/AWB locked):

    c_deploy ≈ M @ c_source + b

Usage tomorrow (Day 1):
  1. Capture a reference frame of the workspace (or ColorChecker / colored objects) from:
       - Source (3DGS / simulator render or smartphone scan frame): --source src.png
       - Target (RealSense `/rgbd/frame` color image with AE/AWB fixed): --target realsense.png
  2. Provide matching ROI patch centers `--points x1,y1 x2,y2 ...` (or whole aligned images)
     and save `calibration.json` for use during synthetic dataset rendering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def sample_patches(img_rgb: np.ndarray, pts: List[Tuple[int, int]], radius: int = 5) -> np.ndarray:
    samples = []
    h, w, _ = img_rgb.shape
    for x, y in pts:
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        patch = img_rgb[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64) / 255.0
        samples.append(np.median(patch, axis=0))
    return np.vstack(samples)  # [N, 3]


def fit_affine_color_matrix(src_rgb: np.ndarray, tgt_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Solves least-squares [src_rgb, 1] @ W = tgt_rgb -> M (3x3), b (3,)."""
    ones = np.ones((src_rgb.shape[0], 1), dtype=np.float64)
    design = np.hstack([src_rgb, ones])  # [N, 4]
    weights, _, _, _ = np.linalg.lstsq(design, tgt_rgb, rcond=None)  # [4, 3]
    matrix_3x3 = weights[:3, :].T  # [3, 3]
    bias_3 = weights[3, :]         # [3]
    return matrix_3x3, bias_3


def apply_color_calibration(img_rgb: np.ndarray, matrix_3x3: np.ndarray, bias_3: np.ndarray) -> np.ndarray:
    arr = img_rgb.astype(np.float32) / 255.0
    calibrated = arr @ matrix_3x3.T.astype(np.float32) + bias_3.astype(np.float32)
    return np.clip(calibrated * 255.0, 0, 255).astype(np.uint8)


def parse_xy_list(items: List[str]) -> List[Tuple[int, int]]:
    out = []
    for item in items:
        x_s, y_s = item.split(",")
        out.append((int(x_s), int(y_s)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit LEGS 3x3 + bias color calibration matrix.")
    parser.add_argument("--source", type=Path, required=True, help="Source RGB image (sim / 3DGS)")
    parser.add_argument("--target", type=Path, required=True, help="Target RealSense RGB image")
    parser.add_argument("--src-points", nargs="*", default=[], help="List of x,y patch centers in source")
    parser.add_argument("--tgt-points", nargs="*", default=[], help="List of x,y patch centers in target")
    parser.add_argument("--output", type=Path, default=Path("color_calibration.json"))
    parser.add_argument("--preview", type=Path, default=None, help="Optional path to save corrected preview")
    args = parser.parse_args()

    src_bgr = cv2.imread(str(args.source), cv2.IMREAD_COLOR)
    tgt_bgr = cv2.imread(str(args.target), cv2.IMREAD_COLOR)
    if src_bgr is None or tgt_bgr is None:
        raise FileNotFoundError("Could not read --source or --target image.")

    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    tgt_rgb = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2RGB)

    if args.src_points and args.tgt_points:
        s_pts = parse_xy_list(args.src_points)
        t_pts = parse_xy_list(args.tgt_points)
        if len(s_pts) != len(t_pts) or len(s_pts) < 4:
            raise ValueError("Provide at least 4 matching points in --src-points and --tgt-points.")
        src_samples = sample_patches(src_rgb, s_pts)
        tgt_samples = sample_patches(tgt_rgb, t_pts)
    else:
        # Pixel-wise fit after resizing target to source dimensions (for pre-aligned views)
        tgt_resized = cv2.resize(tgt_rgb, (src_rgb.shape[1], src_rgb.shape[0]))
        src_samples = src_rgb.reshape(-1, 3)[::16].astype(np.float64) / 255.0
        tgt_samples = tgt_resized.reshape(-1, 3)[::16].astype(np.float64) / 255.0

    m3, b3 = fit_affine_color_matrix(src_samples, tgt_samples)
    pred = src_samples @ m3.T + b3
    rmse = float(np.sqrt(np.mean((pred - tgt_samples) ** 2)) * 255.0)

    payload = {
        "matrix_3x3": m3.tolist(),
        "bias_rgb": b3.tolist(),
        "fit_rmse_rgb255": round(rmse, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved color calibration to {args.output} (RMSE: {rmse:.2f} / 255)")

    if args.preview:
        corrected_rgb = apply_color_calibration(src_rgb, m3, b3)
        cv2.imwrite(str(args.preview), cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2BGR))
        print(f"[OK] Saved preview image to {args.preview}")


if __name__ == "__main__":
    main()
