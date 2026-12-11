#!/usr/bin/env python3
"""Export a lightweight VLA policy to ONNX for C++ inference smoke testing.

Supports two export modes:
  1. --mode vision_state (default when using ONNX Runtime C++):
       inputs : image [1, 3, 224, 224] (float32, 0..1 RGB), state [1, 5] (float32)
       output : raw_action [1, 5] in [-1, 1] -> mapped by C++ ActionAdapter to [j1..j4 (rad), gripper (m)]
  2. --mode vision_only (compatible with both OpenCV cv::dnn and ONNX Runtime C++):
       inputs : image [1, 3, 224, 224] (float32, 0..1 RGB)
       output : raw_action [1, 5] in [-1, 1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class TinyVisionEncoder(nn.Module):
    def __init__(self, feat_dim: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, feat_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.backbone(image)


class VisionOnlyVla(nn.Module):
    def __init__(self, action_dim: int = 5) -> None:
        super().__init__()
        self.encoder = TinyVisionEncoder(128)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, action_dim),
            nn.Tanh(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(image))


class VisionStateVla(nn.Module):
    def __init__(self, state_dim: int = 5, action_dim: int = 5) -> None:
        super().__init__()
        self.encoder = TinyVisionEncoder(128)
        self.head = nn.Sequential(
            nn.LayerNorm(128 + state_dim),
            nn.Linear(128 + state_dim, 128),
            nn.SiLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(image)
        fused = torch.cat([feat, state], dim=-1)
        return self.head(fused)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dummy VLA ONNX model.")
    parser.add_argument(
        "--mode",
        choices=["vision_only", "vision_state"],
        default="vision_only",
        help="vision_only works with both cv::dnn and ONNX Runtime; vision_state uses ONNX Runtime.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "dummy_vla.onnx",
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    torch.manual_seed(42)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    dummy_img = torch.rand(1, 3, 224, 224, dtype=torch.float32)

    if args.mode == "vision_only":
        model = VisionOnlyVla().eval()
        # Bias final layer near neutral safe pose (0) so smoke test produces valid candidate
        with torch.no_grad():
            model.head[2].weight.mul_(0.05)
            model.head[2].bias.zero_()
        torch_out = model(dummy_img).detach().numpy()
        torch.onnx.export(
            model,
            (dummy_img,),
            str(args.output),
            input_names=["image"],
            output_names=["raw_action"],
            opset_version=args.opset,
        )
        ort_inputs = {"image": dummy_img.numpy()}
    else:
        model = VisionStateVla().eval()
        with torch.no_grad():
            model.head[3].weight.mul_(0.05)
            model.head[3].bias.zero_()
        dummy_state = torch.zeros(1, 5, dtype=torch.float32)
        torch_out = model(dummy_img, dummy_state).detach().numpy()
        torch.onnx.export(
            model,
            (dummy_img, dummy_state),
            str(args.output),
            input_names=["image", "state"],
            output_names=["raw_action"],
            opset_version=args.opset,
        )
        ort_inputs = {"image": dummy_img.numpy(), "state": dummy_state.numpy()}

    print(f"[OK] Exported ({args.mode}) -> {args.output}")
    print(f"     PyTorch output : {np.round(torch_out[0], 5)}")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["raw_action"], ort_inputs)[0]
        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        print(f"     ONNXRuntime out: {np.round(ort_out[0], 5)} (max diff: {max_diff:.2e})")
    except ImportError:
        print("     (onnxruntime not installed yet; skipping ORT check)")


if __name__ == "__main__":
    main()
