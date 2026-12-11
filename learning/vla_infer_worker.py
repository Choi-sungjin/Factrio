#!/usr/bin/env python3
"""GPU VLA Inference Worker (.safetensors / LeRobot 0.7+ SmolVLA) -> C++ Safety Adapter Bridge.

Architecture:
  - Subscribes :
      * `/rgbd/frame` (RgbdFrame, Wrist RealSense D435) — used for floor pick / floor place / HOLD
      * `/pi_cam/compressed` (CompressedImage, Front Pi Camera V2) — dynamically subscribed ONLY while an
        active bin-place instruction is running (`CLAUDE.md`: subscribing alone activates the RPi camera!)
      * `/joint_states` (JointState), `/vla/instruction` (String), `/vla/stop` (String)
  - Runs 10 Hz closed-loop inference from a trained LeRobot 0.7+ `.safetensors` checkpoint directory
    (`SmolVLAPolicy` + `make_pre_post_processors`, action chunking `chunk_size=16, n_action_steps=5`)
  - Splits 11D unified action `[vx, wz, j1, j2, j3, j4, gripper, status_gate, is_can, is_pet, is_paper]`:
      * 8D control + gate -> `/vla/model_raw` (`ActionCandidate`) -> C++ `vla_policy_node` `ActionAdapter`
      * 3D class + gate   -> `/perception/vlm_decision` (`VlmDecision`) -> `mission_node` class voting

Usage:
  # Recommended: launch together with C++ ActionAdapter via `scripts/vla_policy.sh`
  bash scripts/vla_policy.sh dry_run:=false

  # Standalone worker
  python3 learning/vla_infer_worker.py --checkpoint logs/checkpoints/smolvla_curobo_v7/best
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMOLVLA_VENV_PY = Path("/home/jje5976/Desktop/physical_ai/.venvs/smolvla/bin/python")
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "logs" / "checkpoints" / "smolvla_curobo_v7" / "best"

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4")
CLASS_ORDER = ("can", "pet_bottle", "paper_pack")

# Exact 12 canonical English task prompts present in `logs/synth_curobo_8d/lerobot/meta/tasks.parquet`
TRAINED_TASKS = frozenset(
    {
        "pick nearest trash",
        "pick up the can",
        "pick up the pet bottle",
        "pick up the paper pack",
        "put held trash gently into the sorting bin",
        "place the can into the can recycling bin",
        "place the pet bottle into the pet recycling bin",
        "place the paper pack into the paper recycling bin",
        "set the held item neatly on the floor",
        "gently place the can down",
        "gently place the pet bottle down",
        "gently place the paper pack down",
    }
)


def _ensure_lerobot_python_if_needed(argv: List[str]) -> None:
    if "--dummy" in argv:
        return
    try:
        import lerobot  # noqa: F401
        import torch  # noqa: F401
        return
    except ImportError:
        venv_root = DEFAULT_SMOLVLA_VENV_PY.parents[1]
        if DEFAULT_SMOLVLA_VENV_PY.exists() and Path(sys.prefix).resolve() != venv_root.resolve():
            os.execv(str(DEFAULT_SMOLVLA_VENV_PY), [str(DEFAULT_SMOLVLA_VENV_PY), *sys.argv])
        raise SystemExit(
            "ERROR: `lerobot` is not installed in the current Python environment.\n"
            f"Run with `{DEFAULT_SMOLVLA_VENV_PY}` or pass `--dummy` for a model-free pipeline smoke test."
        )


def resolve_checkpoint_dir(ckpt_arg: Optional[Path]) -> Path:
    base = ckpt_arg or DEFAULT_CHECKPOINT_DIR
    p = base if base.is_absolute() else (REPO_ROOT / base)
    candidates = [
        p,
        p / "best",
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
    raise FileNotFoundError(
        f"Trained `.safetensors` checkpoint not found at {p}.\n"
        "  -> Train first with `python3 learning/train_smolvla.py`, or pass `--dummy` to test the ROS 2 pipeline."
    )


def canonicalize_task_prompt(raw_instruction: str) -> Tuple[str, bool]:
    """Maps Korean or free-form instructions onto the 12 exact trained prompts & detects bin-place mode."""
    s = raw_instruction.strip()
    low = s.lower()
    if low in TRAINED_TASKS:
        return low, ("bin" in low)

    is_bin = any(k in low for k in ("bin", "수거함", "분리수거", "통에"))
    is_floor = any(k in low for k in ("floor", "down", "바닥", "내려놔", "내려놓"))

    cls: Optional[str] = None
    if any(k in low for k in ("can", "캔", "콜라")):
        cls = "can"
    elif any(k in low for k in ("pet", "bottle", "페트", "병", "포켓몬")):
        cls = "pet_bottle"
    elif any(k in low for k in ("paper", "pack", "carton", "종이", "팩", "에몽")):
        cls = "paper_pack"

    if is_bin:
        if cls == "can":
            return "place the can into the can recycling bin", True
        if cls == "pet_bottle":
            return "place the pet bottle into the pet recycling bin", True
        if cls == "paper_pack":
            return "place the paper pack into the paper recycling bin", True
        return "put held trash gently into the sorting bin", True

    if is_floor:
        if cls == "can":
            return "gently place the can down", False
        if cls == "pet_bottle":
            return "gently place the pet bottle down", False
        if cls == "paper_pack":
            return "gently place the paper pack down", False
        return "set the held item neatly on the floor", False

    if cls == "can":
        return "pick up the can", False
    if cls == "pet_bottle":
        return "pick up the pet bottle", False
    if cls == "paper_pack":
        return "pick up the paper pack", False
    return "pick nearest trash", False


class SafetensorsVlaBackend:
    """Wrapper around a LeRobot 0.7+ `.safetensors` SmolVLA checkpoint."""

    def __init__(
        self,
        checkpoint_dir: Optional[Path],
        device: Optional[str],
        action_dim: Optional[int],
        rate_hz: Optional[float],
        n_action_steps_override: Optional[int],
        noise_scale_override: Optional[float],
        dummy: bool,
    ) -> None:
        self.dummy = dummy
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.meta: Dict[str, Any] = {}
        self.resolved_ckpt: Optional[Path] = None
        self.noise_scale: float = 0.0
        self.reset_count: int = 0
        self._infer_lock = threading.Lock()
        # own chunk bookkeeping in predict_step (full predicted chunk + index) so chunk switches can be blended
        self._chunk = None
        self._chunk_idx = 0
        self.blend_steps = int(os.environ.get("VLA_CHUNK_BLEND_STEPS", "3"))
        self.prefetch_ahead = int(os.environ.get("VLA_CHUNK_PREFETCH_STEPS", "2"))   # 0 = forward pass at the switch
        self._prefetch: Optional[Dict[str, Any]] = None

        if self.dummy:
            self.device = device or "cpu"
            self.action_dim = int(action_dim or 11)
            self.rate_hz = float(rate_hz or 10.0)
            self._dummy_queue: Deque[List[float]] = deque()
            return

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.torch = torch
        self.resolved_ckpt = resolve_checkpoint_dir(checkpoint_dir)
        meta_path = self.resolved_ckpt / "factrio_adapter_meta.json"
        if meta_path.exists():
            try:
                self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.meta = {}

        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.policy = SmolVLAPolicy.from_pretrained(str(self.resolved_ckpt)).to(self.device).eval()
        # Use 8-step chunks (0.80 s continuous smooth arc) + 8 Euler Flow-Matching steps (~2.5x faster GPU pass)
        # by default at runtime so closed-loop chunks stream smoothly without 0.53 s mid-swing freezes.
        eff_n_steps = (
            int(n_action_steps_override)
            if (n_action_steps_override is not None and n_action_steps_override > 0)
            else int(self.meta.get("runtime_n_action_steps", self.meta.get("n_action_steps", 6)))
        )
        self.policy.config.n_action_steps = min(max(1, eff_n_steps), int(self.policy.config.chunk_size))
        if hasattr(self.policy.config, "num_steps"):
            self.policy.config.num_steps = int(self.meta.get("runtime_num_steps", 8))

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(self.resolved_ckpt),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

        cfg_action_dim = None
        if getattr(self.policy.config, "action_feature", None) is not None:
            cfg_action_dim = int(self.policy.config.action_feature.shape[0])
        self.action_dim = int(action_dim or self.meta.get("model_action_dim") or cfg_action_dim or 11)
        self.rate_hz = float(rate_hz or self.meta.get("rate_hz") or self.meta.get("fps") or 10.0)
        self.noise_scale = float(
            noise_scale_override if noise_scale_override is not None else self.meta.get("inference_noise_scale", 0.0)
        )
        self.reset_count: int = 0

        # Warm up CUDA/MPS Flow-Matching kernels once at load time so step 1 has ~115 ms latency instead of ~530 ms.
        try:
            import numpy as _np

            dummy_rgb = _np.zeros((240, 424, 3), dtype=_np.uint8)
            dummy_state = _np.zeros(5, dtype=_np.float32)
            _ = self.predict_chunk(dummy_rgb, dummy_state, "pick nearest trash")
            self.reset()
        except Exception:
            pass

    def reset(self) -> None:
        with self._infer_lock:
            self.reset_count += 1
            if self.dummy:
                self._dummy_queue.clear()
                return
            self._chunk = None
            self._chunk_idx = 0
            self._prefetch = None
            if self.policy is not None and hasattr(self.policy, "reset"):
                self.policy.reset()
            if self.preprocessor is not None and hasattr(self.preprocessor, "reset"):
                self.preprocessor.reset()
            if self.postprocessor is not None and hasattr(self.postprocessor, "reset"):
                self.postprocessor.reset()

    def predict_chunk(self, rgb_img: Any, state_5d: Any, canonical_task: str) -> List[List[float]]:
        """Returns a full unnormalized action chunk `[chunk_size, action_dim]` in one GPU forward pass."""
        with self._infer_lock:
            if self.dummy:
                rows: List[List[float]] = []
                for step_k in range(5):
                    j1_step = round(0.01 * step_k, 4)
                    arm_5 = [j1_step, -0.4, 0.3, 0.4, 0.015]
                    if self.action_dim == 5:
                        vec = arm_5
                    elif self.action_dim == 6:
                        vec = arm_5 + [0.0]
                    elif self.action_dim == 7:
                        vec = [0.0, 0.0] + arm_5
                    elif self.action_dim == 8:
                        vec = [0.0, 0.0] + arm_5 + [0.0]
                    else:
                        vec = [0.0, 0.0] + arm_5 + [0.0, 0.0, 1.0, 0.0]
                    rows.append(vec)
                return rows

            torch = self.torch
            img_chw = torch.from_numpy(rgb_img).permute(2, 0, 1).float() / 255.0
            state_t = torch.from_numpy(state_5d).float()
            obs = {
                "observation.images.front": img_chw,
                "observation.state": state_t,
                "task": canonical_task,
            }
            use_cuda_amp = self.device.startswith("cuda")
            noise = None
            if self.noise_scale < 1.0:
                c_sz = int(self.policy.config.chunk_size)
                m_dim = int(self.policy.config.max_action_dim)
                if self.noise_scale <= 0.0:
                    noise = torch.zeros((1, c_sz, m_dim), device=self.device, dtype=torch.float32)
                else:
                    noise = torch.randn((1, c_sz, m_dim), device=self.device, dtype=torch.float32) * self.noise_scale
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if use_cuda_amp else "cpu",
                dtype=torch.bfloat16,
                enabled=use_cuda_amp,
            ):
                batch = self.preprocessor(obs)
                norm_chunk = self.policy.predict_action_chunk(batch, noise=noise)
                unnorm_chunk = self.postprocessor(norm_chunk)
            arr = unnorm_chunk.detach().float().cpu().numpy()[0]
            return arr.tolist()

    def predict_step(self, rgb_img: Any, state_5d: Any, canonical_task: str) -> List[float]:
        """Returns a single unnormalized action vector `[action_dim]` for the current 10 Hz tick.

        `SmolVLAPolicy.select_action` manages the internal `n_action_steps` action chunk queue:
        it runs a GPU Flow-Matching forward pass when the queue is empty and pops 1 step per tick.
        """
        with self._infer_lock:
            if self.dummy:
                if not self._dummy_queue:
                    for step_k in range(5):
                        # Encode chunk step index `0..4` into `joint1` (`0.00, 0.01, 0.02, 0.03, 0.04` rad)
                        # so queue clears (`reset()`) are directly auditable in published `raw_output`!
                        j1_step = round(0.01 * step_k, 4)
                        arm_5 = [j1_step, -0.4, 0.3, 0.4, 0.015]
                        if self.action_dim == 5:
                            vec = arm_5
                        elif self.action_dim == 6:
                            vec = arm_5 + [0.0]
                        elif self.action_dim == 7:
                            vec = [0.0, 0.0] + arm_5
                        elif self.action_dim == 8:
                            vec = [0.0, 0.0] + arm_5 + [0.0]
                        else:
                            vec = [0.0, 0.0] + arm_5 + [0.0, 0.0, 1.0, 0.0]
                        self._dummy_queue.append(vec)
                return self._dummy_queue.popleft()

            torch = self.torch
            # Unbatched tensors: `processor_smolvla` handles `rename_observations`, `add_batch_dim`,
            # `NewLineTaskProcessorStep`, `TokenizerProcessorStep`, `to_device`, and `normalize`.
            img_chw = torch.from_numpy(rgb_img).permute(2, 0, 1).float() / 255.0
            state_t = torch.from_numpy(state_5d).float()
            obs = {
                "observation.images.front": img_chw,
                "observation.state": state_t,
                "task": canonical_task,
            }
            use_cuda_amp = self.device.startswith("cuda")
            noise = None
            if self.noise_scale < 1.0:
                c_sz = int(self.policy.config.chunk_size)
                m_dim = int(self.policy.config.max_action_dim)
                if self.noise_scale <= 0.0:
                    noise = torch.zeros((1, c_sz, m_dim), device=self.device, dtype=torch.float32)
                else:
                    noise = torch.randn((1, c_sz, m_dim), device=self.device, dtype=torch.float32) * self.noise_scale

            def forward_chunk(o: Dict[str, Any], nz: Any, box: Optional[Dict[str, Any]] = None) -> Any:
                with torch.inference_mode(), torch.autocast(
                    device_type="cuda" if use_cuda_amp else "cpu",
                    dtype=torch.bfloat16,
                    enabled=use_cuda_amp,
                ):
                    batch = self.preprocessor(o)
                    norm_chunk = self.policy.predict_action_chunk(batch, noise=nz)
                    out = self.postprocessor(norm_chunk).detach().float().cpu().numpy()[0]
                if box is not None:
                    box["result"] = out
                return out

            n_exec = int(self.policy.config.n_action_steps)
            need_new = self._chunk is None or self._chunk_idx >= n_exec
            # Prefetch: the chunk forward pass (~0.1 s) ran at the switch step and held that step back, so every
            # n_exec steps one step took 0.2 s (real 2026-12-11 20261211-151416: intervals 0.10 x5, 0.20). Start the
            # next chunk prefetch_ahead steps early in a thread and skip the steps executed meanwhile when switching.
            if (not need_new and self.prefetch_ahead > 0 and self._prefetch is None
                    and self._chunk_idx == max(1, n_exec - self.prefetch_ahead)):
                box: Dict[str, Any] = {"result": None, "launch_idx": self._chunk_idx}
                box["thread"] = threading.Thread(target=forward_chunk, args=(obs, noise, box), daemon=True)
                box["thread"].start()
                self._prefetch = box
            if need_new:
                pre = self._prefetch
                self._prefetch = None
                new_chunk = None
                if pre is not None:
                    pre["thread"].join()
                    if pre["result"] is not None:
                        skip = max(0, self._chunk_idx - int(pre["launch_idx"]))
                        if len(pre["result"]) - skip >= n_exec:
                            new_chunk = pre["result"][skip:].copy()
                if new_chunk is None:
                    new_chunk = forward_chunk(obs, noise)
                # Chunk switch: the new chunk starts from the measured (lagging) joints, so its first targets sat
                # behind the last ones sent and the arm braked every n_action_steps (Isaac 20261211-122044: target
                # step speed 2.7 -> 0.4 rad/s each 0.5 s). Blend its first steps with the old chunk's own
                # continuation (base vx/wz + 4 joints only; gripper, gate and class come from the new chunk).
                old = self._chunk
                if old is not None and self.blend_steps > 0:
                    k_n = min(self.blend_steps, len(new_chunk), len(old) - self._chunk_idx)
                    n_cont = min(6, new_chunk.shape[1])
                    for i in range(max(0, k_n)):
                        w_old = (k_n - i) / float(k_n + 1)
                        new_chunk[i, :n_cont] = w_old * old[self._chunk_idx + i, :n_cont] + (1.0 - w_old) * new_chunk[i, :n_cont]
                self._chunk = new_chunk
                self._chunk_idx = 0
            arr = self._chunk[self._chunk_idx]
            self._chunk_idx += 1
            return [float(v) for v in arr]


def main() -> None:
    _ensure_lerobot_python_if_needed(sys.argv[1:])

    import cv2
    import math
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import Bool, String

    from factrio_interfaces.msg import ActionCandidate, RgbdFrame, VlmDecision

    class VlaInferWorkerNode(Node):
        def __init__(self, backend: SafetensorsVlaBackend, run_id: str) -> None:
            super().__init__("vla_infer_worker")
            self.backend = backend
            self.run_id = run_id

            self._lock = threading.Lock()
            self._latest_wrist_frame: Optional[RgbdFrame] = None
            self._latest_pi_jpeg: Optional[bytes] = None
            self._arm_q = np.zeros(4, dtype=np.float32)
            self._grip_q = 0.0192
            self._active_raw_instruction: Optional[str] = None
            self._active_canonical_task: Optional[str] = None
            self._active_ep_token: str = ""
            self._leased_ep_token: str = ""
            self._leased_ep_inst: str = ""
            self._lease_unclaimed_by_inst: bool = False
            self._inst_generation: int = 0
            self._use_pi_cam: bool = False
            self._need_reset: bool = False
            self._rear_guard_busy: bool = False
            self._exec_queue: Deque[List[float]] = deque()
            self._ready_chunk: Optional[Tuple[List[List[float]], int]] = None
            self._prefetch_inflight: bool = False
            self._steps_since_chunk: int = 0
            self._last_emitted_vec: Optional[List[float]] = None
            self._prev_emitted_vec: Optional[List[float]] = None
            n_cfg_steps = int(getattr(getattr(backend.policy, "config", None), "n_action_steps", 6) or 6)
            c_cfg_size = int(getattr(getattr(backend.policy, "config", None), "chunk_size", 16) or 16)
            self._horizon_steps = max(4, n_cfg_steps)
            self._prefetch_after_steps = max(1, self._horizon_steps - 2)
            self._buffer_keep_steps = min(c_cfg_size, max(self._horizon_steps + 4, 10))

            self._best_effort_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self._lease_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            # Subscribe to `/rgbd/frame` and `/pi_cam/compressed` ONLY on-demand while an active `/vla/instruction`
            # is running (identical to `gpt_action_node` `sensors_on_demand_`), so VLA consumes ZERO Wi-Fi camera
            # unicast bandwidth during startup DDS discovery, initial Search, and Nav2 driving!
            self._wrist_sub = None
            self._pi_sub = None
            self.create_subscription(JointState, "/joint_states", self._on_joints, qos_profile_sensor_data)
            self.create_subscription(String, "/vla/episode_lease", self._on_episode_lease, self._lease_qos)
            self.create_subscription(Bool, "/vla/rear_guard_busy", self._on_rear_guard_busy, self._lease_qos)
            self.create_subscription(String, "/vla/instruction", self._on_instruction, 10)
            self.create_subscription(String, "/vla/stop", self._on_stop, 10)

            self._raw_pub = self.create_publisher(ActionCandidate, "/vla/model_raw", 10)
            self._vlm_pub = self.create_publisher(VlmDecision, "/perception/vlm_decision", 10)
            self._step_dt_ns = int(round(1e9 / max(1.0, self.backend.rate_hz)))
            # Pacing: the next step waits until the arm is within pace_tol_rad of the last target (or pace_max_wait_s).
            # The real arm tracked the 10 Hz targets ~0.4-0.5 s late (real 2026-12-11 pick test: target tip z 122 mm
            # while the arm was still at 237 mm, gripper closed 18 cm above the floor, next chunk re-planned upward
            # from the lagging state -> up/down swings). 0 disables.
            self._pace_tol_rad = float(os.environ.get("VLA_PACE_TOL_RAD", "0.25"))
            self._pace_max_wait_ns = int(float(os.environ.get("VLA_PACE_MAX_WAIT_S", "0.8")) * 1e9)
            self._pace_target: Optional[Any] = None
            self._pace_since_ns = 0
            # Close-before-lift: after a close command, no new step until the measured jaws stop moving (closed or on
            # the item) or grip_close_wait_s. The real jaws take ~0.7 s to close, the policy lifted after ~0.4 s
            # (trained close = 4 frames) and the item slipped (real 20261211-161442: jaws 8.7 mm when lifting began).
            self._grip_wait = False         # the last step was an open -> close transition
            self._last_grip_cmd = 0.0192
            self._grip_close_wait_ns = int(float(os.environ.get("VLA_GRIP_CLOSE_WAIT_S", "1.0")) * 1e9)
            self._grip_hist: Deque[Tuple[float, float]] = deque(maxlen=200)
            # per-step dump of what the policy saw and said (wrist JPEG + raw output), the bag kept missing them
            self._dump_dir = os.environ.get("VLA_DUMP_DIR", "")
            self._dump_seq = 0
            self._next_step_ros_ns = 0
            # Poll at 100 Hz wall-time while strictly pacing action publications by ROS/sim clock (`_step_dt_ns`)
            # AFTER each `predict_step()` completes — prevents catch-up timer bursts after a GPU forward pass!
            self._timer = self.create_timer(0.01, self._step)

            ckpt_label = "가짜 입력" if backend.dummy else backend.resolved_ckpt.name
            n_act = getattr(getattr(backend.policy, "config", None), "n_action_steps", 0)
            self.get_logger().info(
                f"[준비 완료] SmolVLA | 모델={ckpt_label} | 장치={backend.device} | "
                f"동작 주기={backend.rate_hz:.1f}Hz | 한 번에 실행={n_act}단계"
            )

        def _set_wrist_subscription_locked(self, enable: bool) -> None:
            """Subscribes to `/rgbd/frame` ONLY during active wrist-camera VLA execution (protects RPi Wi-Fi)."""
            if enable and self._wrist_sub is None:
                self._latest_wrist_frame = None
                self._wrist_sub = self.create_subscription(
                    RgbdFrame, "/rgbd/frame", self._on_wrist_frame, self._best_effort_qos
                )
            elif not enable and self._wrist_sub is not None:
                self.destroy_subscription(self._wrist_sub)
                self._wrist_sub = None
                self._latest_wrist_frame = None

        def _set_pi_subscription_locked(self, enable: bool) -> None:
            """Subscribes to `/pi_cam/compressed` ONLY during bin-place (`CLAUDE.md` Wi-Fi rule)."""
            if enable and self._pi_sub is None:
                self._latest_pi_jpeg = None
                self._pi_sub = self.create_subscription(
                    CompressedImage, "/pi_cam/compressed", self._on_pi_frame, self._best_effort_qos
                )
            elif not enable and self._pi_sub is not None:
                self.destroy_subscription(self._pi_sub)
                self._pi_sub = None
                self._latest_pi_jpeg = None

        def _on_wrist_frame(self, msg: RgbdFrame) -> None:
            with self._lock:
                self._latest_wrist_frame = msg

        def _on_pi_frame(self, msg: CompressedImage) -> None:
            with self._lock:
                self._latest_pi_jpeg = bytes(msg.data)

        def _on_joints(self, msg: JointState) -> None:
            with self._lock:
                for name, pos in zip(msg.name, msg.position):
                    if name in ARM_JOINTS:
                        self._arm_q[ARM_JOINTS.index(name)] = float(pos)
                    elif name == "gripper_left_joint":
                        self._grip_q = float(pos)
                        self._grip_hist.append((time.monotonic(), float(pos)))

        def _on_episode_lease(self, msg: String) -> None:
            data = msg.data.strip()
            with self._lock:
                if not data or "|" not in data:
                    if self._active_ep_token or self._leased_ep_token:
                        self._inst_generation += 1
                        self._need_reset = True
                    self._active_ep_token = ""
                    self._leased_ep_token = ""
                    self._leased_ep_inst = ""
                    self._lease_unclaimed_by_inst = False
                    if not self._active_raw_instruction:
                        self._set_wrist_subscription_locked(False)
                        self._set_pi_subscription_locked(False)
                    return
                tok, inst = data.split("|", 1)
                lease_changed = tok != self._leased_ep_token
                self._leased_ep_token = tok
                self._leased_ep_inst = inst
                if self._active_raw_instruction == inst and not self._active_ep_token:
                    # `_on_instruction` arrived first and is waiting for its minted lease: bind & claim now!
                    self._inst_generation += 1
                    self._active_ep_token = tok
                    self._lease_unclaimed_by_inst = False
                    self._need_reset = True
                elif self._active_raw_instruction == inst and tok != self._active_ep_token:
                    # Same-prompt reissue where `_on_episode_lease` arrived ahead of `_on_instruction`:
                    # invalidate in-flight step, force `backend.reset()`, and mark unclaimed for the incoming `_on_instruction`!
                    self._inst_generation += 1
                    self._active_ep_token = tok
                    self._lease_unclaimed_by_inst = True
                    self._need_reset = True
                elif lease_changed:
                    self._inst_generation += 1
                    self._lease_unclaimed_by_inst = True
                    self._active_ep_token = ""
                    self._need_reset = True

        def _on_instruction(self, msg: String) -> None:
            raw_inst = msg.data.strip()
            if not raw_inst:
                return
            if raw_inst.startswith("ep=") and "|" in raw_inst:
                # Strip any caller-supplied `ep=...|` prefix; authorization tokens come exclusively from
                # `vla_policy_node`'s locally-minted `/vla/episode_lease`.
                _, rest = raw_inst.split("|", 1)
                raw_inst = rest.strip()
                if not raw_inst:
                    return
            canonical, is_bin = canonicalize_task_prompt(raw_inst)
            with self._lock:
                self._inst_generation += 1
                gen = self._inst_generation
                self._active_raw_instruction = raw_inst
                self._active_canonical_task = canonical
                # Bind `_leased_ep_token` immediately ONLY if an unclaimed newly-minted lease already arrived ahead
                # of `_on_instruction`; otherwise clear `_active_ep_token` and wait for `_on_episode_lease`.
                if self._lease_unclaimed_by_inst and self._leased_ep_inst == raw_inst and self._leased_ep_token:
                    self._active_ep_token = self._leased_ep_token
                    self._lease_unclaimed_by_inst = False
                else:
                    self._active_ep_token = ""
                self._use_pi_cam = is_bin
                self._need_reset = True
                self._set_wrist_subscription_locked(not is_bin)
                self._set_pi_subscription_locked(is_bin)
            self.get_logger().info(f"[지시 수신] {canonical} | 카메라={'전방' if is_bin else '손목'}")

        def _on_rear_guard_busy(self, msg: Bool) -> None:
            with self._lock:
                self._rear_guard_busy = bool(msg.data)
                self._need_reset = True
                self._next_step_ros_ns = 0

        def _on_stop(self, _msg: String) -> None:
            with self._lock:
                self._inst_generation += 1
                self._active_raw_instruction = None
                self._active_canonical_task = None
                self._active_ep_token = ""
                self._leased_ep_token = ""
                self._leased_ep_inst = ""
                self._lease_unclaimed_by_inst = False
                self._use_pi_cam = False
                self._rear_guard_busy = False
                self._need_reset = True
                self._set_wrist_subscription_locked(False)
                self._set_pi_subscription_locked(False)
            self.get_logger().info("[중지] SmolVLA 동작을 멈췄습니다.")

        def _clear_chunk_state_locked(self) -> None:
            self._exec_queue.clear()
            self._ready_chunk = None
            self._steps_since_chunk = 0
            self._last_emitted_vec = None
            self._prev_emitted_vec = None
            self._pace_target = None
            self._grip_wait = False
            self._last_grip_cmd = 0.0192

        def _decode_rgb_frame(self, jpeg_bytes: bytes, use_pi: bool) -> Optional[Any]:
            buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            # Real-robot D435 Wi-Fi profile is 424x240 (16:9). Legacy V5/V6 checkpoints trained at 640x480 (4:3)
            # set `camera_aspect_crop_4_3 = True` (default), whereas V7 checkpoints trained natively at exact 424x240
            # set `camera_aspect_crop_4_3 = False` so the full 69.8-deg wide horizontal FoV is preserved uncropped!
            crop_4_3 = bool(self.backend.meta.get("camera_aspect_crop_4_3", True))
            if crop_4_3 and not use_pi and bgr.shape[0] > 0 and (bgr.shape[1] / float(bgr.shape[0])) > 1.48:
                target_w = int(round(bgr.shape[0] * 4.0 / 3.0))
                x0 = max(0, (bgr.shape[1] - target_w) // 2)
                bgr = bgr[:, x0 : x0 + target_w]
            elif (not crop_4_3) and bgr.shape[0] > 0:
                # V7 is trained natively at 424x240 (16:9, fx=302.95, fy=302.70). Real D435 Wi-Fi frames arrive at
                # (240, 424) and pass through untouched; 4:3 feeds (e.g. Isaac Sim 640x480 fx=457.6 or 640x480 Pi-Cam)
                # are center-cropped vertically to 16:9 and resized to 424x240 (mapping 640x480 fx=457.6 -> 303.2!).
                if (bgr.shape[1] / float(bgr.shape[0])) < 1.55:
                    target_h = max(1, int(round(bgr.shape[1] * 240.0 / 424.0)))
                    y0 = max(0, (bgr.shape[0] - target_h) // 2)
                    bgr = bgr[y0 : y0 + target_h, :]
                if bgr.shape[1] != 424 or bgr.shape[0] != 240:
                    bgr = cv2.resize(bgr, (424, 240), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        def _splice_chunk_locked(
            self,
            new_chunk: List[List[float]],
            snap_ros_ns: int,
            now_ros_ns: int,
            is_initial: bool,
        ) -> None:
            if not new_chunk:
                return
            total_len = len(new_chunk)
            if is_initial or self._last_emitted_vec is None:
                k_start = 0
            else:
                elapsed_s = max(0.0, (now_ros_ns - snap_ros_ns) * 1e-9)
                k_start = min(max(1, int(round(elapsed_s * self.backend.rate_hz))), max(0, total_len - 6))
                # Forward-progress anti-recoil alignment: compensate ~80-120 ms Wi-Fi / Dynamixel tracking lag
                # so a newly spliced chunk never yanks an actively moving arm backward toward a past waypoint.
                if self._prev_emitted_vec is not None and len(self._last_emitted_vec) >= 6:
                    q_last = self._last_emitted_vec[2:6]
                    dq_prev = [q_last[i] - self._prev_emitted_vec[2 + i] for i in range(4)]
                    dq_norm = math.sqrt(sum(v * v for v in dq_prev))
                    if dq_norm > 0.035:
                        max_align_k = min(k_start + 2, max(0, total_len - 6))
                        while k_start < max_align_k and len(new_chunk[k_start]) >= 6:
                            dot = sum((new_chunk[k_start][2 + i] - q_last[i]) * dq_prev[i] for i in range(4))
                            if dot < -0.002:
                                k_start += 1
                            else:
                                break

            sliced = [list(row) for row in new_chunk[k_start : k_start + self._buffer_keep_steps]]
            if not is_initial and self._last_emitted_vec is not None and sliced:
                old_tail = list(self._exec_queue)
                blend_weights = (0.45, 0.80)
                for m, w_new in enumerate(blend_weights):
                    if m >= len(sliced):
                        break
                    ref_vec = old_tail[m] if m < len(old_tail) else self._last_emitted_vec
                    n_cont = min(6, len(sliced[m]), len(ref_vec))
                    for c_i in range(n_cont):
                        sliced[m][c_i] = (1.0 - w_new) * float(ref_vec[c_i]) + w_new * float(sliced[m][c_i])

            self._exec_queue = deque(sliced)
            self._steps_since_chunk = 0

        def _launch_prefetch_async(
            self,
            inst_gen: int,
            raw_inst: str,
            canonical_task: str,
            ep_token: str,
            jpeg_bytes: bytes,
            use_pi: bool,
            state_5d: Any,
            snap_ros_ns: int,
        ) -> None:
            def _worker() -> None:
                try:
                    rgb = self._decode_rgb_frame(jpeg_bytes, use_pi)
                    if rgb is None:
                        return
                    chunk = self.backend.predict_chunk(rgb, state_5d, canonical_task)
                    with self._lock:
                        if (
                            self._inst_generation == inst_gen
                            and self._active_raw_instruction == raw_inst
                            and self._active_ep_token == ep_token
                            and ep_token
                            and not self._need_reset
                            and not self._rear_guard_busy
                        ):
                            self._ready_chunk = (chunk, snap_ros_ns)
                finally:
                    with self._lock:
                        self._prefetch_inflight = False

            threading.Thread(target=_worker, daemon=True).start()

        def _step(self) -> None:
            now_ros_ns = self.get_clock().now().nanoseconds
            with self._lock:
                if self._rear_guard_busy:
                    # Pause VLA forward passes while `vla_policy_node` swings arm to `q_rear` for 3D rear depth check!
                    self._need_reset = True
                    self._clear_chunk_state_locked()
                    return
                do_reset = self._need_reset
                if do_reset:
                    self._need_reset = False
                    self._next_step_ros_ns = 0
                    self._clear_chunk_state_locked()
                elif now_ros_ns < self._next_step_ros_ns:
                    return
                inst_gen = self._inst_generation
                raw_inst = self._active_raw_instruction
                canonical_task = self._active_canonical_task
                ep_token = self._active_ep_token
                use_pi = self._use_pi_cam
                wrist_frame = self._latest_wrist_frame
                pi_jpeg = self._latest_pi_jpeg
                state_5d = np.array([*self._arm_q.tolist(), self._grip_q], dtype=np.float32)

            if do_reset:
                self.backend.reset()

            # Wait until `vla_policy_node` has minted and delivered the episode lease token (`ep_token`)
            # so no action chunk is ever generated or queued prior to lease authorization.
            if not raw_inst or not canonical_task or not ep_token:
                return

            jpeg_bytes: Optional[bytes] = None
            cam_frame_id = "camera_color_optical_frame"
            if use_pi:
                if pi_jpeg and len(pi_jpeg) > 0:
                    jpeg_bytes = pi_jpeg
                    cam_frame_id = "pi_camera_optical_frame"
                else:
                    # wait: bin-place data is Pi-camera only, and the wrist view is filled by the held item. The
                    # subscription starts with the instruction, so the first steps come before the first Pi frame.
                    # (`warn` does not exist on rclpy's logger: it killed the worker, Isaac 20261209-174110)
                    self.get_logger().warning("[대기] 전방 카메라 영상 수신 대기 중", throttle_duration_sec=2.0)
                    return
            else:
                if wrist_frame is None or len(wrist_frame.color.data) == 0:
                    self.get_logger().warning("[대기] 손목 RGB-D 영상 수신 대기 중", throttle_duration_sec=3.0)
                    return
                jpeg_bytes = bytes(wrist_frame.color.data)

            if not do_reset and self._pace_tol_rad > 0.0 and self._pace_target is not None:
                pace_err = float(np.max(np.abs(state_5d[:4] - self._pace_target)))
                if pace_err > self._pace_tol_rad and (now_ros_ns - self._pace_since_ns) < self._pace_max_wait_ns:
                    return   # arm still on its way to the last target: no new step yet
            if not do_reset and self._grip_wait and (now_ros_ns - self._pace_since_ns) < self._grip_close_wait_ns:
                with self._lock:
                    recent = [g for (tm, g) in self._grip_hist if tm >= time.monotonic() - 0.15]
                # moving = jaws still travelling; give them 0.2 s to start before trusting "not moving"
                moving = len(recent) < 2 or (max(recent) - min(recent)) > 0.0005
                if moving or (now_ros_ns - self._pace_since_ns) < int(0.2e9):
                    return   # jaws still closing: hold the arm here until they grip the item (or close fully)
            rgb = self._decode_rgb_frame(jpeg_bytes, use_pi)
            if rgb is None:
                return
            raw_vec = self.backend.predict_step(rgb, state_5d, canonical_task)
            with self._lock:
                if (
                    self._inst_generation != inst_gen
                    or self._active_raw_instruction != raw_inst
                    or self._active_ep_token != ep_token
                    or not ep_token
                    or self._need_reset
                ):
                    return
                cur_ns = self.get_clock().now().nanoseconds
                if len(raw_vec) >= 6:
                    self._pace_target = np.array(raw_vec[2:6], dtype=np.float32)
                    self._pace_since_ns = cur_ns
                    # close-before-lift only on the open -> close transition (not on every closed step)
                    g_cmd = float(raw_vec[6]) if len(raw_vec) >= 7 else 0.0192
                    self._grip_wait = g_cmd < 0.005 <= self._last_grip_cmd
                    self._last_grip_cmd = g_cmd
                if self._next_step_ros_ns <= 0 or (cur_ns - self._next_step_ros_ns) > self._step_dt_ns:
                    self._next_step_ros_ns = cur_ns + self._step_dt_ns
                else:
                    self._next_step_ros_ns += self._step_dt_ns
            now_msg = self.get_clock().now().to_msg()
            if self._dump_dir:
                try:
                    d = os.path.join(self._dump_dir, self.run_id)
                    os.makedirs(d, exist_ok=True)
                    self._dump_seq += 1
                    with open(os.path.join(d, "%05d.jpg" % self._dump_seq), "wb") as fh:
                        fh.write(jpeg_bytes)
                    with open(os.path.join(d, "steps.jsonl"), "a") as fh:
                        fh.write(json.dumps({
                            "seq": self._dump_seq, "t": time.time(), "instruction": raw_inst, "task": canonical_task,
                            "cam": "pi" if use_pi else "wrist", "state": [round(float(v), 5) for v in state_5d],
                            "raw": [round(float(v), 5) for v in raw_vec]}) + "\n")
                except OSError as exc:
                    self.get_logger().warning(f"VLA dump failed: {exc}", throttle_duration_sec=5.0)

            # Split unified 11D output (`8D control + 3D class one-hot`) into 8D adapter raw + VlmDecision
            control_vec = raw_vec[:8] if len(raw_vec) >= 11 else raw_vec
            vlm_hold_tag = ""
            if len(raw_vec) >= 11:
                cls_scores = [float(v) for v in raw_vec[8:11]]
                gate_val = float(raw_vec[7])
                scores_finite = math.isfinite(gate_val) and all(math.isfinite(v) for v in cls_scores)
                best_i = int(np.argmax(cls_scores)) if scores_finite else 0
                best_score = cls_scores[best_i] if scores_finite else float("nan")
                hold_th = float(self.backend.meta.get("hold_gate_threshold", -0.5))
                cls_th = float(self.backend.meta.get("class_conf_threshold", 0.35))

                vlm = VlmDecision()
                vlm.header.stamp = now_msg
                vlm.header.frame_id = cam_frame_id
                vlm.run_id = self.run_id
                vlm.image_source = "live"
                vlm.instruction = raw_inst
                vlm.raw_output = (
                    f'{{"task":"{canonical_task}","scores":[{cls_scores[0]:.3f},'
                    f"{cls_scores[1]:.3f},{cls_scores[2]:.3f}],\"gate\":{gate_val:.3f}}}"
                )
                if (not scores_finite) or gate_val < hold_th or best_score < cls_th:
                    vlm.hold = True
                    vlm.hold_reason = "nan_output" if (not scores_finite) else ("absent" if gate_val < hold_th else "ambiguous")
                    vlm.target_class = ""
                    vlm_hold_tag = f"vlm_hold:{vlm.hold_reason}"
                else:
                    vlm.hold = False
                    vlm.target_class = CLASS_ORDER[best_i]
                vlm.target_u_px = -1
                vlm.target_v_px = -1
                self._vlm_pub.publish(vlm)

            out = ActionCandidate()
            out.header.stamp = now_msg
            out.header.frame_id = "base_link"
            out.run_id = self.run_id
            out.env = f"ep:{ep_token}" if ep_token else f"inst_gen:{inst_gen}"
            out.input_source = "live_model"
            out.instruction = raw_inst
            out.unit = vlm_hold_tag
            out.raw_output = [float(v) for v in control_vec]
            self._raw_pub.publish(out)

    parser = argparse.ArgumentParser(description="Safetensors SmolVLA GPU Inference Worker (LeRobot 0.7+)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=f"Path to .safetensors checkpoint dir (default: {DEFAULT_CHECKPOINT_DIR})",
    )
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (auto-detected if omitted)")
    parser.add_argument("--action-dim", type=int, default=None, choices=[5, 6, 7, 8, 11])
    parser.add_argument("--rate-hz", type=float, default=None, help="Control rate in Hz (default: 10.0 from meta)")
    parser.add_argument("--n-action-steps", type=int, default=None, help="Override closed-loop steps per chunk")
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Flow-Matching initial noise scale (0.0 = deterministic mean ODE flow for minimum error)",
    )
    parser.add_argument("--run-id", default="run_001")
    parser.add_argument("--dummy", action="store_true", help="Run with dummy safe chunks (no GPU/weights needed)")
    args, ros_args = parser.parse_known_args()

    backend = SafetensorsVlaBackend(
        checkpoint_dir=args.checkpoint,
        device=args.device,
        action_dim=args.action_dim,
        rate_hz=args.rate_hz,
        n_action_steps_override=args.n_action_steps,
        noise_scale_override=args.noise_scale,
        dummy=args.dummy,
    )
    rclpy.init(args=ros_args)
    node = VlaInferWorkerNode(backend, args.run_id)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
