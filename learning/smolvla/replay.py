"""Exercise both model endpoints with a recorded Isaac observation. No ROS."""
import argparse
import base64
import json
import math
from pathlib import Path

from vlm_server import PICKS, http_json, validate


def replay(request, planner, policy):
    state = request["state"]
    if len(state) != 5 or not all(map(math.isfinite, state)):
        raise ValueError("expected 4 joints and 1 gripper value")
    image = request["image_jpeg_b64"]
    result = http_json(planner + "/v1/plan", dict(mission=request["mission"],
                       image_jpeg_b64=image, history=[]), timeout=310)
    decision = validate(result["raw"], PICKS.values())
    if not decision["valid"] or any(result[k] != v for k, v in decision.items()):
        raise ValueError("invalid Gemma 4 output")
    task = decision["subtask"]
    print("Gemma 4", decision["scene"], task, result["ms_infer"], "ms")
    if task == "none":
        return
    r = http_json(policy + "/v1/act", dict(task=task, state=state, image_jpeg_b64=image))
    actions = r["actions"]
    if len(actions) != 4 or any(len(a) != 5 or not all(map(math.isfinite, a)) for a in actions):
        raise ValueError("invalid action chunk")
    print("SmolVLA", len(actions), "x 5", r["ms_infer"], "ms")
    print("First prediction", actions[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="http://127.0.0.1:8771")
    parser.add_argument("--policy", default="http://127.0.0.1:8770")
    args = parser.parse_args()
    path = Path(__file__).parent / "examples/isaac_can"
    req = json.loads(path.with_suffix(".json").read_text())
    req["image_jpeg_b64"] = base64.b64encode(path.with_suffix(".jpg").read_bytes()).decode()
    replay(req, args.planner, args.policy)
