"""Exercise both model endpoints with a recorded Isaac observation. No ROS."""
import argparse
import base64
import json
import math
import hashlib
import time
from urllib.error import HTTPError
from pathlib import Path

from vlm_server import PICKS, http_json, validate


def wait_for_gemma(planner, timeout=310):
    start = time.monotonic()
    deadline = start + timeout
    last_state = "waiting"
    while time.monotonic() < deadline:
        try:
            health = http_json(planner+"/v1/health", timeout=max(.01, min(5,deadline-time.monotonic())))
            if health.get("ok"):
                return round((time.monotonic()-start)*1000, 1), health
        except HTTPError as exc:
            if exc.code != 503:
                raise
            with exc:
                last_state = json.load(exc).get("state", "unknown")
        time.sleep(max(0,min(.5,deadline-time.monotonic())))
    raise TimeoutError(f"Gemma 4 준비 시간 초과 ({last_state}). 사진과 행동 요청은 전송하지 않았습니다.")


def replay(request, planner, policy):
    state = request["state"]
    if len(state) != 5 or not all(map(math.isfinite, state)):
        raise ValueError("expected 4 joints and 1 gripper value")
    image = request["image_jpeg_b64"]
    t0 = time.monotonic()
    result = http_json(planner + "/v1/plan", dict(mission=request["mission"],
                       image_jpeg_b64=image, history=[]), timeout=85)
    t1 = time.monotonic()
    decision = validate(result["raw"], PICKS.values())
    if not decision["valid"] or any(result[k] != v for k, v in decision.items()):
        raise ValueError("invalid Gemma 4 output")
    task = decision["subtask"]
    print("Gemma 4", decision["scene"], task, result["ms_infer"], "ms")
    if task == "none":
        return
    r = http_json(policy + "/v1/act", dict(task=task, state=state, image_jpeg_b64=image))
    t2 = time.monotonic()
    actions = r["actions"]
    if len(actions) != 4 or any(len(a) != 5 or not all(map(math.isfinite, a)) for a in actions):
        raise ValueError("invalid action chunk")
    print("SmolVLA", len(actions), "x 5", r["ms_infer"], "ms")
    print("First prediction", actions[0])
    return {"planner_roundtrip_ms":round((t1-t0)*1000,1), "policy_roundtrip_ms":round((t2-t1)*1000,1),
            "mission": request["mission"], "state": state,
            "image_sha256": hashlib.sha256(base64.b64decode(image, validate=True)).hexdigest(),
            "gemma": result, "smolvla": {"task": task, "actions": actions, "ms_infer": r["ms_infer"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="http://127.0.0.1:8771")
    parser.add_argument("--policy", default="http://127.0.0.1:8770")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ready-timeout", type=int, default=310)
    args = parser.parse_args()
    policy = http_json(args.policy + "/v1/health", timeout=5)
    if not policy.get("ok") or policy.get("n_action_steps") != 4:
        raise RuntimeError("SmolVLA 준비 상태와 행동 개수를 확인해 주세요")
    warm_ms, health = wait_for_gemma(args.planner, args.ready_timeout)
    print("Gemma ready", warm_ms, "ms")
    path = Path(__file__).parent / "examples/isaac_can"
    req = json.loads(path.with_suffix(".json").read_text())
    req["image_jpeg_b64"] = base64.b64encode(path.with_suffix(".jpg").read_bytes()).decode()
    report = replay(req, args.planner, args.policy)
    if args.report:
        if report is None or report["gemma"]["target"] != "can":
            raise RuntimeError("Expected a can pick for this recorded scene")
        report["smolvla"]["checkpoint"] = Path(policy["ckpt"]).parent.name
        if report["gemma"]["model"] != health["model"]:
            raise RuntimeError("Gemma model changed between readiness and inference")
        report["readiness"] = health
        report["ready_wait_ms"] = warm_ms
        report["server_warmup_ms"] = health["warm_ms"]
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
