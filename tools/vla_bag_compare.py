#!/usr/bin/env python3
"""Offline VLA vs gpt_action on recorded bags: what would the trained SmolVLA have done at each gpt_action pick?

For every gpt_action pick request in a bag (/gpt_action/instruction text with a pick verb), the wrist frame and joint
state at that moment go through the same preprocessing + checkpoint as learning/vla_infer_worker.py (real 424x240
frames center-cropped to 4:3), task "pick nearest trash". The first action chunk (n_action_steps ticks, 10 Hz) is
open-loop: no robot moved, so only the start of the motion is meaningful. Per event:
  - VLA: status gate (HOLD below hold_gate_threshold), class scores, base vx/wz, arm targets, gripper, and the tool tip
    path (ActionAdapter FK, base motion integrated) in the starting base frame, adapter checks per step
  - gpt_action: result, chosen object (base_link x/y/z m, class), grasp check
  - comparison: tip distance to the GPT object at chunk start / end / closest (mm), class agreement
Isaac bags (/vla/instruction + /vla/model_raw): the same replay on the recorded VLA inputs checks that this tool
reproduces the worker's first output (--isaac).

  python3 tools/vla_bag_compare.py logs/real_runs/20261209-203137/bag [more bags] \
      --checkpoint logs/checkpoints/smolvla_curobo_v6/best_020000
Output: logs/vla_bag_compare/<stamp>/{results.json, summary.md, frames/<bag>_<id>.jpg}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "learning"))

import vla_infer_worker as W  # noqa: E402  (same backend / prompt mapping as the live worker)

W._ensure_lerobot_python_if_needed(sys.argv[1:])

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rosbag2_py  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from factrio_interfaces.msg import ActionCandidate, RgbdFrame  # noqa: E402

from eval_smolvla_offline import check_adapter_8d, fk_base_xyz  # noqa: E402

CLASSES = ("can", "pet_bottle", "paper_pack")
GPT_CLASS = {"can": "can", "carton": "paper_pack", "paper_pack": "paper_pack", "bottle": "pet_bottle", "pet": "pet_bottle",
             "pet_body": "pet_bottle", "pet_bottle": "pet_bottle"}
PICK_WORDS = ("집어", "pick")


def open_bag(path: str, topics):
    r = rosbag2_py.SequentialReader()
    p = Path(path)
    if p.suffix == ".mcap":
        r.open(rosbag2_py.StorageOptions(uri=str(p), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    else:
        r.open(rosbag2_py.StorageOptions(uri=str(p)), rosbag2_py.ConverterOptions("", ""))
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return r


def collect(bag: str, isaac: bool):
    """Pick events with the wrist frame + joints at the request, and the gpt_action answers by id."""
    topics = ["/rgbd/frame", "/joint_states", "/gpt_action/instruction", "/gpt_action/result",
              "/gpt_action/grasp_check", "/vla/instruction", "/vla/model_raw"]
    r = open_bag(bag, topics)
    frame = None
    q = None
    events, results, checks = [], {}, {}
    pending_raw = None
    while r.has_next():
        tp, data, t = r.read_next()
        if tp == "/rgbd/frame":
            frame = deserialize_message(data, RgbdFrame)
        elif tp == "/joint_states":
            m = deserialize_message(data, JointState)
            if "gripper_left_joint" in m.name and "joint1" in m.name:
                d = dict(zip(m.name, m.position))
                q = [d["joint1"], d["joint2"], d["joint3"], d["joint4"], d["gripper_left_joint"]]
        elif tp == "/gpt_action/instruction" and not isaac:
            try:
                j = json.loads(deserialize_message(data, String).data)
            except Exception:
                continue
            text = j.get("text", "")
            if "id" in j and text and any(w in text for w in PICK_WORDS) and frame is not None and q is not None:
                events.append(dict(t=t / 1e9, id=j["id"], text=text, frame=frame, q=list(q)))
        elif tp == "/gpt_action/result":
            try:
                j = json.loads(deserialize_message(data, String).data)
                results[j.get("id")] = j
            except Exception:
                pass
        elif tp == "/gpt_action/grasp_check":
            try:
                j = json.loads(deserialize_message(data, String).data)
                checks[len(checks)] = j
            except Exception:
                pass
        elif tp == "/vla/instruction" and isaac:
            text = deserialize_message(data, String).data
            if any(w in text for w in PICK_WORDS) and frame is not None and q is not None:
                pending_raw = dict(t=t / 1e9, id=len(events) + 1, text=text, frame=frame, q=list(q))
                events.append(pending_raw)
        elif tp == "/vla/model_raw" and isaac and pending_raw is not None:
            m = deserialize_message(data, ActionCandidate)
            pending_raw["recorded_raw"] = list(m.raw_output)
            pending_raw = None
    return events, results


def wrist_rgb(frame, crop_4_3=True):
    """same as the worker's _decode_rgb_frame (BGR out): v5/v6 crop 16:9 to 4:3, v7 runs at 424x240 16:9"""
    bgr = cv2.imdecode(np.frombuffer(bytes(frame.color.data), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    if crop_4_3 and bgr.shape[1] / float(bgr.shape[0]) > 1.48:
        tw = int(round(bgr.shape[0] * 4.0 / 3.0))
        x0 = (bgr.shape[1] - tw) // 2
        bgr = bgr[:, x0:x0 + tw]
    elif not crop_4_3:
        if bgr.shape[1] / float(bgr.shape[0]) < 1.55:
            th = max(1, int(round(bgr.shape[1] * 240.0 / 424.0)))
            y0 = (bgr.shape[0] - th) // 2
            bgr = bgr[y0:y0 + th, :]
        if bgr.shape[1] != 424 or bgr.shape[0] != 240:
            bgr = cv2.resize(bgr, (424, 240), interpolation=cv2.INTER_AREA)
    return bgr


def run_chunk(backend, rgb, q5, task):
    backend.reset()
    n = int(backend.policy.config.n_action_steps) if backend.policy is not None else 5
    state = np.array(q5, dtype=np.float32)
    return [backend.predict_step(rgb, state, task) for _ in range(n)]


def tip_path(chunk, dt):
    """tool tip (m) in the starting base frame: base (vx, wz) integrated, arm FK per step"""
    x = y = th = 0.0
    out = []
    for a in chunk:
        x += a[0] * math.cos(th) * dt
        y += a[0] * math.sin(th) * dt
        th += a[1] * dt
        tx, ty, tz = fk_base_xyz((a[2], a[3], a[4], a[5]))
        out.append((x + tx * math.cos(th) - ty * math.sin(th), y + tx * math.sin(th) + ty * math.cos(th), tz))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--checkpoint", default="logs/checkpoints/smolvla_curobo_v6/best_020000")
    ap.add_argument("--task", default="pick nearest trash")
    ap.add_argument("--isaac", action="store_true", help="replay /vla/instruction events of an Isaac VLA bag")
    a = ap.parse_args()

    backend = W.SafetensorsVlaBackend(Path(a.checkpoint), None, None, None, None, None, False)
    hold_th = float(backend.meta.get("hold_gate_threshold", -0.5))
    dt = 1.0 / backend.rate_hz
    out_dir = REPO / "logs" / "vla_bag_compare" / time.strftime("%Y%m%d-%H%M%S")
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for bag in a.bags:
        name = Path(bag).parent.name if Path(bag).name in ("bag",) or Path(bag).suffix == ".mcap" else Path(bag).name
        events, results = collect(bag, a.isaac)
        print(f"{bag}: {len(events)} pick events", flush=True)
        for ev in events:
            bgr = wrist_rgb(ev["frame"], bool(backend.meta.get("camera_aspect_crop_4_3", True)))
            if bgr is None:
                continue
            task = a.task if not a.isaac else W.canonicalize_task_prompt(ev["text"])[0]
            chunk = run_chunk(backend, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ev["q"], task)
            first = chunk[0]
            gate = float(first[7]) if len(first) > 7 else 0.0
            cls = [float(v) for v in first[8:11]] if len(first) >= 11 else []
            vcls = CLASSES[int(np.argmax(cls))] if cls else ""
            path = tip_path(chunk, dt)
            cur = list(ev["q"][:4])
            adapter = []
            for s in chunk:
                ok, why = check_adapter_8d(list(s[:8]), cur)
                adapter.append("ok" if ok else why)
                cur = list(s[2:6])
            row = dict(bag=name, id=ev["id"], t=round(ev["t"], 2), instruction=ev["text"], task=task,
                       state_q=[round(v, 4) for v in ev["q"]],
                       vla=dict(gate=round(gate, 3), hold=gate < hold_th, cls=vcls, cls_scores=[round(c, 3) for c in cls],
                                vx_wz=[[round(s[0], 3), round(s[1], 3)] for s in chunk],
                                joints_first=[round(v, 3) for v in first[2:6]],
                                joints_last=[round(v, 3) for v in chunk[-1][2:6]],
                                gripper_mm=[round(s[6] * 1000, 1) for s in chunk],
                                tip_mm=[[round(c * 1000) for c in p] for p in path], adapter=adapter))
            res = results.get(ev["id"]) or {}
            obj = res.get("object") or {}
            if obj:
                gx, gy, gz = obj.get("x_m"), obj.get("y_m"), obj.get("z_m")
                gcls = GPT_CLASS.get(str(obj.get("width_class", "")), str(obj.get("width_class", "")))
                d = [math.hypot(p[0] - gx, p[1] - gy) * 1000 for p in path]
                row["gpt"] = dict(result=res.get("result"), target=res.get("target_name"), cls=gcls,
                                  obj_mm=[round(gx * 1000), round(gy * 1000), round(gz * 1000)],
                                  transparent=obj.get("transparent"), posture=obj.get("gpt_posture"))
                row["cmp"] = dict(tip_xy_to_obj_mm_start=round(d[0]), tip_xy_to_obj_mm_end=round(d[-1]),
                                  tip_xy_to_obj_mm_min=round(min(d)), cls_match=(vcls == gcls))
            elif res:
                row["gpt"] = dict(result=res.get("result"), target=res.get("target_name"))
            if "recorded_raw" in ev and ev["recorded_raw"]:
                rec = ev["recorded_raw"]
                row["reproduce_max_abs_diff_first"] = round(max(abs(x - y) for x, y in zip(rec, first)), 4)
            rows.append(row)
            # contact image: wrist view + GPT object / VLA tip path (top-down, base frame, 1 px = 2 mm)
            img = cv2.resize(bgr, (320, 240))
            top = np.full((240, 240, 3), 30, np.uint8)
            def px(x, y):
                return int(120 - y * 500), int(230 - x * 500)
            cv2.circle(top, px(0, 0), 3, (200, 200, 200), -1)
            for p in path:
                cv2.circle(top, px(p[0], p[1]), 2, (0, 200, 255), -1)
            if obj:
                cv2.circle(top, px(gx, gy), 6, (0, 255, 0), 2)
            txt = f"#{ev['id']} VLA {'HOLD' if row['vla']['hold'] else 'go'} g{gate:+.2f} {vcls}"
            cv2.putText(img, txt, (4, 14), 0, 0.45, (255, 255, 255), 1)
            if obj:
                cv2.putText(img, f"GPT {row['gpt']['result']} {row['gpt']['cls']} min {row['cmp']['tip_xy_to_obj_mm_min']}mm",
                            (4, 32), 0, 0.45, (0, 255, 0), 1)
            cv2.imwrite(str(out_dir / "frames" / f"{name}_{ev['id']}.jpg"), np.hstack([img, top]))
            print(json.dumps({k: row[k] for k in ("bag", "id") if k in row} | {
                "vla": {k: row["vla"][k] for k in ("gate", "hold", "cls", "joints_first", "joints_last")},
                "gpt": row.get("gpt"), "cmp": row.get("cmp"),
                "repro": row.get("reproduce_max_abs_diff_first")}, ensure_ascii=False), flush=True)
    (out_dir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    n = len(rows)
    with_obj = [r for r in rows if "cmp" in r]
    lines = [f"# VLA vs gpt_action (bag replay)", "", f"checkpoint: {backend.resolved_ckpt}", f"events: {n}", "",
             "| bag | id | GPT result | GPT cls | VLA gate | VLA cls | tip→obj start/end/min mm | adapter |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = r.get("gpt", {})
        c = r.get("cmp", {})
        adp = sum(1 for x in r["vla"]["adapter"] if x != "ok")
        lines.append(f"| {r['bag']} | {r['id']} | {g.get('result', '')} | {g.get('cls', '')} | "
                     f"{'HOLD' if r['vla']['hold'] else 'go'} {r['vla']['gate']:+.2f} | {r['vla']['cls']} | "
                     f"{c.get('tip_xy_to_obj_mm_start', '')}/{c.get('tip_xy_to_obj_mm_end', '')}/"
                     f"{c.get('tip_xy_to_obj_mm_min', '')} | {adp} rejected |")
    if with_obj:
        lines += ["", f"class match: {sum(r['cmp']['cls_match'] for r in with_obj)}/{len(with_obj)}",
                  f"HOLD where GPT found an object: {sum(r['vla']['hold'] for r in with_obj)}/{len(with_obj)}"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
