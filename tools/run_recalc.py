#!/usr/bin/env python3
"""Recompute a mission run's decisions from its recorded raw outputs and compare with the original run.

Input: a ros2 bag directory (BAG=1 of sim/launch/isaac_mission.sh, or the real-robot bag with the same topics),
or a mission.log (events only: the cross-check against /gpt_action/result is skipped).

Recomputed (from raw outputs, decision logic re-run here, not copied from the run):
  1. placement   : VERIFY / UNVERIFIED events carry place_check={"in": ..., "out": ...}. "in" = the raw image check
                   (in_bin) + the item's 3D point from gpt_action + robot / bin poses; the decision (inside the bin
                   box, error mm; nearest bin logged only) is recomputed by place_decision() below (mirror of
                   mission_node.cpp place_decision) and compared with "out". With a bag, "in" is also checked
                   against the raw /gpt_action/result place_check (same frame id: same in_bin, same 3D point).
  2. pick result : every /gpt_action/result of a pick, mapped by the mission rule (picked -> DONE, hold_blocked /
                   not_found -> HOLD, else the raw string) vs the mission's "backend gpt_action -> X" event.
  3. run result  : SUCCESS / FAIL partial / HOLD_STOP recomputed from the START target count, run mode, the confirmed
                   placements of step 1 and STUCK, vs the run's final event.
Replayed only (shown, not recomputed here): Nav2 legs, 3D search results (/trash_search_node/*: "3D 결과 재생").
VLA adapter accept / reject from /vla/action_candidate raw_output: tools/replay_recalc.py with vla_policy_node.

Usage: python3 tools/run_recalc.py <bag_dir | mission.log> [--json out.json]
"""

from __future__ import annotations

import argparse
import warnings
import json
import math
import re
import sys
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)   # rosbag2_py read_next()
EVENT_RE = re.compile(r"\[Run (\S+) \| (\S+)\] (?:\x1b\[[0-9;]*m)?([A-Z_0-9]+): (.*?)(?:\x1b\[0m)?$")


def place_decision(inp: dict) -> dict:
    """Mirror of MissionNode::place_decision (mission_node.cpp)."""
    out = {"verified": False, "error_mm": -1.0}
    desired = inp.get("desired_tag", -1)
    bins = inp.get("bins_tag_xyyaw_n", {})
    key = str(desired)
    if "depth_in_bin" in inp:   # VLA place: depth points inside the bin box (no image model)
        if not inp.get("depth_in_bin", False):
            out["why"] = "depth check: no item points inside the bin box"
            return out
    elif not inp.get("gpt_in_bin", False):
        out["why"] = "image check: not in the bin"
        return out
    if key not in bins:
        out["why"] = "desired bin not registered"
        return out
    item = inp.get("item_base_m")
    if not isinstance(item, list):
        out["why"] = "no 3D point of the item (image check alone)"
        return out
    rx, ry, ryaw = inp["robot_map_xyyaw"]
    bx, by = item[0], item[1]
    ix = rx + math.cos(ryaw) * bx - math.sin(ryaw) * by
    iy = ry + math.sin(ryaw) * bx + math.cos(ryaw) * by
    cft = inp.get("center_from_tag_m", 0.0965)
    nearest, nearest_d = -1, 1e9
    along = across = err = 0.0
    for tid, b in bins.items():
        yaw = b[2]
        cx, cy = b[0] - cft * math.cos(yaw), b[1] - cft * math.sin(yaw)
        d = math.hypot(ix - cx, iy - cy)
        if d < nearest_d:
            nearest_d, nearest = d, int(tid)
        if tid == key:
            along = (ix - cx) * math.cos(yaw) + (iy - cy) * math.sin(yaw)
            across = -(ix - cx) * math.sin(yaw) + (iy - cy) * math.cos(yaw)
            err = d
    m = inp.get("margin_m", 0.02)
    inside = abs(along) <= inp.get("half_depth_m", 0.098) + m and abs(across) <= inp.get("half_len_m", 0.123) + m
    out.update(error_mm=err * 1000.0, along_mm=along * 1000.0, across_mm=across * 1000.0, nearest_tag=nearest,
               verified=inside)   # nearest_tag: log only, as in mission_node
    return out


def candidate_check_decision(inp: dict) -> dict:
    """Mirror of MissionNode::candidate_check_decision (mission_node.cpp)."""
    st = inp.get("status", "unclear")
    if st != "not_trash":
        return {"keep": True, "action": "keep_candidate"}
    if inp.get("confirmed_prior", False):
        return {"keep": True, "action": "keep_confirmed_prior"}
    prior = inp.get("prior_status", "candidate")
    if prior in ("", "picked", "gone"):
        return {"keep": False, "action": f"no_op_{prior or 'missing'}"}
    if not inp.get("service_ok", True):
        return {"keep": True, "action": "mark_gone_failed"}
    return {"keep": False, "action": "mark_gone"}


def map_pick(raw: str) -> str:
    if raw == "aborted":
        return "ABORT"
    if raw == "picked":
        return "DONE"
    if raw in ("hold_blocked", "not_found"):
        return "HOLD"
    return raw


def read_bag(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """(events, gpt results, candidate checks) from a bag, in bag order."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path)), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    want = {"/mission/events", "/gpt_action/result", "/gpt_action/candidate_check"}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in want if t in types]))
    events, results, cand_checks = [], [], []
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        msg = deserialize_message(data, get_message(types[topic]))
        if topic == "/mission/events":
            events.append({"t": t_ns * 1e-9, "run_id": msg.run_id, "run_mode": msg.run_mode, "state": msg.state,
                           "detail": msg.detail, "error_mm": msg.error_mm})
        elif topic == "/gpt_action/candidate_check":
            try:
                parsed = json.loads(msg.data)
                if isinstance(parsed, dict):
                    cand_checks.append({"t": t_ns * 1e-9, **parsed})
                else:
                    cand_checks.append({"t": t_ns * 1e-9, "bad_json": True, "raw": msg.data})
            except json.JSONDecodeError:
                cand_checks.append({"t": t_ns * 1e-9, "bad_json": True, "raw": msg.data})
        else:
            try:
                parsed = json.loads(msg.data)
                if isinstance(parsed, dict):
                    results.append({"t": t_ns * 1e-9, **parsed})
                else:
                    results.append({"t": t_ns * 1e-9, "result": "bad_json", "raw": msg.data})
            except json.JSONDecodeError:
                results.append({"t": t_ns * 1e-9, "result": "bad_json", "raw": msg.data})
    return events, results, cand_checks


def read_log(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(errors="replace").splitlines():
        m = EVENT_RE.search(line)
        if m:
            events.append({"t": None, "run_id": m.group(1), "run_mode": m.group(2), "state": m.group(3),
                           "detail": m.group(4), "error_mm": -1.0})
    return events


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.src.is_dir():
        events, results, cand_checks = read_bag(a.src)
        source = "bag"
    else:
        events, results, cand_checks = read_log(a.src), [], []
        source = "mission.log (no raw /gpt_action/result: cross-check skipped)"
    rows, mismatches = [], 0

    def row(kind: str, run: str, orig, recalc, note: str = "", extra_ok: bool = True) -> None:
        nonlocal mismatches
        same = (orig == recalc) and extra_ok
        mismatches += 0 if same else 1
        rows.append({"kind": kind, "run_id": run, "orig": orig, "recalc": recalc, "match": same, "note": note})

    place_raw = {r["place_check"]["frame"]: r["place_check"] for r in results
                 if isinstance(r.get("place_check"), dict) and r["place_check"].get("frame")}

    # 1. placement
    confirmed: dict[str, int] = {}
    for e in events:
        if e["state"] not in ("VERIFY", "UNVERIFIED") or "place_check=" not in e["detail"]:
            continue
        pc = json.loads(e["detail"].split("place_check=", 1)[1])
        inp, out = pc["in"], pc["out"]
        rec = place_decision(inp)
        note = f"error {rec['error_mm']:.0f} mm (run {out.get('error_mm', -1):.0f})"
        if abs(rec["error_mm"] - out.get("error_mm", -1.0)) > 0.5:
            note += " ERROR MISMATCH"
            mismatches += 1
        raw = place_raw.get(inp.get("gpt_frame", "")) if "gpt_frame" in inp else None   # VLA depth check: no raw result
        if raw is not None:
            same_in = raw.get("in_bin") == inp.get("gpt_in_bin") and \
                (raw.get("item_base_m") if raw.get("measured") else None) == inp.get("item_base_m")
            note += ", inputs = raw /gpt_action/result" if same_in else ", INPUTS DIFFER from raw /gpt_action/result"
            mismatches += 0 if same_in else 1
        row("placement", e["run_id"], bool(out.get("verified")), rec["verified"], note)
        if rec["verified"]:
            confirmed[e["run_id"]] = confirmed.get(e["run_id"], 0) + 1

    # 2. pick results (bag only): the mission's "backend gpt_action -> X" vs the raw result of the request it sent
    #    last ("gpt_action <- '...' (request N)" event; results carry the same id, busy answers skipped)
    raw_by_id = {r["id"]: r for r in results if "id" in r and r.get("result") != "busy"}
    if results:
        last_req = None
        for e in events:
            if e["state"] != "VLA_ACT":
                continue
            m = re.search(r"\(request (\d+)\)$", e["detail"])
            if e["detail"].startswith("gpt_action <- ") and m:
                last_req = int(m.group(1))
            elif ": backend gpt_action -> " in e["detail"]:
                orig = e["detail"].rsplit("-> ", 1)[1]
                raw = raw_by_id.get(last_req)
                recalc = map_pick(raw["result"]) if raw else "timeout"   # no result for the request = timeout
                row("pick", e["run_id"], orig, recalc,
                    f"request {last_req}, raw '{raw['result'] if raw else 'none'}'")

    # 2b. candidate image filter decisions (VLM_SELECT events with cand_check={"in": ..., "out": ...})
    cand_raw_by_key: dict[tuple[str, int, int], dict] = {}
    for cc in cand_checks:
        if cc.get("bad_json"):
            continue
        c_run = str(cc.get("run_id", ""))
        c_seq = int(cc.get("seq", 0))
        for it in cc.get("items", []):
            if isinstance(it, dict) and "id" in it:
                cand_raw_by_key[(c_run, c_seq, int(it["id"]))] = it
    for e in events:
        if e["state"] != "VLM_SELECT" or " | cand_check=" not in e["detail"]:
            continue
        cc = json.loads(e["detail"].rsplit(" | cand_check=", 1)[1])
        inp, out = cc["in"], cc["out"]
        key = (str(inp.get("run_id", e["run_id"])), int(inp.get("seq", 0)), int(inp.get("id", -1)))
        raw_it = cand_raw_by_key.get(key) if source == "bag" else None
        src_inp = dict(inp)
        extra_ok = True
        if source == "bag" and cand_checks:
            if raw_it is None:
                extra_ok = False
                ev_note = ", MISSING raw /gpt_action/candidate_check"
            else:
                src_inp["status"] = raw_it.get("status", "unclear")
                same_in = raw_it.get("status") == inp.get("status")
                extra_ok = same_in
                ev_note = ", inputs = raw /gpt_action/candidate_check" if same_in else ", INPUTS DIFFER from raw /gpt_action/candidate_check"
        else:
            ev_note = ""
        rec = candidate_check_decision(src_inp)
        has_valid_keep = isinstance(out, dict) and ("keep" in out) and isinstance(out["keep"], bool)
        has_valid_action = isinstance(out, dict) and ("action" in out) and isinstance(out["action"], str) and bool(out["action"])
        extra_ok = extra_ok and has_valid_keep and has_valid_action
        orig_pair = {
            "keep": out["keep"] if has_valid_keep else "<missing_or_non_bool>",
            "action": out["action"] if has_valid_action else "<missing_or_non_str>",
        }
        rec_pair = {"keep": rec["keep"], "action": rec["action"]}
        if not (has_valid_keep and has_valid_action):
            ev_note += ", MALFORMED out (missing/non-boolean keep or missing/non-string action)"
        note = f"seq={key[1]} id=#{key[2]} status='{src_inp.get('status')}' -> {rec['action']} (keep={rec['keep']}){ev_note}"
        row("cand_check", e["run_id"], orig_pair, rec_pair, note, extra_ok=extra_ok)

    # 3. run result
    by_run: dict[str, list[dict]] = {}
    for e in events:
        by_run.setdefault(e["run_id"], []).append(e)
    for run, evs in by_run.items():
        start = next((e for e in evs if e["state"] == "START"), None)
        final = next((e for e in reversed(evs) if e["state"] in ("SUCCESS", "FAIL", "HOLD_STOP") and
                      ("mission finished" in e["detail"] or "mission loop finished" in e["detail"] or
                       "bin delivery failed for" in e["detail"] or "no graspable trash left" in e["detail"] or
                       "run ended early" in e["detail"])), None)
        if not start or not final:
            continue
        m = re.search(r"target_count=(\d+)", start["detail"])
        need = 1 if start["run_mode"] == "unit_eval" else (int(m.group(1)) if m else 3)
        stuck = any(e["state"] == "HOLD_STOP" and e["detail"].startswith("STUCK") for e in evs)
        n = confirmed.get(run, 0)
        recalc = "SUCCESS" if n >= need and not stuck else ("FAIL" if n > 0 else "HOLD_STOP")
        row("run_result", run, final["state"], recalc, f"confirmed {n}/{need}{', STUCK' if stuck else ''}")

    print(f"source: {a.src} ({source}); events {len(events)}, gpt results {len(results)}")
    for r in rows:
        print(f"[{'MATCH' if r['match'] else 'MISMATCH'}] {r['kind']:<10} {r['run_id']}: orig={r['orig']} "
              f"recalc={r['recalc']} {r['note']}")
    print(f"{len(rows) - sum(not r['match'] for r in rows)}/{len(rows)} decisions match, {mismatches} mismatch(es)")
    print("replayed only: Nav2 legs, 3D search results; VLA adapter: tools/replay_recalc.py")
    if a.json:
        a.json.write_text(json.dumps({"source": str(a.src), "rows": rows, "mismatches": mismatches}, indent=1,
                                     ensure_ascii=False))
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
