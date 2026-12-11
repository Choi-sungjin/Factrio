#!/usr/bin/env bash
# Sends one instruction to the running gemini_action_node (or gpt_action_node) and prints + logs
# a complete millisecond/second latency breakdown:
#   Wi-Fi frame age, 3D/grid prep, RAG query, VLM server inference vs network/TTFB,
#   base approach, arm open/arc-approach/close/lift, total cycle time, and post-lift grasp_check time.
#
# Usage:
#   bash scripts/test_pick_timed.sh                             # default: "바로 앞 바닥에 있는 쓰레기 하나를 집어"
#   bash scripts/test_pick_timed.sh "종이팩 집어"
#   bash scripts/test_pick_timed.sh "페트병 집어"
#   bash scripts/test_pick_timed.sh "캔 집어"
#   bash scripts/test_pick_timed.sh "바로 앞 바닥에 조심히 내려놔"
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTRUCTION="${1:-바로 앞 바닥에 있는 쓰레기 하나를 집어}"

source "$ROOT/scripts/ros_env.sh"
if [ -f "$ROOT/scripts/shortcuts.bash" ]; then
  source "$ROOT/scripts/shortcuts.bash"
  _factrio_setup_ros_env || true
fi

mkdir -p "$ROOT/logs"

python3 - "$INSTRUCTION" "$ROOT" << 'PY'
import csv
import json
import re
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import Log
from std_msgs.msg import String

instruction = sys.argv[1]
root = Path(sys.argv[2])
csv_path = root / "logs/gemini_action_timing.csv"
if not csv_path.exists() and (root / "logs/gpt_action_timing.csv").exists():
    csv_path = root / "logs/gpt_action_timing.csv"
out_jsonl = root / "logs/gemini_pick_timed.jsonl"

rclpy.init()
node = Node("pick_latency_stopwatch")

req_id = int(time.time() * 1000) % 1000000
t_send = None
raw_events = []
res_obj = None
t_res = None
grasp_obj = None
t_grasp = None
summary_lines = []

def on_raw(msg: String):
    if t_send is None:
        return
    dt = time.monotonic() - t_send
    try:
        j = json.loads(msg.data)
    except Exception:
        j = {"raw": msg.data}
    raw_events.append((dt, j))
    print(f"  [+{dt:6.3f} s] VLM 응답 도착 (step {len(raw_events)}): action={j.get('action')} "
          f"target={j.get('target_name')!r} post={j.get('posture')} uv=({j.get('target_u')}, {j.get('target_v')})",
          flush=True)

def on_result(msg: String):
    global res_obj, t_res
    if t_send is None:
        return
    try:
        j = json.loads(msg.data)
    except Exception:
        return
    if j.get("id") != req_id:
        return
    t_res = time.monotonic() - t_send
    res_obj = j
    print(f"  [+{t_res:6.3f} s] 명령 실행 완료 (/gpt_action/result): result={j.get('result')!r}", flush=True)

def on_grasp(msg: String):
    global grasp_obj, t_grasp
    if t_send is None:
        return
    try:
        j = json.loads(msg.data)
    except Exception:
        return
    if j.get("req_id") not in (req_id, None):
        return
    t_grasp = time.monotonic() - t_send
    grasp_obj = j
    print(f"  [+{t_grasp:6.3f} s] 파지 시각 확인 완료 (/gpt_action/grasp_check): "
          f"status={j.get('status')!r} (VLM 왕복 {j.get('request_s', 0.0):.3f} s, gripper={j.get('gripper_m', 0.0)*1000:.2f} mm)",
          flush=True)

def on_rosout(msg: Log):
    if t_send is None:
        return
    if msg.name not in ("gemini_action_node", "gpt_action_node"):
        return
    txt = msg.msg
    if any(k in txt for k in ("[1] 센서/전처리", "[2] RAG / VLM", "[3] 파지/조작", "[4] 베이스/총계", "pre-scan pose_look")):
        summary_lines.append(txt)

node.create_subscription(String, "/gpt_action/raw", on_raw, 10)
node.create_subscription(String, "/gpt_action/result", on_result, 10)
node.create_subscription(String, "/gpt_action/grasp_check", on_grasp, 10)
node.create_subscription(Log, "/rosout", on_rosout, 50)
pub = node.create_publisher(String, "/gpt_action/instruction", 10)

# Wait for subscriber match on /gpt_action/instruction
t_wait0 = time.monotonic()
while pub.get_subscription_count() == 0 and time.monotonic() - t_wait0 < 8.0:
    rclpy.spin_once(node, timeout_sec=0.1)

if pub.get_subscription_count() == 0:
    print("[오류] 실행 중인 gemini_action_node (또는 gpt_action_node)가 보이지 않습니다! 터미널 2를 확인하세요.", file=sys.stderr)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(1)

prev_csv_rows = 0
if csv_path.exists():
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        prev_csv_rows = sum(1 for _ in f)

payload = json.dumps({"id": req_id, "text": instruction}, ensure_ascii=False)
msg = String()
msg.data = payload
print("==================================================================")
print(f" [타이밍 측정 시작] req_id={req_id} | 지시: {instruction!r}")
print("==================================================================", flush=True)
t_send = time.monotonic()
pub.publish(msg)

# Spin until result arrives, and if result == "picked", wait up to 8s for async grasp_check
deadline = t_send + 90.0
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.05)
    if res_obj is not None:
        if res_obj.get("result") == "picked":
            # Wait briefly for async grasp_check thread + rosout summary lines
            t_extra = time.monotonic() + 8.0
            while time.monotonic() < t_extra and grasp_obj is None:
                rclpy.spin_once(node, timeout_sec=0.05)
        else:
            t_extra = time.monotonic() + 0.4
            while time.monotonic() < t_extra:
                rclpy.spin_once(node, timeout_sec=0.05)
        break

if res_obj is None:
    print("[타임아웃] 90초 내에 /gpt_action/result 응답이 오지 않았습니다.", file=sys.stderr)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(2)

# Read newly appended CSV step rows
new_rows = []
if csv_path.exists():
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        all_lines = list(csv.DictReader(f))
        # prev_csv_rows includes header line (1), so data index starts at max(0, prev_csv_rows - 1)
        start_idx = max(0, prev_csv_rows - 1)
        new_rows = all_lines[start_idx:]

print("\n------------------ [초 단위 정밀 지연·처리속도 리포트] ------------------")
print(f" • 최종 결과                : {res_obj.get('result')} (총 스텝 수: {len(new_rows) or len(raw_events)})")
print(f" • 명령 전송 → 실행 완료     : {t_res:.3f} s (E2E 벽시계 총 소요)")
if grasp_obj is not None:
    print(f" • 파지 확인(minimal) 왕복   : {grasp_obj.get('request_s', 0.0):.3f} s "
          f"(명령 전송 후 +{t_grasp:.3f} s 시점 완료, 판정={grasp_obj.get('status')})")

for idx, r in enumerate(new_rows, 1):
    print(f" • [Step {idx} ({r.get('action')})] 스텝 합계 {float(r.get('step_s',0)):.3f} s:")
    print(f"     - Wi-Fi 영상 지연(age)  : {float(r.get('image_age_s',0)):.3f} s | 새 프레임 대기: {float(r.get('frame_wait_s',0)):.3f} s")
    print(f"     - 깊이/그리드 전처리    : {float(r.get('vision_prep_s',0)):.3f} s | cuRobo RAG 검색: {float(r.get('rag_query_s',0))*1000:.2f} ms")
    print(f"     - VLM API 왕복(low)     : {float(r.get('request_s',0)):.3f} s "
          f"(서버 추론 {float(r.get('inference_server_s',0)):.3f} s + 통신 {float(r.get('network_s',0)):.3f} s, TTFB {float(r.get('ttfb_s',0)):.3f} s)")
    print(f"     - 3D 좌표·자세 측정     : {float(r.get('measure_3d_s',0)):.3f} s | 베이스 이동 실행: {float(r.get('execute_s',0)):.3f} s")

for sl in summary_lines:
    if "[3] 파지/조작" in sl or "pre-scan pose_look" in sl:
        print(f" • 노드 내부 조작 분해      :{sl}")
print("-------------------------------------------------------------------------")

record = {
    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    "req_id": req_id,
    "instruction": instruction,
    "e2e_result_s": round(t_res, 4),
    "e2e_grasp_check_s": round(t_grasp, 4) if t_grasp is not None else None,
    "result": res_obj,
    "grasp_check": grasp_obj,
    "csv_steps": new_rows,
    "rosout_summary": summary_lines,
}
with out_jsonl.open("a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
print(f" (기록 저장 완료: {out_jsonl})")

node.destroy_node()
rclpy.shutdown()
PY
