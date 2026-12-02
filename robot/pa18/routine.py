"""Run the learned six-leg route through the shared, monitored arm client."""
if __name__ == "__main__":
    from arm_command_server import main
    raise SystemExit(main("routine"))

import json
from pathlib import Path
import tempfile
import time

import numpy as np
import rclpy

from sp import load
from api_grasp import RUNS, fk_base
from forward_route import PeripheralMonitor, execute_checked, tracking_envelope
from jacobian_approach import REST
from standby_motion import COMMAND_GOAL_TOL, hold_state
from st_return.planner import collision_check
from st_return.ruckig_forward import forward_model
from st_return.routine_path import LEGS, ROUTE, candidates, plan_leg, poses


def load_policy():
    file = Path(__file__).resolve().parent / "st_return/routine_policy.json"
    policy = json.loads(file.read_text())
    if policy["version"] != 1 or tuple(policy["routine"]) != ROUTE:
        raise ValueError("루틴 정책과 실행 순서가 달라.")
    for source, dest in LEGS:
        if policy["legs"][f"{source}_{dest}"]["action"] not in candidates(source, dest):
            raise ValueError(f"{source} → {dest} 학습 정책 범위 오류.")
    return policy


def run(arm, preview):
    speeds = load()
    policy = load_policy()
    named = poses()
    tool = forward_model()[2]
    check = collision_check()
    monitor = PeripheralMonitor(arm)
    RUNS.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="routine-", dir=RUNS))
    report = {"order": ROUTE, "preview": preview, "started_epoch": time.time(), "legs": [], "speed_percent": speeds, "completed": False}
    def save():
        tmp = folder / "result.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        tmp.replace(folder / "result.json")

    def poll():
        arm.check_input()
        rclpy.spin_once(arm.node, timeout_sec=0.)
        monitor.check()

    def read_start(source):
        ref, pos = hold_state(arm, goal_tol=COMMAND_GOAL_TOL, resume_target=named[source], pose_check=check)
        monitor.check()
        return ref, pos

    try:
        print(f"루틴 기록 {folder}", flush=True)
        save()
        deadline = time.monotonic()+3
        while not monitor.stamp or arm.reading is None or not -.05 <= time.time()-arm.reading[0] <= .25:
            if time.monotonic() >= deadline:
                raise RuntimeError("최신 바퀴·그리퍼·팔 측정값이 없어.")
            arm.spin()
        monitor.check()
        if not (arm.client.server_is_ready() and arm.result.service_is_ready() and arm.cancel.service_is_ready()):
            raise RuntimeError("팔 제어기 연결 실패.")
        current = next((name for name, pose in named.items()
                        if np.max(abs(np.array(arm.reading[1:3])-pose)) <= COMMAND_GOAL_TOL), None)
        if current is None:
            raise ValueError("출발 자세를 확인할 수 없어. st로 이동한 뒤 실행해.")
        legs = list(LEGS) if current == "st" else [(current, "st"), *LEGS]
        for index, (source, dest) in enumerate(legs):
            label = f"{source} → {dest}"
            action = policy["legs"][f"{source}_{dest}"]["action"]
            row = dict(source=source, dest=dest, setup=(index == 0 and current != "st"),
                       action=action, completed=False)
            report["legs"].append(row)
            save()
            for attempt in range(3):
                live_start = index == 0 or not preview
                ref, pos = read_start(source) if live_start else (named[source], named[source])
                path = plan_leg(source, dest, ref, pos, action, poll, speeds)
                envelope = tracking_envelope(path, pos, tool, poll)
                if not live_start:
                    break
                new_ref, new_pos = read_start(source)
                if max(abs(ref-new_ref)) <= 1e-5 and np.all(abs(pos-new_pos) <= [.010,.002,.002,.002]):
                    break
            else:
                raise RuntimeError(f"{label} 검사 중 출발 자세가 계속 바뀌었어.")
            row.update(command_s=float(path[0][-1]), knots=len(path[0]), checked=True)
            if preview:
                print(f"{label} 경로 확인 {path[0][-1]:.2f}초.", flush=True)
            else:
                # Report and enforce the original taught endpoint even for an inset command.
                goal = REST if dest == "st" else named[dest]
                row["command_offset_deg"] = np.degrees(path[1][-1]-goal).tolist()
                execute_checked(arm, monitor, check, goal, np.asarray(fk_base(goal, tool)),
                                tool, path, envelope, row, folder/f"{index:02}-{source}-{dest}.csv", label)
            save()
        report["completed"] = True
        print("경로 확인 완료. 이동 명령 0건." if preview else "루틴 종료. st 도착.", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        report["stop_reason"] = str(exc) or type(exc).__name__
        raise
    finally:
        report["finished_epoch"] = time.time()
        try:
            save()
        finally:
            arm.node.destroy_subscription(monitor.sub)
