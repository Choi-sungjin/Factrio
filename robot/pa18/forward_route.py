"""Select the native standby profile or a measured DR-to-FR trajectory."""

if __name__ == "__main__":
    from arm_command_server import main
    raise SystemExit(main("fr-route"))


import csv
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from api_grasp import ARM, RUNS, fk_base
from sp import load
from dr import TARGET as DR
from jacobian_approach import at_rest
from standby_motion import COMMAND_GOAL_TOL, hold_state
from st_return.planner import collision_check, predicted_paths
from st_return.ruckig_forward import forward_model, plan_forward

USE_STANDBY_PROFILE = 42


class PeripheralMonitor:
    names = ("gripper_left_joint", "wheel_left_joint", "wheel_right_joint")

    def __init__(self, arm):
        self.stamp = 0.
        self.baseline = None
        self.error = None
        self.sub = arm.node.create_subscription(JointState, "/joint_states", self.observe, qos_profile_sensor_data)

    def observe(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= self.stamp or not -.05 <= time.time()-stamp <= .35:
            return
        try:
            pos = np.array([msg.position[msg.name.index(n)] for n in self.names])
        except (ValueError, IndexError):
            return
        if not np.isfinite(pos).all():
            return
        self.stamp = stamp
        if self.baseline is None:
            if not .013 < pos[0] < .017:
                self.error = "전진 시작 시 그리퍼 열림 범위를 벗어났어."
            self.baseline = pos
        elif np.any(abs(pos-self.baseline) > [.0015, .008, .008]):
            self.error = "바퀴 또는 그리퍼가 움직여서 중단했어."

    def check(self):
        if self.error or not -.05 <= time.time()-self.stamp <= .35:
            raise RuntimeError(self.error or "바퀴·그리퍼의 최신 관절값이 없어.")


def make_goal(path):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(ARM)
    for i, (t, q) in enumerate(zip(*path[:2])):
        ns = round(t * 1e9)
        point = JointTrajectoryPoint(positions=q.tolist(),
            time_from_start=Duration(sec=ns//10**9, nanosec=ns%10**9))
        if len(path) == 4:
            point.velocities = path[2][i].tolist()
            point.accelerations = path[3][i].tolist()
        goal.trajectory.points.append(point)
    return goal


def run(arm, preview):
    deadline = time.monotonic() + 3
    while arm.reading is None or not -.05 <= time.time()-arm.reading[0] <= .25:
        if time.monotonic() > deadline:
            raise RuntimeError("최신 팔 위치가 없어. 브링업을 확인해.")
        arm.spin()
    speeds = load()
    if at_rest(arm.reading[2]):
        return run_saved(arm, preview, speeds)
    target, xyz, tool = forward_model()
    if max(abs(arm.reading[2]-DR)) > COMMAND_GOAL_TOL:
        raise ValueError("fr은 dr 또는 대기자세에서 시작해. 현재 자세에서는 이동 명령 0건.")
    check = collision_check()
    monitor = PeripheralMonitor(arm)
    try:
        ref, pos = hold_state(arm, goal_tol=COMMAND_GOAL_TOL, resume_target=DR, pose_check=check)
        monitor.check()
        def poll():
            arm.check_input()
            rclpy.spin_once(arm.node, timeout_sec=0.)
            monitor.check()
        path = plan_forward(ref, pos, poll, speeds)
        envelope = tracking_envelope(path, pos, tool, poll)
        now_ref, now_pos = hold_state(arm, goal_tol=COMMAND_GOAL_TOL, resume_target=DR, pose_check=check)
        monitor.check()
        if max(abs(now_ref-ref)) > 1e-5 or np.any(abs(now_pos-pos) > [.010,.002,.002,.002]):
            raise RuntimeError("경로 확인 중 출발 자세가 바뀌었어. fr을 다시 실행해.")
        if preview:
            print(f"dr → fr 러킥 경로 {path[0][-1]:.2f}초 확인. 이동 명령 0건.")
            return 0
        execute(arm, monitor, check, target, xyz, tool, path, envelope)
        return 0
    finally:
        arm.node.destroy_subscription(monitor.sub)


def run_saved(arm, preview, speeds):
    from saved_forward import certified_envelope, saved_path
    # The default native daemon verifies its pinned copy again at dispatch.
    root = Path(__file__).resolve().parent
    if not preview and all(speeds[name] == 100 for name in ARM):
        return USE_STANDBY_PROFILE
    if any(speeds[name] < 100 for name in ARM):
        subprocess.run(["bash", str(root/"forward/fr.sh"), "--check"], check=True)
    path, goal_xyz, tool, percent = saved_path(speeds)
    if percent == 100 and not preview:
        return USE_STANDBY_PROFILE
    check = collision_check() if percent < 100 else None
    monitor = PeripheralMonitor(arm)
    try:
        def start():
            ref, pos = hold_state(arm, goal_tol=COMMAND_GOAL_TOL, pose_check=check)
            if (not at_rest(pos) or max(abs(pos - path[1][0])) > .012
                    or (percent < 100 and max(abs(ref - path[1][0])) > .012)):
                raise ValueError("저장된 전진 경로의 시작 자세를 벗어났어.")
            monitor.check()
            if not (arm.client.server_is_ready() and arm.result.service_is_ready() and arm.cancel.service_is_ready()):
                raise RuntimeError("팔 제어기에 연결할 수 없어.")
            return ref, pos

        ref, pos = start()
        if percent == 100:
            print(f"대기자세 → fr 저장 경로 100% · {path[0][-1]:.2f}초. 이동 명령 0건.")
            return USE_STANDBY_PROFILE

        def poll():
            arm.check_input()
            for _ in range(4):
                rclpy.spin_once(arm.node, timeout_sec=0.)
            monitor.check()

        print(f"대기자세 → fr {percent}% 경로의 손끝 오차와 충돌 여유 확인 중.", flush=True)
        envelope = certified_envelope(path, pos, tool, check, poll)
        new_ref, new_pos = start()
        if max(abs(new_ref-ref)) > 1e-5 or np.any(abs(new_pos-pos) > [.010,.002,.002,.002]):
            raise RuntimeError("저장 전진 경로 확인 중 출발 자세가 바뀌었어.")
        print(f"대기자세 → fr 저장 경로 {percent}% · {path[0][-1]:.2f}초.", flush=True)
        if preview:
            print("이동 명령 0건.")
            return 0
        RUNS.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="forward-scaled-", dir=RUNS))
        print(f"전진 실행 기록 {folder}", flush=True)
        report = dict(mode="saved_ik", speed_percent=percent, command_s=float(path[0][-1]), completed=False)
        try:
            execute_checked(arm, monitor, check, path[1][-1], goal_xyz, tool, path, envelope,
                            report, folder/"joints.csv", "대기자세 → fr")
        except (Exception, KeyboardInterrupt) as exc:
            report["stop_reason"] = str(exc) or type(exc).__name__
            raise
        finally:
            (folder/"result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    finally:
        arm.node.destroy_subscription(monitor.sub)


def tracking_envelope(path, measured, tool, poll):
    from api_grasp import L1, L1_ANG, L2, SHOULDER_X, SHOULDER_Z
    clouds = []
    for q in predicted_paths(*path, measured):
        poll()
        yaw, shoulder, elbow, wrist = q.T
        a, b, c = L1_ANG-shoulder, -shoulder-elbow, -shoulder-elbow-wrist
        r = L1*np.cos(a) + L2*np.cos(b) + tool*np.cos(c)
        clouds.append(np.column_stack((SHOULDER_X+r*np.cos(yaw), r*np.sin(yaw),
            SHOULDER_Z + L1*np.sin(a) + L2*np.sin(b) + tool*np.sin(c))))
    return np.concatenate(clouds)


def check_tracking(pos, xyz, tool, envelope):
    tip = np.asarray(fk_base(pos, tool))
    threshold = .009 if np.linalg.norm(tip-xyz) < .065 else .018
    if np.min(np.sum((envelope-tip)**2, axis=1)) > threshold**2:
        raise RuntimeError("팔 끝이 명령 경로의 허용 범위를 벗어났어.")


def execute(arm, monitor, collision_free, target, xyz, tool, path, envelope):
    RUNS.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="forward-dr-", dir=RUNS))
    print(f"dr → fr 실행 기록 {folder}", flush=True)
    result = {"mode": "dr_ruckig", "completed": False, "command_s": float(path[0][-1])}
    t, q, v, a = path
    # Ruckig knots bound constant-jerk intervals. Zero acceleration at both
    # ends marks an entire constant-speed interval; exclude any dwell.
    zero_accel = np.max(np.abs(a), axis=1) < 1e-9
    cruise = zero_accel[:-1] & zero_accel[1:] & (np.max(np.abs(v[:-1]), axis=1) > 1e-9)
    result["command_cruise_s"] = float(np.diff(t)[cruise].sum())
    distance = np.linalg.norm(np.diff(q, axis=0), axis=1)
    result["command_cruise_distance_fraction"] = float(distance[cruise].sum()/distance.sum())
    result["peak_speed_rad_s"] = float(np.abs(v).max())
    result["peak_accel_rad_s2"] = float(np.abs(a).max())
    result["peak_jerk_rad_s3"] = float(np.abs(np.diff(a, axis=0)/np.diff(t)[:, None]).max())
    try:
        execute_checked(arm, monitor, collision_free, target, xyz, tool, path, envelope,
                        result, folder/"joints.csv", "dr → fr")
    except (Exception, KeyboardInterrupt) as exc:
        result["stop_reason"] = str(exc) or type(exc).__name__
        raise
    finally:
        result["finish_epoch"] = time.time()
        (folder/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


def execute_checked(arm, monitor, collision_free, target, xyz, tool, path, envelope, result, csv_path, label):
    previous = arm.check_feedback
    try:
        with csv_path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["epoch", *["ref_"+n for n in ARM], *ARM])
            last = None
            def feedback():
                nonlocal last
                previous()
                monitor.check()
                stamp, ref, pos, _ = arm.reading
                if stamp != last:
                    writer.writerow([stamp, *ref, *pos])
                    last = stamp
                    check_tracking(pos, xyz, tool, envelope)
                    if not collision_free(pos):
                        raise RuntimeError("실측 자세의 충돌 여유가 부족해.")
            arm.check_feedback = feedback
            goal = make_goal(path)
            result["dispatch_epoch"] = time.time()
            arm.execute_goal(goal)
            result["terminal_epoch"] = time.time()
            def endpoint_check(pos):
                feedback()
                return collision_free(pos)
            if len(path) == 2:
                from saved_forward import saved_endpoint
                actual = saved_endpoint(arm, target, xyz, tool, endpoint_check, COMMAND_GOAL_TOL)
            else:
                _, actual = hold_state(arm, target, goal_tol=COMMAND_GOAL_TOL, pose_check=endpoint_check)
            monitor.check()
            endpoint_mm = np.linalg.norm(np.array(fk_base(actual, tool))-xyz)*1000.
            result.update(endpoint_mm=float(endpoint_mm), joint_error_deg=float(np.degrees(max(abs(actual-target)))))
            if endpoint_mm > 8.:
                raise RuntimeError(f"끝점 오차 {endpoint_mm:.1f} mm가 8 mm를 넘었어.")
            result["completed"] = True
            print(f"{label} 도착. 손끝 오차 {endpoint_mm:.1f} mm.", flush=True)
    finally:
        arm.check_feedback = previous
