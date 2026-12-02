"""Fold the PA18 arm to REST in a single trajectory."""
import argparse
from collections import deque
import math
import signal
import sys
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.signals import SignalHandlerOptions
from trajectory_msgs.msg import JointTrajectoryPoint

from sp import arm_percent, load
from api_grasp import ARM
from jacobian_approach import REST, at_rest, safe_segment
from jog import Jog, request_stop

HOME = np.array([0., -1., .7, .3])
TOOL = .139
MAX_SPEED = .789
MAX_ACCEL = 1.27
FOLD_SPEED = .55
GOAL_TOL = .045
COMMAND_GOAL_TOL = math.radians(5)


def segment_goal(start, target, speeds=None):
    """Zero endpoint velocity/acceleration gives the controller a straight quintic in joint space."""
    travel = float(np.max(np.abs(target-start)))
    # Peak first and second derivatives of 10s³−15s⁴+6s⁵ on [0, 1].
    speed = FOLD_SPEED if at_rest(target) else MAX_SPEED
    duration = max(.20, 1.875 * travel / speed,
                   math.sqrt((10 / math.sqrt(3)) * travel / MAX_ACCEL))
    duration *= 100 / arm_percent(speeds, target != start)
    ns = math.ceil(duration * 1e9)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(ARM)
    for pose, ticks in ((start, 0), (target, ns)):
        goal.trajectory.points.append(JointTrajectoryPoint(
            positions=pose.tolist(), velocities=[0.] * 4, accelerations=[0.] * 4,
            time_from_start=Duration(sec=ticks//10**9, nanosec=ticks%10**9)))
    return goal, ns / 1e9


def checked_segment(start, target):
    if not safe_segment(start, target, TOOL):
        raise ValueError("팔 경로가 카메라·바닥 여유 또는 관절 범위를 벗어났어.")


def within_position_tolerance(error, goal_tol):
    if goal_tol is None:
        return error < GOAL_TOL
    return error <= goal_tol + 1e-12


def hold_state(arm, target=None, *, st_return=False, goal_tol=None, resume_target=None, pose_check=None):
    """Require fresh controller references and measured positions over a short stationary window."""
    now = time.time()
    deadline = time.monotonic() + (4 if target is not None else 3)
    samples = deque()
    last_stamp = now
    detail = "최신 관절 측정값 없음"
    while time.monotonic() < deadline:
        arm.spin()
        if arm.reading is None:
            continue
        stamp, ref, pos, speed = arm.reading
        if stamp <= last_stamp or not -.05 <= time.time()-stamp <= .4:
            continue
        if stamp-last_stamp > .15:
            samples.clear()
        last_stamp = stamp
        checked_segment(pos, pos)
        if pose_check is not None and not pose_check(pos):
            raise RuntimeError("대기자세 확인 중 링크 또는 주변 간격 부족.")
        # During st, a stopped arm can also resume from an already commanded HOME.
        home = (st_return and (target is None or np.array_equal(target, HOME))
                and np.max(abs(ref-HOME)) < .001)
        near_endpoint = (resume_target is not None and goal_tol is not None
                         and max(np.max(abs(pose-resume_target)) for pose in (ref, pos))
                         <= goal_tol + 1e-12)
        limit = goal_tol if target is not None or home or near_endpoint else None
        error = abs(ref-pos)
        if target is not None or home:
            error = np.maximum(error, abs(pos-(HOME if home else target)))
        joint = int(np.argmax(error))
        allowed = (f"{math.degrees(limit):.2f}° 이하" if limit is not None
                   else f"{math.degrees(GOAL_TOL):.2f}° 미만")
        detail = (f"J{joint+1} 최대 위치 오차 {math.degrees(error[joint]):.2f}°"
                  f" (허용 {allowed}), 마지막 속도 {speed:.3f} rad/s")
        if not 0. <= speed <= .03 or not within_position_tolerance(error[joint], limit):
            samples.clear()
            continue
        samples.append((stamp, ref, pos))
        while len(samples) > 1 and stamp-samples[1][0] >= .15:
            samples.popleft()
        if len(samples) >= 3 and stamp-samples[0][0] >= .15:
            ref_span = np.ptp([s[1] for s in samples], axis=0)
            pos_span = np.ptp([s[2] for s in samples], axis=0)
            # The measured base can dither ~0.44° while maintaining a fixed command.
            elapsed = stamp-samples[0][0]
            net_speed = np.max(abs(pos-samples[0][2])) / elapsed
            if max(ref_span) < .001 and max(pos_span) < .010 and net_speed <= .025:
                return ref, pos
    raise RuntimeError(f"팔의 정지·도착 확인 시간 초과. {detail}.")


def move_to(arm, target, state=None, *, st_return=False, goal_tol=None, speeds=None):
    """Move the arm to one absolute joint pose and return the verified endpoint state."""
    target = np.asarray(target, dtype=float)
    if not (arm.client.wait_for_server(timeout_sec=1) and arm.cancel.wait_for_service(timeout_sec=1)
            and arm.result.wait_for_service(timeout_sec=1)):
        raise RuntimeError("팔 제어기에 연결할 수 없어.")
    if state is not None and (arm.reading is None or time.time()-arm.reading[0] > .25):
        state = None
    if state is None:
        state = hold_state(arm, st_return=st_return, goal_tol=goal_tol, resume_target=target)
    ref, pos = state
    checked_segment(pos, target)
    checked_segment(ref, target)
    if np.array_equal(ref, target) and within_position_tolerance(np.max(abs(pos-target)), goal_tol):
        return ref, pos
    goal, _ = segment_goal(ref, target, speeds)
    arm.execute_goal(goal)
    return hold_state(arm, target, st_return=st_return, goal_tol=goal_tol)


def park(arm, check_only=False):
    from st_return.planner import collision_check, plan_return
    speeds = load()
    check = collision_check()
    ref, pos = hold_state(arm, st_return=True, goal_tol=COMMAND_GOAL_TOL, resume_target=REST,
                          pose_check=check)
    if max(np.max(abs(pose - REST)) for pose in (ref, pos)) <= COMMAND_GOAL_TOL + 1e-12:
        print("이미 대기자세야.", flush=True)
        return
    print("현재 자세에서 대기자세까지 복귀 경로 확인 중.", flush=True)
    path = plan_return(ref, pos, REST, FOLD_SPEED, MAX_ACCEL, arm.check_input, speeds)
    if check_only:
        print(f"최종 대기자세까지 {path[0][-1]:.2f}초. 중간 정지 0회, 이동 명령 0건.", flush=True)
        return
    if not (arm.client.wait_for_server(timeout_sec=1) and arm.cancel.wait_for_service(timeout_sec=1)
            and arm.result.wait_for_service(timeout_sec=1)):
        raise RuntimeError("팔 제어기에 연결할 수 없어.")
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(ARM)
    for t, q, v, a in zip(*path):
        ns = round(t * 1e9)
        goal.trajectory.points.append(JointTrajectoryPoint(
            positions=q.tolist(), velocities=v.tolist(), accelerations=a.tolist(),
            time_from_start=Duration(sec=ns//10**9, nanosec=ns%10**9)))
    current_ref, current_pos = hold_state(arm, st_return=True, goal_tol=COMMAND_GOAL_TOL, resume_target=REST)
    if not check(current_pos) or np.max(abs(current_ref-ref)) > 1e-5 or np.any(abs(current_pos-pos) > [.010,.002,.002,.002]):
        raise RuntimeError("경로 확인 중 시작 자세가 바뀌었어. st를 다시 입력해.")
    original_feedback = arm.check_feedback
    def checked_feedback():
        original_feedback()
        if not check(arm.reading[2]):
            raise RuntimeError("대기자세 복귀 중 링크 또는 주변 간격 부족.")
    arm.check_feedback = checked_feedback
    try:
        arm.execute_goal(goal)
    finally:
        arm.check_feedback = original_feedback
    hold_state(arm, REST, goal_tol=COMMAND_GOAL_TOL, pose_check=check)
    print("팔 대기자세 도착.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="실제 이동 없이 경로만 확인")
    args = parser.parse_args()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)
    from arm_command_server import exclusive_motion, reconcile
    with exclusive_motion():
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        arm = Jog()
        try:
            park(arm, args.check)
        finally:
            reconcile(arm)
            arm.node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
