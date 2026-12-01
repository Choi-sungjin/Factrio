"""PA18 팔 관절 조그. 각도 단위는 도(°)."""
import argparse
import math
import os
import select
import signal
import sys
import termios
import time
import tty
import uuid

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from trajectory_msgs.msg import JointTrajectoryPoint
from unique_identifier_msgs.msg import UUID

from api_grasp import ARM, LIMITS
from jacobian_approach import safe_segment

CONTROLLER = "/arm_controller"
ACTION = CONTROLLER + "/follow_joint_trajectory"
LABELS = ("베이스 회전", "어깨", "팔꿈치", "손목")
TOOL = .139
STEPS = (.5, 1., 2., 3., 5., 10.)
DEFAULT_STEP = 3.
MAX_STEP = STEPS[-1]
PEAK_SPEED = .789  # rad/s, forward trajectory envelope
PEAK_ACCEL = 1.27  # rad/s²
MIN_MOVE_SECONDS = .4
ENCODER_TICK = 2*math.pi/4096
stop_requested = False


def request_stop(*_):
    global stop_requested
    stop_requested = True


def check_stop():
    if stop_requested:
        raise KeyboardInterrupt


class StepLimit(ValueError):
    """The requested step exceeds a joint, travel, or clearance limit."""


def make_goal(joint, degrees, reference, actual):
    if joint not in range(1, 5) or not math.isfinite(degrees) or not .25 <= abs(degrees) <= MAX_STEP:
        raise ValueError("관절 1~4, 이동량은 ±0.25~10°로 입력해.")
    if np.max(np.abs(actual-reference)) > .045:
        raise ValueError("현재 관절 위치가 제어 목표와 달라서 중단했어.")
    delta = np.zeros(4)
    delta[joint-1] = math.radians(degrees)
    target = reference + delta
    # A loaded joint can hold slightly off its setpoint. Keep one encoder tick
    # ahead of the measured angle without increasing the step by more than 0.18°.
    direction = math.copysign(1., degrees)
    remaining = direction * (target[joint-1] - actual[joint-1])
    extra = max(0., ENCODER_TICK - remaining)
    if extra > math.radians(min(.18, MAX_STEP-abs(degrees))) + 1e-12:
        raise ValueError("유지 목표와 실측값 차이가 커. 더 큰 스텝이 필요해.")
    target[joint-1] += direction * extra
    if abs(target[joint-1]-actual[joint-1]) > math.radians(MAX_STEP) + 1e-12:
        raise StepLimit("실측 위치에서 목표까지 10°를 넘어. 더 작은 스텝을 선택해.")
    lower, upper = LIMITS[joint-1]
    predicted = actual[joint-1] + target[joint-1] - reference[joint-1]
    if min(predicted,target[joint-1]) < lower or max(predicted,target[joint-1]) > upper:
        raise StepLimit(f"J{joint} 허용 범위 {math.degrees(lower):.1f}° ~ {math.degrees(upper):.1f}°를 넘어. 스텝을 줄이거나 반대 방향을 눌러.")
    if not (safe_segment(reference, target, TOOL) and
            safe_segment(actual, actual + (target-reference), TOOL) and safe_segment(actual, target, TOOL)):
        raise StepLimit("관절 범위 또는 카메라·바닥 간격 때문에 이 방향으로 움직일 수 없어.")
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(ARM)
    # Position and zero endpoint velocities give a cubic smoothstep. Its peak
    # speed is 1.5 * distance / T and peak acceleration is 6 * distance / T².
    travel = abs(target[joint-1]-reference[joint-1])
    duration = max(MIN_MOVE_SECONDS, 1.5*travel/PEAK_SPEED, math.sqrt(6*travel/PEAK_ACCEL))
    for pos, ns in ((reference, 0), (target, math.ceil(duration*1e9))):
        goal.trajectory.points.append(JointTrajectoryPoint(
            positions=pos.tolist(), velocities=[0.]*4,
            time_from_start=Duration(sec=ns//10**9, nanosec=ns%10**9)))
    return goal


def select_goal(joint, degrees, reference, actual, allow_smaller):
    try:
        return make_goal(joint, degrees, reference, actual), degrees
    except StepLimit as original:
        if not allow_smaller:
            raise
        for step in reversed(STEPS):
            if step >= abs(degrees):
                continue
            candidate = math.copysign(step, degrees)
            try:
                return make_goal(joint, candidate, reference, actual), candidate
            except ValueError:
                continue
        raise StepLimit(f"{original} 이 방향으로 가능한 작은 스텝도 없어.") from original


class TerminalKeys:
    """Decode plain and application-keypad keys without leaking escape-sequence bytes."""

    def __init__(self):
        self.prefix = b""
        self.last_byte = 0.

    def read(self, fd):
        byte = os.read(fd, 1)
        if not byte:
            return b"q"
        now = time.monotonic()
        if self.prefix and now-self.last_byte > .15:
            self.prefix = b""
        self.last_byte = now
        if byte == b"\x1b":
            self.prefix = byte
            return None
        if self.prefix == b"\x1b":
            self.prefix = byte if byte in (b"O", b"[") else b""
            return byte if byte in (b"q", b"Q") else None
        if self.prefix:
            if 0x40 <= byte[0] <= 0x7e:
                prefix, self.prefix = self.prefix, b""
                if prefix == b"O":
                    return {b"k": b"+", b"m": b"-", b"q": b"1", b"r": b"2",
                            b"s": b"3", b"t": b"4"}.get(byte)
            else:
                self.prefix = b"sequence"
            return None
        return byte


class ShortStep(ValueError):
    """Forward progress was measured but fell short after settling."""


class Jog:
    def __init__(self, on_guard=None):
        self.node = rclpy.create_node("pa18_joint_jog")
        self.client = ActionClient(self.node, FollowJointTrajectory, ACTION)
        self.cancel = self.node.create_client(CancelGoal, ACTION + "/_action/cancel_goal")
        self.result = self.node.create_client(FollowJointTrajectory.Impl.GetResultService,
                                              ACTION + "/_action/get_result")
        self.keys = TerminalKeys()
        self.keyboard_fd = None
        self.reading = None
        self.quiet_since = None
        self.unresolved_goal = None
        self.pending_ack = None
        self.stop_queries = []
        self.next_stop_query = 0.
        self.stop_retry_interval = 2.
        self.on_guard = on_guard
        self.node.create_subscription(JointTrajectoryControllerState, CONTROLLER+"/controller_state",
                                      self.observe, qos_profile_sensor_data)

    def observe(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec/1e9
        if not -.05 <= time.time()-stamp <= .4:
            return
        try:
            idx = [msg.joint_names.index(name) for name in ARM]
            ref, pos, rv, av = [np.array(values)[idx] for values in (
                msg.reference.positions, msg.feedback.positions,
                msg.reference.velocities, msg.feedback.velocities)]
        except (IndexError, ValueError):
            return
        if np.isfinite([ref,pos,rv,av]).all():
            if self.reading is not None and stamp <= self.reading[0]:
                return
            speed = max(np.abs(rv).max(), np.abs(av).max())
            if speed > .03:
                self.quiet_since = None
            elif self.quiet_since is None or stamp-self.reading[0] > .4:
                self.quiet_since = stamp
            self.reading = stamp, ref, pos, speed

    def check_input(self):
        check_stop()
        if self.on_guard is not None:
            self.on_guard()

    def spin(self):
        rclpy.spin_once(self.node, timeout_sec=.04)
        self.check_input()
        if self.keyboard_fd is not None:
            while select.select([self.keyboard_fd],[],[],0)[0]:
                key = self.keys.read(self.keyboard_fd)
                if key in (b"q",b"Q",b""):
                    raise KeyboardInterrupt

    def stationary(self):
        start = time.time()
        deadline = time.monotonic()+3
        while time.monotonic()<deadline:
            self.spin()
            if self.reading is None:
                continue
            stamp, ref, pos, speed = self.reading
            if (stamp >= start and -.05 <= time.time()-stamp <= .4 and
                    self.quiet_since is not None and stamp-self.quiet_since >= .15):
                return ref, pos
        raise RuntimeError("정지 상태의 최신 관절값이 없어. 브링업과 팔 상태를 확인해.")

    def confirm_stop(self, gid):
        req = CancelGoal.Request()
        req.goal_info.goal_id = gid
        get = FollowJointTrajectory.Impl.GetResultService.Request()
        get.goal_id = gid
        if gid != self.unresolved_goal:
            raise RuntimeError("종료를 확인할 팔 명령 ID가 일치하지 않아.")
        deadline = time.monotonic()+8
        cancel_reply = None
        next_cancel = 0.
        try:
            while time.monotonic() < deadline:
                now = time.monotonic()
                if self.pending_ack is not None and self.pending_ack.done():
                    if not self.pending_ack.cancelled() and self.pending_ack.exception() is None:
                        handle = self.pending_ack.result()
                        if handle is not None and not handle.accepted:
                            break
                terminal = False
                for reply in self.stop_queries.copy():
                    if not reply.done():
                        continue
                    self.stop_queries.remove(reply)
                    if reply.cancelled() or reply.exception() is not None:
                        continue
                    if reply.result().status in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED,
                                                  GoalStatus.STATUS_SUCCEEDED):
                        terminal = True
                        break
                if terminal:
                    break
                if now >= next_cancel:
                    if cancel_reply is not None:
                        if not cancel_reply.done():
                            self.cancel.remove_pending_request(cancel_reply)
                        elif not cancel_reply.cancelled() and cancel_reply.exception() is None:
                            if any(item.goal_id == gid for item in cancel_reply.result().goals_canceling):
                                next_cancel = math.inf
                    if now >= next_cancel:
                        cancel_reply = self.cancel.call_async(req)
                        next_cancel = now+2.
                if now >= self.next_stop_query:
                    # Keep the first outstanding request alive for delayed responses.
                    # Replace only a second stalled query, with progressively longer waits.
                    if len(self.stop_queries) == 2:
                        self.result.remove_pending_request(self.stop_queries.pop())
                        self.stop_retry_interval = min(300., 2*self.stop_retry_interval)
                    self.stop_queries.append(self.result.call_async(get))
                    self.next_stop_query = now+self.stop_retry_interval
                rclpy.spin_once(self.node, timeout_sec=.05)
            else:
                # The caller retains the lock and re-enters with these same result futures.
                raise RuntimeError("취소를 요청했지만 제어기의 정지 응답을 확인하지 못했어.")
        finally:
            if cancel_reply is not None and not cancel_reply.done():
                self.cancel.remove_pending_request(cancel_reply)
        for reply in self.stop_queries:
            self.result.remove_pending_request(reply)
        self.stop_queries.clear()
        self.next_stop_query = 0.
        self.stop_retry_interval = 2.
        self.unresolved_goal = None
        self.pending_ack = None

    def verify_step(self, joint, degrees, initial, target):
        index = joint - 1
        tolerance = max(.18, min(1., abs(degrees)*.30))
        start_stamp = time.time()
        deadline = time.monotonic() + 3.
        quiet_since = None
        anchor = None
        stamp = start_stamp
        settled = False
        other_axes = np.arange(len(ARM)) != index
        while time.monotonic() < deadline:
            self.spin()
            ts, reference, measured, speed = self.reading
            if ts <= stamp:
                continue
            if ts-stamp > .15:
                quiet_since = None
            stamp = ts
            settled = False
            if speed > .03 or not -.05 <= time.time()-ts <= .4:
                quiet_since = None
                continue
            if quiet_since is None or np.max(abs(measured-anchor)) > math.radians(.18):
                anchor = measured.copy()
                quiet_since = ts
            settled = ts-quiet_since >= .30
            moved = math.degrees(measured[index]-initial[index])
            if settled:
                if np.max(abs(reference-target)) > ENCODER_TICK:
                    raise RuntimeError("팔 제어기의 네 관절 유지 목표가 조그 명령과 달라졌어.")
                # A holding J1 varied up to six encoder ticks during the forward trials.
                if np.max(abs(measured[other_axes]-initial[other_axes])) > 7*ENCODER_TICK:
                    raise RuntimeError("선택하지 않은 관절이 시작 위치에서 벗어났어.")
                if abs(moved-degrees) <= tolerance:
                    break
        if not settled or time.time()-stamp > .4:
            raise RuntimeError("최신 관절값으로 정지를 확인하지 못했어.")
        print(f"실측 변화 {moved:+.2f}° · 현재 {math.degrees(measured[index]):+.2f}°",flush=True)
        if abs(moved-degrees) <= tolerance:
            return
        if .18 <= moved*math.copysign(1.,degrees) < abs(degrees):
            raise ShortStep("요청보다 적게 움직였어. 추가 명령은 보내지 않았어.")
        raise RuntimeError("무이동·역방향 또는 초과 이동이 측정돼서 중단했어.")

    def step(self, joint, degrees, preview, allow_smaller=False):
        if not preview and not (self.client.wait_for_server(timeout_sec=1) and self.cancel.wait_for_service(timeout_sec=1)
                                and self.result.wait_for_service(timeout_sec=1)):
            raise RuntimeError("팔 제어기에 연결할 수 없어.")
        ref, pos = self.stationary()
        goal, selected = select_goal(joint, degrees, ref, pos, allow_smaller)
        if selected != degrees:
            print(f"요청 {degrees:+g}° → 가능한 스텝 {selected:+g}°", flush=True)
        print(f"J{joint} {LABELS[joint-1]} {selected:+g}°", flush=True)
        if preview:
            print("경로 확인. 이동 명령 0건.")
            return
        # Refresh after terminal output, which can block on an SSH connection.
        ref, pos = self.stationary()
        goal, confirmed = select_goal(joint, degrees, ref, pos, allow_smaller)
        if confirmed != selected:
            raise ValueError("관절 상태가 바뀌어 가능한 이동량이 달라졌어. 키를 다시 눌러.")
        self.execute_goal(goal)
        self.verify_step(joint, confirmed, pos, np.array(goal.trajectory.points[-1].positions))

    def execute_goal(self, goal):
        if self.unresolved_goal is not None:
            raise RuntimeError("이전 팔 명령의 종료 응답을 기다리는 중이야.")
        if not (self.client.server_is_ready() and self.cancel.service_is_ready() and self.result.service_is_ready()):
            raise RuntimeError("팔 제어기에 연결할 수 없어.")
        self.check_feedback()
        duration = goal.trajectory.points[-1].time_from_start
        seconds = duration.sec + duration.nanosec/1e9
        gid = UUID(uuid=list(uuid.uuid4().bytes))
        self.check_input()
        self.unresolved_goal = gid
        self.pending_ack = None
        try:
            ack = self.client.send_goal_async(goal, goal_uuid=gid)
            self.pending_ack = ack
            deadline = time.monotonic()+8
            while not ack.done():
                self.spin()
                self.check_feedback()
                if time.monotonic()>deadline:
                    raise RuntimeError("팔 명령 수신 시간 초과.")
            handle = ack.result()
            if not handle.accepted:
                self.unresolved_goal = None
                self.pending_ack = None
                raise RuntimeError("팔 제어기가 명령을 거절했어.")
            response = handle.get_result_async()
            deadline = time.monotonic()+seconds+8
            while not response.done():
                self.spin()
                self.check_feedback()
                if time.monotonic()>deadline:
                    raise RuntimeError("팔 응답 또는 경로 확인 실패.")
            result = response.result()
            if result.status in (GoalStatus.STATUS_SUCCEEDED,GoalStatus.STATUS_CANCELED,GoalStatus.STATUS_ABORTED):
                self.unresolved_goal = None
                self.pending_ack = None
            if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code != 0:
                raise RuntimeError(f"팔 제어 결과 {result.status}, 오류 {result.result.error_code}.")
        finally:
            if self.unresolved_goal is not None:
                self.confirm_stop(gid)

    def check_feedback(self):
        if self.reading is None:
            raise RuntimeError("최신 팔 위치를 받을 수 없어.")
        stamp, _, measured, _ = self.reading
        if not -.05 <= time.time()-stamp <= .4 or not safe_segment(measured, measured, TOOL):
            raise RuntimeError("팔 응답 또는 경로 확인 실패.")


def interactive(jog, preview):
    if not sys.stdin.isatty():
        raise ValueError("대화 모드는 터미널에서 실행해. 예: jog 2 +1")
    joint = None
    step_index = STEPS.index(DEFAULT_STEP)
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        jog.keyboard_fd = fd
        print("1 베이스 회전 · 2 어깨 · 3 팔꿈치 · 4 손목 | 키패드 + / - 이동 (기본 3°) | [ / ] 스텝 변경 | q 중단·종료",flush=True)
        while True:
            jog.check_input()
            if not select.select([fd],[],[],.1)[0]:
                continue
            key = jog.keys.read(fd)
            if key in (b"q",b"Q",b""):
                return
            if key in (b"1",b"2",b"3",b"4"):
                joint = int(key)
                print(f"선택 J{joint} {LABELS[joint-1]}",flush=True)
            elif key in (b"[",b"]"):
                step_index = min(len(STEPS)-1,max(0,step_index + (1 if key==b"]" else -1)))
                print(f"스텝 {STEPS[step_index]:g}°",flush=True)
            elif key in (b"+",b"-"):
                if joint is None:
                    print("먼저 관절 번호 1~4를 눌러.",flush=True)
                    continue
                try:
                    jog.step(joint, STEPS[step_index] if key==b"+" else -STEPS[step_index], preview, allow_smaller=True)
                except ValueError as exc:
                    print(exc,flush=True)
    finally:
        jog.keyboard_fd = None
        termios.tcsetattr(fd,termios.TCSAFLUSH,original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint",nargs="?",type=int,choices=range(1,5),help="1 베이스 회전, 2 어깨, 3 팔꿈치, 4 손목")
    parser.add_argument("degrees",nargs="?",type=float,help="상대 이동 각도 (예: +1, -2)")
    parser.add_argument("--check",action="store_true",help="현재 자세에서 경로만 검사")
    args = parser.parse_args()
    if (args.joint is None)!=(args.degrees is None):
        parser.error("예: jog 2 +1")
    if args.degrees is not None and not .25<=abs(args.degrees)<=MAX_STEP:
        parser.error("각도를 ±0.25~10°로 입력해.")
    # On PA18 the server and command modules live together. The source checkout
    # keeps the command entry point one directory above the server.
    try:
        from arm_command_server import exclusive_motion, reconcile
    except ModuleNotFoundError as exc:
        if exc.name != "arm_command_server":
            raise
        from pa18_standby_approach.arm_command_server import exclusive_motion, reconcile
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,request_stop)
    with exclusive_motion():
        rclpy.init(args=[],signal_handler_options=SignalHandlerOptions.NO)
        jog = Jog()
        try:
            if args.joint is None:
                interactive(jog,args.check)
            else:
                jog.step(args.joint,args.degrees,args.check)
        finally:
            reconcile(jog)
            jog.node.destroy_node()
            rclpy.shutdown()


if __name__=="__main__":
    try:
        main()
    except BlockingIOError:
        print("다른 팔 명령이 실행 중이야.", file=sys.stderr)
        sys.exit(75)
    except (RuntimeError,ValueError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
