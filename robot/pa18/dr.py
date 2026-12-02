"""Return the PA18 arm to the joint positions recorded for dr."""
import argparse
from contextlib import nullcontext
import signal
import sys

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions

from arm_command_server import exclusive_motion, reconcile
from jog_motion import Jog, request_stop
from sp import load
from standby_motion import COMMAND_GOAL_TOL, checked_segment, hold_state, move_to, segment_goal

# /joint_states stamp 1796112468.276733615, joint1 through joint4, radians.
TARGET = np.array([0.0, -0.5246214294568893, 0.023009711818284616, 1.2762720155208536])


def recall(arm, check_only):
    speeds = load()
    reference, measured = hold_state(arm, goal_tol=COMMAND_GOAL_TOL, resume_target=TARGET)
    checked_segment(measured, TARGET)
    checked_segment(reference, TARGET)
    if max(np.max(abs(pose - TARGET)) for pose in (measured, reference)) <= COMMAND_GOAL_TOL + 1e-12:
        print("이미 dr 자세야.")
        return
    if check_only:
        _, seconds = segment_goal(reference, TARGET, speeds)
        print(f"dr 경로 {seconds:.2f}초 확인. 팔 이동 명령 0건.")
        return
    _, measured = move_to(arm, TARGET, (reference, measured), goal_tol=COMMAND_GOAL_TOL, speeds=speeds)
    print(f"dr 도착. 최대 관절 오차 {np.degrees(np.max(abs(measured - TARGET))):.2f}°.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="이동 없이 현재 경로 검사")
    args = parser.parse_args()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)
    with nullcontext() if args.check else exclusive_motion():
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        arm = Jog()
        try:
            recall(arm, args.check)
        finally:
            reconcile(arm)
            arm.node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except BlockingIOError:
        sys.exit("다른 팔 명령이 실행 중이야. jog를 쓰고 있다면 q로 끝낸 뒤 dr를 입력해.")
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
