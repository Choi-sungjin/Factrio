"""On PA18 install beside api_grasp.py. Default is a live, motion-free plan."""
import argparse
from contextlib import contextmanager
import math
import signal

import cv2
import numpy as np
import api_grasp as arm

TOOL = 0.105
BACK = 0.06
TARGET = "Canola Hand cream 로션 튜브 몸통. 로봇 손가락이나 다른 물건은 제외."


def locate(robot):
    img, depth, info = robot.snapshot()
    h, w = depth.shape
    if img.shape[:2] != (h, w) or (info.height, info.width) != (h, w):
        raise ValueError("RGB와 깊이 영상 크기 불일치")
    ok, jpg = cv2.imencode(".jpg", img)
    if not ok:
        raise ValueError("영상 인코딩 실패")
    answer, *_ = arm.ask_api(jpg.tobytes(), TARGET, w, h)
    if not answer["found"]:
        raise ValueError("로션팩 미검출")
    x, y = answer["x"], answer["y"]
    left, top, right, bottom = answer["box"]
    if not (0 <= left <= x-3 < x+3 <= right < w and 0 <= top <= y-3 < y+3 <= bottom < h):
        raise ValueError("인식 좌표 범위 오류")
    patch = depth[y-3:y+4, x-3:x+4]
    samples = patch[patch > 0]
    if len(samples) < 25 or np.ptp(np.percentile(samples, [10, 90])) > 12:
        raise ValueError("잡는 지점의 깊이가 불확실함")
    z = float(np.median(samples)) / 1000 + 0.012
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    rotation, offset = robot.lookup(info.header.frame_id)
    return rotation @ np.array([(x-cx)*z/fx, (y-cy)*z/fy, z]) + offset


def make_path(start, point):
    if not np.isfinite(point).all() or point[2] < 0.012:
        raise ValueError("잡는 좌표 오류")
    plan = arm.plan_grasp(point, TOOL, BACK)
    if plan is None:
        raise ValueError("현재 위치에서 팔만으로 접근·들기 불가")
    approach = plan["approach"]
    via = [approach[0][0], *arm.READY[1:]]
    path = [start, [start[0], *arm.READY[1:]], via, *approach, plan["lift"]]
    for a, b in zip(path, path[1:]):
        for q in np.linspace(a, b, 51):
            if arm.hits_camera(q, TOOL):
                raise ValueError("경로가 카메라 공간을 통과함")
    return path


def check(ok, step):
    if not ok:
        raise RuntimeError(f"{step} 실패, 후속 명령 중단")


@contextmanager
def arm_stop_signals(jog):
    # Keep the ROS context alive until the controller acknowledges an interrupted movement.
    import rclpy.signals as ros_signals

    old_ros = ros_signals.get_current_signal_handlers_options()
    ros_signals.uninstall_signal_handlers()
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {sig: signal.signal(sig, jog.request_stop) for sig in signals}
    previous_stop = jog.stop_requested
    jog.stop_requested = False
    try:
        yield
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)
        jog.stop_requested = previous_stop
        ros_signals.install_signal_handlers(old_ros)


def cycle(robot, path):
    import jog_motion
    from arm_command_server import exclusive_motion, reconcile
    from standby_motion import hold_state, move_to

    with exclusive_motion(), arm_stop_signals(jog_motion):
        check_arm_path(path)
        arm_motion = jog_motion.Jog()
        try:
            _, pos = hold_state(arm_motion)
            check(np.max(abs(pos-np.asarray(path[0]))) < .045, "팔 시작 자세 확인")
            run_cycle(robot, path, lambda q: move_to(arm_motion, q), jog_motion.check_stop)
        finally:
            try:
                reconcile(arm_motion)
            finally:
                arm_motion.node.destroy_node()


def check_arm_path(path):
    from standby_motion import checked_segment

    for start, end in zip(path, path[1:]):
        checked_segment(start, end)


def run_cycle(robot, path, move, check_stop):
    def opening():
        check_stop()
        robot.state.pop("gripper_left_joint", None)
        robot.spin(0.25)
        return robot.state.get("gripper_left_joint", math.nan)

    def release():
        check_stop()
        check(robot.gripper(arm.GRIP_OPEN), "그리퍼 열기")
        check(abs(opening()-arm.GRIP_OPEN) < 0.003, "그리퍼 열림 확인")

    def contact(verify_image=True):
        readings = [opening() for _ in range(4)]
        stable = (all(arm.GRIP_CLOSE + 0.003 < g < arm.GRIP_OPEN - 0.001 for g in readings)
                  and max(readings) - min(readings) < 0.0006)
        if not stable:
            return False
        if not verify_image:
            return True
        img, _, _ = robot.snapshot()
        ok, jpg = cv2.imencode(".jpg", img)
        if not ok:
            return False
        query = ("Count the Canola lotion tube as found ONLY if the two gripper fingers "
                 "are clearly visible closing on opposite sides of that tube. If occluded, "
                 "empty, or ambiguous return found=false.")
        answer, *_ = arm.ask_api(jpg.tobytes(), query, img.shape[1], img.shape[0])
        return answer["found"] is True

    release()
    for q in path[1:-1]:
        move(q)
    check_stop()
    check(robot.gripper(arm.GRIP_CLOSE), "그리퍼 닫기")
    held = contact()
    if held:
        move(path[-1])
        held = contact(verify_image=False)
        move(path[-2])
    release()
    for q in reversed(path[:-2]):
        move(q)
    check(held, "파지 유지 확인")
    print("들기·내리기·시작 자세 복귀 명령 및 관절 피드백 확인")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    robot = arm.Robot()
    try:
        start = robot.joints()
        point = locate(robot)
        print("잡는 점(base_link, m)", np.round(point, 3), flush=True)
        path = make_path(start, point)
        if args.execute:
            fresh = locate(robot)
            if np.linalg.norm(fresh - point) > 0.012:
                raise ValueError("두 관측의 위치가 달라 중단")
            path = make_path(start, fresh)
            cycle(robot, path)
        else:
            check_arm_path(path)
            print("경로 계산 통과", len(path), "개 자세")
    finally:
        robot.node.destroy_node()
        robot.rclpy.shutdown()


if __name__ == "__main__":
    main()
