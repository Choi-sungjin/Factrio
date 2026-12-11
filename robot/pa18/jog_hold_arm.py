"""Rolling, finite, single-axis trajectories for keyboard jogging."""
import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.qos import QoSCompatibility, qos_check_compatible
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from sp import MOTORS, load
from api_grasp import ARM
from jacobian_approach import safe_segment
from jog_motion import CONTROLLER, ENCODER_TICK, MAX_STEP, PEAK_ACCEL, TOOL
from st_return.planner import collision_check


RAMP = .10
MAX_SPEED = .35  # rad/s, 20 degrees/s
MAX_LEAD = math.radians(MAX_STEP)
MAX_AGE = .25
COMMAND_TOPIC = CONTROLLER + "/joint_trajectory"


def profile(start, velocity, axis, target, braking):
    """(elapsed, positions, velocities) knots with constant acceleration between knots."""
    t = 0.
    q, v = start.copy(), np.zeros(4)
    v[axis] = velocity
    knots = [(t, q, v)]
    if not braking:
        # Reverse through zero so the entire path is monotone between knots.
        if velocity * target < 0:
            target = 0.
        ramp = min(RAMP, max(.001, abs(velocity)/PEAK_ACCEL)) if target == 0. else RAMP
        next_speed = velocity + np.clip(target - velocity, -PEAK_ACCEL*ramp, PEAK_ACCEL*ramp)
        if abs(next_speed) < 1e-7:
            next_speed = 0.
        phases = [(ramp, next_speed)]
    else:
        next_speed = velocity
        phases = []
    if abs(next_speed) > 1e-7 or braking:
        phases.append((max(.01, abs(next_speed) / PEAK_ACCEL), 0.))
    for duration, speed in phases:
        t += duration
        end_v = np.zeros(4)
        end_v[axis] = speed
        q = q + .5*(v + end_v)*duration
        v = end_v
        knots.append((t, q, v))
    if t < RAMP:
        knots.append((RAMP, q, v))
    return knots


def sample(knots, elapsed):
    elapsed = max(0., elapsed)
    for left, right in zip(knots, knots[1:]):
        t0, q, v = left
        t1, _, end_v = right
        if elapsed < t1:
            dt = elapsed - t0
            speed = v + (end_v - v) * (dt / (t1 - t0))
            return q + .5*(v + speed)*dt, speed
    return knots[-1][1:]


def check_path(start, end):
    if not safe_segment(start, end, TOOL):
        raise ValueError("관절 범위 또는 카메라·바닥 간격 때문에 정지했어.")
    count = max(2, 1 + math.ceil(np.max(abs(end - start))/.006))
    if not collision_check()(np.linspace(start, end, count)):
        raise ValueError("팔과 본체의 충돌 여유가 부족해서 정지했어.")


class HoldArm:
    def __init__(self, jog, preview, speeds=None):
        self.speeds = load() if speeds is None else speeds
        # Loading meshes takes longer than a control tick on the Pi. Do it
        # when selecting the arm, before any timed command is assembled.
        collision_check()
        self.jog = jog
        self.preview = preview
        self.publisher = None if preview else jog.node.create_publisher(
            JointTrajectory, COMMAND_TOPIC, 1)
        self.knots = None
        self.braking = False
        self.sent = 0.
        self.sent_wall = 0.
        self.axis = None
        self.initial = None
        self.progress = None

    def controller_ready(self):
        node = self.jog.node
        if not self.publisher.get_subscription_count():
            return False
        offered = next((peer.qos_profile for peer in node.get_publishers_info_by_topic(COMMAND_TOPIC)
                        if peer.node_name == node.get_name() and peer.node_namespace == node.get_namespace()
                        and peer.topic_type == "trajectory_msgs/msg/JointTrajectory"), None)
        return offered is not None and any(
            peer.node_name == "arm_controller" and peer.node_namespace == "/"
            and peer.topic_type == "trajectory_msgs/msg/JointTrajectory"
            and qos_check_compatible(offered, peer.qos_profile)[0] != QoSCompatibility.ERROR
            for peer in node.get_subscriptions_info_by_topic(COMMAND_TOPIC))

    @property
    def moving(self):
        return self.knots is not None

    def feedback(self):
        self.jog.check_feedback()
        stamp, ref, actual, speed = self.jog.reading
        if not -.05 <= time.time() - stamp <= MAX_AGE:
            raise RuntimeError("팔 위치 응답이 늦어서 조그를 멈췄어.")
        return stamp, ref, actual, speed

    def send(self, knots, ref, actual, planned, wall, header_stamp):
        start, end = knots[0][1], knots[-1][1]
        if not self.preview:
            if not self.controller_ready():
                raise RuntimeError("팔 제어기와 연결되지 않았어.")
            if np.max(abs(end - actual)) > MAX_LEAD + 1e-8:
                raise ValueError("실측 위치보다 조그 목표가 너무 앞서서 정지했어.")
        # The selected axis is monotone. Check the command corridor and the
        # measured arm's offset through the complete independent braking tail.
        offset = actual - ref
        check_path(start, end)
        check_path(start + offset, end + offset)
        if not self.preview:
            check_path(actual, end)
            check_path(ref, start)
            if np.any(offset):
                check_path(actual, start + offset)
            # Checks may take longer than a control period. Never refresh the
            # lease with stale feedback or an already obsolete starting state.
            if time.time() - self.jog.reading[0] > MAX_AGE or time.monotonic() - planned >= RAMP:
                raise RuntimeError("경로 검사 중 팔 응답 시간이 초과됐어.")
            msg = JointTrajectory()
            msg.joint_names = list(ARM)
            for t, q, v in knots:
                point = JointTrajectoryPoint()
                ns = round(t*1e9)
                point.time_from_start = Duration(sec=ns//10**9, nanosec=ns%10**9)
                point.positions = q.tolist()
                point.velocities = v.tolist()
                msg.points.append(point)
            # Timestamp the sampled initial position, not the end of collision
            # checking. The controller interpolates to its actual receipt time.
            msg.header.stamp = header_stamp
            self.publisher.publish(msg)
        self.knots = knots
        self.sent = planned
        self.sent_wall = wall

    def settled(self, feedback):
        if self.preview:
            return time.monotonic() - self.sent >= self.knots[-1][0]
        stamp, ref, actual, _ = feedback
        end = self.knots[-1][1]
        quiet = self.jog.quiet_since
        return (stamp >= self.sent_wall + self.knots[-1][0] and quiet is not None
                and stamp - max(quiet, self.sent_wall) >= .15
                and np.max(abs(ref - end)) <= 2*ENCODER_TICK
                and np.max(abs(actual - end)) <= .045)

    def tick(self, joint, direction, dt):
        if joint not in range(1, 5) or direction not in (-1, 0, 1):
            raise ValueError("관절 1~4와 이동 방향 -1, 0, 1을 입력해.")
        if not self.moving and direction == 0:
            return
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("조그 갱신 시간이 올바르지 않아.")
        feedback = self.feedback()
        stamp, ref, actual, _ = feedback
        planned = time.monotonic()
        wall = time.time()
        header_stamp = None if self.preview else self.jog.node.get_clock().now().to_msg()
        if not self.moving:
            if (self.jog.quiet_since is None or stamp-self.jog.quiet_since < .15
                    or np.max(abs(ref - actual)) > .045):
                raise ValueError("팔 정지 상태와 관절 위치를 먼저 확인해.")
            self.axis = joint - 1
            self.initial = actual.copy()
            start, velocity = ref, 0.
        else:
            if self.axis != joint - 1 and direction:
                raise ValueError("이전 관절이 멈춘 뒤 관절을 바꿔.")
            if direction == 0 and self.braking:
                if self.settled(feedback):
                    self.knots = None
                elif time.monotonic() - self.sent > 2.:
                    raise RuntimeError("조그 정지 후 팔의 수렴을 확인하지 못했어.")
                return
            elapsed = planned - self.sent
            if direction and not self.braking and elapsed > self.knots[-1][0] + .12:
                raise RuntimeError("조그 갱신이 끊겨서 팔을 멈췄어.")
            start, v = sample(self.knots, elapsed)
            velocity = v[self.axis]
            other = np.arange(4) != self.axis
            if direction and not self.preview and (
                    np.max(abs(actual[other] - self.initial[other])) > 7*ENCODER_TICK
                    or np.max(abs(ref[other] - start[other])) > 2*ENCODER_TICK
                    or abs(ref[self.axis] - start[self.axis]) > MAX_SPEED*(MAX_AGE+.05)):
                raise RuntimeError("팔 실측값이 조그 경로에서 벗어났어.")
        remaining = MAX_LEAD - direction*(start[self.axis] - actual[self.axis])
        if direction and not self.preview:
            if self.progress is None or self.progress[0] != direction:
                self.progress = direction, stamp, actual[self.axis], start[self.axis]
            _, since, measured_start, commanded_start = self.progress
            if stamp - since >= 1. and direction*(start[self.axis] - commanded_start) > math.radians(2.):
                if direction*(actual[self.axis] - measured_start) < 2*ENCODER_TICK:
                    raise RuntimeError("팔 위치가 조그 명령을 따라오지 않아 정지했어.")
                self.progress = direction, stamp, actual[self.axis], start[self.axis]
        else:
            self.progress = None
        # Reserve a full ramp and stopping distance inside the measured lead.
        half_ramp = .5*PEAK_ACCEL*RAMP
        budget = max(0., remaining - .5*direction*velocity*RAMP - ENCODER_TICK)
        cap = math.sqrt(half_ramp**2 + 2*PEAK_ACCEL*budget) - half_ramp
        speed = MAX_SPEED * self.speeds[MOTORS[self.axis]] / 100
        target = direction * (speed if self.preview else min(speed, cap))
        knots = profile(start, velocity, self.axis, target, not direction)
        self.send(knots, ref, actual, planned, wall, header_stamp)
        self.braking = not direction

    def stop(self):
        if not self.moving:
            return
        try:
            self.tick(self.axis + 1, 0, 0.)
        except (ValueError, RuntimeError):
            # The previous message already commands a complete finite stop.
            # Keep that endpoint for the feedback confirmation below.
            self.braking = True
        if self.preview:
            self.knots = None
            return
        deadline = time.monotonic() + 2.
        while self.moving and time.monotonic() < deadline:
            rclpy.spin_once(self.jog.node, timeout_sec=.02)
            self.tick(self.axis + 1, 0, 0.)
        if self.moving:
            raise RuntimeError("조그를 멈췄지만 실측 정지를 확인하지 못했어.")

    def close(self):
        try:
            self.stop()
        finally:
            if self.publisher is not None:
                self.jog.node.destroy_publisher(self.publisher)
                self.publisher = None
