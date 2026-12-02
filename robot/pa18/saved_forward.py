"""Timing and delayed-position checks for the recorded, position-only FR trajectory."""
from collections import deque
from itertools import product
from pathlib import Path
import time

import numpy as np

from sp import arm_percent, load

PROFILE = Path(__file__).resolve().parent / "forward/plan.npz"


# The enrolled 100% FR profile uses measured axis response delays (seconds).
LAGS = np.array([.25, .57, .26, .55])
LAG_UNCERTAINTY = .032


def saved_path(speeds):
    with np.load(PROFILE) as plan:
        q, t = plan["q"], plan["t"]
        moving = np.any(q != q[0], axis=0)
        percent = arm_percent(speeds, moving)
        if percent == 100:
            return (t, q), plan["goal"], float(plan["tool"]), percent
        rate = percent / 100
        # At measured time s, axis j follows its command at s-L[j].
        # Delay the slower axes in original-profile time by (1-rate)*L[j].
        # A common shift starts the first axis immediately. The fixed 25 ms
        # elbow trim leaves extra clearance at the bend; it changes no slope.
        offsets = (1-rate)*LAGS + np.array([0., 0., .025, 0.])
        offsets -= offsets[moving].min()
        knots = []
        values = []
        for axis in range(4):
            changes = np.flatnonzero(np.diff(q[:, axis]))
            stop = int(changes[-1])+2 if changes.size else 1
            ns = np.rint((t[:stop]+offsets[axis]) * (1e9/rate)).astype(np.int64)
            knots.append(ns)
            values.append(q[:stop, axis])
        # Use the exact union of the four linear interpolants. Discard trailing
        # holds on individual axes only after their taught endpoint is reached.
        clock = np.unique(np.concatenate([[0], *[k for k, active in zip(knots, moving) if active]]))
        positions = np.column_stack([np.interp(clock, k, v) for k, v in zip(knots, values)])
        return (clock*1e-9, positions), plan["goal"], float(plan["tool"]), percent


def certified_envelope(path, measured, tool, check, poll):
    from api_grasp import L1, L1_ANG, L2, SHOULDER_X, SHOULDER_Z
    with np.load(PROFILE) as plan:
        recorded, goal = plan["xyz"], plan["goal"]
    t, q = path
    ticks = np.arange(0., t[-1] + .66, .01)[:, None]
    # Original FR calibration: measured bias at the start and the change
    # per radian of shoulder travel. Anchor the first prediction at the
    # current measured pose, then fade that initial discrepancy.
    bias0 = np.array([0., -.00153, .00153, 0.])
    bias_per_rad = np.array([.0004, .016, .0043, .0028]) / (.3884145015624361 - q[0, 1])
    recorded_norm = np.sum(recorded * recorded, axis=1)
    lags = [np.zeros(4), LAGS, *[LAGS + LAG_UNCERTAINTY*np.array(sign)
                                for sign in product((-1, 1), repeat=4)]]
    for lag in lags:
        clock = ticks - lag
        reference = np.column_stack([np.interp(clock[:, j], t, q[:, j]) for j in range(4)])
        fraction = np.clip(clock/t[-1], 0, 1)
        observed = reference + (measured-q[0])*(1-fraction)
        calibrated = observed + bias0*fraction + (reference[:, 1:2]-q[0, 1])*bias_per_rad
        branches = (reference, observed) if not np.any(lag) else (observed, calibrated)
        for branch in branches:
            # Keep Pi mesh checks shorter than the peripheral feedback timeout.
            for start in range(0, len(branch), 32):
                poll()
                batch = branch[start:start+32]
                if not check(batch):
                    raise ValueError("저장 전진 경로의 설정 속도에서 지연·충돌 여유 부족.")
                if branch is calibrated:
                    yaw, shoulder, elbow, wrist = batch.T
                    a, b, c = L1_ANG-shoulder, -shoulder-elbow, -shoulder-elbow-wrist
                    r = L1*np.cos(a) + L2*np.cos(b) + tool*np.cos(c)
                    tip = np.column_stack((SHOULDER_X+r*np.cos(yaw), r*np.sin(yaw),
                                    SHOULDER_Z+L1*np.sin(a)+L2*np.sin(b)+tool*np.sin(c)))
                    squared = np.sum(tip*tip, axis=1)[:, None] + recorded_norm - 2*(tip @ recorded.T)
                    near = np.linalg.norm(tip-goal, axis=1) < .065
                    if np.any(np.min(squared, axis=1) > np.where(near, .009, .018)**2):
                        raise ValueError("설정 속도의 지연 예측이 저장된 전진 경로 허용오차를 벗어났어.")
    # Use the original, enrolled XYZ points for every live feedback check.
    return recorded


def saved_endpoint(arm, q_target, xyz, tool, check, tolerance):
    """Verify the native FR endpoint sphere, joint tolerance and stop window."""
    from api_grasp import fk_base
    history = deque()
    last = time.time()
    end = time.monotonic() + 2.5
    while time.monotonic() < end:
        arm.spin()
        stamp, _, pos, _ = arm.reading
        if stamp <= last:
            continue
        if stamp - last > .1:
            history.clear()
        last = stamp
        if not check(pos):
            raise RuntimeError("저장 전진 끝점에서 충돌 여유 부족.")
        tip = np.asarray(fk_base(pos, tool))
        if np.max(abs(pos-q_target)) > tolerance+1e-12 or np.linalg.norm(tip-xyz) > .008:
            history.clear()
            continue
        while history and any(np.linalg.norm(tip-old) > .001 for _, old in history):
            history.popleft()
        history.append((stamp, tip))
        for ts, origin in list(history)[:-3]:
            if stamp-ts >= .15 and np.linalg.norm(tip-origin) <= .003*(stamp-ts):
                return pos
    raise RuntimeError("저장 전진 끝점의 위치와 정지를 확인하지 못했어.")


if __name__ == "__main__":
    path, _, _, percent = saved_path(load())
    print(f"대기자세 → fr 저장 경로 {percent}% · {path[0][-1]:.2f}초.")
