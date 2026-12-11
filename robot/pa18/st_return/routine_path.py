"""Endpoint-conditioned PA18 trajectories with a differential IK shape correction."""
from itertools import product

import numpy as np

from jacobian_approach import REST, jacobian, pose
from .planner import certify, collision_check, retime
from .ruckig_forward import FORWARD_ACCEL, FORWARD_SPEED, MAX_JERK, _native, forward_model

ROUTE = ("st", "dr", "fr", "dr", "st", "fr", "st")
LEGS = tuple(zip(ROUTE, ROUTE[1:]))
ACTION_KEYS = {"straightness", "elbow", "wrist", "rate"}


def poses():
    from dr import TARGET
    # Leave room for stationary encoder variation between wrist and base.
    # This routine-only command is 2.11 mm from the nominal standby tip.
    tick = 2*np.pi/4096
    standby = REST + tick*np.array([0, 0, -5, -1])
    return {"st": standby, "dr": TARGET.copy(), "fr": forward_model()[0]}


def jacobian_error(q, tool=None):
    """Max absolute difference against central FK derivatives (m per rad, scaled pitch)."""
    if tool is None:
        tool = forward_model()[2]
    h = 1e-6
    numeric = np.column_stack([(pose(q+step, tool)-pose(q-step, tool))/(2*h)
                               for step in h*np.eye(4)])
    return float(np.max(abs(numeric-jacobian(q, tool))))


def candidates(source, dest):
    """Finite action set: curvature of a single path and its time scale."""
    if (source, dest) not in LEGS:
        raise ValueError("지원하지 않는 루틴 구간이야.")
    if {source, dest} == {"st", "dr"}:
        shapes = ((.4, 0., -.30), (.7, 0., -.20), (.3, -.35, -.35))
        if source == "st":
            # Allow the elbow to open sooner when exiting the tight folded pose.
            shapes += ((1., .10, -.35), (.7, .25, -.35), (.3, .10, -.65))
    elif {source, dest} == {"st", "fr"}:
        shapes = ((.3, -.35, 0.), (.3, -.35, -.30), (.6, 0., -.25))
    else:
        shapes = ((.03, 0., 0.), (.15, 0., 0.), (.30, 0., 0.))
    return [dict(straightness=k, elbow=e, wrist=w, rate=r)
            for (k, e, w), r in product(shapes, (1., .9))]


def _curve_bend(start, target, tool, action):
    # Move the midpoint toward the endpoint chord in task space using damped
    # differential IK, then apply the policy's elbow/wrist clearance curvature.
    mid = (start+target)/2
    residual = (pose(start, tool)+pose(target, tool))/2-pose(mid, tool)
    j = jacobian(mid, tool)
    correction = j.T @ np.linalg.solve(j@j.T + .012**2*np.eye(4), residual)
    return action["straightness"]*correction + [0., 0., action["elbow"], action["wrist"]]


def _dynamic_bounds(t, q, v, a):
    # Quintic Bezier control points for the exact ROS interpolation. The
    # derivative curves lie in the convex hulls of their derivative controls.
    h = np.diff(t)[:, None]
    b1 = q[:-1]+h*v[:-1]/5
    b4 = q[1:]-h*v[1:]/5
    controls = np.stack((q[:-1], b1, 2*b1-q[:-1]+h*h*a[:-1]/20,
                         2*b4-q[1:]+h*h*a[1:]/20, b4, q[1:]), axis=1)
    bounds = []
    for degree in (5, 4, 3):
        controls = degree*np.diff(controls, axis=1)/h[:, None]
        bounds.append(float(np.max(abs(controls))))
    return np.array(bounds)


def _trajectory(start, target, bend, rate):
    delta = target-start
    travel = np.max(abs(delta))
    limits = np.array([FORWARD_SPEED*rate, FORWARD_ACCEL*rate**2, MAX_JERK*rate**3])
    rows = np.empty((8, 4))
    n = _native().forward_profile(*(limits/travel), rows)
    if n < 2:
        raise ValueError("루틴의 러킥 시간 보간 실패.")
    t, phase, speed, accel = rows[:n].T
    q = start + phase[:, None]*delta + (4*phase*(1-phase))[:, None]*bend
    tangent = delta + (4*(1-2*phase))[:, None]*bend
    v = tangent*speed[:, None]
    a = tangent*accel[:, None] - 8*bend*speed[:, None]**2
    q[0], q[-1] = start, target
    v[[0, -1]] = 0.
    a[[0, -1]] = 0.
    # Time scaling of the entire curve retains all switch velocities and C2
    # continuity while respecting each joint's velocity, acceleration and jerk.
    scale = max(1., np.max((_dynamic_bounds(t, q, v, a)/limits)**(1/np.arange(1., 4.))))
    # Leave rounding room before quantizing the ROS stamps to nanoseconds.
    scale *= 1.000001
    t = np.rint(t*scale*1e9)*1e-9
    if not np.all(np.diff(t) > 0):
        raise ValueError("루틴 시간 간격 오류.")
    path = t, q, v/scale, a/scale**2
    if np.any(_dynamic_bounds(*path) > limits):
        raise ValueError("전송할 보간 경로가 관절 동작 한도를 벗어났어.")
    return path


def plan_leg(source, dest, reference, measured, action, guard, speeds=None):
    """Certify one ROS goal from the fresh stationary reference to the named endpoint."""
    if (source, dest) not in LEGS:
        raise ValueError("지원하지 않는 루틴 구간이야.")
    if action not in candidates(source, dest):
        raise ValueError("루틴 정책의 곡률·속도 범위를 벗어났어.")
    ref, measured = (np.asarray(q, dtype=float) for q in (reference, measured))
    if ref.shape != (4,) or measured.shape != (4,) or not np.isfinite([ref, measured]).all():
        raise ValueError("유효한 네 관절의 실측값과 명령값이 필요해.")
    named = poses()
    origin, target = named[source], named[dest]
    if np.max(np.abs([ref-origin, measured-origin, measured-ref])) > np.deg2rad(5.)+1e-12:
        raise ValueError("루틴 출발 자세의 허용 오차를 벗어났어.")
    check = collision_check()
    if not check(np.stack((ref, measured, target))):
        raise ValueError("루틴의 출발·도착 자세에서 충돌 여유 부족.")
    guard()
    tool = forward_model()[2]
    bend = _curve_bend(ref, target, tool, action)
    if max(jacobian_error(q, tool) for q in (ref, (ref+target)/2+bend, target)) > 1e-7:
        raise ValueError("자코비안과 순기구학 미분이 일치하지 않아.")
    path = retime(_trajectory(ref, target, bend, action["rate"]), speeds)
    if not certify(*path, measured, check, guard):
        raise ValueError("지연을 포함한 루틴 경로에서 충돌 여유 부족.")
    return path
