"""Plan one checked fold from a stationary arm reference to REST."""
import ctypes
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

from sp import arm_percent


@lru_cache(maxsize=1)
def collision_check():
    assets = Path(__file__).resolve().parent
    native = ctypes.CDLL(str(assets / "check.so"))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    native.start_scene.argtypes = [ctypes.c_char_p]
    native.add_mesh.argtypes = [ctypes.c_int, array, ctypes.c_int]
    native.safe_samples.argtypes = [array, ctypes.c_int]
    scene = assets / "plan.bin"
    if not native.start_scene(bytes(scene)):
        raise RuntimeError("st 충돌 모델을 열 수 없어.")
    with np.load(assets / "meshes.npz") as models:
        for i, part in enumerate(("wrist", "base", "upper")):
            triangles = np.ascontiguousarray(models[part])
            if not native.add_mesh(i, triangles, len(triangles)):
                raise RuntimeError("st 링크 모델 초기화 실패.")
    def check(q):
        q = np.ascontiguousarray(q, dtype=np.float64).reshape(-1, 4)
        return bool(len(q) and np.isfinite(q).all() and native.safe_samples(q, len(q)))
    return check


def peak(poly):
    roots = poly.deriv().roots()
    interior = roots.real[(abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < 1)]
    return np.max(abs(poly(np.r_[0., interior, 1.])))


def trajectory(start, end, bend, speed, accel):
    # One continuous path q(s). All four axes start and end at rest.
    phase = Polynomial([0., 0., 0., 10., -15., 6.])
    arc = 4 * phase * (1 - phase)
    polynomials = [q + delta * phase + offset * arc
                   for q, delta, offset in zip(start, end-start, bend)]
    duration = max(.2, max(peak(p.deriv()) for p in polynomials) / speed,
                   np.sqrt(max(peak(p.deriv(2)) for p in polynomials) / accel))
    t = np.linspace(0., duration, int(np.ceil(duration / .04)) + 1)
    u = t / duration
    states = [np.column_stack([p.deriv(k)(u) for p in polynomials]) / duration**k
              for k in (0, 1, 2)]
    q, v, a = states
    q[0], q[-1] = start, end
    v[[0,-1]], a[[0,-1]] = 0., 0.
    return t, q, v, a


def predicted_paths(t, q, v, a, measured):
    # Evaluate the same piecewise quintic sent to ROS, including the joints'
    # independently delayed feedback and continuity from the measured start.
    h = np.diff(t)[:, None]
    c0, c1, c2 = q[:-1], v[:-1]*h, a[:-1]*h*h/2
    dq = q[1:] - c0 - c1 - c2
    dv = v[1:]*h - c1 - 2*c2
    da = a[1:]*h*h - 2*c2
    c3, c4, c5 = 10*dq-4*dv+da/2, -15*dq+7*dv-da, 6*dq-3*dv+da/2
    def sample(times):
        u = np.clip(times, 0., t[-1])
        i = np.clip(np.searchsorted(t, u, side="right")-1, 0, len(t)-2)
        j = np.arange(4)
        x = (u-t[i])/(t[i+1]-t[i])
        return (((((c5[i,j]*x+c4[i,j])*x+c3[i,j])*x+c2[i,j])*x+c1[i,j])*x+c0[i,j])
    ticks = np.arange(0, t[-1]+.66, .01)[:, None]
    lags = [[0.]*4, [.25,.57,.26,.55]]
    lags.extend(product((.218,.282),(.538,.602),(.228,.292),(.518,.582)))
    for lag in lags:
        clock = ticks - lag
        u = np.clip(clock/t[-1], 0., 1.)
        expected = sample(clock)
        offset = (measured-q[0]) * (1-u)
        paths = (expected, expected+offset) if not any(lag) and np.any(offset) else (expected+offset,)
        yield from paths


def certify(t, q, v, a, measured, check, guard):
    for path in predicted_paths(t, q, v, a, measured):
        # Test folded end first, discard duplicate end holds, and poll cancellation.
        indices = np.r_[True, np.any(np.diff(path,axis=0) != 0,axis=1)]
        unique = path[indices][::-1]
        for first in range(0, len(unique), 16):
            guard()
            if not check(unique[first:first+16]):
                return False
    return True


def retime(path, speeds):
    t, q, v, a = path
    moving = np.any((q != q[0]) | (v != 0.) | (a != 0.), axis=0)
    percent = arm_percent(speeds, moving)
    if percent == 100:
        return path
    rate = percent / 100.
    return np.rint(t/rate*1e9)*1e-9, q, v*rate, a*rate**2


def certify_speed(path, speeds, measured, check, guard):
    """Retime an already selected/certified path, preserving the original shape."""
    adjusted = retime(path, speeds)
    if adjusted is not path and not certify(*adjusted, measured, check, guard):
        raise ValueError("설정 속도에서 기존 경로의 충돌 여유가 부족해. 이동 명령 0건.")
    return adjusted


def plan_return(start, measured, end, speed, accel, guard, speeds=None):
    check = collision_check()
    bends = [(0.,0.)]
    if abs(start[1]-end[1]) > .15:
        # Shape the clearance with the elbow and wrist while the shoulder continues folding.
        bends.extend([(-.40,-.45),(-.35,0.)])
    for elbow, wrist in bends:
        path = trajectory(start, end, np.array([0.,0.,elbow,wrist]), speed, accel)
        if certify(*path, measured, check, guard):
            return certify_speed(path, speeds, measured, check, guard)
    raise ValueError("현재 자세에서 대기자세까지 충돌 여유를 확보할 수 없어. 이동 명령 0건.")
