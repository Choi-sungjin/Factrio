"""Generate and certify one continuous move from recorded DR to the saved FR endpoint."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from .planner import certify, certify_speed, collision_check

ASSETS = Path(__file__).resolve().parent
# Cap speed so the middle half of DR → FR can run at constant joint velocities.
FORWARD_SPEED = .46    # rad/s
FORWARD_ACCEL = .45    # rad/s²
MAX_JERK = 1.1         # rad/s³


@lru_cache(maxsize=1)
def _native():
    library = ctypes.CDLL(str(ASSETS / "ruckig_profile.so"))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    library.forward_endpoint.argtypes = [ctypes.c_char_p, array, array, array]
    library.forward_endpoint.restype = ctypes.c_bool
    library.forward_profile.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, array]
    library.forward_profile.restype = ctypes.c_int
    return library


def forward_model():
    angles, xyz, tool = np.empty(4), np.empty(3), np.empty(1)
    if not _native().forward_endpoint(bytes(ASSETS / "plan.bin"), angles, xyz, tool):
        raise ValueError("저장된 fr 경로 파일을 검증할 수 없어.")
    return angles, xyz, float(tool[0])


def forward_target():
    return forward_model()[0]


def plan_forward(reference, measured, guard, speeds=None):
    from dr import TARGET
    from standby_motion import COMMAND_GOAL_TOL, MAX_ACCEL, MAX_SPEED

    reference = np.asarray(reference, dtype=float)
    measured = np.asarray(measured, dtype=float)
    if (reference.shape != (4,) or measured.shape != (4,) or
            not np.isfinite([reference, measured]).all()):
        raise ValueError("관절 4개의 유효한 명령값과 측정값이 필요해.")
    error = np.max(np.abs([reference-TARGET, measured-TARGET, reference-measured]))
    if error > COMMAND_GOAL_TOL + 1e-12:
        raise ValueError("dr 자세 확인 범위를 벗어났어.")
    target = forward_target()
    check = collision_check()
    if not check(np.stack([reference, measured, target])):
        raise ValueError("dr 시작 또는 fr 끝 자세의 충돌 여유가 부족해.")

    delta = target-reference
    travel = np.max(abs(delta))
    # Try the full FR envelope first. A slower profile can clear independently lagging joints.
    for scale in (1., .85, .7):
        guard()
        rows = np.empty((8, 4))
        count = _native().forward_profile(min(FORWARD_SPEED, MAX_SPEED)*scale/travel,
                                          min(FORWARD_ACCEL, MAX_ACCEL)*scale**2/travel,
                                          MAX_JERK*scale**3/travel, rows)
        if count < 2:
            raise ValueError("러킥 전진 경로 계산에 실패했어.")
        t, phase, speed, accel = rows[:count].T
        q = reference + phase[:, None]*delta
        v = speed[:, None]*delta
        a = accel[:, None]*delta
        q[-1] = target
        v[-1] = a[-1] = 0.
        # The action transmits nanosecond stamps. Certify its actual knots.
        t = np.rint(t*1e9)*1e-9
        if np.any(np.diff(t) <= 0) or not np.isfinite(rows[:count]).all():
            raise ValueError("러킥 구간의 시각 또는 관절 상태가 잘못됐어.")
        path = (t, q, v, a)
        if certify(*path, measured, check, guard):
            return certify_speed(path, speeds, measured, check, guard)
    raise ValueError("dr에서 fr까지 충돌 여유를 확보할 수 없어. 이동 명령 0건.")
