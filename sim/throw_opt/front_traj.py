"""앞쪽 전용 던지기 궤적(v4-front). 학습·녹화·실물 tr가 같은 함수를 쓴다.

실물 안전 규칙(2026-12-08 전원 단자 사고 뒤):
  - 손끝 x >= -0.06 m, 손목 x >= -0.10 m (base_link 기준, joint1 축 x=-0.08)
  - 손목·손끝이 차체·라이다 위(x < 0.07)에 있을 때는 z >= 0.17 m
  - 지령 관절 속도 <= 4.0 rad/s (프로파일 193 상한 약 4.6)
"""
from __future__ import annotations
import math
import numpy as np

Q_HOLD = [0.0, -0.35, 0.25, 0.30]
VMAX = 4.0
TIP_X_MIN, WRIST_X_MIN = -0.06, -0.10
BODY_X_MAX, BODY_Z_MIN = 0.07, 0.17
FLOOR_Z_MIN = 0.08
PARAMS = ['q1_aim', 'q2_wind', 'q2_end', 'q3_wind', 'q3_end', 'q4_wind', 'q4_end',
          't_swing', 'whip_exp', 'whip_delay', 'rel_frac']
SPACE = {  # (하한, 상한, 시작값)
    'q2_wind': (-0.90, 0.90, 0.10),
    'q2_end': (-0.40, 1.30, 0.20),
    'q3_wind': (-1.20, 0.80, -0.10),
    'q3_end': (-1.40, 0.60, -0.50),
    'q4_wind': (-0.80, 1.80, 1.20),
    'q4_end': (-1.20, 1.40, 0.10),
    't_swing': (0.30, 1.20, 0.55),
    'whip_exp': (1.00, 1.90, 1.28),
    'whip_delay': (0.00, 0.30, 0.10),
    'rel_frac': (0.30, 0.95, 0.55),
}


def quintic(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def whip_interp(frac, whip_exp, whip_delay):
    f = min(max(frac, 0.0), 1.0)
    u_sh = math.sin(0.5 * math.pi * (f ** 0.85))
    fd = min(max((f - whip_delay) / max(0.22, 1.0 - whip_delay), 0.0), 1.0)
    return u_sh, quintic(fd ** whip_exp)


def wind_end(p):
    return [p['q1_aim'], p['q2_wind'], p['q3_wind'], p['q4_wind']], [p['q1_aim'], p['q2_end'], p['q3_end'], p['q4_end']]


def t_wind(p):
    w, _ = wind_end(p)
    return max(0.5, 1.875 * max(abs(w[j] - Q_HOLD[j]) for j in range(4)) / VMAX * 1.02)


SWING_MODE = 'whip'   # 'peak' = 모든 관절 속도가 릴리스 순간(rel_frac)에 최고, 그 뒤 감속해 q_end에서 정지


def peak_interp(frac, peak):
    """속도 모양: 0 → (sin² 가속) → frac=peak에서 최고 → (cos² 감속) → 1에서 0. 위치는 0→1."""
    f = min(max(frac, 0.0), 1.0)
    p = min(max(peak, 0.15), 0.85)
    if f <= p:
        u = f / 2 - p / (2 * math.pi) * math.sin(math.pi * f / p)
    else:
        g = f - p
        u = p / 2 + g / 2 + (1 - p) / (2 * math.pi) * math.sin(math.pi * g / (1 - p))
    return 2 * u


def swing_q(p, frac):
    w, e = wind_end(p)
    if SWING_MODE == 'peak':
        u = peak_interp(frac, p['rel_frac'])
        return [w[j] + (e[j] - w[j]) * u for j in range(4)]
    u_sh, u_d = whip_interp(frac, p['whip_exp'], p['whip_delay'])
    return [w[0] + (e[0] - w[0]) * u_sh, w[1] + (e[1] - w[1]) * u_sh,
            w[2] + (e[2] - w[2]) * u_d, w[3] + (e[3] - w[3]) * u_d]


def wind_q(p, el):
    w, _ = wind_end(p)
    u = quintic(el / t_wind(p))
    return [Q_HOLD[j] + (w[j] - Q_HOLD[j]) * u for j in range(4)]


def swing_peak_speed_per_s(p, n=400):
    """t_swing=1 s일 때의 최고 관절 속도(rad/s). 실제 속도 = 이 값 / t_swing."""
    qs = np.array([swing_q(p, i / n) for i in range(n + 1)])
    return float(np.max(np.abs(np.diff(qs, axis=0))) * n)


def fit_speed(p):
    p = dict(p)
    p['t_swing'] = max(p['t_swing'], swing_peak_speed_per_s(p) / VMAX * 1.02)
    return p


def fk(q):
    _, a, b, c = q
    def R(t, v):
        return np.array([v[0] * math.cos(t) + v[1] * math.sin(t), -v[0] * math.sin(t) + v[1] * math.cos(t)])
    p2 = np.array([-0.080, 0.1675]); p3 = p2 + R(a, (0.024, 0.128))
    p4 = p3 + R(a + b, (0.124, 0)); tip = p4 + R(a + b + c, (0.126, 0))
    return p3, p4, tip


def pose_ok(q):
    _, w, t = fk(q)
    if t[0] < TIP_X_MIN or w[0] < WRIST_X_MIN:
        return False
    for p in (w, t):
        if p[0] < BODY_X_MAX and p[1] < BODY_Z_MIN:
            return False
        if p[1] < FLOOR_Z_MIN:
            return False
    return True


LIMITS = [(-3.1415, 3.14), (-2.0755, 1.8545), (-2.0417, 1.5708), (-1.4745, 2.1813)]


def safe(p, n=60):
    w, e = wind_end(p)
    for q in (w, e):
        if any(not (lo + 0.05 <= v <= hi - 0.05) for v, (lo, hi) in zip(q, LIMITS)):
            return False
    tw = t_wind(p)
    if not all(pose_ok(wind_q(p, tw * i / n)) for i in range(n + 1)):
        return False
    return all(pose_ok(swing_q(p, i / n)) for i in range(n + 1))


# ── 키프레임 오버헤드(2026-12-09 사용자 설계: 1 뒤로 젖힘 → 2 → 3 수직 → 4 릴리스 → 5 마무리) ──
# 관절 [q2, q3, q4] rad. 손끝: 1(-0.40, 0.37) 2(-0.27, 0.49) 3(-0.10, 0.54) 4(+0.15, 0.47) 5(+0.27, 0.26)
# 12-09 오후: 손끝·손목 x>=-0.10(사용자 "-0.1m 해"). 1번은 어깨 각도는 원래대로(-1.03) 두고 팔꿈치·손목을 앞으로 접어 손끝을 앞(+0.05, 0.36)에 둔다. 3번은 어깨 1.5° 앞으로.
#   원래 1번 [-1.028,-1.550,-0.157](손끝 -0.40, 0.37)·2번 [-0.548,-1.550,-0.157]은 12-08 단자 사고 구역이라 뺐다.
KEYS = [[-1.030, 0.450, 0.300], [-0.642, -0.350, 0.117], [-0.060, -1.550, -0.157],
        [0.447, -1.247, -0.188], [0.662, -0.762, 0.138]]
KEY_X_MIN = -0.10   # 키프레임 모드: 손끝·손목 모두 x>=-0.10 (높이와 상관없이. 12-08 사고는 높이 0.46 m에서 났다)
BACK_Z_MIN = 9.9    # (예전 높이 예외 없앰)


def _key_pts(p):
    k = [list(x) for x in KEYS]
    k[0] = [p['q2_wind'], p['q3_wind'], p['q4_wind']]
    k[3] = [k[3][0] + p.get('d2_rel', 0.0), k[3][1] + p.get('d3_rel', 0.0), k[3][2] + p.get('d4_rel', 0.0)]
    k[4] = [p['q2_end'], p['q3_end'], p['q4_end']]
    return np.array(k)


def key_rel_s(p):
    """경로 길이 기준 4번(릴리스) 위치 0~1."""
    k = _key_pts(p)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]
    return float(d[3] / d[-1])


def _key_path(p, s):
    """경로 길이 s(0~1)에서 Catmull-Rom 보간 관절값."""
    k = _key_pts(p)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]
    d = d / d[-1]
    s = min(max(s, 0.0), 1.0)
    i = min(int(np.searchsorted(d, s, side='right')) - 1, 3)
    t = (s - d[i]) / max(1e-9, d[i + 1] - d[i])
    P0 = k[i - 1] if i > 0 else 2 * k[0] - k[1]
    P3 = k[i + 2] if i + 2 < 5 else 2 * k[4] - k[3]
    P1, P2 = k[i], k[i + 1]
    m1 = (P2 - P0) / 2 * (d[i + 1] - d[i]) / max(1e-9, ((d[i + 1] - d[i - 1]) if i > 0 else 2 * (d[i + 1] - d[i])) / 2)
    m2 = (P3 - P1) / 2 * (d[i + 1] - d[i]) / max(1e-9, ((d[i + 2] - d[i]) if i + 2 < 5 else 2 * (d[i + 1] - d[i])) / 2)
    h00, h10, h01, h11 = 2*t**3 - 3*t**2 + 1, t**3 - 2*t**2 + t, -2*t**3 + 3*t**2, t**3 - t**2
    return h00 * P1 + h10 * m1 + h01 * P2 + h11 * m2


_orig_swing_q, _orig_t_wind, _orig_wind_q, _orig_pose_ok = swing_q, t_wind, wind_q, pose_ok


def swing_q(p, frac):  # noqa: F811
    if SWING_MODE != 'key':
        return _orig_swing_q(p, frac)
    q = _key_path(p, peak_interp(frac, p['rel_frac']))
    return [p['q1_aim'], float(q[0]), float(q[1]), float(q[2])]


def _wind_legs(p):
    mid = [p['q1_aim']] + list(KEYS[2])
    w, _ = wind_end(p)
    leg = lambda a, b: max(0.6, 1.875 * max(abs(b[j] - a[j]) for j in range(4)) / VMAX * 1.02)
    return mid, w, leg(Q_HOLD, mid), leg(mid, w)


def t_wind(p):  # noqa: F811
    if SWING_MODE != 'key':
        return _orig_t_wind(p)
    _, _, t1, t2 = _wind_legs(p)
    return t1 + t2


def wind_q(p, el):  # noqa: F811
    """키프레임 모드: 들기 → 3번(수직) → 1번(뒤로 젖힘)으로 올린다(낮게 뒤로 가지 않게)."""
    if SWING_MODE != 'key':
        return _orig_wind_q(p, el)
    mid, w, t1, t2 = _wind_legs(p)
    if el <= t1:
        u = quintic(el / t1); a, b = Q_HOLD, mid
    else:
        u = quintic((el - t1) / t2); a, b = mid, w
    return [a[j] + (b[j] - a[j]) * u for j in range(4)]


def pose_ok(q):  # noqa: F811
    if SWING_MODE != 'key':
        return _orig_pose_ok(q)
    _, w, t = fk(q)
    if t[0] < KEY_X_MIN or w[0] < KEY_X_MIN:
        return False
    for pt in (w, t):
        if pt[0] < BODY_X_MAX and pt[1] < BODY_Z_MIN:
            return False
        if pt[1] < FLOOR_Z_MIN:
            return False
    return True


KEY_SPACE = {  # (하한, 상한, 시작값)
    'q2_wind': (KEYS[0][0] - 0.001, KEYS[0][0] + 0.001, KEYS[0][0]),
    'q3_wind': (KEYS[0][1] - 0.001, KEYS[0][1] + 0.001, KEYS[0][1]),
    'q4_wind': (KEYS[0][2] - 0.001, KEYS[0][2] + 0.001, KEYS[0][2]),
    'd2_rel': (-0.20, 0.20, 0.0), 'd3_rel': (-0.20, 0.20, 0.0), 'd4_rel': (-0.30, 0.30, 0.0),
    'q2_end': (KEYS[4][0] - 0.20, KEYS[4][0] + 0.20, KEYS[4][0]),
    'q3_end': (KEYS[4][1] - 0.25, KEYS[4][1] + 0.25, KEYS[4][1]),
    'q4_end': (KEYS[4][2] - 0.30, KEYS[4][2] + 0.30, KEYS[4][2]),
    't_swing': (0.30, 1.50, 0.60),
    'rel_frac': (0.65, 0.92, 0.82),
    'whip_exp': (1.0, 1.0001, 1.0), 'whip_delay': (0.0, 0.0001, 0.0),
}
