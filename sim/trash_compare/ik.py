"""OMX 팔의 순·역기구학 (차체 기준, m·rad). 색상 집기 교사(color_teacher.py)와 같은 링크 길이·식.

관절 순서: joint1(yaw), joint2(어깨), joint3(팔꿈치), joint4(손목), 그리퍼.
도구 기울기 pitch = joint2 + joint3 + joint4 (아래쪽이 +). 손끝 패드 중심은 손목에서 0.1367 m. Isaac 링크 측정과 0.5 mm 안에서 일치.
"""
import numpy as np

UPPER = (.024, .128)
FOREARM = .124
TOOL = .0817 + .055                   # 손목(joint4) → 그리퍼 링크 → 패드 중심 (URDF + 패드 오프셋)
SHOULDER = np.array([-.080, 0., .1775])  # joint2, base_footprint 기준 (URDF: base_link z .010 + link1 .091 + joint1 .017 + joint2 .0595)
# actions.py의 관절 한계(차체 2축 제외)
LOW = np.array([-.9 * np.pi, -.57 * np.pi, -.3 * np.pi, -.57 * np.pi, -.010])
HIGH = np.array([.9 * np.pi, .5 * np.pi, .44 * np.pi, .65 * np.pi, .019])


def fk(q, shoulder, tool=TOOL):
    """관절 4개 → 패드 중심 위치(차체 기준)와 도구 기울기."""
    yaw, s, e, w = q[:4]
    f, t = s + e, s + e + w
    reach = UPPER[0] * np.cos(s) + UPPER[1] * np.sin(s) + FOREARM * np.cos(f) + tool * np.cos(t)
    height = -UPPER[0] * np.sin(s) + UPPER[1] * np.cos(s) - FOREARM * np.sin(f) - tool * np.sin(t)
    return np.asarray(shoulder) + [reach * np.cos(yaw), reach * np.sin(yaw), height], t


def ik(target, pitch, shoulder):
    """패드 중심 목표(차체 기준)와 도구 기울기 → 관절 4개. 닿지 않으면 None."""
    off = np.asarray(target, float) - shoulder
    yaw = np.arctan2(off[1], off[0])
    radius = np.hypot(off[0], off[1]) - TOOL * np.cos(pitch)
    up = off[2] + TOOL * np.sin(pitch)
    upper = np.hypot(*UPPER)
    cosine = (radius ** 2 + up ** 2 - upper ** 2 - FOREARM ** 2) / (2 * upper * FOREARM)
    if not -1 <= cosine <= 1:
        return None
    elbow = -np.arccos(cosine)
    a = np.arctan2(up, radius) - np.arctan2(FOREARM * np.sin(elbow), upper + FOREARM * np.cos(elbow))
    s = np.arctan2(UPPER[1], UPPER[0]) - a
    e = -a - elbow - s
    q = np.array([yaw, s, e, pitch - s - e])
    if np.any(q < LOW[:4] - 1e-6) or np.any(q > HIGH[:4] + 1e-6):
        return None
    return q


def shoulder_from(q, pad_base):
    """측정한 관절과 패드 중심(차체 기준)으로 어깨 위치를 구한다(시작 때 한 번)."""
    p, _ = fk(q, np.zeros(3))
    return np.asarray(pad_base) - p


def gripper_for_gap(gap_m):
    """패드 안쪽 간격(m) → 그리퍼 관절값. Isaac 측정: 간격 ≈ 0.022 + 2·관절값."""
    return float(np.clip((gap_m - .022) / 2, LOW[4], HIGH[4]))
