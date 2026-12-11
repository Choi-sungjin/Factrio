"""Straight approach for the PA18 4-DOF arm. Coordinates are in base_link, m."""
import math
import numpy as np
import api_grasp as arm

PITCH_SCALE = 0.1  # convert angular residuals to comparable linear units

def pose(q, tool):
    return np.r_[arm.fk_base(q, tool), -sum(q[1:]) * PITCH_SCALE]

def jacobian(q, tool):
    yaw, q2, q3, q4 = q
    t = np.array([arm.L1_ANG-q2, -q2-q3, -q2-q3-q4])
    l = np.array([arm.L1, arm.L2, tool])
    radii, heights = l*np.cos(t), l*np.sin(t)
    dr = np.cumsum(heights[::-1])[::-1]
    dz = -np.cumsum(radii[::-1])[::-1]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[-s*sum(radii), *(c*dr)], [c*sum(radii), *(s*dr)],
                     [0., *dz], [0., -PITCH_SCALE, -PITCH_SCALE, -PITCH_SCALE]])

# Extra clearance beyond the calibrated D435/mount keep-out, in metres.
CAMERA_MARGIN = .012


REST = np.array([-.001534, -2.058602, 1.503301, .676486])


def at_rest(q):
    return np.shape(q) == (4,) and np.max(np.abs(q-REST)) < .045


def safe_segment(first, last, tool, margin=CAMERA_MARGIN):
    """Check each link segment against a closed, expanded camera box."""
    first, last = np.asarray(first, float), np.asarray(last, float)
    if (first.shape != (4,) or last.shape != (4,) or not np.isfinite([first, last]).all()

            or not np.isfinite(tool) or tool <= 0 or not np.isfinite(margin) or margin < 0):
        return False
    # The measured parked pose lies inside the physical limits but outside the
    # IK working margin. Its entry/exit uses the existing physical joint limits.
    limits = np.asarray(arm.LIMITS)
    if np.any(np.minimum(first,last)<limits[:,0]) or np.any(np.maximum(first,last)>limits[:,1]):
        return False
    count = max(2, math.ceil(np.max(abs(last-first))/.008)+1)
    q = np.linspace(first, last, count)
    angles = np.stack((arm.L1_ANG-q[:,1], -q[:,1:3].sum(1), -q[:,1:].sum(1)), axis=1)
    lengths = [arm.L1, arm.L2, tool+.020]
    r = np.c_[np.zeros(count), np.cumsum(lengths*np.cos(angles), axis=1)]
    z = arm.SHOULDER_Z + np.c_[np.zeros(count), np.cumsum(lengths*np.sin(angles), axis=1)]
    tip_z = z[:,-1] - .020*np.sin(angles[:,-1])
    if np.any(tip_z < .028):
        return False
    links = np.stack((arm.SHOULDER_X + r*np.cos(q[:,:1]), r*np.sin(q[:,:1]), z), axis=2)
    origin, delta = links[:,:-1], np.diff(links, axis=1)
    lo, hi = np.asarray(arm.CAM_BOX).T
    parallel = np.abs(delta) < 1e-12
    divisor = np.where(parallel, 1., delta)
    t1, t2 = (lo-margin-origin)/divisor, (hi+margin-origin)/divisor
    enter = np.where(parallel, -np.inf, np.minimum(t1,t2)).max(axis=2)
    leave = np.where(parallel, np.inf, np.maximum(t1,t2)).min(axis=2)
    outside = np.any(parallel & ((origin < lo-margin) | (origin > hi+margin)), axis=2)
    return not np.any(~outside & (np.maximum(0.,enter) <= np.minimum(1.,leave)))


def line(q, target, tool):
    q=np.array(q, dtype=float)
    first=pose(q,tool)
    end=np.r_[target,first[3]]
    distance=np.linalg.norm(end-first)
    if not np.isfinite(end).all() or not 0 < distance <= .12:
        raise ValueError('invalid Cartesian segment')
    result=[]
    for desired in np.linspace(first,end,math.ceil(distance/.005)+1)[1:]:
        prev=q.copy()
        for _ in range(12):
            err=desired-pose(q,tool)
            if np.linalg.norm(err)<.00015:break
            j=jacobian(q,tool)
            dq=j.T @ np.linalg.solve(j@j.T+.001**2*np.eye(4),err)
            q+=np.clip(dq,-.035,.035)
        if (not arm.within(q) or np.linalg.norm(desired-pose(q,tool))>.00035 or
                not safe_segment(prev,q,tool)):
            raise ValueError('unreachable or obstructed Cartesian step')
        result.append(q.tolist())
    return result

def plan(start, target, tool):
    target=np.array(target,float)
    if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('invalid target')
    yaw=math.atan2(target[1],target[0]-arm.SHOULDER_X)
    if not safe_segment(start, start, tool):
        raise ValueError("start inside camera clearance or outside joint/floor limits")
    for angle in [-45,-40,-50,-35,-55,-30,-25,-20,-15]:
        pitch=math.radians(angle)
        axis=np.array([math.cos(pitch)*math.cos(yaw),math.cos(pitch)*math.sin(yaw),math.sin(pitch)])
        pre=arm.ik(*(target-.060*axis),pitch,tool)
        if pre is None:continue
        prep=[start,[start[0],*arm.READY[1:]],[yaw,*arm.READY[1:]],pre]
        if any(not safe_segment(a,b,tool) for a,b in zip(prep,prep[1:])):continue
        try:
            approach=line(pre,target,tool)
            lift=line(approach[-1],target+[0.,0.,.060],tool)
        except ValueError:continue
        return prep,approach,lift
    raise ValueError('no collision-checked straight approach and vertical return')
