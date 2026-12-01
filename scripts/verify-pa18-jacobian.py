"""Compare the runtime Jacobian with central differences of an exported PA18 URDF."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def verify(urdf, runtime):
    sys.path.insert(0, str(runtime.resolve()))
    from jacobian_approach import PITCH_SCALE, jacobian, pose
    from st_return.ruckig_forward import forward_model
    from st_return.routine_path import poses

    tree = ET.parse(urdf)
    names = ("base_fixed", "joint1", "joint2", "joint3", "joint4", "end_effector_joint")
    chain = []
    parent = "base_link"
    for name in names:
        joint = tree.find(f"joint[@name='{name}']")
        if joint is None or joint.find("parent").get("link") != parent:
            raise ValueError(f"unexpected kinematic chain at {name}")
        parent = joint.find("child").get("link")
        origin = joint.find("origin")
        frame = np.eye(4)
        frame[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        frame[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        axis = joint.find("axis")
        chain.append((frame, None if joint.get("type") == "fixed" else np.fromstring(axis.get("xyz"), sep=" ")))
    # The task's working point is 13 mm past end_effector_link along its x axis.
    extension = np.array([.013, 0., 0., 1.])
    def transform(q):
        matrix = np.eye(4)
        angles = iter(q)
        for frame, axis in chain:
            matrix = matrix @ frame
            if axis is not None:
                matrix[:3, :3] = matrix[:3, :3] @ Rotation.from_rotvec(axis*next(angles)).as_matrix()
        return (matrix @ extension)[:3], matrix[:3, :3]

    tool = forward_model()[2]
    rng = np.random.default_rng(218)
    samples = list(poses().values()) + [np.zeros(4)] + list(rng.uniform(
        [-.08,-2.07,-.2,-.8], [.05,.3,1.55,1.3], size=(128,4)))
    errors = []
    step = 1e-6
    for q in samples:
        xyz, _ = transform(q)
        numeric = []
        pitch_axis = np.array([-np.sin(q[0]), np.cos(q[0]), 0.])
        for dq in np.eye(4)*step:
            xp, rp = transform(q+dq)
            xm, rm = transform(q-dq)
            angular = Rotation.from_matrix(rp @ rm.T).as_rotvec() / (2*step)
            numeric.append(np.r_[(xp-xm)/(2*step), -PITCH_SCALE*np.dot(angular,pitch_axis)])
        errors.append([np.max(abs(pose(q,tool)[:3]-xyz)), np.max(abs(jacobian(q,tool)-np.array(numeric).T))])
    fk_error, j_error = np.max(errors, axis=0)
    print(f"samples={len(samples)} fk_max_m={fk_error:.3g} jacobian_max_abs={j_error:.3g}")
    return fk_error < 1e-8 and j_error < 1e-7


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--runtime", type=Path, required=True, help="built PA18 runtime")
    args = parser.parse_args()
    sys.exit(0 if verify(args.urdf,args.runtime) else 1)
