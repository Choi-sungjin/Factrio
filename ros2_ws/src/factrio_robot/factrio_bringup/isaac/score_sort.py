"""Offline evaluator for the fixed paper-bin scene. Never supplies poses to the robot."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np


def longest_interval(t, mask):
    start = None
    longest = 0.
    for i, ok in enumerate(mask):
        if ok:
            if start is None:
                start = i
            longest = max(longest, t[i] - t[start])
        else:
            start = None
    return float(longest)


def score(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    def col(key):
        return np.array([float(row[key]) for row in rows])
    # Begin at floor contact to exclude the spawn drop.
    bottom = col("carton_bottom")
    first = np.flatnonzero(bottom <= .001)[0]
    t, bottom = col("sim_s")[first:], bottom[first:]
    if len(t) < 2 or np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > .15:
        raise ValueError("Insufficient or discontinuous 10 Hz simulation trace")
    def coords(names):
        return np.column_stack([col(k)[first:] for k in names.split()])
    base = coords("base_x base_y")
    tip = coords("tip_x tip_y tip_z")
    carton = coords("carton_x carton_y carton_z")
    finger = col("finger_m")[first:]
    tip_error = np.linalg.norm(tip-carton, axis=1)
    # Fixed fixture. Bounding sphere is conservative for any carton orientation.
    rim_z, floor_z = .11, .012
    radius = math.sqrt(.032**2 + .028**2 + .05**2)/2
    inside = (np.abs(carton[:, :2] - [1.55, -.6]) + radius <= .098).all(axis=1)
    settled_in_bin = inside & (np.abs(bottom - floor_z) <= .002) & (col("carton_top")[first:] < rim_z)
    # Label finger-closing events by measured travel after a confirmed opening.
    closes = []
    opened = False
    for i, travel in enumerate(finger):
        if travel > .015:
            opened = True
        elif opened and travel < .008:
            closes.append(dict(sim_s=float(t[i]), tip_to_carton_mm=float(1000*tip_error[i]),
                               tip_world_m=tip[i].tolist(), carton_world_m=carton[i].tolist()))
            opened = False
    longest_lift = longest_interval(t, bottom > .010)
    outside = np.flatnonzero(~settled_in_bin)
    settled_start = outside[-1]+1 if outside.size else 0
    return dict(samples=len(t), initial_carton_m=carton[0].tolist(), final_carton_m=carton[-1].tolist(),
                initial_base_carton_xy_m=float(np.linalg.norm(base[0]-carton[0,:2])),
                minimum_base_carton_xy_m=float(np.min(np.linalg.norm(base-carton[:,:2], axis=1))),
                minimum_tip_center_distance_mm=float(1000*min(tip_error)),
                max_carton_xy_shift_mm=float(1000*np.max(np.linalg.norm(carton[:,:2]-carton[0,:2],axis=1))),
                peak_bottom_clearance_mm=float(1000*max(bottom)), lift_gt_10mm_duration_s=longest_lift,
                lift_observed=longest_lift >= .5, measured_closures=closes,
                final_carton_bin_center_xy_distance_m=float(np.linalg.norm(carton[-1,:2]-[1.55,-.6])),
                settled_in_bin_at_end=bool(settled_start < len(t) and t[-1]-t[settled_start] >= .5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(score(parser.parse_args().trace), indent=2))
