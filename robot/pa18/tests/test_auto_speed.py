import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sp import MOTORS, arm_percent
from saved_forward import saved_path
from st_return.planner import plan_return, retime


class AutoSpeedTest(unittest.TestCase):
    def setUp(self):
        self.speeds = dict.fromkeys(MOTORS, 100)
        t = np.array([0., 1., 2.])
        q = np.zeros((3, 4))
        q[1, 1] = 1.  # Out and back, including zero net travel.
        v = np.zeros_like(q)
        a = np.zeros_like(q)
        a[1, 1] = -2.
        self.path = t, q, v, a

    def test_only_moving_axes_count(self):
        self.speeds.update(joint1=5, left_wheel=5)
        self.assertIs(retime(self.path, self.speeds), self.path)
        self.assertEqual(arm_percent(self.speeds, [False]*4), 100)

    def test_between_knot_motion_and_derivatives(self):
        t, q, v, a = self.path
        v[1, 2] = .125  # The axis moves even if all knot positions coincide.
        self.speeds.update(joint2=50, joint3=5)
        tt, qq, vv, aa = retime(self.path, self.speeds)
        np.testing.assert_allclose(tt, t*20)
        np.testing.assert_array_equal(qq, q)
        np.testing.assert_allclose(vv, v/20)
        np.testing.assert_allclose(aa, a/400)

    def test_slowdown_preserves_the_original_fold_choice(self):
        start, target = np.zeros(4), np.array([0., 1., 0., 0.])
        # The straight candidate would pass only if tested at the lower rate.
        def clearance(t, q, *args):
            return t[-1] > 5 or np.any(q[:, 2])
        with patch("st_return.planner.collision_check"), patch("st_return.planner.certify", clearance):
            original = plan_return(start, start, target, .55, 1.27, lambda: None)
            self.speeds["joint2"] = 50
            adjusted = plan_return(start, start, target, .55, 1.27, lambda: None, self.speeds)
        self.assertTrue(np.any(original[1][:, 2]))
        np.testing.assert_array_equal(original[1], adjusted[1])
        np.testing.assert_allclose(adjusted[0], original[0]*2)

    def test_recorded_forward_preserves_endpoints_and_each_axis_speed_limit(self):
        t, q, _, _ = self.path
        q[1:, 2] = [.5, 1.5]
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/"plan.npz"
            np.savez(file, q=q, t=t, goal=np.zeros(3), tool=.139)
            with patch("saved_forward.PROFILE", file):
                self.speeds.update(joint1=5, left_wheel=5)
                (default_t, default_q), _, _, rate = saved_path(self.speeds)
                self.assertEqual(rate, 100)
                np.testing.assert_array_equal(default_t, t)
                np.testing.assert_array_equal(default_q, q)
                self.speeds["joint2"] = 50
                (clock, positions), _, _, rate = saved_path(self.speeds)
        self.assertEqual(rate, 50)
        np.testing.assert_array_equal(positions[[0, -1]], q[[0, -1]])
        self.assertTrue(np.all(np.diff(clock) > 0))
        original_speed = np.max(np.abs(np.diff(q, axis=0)/np.diff(t)[:, None]), axis=0)
        speed = np.max(np.abs(np.diff(positions, axis=0)/np.diff(clock)[:, None]), axis=0)
        np.testing.assert_allclose(speed, .5*original_speed, atol=1e-8)
