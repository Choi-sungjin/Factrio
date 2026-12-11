"""Offline checks for the six-leg learner's time and stop measurements."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import train_six_leg as learner


class TraceScoring(unittest.TestCase):
    def setUp(self):
        self.start = np.zeros(4)
        self.goal = np.ones(4)
        self.direct = np.linspace(self.start, self.goal, 101)

    def score(self, path):
        return learner.score_trace(path, self.start, self.goal)

    def test_longer_move_loses_time(self):
        fast, stops, _, _ = self.score(self.direct)
        slow, _, _, _ = self.score(np.linspace(self.start, self.goal, 201))
        self.assertEqual(stops, 0)
        self.assertAlmostEqual(slow-fast, 1.)

    def test_stop_threshold_and_endpoint_dwell(self):
        for ticks, expected_count in ((14, 0), (15, 1), (23, 1)):
            with self.subTest(ticks=ticks):
                hold = np.tile(self.direct[50], (ticks, 1))
                dwell = np.tile(self.goal, (40, 1))
                path = np.concatenate([self.direct[:51], hold, self.direct[51:], dwell])
                _, count, held, _ = self.score(path)
                self.assertEqual(count, expected_count)
                self.assertAlmostEqual(held, ticks*.01*expected_count)

    def test_incomplete_and_stationary_legs_fail(self):
        for path in (self.direct[:-5], np.tile(self.goal, (20, 1))):
            with self.assertRaises(ValueError):
                self.score(path)


class PolicyExport(unittest.TestCase):
    def test_validation_failure_removes_old_export(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/"st_return").mkdir()
            (root/"st_return/routine_path.py").touch()
            policy = root/"routine_policy.json"
            policy.write_text("{}")
            args = ["train_six_leg", "--runtime", temporary, "--out", temporary]
            with patch("sys.argv", args), patch.object(learner, "ProcessPoolExecutor") as pool:
                pool.return_value.__enter__.return_value.map.return_value = [
                    {"leg": "st_dr", "accepted": False, "mean_reward": -1000.}
                ]
                with self.assertRaises(SystemExit), redirect_stdout(StringIO()):
                    learner.main()
            self.assertFalse(policy.exists())
            self.assertTrue((root/"training.json").is_file())


if __name__ == "__main__":
    unittest.main()
