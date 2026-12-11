import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sp


class SpeedSettingsTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        env = patch.dict(os.environ, {"HOME": self.home.name})
        env.start()
        self.addCleanup(env.stop)

    def test_independent_updates_and_defaults(self):
        self.assertEqual(list(sp.load().values()), [100]*6)
        sp.save({"left_wheel": 5, "joint1": 35})
        sp.save({"joint2": 85, "right_wheel": 100})
        self.assertEqual(list(sp.load().values()), [35, 85, 100, 100, 5, 100])

    def test_invalid_values_preserve_settings(self):
        sp.save({"joint1": 90})
        original = sp.settings_path().read_bytes()
        for bad in ({"other": 20}, {"joint1": True}, {"joint1": 4}, {"joint1": 101}, []):
            with self.assertRaises(ValueError):
                sp.save(bad)
            self.assertEqual(sp.settings_path().read_bytes(), original)
        sp.settings_path().write_text('{"joint1": 1000}')
        with self.assertRaises(ValueError):
            sp.load()
