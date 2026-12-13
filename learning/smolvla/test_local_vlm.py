"""No network, robot, GPU or model required."""
import json
import time
import unittest
from unittest.mock import patch

import replay
from vlm_server import PICKS, ReadyModel, validate


def decision(target="can", task="pick up the can", done=False):
    return validate(json.dumps(dict(scene="", target=target, subtask=task, done=done)),
                    PICKS.values())


class TestLocalVLM(unittest.TestCase):
    def test_waking_and_busy_do_not_queue_frames(self):
        gate = ReadyModel("unused")
        gate.loading = True
        self.assertEqual(gate.request({}, 1), (503, {"ok": False, "state": "warming"}))
        gate.loading = False
        gate.model, gate.expires = "gemma4", time.monotonic() + 25
        with gate.inference:
            self.assertEqual(gate.request({}, 1), (429, {"ok": False, "state": "busy"}))
        self.assertTrue(gate.status()["ok"])

    def test_deadline_prevents_cold_dispatch(self):
        gate = ReadyModel("unused", warm_timeout=0)
        gate._wake()
        self.assertEqual(gate.request({}, 1), (503, {"ok": False, "state": "TimeoutError"}))
        self.assertFalse(gate.inference.locked())
        with self.assertRaises(TimeoutError):
            replay.wait_for_gemma("unused", 0)

    def test_pick_mapping(self):
        for target, task in PICKS.items():
            self.assertTrue(decision(target, task)["valid"])

    def test_reject_mismatches(self):
        for args in [("carton", "pick up the can"), ("can", "unknown"),
                     ("can", "pick up the can", True), ("none", "none", 1)]:
            d = decision(*args)
            self.assertFalse(d["valid"])
            self.assertEqual(d["subtask"], "none")

    def test_none_and_done_never_invoke_policy(self):
        for done in (True, False):
            result = dict(**decision("none", "none", done), ms_infer=1)
            with patch("replay.http_json", return_value=result) as call:
                replay.replay(dict(state=[0]*5, mission="분리수거해줘", image_jpeg_b64="aW1n"), "a", "b")
                self.assertEqual(call.call_count, 1)

    def test_policy_contract(self):
        req = dict(state=[0]*5, mission="분리수거해줘", image_jpeg_b64="aW1n")
        for actions in ([[0]*5]*4, [[0]*4]*4, [[float("nan")]*5]*4, []):
            with patch("replay.http_json", side_effect=[
                    dict(**decision(), ms_infer=1), dict(actions=actions, ms_infer=1)]) as call:
                if actions == [[0]*5]*4:
                    replay.replay(req, "a", "b")
                else:
                    with self.assertRaises(ValueError):
                        replay.replay(req, "a", "b")
                self.assertEqual(call.call_args.args[1]["task"], PICKS["can"])

    def test_reject_modified_result(self):
        response = dict(decision(), subtask=PICKS["bottle"])
        with patch("replay.http_json", return_value=response) as call:
            with self.assertRaises(ValueError):
                replay.replay(dict(state=[0]*5, mission="집어", image_jpeg_b64="aW1n"), "a", "b")
            self.assertEqual(call.call_count, 1)


if __name__ == "__main__":
    unittest.main()
