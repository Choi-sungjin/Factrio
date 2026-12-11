#!/usr/bin/env python3
"""VLA adapter reject test against the running C++ vla_policy_node (test_input mode).

Publishes fixed 8-D raw actions [vx, wz, j1, j2, j3, j4, gripper, gate] on /vla/test_raw, collects the node's
/vla/action_candidate answers (env, input_source, accepted, reject_reason, command_sent) and counts every message
on the arm / gripper / base command topics during the test: a rejected (or any test_input) candidate must reach
no controller. Writes logs/vla_reject_test/<stamp>.json and exits 1 when a case or the no-command check fails.

Run it isolated from the robot (another ROS domain, localhost only), e.g.:
  export ROS_DOMAIN_ID=99 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  ros2 run factrio_policy vla_policy_node --ros-args \
    --params-file ros2_ws/src/factrio_policy/config/vla_policy.yaml -p env:=offline -p dry_run:=false &
  python3 tools/vla_reject_test.py
(dry_run:=false on purpose: test_input must still send nothing.)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import TwistStamped
from trajectory_msgs.msg import JointTrajectory

from factrio_interfaces.msg import ActionCandidate

# name, raw [vx m/s, wz rad/s, j1..j4 rad, gripper m, gate], expected accepted
CASES = [
    ("valid_look_pose", [0.0, 0.0, 0.0, -0.4, 0.3, 0.4, 0.015, 0.0], True),
    ("valid_slow_base", [0.08, -0.2, 0.0, -0.4, 0.3, 0.4, 0.015, 0.0], True),
    ("reject_gripper_29mm", [0.0, 0.0, 0.0, -0.4, 0.3, 0.4, 0.029, 0.0], False),
    ("reject_joint1_limit", [0.0, 0.0, 3.10, -0.4, 0.3, 0.4, 0.015, 0.0], False),
    ("reject_floor_strike", [0.0, 0.0, 0.0, 0.9, 0.5, 0.4, 0.015, 0.0], False),
    ("reject_base_too_fast", [0.50, 0.0, 0.0, -0.4, 0.3, 0.4, 0.015, 0.0], False),
    ("reject_turn_too_fast", [0.0, 2.5, 0.0, -0.4, 0.3, 0.4, 0.015, 0.0], False),
    ("reject_dim_mismatch", [0.0, -0.4, 0.3], False),
    ("hold_gate_absent", [0.0, 0.0, 0.0, -0.4, 0.3, 0.4, 0.015, -1.0], False),
]


class RejectTest(Node):
    def __init__(self) -> None:
        super().__init__("vla_reject_test")
        self.answers: list[ActionCandidate] = []
        self.cmd_msgs = {"/arm_controller/joint_trajectory": 0, "/gripper_controller/joint_trajectory": 0,
                         "/cmd_vel": 0}
        self.pub = self.create_publisher(Float64MultiArray, "/vla/test_raw", 10)
        self.create_subscription(ActionCandidate, "/vla/action_candidate", self.answers.append, 50)
        for topic in ("/arm_controller/joint_trajectory", "/gripper_controller/joint_trajectory"):
            self.create_subscription(JointTrajectory, topic, lambda _m, t=topic: self._count(t), 50)
        self.create_subscription(TwistStamped, "/cmd_vel", lambda _m: self._count("/cmd_vel"), 50)

    def _count(self, topic: str) -> None:
        self.cmd_msgs[topic] += 1

    def spin_for(self, s: float) -> None:
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)


def main() -> int:
    rclpy.init()
    node = RejectTest()
    deadline = time.monotonic() + 15.0
    while node.pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        node.spin_for(0.2)
    if node.pub.get_subscription_count() == 0:
        print("vla_policy_node not found on /vla/test_raw (same ROS_DOMAIN_ID?)", file=sys.stderr)
        return 2
    node.spin_for(1.0)
    results, failed = [], 0
    for name, raw, expect in CASES:
        node.answers.clear()
        node.pub.publish(Float64MultiArray(data=[float(v) for v in raw]))
        end = time.monotonic() + 3.0
        while not node.answers and time.monotonic() < end:
            node.spin_for(0.05)
        if not node.answers:
            results.append({"case": name, "raw": raw, "expect_accept": expect, "answer": None, "pass": False})
            failed += 1
            print(f"[FAIL] {name}: no /vla/action_candidate")
            continue
        a = node.answers[0]
        ok = a.accepted == expect and not a.command_sent and a.input_source == "test_input"
        failed += 0 if ok else 1
        results.append({"case": name, "raw": raw, "expect_accept": expect, "pass": ok, "answer": {
            "run_id": a.run_id, "env": a.env, "input_source": a.input_source, "accepted": a.accepted,
            "reject_reason": a.reject_reason, "command": list(a.command), "unit": a.unit,
            "command_sent": a.command_sent}})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: accepted={a.accepted} sent={a.command_sent} "
              f"src={a.input_source} env={a.env} {a.reject_reason}")
    node.spin_for(1.0)
    no_cmd = all(v == 0 for v in node.cmd_msgs.values())
    print(f"[{'PASS' if no_cmd else 'FAIL'}] command topics during the test: {node.cmd_msgs}")
    failed += 0 if no_cmd else 1
    out_dir = Path(__file__).resolve().parent.parent / "logs" / "vla_reject_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = {"stamp": stamp, "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", ""), "cases": results,
           "command_topic_msgs": node.cmd_msgs, "failed": failed}
    (out_dir / f"{stamp}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{len(CASES) - sum(not r['pass'] for r in results)}/{len(CASES)} cases pass, "
          f"log {out_dir / (stamp + '.json')}")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
