#!/usr/bin/env python3
"""ROS 2 Bag Replay Recalculation Bridge (Clause 11 Verification).

Subscribes to recorded `/vla/action_candidate` messages from `ros2 bag play` (remapped if needed),
republishes only their `raw_output` onto `/vla/replay_raw` so C++ `vla_policy_node` deterministically
recalculates `ActionAdapter` acceptance/rejection/HOLD without re-running model inference, and
compares the recalculated judgement against the original recorded run.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node

from factrio_interfaces.msg import ActionCandidate


class BagReplayVerifier(Node):
    def __init__(self) -> None:
        super().__init__("bag_replay_verifier")
        self.total = 0
        self.matched = 0
        self._pending_orig: list[bool] = []

        # Remap recorded bag topic: ros2 bag play <bag> --remap /vla/action_candidate:=/bag/action_candidate
        self.create_subscription(
            ActionCandidate, "/bag/action_candidate", self._on_recorded, 20
        )
        self.create_subscription(
            ActionCandidate, "/vla/action_candidate", self._on_recalculated, 20
        )
        self._replay_pub = self.create_publisher(ActionCandidate, "/vla/replay_raw", 20)
        self.get_logger().info(
            "Listening on /bag/action_candidate -> recalculating via C++ /vla/replay_raw"
        )

    def _on_recorded(self, msg: ActionCandidate) -> None:
        self._pending_orig.append(bool(msg.accepted))
        self._replay_pub.publish(msg)

    def _on_recalculated(self, msg: ActionCandidate) -> None:
        if msg.input_source != "recorded_raw" or not self._pending_orig:
            return
        orig_accepted = self._pending_orig.pop(0)
        self.total += 1
        same = orig_accepted == bool(msg.accepted)
        if same:
            self.matched += 1
        tag = "MATCH" if same else "MISMATCH"
        self.get_logger().info(
            f"[{tag}] #{self.total} run={msg.run_id} orig_accepted={orig_accepted} "
            f"recalc_accepted={msg.accepted} reason='{msg.reject_reason}' "
            f"({self.matched}/{self.total})"
        )


def main() -> None:
    rclpy.init()
    node = BagReplayVerifier()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
