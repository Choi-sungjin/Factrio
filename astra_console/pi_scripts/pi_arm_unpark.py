#!/usr/bin/env python3
"""Gently unpark OpenManipulator-X from power-off rest stop to HOME pose [0.00, -1.40, 1.10, 0.30]."""

import sys
import time
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

JOINTS = ["joint1", "joint2", "joint3", "joint4"]
MID_POSE = [0.0, -1.65, 1.25, 0.45]
HOME_POSE = [0.0, -1.40, 1.10, 0.30]


class UnparkNode(Node):
    def __init__(self):
        super().__init__("pi_arm_unpark")
        self.q = {}
        self.sub = self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.ac = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")

    def _on_js(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.q[name] = float(pos)

    def wait_ready(self, timeout_s=8.0):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if all(j in self.q for j in JOINTS) and self.ac.server_is_ready():
                return True
        return False


def main():
    rclpy.init()
    node = UnparkNode()
    if not node.wait_ready(10.0):
        print("ABORT: missing /joint_states or /arm_controller/follow_joint_trajectory", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    start = [round(node.q[j], 4) for j in JOINTS]
    print(f"UNPARK START: {start}", flush=True)

    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    goal.trajectory.points = [
        JointTrajectoryPoint(positions=MID_POSE, time_from_start=Duration(sec=0, nanosec=900000000)),
        JointTrajectoryPoint(positions=HOME_POSE, time_from_start=Duration(sec=1, nanosec=800000000)),
    ]
    fut = node.ac.send_goal_async(goal)
    while not fut.done():
        rclpy.spin_once(node, timeout_sec=0.05)
    gh = fut.result()
    if not gh or not gh.accepted:
        print("ABORT: unpark trajectory goal rejected", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    rf = gh.get_result_async()
    t0 = time.time()
    while not rf.done() and time.time() - t0 < 8.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    for _ in range(8):
        rclpy.spin_once(node, timeout_sec=0.05)

    res = rf.result() if rf.done() else None
    ec = res.result.error_code if res else -999
    final_q = [round(node.q[j], 4) for j in JOINTS]
    print(f"UNPARK result={ec} joints={final_q}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ec == 0 else 1)


if __name__ == "__main__":
    main()
