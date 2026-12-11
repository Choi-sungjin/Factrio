#!/usr/bin/env python3
"""Gently park OpenManipulator-X ~5mm above mechanical rest stop [0.00, -1.98, 1.48, 0.68] before torque OFF."""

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
SAFE_HOME = [0.0, -1.40, 1.10, 0.30]
PARK_MID = [0.0, -1.72, 1.32, 0.50]
PARK_POSE = [0.0, -1.98, 1.48, 0.68]


class ParkNode(Node):
    def __init__(self):
        super().__init__("pi_arm_park")
        self.q = {}
        self.sub = self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.ac = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")

    def _on_js(self, msg):
        for name, pos in zip(msg.name, msg.position):
            self.q[name] = float(pos)

    def wait_ready(self, timeout_s=6.0):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if all(j in self.q for j in JOINTS) and self.ac.server_is_ready():
                return True
        return False


def main():
    rclpy.init()
    node = ParkNode()
    if not node.wait_ready(6.0):
        print("ABORT: missing /joint_states or /arm_controller/follow_joint_trajectory", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    start = [round(node.q[j], 4) for j in JOINTS]
    print(f"PARK START: {start}", flush=True)

    points = []
    if abs(node.q["joint1"] - SAFE_HOME[0]) > 0.15 or node.q["joint2"] > SAFE_HOME[1] + 0.15:
        points.append(
            JointTrajectoryPoint(positions=SAFE_HOME, time_from_start=Duration(sec=1, nanosec=300000000))
        )
        t_offset = 1.3
    else:
        t_offset = 0.0

    t1 = t_offset + 1.1
    t2 = t_offset + 2.4
    points.append(
        JointTrajectoryPoint(
            positions=PARK_MID,
            time_from_start=Duration(sec=int(t1), nanosec=int((t1 % 1.0) * 1e9)),
        )
    )
    points.append(
        JointTrajectoryPoint(
            positions=PARK_POSE,
            time_from_start=Duration(sec=int(t2), nanosec=int((t2 % 1.0) * 1e9)),
        )
    )

    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    goal.trajectory.points = points

    fut = node.ac.send_goal_async(goal)
    while not fut.done():
        rclpy.spin_once(node, timeout_sec=0.05)
    gh = fut.result()
    if not gh or not gh.accepted:
        print("ABORT: park trajectory goal rejected", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    rf = gh.get_result_async()
    t0 = time.time()
    while not rf.done() and time.time() - t0 < (t2 + 4.0):
        rclpy.spin_once(node, timeout_sec=0.05)

    settle_t0 = time.time()
    while time.time() - settle_t0 < 0.4:
        rclpy.spin_once(node, timeout_sec=0.05)

    res = rf.result() if rf.done() else None
    ec = res.result.error_code if res else -999
    final_q = [round(node.q[j], 4) for j in JOINTS]
    print(f"PARK result={ec} joints={final_q}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ec == 0 else 1)


if __name__ == "__main__":
    main()
