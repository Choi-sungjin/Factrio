"""Ramped keyboard velocity commands for the PA18 differential drive."""

import math
import time

from sp import load
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.qos import QoSCompatibility, qos_check_compatible, qos_profile_sensor_data


class HoldDrive:
    MAX_LINEAR = 0.16  # m/s
    MAX_ANGULAR = 0.8  # rad/s
    DIRECTIONS = {"up": (1, 0), "down": (-1, 0), "left": (0, 1), "right": (0, -1)}
    WATCHDOG = 0.5

    def __init__(self, jog, preview, speeds=None):
        speeds = load() if speeds is None else speeds
        self.left = speeds["left_wheel"] / 100
        self.right = speeds["right_wheel"] / 100
        # PA18 hardware_controller_manager.yaml. Live asymmetric commands
        # require the effective separation read from the active controller.
        self.separation = .288
        self.forward = self.turn = 0.0
        self.node = jog.node
        self.preview = preview
        self.linear = self.angular = 0.0
        self.last_odom = self.last_tick = -math.inf
        self.next_check = self.next_endpoint_check = -math.inf
        self.controller_subscribed = False
        self.pending = None
        self.timeout_ok = False
        self.publisher = self.odom = self.parameters = None
        if not preview:
            self.publisher = self.node.create_publisher(TwistStamped, "/cmd_vel", 1)
            self.odom = self.node.create_subscription(
                Odometry, "/odom", self._observe_odom, qos_profile_sensor_data)
            self.parameters = self.node.create_client(
                GetParameters, "/diff_drive_controller/get_parameters")

    @property
    def moving(self):
        return bool(self.linear or self.angular)

    def _observe_odom(self, message):
        stamp = message.header.stamp
        age_ns = self.node.get_clock().now().nanoseconds - (stamp.sec * 10**9 + stamp.nanosec)
        if 0 <= age_ns < self.WATCHDOG * 10**9:
            self.last_odom = time.monotonic() - age_ns * 1e-9

    def _ready(self, now):
        if self.pending is not None and self.pending.done():
            try:
                value, *geometry = self.pending.result().values
                self.timeout_ok = (value.type == ParameterType.PARAMETER_DOUBLE
                                   and 0 < value.double_value <= self.WATCHDOG)
                if self.left != self.right:
                    separation, multiplier = geometry
                    if any(v.type != ParameterType.PARAMETER_DOUBLE for v in geometry):
                        raise ValueError("invalid wheel geometry")
                    separation = separation.double_value * multiplier.double_value
                    if not math.isfinite(separation) or separation <= 0:
                        raise ValueError("invalid wheel separation")
                    self.separation = separation
            except (RuntimeError, ValueError, AttributeError):
                self.timeout_ok = False
            self.pending = None
        if now >= self.next_check:
            if self.pending is not None:
                self.parameters.remove_pending_request(self.pending)
                self.pending = None
                self.timeout_ok = False
            if self.parameters.service_is_ready():
                names = ["cmd_vel_timeout"]
                if self.left != self.right:
                    names.extend(("wheel_separation", "wheel_separation_multiplier"))
                self.pending = self.parameters.call_async(GetParameters.Request(names=names))
            else:
                self.timeout_ok = False
            self.next_check = now + (2.0 if self.timeout_ok else 0.5)
        if now >= self.next_endpoint_check:
            endpoints = self.node.get_subscriptions_info_by_topic("/cmd_vel")
            # DDS resolves system defaults (including unlimited deadlines) on the
            # wire. Compare the two resolved profiles, not the creation arguments.
            offered = next((peer.qos_profile for peer in
                            self.node.get_publishers_info_by_topic("/cmd_vel")
                            if peer.node_name == self.node.get_name()
                            and peer.node_namespace == self.node.get_namespace()), None)
            self.controller_subscribed = offered is not None and any(
                peer.node_name == "diff_drive_controller" and peer.node_namespace == "/"
                and peer.topic_type == "geometry_msgs/msg/TwistStamped"
                and qos_check_compatible(offered, peer.qos_profile)[0]
                != QoSCompatibility.ERROR for peer in endpoints)
            self.next_endpoint_check = now + 0.20
        return (self.timeout_ok and self.controller_subscribed and now - self.last_odom < self.WATCHDOG
                and self.publisher.get_subscription_count() > 0)

    @staticmethod
    def _ramp(current, target, acceleration, braking, dt):
        if current * target < 0:
            target = 0.0
        limit = (braking if abs(target) < abs(current) else acceleration) * dt
        return current + max(-limit, min(limit, target - current))

    def _publish(self):
        if self.publisher is not None:
            msg = TwistStamped()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = "base_footprint"
            msg.twist.linear.x = self.linear
            msg.twist.angular.z = self.angular
            self.publisher.publish(msg)

    def tick(self, direction, dt):
        now = time.monotonic()
        stalled = self.moving and now - self.last_tick > 0.20
        self.last_tick = now
        if direction is not None and direction not in self.DIRECTIONS:
            self.stop()
            raise ValueError("알 수 없는 주행 방향")
        if stalled or not math.isfinite(dt) or dt <= 0 or dt > 0.20:
            self.stop()
            return
        if not self.preview and not self._ready(now):
            self.stop()
            if direction is not None:
                raise RuntimeError("주행 제어기의 연결, 정지 타이머와 /odom 수신을 확인해줘.")
            return
        was_moving = self.moving
        x, z = self.DIRECTIONS.get(direction, (0, 0))
        self.forward = self._ramp(self.forward, x * self.MAX_LINEAR, 0.40, 0.80, dt)
        self.turn = self._ramp(self.turn, z * self.MAX_ANGULAR, 2.0, 4.0, dt)
        if self.left == self.right:
            self.linear = self.forward * self.left
            self.angular = self.turn * self.left
        else:
            half_track = self.separation / 2
            left = (self.forward - self.turn * half_track) * self.left
            right = (self.forward + self.turn * half_track) * self.right
            self.linear = (right + left) / 2
            self.angular = (right - left) / self.separation
        if self.moving or was_moving:
            self._publish()

    def stop(self):
        self.forward = self.turn = 0.0
        if self.moving:
            self.linear = self.angular = 0.0
            self._publish()

    def close(self):
        try:
            self.stop()
        finally:
            if self.pending is not None:
                self.parameters.remove_pending_request(self.pending)
                self.pending = None
            if self.publisher is not None:
                self.node.destroy_publisher(self.publisher)
                self.node.destroy_subscription(self.odom)
                self.node.destroy_client(self.parameters)
                self.publisher = self.odom = self.parameters = None
