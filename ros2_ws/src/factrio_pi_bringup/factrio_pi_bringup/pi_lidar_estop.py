#!/usr/bin/env python3
"""Pi-local zero-Wi-Fi-latency LiDAR emergency stop guard.

Runs directly on the Raspberry Pi (pa03.local) next to lidar_node and diff_drive_controller.
Monitors local /scan + /cmd_vel and immediately injects 50 Hz zero TwistStamped onto /cmd_vel
whenever an obstacle enters the forward/rear bumper corridor while driving toward it.
Pure in-place rotations and backing away from a front obstacle remain allowed.
"""
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Bool


class PiLidarEstop(Node):
    def __init__(self):
        super().__init__('pi_lidar_estop')
        be_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(LaserScan, '/scan', self._on_scan, be_qos)
        self.create_subscription(TwistStamped, '/cmd_vel', self._on_cmd_vel, be_qos)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(Bool, '/pi_estop/active', 10)

        self.last_ext_vx = 0.0
        self.last_ext_t = 0.0
        self.front_clear_m = 9.9
        self.front_hits = 0
        self.back_clear_m = 9.9
        self.back_hits = 0
        self.scan_t = 0.0
        self.active = False
        self.last_log_t = 0.0

        self.create_timer(0.02, self._tick)  # 50 Hz local safety loop
        self.get_logger().info('pi_lidar_estop started (Pi-local 50 Hz bumper corridor guard)')

    def _check_hazard(self, vx: float, now: float):
        if (now - self.scan_t) >= 1.0:
            return False, ''
        if vx > 0.015:
            margin_f = 0.05 if vx <= 0.10 else max(0.09, 0.05 + 0.65 * (vx - 0.10))
            if self.front_clear_m < margin_f and self.front_hits >= 3:
                return True, f'FRONT bumper clearance {self.front_clear_m*100:.1f}cm < {margin_f*100:.1f}cm (vx={vx:+.2f})'
        elif vx < -0.015:
            margin_b = max(0.12, 0.10 + 0.35 * abs(vx))
            if self.back_clear_m < margin_b and self.back_hits >= 3:
                return True, f'REAR bumper clearance {self.back_clear_m*100:.1f}cm < {margin_b*100:.1f}cm (vx={vx:+.2f})'
        return False, ''

    def _on_cmd_vel(self, msg: TwistStamped):
        if msg.header.frame_id == 'pi_lidar_estop':
            return
        vx = float(msg.twist.linear.x)
        now = time.monotonic()
        self.last_ext_vx = vx
        self.last_ext_t = now
        trig, _ = self._check_hazard(vx, now)
        if trig:
            stop_msg = TwistStamped()
            stop_msg.header.stamp = self.get_clock().now().to_msg()
            stop_msg.header.frame_id = 'pi_lidar_estop'
            self.cmd_pub.publish(stop_msg)

    def _on_scan(self, msg: LaserScan):
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        if ranges.size == 0:
            return
        angles = msg.angle_min + np.arange(ranges.size, dtype=np.float32) * msg.angle_increment
        valid = np.isfinite(ranges) & (ranges >= max(0.105, float(msg.range_min))) & (ranges <= float(msg.range_max))
        if not np.any(valid):
            self.front_clear_m = 9.9
            self.back_clear_m = 9.9
            self.front_hits = 0
            self.back_hits = 0
            self.scan_t = time.monotonic()
            return

        r = ranges[valid]
        a = angles[valid]
        # Base_footprint coordinates (LiDAR is at x=-0.064 m)
        xb = -0.064 + r * np.cos(a)
        yb = r * np.sin(a)

        # Exclude robot's own footprint [-0.20, +0.095] x [-0.165, +0.165]
        in_robot = (xb >= -0.20) & (xb <= 0.095) & (np.abs(yb) <= 0.165)
        xb = xb[~in_robot]
        yb = yb[~in_robot]

        # Front corridor in front of +0.095 m bumper, half-width 0.175 m
        f_mask = (xb > 0.095) & (xb < 0.60) & (np.abs(yb) <= 0.175)
        if np.any(f_mask):
            f_dists = xb[f_mask] - 0.095
            self.front_clear_m = float(np.percentile(f_dists, 10))
            self.front_hits = int(np.sum(f_dists < 0.20))
        else:
            self.front_clear_m = 9.9
            self.front_hits = 0

        # Rear corridor behind -0.20 m bumper, half-width 0.175 m
        b_mask = (xb < -0.20) & (xb > -0.60) & (np.abs(yb) <= 0.195)
        if np.any(b_mask):
            b_dists = -0.20 - xb[b_mask]
            self.back_clear_m = float(np.percentile(b_dists, 10))
            self.back_hits = int(np.sum(b_dists < 0.18))
        else:
            self.back_clear_m = 9.9
            self.back_hits = 0

        self.scan_t = time.monotonic()

    def _tick(self):
        now = time.monotonic()
        cmd_fresh = (now - self.last_ext_t) < 0.45
        scan_fresh = (now - self.scan_t) < 1.0
        vx = self.last_ext_vx if cmd_fresh else 0.0

        trigger = False
        reason = ''
        if scan_fresh and vx > 0.015:
            # Allow close slow fine-approach up to 5 cm from front bumper (vx <= 0.10 m/s),
            # while keeping full braking margin (9..16 cm) during normal/fast Nav2 travel.
            if vx <= 0.10:
                margin_f = 0.05
            else:
                margin_f = max(0.09, 0.05 + 0.65 * (vx - 0.10))
            if self.front_clear_m < margin_f and self.front_hits >= 3:
                trigger = True
                reason = f'FRONT bumper clearance {self.front_clear_m*100:.1f}cm < {margin_f*100:.1f}cm (vx={vx:+.2f})'
        elif scan_fresh and vx < -0.015:
            margin_b = max(0.12, 0.10 + 0.35 * abs(vx))
            if self.back_clear_m < margin_b and self.back_hits >= 3:
                trigger = True
                reason = f'REAR bumper clearance {self.back_clear_m*100:.1f}cm < {margin_b*100:.1f}cm (vx={vx:+.2f})'

        if trigger:
            stop_msg = TwistStamped()
            stop_msg.header.stamp = self.get_clock().now().to_msg()
            stop_msg.header.frame_id = 'pi_lidar_estop'
            self.cmd_pub.publish(stop_msg)
            if (not self.active) or (now - self.last_log_t > 1.0):
                self.get_logger().warning(f'[PI_ESTOP] BRAKING! {reason}')
                self.last_log_t = now
        elif self.active:
            self.get_logger().info('[PI_ESTOP] Cleared.')

        self.active = trigger
        self.state_pub.publish(Bool(data=bool(trigger)))


def main():
    rclpy.init()
    node = PiLidarEstop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
