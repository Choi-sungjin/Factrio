#!/usr/bin/env python3
"""Wi-Fi-safe Foxglove visualization helper for Factrio (runs on the PC only).

Why this node exists:
1. On the real robot, raw RealSense topics (/camera/*) MUST NOT cross Wi-Fi, and /pi_cam/*
   MUST NOT be subscribed continuously (subscribing turns the RPi front camera on).
   Instead, the robot sends compressed /rgbd/frame (factrio_interfaces/msg/RgbdFrame, 5 Hz).
   Foxglove's Image / 3D panels require standard sensor_msgs topics, so this node unpacks
   /rgbd/frame locally on the PC (over FastDDS SHM) into:
     - /viz/rgbd/color/compressed        (sensor_msgs/msg/CompressedImage, zero re-encoding)
     - /viz/rgbd/depth_color/compressed  (sensor_msgs/msg/CompressedImage, Turbo colormap + center mm)
     - /viz/rgbd/depth/image_raw         (sensor_msgs/msg/Image, 16UC1 mm, decoded only if subscribed)
     - /viz/rgbd/camera_info             (sensor_msgs/msg/CameraInfo, for 3D camera frustum)
   Demand-driven: subscribes to /rgbd/frame ONLY while at least one /viz/rgbd/* topic has a
   Foxglove subscriber, and unsubscribes 2 s after panels close -> 0 Wi-Fi bytes when idle.
2. Converts /mission/bin_marks (TrashTargets) -> /viz/bin_markers (MarkerArray: 3D colored boxes
   + CAN/PET/PAPER labels in the map frame).
3. Accumulates /amcl_pose -> /viz/robot_trail (nav_msgs/msg/Path) to compare actual trajectory
   against Nav2's planned /plan (resets automatically on /mission/events START).
4. Publishes /robot_description from factrio_description xacro ONLY if no other node (e.g. during
   `ros2 bag play`) is publishing /robot_description, so the 3D robot + arm model always renders.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path as FsPath
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from factrio_interfaces.msg import RgbdFrame, RunEvent, TrashTargets
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Path as NavPath
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray
import xacro


BIN_STYLE: dict[int, tuple[str, tuple[float, float, float]]] = {
    30: ("CAN (#30)", (0.15, 0.68, 1.00)),
    31: ("PET (#31)", (0.20, 0.88, 0.45)),
    32: ("PAPER (#32)", (1.00, 0.65, 0.15)),
}


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


class FoxgloveVizRelay(Node):
    def __init__(self, max_fps: float = 5.0, depth_min_m: float = 0.12, depth_max_m: float = 1.40) -> None:
        super().__init__("foxglove_viz_relay")
        self.declare_parameter("max_fps", max_fps)
        self.declare_parameter("depth_min_m", depth_min_m)
        self.declare_parameter("depth_max_m", depth_max_m)
        self.declare_parameter("idle_unsub_s", 2.0)
        self.declare_parameter("publish_urdf_fallback", True)

        self._max_fps = float(self.get_parameter("max_fps").value)
        self._depth_min_mm = float(self.get_parameter("depth_min_m").value) * 1000.0
        self._depth_max_mm = float(self.get_parameter("depth_max_m").value) * 1000.0
        self._idle_unsub_s = float(self.get_parameter("idle_unsub_s").value)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # 1. Wrist RGB-D visualization publishers (demand-driven subscription to /rgbd/frame)
        self._color_pub = self.create_publisher(CompressedImage, "/viz/rgbd/color/compressed", sensor_qos)
        self._depth_color_pub = self.create_publisher(
            CompressedImage, "/viz/rgbd/depth_color/compressed", sensor_qos
        )
        self._depth_raw_pub = self.create_publisher(Image, "/viz/rgbd/depth/image_raw", sensor_qos)
        self._info_pub = self.create_publisher(CameraInfo, "/viz/rgbd/camera_info", sensor_qos)

        self._steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._frame_sub = None
        self._last_viz_sub_time = 0.0
        self._last_frame_pub_time = 0.0
        self._watch_timer = self.create_timer(
            0.5, self._manage_rgbd_subscription, clock=self._steady_clock
        )

        # 2. 3D Bin Markers (/mission/bin_marks -> /viz/bin_markers)
        self._bin_markers_pub = self.create_publisher(MarkerArray, "/viz/bin_markers", latched_qos)
        self._bin_sub = self.create_subscription(
            TrashTargets, "/mission/bin_marks", self._on_bin_marks, latched_qos
        )

        # 3. Driven Trajectory Trail (/amcl_pose -> /viz/robot_trail)
        self._trail_pub = self.create_publisher(NavPath, "/viz/robot_trail", 10)
        self._trail = NavPath()
        self._trail.header.frame_id = "map"
        self._amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl_pose, 10
        )
        self._event_sub = self.create_subscription(
            RunEvent, "/mission/events", self._on_mission_event, 20
        )

        # 4. Fallback /robot_description for bag playback when robot_state_publisher isn't running
        self._urdf_pub = None
        self._urdf_published = False
        if bool(self.get_parameter("publish_urdf_fallback").value):
            self._urdf_timer = self.create_timer(
                2.0, self._check_urdf_fallback, clock=self._steady_clock
            )

        # 5. Anchor /tf QoS to VOLATILE from t=0 so foxglove_bridge never locks onto diff_drive_controller's
        # TRANSIENT_LOCAL /tf before discovering AMCL ("Incompatible subscriber QoS settings for topic /tf").
        self._tf_volatile_anchor = self.create_publisher(TFMessage, "/tf", 10)

        # 6. In sim/bag mode (use_sim_time=true, localhost-only), periodically refresh latched /tf_static so
        # reconnecting or multi-tab Foxglove clients always receive the static TF tree immediately. /map is sent
        # at most once: every /map message makes AMCL rebuild its filter and the costmaps reload the static layer
        # (Isaac 20261209-171244: republished every 3 s, controller fell from 20 to 6.7 Hz and Nav2 stalled).
        # With a live map_server it is not sent at all (map_server's own latched /map already serves Foxglove).
        self._cached_map: OccupancyGrid | None = None
        self._map_republished = False
        self._cached_tf_static = TFMessage()
        if bool(self.get_parameter("use_sim_time").value):
            tf_static_sub_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_ALL,
                depth=20,
            )
            self._map_sub = self.create_subscription(
                OccupancyGrid, "/map", self._on_map_cache, latched_qos
            )
            self._tf_static_sub = self.create_subscription(
                TFMessage, "/tf_static", self._on_tf_static_cache, tf_static_sub_qos
            )
            self._map_repub = self.create_publisher(OccupancyGrid, "/map", latched_qos)
            self._tf_static_repub = self.create_publisher(TFMessage, "/tf_static", latched_qos)
            self._latch_refresh_timer = self.create_timer(
                3.0, self._refresh_latched_for_foxglove, clock=self._steady_clock
            )

        self.get_logger().info(
            "foxglove_viz_relay ready: /viz/rgbd/* (on-demand), /viz/bin_markers, /viz/robot_trail"
        )

    def _on_map_cache(self, msg: OccupancyGrid) -> None:
        if self._cached_map is None or len(msg.data) != len(self._cached_map.data):
            self._cached_map = msg

    def _on_tf_static_cache(self, msg: TFMessage) -> None:
        known = {
            (t.header.frame_id, t.child_frame_id): idx
            for idx, t in enumerate(self._cached_tf_static.transforms)
        }
        changed = False
        for t in msg.transforms:
            key = (t.header.frame_id, t.child_frame_id)
            if key not in known:
                known[key] = len(self._cached_tf_static.transforms)
                self._cached_tf_static.transforms.append(t)
                changed = True
        if changed:
            pass

    def _refresh_latched_for_foxglove(self) -> None:
        if self._cached_tf_static.transforms:
            self._tf_static_repub.publish(self._cached_tf_static)
        if self._cached_map is not None and not self._map_republished:
            self._map_republished = True
            map_pubs = self.get_publishers_info_by_topic("/map")
            if any(info.node_name == "map_server" for info in map_pubs):
                return
            self._map_repub.publish(self._cached_map)

    def _viz_subscriber_count(self) -> int:
        return (
            self._color_pub.get_subscription_count()
            + self._depth_color_pub.get_subscription_count()
            + self._depth_raw_pub.get_subscription_count()
            + self._info_pub.get_subscription_count()
        )

    def _manage_rgbd_subscription(self) -> None:
        now = time.monotonic()
        subs = self._viz_subscriber_count()
        if subs > 0:
            self._last_viz_sub_time = now
            if self._frame_sub is None:
                qos = QoSProfile(
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=1,
                )
                self._frame_sub = self.create_subscription(
                    RgbdFrame, "/rgbd/frame", self._on_rgbd_frame, qos
                )
                self.get_logger().info("Foxglove camera panel active -> subscribed to /rgbd/frame")
        elif self._frame_sub is not None and (now - self._last_viz_sub_time) >= self._idle_unsub_s:
            self.destroy_subscription(self._frame_sub)
            self._frame_sub = None
            self.get_logger().info("No Foxglove camera subscribers -> unsubscribed /rgbd/frame (0 Wi-Fi load)")

    def _on_rgbd_frame(self, msg: RgbdFrame) -> None:
        now = time.monotonic()
        if self._max_fps > 0.0 and (now - self._last_frame_pub_time) < (1.0 / self._max_fps - 0.005):
            return
        self._last_frame_pub_time = now

        want_color = self._color_pub.get_subscription_count() > 0
        want_info = self._info_pub.get_subscription_count() > 0
        want_depth_color = self._depth_color_pub.get_subscription_count() > 0
        want_depth_raw = self._depth_raw_pub.get_subscription_count() > 0

        if want_color and msg.color.data:
            color_msg = CompressedImage()
            color_msg.header = msg.color.header if msg.color.header.frame_id else msg.header
            color_msg.format = msg.color.format or "jpeg"
            color_msg.data = msg.color.data
            self._color_pub.publish(color_msg)

        if want_info:
            info_msg = msg.camera_info
            if msg.color.header.frame_id:
                info_msg.header = msg.color.header
            elif msg.header.frame_id:
                info_msg.header = msg.header
            self._info_pub.publish(info_msg)

        if (want_depth_color or want_depth_raw) and msg.depth.data:
            buf = np.frombuffer(msg.depth.data, dtype=np.uint8)
            depth_mm = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if depth_mm is None or depth_mm.ndim != 2:
                return
            depth_header = msg.depth.header if msg.depth.header.frame_id else msg.header

            if want_depth_raw:
                raw_msg = Image()
                raw_msg.header = depth_header
                raw_msg.height, raw_msg.width = depth_mm.shape
                raw_msg.encoding = "16UC1"
                raw_msg.is_bigendian = 0
                raw_msg.step = int(depth_mm.shape[1] * 2)
                raw_msg.data = depth_mm.astype(np.uint16, copy=False).tobytes()
                self._depth_raw_pub.publish(raw_msg)

            if want_depth_color:
                valid = depth_mm > 0
                span = max(1.0, self._depth_max_mm - self._depth_min_mm)
                norm = np.clip((depth_mm.astype(np.float32) - self._depth_min_mm) / span, 0.0, 1.0)
                # Invert so closer objects appear warm (red/yellow) and far objects cool (blue)
                lut_idx = ((1.0 - norm) * 255.0).astype(np.uint8)
                colored = cv2.applyColorMap(lut_idx, cv2.COLORMAP_TURBO)
                colored[~valid] = (28, 28, 32)

                h, w = depth_mm.shape
                cx, cy = w // 2, h // 2
                patch = depth_mm[max(0, cy - 3) : min(h, cy + 4), max(0, cx - 3) : min(w, cx + 4)]
                valid_patch = patch[patch > 0]
                cv2.drawMarker(colored, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
                if valid_patch.size > 0:
                    center_mm = int(np.median(valid_patch))
                    label = f"center: {center_mm} mm"
                else:
                    label = "center: -- mm"
                cv2.putText(
                    colored, label, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA
                )
                cv2.putText(
                    colored, label, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
                )

                ok, jpg = cv2.imencode(".jpg", colored, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    dc_msg = CompressedImage()
                    dc_msg.header = depth_header
                    dc_msg.format = "jpeg"
                    dc_msg.data = jpg.tobytes()
                    self._depth_color_pub.publish(dc_msg)

    def _on_bin_marks(self, msg: TrashTargets) -> None:
        ma = MarkerArray()
        clear = Marker()
        clear.header = msg.header
        if not clear.header.frame_id:
            clear.header.frame_id = "map"
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        for t in msg.targets:
            title, (r, g, b) = BIN_STYLE.get(t.id, (f"BIN (#{t.id})", (0.7, 0.7, 0.7)))
            qx, qy, qz, qw = yaw_to_quat(t.yaw_rad)
            height = t.height_m if t.height_m > 0.01 else 0.16
            length = t.length_m if t.length_m > 0.01 else 0.246
            width = t.width_m if t.width_m > 0.01 else 0.196

            box = Marker()
            box.header = clear.header
            box.ns = "separation_bins"
            box.id = int(t.id)
            box.type = Marker.CUBE
            box.action = Marker.ADD
            box.pose.position.x = t.position.x
            box.pose.position.y = t.position.y
            box.pose.position.z = 0.5 * height
            box.pose.orientation.x = qx
            box.pose.orientation.y = qy
            box.pose.orientation.z = qz
            box.pose.orientation.w = qw
            box.scale.x = length
            box.scale.y = width
            box.scale.z = height
            box.color.r = r
            box.color.g = g
            box.color.b = b
            box.color.a = 0.55 if t.n_obs > 0 else 0.30
            ma.markers.append(box)

            txt = Marker()
            txt.header = clear.header
            txt.ns = "separation_bin_labels"
            txt.id = int(t.id) + 100
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = t.position.x
            txt.pose.position.y = t.position.y
            txt.pose.position.z = height + 0.09
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.075
            txt.color.r = 1.0
            txt.color.g = 1.0
            txt.color.b = 1.0
            txt.color.a = 0.95
            suffix = "" if t.n_obs > 0 else " [slot]"
            txt.text = f"{title}{suffix}"
            ma.markers.append(txt)

        self._bin_markers_pub.publish(ma)

    def _on_mission_event(self, msg: RunEvent) -> None:
        if msg.state == "START":
            self._trail.poses.clear()
            self._trail.header.stamp = msg.header.stamp
            self._trail_pub.publish(self._trail)

    def _on_amcl_pose(self, msg: PoseWithCovarianceStamped) -> None:
        pos = msg.pose.pose.position
        if self._trail.poses:
            prev = self._trail.poses[-1].pose.position
            if math.hypot(pos.x - prev.x, pos.y - prev.y) < 0.025:
                return
        ps = PoseStamped()
        ps.header = msg.header
        if not ps.header.frame_id:
            ps.header.frame_id = "map"
        ps.pose = msg.pose.pose
        self._trail.header.stamp = ps.header.stamp
        self._trail.poses.append(ps)
        if len(self._trail.poses) > 600:
            self._trail.poses = self._trail.poses[-600:]
        self._trail_pub.publish(self._trail)

    def _check_urdf_fallback(self) -> None:
        if self._urdf_published:
            return
        if self.count_publishers("/robot_description") > 0:
            return
        try:
            desc_share = FsPath(get_package_share_directory("factrio_description"))
            xacro_file = desc_share / "urdf" / "turtlebot3_manipulation.urdf.xacro"
            urdf_xml = xacro.process_file(
                str(xacro_file),
                mappings={
                    "use_sim": "false",
                    "use_fake_hardware": "true",
                    "opencr_port": "/dev/ttyACM0",
                    "camera_mount_xyz": "0.1061547 0 0.065",
                    "camera_mount_rpy": "0 0 0",
                },
            ).toxml()
            latched_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self._urdf_pub = self.create_publisher(String, "/robot_description", latched_qos)
            out = String()
            out.data = urdf_xml
            self._urdf_pub.publish(out)
            self._urdf_published = True
            self.get_logger().info(
                "No active /robot_description publisher found (bag replay mode?) -> published fallback URDF"
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"URDF fallback skipped: {exc}")
            self._urdf_published = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Factrio Wi-Fi-safe Foxglove visualization relay")
    parser.add_argument("--max-fps", type=float, default=5.0, help="Max camera viz republish rate (Hz)")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = FoxgloveVizRelay(max_fps=args.max_fps)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
