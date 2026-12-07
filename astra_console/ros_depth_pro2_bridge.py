#!/usr/bin/env python3
"""ROS 2 node bridging /camera/color/image_raw -> DepthPro2-B daemon -> /camera/depth/image_rect_raw."""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

SOCK_PATH = "/tmp/astra_depth_pro2.sock"
CONFIG_PATH = Path("/Users/hsmint/Develop/Astra/turtlebot/recycling_robot/config/real.json")


def recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("depth_pro2_daemon closed socket")
        buf.extend(chunk)
    return bytes(buf)


class DepthPro2Bridge(Node):
    def __init__(self) -> None:
        super().__init__("depth_pro2_bridge")
        self._fx: float | None = None
        self._info_w: int = 0
        self._scale: float = 1.0
        self._cfg_mtime: float = 0.0
        self._sock: socket.socket | None = None
        self._warned_once = False

        pub_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        rgb_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending_msg: Image | None = None
        self._stop = False
        self._pub_depth = self.create_publisher(Image, "/camera/depth/image_rect_raw", pub_qos)
        self._sub_info = self.create_subscription(
            CameraInfo, "/camera/depth/camera_info", self._on_info, qos_profile_sensor_data
        )
        self._sub_rgb = self.create_subscription(
            Image, "/camera/color/image_raw", self._on_rgb, rgb_qos
        )
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()
        self._refresh_scale()
        self.get_logger().info(f"DepthPro2 ROS2 bridge ready (scale={self._scale:.4f})")

    def _refresh_scale(self) -> None:
        try:
            st = CONFIG_PATH.stat()
            if st.st_mtime != self._cfg_mtime:
                self._cfg_mtime = st.st_mtime
                cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                self._scale = float(cfg.get("depth_pro2_scale", 1.0))
        except Exception:
            pass

    def _on_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and len(msg.k) >= 5 and msg.k[0] > 0.0 and np.isfinite(msg.k[0]):
            self._fx = float(msg.k[0])
            self._info_w = int(msg.width)

    def _ensure_sock(self) -> socket.socket:
        if self._sock is None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(5.0)
            s.connect(SOCK_PATH)
            self._sock = s
        return self._sock

    def _on_rgb(self, msg: Image) -> None:
        if msg.width == 0 or msg.height == 0 or len(msg.data) == 0:
            return
        with self._lock:
            self._pending_msg = msg
        self._event.set()

    def _run_worker(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.5)
            self._event.clear()
            with self._lock:
                msg = self._pending_msg
                self._pending_msg = None
            if msg is not None:
                self._process_rgb(msg)

    def _process_rgb(self, msg: Image) -> None:
        self._refresh_scale()

        w, h = int(msg.width), int(msg.height)
        enc = msg.encoding.lower()
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.step == w * 3:
            img = arr.reshape((h, w, 3))
        else:
            img = arr.reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3))
        if enc == "bgr8":
            rgb = np.ascontiguousarray(img[:, :, ::-1])
        elif enc == "rgb8":
            rgb = np.ascontiguousarray(img)
        else:
            return

        if self._fx is not None and self._info_w > 0:
            fx = self._fx * (float(w) / float(self._info_w))
        else:
            fx = 154.0 * (float(w) / 160.0)

        try:
            sock = self._ensure_sock()
            hdr = struct.pack("<IIff", w, h, float(fx), float(self._scale))
            sock.sendall(hdr)
            sock.sendall(rgb.tobytes())
            depth_bytes = recv_exact(sock, w * h * 4)
            self._warned_once = False
        except Exception as exc:
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
            if not self._warned_once:
                self.get_logger().warn(f"DepthPro2 daemon unavailable: {exc}")
                self._warned_once = True
            return

        out = Image()
        out.header = msg.header
        out.height = h
        out.width = w
        out.encoding = "32FC1"
        out.is_bigendian = 0
        out.step = w * 4
        out.data = depth_bytes
        self._pub_depth.publish(out)


def main() -> None:
    rclpy.init()
    node = DepthPro2Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop = True
        node._event.set()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
