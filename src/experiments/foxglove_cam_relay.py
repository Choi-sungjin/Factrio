#!/usr/bin/env python3
"""Lightweight JPEG relay for Foxglove (~0.5 MB/s instead of 30 MB/s raw RGB8)."""
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


class FoxgloveCamRelay(Node):
    def __init__(self, fps: float = 8.0, quality: int = 75):
        super().__init__('foxglove_cam_relay')
        self.min_dt = 1.0 / max(1.0, fps)
        self.quality = int(quality)
        self.last = {}
        qos_pub = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        qos_sub = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pubs = {
            'pi': self.create_publisher(CompressedImage, '/foxglove/pi/compressed', qos_pub),
            'wrist': self.create_publisher(CompressedImage, '/foxglove/wrist/compressed', qos_pub),
        }
        self.create_subscription(Image, '/pi_camera/image_raw', lambda m: self._cb('pi', m), qos_sub)
        self.create_subscription(Image, '/camera/color/image_raw', lambda m: self._cb('wrist', m), qos_sub)

    def _cb(self, key: str, msg: Image):
        now = time.monotonic()
        if now - self.last.get(key, 0.0) < self.min_dt:
            return
        self.last[key] = now
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        enc = msg.encoding.lower()
        if enc == 'rgb8':
            bgr = np.ascontiguousarray(arr.reshape(msg.height, msg.width, 3)[:, :, ::-1])
        elif enc == 'bgr8':
            bgr = np.ascontiguousarray(arr.reshape(msg.height, msg.width, 3))
        else:
            return
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = 'jpeg'
        out.data = buf.tobytes()
        self.pubs[key].publish(out)


def main():
    rclpy.init()
    node = FoxgloveCamRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
