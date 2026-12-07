#!/usr/bin/env python3
import subprocess
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo

W, H, FPS = 640, 480, 4
FRAME_BYTES = W * H * 3 // 2


class PiCamBridge(Node):
    def __init__(self):
        super().__init__("pi_cam_bridge")
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.img_pub = self.create_publisher(Image, "/astra/source/pi/rgb/image_raw", qos)
        self.info_pub = self.create_publisher(CameraInfo, "/astra/source/pi/rgb/camera_info", qos)
        self.info = CameraInfo()
        self.info.header.frame_id = "pi_camera_optical_frame"
        self.info.width = W
        self.info.height = H
        self.info.distortion_model = "plumb_bob"
        self.info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        fx = fy = 528.7  # IMX219 full-sensor 1640x1232 (62.2 deg HFOV) scaled to 640x480
        cx, cy = W / 2.0, H / 2.0
        self.info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.running = True
        self.proc = subprocess.Popen(
            [
                "rpicam-vid",
                "--codec", "yuv420",
                "--mode", "1640:1232:10:P",
                "--width", str(W),
                "--height", str(H),
                "--framerate", str(FPS),
                "--rotation", "180",
                "--nopreview",
                "-t", "0",
                "-o", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=FRAME_BYTES * 2,
        )
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.get_logger().info(f"pi_cam_bridge started ({W}x{H}@{FPS}Hz rot=180 -> /astra/source/pi/rgb/*)")

    def _loop(self):
        y_len = W * H
        uv_len = y_len // 4
        while self.running and rclpy.ok():
            buf = self.proc.stdout.read(FRAME_BYTES)
            if len(buf) != FRAME_BYTES:
                break
            raw = np.frombuffer(buf, dtype=np.uint8)
            y = raw[:y_len].reshape((H, W)).astype(np.float32)
            u = raw[y_len:y_len + uv_len].reshape((H // 2, W // 2)).repeat(2, axis=0).repeat(2, axis=1).astype(np.float32) - 128.0
            v = raw[y_len + uv_len:].reshape((H // 2, W // 2)).repeat(2, axis=0).repeat(2, axis=1).astype(np.float32) - 128.0
            r = np.clip(y + 1.402 * v, 0, 255).astype(np.uint8)
            g = np.clip(y - 0.344136 * u - 0.714136 * v, 0, 255).astype(np.uint8)
            b = np.clip(y + 1.772 * u, 0, 255).astype(np.uint8)
            rgb = np.stack((r, g, b), axis=-1)
            stamp = self.get_clock().now().to_msg()
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = "pi_camera_optical_frame"
            msg.height = H
            msg.width = W
            msg.encoding = "rgb8"
            msg.step = W * 3
            msg.data = rgb.tobytes()
            self.info.header.stamp = stamp
            self.img_pub.publish(msg)
            self.info_pub.publish(self.info)

    def destroy_node(self):
        self.running = False
        try:
            self.proc.terminate()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = PiCamBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
