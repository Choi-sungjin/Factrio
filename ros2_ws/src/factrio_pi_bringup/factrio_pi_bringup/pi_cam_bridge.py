#!/usr/bin/env python3
"""Zero-RTSP hardware MJPEG Pi camera bridge -> /pi_camera/image_raw/compressed (10 Hz, ~2% CPU)."""
import subprocess
import threading
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage, CameraInfo

W, H, FPS = 640, 480, 8


class PiCamBridge(Node):
    def __init__(self):
        super().__init__("pi_cam_bridge")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.img_pub = self.create_publisher(CompressedImage, "/pi_camera/image_raw/compressed", qos)
        self.info_pub = self.create_publisher(CameraInfo, "/pi_camera/camera_info", qos)
        self.info = CameraInfo()
        self.info.header.frame_id = "pi_camera_optical_frame"
        self.info.width = W
        self.info.height = H
        self.info.distortion_model = "plumb_bob"
        self.info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        fx = fy = 528.7
        cx, cy = W / 2.0, H / 2.0
        self.info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.running = True
        self.proc = subprocess.Popen(
            [
                "rpicam-vid",
                "--codec", "mjpeg",
                "--quality", "50",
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
            bufsize=0,
        )
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.get_logger().info(f"pi_cam_bridge hardware MJPEG started ({W}x{H}@{FPS}Hz -> /pi_camera/image_raw/compressed)")

    def _loop(self):
        buf = bytearray()
        while self.running and rclpy.ok():
            chunk = self.proc.stdout.read(16384)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                soi = buf.find(b"\xff\xd8")
                if soi < 0:
                    buf.clear()
                    break
                if soi > 0:
                    del buf[:soi]
                eoi = buf.find(b"\xff\xd9", 2)
                if eoi < 0:
                    break
                jpg = bytes(buf[:eoi + 2])
                del buf[:eoi + 2]
                stamp = self.get_clock().now().to_msg()
                msg = CompressedImage()
                msg.header.stamp = stamp
                msg.header.frame_id = "pi_camera_optical_frame"
                msg.format = "jpeg"
                msg.data = jpg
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
