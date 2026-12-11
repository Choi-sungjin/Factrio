#!/usr/bin/env python3
"""Zero-RTSP D435 ROS 2 compressor on Pi: RGB -> JPEG (~25 KB), 16UC1 Depth -> lossless zlib (~50 KB)."""
import io
import time
import zlib
from PIL import Image as PilImage
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CompressedImage, CameraInfo


class Ros2CamCompress(Node):
    def __init__(self):
        super().__init__("ros2_cam_compress")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        pub_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.rgb_pub = self.create_publisher(CompressedImage, "/camera/color/image_raw/compressed", pub_qos)
        self.rgb_info_pub = self.create_publisher(CameraInfo, "/camera/color/camera_info", pub_qos)
        self.dep_pub = self.create_publisher(CompressedImage, "/camera/aligned_depth_to_color/image_raw/compressed", pub_qos)
        self.dep_info_pub = self.create_publisher(CameraInfo, "/camera/aligned_depth_to_color/camera_info", pub_qos)

        self._last_rgb = 0.0
        self._last_dep = 0.0
        self.create_subscription(Image, "/astra/source/d435/rgb/image_raw", self._on_rgb, qos)
        self.create_subscription(CameraInfo, "/astra/source/d435/rgb/camera_info", lambda m: self.rgb_info_pub.publish(m), qos)
        self.create_subscription(Image, "/astra/source/d435/depth/image_raw", self._on_dep, qos)
        self.create_subscription(CameraInfo, "/astra/source/d435/depth/camera_info", lambda m: self.dep_info_pub.publish(m), qos)
        self.get_logger().info("ros2_cam_compress started (D435 RGB JPEG + 16UC1 lossless zlib -> /camera/*)")

    def _on_rgb(self, msg: Image):
        now = time.monotonic()
        if now - self._last_rgb < 0.16:
            return
        self._last_rgb = now
        try:
            mode = "RGB" if msg.encoding == "rgb8" else ("BGR" if msg.encoding == "bgr8" else None)
            if mode is None:
                return
            im = PilImage.frombytes("RGB", (msg.width, msg.height), bytes(msg.data), "raw", mode)
            bio = io.BytesIO()
            im.save(bio, format="JPEG", quality=50)
            out = CompressedImage()
            out.header = msg.header
            out.format = "jpeg"
            out.data = bio.getvalue()
            self.rgb_pub.publish(out)
        except Exception:
            pass

    def _on_dep(self, msg: Image):
        now = time.monotonic()
        if now - self._last_dep < 0.25:  # ~5.5 Hz lossless depth
            return
        self._last_dep = now
        try:
            out = CompressedImage()
            out.header = msg.header
            out.format = "16UC1; zlib"
            out.data = zlib.compress(bytes(msg.data), level=1)
            self.dep_pub.publish(out)
        except Exception:
            pass


def main():
    rclpy.init()
    node = Ros2CamCompress()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
