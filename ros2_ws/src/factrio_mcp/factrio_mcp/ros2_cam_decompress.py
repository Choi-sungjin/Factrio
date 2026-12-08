#!/usr/bin/env python3
"""Zero-RTSP low-latency ROS 2 compressed image decompressor (Laptop side).

Subscribes to JPEG/zlib CompressedImage topics streamed over Wi-Fi from Raspberry Pi
and republishes standard sensor_msgs/Image locally on Laptop (< 1 ms decode) for
session_node, AprilTag, and Foxglove.
"""
import zlib
import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


class Ros2CamDecompress(Node):
    def __init__(self):
        super().__init__('ros2_cam_decompress')
        self.cbg = ReentrantCallbackGroup()
        sub_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        pub_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.pi_pub = self.create_publisher(Image, '/pi_camera/image_raw', pub_qos)
        self.d435_rgb_pub = self.create_publisher(Image, '/camera/color/image_raw', pub_qos)
        self.d435_dep_pub = self.create_publisher(Image, '/camera/aligned_depth_to_color/image_raw', pub_qos)
        self.d435_dep_vis_pub = self.create_publisher(CompressedImage, '/camera/aligned_depth_to_color/colorized/compressed', pub_qos)

        self.create_subscription(
            CompressedImage, '/pi_camera/image_raw/compressed',
            lambda m: self._on_jpeg(m, self.pi_pub, 'pi_camera_optical_frame'), sub_qos,
            callback_group=self.cbg,
        )
        self.create_subscription(
            CompressedImage, '/camera/color/image_raw/compressed',
            lambda m: self._on_jpeg(m, self.d435_rgb_pub, 'camera_color_optical_frame'), sub_qos,
            callback_group=self.cbg,
        )
        self.create_subscription(
            CompressedImage, '/camera/aligned_depth_to_color/image_raw/compressed',
            self._on_depth, sub_qos,
            callback_group=self.cbg,
        )
        self.get_logger().info('ros2_cam_decompress ready (RELIABLE multi-threaded JPEG/zlib -> local raw Image)')

    def _on_jpeg(self, msg: CompressedImage, pub, default_frame: str):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = Image()
        out.header = msg.header
        if not out.header.frame_id:
            out.header.frame_id = default_frame
        out.height, out.width = rgb.shape[:2]
        out.encoding = 'rgb8'
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = rgb.tobytes()
        pub.publish(out)

    def _on_depth(self, msg: CompressedImage):
        try:
            raw = zlib.decompress(bytes(msg.data))
        except Exception:
            return
        # Expected 640x480 16UC1 (614400 bytes)
        h, w = 480, 640
        if len(raw) != h * w * 2:
            return
        out = Image()
        out.header = msg.header
        if not out.header.frame_id:
            out.header.frame_id = 'camera_color_optical_frame'
        out.height = h
        out.width = w
        out.encoding = '16UC1'
        out.is_bigendian = 0
        out.step = w * 2
        out.data = raw
        self.d435_dep_pub.publish(out)

        # Publish clean high-contrast monochrome grayscale depth JPEG (0.15m - 1.25m) for Foxglove
        try:
            d_m = np.frombuffer(raw, dtype=np.uint16).reshape(h, w).astype(np.float32) * 0.001
            valid = (d_m >= 0.12) & (d_m <= 2.2)
            gray = np.zeros((h, w), dtype=np.uint8)
            if np.any(valid):
                norm = np.clip((1.25 - d_m) / (1.25 - 0.15), 0.0, 1.0)
                gray[valid] = np.round(32.0 + norm[valid] * 223.0).astype(np.uint8)
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            vpct = 100.0 * float(np.count_nonzero(valid)) / float(h * w)
            cv2.rectangle(vis, (0, h - 22), (w, h), (18, 14, 10), -1)
            cv2.putText(
                vis,
                f'D435 GRAYSCALE DEPTH (0.15m WHITE -> 1.25m DARK)  |  valid {vpct:.0f}%',
                (10, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            ok_jpg, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            if ok_jpg:
                cmsg = CompressedImage()
                cmsg.header = out.header
                cmsg.format = 'jpeg'
                cmsg.data = buf.tobytes()
                self.d435_dep_vis_pub.publish(cmsg)
        except Exception:
            pass


def main():
    rclpy.init()
    node = Ros2CamDecompress()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
