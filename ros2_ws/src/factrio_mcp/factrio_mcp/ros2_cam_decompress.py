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

        # Publish crisp Turbo-colorized depth JPEG (0.15m - 1.20m) for Foxglove visualization (~20KB vs 614KB raw)
        try:
            d_mm = np.frombuffer(raw, dtype=np.uint16).reshape(h, w)
            valid = (d_mm >= 120) & (d_mm <= 3000)
            # Invert so near objects (0.15m) pop in bright red/yellow and far (1.20m) fade to deep blue
            norm = np.clip((1200.0 - d_mm.astype(np.float32)) / (1200.0 - 150.0), 0.0, 1.0)
            u8 = (norm * 255.0).astype(np.uint8)
            vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
            vis[~valid] = (22, 13, 9)  # BGR for #090d16 dark background
            # Compact bottom distance legend bar
            vpct = 100.0 * float(np.count_nonzero(valid)) / float(h * w)
            cv2.rectangle(vis, (0, h - 22), (w, h), (18, 14, 10), -1)
            cv2.putText(
                vis,
                f'DEPTH 0.15m (RED/NEAR) -> 1.20m (BLUE/FAR)  |  valid {vpct:.0f}%',
                (10, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            ok_jpg, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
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
