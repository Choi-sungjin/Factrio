#!/usr/bin/env python3
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import rclpy
from ament_index_python.packages import get_package_share_directory
from moveit_msgs.msg import PlanningSceneWorld
from nav2_msgs.srv import LoadMap
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive

from make_world import LAYOUT_FILE, PROPS_FILE, fixed_boxes, write_map


def footprint(obj):
    pose = obj.pose
    shape, = obj.primitives
    x, y, z, w = (getattr(pose.orientation, k) for k in 'xyzw')
    xx, yy, zz = x*x, y*y, z*z
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (yy + zz))
    if shape.type == SolidPrimitive.SPHERE:
        radius, = shape.dimensions
        dims = (2 * radius,) * 3
        upright = True
    elif shape.type == SolidPrimitive.CYLINDER:
        height, radius = shape.dimensions
        upright = abs(1 - 2 * (xx + yy)) > 0.99999
        dims = (2 * radius, 2 * radius, height)
    elif shape.type == SolidPrimitive.BOX:
        dims = shape.dimensions
        upright = False
    else:
        raise ValueError(f'Unsupported navigation shape {shape.type} in {obj.id}')
    if shape.type != SolidPrimitive.SPHERE and xx + yy > 1e-8:
        rows = ((1 - 2 * (yy + zz), 2 * (x*y - w*z), 2 * (x*z + w*y)),
                (2 * (x*y + w*z), 1 - 2 * (xx + zz), 2 * (y*z - w*x)),
                (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (xx + yy)))
        dims = tuple(sum(abs(a) * b for a, b in zip(row, dims)) for row in rows)
        yaw = 0.0
        upright = False
    p = pose.position
    return (obj.id, p.x, p.y, p.z, yaw, *dims, upright)


class ItemMap(Node):
    def __init__(self, directory):
        super().__init__('item_map')
        self.directory = Path(directory)
        config = Path(get_package_share_directory('astra_bringup')) / 'config'
        self.layout = json.loads((config / LAYOUT_FILE).read_text())
        self.fixed = fixed_boxes(self.layout, json.loads((config / PROPS_FILE).read_text()))
        self.client = self.create_client(LoadMap, '/items_map_server/load_map')
        self.pending = None
        self.loading = False
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PlanningSceneWorld, '/astra/navigation_items', self.receive, qos)
        self.create_timer(0.5, self.update)

    def receive(self, msg):
        try:
            self.pending = [footprint(obj) for obj in msg.collision_objects]
        except ValueError as error:
            self.get_logger().error(str(error))

    def update(self):
        if self.pending is None or self.loading or not self.client.service_is_ready():
            return
        boxes, self.pending = self.pending, None
        write_map(self.fixed + boxes, self.layout, self.directory, 'items')
        self.loading = True
        future = self.client.call_async(LoadMap.Request(map_url=str(self.directory / 'items.yaml')))

        def finish(result):
            self.loading = False
            if result.exception() or result.result().result != LoadMap.Response.RESULT_SUCCESS:
                self.pending = boxes if self.pending is None else self.pending
                self.get_logger().warn('Item map load failed, retrying the latest positions')
            else:
                self.get_logger().info(f'Updated navigation map with {len(boxes)} movable parts')

        future.add_done_callback(finish)


def main():
    rclpy.init()
    with TemporaryDirectory(prefix='astra-items-') as directory:
        node = ItemMap(directory)
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
