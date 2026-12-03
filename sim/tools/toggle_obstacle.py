#!/usr/bin/env python3
"""ROS 2 helper to spawn / remove / cycle the 205x205x70 mm dynamic obstacle box via `/sim/obstacle`.

Examples:
  # Make obstacle appear at center S-corridor ('bypass' preset in set 1, 205 mm face across corridor)
  python3 sim/tools/toggle_obstacle.py show --preset bypass

  # Block north corridor ('blocking' preset) or custom local mm inside set 1
  python3 sim/tools/toggle_obstacle.py show --preset blocking
  python3 sim/tools/toggle_obstacle.py show --local-mm 931,1100 --yaw 90

  # Remove obstacle from arena (parks outside at (9.0, 9.0) m)
  python3 sim/tools/toggle_obstacle.py hide

  # Periodically appear (12s) and disappear (12s) to test Nav2 stop -> replan / unblock -> resume
  python3 sim/tools/toggle_obstacle.py cycle --preset bypass --on 12 --off 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

SIM_DIR = Path(__file__).resolve().parents[1]
SET_ALIASES = {
    "1": "set_1", "set_1": "set_1", "sw": "set_1",
    "2": "set_2", "set_2": "set_2", "se": "set_2",
    "3": "set_3", "set_3": "set_3", "nw": "set_3",
    "4": "set_4", "set_4": "set_4", "ne": "set_4",
}


def resolve_world_pose(args: argparse.Namespace) -> tuple[float, float, float]:
    layout_path = SIM_DIR / "config" / f"project3_arena_{args.layout}_layout.json"
    props_path = SIM_DIR / "config" / "mission_props.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    props = json.loads(props_path.read_text(encoding="utf-8"))
    set_key = "set_1" if args.layout == "single" else SET_ALIASES.get(args.arena_set.lower(), "set_1")
    ox_m, oy_m = layout["sets"][set_key]["origin_sim_m"]

    if args.world_m is not None:
        wx, wy = [float(v) for v in args.world_m.split(",")]
        yaw = 270.0 if args.yaw is None else (float(args.yaw) % 360.0)
        return wx, wy, yaw

    if args.local_mm is not None:
        lx_mm, ly_mm = [float(v) for v in args.local_mm.split(",")]
        yaw = 270.0 if args.yaw is None else (float(args.yaw) % 360.0)
        return ox_m + lx_mm / 1000.0, oy_m + ly_mm / 1000.0, yaw

    ocfg = props["obstacles"][args.preset]
    yaw = (float(ocfg["yaw_deg"]) % 360.0) if args.yaw is None else (float(args.yaw) % 360.0)
    return ox_m + ocfg["xy_mm"][0] / 1000.0, oy_m + ocfg["xy_mm"][1] / 1000.0, yaw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["show", "hide", "cycle"], help="show (길막), hide (제거), or cycle (있다가 없다가 반복)")
    ap.add_argument("--layout", choices=["single", "quad"], default="single")
    ap.add_argument("--set", dest="arena_set", default="1", help="Set id in quad mode: 1(SW), 2(SE), 3(NW), 4(NE)")
    ap.add_argument("--preset", choices=["bypass", "blocking"], default="bypass")
    ap.add_argument("--local-mm", default=None, help="Override set-local 'x_mm,y_mm' from SW corner post")
    ap.add_argument("--world-m", default=None, help="Override world 'x_m,y_m' directly")
    ap.add_argument("--yaw", type=float, default=None, help="Z yaw in [0, 360) degrees (default: 90 deg across corridor)")
    ap.add_argument("--on", type=float, default=12.0, help="Seconds obstacle stays visible in cycle mode")
    ap.add_argument("--off", type=float, default=12.0, help="Seconds obstacle stays hidden in cycle mode")
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import PointStamped

    rclpy.init()
    node = rclpy.create_node("toggle_obstacle_cli")
    pub = node.create_publisher(PointStamped, "/sim/obstacle", 10)
    # Wait briefly for subscriber discovery
    end_wait = time.monotonic() + 0.45
    while time.monotonic() < end_wait:
        rclpy.spin_once(node, timeout_sec=0.05)

    def publish_point(x: float, y: float, z: float) -> None:
        msg = PointStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.point.x, msg.point.y, msg.point.z = float(x), float(y), float(z)
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.05)

    try:
        if args.action == "hide":
            publish_point(0.0, 0.0, -1.0)
            print("[obstacle] HIDDEN (removed outside arena)")
        elif args.action == "show":
            wx, wy, yaw = resolve_world_pose(args)
            publish_point(wx, wy, yaw % 360.0)
            print(f"[obstacle] SHOWN at world=({wx:.3f}, {wy:.3f}) m, yaw={yaw % 360.0:.1f} deg")
        else:
            wx, wy, yaw = resolve_world_pose(args)
            print(f"[obstacle] CYCLING at ({wx:.3f}, {wy:.3f}) m (on={args.on:.1f}s, off={args.off:.1f}s) — Ctrl+C to stop")
            while rclpy.ok():
                publish_point(wx, wy, yaw % 360.0)
                print(f"[obstacle] APPEARED ({wx:.3f}, {wy:.3f}) m")
                time.sleep(max(0.5, args.on))
                publish_point(0.0, 0.0, -1.0)
                print("[obstacle] DISAPPEARED")
                time.sleep(max(0.5, args.off))
    except KeyboardInterrupt:
        publish_point(0.0, 0.0, -1.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
