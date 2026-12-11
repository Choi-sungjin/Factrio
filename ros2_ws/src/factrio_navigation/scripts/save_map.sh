#!/usr/bin/env bash
# Save the running Cartographer map as Nav2 .pgm/.yaml + Cartographer .pbstream.
# Usage: save_map.sh <name> [out_dir]   (default out_dir: <repo>/ros2_ws/src/factrio_navigation/maps)
# Run while cartographer.launch.xml is still up, after driving the whole arena.
set -eo pipefail

NAME="${1:?usage: save_map.sh <name> [out_dir]}"
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
if [ -n "${2:-}" ]; then
  OUT="$2"
elif [ -d "$HERE/../maps" ] && [ -f "$HERE/../package.xml" ]; then
  OUT="$HERE/../maps"
else
  OUT="$PWD"
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

echo "[save_map] finishing trajectory 0 (final optimization)"
ros2 service call /finish_trajectory cartographer_ros_msgs/srv/FinishTrajectory "{trajectory_id: 0}"

echo "[save_map] writing $OUT/$NAME.pbstream"
ros2 service call /write_state cartographer_ros_msgs/srv/WriteState \
  "{filename: '$OUT/$NAME.pbstream', include_unfinished_submaps: true}"

# Give cartographer_occupancy_grid_node one publish period to emit the optimized grid.
sleep 2
echo "[save_map] writing $OUT/$NAME.pgm / .yaml"
ros2 run nav2_map_server map_saver_cli -f "$OUT/$NAME" --ros-args \
  -p map_subscribe_transient_local:=false -p save_map_timeout:=10.0 \
  -p free_thresh_default:=0.25 -p occupied_thresh_default:=0.65

echo "[save_map] done: $OUT/$NAME.{yaml,pgm,pbstream}"
