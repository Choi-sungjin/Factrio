#!/usr/bin/env bash
set -eo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

isaac="${ISAAC_PYTHON:-}"
for candidate in /opt/IsaacSim/python.sh "$HOME/isaacsim/python.sh"; do
  if [ -z "$isaac" ] && [ -x "$candidate" ]; then
    isaac="$candidate"
  fi
done
if [ -z "$isaac" ]; then
  echo "[astra] Isaac Sim python not found: set ISAAC_PYTHON" >&2
  exit 1
fi

root="$(cd "$(dirname "$isaac")" && pwd)"
jazzy=""
for ext in isaacsim.ros2.core isaacsim.ros2.bridge; do
  if [ -z "$jazzy" ] && [ -d "$root/exts/$ext/jazzy/rclpy" ]; then
    jazzy="$root/exts/$ext/jazzy"
  fi
done
if [ -z "$jazzy" ]; then
  echo "[astra] no bundled Jazzy rclpy under $root/exts" >&2
  exit 1
fi

libs="$jazzy/lib"
IFS=: read -ra parts <<< "${LD_LIBRARY_PATH:-}"
for p in "${parts[@]}"; do
  if [ -n "$p" ] && [[ "$p" != /opt/ros/* ]]; then
    libs="$libs:$p"
  fi
done
unset COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH ROS_VERSION ROS_PYTHON_VERSION
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export AMENT_PREFIX_PATH="$jazzy"
export PYTHONPATH="$jazzy/rclpy"
export LD_LIBRARY_PATH="$libs"
export ROS_DOMAIN_ID="${ASTRA_ROS_DOMAIN_ID:-82}"
export ASTRA_OPENCR_PORT="${ASTRA_OPENCR_PORT:-/tmp/astrav2-opencr}"
export OMNI_KIT_ACCEPT_EULA=YES

echo "[astra] isaac=$isaac rclpy=$jazzy ROS_DOMAIN_ID=$ROS_DOMAIN_ID opencr=$ASTRA_OPENCR_PORT"
exec "$isaac" "$here/run.py" "$@"
