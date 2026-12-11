#!/bin/bash
set -eo pipefail

# Build all Raspberry Pi hardware + Factrio Pi bringup packages on the Pi.
# Usage: bash ros2_ws/src/factrio_pi_bringup/scripts/build_pi_ws.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

set +u
source /opt/ros/lyrical/setup.bash
set -u

cd "${WS_DIR}"
echo "[build_pi_ws] Building Pi packages in ${WS_DIR}..."
colcon build --symlink-install \
  --paths \
    src/pi_hardware/dynamixel_sdk \
    src/pi_hardware/coin_d4_driver \
    src/pi_hardware/topic_based_ros2_control \
    src/pi_hardware/pi_d435_bridge \
    src/pi_hardware/turtlebot3_manipulation_description \
    src/pi_hardware/turtlebot3_manipulation_hardware \
    src/pi_hardware/turtlebot3_manipulation_bringup \
    src/factrio_interfaces \
    src/factrio_pi_bringup

echo "[build_pi_ws] Done. Source with: source ${WS_DIR}/install/setup.bash"
