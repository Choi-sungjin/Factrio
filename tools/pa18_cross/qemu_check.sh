#!/bin/bash
# 크로스 빌드한 aarch64 노드를 arm64 sysroot 컨테이너(QEMU, 네트워크 없음, 다른 도메인)에서 띄워 본다.
# 로봇과 통신하지 않는다: --network none, ROS_DOMAIN_ID=77, dry_run:=true.
set -eo pipefail
source "$(dirname "$0")/env.sh"
secs="${1:-25}"
docker run --rm --platform linux/arm64 --network none -e HOME=/tmp -e ROS_DOMAIN_ID=77 \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  -v "$SYSROOT/home/pa18/Factrio/ros2_ws/install:/home/pa18/Factrio/ros2_ws/install:ro" \
  -v "$CROSS_WS/install:/home/pa18/factrio_brain_ws/install:ro" "$SYSROOT_IMAGE" bash -c "
  source /opt/ros/lyrical/setup.sh
  source /home/pa18/Factrio/ros2_ws/install/setup.sh
  source /home/pa18/factrio_brain_ws/install/setup.sh
  for p in $PKGS; do
    for b in /home/pa18/factrio_brain_ws/install/\$p/lib/\$p/*; do
      echo \"== \$b\"; ldd \$b | grep 'not found' || echo '라이브러리 누락 없음'
    done
  done
  b=/home/pa18/factrio_brain_ws/install/factrio_brain_mission/lib/factrio_brain_mission/brain_mission_node
  [ -x \$b ] && timeout $secs \$b --ros-args -p dry_run:=true -p brain_url:=http://127.0.0.1:9 -p rag_dir:=/tmp/rag -p bag_dir:=/tmp/bags 2>&1 | head -20 || true
"
