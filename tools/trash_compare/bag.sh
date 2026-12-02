#!/bin/bash
# 판단 기록 → ROS 2 bag(MCAP). Docker ROS 2(Lyrical) 안에서 to_bag.py 실행 후 ros2 bag info 출력.
# 사용: bag.sh 실행폴더 [실행폴더 ...]
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for RUN in "$@"; do
  RUN=$(readlink -f "$RUN")
  docker run --rm -v "$HOME:$HOME" -u "$(id -u):$(id -g)" -e HOME="$HOME" isaac_ros_lyrical_moveit:local bash -c \
    "source /opt/ros/*/setup.bash && python3 '$HERE/to_bag.py' '$RUN' && ros2 bag info '$RUN/bag' | head -40"
done
