#!/bin/bash
# 그리퍼캠 창(wrist_view.py)을 Nav2 이미지 컨테이너에서 띄운다. PC 본체 ROS(24.04 빌드)는 pa18(26.04)의 DDS를 못 찾아서다
# (같은 설정으로 컨테이너 안 Foxglove 브리지는 받는다). X 화면은 /tmp/.X11-unix로 넘긴다.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec docker run --rm -it --name real-wrist-view --network host --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e DISPLAY="${DISPLAY:-:1}" -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e ROS_DOMAIN_ID=18 -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///cyclonedds.xml -v "${REAL_CYCLONEDDS:-$("$HERE/dds_peer.sh")}:/cyclonedds.xml:ro" \
  -v "$HERE:/viz:ro" "${PA18_NAV_IMAGE:-factrio/pa18-nav:26.04}" \
  bash -c "source /opt/ros/lyrical/setup.bash && exec python3 /viz/wrist_view.py"
