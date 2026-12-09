#!/bin/bash
# 실물 pa18(ROS_DOMAIN_ID 18)을 Foxglove로 보는 브리지. PC에서 Nav2 이미지 컨테이너로 띄운다(포트 8766).
# 트윈 브리지(8765, 도메인 43)와 따로 돈다. 손목 원본 영상(30 Hz)은 받지 말고 압축 토픽을 본다(Wi-Fi 대역).
#   tools/real_viz/real_viz.sh up      # 켜기
#   tools/real_viz/real_viz.sh down    # 끄기
#   tools/real_viz/real_viz.sh status
# Foxglove 데스크톱: 연결 → Foxglove WebSocket → ws://localhost:8766, 레이아웃 → 파일에서 가져오기
#   tools/real_viz/foxglove_real_layout.json
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NAME=real-viz
IMAGE="${PA18_NAV_IMAGE:-factrio/pa18-nav:26.04}"
DDS="${REAL_CYCLONEDDS:-$("$HERE/dds_peer.sh")}"   # Wi-Fi 고정 + pa18 유니캐스트 피어(멀티캐스트 탐색이 막혀서)
PORT="${REAL_VIZ_PORT:-8766}"
case "${1:-up}" in
  up)
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --rm --name "$NAME" --network host --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e ROS_DOMAIN_ID=18 -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
      -e CYCLONEDDS_URI=file:///cyclonedds.xml -v "$DDS:/cyclonedds.xml:ro" "$IMAGE" \
      bash -c "source /opt/ros/lyrical/setup.bash && exec ros2 run foxglove_bridge foxglove_bridge --ros-args \
        -p port:=$PORT -p send_buffer_limit:=20000000 -p max_qos_depth:=5 \
        -p topic_blacklist:=\"['/camera/color/image_raw','/camera/depth/.*','/camera/aligned_depth_to_color/.*','/rgbd/frame']\"" >/dev/null
    for _ in $(seq 1 30); do docker logs "$NAME" 2>&1 | grep -q "Server listening on port" && break; sleep 1; done
    if docker logs "$NAME" 2>&1 | grep -q "Server listening on port"; then
      echo "실물 Foxglove 브리지 켜짐: ws://localhost:$PORT  (레이아웃: $HERE/foxglove_real_layout.json)"
    else
      docker logs "$NAME" 2>&1 | tail -5; exit 1
    fi
    ;;
  down) docker rm -f "$NAME" >/dev/null 2>&1 && echo "꺼짐" || echo "이미 꺼짐" ;;
  status) docker ps --filter "name=^$NAME\$" --format '{{.Names}} {{.Status}}' | grep . || echo "꺼짐" ;;
  *) echo "사용: $0 up|down|status"; exit 1 ;;
esac
