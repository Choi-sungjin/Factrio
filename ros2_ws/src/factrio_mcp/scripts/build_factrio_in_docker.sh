#!/bin/bash
set -eo pipefail

CONTAINER="${ASTRA_SIM_CONTAINER:-astrav2-experiment}"
echo "[build_factrio_in_docker] Building factrio_interfaces + factrio_navigation + factrio_mcp inside ${CONTAINER}..."
docker exec "${CONTAINER}" bash -lc '
  set -eo pipefail
  source /opt/ros/lyrical/setup.bash
  [ -f /astra/install-exp/setup.bash ] && source /astra/install-exp/setup.bash
  cd /astra/ros2_ws
  colcon build \
    --base-paths src/factrio_interfaces src/factrio_navigation src/factrio_mcp \
    --build-base /astra/build-factrio \
    --install-base /astra/install-exp \
    --merge-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release
'
echo "[build_factrio_in_docker] Done."
