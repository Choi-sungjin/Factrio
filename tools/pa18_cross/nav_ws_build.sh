#!/bin/bash
# 트윈용 Nav2 컨테이너 작업 공간(amd64, pa18과 같은 Nav2 1.5.3) 빌드.
#   tools/pa18_cross/nav_ws_build.sh [colcon 인자...]     예) --packages-select factrio_navigation
# 결과: ${PA18_NAV_WS:-~/.cache/factrio/nav_ws}/install (sim/pa18_twin/twin.sh nav가 이걸 띄운다)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
NAV_WS="${PA18_NAV_WS:-$HOME/.cache/factrio/nav_ws}"
NAV_IMAGE="${PA18_NAV_IMAGE:-factrio/pa18-nav:26.04}"
mkdir -p "$NAV_WS"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e AMENT_CPPCHECK_ALLOW_SLOW_VERSIONS=1 \
  -v "$NAV_WS:/ws" \
  -v "$SRC/factrio_interfaces:/ws/src/factrio_interfaces:ro" \
  -v "$SRC/factrio_navigation:/ws/src/factrio_navigation:ro" \
  -v "$SRC/third_party_m_explore:/ws/src/third_party_m_explore:ro" \
  -w /ws "$NAV_IMAGE" bash -c "source /opt/ros/lyrical/setup.bash && colcon build $* 2>&1 | grep -E '<<<|Summary|rror|warning:'"
