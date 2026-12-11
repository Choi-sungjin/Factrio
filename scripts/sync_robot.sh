#!/usr/bin/env bash
# Copy the robot-side Factrio packages to the Raspberry Pi and build them there.
# The robot runs everything from ~/Factrio (sbr -> ros2 launch factrio_bringup robot.launch.py);
# ~/waffle_mpx on the robot only provides the drivers (ros2_control hardware plugin, dynamixel_sdk,
# coin_d4_driver) and lyrical_env.bash.
#
# Usage:
#   sync_rpi                          # all robot-side packages
#   sync_rpi factrio_bringup          # only the named packages
#   sync_rpi user@host factrio_bringup
# Restart the bringup afterwards: sbr -r
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONF_FILE="${HOME}/.config/factrio/robot_ssh.conf"
# build order matters only for colcon's dependency check; colcon sorts them anyway
ALL_PKGS=(factrio_interfaces factrio_description factrio_base_controller factrio_navigation
          factrio_perception factrio_bringup)

TARGET="${ROBOT_SSH:-}"
PKGS=()
for a in "$@"; do
  if [[ "$a" == *@* ]]; then TARGET="$a"; else PKGS+=("$a"); fi
done
if [[ -z "${TARGET}" && -f "${CONF_FILE}" ]]; then
  TARGET="$(cat "${CONF_FILE}")"
fi
TARGET="${TARGET:-jje5976@tb3jje.local}"
[[ ${#PKGS[@]} -gt 0 ]] || PKGS=("${ALL_PKGS[@]}")

SRCS=()
for p in "${PKGS[@]}"; do
  [[ -d "${REPO_ROOT}/ros2_ws/src/${p}" ]] || { echo "없는 패키지: ${p}" >&2; exit 1; }
  SRCS+=("${REPO_ROOT}/ros2_ws/src/${p}")
done

echo "[1/2] ${TARGET}:~/Factrio/ros2_ws/src 로 복사: ${PKGS[*]}"
ssh "${TARGET}" 'mkdir -p ~/Factrio/ros2_ws/src ~/Factrio/scripts'
rsync -a --delete --exclude '__pycache__' "${SRCS[@]}" "${TARGET}:Factrio/ros2_ws/src/"
rsync -a "${REPO_ROOT}/scripts/network.env" "${REPO_ROOT}/scripts/robot_bringup.sh" "${TARGET}:Factrio/scripts/"

echo "[2/2] 로봇에서 빌드 (RPi 라 몇 분 걸릴 수 있음)"
ssh -t "${TARGET}" "cd ~/Factrio/ros2_ws && source ~/waffle_mpx/src/tools/lyrical_env.bash >/dev/null && \
  colcon build --packages-select ${PKGS[*]} --parallel-workers 1"
echo "완료. 브링업 재시작: sbr -r"
