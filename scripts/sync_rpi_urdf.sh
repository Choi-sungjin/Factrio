#!/usr/bin/env bash
# Syncs Factrio's updated Wrist-D435 + Inverted Pi Camera V2 URDF & meshes onto the robot's
# Raspberry Pi (`~/waffle_mpx` turtlebot3_manipulation_description) so `br` / `sbr` publishes
# the exact updated /robot_description and Eye-in-Hand D435 TF frames without needing a slow RPi colcon build.
#
# Usage:
#   bash scripts/sync_rpi_urdf.sh <user@robot_ip_or_host>
#   (or after saving once, simply `sync_rpi`)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DESC="${REPO_ROOT}/ros2_ws/src/factrio_description"
CONF_FILE="${HOME}/.config/factrio/robot_ssh.conf"

TARGET="${1:-${ROBOT_SSH:-}}"
if [[ -z "${TARGET}" && -f "${CONF_FILE}" ]]; then
  TARGET="$(cat "${CONF_FILE}")"
fi
TARGET="${TARGET:-jje5976@tb3jje.local}"
if [[ "${TARGET}" == *@tb3jje ]]; then
  TARGET="${TARGET}.local"
fi

if [[ -z "${TARGET}" ]]; then
  echo "사용법: sync_rpi <라즈베리파이_계정@IP_또는_호스트명>" >&2
  echo "  예시: sync_rpi ubuntu@10.2.150.84" >&2
  exit 1
fi

mkdir -p "$(dirname "${CONF_FILE}")"
printf '%s\n' "${TARGET}" > "${CONF_FILE}"

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

mkdir -p "${STAGE_DIR}/urdf" "${STAGE_DIR}/gazebo" "${STAGE_DIR}/ros2_control" \
         "${STAGE_DIR}/meshes/mount" "${STAGE_DIR}/meshes/open_manipulator_x"

# Convert package references from factrio_description -> turtlebot3_manipulation_description
convert_xacro() {
  local in_file="$1"
  local out_file="$2"
  sed \
    -e 's|package://factrio_description/|package://turtlebot3_manipulation_description/|g' \
    -e 's|\$(find factrio_description)/urdf/materials.xacro|\$(find turtlebot3_manipulation_description)/gazebo/materials.xacro|g' \
    -e 's|\$(find factrio_description)/urdf/turtlebot3_manipulation_system.ros2_control.xacro|\$(find turtlebot3_manipulation_description)/ros2_control/turtlebot3_manipulation_system.ros2_control.xacro|g' \
    -e 's|\$(find factrio_description)/|\$(find turtlebot3_manipulation_description)/|g' \
    "${in_file}" > "${out_file}"
}

for f in arm_positions.xacro d435.urdf.xacro open_manipulator_x.urdf.xacro project3_cameras.xacro \
         turtlebot3_manipulation.urdf.xacro turtlebot3_waffle_pi.urdf.xacro; do
  convert_xacro "${SRC_DESC}/urdf/${f}" "${STAGE_DIR}/urdf/${f}"
done
convert_xacro "${SRC_DESC}/urdf/materials.xacro" "${STAGE_DIR}/gazebo/materials.xacro"
convert_xacro "${SRC_DESC}/urdf/turtlebot3_manipulation_system.ros2_control.xacro" \
              "${STAGE_DIR}/ros2_control/turtlebot3_manipulation_system.ros2_control.xacro"

cp -a "${SRC_DESC}/meshes/mount/." "${STAGE_DIR}/meshes/mount/"
cp -a "${SRC_DESC}/meshes/open_manipulator_x"/rmx52_link*.stl "${STAGE_DIR}/meshes/open_manipulator_x/"
mkdir -p "${STAGE_DIR}/bringup_cfg"
cp -f "${REPO_ROOT}/ros2_ws/src/factrio_bringup/config/motor_accel_tuning.yaml" "${STAGE_DIR}/bringup_cfg/motor_accel_tuning.yaml"
cp -f "${REPO_ROOT}/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml" "${STAGE_DIR}/bringup_cfg/fastdds_wifi.xml"

echo "[1/2] ${TARGET} 로봇으로 최신 URDF, 충돌 메시 및 바퀴·모터 보정 설정 전송 중..."
tar -C "${STAGE_DIR}" -czf - urdf gazebo ros2_control meshes bringup_cfg | ssh "${TARGET}" '
  set -euo pipefail
  TMP_RX="$(mktemp -d)"
  trap "rm -rf \"${TMP_RX}\"" EXIT
  tar -C "${TMP_RX}" -xzf -

  if [[ -d "$HOME/waffle_mpx" ]]; then
    cp -f "${TMP_RX}/bringup_cfg/fastdds_wifi.xml" "$HOME/waffle_mpx/fastdds_wifi.xml"
    python3 - "${TMP_RX}/bringup_cfg/motor_accel_tuning.yaml" << "PY"
import pathlib, shutil, sys, yaml
tuned = yaml.safe_load(open(sys.argv[1]))["diff_drive_controller"]["ros__parameters"]
for rel in [
    "waffle_mpx/src/turtlebot3_manipulation_bringup/config/hardware_controller_manager.yaml",
    "waffle_mpx/install/turtlebot3_manipulation_bringup/share/turtlebot3_manipulation_bringup/config/hardware_controller_manager.yaml",
]:
    p = pathlib.Path.home() / rel
    if p.exists() and not p.is_symlink():
        bak = pathlib.Path.home() / "waffle_backup" / "hardware_controller_manager.yaml.orig"
        if not bak.exists():
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, bak)
        cfg = yaml.safe_load(p.read_text())
        cfg.setdefault("diff_drive_controller", {}).setdefault("ros__parameters", {}).update(tuned)
        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
  fi

  for DEST in \
    "$HOME/waffle_mpx/src/turtlebot3_manipulation_description" \
    "$HOME/waffle_mpx/install/turtlebot3_manipulation_description/share/turtlebot3_manipulation_description"; do
    if [[ -d "${DEST}" ]]; then
      if [[ ! -d "${DEST}/urdf.bak_pre_wrist" ]]; then
        cp -a "${DEST}/urdf" "${DEST}/urdf.bak_pre_wrist"
      fi
      mkdir -p "${DEST}/urdf" "${DEST}/gazebo" "${DEST}/ros2_control" \
               "${DEST}/meshes/mount" "${DEST}/meshes/open_manipulator_x"
      # Copy without clobbering symlinks when src and install share symlinked files
      for sub in urdf gazebo ros2_control meshes/mount meshes/open_manipulator_x; do
        for item in "${TMP_RX}/${sub}"/*; do
          base="$(basename "${item}")"
          target_file="${DEST}/${sub}/${base}"
          if [[ -L "${target_file}" ]]; then
            real_file="$(readlink -f "${target_file}")"
            cp -f "${item}" "${real_file}"
          else
            cp -f "${item}" "${target_file}"
          fi
        done
      done
      echo "  -> 업데이트 완료: ${DEST}"
    fi
  done

  set +u
  source "$HOME/waffle_mpx/src/tools/lyrical_env.bash"
  set -u
  DESC_SHARE="$(ros2 pkg prefix turtlebot3_manipulation_description)/share/turtlebot3_manipulation_description"
  xacro "${DESC_SHARE}/urdf/turtlebot3_manipulation.urdf.xacro" >/dev/null
  echo "[2/2] 로봇 내부 xacro 파싱 검증 통과! (손목 D435 + Pi Camera V2 TF 준비 완료)"
'

echo "완료! 이제 'sbr' 명령으로 SSH 원격 브링업을 바로 실행하면 새 URDF가 적용됩니다."
