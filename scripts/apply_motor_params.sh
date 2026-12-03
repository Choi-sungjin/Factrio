#!/usr/bin/env bash
# Reload diff_drive_controller over DDS using motor_accel_tuning.yaml (works both locally on the
# Raspberry Pi AND remotely from a workstation PC without copying files to the robot!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IF_NEEDED=0
if [[ "${1:-}" == "--if-needed" ]]; then
  IF_NEEDED=1
  shift
fi

DEFAULT_YAML="${REPO_ROOT}/ros2_ws/src/factrio_bringup/config/motor_accel_tuning.yaml"
if [[ ! -f "${DEFAULT_YAML}" ]] && command -v ros2 >/dev/null 2>&1; then
  PKG_PREFIX="$(ros2 pkg prefix factrio_bringup 2>/dev/null || true)"
  if [[ -n "${PKG_PREFIX}" && -f "${PKG_PREFIX}/share/factrio_bringup/config/motor_accel_tuning.yaml" ]]; then
    DEFAULT_YAML="${PKG_PREFIX}/share/factrio_bringup/config/motor_accel_tuning.yaml"
  fi
fi
PARAM_FILE="${1:-${DEFAULT_YAML}}"

if [[ ! -f "${PARAM_FILE}" ]]; then
  echo "오류: 파라미터 파일을 찾을 수 없습니다: ${PARAM_FILE}" >&2
  exit 1
fi

if [[ "${IF_NEEDED}" -eq 1 ]] && ros2 topic list 2>/dev/null | grep -qx "/diff_drive_controller/cmd_vel_out"; then
  echo "[mtune] 이미 가감속·오도메트리 튜닝이 적용되어 있습니다 (skip)."
  exit 0
fi

if ! ros2 node list 2>/dev/null | grep -qx "/controller_manager"; then
  echo "오류: /controller_manager 노드가 보이지 않습니다. 브링업 및 ROS_DOMAIN_ID 확인이 필요합니다." >&2
  exit 1
fi

echo "[1/3] 기존 diff_drive_controller 비활성화 및 언로드..."
if ros2 control list_controllers 2>/dev/null | grep -q "diff_drive_controller"; then
  ros2 control set_controller_state diff_drive_controller inactive 2>/dev/null || true
  ros2 control set_controller_state diff_drive_controller unconfigured 2>/dev/null || true
  ros2 control unload_controller diff_drive_controller
fi

echo "[2/3] 새 파라미터(${PARAM_FILE})를 DDS node_options_args로 주입 및 활성화..."
NODE_ARGS_YAML="$(python3 - "${PARAM_FILE}" <<'PY'
import json, sys, yaml

params = yaml.safe_load(open(sys.argv[1]))["diff_drive_controller"]["ros__parameters"]
args = [
    "-r", "/diff_drive_controller/cmd_vel:=/cmd_vel",
    "-r", "/diff_drive_controller/odom:=/odom",
]
for k, v in params.items():
    args.append("-p")
    if isinstance(v, bool):
        args.append(f"{k}:={'true' if v else 'false'}")
    elif isinstance(v, list):
        inner = ",".join(f"'{x}'" if isinstance(x, str) else str(x) for x in v)
        args.append(f"{k}:=[{inner}]")
    elif isinstance(v, str):
        args.append(f"{k}:={v}")
    else:
        args.append(f"{k}:={v}")
print(json.dumps(args))
PY
)"

ros2 param set /controller_manager diff_drive_controller.params_file "[]"
ros2 param set /controller_manager diff_drive_controller.node_options_args "${NODE_ARGS_YAML}"
ros2 control load_controller diff_drive_controller
ros2 control set_controller_state diff_drive_controller inactive
ros2 control set_controller_state diff_drive_controller active

echo "[3/3] 적용된 가감속·기구 보정 파라미터 및 상태 확인:"
ros2 control list_controllers | grep diff_drive_controller || true
ros2 param dump /diff_drive_controller | grep -E "linear:|angular:|max_|min_|publish_limited_velocity|wheel_separation" || true
ros2 topic info /cmd_vel || true
