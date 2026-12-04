#!/usr/bin/env bash
# Re-apply factrio_bringup/config/robot_controllers.yaml to the running base controller
# (diff_drive_controller = factrio_base_controller/GyroDiffDriveController) over DDS: edit the yaml on the
# PC, run `mtune`, test with `mtest` -- no rebuild / bringup restart needed. Works on the PC or the robot.
# The bringup already loads the same file at start, so this is only for live tuning.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"


DEFAULT_YAML="${REPO_ROOT}/ros2_ws/src/factrio_bringup/config/robot_controllers.yaml"
if [[ ! -f "${DEFAULT_YAML}" ]] && command -v ros2 >/dev/null 2>&1; then
  PKG_PREFIX="$(ros2 pkg prefix factrio_bringup 2>/dev/null || true)"
  if [[ -n "${PKG_PREFIX}" && -f "${PKG_PREFIX}/share/factrio_bringup/config/robot_controllers.yaml" ]]; then
    DEFAULT_YAML="${PKG_PREFIX}/share/factrio_bringup/config/robot_controllers.yaml"
  fi
fi
PARAM_FILE="${1:-${DEFAULT_YAML}}"

if [[ ! -f "${PARAM_FILE}" ]]; then
  echo "오류: 파라미터 파일을 찾을 수 없습니다: ${PARAM_FILE}" >&2
  exit 1
fi

if ! ros2 node list 2>/dev/null | grep -qx "/controller_manager"; then
  echo "오류: /controller_manager 노드가 보이지 않습니다. 브링업 및 ROS_DOMAIN_ID 확인이 필요합니다." >&2
  exit 1
fi

echo "[1/3] 베이스 컨트롤러(diff_drive_controller) 비활성화 및 언로드..."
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

# params_file (set by the bringup spawner) stays: the controller loads it first, then the -p values
# below override it, so every key in the PC-side yaml wins.
ros2 param set /controller_manager diff_drive_controller.node_options_args "${NODE_ARGS_YAML}"
ros2 control load_controller diff_drive_controller
ros2 control set_controller_state diff_drive_controller inactive
ros2 control set_controller_state diff_drive_controller active

echo "[3/3] 적용된 가감속·기구 보정 파라미터 및 상태 확인:"
ros2 control list_controllers | grep diff_drive_controller || true
ros2 param dump /diff_drive_controller | grep -E "linear:|angular:|max_|min_|publish_limited_velocity|wheel_|imu_yaw" || true
ros2 topic info /cmd_vel || true
