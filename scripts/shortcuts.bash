# Robot & workstation shortcuts for Factrio bringup, arm jog/presets, and motor accel/decel tuning.
# Respects your shell's ROS_DOMAIN_ID (never overwrites it).

# Clear any preexisting aliases/functions (including removed `dr`) before defining functions
unalias st dr fr fl hm lk jog cam fxg atest alimit mtune mtest ac re rl rr rot sl br sbr sync_rpi esc 2>/dev/null || true
unset -f dr 2>/dev/null || true

_factrio_find_root() {
    if [[ -n "${FACTRIO_ROOT:-}" && -d "${FACTRIO_ROOT}/ros2_ws" ]]; then
        printf '%s\n' "${FACTRIO_ROOT}"
        return 0
    fi
    local src_dir
    src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd || true)"
    if [[ -n "${src_dir}" && -d "${src_dir}/ros2_ws" ]]; then
        printf '%s\n' "${src_dir}"
        return 0
    fi
    local candidate
    for candidate in \
        "$HOME/Desktop/physical_ai/projects/Factrio" \
        "$HOME/Factrio" \
        "$HOME/Desktop/physical_ai/projects/Factrio/worktrees/hw-jog-motor"; do
        if [[ -d "${candidate}/ros2_ws" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    return 1
}

_factrio_setup_ros_env() {
    if [[ -z "${ROS_DOMAIN_ID:-}" ]]; then
        echo "오류: ROS_DOMAIN_ID가 설정되어 있지 않아. (다른 팀원 로봇과 충돌 방지)" >&2
        echo "  예: export ROS_DOMAIN_ID=58" >&2
        return 1
    fi
    # Do not force rmw_cyclonedds_cpp unless explicitly installed; ROS 2 Lyrical default is rmw_fastrtps_cpp.
    if [[ "${RMW_IMPLEMENTATION:-}" == "rmw_cyclonedds_cpp" ]] && \
       [[ ! -f "/opt/ros/lyrical/lib/librmw_cyclonedds_cpp.so" ]]; then
        unset RMW_IMPLEMENTATION
    fi
    # Campus Wi-Fi blocks UDP multicast and workstation has dual NICs (Ethernet + Wi-Fi):
    # automatically configure unicast static peer to tb3jje.local when running on the PC.
    if [[ "$(hostname)" != "tb3jje" ]]; then
        local rpi_host="tb3jje.local"
        if [[ -f "$HOME/.config/factrio/robot_ssh.conf" ]]; then
            local saved_target
            saved_target="$(cat "$HOME/.config/factrio/robot_ssh.conf" 2>/dev/null || true)"
            if [[ -n "${saved_target}" ]]; then
                rpi_host="${saved_target#*@}"
            fi
        fi
        local rpi_ip
        rpi_ip="$(getent ahostsv4 "${rpi_host}" 2>/dev/null | awk '$1 ~ /^[0-9]+\./ {print $1; exit}' || true)"
        if [[ -z "${rpi_ip}" && "${rpi_host}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
            rpi_ip="${rpi_host}"
        fi
        if [[ -n "${rpi_ip}" ]]; then
            export ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST"
            export ROS_STATIC_PEERS="${rpi_ip}"
            local repo_root
            if repo_root="$(_factrio_find_root)" && [[ -f "${repo_root}/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml" ]]; then
                export FASTDDS_DEFAULT_PROFILES_FILE="${repo_root}/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml"
            fi
            return 0
        fi
    fi
    export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-SUBNET}"
}

_factrio_motion_lock() {
    printf '%s\n' "/tmp/factrio-motion-domain-${ROS_DOMAIN_ID:-default}.lock"
}

_factrio_arm_preset() (
    local preset_name="$1"
    shift || true
    _factrio_setup_ros_env || return 1
    local lock
    lock="$(_factrio_motion_lock)"
    local repo_root
    if repo_root="$(_factrio_find_root)" && [[ -f "${repo_root}/ros2_ws/install/setup.bash" ]]; then
        source /opt/ros/lyrical/setup.bash
        source "${repo_root}/ros2_ws/install/setup.bash"
        exec flock -n -E 75 "${lock}" \
            ros2 run factrio_manipulation arm_jog_node \
            --ros-args --params-file "${repo_root}/ros2_ws/src/factrio_manipulation/config/jog.yaml" \
            -p "preset:=${preset_name}" "$@"
    fi
    if [[ "${preset_name}" == "standby" && -f "$HOME/api_grasp/standby.py" ]]; then
        exec flock -n "${lock}" python3 "$HOME/api_grasp/standby.py"
    elif [[ "${preset_name}" == "forward" && -f "$HOME/api_grasp/saved/forward-clear-EzLA9mDW/fr.sh" ]]; then
        exec bash "$HOME/api_grasp/saved/forward-clear-EzLA9mDW/fr.sh"
    fi
    echo "Factrio 워크스페이스가 아직 빌드되지 않았어 (ros2_ws에서 colcon build 필요)." >&2
    return 1
)

# Arm pose shortcuts (uses Factrio jog.yaml presets; `lk` is the navigation/observation pose)
st() { _factrio_arm_preset standby "$@"; }
fr() { _factrio_arm_preset forward "$@"; }
fl() { _factrio_arm_preset flat "$@"; }
hm() { _factrio_arm_preset home "$@"; }
lk() { _factrio_arm_preset look "$@"; }

# Robot battery voltage from /battery_broadcaster/values (robot bringup). Arm servos drop out near 11.6 V.
bat() {
  local v
  v="$(timeout 8 ros2 topic echo --once --field values /battery_broadcaster/values 2>/dev/null | head -1)"
  if [[ -z "$v" ]]; then echo "battery: no /battery_broadcaster/values (robot bringup 재시작 필요?)" >&2; return 1; fi
  python3 -c "import re,sys; v=[float(x) for x in re.findall(r'[-+]?\d+\.?\d*', sys.argv[1].split('[',1)[-1])]; print(f'battery {v[0]:.2f} V ({v[1]*100 if v[1]<=1 else v[1]:.0f} %)' + ('  <- 11.8 V 미만: 충전/교체' if v[0] < 11.8 else ''))" "$v"
}

# Standalone live Wrist D435 Camera HUD viewer (100% C++, crosshair + floor XY/FoV + joint telemetry)
cam() (
    _factrio_setup_ros_env || return 1
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    if [[ ! -f "${repo_root}/ros2_ws/install/setup.bash" ]]; then
        echo "먼저 ${repo_root}/ros2_ws 에서 colcon build를 실행해." >&2
        return 1
    fi
    source /opt/ros/lyrical/setup.bash
    source "${repo_root}/ros2_ws/install/setup.bash"
    exec ros2 run factrio_manipulation wrist_cam_hud_node "$@"
)

# Foxglove Studio + ROS 2 Bridge + Wi-Fi-safe Camera/Nav2/Mission viewer (`fxg`, `fxg --sim`, `fxg --bag <dir>`)
fxg() (
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    exec bash "${repo_root}/scripts/foxglove.sh" "$@"
)

# Interactive keyboard arm jog (+ automatic C++ live Wrist D435 HUD window when DISPLAY is available; pass --no-cam to disable)
jog() (
    _factrio_setup_ros_env || return 1
    local use_cam=1
    local extra_args=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--no-cam" ]]; then
            use_cam=0
        else
            extra_args+=("$1")
        fi
        shift
    done
    local lock
    lock="$(_factrio_motion_lock)"
    local repo_root
    if repo_root="$(_factrio_find_root)" && [[ -f "${repo_root}/ros2_ws/install/setup.bash" ]]; then
        source /opt/ros/lyrical/setup.bash
        source "${repo_root}/ros2_ws/install/setup.bash"
        if [[ "${use_cam}" -eq 1 && -n "${DISPLAY:-}" ]]; then
            local fifo="/tmp/factrio-jog-keys-${ROS_DOMAIN_ID:-default}-$$.fifo"
            rm -f "${fifo}"
            mkfifo "${fifo}"
            ros2 run factrio_manipulation wrist_cam_hud_node --ros-args -p "key_fifo_path:=${fifo}" >/dev/null 2>&1 &
            local hud_pid=$!
            trap 'kill "${hud_pid}" 2>/dev/null || true; rm -f "${fifo}"' EXIT INT TERM
            flock -n -E 75 "${lock}" \
                ros2 run factrio_manipulation arm_jog_node \
                --ros-args --params-file "${repo_root}/ros2_ws/src/factrio_manipulation/config/jog.yaml" \
                -p "key_fifo_path:=${fifo}" "${extra_args[@]}"
            local rc=$?
            kill "${hud_pid}" 2>/dev/null || true
            wait "${hud_pid}" 2>/dev/null || true
            rm -f "${fifo}"
            return "${rc}"
        fi
        exec flock -n -E 75 "${lock}" \
            ros2 run factrio_manipulation arm_jog_node \
            --ros-args --params-file "${repo_root}/ros2_ws/src/factrio_manipulation/config/jog.yaml" "${extra_args[@]}"
    fi
    if [[ -f "$HOME/api_grasp/jog.py" ]]; then
        exec flock -n -E 75 "${lock}" env OPENBLAS_NUM_THREADS=1 python3 "$HOME/api_grasp/jog.py" "${extra_args[@]}"
    fi
    echo "Factrio 워크스페이스가 아직 빌드되지 않았어." >&2
    return 1
)

# Repeatable arm speed, settling lag & gravity sag calibration sweep (direct C++ ros2 run)
atest() (
    _factrio_setup_ros_env || return 1
    local lock
    lock="$(_factrio_motion_lock)"
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    if [[ ! -f "${repo_root}/ros2_ws/install/setup.bash" ]]; then
        echo "먼저 ${repo_root}/ros2_ws 에서 colcon build를 실행해." >&2
        return 1
    fi
    local ros_args=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == *:=* && "$1" != -* ]]; then
            ros_args+=(-p "$1")
        else
            ros_args+=("$1")
        fi
        shift
    done
    mkdir -p "${repo_root}/logs"
    source /opt/ros/lyrical/setup.bash
    source "${repo_root}/ros2_ws/install/setup.bash"
    exec flock -n -E 75 "${lock}" \
        ros2 run factrio_manipulation arm_speed_tuner_node --ros-args \
        --params-file "${repo_root}/ros2_ws/src/factrio_manipulation/config/arm_tuner.yaml" \
        -p "jog_yaml_path:=${repo_root}/ros2_ws/src/factrio_manipulation/config/jog.yaml" \
        -p "log_dir:=${repo_root}/logs" \
        -p "csv_path:=${repo_root}/logs/arm_tune_latest.csv" \
        -p "summary_yaml_path:=${repo_root}/logs/arm_tune_summary_latest.yaml" \
        "${ros_args[@]}"
)

# Interactive + auto-stall joint & gripper hardware limit finder (Space = instant cable/clearance stop)
alimit() (
    _factrio_setup_ros_env || return 1
    local lock
    lock="$(_factrio_motion_lock)"
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    if [[ ! -f "${repo_root}/ros2_ws/install/setup.bash" ]]; then
        echo "먼저 ${repo_root}/ros2_ws 에서 colcon build를 실행해." >&2
        return 1
    fi
    source /opt/ros/lyrical/setup.bash
    source "${repo_root}/ros2_ws/install/setup.bash"
    exec flock -n -E 75 "${lock}" \
        ros2 run factrio_manipulation arm_limit_tuner_node --ros-args \
        -p "log_dir:=${repo_root}/logs" \
        -p "jog_yaml_path:=${repo_root}/ros2_ws/src/factrio_manipulation/config/jog.yaml" \
        -p "tuner_yaml_path:=${repo_root}/ros2_ws/src/factrio_manipulation/config/arm_tuner.yaml" \
        "$@"
)

# Live-apply factrio_bringup/config/robot_controllers.yaml to the running base controller on your ROS_DOMAIN_ID
mtune() (
    _factrio_setup_ros_env || return 1
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    source /opt/ros/lyrical/setup.bash
    exec bash "${repo_root}/scripts/apply_motor_params.sh" "$@"
)

# Run repeatable trapezoid/step motor acceleration & braking test (direct C++ ros2 run avoids extra launch DDS participant)
mtest() (
    _factrio_setup_ros_env || return 1
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    if [[ ! -f "${repo_root}/ros2_ws/install/setup.bash" ]]; then
        echo "먼저 ${repo_root}/ros2_ws 에서 colcon build를 실행해." >&2
        return 1
    fi
    local ros_args=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == *:=* && "$1" != -* ]]; then
            ros_args+=(-p "$1")
        else
            ros_args+=("$1")
        fi
        shift
    done
    mkdir -p "${repo_root}/logs"
    source /opt/ros/lyrical/setup.bash
    source "${repo_root}/ros2_ws/install/setup.bash"
    exec ros2 run factrio_navigation motor_accel_tuner_node --ros-args \
        --params-file "${repo_root}/ros2_ws/src/factrio_navigation/config/motor_tuner.yaml" \
        -p "csv_path:=${repo_root}/logs/motor_tune_latest.csv" \
        "${ros_args[@]}"
)

# Smooth forward drive along straight line (+0.220 m/s for 2.0 s -> ~42.5 cm calibrated real travel)
ac() {
    mtest profile_mode:=linear_step target_linear_mps:=0.220 cruise_s:=2.0 "$@"
}

# Smooth reverse back along straight line (-0.20 m/s for 2.22 s -> ~41.1 cm calibrated real travel, matched to `ac`)
re() {
    mtest profile_mode:=reverse_step target_linear_mps:=0.20 cruise_s:=2.22 "$@"
}

# Single-session forward + pause + reverse round-trip (uses symmetric +/-0.200 m/s so net travel = 0.000 m!)
rt() {
    mtest profile_mode:=forward_reverse target_linear_mps:=0.200 cruise_s:=1.20 pause_s:=1.0 "$@"
}

# Closed-loop in-place rotation: `rl` (+90 deg left), `rr` (-90 deg right), `rot <deg>` (e.g. `rot 180`)
rl() {
    mtest profile_mode:=turn_angle target_angle_deg:=90.0 "$@"
}

rr() {
    mtest profile_mode:=turn_angle target_angle_deg:=-90.0 "$@"
}

rot() {
    if [[ $# -ge 1 && "$1" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
        local deg="$1"
        [[ "${deg}" == *.* ]] || deg="${deg}.0"
        shift
        mtest profile_mode:=turn_angle "target_angle_deg:=${deg}" "$@"
    else
        mtest profile_mode:=turn_angle "$@"
    fi
}

# Continuous straight -> right curve -> left curve -> straight stop (`sl` default 55 deg, or `sl 90`)
sl() {
    if [[ $# -ge 1 && "$1" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        local deg="$1"
        [[ "${deg}" == *.* ]] || deg="${deg}.0"
        shift
        mtest profile_mode:=slalom "slalom_turn_deg:=${deg}" "$@"
    else
        mtest profile_mode:=slalom "$@"
    fi
}

# Hardware bringup (run on the robot's Raspberry Pi)
br() (
    _factrio_setup_ros_env || return 1
    local lock="${XDG_RUNTIME_DIR:-/tmp}/factrio-bringup-$UID.lock"
    local launch='^([^[:space:]]*/)?(python3([.][0-9]+)?[[:space:]]+)?([^[:space:]]*/)?ros2[[:space:]]+launch[[:space:]]+(turtlebot3_manipulation_bringup|factrio_bringup)[[:space:]]+robot[.]launch[.]py([[:space:]]|$)'
    exec 9>>"$lock" || return 1
    if ! flock -n 9 || pgrep -u "$UID" -f "$launch" >/dev/null; then
        echo "로봇 브링업이 이미 실행 중이야 (ROS_DOMAIN_ID=${ROS_DOMAIN_ID})."
        return 0
    fi
    source "$HOME/waffle_mpx/src/tools/lyrical_env.bash" || return 1
    local repo_root
    repo_root="$(_factrio_find_root)" || return 1
    source "${repo_root}/ros2_ws/install/local_setup.bash" || return 1
    echo "로봇 브링업 시작 (ROS_DOMAIN_ID=${ROS_DOMAIN_ID}, RMW=${RMW_IMPLEMENTATION:-default(fastrtps)})"
    exec ros2 launch factrio_bringup robot.launch.py mode:=hardware opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 \
        color_profile:=424,240,15 depth_profile:=424,240,15 sigterm_timeout:=30
)

# Copy + build the robot-side Factrio packages on the Raspberry Pi (`sync_rpi`, `sync_rpi factrio_bringup`)
sync_rpi() (
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    exec bash "${repo_root}/scripts/sync_robot.sh" "$@"
)

# Remote SSH bringup from your PC (`sbr ubuntu@10.2.150.84` first time, then just `sbr` or `sbr --restart`)
sbr() (
    _factrio_setup_ros_env || return 1
    local repo_root
    repo_root="$(_factrio_find_root)" || {
        echo "Factrio 저장소 경로를 찾지 못했어." >&2
        return 1
    }
    exec bash "${repo_root}/scripts/ssh_bringup.sh" "$@"
)

# Safe Raspberry Pi shutdown (run on the robot's Raspberry Pi)
esc() (
    if (( $# )); then
        echo '사용법: esc' >&2
        return 2
    fi
    _factrio_setup_ros_env || return 1
    local lock
    lock="$(_factrio_motion_lock)"
    local launch='^([^[:space:]]*/)?(python3([.][0-9]+)?[[:space:]]+)?([^[:space:]]*/)?ros2[[:space:]]+launch[[:space:]]+(turtlebot3_manipulation_bringup|factrio_bringup)[[:space:]]+robot[.]launch[.]py([[:space:]]|$)'
    exec 9>>"${lock}" || return 1
    if ! flock -n 9; then
        echo '팔 이동이 끝난 뒤 esc를 다시 입력해.' >&2
        return 1
    fi
    sudo -v || return 1
    if pgrep -u "$UID" -f "$launch" >/dev/null; then
        if [[ -f "$HOME/api_grasp/standby.py" ]]; then
            python3 "$HOME/api_grasp/standby.py" || {
                echo '대기자세 복귀에 실패해서 전원을 켜 뒀어.' >&2
                return 1
            }
        else
            st || {
                echo '대기자세 복귀에 실패해서 전원을 켜 뒀어.' >&2
                return 1
            }
        fi
    elif [[ $? != 1 ]]; then
        echo '브링업 상태를 확인할 수 없어 종료를 중단했어.' >&2
        return 1
    fi
    sudo systemctl poweroff
)

# Auto-apply unicast ROS_STATIC_PEERS in the interactive shell if ROS_DOMAIN_ID is already set
if [[ -n "${ROS_DOMAIN_ID:-}" ]]; then
    _factrio_setup_ros_env >/dev/null 2>&1 || true
fi
