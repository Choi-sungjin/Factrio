# Loaded at the end of ~/.bashrc, including on PA18 installations with older aliases.
unalias st dr fr jog sp br esc routine 2>/dev/null || :
_pa18_arm() (
    export OPENBLAS_NUM_THREADS=1 ROS_DOMAIN_ID=18 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    if [[ ${ROS_DISTRO:-} != lyrical ]]; then source /opt/ros/lyrical/setup.bash || return; fi
    local release="$HOME/.local/share/factrio-pa18/current"
    if [[ $1 == fr ]]; then shift; exec bash "$release/forward.sh" "$@"; fi
    local script=$1
    shift
    exec /usr/bin/python3 "$release/$script.py" "$@"
)
st()  { _pa18_arm standby "$@"; }
dr()  { _pa18_arm dr "$@"; }
sp()  { /usr/bin/python3 "$HOME/.local/share/factrio-pa18/current/sp.py" "$@"; }
jog() { _pa18_arm jog "$@"; }
routine() { _pa18_arm routine "$@"; }
fr()  { _pa18_arm fr "$@"; }

# PA18 hardware bringup
br() (
    local lock="${XDG_RUNTIME_DIR:-/tmp}/pa18-bringup-$UID.lock"
    local launch='^([^[:space:]]*/)?(python3([.][0-9]+)?[[:space:]]+)?([^[:space:]]*/)?ros2[[:space:]]+launch[[:space:]]+turtlebot3_manipulation_bringup[[:space:]]+robot[.]launch[.]py([[:space:]]|$)'
    exec 9>>"$lock" || return 1
    if ! flock -n 9 || pgrep -u "$UID" -f "$launch" >/dev/null; then
        echo "PA18 브링업이 이미 실행 중이야."
        return 0
    fi
    source "${WAFFLE_MPX_WS:-$HOME/waffle_mpx}/src/tools/lyrical_env.bash" || return 1
    export ROS_DOMAIN_ID=18 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
    exec ros2 launch turtlebot3_manipulation_bringup robot.launch.py mode:=hardware opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 sigterm_timeout:=30
)

# PA18 shutdown
esc() (
    if (( $# )); then
        echo '사용법: esc' >&2
        return 2
    fi
    local launch='^([^[:space:]]*/)?(python3([.][0-9]+)?[[:space:]]+)?([^[:space:]]*/)?ros2[[:space:]]+launch[[:space:]]+turtlebot3_manipulation_bringup[[:space:]]+robot[.]launch[.]py([[:space:]]|$)'
    exec 9>>/tmp/pa18-policy-motion.lock || return 1
    if ! flock -n 9; then
        echo '팔 이동이 끝난 뒤 esc를 다시 입력해.' >&2
        return 1
    fi
    sudo -v || return 1
    if pgrep -u "$UID" -f "$launch" >/dev/null; then
        _pa18_arm standby || {
            echo '대기자세 복귀에 실패해서 전원을 켜 뒀어.' >&2
            return 1
        }
    elif [[ $? != 1 ]]; then
        echo '브링업 상태를 확인할 수 없어 종료를 중단했어.' >&2
        return 1
    fi
    sudo systemctl poweroff
)
