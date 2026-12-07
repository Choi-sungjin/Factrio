#!/bin/bash
set -eo pipefail
export PATH="/opt/pixi/bin:/Users/hsmint/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
PI_V4=$(dscacheutil -q host -a name pa03.local 2>/dev/null | awk '/^ip_address:/{print $2; exit}')
MAC_V4=$(ipconfig getifaddr en0 2>/dev/null || true)
unset ROS_STATIC_PEERS
rm -f /tmp/astra_sim_mode.flag
if [[ -n "${MAC_V4}" && "${MAC_V4}" != "192.0.0.2" && -n "${PI_V4}" ]] && ping -c 1 -W 400 "${PI_V4}" >/dev/null 2>&1; then
  python3 /Users/hsmint/Develop/Astra/astra_console/write_fastdds_peers.py --local "${MAC_V4}" --peers "${PI_V4}" "${MAC_V4}"
  export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
else
  PI_V6=($(dscacheutil -q host -a name pa03.local 2>/dev/null | awk '/^ipv6_address:/{print $2}'))
  PREFIX=""
  if [[ ${#PI_V6[@]} -gt 0 ]]; then
    PREFIX="$(cut -d: -f1-4 <<< "${PI_V6[0]}"):"
  fi
  MAC_V6=($(ifconfig en0 2>/dev/null | awk -v p="${PREFIX}" '/inet6 2/ && !/deprecated/ && !/clat46/ {if (p=="" || index($2, p)==1) print $2}'))
  MAC_LOCAL=("${MAC_V6[@]:0:2}")
  python3 /Users/hsmint/Develop/Astra/astra_console/write_fastdds_peers.py --local "${MAC_LOCAL[@]}" --peers "${PI_V6[@]}" "${MAC_LOCAL[@]}"
fi
export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"

python3 - <<'PY'
import json
with open("/Users/hsmint/Develop/Astra/turtlebot/recycling_robot/config/real.json") as f:
    c = json.load(f)
c["dry_run"] = False
with open("/tmp/astra_real_arm_exec.json", "w") as f:
    json.dump(c, f, indent=2)
PY

pkill -f ros2-daemon 2>/dev/null || true
pkill -f depth_pro2_daemon.py 2>/dev/null || true
pkill -f ros_depth_pro2_bridge.py 2>/dev/null || true
rm -f /tmp/astra_depth_pro2.sock

/opt/pixi/bin/pixi run --manifest-path /Users/hsmint/Develop/Astra/astra_console/depth_pro2_service/pixi.toml \
  python /Users/hsmint/Develop/Astra/astra_console/depth_pro2_service/depth_pro2_daemon.py \
  > /tmp/astra_depth_pro2_daemon.log 2>&1 &
DP2_DAEMON_PID=$!

for _ in $(seq 1 40); do
  [[ -S /tmp/astra_depth_pro2.sock ]] && break
  sleep 0.5
done
echo "[Mac-Control] DepthPro2-B daemon (PID=$DP2_DAEMON_PID) ready."

cd /Users/hsmint/Develop/Astra
exec pixi run bash -c "
set -eo pipefail
set +u
source /Users/hsmint/Develop/Astra/install/setup.bash
set -u
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export DP2_DAEMON_PID=$DP2_DAEMON_PID

python3 /Users/hsmint/Develop/Astra/astra_console/ros_depth_pro2_bridge.py > /tmp/astra_depth_pro2_bridge.log 2>&1 &
DP2_BRIDGE_PID=\$!
ros2 launch turtlebot3_manipulation_moveit_config move_group.launch.py rviz:=false use_sim_time:=false > /tmp/astra_real_arm_movegroup.log 2>&1 &
MG_PID=\$!
ros2 launch recycling_robot real_slam_nav.launch.py > /tmp/astra_real_slam_nav.log 2>&1 &
SLAM_PID=\$!
touch /Users/hsmint/Develop/Astra/astra_mcp_timing.log
pkill -f 'tail -n 0 -F /Users/hsmint/Develop/Astra/astra_mcp_timing.log' 2>/dev/null || true
tail -n 0 -F /Users/hsmint/Develop/Astra/astra_mcp_timing.log &
TAIL_PID=\$!
trap 'kill \$DP2_DAEMON_PID \$DP2_BRIDGE_PID \$MG_PID \$SLAM_PID \$TAIL_PID 2>/dev/null || true; wait \$DP2_BRIDGE_PID \$MG_PID \$SLAM_PID \$TAIL_PID 2>/dev/null || true' EXIT

sleep 4
echo \"[Mac-Control] DepthPro2-B (PID=\$DP2_BRIDGE_PID) + move_group (PID=\$MG_PID) + slam_toolbox/Nav2 (PID=\$SLAM_PID) started. Starting tool_server...\"
echo \"[Mac-Control] Live MCP Call / LLM Inference / Latency Monitor active (/Users/hsmint/Develop/Astra/astra_mcp_timing.log)\"
exec /Users/hsmint/Develop/Astra/install/recycling_robot/lib/recycling_robot/tool_server /tmp/astra_real_arm_exec.json
"
