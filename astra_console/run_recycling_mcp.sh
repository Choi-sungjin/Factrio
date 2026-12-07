#!/bin/bash
set -eo pipefail
export PATH="/opt/pixi/bin:/Users/hsmint/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
PI_V4=$(dscacheutil -q host -a name pa03.local 2>/dev/null | awk '/^ip_address:/{print $2; exit}')
MAC_V4=$(ipconfig getifaddr en0 2>/dev/null || true)
unset ROS_STATIC_PEERS
ROS_DISCOVERY_RANGE="SUBNET"
if [[ -f /tmp/astra_sim_mode.flag ]]; then
  unset FASTDDS_DEFAULT_PROFILES_FILE
  export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
  ROS_DISCOVERY_RANGE="LOCALHOST"
elif [[ -n "${MAC_V4}" && "${MAC_V4}" != "192.0.0.2" && -n "${PI_V4}" ]] && ping -c 1 -W 400 "${PI_V4}" >/dev/null 2>&1; then
  python3 /Users/hsmint/Develop/Astra/astra_console/write_fastdds_peers.py --local "${MAC_V4}" --peers "${PI_V4}" "${MAC_V4}"
  export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"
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
  export FASTDDS_DEFAULT_PROFILES_FILE="/tmp/astra_fastdds_peers.xml"
fi
export ROS_DISCOVERY_RANGE
cd /Users/hsmint/Develop/Astra
exec pixi run bash -c '
  set +u
  source /Users/hsmint/Develop/Astra/install/setup.bash
  set -u
  export ROS_DOMAIN_ID=42
  export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_DISCOVERY_RANGE}"
  export RECYCLING_MCP_TIMING_LOG="/Users/hsmint/Develop/Astra/astra_mcp_timing.log"
  export RECYCLING_MCP_TIMING_JSONL="/Users/hsmint/Develop/Astra/astra_mcp_timing.jsonl"
  exec /Users/hsmint/Develop/Astra/install/recycling_robot/lib/recycling_robot/recycling_mcp
'
