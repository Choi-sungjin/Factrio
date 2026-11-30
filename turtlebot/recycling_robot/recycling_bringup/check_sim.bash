#!/usr/bin/env bash
# Exercise only an already running Isaac stack on a dedicated ROS domain.
set -euo pipefail
port=${1:-/tmp/astra-recycling-vopencr}
[[ -L $port && $(readlink -f "$port") =~ ^/dev/pts/[0-9]+$ ]] || { echo 'Virtual OpenCR missing' >&2; exit 1; }
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
# The first tool request returns the measured pose and current safety state.
{
  echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"sim-check","version":"1"}}}'
  echo '{"jsonrpc":"2.0","method":"notifications/initialized"}'
  id=1
  call() {
    id=$((id+1))
    jq -nc --arg name "$1" --argjson id "$id" --argjson args "$2" '{jsonrpc:"2.0",id:$id,method:"tools/call",params:{name:$name,arguments:$args}}'
  }
  call get_robot_status '{}'
  call move '{"distance":0.04}'
  call rotate '{"angle":0.12}'
  call reset_arm '{}'
  call open_gripper '{}'
  call close_gripper '{}'
  call move '{"distance":0.4}'
  call stop '{}'
} | ros2 run recycling_robot recycling_mcp | jq -sc '
  map(select(.id>1) | {id,data:(if .error then {success:false,error:.error.message} else (.result.content[-1].text|fromjson) end)}) |
  . as $rows | .[] | {id,success:.data.success,error:.data.error,pose:.data.state.pose},
  (if .id==9 and (($rows | length)!=8 or $rows[0].data.state.dry_run!=false or
     any($rows[]; .data.success != (.id != 8)) or
     any($rows[] | select(.id>=3 and .id<=7); .data.data.executed!=true))
   then error("simulation check failed") else empty end)'
