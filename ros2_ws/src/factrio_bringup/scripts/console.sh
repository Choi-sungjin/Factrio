#!/bin/bash
set -eo pipefail

# Start PC stack (if not running) and launch AI mission console.
# Usage:
#   console.sh [mission_agent args...]        # Direct OpenAI Responses API agent (default)
#   console.sh --codex [codex args...]        # Codex CLI console

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MCP_DIR="${SRC_DIR}/factrio_mcp"

DOMAIN_ID="${ASTRA_REAL_ROS_DOMAIN_ID:-42}"
CONTAINER="${ASTRA_SIM_CONTAINER:-astrav2-experiment}"
BIN_MODE="${ASTRA_BIN_MODE:-place_first}"

MODE="agent"
if [[ "${1:-}" == "--codex" ]]; then
  MODE="codex"
  shift
fi

# Ensure PC ROS 2 stack + FastDDS peer XML are running
"${SCRIPT_DIR}/pc.sh"
sleep 2

export ASTRA_LOCAL_DOCKER=1
export ASTRA_WALL_TIME=1
export ASTRA_SIM_CONTAINER="${CONTAINER}"
export ASTRA_SIM_ROS_DOMAIN_ID="${DOMAIN_ID}"
export ASTRA_ROS_LOCALHOST_ONLY=0
export ASTRA_FASTDDS_FILE="/tmp/astra_fastdds_peers.xml"
export ASTRA_BIN_MODE="${BIN_MODE}"

if [[ "${MODE}" == "codex" ]]; then
  cd "${MCP_DIR}/config"
  exec "${HOME}/.local/bin/codex" \
    -C "${MCP_DIR}/config" \
    -s danger-full-access \
    -m "${ASTRA_REAL_MODEL:-gpt-6.2-sol}" \
    -c "model_reasoning_effort=\"${ASTRA_REAL_REASONING:-medium}\"" \
    -c 'service_tier="ultrafast"' \
    -c 'features.shell_tool=false' \
    -c 'mcp_servers.astra_robot.command="/usr/bin/python3"' \
    -c "mcp_servers.astra_robot.args=[\"${MCP_DIR}/factrio_mcp/mcp_server.py\"]" \
    -c 'mcp_servers.astra_robot.env.ASTRA_LOCAL_DOCKER="1"' \
    -c 'mcp_servers.astra_robot.env.ASTRA_WALL_TIME="1"' \
    -c "mcp_servers.astra_robot.env.ASTRA_SIM_CONTAINER=\"${CONTAINER}\"" \
    -c "mcp_servers.astra_robot.env.ASTRA_SIM_ROS_DOMAIN_ID=\"${DOMAIN_ID}\"" \
    -c 'mcp_servers.astra_robot.env.ASTRA_ROS_LOCALHOST_ONLY="0"' \
    -c 'mcp_servers.astra_robot.env.ASTRA_FASTDDS_FILE="/tmp/astra_fastdds_peers.xml"' \
    -c "mcp_servers.astra_robot.env.ASTRA_BIN_MODE=\"${BIN_MODE}\"" \
    -c 'mcp_servers.astra_robot.startup_timeout_sec=30' \
    -c 'mcp_servers.astra_robot.tool_timeout_sec=300' \
    -c 'mcp_servers.astra_robot.default_tools_approval_mode="approve"' \
    "$@"
else
  exec /usr/bin/python3 -u "${MCP_DIR}/factrio_mcp/mission_agent.py" "$@"
fi
