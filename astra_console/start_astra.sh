#!/bin/bash
cd /Users/hsmint/Develop/Astra/astra_console
exec /Users/hsmint/.local/bin/codex \
  -C /Users/hsmint/Develop/Astra/astra_console \
  -s read-only \
  -m gpt-6.2-astra \
  -c 'model_reasoning_effort="medium"' \
  -c 'mcp_servers.recycling.command="/bin/bash"' \
  -c 'mcp_servers.recycling.args=["/Users/hsmint/Develop/Astra/astra_console/run_recycling_mcp.sh"]' \
  -c 'mcp_servers.recycling.default_tools_approval_mode="approve"'
