#!/bin/bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${ROOT}/ros2_ws/src/factrio_mcp/scripts/start_factrio_pc.sh" "$@"
