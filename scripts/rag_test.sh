#!/usr/bin/env bash
# C++ cuRobo Smooth-Arc RAG test & live execution runner (`curobo_rag_test`).
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -f "$ROOT/.env" ]; then
  set -a; source "$ROOT/.env"; set +a
fi

source "$ROOT/scripts/ros_env.sh"
if [ -f "$ROOT/scripts/shortcuts.bash" ]; then
  source "$ROOT/scripts/shortcuts.bash"
fi

exec ros2 run factrio_policy curobo_rag_test "$@"
