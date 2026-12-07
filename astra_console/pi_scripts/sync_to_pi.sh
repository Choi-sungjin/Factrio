#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-pi@pa03.local}"

echo "[sync_to_pi] Syncing unpark/park/bringup scripts to ${TARGET}:~/waffle_mpx/ ..."
scp \
  "${SCRIPT_DIR}/pi_arm_unpark.py" \
  "${SCRIPT_DIR}/pi_arm_park.py" \
  "${SCRIPT_DIR}/start_pi_bringup.sh" \
  "${SCRIPT_DIR}/stop_pi_bringup.sh" \
  "${SCRIPT_DIR}/write_fastdds_peers.py" \
  "${TARGET}:~/waffle_mpx/"

ssh "${TARGET}" "chmod +x ~/waffle_mpx/pi_arm_unpark.py ~/waffle_mpx/pi_arm_park.py ~/waffle_mpx/start_pi_bringup.sh ~/waffle_mpx/stop_pi_bringup.sh ~/waffle_mpx/write_fastdds_peers.py"
echo "[sync_to_pi] Done. On Pi: run ~/waffle_mpx/start_pi_bringup.sh (or --foreground) to start and ~/waffle_mpx/stop_pi_bringup.sh to safely park & stop."
