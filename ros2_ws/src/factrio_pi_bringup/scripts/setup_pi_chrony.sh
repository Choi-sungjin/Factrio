#!/usr/bin/env bash
# Configure chrony on Raspberry Pi so Pi and Laptop stay synced within <1 ms on every reboot.
# Prevents Nav2 "Failed to make progress" / TF extrapolation errors caused by Pi having no RTC battery.
set -euo pipefail

LAPTOP_IP="${1:-10.2.170.77}"
sudo apt-get update && sudo apt-get install -y chrony
sudo tee /etc/chrony/conf.d/astra_time.conf >/dev/null <<EOF
server time.apple.com iburst prefer
server ${LAPTOP_IP} iburst
makestep 1.0 -1
EOF
sudo systemctl restart chrony
sleep 3
chronyc sources -v
