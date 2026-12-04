#!/usr/bin/env bash
# 두뇌 대화 창: ssh -t pa18@pa18.local 'bash ~/factrio_brain_ws/brain_chat.sh'
source "$HOME/Factrio/scripts/ros_env.sh"
source "$HOME/factrio_brain_ws/install/setup.bash"
exec python3 "$HOME/factrio_brain_ws/brain_chat.py"
