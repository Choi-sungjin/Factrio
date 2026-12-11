#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/lyrical/setup.bash
source ~/waffle_mpx/install/setup.bash
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
pkill -f "factrio_navigation" 2>/dev/null || true
pkill -f "nav2_container" 2>/dev/null || true
sleep 1
MAP=$(ros2 pkg prefix factrio_navigation)/share/factrio_navigation/maps/project3_arena_real.yaml
PARAMS=$(ros2 pkg prefix factrio_navigation)/share/factrio_navigation/config/nav2_params_pi.yaml
nohup ros2 launch factrio_navigation navigation.launch.xml map:="$MAP" params_file:="$PARAMS" use_sim_time:=false </dev/null >/tmp/pi_nav2.log 2>&1 &
echo $! > /tmp/pi_nav2.pid
echo "[start_pi_nav2] Launched Pi Nav2 PID=$! (log: /tmp/pi_nav2.log)"
