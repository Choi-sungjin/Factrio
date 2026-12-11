# factrio_pi_bringup

Raspberry Pi (`pa03.local`) hardware bringup, local 50 Hz LiDAR emergency-stop guard, and time-sync utilities for the real TurtleBot3 Waffle Pi + OpenManipulator-X robot.

## Included
- `factrio_pi_bringup/pi_lidar_estop.py`: Pi-local zero-Wi-Fi-latency LiDAR bumper corridor guard (`<1 ms` callback override + 50 Hz timer + `/pi_estop/active`).
- `scripts/setup_pi_chrony.sh`: Configures `chrony` (`time.apple.com` + Laptop fallback + `makestep 1.0 -1`) so Pi and Laptop stay synced within `<1 ms` across reboots.

## Pending Live Pi Sync (once Pi `10.2.170.94` is powered on)
Pull the remaining runtime scripts/configs from `pi@10.2.170.94:~/waffle_mpx/` into this package:
- `scripts/start_pi_bringup.sh`, `scripts/stop_pi_bringup.sh`, `scripts/pi_arm_unpark.py`
- `scripts/pi_cam_bridge.py`, `scripts/ros2_cam_compress.py`
- `launch/real_pi_bringup.launch.py`
- `config/hardware_controller_manager.yaml`
