# factrio_pi_bringup

Raspberry Pi hardware bringup, 50 Hz LiDAR e-stop guard, camera bridges, arm park/unpark scripts, chrony time-sync setup, and OpenCR custom firmware for the physical TurtleBot3 Waffle Pi + OpenManipulator-X robot.

## Included Components

- **Launch:** `launch/real_pi_bringup.launch.py` (OpenCR `ros2_control`, LDS-03 `coin_d4_driver`, `pi_d435_bridge`, `pi_cam_bridge`, `ros2_cam_compress`)
- **Nodes / Entry Points (`factrio_pi_bringup`):**
  - `pi_lidar_estop` — Pi-local 50 Hz LiDAR safety e-stop (`<1 ms` zero-override, `±0.195 m` rear corridor)
  - `pi_cam_bridge` — 3rd-floor Pi IMX219 RGB camera bridge
  - `ros2_cam_compress` — Compressed image publisher
  - `pi_arm_park` / `pi_arm_unpark` — Safe arm parking on bringup start/stop
  - `write_fastdds_peers` — Dynamic FastDDS unicast peer XML generator
- **Scripts (`scripts/`):**
  - `build_pi_ws.sh` — One-shot `colcon build` for all Pi hardware + `factrio_pi_bringup` packages
  - `start_pi_bringup.sh` / `stop_pi_bringup.sh` — Start/stop hardware stack + e-stop
  - `setup_pi_chrony.sh` — Configure `chrony` NTP sync (`time.apple.com` + Laptop fallback)
- **Firmware (`firmware/`):**
  - `turtlebot3_manipulation_custom.opencr` — Custom OpenCR firmware binary
- **Hardware ROS 2 Packages (`ros2_ws/src/pi_hardware/`):**
  - `turtlebot3_manipulation_hardware`, `turtlebot3_manipulation_bringup`, `turtlebot3_manipulation_description`
  - `pi_d435_bridge`, `coin_d4_driver`, `dynamixel_sdk`, `topic_based_ros2_control`
  - (`pi_hardware/COLCON_IGNORE` keeps plain laptop `colcon build` clean; `build_pi_ws.sh` explicitly builds them on the Pi.)

## Quick Start on a Fresh Raspberry Pi

```bash
# 1. Configure NTP time sync (prevents Nav2 TF extrapolation errors)
sudo bash ros2_ws/src/factrio_pi_bringup/scripts/setup_pi_chrony.sh

# 2. Build Pi hardware + bringup packages
bash ros2_ws/src/factrio_pi_bringup/scripts/build_pi_ws.sh

# 3. Start robot hardware + 50 Hz LiDAR e-stop
bash ros2_ws/src/factrio_pi_bringup/scripts/start_pi_bringup.sh
```
