# 코드 주석 실험 기록 (날짜별)

코드 주석에 있던 날짜·실험 회차 근거를 옮겨 둔 문서임. 코드 주석에는 "왜 이 값·동작인가"만 남기고, 언제·어느 회차에서 무엇을 보고 바꿨는지는 여기서 찾음.

- 항목마다 **이유**(무슨 문제를 봤는지)와 **한 일**(무엇을 바꿨는지), 아래에 위치와 원래 주석(영어 원문)을 둠
- 위치: 정리 직전 작업 트리 기준 `파일:줄` (브랜치 `model/gemini-robotics-er-2`, 커밋 `55a3df9` + 미커밋 변경). 정리 후 줄 번호는 조금 다를 수 있음
- 회차 표기: `real 20261209-115209` = `logs/real_runs/20261209-115209/`, `Isaac 20261208-153938` = `logs/isaac_runs/20261208-153938/`, `run_1796611327` = 유닉스 시각 회차 ID(KST로 날짜 환산), `real_1207_1417` = 12/07 14:17 bag
- 한 항목이 여러 날짜를 언급하면 각 날짜에 모두 넣음. 날짜 없이 번호만 있는 것(Isaac run 22, scenario S18 등)은 맨 아래 "날짜 미상"
- SmolVLA(VLA 정책) 관련 항목은 이 문서에서 뺌

## 목차

- [2026-12-02](#2026-12-02) — 6건
- [2026-12-03](#2026-12-03) — 4건
- [2026-12-04](#2026-12-04) — 21건
- [2026-12-05](#2026-12-05) — 6건
- [2026-12-06](#2026-12-06) — 6건
- [2026-12-07](#2026-12-07) — 30건
- [2026-12-08](#2026-12-08) — 43건
- [2026-12-09](#2026-12-09) — 52건
- [2026-12-10](#2026-12-10) — 22건
- [2026-12-11](#2026-12-11) — 21건
- [2026-12-12](#2026-12-12) — 12건
- [날짜 미상](#날짜-미상) — 11건

## 2026-12-02

### `robot_controllers.yaml:31-37`

- 이유: 바퀴 오도메트리 거리·회전이 실제와 안 맞음
- 한 일: 줄자 직진 2회·IMU 기준 ±90° 회전으로 바퀴 반경 배율 0.9658, 바퀴 간격 배율 1.0122 보정함
- 위치: `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml:31-37`
- 함께 언급된 날짜: 2026-12-02, 2026-12-03

<details><summary>원래 주석</summary>

```
# Calibrated on 2.550 kg Wrist-D435 robot:
# - Straight tape measure (2026-12-03, 2 unsaturated runs at 0.220 m/s):
#     Run 2: real 0.420 m vs odom 0.41355 m (at 0.9517) -> 0.9665
#     Run 3: real 0.425 m vs odom 0.41909 m (at 0.9517) -> 0.9651
#     Mean radius multiplier = 0.9658 (r_eff = 31.87 mm, +/-0.3 mm repeatability)
# - +/-90 deg spin vs IMU (2026-12-02): ratio (r_mult / sep_mult) = 1 / 1.0480 -> sep_mult = 1.0480 * 0.9658 = 1.0122
#   (with gyro odometry the separation only matters for wheel commands and the pre-bias window)
```

</details>

### `jog.yaml:11`

- 이유: URDF 관절 한계와 실제 팔 한계가 다름
- 한 일: `alimit`로 손목 D435·Pi 카메라 단 상태의 실제 관절 한계 측정해 jog 설정에 넣음
- 위치: `ros2_ws/src/factrio_manipulation/config/jog.yaml:11`

<details><summary>원래 주석</summary>

```
# Measured real hardware limits [rad] with Wrist-D435 + Pi Camera V2 (2026-12-02 `alimit`)
```

</details>

### `pick.yaml:10`

- 이유: 그리퍼 최대 열림 값이 부정확
- 한 일: `alimit`로 실측 0.0197 m, 0.5 mm 여유 둬 0.0192 m로 정함
- 위치: `ros2_ws/src/factrio_manipulation/config/pick.yaml:10`

<details><summary>원래 주석</summary>

```
gripper_open_m: 0.0192      # Measured max open (0.0197 m - 0.5 mm margin, 2026-12-02 `alimit`)
```

</details>

### `pick.yaml:17-19`

- 이유: 팔을 뻗으면 중력으로 끝점이 처짐
- 한 일: 서보 컴플라이언스(k_sag)와 차체·타이어 처짐(0.0222 m/Nm) 실측해 Z 자동 보정 넣음
- 위치: `ros2_ws/src/factrio_manipulation/config/pick.yaml:17-19`

<details><summary>원래 주석</summary>

```
# Automatic gravity-sag Z compensation calibrated on real hardware (2026-12-02/03):
#   - k_sag_rad_per_nm: Dynamixel P-gain compliance (-20.9 mm at flat 300 mm reach)
#   - structural_sag_z_per_nm: Waffle plate/bracket + front tire compression (-26.6 mm / 1.196 N*m = 0.0222 m/Nm)
```

</details>

### `gpt_action.yaml:88`

- 이유: gpt_action 그리퍼 열림 값도 실측과 맞춰야 함
- 한 일: `alimit` 실측 0.0192 m 반영함
- 위치: `ros2_ws/src/factrio_policy/config/gpt_action.yaml:88`

<details><summary>원래 주석</summary>

```
gripper_open: 0.0192          # measured max open (2026-12-02 `alimit`)
```

</details>

### `action_adapter.hpp:27-30`

- 이유: 실측 관절 범위 안이어도 URDF 한계 밖이면 컨트롤러가 꺼짐(joint2 1.511 > 1.5)
- 한 일: 실측 한계와 URDF 한계의 교집합만 허용하도록 어댑터 한계 정함
- 위치: `ros2_ws/src/factrio_policy/include/factrio_policy/action_adapter.hpp:27-30`
- 함께 언급된 날짜: 2026-12-02, 2026-12-09

<details><summary>원래 주석</summary>

```
// Measured real hardware joint limits (rad) with Wrist-D435 + Pi Camera V2 (2026-12-02 `alimit`), intersected with
// the ros2_control / URDF limits (factrio_description arm_positions.xacro: joint2 <= 1.5, joint3 >= -1.5): a pose
// inside the measured range but outside the URDF one is clamped by controller_manager, and an actual position
// past it deactivates arm_controller (real 20261209-101240, joint2 1.511 > 1.5)
```

</details>

## 2026-12-03

### `robot_controllers.yaml:31-37`

- 이유: 바퀴 오도메트리 거리·회전이 실제와 안 맞음
- 한 일: 줄자 직진 2회·IMU 기준 ±90° 회전으로 바퀴 반경 배율 0.9658, 바퀴 간격 배율 1.0122 보정함
- 위치: `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml:31-37`
- 함께 언급된 날짜: 2026-12-02, 2026-12-03

<details><summary>원래 주석</summary>

```
# Calibrated on 2.550 kg Wrist-D435 robot:
# - Straight tape measure (2026-12-03, 2 unsaturated runs at 0.220 m/s):
#     Run 2: real 0.420 m vs odom 0.41355 m (at 0.9517) -> 0.9665
#     Run 3: real 0.425 m vs odom 0.41909 m (at 0.9517) -> 0.9651
#     Mean radius multiplier = 0.9658 (r_eff = 31.87 mm, +/-0.3 mm repeatability)
# - +/-90 deg spin vs IMU (2026-12-02): ratio (r_mult / sep_mult) = 1 / 1.0480 -> sep_mult = 1.0480 * 0.9658 = 1.0122
#   (with gyro odometry the separation only matters for wheel commands and the pre-bias window)
```

</details>

### `trash_search.yaml:7`

- 이유: 멀리 있는 캔이 너무 작아 검출이 안 됨
- 한 일: 시뮬 검출 한계(424×240에서 53 mm 캔 13 px) 기준 최대 거리 1.24 m로 둠
- 위치: `ros2_ws/src/factrio_perception/config/trash_search.yaml:7`

<details><summary>원래 주석</summary>

```
max_range_m: 1.24            # 13 px for a 53 mm can at 424x240 (sim 2026-12-03 detection limit)
```

</details>

### `gpt_action.yaml:31`

- 이유: URDF 카메라 위치·cuRobo RAG 설정이 바뀜
- 한 일: 커밋 `1d92075` 기준 설정으로 갱신함
- 위치: `ros2_ws/src/factrio_policy/config/gpt_action.yaml:31`

<details><summary>원래 주석</summary>

```
# Latest Project 3 URDF camera & C++ cuRobo Smooth-Arc RAG settings (2026-12-03 `1d92075`)
```

</details>

### `curobo_rag_db.hpp:26-29`

- 이유: RAG 궤적 계산이 최신 URDF·처짐과 맞아야 함
- 한 일: 최신 URDF(`1d92075`/`612865b`) 해석 기구학 + 처짐 보정 반영함
- 위치: `ros2_ws/src/factrio_policy/include/factrio_policy/curobo_rag_db.hpp:26-29`

<details><summary>원래 주석</summary>

```
// Exact analytical kinematics for the latest Factrio URDF (`1d92075` / `612865b`):
//   - 4-DOF OpenMANIPULATOR-X on Waffle Pi (`base_link` frame)
//   - Eye-in-Hand RealSense D435 `camera_color_optical_frame` on `link5 -> wrist_bracket` (+30 deg)
//   - 2026-12-03 calibrated servo (`k_sag`) + structural (`0.0222 m/Nm`) Z sag lift
```

</details>

## 2026-12-04

### `gyro_diff_drive_controller.hpp:1-6`

- 이유: 카펫 위 제자리 회전에서 바퀴 오도메트리가 회전을 4.2 % 과대 계산
- 한 일: 회전은 OpenCR 자이로, 직진은 바퀴 엔코더로 계산하는 GyroDiffDriveController 만듦
- 위치: `ros2_ws/src/factrio_base_controller/include/factrio_base_controller/gyro_diff_drive_controller.hpp:1-6`

<details><summary>원래 주석</summary>

```
// ros2_control diff-drive controller for the Waffle Pi base (drop-in for diff_drive_controller):
//   ~/cmd_vel (TwistStamped) -> limited (v, w) -> left/right wheel velocity commands
//   odometry: forward travel from the wheel encoders, rotation from the IMU gyro z
//   publishes ~/odom (nav_msgs/Odometry) and odom -> base_footprint on /tf
// Why: measured 2026-12-04 on the real arena carpet, in-place turns: wheel odometry over-counted
// rotation by 4.2 % (ccw) / 0.5 % (cw), the OpenCR gyro by 0.8 % / 0.2 % (lidar reference).
```

</details>

### `robot_controllers.yaml:1-8`

- 이유: 모터 보정값이 로봇 쪽 파일에 흩어져 있음
- 한 일: 로봇 컨트롤러 설정을 Factrio로 옮겨 단일 출처로 만들고 베이스 컨트롤러를 자이로 방식으로 교체함
- 위치: `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml:1-8`

<details><summary>원래 주석</summary>

```
# Robot ros2_control controllers for `ros2 launch factrio_bringup robot.launch.py`.
# Single source for the base calibration and limits (was motor_accel_tuning.yaml); `mtune` re-applies
# this file live (scripts/apply_motor_params.sh).
# Copied from the robot's ~/waffle_mpx turtlebot3_manipulation_bringup/config/hardware_controller_manager.yaml
# (2026-12-04, motor-tuned multipliers and limits), with the base controller swapped for
# factrio_base_controller/GyroDiffDriveController: same controller name, same /cmd_vel and /odom
# topics, but odometry rotation comes from the OpenCR gyro (wheel odometry over-counted in-place turns
# by 4.2 % ccw / 0.5 % cw on the arena carpet; gyro 0.8 % / 0.2 %, see logs/odom_imu/).
```

</details>

### `robot_controllers.yaml:77-79`

- 이유: 자이로 배율도 회전 방향별로 오차 있음
- 한 일: LiDAR 기준 회전량 대비 자이로 회전량으로 방향별 배율 구하고 확인 주행으로 오차 -0.3 % / -0.1 % 확인함
- 위치: `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml:77-79`

<details><summary>원래 주석</summary>

```
# gyro scale per turn direction = lidar turn / gyro turn, in-place turns on the arena carpet
# (logs/odom_imu/20261204-120010.csv: ccw 1083.6/1094.7 deg over 2 turns, cw 1435.8/1442.1 deg over 4;
#  check run 20261204-121003.csv: odom vs lidar -0.3 % ccw, -0.1 % cw)
```

</details>

### `mission_node.cpp:344-347`

- 이유: 쓰레기·칸막이 옆에서 회전하다 뒷모서리가 걸리면 빠져나올 수 없음
- 한 일: 후방 띠(지도·쓰레기·/scan)가 비었을 때만 짧게 직진 후진 후 같은 목표 재전송하도록 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:344-347`

<details><summary>원래 주석</summary>

```
// ---- limited reverse recovery (2026-12-04): Nav2 stays forward-only (vx_min 0, no BackUp). When a leg fails
// (rear corner caught while turning next to trash / a divider), back straight up at most nav_reverse_m, only
// if the band swept behind the footprint (+ margin) is free on /map, holds no known trash disc and no current
// /scan point; the band is re-checked on /scan every cycle while moving. Then the same goal is sent again.
```

</details>

### `mission_node.cpp:4064-4068`

- 이유: 목표 자세 옆면이 위험 셀에 닿으면 Nav2가 매초 재계획만 반복
- 한 일: 목표 발자국이 위험 셀에 닿는지 검사하는 함수 추가함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4064-4068`

<details><summary>원래 주석</summary>

```
// true when the footprint rectangle at (x, y, yaw), grown by goal_wall_margin_m, covers a lethal cell of the
// global costmap (walls + LiDAR obstacles + trash discs; /map walls when no costmap has arrived). Nav2's
// ValidatePath checks the full footprint at every path pose (max_cost 254): a goal whose side touches a lethal
// cell makes every plan invalid at its last pose -> replanned every second, MPPI soft resets (Isaac
// run_1796388466: V2 moved next to a LiDAR obstacle that /map does not have).
```

</details>

### `mission_node.cpp:4120-4124`

- 이유: 전진만 하는 로봇이 회전 못 하는 자리에 서면 못 빠져나옴
- 한 일: 목표 지점 회전 원이 위험 셀에 닿는지 검사함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4120-4124`

<details><summary>원래 주석</summary>

```
// true when the in-place rotation circle (circumscribed radius + goal_wall_margin_m) at (x, y) covers a lethal
// global-costmap cell (wall / LiDAR obstacle). A forward-only robot that stops where it cannot turn has no way
// out (Isaac run_1796390720: target_1 approach point next to a LiDAR obstacle -> "no valid path" from there).
// distance from (x, y) to the nearest lethal global-costmap cell (walls, LiDAR obstacles, trash), capped at
// `limit`; `limit` without a costmap
```

</details>

### `mission_node.cpp:5574-5580`

- 이유: 접근 후 22 cm 자리는 회전 원 안이라 대상이 남으면 못 나옴
- 한 일: 접근한 직선을 그대로 되돌아 나오게 함. 집기 성공 시엔 회전 원이 빌 만큼만 후진(실측 222 / 184 mm)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5574-5580`
- 함께 언급된 날짜: 2026-12-04, 2026-12-08

<details><summary>원래 주석</summary>

```
// After the approach controller drove in from the Nav2 stop, back out along the same line (the floor it just
// crossed) by the distance it moved, capped at approach_retrace_max_m. It ends 22 cm from the target otherwise:
// inside the 26 cm turning circle, and a forward-only robot cannot leave if the target stays (failed / skipped)
// (Isaac run_1796390720: 13 "no valid path" plans in a row after a failed pick).
// minimal (after a successful pick: the item is in the gripper, its disc is off the costmap): only as far back as the
// turning circle needs to be clear of lethal cells, 0 when it is clear here (real 2026-12-08: 222 / 184 mm backed
// after both picks, ~5 s each; reviewed with GPT). Failed / skipped targets stay on the floor: the full retrace.
```

</details>

### `nav2_params.yaml:219-220`

- 이유: 1.4 m 기준이면 경기장 구간(~1 m) 전체를 목표 방향 직진으로 달려 쓰레기를 가로지름
- 한 일: 목표 방향 비평 거리 1.4 → 0.35 m로 줄임
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:219-220`

<details><summary>원래 주석</summary>

```
threshold_to_consider: 0.35   # 1.4 -> 0.35 (2026-12-04): arena legs are ~1 m, so 1.4 made every leg a
# straight run at the goal across trash (Isaac trace: heading = goal bearing)
```

</details>

### `nav2_params.yaml:225`

- 이유: 0.5 m에선 MPPI가 목표 옆 19 cm에서 멈춤
- 한 일: 목표 자세 정렬은 거의 도착한 뒤(0.15 m)에만 하도록 함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:225`

<details><summary>원래 주석</summary>

```
threshold_to_consider: 0.15  # 0.5 stalled MPPI 19 cm beside the goal (trace 2026-12-04 10:23): align heading only once in place
```

</details>

### `nav2_params.yaml:235-236`

- 이유: 253이면 MPPI가 Lattice 경로에서 덜 돌아 쓰레기 쪽으로 감
- 한 일: near_collision_cost 253 → 254
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:235-236`

<details><summary>원래 주석</summary>

```
near_collision_cost: 254   # 253 -> 254 (2026-12-04): with consider_footprint, a footprint over INSCRIBED cells
# is not near collision; 253 made MPPI under-turn off the Lattice plan into trash
```

</details>

### `nav2_params.yaml:360`

- 이유: SmacPlannerLattice는 기본 동작 격자(5 cm)가 필요
- 한 일: costmap 해상도 0.025 → 0.05 m
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:360`

<details><summary>원래 주석</summary>

```
resolution: 0.05            # 0.025 -> 0.05 (2026-12-04): SmacPlannerLattice needs the primitives' grid (5 cm)
```

</details>

### `nav2_params.yaml:450-453`

- 이유: Navfn은 점으로 계획해서 쓰레기 옆 회전 지점에 뒷모서리가 걸려 21 cm 앞에서 멈춤
- 한 일: SmacPlannerLattice로 바꿔 차체 전체로 회전 가능한 곳에서만 돌게 함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:450-453`

<details><summary>원래 주석</summary>

```
# NavfnPlanner -> SmacPlannerLattice (2026-12-04). Navfn plans a point: around floor trash it put the turn of a
# path where the 26 cm rear corner could not swing past the trash (Isaac run_1796389551: stuck 21 cm from the
# disc edge, "Failed to make progress"). Lattice expands diff-drive primitives (incl. turn in place) and checks
# the full footprint along them, so a plan only turns where the body fits. Forward only (no reverse sensing).
```

</details>

### `nav2_params.yaml:541`

- 이유: Wi-Fi TF 지연 0.2-0.3 s 때문에 스캔이 무효 처리되어 멈췄다 갔다 함
- 한 일: transform_tolerance 0.5 s로 늘림
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:541`

<details><summary>원래 주석</summary>

```
transform_tolerance: 0.5   # Wi-Fi TF lag 0.2-0.3 s (12/04): 0.2 made the scan "invalid source" -> stop-and-go
```

</details>

### `trash_mark_layer.cpp:1-20`

- 이유: LiDAR 높이(142 mm)보다 낮은 쓰레기는 장애물로 안 보여 Nav2가 위로 계획함
- 한 일: 카메라로 찾은 쓰레기를 costmap에 원판으로 그리는 TrashMarkLayer 만듦
- 위치: `ros2_ws/src/factrio_navigation/src/trash_mark_layer.cpp:1-20`

<details><summary>원래 주석</summary>

```
// Nav2 costmap layer: floor trash marked by the camera search -> lethal discs in the costmap.
//
// The LiDAR plane is 142 mm above the floor, so a standing 250 mL can (133 mm) and anything lying down
// is invisible to the obstacle layer (measured on the real robot and in Isaac, 2026-12-04; a standing
// PET bottle shows only 2 beams at 0.55 m). Without this layer Nav2 plans straight over the trash.
//
// Input: factrio_interfaces/TrashTargets (the merged registry, map frame). Every message replaces the
// whole set, so a picked / deleted target disappears on the next update. Each target becomes a lethal
// disc of radius r = max(length, width) / 2 + padding_m, ringed by INSCRIBED cost out to r + clearance_m
// (robot inscribed radius), then a cost slope (INSCRIBED-1) * exp(-cost_scaling_factor * (d - R)) out to
// R + gradient_m. Without the slope the cost dropped to 0 right at R, so Navfn (a point) planned along that
// edge while MPPI / path validation (the 26 cm footprint) rejected it: paths reset every second and MPPI
// soft-reset in place. The slope keeps paths off trash where there is room, still lets them through gaps. Trash is
// low and is approached on purpose, so it does NOT get the wall inflation (0.27-0.30 m), which closed
// whole corridors between items. Targets whose status is in skip_status (picked, approaching = the one
// being driven to right now) are not drawn.
// The layer has no grid of its own: discs are re-drawn into the master grid every cycle (never lowering
// a cost), and the update bounds cover the previous discs too so removed ones are cleared.
//
// Plugin order: [..., obstacle/voxel layer, inflation_layer, trash_layer] (after inflation on purpose).
```

</details>

### `trash_search.yaml:19`

- 이유: 1 m 넘는 곳의 가짜 덩어리(바닥 노이즈)가 후보로 잡힘
- 한 일: 먼 덩어리는 최소 점 수 140으로 올림(실제 쓰레기는 405점 이상)
- 위치: `ros2_ws/src/factrio_perception/config/trash_search.yaml:19`
- 함께 언급된 날짜: 2026-12-04, 2026-12-08

<details><summary>원래 주석</summary>

```
far_min_blob_pts: 140        # (real 2026-12-08/10), real trash >= 405 pts beyond 1 m (12/04 captures)
```

</details>

### `trash_search.yaml:26`

- 이유: 칸막이 끝이 지도 선에서 7-10 cm 떨어져 검출됨
- 한 일: 벽·칸막이 근처 덩어리 제외 여유를 12 cm로 둠
- 위치: `ros2_ws/src/factrio_perception/config/trash_search.yaml:26`

<details><summary>원래 주석</summary>

```
# (real captures 2026-12-04: divider ends detected 7-10 cm off the map line)
```

</details>

### `trash_detector.hpp:80-82`

- 이유: D435가 세워진 물체 앞면을 광선 방향으로 늘려 읽음(69 mm 종이팩이 207 mm)
- 한 일: 세워진 물체 발자국은 광선에 수직인 폭으로 계산함
- 위치: `ros2_ws/src/factrio_perception/include/factrio_perception/trash_detector.hpp:80-82`
- 함께 언급된 날짜: 2026-12-04, 2026-12-08

<details><summary>원래 주석</summary>

```
// taller blobs are upright items (can, standing carton/PET): their footprint is the extent across the camera ray.
// Along the ray the D435 (emitter off) stretches the front face into a level surface at the top height: a standing
// carton 69 mm across read 207 mm along the ray (12/04 capture), a standing can 212 mm (2026-12-08 run)
```

</details>

### `trash_search_node.cpp:107-108`

- 이유: 주행 중 카메라 프레임이 Wi-Fi를 막아 odom·scan이 끊김
- 한 일: 촬영할 때만 /rgbd/frame을 구독하고 쉬면 끊도록 함
- 위치: `ros2_ws/src/factrio_perception/src/trash_search_node.cpp:107-108`

<details><summary>원래 주석</summary>

```
// /rgbd/frame over Wi-Fi only around captures: subscribed on the first ~/capture, dropped after
// frame_idle_s without one, so nothing streams while the robot drives (odom / scan got dropped, 12/04)
```

</details>

### `trash_search_node.cpp:224-229`

- 이유: RPi-PC 시계 차·Wi-Fi 지연으로 TF가 '미래 외삽' 오류(1.0-4.7 s)
- 한 일: 촬영 시각 TF → map→odom 최신 → 정지 상태면 최신 TF 순으로 대체하게 함
- 위치: `ros2_ws/src/factrio_perception/src/trash_search_node.cpp:224-229`

<details><summary>원래 주석</summary>

```
// map <- frame at the frame stamp. The frame (RPi clock) can be newer than the last map-chain TF on the PC
// (RPi-PC clock skew / Wi-Fi delay; 12/04 log: "extrapolation into the future", 1.0-4.7 s), so:
//   1. whole chain at the stamp
//   2. map -> odom latest (slow AMCL correction, as Nav2 does) * odom -> frame at the stamp
//   3. odom -> frame latest too, only if it is <= max_tf_lag_s from the stamp: the mission captures
//      with base and arm still (wait_arm_still), so the latest robot TF is the same pose
```

</details>

### `gpt_action.yaml:11`

- 이유: 12/04부터 통 위치가 랜덤
- 한 일: gpt_action은 고정 통 좌표를 쓰지 않고 mission_node가 통을 찾게 함
- 위치: `ros2_ws/src/factrio_policy/config/gpt_action.yaml:11`

<details><summary>원래 주석</summary>

```
# numbers; bins are placed at random since 12/04, mission_node finds them)
```

</details>

### `gemini_action_node.cpp:199-204`

- 이유: 누운 물체를 집을 때 그리퍼 폭 판단에 URDF 값(80 mm)이 실제와 다름
- 한 일: 자로 손가락 간격 실측(69 mm)해 그리퍼 폭 식을 바꿈
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:199-204`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:198-203`

<details><summary>원래 주석</summary>

```
// lying objects: the jaws (no wrist roll) close across joint1 -> object. Wider than grip_max_width()
// across that direction -> "pick_bad_orientation" (the mission re-approaches along the long axis).
// finger gap = grip_gap_zero_m + 2 * joint: measured 69 mm between the fingertip inner faces at joint 0.0192
// (ruler, 2026-12-04) -> 0.069 - 2 * 0.0192 = 0.0306 (URDF says 0.042 / 80 mm: does not match the real
// gripper). The fingers have to come down past the object with ~3 mm each side (Turtle Ninja target_clear)
// -> 6 mm clearance
```

</details>

## 2026-12-05

### `mission_node.cpp:434-435`

- 이유: 배터리로 Isaac을 돌리면 0.12배속이라 결과가 무의미
- 한 일: 시작 때 /clock 속도를 재서 min_clock_rate 미만이면 시작 거부함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:434-435`

<details><summary>원래 주석</summary>

```
// /clock rate (ROS / wall time) measured at the start: below min_clock_rate the run is refused (0 = off). Isaac
// on battery ran at 0.12x (run_1796399664 discarded); the measured rate goes into the START event.
```

</details>

### `nav2_params.yaml:123-124`

- 이유: Simple 진행 검사는 이동량만 봐서 목표에서 제자리 회전 중 10 s 뒤 실패 처리
- 한 일: PoseProgressChecker로 바꿔 회전도 진행으로 인정함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:123-124`

<details><summary>원래 주석</summary>

```
# Simple -> Pose (2026-12-05): Simple counts only translation, so turning in place to the goal yaw (a few
# cm from the goal) aborted with "Failed to make progress" after 10 s (Isaac run_1796442102 bin_look_0).
```

</details>

### `pi_camera_relay_node.cpp:102-104`

- 이유: 태그 크기를 종이 크기(60 mm)로 넣어 거리가 1.25배 길게 나옴(통이 16-17 cm 뒤로 등록)
- 한 일: 검은 사각형 크기 48 mm로 고침
- 위치: `ros2_ws/src/factrio_perception/src/pi_camera_relay_node.cpp:102-104`

<details><summary>원래 주석</summary>

```
// solvePnP uses the black square's corners: tutor assets (project3_isaac_assets tools/make_tags.py) print the
// tag 60 mm with a 1-cell white quiet zone -> black square 48 mm (6 mm cells). 0.060 (the paper size) made
// every tag distance 1.25x too long (Isaac 2026-12-05: bins registered 16-17 cm behind their position).
```

</details>

### `gemini_action_node.cpp:1980-1985`

- 이유: 놓은 뒤 depth 점 수 확인은 통 벽·바닥 때문에 빈 통도 통과
- 한 일: 놓은 뒤 새 손목 영상을 GPT에 보여 통 안에 들어갔는지 판정하게 함(점 수는 기록만)
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:1980-1985`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:2000-2005`

<details><summary>원래 주석</summary>

```
// Step 5 (AGENTS.md mandatory): After `do_place(true)` opens jaws & retracts to `pose_look`,
// capture a FRESH unobstructed Wrist-D435 RGB-D frame and measure 3D placement inside the bin cavity!
// Step 5 placement check by a fresh wrist image of the bin after release + retract: GPT decides whether the
// released item lies inside the bin. The depth count below is logged only: the bin's own walls and floor give
// >10k points in the cavity box, so it passed with nothing released (Isaac run_1796443963: the bottle had
// slipped out before, still "CONFIRMED 10885 pts"). Frame + raw answer saved as <time>_place.{jpg,json}.
```

</details>

### `openai_ws.cpp:38-39`

- 이유: 한동안 쉰 연결로 요청하면 응답이 영영 안 옴(3-4분 대기 후 멈춤)
- 한 일: 오래 쉰 연결은 다음 요청 전에 새로 맺도록 함
- 위치: `ros2_ws/src/factrio_policy/src/openai_ws.cpp:38-39`

<details><summary>원래 주석</summary>

```
// A connection idle this long is renewed before the next request: an idle socket dropped on the way (NAT,
// server) swallowed the request and nothing ever came back (Isaac 2026-12-05/06: hung after 3-4 min idle).
```

</details>

### `run_isaac_arena.py:318-321`

- 이유: 시뮬 그리퍼 사이 빨간 TCP 표시를 GPT가 물체로 인식(HOLD, 가짜 놓기 확인)
- 한 일: 시뮬 렌더에서만 그 표시를 숨김
- 위치: `sim/launch/run_isaac_arena.py:318-321`

<details><summary>원래 주석</summary>

```
# OMX URDF end_effector_link: a red 10 mm TCP marker box between the fingers (RViz aid, nothing on the real
# robot). Rendered in front of the wrist camera it read as an object to GPT: "bottle or red block?" HOLDs and
# a bin place "confirmed" by the marker (Isaac 2026-12-05). Hide it in the sim renders only.
# The importer merges the fixed end_effector_link into link5: the marker is a Cube bound to the "red" material.
```

</details>

## 2026-12-06

### `mission_node.cpp:10068-10069`

- 이유: 칸막이와 옆 통 사이(~0.48 m)는 회전 공간이 없고 Nav2도 후진으로 못 나옴
- 한 일: 통 칸에서는 들어온 길로 직접 후진해 나오게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10068-10069`

<details><summary>원래 주석</summary>

```
// back out the way it came in: a bin slot between the divider and the next bin (~0.48 m) has no room to
// turn in place, and Nav2 could not back out of it on its own (Isaac pocket trials 2026-12-06)
```

</details>

### `mission_node.cpp:4477-4478`

- 이유: 운반 중 물체가 빠져도 몰랐음(통에 도착해서야 없음)
- 한 일: 운반 중 10 Hz로 그리퍼가 끝까지 닫히는지 감시해 낙하 위치 기록함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4477-4478`

<details><summary>원래 주석</summary>

```
// 10 Hz while carrying a picked item to the bin: the gripper closing fully means the item slipped out on the
// way (Isaac run_1796535726: bottle held after the retrace, gone at the bin). Remember where it happened.
```

</details>

### `mission_node.cpp:679-680`

- 이유: 일반 도착 판정(0.12 m)이면 통 쪽으로 8 cm 밀린 채로도 도착 처리
- 한 일: 통 관측·정렬 목표에는 정밀 도착 판정기를 씀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:679-680`

<details><summary>원래 주석</summary>

```
// bin look / staging goals use a precise goal checker (BT GoalCheckerSelector): with the general 0.12 m one a
// robot that drifted 8 cm toward the bins while turning still "arrived" (Isaac probe 2026-12-06)
```

</details>

### `nav2_params.yaml:281-284`

- 이유: footprint·costmap 크기가 실제 로봇·경기장과 맞아야 함
- 한 일: footprint 285×310 mm(URDF 고정부·바퀴 기준), local costmap 4×4 m로 먼 통 칸에서도 LiDAR 벽이 안 밀려나게 함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:281-284`
- 함께 언급된 날짜: 2026-12-06, 2026-12-09

<details><summary>원래 주석</summary>

```
footprint: "[[-0.200,-0.155],[0.085,-0.155],[0.085,0.155],[-0.200,0.155]]"   # 285 x 310 mm (2026-12-06): URDF fixed parts x -0.197..+0.076 (Pi camera), wheels +-0.153; drive poses keep the arm within ~+0.055
# 2026-12-09 (GPT cross-review): 5x5 m rolling window covers the entire 1.86 x 2.20 m arena (diagonal 2.88 m); 4x4 (2026-12-09, less SHM load) still reaches 2 m each way so
# dynamic LiDAR walls/partitions never scroll out when visiting far bin pockets; static_layer + voxel_layer +
# bin_layer BEFORE the inflation_layer (0.35 m, 10.0), trash_layer after it (see below).
```

</details>

### `nav2_params.yaml:300-303`

- 이유: 통은 SLAM 지도에 없고 LiDAR는 옆벽만 봐서 경로가 통 줄 사이로 들어가 모서리에 끼임
- 한 일: 태그로 등록한 통을 bin_layer에 246×196 mm 상자로 그리게 함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:300-303`, `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:379-382`

<details><summary>원래 주석</summary>

```
# Recycling bins registered by mission_node from the front Pi camera tags (/mission/bin_marks,
# each its 196 x 246 mm box). Bins are not in the SLAM map and the LiDAR sees only their
# 16 cm side walls, not the 25 mm front lip: plans ran between the side walls into the bin row and the
# robot jammed on a bin corner (Isaac run 23, 2026-12-06).
```

</details>

### `nav2_params.yaml:359`

- 이유: local costmap footprint도 실제 로봇과 맞아야 함
- 한 일: global과 같은 285×310 mm footprint 적용함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:359`

<details><summary>원래 주석</summary>

```
footprint: "[[-0.200,-0.155],[0.085,-0.155],[0.085,0.155],[-0.200,0.155]]"   # 285 x 310 mm (2026-12-06): URDF fixed parts x -0.197..+0.076 (Pi camera), wheels +-0.153; drive poses keep the arm within ~+0.055
```

</details>

## 2026-12-07

### `mission_node.cpp:10844-10847`

- 이유: 통 경로 근처 쓰레기 뒤에서 Nav2가 막힘(통 줄로 가는 구간 0-1/9 성공)
- 한 일: 통 정지점 근처 쓰레기는 '통 경로를 막는 쓰레기'로 따로 판단함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10844-10847`

<details><summary>원래 주석</summary>

```
// next candidate: shortest Nav2 plan to its approach goal (select_by_path), else / without one the
// straight line from the robot (map). Every candidate's plan and straight-line distance go to the events.
// trash within bin_route_radius_m of a known bin's stop (or the pocket entry): it narrows the way to the bins, where
// Nav2 got stuck behind it (Isaac / loopback 2026-12-07: 0-1/9 legs past trash at (0.80, 0.37) into the bin row)
```

</details>

### `mission_node.cpp:1134-1136`

- 이유: 팔이 움직이는 중에 새 5차 스플라인을 보내면 85° 넘게 튀며 600°/s 이상으로 휘두름
- 한 일: 새 팔 명령 전에 진행 중 궤적이 멈출 때까지 기다림
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:1134-1136`

<details><summary>원래 주석</summary>

```
// Wait for any in-flight JTC spline to settle first: sending a new rest-to-rest quintic spline while the arm is
// mid-swing (e.g. -378 deg/s near the goal) forces the polynomial to overshoot by 85 deg at >600 deg/s
// (real bag real_1207_1417 t=1796620770: back-to-back stow_arm_home whipped joint1 -720 deg/s, joint4 -624 deg/s).
```

</details>

### `mission_node.cpp:12785-12786`

- 이유: 쓰레기가 통 쪽 바닥을 막아 통 조사 구간이 60 s 동안 실패, 태그 하나도 못 읽음
- 한 일: 못 읽은 통은 물건을 들고 그 통으로 갈 때 읽게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12785-12786`

<details><summary>원래 주석</summary>

```
// trash can still shut the floor to the bins (real run_1796637474: 60 s of failed survey legs, nothing read):
// an unread bin is read when an item goes there
```

</details>

### `mission_node.cpp:12795-12796`

- 이유: 먼 관측 위치로 가는 구간이 두 번 멈춰 태그를 못 읽음
- 한 일: 이미 가까우면 회전만, 근처에서 실패했으면 그 자리에서 읽게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12795-12796`

<details><summary>원래 주석</summary>

```
// already within bin_far_look_skip_m: no Nav2 leg, only a checked turn to its heading. A failed leg that ended
// within bin_far_look_near_m reads there (real run_1796611327: two stalled legs, the tags were never read)
```

</details>

### `mission_node.cpp:12811-12812`

- 이유: 관측 위치 구간 실패·목표 막힘 시 태그 읽기를 건너뜀
- 한 일: 선 자리에서 가운데 칸 쪽으로 돌아 읽게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12811-12812`

<details><summary>원래 주석</summary>

```
// the leg failed or its goal was blocked (trash next to it, real run_1796620726): read from where the robot
// stands, turned toward the middle slot when that turn is clear; tags up to bin_far_max_range_m count
```

</details>

### `mission_node.cpp:296-297`

- 이유: 두 번째 방문이 첫 방문의 접근 각도·탈출을 똑같이 반복(한 대상에 440 s, Nav2 목표 ~40개 후 결국 skip)
- 한 일: 대상당 재방문 2 → 1회
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:296-297`
- 함께 언급된 날짜: 2026-12-07, 2026-12-08

<details><summary>원래 주석</summary>

```
// 2 -> 1 (2026-12-08): the second visit repeated every approach angle and escape of the first (Isaac
// 20261207-183018: target #0, 440 s, ~40 Nav2 goals, then skipped anyway)
```

</details>

### `mission_node.cpp:324-327`

- 이유: 집은 물체 옆 후보가 같은 물체가 둘로 나뉜 것일 수 있음(43 mm 거리, 440 s 헛주행)
- 한 일: 중복 의심 후보는 지우지 않고 맨 뒤로, Nav2 목표·방향 수 제한, look 재확인으로 판정
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:324-327`

<details><summary>원래 주석</summary>

```
// ---- duplicate suspects: an open candidate whose footprint overlaps a target just picked (centres closer than
// max(dup_min_m, half the longer footprint), <= dup_max_m; the registry merge gate) may be the same item split in
// two (Isaac 20261207-183018: #0 43 mm from the picked PET #2, 440 s of failed legs). Never dropped unseen: it
// goes last, with dup_nav_goals_max Nav2 goals / 1 approach angle, and the look re-check decides gone / there.
```

</details>

### `mission_node.cpp:3285-3289`

- 이유: 비스듬히 보면 통 옆벽이 안쪽 태그를 가림(PET 통 끝내 못 읽음)
- 한 일: 못 읽은 칸은 배달 정지점에서 정면으로 읽게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:3285-3289`

<details><summary>원래 주석</summary>

```
// the look poses did not show it: read head-on from the delivery stop (bin_nav_standoff_m in front of the slot's
// tag, facing it) of each slot no read tag claims, nearest first, before driving away to turn-in-place sites. Seen
// obliquely a bin's side wall hides its inner tag (real run_1796611327: the PET bin was never read from the look
// pose; the south slot has no look pose at all). The slot positions only locate the bays: the bins move a few
// cm between runs, the delivery itself uses the tag read here.
```

</details>

### `mission_node.cpp:4179-4181`

- 이유: 360° 회전 원 검사는 실제 회전(≤180°)보다 보수적이라 돌 수 있는 곳도 막힘(남쪽 칸)
- 한 일: 실제 회전 각도만큼 발자국을 3°씩 쓸어 검사하는 함수 추가함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4179-4181`

<details><summary>원래 주석</summary>

```
// the footprint itself swept from yaw0 through yaw0 + dyaw (every 3 deg) stays off lethal cells. The circle check
// (rotation_lethal_hit) is the whole 360 deg sweep of the farthest corner; the real turns are <= 180 deg and the
// robot turned in places that circle called blocked (south bay, real 2026-12-07)
```

</details>

### `mission_node.cpp:4267-4270`

- 이유: 태그 관측 목표를 옆으로 169 mm 옮기면 통 옆벽이 태그를 가림, 뒤로만 옮기면 쓰레기 옆에서 자리가 없음
- 한 일: 관측 목표는 뒤 0.x m·앞 8 cm·옆 6 cm까지만 옮기게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4267-4270`

<details><summary>원래 주석</summary>

```
// Tag-reading poses keep their view of the tag: moved back along their heading up to goal_shift_max_m, forward up
// to 8 cm, sideways at most 6 cm (169 mm sideways hid the PET bin's inner tag behind its side wall, real
// run_1796611327; back-only found no pose next to trash, real run_1796620726). The pocket entry moves only along
// its axis (sideways it would leave the straight line into the bay). Other goals: any direction.
```

</details>

### `mission_node.cpp:470-482`

- 이유: 관측 위치에서 통 옆벽에 태그가 가리거나(17/18차) 회전을 못 함(23차)
- 한 일: 칸별 관측 위치를 x 1.15·캔 칸은 북쪽에서 읽도록 다시 정함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:470-482`

<details><summary>원래 주석</summary>

```
// where to read the tags first: the bins normally stand in the 3 east-wall slots (trash_search.yaml
// exclude_circles, which tag in which slot drawn per run, a few cm off). South slot seen obliquely
// (the divider blocks a square view), then the middle and north slot head-on.
// one per bin slot, 0.45 m in front of the slot's tag facing it (= the delivery stop): from (1.15, 0.10, -31 deg)
// the south bin's own side wall hid its inner back-wall tag (Isaac runs 17/18: tag 30 never read there)
// x 1.15: the 253 mm turning circle stays clear of the bin discs (bin_layer, front ~1.46 m) so the robot can
// turn there to face the tags; at 1.22-1.27 it arrived facing north and could not turn (Isaac run 23). The can
// bin is read from north of its pocket (1.20, 0.10, -31 deg, tag 0.57 m): inside the pocket the rear sat on the
// divider stub, and at (1.09-1.15, 0.0) the turning circle reached the stub, so forward-only plans looped 3 m
// (2026-12-07) no look pose for the south slot: from (1.20, 0.10, -31 deg) its bin's north side wall hides the
// tag's north edge (Isaac runs 23/26: tag 30 never read there, only head-on at the delivery stop). The south
// bin is the slot left over by the other two (bin_slots_xyyaw) and confirmed by its tag at the delivery stop.
// + the south slot read from just north of its bay (GPT review 2026-12-07: 0.56 m, 20 deg off the tag normal)
```

</details>

### `mission_node.cpp:486-488`

- 이유: 앞쪽 Pi 카메라(7 cm 높이)는 통 옆벽 너머 태그를 정면에서만 보고 흰 통이 하얗게 날아감
- 한 일: 빈손일 땐 손목 D435(33 cm 높이)로 태그 읽는 모드 추가함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:486-488`

<details><summary>원래 주석</summary>

```
// bin tags read with the wrist D435 (2026-12-07): 33 cm high, 30 deg down in the home pose, depth gives the range.
// The front Pi camera at 7 cm saw the inner tags past the bins' 16 cm side walls only head-on and blew out the
// white bins. "pi" = the old front-camera reading.
```

</details>

### `mission_node.cpp:522-523`

- 이유: 통이 회차마다 몇 cm씩 움직임(태그 30이 칸에서 115 mm 벗어남)
- 한 일: 칸 간격 절반 이내면 그 칸 태그로 인정함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:522-523`

<details><summary>원래 주석</summary>

```
// which slot a read tag stands in: the bins move a few cm per run (real run_1796611327: tag 30 115 mm off its
// slot); below half the 0.487 m slot spacing
```

</details>

### `mission_node.cpp:525-534`

- 이유: 먼 거리 PnP는 13-17 cm 틀림. 남쪽 칸은 Nav2가 회전을 거부하지만 실측으론 들어갈 수 있음
- 한 일: 먼 읽기는 '어느 칸인지'만 판단. 남쪽 칸은 미션이 직접 들어가는 포켓 방식(실측: 칸막이~통 52.5 cm, 90° 회전 3번, 중심 오차 < 0.3 mm)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:525-534`

<details><summary>원래 주석</summary>

```
// far tag reads (> bin_max_tag_range_m) only say which slot a tag stands in: the ray from the robot through the
// tag hits the slot's tag plane within bin_far_slot_dy_m (Isaac probe 2026-12-07: PnP 13-17 cm off at 1.0-1.9 m,
// ray y within 4.7 cm). From bin_far_look_xyyaw (0.30, 0.10, +4 deg) tags 30 and 31 were read together, 32
// (north, seen obliquely) from nowhere west -> it is the slot left over. Placing still needs the tag read near.
// ---- bin pocket: a slot whose bay is open on one side only (the south slot: divider to the west, wall to the
// south). Nav2 refuses to turn in it (costmap discretisation + padding eat the margin), the robot fits (real test
// 2026-12-07: divider face -> bin lip 52.5 cm, three 90 deg turns, centre drift < 0.3 mm; the footprint sweeps
// 0.253 m behind + 0.177 m ahead = 0.43 m). The mission drives in itself: Nav2 to an entry pose outside the bay
// facing in, gap measured by LiDAR, straight in to the turn point + turn to the tag (approach_point), place, back
// to the turn point, turn out.
```

</details>

### `mission_node.cpp:628-631`

- 이유: Nav2로 통 정지점까지 9번 중 0번 도착(4-22 cm 앞 멈춤)
- 한 일: 멈추면 approach controller로 마저 직진·회전. 중간 정지점 방식은 1/12·5/12로 더 나빠서 끔
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:628-631`

<details><summary>원래 주석</summary>

```
// other slots: Nav2 straight to the stop; when it stalls within bin_finish_m (real run_1796620726: 9 bin legs, 0
// arrived, several stopped 4-22 cm short: trajectory validator resets, Controller patience exceeded) the robot's
// approach controller finishes straight in + turns to the tag. bin_stage_m > 0: Nav2 only to that distance first
// (loopback sim 2026-12-07: 0.75 / 0.60 m stages reached 1/12 / 5/12, worse than the direct leg -> off)
```

</details>

### `mission_node.cpp:638-639`

- 이유: 시작점 옆 S자 짧은 구간을 MPPI가 실물에서 못 끝냄
- 한 일: 시작점 앞 0.40 m 직진 위치로 바꿈
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:638-639`

<details><summary>원래 주석</summary>

```
// straight 0.40 m ahead of the start mark: the old (0.30, 0.10) leg was a short sideways S-curve MPPI could not
// finish on the real robot (run_1796611327); the middle slot's tag is read only from x >= 0.30 (Isaac tag probe)
```

</details>

### `mission_node.cpp:644-647`

- 이유: 주행 중 카메라를 계속 켜면 Wi-Fi로 odom·scan이 굶음
- 한 일: 못 읽은 칸 태그가 범위·각도 안일 때만 카메라 켬
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:644-647`

<details><summary>원래 주석</summary>

```
// bins not seen at the start (no near or far read) are read on the way: during a Nav2 leg the free camera (wrist D435
// empty-handed, front Pi camera while carrying) is on only while an unclaimed slot's tag is within
// transit_tag_range_m, inside +-transit_tag_fov_deg of the heading and seen from within transit_tag_view_deg of
// its normal (off elsewhere: camera frames over Wi-Fi starved /odom and /scan, real run_1796620726)
```

</details>

### `mission_node.cpp:6693-6695`

- 이유: MPPI가 필요한 회전을 전진 호로 섞어 통에 박고 끼임(2/4 후 고착)
- 한 일: Nav2 구간 전에 경로 방향으로 먼저 회전(11/11 성공)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6693-6695`

<details><summary>원래 주석</summary>

```
// Before a Nav2 leg: face the start of the global plan when it points > depart_align_min_deg away. MPPI blends
// a needed turn into a forward arc; next to the bins that arc ran into them and wedged the robot (Isaac
// probes 2026-12-07: 2/4 legs then stuck without, 11/11 with this turn + bins drawn as boxes).
```

</details>

### `mission_node.cpp:6814-6815`

- 이유: Spin이 'Collision Ahead'로 일찍 멈춰도 허용 범위 안인데 '미도착'으로 버림(44 mm/-4°)
- 한 일: Spin 결과가 아니라 실제 자세로 도착 판정함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6814-6815`

<details><summary>원래 주석</summary>

```
// the pose decides, not the Spin result: a Spin that stopped early ("Collision Ahead") can still leave the robot
// within tolerance (real run_1796620726: 44 mm / -4 deg at bin_slot_1 thrown away as "not arrived")
```

</details>

### `mission_node.cpp:7331-7334`

- 이유: 가운데·북쪽 통 사이에서 Nav2가 동쪽 보고 도착하려다 멈춤
- 한 일: 가까우면 approach controller가 발자국 검사 후 직접 감
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:7331-7334`

<details><summary>원래 주석</summary>

```
// the approach controller can take it from here: within bin_direct_max_m, the turn toward the stop, the straight
// line and the final turn to the tag all clear by the swept footprint (the robot turns where the 360 deg circle
// check said no; Nav2 stalled between the middle and north bins trying to arrive facing east, real 14:18 /
// Isaac 2026-12-07)
```

</details>

### `mission_node.cpp:8227-8228`

- 이유: 포켓 입구에 Nav2가 안쪽 보고 도착 못 함(두 번 중단)
- 한 일: 멈춘 자리가 가깝고 직선이 비어 있으면 거기서 진입
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8227-8228`

<details><summary>원래 주석</summary>

```
// Nav2 did not arrive at the entry facing in (Isaac 2026-12-07: aborted twice from the pick spot): go in from where
// it stopped when that is close, the turn toward the turn point is clear and the straight line is footprint-clear
```

</details>

### `mission_node.cpp:8921-8922`

- 이유: 주행 흔적이 칸 안으로 이어져 탈출이 다시 칸 안으로 335 mm 들어가고 Nav2 실패
- 한 일: 칸 안 흔적은 탈출 경로에서 뺌
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8921-8922`

<details><summary>원래 주석</summary>

```
// the trail runs back into the bay: a later "depart free" / trail escape retraced it 335 mm back in and every
// Nav2 goal failed from there (Isaac 2026-12-07 run 9)
```

</details>

### `mission_node.cpp:9081-9084`

- 이유: 시작 때 쓰레기가 바닥을 막아 통 조사를 못 함
- 한 일: 하역 후 빈손일 때 못 읽은 칸을 정면에서 읽어 2개 확정(3번째는 남는 칸)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9081-9084`

<details><summary>원래 주석</summary>

```
// After a place, arm free: fewer than two bins placed (read up close or far read) -> read the unread non-pocket
// slots head-on from bin_survey_front_m with the wrist camera until two are placed (the third is the slot left
// over). From the delivery stop (0.33 m) a neighbour's inner tag is ~75 deg off its normal, hidden by the bin's side
// wall; empty-handed at the start the floor was still shut by trash (real run_1796637474).
```

</details>

### `nav2_params.yaml:142-143`

- 이유: 통 쪽으로 8 cm 밀린 채 도착 처리됨
- 한 일: 통 관측·정렬 목표만 정밀 도착 판정기 사용
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:142-143`

<details><summary>원래 주석</summary>

```
# bin look / bin staging goals only (mission_node publishes the name on /goal_checker_selector): a robot that
# drifted 8 cm toward the bins while turning must not count as arrived (GPT review 2026-12-07)
```

</details>

### `nav2_params.yaml:151-152`

- 이유: 계획된 후진 꺾임점을 MPPI가 질러가 버림
- 한 일: 꺾임점까지만 MPPI에 넘김(0.2 m는 20 cm 후진에 너무 느슨)
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:151-152`

<details><summary>원래 주석</summary>

```
# the lattice plans reverse cusps (allow_reverse_expansion): hand MPPI the path only up to the cusp, so it
# cannot short-cut a planned back-up (GPT review 2026-12-07; 0.2 m was too loose for 20 cm back-ups)
```

</details>

### `nav2_params.yaml:154`

- 이유: enforce_path_rotation을 켜도 MPPI가 통으로 호를 그림
- 한 일: 효과 없어 끔
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:154`

<details><summary>원래 주석</summary>

```
enforce_path_rotation: false   # true did not stop MPPI arcing into the bins (Isaac probe 2026-12-07)
```

</details>

### `nav2_params.yaml:308`

- 이유: 통을 원판으로 그리면 앞으로 튀어나와 관측 위치에서 회전 공간이 없음
- 한 일: 통을 실제 직사각형으로 그림
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:308`, `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:387`

<details><summary>원래 주석</summary>

```
# bin front face and left no room to turn at the look points (Isaac probe 2026-12-07)
```

</details>

### `pi_camera_relay_node.cpp:293-294`

- 이유: 천장 조명·화이트보드가 노출을 정해 통이 어둡게 나옴
- 한 일: 위쪽 영역을 자동 노출 통계에서 뺌
- 위치: `ros2_ws/src/factrio_perception/src/pi_camera_relay_node.cpp:293-294`

<details><summary>원래 주석</summary>

```
// rows above ae_roi_top hold the ceiling lights / whiteboard: left out of the highlight statistics, else they set the
// exposure and the bins come out dark (rqt 2026-12-07)
```

</details>

### `pi_camera_relay_node.cpp:340-341`

- 이유: 어두운 카펫·벽 때문에 노출이 한계까지 올라 흰 통·태그가 하얗게 날아감
- 한 일: 밝은 부분 기준으로 노출 맞추는 방식으로 바꿈
- 위치: `ros2_ws/src/factrio_perception/src/pi_camera_relay_node.cpp:340-341`

<details><summary>원래 주석</summary>

```
// old: target mean luma ~115. Dark carpet + walls fill most of the view, so the white bins clipped to 255 and the
// tags inside them washed out (real 2026-12-07: exposure 1200 / gain 232, both at their limits)
```

</details>

### `pi_camera_relay_node.cpp:99-100`

- 이유: 180° 뒤집기를 켜면 영상과 태그가 거꾸로 나와 y·z가 뒤집힘
- 한 일: 이 로봇은 센서가 똑바로 주므로 뒤집기 끔
- 위치: `ros2_ws/src/factrio_perception/src/pi_camera_relay_node.cpp:99-100`

<details><summary>원래 주석</summary>

```
// false (2026-12-07): the sensor delivers upright images on this robot; true turned /pi_cam/compressed and the tag
// detection upside down (carpet at the top in rqt), so tag y / z came out mirrored
```

</details>

## 2026-12-08

### `robot_controllers.yaml:93-95`

- 이유: 11.6 V 아래에서 짐 들고 회전 중 팔 서보가 끊김
- 한 일: OpenCR 배터리 값을 /battery_broadcaster로 2 Hz 발행
- 위치: `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml:93-95`

<details><summary>원래 주석</summary>

```
# OpenCR battery (hardware sensor "battery") -> /battery_broadcaster/values (control_msgs/Float64Values, order as
# below). Below ~11.6 V the arm servos drop out under load (real run 20261208-223806: OpenCR feedback lost while
# turning with a bottle held). 2 Hz is plenty over Wi-Fi.
```

</details>

### `mission_node.cpp:10821-10823`

- 이유: 포기한 물체가 바닥에 남아 새 ID로 계속 다시 등록·방문됨
- 한 일: 포기한 대상 옆 새 대상은 같은 물체로 보고 건너뜀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10821-10823`

<details><summary>원래 주석</summary>

```
// a newer target next to one given up on (skipped / failed): the drive scan keeps seeing the item left on the floor
// and its blob drifts into a new id (Isaac 2026-12-08: skipped carton #4 came back as #7 and #9, PET #1 as #5 and
// #10, each visited again). Same item -> not due.
```

</details>

### `mission_node.cpp:12174-12178`

- 이유: 남은 할 일 없이 목표 개수에 못 미친 채 끝남
- 한 일: 실패·skip 대상을 정해진 횟수만큼 다시 열고 탐색 예산도 추가하는 재시도 패스 추가함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12174-12178`

<details><summary>원래 주석</summary>

```
// Retry pass (2026-12-08, "finish the mission, bounded"): nothing left to try and still short of `need` items ->
// up to retry_passes times, re-open every failed / skipped / blocked target that is not a bin (a picked, gone or
// duplicate-gone one stays closed), with fresh blocked / budget counters, and give exploration retry_explore_viewpoints
// / retry_explore_budget_s more (blocked viewpoints forgotten: a moved obstacle may have freed them). false = no pass
// left or nothing to retry.
```

</details>

### `mission_node.cpp:12399-12404`

- 이유: 재접근(다른 방향 요청)인데 이미 닿는 거리라며 안 움직임
- 한 일: 재접근 땐 항상 다시 주행
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12399-12404`

<details><summary>원래 주석</summary>

```
// Nav2 to `pick_nav_standoff_m` in front of the target (trying a few approach directions), then the
// robot's approach controller closes in until base_link is `pick_standoff_m` from it (look pose view).
// keep_marked: the target stays in the costmaps during the Nav2 leg (the path goes round it instead of over
// it) and is unmarked only for the final approach_point
// in_reach_ok: false on a re-approach (the pick asked for another direction: the jaws could not span the item
// from here, Isaac 2026-12-08) -> always drive
```

</details>

### `mission_node.cpp:13420-13421`

- 이유: 내려놓은 자리 근처 후보가 여러 개면 어느 게 그 물체인지 모름
- 한 일: 후보가 하나일 때만 같은 물체로 처리, 여럿이면 보류
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13420-13421`

<details><summary>원래 주석</summary>

```
// the same item only when it is the one candidate at the set-down spot (2026-12-08 GPT review: several
// near it = cannot tell which, skip none and leave them deferred)
```

</details>

### `mission_node.cpp:13562-13564`

- 이유: Isaac이 기동 직후 몇 초 느려서(0.33배) 시작이 거부됨
- 한 일: 2 s마다 다시 재다가 clock_wait_s까지 기다린 뒤 판단
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13562-13564`

<details><summary>원래 주석</summary>

```
// ROS time / wall time: 1 on the robot, the real-time factor under Isaac (use_sim_time). Isaac can be slow for a
// few seconds right after the stack comes up (scenario suite S02 2026-12-08: 0.33 at the start): measure again
// every 2 s for up to clock_wait_s before refusing
```

</details>

### `mission_node.cpp:218-221`

- 이유: 고정 스캔만으로는 주행 중 보이는 쓰레기를 놓침
- 한 일: 빈손 Nav2 주행 중 팔을 높이 접고 joint1을 흔들며 주기적으로 촬영
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:218-221`

<details><summary>원래 주석</summary>

```
// Scan while driving (2026-12-08): on every Nav2 leg with empty hands the arm folds high into drive_scan_q234
// (URDF: every arm part stays >= 23 mm inside the Nav2 footprint for any joint1 and above the LiDAR; the wrist
// camera sees floor 0.13-1.1 m out), joint1 sweeps +-drive_scan_j1_max and the search captures every
// drive_scan_period_s (labels mv<n>). A target seen only by these captures is visited after drive_scan_min_obs.
```

</details>

### `mission_node.cpp:2809-2810`

- 이유: 카메라 TF가 빠진 프레임으로 태그를 읽어 통이 91 mm 틀리게 등록, 그리퍼가 통에 부딪힘
- 한 일: TF 없는 프레임은 버림
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:2809-2810`

<details><summary>원래 주석</summary>

```
// no base -> camera TF packed in the frame (relay lookup failed): the identity in its place put the arm's camera at
// the base origin looking up, and that read set bin 31 91 mm off its slot (real 2026-12-08 v1_00: gripper hit the bin)
```

</details>

### `mission_node.cpp:283`

- 이유: 대상별 예산이 재접근도 제한하므로 15회는 불필요
- 한 일: pick 재배치 15 → 1회
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:283`

<details><summary>원래 주석</summary>

```
// 15 -> 1 (2026-12-08): the per-target budget bounds re-approaches too; one was enough in the Isaac runs
```

</details>

### `mission_node.cpp:2885-2887`

- 이유: 물체를 들고 있으면 손목 D435 시야가 가려 태그 0건(3번 읽음)
- 한 일: 운반 중엔 Pi 카메라로만 읽음, 판정은 carrying_으로
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:2885-2887`

<details><summary>원래 주석</summary>

```
// holding an item: never the wrist D435 (the item fills its view: Isaac S05 2026-12-08, 3 reads x 0 sightings
// while carrying the PET) -> the front Pi camera with the arm tucked high, like the transit reads
// carrying_ (picked .. place / set-down), not is_physically_holding(): an open gripper also reads as "holding"
```

</details>

### `mission_node.cpp:296-297`

- 이유: 두 번째 방문이 첫 방문의 접근 각도·탈출을 똑같이 반복(한 대상에 440 s, Nav2 목표 ~40개 후 결국 skip)
- 한 일: 대상당 재방문 2 → 1회
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:296-297`
- 함께 언급된 날짜: 2026-12-07, 2026-12-08

<details><summary>원래 주석</summary>

```
// 2 -> 1 (2026-12-08): the second visit repeated every approach angle and escape of the first (Isaac
// 20261207-183018: target #0, 440 s, ~40 Nav2 goals, then skipped anyway)
```

</details>

### `mission_node.cpp:314-315`

- 이유: 갇히면 바로 STUCK으로 끝나 중간에 멈춤
- 한 일: 대기 + 탈출/90° Spin 단계를 거친 뒤에야 STUCK
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:314-315`

<details><summary>원래 주석</summary>

```
// recovery ladder before STUCK (2026-12-08, "never stop half-way"): stuck_levels_max rungs per episode, each =
// wait stuck_wait_s (dynamic obstacle leaves) + escape move / Nav2 Spin 90 deg; any arrived goal resets it
```

</details>

### `mission_node.cpp:390-391`

- 이유: 놓은 뒤 '통 안' 판정이 영상 GPT 답에만 의존
- 한 일: 새 손목 영상의 물체 3D 점이 통 상자 안인지로 판정, 3D 없으면 미확인
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:390-391`

<details><summary>원래 주석</summary>

```
// placement check (2026-12-08): the item's 3D point from gpt_action's fresh wrist frame, in the map, must lie in the
// desired bin's box (+ place_inside_margin_m for the few-cm tag pose error); error_mm = item -> bin centre. No 3D point = unverified even when the image check says "in the bin".
```

</details>

### `mission_node.cpp:393`

- 이유: 하역 실패 한도 2건은 적고, 틀린 통 위치를 계속 씀
- 한 일: 한도 2 → 4, 실패 때 그 통 위치를 잊고 다시 읽게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:393`

<details><summary>원래 주석</summary>

```
// 2 -> 4 (2026-12-08): each failure now also forgets that bin's pose (read again next time)
```

</details>

### `mission_node.cpp:4275-4277`

- 이유: 누운 물체 재접근 목표를 옆으로 75 mm 옮겨 16° 틀어져 도착, 또 거부
- 한 일: 축 위 목표는 뒤로만, 옆은 3 cm까지만 옮김
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4275-4277`

<details><summary>원래 주석</summary>

```
// a pick goal on a lying item's axis: moved sideways the straight approach leaves the axis and the jaws no longer
// span the item (Isaac 2026-12-08: re-approach goal moved 75 mm sideways -> arrived 16 deg off, rejected again).
// Only back along the approach line, sideways at most 3 cm.
```

</details>

### `mission_node.cpp:439-441`

- 이유: 11.6 V 아래에서 팔 서보가 끊김
- 한 일: 시작 시 11.7 V 미만이면 거부, 주행 중 4 s 중앙값 11.6 V 미만이면 정지
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:439-441`

<details><summary>원래 주석</summary>

```
// OpenCR battery (/battery_broadcaster/values = [voltage, percentage]). Below ~11.6 V the arm servos can drop out
// under load (real run 20261208-223806). START is refused below battery_min_start_v (11.7 V); during a run the 4 s
// median under battery_stop_v (11.6 V) stops the run (0 = off).
```

</details>

### `mission_node.cpp:4592-4595`

- 이유: 뒤에 통이 있는데 바닥에 놓은 뒤 후진 못 해 'Start occupied'
- 한 일: 놓기 전 앞 놓을 자리와 뒤 후진 띠가 모두 비었는지 확인
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4592-4595`

<details><summary>원래 주석</summary>

```
// P2: front floor place puts the item at ~+0.205..0.230 m in base_footprint (120 mm ahead of the +0.085 m front
// bumper), and TrashMarkLayer marks a ~130 mm lethal disc around a 179 mm lying bottle. Therefore we MUST ensure
// BOTH the front placement spot (+0.23 m) AND the post-place step-back band (-0.20 m behind) are clear BEFORE
// placing (Isaac S05 / 20261208-120724: placing with a bin 22 cm behind blocked step-back -> "Start occupied").
```

</details>

### `mission_node.cpp:4641-4645`

- 이유: 통 앞 붐비는 곳에서 내려놓으면 길을 막음
- 한 일: 들고 있는 채로 빈 바닥(시작점·뷰포인트·관측 위치 피해서)으로 이동 후 내려놓음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4641-4645`

<details><summary>원래 주석</summary>

```
// Standing on the crowded bin apron: drive to an open-floor staging pose BEFORE setting the item down
// (while still holding it, no TrashMarkLayer disc exists yet so Nav2 plans freely!). Candidates: the open arena
// floor on a 0.20 m grid, not within set_down_keep_clear_m of the start pose, the search viewpoints or the bin
// look poses (an item parked there blocks the way home / the next scan), nearest first, up to
// set_down_stage_max legs (2026-12-08: was a fixed 2-leg grid that included the start area and V2).
```

</details>

### `mission_node.cpp:4697-4698`

- 이유: 앞에 자리가 없으면 내려놓을 곳이 없음
- 한 일: 팔만 써서 옆에 놓되 그 원판이 차체·벽·통·다른 쓰레기와 안 겹칠 때만
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4697-4698`

<details><summary>원래 주석</summary>

```
// still no clear spot ahead: beside the robot with the arm only, when that item's disc stays clear of the
// footprint (no "Start occupied" from our own item, Isaac 20261208-120724) and of walls / bins / other trash
```

</details>

### `mission_node.cpp:5486-5488`

- 이유: 통에서 나올 때 항상 0.43-0.49 m씩 후진함
- 한 일: 후진 최소 거리만큼 물러난 뒤 회전 원이 비면 멈추게 함(두 통 사이 칸이면 칸 입구까지)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5486-5488`

<details><summary>원래 주석</summary>

```
// until_turnable: stop once at least bin_exit_min_m is backed and the turning circle is clear of lethal cells
// (bin exit: always 0.43-0.49 m back before, Isaac 20261208-153938; in a slot between two bins it still goes on
// until the bay mouth)
```

</details>

### `mission_node.cpp:5574-5580`

- 이유: 접근 후 22 cm 자리는 회전 원 안이라 대상이 남으면 못 나옴
- 한 일: 접근한 직선을 그대로 되돌아 나오게 함. 집기 성공 시엔 회전 원이 빌 만큼만 후진(실측 222 / 184 mm)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5574-5580`
- 함께 언급된 날짜: 2026-12-04, 2026-12-08

<details><summary>원래 주석</summary>

```
// After the approach controller drove in from the Nav2 stop, back out along the same line (the floor it just
// crossed) by the distance it moved, capped at approach_retrace_max_m. It ends 22 cm from the target otherwise:
// inside the 26 cm turning circle, and a forward-only robot cannot leave if the target stays (failed / skipped)
// (Isaac run_1796390720: 13 "no valid path" plans in a row after a failed pick).
// minimal (after a successful pick: the item is in the gripper, its disc is off the costmap): only as far back as the
// turning circle needs to be clear of lethal cells, 0 when it is clear here (real 2026-12-08: 222 / 184 mm backed
// after both picks, ~5 s each; reviewed with GPT). Failed / skipped targets stay on the floor: the full retrace.
```

</details>

### `mission_node.cpp:575-576`

- 이유: 통 경로 쓰레기 우선 규칙 때문에 542 mm 앞 쓰레기를 두고 1022 mm 떨어진 쓰레기로 감
- 한 일: 통 경로 쓰레기 우선은 최단 경로보다 0.12 m 이내로 길 때만
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:575-576`

<details><summary>원래 주석</summary>

```
// bin-route trash goes first only when its plan is at most this much longer than the shortest one (real
// run_1796738109: 0.60 m / 0.45 m skipped #0 542 mm ahead for #1 1022 mm away, leaving #0 in the central corridor)
```

</details>

### `mission_node.cpp:6385-6386`

- 이유: 누운 긴 물체가 joint1 방향과 62° 어긋나 그리퍼 폭(63 mm)보다 넓게 걸림(133 mm)
- 한 일: 긴 축이 joint1→물체 선과 나란하도록 접근 방향 정함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6385-6386`

<details><summary>원래 주석</summary>

```
// a long lying item: the jaws close across the joint1 -> item line, so its long axis must lie along that line
// (Isaac 2026-12-08: PET 62 deg off at joint1 +125 deg -> jaw span 133 mm > 63 mm, pick_bad_orientation)
```

</details>

### `mission_node.cpp:6755-6756`

- 이유: 통 앞 509 mm 통로에서 회전 원(506 mm)이 겨우 맞아 Nav2가 두 번 멈춤
- 한 일: 뒤로 갈 곳이 없으면 앞쪽에서 회전 공간을 찾음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6755-6756`

<details><summary>원래 주석</summary>

```
// nothing behind to back into (e.g. just driven out of a bin bay): look for turning room ahead
// (Isaac 20261208-160013: 509 mm aisle in front of a bin, 506 mm turning circle, Nav2 stalled 2x)
```

</details>

### `mission_node.cpp:8243-8244`

- 이유: 통로에서 멈춘 뒤 탈출 후진(222 mm)하고 다시 들어감
- 한 일: 통로 검사를 탈출 후진보다 먼저 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8243-8244`

<details><summary>원래 주석</summary>

```
// the corridor check runs before run_nav_leg's escape back-out: real 2026-12-08 stalled on the corridor at
// (1244, 477) mm, backed 222 mm out and drove back in
```

</details>

### `mission_node.cpp:8835-8836`

- 이유: 후진 중 방향 보정 부호가 반대라 3° 오차가 9 cm 후진 동안 17°로 커짐
- 한 일: 보정 부호를 고침
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8835-8836`

<details><summary>원래 주석</summary>

```
// yaw_err = target - current: +k steers toward the target (was -k: 3 deg at the stop grew to 17 deg over the
// 9 cm back-out, real 2026-12-08 bin 31, and the heading check then held the robot in the bay)
```

</details>

### `mission_node.cpp:8862-8864`

- 이유: 포켓 안에서 96° 넘게 돌면 뒷모서리가 통 앞모서리에 걸림(+97°에서 끼임)
- 한 일: 통 벽과 평행(+90°)까지만 돌고, 입구에서 26 cm 벗어난 뒤 서쪽으로 13° 틀어 나옴
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8862-8864`

<details><summary>원래 주석</summary>

```
// Inside the pocket, turn strictly to yaw_parallel (+90 deg, parallel to the bin wall): turning past +96 deg in
// place swings the -200 mm rear corner into the bin's front corner (Isaac 2026-12-08: jammed at +97 deg).
// Once 26 cm clear of the pocket mouth, the drive-out below steers +13 deg West away from the neighbouring bins!
```

</details>

### `mission_node.cpp:8875-8878`

- 이유: 포켓에서 나올 때 옆 통 costmap 셀 위로 흘러가 'Start occupied'
- 한 일: 0-26 cm는 +90° 유지, 26-58 cm는 바깥쪽 13°로 2단계 탈출
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8875-8878`

<details><summary>원래 주석</summary>

```
// Two-stage closed-loop drive-out:
//   1) 0..26 cm: hold yaw_parallel (+90 deg) until the -200 mm rear chassis clears the pocket bin & divider.
//   2) 26..58 cm: steer +13 deg outward (West, away from middle/north bins) into the open arena so the robot
//      never drifts onto bin 30/32 costmap cells ("Start occupied", real run 2026-12-08).
```

</details>

### `nav2_params.yaml:155`

- 이유: 후진 꺾임점 3-7 cm 앞에서 멈춤
- 한 일: inversion_xy_tolerance 0.05 → 0.07
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:155`
- 함께 언급된 날짜: 2026-12-08, 2026-12-09

<details><summary>원래 주석</summary>

```
inversion_xy_tolerance: 0.07   # 0.05 -> 0.07 (2026-12-09): real run 20261208-225414 stalled 3-7 cm from a cusp
```

</details>

### `nav2_params.yaml:469-470`

- 이유: 0.3 m에서도 목표 0/2 계획 10/10이 지나쳤다 후진하는 주차 꺾임점
- 한 일: analytic_expansion_max_length 1.0 → 0.3 → 0.15
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:469-470`
- 함께 언급된 날짜: 2026-12-08, 2026-12-09

<details><summary>원래 주석</summary>

```
analytic_expansion_max_length: 0.15  # 1.0 -> 0.3 -> 0.15 (2026-12-09): 0.3 still produced overshoot-and-reverse
# parking cusps on 10/10 target_0/2 plans in real run 20261208-225414
```

</details>

### `nav2_params.yaml:473-474`

- 이유: 회전 비용 > 후진 비용이라 Lattice가 3점 후진 꺾임으로 회전(계획 27개 중 23개 후진), 후방 카메라 없음
- 한 일: reverse_penalty 2 → 4 → 8
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:473-474`

<details><summary>원래 주석</summary>

```
reverse_penalty: 8.0             # 2 -> 4 -> 8 (2026-12-08): with rotation 5 > reverse 4 the lattice turned by
# 3-point reverse cusps (23 of 27 plans backed up, Isaac 20261208-153938); no rear camera
```

</details>

### `nav2_params.yaml:478`

- 이유: 후진보다 제자리 회전이 낫게 해야 함
- 한 일: rotation_penalty 5 → 2
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:478`

<details><summary>원래 주석</summary>

```
rotation_penalty: 2.0            # 5 -> 2 (2026-12-08): turn in place rather than back up (full footprint checked)
```

</details>

### `trash_search.yaml:19`

- 이유: 1 m 넘는 곳의 가짜 덩어리(바닥 노이즈)가 후보로 잡힘
- 한 일: 먼 덩어리는 최소 점 수 140으로 올림(실제 쓰레기는 405점 이상)
- 위치: `ros2_ws/src/factrio_perception/config/trash_search.yaml:19`
- 함께 언급된 날짜: 2026-12-04, 2026-12-08

<details><summary>원래 주석</summary>

```
far_min_blob_pts: 140        # (real 2026-12-08/10), real trash >= 405 pts beyond 1 m (12/04 captures)
```

</details>

### `trash_detector.hpp:77`

- 이유: 1 m 넘는 곳 가짜 덩어리 33-50점
- 한 일: 먼 덩어리 최소 점 수 올림(실제 쓰레기는 405점 이상)
- 위치: `ros2_ws/src/factrio_perception/include/factrio_perception/trash_detector.hpp:77`

<details><summary>원래 주석</summary>

```
// far blobs need more points: real 2026-12-08 phantoms 33-50 pts at 1.05-1.10 m, real trash >= 405 pts beyond 1 m
```

</details>

### `trash_detector.hpp:80-82`

- 이유: D435가 세워진 물체 앞면을 광선 방향으로 늘려 읽음(69 mm 종이팩이 207 mm)
- 한 일: 세워진 물체 발자국은 광선에 수직인 폭으로 계산함
- 위치: `ros2_ws/src/factrio_perception/include/factrio_perception/trash_detector.hpp:80-82`
- 함께 언급된 날짜: 2026-12-04, 2026-12-08

<details><summary>원래 주석</summary>

```
// taller blobs are upright items (can, standing carton/PET): their footprint is the extent across the camera ray.
// Along the ray the D435 (emitter off) stretches the front face into a level surface at the top height: a standing
// carton 69 mm across read 207 mm along the ray (12/04 capture), a standing can 212 mm (2026-12-08 run)
```

</details>

### `trash_detector.cpp:327-328`

- 이유: 움직이며 찍으면 긴 물체 한쪽 끝만 보여 같은 PET가 두 번째 대상으로 등록됨
- 한 일: 병합 거리에 3 cm 여유 더함
- 위치: `ros2_ws/src/factrio_perception/src/trash_detector.cpp:327-328`

<details><summary>원래 주석</summary>

```
// + 3 cm: a moving capture that sees only one end of a long item puts its blob centre past the half length
// (Isaac 2026-12-08: PET end 109 mm from its 179 mm target -> a second target for the same bottle)
```

</details>

### `grasp_orientation.hpp:83-85`

- 이유: 발자국 전체로 그리퍼 폭을 재면 과대 계산(114×46 mm 종이팩이 63.4 mm로 나와 두 번 거부)
- 한 일: 손가락 패드가 닿는 범위 점만으로 폭 계산
- 위치: `ros2_ws/src/factrio_policy/include/factrio_policy/grasp_orientation.hpp:83-85`

<details><summary>원래 주석</summary>

```
// `xy` and `f` in base_link; joint1 sits at (joint1_x, 0). The span is taken over the points the finger pads can
// touch: within +-pad_half_m of the grasp centre along joint1 -> item. The whole footprint overstated it (Isaac
// 2026-12-08: a 114 x 46 mm carton 16 deg off the arm read 63.4 mm > 63 mm, twice pick_bad_orientation).
```

</details>

### `curobo_rag_db.cpp:676-677`

- 이유: 누운 PET에 얕은 궤적(12° pitch)이 골라져 병 윗부분만 스치고 3번 헛집음
- 한 일: 누운 물체·벽 근처 대체 궤적은 얕은 기록을 건너뜀
- 위치: `ros2_ws/src/factrio_policy/src/curobo_rag_db.cpp:676-677`

<details><summary>원래 주석</summary>

```
// Real run 20261208-221304: a lying PET got grid_arc_0108 (sag arc ends at 12 deg pitch): the level jaws only
// grazed the bottle top and closed on air 3 times. Lying items and wall-adjacent fallbacks skip shallow records.
```

</details>

### `gemini_action_node.cpp:1845-1847`

- 이유: 점 전체 중심에서 +34 mm 이동하던 방식이 세워진 종이팩 중심을 지나쳐 넘어뜨림
- 한 일: 최고점 15 mm 이내 윗면 중심을 물체 축으로 씀
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:1845-1847`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:1865-1867`

<details><summary>원래 주석</summary>

```
// top face (within 15 mm of the highest point): for a standing item its centre is the item's axis (carton top,
// PET cap). The all-points centroid sits between the front face and the top, and the old +34 mm front-skin
// shift then reached past the centre and tipped a standing carton over (Isaac 2026-12-08)
```

</details>

### `gemini_action_node.cpp:208-210`

- 이유: 가장 가까운 궤적이 관절 한계에 6-9°까지 붙고 실제 팔은 처짐으로 몇 도 넘어감
- 한 일: 모든 집기 궤적에 관절 한계 여유를 둠, 부족하면 다음 기록
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:208-210`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:207-209`
- 함께 언급된 날짜: 2026-12-08, 2026-12-09

<details><summary>원래 주석</summary>

```
// every pick arc (approach, grasp, lift) stays this far inside the joint limits: the nearest record ran within
// 6 deg of one (real 20261209-103502 grid_arc_0066, 20261208-170709 grid_arc_0541 9 deg) and the real arm
// overshoots its command by a few degrees under sag / tracking lag. Closer -> next record, none -> rejected.
```

</details>

### `gemini_action_node.cpp:653-659`

- 이유: 물체를 들면 손목 D435 시야가 가림
- 한 일: 통 하역은 항상 Pi 카메라 경로로, 태그 없으면 명목 위치에서 놓음
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:653-659`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:667-673`

<details><summary>원래 주석</summary>

```
// Dedicated 4-Stage Unobstructed Front Pi-Camera + Nav2 + AprilTag Precision Bin-Place Pipeline:
//   1) High `kPoseStandbyRad` carry (0% occlusion on Front Raspberry Pi Camera V2!),
//   2) Coarse Nav2 `/navigate_to_pose` to pre-configured bin viewpoint (`bin_can/pet/paper_xyyaw`),
//   3) Precision parking (`bin_tag_standoff_m_ = 0.330 m`) using `/pi_cam/bin_tag_pose` (`solvePnP` 30/31/32),
//   4) Graceful 20Hz Sport `do_place(true)` -> empty-gripper Wrist-D435 Step 5 placement verification!
// A bin place comes only with an item in the gripper: never the wrist D435 carry loop below (the item fills its
// view, 2026-12-08) -> always the Pi pipeline; it places from the nominal pose when no tag is seen.
```

</details>

### `real_mission.sh:231`

- 이유: 11.6 V 근처에서 짐 든 팔 서보가 끊김
- 한 일: 실물 런처가 배터리 값을 확인하게 함
- 위치: `scripts/real_mission.sh:231`

<details><summary>원래 주석</summary>

```
# Battery (OpenCR via battery_broadcaster): arm servos drop out near 11.6 V under load (20261208-223806)
```

</details>

### `real_mission.sh:358-363`

- 이유: /pi_cam/compressed를 bag에 넣으면 카메라가 계속 켜져 제어 루프 overrun 56회. bag 기록기가 터미널 신호로 멈춰 0바이트 bag
- 한 일: bag에는 /pi_cam/record/compressed만(카메라 켤 때만 나옴). 기록기는 --disable-keyboard-controls로 실행
- 위치: `scripts/real_mission.sh:358-363`
- 함께 언급된 날짜: 2026-12-08, 2026-12-12

<details><summary>원래 주석</summary>

```
# 7. Optional MCAP bag recording. /pi_cam/record/compressed = the Pi frames only while the camera runs for the
# mission's tag reads (its subscribers never start the camera). /pi_cam/compressed and /pi_cam/bin_tag_pose stay out:
# subscribing keeps the RPi camera (+ AprilTag) running all run (real 2026-12-12 19:12 with BAG_PICAM=1: 56 controller
# overruns, arm missing scan postures). BAG_PICAM=1 still adds /pi_cam/compressed for a camera-on-all-run test.
# --disable-keyboard-controls: with `set -m` the recorder is a background job, and its keyboard handler touching the
# terminal stopped it (SIGTTOU, state T) before it wrote anything: 2026-12-08 run had a 0-byte bag.log and no bag
```

</details>

## 2026-12-09

### `mission_node.cpp:10634-10643`

- 이유: Isaac엔 그리퍼 전류가 없어 쥠 판정 불가. 옆으로 쥔 종이팩이 ROI 밖이라 '빈손'으로 버려짐
- 한 일: 손목 영상 ROI 점유율로 판정(쥠 ≥ 0.37, 빈손 0.03), ROI를 옆까지 넓히고 운반 자세에서만 확인
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10634-10643`
- 함께 언급된 날짜: 2026-12-09, 2026-12-10

<details><summary>원래 주석</summary>

```
// Isaac-only image grasp check (no gripper current, no gpt_action): the wrist camera moves with the gripper, so a
// held item always shows up in the right / upper part of the wrist image 55-200 mm away (the gripper body itself is
// nearer, ~30-55 mm), while an empty gripper at the carry pose sees far background there. The ROI covers the side
// too: a paper pack gripped lying sideways sat right of the gripper, below the first (upper-middle only) ROI, and was
// dropped as "empty" (Isaac 20261210-100640, truth z 0.34 m). Isaac bags 2026-12-09/10: held >= 0.37 of the ROI
// (1466 frames incl. that pack), empty at carry / look 0.03, frozen frame <= 0.08; empty at the low pick pose with
// the missed item on the floor in view 0.21 -> checked at the carry pose only. Isaac sometimes re-sends an old
// frozen wrist image (byte-identical, gripper empty) while an item is held, so: HELD as soon as one frame shows the
// item; EMPTY only when >= depth_grasp_min_frames distinct frames all show none. Real D435 reads nothing that close
// (held item = no depth), so the real robot uses the current instead.
```

</details>

### `mission_node.cpp:11357-11360`

- 이유: 허브 경유 대상을 로봇 위치 기준 방향으로 잡아 북쪽 칸막이 모서리에 대각선 주차, Nav2 260 s 멈춤
- 한 일: 마지막 허브 기준 방향·거리로 진입
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:11357-11360`

<details><summary>원래 주석</summary>

```
// a target reached through the corridor hubs (NW bay from the east) is entered from the last hub: bearing, turns and
// distance from there. From the robot (bin 30 dock, Isaac 20261209-165624) the bearing pointed +153 deg and the
// candidates parked diagonally at the North partition corner (Nav2 stalled 260 s); straight in from the hub is
// what the leg bank plans (NW items: stop due south, yaw +90 deg, all legs ok).
```

</details>

### `mission_node.cpp:1139-1141`

- 이유: 실제 팔은 처짐으로 0.025-0.045 rad 어긋나 '이미 도착'을 못 알아보고 매번 1.8 s 궤적을 다시 보냄
- 한 일: 도착 판정에 move_arm_wait 허용 오차를 씀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:1139-1141`

<details><summary>원래 주석</summary>

```
// "already there" uses move_arm_wait's reach tolerance: on the real arm gravity sag keeps the measured joints
// 0.025-0.045 rad off the command, so a 0.025 test re-sent the same pose as a 1.8 s trajectory before every
// pick (real run 20261209-115209: 2.2 s between the look re-check and the gpt_action request)
```

</details>

### `mission_node.cpp:11607-11612`

- 이유: 벽 공간 고려 없이 정지 방향을 정해 칸막이 모서리 9 cm 앞에 주차, Nav2 260 s 멈춤
- 한 일: 정지 방향은 벽 여유가 큰 쪽(leg bank 규칙), 짧은 직진 구간엔 이 조건을 안 씀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:11607-11612`

<details><summary>원래 주석</summary>

```
// room around the body at the Nav2 stop, the leg bank's stop rule (tools/leg_bank: the approach direction with
// the most wall room; 512/512 legs ok). Without it the turn terms parked target #2 (-143, 1045) mm at +123 deg,
// 9 cm off the North partition corner (Nav2 stalled 260 s, Isaac 20261209-165624); +90 deg has 22 cm.
// a stop the approach controller reaches straight (short leg, no Nav2) needs no room for Nav2: with the term the
// start pose's +18 deg side reach 0.2 m away lost to a +36 deg one behind a depart turn (Isaac 20261209-174634,
// Nav2 stalled twice beside the start)
```

</details>

### `mission_node.cpp:12635-12638`

- 이유: 놓친 물체를 포기하면 목표 개수를 못 채움
- 한 일: 놓친 물체는 다시 찾아 다시 집음. 연속 실패면 blocked로 잠시 미룸
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12635-12638`

<details><summary>원래 주석</summary>

```
// the item of target `id` got away again (missed grasp, after the lift, on the way, set down). It is never given
// up (2026-12-09: a lost item is found again and picked again): true = back to `candidate` now; false = it got away
// target_pick_max times or more in a row, so it waits `blocked` for blocked_retry_s and the other items go first.
// A re-found item far from its pick spot gets a new id (handle_drop); the run budget bounds the whole loop.
```

</details>

### `mission_node.cpp:13088-13091`

- 이유: 정면 물체엔 옆 이동만으로 팔 시야 각도가 안 바뀌어 250 mm 후진 후 Nav2를 다시 탐
- 한 일: 작은 제자리 회전 + 직진 이동 조합으로 joint1을 물체 축에 맞춤
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13088-13091`

<details><summary>원래 주석</summary>

```
// small turn in place (dh) + straight slide along the new heading, so joint1 lands on the item's axis within
// reach. dh = 0 is the old slide; with the item straight ahead (nose-on) only a turn changes the arm's view
// angle, so the old slide never fired and the robot backed out 250 mm and ran Nav2 again (Isaac 20261209-
// 161127 / -163007). Cost: |slide| + 0.25 m/rad * |dh|
```

</details>

### `mission_node.cpp:13256-13257`

- 이유: 집기 결과 확인을 기다린 뒤 팔을 접어 1.3 s + 4.4 s가 직렬로 걸림
- 한 일: 운반 자세 접기를 영상 확인과 겹쳐서 실행
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13256-13257`

<details><summary>원래 주석</summary>

```
// the carry fold deliver_item starts with, done now so it also overlaps the image check (its frame was taken
// before the pick result): real run 20261209-115209 waited 1.3 s for the check, then folded 4.4 s
```

</details>

### `mission_node.cpp:13321-13323`

- 이유: 투명 PET는 손목 카메라가 병 너머 카펫을 봐서 GPT가 '빈손'이라 하고 공중에서 놓쳐 떨어뜨림
- 한 일: 그리퍼 값이 1-17 mm에서 안정적이면 닫은 채 유지, 배치는 3D로 따로 확인
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13321-13323`

<details><summary>원래 주석</summary>

```
// Clear PET plastic lets the wrist camera see carpet right through the bottle body (real 20261209-203137:
// PET held at 6.5 mm for 9 s, GPT said empty, mid-air open dropped it). Keep jaws closed when settled and
// steady across the carry fold in [1.0, 17.0] mm; bin placement check still verifies 3D delivery.
```

</details>

### `mission_node.cpp:13345-13347`

- 이유: 실패한 물체 옆에 남은 채 그 물체가 다시 그려져 'Start occupied', 다음 대상 접근 18방향 모두 거부
- 한 일: 물체가 다시 그려지기 전에 접근 경로로 후진
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13345-13347`

<details><summary>원래 주석</summary>

```
// the minimal retrace kept the robot beside the item (forward path clear): back out along the approach now,
// before the item is drawn again (Isaac 20261209-142358: left `failed` beside it -> Start occupied, 18
// approach directions of the next target refused)
```

</details>

### `mission_node.cpp:13449-13453`

- 이유: 내려놓은 뒤 통 관측부터 가면 주변 쓰레기 표시에 갇혀 Nav2 계획 불가
- 한 일: 바로 옆 쓰레기가 있으면 가까운 것부터 집고 통은 다음 배달 때 읽음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13449-13453`

<details><summary>원래 주석</summary>

```
// the gripper is empty now: read that bin's tag with the wrist camera before the next pick (while carrying only
// the Pi camera may look, and it may not see the tag / not exist in the sim)
// ... unless trash lies right beside the robot: driving off to the bin look first left the robot boxed in by
// those marks (real 20261209-200819: set down beside #0/#2, then no Nav2 plan out of there, stuck). Pick the
// nearest one first; the bin's tag is read again on the way to the next delivery.
```

</details>

### `mission_node.cpp:13585-13588`

- 이유: Wi-Fi FastDDS 연결에 10-30 s 걸려 팔 명령이 RPi에 안 닿은 채 미션 시작(팔 안 움직임)
- 한 일: Nav2와 RPi 하드웨어 토픽 연결을 모두 확인한 뒤 START
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13585-13588`

<details><summary>원래 주석</summary>

```
// Wait for both Nav2 (/navigate_to_pose) AND RPi hardware DDS endpoints (/arm_controller/joint_trajectory,
// /gripper_controller/joint_trajectory, /joint_states) BEFORE emitting START or moving v1_00: over Wi-Fi FastDDS a
// freshly spawned mission_node needs 10-30 s of UDP EDP matching (real 20261209-113235: v1_00..04 ran before
// arm_pub_ matched RPi, so the arm never moved and battery logged n/a).
```

</details>

### `mission_node.cpp:200-201`

- 이유: ClearEntireCostmap이 후방 사각지대(56°)의 LiDAR 칸막이까지 지움
- 한 일: 정지 복구 때 costmap 전체 지우기 기본값 끔
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:200-201`

<details><summary>원래 주석</summary>

```
// 2026-12-09: default false so stall recovery never calls ClearEntireCostmap and wipes dynamic LiDAR partitions
// currently hidden inside the rear 56 deg (144..200 deg) arm-tower blind zone.
```

</details>

### `mission_node.cpp:232-235`

- 이유: 75 ms마다 새 목표를 보내니 실제 팔이 떨림
- 한 일: 시선 목표가 일정 이상 벗어날 때만 한 번에 부드럽게 움직이고 멈춰 있게 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:232-235`

<details><summary>원래 주석</summary>

```
// step-and-hold (2026-12-09, real arm shook while streaming a new goal every 75 ms from the jittery map pose):
// the arm holds still (servos keep their last goal) until the gaze target is more than hold_j1 / hold_pitch away,
// then one smooth move to the gaze pose of that moment, and hold again. With turn_hold > 0 no new move starts
// while the base turns faster than that. The camera FoV (69 x 42 deg) keeps the target in view.
```

</details>

### `mission_node.cpp:238`

- 이유: 회전 중 시선 고정을 하면 대상이 화면 밖으로 나감
- 한 일: 기본값 끔
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:238`

<details><summary>원래 주석</summary>

```
// off by default: frozen during every turn the target left the image (real 20261209-092907)
```

</details>

### `mission_node.cpp:244-247`

- 이유: 대상 쪽으로 먼저 도는 동작이 출발 정렬 회전과 겹침
- 한 일: 기본값 끔
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:244-247`

<details><summary>원래 주석</summary>

```
// before a target leg: turn in place to face the target when it is > face_target_min_deg off (swept footprint
// checked), so the gaze starts in front instead of swinging joint1 to the rear and back. <= 0: off
// off by default (real 20261209-092907): it added a turn before depart_align's turn toward the plan (side-reach
// goals end at another heading anyway); the gaze already points the camera at the next target from the start
```

</details>

### `mission_node.cpp:457-459`

- 이유: look 재확인 1.6 s + 팔 재전송 2.2 s + 센서 0.6 s 뒤에 GPT 4.2 s가 직렬로 걸림
- 한 일: 첫 재확인 자세 도달 때 GPT 요청을 미리 보내고(hold), 확인되면 go
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:457-459`

<details><summary>원래 주석</summary>

```
// send the gpt_action pick ({"hold": true}) when the first look re-check posture is reached, so GPT answers while
// the depth re-check runs; {"go"} releases it once that posture found the target, otherwise it is cancelled
// (real run 20261209-115209: re-check 1.6 s + 2.2 s arm re-send + 0.6 s sensor start, then GPT 4.2 s, in series)
```

</details>

### `mission_node.cpp:559-562`

- 이유: 탐색 중 GPT 축 추정으로 정한 옆 집기 정지점에서 로봇이 멈춤
- 한 일: 기본값 끔, look 단계 측정만 씀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:559-562`

<details><summary>원래 주석</summary>

```
// after the search: ask target_pose_gpt for every candidate's posture / long axis, wait at most this long
// (<= 0: do not ask; the stops are planned from the depth footprint). Off by default (2026-12-09): the search-time
// GPT axis picked side-reach stops the robot then stalled on (Isaac 20261209-174634: target_0 side yaw +36 deg,
// Nav2 stalled twice next to the start) and the look re-measured anyway; the look's gpt_action measurement stays.
```

</details>

### `mission_node.cpp:564-566`

- 이유: 옆 집기는 물체와 벽 사이에 서는 경우가 많아 시간 초과(정면은 성공)
- 한 일: 옆 집기에 비용 가중치를 줌
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:564-566`

<details><summary>원래 주석</summary>

```
// side reach (joint1 +-90 / +-66 deg beside the item) costs this much more than nose-on [m-equivalent]: nose-on
// stops in the open 22 cm in front of the item; side reach stops 27 cm beside it, often between the item and a
// wall (Isaac 20261209-152859: standing paper pack, side reach timed out, nose-on picked it)
```

</details>

### `mission_node.cpp:5804-5806`

- 이유: 칸막이 근처 허브 규칙이 모든 남쪽 정지점을 북쪽으로 돌려 S자 경로로 두 허브에서 멈춤
- 한 일: 그 허브 규칙 삭제(Lattice가 차체 기준으로 계획, leg bank 512/512 성공)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5804-5806`

<details><summary>원래 주석</summary>

```
// No hubs for crossings near the South central partition (removed 2026-12-09): "min(y) < 0.26" sent every pick
// stop south of y 0.26 north to W_center and back down (Isaac 20261209-123923 / -141156 / -145714: S route,
// stalls at both hubs). The lattice keeps the partition tip with the full footprint (leg bank: 512/512 legs ok).
```

</details>

### `mission_node.cpp:5876-5878`

- 이유: 12 cm 앞 목표로 MPPI가 제자리 회전을 못 하고 멈춤
- 한 일: 짧은 구간은 Nav2 없이 approach controller로 직접 이동
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5876-5878`

<details><summary>원래 주석</summary>

```
// short leg: no Nav2. MPPI could not turn in place onto a goal 12 cm ahead and stalled (Isaac 20261209-163431,
// target_0 side reach from the start pose); the approach controller turns to the point, drives straight and turns
// to the goal yaw. clear_goal already checked the goal pose; the drive is short.
```

</details>

### `mission_node.cpp:6668-6670`

- 이유: 하역 후 다음 대상이 뒤에 있으면 시선이 joint1을 뒤로 돌렸다가 출발 회전 때 다시 돌림
- 한 일: 대상 방향으로 먼저 제자리 회전(발자국 검사 후)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6668-6670`

<details><summary>원래 주석</summary>

```
// Before a target leg (gaze not started yet): turn in place toward the target when it is > face_target_min_deg off,
// so the wrist camera starts on it from the front (2026-12-09: after a bin drop the next target was often behind
// and the gaze swung joint1 to the rear, then back during the depart turn). Swept footprint checked, else skipped.
```

</details>

### `mission_node.cpp:6887-6889`

- 이유: 시작 자세로 ~180° 돌며 서쪽 벽 때문에 MPPI가 10-25 cm 앞에서 멈춤
- 한 일: 귀환은 들어오는 방향 그대로 도착
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6887-6889`

<details><summary>원래 주석</summary>

```
// home_free_yaw: arrive facing the way the robot comes in (straight line from here), not the start yaw. The run
// is over (the next one starts from a reset with a new run id), and turning ~180 deg onto the start yaw with the
// west wall right behind the start stalled MPPI 10-25 cm short (Isaac 20261209-121929/-123923/-152859/-183516)
```

</details>

### `mission_node.cpp:8093-8095`

- 이유: 정면 칸 진입 회전이 503 mm 통로에서 두 번 시간 초과
- 한 일: 하역은 칸 입구 대각선 도크(50°, 0.312 m)에서 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8093-8095`

<details><summary>원래 주석</summary>

```
// the VLA too: its bin-place data has no bay and 35% diagonal starts (25-58 deg off head-on, joint1 0.25-0.34 m
// from the drop), which is this dock (50 deg, 0.312 m); the head-on bay turn timed out twice (Isaac 20261209-171244,
// -172118: 503 mm gap for a 506 mm turn circle)
```

</details>

### `mission_node.cpp:8246-8249`

- 이유: 칸 입구 양쪽 ~8 cm라 RPP가 'collision ahead'로 멈추고 MPPI는 칸막이로 호를 그림
- 한 일: 입구 축 뒤 빈 바닥까지만 Nav2, 이후 approach controller 직진
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8246-8249`

<details><summary>원래 주석</summary>

```
// Nav2 only to open floor on the entry axis behind the entry, then straight in with the approach controller: the
// bay mouth leaves ~8 cm a side, RPP stopped there on "collision ahead" (Isaac 20261209-143512 / -144324: 2x
// Controller patience, item set down) and MPPI arced into the divider. In run 20261209-121929 the same straight
// finish worked as the fallback.
```

</details>

### `mission_node.cpp:8256-8258`

- 이유: 360° 회전 원 검사가 통 옆 모든 대기 위치를 거부
- 한 일: 대기 위치는 몸체·직선 진입 경로만 검사
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8256-8258`

<details><summary>원래 주석</summary>

```
// the stage is a Nav2 goal facing the bay already (the lattice plans the turn where the body fits): only the
// body there and the straight line in must be clear. The 360 deg rotation circle refused every stage beside
// the bins (Isaac 20261209-145714: no stage, old Nav2-to-entry way, failed)
```

</details>

### `mission_node.cpp:8270-8271`

- 이유: 근처 관측이 통로에서 104° 돌았다 다시 돌아옴
- 한 일: 통로부터 먼저 진입
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8270-8271`

<details><summary>원래 주석</summary>

```
// corridor first: `entry` faces the way the robot came from the pick spot, not into the bay, and near_look
// spun 104 deg off the corridor and back again (Isaac 20261209-172118)
```

</details>

### `mission_node.cpp:8353-8358`

- 이유: 먼 태그 읽기가 30 mm 틀려 도크에서 앞모서리가 통 모서리에 걸림(8 mm 앞 멈춤)
- 한 일: 도크에서 LiDAR 여유를 재고 뒤·바깥쪽으로 5 mm씩 옮겨 최소 이동 위치를 찾음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8353-8358`

<details><summary>원래 주석</summary>

```
// Side-arm mouth dock: LiDAR clearance of the body at the dock, for the planned yaw and for the heading the straight
// drive in will actually end with (bearing from here). The dock is computed from the tag, and a far tag read 30 mm
// off put the front-left corner on the bin's corner: stuck 8 mm short, approach timeout, place cancelled (Isaac
// 20261209-191143, dock (1354, -38) vs (1354, -8) in runs -175725 / -182227). Offline on that scan: 0 mm at the
// dock, 21 mm after 40 mm back alone, >= 25 mm with ~30 mm back + ~30 mm away from the bin. So search back (along
// -dock yaw) x away (to the open side) in 5 mm steps for the smallest shift with bin_side_dock_clear_m.
```

</details>

### `mission_node.cpp:8532-8534`

- 이유: 칸 안 회전이 22° 모자란 채 시간 초과, 물체를 바닥에 내려놓음
- 한 일: 옆팔 칸은 직진해서 멈추고 회전 없이 팔을 옆으로 뻗어 놓음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8532-8534`

<details><summary>원래 주석</summary>

```
// side-arm bay: drive straight in and stop, no turn inside the bay (the arm reaches sideways from where the
// chassis stands; gpt_action plans the place from the measured pose). The in-bay turn timed out 22 deg short and
// the item was set down on the floor (Isaac 20261209-152146)
```

</details>

### `mission_node.cpp:8553-8555`

- 이유: 직진 진입이 Nav2 입구 방향(-27° 틀어짐)을 그대로 유지해 놓기 거부
- 한 일: 도크 방향으로 회전할 공간이 있으면 돌고, 없으면 허용 오차로 판단
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8553-8555`

<details><summary>원래 주석</summary>

```
// side-arm: the straight drive in keeps whatever heading Nav2 left at the entry (Isaac 20261209-173008: -27 deg
// off, placement refused). The mouth dock is outside the deep bay: turn onto the dock yaw when the swept
// footprint is clear, otherwise keep the heading and let the tolerance below decide.
```

</details>

### `mission_node.cpp:8971-8972`

- 이유: 180° 넘는 회전 요청이 반대 부호로 감겨 시간 초과까지 계속 돎(+189° 요청에 436° 회전)
- 한 일: 회전량을 감지 않고 누적해서 계산
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8971-8972`

<details><summary>원래 주석</summary>

```
// accumulated, not wrapped: a turn past 180 deg (the "other way round" of a blocked turn) wrapped to the
// opposite sign and spun on until the timeout (real 20261209-092907: +189 deg asked, 436 deg turned in 20 s)
```

</details>

### `mission_node.cpp:9572-9574`

- 이유: 물체 무게로 관절이 0.025 rad 넘게 어긋나 같은 자세를 다시 보냄(2.2 s 낭비)
- 한 일: 이미 접은 상태면 stow를 다시 보내지 않음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9572-9574`

<details><summary>원래 주석</summary>

```
// high carry: the front Pi camera sees the bins. The pick loop already folded it (during the image grasp check);
// under the item's weight the joints sit > 0.025 rad off the command, so stow_arm_home would send the same pose
// again (Isaac 20261209-183516: 2.2 s)
```

</details>

### `mission_node.cpp:9826-9830`

- 이유: 창 바로 밖에서 55° 제자리 회전 + 대각선 22 cm 이동 후 캔 통 앞에서 바퀴가 통에 부딪힘
- 한 일: 크리프 창을 넓히고 방향은 그대로 직진, 옆 오차는 joint1로 맞춤
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9826-9830`

<details><summary>원래 주석</summary>

```
// 0.470 / 0.20 / 0.16 -> 0.620 / 0.26 / 0.30 (2026-12-09, real 20261209-203137): just outside the old window
// the full park below turned ~55 deg in place, drove 22 cm diagonally and turned back right in front of the
// can bin, and a wheel hit it. Straight creep keeps the heading; joint1 takes the lateral offset.
// Slightly short of reach (~34-46 cm from joint1) with a lateral offset (e.g. close-read shifted bin y by 6-9 cm):
// creep STRICTLY straight forward along current heading `ryaw0` (0 deg chassis spin!) and let `joint1` aim at `by0`!
```

</details>

### `nav2_params.yaml:1-6`

- 이유: 속도 상한이 바뀜
- 한 일: nav2 설명에 현재 상한(0.25 m/s, 1.10 rad/s) 반영
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:1-6`

<details><summary>원래 주석</summary>

```
# Factrio Nav2 params (ROS 2 Lyrical). Based on nav2_bringup/params/nav2_params.yaml, tuned for the
# Project 3 arena (1 set = 1.862 x 2.202 m, 394 mm dividers) and the calibrated base cap
# (velocity_smoother_tuning.yaml: 0.25 m/s, 1.10 rad/s; 0.21 until 2026-12-09). Footprint = Waffle Pi + stowed OpenMANIPULATOR-X.
# Map comes from Cartographer (cartographer.launch.xml) -> save_map.sh -> AMCL here.
# Loaded by navigation.launch.xml (own launch, not nav2_bringup): only the servers Factrio runs are
# configured here, and nav2_bringup RewrittenYaml placeholders (KEEPOUT_ZONE_ENABLED ...) do not work.
```

</details>

### `nav2_params.yaml:155`

- 이유: 후진 꺾임점 3-7 cm 앞에서 멈춤
- 한 일: inversion_xy_tolerance 0.05 → 0.07
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:155`
- 함께 언급된 날짜: 2026-12-08, 2026-12-09

<details><summary>원래 주석</summary>

```
inversion_xy_tolerance: 0.07   # 0.05 -> 0.07 (2026-12-09): real run 20261208-225414 stalled 3-7 cm from a cusp
```

</details>

### `nav2_params.yaml:179-180`

- 이유: 후방 56°는 팔 탑에 가려 LiDAR가 못 봄
- 한 일: MPPI는 전진·제자리 회전만, 후진은 미션의 검사된 직진 후진만
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:179-180`

<details><summary>원래 주석</summary>

```
vx_min: 0.0          # 2026-12-09: forward / turn-in-place only in MPPI (rear 56 deg 144..200 deg is occluded by
# the arm tower on coin_d4_driver; controlled straight reverse stays in approach_controller / trail_retrace)
```

</details>

### `nav2_params.yaml:281-284`

- 이유: footprint·costmap 크기가 실제 로봇·경기장과 맞아야 함
- 한 일: footprint 285×310 mm(URDF 고정부·바퀴 기준), local costmap 4×4 m로 먼 통 칸에서도 LiDAR 벽이 안 밀려나게 함
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:281-284`
- 함께 언급된 날짜: 2026-12-06, 2026-12-09

<details><summary>원래 주석</summary>

```
footprint: "[[-0.200,-0.155],[0.085,-0.155],[0.085,0.155],[-0.200,0.155]]"   # 285 x 310 mm (2026-12-06): URDF fixed parts x -0.197..+0.076 (Pi camera), wheels +-0.153; drive poses keep the arm within ~+0.055
# 2026-12-09 (GPT cross-review): 5x5 m rolling window covers the entire 1.86 x 2.20 m arena (diagonal 2.88 m); 4x4 (2026-12-09, less SHM load) still reaches 2 m each way so
# dynamic LiDAR walls/partitions never scroll out when visiting far bin pockets; static_layer + voxel_layer +
# bin_layer BEFORE the inflation_layer (0.35 m, 10.0), trash_layer after it (see below).
```

</details>

### `nav2_params.yaml:286-287`

- 이유: 벽 inflation(0.35 m) 아래 쓰레기 원판이 내려놓은 뒤 로봇을 가둬 Nav2 계획 불가
- 한 일: trash_layer를 inflation 뒤에 두고 자체 0.03 m 비치명 경사만 줌
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:286-287`, `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:365-366`

<details><summary>원래 주석</summary>

```
# trash_layer AFTER inflation again (2026-12-09, real 20261209-200819): under the 0.35 m wall inflation the
# trash discs boxed the robot in after a set-down (no Nav2 plan out); trash gets only its own 0.03 m non-lethal slope
```

</details>

### `nav2_params.yaml:341`

- 이유: 응답 없는 빔(+inf)으로 4 m까지 지우면 후방 사각지대 장애물이 사라짐
- 한 일: inf_is_valid false
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:341`, `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:410`

<details><summary>원래 주석</summary>

```
inf_is_valid: false         # 2026-12-09: never raytrace-clear up to 4 m on +inf / no-return beams (rear 56 deg blind zone)
```

</details>

### `nav2_params.yaml:362-363`

- 이유: 치명 장애물마다 inflation이 따로 있으면 일관성 없음
- 한 일: 벽·LiDAR 장애물·통 상자를 inflation 하나(0.35 m, 10.0)로 묶고 쓰레기만 뒤에 둠
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:362-363`

<details><summary>원래 주석</summary>

```
# 2026-12-09 (GPT cross-review): lethal sources (static walls, LiDAR obstacles, bin boxes)
# feed into one inflation_layer (0.35 m, scaling 10.0) except the camera trash discs (after it, own 0.03 m non-lethal slope).
```

</details>

### `nav2_params.yaml:462-464`

- 이유: MPPI·smoother가 후진을 못 따라가는데 계획이 20 cm 후진으로 시작해 8 s 정지
- 한 일: Lattice 후진 확장 끔(후진은 미션에서만)
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:462-464`

<details><summary>원래 주석</summary>

```
allow_reverse_expansion: false   # true -> false (2026-12-09): MPPI vx_min 0.0 / smoother min 0 cannot follow a planned
# back-up; real run 20261209-200819 target_2 plan started with a 20 cm reverse -> 8 s at 0 m/s.
# Reverse stays in the mission (trail escape / approach retrace, rear band checked)
```

</details>

### `nav2_params.yaml:469-470`

- 이유: 0.3 m에서도 목표 0/2 계획 10/10이 지나쳤다 후진하는 주차 꺾임점
- 한 일: analytic_expansion_max_length 1.0 → 0.3 → 0.15
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:469-470`
- 함께 언급된 날짜: 2026-12-08, 2026-12-09

<details><summary>원래 주석</summary>

```
analytic_expansion_max_length: 0.15  # 1.0 -> 0.3 -> 0.15 (2026-12-09): 0.3 still produced overshoot-and-reverse
# parking cusps on 10/10 target_0/2 plans in real run 20261208-225414
```

</details>

### `nav2_params.yaml:477`

- 이유: 벽에 붙는 지름길을 계획함
- 한 일: cost_penalty 2.0 → 5.5로 통로 중앙 선호
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:477`

<details><summary>원래 주석</summary>

```
cost_penalty: 5.5                # 2.0 -> 5.5 (2026-12-09): strongly prefer corridor centers over wall-hugging shortcuts
```

</details>

### `velocity_smoother_tuning.yaml:9`

- 이유: 속도 보정 후 상한 올림
- 한 일: max_velocity 0.21 → 0.25 m/s
- 위치: `ros2_ws/src/factrio_navigation/config/velocity_smoother_tuning.yaml:9`

<details><summary>원래 주석</summary>

```
max_velocity: [0.25, 0.0, 1.10]   # 0.21 -> 0.25 (2026-12-09)
```

</details>

### `action_adapter.hpp:27-30`

- 이유: 실측 관절 범위 안이어도 URDF 한계 밖이면 컨트롤러가 꺼짐(joint2 1.511 > 1.5)
- 한 일: 실측 한계와 URDF 한계의 교집합만 허용하도록 어댑터 한계 정함
- 위치: `ros2_ws/src/factrio_policy/include/factrio_policy/action_adapter.hpp:27-30`
- 함께 언급된 날짜: 2026-12-02, 2026-12-09

<details><summary>원래 주석</summary>

```
// Measured real hardware joint limits (rad) with Wrist-D435 + Pi Camera V2 (2026-12-02 `alimit`), intersected with
// the ros2_control / URDF limits (factrio_description arm_positions.xacro: joint2 <= 1.5, joint3 >= -1.5): a pose
// inside the measured range but outside the URDF one is clamped by controller_manager, and an actual position
// past it deactivates arm_controller (real 20261209-101240, joint2 1.511 > 1.5)
```

</details>

### `gemini_action_node.cpp:208-210`

- 이유: 가장 가까운 궤적이 관절 한계에 6-9°까지 붙고 실제 팔은 처짐으로 몇 도 넘어감
- 한 일: 모든 집기 궤적에 관절 한계 여유를 둠, 부족하면 다음 기록
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:208-210`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:207-209`
- 함께 언급된 날짜: 2026-12-08, 2026-12-09

<details><summary>원래 주석</summary>

```
// every pick arc (approach, grasp, lift) stays this far inside the joint limits: the nearest record ran within
// 6 deg of one (real 20261209-103502 grid_arc_0066, 20261208-170709 grid_arc_0541 9 deg) and the real arm
// overshoots its command by a few degrees under sag / tracking lag. Closer -> next record, none -> rejected.
```

</details>

### `gemini_action_node.cpp:260-262`

- 이유: 그리퍼 닫기 대기가 고정 0.98 s인데 손가락은 0.16 s 만에 멈춤
- 한 일: 손가락이 멈추면 바로 대기 종료
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:260-262`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:258-260`

<details><summary>원래 주석</summary>

```
// pick close: the trajectory end (full squeeze target) is reached after this, then wait_gripper_settled() ends the
// wait as soon as the fingers stop. The 0.70 s open/close time + 0.12 s + settle took 0.98 s on the real robot
// while the fingers had stopped on the item long before (20261209-115209: settled 0.16 s into the settle wait).
```

</details>

### `gemini_action_node.cpp:2740-2741`

- 이유: 세운 종이팩에 대각선으로 접근하면 투영 폭(~73.5 mm)이 그리퍼 최대(63 mm)를 넘어 모서리에 걸림
- 한 일: 세운 사각 물체는 대각선 접근 피함
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:2740-2741`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:2754-2755`

<details><summary>원래 주석</summary>

```
// Standing rectangular carton (~54..58 x 42..46 mm): diagonal approach (theta ~ 45 deg) projects up to ~73.5 mm
// across the parallel jaws (> 63 mm max opening), grazing/wedging a corner (real run 20261209-203137).
```

</details>

### `gemini_action_node.cpp:4027-4033`

- 이유: Wi-Fi 패킷 끊김(0.20 s)을 '손가락 멈춤'으로 오인해 닫는 중에 들어 올림
- 한 일: 패킷 간격 검사 + 실제 닫힘 변위 확인 + 다중 샘플로 접촉 판정, 닫기 명령 최대 2회 재전송
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:4027-4033`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:3927-3933`

<details><summary>원래 주석</summary>

```
// Unified pick close + bounded Wi-Fi retry + packet-gap-safe multi-sample settle:
// 1) Never counts a /joint_states Wi-Fi gap (> 0.12 s in sensor OR receive time) as "fingers stopped"
//    (real 20261209-203137 carton: 0.20 s packet gap at 14.4 mm triggered lift while fingers were still closing).
// 2) Requires actual closing displacement (>= 0.8 mm from pre-close reading), so a lost close command when already
//    partially closed never passes as CONTACT_CANDIDATE.
// 3) Re-publishes close up to 2x if fresh /joint_states keeps arriving near open without closing progress.
// 4) Returns CONTACT_CANDIDATE ONLY from the verified multi-sample settle window (never on timeout fallback).
```

</details>

### `gpt_action_node.cpp:294-295`

- 이유: 오래 쉰 뒤 첫 요청에 TLS·WebSocket 재연결 1.25 s가 붙음(요청 4.19 s 중)
- 한 일: 쉬는 동안 백그라운드로 재연결
- 위치: `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:294-295`

<details><summary>원래 주석</summary>

```
// The client renews a connection idle > 60 s, so the pick after a long search paid a new TLS + WebSocket
// handshake (real run 20261209-115209: 1.25 s of a 4.19 s request). Reconnect in the background while idle.
```

</details>

### `real_mission.sh:216-217`

- 이유: 토픽 타입 없이 echo하면 미발견 상태에서 즉시 끝나 3번 재시도가 몇 초 만에 끝남
- 한 일: 타입을 넘겨서 기다리게 함
- 위치: `scripts/real_mission.sh:216-217`

<details><summary>원래 주석</summary>

```
# Pass the type: without it `topic echo` exits at once when the topic is not discovered yet
# (daemon was just stopped above), so all 3 tries finished in a few seconds (20261209-112311).
```

</details>

### `foxglove_viz_relay.py:132-136`

- 이유: /map을 3 s마다 다시 보내 AMCL·costmap이 계속 다시 로드(제어 20 → 6.7 Hz, Nav2 멈춤)
- 한 일: /map은 최대 한 번만 보냄
- 위치: `tools/foxglove_viz_relay.py:132-136`

<details><summary>원래 주석</summary>

```
# 6. In sim/bag mode (use_sim_time=true, localhost-only), periodically refresh latched /tf_static so
# reconnecting or multi-tab Foxglove clients always receive the static TF tree immediately. /map is sent
# at most once: every /map message makes AMCL rebuild its filter and the costmaps reload the static layer
# (Isaac 20261209-171244: republished every 3 s, controller fell from 20 to 6.7 Hz and Nav2 stalled).
# With a live map_server it is not sent at all (map_server's own latched /map already serves Foxglove).
```

</details>

### `target_pose_gpt.py:163-164`

- 이유: 가장 가까운 프레임에 PET 밑동이 잘려 GPT가 한쪽 끝만 답함
- 한 일: 물체 중심 주변 12 cm가 모두 들어온 프레임만 씀
- 위치: `tools/target_pose/target_pose_gpt.py:163-164`

<details><summary>원래 주석</summary>

```
# the whole item must be in the image: 12 cm (half of a 20 cm bottle + room) around the centre
# (Isaac 20261209-163007: the closest frame cut the PET's base off -> GPT gave one end only)
```

</details>

## 2026-12-10

### `robot_controllers.yaml:49-52`

- 이유: 0.25 m/s에선 바깥 바퀴가 포화(0.229 m/s)되어 통로 곡선이 잘림
- 한 일: 속도 상한 0.220 m/s(실물 주행으로 확인)
- 위치: `ros2_ws/src/factrio_bringup/config/robot_controllers.yaml:49-52`

<details><summary>원래 주석</summary>

```
# Limits: same names and sign rules as diff_drive_controller
#   max_deceleration, max_acceleration_reverse, min_jerk <= 0; the others >= 0
# Velocity caps [m/s, rad/s] (0.220 m/s keeps both wheels below 0.229 m/s true saturation at r_eff = 31.41 mm so
# outer wheel never saturates and clips turning curvature on corridor arcs; 2026-12-10 real run 162400 verified)
```

</details>

### `mission_node.cpp:10634-10643`

- 이유: Isaac엔 그리퍼 전류가 없어 쥠 판정 불가. 옆으로 쥔 종이팩이 ROI 밖이라 '빈손'으로 버려짐
- 한 일: 손목 영상 ROI 점유율로 판정(쥠 ≥ 0.37, 빈손 0.03), ROI를 옆까지 넓히고 운반 자세에서만 확인
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10634-10643`
- 함께 언급된 날짜: 2026-12-09, 2026-12-10

<details><summary>원래 주석</summary>

```
// Isaac-only image grasp check (no gripper current, no gpt_action): the wrist camera moves with the gripper, so a
// held item always shows up in the right / upper part of the wrist image 55-200 mm away (the gripper body itself is
// nearer, ~30-55 mm), while an empty gripper at the carry pose sees far background there. The ROI covers the side
// too: a paper pack gripped lying sideways sat right of the gripper, below the first (upper-middle only) ROI, and was
// dropped as "empty" (Isaac 20261210-100640, truth z 0.34 m). Isaac bags 2026-12-09/10: held >= 0.37 of the ROI
// (1466 frames incl. that pack), empty at carry / look 0.03, frozen frame <= 0.08; empty at the low pick pose with
// the missed item on the floor in view 0.21 -> checked at the carry pose only. Isaac sometimes re-sends an old
// frozen wrist image (byte-identical, gripper empty) while an item is held, so: HELD as soon as one frame shows the
// item; EMPTY only when >= depth_grasp_min_frames distinct frames all show none. Real D435 reads nothing that close
// (held item = no depth), so the real robot uses the current instead.
```

</details>

### `mission_node.cpp:10719-10720`

- 이유: bag 기록기도 /gpt_action/instruction을 구독해서 gpt 노드가 있다고 오인, 집기마다 5 s 대기
- 한 일: gpt_action 노드 존재 여부는 /gpt_action/result 발행자로 판단
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10719-10720`

<details><summary>원래 주석</summary>

```
// gpt_action_node is up: it publishes /gpt_action/result. Not the /gpt_action/instruction subscriber count: a bag
// recorder subscribes too (Isaac 20261210-095600: BAG=1 VLA run waited 5 s per pick for a gpt check never coming)
```

</details>

### `mission_node.cpp:11403-11405`

- 이유: 옆 집기 정지가 벽에서 4 cm 이내라 bumper_guard가 마지막 진입을 막음(3.3 cm)
- 한 일: 앞 범퍼에 55 mm 이상 벽 여유 요구
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:11403-11405`

<details><summary>원래 주석</summary>

```
// At `(px, py)` `t` is already unmarked ("approaching"): ignore `t`'s own circular disc, check all real walls/LiDAR,
// PLUS require >= 55 mm extra front-bumper wall clearance so side-reach never parks nose-first < 4 cm from a wall
// where `bumper_guard` blocks the final glide (real 20261210-162400 target_2 facing North wall at +97 deg, 3.3 cm)!
```

</details>

### `mission_node.cpp:13006-13008`

- 이유: 통 안에 이미 넣은 물체·통 테두리 depth 덩어리를 다시 집으려 함
- 한 일: 근거리 좌표로 갱신 후 skip_if_bin 다시 검사
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13006-13008`

<details><summary>원래 주석</summary>

```
// Refresh close-range target coordinates measured during verify_target (both gpt_action and VLA!), and re-check
// `skip_if_bin` so an item already inside a recycling bin or a bin-rim depth blob (real 20261210-144738 #5) is
// never picked out of the bin!
```

</details>

### `mission_node.cpp:13059`

- 이유: VLM이 통 안 물체를 대상으로 지목(통 30 안 좌표)
- 한 일: 통 안이면 건너뜀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:13059`

<details><summary>원래 주석</summary>

```
// VLM localized an item already placed inside a recycling bin (real 20261210-144738 target #5 -> (1660, 297) mm inside bin 30)
```

</details>

### `mission_node.cpp:409-413`

- 이유: 그리퍼 위치만으로는 빈손과 쥠 구분이 애매
- 한 일: 전류 실측(빈손 ≤ 0.011 A, 쥠 0.213-0.215 A)으로 쥠 판정 기준 정함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:409-413`

<details><summary>원래 주석</summary>

```
// gripper Present Current (real OpenCR, /joint_states effort, A) that a squeezed item keeps; below it a gripper
// inside the holding band counts as empty. 0 = only logged (threshold not measured yet)
// real 2026-12-10 (tools/gripper_current_test.py): empty close <= 0.011 A; paper -3.6 mm, can 2.8 mm, PET 6.6 mm
// all 0.213-0.215 A (goal current 80 x
// 2.69 mA saturates whenever an item stops the fingers short of the close target)
```

</details>

### `mission_node.cpp:6143-6152`

- 이유: 회전 중 시선 추적이 300 ms 늦고 정지 때 팔이 떨림
- 한 일: 지도 좌표 필터 + 자이로 피드포워드 회전 보상 + 정지 시 데드밴드 유지로 시선 추적 다시 만듦
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:6143-6152`

<details><summary>원래 주석</summary>

```
// Hybrid Velocity-Feedforward + Deadband Hold Gaze Tracker (2026-12-10):
//   1) Filters robot translation `(rx, ry)` in the FIXED `map` frame (`tau_map = 0.06 s`) instead of filtering
//      `(bx, by)` in the rotating `base_footprint` frame (which added 300 ms yaw phase lag during turns!).
//   2) Reads live gyro-fused `/odom` `wz` (`angular.z`) and `vx` (`linear.x`). While the chassis is turning
//      (`|wz| >= 0.08 rad/s`), streams a 2-point C1 cubic Hermite spline (accelerations omitted -> zero quintic
//      Runge overshoot!) at 10 Hz with exact counter-rotation velocity `dq1/dt = -wz` at `t1 = 0.16 s` and a
//      smooth safety coast-to-rest point at `t2 = 0.34 s`.
//   3) When the chassis is not turning (`|wz| < 0.06 rad/s`), settles cleanly and holds silent inside the
//      deadband (`0.2 mrad` servo hold, zero shake). Also yields cleanly whenever `target_gaze_paused_` is set
//      by `RearLookGuard` during a pre-reverse rear-camera check.
```

</details>

### `nav2_params.yaml:178`

- 이유: 0.25 m/s에선 바퀴 포화로 통로 곡선이 잘림
- 한 일: MPPI vx_max 0.25 → 0.21
- 위치: `ros2_ws/src/factrio_navigation/config/nav2_params.yaml:178`

<details><summary>원래 주석</summary>

```
vx_max: 0.21         # 2026-12-10: 0.25 -> 0.21 (below 0.229 m/s wheel motor saturation so outer wheel never clips curvature on corridor turns!)
```

</details>

### `bumper_guard_node.cpp:53-56`

- 이유: 통 정지(~44 mm 여유)에서 범퍼 가드가 61 mm에서 막아 교착
- 한 일: 저속 주차 구간은 여유를 38 mm 이하로 줄이는 2단계 앞 여유
- 위치: `ros2_ws/src/factrio_navigation/src/bumper_guard_node.cpp:53-56`

<details><summary>원래 주석</summary>

```
// Two-regime continuous front margin:
//   - Fine parking (vx <= front_fine_vx_ = 0.085 m/s): max(0.032, 0.014 + 0.28 * vx) <= 38 mm, allowing 0.33 m bin
//     parking (~44 mm clearance) cleanly without premature zeroing (real 20261210-162400 deadlocked at 61 mm).
//   - Cruise braking (vx > front_fine_vx_): 0.038 + front_gain_s_ * (vx - front_fine_vx_) -> 148 mm at 0.21 m/s.
```

</details>

### `trash_search.yaml:17`

- 이유: 빈 카펫 가짜 덩어리가 28-57점
- 한 일: 최소 점 수 80(실제 쓰레기 300점 이상)
- 위치: `ros2_ws/src/factrio_perception/config/trash_search.yaml:17`

<details><summary>원래 주석</summary>

```
min_blob_pts: 80             # real trash >= 300..9000 pts (<0.8 m); bare-floor carpet phantoms were 28..57 pts (2026-12-10)
```

</details>

### `trash_detector.cpp:375-377`

- 이유: 먼 거리 depth 위치가 광선 방향으로 75-130 mm 밀려 근거리 재확인이 같은 대상으로 안 묶임
- 한 일: 조회 대상과 유일하게 대응하면 같은 대상으로 인정
- 위치: `ros2_ws/src/factrio_perception/src/trash_detector.cpp:375-377`

<details><summary>원래 주석</summary>

```
// 2) Otherwise, check if this close-range verify detection uniquely belongs to the queried open target at
// (query_x, query_y) whose initial far-range (1.0-1.2 m) stereo depth position drifted 75-130 mm along the ray
// (real 20261210-172252: standing PET #0 at (1050, 198) -> close verify (1117, 146), 84.8 mm > 77.5 mm gate).
```

</details>

### `trash_search_node.cpp:583-584`

- 이유: 한 번 지나가며 읽은 값(638 mm)이 20 mm 깊게 잡혀 통 테두리를 쓰레기로 승격
- 한 일: 근거리 관측 2회 이상일 때만 통 제외 원을 상자로 바꿈
- 위치: `ros2_ws/src/factrio_perception/src/trash_search_node.cpp:583-584`

<details><summary>원래 주석</summary>

```
// Require >= 2 close sightings before replacing the 0.22 m slot exclusion circle: a single 638 mm transit read
// (`n_obs == 1` in real 20261210-144738) landed 20 mm deep and prematurely promoted far bin-lip stereo blobs.
```

</details>

### `trash_search_node.cpp:604-606`

- 이유: 먼 스테레오에서 통 앞턱이 벽 밖으로 40-85 mm 흩어져 보임
- 한 일: 통 덩어리 판정 여유를 깊이 +55 mm·옆 +45 mm까지(208 mm 세운 캔보다 작게)
- 위치: `ros2_ws/src/factrio_perception/src/trash_search_node.cpp:604-606`

<details><summary>원래 주석</summary>

```
// Far D435 stereo captures (> 0.65 m; real 20261210-144738 x1_03/x1_04 at 1.16-1.18 m) scatter a bin's own 25 mm
// front lip 40-85 mm outside the true wall along the ray; pad held-blob depth (`half_wid`) up to +55 mm
// (98 + 40 + 55 = 193 mm < S18's 208 mm upright can) and lateral (`half_len`) up to +45 mm.
```

</details>

### `wall_grasp.hpp:1-12`

- 이유: 벽 쪽을 향해 누운 물체를 가운데서 집으면 손목 카메라가 벽에 닿음
- 한 일: 벽에서 65 mm 이상 떨어진 쪽 끝을 집는 규칙 만듦
- 위치: `ros2_ws/src/factrio_policy/include/factrio_policy/wall_grasp.hpp:1-12`

<details><summary>원래 주석</summary>

```
e
// Near-wall grasp point for a lying item (shared by gpt_action_node and gemini_action_node).
//
// Rules (2026-12-10):
//   d  = distance from the item footprint to the wall, alpha = angle between the item's long axis and the wall normal
//   1. middle of the footprint >= min_wall_dist from the wall           -> keep the middle (normal pick)
//   2. alpha <= alpha_max_deg (item points at the wall, "세로")          -> grasp the free end: slide the grasp point
//      along the axis away from the wall until it is min_wall_dist off it, staying pad_half inside the body.
//      min_wall_dist 65 mm: the arm then reaches toward the wall and the wrist D435 (58 mm above link5) sits up to
//      53 mm past the fingertip on the steep (55..82 deg) wall arcs; fingers alone need ~30 mm (Isaac 12-10)
//   3./4./5. (parallel / diagonal / flush) are not decided here: the caller keeps the middle and reports why
// All coordinates are base_link [m].
```

</details>

### `curobo_rag_db.cpp:868-869`

- 이유: IK 실패 후 먼 격자 기록으로 대체해 47 mm 모자란 채 헛집음
- 한 일: 정확 IK 실패면 성공으로 보고하지 않고 베이스를 옮기게 함
- 위치: `ros2_ws/src/factrio_policy/src/curobo_rag_db.cpp:868-869`

<details><summary>원래 주석</summary>

```
// Never report success when exact IK failed and fell back to an unmorphed distant grid cell (e.g. 47.1 mm short
// at r_j1 = 0.365 m in real run 20261210-084716 -> closed on empty air instead of moving the base closer).
```

</details>

### `curobo_rag_test.cpp:246-247`

- 이유: 손 닿지 않는 누운 캔에 대체 궤적이 성공으로 나옴
- 한 일: 해당 케이스를 거부해야 하는 회귀 시험 추가
- 위치: `ros2_ws/src/factrio_policy/src/curobo_rag_test.cpp:246-247`

<details><summary>원래 주석</summary>

```
// [12] Beyond-reach lying can (`{0.249, -0.158, 0.019}`, `r_j1 = 0.365 m`, real run 20261210-084716 any-pitch fallback
// `grid_arc_0198` with `fk_err = 47.1 mm`) must be rejected so `ik_first_` drives the base closer!
```

</details>

### `gemini_action_node.cpp:1032-1035`

- 이유: 옆 집기 goto_target이 costmap 없이 차체를 벽·종이팩 쪽으로 돌림
- 한 일: mission_pick 중엔 직접 이동 안 하고 pick_out_of_reach로 미션에 위치 조정 맡김
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:1032-1035`

<details><summary>원래 주석</summary>

```
// Under `mission_pick` (invoked by mission_node after costmap-safe approach), NEVER execute costmap-blind
// `approach()` / `/cmd_vel` into adjacent walls or trash (real 20261210-162400 target_2: side-reach goto_target
// spun chassis +85 -> +162 deg into NW wall & carton). Return `pick_out_of_reach` + measured 3D `pick_object_`
// so `mission_node` repositions safely with full costmap/wall/trash checks!
```

</details>

### `gemini_action_node.cpp:1697-1700`

- 이유: 벽에 붙은 물체가 벽과 합쳐져 높이 165 mm '세움'으로 오판, 대상 픽셀이 벽에 찍힘
- 한 일: 벽면 점을 빼고 창 크기를 0.35 m로 둠
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:1697-1700`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:1718-1721`

<details><summary>원래 주석</summary>

```
// an item touching a wall grew into it (Isaac 12-10: a lying carton measured 9..165 mm tall -> "upright"):
// drop points on the wall face (wall line from wall-height points, wall_grasp.hpp)
// window 0.35 m: on the first look the target pixel can land on the wall itself (Isaac 12-10, 0.369 m estimate
// -> base crept to r_j1 0.225 m)
```

</details>

### `gemini_action_node.cpp:214-215`

- 이유: 벽 향한 누운 물체 끝 집기
- 한 일: 기본값 끔(RAG 벽 궤적이 이미 처리)
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:214-215`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:213-214`

<details><summary>원래 주석</summary>

```
// lying item pointing at a nearby wall: grasp its free end this far off the wall (wall_grasp.hpp, 2026-12-10)
// off by default: the RAG wall arcs already grasp items pointing at a wall (Isaac 12-10 wall_arc_0010)
```

</details>

### `gemini_action_node.cpp:220-222`

- 이유: 물체가 손목 영상 위로 잘려 높이·축이 부분값인데 집기 시도(2번 헛집음 + 2번 폭 거부)
- 한 일: 재접근 가능하면 pick_cut_off로 답함
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:220-222`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:219-221`

<details><summary>원래 주석</summary>

```
// lying item running off the top of the wrist image (far end unseen: height / axis / centre are partial): answer
// pick_cut_off instead of grasping when the request allows a re-approach (real 20261210-084716: a fallen can at
// v 0.08..0.12 -> 10 deg arcs with fk_err 47 mm closed on air twice, then jaw span rejects twice)
```

</details>

### `gemini_action_node.cpp:224-225`

- 이유: 누운 물체에 충분한 각도 궤적이 없을 때 얕은 대체 궤적을 씀
- 한 일: 재접근 가능하면 pick_out_of_reach로 베이스 이동 요청
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:224-225`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:223-224`

<details><summary>원래 주석</summary>

```
// lying item: while the mission can still re-approach, a missing >= lying_min_grasp_pitch_deg arc means "move the
// base" (pick_out_of_reach), not a shallower fallback arc (GPT review 2026-12-10 of real 20261210-084716)
```

</details>

## 2026-12-11

### `mission_node.cpp:10015-10016`

- 이유: 놓을 목표가 없고 통 앞벽이 기본 위치(232 mm)보다 멀어 바닥에 떨어질 상황
- 한 일: 떨어뜨리지 않고 거부함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10015-10016`

<details><summary>원래 주석</summary>

```
// no place target and the bin's near wall is past gpt_action's default spot (232 mm): the item would land on
// the floor in front of the bin (real 20261211-115859, bin centre 361 mm ahead) -> refuse instead of dropping
```

</details>

### `mission_node.cpp:12331-12333`

- 이유: Wi-Fi로 늦게 닿은 이전 목표가 혼자 5 s 주행, 다음 진입이 busy로 거부되어 캔이 바닥에 떨어짐
- 한 일: 새 목표 전에 이전 목표 취소
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12331-12333`

<details><summary>원래 주석</summary>

```
// the goal can still reach the controller late over Wi-Fi and drive on its own; the next goal is then
// rejected as busy (real 20261211-183715: pocket_entry straight drive answered after 5 s, ran 5 s while the
// mission had moved on, the bay entry was rejected and the can went to the floor) -> cancel it
```

</details>

### `mission_node.cpp:2407-2410`

- 이유: 카펫 미끄러짐이 한 축에만 생기면 전체 중앙값으로는 안 보임(남쪽 벽 57 mm 오차)
- 한 일: 벽 방향별 중앙값 최대값으로 정렬 오차 계산, 데이터 없으면 -1
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:2407-2410`

<details><summary>원래 주석</summary>

```
// Max of global median & worst directional wall-sector median distance (m) from live `/scan` arena-wall points
// (excluding the dynamic East bin apron) to static `/map`. Returns -1.0 when `/scan` or `/map` is unavailable so
// missing wall evidence never masquerades as 0 mm perfect alignment; sector medians catch single-axis carpet slip
// (e.g. 57 mm South-wall error in run 20261211-092530 t=8856 even when East/West rays are 11 mm aligned).
```

</details>

### `mission_node.cpp:3279-3280`

- 이유: 빈손 사전 조사에서 관측 위치로 태그 30/32를 놓치자 종이 통 앞까지 갔다 48 cm 후진, 첫 집기 전 111 s 소모
- 한 일: 집기 전 조사는 관측 위치만 쓰고(prepick_bin_slot_stops 기본 false), 못 읽은 칸은 물건 들고 배달 정지점에서 읽음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:3279-3280`

<details><summary>원래 주석</summary>

```
// real 20261211-183715: the look poses missed tags 30/32 and the robot drove 5 mm up to the paper bin and
// backed out 48 cm (111 s before the first pick) only to infer the can bin by elimination
```

</details>

### `mission_node.cpp:350`

- 이유: 후진이 너무 느림
- 한 일: nav_reverse_speed 0.05 → 0.08 m/s
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:350`

<details><summary>원래 주석</summary>

```
nav_reverse_speed_mps_ = std::clamp(declare_parameter<double>("nav_reverse_speed_mps", 0.08), 0.01, 0.10);   // 0.05 -> 0.08 (2026-12-11)
```

</details>

### `mission_node.cpp:3646-3649`

- 이유: 로봇 기동 직후엔 Pi 카메라 연결이 3 s 읽기보다 오래 걸려 태그 0건, 그 상태로 칸막이 쪽으로 가서 부딪힘
- 한 일: 읽기 전에 /pi_cam/bin_tag_pose 발행자 연결을 최대 pi_tag_connect_s까지 기다림
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:3646-3649`

<details><summary>원래 주석</summary>

```
// Pi-camera tag read for s seconds that first waits (<= pi_tag_connect_s) until /pi_cam/bin_tag_pose has a matched
// publisher: the relay streams only once our subscription reaches it, and right after a robot bringup that took
// longer than the whole 3 s read (real 20261211-221915: no tag read, the lookup drove to bin_look_0 by the divider
// and hit it). Returns the tag messages received.
```

</details>

### `mission_node.cpp:5250-5252`

- 이유: 열린 그리퍼 손가락이 후방 검사에 장애물로 잡혀 모든 포켓 탈출 거부
- 한 일: 손가락 높이 띠를 카메라 y 기준으로 움직여 제외
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5250-5252`

<details><summary>원래 주석</summary>

```
// Ignore elevated open gripper jaws at q_rear while keeping floor obstacles (z <= 82 mm).
// Band follows the camera y: real 20261211-113519 saw the right jaw at y -95..-115 mm (camera y -20 mm,
// z 87..103 mm, 17..26 mm behind) just outside a fixed |y| < 95 mm and refused every pocket exit.
```

</details>

### `mission_node.cpp:548-552`

- 이유: 태그로 계산한 남쪽 칸 도크가 같은 통인데 회차마다 ~10 cm 바뀜, 팔 거리 345-394 mm
- 한 일: 남쪽 칸은 고정 대기·도크 위치(x 1.26)로 직진 진입
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:548-552`

<details><summary>원래 주석</summary>

```
// south bay (slot 0) fixed stops instead of the tag-derived diagonal mouth dock: Nav2 to the stage facing south on
// open floor, straight south down the bay to the dock beside the bin (no turn), arm joint1 ~ +90 deg to the bin the
// LiDAR U-box measures there. The tag-derived dock moved ~10 cm between runs with the same bin (real 12-11
// 221318 / 221915) and left r_j1 345..394 mm. Map walls + 246 x 196 bin, bin +-3 cm: 35 mm clear at x 1.28;
// x 1.26 (2 cm west, more room to the bin front, r_j1 ~0.34 m to the observed bin centre)
```

</details>

### `mission_node.cpp:593-595`

- 이유: 도크 거리 0.292 m면 도크 발자국이 통 상자에 닿아 costmap이 마지막 구간 거부
- 한 일: 포켓 입구 도크 거리 최소 0.312 m
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:593-595`

<details><summary>원래 주석</summary>

```
// joint1 -> drop distance the shallow pocket mouth dock is placed at. Not below 0.312: at 0.292 the dock footprint
// touches the bin's own 246 x 196 box from the same tag pose (0 mm, 12 mm at 0.312) and the costmap refused the
// final segment (real 20261211-210656). The 337..365 mm reach seen at the dock comes from the tag pose error.
```

</details>

### `mission_node.cpp:699-701`

- 이유: 원본 /scan의 88 %가 로봇 몸체(LiDAR 뒤 55 mm)를 찍어 여유 검사가 모두 0
- 한 일: /scan_cm(근거리·몸체 내부 점 제거)을 씀
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:699-701`

<details><summary>원래 주석</summary>

```
// /scan_cm (scan_range_filter_node, up with Nav2): /scan without returns < 0.12 m and inside the body box. The
// raw /scan hits the robot's own body 55 mm behind the LiDAR in 88% of frames (real 20261211-201835), which
// zeroed every footprint clearance check (pocket reach trim refused on all 4 docks)
```

</details>

### `mission_node.cpp:7906-7911`

- 이유: LiDAR로 통 위치를 고쳐도 costmap엔 이전 태그 위치 상자가 남아 마지막 구간 거부, 바닥에 내려놓음
- 한 일: 통 표시를 다시 발행하고 새 costmap 2장을 기다림
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:7906-7911`

<details><summary>원래 주석</summary>

```
// Into the bay of the tag (tx, ty, tyaw) and turned to face it at bin_pocket_turn_dist_m. Coordinates along the tag
// normal: u (toward the tag), v (to the open side). Stores verified odom turn pose in pocket_ctx_ so exit always
// returns to the exact LiDAR-verified turn point rather than recomputing from updated PnP tag coordinates.
// Re-publish the bin marks now and wait for two fresh global costmaps (<= 3.5 s): a bin pose just refined by the
// LiDAR U-box is otherwise checked against the box still drawn at the tag pose (real 20261211-221318: the bin moved
// 45 / 35 mm, "final pocket segment ... blocked on costmap", item set down on the floor)
```

</details>

### `mission_node.cpp:7958-7963`

- 이유: costmap 통 상자가 4-6 cm 틀려 남쪽 칸 마지막 구간 거부
- 한 일: 칸 안은 costmap 대신 LiDAR·지도 벽·쓰레기로 검사하고 고정 도크까지 직진
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:7958-7963`

<details><summary>원래 주석</summary>

```
// South bay with fixed stops (bin_pocket_fixed_dock): Nav2 only to the stage on open floor north of the bay, facing
// south; then straight south down the bay to the dock beside the bin with the approach controller, no turn in the
// bay. The arm reaches sideways (joint1 ~ +90 deg) to the bin the LiDAR U-box measures at the dock. No costmap
// inside the bay: bin_layer draws the bin at the tag pose, 4..6 cm off, and refused the final segment (real
// 20261211-210656 / -221318). The drive is checked against the live LiDAR (/scan_cm), the static map walls and the
// registered trash (below the LiDAR) instead. Exit: pocket_exit backs straight out to the stage.
```

</details>

### `mission_node.cpp:8932-8935`

- 이유: 이미 위험 셀 위에 서 있으면 costmap 회전 검사가 무용지물, 회전 중 뒷모서리가 칸막이에 부딪힘
- 한 일: 회전 전 /scan_cm 점이 쓸린 발자국 안에 있는지 검사
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8932-8935`

<details><summary>원래 주석</summary>

```
// closed-loop turn on odometry (slow, no costmap check: only used where the turn was measured to fit)
// LiDAR points (/scan_cm, body removed) the footprint + pad would sweep through on an in-place turn by dyaw. The
// costmap sweep alone missed it when the robot already stood on lethal cells: real 20261211-221915, the start-occupied
// escape turned +35 deg with the divider 15 mm off the rear-right corner and the corner hit it (scan min 0 mm).
```

</details>

### `mission_node.cpp:9457-9459`

- 이유: 놓은 뒤 '통 밖'인데 그 물체를 다시 못 찾음(통 31 앞 7 cm에 선 PET)
- 한 일: 놓기 확인이 본 위치에 대상을 다시 등록
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9457-9459`

<details><summary>원래 주석</summary>

```
// Placed but the image says "not in the bin": look where the place check saw the item (still standing at the bin)
// and register it again as a pick candidate, so the pick loop picks it up instead of exploring elsewhere
// (real 20261211-115859: PET standing 7 cm in front of bin 31; the explore viewpoints never looked there).
```

</details>

### `mission_node.cpp:9662-9663`

- 이유: Pi 카메라 모드에선 LiDAR 통 확인을 건너뛰어 먼 읽기 위치(65 mm 틀림)에서 통 밖으로 놓음
- 한 일: 어느 카메라로 읽든 LiDAR 확인을 함
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9662-9663`

<details><summary>원래 주석</summary>

```
// whichever camera read the tag: with bin_tag_camera "pi" this whole check (LiDAR U-box, reach, trim) was skipped and
// the can was released from a far-read pose 65 mm off, outside the bin (real 20261211-210656)
```

</details>

### `mission_node.cpp:9732-9734`

- 이유: 몸체를 찍은 점 때문에 4개 도크 모두 여유 0
- 한 일: 정지 발자국 안 점은 장애물에서 제외
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9732-9734`

<details><summary>원래 주석</summary>

```
// raw /scan hits the robot's own body ~55 mm behind the LiDAR (base_link (-0.09, 0)): a point inside the
// standing footprint is not an obstacle (it would already be touching). Counting it made the clearance
// exactly 0 on all 4 docks of real 20261211-201835, while the bin lip ahead left 24..35 mm for the trim
```

</details>

### `mission_node.cpp:9743-9745`

- 이유: costmap 통 상자가 4-6 cm 틀려 실제 28 mm 여유가 있는데 미세 이동 거부
- 한 일: LiDAR U-box로 측정한 통 상자로 검사
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9743-9745`

<details><summary>원래 주석</summary>

```
// the bin's own box from the LiDAR U-box just locked (its 25 mm front lip is below the LiDAR), not the
// costmap: bin_layer still draws the box at the tag pose 4..6 cm off, which refused the trim with 28 mm of
// real LiDAR clearance (real 20261211-213219). Swept footprint vs the 196 x U-box-width box, base_link.
```

</details>

### `mission_node.cpp:9834-9835`

- 이유: 전체 크리프 경로가 통에 닿아 건너뛰었고 PET가 3 cm 못 미쳐 떨어짐
- 한 일: 놓기 범위 안에 드는 가장 짧은 크리프를 시도
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9834-9835`

<details><summary>원래 주석</summary>

```
// shortest creep that still leaves the bin centre inside the place clamp (r_j1 <= 0.338 m): tried when
// the full creep's drive line touches the bin (real 20261211-115859: skipped, PET dropped 3 cm short)
```

</details>

### `mission_node.cpp:9960-9965`

- 이유: 반경을 조용히 잘라 놓기 위치가 통 벽 위로 감(388 → 338 mm)
- 한 일: 목표까지 못 닿으면 계속 쥐고 실패 처리, 25 mm 이내만 0.338 m로 잘라 놓음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:9960-9965`

<details><summary>원래 주석</summary>

```
// A pocket drop must reach the observed target itself. Silently clamping the radius can move the
// release point onto the bin wall (real run 20261211-154544: 388 -> 338 mm). Keep holding so the
// delivery failure path can safely recover instead of opening at an unverified point.
// up to pocket_reach_tol_m past 0.338 the release is clamped to 0.338 on the same bearing: <= 25 mm short of the
// U-box centre keeps a 66 mm can inside the 196 x 246 mm box (357 mm refused real 20261211-213219; the 388 ->
// 338 mm wall hit of -154544 was 50 mm short)
```

</details>

### `trash_search.yaml:48-50`

- 이유: 팔 회전 중 TF 2.7 s 지연으로 같은 물체가 유령 중복 대상이 됨
- 한 일: 최신 TF는 0.25 s 이내일 때만 쓰고 아니면 다음 프레임
- 위치: `ros2_ws/src/factrio_perception/config/trash_search.yaml:48-50`

<details><summary>원래 주석</summary>

```
# Fallback, PC /tf at the frame stamp; when packed robot TF is missing on a frame, accept latest odom->camera
# ONLY within max_tf_lag_s (0.25 s) and otherwise retry the next /rgbd/frame (2.7 s lag during arm pan created
# ghost duplicate #0 in real run 20261211-104612). Per capture: tf_mode, tf_lag_ms.
```

</details>

### `gemini_action_node.cpp:163-165`

- 이유: 세운 종이팩 폭 게이트가 실제 잡을 수 있는 것도 막음(64 vs 63 mm, 6회 pick_unmeasured)
- 한 일: 게이트 끔, 측정값은 기록만
- 위치: `ros2_ws/src/factrio_policy/src/gemini_action_node.cpp:163-165`, `ros2_ws/src/factrio_policy/src/gpt_action_node.cpp:162-164`

<details><summary>원래 주석</summary>

```
// upright carton jaw-span gate (measured cross-section vs the fixed jaw direction): off since 2026-12-11 -- the
// jaws square a standing carton up anyway, and the gate only blocked real grasps (115859: 64 vs 63 mm from a
// clamped 54x42 guess, then 6x pick_unmeasured with the carton against a wall). The measurement is still logged.
```

</details>

## 2026-12-12

### `viewpoint_planner.hpp:63-64`

- 이유: 탐색 종료 기준 0.03 m²면 0.03-0.04 m²만 보이는 뷰포인트 5곳을 ~3분 돌아다님(2곳은 도달 불가)
- 한 일: min_gain 0.05 m²로 올림
- 위치: `ros2_ws/src/factrio_mission/include/factrio_mission/viewpoint_planner.hpp:63-64`

<details><summary>원래 주석</summary>

```
// no viewpoint below this total gain -> search done. 0.03 sent the real robot to 5 viewpoints seeing 0.03-0.04 m^2 each
// (x3-x7, ~3 min, two of them unreachable; real 2026-12-12) -> 0.05 (x1 0.31 / x2 0.07 m^2 kept)
```

</details>

### `mission_node.cpp:10419-10421`

- 이유: 평평한 물체(30 mm 종이팩)가 바닥 맞춤 오차에 묻혀 '없음' 3번, 끝내 못 집음
- 한 일: VLM이 확인한 평평한 물체는 depth로 버리지 않고 집기 모델이 판단
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:10419-10421`

<details><summary>원래 주석</summary>

```
// a flat item the VLM already confirmed as trash sits at the depth threshold (min_height 24 mm): a floor fit a few
// mm high hides it (real 20261212-143338: 30 mm carton, verify floor offset +8 mm, "gone" 3x, never picked) ->
// let the pick model judge from the image instead of dropping the target
```

</details>

### `mission_node.cpp:1354-1356`

- 이유: +1.5 mm 기준으로 납작한 물체를 쥔 것을 빈손으로 판정, 재시도가 그리퍼를 열어 놓침
- 한 일: 쥠 판정은 전류로, 위치 여유는 파라미터(0.5 mm)로
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:1354-1356`

<details><summary>원래 주석</summary>

```
// the current tells empty from held (empty close: <= 0.011 A at -6.9..-8.6 mm); the position only has to
// stop short of the close target. +1.5 mm dropped a flattened item held at -7.3 mm / 0.213 A (real
// 20261212-214018 pick_item_3_try_1: judged empty, the retry opened the jaws)
```

</details>

### `mission_node.cpp:2894-2895`

- 이유: Pi 카메라(낮은 앞쪽)로 태그가 작거나 흐려 아무것도 등록 안 됨
- 한 일: 빈손이면 손목 D435로 이어서 읽음
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:2894-2895`

<details><summary>원래 주석</summary>

```
// Pi first; nothing new registered (tag too small / blurred at the low front camera, real 2026-12-12 18:40)
// -> the wrist D435 reads it here as in the wrist mode (empty-handed only, see carrying_ above)
```

</details>

### `mission_node.cpp:464-468`

- 이유: 통 배달 정지 거리가 0.45 m라 멀었음
- 한 일: bin_nav_standoff 0.45 → 0.40 m
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:464-468`

<details><summary>원래 주석</summary>

```
// ---- bins at unknown positions: every front Pi-camera AprilTag (30/31/32) is put on the map (TF at the
// frame stamp) and averaged. Delivery drives to bin_nav_standoff_m in front of the tag (along its normal);
// an unseen bin is looked for by turning in place, then at the search viewpoints and the start pose.
// 0.45: the goal in front of the south slot stays clear of the divider at x ~0.97 m
// 0.45 -> 0.40 (2026-12-12): Nav2 stop 400 mm from the tag
```

</details>

### `mission_node.cpp:510-512`

- 이유: 먼 읽기에 근거리용 20 mm 벽 잔차 기준을 적용해 태그 14/18 프레임을 다 버림, 통 3개 모두 미확인
- 한 일: 먼 읽기 벽 잔차 기준을 0.05 m로 따로 둠
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:510-512`

<details><summary>원래 주석</summary>

```
// far reads only pick a slot (ray within bin_far_slot_dy_m 0.15 m of it), so the 20 mm close-read gate is too strict:
// real 2026-12-12 18:40 at bin_far_look, the Pi camera saw tag 31 in 14 of 18 frames (1.40 m, +20 deg -> slot 1,
// 23 mm off) but the LiDAR-to-map residual was 21-28 mm (north wall) -> every read dropped, all 3 bins unseen
```

</details>

### `mission_node.cpp:8623-8626`

- 이유: 대기 위치 회전 원이 위험이라 후진이 상한(+0.25 m)까지 가서 입구 뒤 272 mm, 재시도마다 더 멀어져 HOLD_STOP(캔은 이미 통 안)
- 한 일: 칸 깊이 기준으로 후진 종료 판정
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8623-8626`

<details><summary>원래 주석</summary>

```
// depth into the bay along the inbound line (entry -> dock), m: <= pocket_out_depth_m = back past the bay mouth.
// Real run 2026-12-12 18:21: the stage turning circle was lethal, so the back-out ran on to its +0.25 m cap and ended
// 272 mm BEHIND the entry; "rem to entry" > 0.12 then failed it, and each retry backed further away (rem 817 mm)
// until a wall stopped it -> HOLD_STOP with the can already verified in the bin.
```

</details>

### `camera_calib_real.yaml:1-5`

- 이유: LiDAR 벽 기준 맞춤(depth ×1.029, joint1 -2.73°)이 벽 점은 줄였지만 칸막이에 붙은 캔을 벽 안으로 밀어냄
- 한 일: 적용 안 함. 카메라·LiDAR 중 어느 쪽 오차인지 줄자 기준 측정 후 결정
- 위치: `ros2_ws/src/factrio_perception/config/camera_calib_real.yaml:1-5`

<details><summary>원래 주석</summary>

```
# Wrist D435 vs map calibration for the floor-trash detector, real robot (Isaac: camera_calib_sim.yaml).
# Not applied (2026-12-12): a fit on same-instant LiDAR walls (bags 162024 / 170137) gave depth x1.029 and a -2.73 deg
# turn about joint1 (wall points 21.8 / 29.1 -> 7.3 / 7.0 mm median), but it pushed the can standing against the
# divider (x 0.93 face) into the wall cells (centre 0.921 -> 0.945). Camera or LiDAR bias unknown: needs a
# tape-measured reference before setting these.
```

</details>

### `trash_detector.hpp:89-90`

- 이유: 손목 카메라 depth 배율·joint1 회전 오차 가능성
- 한 일: 보정 파라미터(depth_scale, cam_joint1_offset)만 추가, 기본값은 보정 없음
- 위치: `ros2_ws/src/factrio_perception/include/factrio_perception/trash_detector.hpp:89-90`

<details><summary>원래 주석</summary>

```
// wrist camera vs LiDAR (map) calibration: depth reads short by a scale, and the camera sits turned about the
// joint1 axis (base frame x, y) -- fitted on same-instant LiDAR walls (real 2026-12-12)
```

</details>

### `pi_camera_relay_node.cpp:129-132`

- 이유: /pi_cam/compressed를 bag에 기록하면 카메라가 계속 켜져 제어 루프 overrun 56회
- 한 일: 카메라가 이미 켜져 있을 때만 나오는 /pi_cam/record/compressed 추가
- 위치: `ros2_ws/src/factrio_perception/src/pi_camera_relay_node.cpp:129-132`

<details><summary>원래 주석</summary>

```
// bag copy of the 640x480 JPEG, published only while the camera already runs for a real consumer (tag reads,
// /pi_cam/compressed viewers): its subscribers do NOT start the camera (hasSubscribers ignores it). Recording
// /pi_cam/compressed itself kept the camera streaming all run (real 2026-12-12 19:12: 56 controller overruns,
// arm missing scan postures)
```

</details>

### `trash_search_node.cpp:466-467`

- 이유: PET 첫 프레임이 화면 가장자리에 잘려 VLM이 캔으로 판단
- 한 일: 가장자리에 잘렸던 후보가 온전히 보이면 다시 판정 요청
- 위치: `ros2_ws/src/factrio_perception/src/trash_search_node.cpp:466-467`

<details><summary>원래 주석</summary>

```
// real 2026-12-12 18:53: the PET's first frame (v2_04) cut it at the image edge and the VLM called it a can;
// v2_05 saw it whole -> send that one for a second check (its category replaces the first)
```

</details>

### `real_mission.sh:358-363`

- 이유: /pi_cam/compressed를 bag에 넣으면 카메라가 계속 켜져 제어 루프 overrun 56회. bag 기록기가 터미널 신호로 멈춰 0바이트 bag
- 한 일: bag에는 /pi_cam/record/compressed만(카메라 켤 때만 나옴). 기록기는 --disable-keyboard-controls로 실행
- 위치: `scripts/real_mission.sh:358-363`
- 함께 언급된 날짜: 2026-12-08, 2026-12-12

<details><summary>원래 주석</summary>

```
# 7. Optional MCAP bag recording. /pi_cam/record/compressed = the Pi frames only while the camera runs for the
# mission's tag reads (its subscribers never start the camera). /pi_cam/compressed and /pi_cam/bin_tag_pose stay out:
# subscribing keeps the RPi camera (+ AprilTag) running all run (real 2026-12-12 19:12 with BAG_PICAM=1: 56 controller
# overruns, arm missing scan postures). BAG_PICAM=1 still adds /pi_cam/compressed for a camera-on-all-run test.
# --disable-keyboard-controls: with `set -m` the recorder is a background job, and its keyboard handler touching the
# terminal stopped it (SIGTTOU, state T) before it wrote anything: 2026-12-08 run had a 0-byte bag.log and no bag
```

</details>

## 날짜 미상

### `mission_node.cpp:12912-12917`

- 이유: 대상을 처음부터 costmap에서 빼면 Nav2가 그 위로 계획해 종이팩을 0.6 m 밀어냄
- 한 일: Nav2 구간 동안은 표시 유지, 마지막 approach_point에서만 뺌
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:12912-12917`

<details><summary>원래 주석</summary>

```
// it stays in the costmaps during the Nav2 leg (approach_target keep_marked) and becomes "approaching"
// (off the costmaps) only for the final approach_point: unmarked from the start, Nav2 planned straight
// over it from the far side and pushed the item 0.6 m away (Isaac run 23, paper pack). The outcome below
// replaces the status.
// approach -> look re-check -> pick. pick_bad_orientation / pick_out_of_reach: re-approach with the pose
// gpt_action measured (lying object: along its long axis), up to pick_reposition_max times
```

</details>

### `mission_node.cpp:152-153`

- 이유: 회전 원이 막힌 곳에서 회전 없이 보낸 구간이 60 s 후 시간 초과
- 한 일: 주행 흔적을 따라 후진 후 회전 원 다시 확인
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:152-153`

<details><summary>원래 주석</summary>

```
// depart turn needed but the turning circle is blocked: back out along the driven trail up to this far, then
// re-check the circle (Isaac run 24: legs sent unturned from such spots timed out after 60 s)
```

</details>

### `mission_node.cpp:3104-3107`

- 이유: 통 자체(16 cm)가 쓰레기 높이 범위라 후보로 잡힘
- 한 일: 근거리로 읽은 통은 상자로, 먼 통은 반경으로 후보에서 제외(통 바로 앞 쓰레기는 유지)
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:3104-3107`

<details><summary>원래 주석</summary>

```
// depth search candidate on a known bin (the bin is 16 cm tall: inside the trash height band)
// a depth candidate that is the bin itself: inside a bin whose tag was read up close (its 246 x 196 mm box +
// bin_skip_margin_m, so trash just in front of it stays a candidate, scenario S18), else within bin_skip_radius_m of
// a far-read / inferred bin (pose too rough for a box)
```

</details>

### `mission_node.cpp:377-379`

- 이유: 통 구간 한 번 실패로 회차가 끝나고 귀환이 그리퍼를 열어 바닥에 놓음
- 한 일: 재시도 후 그 자리에 내려놓고 다음 물체로, bin_fail_max_items 넘으면 귀환
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:377-379`

<details><summary>원래 주석</summary>

```
// bin leg failed while holding: extra Nav2 tries, then set the item down here (back in the registry) and go
// on with the next one; after bin_fail_max_items such items the run returns home (Isaac run 22: one failed
// bin leg ended the run and the return home opened the gripper mid-floor)
```

</details>

### `mission_node.cpp:4230-4237`

- 이유: 통 배달 목표에 회전 가능 조건을 걸면 캔 통 정지점이 칸 밖으로 175 mm 밀려남
- 한 일: 통 배달 목표는 회전 조건 빼고 발자국·쓰레기만 검사
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:4230-4237`

<details><summary>원래 주석</summary>

```
// Goal as sent to Nav2, or nullopt when its body sits on trash / a wall and no clear pose is near.
// A goal is clear when its rotation circle misses every trash disc and its footprint (at the goal yaw) misses
// the /map walls. Otherwise the nearest clear pose within goal_shift_max_m is used: first one whose rotation
// circle also clears the walls (can turn in place there), then one whose footprint only does.
// `exclude_id`: the target being approached (its disc is off the costmap while approaching); `face`: re-aim a
// moved goal at this point. Bin delivery goals (`bin_tag_*`) are fixed parking poses inside the walled bin bays: there
// the in-place-turn requirement is skipped (Isaac run 19: it moved the can-bin stop 175 mm out of its bay),
// only the footprint and trash checks apply.
```

</details>

### `mission_node.cpp:503-504`

- 이유: 정밀 도착 판정(50 mm)에서 61 mm 앞 멈춰 태그를 못 읽음
- 한 일: 관측 위치 근처면 그 자리에서 읽고 방향은 Spin 한 번으로 맞춤
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:503-504`

<details><summary>원래 주석</summary>

```
// a look leg Nav2 ended within this of the look pose still reads the tags there (Isaac run 26: stalled 61 mm
// off bin_look_1 under the 50 mm precise checker); a wrong heading is fixed by one checked Spin first
```

</details>

### `mission_node.cpp:506`

- 이유: 0.65 m 넘게 읽은 태그는 15 cm 이상 틀려 평균 통 위치를 망침
- 한 일: 0.65 m 이하만 등록
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:506`

<details><summary>원래 주석</summary>

```
// tags read from > 0.65 m landed 15+ cm off (Isaac runs 10-23: 0.68-1.8 m) and skewed the averaged bin pose
```

</details>

### `mission_node.cpp:5908-5910`

- 이유: 뒤에 통, 앞은 비었는데 모든 탈출이 거부되어 갇힘
- 한 일: 흔적 후진·직진 후진이 안 되면 앞이 빌 때 앞으로 조금 이동
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:5908-5910`

<details><summary>원래 주석</summary>

```
// back out along the driven trail; no trail -> straight backup; neither possible (something right behind,
// e.g. a bin; or only turned in place) -> nudge forward when the front is free (Isaac run 18: stuck with a
// bin 24 cm behind and nothing within 50 cm in front, every escape refused)
```

</details>

### `mission_node.cpp:8204-8206`

- 이유: MPPI가 칸막이를 돌아 입구를 10-35 cm 지나쳐 이미 통로에 정렬됐는데 312 mm 후진을 못 해 실패
- 한 일: 입구 통로 위 정지 자세면 도착으로 인정
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:8204-8206`

<details><summary>원래 주석</summary>

```
// Forward-arcing MPPI turning 90 deg around the divider often finishes 10-35 cm past `entry`, already aligned on
// the straight corridor toward `(ux, uy)` (Isaac seed 7: stopped at (1216, -61) mm facing -90 deg, 113 mm above
// the turn point, unable to reverse 312 mm back north). Accept any stationary pose on that entry corridor!
```

</details>

### `mission_node.cpp:928-929`

- 이유: LiDAR는 통 옆벽만 봐서 경로가 통 줄 사이로 들어감
- 한 일: 등록한 통을 bin_layer로 costmap에 그림
- 위치: `ros2_ws/src/factrio_mission/src/mission_node.cpp:928-929`

<details><summary>원래 주석</summary>

```
// registered bins -> costmaps (bin_layer, a second TrashMarkLayer): the LiDAR sees only their 16 cm side
// walls, not the 25 mm front lip, so plans ran between the side walls into the bin row (Isaac run 23)
```

</details>

### `trash_search_node.cpp:158-160`

- 이유: 고정 제외 원 때문에 통 바로 앞 쓰레기도 후보에서 빠짐
- 한 일: 근거리로 읽은 통은 실제 상자로만 제외, 이전에 원에 걸렸던 덩어리 재검사
- 위치: `ros2_ws/src/factrio_perception/src/trash_search_node.cpp:158-160`

<details><summary>원래 주석</summary>

```
// Registered bins (mission_node, tags read up close = n_obs > 0): the detector drops blobs inside their real
// 246 x 196 mm boxes (+ bin_box_margin_m) instead of the fixed exclude circles at the slots, so trash right in
// front of a bin is a candidate (scenario S18). Blobs the circles dropped before are re-checked now.
```

</details>
