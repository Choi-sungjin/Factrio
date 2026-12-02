# Factrio robot asset (Isaac Sim)

Self-contained USD asset of the Factrio robot: TurtleBot3 Waffle Pi + OpenMANIPULATOR-X, wrist RealSense D435 on the
project3 bracket, and an inverted front Raspberry Pi Camera V2. Reference it with `@./robot/factrio.usda@` (or wherever
you copy this directory). Every asset path inside is relative to this directory.

| Path | Contents |
| --- | --- |
| `factrio.usda` | Entry. Default prim `/factrio`, variantSet `Physics` = `physx` (default) / `physics` (engine-neutral) / `none` (visual only) |
| `payloads/base.usda` | One Xform per URDF link, URDF frame = prim frame (base_footprint is at the asset origin). Visuals and collision shapes (`purpose = guide`) sit at their URDF origins |
| `payloads/geometries.usd` | Mesh data converted from the original STL/OBJ meshes (millimetres, scaled 0.001 by each prim) |
| `payloads/materials.usda` | Looks: URDF material colours, and the OBJ `.mtl` colours of the Pi camera and wrist bracket |
| `payloads/sensors.usda` | Cameras `d435_color`, `d435_depth` and `pi_camera` under `camera_color_optical_frame`, `camera_depth_optical_frame` and `pi_camera_optical_frame`; RTX `OmniLidar` `lidar` (LDS-03, `/scan`) under `base_scan` and `IsaacImuSensor` `imu` under `imu_link`, same prims and values as waffle-rmx52, at the Factrio URDF frames |
| `payloads/robot.usda` | Isaac robot schema (links, joints) |
| `payloads/Physics/physics.usda` | Rigid bodies with URDF masses and inertias, convex collision approximations, joints with URDF limits, drives, physics materials |
| `payloads/Physics/physx.usda` | Articulation (self-collision on), joint velocity limits, arm armature, `gripper_right_joint` mimic of `gripper_left_joint` (`PhysxMimicJointAPI:rotX`) |
| `tools/build_factrio.py` | Generator: expands the factrio_description xacro (`use_sim:=true`) with the `xacro` Python module, no ROS |
| `tools/check_factrio.py` | Checks the built asset against an independent xacro expansion (needs `pxr`, stock usd-core is enough) |

## Joints and drives

| Joint | Drive | Values |
| --- | --- | --- |
| `wheel_left_joint`, `wheel_right_joint` | velocity | damping 1.5/24.5 N·m·s/rad, max 1.5 N·m, 24.5 rad/s (URDF XL430 limits) |
| `joint1`–`joint4` | position | 18.9 N·m/rad, 1.04 N·m·s/rad, max 4.1 N·m, armature 0.0055 (XM430-W350, as in waffle-rmx52). Limits use_sim: ±π, −2.15..1.5, −1.5..1.65, −1.30..1.97 rad |
| `gripper_left_joint` | position | 84 kN/m, 462 N·s/m, max 25 N, −0.015..0.02 m |
| `gripper_right_joint` | none | PhysX mimic of `gripper_left_joint` (multiplier 1). The mimic instance is `rotX` (PhysX only has `rotX/Y/Z` names; a single-DOF prismatic joint's DOF is implicit) |

USD angular values are in degrees. Fixed URDF links that have mass (casters, `base_scan`, `link1`, `pi_camera_link`,
`wrist_bracket`, `camera_link`) stay separate bodies joined by fixed joints, so each keeps its URDF inertia. Massless
links are Xforms that carry the TF frames.

## Rebuild

From the repository root, after changing the xacro or a value at the top of the generator (needs `pip install xacro`;
`usd-core` too for the check):

```bash
python3 sim/robot/tools/build_factrio.py     # expands factrio_description/urdf/turtlebot3_manipulation.urdf.xacro use_sim:=true
python3 sim/robot/tools/check_factrio.py     # optional check
```

The xacros are copied to a temporary directory where only `$(find factrio_description)` is redirected, so no ROS
install is needed. Both tools take `--description DIR` and `--urdf EXPANDED.urdf` (use an existing expansion instead).
The package is read at build time only; the built asset references nothing outside this directory.

## Notices

Meshes derive from ROBOTIS TurtleBot3 / OpenMANIPULATOR-X (Apache-2.0, `LICENSES/ROBOTIS-Apache-2.0.txt`) and the
RealSense D435 description (Apache-2.0, Copyright 2023 RealSense, Inc., `LICENSES/RealSense-Apache-2.0.txt`). The
project3 bracket and Pi camera meshes are Factrio's own. The meshes are converted to USD here.
