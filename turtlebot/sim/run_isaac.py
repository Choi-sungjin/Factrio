"""Isaac Sim 6.1 plant for the virtual OpenCR: opens sim/scene.usda, and the board (opencr/board.py, same firmware
emulation as the kinematic run) moves the Waffle articulation instead of integrating it.

  ~/isaacsim6_venv/bin/python sim/run_isaac.py [--headless]
  ros2 launch launch/vbot.launch.py          # second terminal, wall clock like the real robot (no /clock)

Board thread -> plant: wheel speed targets [rad/s], servo setpoints [rad] (joint1-4, gripper servo).
Plant -> board: wheel / joint positions and velocities, IMU from the base pose.
Use --ros-setup to publish the simulated RGB, depth and LiDAR streams via the C++ sensor relay.
"""
import argparse
import csv
import math
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opencr'))

parser = argparse.ArgumentParser()
parser.add_argument('--scene', type=Path, default=HERE / 'scene.usda')
parser.add_argument('--port', default='/tmp/vopencr')
parser.add_argument('--headless', action='store_true')
parser.add_argument('--ros-setup', help='absolute Linux path to recycling_robot install/setup.bash')
parser.add_argument('--ros-domain', type=int, default=42)
parser.add_argument('--calibration', type=Path, help='measured simulator camera, LiDAR and material profile')
parser.add_argument('--trace', type=Path, help='optional Real2Sim CSV of wheel targets, encoders and ground truth')
parser.add_argument('--sort-trace', type=Path, help='write evaluator-only world poses for the paper sorting trial')
parser.add_argument('--stop-file', type=Path, help='end the simulator normally when this file appears')
parser.add_argument('--sensor-size', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'), default=(320, 240))
parser.add_argument('--steps', type=int, default=0, help='exit after N physics updates; zero runs continuously')
args = parser.parse_args()
if not (32 <= args.sensor_size[0] <= 1280 and 32 <= args.sensor_size[1] <= 720):
    parser.error('sensor size must be between 32x32 and 1280x720')
sys.path.insert(0, str(HERE.parent / 'recycling_robot' / 'recycling_bringup' / 'isaac'))

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({'headless': args.headless})
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

from host_io import RosSensors, WslBoard  # noqa: E402
if os.name != 'nt':
    import board as vb  # noqa: E402

WHEELS = ['wheel_left_joint', 'wheel_right_joint']
ARM = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
# Gripper servo angle -> finger travel. ponytail: the plugin's RAD_TO_METER (-0.015 m/rad) taken as the real
# linkage; measure finger opening vs servo ticks on the robot and replace.
GRIPPER_M_PER_RAD = -0.015
G = np.array([0.0, 0.0, -9.80665])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate_inv(q, v):
    """World vector -> body frame."""
    return qmul(qmul(conj(q), np.array([0.0, *v])), q)[1:]


class IsaacPlant:
    """board thread calls step(); the Isaac main thread calls sync() after each app.update()."""

    def __init__(self, body):
        self.body, self.lock = body, threading.Lock()
        names = list(body.dof_names)
        self.wheel_idx = [names.index(n) for n in WHEELS]
        self.arm_idx = [names.index(n) for n in ARM]
        self.wheel_dofs, self.arm_dofs = body.get_dof_indices(WHEELS), body.get_dof_indices(ARM)
        pos = body.get_dof_positions().numpy()[0]
        self.cmd = None
        self.brake_angles = None
        self.prev = None  # (t, position, quaternion, velocity) for the IMU
        q = self.base_pose()[1]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        # the real cIMU starts its fusion at yaw 0: report orientation relative to the start heading
        self.q0_inv = np.array([math.cos(yaw / 2), 0.0, 0.0, -math.sin(yaw / 2)])
        self.state = self.read(pos, np.zeros_like(pos), q, np.zeros(3), np.array([0.0, 0.0, 9.80665]))

    def servo_angles(self, pos):
        return [float(pos[i]) for i in self.arm_idx[:4]] + [float(pos[self.arm_idx[4]]) / GRIPPER_M_PER_RAD]

    def base_pose(self):
        p, q = self.body.get_world_poses()
        return p.numpy()[0].astype(float), q.numpy()[0].astype(float)  # quaternion w, x, y, z

    def read(self, pos, vel, q, gyro, acc):
        qv = vel[self.arm_idx]
        return {'wheel_pos': [float(pos[i]) for i in self.wheel_idx], 'wheel_vel': [float(vel[i]) for i in self.wheel_idx],
                'joint_pos': self.servo_angles(pos),
                'joint_vel': [float(v) for v in qv[:4]] + [float(qv[4]) / GRIPPER_M_PER_RAD],
                'quat': tuple(float(x) for x in qmul(self.q0_inv, q)), 'gyro': tuple(gyro), 'acc': tuple(acc)}

    def step(self, dt, wheel_cmd, joint_cmd):
        with self.lock:
            self.cmd = (list(wheel_cmd), list(joint_cmd))
            return self.state

    def sync(self, now):
        with self.lock:
            cmd = self.cmd
        pos = self.body.get_dof_positions().numpy()[0]
        if cmd is not None:
            wheels, servos = cmd
            # Model the drive controller holding its last encoder position at rest.
            # Low-speed caster rolling otherwise exposes idle creep in a pure velocity drive.
            if all(abs(v) < 1e-6 for v in wheels):
                measured = pos[self.wheel_idx]
                if self.brake_angles is None:
                    self.brake_angles = measured.copy()
                wheels = np.clip(4*(self.brake_angles-measured), -.35, .35).tolist()
            else:
                self.brake_angles = None
            self.body.set_dof_velocity_targets(wheels, dof_indices=self.wheel_dofs)
            self.body.set_dof_position_targets(servos[:4] + [servos[4] * GRIPPER_M_PER_RAD], dof_indices=self.arm_dofs)
        vel = self.body.get_dof_velocities().numpy()[0]
        p, q = self.base_pose()
        gyro, acc = np.zeros(3), -rotate_inv(q, G)
        # ponytail: IMU from finite differences of the base pose at frame rate (noisy at 60 Hz, no sensor noise or
        # bias); switch to an Isaac IMU sensor prim when IMU fidelity matters.
        if self.prev is not None and now > self.prev[0]:
            dt = now - self.prev[0]
            dq = qmul(conj(self.prev[2]), q)
            angle = 2 * math.atan2(np.linalg.norm(dq[1:]), dq[0])
            gyro = dq[1:] / (np.linalg.norm(dq[1:]) or 1.0) * angle / dt
            v = (p - self.prev[1]) / dt
            acc = rotate_inv(q, (v - self.prev[3]) / dt - G)
            self.prev = (now, p, q, v)
        else:
            self.prev = (now, p, q, np.zeros(3))
        state = self.read(pos, vel, q, gyro, acc)
        with self.lock:
            self.state = state


def main():
    if not omni.usd.get_context().open_stage(str(args.scene)):
        raise RuntimeError(f'cannot open {args.scene}')
    stage = omni.usd.get_context().get_stage()
    root = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    rig = None
    if args.ros_setup:
        from sensor_rig import SensorRig
        rig = SensorRig(stage, str(root.GetPath()), tuple(args.sensor_size), args.calibration)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(5):
        app.update()
    plant = IsaacPlant(Articulation(str(root.GetPath())))
    board = (WslBoard(plant, args.port) if os.name == 'nt'
             else vb.Board(plant, args.port, plant.state['joint_pos']).start())
    relay = None
    trace = None
    sorting = None
    step = 0
    t_wall = time.monotonic() - timeline.get_current_time()
    try:
        relay = RosSensors(args.ros_setup, args.ros_domain) if rig else None
        if args.sort_trace:
            carton = stage.GetPrimAtPath('/World/PaperCarton')
            tip = next(p for p in stage.Traverse() if p.GetName() == 'end_effector_link')
            wrist = tip.GetParent()
            jaws = [wrist.GetChild('gripper_left_link'), wrist.GetChild('gripper_right_link')]
            sorting = args.sort_trace.open('x', newline='', encoding='utf-8')
            poses = csv.writer(sorting)
            poses.writerow(['wall_ns', 'sim_s', 'base_x', 'base_y', 'tip_x', 'tip_y', 'tip_z',
                            'carton_x', 'carton_y', 'carton_z', 'carton_bottom', 'carton_top', 'finger_m',
                            'left_slide_m', 'right_slide_m'])
            from pxr import Gf
            half = carton.GetAttribute('size').Get() / 2
            corners = [Gf.Vec3d(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
        if args.trace:
            trace = args.trace.open('x', newline='', encoding='utf-8')
            writer = csv.writer(trace)
            writer.writerow(['wall_s', 'sim_s', 'target_left_rad_s', 'target_right_rad_s',
                             'measured_left_rad_s', 'measured_right_rad_s', 'x_m', 'y_m'])
        while app.is_running() and (not args.steps or step < args.steps):
            app.update()
            now = timeline.get_current_time()
            plant.sync(now)
            if os.name == 'nt':
                board.exchange()
            step += 1
            if relay and step % 6 == 0:
                relay.publish(rig)
            if trace and step % 6 == 0:
                position, _ = plant.base_pose()
                writer.writerow([time.monotonic(), now, *(plant.cmd or ([0, 0], []))[0],
                                 *plant.state['wheel_vel'], *position[:2]])
                trace.flush()
            if sorting and step % 6 == 0:
                xf = omni.usd.get_world_transform_matrix(carton)
                heights = [xf.Transform(v)[2] for v in corners]
                tip_xyz = omni.usd.get_world_transform_matrix(tip).ExtractTranslation()
                inv_wrist = omni.usd.get_world_transform_matrix(wrist).GetInverse()
                jaw_y = [(omni.usd.get_world_transform_matrix(jaw)*inv_wrist).ExtractTranslation()[1] for jaw in jaws]
                poses.writerow([time.time_ns(), now, *plant.prev[1][:2], *tip_xyz,
                                *xf.ExtractTranslation(), min(heights), max(heights),
                                plant.state['joint_pos'][-1] * GRIPPER_M_PER_RAD, jaw_y[0]-.021, -jaw_y[1]-.021])
                sorting.flush()
            if args.stop_file and step % 6 == 0 and args.stop_file.exists():
                break
            ahead = now - (time.monotonic() - t_wall)
            if ahead > 0:  # the board runs on the wall clock like the real one: keep physics at real time
                time.sleep(ahead)
    finally:
        if sorting:
            sorting.close()
        if trace:
            trace.close()
        if relay:
            relay.close()
        board.close()


try:
    main()
finally:
    app.close()
