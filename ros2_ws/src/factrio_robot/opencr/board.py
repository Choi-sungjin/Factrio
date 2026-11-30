"""Virtual OpenCR for the Waffle MPX (TurtleBot3 Waffle Pi + OpenMANIPULATOR-X).

The real board runs ROBOTIS turtlebot3_manipulation.opencr (OpenCR core 1.5.3, library turtlebot3_ros2
V221004R1, FIRMWARE_VER 5) and acts as a DYNAMIXEL Protocol 2.0 *slave* (ID 200, model 0x5000) on its USB port.
This file plays that firmware on a pseudo-terminal, so the real ROS side
(turtlebot3_manipulation_hardware -> DynamixelSDK -> ping / read / write) runs unchanged.

Copied from the firmware sources (turtlebot3.cpp, turtlebot3_motor_driver.cpp, Dynamixel2Arduino slave.cpp):
  - control table: same addresses, sizes and registration order (write callbacks fire in that order)
  - read: unregistered bytes and items cut by the read range come back as 0; write: only items fully inside the
    range are written, then the firmware write callback runs per item
  - heartbeat (addr 19): connected while it changes, disconnected after 500 ms without change; the state-change
    cycle returns early like update_connection_state_with_ros2_node()
  - goal position / profile writes (220, 221, 304, 305, 328, 329) apply only while connected, then clear the flag
    (the firmware clears the joint flag on 305 instead of the gripper flag - copied as is)
  - wheels: every 20 ms, cmd_vel x 0.01 clamped to +-0.266 m/s / +-1.855 rad/s, zero while disconnected,
    -> goal velocity units (x 1263.632956882, clamp +-337, truncated)
  - present values refreshed every 20 ms (INTERVAL_MS_TO_UPDATE_CONTROL_ITEM), in servo units:
    position ticks, velocity 0.229 rpm units
  - IMU re-calibration (addr 59) blocks the loop, so its status packet is late like the real board

Servo side (inside the bus, not the firmware): XM430 position mode with Profile Velocity / Acceleration
(trapezoid, 0 = unlimited), wheels in velocity mode. The plant (kinematic here, Isaac in sim/run_isaac.py) only
moves the joints to these setpoints and reports what happened.

Not emulated: buttons, RC100, LEDs, sonar/IR, buzzer, read-back flags (222, 306, 330, 344), motor currents (0).

Run without a simulator (kinematic plant):  python3 opencr/board.py --port /tmp/vopencr
"""
import math
import os
import select
import signal
import struct
import sys
import threading
import time
import tty

ID = 200
MODEL_NUMBER = 0x5000
FIRMWARE_VER = 5
MODEL_INFORM = 3  # Waffle_OpenManipulator
HEARTBEAT_TIMEOUT_MS = 500
INTERVAL_MS = 20  # INTERVAL_MS_TO_CONTROL_MOTOR = INTERVAL_MS_TO_UPDATE_CONTROL_ITEM

# turtlebot3.cpp waffle_with_manipulator_info + begin(): max_linear = r * 2pi * 77 rpm / 60, max_angular = max_linear / turning_radius
WHEEL_RADIUS, WHEEL_SEPARATION, TURNING_RADIUS = 0.033, 0.287, 0.1435
MAX_LIN = WHEEL_RADIUS * 2 * math.pi * 77 / 60
MAX_ANG = MAX_LIN / TURNING_RADIUS
VELOCITY_CONSTANT_VALUE, LIMIT_X_MAX_VELOCITY = 1263.632956882, 337  # turtlebot3_motor_driver.cpp

# XM430 / XL430 units (e-Manual)
RAD_PER_TICK = 2 * math.pi / 4096
RAD_S_PER_VEL = 0.229 * 2 * math.pi / 60  # Present/Goal/Profile Velocity unit
RAD_S2_PER_ACC = 214.577 * 2 * math.pi / 3600  # Profile Acceleration unit (rev/min^2)
ZERO_TICK = 2048  # arm position mode: 0 rad = 2048 (plugin convert_tick_to_radian)

# Calibration knobs (not measured on this robot yet; set from a real-robot log)
IMU_CALIB_S = float(os.environ.get('VOPENCR_IMU_CALIB_S', '0.5'))  # gyro calibration time, firmware gives up at 5 s
WHEEL_TAU = float(os.environ.get('VOPENCR_WHEEL_TAU', '0.0'))  # wheel speed first-order lag [s], 0 = instant
BATTERY_V = float(os.environ.get('VOPENCR_BATTERY_V', '12.0'))

# (address, struct format) in firmware registration order: Slave default items, then TurtleBot3Core::begin()
ITEMS = [(0, 'H'), (6, 'B'), (7, 'B'), (9, 'B'),
         (2, 'I'), (10, 'I'), (14, '?'), (15, '?'), (16, '?'), (18, 'b'), (19, 'B'),
         (20, '?'), (21, '?'), (22, '?'), (23, '?'), (26, '?'), (27, '?'), (28, '?'), (29, '?'),
         (30, 'H'), (34, 'I'), (38, 'f'), (42, 'I'), (46, 'I'), (50, 'B'),
         (59, '?')] + [(a, 'f') for a in range(60, 112, 4)] + [
         (136, 'i'), (140, 'i'), (128, 'i'), (132, 'i'), (120, 'i'), (124, 'i'),
         (148, '?'), (149, '?')] + [(a, 'i') for a in range(150, 174, 4)] + [(174, 'I'), (178, 'I'),
         (199, '?')] + [(a, 'i') for a in range(200, 220, 4)] + [(220, '?'), (221, '?'), (222, '?')] + [
         (a, 'i') for a in range(224, 264, 4)] + [(a, 'h') for a in range(264, 274, 2)] + [
         (a, 'I') for a in range(284, 304, 4)] + [(304, '?'), (305, '?'), (306, '?')] + [
         (a, 'I') for a in range(308, 328, 4)] + [(328, '?'), (329, '?'), (330, '?')] + [
         (a, 'h') for a in range(332, 342, 2)] + [(342, '?'), (343, '?'), (344, '?')]
SIZE = {a: struct.calcsize('<' + f) for a, f in ITEMS}


def crc16(data):
    """DYNAMIXEL Protocol 2.0 CRC-16 (polynomial 0x8005, init 0, not reflected)."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def status_packet(error, params=b''):
    body = bytes([0x55, error]) + params
    body = body.replace(b'\xff\xff\xfd', b'\xff\xff\xfd\xfd')  # byte stuffing (instruction..parameters)
    head = b'\xff\xff\xfd\x00' + bytes([ID]) + struct.pack('<H', len(body) + 2)
    pkt = head + body
    return pkt + struct.pack('<H', crc16(pkt))


class Profile:
    """XM430 velocity-based trapezoid toward the goal (0 = unlimited). ponytail: replans every step instead of
    the servo's per-goal profile; replace with the e-Manual profile equations if motion timing matters."""

    def __init__(self, pos):
        self.pos, self.vel, self.goal = pos, 0.0, pos

    def step(self, dt, vmax, amax):
        d = self.goal - self.pos
        if vmax <= 0 and amax <= 0:
            self.pos, self.vel = self.goal, 0.0
            return
        lim = vmax if vmax > 0 else math.inf
        if amax > 0:
            lim = min(lim, math.sqrt(2 * amax * abs(d)))  # brake in time to stop on the goal
        target = math.copysign(lim, d)
        self.vel = self.vel + max(-amax * dt, min(amax * dt, target - self.vel)) if amax > 0 else target
        if abs(self.vel * dt) >= abs(d):
            self.pos, self.vel = self.goal, 0.0
        else:
            self.pos += self.vel * dt


class KinematicPlant:
    """No physics: joints sit on their setpoints, the base integrates wheel speeds, IMU from the base motion."""

    def __init__(self, joints):
        self.wheel_pos, self.wheel_vel = [0.0, 0.0], [0.0, 0.0]
        self.joint_pos, self.joint_vel = list(joints), [0.0] * 5
        self.yaw = 0.0

    def step(self, dt, wheel_cmd, joint_cmd):
        a = 1.0 if WHEEL_TAU <= 0 else min(1.0, dt / WHEEL_TAU)
        for i in range(2):
            self.wheel_vel[i] += (wheel_cmd[i] - self.wheel_vel[i]) * a
            self.wheel_pos[i] += self.wheel_vel[i] * dt
        w = WHEEL_RADIUS * (self.wheel_vel[1] - self.wheel_vel[0]) / WHEEL_SEPARATION
        self.yaw += w * dt
        self.joint_vel = [(c - p) / dt for c, p in zip(joint_cmd, self.joint_pos)]
        self.joint_pos = list(joint_cmd)
        return {'wheel_pos': self.wheel_pos, 'wheel_vel': self.wheel_vel,
                'joint_pos': self.joint_pos, 'joint_vel': self.joint_vel,
                'quat': (math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)),  # w, x, y, z
                'gyro': (0.0, 0.0, w), 'acc': (0.0, 0.0, 9.80665)}


class Board:
    def __init__(self, plant, port='/tmp/vopencr', joints=None):
        self.plant, self.port = plant, port
        self.table = {a: 0 for a, _ in ITEMS}
        self.table.update({0: MODEL_NUMBER, 6: FIRMWARE_VER, 7: ID, 9: 2, 2: MODEL_INFORM,
                           16: True, 148: True, 149: True, 199: True, 18: 0})  # begin(): motors found, torque on
        self.t0 = time.monotonic()
        self.connected = False
        self.pre_time = self.pre_data = 0
        self.pre_state = False
        self.last_update = self.last_control = -INTERVAL_MS
        self.goal_cmd = [0.0, 0.0]  # goal_velocity_from_cmd (linear, angular)
        # servo side
        start = list(joints or [0.0] * 5)
        self.wheel_goal = [0, 0]  # goal velocity units
        self.wheel_torque = self.joint_torque = True
        self.profiles = [Profile(q) for q in start]
        self.prof_vel, self.prof_acc = [0] * 5, [0] * 5  # servo EEPROM defaults: unlimited
        self.state = plant.step(1e-3, [0.0, 0.0], start)
        self.rx = b''
        self.lock = threading.Lock()
        self.master, self.slave = os.openpty()
        tty.setraw(self.slave)
        if os.path.lexists(port):
            os.remove(port)
        os.symlink(os.ttyname(self.slave), port)
        self.running = True
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()
        print(f'[vopencr] {self.port} -> {os.ttyname(self.slave)} (ID {ID}, model 0x{MODEL_NUMBER:04X})', flush=True)
        return self

    def close(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(1.0)
        for fd in (self.master, self.slave):
            os.close(fd)
        if os.path.islink(self.port):
            os.remove(self.port)

    def millis(self):
        return int((time.monotonic() - self.t0) * 1000) & 0xFFFFFFFF

    # ---- firmware loop()
    def run(self):
        last = time.monotonic()
        while self.running:
            r, _, _ = select.select([self.master], [], [], 0.001)
            if r:
                try:
                    self.rx += os.read(self.master, 4096)
                except OSError:
                    pass
            now = time.monotonic()
            self.servo_step(now - last)
            last = now
            self.loop()

    def loop(self):
        ms = self.millis()
        self.update_connection(ms)
        if ms - self.last_update >= INTERVAL_MS:
            self.last_update = ms
            self.update_items(ms)
        self.process_packets()
        if self.millis() - self.last_control >= INTERVAL_MS:
            self.last_control = self.millis()
            if not self.connected:
                self.goal_cmd = [0.0, 0.0]
            lin, ang = self.goal_cmd
            wheel = [lin - ang * WHEEL_SEPARATION / 2, lin + ang * WHEEL_SEPARATION / 2]
            self.wheel_goal = [int(max(-LIMIT_X_MAX_VELOCITY, min(LIMIT_X_MAX_VELOCITY, v * VELOCITY_CONSTANT_VALUE)))
                               for v in wheel]

    def update_connection(self, ms):
        if self.pre_state != self.connected:
            self.pre_state, self.pre_time = self.connected, ms
            return
        if self.pre_data != self.table[19] or self.table[14]:
            self.pre_time, self.pre_data, self.connected = ms, self.table[19], True
        elif ms - self.pre_time >= HEARTBEAT_TIMEOUT_MS:
            self.pre_time, self.connected = ms, False
        self.table[15] = self.connected

    def update_items(self, ms):
        s, t = self.state, self.table
        t[10] = ms
        t[60], t[64], t[68] = s['gyro']
        t[72], t[76], t[80] = s['acc']
        t[96], t[100], t[104], t[108] = s['quat']
        t[42] = int(BATTERY_V * 100)
        if BATTERY_V >= 3.5 * 3:
            t[46] = int((BATTERY_V - 10.5) * 100 / (12.3 - 10.5) * 100)
        t[136], t[140] = (round(p / RAD_PER_TICK) for p in s['wheel_pos'])
        t[128], t[132] = (round(v / RAD_S_PER_VEL) for v in s['wheel_vel'])
        t[149] = self.wheel_torque
        for j in range(5):
            servo = s['joint_pos'][j]
            t[224 + 4 * j] = round(servo / RAD_PER_TICK) + ZERO_TICK
            t[244 + 4 * j] = round(s['joint_vel'][j] / RAD_S_PER_VEL)
        t[199] = self.joint_torque

    # ---- servos on the DYNAMIXEL bus
    def servo_step(self, dt):
        if dt <= 0:
            return
        for j, p in enumerate(self.profiles):
            if self.joint_torque:
                p.step(dt, self.prof_vel[j] * RAD_S_PER_VEL, self.prof_acc[j] * RAD_S2_PER_ACC)
            else:  # ponytail: torque off holds the pose (no gravity sag); a physics plant can free the joint instead
                p.pos = p.goal = self.state['joint_pos'][j]
        wheel = [g * RAD_S_PER_VEL if self.wheel_torque else 0.0 for g in self.wheel_goal]
        with self.lock:
            self.state = self.plant.step(dt, wheel, [p.pos for p in self.profiles])

    # ---- Dynamixel2Arduino Slave::processPacket()
    def process_packets(self):
        while True:
            i = self.rx.find(b'\xff\xff\xfd\x00')
            if i < 0:
                self.rx = self.rx[-3:]
                return
            self.rx = self.rx[i:]
            if len(self.rx) < 7:
                return
            n = 7 + struct.unpack_from('<H', self.rx, 5)[0]
            if len(self.rx) < n:
                return
            pkt, self.rx = self.rx[:n], self.rx[n:]
            if crc16(pkt[:-2]) != struct.unpack_from('<H', pkt, n - 2)[0] or pkt[4] != ID:
                continue  # bad CRC, other ID or broadcast: the slave stays silent
            body = pkt[7:-2].replace(b'\xff\xff\xfd\xfd', b'\xff\xff\xfd')
            reply = self.instruction(body[0], body[1:])
            if reply is not None:
                os.write(self.master, reply)

    def instruction(self, inst, p):
        if inst == 0x01:  # PING
            return status_packet(0, struct.pack('<HB', MODEL_NUMBER, FIRMWARE_VER))
        if inst == 0x02 and len(p) == 4:  # READ
            addr, length = struct.unpack('<HH', p)
            out = bytearray(length)
            for a, f in ITEMS:
                if addr <= a and a + SIZE[a] <= addr + length:
                    struct.pack_into('<' + f, out, a - addr, self.table[a])
            return status_packet(0, bytes(out))
        if inst == 0x03 and len(p) > 2:  # WRITE
            addr, data = struct.unpack_from('<H', p)[0], p[2:]
            for a, f in ITEMS:
                if addr <= a and a + SIZE[a] <= addr + len(data):
                    self.table[a] = struct.unpack_from('<' + f, data, a - addr)[0]
                    self.on_write(a)
            return status_packet(0)
        return None  # other instructions: not used by the ROS plugin

    # ---- turtlebot3.cpp dxl_slave_write_callback_func()
    def on_write(self, a):
        t = self.table
        if a == 59 and t[59]:  # IMU re-calibration blocks loop() like sensors.calibrationGyro()
            time.sleep(IMU_CALIB_S)
            t[59] = False
        elif a == 149:
            self.wheel_torque = bool(t[149])
        elif a == 150:
            self.goal_cmd[0] = max(-MAX_LIN, min(MAX_LIN, t[150] * 0.01))
        elif a == 170:
            self.goal_cmd[1] = max(-MAX_ANG, min(MAX_ANG, t[170] * 0.01))
        elif a == 199:
            self.joint_torque = bool(t[199])
        elif a in (220, 221, 304, 305, 328, 329):
            if self.connected and t[a]:
                joints = range(4) if a in (220, 304, 328) else [4]
                for j in joints:
                    if a in (220, 221):
                        self.profiles[j].goal = (t[200 + 4 * j] - ZERO_TICK) * RAD_PER_TICK
                    elif a in (304, 305):
                        self.prof_acc[j] = t[284 + 4 * j]
                    else:
                        self.prof_vel[j] = t[308 + 4 * j]
            t[304 if a == 305 else a] = False  # firmware bug: 305 clears the joint flag (304), not its own
        elif a in (222, 306, 330, 342, 343, 344):
            t[a] = False


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', default='/tmp/vopencr')
    ap.add_argument('--start-joints', type=float, nargs=5, default=[0.0, -1.57, 1.37, 0.26, 0.0],
                    metavar=('J1', 'J2', 'J3', 'J4', 'GRIPPER_RAD'), help='servo angles at power-on [rad]')
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # kill = Ctrl-C: remove the port link on the way out
    board = Board(KinematicPlant(args.start_joints), args.port, args.start_joints).start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        board.close()


if __name__ == '__main__':
    main()
