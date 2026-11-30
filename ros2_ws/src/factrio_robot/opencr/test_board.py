"""Contract check: the official DynamixelSDK (same packet handler the ROS plugin uses) against the virtual OpenCR.

  source ~/waffle_mpx/install/setup.bash   # provides the dynamixel_sdk Python package
  python3 opencr/test_board.py
"""
import os
import struct
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board as vb  # noqa: E402
from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler  # noqa: E402

START = [0.0, -1.57, 1.37, 0.26, 0.0]
link = os.path.join(tempfile.mkdtemp(), 'vopencr')
dev = vb.Board(vb.KinematicPlant(START), link, START).start()
port, ph = PortHandler(link), PacketHandler(2.0)
assert port.openPort() and port.setBaudRate(1000000)


def read(addr, n):
    data, res, err = ph.readTxRx(port, vb.ID, addr, n)
    assert res == COMM_SUCCESS and err == 0, ph.getTxRxResult(res)
    return bytes(data)


def write(addr, fmt, *values):
    data = list(struct.pack('<' + fmt, *values))
    res, err = ph.writeTxRx(port, vb.ID, addr, len(data), data)
    assert res == COMM_SUCCESS and err == 0, ph.getTxRxResult(res)


def i32(addr):
    return struct.unpack('<i', read(addr, 4))[0]


hb = 0


def beat(seconds):
    """Plugin write(): heartbeat every controller cycle (50 Hz)."""
    global hb
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        hb = (hb + 1) & 0xFF
        write(19, 'B', hb)
        time.sleep(0.02)


# ping and the whole table in one read (plugin read_all: 344 bytes from 0)
model, res, _ = ph.ping(port, vb.ID)
assert res == COMM_SUCCESS and model == 0x5000, (res, model)
table = read(0, 344)
assert struct.unpack_from('<HI', table, 0) == (0x5000, 3)
assert table[16] == 1 and table[148] == 1 and table[15] == 0  # manipulator, wheels found; ROS not connected
time.sleep(0.05)
assert i32(228) == round(-1.57 / vb.RAD_PER_TICK) + 2048  # joint2 present ticks = power-on pose

# goal writes are ignored until the heartbeat starts changing (on_activate's first set_joint_positions)
write(200, 'i', 2048 + 400)
write(220, 'B', 1)
time.sleep(0.1)
assert i32(224) == 2048 and read(220, 1)[0] == 0
beat(0.1)
assert read(15, 1)[0] == 1

# joint1 0 -> +400 ticks with the plugin's profile (velocity 500, acceleration 100)
write(308, 'IIII', 500, 500, 500, 500)
write(328, 'B', 1)
write(284, 'IIII', 100, 100, 100, 100)
write(304, 'B', 1)
write(200, 'i', 2048 + 400)
write(220, 'B', 1)
beat(0.1)
mid = i32(224)
assert 2048 < mid < 2048 + 400, mid  # still on the way: acceleration-limited
beat(1.0)
assert abs(i32(224) - (2048 + 400)) <= 1

# cmd_vel 0.1 m/s -> goal velocity 0.1 * 1263.63 = 126 units -> present velocity of both wheels
write(150, 'iiiiii', 10, 0, 0, 0, 0, 0)
beat(0.1)
assert struct.unpack('<ii', read(128, 8)) == (126, 126)
# heartbeat stops -> after 500 ms the firmware drops the connection and zeroes the wheels
time.sleep(0.6)
assert read(15, 1)[0] == 0 and struct.unpack('<ii', read(128, 8)) == (0, 0)

# byte stuffing both ways: FF FF FD inside the data
write(204, 'BBBB', 0xFF, 0xFF, 0xFD, 0x00)
assert read(204, 4) == b'\xff\xff\xfd\x00'

# IMU re-calibration blocks the board longer than the SDK waits (like the real one), then it answers again
res, _ = ph.write1ByteTxRx(port, vb.ID, 59, 1)
assert res != COMM_SUCCESS
time.sleep(vb.IMU_CALIB_S + 0.1)
port.clearPort()
assert ph.ping(port, vb.ID)[1] == COMM_SUCCESS

port.closePort()
dev.close()
print('OK virtual OpenCR contract')
