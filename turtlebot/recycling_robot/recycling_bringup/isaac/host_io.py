"""Local pipes connect native Windows Isaac to WSL ROS, or native Linux Isaac to ROS."""
import json
import os
import struct
import subprocess

from pathlib import Path


def local_command(argv):
    return (["wsl.exe", "--exec"] if os.name == "nt" else []) + argv


def close_child(proc):
    try:
        proc.stdin.close()
        proc.wait(timeout=5)
    except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
        proc.terminate()
        proc.wait()


class WslBoard:
    def __init__(self, plant, port):
        script = str(Path(__file__).with_name("board_host.py").resolve())
        path = subprocess.check_output(local_command(["wslpath", "-a", script]), text=True).strip()
        self.proc = subprocess.Popen(local_command(["python3", "-u", path, port]), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.plant = plant
        self.send()

    def send(self):
        self.proc.stdin.write(json.dumps(self.plant.state, allow_nan=False) + "\n")
        self.proc.stdin.flush()

    def exchange(self):
        self.send()
        cmd = json.loads(self.proc.stdout.readline())
        self.plant.step(0, *cmd)

    def close(self):
        close_child(self.proc)


class RosSensors:
    def __init__(self, setup, domain):
        command = ['bash', '-c', 'source "$1" && exec ros2 run recycling_robot isaac_sensors', 'isaac', setup]
        self.proc = subprocess.Popen(local_command(["env", "RCUTILS_LOGGING_USE_STDOUT=0", f"ROS_DOMAIN_ID={domain}", *command]),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def publish(self, rig):
        # Timestamp in the ROS clock domain before capture, even across Windows/WSL.
        self.proc.stdin.write(b"T")
        self.proc.stdin.flush()
        stamp, = struct.unpack("<q", self.proc.stdout.read(8))
        rgb, depth, scan = rig.sample()
        # Carry the scan geometry with the frame so the relay publishes the same contract.
        stream = self.proc.stdin
        stream.write(struct.pack("<4sIIQIff", b"RGS2", rgb.shape[1], rgb.shape[0], stamp,
                                 len(scan), rig.range_min, rig.range_max))
        stream.write(struct.pack("<4d", *rig.depth_k))
        stream.write(rgb.tobytes())
        stream.write(depth.tobytes())
        stream.write(struct.pack(f"<{len(scan)}f", *scan))
        stream.flush()

    def close(self):
        close_child(self.proc)
