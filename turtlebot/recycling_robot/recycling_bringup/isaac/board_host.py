"""Linux PTY endpoint for Windows-hosted Isaac. The virtual OpenCR owns all firmware behavior."""
import contextlib
import json
import os
import sys
import threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "opencr"))
from board import Board


class RemotePlant:
    def __init__(self, state):
        self.state = state
        self.lock = threading.Lock()
        self.command = [[0, 0], state["joint_pos"]]

    def step(self, dt, wheel_cmd, joint_cmd):
        with self.lock:
            self.command = [list(wheel_cmd), list(joint_cmd)]
            return self.state


def main():
    if os.path.lexists(sys.argv[1]):
        raise RuntimeError(f"Virtual port path is already in use: {sys.argv[1]}")
    state = json.loads(sys.stdin.readline())
    plant = RemotePlant(state)
    with contextlib.redirect_stdout(sys.stderr):
        board = Board(plant, sys.argv[1], state["joint_pos"]).start()
    try:
        for line in sys.stdin:
            with plant.lock:
                plant.state = json.loads(line)
                cmd = plant.command
            print(json.dumps(cmd, allow_nan=False), flush=True)
    finally:
        board.close()


if __name__ == "__main__":
    main()
