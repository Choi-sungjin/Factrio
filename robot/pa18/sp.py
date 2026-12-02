"""PA18 per-motor speed settings. The editor has no ROS dependencies."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import termios
import tty

from jog_keyboard import TerminalKeys

MOTORS = ("joint1", "joint2", "joint3", "joint4", "left_wheel", "right_wheel")
LABELS = ("베이스 회전", "어깨", "팔꿈치", "손목", "왼쪽 바퀴", "오른쪽 바퀴")
MIN_PERCENT = 5
STEP = 5


def settings_path():
    return Path.home() / ".config/pa18/jog-speeds.json"


def validate(values):
    if (not isinstance(values, dict) or values.keys() - set(MOTORS)
            or any(type(v) is not int or not MIN_PERCENT <= v <= 100 for v in values.values())):
        raise ValueError("속도 설정이 올바르지 않아. 각 모터에 5~100 사이의 정수가 필요해.")


def load():
    try:
        values = json.loads(settings_path().read_text())
    except FileNotFoundError:
        values = {}
    validate(values)
    return {name: values.get(name, 100) for name in MOTORS}


def arm_percent(speeds, moving):
    """Shared clock for one coordinated move. Ignore wheels and stationary axes."""
    if speeds is None:
        return 100
    return min((speeds[name] for name, active in zip(MOTORS[:4], moving, strict=True)
                if active), default=100)


def save(changes):
    validate(changes)
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        values = load() | changes
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                json.dump(values, out, indent=2)
                out.write("\n")
                out.flush()
                os.fsync(out.fileno())
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
    return values


def show(values, selected=None):
    for i, (name, label) in enumerate(zip(MOTORS, LABELS)):
        print(f"{'>' if selected == i else ' '} {i+1}  {label}  {values[name]:3d}%")


def edit(values):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("터미널에서 sp를 실행해. 현재 값은 sp --show로 볼 수 있어.")
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    selected = 0
    initial = values.copy()
    keys = TerminalKeys()
    try:
        tty.setcbreak(fd)
        print("\x1b[?1049h", end="")
        while True:
            print("\x1b[H\x1b[2J모터별 속도 · jog / st / dr / fr / routine\n")
            show(values, selected)
            print("\n1~6 선택 · ↑/+ 빠르게 · ↓/- 느리게 (5%p)\n"
                  "Enter 저장 후 종료 · q 취소", flush=True)
            key = None
            while key is None:
                key = keys.read(fd)
            if key in (b"q", b"Q", b"\x03"):
                return False
            if key in (b"\r", b"\n"):
                changes = {name: value for name, value in values.items() if value != initial[name]}
                if changes:
                    save(changes)
                return True
            if key in (b"1", b"2", b"3", b"4", b"5", b"6"):
                selected = int(key)-1
            elif key in (b"up", b"+", b"down", b"-"):
                delta = STEP if key in (b"up", b"+") else -STEP
                name = MOTORS[selected]
                values[name] = max(MIN_PERCENT, min(100, values[name] + delta))
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, saved)
        print("\x1b[?1049l", end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description="수동 조그 및 자동 자세 이동의 모터별 속도")
    parser.add_argument("--show", action="store_true", help="저장된 설정 출력")
    args = parser.parse_args()
    values = load()
    if args.show:
        show(values)
    elif edit(values):
        print("속도 설정 확인. 다음 jog · st · dr · fr · routine부터 적용돼.")
    else:
        print("편집 취소.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
