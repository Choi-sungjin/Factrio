"""Terminal controls for the PA18 arm and differential drive."""
import os
import select
import sys
import termios
import time
import tty

PERIOD = .04
REPEAT_LEASE = .16
RELEASE_LEASE = .8
ARROWS = {b"A": b"up", b"B": b"down", b"C": b"right", b"D": b"left"}
KEYPAD = {b"q": b"1", b"r": b"2", b"s": b"3", b"t": b"4",
          b"u": b"5", b"v": b"6", b"k": b"+", b"m": b"-"}
NAMES = {b"up": "↑", b"down": "↓", b"left": "←", b"right": "→"}


class StopStep(Exception):
    """Return a keypad move to the idle mode after cancellation."""


class TerminalKeys:
    def __init__(self):
        self.sequence = b""
        self.last_byte = 0.
        self.releases = False

    def read(self, fd):
        byte = os.read(fd, 1)
        if not byte:
            return b"q"
        now = time.monotonic()
        if self.sequence and now - self.last_byte > .15:
            self.sequence = b""
        self.last_byte = now
        if byte == b"\x1b":
            self.sequence = byte
            return None
        if not self.sequence:
            return byte
        if self.sequence == b"\x1b":
            self.sequence = byte if byte in (b"O", b"[") else b""
            return None
        if not 0x40 <= byte[0] <= 0x7e:
            if len(self.sequence) <= 32:
                self.sequence += byte
            return None
        sequence, self.sequence = self.sequence, b""
        if sequence == b"O":
            return ARROWS.get(byte) or KEYPAD.get(byte)
        if not sequence.startswith(b"["):
            return None
        args = sequence[1:]
        if byte == b"u" and args.startswith(b"?") and args[1:].isdigit():
            self.releases = bool(int(args[1:]) & 2)
            return None
        if not args and byte == b"O":
            return b"focus-lost"
        if byte not in ARROWS:
            return None
        if args in (b"", b"1", b"1;1", b"1;1:1", b"1;1:2"):
            return ARROWS[byte]
        if args == b"1;1:3":
            return b"release-" + ARROWS[byte]
        return None


def interactive(jog, preview):
    import rclpy
    from sp import load
    from jog_hold_arm import HoldArm
    from jog_hold_drive import HoldDrive
    from jog_motion import DEFAULT_STEP, LABELS, STEPS

    if not sys.stdin.isatty():
        raise ValueError("대화 모드는 터미널에서 실행해. 예: jog 2 +1")
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    speeds = load()
    mode = held = None
    arm = drive = None
    step = STEPS.index(DEFAULT_STEP)
    expires = 0.
    last = time.monotonic() - PERIOD
    output = os.open(os.ttyname(fd), os.O_WRONLY | os.O_NOCTTY)

    def halt():
        nonlocal held
        held = None
        if drive is not None:
            drive.stop()
        if arm is not None:
            arm.stop()

    try:
        tty.setcbreak(fd)
        os.write(output, b"\x1b[>2u\x1b[?u\x1b[?1004h")
        print("1 베이스 회전 · 2 어깨 · 3 팔꿈치 · 4 손목 | ↑/↓ 관절 이동 | "
              "5 바퀴 | ↑/↓ 전후진 · ←/→ 회전 | 스페이스 정지 · q 종료", flush=True)
        print("키패드 +/- 한 스텝 (기본 3°) · [/] 스텝 변경", flush=True)
        if preview:
            print("검사 모드 · 모터 출력 없음", flush=True)
        while True:
            jog.check_input()
            for _ in range(12):
                rclpy.spin_once(jog.node, timeout_sec=0.)
            now = time.monotonic()
            dt, last = now - last, now
            if dt > .20:
                halt()
                termios.tcflush(fd, termios.TCIFLUSH)
                dt = PERIOD
            if now >= expires:
                held = None
            for _ in range(128):
                if not select.select([fd], [], [], 0)[0]:
                    break
                key = jog.keys.read(fd)
                if not key:
                    continue
                if key in (b"q", b"Q", b"\x03"):
                    return
                if key in (b" ", b"focus-lost"):
                    halt()
                    mode = None
                    print("정지 · 다시 움직이려면 1~5 선택", flush=True)
                    continue
                if key.startswith(b"release-"):
                    if key[8:] == held:
                        held = None
                    continue
                if key in (b"1", b"2", b"3", b"4", b"5"):
                    selected = int(key)
                    if selected != mode:
                        halt()
                        mode = selected
                        if mode == 5:
                            drive = drive or HoldDrive(jog, preview, speeds)
                            print("선택 5 바퀴", flush=True)
                        else:
                            arm = arm or HoldArm(jog, preview, speeds)
                            print(f"선택 J{mode} {LABELS[mode-1]}", flush=True)
                    continue
                if key in NAMES and mode and (mode == 5 or key in (b"up", b"down")):
                    if key != held:
                        print(f"{'바퀴' if mode == 5 else f'J{mode}'} {NAMES[key]}", flush=True)
                    held = key
                    expires = time.monotonic() + (RELEASE_LEASE if jog.keys.releases else REPEAT_LEASE)
                elif key in (b"[", b"]"):
                    step = min(len(STEPS)-1, max(0, step + (1 if key == b"]" else -1)))
                    print(f"스텝 {STEPS[step]:g}°", flush=True)
                elif key in (b"+", b"-") and mode in (1, 2, 3, 4):
                    halt()
                    jog.keyboard_fd = fd
                    try:
                        jog.step(mode, STEPS[step] if key == b"+" else -STEPS[step],
                                 preview, allow_smaller=True, speeds=speeds)
                    except StopStep:
                        mode = None
                        print("정지 · 다시 움직이려면 1~5 선택", flush=True)
                    except ValueError as exc:
                        print(exc, flush=True)
                    finally:
                        jog.keyboard_fd = None
                        termios.tcflush(fd, termios.TCIFLUSH)
                    break
            else:
                # A full batch can hide a release or stop behind buffered repeats.
                if select.select([fd], [], [], 0)[0]:
                    halt()
                    mode = None
                    termios.tcflush(fd, termios.TCIFLUSH)
                    print("키 입력이 밀려 정지했어. 다시 1~5 선택", flush=True)
            if time.monotonic() - now > .20:
                held = None
                termios.tcflush(fd, termios.TCIFLUSH)
            try:
                if mode == 5:
                    drive.tick(held.decode() if held else None, dt)
                elif mode:
                    arm.tick(mode, {b"up": 1, b"down": -1}.get(held, 0), dt)
            except (RuntimeError, ValueError) as exc:
                halt()
                mode = None
                print(f"{exc} 다시 움직이려면 1~5 선택", flush=True)
            time.sleep(max(0., PERIOD - (time.monotonic() - now)))
    finally:
        jog.keyboard_fd = None
        try:
            try:
                if drive is not None:
                    drive.close()
            finally:
                if arm is not None:
                    arm.close()
        finally:
            try:
                os.write(output, b"\x1b[?1004l\x1b[<u")
            finally:
                os.close(output)
                termios.tcsetattr(fd, termios.TCSAFLUSH, original)
