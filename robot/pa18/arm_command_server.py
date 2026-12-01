"""Keep the PA18 standby and jog ROS clients connected between terminal commands (Linux)."""
import argparse
import array
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import time

LOCK = "/tmp/pa18-policy-motion.lock"
ADDRESS = f"\0pa18-arm-commands-v1-{os.getuid()}"
MAX_PACKET = 2048


def arguments(name, argv):
    parser = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="실제 이동 없이 경로만 확인")
    if name == "jog":
        parser.add_argument("joint", nargs="?", type=int, choices=range(1, 5))
        parser.add_argument("degrees", nargs="?", type=float)
    args = parser.parse_args(argv)
    if name == "jog":
        if (args.joint is None) != (args.degrees is None):
            parser.error("예: jog 2 +1")
        if args.degrees is not None and not .25 <= abs(args.degrees) <= 10:
            parser.error("각도를 ±0.25~10°로 입력해.")
    return args


def same_user(conn):
    _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.getuid():
        raise PermissionError("다른 사용자의 팔 제어 연결이야.")


def lock_fd(path):
    own = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        # util-linux flock leaves its locked open file description in the child.
        for entry in os.listdir("/proc/self/fd"):
            fd = int(entry)
            if fd == own:
                continue
            try:
                if os.path.samestat(os.fstat(own), os.fstat(fd)):
                    return os.dup(fd)
            except OSError:
                continue
        return os.dup(own)
    finally:
        os.close(own)


@contextlib.contextmanager
def exclusive_motion(path=LOCK):
    fd = lock_fd(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        # Never LOCK_UN a duplicated open file description still owned by a worker.
        os.close(fd)


def connect(address, cold):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        conn.connect(address)
        return conn
    except (FileNotFoundError, ConnectionRefusedError):
        conn.close()
        if not cold:
            raise
    except BaseException:
        conn.close()
        raise
    # No packet has been sent. A one-shot worker owns the transferred lock and
    # performs the same disconnect handling even if the terminal client dies.
    client_end, worker_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        with worker_end:
            fd = worker_end.fileno()
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--one-shot", str(fd)],
                             pass_fds=(fd,), start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return client_end
    except BaseException:
        client_end.close()
        raise


def client(name, argv, address=ADDRESS, path=LOCK, cold=True):
    args = arguments(name, argv)
    interactive = name == "jog" and args.joint is None
    if interactive and not sys.stdin.isatty():
        raise ValueError("대화 모드는 터미널에서 실행해. 예: jog 2 +1")
    with exclusive_motion(path) as fd, connect(address, cold) as conn:
        same_user(conn)
        request = [name, args.check, getattr(args, "joint", None), getattr(args, "degrees", None)]
        fds = [fd, sys.stdin.fileno()] if interactive else [fd]
        interrupted = False

        def interrupt(*_):
            nonlocal interrupted
            if interrupted:
                return
            interrupted = True
            # EOF on the worker's receive half interrupts motion, but its result
            # packets can still reach this terminal while cancellation is pending.
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_WR)
            with contextlib.suppress(OSError):
                os.write(2, "중단 요청. 제어기의 종료 확인을 기다리는 중이야.\n".encode())

        previous = signal.signal(signal.SIGINT, interrupt)
        try:
            try:
                conn.sendmsg([json.dumps(request).encode()], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])
            except BrokenPipeError:
                if not interrupted:
                    raise
            while True:
                message = conn.recv(MAX_PACKET)
                if message[:1] == b"L":
                    print(message[1:].decode(), end="", flush=True)
                elif message[:1] == b"X":
                    return 130 if interrupted else int(message[1:])
                else:
                    raise RuntimeError("팔 제어 연결이 끊겼어. 실행 중인 명령 상태를 확인해.")
        finally:
            signal.signal(signal.SIGINT, previous)


class Output:
    def __init__(self, conn):
        self.conn = conn

    def write(self, text):
        for offset in range(0, len(text), 400):
            self.conn.sendall(b"L" + text[offset:offset+400].encode())
        return len(text)

    def flush(self):
        pass


def receive(conn, fds):
    width = array.array("i").itemsize
    data, anc, flags, _ = conn.recvmsg(MAX_PACKET, socket.CMSG_SPACE(2 * width), socket.MSG_CMSG_CLOEXEC)
    for level, kind, buf in anc:
        if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
            received = array.array("i")
            received.frombytes(buf[:len(buf)//width*width])
            fds.extend(received)
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        raise ValueError("팔 명령 길이 초과")
    name, preview, joint, degrees = json.loads(data)
    if name not in ("st", "jog", "fr-route", "routine") or type(preview) is not bool:
        raise ValueError("알 수 없는 팔 명령")
    step = type(joint) is int and 1 <= joint <= 4 and type(degrees) in (int, float) and math.isfinite(degrees) and .25 <= abs(degrees) <= 10
    if (joint is not None or degrees is not None) and not (name == "jog" and step):
        raise ValueError("조그 입력 범위 초과")
    keyboard = name == "jog" and joint is None
    if len(fds) != 1 + int(keyboard) or (keyboard and not os.isatty(fds[1])):
        raise ValueError("잠금 또는 터미널을 전달받지 못했어.")
    return name, preview, joint, degrees


class Commands:
    def __init__(self):
        import rclpy
        import jog_motion
        import standby_motion
        self.ros = rclpy
        self.jog = jog_motion
        self.park = standby_motion.park
        self.stopping = False
        self.conn = None
        rclpy.init(args=[], signal_handler_options=jog_motion.SignalHandlerOptions.NO)
        self.arm = jog_motion.Jog(on_guard=self.guard)

    def guard(self):
        if self.stopping or (self.conn is not None and select.select([self.conn], [], [], 0)[0]):
            raise KeyboardInterrupt

    def idle(self):
        self.ros.spin_once(self.arm.node, timeout_sec=0.)

    def run(self, request, stdin):
        name, preview, joint, degrees = request
        self.guard()
        if name == "st":
            self.park(self.arm, check_only=preview)
        elif name == "fr-route":
            from forward_route import run
            return run(self.arm, preview)
        elif name == "routine":
            from routine import run
            return run(self.arm, preview)
        elif joint is not None:
            self.arm.step(joint, degrees, preview)
        else:
            original = sys.stdin
            with os.fdopen(os.dup(stdin), encoding="utf8") as terminal:
                try:
                    sys.stdin = terminal
                    self.arm.keys = self.jog.TerminalKeys()
                    self.jog.interactive(self.arm, preview)
                finally:
                    sys.stdin = original

    def reconcile(self):
        if self.arm.unresolved_goal is not None and self.conn is not None:
            with contextlib.suppress(OSError):
                Output(self.conn).write("제어기의 종료 확인을 기다리는 중이야.\n")
        reconcile(self.arm)


def reconcile(arm):
    """Retain exclusive motion ownership until the last UUID has a terminal result."""
    while arm.unresolved_goal is not None:
        try:
            arm.confirm_stop(arm.unresolved_goal)
        except (Exception, KeyboardInterrupt) as exc:
            with contextlib.suppress(OSError):
                print(f"제어기의 종료 응답 대기 중: {exc}", file=sys.stderr, flush=True)
            time.sleep(.25)


def handle(conn, commands, path=LOCK):
    fds = []
    code = 1
    try:
        same_user(conn)
        conn.settimeout(.5)
        request = receive(conn, fds)
        st = os.fstat(fds[0])
        if not stat.S_ISREG(st.st_mode) or not os.path.samestat(st, os.stat(path, follow_symlinks=False)):
            raise ValueError("팔 동작 잠금 파일이 달라.")
        fcntl.flock(fds[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
        commands.conn = conn
        with contextlib.redirect_stdout(Output(conn)):
            code = commands.run(request, fds[1] if len(fds) == 2 else None) or 0
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:
        code = 1
        with contextlib.suppress(OSError):
            Output(conn).write(str(exc) + "\n")
    finally:
        try:
            commands.reconcile()
        finally:
            commands.conn = None
            for fd in fds:
                os.close(fd)
    with contextlib.suppress(OSError):
        conn.sendall(f"X{code}".encode())


def serve(connection=None):
    try:
        commands = Commands()
    except Exception as exc:
        if connection is None:
            raise
        with contextlib.suppress(OSError):
            Output(connection).write(f"팔 제어 초기화 실패: {exc}\n")
            connection.sendall(b"X1")
        return
    def shutdown(*_):
        commands.stopping = True
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, shutdown)
    try:
        if connection is not None:
            handle(connection, commands)
            return
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(ADDRESS)
            listener.listen(2)
            while not commands.stopping:
                if select.select([listener], [], [], .035)[0]:
                    conn, _ = listener.accept()
                    with conn:
                        handle(conn, commands)
                commands.idle()
    finally:
        commands.arm.node.destroy_node()
        commands.ros.shutdown()


def main(name):
    try:
        return client(name, sys.argv[1:])
    except KeyboardInterrupt:
        return 130
    except BlockingIOError:
        print("다른 팔 명령이 실행 중이야.", file=sys.stderr)
        return 75
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--one-shot", type=int)
    args = parser.parse_args()
    if args.one_shot is None:
        serve()
    else:
        with socket.socket(fileno=args.one_shot) as connection:
            serve(connection)
