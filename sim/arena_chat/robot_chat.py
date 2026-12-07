#!/usr/bin/env python3
"""Isaac 경기장 로봇과 대화하는 터미널 창.

  python3 robot_chat.py                 # 대화형: 한국어로 입력하고 Enter
  python3 robot_chat.py --send "맵을 순찰해줘" "분리수거해줘"   # 차례로 보내고 각각 끝날 때까지 기다림

Isaac 쪽은 chat_arena.sh로 띄운다(127.0.0.1:47615).
"""
import argparse
import json
import socket
import sys
import threading
import time
import uuid

try:
    import readline  # noqa: F401  (한글 입력 편집·방향키)
except ImportError:
    readline = None

PROMPT = '나> '


def connect(port, wait_s):
    t0, shown = time.monotonic(), False
    while True:
        try:
            return socket.create_connection(('127.0.0.1', port), timeout=5)
        except OSError:
            if time.monotonic() - t0 > wait_s:
                raise SystemExit(f'로봇(127.0.0.1:{port})에 연결하지 못했어요. chat_arena.sh가 떠 있는지 확인하세요.')
            if not shown:
                print('Isaac이 준비되기를 기다리는 중...', flush=True)
                shown = True
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=47615)
    ap.add_argument('--send', nargs='+', help='보낼 메시지(차례로, 하나가 끝나야 다음)')
    ap.add_argument('--timeout', type=float, default=1200., help='--send에서 메시지 하나를 기다리는 최대 초')
    ap.add_argument('--wait-connect', type=float, default=600.)
    args = ap.parse_args()

    conn = {'sock': connect(args.port, args.wait_connect)}
    conn['sock'].settimeout(None)
    done = {}
    interactive = not args.send

    def show(line):
        if interactive and readline is not None:
            buf = readline.get_line_buffer()
            sys.stdout.write('\r\033[K' + line + '\n' + PROMPT + buf)
        else:
            sys.stdout.write(line + '\n')
        sys.stdout.flush()

    def reader():
        while True:
            read_once()
            if not interactive:
                break
            show('(연결이 끊겼어요. Isaac이 다시 뜨면 자동으로 다시 붙어요.)')
            while True:            # 대화형이면 Isaac이 다시 뜰 때까지 기다렸다 다시 붙는다
                time.sleep(3)
                try:
                    s2 = socket.create_connection(('127.0.0.1', args.port), timeout=5)
                    s2.settimeout(None)
                    conn['sock'] = s2
                    show('(다시 연결됐어요.)')
                    break
                except OSError:
                    continue
        done['__closed__'] = True

    def read_once():
        for raw in conn['sock'].makefile('r', encoding='utf-8'):
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind, text = ev.get('type'), ev.get('text', '')
            if kind == 'done':
                done[ev.get('ref')] = ev
                if ev.get('spent_usd') is not None and interactive:
                    show(f'   (끝 · 해석기 누적 ${ev["spent_usd"]:.3f})')
                continue
            if kind == 'user':
                if not interactive:
                    show(f'나> {text}')
                continue
            if kind == 'think':
                show(f"   (생각) {text}" + (f"   [{ev.get('by', '')}{' %.1fs' % ev['latency_s'] if ev.get('latency_s') else ''}]" if ev.get('by') else ''))
                continue
            if kind == 'act':
                show(f'   → 행동: {text}')
                continue
            if kind == 'result':
                show(f"   · 결과({'성공' if ev.get('ok') else '실패'}): {text}"
                     + (f"   [수행 {ev['exec_s']:.1f}s, 시뮬 {ev['exec_sim_s']:.1f}s]" if ev.get('exec_s') is not None else ''))
                continue
            if kind == 'timing':
                show(f"   ⏱ 전체 {ev['total_s']:.1f}s = 생각 {ev['think_s']:.1f}s({ev['n_think']}번) + 수행 {ev['exec_s']:.1f}s"
                     f"(시뮬 {ev['exec_sim_s']:.1f}s) + 기타")
                continue
            extra = []
            if ev.get('by'):
                extra.append(ev['by'] + (f" {ev['latency_s']:.1f}s" if ev.get('latency_s') else ''))
            if ev.get('plan'):
                extra.append('할 일: ' + ' → '.join(ev['plan']))
            show(f"로봇> {text}" + (f"   [{' · '.join(extra)}]" if extra else ''))
        if not interactive:
            show('(연결이 끊겼어요. Isaac이 종료됐을 수 있어요.)')

    threading.Thread(target=reader, daemon=True).start()

    def send(text):
        mid = uuid.uuid4().hex[:8]
        try:
            conn['sock'].sendall((json.dumps(dict(id=mid, text=text), ensure_ascii=False) + '\n').encode())
        except OSError:
            show('(지금은 Isaac과 연결이 끊겨 있어요. 다시 붙으면 다시 보내 주세요.)')
        return mid

    if args.send:
        time.sleep(.5)
        for text in args.send:
            mid = send(text)
            t0 = time.monotonic()
            while mid not in done and '__closed__' not in done and time.monotonic() - t0 < args.timeout:
                time.sleep(.2)
            if mid not in done:
                print(f'(시간 초과 또는 연결 끊김: {text})')
                sys.exit(1)
        return

    print('로봇에게 한국어로 말해 보세요. 끝내려면 Ctrl+D 또는 "나가기".')
    while '__closed__' not in done:
        try:
            text = input(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text in ('나가기', 'exit', 'quit'):
            break
        if text:
            send(text)


if __name__ == '__main__':
    main()
