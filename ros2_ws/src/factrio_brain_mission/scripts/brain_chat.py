#!/usr/bin/env python3
"""
두뇌 대화 창(터미널).

한국어로 입력하면 /brain/instruction으로 보내고,
두뇌의 답(/brain/reply)과 진행(/brain_mission/events)을 보여 준다.
사용: python3 brain_chat.py      (ros_env를 불러온 셸에서. 끝내기: Ctrl-D 또는 '끝')
"""
import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    from factrio_interfaces.msg import RunEvent
except ImportError:
    RunEvent = None

SHOW = {'BRAIN': '두뇌', 'SKILL_DONE': '수행', 'NAV_PLAN': '경로', 'NAV_STOP': '멈춤',
        'NAV_WAIT': '대기', 'CANCELLED': '취소'}


class Chat(Node):

    def __init__(self):
        super().__init__('brain_chat')
        self.pub = self.create_publisher(String, '/brain/instruction', 10)
        self.create_subscription(String, '/brain/reply', lambda m: self.say('로봇> ' + m.data), 10)
        if RunEvent is not None:
            self.create_subscription(RunEvent, '/brain_mission/events', self.on_event, 20)

    def on_event(self, e):
        if e.state in SHOW:
            why = e.reason
            if e.state == 'BRAIN' and 'thought=' in why:
                head, thought = why.split('thought=', 1)
                why = f'{head.strip()} | {thought.strip()}'
            self.say(f'   ({SHOW[e.state]}) {why[:200]}')

    def say(self, text):
        sys.stdout.write('\r' + text + '\n나> ')
        sys.stdout.flush()


def main():
    rclpy.init()
    node = Chat()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print('두뇌 대화 창입니다. 예: 분리수거할 대상들이 무엇이 있어? / 캔 앞으로 가 줘 / 수거함 태그 읽어 줘 / 멈춰  (끝내기: Ctrl-D 또는 끝)')
    try:
        while True:
            line = input('나> ').strip()
            if line in ('끝', 'exit', 'quit'):
                break
            if line:
                node.pub.publish(String(data=line))
    except (EOFError, KeyboardInterrupt):
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
