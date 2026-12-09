#!/usr/bin/env python3
"""
두뇌 미션 노드 비구동(dry_run) 통합 시험.

명령을 보내고 사건·상태·답을 모은 뒤 멈춰로 끝낸다.

  python3 brain_e2e_dryrun.py --instruction "분리수거하고 bag 저장해" --run-s 60 \
      [--inject] [--out result.json]

--inject 이면 시험용 물체 3개(캔·페트병·누운 종이팩)와 수거함 태그 30·31·32를 /brain_mission/test_inject로 넣는다
(노드가 dry_run=true일 때만 받아들인다). 끝나면 사건 목록·상태 전이·답·bag 폴더를 JSON으로 남긴다.
이 스크립트는 /cmd_vel·팔 토픽을 내지 않는다.
"""
import argparse
import json
import time

from factrio_interfaces.msg import RunEvent
import rclpy
from std_msgs.msg import String

INJECT = {
    'items': [{'kind': 'can', 'x': 0.6, 'y': 0.1}, {'kind': 'bottle', 'x': 0.9, 'y': -0.3},
              {'kind': 'carton', 'x': 0.5, 'y': 0.5, 'lying': True, 'axis': 0.8}],
    'bins': {'30': [1.3, 0.6], '31': [1.3, 0.0], '32': [1.3, -0.6]},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--instruction', default='분리수거하고 bag 저장해')
    ap.add_argument('--run-s', type=float, default=60.0, help='명령 뒤 이만큼 지켜본 다음 멈춰를 보낸다')
    ap.add_argument('--stop-wait-s', type=float, default=30.0)
    ap.add_argument('--inject', action='store_true')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node('brain_e2e_dryrun')
    events, states, replies = [], [], []
    t0 = time.time()

    def on_event(m):
        events.append({'t': round(time.time() - t0, 2), 'state': m.state, 'reason': m.reason})
        print(f'{time.time() - t0:6.1f}s [{m.state}] {m.reason[:140]}', flush=True)

    def on_state(m):
        try:
            states.append(dict(t=round(time.time() - t0, 2), **json.loads(m.data)))
        except Exception:  # noqa: BLE001
            pass

    def on_reply(m):
        replies.append({'t': round(time.time() - t0, 2), 'text': m.data})
        print(f'{time.time() - t0:6.1f}s [REPLY] {m.data}', flush=True)

    n.create_subscription(RunEvent, '/brain_mission/events', on_event, 50)
    n.create_subscription(String, '/brain_mission/state', on_state, 20)
    n.create_subscription(String, '/brain/reply', on_reply, 10)
    pub_i = n.create_publisher(String, '/brain/instruction', 10)
    pub_inj = n.create_publisher(String, '/brain_mission/test_inject', 10)

    def spin_for(s):
        end = time.time() + s
        while time.time() < end:
            rclpy.spin_once(n, timeout_sec=0.05)

    # 미션 노드와 연결될 때까지
    end = time.time() + 15
    while time.time() < end and pub_i.get_subscription_count() == 0:
        spin_for(0.2)
    if pub_i.get_subscription_count() == 0:
        raise SystemExit('brain_mission_node가 /brain/instruction을 구독하지 않음')
    if a.inject:
        pub_inj.publish(String(data=json.dumps(INJECT)))
        spin_for(1.0)
    pub_i.publish(String(data=a.instruction))
    print(f'  0.0s [SEND] {a.instruction}', flush=True)
    spin_for(a.run_s)
    pub_i.publish(String(data='멈춰'))
    print(f'{time.time() - t0:6.1f}s [SEND] 멈춰', flush=True)
    end = time.time() + a.stop_wait_s
    while time.time() < end and not any(e['state'] in ('BAG_STOP', 'BAG_ERROR') for e in events):
        spin_for(0.5)
    spin_for(2.0)
    seq = []
    for s in states:
        if not seq or seq[-1] != s.get('state'):
            seq.append(s.get('state'))
    bag_states = ('BAG_START', 'BAG_STOP', 'BAG_ERROR', 'BAG_SKIPPED')
    count_states = ('PICK_SUCCESS', 'PICK_MISSED', 'PLACED_IN_BIN', 'RAG_INDEXED',
                    'WRIST_RESCAN', 'PATROL', 'STATE')
    res = {'instruction': a.instruction, 'events': events, 'state_sequence': seq,
           'replies': replies, 'last_state': states[-1] if states else None,
           'bag': [e['reason'] for e in events if e['state'] in bag_states],
           'counts': {k: sum(1 for e in events if e['state'] == k) for k in count_states}}
    print('상태 전이:', ' → '.join(seq))
    print('개수:', res['counts'])
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
