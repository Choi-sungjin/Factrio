#!/usr/bin/env python3
"""집기 시험 요청을 /brain_mission/pick_test로 보내고, 결과·사건을 모아 파일로 남긴다.

사용: python3 pick_test_drive.py '<요청 JSON>' <제한 초> <결과.json>
  예) '{"scan":true,"stop_after":"plan","kind":"any","profiles":["linear"]}'
      '{"scan":true,"kind":"any","profiles":["linear","quintic","quintic_fast"],"place_back":true}'
결과는 어프로치 1개 + 방식별 1개씩이다. 어프로치가 실패하면 거기서 끝난다.
"""
import json
import sys
import time

from factrio_interfaces.msg import RunEvent
import rclpy
from std_msgs.msg import String

SHOW = ('PICK_TEST', 'PICK_TEST_DONE', 'ERROR', 'ARM_BLOCKED', 'APPROACH', 'APPROACH_ASTAR',
        'NAV_ERROR', 'NAV_PLAN', 'NAV_STOP', 'NAV_WAIT', 'SCAN', 'SCAN_TARGET', 'CANCELLED')


def main():
    req, tmo, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    rclpy.init()
    n = rclpy.create_node('pick_test_drive')
    results, events = [], []
    want = len(json.loads(req).get('profiles', ['linear', 'quintic', 'quintic_fast'])) + 1
    t0 = time.time()
    n.create_subscription(String, '/brain_mission/pick_test_result',
                          lambda m: results.append(json.loads(m.data)), 10)

    def ev(m):
        events.append({'t': round(time.time() - t0, 2), 'state': m.state, 'reason': m.reason})
        if m.state in SHOW:
            print(f'{time.time() - t0:6.1f}s [{m.state}] {m.reason[:160]}', flush=True)

    n.create_subscription(RunEvent, '/brain_mission/events', ev, 50)
    pub = n.create_publisher(String, '/brain_mission/pick_test', 10)
    end = time.time() + 15
    while time.time() < end and pub.get_subscription_count() == 0:
        rclpy.spin_once(n, timeout_sec=0.2)
    pub.publish(String(data=req))
    end = time.time() + tmo
    while (time.time() < end and len(results) < want
           and not any(e['state'] == 'ERROR' for e in events)):
        rclpy.spin_once(n, timeout_sec=0.1)
        if results and not results[-1].get('ok', True):
            break
    for _ in range(10):
        rclpy.spin_once(n, timeout_sec=0.1)
    with open(out, 'w') as f:
        json.dump({'request': json.loads(req), 'results': results, 'events': events}, f,
                  ensure_ascii=False, indent=1)
    for r in results:
        if r.get('kind') == 'approach':
            keys = ('ok', 'why', 'approach_s', 'scan_s')
            print('어프로치:', json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False))
        else:
            print(f"{r.get('profile')}: ok={r.get('ok')} 집기 {r.get('pick_s')} s, "
                  f"내려놓기 {r.get('place_s')} s, 전체 {r.get('total_s')} s {r.get('why') or ''}")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
