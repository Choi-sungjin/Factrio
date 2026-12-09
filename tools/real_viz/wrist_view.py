#!/usr/bin/env python3
"""pa18 손목(그리퍼) 카메라를 PC 창에 띄우고 팔 관절각을 겹쳐 보여 준다. 조그로 측정 자세를 고를 때 쓴다.
  - 영상: /brain_mission/wrist/compressed(미션 노드가 5 Hz 반 해상도 JPEG로 낸다. 원본 30 Hz는 Wi-Fi로 받지 않는다)
  - 각도: /joint_states joint1~4(rad·°)와 손 기울기(pitch = q2+q3+q4), 지금 측정 자세 lk와의 차이
  - 창에서 s: 지금 관절값을 터미널에 한 줄로 찍는다(측정 자세로 넣을 값), q: 끝
실행(PC): ROS_DOMAIN_ID=18 CYCLONEDDS_URI=file://$HOME/.config/vision_project/cyclonedds.xml python3 wrist_view.py
"""
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState

LOOK = [0.0, -0.7197, 0.6073, 0.8019]   # 지금 측정 자세(lk)


def main():
    rclpy.init()
    n = rclpy.create_node('wrist_view')
    st = {'img': None, 't': 0.0, 'q': None, 'n': 0}

    def on_img(m):
        a = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
        if a is not None:
            st['img'], st['t'] = a, time.time()
            st['n'] += 1

    def on_js(m):
        try:
            st['q'] = [m.position[m.name.index(j)] for j in ('joint1', 'joint2', 'joint3', 'joint4')]
        except ValueError:
            pass

    n.create_subscription(CompressedImage, '/brain_mission/wrist/compressed', on_img, qos_profile_sensor_data)
    n.create_subscription(JointState, '/joint_states', on_js, qos_profile_sensor_data)
    win = 'pa18 gripper cam (s: print joints, q: quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.03)
        img = st['img']
        frame = np.zeros((480, 640, 3), np.uint8) if img is None else cv2.resize(img, (640, 480))
        q = st['q']
        lines = []
        if img is None:
            lines.append('waiting for /brain_mission/wrist/compressed ...')
        else:
            lines.append(f'image age {time.time() - st["t"]:.1f} s  frames {st["n"]}')
        if q:
            pitch = q[1] + q[2] + q[3]
            for k in range(4):
                lines.append(f'joint{k + 1} {q[k]:+.3f} rad {math.degrees(q[k]):+7.1f} deg  (lk {LOOK[k]:+.3f}, d {math.degrees(q[k] - LOOK[k]):+6.1f} deg)')
            lines.append(f'hand pitch q2+q3+q4 {pitch:+.3f} rad {math.degrees(pitch):+6.1f} deg (lk {math.degrees(sum(LOOK[1:])):+.1f})')
        else:
            lines.append('waiting for /joint_states ...')
        y = 22
        for t in lines:
            cv2.putText(frame, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            y += 20
        h, w = frame.shape[:2]
        cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 200, 0), 1)
        cv2.line(frame, (0, h // 2), (w, h // 2), (0, 200, 0), 1)
        cv2.imshow(win, frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('s') and q:
            print('측정 자세 후보 joints:', '[' + ', '.join(f'{v:.4f}' for v in q) + ']',
                  f'pitch {math.degrees(q[1] + q[2] + q[3]):.1f} deg', flush=True)
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
