"""실행 폴더의 판단 기록을 ROS 2 bag(MCAP)으로 변환한다. Docker ROS 2(Lyrical) 안에서 실행.

사용(호스트): bag.sh 실행폴더   → 실행폴더/bag/ 에 씀
토픽 (envN = 방 번호, 시각 = 시뮬 시각):
  /trash/envN/decision                 std_msgs/String     판단 기록 한 줄(JSON): 모델 입력·출력·실행 결과
  /trash/envN/gpt/reasoning            std_msgs/String     GPT 추론 요약 + 메모(note)
  /trash/envN/camera/front/compressed  sensor_msgs/CompressedImage  모델이 그 판단에 쓴 이미지(JPEG)
  /trash/envN/arm/joint_state          sensor_msgs/JointState       판단 시점 관절(joint1~4, 그리퍼)
  /trash/envN/event                    std_msgs/String     태그 검출·주행·집기/떨어뜨림/안착 판정·쓰레기 결과
  /trash/gpt/calls                     std_msgs/String     (판단 기록이 없는 예전 실행) API 호출 기록, 벽시계 시각
"""
import glob
import json
import sys
from pathlib import Path

import rosbag2_py
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import String

JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
EVENTS = {'episode_start', 'tag_detect', 'nav', 'judge_held', 'judge_drop', 'judge_in_bin', 'item_result'}


def stamp(msg_header, t):
    msg_header.stamp.sec = int(t)
    msg_header.stamp.nanosec = int(round((t - int(t)) * 1e9)) % 1_000_000_000


def topic(writer, made, name, typ):
    if name in made:
        return
    try:
        meta = rosbag2_py.TopicMetadata(id=len(made), name=name, type=typ, serialization_format='cdr')
    except TypeError:
        meta = rosbag2_py.TopicMetadata(name=name, type=typ, serialization_format='cdr')
    writer.create_topic(meta)
    made.add(name)


def main():
    run = Path(sys.argv[1]).resolve()
    out = run / 'bag'
    if out.exists():
        raise SystemExit(f'이미 있음: {out}')
    msgs = []   # (t, topic, type, msg)
    for f in sorted(glob.glob(f'{run}/env*-ep*/decisions.jsonl')):
        ep_dir = Path(f).parent
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            t, i = r['t_sim'], r['env']
            ns = f'/trash/env{i}'
            msgs.append((t, f'{ns}/decision', 'std_msgs/msg/String', String(data=line)))
            if r['kind'] in EVENTS:
                msgs.append((t, f'{ns}/event', 'std_msgs/msg/String', String(data=line)))
            if r['kind'] == 'gpt_call':
                out_ = r.get('output') or {}
                txt = json.dumps(dict(step=r.get('step'), instruction=r.get('instruction'),
                                      reasoning_summary=r.get('reasoning_summary', ''), note=out_.get('note', ''),
                                      target_mm=out_.get('target_mm'), gripper=out_.get('gripper'), done=out_.get('done')),
                                 ensure_ascii=False)
                msgs.append((t, f'{ns}/gpt/reasoning', 'std_msgs/msg/String', String(data=txt)))
            if r.get('image'):
                p = ep_dir / r['image']
                if p.exists():
                    m = CompressedImage()
                    stamp(m.header, t)
                    m.header.frame_id = f'env{i}/camera_color_optical_frame'
                    m.format = 'jpeg'
                    m.data = p.read_bytes()
                    msgs.append((t, f'{ns}/camera/front/compressed', 'sensor_msgs/msg/CompressedImage', m))
            state = r.get('state') or (r.get('input') or {}).get('joints')
            if state:
                m = JointState()
                stamp(m.header, t)
                m.name = JOINTS
                m.position = [float(x) for x in state]
                msgs.append((t, f'{ns}/arm/joint_state', 'sensor_msgs/msg/JointState', m))
    legacy = run / 'api_usage.jsonl'
    if not msgs and legacy.exists():   # 판단 기록 기능 전에 돌린 실행: API 호출 기록(벽시계 시각)
        # 회차 결과의 호출별 (지시, 응답 시간)으로 방·회차를 찾아 붙인다
        where = {}
        for f in sorted(glob.glob(f'{run}/env*-ep*/result.json')):
            res = json.loads(Path(f).read_text())
            for sk in res.get('skills', []):
                for a in sk.get('api', []):
                    if a.get('latency') is not None:
                        where[(sk['instruction'], round(a['latency'], 3))] = (res['env'], res['episode'])
        for line in legacy.read_text().splitlines():
            r = json.loads(line)
            env, ep = where.get((r.get('instruction'), round(r.get('latency') or -1, 3)), (r.get('env'), r.get('episode')))
            r['env'], r['episode'] = env, ep
            name = f'/trash/env{env}/gpt/calls' if env is not None else '/trash/gpt/calls'
            msgs.append((r['t'], name, 'std_msgs/msg/String', String(data=json.dumps(r, ensure_ascii=False))))
            if env is not None and r.get('action'):
                a = r['action']
                txt = json.dumps(dict(episode=ep, step=r.get('step'), instruction=r.get('instruction'),
                                      reasoning_summary=r.get('reasoning_summary', ''), note=a.get('note', ''),
                                      target_mm=a.get('target_mm'), gripper=a.get('gripper'), done=a.get('done')),
                                 ensure_ascii=False)
                msgs.append((r['t'], f'/trash/env{env}/gpt/reasoning', 'std_msgs/msg/String', String(data=txt)))
    if not msgs:
        raise SystemExit('변환할 기록이 없습니다')
    msgs.sort(key=lambda x: x[0])
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(out), storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    made = set()
    for t, name, typ, m in msgs:
        topic(writer, made, name, typ)
        writer.write(name, serialize_message(m), int(t * 1e9))
    del writer
    counts = {}
    for _, name, _, _ in msgs:
        counts[name] = counts.get(name, 0) + 1
    print(json.dumps(dict(bag=str(out), messages=len(msgs), topics=counts), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
