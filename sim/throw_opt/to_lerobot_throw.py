"""수집된 시각+토크 오버헤드 투척 성공 시연(smolvla_throw_raw_demos)을
SmolVLA 추론 서버(vla_server.py)와 100% 호환되는 LeRobotDataset (LeRobot 0.7.0)으로 변환한다.

포함 피처:
  - observation.images.front : (288, 384, 3) 로봇 전면 시점 RGB (vla_server.py 표준 입력 키)
  - observation.images.wrist : (288, 384, 3) 손목 카메라 RGB
  - observation.state        : (5,) [joint1, joint2, joint3, joint4, gripper_left_joint] (vla_server.py 표준 상태 키)
  - observation.torque_vel   : (8,) [grip_torque_nm, dtau_j2, dtau_j3, dtau_j4, qd1, qd2, qd3, qd4]
  - action                   : (5,) [joint1, joint2, joint3, joint4, gripper_left_joint] (절대 목표 명령)

실행:
  ~/waffle_mpx/.venv-lerobot/bin/python /home/pa12/factory/Factrio-nav/sim/throw_opt/to_lerobot_throw.py \
      /home/pa12/factory/lerobot_torque_throw_dataset /home/pa12/factory/smolvla_throw_raw_demos
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
TORQUE_VEL_NAMES = ['grip_torque_nm', 'delta_tau_j2_nm', 'delta_tau_j3_nm', 'delta_tau_j4_nm', 'qd1', 'qd2', 'qd3', 'qd4']
W, H = 384, 288


def main():
    out_root = Path(sys.argv[1]).resolve()
    raw_root = Path(sys.argv[2]).resolve()
    if out_root.exists():
        shutil.rmtree(out_root)

    ep_dirs = sorted(p for p in raw_root.iterdir() if p.is_dir() and (p / 'meta.json').exists() and (p / 'steps.jsonl').exists())
    if not ep_dirs:
        raise SystemExit(f'시연 에피소드가 없음: {raw_root}')

    fps = int(json.loads((ep_dirs[0] / 'meta.json').read_text()).get('fps', 20))
    features = {
        'observation.images.front': {'dtype': 'image', 'shape': (H, W, 3), 'names': ['height', 'width', 'channels']},
        'observation.images.wrist': {'dtype': 'image', 'shape': (H, W, 3), 'names': ['height', 'width', 'channels']},
        'observation.state': {'dtype': 'float32', 'shape': (5,), 'names': JOINTS},
        'observation.torque_vel': {'dtype': 'float32', 'shape': (8,), 'names': TORQUE_VEL_NAMES},
        'action': {'dtype': 'float32', 'shape': (5,), 'names': JOINTS},
    }

    ds = LeRobotDataset.create(
        repo_id='local/torque_throw_20hz',
        root=out_root,
        fps=fps,
        robot_type='waffle_omx_sim',
        features=features,
        use_videos=False,
        image_writer_processes=0,
        image_writer_threads=4,
    )

    kept = total_frames = 0
    per_task = {}
    try:
        for d in ep_dirs:
            meta = json.loads((d / 'meta.json').read_text())
            if not meta.get('success', False):
                continue
            steps = [json.loads(line) for line in (d / 'steps.jsonl').read_text().splitlines() if line.strip()]
            for st in steps:
                im_f = Image.open(d / 'frames_front' / f"{st['t']:03d}.jpg").convert('RGB').resize((W, H), Image.BILINEAR)
                im_w = Image.open(d / 'frames_wrist' / f"{st['t']:03d}.jpg").convert('RGB').resize((W, H), Image.BILINEAR)
                ds.add_frame({
                    'observation.images.front': np.asarray(im_f, np.uint8),
                    'observation.images.wrist': np.asarray(im_w, np.uint8),
                    'observation.state': np.asarray(st['state'], np.float32),
                    'observation.torque_vel': np.asarray(st['torque_vel'], np.float32),
                    'action': np.asarray(st['action'], np.float32),
                    'task': meta['task'],
                })
            ds.save_episode()
            kept += 1
            total_frames += len(steps)
            per_task[meta['task_id']] = per_task.get(meta['task_id'], 0) + 1
    finally:
        ds.finalize()

    summary = {
        'dataset_root': str(out_root),
        'repo_id': 'local/torque_throw_20hz',
        'fps': fps,
        'episodes': kept,
        'total_frames': total_frames,
        'features': list(features.keys()),
        'per_task_counts': per_task,
        'smolvla_compatible': True,
    }
    (out_root / 'build_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print('=== LEROBOT SMOLVLA DATASET READY ===')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
