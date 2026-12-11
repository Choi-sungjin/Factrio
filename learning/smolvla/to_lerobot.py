"""교사 시연 → 로컬 LeRobotDataset (LeRobot 0.7.0, 이미지 방식).

성공한 시연만 넣는다: 집기 = 들어 올려 수거함 앞까지 들고 감, 놓기 = 지정 수거함에 안착.
이미지는 GPT 제어기와 같은 384x288로 줄인다(정책 안에서 512x512로 다시 맞춘다).
사용: ~/waffle_mpx/.venv-lerobot/bin/python to_lerobot.py 출력폴더 시연실행폴더 [시연실행폴더 ...]
경기장 시연은 실행 폴더의 demos/를 넘긴다(예: <RUNS>/mission-demos-s1/demos).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERA = 'observation.images.front'
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'gripper_left_joint']
W, H = 384, 288


def demos(run_dirs):
    for run in run_dirs:
        for ep in sorted(Path(run).glob('env*-ep*')):
            res = json.loads((ep / 'result.json').read_text())
            by_kind = {r['kind']: r for r in res['results']}
            for d in sorted(p for p in ep.iterdir() if p.is_dir() and (p / 'steps.jsonl').exists()):
                meta = json.loads((d / 'meta.json').read_text())
                if 'ok' in meta:                         # 경기장 시연(sim/arena_chat/arm_policy.py): 시연마다 성공 여부를 적어 둠
                    yield d, meta, bool(meta['ok'])
                    continue
                r = by_kind.get(meta['kind'], {})
                ok = (bool(r.get('picked')) and bool(r.get('held_before_place'))) if meta['skill'] == 'pick' \
                    else bool(r.get('success'))
                yield d, meta, ok


def main():
    root = Path(sys.argv[1]).resolve()
    runs = [Path(a) for a in sys.argv[2:]]
    if root.exists():
        raise SystemExit(f'이미 있음: {root}')
    features = {
        CAMERA: {'dtype': 'image', 'shape': (H, W, 3), 'names': ['height', 'width', 'channels']},
        'observation.state': {'dtype': 'float32', 'shape': (5,), 'names': JOINTS},
        'action': {'dtype': 'float32', 'shape': (5,), 'names': JOINTS},
    }
    first = next(demos(runs), None)                # 경기장 시연은 meta.json에 fps(20)를 적어 둠, 예전 trash_compare 시연은 4
    fps = int(round(first[1].get('fps', 4))) if first else 4
    ds = LeRobotDataset.create(repo_id='local/trash_sort_4hz', root=root, fps=fps, robot_type='waffle_omx_sim',
                               features=features, use_videos=False, image_writer_processes=0, image_writer_threads=4)
    kept = skipped = frames = 0
    per_task = {}
    try:
        for d, meta, ok in demos(runs):
            if not ok:
                skipped += 1
                continue
            steps = [json.loads(line) for line in (d / 'steps.jsonl').read_text().splitlines() if line.strip()]
            for st in steps:
                img = Image.open(d / 'frames' / f"{st['t']:03d}.jpg").convert('RGB').resize((W, H), Image.BILINEAR)
                ds.add_frame({CAMERA: np.asarray(img, np.uint8),
                              'observation.state': np.asarray(st['state'], np.float32),
                              'action': np.asarray(st['action'], np.float32),
                              'task': meta['task']})
            ds.save_episode()
            kept += 1
            frames += len(steps)
            per_task[meta['task']] = per_task.get(meta['task'], 0) + 1
    finally:
        ds.finalize()
    summary = dict(root=str(root), episodes=kept, skipped_failed=skipped, frames=frames, per_task=per_task,
                   sources=[str(r) for r in runs])
    (root / 'build_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
