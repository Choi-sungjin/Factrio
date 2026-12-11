"""SmolVLA 추론 작업 프로세스 (LeRobot 가상환경에서 실행).

stdin 한 줄 JSON {rgb: PNG 경로, state: [5], task: 문장, reset: bool, seed: 정수(선택, flow 노이즈 고정)}
→ stdout 한 줄 JSON {action: [5], inferred: bool, ms: 추론 시간}
이미지는 학습과 같게 384x288로 줄여 넣는다. n_action_steps 개를 큐에서 꺼내 쓰고 비면 다시 추론한다.
체크포인트는 일반·LoRA 어댑터 모두 smolvla_load.load_policy로 불러온다.
환경 변수: SMOLVLA_N_ACTION_STEPS(기본 4), SMOLVLA_NUM_STEPS(flow 스텝, 기본은 체크포인트 값), SMOLVLA_MERGE=1(어댑터 병합)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smolvla_load import load_policy  # noqa: E402

W, H = 384, 288


def main():
    # 응답 전용 통로: 원래 표준 출력을 복제해 두고, 라이브러리가 찍는 안내는 모두 표준 오류로 보낸다
    proto = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def reply(obj):
        proto.write(json.dumps(obj) + '\n')
        proto.flush()

    ckpt = Path(sys.argv[1])
    n_steps = int(os.environ.get('SMOLVLA_N_ACTION_STEPS', '4'))
    policy, pre, post, info = load_policy(ckpt, 'cuda', merge=os.environ.get('SMOLVLA_MERGE') == '1')
    policy.config.n_action_steps = n_steps
    if os.environ.get('SMOLVLA_NUM_STEPS'):
        policy.config.num_steps = int(os.environ['SMOLVLA_NUM_STEPS'])
    # 준비 추론(첫 호출의 초기화 약 5 s가 평가의 추론 대기에 섞이지 않게)
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        policy.select_action(pre({'observation.images.front': torch.zeros(3, H, W, dtype=torch.uint8),
                                  'observation.state': torch.zeros(5), 'task': 'pick up the can'}))
    policy.reset()
    pre.reset()
    post.reset()
    reply(dict(ready=True, ckpt=str(ckpt), n_action_steps=n_steps, chunk=policy.config.chunk_size,
               num_steps=policy.config.num_steps, adapter=info['adapter'], merged=info['merged']))
    for line in sys.stdin:
        req = json.loads(line)
        if req.get('reset'):
            policy.reset()
            pre.reset()
            post.reset()
        rgb = np.asarray(Image.open(req['rgb']).convert('RGB').resize((W, H), Image.BILINEAR), np.uint8)
        obs = {'observation.images.front': torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1),
               'observation.state': torch.tensor(req['state'], dtype=torch.float32),
               'task': req['task']}
        queued = len(getattr(policy, '_queues', {}).get('action', [])) if hasattr(policy, '_queues') else 0
        if queued == 0 and req.get('seed') is not None:
            torch.manual_seed(int(req['seed']))        # 같은 (방, 회차, 기술, 결정)이면 같은 flow 노이즈
        t0 = time.monotonic()
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            a = policy.select_action(pre(obs))
        act = post(a).squeeze(0).float().cpu().numpy()
        reply(dict(action=act.tolist(), inferred=queued == 0, ms=(time.monotonic() - t0) * 1000))


if __name__ == '__main__':
    main()
