"""새 VLA를 미션에 붙이는 작업 프로세스 틀(로컬 모델만, API 없음).

경기장(sim/arena_chat/arm_policy.py)이 이 프로세스를 띄우고 한 줄 JSON으로 주고받는다.
  시작하면 한 번:  → {"ready": true, "model": 이름, ...}
  매 결정(0.05 s마다 한 번, 집기 46번·넣기 36번):
    요청 ← {"rgb": 손목 D435 영상 PNG 경로(640x480), "state": [joint1, joint2, joint3, joint4, gripper],
            "task": "pick up the can" | "put the plastic bottle in the bin" | ..., "reset": 이 동작의 첫 요청이면 true}
    응답 → {"action": [joint1, joint2, joint3, joint4, gripper], "inferred": 새로 추론했으면 true, "ms": 추론 시간}
  action은 절대 관절 목표(rad, gripper는 m: 열림 0.019, 닫힘 -0.0095). 관절 한계 밖이면 경기장이 잘라 쓴다.
  표준 출력에는 응답 JSON만 쓴다. 라이브러리 안내는 표준 오류로 보낸다(아래 main 앞부분).

쓰는 법:
  1) load_model()과 predict()를 자기 모델로 채운다(행동 묶음을 내는 모델이면 큐에 넣고 하나씩 꺼내 쓴다).
  2) 시험: python3 mission/eval_mission.py --name myvla --seeds 1-3 --arm-policy vla --vla-cmd "$LEROBOT_PY mission/vla_worker_template.py 체크포인트"
지금 상태(모델 없음)는 '제자리 유지' 정책이라 팔이 움직이지 않는다. 연결 확인용이다.
SmolVLA 실제 예: sim/trash_compare/smolvla_worker.py (--vla-ckpt로 바로 쓸 수 있음)
"""
import json
import os
import sys
import time
from collections import deque

import numpy as np
from PIL import Image


def load_model(ckpt):
    """여기서 자기 VLA를 GPU에 올린다. 예: policy = MyVLA.from_pretrained(ckpt).to('cuda').eval()"""
    return None


def predict(model, rgb, state, task, hold=None):
    """rgb: HxWx3 uint8, state: (5,) → 행동 (k, 5) 묶음 또는 (5,). 모델이 없으면 동작 첫 관절(hold)을 그대로 유지한다."""
    if model is None:
        return np.asarray(hold if hold is not None else state, np.float32)[None]
    raise NotImplementedError


def main():
    proto = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)     # 응답 전용 통로
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    model = load_model(ckpt)
    proto.write(json.dumps(dict(ready=True, model='template-hold' if model is None else str(ckpt))) + '\n')
    queue, hold = deque(), None
    for line in sys.stdin:
        req = json.loads(line)
        if req.get('reset') or hold is None:
            queue.clear()
            hold = list(req['state'])                  # 틀 정책은 동작 첫 자세를 유지(지금 관절을 따라가면 팔이 처짐)
        t0 = time.monotonic()
        inferred = not queue
        if inferred:
            rgb = np.asarray(Image.open(req['rgb']).convert('RGB'), np.uint8)
            queue.extend(np.atleast_2d(predict(model, rgb, req['state'], req['task'], hold)))
        act = queue.popleft()
        proto.write(json.dumps(dict(action=[float(v) for v in act], inferred=inferred, ms=(time.monotonic() - t0) * 1000)) + '\n')


if __name__ == '__main__':
    main()
