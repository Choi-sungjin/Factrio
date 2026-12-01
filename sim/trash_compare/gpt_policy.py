"""GPT(OpenAI Responses API)로 팔 동작을 한 걸음씩 정하는 제어기 (Astranomy의 Direct 방식).

입력: 로봇 전방 카메라 RGB(384x288 JPEG), 지시, 현재 손끝(패드 중심) 위치·기울기·그리퍼 간격, 최근 이력.
출력(JSON 스키마 고정): 다음 손끝 목표 xyz(mm, 차체 기준), 도구 기울기(rad), 그리퍼(open/close/keep), done.
실행 쪽(trash_run.py)이 목표를 한 번에 최대 30 mm로 자르고 역기구학·관절 한계를 검사한 뒤 움직인다.
GPT는 팔·바퀴를 직접 움직이지 않는다.

API 키는 환경 변수 OPENAI_API_KEY로만 읽고 기록하지 않는다.
"""
import base64
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

URL = 'https://api.openai.com/v1/responses'

SYSTEM = """You control the 4-joint arm of a small mobile robot (TurtleBot3 Waffle with OpenMANIPULATOR-X) in a simulator.
You see one image from the robot's front RGB camera and the arm state. Each turn you choose the NEXT target for the
gripper's finger-pad centre. The robot base does not move while you work.

Coordinates (robot base frame, millimetres): x forward, y left, z up, origin on the floor under the robot centre.
Camera: at (117, 32, 88) mm, looking straight forward along +x, level. Image 384x288 px, focal length 274.6 px,
principal point (192, 144). A point (x, y, z) projects to u = 192 - 274.6*(y-32)/(x-117), v = 144 - 274.6*(z-88)/(x-117).

Scene facts:
- Pick task: a grey table (top z = 40 mm) spans x 205..305 mm, y -110..110 mm. On it stand three objects about 60 mm apart:
  can (diameter 32 mm, height 50 mm, silver with a red band), plastic bottle (diameter 30 mm, height 68 mm + small
  white cap, light blue), paper carton (30x30 mm, height 60 mm, white with a green top band).
- Place task: an open bin is straight ahead; its centre is near (250, 0) mm, inner size 82x82 mm, rim top z = 74 mm.
- The gripper opens to a 46 mm gap ("open") and closes fully ("close"). It is attached at the end of the arm; the
  pad centre is what you position. pitch is the tool angle below horizontal in radians (0.8 works well for grasping
  from above; keep 0.3..1.2).
- A reliable grasp: move above the object's centre, descend vertically to the object's mid-height (z = 40 + height/2),
  close, then lift straight up until the object's bottom is at least 100 mm above the table before moving sideways
  (otherwise it hits the other objects).
- A reliable place: hold the object so its bottom is above the rim (pad z about 74 + 15 + object height/2), move over
  the bin centre, then open. Then lift up.
- Each turn the pad moves at most 30 mm toward your target; larger moves are clipped. Unreachable targets are not executed.
Set done=true only when the task is finished (object held and lifted for pick; object released in the bin for place).
Answer with the JSON fields only."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'target_mm': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3,
                      'description': 'next pad-centre target x, y, z in mm (robot base frame)'},
        'pitch_rad': {'type': 'number'},
        'gripper': {'type': 'string', 'enum': ['open', 'close', 'keep']},
        'done': {'type': 'boolean'},
        'note': {'type': 'string', 'description': 'very short reason (under 15 words)'},
    },
    'required': ['target_mm', 'pitch_rad', 'gripper', 'done', 'note'],
    'additionalProperties': False,
}


class Client:
    def __init__(self, model, effort, usage_path, service_tier=None, timeout=120., image_size=(384, 288)):
        self.key = os.environ.get('OPENAI_API_KEY')
        if not self.key:
            raise SystemExit('OPENAI_API_KEY 환경 변수가 없습니다.')
        self.model, self.effort, self.tier = model, effort, service_tier
        self.usage_path, self.timeout, self.size = usage_path, timeout, image_size
        self.lock = threading.Lock()

    def _image(self, rgb, save_to=None):
        img = Image.fromarray(rgb).resize(self.size, Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        if save_to:                               # 모델이 실제로 본 이미지 그대로 저장(판단 기록용)
            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
            Path(save_to).write_bytes(buf.getvalue())
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

    def _text(self, obs):
        return json.dumps({
            'instruction': obs['instruction'],
            'step': f"{obs['step'] + 1} of at most {obs['max_steps']}",
            'pad_centre_mm': obs['pad_mm'], 'pitch_rad': obs['pitch_rad'], 'gripper_gap_mm': obs['gripper_gap_mm'],
            'recent_history': obs['history'],
        })

    def __call__(self, obs):
        body = {
            'model': self.model,
            'reasoning': {'effort': self.effort, 'summary': 'auto'},   # 추론 요약(있으면 판단 기록에 남김)
            'max_output_tokens': 6000,
            'input': [
                {'role': 'system', 'content': [{'type': 'input_text', 'text': SYSTEM}]},
                {'role': 'user', 'content': [
                    {'type': 'input_text', 'text': self._text(obs)},
                    {'type': 'input_image', 'image_url': self._image(obs['image'], obs.get('save_image')), 'detail': 'high'},
                ]},
            ],
            'text': {'format': {'type': 'json_schema', 'name': 'arm_step', 'schema': SCHEMA, 'strict': True}},
        }
        if self.tier:
            body['service_tier'] = self.tier
        out = dict(status='error', action=None, usage=None, latency=None)
        t0 = time.monotonic()
        for attempt in range(2):
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST', headers={
                'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.load(r)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors='replace')[:400]
                out['status'] = f'http {e.code}'
                out['error'] = detail
                if e.code in (429, 500, 502, 503) and attempt == 0:
                    time.sleep(3)
                    continue
                resp = None
                break
            except Exception as e:   # 시간 초과·연결 오류
                out['status'] = 'timeout' if 'timed out' in str(e) else 'network'
                out['error'] = str(e)[:200]
                resp = None
                break
        out['latency'] = time.monotonic() - t0
        if resp:
            u = resp.get('usage') or {}
            out['usage'] = dict(input_tokens=u.get('input_tokens'),
                                cached_input_tokens=(u.get('input_tokens_details') or {}).get('cached_tokens'),
                                output_tokens=u.get('output_tokens'),
                                reasoning_tokens=(u.get('output_tokens_details') or {}).get('reasoning_tokens'))
            out['model_returned'] = resp.get('model')
            out['service_tier_returned'] = resp.get('service_tier')
            summ = [t.get('text', '') for item in resp.get('output', []) if item.get('type') == 'reasoning'
                    for t in item.get('summary', []) if t.get('text')]
            out['reasoning_summary'] = '\n'.join(summ)
            if resp.get('status') != 'completed':
                out['status'] = f"response {resp.get('status')}"
            else:
                text = ''.join(c.get('text', '') for item in resp.get('output', []) if item.get('type') == 'message'
                               for c in item.get('content', []) if c.get('type') == 'output_text')
                try:
                    out['action'] = json.loads(text)
                    out['status'] = 'ok'
                except json.JSONDecodeError:
                    out['status'] = 'schema_error'
                    out['error'] = text[:200]
        with self.lock, open(self.usage_path, 'a') as f:
            f.write(json.dumps(dict(t=time.time(), model=self.model, effort=self.effort, tier=self.tier,
                                    env=obs.get('env'), episode=obs.get('episode'),
                                    instruction=obs['instruction'], step=obs['step'],
                                    **{k: v for k, v in out.items() if k != 'action'}, action=out.get('action'))) + '\n')
        return out
