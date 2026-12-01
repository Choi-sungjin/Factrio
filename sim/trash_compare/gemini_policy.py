"""Gemini(generateContent API)로 팔 동작을 한 걸음씩 정하는 제어기.

GPT 제어기(gpt_policy.py)와 같은 시스템 지시·같은 JSON 스키마·같은 입력(384x288 JPEG + 손끝 상태 + 최근 이력)을 쓰고,
반환 형식도 같게 맞춰 실행기(trash_run.py)가 두 제어기를 구분 없이 부른다.
추론 수준은 generationConfig.thinkingConfig.thinkingLevel(low/medium/high/xhigh, Neon 기본 high, 끌 수 없음).
사고 요약은 includeThoughts=true일 때 parts 중 thought=true인 것.
과금: 출력 단가가 출력 토큰 + 사고 토큰(thoughtsTokenCount)에 적용된다 → usage.output_tokens에 둘을 더해 넣는다.

API 키는 환경 변수 GEMINI_API_KEY로만 읽고 기록하지 않는다(헤더 x-goog-api-key, URL에 넣지 않음).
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

from gpt_policy import SCHEMA, SYSTEM

URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'


class Client:
    def __init__(self, model, effort, usage_path, service_tier=None, timeout=120., image_size=(384, 288)):
        self.key = os.environ.get('GEMINI_API_KEY')
        if not self.key:
            raise SystemExit('GEMINI_API_KEY 환경 변수가 없습니다.')
        self.model, self.effort, self.tier = model, effort, service_tier
        self.usage_path, self.timeout, self.size = usage_path, timeout, image_size
        self.lock = threading.Lock()

    def _image(self, rgb, save_to=None):
        img = Image.fromarray(rgb).resize(self.size, Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        if save_to:
            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
            Path(save_to).write_bytes(buf.getvalue())
        return base64.b64encode(buf.getvalue()).decode()

    def _text(self, obs):
        return json.dumps({
            'instruction': obs['instruction'],
            'step': f"{obs['step'] + 1} of at most {obs['max_steps']}",
            'pad_centre_mm': obs['pad_mm'], 'pitch_rad': obs['pitch_rad'], 'gripper_gap_mm': obs['gripper_gap_mm'],
            'recent_history': obs['history'],
        })

    def body(self, obs):
        return {
            'systemInstruction': {'parts': [{'text': SYSTEM}]},
            'contents': [{'role': 'user', 'parts': [
                {'text': self._text(obs)},
                {'inlineData': {'mimeType': 'image/jpeg', 'data': self._image(obs['image'], obs.get('save_image'))}},
            ]}],
            'generationConfig': {
                'thinkingConfig': {'thinkingLevel': self.effort, 'includeThoughts': True},
                'responseMimeType': 'application/json',
                'responseJsonSchema': SCHEMA,
                'maxOutputTokens': 6000,
            },
        }

    def __call__(self, obs):
        body = self.body(obs)
        out = dict(status='error', action=None, usage=None, latency=None)
        t0 = time.monotonic()
        resp = None
        for attempt in range(2):
            req = urllib.request.Request(URL.format(model=self.model), data=json.dumps(body).encode(), method='POST',
                                         headers={'Content-Type': 'application/json', 'x-goog-api-key': self.key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.load(r)
                break
            except urllib.error.HTTPError as e:
                out['status'] = f'http {e.code}'
                out['error'] = e.read().decode(errors='replace')[:400]
                if e.code in (429, 500, 502, 503) and attempt == 0:
                    time.sleep(3)
                    continue
                break
            except Exception as e:
                out['status'] = 'timeout' if 'timed out' in str(e) else 'network'
                out['error'] = str(e)[:200]
                break
        out['latency'] = time.monotonic() - t0
        if resp:
            u = resp.get('usageMetadata') or {}
            thoughts = u.get('thoughtsTokenCount') or 0
            out['usage'] = dict(input_tokens=u.get('promptTokenCount'),
                                cached_input_tokens=u.get('cachedContentTokenCount'),
                                output_tokens=(u.get('candidatesTokenCount') or 0) + thoughts,
                                reasoning_tokens=thoughts)
            out['model_returned'] = resp.get('modelVersion')
            out['service_tier_returned'] = None
            cand = (resp.get('candidates') or [{}])[0]
            parts = (cand.get('content') or {}).get('parts') or []
            out['reasoning_summary'] = '\n'.join(p.get('text', '') for p in parts if p.get('thought'))
            text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
            fin = cand.get('finishReason')
            if fin not in (None, 'STOP'):
                out['status'] = f'finish {fin}'
                out['error'] = text[:200]
            else:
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
