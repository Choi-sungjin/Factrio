"""Mac llama.cpp 클러스터(gemma4 비전)로 쓰레기 종류를 판정한다. 퓨샷 + 고정 JSON 스키마.

연결은 bashrc의 `gemma4` 명령과 같은 경로를 쓴다(~/factory/llama-rpc-cluster/qwen4.py):
  USB-C 192.168.50.1:8080 → Wi-Fi → mDNS 순서로 찾고, OpenAI 호환 /v1/chat/completions 로 부른다.
  Mac 서버가 다른 모델이면 판정은 실패로 돌려준다(brain_server가 pa18 SmolVLM2로 넘김).
  모델 전환은 직접:  python3 mac_vlm.py --switch   (= gemma4 명령처럼 Mac switch-model.sh gemma4)

퓨샷 예시: FEWSHOT_DIR/<kind>/*.jpg (kind = can|bottle|carton|none). 종류마다 앞에서 FEWSHOT_PER_KIND장.
  예시는 user(사진) → assistant(정답 JSON) 대화 쌍으로 넣어, 모델이 같은 꼴의 답을 내게 한다.
모델 답(짧은 꼴): {"kind": can|bottle|carton|none, "conf": 0~100, "box": [x0,y0,x1,y1] 퍼센트 정수}
  classify()가 돌려주는 값: {"kind", "confidence": 0~1, "bbox": 0~1 정규화, "reason"(MAC_VLM_REASON=1일 때만 채움), ...}
  bbox는 노드가 깊이 투영할 때 잘라 낸 사진 가운데 대신 물체 중심을 쓰도록 넘긴다(none이면 null로 돌려줌).
  퓨샷 예시 bbox: 사진 옆에 같은 이름 .json({"bbox":[...]})이 있으면 그것, 없으면 DEFAULT_SHOT_BBOX.
속도: 사진은 긴 변 MAX_SIDE(기본 448)로 줄여 보내고, 퓨샷 앞부분은 매번 같은 바이트라 llama.cpp
  프롬프트 캐시(cache_prompt)에 걸린다 → 새 사진 부분만 계산.
  llama.cpp json_schema 문법 제약 + temperature 0, seed 고정 → 같은 사진엔 같은 꼴·같은 답.

단독 시험:  python3 mac_vlm.py 사진.jpg [사진2.jpg ...]
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

KINDS = ('can', 'bottle', 'carton', 'none')
CLUSTER_DIR = Path(os.environ.get('LLAMA_CLUSTER_DIR', Path.home() / 'factory/llama-rpc-cluster'))
URL = os.environ.get('MAC_VLM_URL', '').rstrip('/')          # 비우면 USB-C → Wi-Fi → mDNS 자동
MODEL_KEY = os.environ.get('MAC_VLM_MODEL', 'gemma-4')       # 로드된 모델 이름에 이 글자가 있어야 판정
TIMEOUT_S = float(os.environ.get('MAC_VLM_TIMEOUT_S', '8.0'))
FEWSHOT_DIR = Path(os.environ.get('FEWSHOT_DIR', Path(__file__).with_name('fewshot')))
FEWSHOT_PER_KIND = int(os.environ.get('FEWSHOT_PER_KIND', '2'))
MAX_SIDE = int(os.environ.get('MAC_VLM_MAX_SIDE', '448'))     # 보내는 사진 긴 변(px). 0이면 그대로
DEFAULT_SHOT_BBOX = [0.2, 0.2, 0.8, 0.8]                      # 노드 크롭은 물체를 가운데에 두고 1.6배 여유

SYSTEM = (
    'You classify crops from a small robot\'s camera looking at a floor. '
    'Decide what the single object in the middle of the crop is:\n'
    '- can: metal drink can (any color, upright or lying)\n'
    '- bottle: plastic PET bottle (clear or colored, with or without label)\n'
    '- carton: paper milk/juice carton pack\n'
    '- none: floor, cable, furniture, robot parts, hands, or anything else\n'
    'box is the object box in percent of the image size [x0,y0,x1,y1] (integers 0..100); '
    'for none give [40,40,60,60]. conf is 0..100.\n'
    'Answer ONLY with the JSON object.'
    + (' reason is at most 6 words.' if os.environ.get('MAC_VLM_REASON', '0') == '1' else '')
)
# 모델이 내는 답(짧은 꼴): 생성 토큰이 판정 시간 대부분(약 12 tok/s)이라 키를 줄이고 숫자는 정수(퍼센트)로.
#  {"kind":"can","conf":95,"box":[20,20,80,80]} ≈ 25토큰. reason은 MAC_VLM_REASON=1일 때만(+15토큰 안팎).
#  밖으로 돌려주는 값은 그대로: confidence 0~1, bbox 0~1 정규화.
_PCT = {'type': 'integer', 'minimum': 0, 'maximum': 100}
SCHEMA = {
    'type': 'object',
    'properties': {
        'kind': {'type': 'string', 'enum': list(KINDS)},
        'conf': _PCT,
        'box': {'type': 'array', 'items': _PCT, 'minItems': 4, 'maxItems': 4},
    },
    'required': ['kind', 'conf', 'box'],
}
if os.environ.get('MAC_VLM_REASON', '0') == '1':
    SCHEMA['properties']['reason'] = {'type': 'string', 'maxLength': 40}
    SCHEMA['required'].append('reason')
QUESTION = 'What is the object in the middle of this crop?'
EXAMPLE_REASON = {
    'can': 'metal cylinder with drink can top',
    'bottle': 'clear plastic body with screw cap',
    'carton': 'paper box pack with gable top',
    'none': 'no trash object in the middle',
}

_fewshot_cache: list[dict] | None = None
_route: tuple[str, str, float] | None = None     # (base_url, model, 확인 시각)


def _cluster():
    if str(CLUSTER_DIR) not in sys.path:
        sys.path.insert(0, str(CLUSTER_DIR))
    import qwen4
    return qwen4


def user_msg(jpeg_b64: str) -> dict:
    return {'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{jpeg_b64}'}},
        {'type': 'text', 'text': QUESTION}]}


def route(force: bool = False) -> tuple[str, str]:
    """(서버 주소, 로드된 모델). 60 s 캐시. gemma4가 아니면 RuntimeError."""
    global _route
    if not force and _route and time.monotonic() - _route[2] < 60.0:
        return _route[0], _route[1]
    q = _cluster()
    base = URL or q.resolve_base_url('')[1]
    model = q.detect_model(base)
    if MODEL_KEY.lower() not in model.lower():
        _route = None
        raise RuntimeError(f'Mac 서버 모델이 {model or "없음"} (gemma4 아님) → python3 mac_vlm.py --switch')
    _route = (base, model, time.monotonic())
    return base, model


def shrink_jpeg(data: bytes, max_side: int = MAX_SIDE) -> bytes:
    """긴 변을 max_side로 줄인 JPEG. 이미 작거나 디코더가 없으면 원본."""
    if max_side <= 0:
        return data
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or max(img.shape[:2]) <= max_side:
            return data
        f = max_side / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok else data
    except ImportError:
        return data


def b64_file(p: Path) -> str:
    return base64.b64encode(shrink_jpeg(p.read_bytes())).decode()


def clean_bbox(b) -> list[float] | None:
    """[x0,y0,x1,y1] 0~1로 자르고 순서 맞추기. 이상하면 None."""
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b)
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return None
    return [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]


def fewshot_messages() -> list[dict]:
    """퓨샷 대화 쌍(처음 한 번 읽고 캐시). 예시가 없으면 빈 목록(제로샷)."""
    global _fewshot_cache
    if _fewshot_cache is None:
        msgs = []
        for k in KINDS:
            d = FEWSHOT_DIR / k
            files = sorted([*d.glob('*.jpg'), *d.glob('*.jpeg'), *d.glob('*.png')])[:FEWSHOT_PER_KIND] if d.is_dir() else []
            for f in files:
                side = f.with_suffix('.json')
                bb = DEFAULT_SHOT_BBOX if k != 'none' else [0.4, 0.4, 0.6, 0.6]
                if side.is_file():
                    bb = clean_bbox(json.loads(side.read_text()).get('bbox')) or bb
                msgs.append(user_msg(b64_file(f)))
                msgs.append({'role': 'assistant', 'content': json.dumps(
                    {'kind': k, 'conf': 95, 'box': [round(v * 100) for v in bb],
                     **({'reason': EXAMPLE_REASON[k]} if 'reason' in SCHEMA['properties'] else {})})})
        _fewshot_cache = msgs
    return _fewshot_cache


def classify(jpeg_b64: str, timeout: float = TIMEOUT_S) -> dict:
    """사진 한 장 → {'kind','confidence','bbox','reason','ms','model','shots','cached','prompt_n'}. 실패하면 예외."""
    base, model = route()
    shots = fewshot_messages()
    jpeg_b64 = base64.b64encode(shrink_jpeg(base64.b64decode(jpeg_b64))).decode()
    body = json.dumps({
        'model': model,
        'messages': [{'role': 'system', 'content': SYSTEM}, *shots, user_msg(jpeg_b64)],
        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'trash', 'schema': SCHEMA}},
        'temperature': 0.0, 'seed': 7, 'max_tokens': 60, 'stream': False,
        'cache_prompt': True,                                 # 시스템+퓨샷 앞부분 KV 재사용
        'chat_template_kwargs': {'enable_thinking': False},   # gemma4 생각 토큰 끄기(안 끄면 답 전에 토큰을 다 씀)
    }).encode()
    t0 = time.monotonic()
    req = urllib.request.Request(f'{base}/v1/chat/completions', data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode())
    ans = json.loads(raw['choices'][0]['message']['content'])
    kind = ans.get('kind') if ans.get('kind') in KINDS else 'none'
    conf = min(1.0, max(0.0, float(ans.get('conf', 0)) / 100.0))
    box = ans.get('box')
    bbox = clean_bbox([v / 100.0 for v in box]) if kind != 'none' and isinstance(box, list) and len(box) == 4 else None
    tm = raw.get('timings', {})
    return dict(kind=kind, confidence=round(conf, 3), bbox=bbox, reason=str(ans.get('reason', ''))[:80],
                ms=round((time.monotonic() - t0) * 1000, 1), model=os.path.basename(model), shots=len(shots) // 2,
                cached=tm.get('cache_n'), prompt_n=tm.get('prompt_n'),
                prompt_ms=round(tm.get('prompt_ms', 0)), gen_ms=round(tm.get('predicted_ms', 0)), gen_n=tm.get('predicted_n'))


def status() -> dict:
    q = _cluster()
    label, base = (('지정', URL) if URL else q.resolve_base_url(''))
    model = q.detect_model(base)
    return dict(route=label, url=base, model=model, gemma4=MODEL_KEY.lower() in model.lower(),
                vision=q.get_modalities(base) if hasattr(q, 'get_modalities') else None)


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--switch']:
        _cluster().ensure_model_loaded('gemma4', URL)
        args = args[1:]
    print(json.dumps(status(), ensure_ascii=False))
    for a in args:
        print(a, json.dumps(classify(b64_file(Path(a))), ensure_ascii=False))
