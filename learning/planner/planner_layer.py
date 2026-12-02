"""상위 판단(계획기) 층: 인식 결과 글 만들기, 판단 스키마, 규칙 계획기, GPT 교사 클라이언트.

계획기는 결정 지점(시작, 집기·놓기 결과, 다시 보기 결과)마다 한 번 불린다. 팔 동작은 하지 않고 다음 일만 정한다.
  pick_place  : item_id를 집어 bin_tag 수거함에 넣는다(sub_instruction은 팔 정책에 줄 문장)
  look_again  : item_id를 가까이에서 다시 본다(시간이 든다)
  retry       : 방금 실패한 집기를 다시 한다
  skip        : 그 물체를 포기한다
  finish      : 끝낸다

인식(시뮬 대역): 정답 재질·크기·위치에 잡음과 혼동을 넣는다. 물체 일부(약 30%)는 '어려운' 물체라
첫 인식 확신도가 낮고(정답이 1순위가 아닐 수도 있음) 생김새 단서가 가려진다. look_again(약 15 s)을 하면 대부분 확실해지지만
아주 어려운 물체(어려운 것의 15%)는 다시 봐도 1순위가 틀릴 수 있다.
크기 단서(캔 높이 50, 종이팩 60, 페트병 68 mm)는 잡음 σ 3 mm로 남아 있어, 다시 보지 않고도 가려낼 수 있다.
실물에서는 D435 깊이 + 검출기가 이 자리를 맡는다.
"""
import json
import time

import numpy as np

KINDS = ('can', 'bottle', 'carton')
NAME = {'can': 'can', 'bottle': 'plastic bottle', 'carton': 'paper carton'}
TAG = {'can': 1, 'bottle': 2, 'carton': 3}                       # AprilTag ID = 재질
TRUE_SIZE = {'can': (50, 32), 'bottle': (68, 30), 'carton': (60, 30)}   # 높이, 폭(mm)
LOOKS = {'can': 'metallic silver body with a red band', 'bottle': 'transparent light-blue body with a white cap',
         'carton': 'matte white box with a green top band'}
SHAPE = {'can': 'cylinder', 'bottle': 'cylinder', 'carton': 'box'}
CONFUSE = {'can': 'bottle', 'bottle': 'can', 'carton': 'can'}     # 흔히 헷갈리는 짝


def slot_word(y_mm):
    return 'left' if y_mm > 55 else ('middle' if y_mm > -5 else 'right')


def sub_instruction(material, slot, skill='pick'):
    """팔 정책에 줄 문장(위치어 포함). SmolVLA 학습 문장과 같게 만든다."""
    return (f'pick up the {NAME[material]} on the {slot}' if skill == 'pick'
            else f'put the {NAME[material]} in the bin')


class Perception:
    """회차마다 하나. 어려운 물체 여부와 잡음은 회차 난수로 정해 같은 회차 안에서는 일관되게 유지한다."""

    def __init__(self, items, rng, hard_p=.3, sizes=None, lying=None):
        # items: {kind: (x_mm, y_mm)} 차체 기준 물체 위치(정답). sizes: {kind: (높이, 폭)} mm — 물체마다 다른 실제 크기(없으면 TRUE_SIZE)
        self.rng = rng
        order = list(items)
        rng.shuffle(order)                                          # 물체 번호는 재질과 무관하게
        self.items = {n + 1: dict(kind=k, xy=np.asarray(items[k], float), size=(sizes or {}).get(k, TRUE_SIZE[k]),
                                  lying=bool((lying or {}).get(k))) for n, k in enumerate(order)}
        for it in self.items.values():
            it['hard'] = bool(rng.random() < hard_p)
            it['very_hard'] = bool(it['hard'] and rng.random() < .15)   # 다시 봐도 애매
            it['looked'] = False

    def observe_item(self, n, close=False):
        it, rng = self.items[n], self.rng
        k = it['kind']
        if close:
            c = rng.uniform(.35, .6) if it['very_hard'] else rng.uniform(.86, .98)   # 아주 어려운 물체는 다시 봐도 틀릴 수 있다
        else:
            c = rng.uniform(.30, .62) if it['hard'] else rng.uniform(.86, .98)
        other = CONFUSE[k]
        cands = sorted([(k, round(c, 2)), (other, round(max(.01, 1 - c - rng.uniform(0, .05)), 2))],
                       key=lambda t: -t[1])
        sd = 1.5 if close else 3.
        h, w = it['size']
        if it['lying']:                 # 누운 물체: 높이 칸 = 누운 두께, 폭 칸 = 길이
            h, w = w, h
        hidden = it['hard'] and not (close and not it['very_hard'])
        return dict(id=n, candidates=[dict(material=m, confidence=p) for m, p in cands],
                    height_mm=round(h + rng.normal(0, sd)), width_mm=round(w + rng.normal(0, sd)),
                    position_mm=[round(float(it['xy'][0] + rng.normal(0, sd))), round(float(it['xy'][1] + rng.normal(0, sd)))],
                    slot=slot_word(it['xy'][1]),
                    shape='unclear' if hidden else SHAPE[k] + (' lying on its side' if it['lying'] else ' standing upright'),
                    appearance='partly occluded, colours unclear' if hidden else LOOKS[k],
                    looked_closely=close)

    def scene(self, remaining, close_ids=()):
        return [self.observe_item(n, close=n in close_ids) for n in sorted(remaining)]


SCHEMA = {
    'type': 'object',
    'properties': {
        'action': {'type': 'string', 'enum': ['pick_place', 'look_again', 'retry', 'skip', 'finish']},
        'item_id': {'type': 'integer', 'description': 'target item id (0 for finish)'},
        'material': {'type': 'string', 'enum': list(KINDS) + ['none']},
        'bin_tag': {'type': 'integer', 'description': 'AprilTag id of the bin for that material (0 if not placing)'},
        'sub_instruction': {'type': 'string', 'description': 'instruction for the arm policy, e.g. "pick up the can on the left"'},
        'rationale': {'type': 'string', 'description': 'short reasoning, at most 2 sentences'},
    },
    'required': ['action', 'item_id', 'material', 'bin_tag', 'sub_instruction', 'rationale'],
    'additionalProperties': False,
}

SYSTEM = """You are the task planner of a small mobile robot that sorts trash on a table into three bins.
Mission: "Sort the three kinds of trash". Usually the table holds one item of each material (can, plastic bottle,
paper carton). Each bin has an AprilTag: tag 1 = can, tag 2 = plastic bottle, tag 3 = paper carton.
Each turn you get the robot's perception (per item: material candidates with confidence, height/width in mm,
shape and appearance cues, position and slot) and the history of what happened. Choose the next action:
- pick_place: the arm picks item_id and puts it into the bin of its material (give material, bin_tag, and
  sub_instruction exactly like "pick up the <can|plastic bottle|paper carton> on the <left|middle|right>").
- look_again: look at item_id closely (costs about 15 seconds). Use it only when the material is genuinely unclear.
- retry: repeat a pick that just failed. skip: give up an item. finish: when nothing is left.
Size cues are reliable to about +-3 mm: can height ~50 mm, paper carton ~60 mm (box), plastic bottle ~68 mm.
Putting an item in the wrong bin is a failure; unnecessary look_again wastes time.
Keep the rationale short (at most 2 sentences). Answer with the JSON fields only."""


SYSTEM_ARENA = SYSTEM.replace(
    'Size cues are reliable to about +-3 mm: can height ~50 mm, paper carton ~60 mm (box), plastic bottle ~68 mm.',
    'Items vary in size. Standing upright: can 105-160 mm tall and 49-57 mm wide (cylinder), plastic bottle 165-235 mm tall '
    'and 58-68 mm wide with a narrow neck (cylinder), paper carton 75-120 mm tall and 49-57 mm wide (box). An item lying on '
    'its side reports height = its thickness and width = its length. Sizes are reliable to about +-3 mm. A plastic bottle '
    'lying on its side cannot be put into the bin (it is longer than the bin is deep), so skip it; lying cans and cartons are fine.')
assert SYSTEM_ARENA != SYSTEM


def planner_input(instruction, scene, history, holding=None):
    return dict(instruction=instruction, items=scene, history=history[-8:], holding=holding)


def rule_planner(inp):
    """규칙 기준선: 확신도 0.7 미만이면 (한 번) 다시 보고, 아니면 1순위 재질로. 크기 단서는 쓰지 않는다."""
    hist = inp['history']
    last = hist[-1] if hist else {}
    if last.get('event') == 'pick_failed' and last.get('tries', 1) < 2:
        it = next((x for x in inp['items'] if x['id'] == last['item_id']), None)
        if it:
            m = it['candidates'][0]['material']
            return dict(action='retry', item_id=it['id'], material=m, bin_tag=TAG[m],
                        sub_instruction=sub_instruction(m, it['slot']), rationale='rule: retry once')
    for it in sorted(inp['items'], key=lambda x: x['position_mm'][0]):
        top = it['candidates'][0]
        if top['confidence'] < .7 and not it['looked_closely']:
            return dict(action='look_again', item_id=it['id'], material='none', bin_tag=0,
                        sub_instruction='', rationale='rule: low confidence')
        return dict(action='pick_place', item_id=it['id'], material=top['material'], bin_tag=TAG[top['material']],
                    sub_instruction=sub_instruction(top['material'], it['slot']), rationale='rule: top candidate')
    return dict(action='finish', item_id=0, material='none', bin_tag=0, sub_instruction='', rationale='rule: done')


class GptPlanner:
    """GPT(Responses API) 교사 계획기. gpt_policy.Client와 같은 반환 형식(status, action, usage, latency, reasoning_summary)."""

    def __init__(self, model, effort, usage_path, timeout=180., system=None):
        import os
        self.key = os.environ.get('OPENAI_API_KEY')
        if not self.key:
            raise SystemExit('OPENAI_API_KEY 환경 변수가 없습니다.')
        self.model, self.effort, self.usage_path, self.timeout = model, effort, usage_path, timeout
        self.system = system or SYSTEM

    def __call__(self, inp):
        import urllib.error
        import urllib.request
        body = {'model': self.model, 'reasoning': {'effort': self.effort, 'summary': 'auto'}, 'max_output_tokens': 12000,
                'input': [{'role': 'system', 'content': [{'type': 'input_text', 'text': self.system}]},
                          {'role': 'user', 'content': [{'type': 'input_text', 'text': json.dumps(inp)}]}],
                'text': {'format': {'type': 'json_schema', 'name': 'plan_step', 'schema': SCHEMA, 'strict': True}}}
        out = dict(status='error', action=None, usage=None, latency=None, reasoning_summary='')
        t0 = time.monotonic()
        resp = None
        for attempt in range(2):
            req = urllib.request.Request('https://api.openai.com/v1/responses', data=json.dumps(body).encode(), method='POST',
                                         headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.load(r)
                break
            except urllib.error.HTTPError as e:
                out['status'], out['error'] = f'http {e.code}', e.read().decode(errors='replace')[:400]
                if e.code in (429, 500, 502, 503) and attempt == 0:
                    time.sleep(3)
                    continue
                break
            except Exception as e:
                out['status'], out['error'] = 'network', str(e)[:200]
                break
        out['latency'] = time.monotonic() - t0
        if resp:
            u = resp.get('usage') or {}
            out['usage'] = dict(input_tokens=u.get('input_tokens'),
                                cached_input_tokens=(u.get('input_tokens_details') or {}).get('cached_tokens'),
                                output_tokens=u.get('output_tokens'),
                                reasoning_tokens=(u.get('output_tokens_details') or {}).get('reasoning_tokens'))
            out['reasoning_summary'] = '\n'.join(t.get('text', '') for it in resp.get('output', []) if it.get('type') == 'reasoning'
                                                 for t in it.get('summary', []) if t.get('text'))
            text = ''.join(c.get('text', '') for it in resp.get('output', []) if it.get('type') == 'message'
                           for c in it.get('content', []) if c.get('type') == 'output_text')
            try:
                out['action'] = json.loads(text)
                out['status'] = 'ok'
            except json.JSONDecodeError:
                out['status'], out['error'] = 'schema_error', text[:200]
        with open(self.usage_path, 'a') as f:
            f.write(json.dumps(dict(t=time.time(), model=self.model, effort=self.effort, input=inp,
                                    **{k: v for k, v in out.items()})) + '\n')
        return out
