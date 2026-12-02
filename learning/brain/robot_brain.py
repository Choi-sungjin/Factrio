"""경기장 로봇의 대화·명령 해석기.

사용자 한국어 메시지 + 로봇이 아는 상태(world) + 로봇 카메라 사진(손목 D435, 차체 Pi) →
  { reply: 지금 할 말, steps: [기술...], answer_after: 기술을 마친 뒤 질문에 답해야 하는지 }
기술을 실제로 움직이는 쪽은 arena_chat.py다. 해석기는 바퀴·팔을 직접 움직이지 않는다.

해석기 종류
- gpt: OpenAI Responses API(VLM, 사진을 같이 봄). 키는 환경 변수 OPENAI_API_KEY로만 읽고 기록하지 않는다.
       사용량은 usage 파일에 남기고, 세션 예산을 넘으면 규칙 해석기로 바꾼다.
- rule: 한국어 낱말 규칙(무료, 즉시). API가 실패해도 이것으로 이어 간다.
"""
import base64
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from PIL import Image

URL = 'https://api.openai.com/v1/responses'
KINDS = ['can', 'bottle', 'carton']
KIND_KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
SKILLS = ['patrol', 'survey', 'look_around', 'sort', 'pick', 'place', 'find', 'goto', 'reset', 'stop']
BINS = ['auto', 'can', 'bottle', 'carton', 'floor']
PLACES = ['none', 'start', 'center', 'bin_can', 'bin_bottle', 'bin_carton']
# USD / 100만 토큰 (api_prices.yaml과 같은 값)
PRICES = {'gpt-6.2-sol': (2.00, .10, 10.00), 'gpt-6.2-astra': (8.00, .40, 40.00)}

STEP = {
    'type': 'object',
    'properties': {
        'skill': {'type': 'string', 'enum': SKILLS},
        'kinds': {'type': 'array', 'items': {'type': 'string', 'enum': KINDS}},
        'bin': {'type': 'string', 'enum': BINS},
        'place': {'type': 'string', 'enum': PLACES},
    },
    'required': ['skill', 'kinds', 'bin', 'place'],
    'additionalProperties': False,
}
PLAN_SCHEMA = {
    'type': 'object',
    'properties': {
        'reply': {'type': 'string', 'description': '지금 사용자에게 할 말(한국어 존댓말, 1~2문장)'},
        'steps': {'type': 'array', 'items': STEP, 'maxItems': 6},
        'answer_after': {'type': 'boolean'},
    },
    'required': ['reply', 'steps', 'answer_after'],
    'additionalProperties': False,
}
ANSWER_SCHEMA = {
    'type': 'object',
    'properties': {'reply': {'type': 'string'}},
    'required': ['reply'],
    'additionalProperties': False,
}

SYSTEM_PLAN = """너는 Isaac Sim 경기장 안에 있는 작은 이동 로봇(TurtleBot3 Waffle + OpenMANIPULATOR-X 팔, 손목 D435 카메라, 차체 앞 Pi 카메라)의 대화·명령 해석기다.
사용자가 한국어로 말하면 로봇이 할 기술 순서(steps)와 지금 사용자에게 할 말(reply)을 정한다. 사진 두 장은 로봇의 손목 카메라와 차체 Pi 카메라가 지금 보는 장면이다.

경기장: 가로 1.86 m × 세로 2.20 m 미로형 공간. 북쪽 벽 앞에 수거함 3개(태그 30 = 캔, 31 = 페트병, 32 = 종이팩). 바닥에 쓰레기(보통 캔·페트병·종이팩 하나씩)와 종이 상자 장애물이 있다.
로봇은 직접 본 것만 안다(world.known_items). world.explored_all=false면 아직 둘러보지 않은 곳이 남아 있다.

기술:
- patrol: 경기장 관측 지점을 한 바퀴 돌며 살피고 시작 위치로 돌아온다. 본 쓰레기와 장애물을 기록한다.
- survey: 아직 못 찾은 쓰레기를 찾을 때까지 둘러보고 관측 지점을 돈다. kinds가 있으면 그 종류만 찾으면 멈춘다.
- look_around: 제자리에서 한 바퀴 돌며 본다.
- sort: kinds의 쓰레기를 집어 재질에 맞는 수거함에 넣는다. kinds가 비면 전부. 못 찾은 종류는 알아서 먼저 찾는다. 재질 판단과 순서는 로봇의 계획기가 정한다.
- pick: kinds의 첫 종류 하나를 집어 들고 있는다.
- place: 들고 있는 것을 bin에 넣는다(auto = 재질에 맞는 수거함, can/bottle/carton = 그 수거함, floor = 앞 바닥에 내려놓기).
- find: kinds의 첫 종류 앞으로 가서 카메라로 보여 준다.
- goto: place로 간다(start = 시작 위치, center = 경기장 가운데, bin_can/bin_bottle/bin_carton = 그 수거함 앞).
- reset: 쓰레기와 상자를 새로 무작위 배치하고 로봇을 시작 위치로 옮긴다. 이전 기록은 지운다.
- stop: 하던 일을 멈춘다.

규칙:
- "분리수거해줘" = sort(kinds 비움). "페트병만 분리수거해줘", "페트병 분리수거해줘" = sort(kinds=[bottle]). 캔/깡통 = can, 페트병/플라스틱병/생수병 = bottle, 종이팩/우유팩 = carton.
- 질문만 하고 행동이 필요 없으면 steps를 비우고 reply로 바로 답한다. world에 이미 있는 정보로 답할 수 있으면 그렇게 한다.
- 답이 탐색 결과에 달린 질문이면(예: "분리수거할 대상들이 무엇이 있어?"인데 explored_all=false) survey를 넣고 answer_after=true로 하고, reply는 "둘러보고 알려 드릴게요"처럼 짧게 한다.
- 순찰 요청은 patrol 하나. 순찰 결과 보고가 필요하면 answer_after=true.
- 여러 일을 시키면 순서대로 steps에 넣는다(최대 6개). 필요 없는 기술은 넣지 않는다.
- 쓰지 않는 필드는 kinds=[], bin="auto", place="none".
- 경기장에서 할 수 없는 일은 steps를 비우고 정중히 이유를 말한다.
- reply는 존댓말로 짧게(1~2문장). 기술 이름(patrol 등)을 사용자에게 말하지 않는다."""

SYSTEM_ANSWER = """너는 Isaac Sim 경기장 로봇이다. 사용자의 질문, 로봇이 방금 한 일(results), 지금 아는 상태(world), 로봇 카메라 사진 두 장(손목 D435, 차체 Pi)을 보고 한국어 존댓말 2~4문장으로 답한다.
- 위치는 경기장 구역(예: "경기장 북동쪽 구역", 북쪽 = 수거함이 있는 벽 쪽)과 로봇에서의 거리로 말한다. 구역 이름은 로봇 기준 방향이 아니다. 수거함은 태그 번호와 함께.
- 직접 보지 못한 것은 있다고 말하지 않는다. 실패나 못 찾은 것은 솔직히 말한다.
- 기술 이름이나 JSON 필드 이름을 쓰지 않는다."""


def _jpeg(rgb, size=(512, 384)):
    img = Image.fromarray(rgb).convert('RGB').resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def _norm_step(s):
    return dict(skill=s.get('skill'), kinds=[k for k in s.get('kinds', []) if k in KINDS],
                bin=s.get('bin') if s.get('bin') in BINS else 'auto', place=s.get('place') if s.get('place') in PLACES else 'none')


# ------------------------------------------------------------------ 규칙 해석기
KIND_WORDS = {'can': ('캔', '깡통', '알루미늄'), 'bottle': ('페트', '플라스틱', '생수', '병'), 'carton': ('종이팩', '우유팩', '팩', '종이')}


def kinds_in(text):
    t = text.replace(' ', '')
    found = []
    for k, words in KIND_WORDS.items():
        for w in words:
            i = t.find(w)
            if i >= 0 and not (k == 'carton' and w == '종이' and '상자' in t[i:i + 6]):
                found.append((i, k))
                break
    return [k for _, k in sorted(found)]


def is_stop(text):
    t = text.replace(' ', '').lower()
    return any(w in t for w in ('멈춰', '멈추', '정지', '그만', '스톱', '취소', 'stop'))


def is_status(text):
    t = text.replace(' ', '')
    return any(w in t for w in ('뭐해', '뭐하', '상태', '진행', '어디야', '얼마나', '몇개남'))


def eul(word):
    """받침에 맞는 목적격 조사(을/를)."""
    c = word[-1]
    return word + ('을' if '가' <= c <= '힣' and (ord(c) - 0xAC00) % 28 else '를')


def ro(word):
    """받침에 맞는 방향 조사(로/으로, ㄹ 받침은 로)."""
    c = word[-1]
    j = (ord(c) - 0xAC00) % 28 if '가' <= c <= '힣' else 0
    return word + ('으로' if j and j != 8 else '로')


def step(skill, kinds=(), bin='auto', place='none'):
    return dict(skill=skill, kinds=list(kinds), bin=bin, place=place)


def rule_plan(text, world):
    t = text.replace(' ', '')
    ks = kinds_in(text)
    known = {i['kind'] for i in world.get('known_items', [])}
    holding = (world.get('robot') or {}).get('holding')
    ask = t.endswith('?') or any(w in t for w in ('뭐가', '무엇', '뭐있', '무슨', '어떤', '몇개', '몇', '어디', '있니', '알려'))
    if is_stop(text):
        return dict(reply='멈출게요.', steps=[step('stop')], answer_after=False)
    if any(w in t for w in ('다시배치', '새로배치', '재배치', '섞어', '리셋', '새판')):
        return dict(reply='쓰레기와 상자를 새로 배치할게요.', steps=[step('reset')], answer_after=False)
    if '순찰' in t or '한바퀴돌' in t or '돌아다녀' in t:
        return dict(reply='경기장을 한 바퀴 순찰할게요.', steps=[step('patrol')], answer_after=True)
    if ask and not t.rstrip('?').endswith(('해줘', '해', '줘', '해라', '하자')):
        if ks and any(w in t for w in ('어디', '보여', '찾아')):
            steps = [] if ks[0] in known else [step('survey', ks[:1])]
            return dict(reply='알려 드릴게요.' if not steps else f'{eul(KIND_KO[ks[0]])} 찾아보고 알려 드릴게요.', steps=steps, answer_after=True)
        if is_status(text):
            return dict(reply='지금 상태를 알려 드릴게요.', steps=[], answer_after=True)
        steps = [] if world.get('explored_all') else [step('survey')]
        return dict(reply='둘러보고 알려 드릴게요.' if steps else '알려 드릴게요.', steps=steps, answer_after=True)
    if any(w in t for w in ('분리수거', '분리해', '치워', '정리해', '버려', '수거해')):
        steps = []
        if holding and (not ks or holding in ks):
            steps.append(step('place'))
        steps.append(step('sort', ks))
        what = '·'.join(KIND_KO[k] for k in ks)
        return dict(reply=f'{eul(what)} 분리수거할게요.' if ks else '쓰레기를 모두 찾아서 분리수거할게요.', steps=steps, answer_after=False)
    if any(w in t for w in ('내려놔', '내려놓', '놓아', '바닥에')) and holding:
        return dict(reply='들고 있는 것을 앞에 내려놓을게요.', steps=[step('place', bin='floor')], answer_after=False)
    if '넣어' in t and holding:
        b = ks[0] if ks else 'auto'
        return dict(reply='들고 있는 것을 수거함에 넣을게요.', steps=[step('place', bin=b)], answer_after=False)
    if any(w in t for w in ('집어', '들어', '잡아')):
        if not ks:
            return dict(reply='무엇을 집을까요? 캔, 페트병, 종이팩 중에서 말씀해 주세요.', steps=[], answer_after=False)
        return dict(reply=f'{eul(KIND_KO[ks[0]])} 집을게요.', steps=[step('pick', ks[:1])], answer_after=False)
    if any(w in t for w in ('돌아가', '원위치', '시작위치', '처음위치', '복귀')):
        return dict(reply='시작 위치로 돌아갈게요.', steps=[step('goto', place='start')], answer_after=False)
    if '수거함' in t and any(w in t for w in ('가', '이동')):
        k = ks[0] if ks else 'can'
        return dict(reply=f'{KIND_KO[k]} 수거함 앞으로 갈게요.', steps=[step('goto', place=f'bin_{k}')], answer_after=False)
    if any(w in t for w in ('가운데', '중앙')):
        return dict(reply='경기장 가운데로 갈게요.', steps=[step('goto', place='center')], answer_after=False)
    if any(w in t for w in ('둘러', '주변')):
        return dict(reply='제자리에서 둘러볼게요.', steps=[step('look_around')], answer_after=True)
    if ks and any(w in t for w in ('찾아', '보여', '어디')):
        return dict(reply=f'{eul(KIND_KO[ks[0]])} 찾아서 보여 드릴게요.', steps=[step('find', ks[:1])], answer_after=False)
    if is_status(text):
        return dict(reply='지금 상태를 알려 드릴게요.', steps=[], answer_after=True)
    if ask:
        steps = [] if world.get('explored_all') else [step('survey')]
        return dict(reply='둘러보고 알려 드릴게요.' if steps else '알려 드릴게요.', steps=steps, answer_after=True)
    return dict(reply='잘 이해하지 못했어요. 예: "맵을 순찰해줘", "분리수거할 대상들이 무엇이 있어?", "분리수거해줘", "페트병만 분리수거해줘", "캔 집어줘", "시작 위치로 돌아가".',
                steps=[], answer_after=False)


def rule_answer(question, world, results):
    lines = []
    items = world.get('known_items', [])
    ks = kinds_in(question)
    if ks:
        items = [i for i in items if i['kind'] in ks] or items
    if items:
        desc = ', '.join(f"{i['kind_ko']}({i['where']})" for i in items)
        lines.append(f'지금 아는 쓰레기: {desc}.')
    else:
        lines.append('아직 찾은 쓰레기가 없어요.')
    if not world.get('explored_all'):
        lines.append('아직 둘러보지 않은 곳이 남아 있어요.')
    r = world.get('robot', {})
    lines.append(f"로봇은 {r.get('area', '?')}에 있고" + (f" {eul(KIND_KO.get(r.get('holding'), r.get('holding')))} 들고 있어요." if r.get('holding') else ' 손은 비어 있어요.'))
    return ' '.join(lines)


# ------------------------------------------------------------------ 해석기
class Brain:
    """gpt 또는 rule. gpt가 실패하거나 예산을 넘으면 그 메시지는 규칙으로 처리한다."""

    def __init__(self, kind='gpt', model='gpt-6.2-sol', effort='low', usage_path=None, budget=3.0, timeout=60.):
        self.kind, self.model, self.effort = kind, model, effort
        self.usage_path, self.budget, self.timeout = usage_path, budget, timeout
        self.key = os.environ.get('OPENAI_API_KEY') if kind == 'gpt' else None
        if kind == 'gpt' and not self.key:
            self.kind = 'rule'
            self.note = 'OPENAI_API_KEY가 없어 규칙 해석기로 시작합니다.'
        else:
            self.note = ''
        self.spent = 0.
        self.lock = threading.Lock()

    @property
    def label(self):
        return f'{self.model}({self.effort})' if self.kind == 'gpt' else '규칙'

    def _call(self, system, text, images, schema, name):
        content = [{'type': 'input_text', 'text': text}]
        for im in images:
            if im is not None:
                content.append({'type': 'input_image', 'image_url': _jpeg(im), 'detail': 'low'})
        body = {'model': self.model, 'reasoning': {'effort': self.effort}, 'max_output_tokens': 3000,
                'input': [{'role': 'system', 'content': [{'type': 'input_text', 'text': system}]},
                          {'role': 'user', 'content': content}],
                'text': {'format': {'type': 'json_schema', 'name': name, 'schema': schema, 'strict': True}}}
        t0 = time.monotonic()
        rec = dict(t=time.time(), model=self.model, effort=self.effort, call=name, status='error')
        resp = None
        for attempt in range(2):
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST', headers={
                'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.load(r)
                break
            except urllib.error.HTTPError as e:
                rec.update(status=f'http {e.code}', error=e.read().decode(errors='replace')[:300])
                if e.code in (429, 500, 502, 503) and attempt == 0:
                    time.sleep(2)
                    continue
                break
            except Exception as e:
                rec.update(status='network', error=str(e)[:200])
                break
        rec['latency_s'] = round(time.monotonic() - t0, 2)
        out = None
        if resp:
            u = resp.get('usage') or {}
            cached = (u.get('input_tokens_details') or {}).get('cached_tokens') or 0
            p_in, p_cached, p_out = PRICES.get(self.model, PRICES['gpt-6.2-sol'])
            cost = ((u.get('input_tokens', 0) - cached) * p_in + cached * p_cached + u.get('output_tokens', 0) * p_out) / 1e6
            rec.update(input_tokens=u.get('input_tokens'), cached_tokens=cached, output_tokens=u.get('output_tokens'),
                       reasoning_tokens=(u.get('output_tokens_details') or {}).get('reasoning_tokens'), cost_usd=round(cost, 5))
            with self.lock:
                self.spent += cost
            text_out = ''.join(c.get('text', '') for item in resp.get('output', []) if item.get('type') == 'message'
                               for c in item.get('content', []) if c.get('type') == 'output_text')
            try:
                out = json.loads(text_out)
                rec['status'] = 'ok'
                rec['output'] = out
            except json.JSONDecodeError:
                rec.update(status='schema_error', error=text_out[:200])
        rec['spent_usd'] = round(self.spent, 4)
        if self.usage_path:
            with self.lock, open(self.usage_path, 'a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return out, rec

    def _ctx(self, message, world, history):
        return json.dumps(dict(user_message=message, world=world, recent_conversation=history[-6:]), ensure_ascii=False)

    def plan(self, message, world, images, history):
        """→ (plan dict, 정보 dict)"""
        if self.kind == 'gpt' and self.spent < self.budget:
            out, rec = self._call(SYSTEM_PLAN, self._ctx(message, world, history), images, PLAN_SCHEMA, 'robot_plan')
            if out is not None:
                out['steps'] = [_norm_step(s) for s in out.get('steps', [])]
                return out, dict(by=self.label, latency_s=rec['latency_s'], cost_usd=rec.get('cost_usd'))
            info = dict(by='규칙(대체)', fallback=rec.get('status'))
        elif self.kind == 'gpt':
            info = dict(by='규칙(예산 초과)')
        else:
            info = dict(by='규칙')
        return rule_plan(message, world), info

    def answer(self, question, world, images, results, history):
        if self.kind == 'gpt' and self.spent < self.budget:
            text = json.dumps(dict(question=question, results=results, world=world, recent_conversation=history[-6:]), ensure_ascii=False)
            out, rec = self._call(SYSTEM_ANSWER, text, images, ANSWER_SCHEMA, 'robot_answer')
            if out and out.get('reply'):
                return out['reply'], dict(by=self.label, latency_s=rec['latency_s'], cost_usd=rec.get('cost_usd'))
        return rule_answer(question, world, results), dict(by='규칙')


if __name__ == '__main__':   # 규칙 해석기 점검
    w = dict(known_items=[], explored_all=False, robot=dict(area='남서쪽', holding=None))
    for m in ['맵을 순찰해줘', '분리수거할 대상들이 무엇이 있어?', '분리수거해줘', '페트병분리수거해줘', '페트병만 분리수거해줘',
              '캔이랑 종이팩만 치워줘', '멈춰', '캔 집어줘', '페트병 어디 있어?', '시작 위치로 돌아가', '종이 수거함 앞으로 가',
              '다시 배치해줘', '주변 둘러봐', '지금 뭐해?', '종이 상자는 몇 개야?', '안녕']:
        p = rule_plan(m, w)
        print(f'{m:22s} → {[(s["skill"], s["kinds"], s["bin"], s["place"]) for s in p["steps"]]} 답변후={p["answer_after"]} | {p["reply"]}')
