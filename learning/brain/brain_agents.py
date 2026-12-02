"""생각하는 로봇 두뇌 — 턴 하나를 정하는 해석기들. 입력·출력 형식은 brain_io.

- GptAgent: OpenAI Responses API(교사·VLM). 키는 환경 변수 OPENAI_API_KEY로만 읽고 기록하지 않는다. 비용은 공용 장부에 쌓고 상한에서 멈춘다.
- RuleAgent: 한국어 낱말 규칙(robot_brain.rule_plan)을 턴 방식으로 감쌈. 무료·즉시, 대체용.
- QwenAgent: 증류한 Qwen2.5-1.5B 학생(qwen_planner_worker의 brain 모드).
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

import brain_io as B

URL = 'https://api.openai.com/v1/responses'
PRICES = {'gpt-6.2-sol': (2.00, .10, 10.00), 'gpt-6.2-astra': (8.00, .40, 40.00)}   # 입력, 캐시 입력, 출력 (USD/100만 토큰)
LEDGER = Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill/api_ledger.json'
LEDGER_KEY = 'brain:gpt-6.2-sol@standard/medium'


class BudgetExceeded(Exception):
    pass


class Ledger:
    """증류 비용 장부(파일 하나, 키별 누적). 프로세스 안에서는 잠금으로, 저장은 add 때마다 한다."""

    def __init__(self, key=LEDGER_KEY, budget=29.51, path=LEDGER, run=None):
        self.key, self.budget, self.path, self.run = key, budget, Path(path), run or f'run-{int(time.time())}'
        self.lock = threading.Lock()
        L = json.loads(self.path.read_text()) if self.path.exists() else {}
        e = L.get(key, {})
        self.base = float(e.get('spent_usd', 0.))
        self.session = 0.

    @property
    def spent(self):
        return self.base + self.session

    def check(self):
        if self.spent >= self.budget:
            raise BudgetExceeded(f'{self.key} {self.spent:.2f}/{self.budget:.2f}')

    def add(self, usd):
        with self.lock:
            self.session += usd
            L = json.loads(self.path.read_text()) if self.path.exists() else {}
            e = L.setdefault(self.key, dict(spent_usd=0., budget_usd=self.budget, runs={}))
            e['spent_usd'] = round(self.base + self.session, 6)
            e['budget_usd'] = self.budget
            e['runs'][self.run] = round(self.session, 6)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(L, indent=2))
            tmp.replace(self.path)


def _jpeg(rgb, size=(512, 384)):
    from PIL import Image
    img = Image.fromarray(rgb).convert('RGB').resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


class GptAgent:
    def __init__(self, model='gpt-6.2-sol', effort='medium', ledger=None, usage_path=None, timeout=90., system=B.TEACHER_SYSTEM):
        self.key = os.environ.get('OPENAI_API_KEY')
        if not self.key:
            raise RuntimeError('OPENAI_API_KEY 환경 변수가 없습니다')
        self.model, self.effort, self.ledger, self.usage_path, self.timeout, self.system = model, effort, ledger, usage_path, timeout, system
        self.lock = threading.Lock()
        self.label = f'{model}({effort})'

    def raw(self, system, text, images=(), schema=B.ACTION_SCHEMA, name='robot_turn', effort=None, max_tokens=4000):
        if self.ledger:
            self.ledger.check()
        content = [{'type': 'input_text', 'text': text}]
        for im in images or ():
            if im is not None:
                content.append({'type': 'input_image', 'image_url': _jpeg(im), 'detail': 'low'})
        body = {'model': self.model, 'reasoning': {'effort': effort or self.effort}, 'max_output_tokens': max_tokens,
                'input': [{'role': 'system', 'content': [{'type': 'input_text', 'text': system}]},
                          {'role': 'user', 'content': content}],
                'text': {'format': {'type': 'json_schema', 'name': name, 'schema': schema, 'strict': True}}}
        rec = dict(t=time.time(), model=self.model, effort=effort or self.effort, call=name, status='error')
        t0 = time.monotonic()
        resp = None
        for attempt in range(3):
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST', headers={
                'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.load(r)
                break
            except urllib.error.HTTPError as e:
                rec.update(status=f'http {e.code}', error=e.read().decode(errors='replace')[:300])
                if e.code in (429, 500, 502, 503) and attempt < 2:
                    time.sleep(3 * (attempt + 1))
                    continue
                break
            except Exception as e:
                rec.update(status='network', error=str(e)[:200])
                if attempt < 2:
                    time.sleep(3)
                    continue
                break
        rec['latency_s'] = round(time.monotonic() - t0, 2)
        out = None
        if resp:
            u = resp.get('usage') or {}
            cached = (u.get('input_tokens_details') or {}).get('cached_tokens') or 0
            p_in, p_c, p_out = PRICES.get(self.model, PRICES['gpt-6.2-sol'])
            cost = ((u.get('input_tokens', 0) - cached) * p_in + cached * p_c + u.get('output_tokens', 0) * p_out) / 1e6
            rec.update(input_tokens=u.get('input_tokens'), cached_tokens=cached, output_tokens=u.get('output_tokens'),
                       reasoning_tokens=(u.get('output_tokens_details') or {}).get('reasoning_tokens'), cost_usd=round(cost, 6))
            if self.ledger:
                self.ledger.add(cost)
            txt = ''.join(c.get('text', '') for item in resp.get('output', []) if item.get('type') == 'message'
                          for c in item.get('content', []) if c.get('type') == 'output_text')
            try:
                out = json.loads(txt)
                rec['status'] = 'ok'
            except json.JSONDecodeError:
                rec.update(status='schema_error', error=txt[:200])
        if self.usage_path:
            with self.lock, open(self.usage_path, 'a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return out, rec

    def __call__(self, inp, images=()):
        out, rec = self.raw(self.system, B.dumps(inp), images)
        if out is None:
            raise RuntimeError(f"GPT 실패: {rec.get('status')} {rec.get('error', '')[:120]}")
        return B.norm_action(out), dict(by=self.label, latency_s=rec['latency_s'], cost_usd=rec.get('cost_usd'))


class RuleAgent:
    """규칙 해석(robot_brain.rule_plan)을 턴 방식으로: 첫 턴에 기술 목록을 정하고 하나씩 낸 뒤 answer."""

    def __init__(self):
        self.msg, self.queue, self.answer_after = None, [], False
        self.label = '규칙'

    def __call__(self, inp, images=()):
        import robot_brain as RB
        msg, w, done = inp['user_message'], inp['world'], inp['steps_so_far']
        if not done or msg != self.msg:
            p = RB.rule_plan(msg, w)
            self.msg, self.answer_after = msg, p['answer_after']
            self.queue = [s for s in p['steps'] if s['skill'] != 'stop']
            if not self.queue and not p['answer_after']:
                return B.norm_action(dict(thought='규칙: 바로 답함', do='answer', say=p['reply'])), dict(by=self.label)
            if p['steps'] and p['steps'][0]['skill'] == 'stop':
                return B.norm_action(dict(thought='규칙: 멈출 일이 없음', do='answer', say='지금은 하고 있는 일이 없어요.')), dict(by=self.label)
        if done and not done[-1]['result']['ok'] and done[-1]['result'].get('reason') not in (None, 'not_target'):
            self.queue = []
        if self.queue:
            s = self.queue.pop(0)
            return B.norm_action(dict(thought='규칙: 다음 기술', do=s['skill'], kinds=s['kinds'], bin=s['bin'], place=s['place'])), dict(by=self.label)
        if self.answer_after:
            say = RB.rule_answer(msg, w, [])
        else:
            say = ' '.join(d['result']['summary'] for d in done[-2:]) or '했어요.'
        return B.norm_action(dict(thought='규칙: 끝', do='answer', say=say)), dict(by=self.label)


class QwenAgent:
    """학생: qwen_planner_worker(LeRobot 가상환경)에 mode=brain으로 묻는다. think=False면 빠른 모드(생각 없이 행동만)."""

    def __init__(self, client, think=True):
        self.client, self.think = client, think
        self.label = 'Qwen2.5-1.5B 학생' + ('(생각)' if think else '(빠름)')

    def __call__(self, inp, images=()):
        out = self.client.brain(inp, think=self.think)
        return B.norm_action(out['action']), dict(by=self.label, latency_s=round(out['latency'], 2))
