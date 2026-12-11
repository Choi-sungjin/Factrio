"""학생 두뇌(Qwen2.5-1.5B + LoRA) 프롬프트·라벨·디코딩. 학습(train_brain.py)과 추론(qwen_planner_worker의 brain 모드)이 같이 쓴다.

Distilling Step-by-Step 두 과제(같은 입력, 과제 접두어만 다름):
  [THINK] → "생각: <교사 thought>\n행동: {do, kinds, bin, place, say}"   — 기본(생각하는 모드)
  [ACT]   → "{do, kinds, bin, place, say}"                                 — 빠른 모드
디코딩: 생각은 탐욕 생성(최대 64토큰, 줄바꿈에서 멈춤), do·kinds·bin·place는 허용 후보의 로그우도로 고르고(형식 오류 없음),
say는 answer/ask일 때만 탐욕 생성한다.
"""
import itertools
import json

import torch

import brain_io as B

KIND_SETS = [list(c) for r in range(4) for c in itertools.combinations(B.KINDS, r)]     # 8가지(빈 목록 포함)
NEED = dict(kinds={'survey', 'sort', 'pick', 'find'}, bin={'place'}, place={'goto'})


def compact(inp):
    return json.dumps(dict(msg=inp['user_message'], world=inp['world'], done=inp['steps_so_far'], conv=inp['recent_conversation']),
                      ensure_ascii=False, separators=(',', ':'))


def messages(inp, task):
    return [{'role': 'system', 'content': B.STUDENT_SYSTEM}, {'role': 'user', 'content': f'[{task}] ' + compact(inp)}]


def prompt_ids(tok, inp, task):
    return tok.apply_chat_template(messages(inp, task), add_generation_prompt=True, tokenize=True, return_dict=False)


def label_text(a, task):
    act = B.action_label(a)
    return f"생각: {a['thought']}\n행동: {act}" if task == 'THINK' else act


_HAN = {}


def han_ids(tok):
    """한자(CJK 통합 한자)가 든 토큰 id — 생각·대답에 중국어가 섞이지 않게 생성에서 막는다."""
    if id(tok) not in _HAN:
        bad = []
        for i in range(len(tok)):
            t = tok.decode([i])
            if any('\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf' for ch in t):
                bad.append(i)
        _HAN[id(tok)] = bad
    return _HAN[id(tok)]


def _gen(tok, model, ids, device, max_new, stop):
    x = torch.tensor([ids], device=device)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                         stop_strings=stop, tokenizer=tok, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                         suppress_tokens=han_ids(tok))
    return out[0, len(ids):].tolist()


class Scorer:
    """공유 프롬프트를 한 번만 계산해 KV 캐시로 두고, 후보마다 이어지는 몇 토큰만 넣어 로그확률 합을 잰다.
    (후보 여럿을 긴 프롬프트와 통째로 묶으면 어휘 전체 로짓이 수 GB가 된다.)"""

    def __init__(self, tok, model, pre_ids, device):
        self.tok, self.model, self.device = tok, model, device
        x = torch.tensor([pre_ids], device=device)
        o = model(input_ids=x, use_cache=True, logits_to_keep=1)
        self.past, self.n0 = o.past_key_values, len(pre_ids)
        self.last = torch.log_softmax(o.logits[0, -1].float(), -1)

    def __call__(self, conts):
        out = []
        for c in conts:
            ids = self.tok(c, add_special_tokens=False)['input_ids']
            lp = float(self.last[ids[0]])
            if len(ids) > 1:
                x = torch.tensor([ids[:-1]], device=self.device)
                o = self.model(input_ids=x, past_key_values=self.past, use_cache=True)
                seg = torch.log_softmax(o.logits[0].float(), -1)
                lp += float(seg.gather(1, torch.tensor(ids[1:], device=self.device)[:, None]).sum())
                self.past.crop(-(len(ids) - 1))  # 방금 넣은 후보 토큰을 캐시에서 빼 공유 프롬프트 길이로 되돌림
            out.append(lp)
        return out


def decide(tok, model, inp, device, think=True, max_thought=64, max_say=90, allowed=None):
    """allowed: 고를 수 있는 do 목록(없으면 전부). 실물 로봇처럼 일부 기술만 있을 때 쓴다."""
    pre = prompt_ids(tok, inp, 'THINK' if think else 'ACT')
    thought = ''
    if think:
        head = pre + tok('생각: ', add_special_tokens=False)['input_ids']
        g = _gen(tok, model, head, device, max_thought, ['\n'])
        thought = tok.decode(g, skip_special_tokens=True).split('\n')[0].strip()
        pre = head + tok(thought, add_special_tokens=False)['input_ids'] + tok('\n행동: ', add_special_tokens=False)['input_ids']
    sc = Scorer(tok, model, pre, device)
    _score = lambda _t, _m, _p, conts, _d: sc(conts)        # noqa: E731
    cands = [d for d in B.DO if not allowed or d in allowed] or list(B.DO)
    s = _score(tok, model, pre, [f'{{"do":"{d}"' for d in cands], device)
    do = cands[max(range(len(cands)), key=lambda k: s[k])]
    scores = dict(do=dict(zip(cands, [round(v, 2) for v in s])))
    head = f'{{"do":"{do}","kinds":'
    kinds = []
    if do in NEED['kinds']:
        cs = [json.dumps(ks, ensure_ascii=False, separators=(',', ':')) for ks in KIND_SETS]
        sk = _score(tok, model, pre, [head + c + ',' for c in cs], device)
        kinds = KIND_SETS[max(range(len(cs)), key=lambda k: sk[k])]
    head += json.dumps(kinds, separators=(',', ':')) + ',"bin":"'
    b = 'auto'
    if do in NEED['bin']:
        sb = _score(tok, model, pre, [head + x + '",' for x in B.BINS], device)
        b = B.BINS[max(range(len(B.BINS)), key=lambda k: sb[k])]
    head += b + '","place":"'
    pl = 'none'
    if do in NEED['place']:
        sp = _score(tok, model, pre, [head + x + '",' for x in B.PLACES], device)
        pl = B.PLACES[max(range(len(B.PLACES)), key=lambda k: sp[k])]
    head += pl + '","say":"'
    say = ''
    if do in ('answer', 'ask'):
        ids = pre + tok(head, add_special_tokens=False)['input_ids']
        g = _gen(tok, model, ids, device, max_say, ['"}'])
        say = tok.decode(g, skip_special_tokens=True)
        say = say.split('"}')[0].replace('\\"', '"').strip()
    return B.norm_action(dict(thought=thought, do=do, kinds=kinds, bin=b, place=pl, say=say)), scores
