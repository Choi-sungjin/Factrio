"""학생 계획기(Qwen2.5-1.5B) 프롬프트·라벨 형식·제약 디코딩. 학습(train_planner.py)과 추론(qwen_planner_worker.py)이 같이 쓴다.

Distilling Step-by-Step: 같은 입력에 과제 접두어 두 가지.
  [DECISION] → 판단 라벨 {"action":..,"item_id":..,"material":..}
  [RATIONALE] → 교사 근거(짧은 글)
실행할 때는 [DECISION]만 쓴다.
"""
import json
import os
from pathlib import Path

import torch

from planner_layer import KINDS, TAG, sub_instruction

BASE = 'Qwen/Qwen2.5-1.5B-Instruct'
SYSTEM = ('You are the task planner of a trash-sorting robot. Bins: tag 1 = can, tag 2 = plastic bottle, tag 3 = paper carton. '
          'Size cues: can ~50 mm tall, paper carton ~60 mm (box), plastic bottle ~68 mm. Wrong bin = failure; '
          'look_again costs time. Usually one item of each material.')
SYSTEM_TABLE = SYSTEM
SYSTEM_ARENA = ('You are the task planner of a trash-sorting robot. Bins: tag 1 = can, tag 2 = plastic bottle, tag 3 = paper carton. '
                'Item sizes vary: upright can 105-160 mm tall, plastic bottle 165-235 mm (narrow neck), paper carton 75-120 mm box; '
                'a lying item reports height = thickness, width = length. A lying plastic bottle cannot go into the bin: skip it. '
                'Wrong bin = failure; look_again costs time. Usually one item of each material.')
ACTIONS = ('pick_place', 'look_again', 'retry', 'skip', 'finish')


def set_mode(ckpt):
    """어댑터 폴더(또는 상위)에 prompt_arena 표시가 있으면 경기장 프롬프트를 쓴다."""
    global SYSTEM
    from pathlib import Path as _P
    if ckpt is not None and any((d / 'prompt_arena').exists() for d in (_P(ckpt), _P(ckpt).parent)):
        SYSTEM = SYSTEM_ARENA
    else:
        SYSTEM = SYSTEM_TABLE
    return SYSTEM is SYSTEM_ARENA


def compact(inp):
    """입력을 짧게(토큰 절약): 숫자·후보만 남긴다."""
    items = [dict(id=x['id'], cand=[[c['material'], c['confidence']] for c in x['candidates']], h=x['height_mm'],
                  w=x['width_mm'], shape=x['shape'], look=x['appearance'], slot=x['slot'], close=x['looked_closely'])
             for x in inp['items']]
    return json.dumps(dict(items=items, history=inp['history']), separators=(',', ':'))


def messages(inp, task):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': f'[{task}] ' + compact(inp)}]


def label_text(dec):
    return json.dumps(dict(action=dec['action'], item_id=int(dec.get('item_id') or 0),
                           material=dec.get('material') if dec.get('material') in KINDS else 'none'), separators=(',', ':'))


def prompt_ids(tok, inp, task):
    return tok.apply_chat_template(messages(inp, task), add_generation_prompt=True, tokenize=True, return_dict=False)


def load(ckpt, device):
    set_mode(ckpt)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16 if device == 'cuda' else torch.float32)
    if ckpt is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ckpt)
    model.to(device).eval()
    return tok, model


def _score(tok, model, prefix_ids, conts, device):
    """같은 프롬프트 뒤에 붙는 후보 글들의 로그확률 합."""
    seqs = [prefix_ids + tok(c, add_special_tokens=False)['input_ids'] for c in conts]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, s in enumerate(seqs):
        ids[k, :len(s)] = torch.tensor(s)
        att[k, :len(s)] = 1
    ids, att = ids.to(device), att.to(device)
    logits = model(input_ids=ids, attention_mask=att).logits      # bf16 그대로(전체를 float로 펼치면 수백 MB)
    out = []
    n0 = len(prefix_ids)
    for k, s in enumerate(seqs):
        seg = torch.log_softmax(logits[k, n0 - 1:len(s) - 1].float(), -1)   # 후보 글 위치만
        tgt = torch.tensor(s[n0:], device=device)
        out.append(float(seg.gather(1, tgt[:, None]).sum()))
    return out


def decide(tok, model, inp, device):
    """제약 디코딩: 행동 → 물체 → 재질."""
    pre = prompt_ids(tok, inp, 'DECISION')
    ids = sorted(x['id'] for x in inp['items'])
    last = inp['history'][-1] if inp['history'] else {}
    acts = [a for a in ACTIONS if not (a == 'retry' and last.get('event') != 'pick_failed') and not (a != 'finish' and not ids)]
    s_a = _score(tok, model, pre, [f'{{"action":"{a}"' for a in acts], device)
    act = acts[max(range(len(acts)), key=lambda k: s_a[k])]
    scores = dict(action=dict(zip(acts, [round(x, 2) for x in s_a])))
    if act == 'finish':
        return dict(action='finish', item_id=0, material='none', bin_tag=0, sub_instruction='', rationale=''), scores
    head = f'{{"action":"{act}","item_id":'
    s_i = _score(tok, model, pre, [f'{head}{n},' for n in ids], device)
    n = ids[max(range(len(ids)), key=lambda k: s_i[k])]
    scores['item'] = dict(zip(map(str, ids), [round(x, 2) for x in s_i]))
    if act in ('look_again', 'skip'):
        return dict(action=act, item_id=n, material='none', bin_tag=0, sub_instruction='', rationale=''), scores
    head2 = f'{head}{n},"material":"'
    s_m = _score(tok, model, pre, [f'{head2}{m}"}}' for m in KINDS], device)
    m = KINDS[max(range(len(KINDS)), key=lambda k: s_m[k])]
    scores['material'] = dict(zip(KINDS, [round(x, 2) for x in s_m]))
    slot = next(x['slot'] for x in inp['items'] if x['id'] == n)
    return dict(action=act, item_id=n, material=m, bin_tag=TAG[m], sub_instruction=sub_instruction(m, slot), rationale=''), scores
