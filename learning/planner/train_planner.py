"""학생 계획기 학습: Qwen2.5-1.5B-Instruct + LoRA, Distilling Step-by-Step(판단 + 근거 두 과제).

데이터: 실행 폴더들의 decisions.jsonl에서 plan_call 기록.
  - 교사 실행(planner=gpt, status=ok): 교사 판단·근거를 그대로 라벨로.
  - on-policy 실행(planner=qwen, teacher 필드 있음): 학생이 간 상태에 교사가 붙인 판단·근거를 라벨로.
검증: 회차 단위로 10%를 떼어 판단 일치율(행동·물체·재질이 모두 같은 비율)을 제약 디코딩으로 잰다.
사용: ~/waffle_mpx/.venv-lerobot/bin/python train_planner.py 출력폴더 실행폴더 [실행폴더 ...] [--epochs 3]
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import planner_prompt as PP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out', type=Path)
ap.add_argument('runs', nargs='+', type=Path)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--lam', type=float, default=1.0, help='근거 과제 손실 가중치(0이면 판단만 = 일반 증류)')
ap.add_argument('--r', type=int, default=16)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--accum', type=int, default=4)
ap.add_argument('--val-frac', type=float, default=.1)
ap.add_argument('--max-len', type=int, default=1024)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--prompt', choices=['table', 'arena'], default='table', help='arena = 경기장 크기 변화·누운 물체 프롬프트')
args = ap.parse_args()
if args.out.exists():
    raise SystemExit(f'이미 있음: {args.out}')
random.seed(args.seed)
torch.manual_seed(args.seed)
os.environ.setdefault('HF_HUB_OFFLINE', '1')


def examples():
    out = []
    for run in args.runs:
        for f in sorted(glob.glob(f'{run}/env*-ep*/decisions.jsonl')):
            for line in open(f):
                r = json.loads(line)
                if r.get('kind') != 'plan_call':
                    continue
                if r.get('planner') == 'gpt' and r.get('status') == 'ok' and r.get('decision'):
                    dec = r['decision']
                elif r.get('teacher'):                      # on-policy: 학생 상태에 붙인 교사 라벨
                    dec = r['teacher']
                else:
                    continue
                if dec.get('action') not in PP.ACTIONS:
                    continue
                out.append(dict(inp=r['input'], dec=dec, rationale=(dec.get('rationale') or '').strip(), ep=f))
    return out


data = examples()
eps = sorted({d['ep'] for d in data})
val_eps = {e for e in eps if int(hashlib.md5(e.encode()).hexdigest(), 16) % 1000 < args.val_frac * 1000}
train = [d for d in data if d['ep'] not in val_eps]
val = [d for d in data if d['ep'] in val_eps]
print(f'예시 {len(data)}개(회차 {len(eps)}) → 학습 {len(train)} / 검증 {len(val)}', flush=True)
if not train:
    raise SystemExit('학습 예시가 없습니다')

from peft import LoraConfig, get_peft_model  # noqa: E402

tok, model = PP.load(None, 'cuda')
if args.prompt == 'arena':
    PP.SYSTEM = PP.SYSTEM_ARENA
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=.05, task_type='CAUSAL_LM',
                                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
model.print_trainable_parameters()
eos = tok.eos_token_id


def sample(d, task):
    pre = PP.prompt_ids(tok, d['inp'], task)
    tgt_text = PP.label_text(d['dec']) if task == 'DECISION' else d['rationale']
    tgt = tok(tgt_text, add_special_tokens=False)['input_ids'] + [eos]
    ids = (pre + tgt)[:args.max_len]
    lab = ([-100] * len(pre) + tgt)[:args.max_len]
    return ids, lab, 1. if task == 'DECISION' else args.lam


items = [sample(d, 'DECISION') for d in train]
if args.lam > 0:
    items += [sample(d, 'RATIONALE') for d in train if d['rationale']]


def batches(xs):
    random.shuffle(xs)
    for k in range(0, len(xs), args.batch):
        b = xs[k:k + args.batch]
        L = max(len(x[0]) for x in b)
        ids = torch.full((len(b), L), tok.pad_token_id or eos)
        lab = torch.full((len(b), L), -100)
        att = torch.zeros((len(b), L), dtype=torch.long)
        w = torch.tensor([x[2] for x in b])
        for j, (a, l, _) in enumerate(b):
            ids[j, :len(a)], lab[j, :len(l)], att[j, :len(a)] = torch.tensor(a), torch.tensor(l), 1
        yield ids.cuda(), lab.cuda(), att.cuda(), w.cuda()


def loss_fn(ids, lab, att, w):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]   # bf16
    lab = lab[:, 1:]
    mask = lab != -100
    ce = torch.nn.functional.cross_entropy(logits[mask].float(), lab[mask], reduction='none')   # 라벨 위치만 float로
    idx = mask.nonzero()[:, 0]
    per = torch.zeros(lab.size(0), device=lab.device).index_add_(0, idx, ce) / mask.sum(1).clamp(min=1)
    return (per * w).sum() / w.sum()


def agreement(ds):
    model.eval()
    ok = mat_ok = mat_n = 0
    t0 = time.monotonic()
    with torch.inference_mode():
        for d in ds:
            pred, _ = PP.decide(tok, model, d['inp'], 'cuda')
            t = d['dec']
            same = (pred['action'] == t['action'] and int(pred['item_id']) == int(t.get('item_id') or 0)
                    and (pred['material'] == (t.get('material') if t.get('material') in PP.KINDS else 'none')))
            ok += same
            if t['action'] == 'pick_place':
                mat_n += 1
                mat_ok += pred['material'] == t.get('material')
    model.train()
    return dict(agree=ok / max(1, len(ds)), material=mat_ok / max(1, mat_n), n=len(ds),
                ms=(time.monotonic() - t0) * 1000 / max(1, len(ds)))


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.)
total = math.ceil(len(items) / args.batch / args.accum) * args.epochs
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 20) * .5 * (1 + math.cos(math.pi * min(1., s / max(1, total)))))
args.out.mkdir(parents=True)
if args.prompt == 'arena':
    (args.out / 'prompt_arena').write_text('경기장 프롬프트(크기 변화·누운 물체)\n')
log = []
best = -1
step = 0
model.train()
base_val = agreement(val) if val else None
print('학습 전 검증', base_val, flush=True)
for ep in range(args.epochs):
    run_loss, n = 0., 0
    for k, (ids, lab, att, w) in enumerate(batches(list(items))):
        loss = loss_fn(ids, lab, att, w) / args.accum
        loss.backward()
        run_loss += float(loss) * args.accum
        n += 1
        if (k + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f'epoch {ep} step {step}/{total} loss {run_loss / n:.4f} mem_gb {torch.cuda.max_memory_allocated() / 1e9:.2f}', flush=True)
    v = agreement(val) if val else dict(agree=0.)
    log.append(dict(epoch=ep, train_loss=run_loss / max(1, n), **v))
    print('검증', log[-1], flush=True)
    if v['agree'] >= best:
        best = v['agree']
        model.save_pretrained(args.out / 'adapter')
(args.out / 'train_log.json').write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()}, n_train=len(train),
                                                       n_val=len(val), before=base_val, epochs=log, best_agree=best), indent=2))
print('완료', args.out / 'adapter', '최고 일치율', best, flush=True)
