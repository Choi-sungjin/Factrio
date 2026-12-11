"""학생 두뇌 학습: Qwen2.5-1.5B-Instruct + LoRA, Distilling Step-by-Step 두 과제([THINK] 생각+행동, [ACT] 행동만).

데이터: chat_sim 실행 폴더들의 episodes.jsonl.
  - 교사 실행(agent=gpt): 판정 통과(ok) 회차의 모든 턴을 라벨로(거절 표본 추출).
  - on-policy 실행(teacher 필드 있음): 학생이 간 상태에 교사가 붙인 행동을 라벨로(회차 성공과 무관).
  - 자세(pose) 필드가 없는 예전 회차는 모든 물체가 서 있던 시뮬이라 '서 있음'을 채운다.
검증: 회차 단위로 5%를 떼어 첫 행동 일치율(do·kinds·bin·place가 모두 같음)을 ACT 디코딩으로 잰다(빠름). 끝에 THINK도 일부 잰다.
사용: ~/waffle_mpx/.venv-lerobot/bin/python train_brain.py 출력폴더 실행폴더 [실행폴더 ...] [--epochs 2]
"""
import argparse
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
_REPO = Path(__file__).resolve().parents[2]          # 저장소 루트(Factrio): 다른 폴더의 모듈을 찾게 한다
for _d in ('learning/planner', 'learning/brain', 'sim/trash_compare', 'sim/arena_chat'):
    if (_REPO / _d).is_dir() and str(_REPO / _d) not in sys.path:
        sys.path.append(str(_REPO / _d))
import brain_io as B  # noqa: E402
import brain_prompt as BP  # noqa: E402
import chat_sim as CS  # noqa: E402
import planner_prompt as PP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out', type=Path)
ap.add_argument('runs', nargs='+', help='교사·on-policy 묶음 폴더. 폴더:비율(예: runs/teacher-sol-1800:0.4)이면 학습 회차를 그 비율만 씀(검증 회차는 그대로)')
ap.add_argument('--init', type=Path, default=None, help='이 LoRA 어댑터에서 이어 학습(없으면 기반 모델에서 새로)')
ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--r', type=int, default=16)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--accum', type=int, default=4)
ap.add_argument('--val-frac', type=float, default=.05)
ap.add_argument('--max-len', type=int, default=2048)
ap.add_argument('--think-weight', type=float, default=1.)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
if args.out.exists():
    raise SystemExit(f'이미 있음: {args.out}')
random.seed(args.seed)
torch.manual_seed(args.seed)
os.environ.setdefault('HF_HUB_OFFLINE', '1')


def fix_pose(inp):
    for it in inp['world'].get('known_items', []):
        if it.get('state') == '바닥' and 'pose' not in it:
            it['pose'] = '서 있음'
    return inp


def run_frac(r):
    head, _, tail = r.rpartition(':')
    try:
        return Path(head), float(tail)
    except ValueError:
        return Path(r), 1.


def is_val(ep):
    return int(hashlib.md5(ep.encode()).hexdigest(), 16) % 1000 < args.val_frac * 1000


def examples():
    out = []
    for r in args.runs:
        run, frac = run_frac(r)
        for line in open(run / 'episodes.jsonl'):
            e = json.loads(line)
            if 'turns' not in e:
                continue
            ep = f"{run.name}/{e['seed']}"
            if frac < 1 and not is_val(ep) and int(hashlib.md5(('keep' + ep).encode()).hexdigest(), 16) % 1000 >= frac * 1000:
                continue
            for t in e['turns']:
                if t.get('teacher'):
                    lab = t['teacher']
                elif (e.get('ok') or CS.recheck(e)) and t['info'].get('by', '').startswith('gpt'):
                    lab = t['action']
                else:
                    continue
                out.append(dict(inp=fix_pose(t['input']), a=B.norm_action(lab), ep=ep, cat=e['category']))
    return out


data = examples()
eps = sorted({d['ep'] for d in data})
val_eps = {e for e in eps if is_val(e)}
train = [d for d in data if d['ep'] not in val_eps]
val = [d for d in data if d['ep'] in val_eps]
print(f'턴 {len(data)}개(회차 {len(eps)}) → 학습 {len(train)} / 검증 {len(val)}', flush=True)

from peft import LoraConfig, get_peft_model  # noqa: E402

tok, model = PP.load(None, 'cuda')
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
if args.init:
    from peft import PeftModel  # noqa: E402
    model = PeftModel.from_pretrained(model, str(args.init), is_trainable=True)
    print('이어 학습:', args.init, flush=True)
else:
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=.05, task_type='CAUSAL_LM',
                                             target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
model.print_trainable_parameters()
eos = tok.eos_token_id


def sample(d, task):
    pre = BP.prompt_ids(tok, d['inp'], task)
    tgt = tok(BP.label_text(d['a'], task), add_special_tokens=False)['input_ids'] + [eos]
    ids = (pre + tgt)[-args.max_len:]
    lab = ([-100] * len(pre) + tgt)[-args.max_len:]
    return ids, lab, args.think_weight if task == 'THINK' else 1.


items = [sample(d, 'ACT') for d in train] + [sample(d, 'THINK') for d in train if d['a']['thought']]
lens = sorted(len(x[0]) for x in items)
print(f'표본 {len(items)}개, 길이 중앙 {lens[len(lens) // 2]} / 최대 {lens[-1]} 토큰', flush=True)


def batches(xs):
    xs = sorted(xs, key=lambda x: len(x[0]) + random.random() * 64)       # 길이가 비슷한 것끼리(패딩 절약)
    bs = [xs[k:k + args.batch] for k in range(0, len(xs), args.batch)]
    random.shuffle(bs)
    for b in bs:
        L = max(len(x[0]) for x in b)
        ids = torch.full((len(b), L), tok.pad_token_id or eos)
        lab = torch.full((len(b), L), -100)
        att = torch.zeros((len(b), L), dtype=torch.long)
        w = torch.tensor([x[2] for x in b])
        for j, (a, l, _) in enumerate(b):
            ids[j, :len(a)], lab[j, :len(l)], att[j, :len(a)] = torch.tensor(a), torch.tensor(l), 1
        yield ids.cuda(), lab.cuda(), att.cuda(), w.cuda()


def loss_fn(ids, lab, att, w):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    lab = lab[:, 1:]
    mask = lab != -100
    ce = torch.nn.functional.cross_entropy(logits[mask].float(), lab[mask], reduction='none')
    idx = mask.nonzero()[:, 0]
    per = torch.zeros(lab.size(0), device=lab.device).index_add_(0, idx, ce) / mask.sum(1).clamp(min=1)
    return (per * w).sum() / w.sum()


def same(p, t):
    return p['do'] == t['do'] and set(p['kinds']) == set(t['kinds']) and \
        (p['do'] != 'place' or p['bin'] == t['bin']) and (p['do'] != 'goto' or p['place'] == t['place'])


def agreement(ds, think=False, n=None):
    model.eval()
    ds = ds[:n] if n else ds
    ok, t0, by = 0, time.monotonic(), {}
    with torch.inference_mode():
        for d in ds:
            p, _ = BP.decide(tok, model, d['inp'], 'cuda', think=think)
            s = same(p, d['a'])
            ok += s
            c = by.setdefault(d['a']['do'], [0, 0])
            c[0] += s
            c[1] += 1
    model.train()
    return dict(agree=round(ok / max(1, len(ds)), 4), n=len(ds), ms=round((time.monotonic() - t0) * 1000 / max(1, len(ds))),
                by_do={k: f'{v[0]}/{v[1]}' for k, v in sorted(by.items())})


random.shuffle(val)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.)
total = math.ceil(len(items) / args.batch / args.accum) * args.epochs
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 20) * .5 * (1 + math.cos(math.pi * min(1., s / max(1, total)))))
args.out.mkdir(parents=True)
log, best, step = [], -1, 0
model.train()
print('학습 전 검증(ACT)', agreement(val, n=200), flush=True)
t_start = time.monotonic()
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
                el = time.monotonic() - t_start
                print(f'epoch {ep} step {step}/{total} loss {run_loss / n:.4f} mem_gb {torch.cuda.max_memory_allocated() / 1e9:.2f} '
                      f'경과 {el / 60:.1f}분 남은 예상 {el / step * (total - step) / 60:.1f}분', flush=True)
    v = agreement(val, n=400)
    log.append(dict(epoch=ep, train_loss=run_loss / max(1, n), **v))
    print('검증(ACT)', log[-1], flush=True)
    if v['agree'] >= best:
        best = v['agree']
        model.save_pretrained(args.out / 'adapter')
vt = agreement(val, think=True, n=80)
print('검증(THINK, 80개)', vt, flush=True)
(args.out / 'train_log.json').write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()}, n_train=len(train), n_val=len(val),
                                                       epochs=log, think_val=vt, best_agree=best), indent=2, ensure_ascii=False))
print('완료', args.out / 'adapter', '최고 일치율', best, flush=True)
