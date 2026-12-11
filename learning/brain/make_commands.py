"""생각하는 두뇌 증류용 한국어 명령 말뭉치. 범주·슬롯(정답 의미)은 여기서 정하고, 표현은 GPT-6.2 Sol(low)이 다양하게 바꿔 말한다.

출력 brain_data/commands.jsonl: {id, group, category, slots, text, split(train|test), gold}
- 나누기: 같은 (범주, 슬롯, 생성 호출) 묶음은 같은 쪽으로(바꿔 말한 문장이 학습·시험에 섞이지 않게). 시험 15%.
- gold: 시험 쪽에서 범주별로 고른 정답 세트(총 약 120개, 사람이 훑어봄).
비용은 증류 장부(brain_agents.Ledger)에 쌓인다.
사용: python3 make_commands.py [--per-call 10] [--workers 8]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
from pathlib import Path

import brain_agents as BA
import brain_io as B

HERE = Path(__file__).resolve().parent
KO = B.KIND_KO
KO_VAR = {'can': '캔(깡통·음료캔)', 'bottle': '페트병(플라스틱병·생수병)', 'carton': '종이팩(우유팩·주스팩)'}
PL_KO = {'start': '시작 위치(처음 자리)', 'center': '경기장 가운데', 'bin_can': '캔 수거함 앞', 'bin_bottle': '페트병 수거함 앞',
         'bin_carton': '종이팩 수거함 앞'}
THEN_KO = {'sort': '그것을 분리수거(버려)', 'find': '그것을 찾아서 보여 줘', 'pick': '그것을 집어 들어'}
ELSE_KO = {'patrol': '경기장을 순찰해', 'answer': '없다고 알려 줘', 'goto': '시작 위치로 돌아가'}


def combos():
    """(범주, 슬롯, 의미 설명, 생성 호출 수)"""
    C = []
    add = lambda cat, sl, mean, n=1: C.append((cat, sl, mean, n))   # noqa: E731
    add('patrol', {}, '경기장(맵)을 한 바퀴 순찰해 달라', 6)
    add('inventory', {}, '분리수거할 대상(쓰레기)이 무엇무엇 있는지 묻기', 4)
    add('inventory', {}, '쓰레기가 몇 개 있는지, 남았는지 묻기', 3)
    for k in B.KINDS:
        add('where', {'kinds': [k]}, f'{KO_VAR[k]}가 어디 있는지 묻기', 2)
        add('pick', {'kinds': [k]}, f'{KO_VAR[k]}를 집어(들어) 달라', 2)
        add('find', {'kinds': [k]}, f'{KO_VAR[k]}를 찾아서 보여 달라(그 앞으로 가 달라)', 2)
        add('bins_q', {'kinds': [k]}, f'{KO_VAR[k]}는 어느 수거함(몇 번 태그)에 버려야 하는지 묻기', 1)
        add('bins_where', {'kinds': [k]}, f'{KO[k]} 수거함이 지금 어디(동쪽 벽 어느 쪽)에 있는지 묻기', 2)
        add('size_q', {'which': 'kind', 'kinds': [k]}, f'{KO_VAR[k]}의 크기(높이)가 얼마인지 묻기', 1)
    add('sort_all', {}, '쓰레기를 전부 분리수거해 달라', 6)
    for ks in (['can'], ['bottle'], ['carton'], ['can', 'bottle'], ['can', 'carton'], ['bottle', 'carton']):
        add('sort_kinds', {'kinds': ks}, f"{'와 '.join(KO_VAR[k] for k in ks)}만 분리수거해 달라(나머지는 그대로)", 2 if len(ks) == 1 else 1)
    add('put_down', {}, '들고 있는 것을 바닥에 내려놓아 달라', 3)
    add('place_auto', {}, '들고 있는 것을 맞는 수거함에 넣어 달라', 3)
    for k in B.KINDS:
        for b in B.KINDS:
            mean = f'{KO_VAR[k]}를 {KO[b]} 수거함에 넣어 달라' + ('(일부러 다른 수거함을 지정)' if b != k else '')
            add('place_bin', {'kinds': [k], 'bin': b}, mean, 1)
    for p in ('start', 'center', 'bin_can', 'bin_bottle', 'bin_carton'):
        add('goto', {'place': p}, f'{PL_KO[p]}로 가 달라', 2 if p in ('start', 'center') else 1)
    add('look_around', {}, '제자리에서 주변을 둘러봐 달라', 3)
    add('scan_bins', {}, '수거함들의 AprilTag(태그)를 찍어 읽어서 어느 통이 무슨 수거함인지 확인하고 알려 달라', 4)
    add('reset', {}, '쓰레기를 새로 배치해 달라(처음부터 다시 섞어 달라)', 3)
    add('status', {}, '로봇이 지금 무엇을 하는지, 상태가 어떤지, 손에 뭘 들었는지 묻기', 3)
    add('chitchat', {}, '로봇에게 하는 인사·감사·칭찬·잡담·자기소개 요청(작업 지시가 아님)', 4)
    add('refuse', {}, '경기장에서 할 수 없거나 위험한 요청(예: 상자 위로 올라가기, 경기장 밖으로 나가기, 물건 던지기, '
                      '사람에게 달려가기, 벽 부수기, 수거함 들어 옮기기, 날아오르기)', 4)
    add('ambiguous', {}, '대상이나 할 일이 불분명해서 되물어야 하는 애매한 지시(예: "저거 치워", "그거 가져와", "저기로 가", "아까 그거")', 4)
    add('stop_idle', {}, '멈추라는 말(정지, 그만, 스톱)', 2)
    add('size_q', {'which': 'largest'}, '가장 큰(키가 제일 큰) 쓰레기가 무엇인지 묻기', 2)
    add('size_q', {'which': 'smallest'}, '가장 작은 쓰레기가 무엇인지 묻기', 2)
    add('pose_q', {}, '누워 있는(쓰러진) 쓰레기가 있는지, 어떤 게 누워 있는지 묻기', 3)
    add('sort_pose', {}, '누워 있는(쓰러진) 쓰레기만 분리수거해 달라(서 있는 것은 그대로)', 3)
    add('sort_by_size', {'order': 'big'}, '큰 쓰레기부터 차례로 분리수거해 달라', 2)
    add('sort_by_size', {'order': 'small'}, '작은 쓰레기부터 차례로 분리수거해 달라', 2)
    rng = random.Random(7)
    conds = [(k, t, e) for k in B.KINDS for t in THEN_KO for e in ELSE_KO]
    rng.shuffle(conds)
    for k, t, e in conds[:14]:
        add('conditional', {'cond_kind': k, 'then': t, 'else': e}, f'{KO_VAR[k]}가 있으면 {THEN_KO[t]}, 없으면 {ELSE_KO[e]}', 1)
    seqs = [
        ([['sort', ['can']], ['goto', None, 'start']], '캔을 분리수거한 다음 시작 위치로 돌아와'),
        ([['sort', ['bottle']], ['goto', None, 'start']], '페트병을 분리수거한 다음 시작 위치로 돌아와'),
        ([['patrol', None]], '순찰하고 나서 무엇을 봤는지 알려 줘'),
        ([['sort', ['bottle']], ['sort', None]], '페트병을 먼저 버리고 나머지도 다 버려'),
        ([['sort', ['carton']], ['sort', None]], '종이팩부터 버리고 남은 것도 버려'),
        ([['find', ['can']], ['pick', ['can']]], '캔을 찾아서 보여 주고 집어 들어'),
        ([['look_around', None], ['sort', None]], '주변을 둘러보고 보이는 쓰레기를 분리수거해'),
        ([['goto', None, 'center'], ['look_around', None]], '가운데로 가서 둘러봐'),
        ([['sort', ['can', 'bottle']], ['goto', None, 'bin_carton']], '캔이랑 페트병을 버리고 종이팩 수거함 앞으로 가'),
        ([['pick', ['carton']], ['place', None]], '종이팩을 집어서 맞는 수거함에 넣어'),
    ]
    for seq, mean in seqs:
        add('sequence', {'seq': seq}, mean + '(이 순서대로)', 2)
    return C


GEN_SYSTEM = ('너는 한국어 사용자 명령 데이터를 만든다. 사람이 실내 경기장의 분리수거 로봇(바퀴와 팔이 있음)에게 채팅으로 보낼 법한 '
              '한국어 문장을 만든다. 주어진 의미를 바꾸지 말고, 서로 최대한 다르게 쓴다: 존댓말·반말·명령·부탁·질문형, 아주 짧게·길게, '
              '구어체, 오타 1개, 띄어쓰기 생략, 영어 단어 섞기(예: pet병, can), 줄임말. 물건 이름도 바꿔 부른다(페트병/플라스틱병/생수병, '
              '캔/깡통/음료캔, 종이팩/우유팩/주스팩). 이모티콘은 쓰지 않는다. 의미에 없는 조건이나 일을 덧붙이지 않는다.')
GEN_SCHEMA = {'type': 'object', 'properties': {'commands': {'type': 'array', 'items': {'type': 'string'}}},
              'required': ['commands'], 'additionalProperties': False}


def norm(t):
    return re.sub(r'[\s.!?~,]', '', t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE / 'data' / 'commands.jsonl')
    ap.add_argument('--per-call', type=int, default=10)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--test-frac', type=float, default=.15)
    ap.add_argument('--gold', type=int, default=120)
    ap.add_argument('--only', nargs='*', default=None, help='이 범주만 만들어 기존 파일에 덧붙임')
    ap.add_argument('--style', choices=['normal', 'short'], default='normal', help='short = 1~3단어 짧은 명령(조합마다 한 번)')
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    old = [json.loads(l) for l in open(args.out)] if args.out.exists() else []
    if old and not args.only and args.style != 'short':
        raise SystemExit(f'이미 있음: {args.out} (새 범주만 덧붙이려면 --only, 짧은 명령은 --style short)')
    ledger = BA.Ledger(run='make_commands', budget=47.85)
    agent = BA.GptAgent('gpt-6.2-sol', 'low', ledger, usage_path=args.out.parent / 'gen_usage.jsonl')
    jobs = []
    for cat, sl, mean, n in combos():
        if args.only and cat not in args.only:
            continue
        for c in range(1 if args.style == 'short' else n):
            jobs.append((cat, sl, mean, c))

    def gen(j):
        cat, sl, mean, c = j
        req = (f'의미: {mean}\n이 의미를 아주 짧게 1~3단어로 말한 명령 {args.per_call}개. 명사형·반말·조사 생략 위주'
               f'(예: "재배치", "순찰", "캔만 분리수거", "정지", "복귀", "고마워", "저거"). 의미가 그대로 통해야 한다.'
               if args.style == 'short' else
               f'의미: {mean}\n이 의미의 서로 다른 문장 {args.per_call}개 (호출 {c + 1}, 앞 호출과 겹치지 않게 다른 말투 위주).')
        out, rec = agent.raw(GEN_SYSTEM, req,
                             schema=GEN_SCHEMA, name='commands', effort='low', max_tokens=3000)
        return j, (out or {}).get('commands', [])
    rows, seen = [], {norm(r['text']) for r in old}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for (cat, sl, mean, c), cmds in ex.map(gen, jobs):
            group = f'{cat}|{json.dumps(sl, ensure_ascii=False, sort_keys=True)}|{c}' + ('|short' if args.style == 'short' else '')
            for t in cmds:
                t = t.strip()
                if not t or norm(t) in seen:
                    continue
                seen.add(norm(t))
                rows.append(dict(group=group, category=cat, slots=sl, text=t, meaning=mean))
    # 묶음 단위 나누기(재현되게 해시로)
    for r in rows:
        h = int(hashlib.md5(r['group'].encode()).hexdigest(), 16) % 1000
        r['split'] = 'test' if h < args.test_frac * 1000 else 'train'
    # 범주마다 시험 쪽에서 정답 세트 고르기
    rng = random.Random(0)
    cats = sorted({r['category'] for r in rows})
    per = max(1, args.gold // len(cats))
    for cat in cats:
        pool = [r for r in rows if r['category'] == cat and r['split'] == 'test']
        if not pool:      # 시험 쪽에 없는 범주는 학습 쪽 한 묶음을 시험으로 옮긴다
            g = rng.choice(sorted({r['group'] for r in rows if r['category'] == cat}))
            for r in rows:
                if r['group'] == g:
                    r['split'] = 'test'
            pool = [r for r in rows if r['category'] == cat and r['split'] == 'test']
        for r in rng.sample(pool, min(per, len(pool))):
            r['gold'] = True
    for i, r in enumerate(rows):
        r['id'] = f'c{len(old) + i:05d}'
    with open(args.out, 'a') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    by = {}
    for r in rows:
        by.setdefault(r['category'], [0, 0])[r['split'] == 'test'] += 1
    print(json.dumps(dict(total=len(rows), train=sum(r['split'] == 'train' for r in rows), test=sum(r['split'] == 'test' for r in rows),
                          gold=sum(bool(r.get('gold')) for r in rows), by_category=by, cost=round(ledger.session, 4),
                          ledger_total=round(ledger.spent, 3)), ensure_ascii=False))


if __name__ == '__main__':
    main()
