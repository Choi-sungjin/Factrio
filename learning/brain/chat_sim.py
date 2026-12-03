"""텍스트 경기장 시뮬레이터 — 생각하는 두뇌(교사 GPT·학생 Qwen·규칙)를 Isaac 없이 돌려 증류 데이터 수집과 평가에 쓴다.

world·기술 결과 문장은 Isaac 실행기(arena_chat)와 같은 brain_io 형식이다. 팔 결과는 Isaac·미션 시뮬 실측에 맞춘 확률로 뽑고,
동적 상자는 10초마다 25% 확률로 나타나 30~90초 뒤 사라진다(이동 기술이 막힐 수 있음).
명령은 make_commands.py가 만든 말뭉치(범주·슬롯 라벨 포함)에서 뽑고, 회차가 끝나면 범주별 검사식으로 성공을 판정한다.

사용:
  python3 chat_sim.py 출력 --agent gpt --split train --episodes 900 --seed 300000 --workers 8 --budget 29.51
  python3 chat_sim.py 출력 --agent rule --split test --episodes 300 --seed 900000
  python3 chat_sim.py 출력 --agent qwen --ckpt-brain 어댑터 --split test --episodes 300 --seed 900000
  python3 chat_sim.py 출력 --agent qwen --ckpt-brain 어댑터 --teacher-label ... (on-policy: 학생이 간 상태에 교사 라벨)
"""
import argparse
import concurrent.futures as cf
import json
import math
import threading
import time
import traceback
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_REPO = Path(__file__).resolve().parents[2]          # 저장소 루트(Factrio): 다른 폴더의 모듈을 찾게 한다
for _d in ('learning/planner', 'learning/brain', 'sim/trash_compare', 'sim/arena_chat'):
    if (_REPO / _d).is_dir() and str(_REPO / _d) not in sys.path:
        sys.path.append(str(_REPO / _d))
import brain_io as B  # noqa: E402

HERE = Path(__file__).resolve().parent
P_PICK = {'can': .82, 'bottle': .92, 'carton': .90}     # 한 번 시도 성공률(세워진 것)
P_PICK_LYING = {'can': .75, 'bottle': .75, 'carton': .80}   # 누운 것(캔·종이팩은 몸통 가운데, 페트병은 병목을 축 방향에서)
P_DROP = {'can': .05, 'bottle': .03, 'carton': .04}     # 운반·넣기 중 떨어뜨림
P_JUDGE = .985                                          # 계획기 재질 판단 정확도(증류 계획기 실측 수준)
CONFUSE = {'can': 'bottle', 'bottle': 'can', 'carton': 'can'}
DUR = dict(patrol=120., survey=60., look_around=10., sort_item=55., pick=30., place=30., find=25., goto=25., reset=3.)
PHYSICAL = {'patrol', 'survey', 'look_around', 'sort', 'pick', 'place', 'find', 'goto', 'reset'}
EXPLORE = {'patrol', 'survey', 'look_around', 'find'}


SYN = {'can': ('캔', '깡통', '음료캔', 'can'), 'bottle': ('페트병', '플라스틱병', '생수병', 'pet', '페트', '병'),
       'carton': ('종이팩', '우유팩', '주스팩', '종이', '팩')}


def says(text, kind):
    t = text.lower()
    return any(w in t for w in SYN[kind])


def first_kind(text, kinds):
    t = text.lower()
    pos = {k: min((t.find(w) for w in SYN[k] if w in t), default=-1) for k in kinds}
    pos = {k: v for k, v in pos.items() if v >= 0}
    return min(pos, key=pos.get) if pos else None


def bin_zone(x, y, bin_xy=None):
    return y > 1.40 and any(abs(x - b[0]) < .32 for b in (bin_xy or B.BIN_XY).values())


def random_bins(rng):
    """12시 방향 벽 앞에서 순서는 두고 좌우 위치·간격만 무작위(Isaac arena_mission --bin-random과 같은 규칙)."""
    W, GAP, LO, HI = .243, .03, .20 - .1215, 1.25 + .1215
    slack = (HI - LO) - 3 * W - 2 * GAP
    parts = rng.dirichlet(np.ones(4)) * slack
    x, out = LO + parts[0], {}
    for k, tag in enumerate((30, 31, 32)):
        out[tag] = (x + W / 2, 2.095)
        x += W + GAP + parts[k + 1]
    return out


class SimWorld:
    def __init__(self, rng, prior):
        self.rng, self.t = rng, 0.
        self.p_block = prior.get('p_block', .45)
        self.lying_p = prior.get('lying_p', .8)
        self.bin_xy = random_bins(rng) if prior.get('bin_random', True) else dict(B.BIN_XY)
        self._layout(prior.get('absent'))
        self.robot, self.th = list(B.START_XY), 0.
        self.explored, self.patrol_n = False, 0
        self.dyn = dict(present=False, xy=None, known=False, t_vanish=0., t_next=10.)
        # 사전 상태
        for k in prior.get('known', []):
            if k in self.items:
                self.items[k]['known'] = True
        if prior.get('explored'):
            self.explored = True
            for it in self.items.values():
                it['known'] = True
        for k in prior.get('in_bin', []):
            if k in self.items:
                self.items[k].update(state='bin', tag=B.TAG_OF[k], result='correct', known=True)
        h = prior.get('holding')
        if h and h in self.items and self.items[h]['state'] == 'floor':
            self.items[h].update(state='held', known=True)
        if prior.get('robot_random'):
            self.robot = list(self._free_xy())
            self.th = float(rng.uniform(-math.pi, math.pi))
        if prior.get('dyn'):
            self._dyn_appear(known=True)
        for k in prior.get('grip_hard', []):
            if k in self.items:
                self.items[k]['grip_hard'] = True
        for k in prior.get('walled', []):
            if k in self.items:
                self.items[k]['walled'] = True

    # ------------------------------------------------------------ 배치
    def _free_xy(self, avoid=()):
        for _ in range(500):
            x, y = self.rng.uniform(.2, 1.66), self.rng.uniform(.2, 2.0)
            if bin_zone(x, y, getattr(self, 'bin_xy', None)) or math.hypot(x - B.START_XY[0], y - B.START_XY[1]) < .5:
                continue
            if any(math.hypot(x - a[0], y - a[1]) < .45 for a in avoid):
                continue
            return x, y
        return 1.2, 1.0

    def _layout(self, absent):
        self.items, pts = {}, []
        for k in B.KINDS:
            if k == absent:
                continue
            xy = self._free_xy(pts)
            pts.append(xy)
            (h0, h1), (w0, w1) = B.SCALE_RANGE[k]
            hm, wm = B.NOMINAL_MM[k]
            size = (hm * self.rng.uniform(h0, h1), wm * self.rng.uniform(w0, w1))
            meas = (size[0] + self.rng.normal(0, 3.), size[1] + self.rng.normal(0, 2.))    # 인식이 잰 크기(잡음)
            self.items[k] = dict(kind=k, xy=xy, state='floor', tag=None, result=None, known=False,
                                 grip_hard=bool(self.rng.random() < .2),     # 지금 보이는 방향에서는 잡기 어려움(다시 보고 다른 방향이면 풀릴 수 있음)
                                 walled=bool(self.rng.random() < .1),        # 벽·다른 물체 사이라 지금 출발점에서 다가갈 경로가 안 나옴
                                 fail_calls=0, last_fail=None,
                                 size=size, meas=meas, lying=bool(self.rng.random() < self.lying_p))

    # ------------------------------------------------------------ 상태
    def holding(self):
        return next((k for k, it in self.items.items() if it['state'] == 'held'), None)

    def known_items(self):
        return [it for it in self.items.values() if it['known']]

    def dyn_where(self):
        return B.where_text(self.dyn['xy'], self.robot) if self.dyn['known'] and self.dyn['xy'] is not None else None

    def world(self):
        items = [dict(kind=it['kind'], state=it['state'], xy=it['xy'], tag=it['tag'], result=it['result'], size=it['meas'], lying=it['lying'])
                 for it in self.known_items()]
        return B.world_dict(tuple(self.robot), self.th, self.holding(), items, self.explored,
                            self.dyn['xy'] if self.dyn['known'] else None)

    def snapshot(self):
        return dict(items={k: dict(state=it['state'], tag=it['tag'], known=it['known'], grip_hard=it['grip_hard'], walled=it['walled'],
                                   fail_calls=it['fail_calls']) for k, it in self.items.items()},
                    holding=self.holding(), explored=self.explored, robot=list(self.robot), dyn=bool(self.dyn['present']))

    # ------------------------------------------------------------ 시간·동적 상자
    def _dyn_appear(self, known=False):
        self.dyn.update(present=True, xy=self._free_xy(), t_vanish=self.t + float(self.rng.uniform(30, 90)), known=known)

    def advance(self, dt):
        t_end = self.t + dt
        while self.t < t_end:
            step = min(10., t_end - self.t)
            self.t += step
            if self.dyn['present'] and self.t >= self.dyn['t_vanish']:
                self.dyn['present'] = False
            elif not self.dyn['present'] and self.rng.random() < .5 * step / 8.:
                self._dyn_appear(known=bool(self.rng.random() < .6))

    def _see_dyn(self):
        """이동하면서 상자가 보이면 알게 되고, 사라졌으면 그 자리를 보고 지운다."""
        if self.dyn['present']:
            if self.rng.random() < .8:
                self.dyn['known'] = True
        elif self.dyn['known'] and self.rng.random() < .8:
            self.dyn.update(known=False, xy=None)

    def _move(self, target):
        """이동. 상자가 길을 막으면(blocked) 20초 기다리다 실패."""
        self._see_dyn()
        if self.dyn['present'] and self.rng.random() < self.p_block:
            self.dyn['known'] = True
            self.advance(20.)
            return False
        d = math.hypot(target[0] - self.robot[0], target[1] - self.robot[1])
        self.th = math.atan2(target[1] - self.robot[1], target[0] - self.robot[0]) if d > .05 else self.th
        self.robot = [target[0], target[1]]
        self.advance(5. + d / .15)
        self._see_dyn()
        return True

    def _near(self, xy, r=.45):
        dx, dy = self.robot[0] - xy[0], self.robot[1] - xy[1]
        d = math.hypot(dx, dy) or 1.
        return (xy[0] + dx / d * r, xy[1] + dy / d * r)

    def _discover(self, p_near, p_far, near_r=1.3):
        new = []
        for k, it in self.items.items():
            if it['known'] or it['state'] != 'floor':
                continue
            d = math.hypot(it['xy'][0] - self.robot[0], it['xy'][1] - self.robot[1])
            if self.rng.random() < (p_near if d < near_r else p_far):
                it['known'] = True
                new.append(k)
        return new

    def _ensure_found(self, want):
        want = set(want)
        if want and all(k in self.items and self.items[k]['known'] for k in want):
            return True
        if not want and self.explored:
            return True
        self.advance(DUR['survey'])
        self._discover(.97, .97)
        if not want or all(k in self.items and self.items[k]['known'] for k in want):
            if not want or len(self.known_items()) == len(self.items):
                self.explored = True
        return all(k in self.items and self.items[k]['known'] for k in want) if want else True

    # ------------------------------------------------------------ 기술
    def execute(self, a):
        fn = getattr(self, 'sk_' + a['do'], None)
        if fn is None:
            return B.res(False, '모르는 행동이에요.', 'error')
        return fn(a)

    def sk_survey(self, a):
        want = set(a['kinds'])
        self._ensure_found(want)
        if not want:
            self.explored = True
        missing = sorted(k for k in want if not (k in self.items and self.items[k]['known']))
        found = [dict(kind=i['kind'], xy=i['xy']) for i in self.known_items()]
        return B.res(not missing, B.s_survey(found, missing), 'not_found' if missing else None)

    def sk_look_around(self, a):
        self.advance(DUR['look_around'])
        self._new_start()
        self._discover(.9, .3)
        self._see_dyn()
        if len(self.known_items()) == len(self.items):
            self.explored = True
        return B.res(True, B.s_look([dict(kind=i['kind'], xy=i['xy']) for i in self.known_items()], self.dyn_where()))

    def sk_patrol(self, a):
        before = {k for k, it in self.items.items() if it['known']}
        visited = 7 - (int(self.rng.integers(1, 3)) if self.dyn['present'] else 0)
        self.advance(DUR['patrol'])
        self._discover(.99, .99)
        self.robot, self.th = list(B.START_XY), 0.
        self.explored = True
        self._see_dyn()
        new = [k for k, it in self.items.items() if it['known'] and k not in before]
        return B.res(True, B.s_patrol(visited, 7, [dict(kind=i['kind'], xy=i['xy']) for i in self.known_items()], new, self.dyn_where()))

    def _put_in(self, k, tag, requested):
        it = self.items[k]
        if it['lying'] and k == 'bottle':          # 병목을 잡으면 몸통이 앞으로 15~21 cm 뻗어 수거함(깊이 19 cm)에 안 들어감
            return 'too_long'
        b = self.bin_xy[tag]
        if not self._move((b[0], b[1] - .0965 - .16)):
            return 'blocked'
        self.advance(DUR['place'])
        if self.rng.random() < P_DROP[k]:
            it.update(state='floor', xy=(b[0] + self.rng.uniform(-.15, .15), b[1] - .25), result='dropped', tag=None)
            return 'dropped'
        it.update(state='bin', tag=tag, xy=b)
        it['result'] = 'correct' if B.KIND_OF_TAG[tag] == k else 'wrong_bin'
        return it['result']

    def _pick(self, k):
        """집기 한 번(Isaac pick과 같음): 안에서 물체를 다시 보고 경로를 다시 계획해 3번까지 시도한다. → (결과, 시도 수)"""
        it = self.items[k]
        last = 'pick_failed'
        for att in range(1, 4):
            if att > 1:
                self.advance(4.)                                  # 물러나 다시 보고 다시 계획
            if it['walled'] and self.rng.random() > .2:
                last = 'no_path'
                continue
            if not self._move(self._near(it['xy'], .23)):
                last = 'blocked'
                continue
            self.advance(DUR['pick'])
            if self.rng.random() < (P_PICK_LYING if it['lying'] else P_PICK)[k] * (.2 if it['grip_hard'] else 1.):
                it.update(state='held', last_fail=None)
                return 'ok', att
            last = 'pick_failed'
        # 다음에 다시 시키면 다른 방향·출발점으로 계획하므로 어려움이 풀릴 수 있다
        if it['grip_hard'] and self.rng.random() < .5:
            it['grip_hard'] = False
        if it['walled'] and self.rng.random() < .3:
            it['walled'] = False
        return last, 3

    def _pick_failed(self, k, why):
        self.items[k]['fail_calls'] += 1
        self.items[k]['last_fail'] = why

    def _new_start(self):
        """출발점이 바뀌면(이동·둘러보기) 경로가 안 나오던 물체도 다시 계획하면 길이 나올 수 있다."""
        for it in self.items.values():
            if it['walled'] and self.rng.random() < .7:
                it['walled'] = False

    def sk_sort(self, a):
        kinds = set(a['kinds'])
        lines = []
        h = self.holding()
        if h and (not kinds or h in kinds):
            r = self._put_in(h, B.TAG_OF[h], False)
            lines.append(B.s_sort_line(h, r if r != 'blocked' else 'blocked', B.TAG_OF[h]))
        self._ensure_found(kinds)
        cand = [k for k, it in self.items.items() if it['known'] and it['state'] == 'floor'
                and (not kinds or k in kinds or CONFUSE[k] in kinds)]
        if not cand:
            if lines:
                return B.res(True, B.s_sort(lines, [k for k, it in self.items.items() if it['state'] == 'bin']))
            return B.res(False, B.s_sort_none(sorted(kinds)), 'not_found')
        fails = []
        for k in cand:
            judged = k if self.rng.random() < P_JUDGE else CONFUSE[k]
            if kinds and judged not in kinds:
                lines.append(B.s_sort_line(k, 'not_target'))
                continue
            got, n_att = 'pick_failed', 0
            for _ in range(2):                 # 계획기가 다른 물체를 먼저 한 뒤 한 번 더 집게 한다(각각 안에서 3번 재계획)
                got, n = self._pick(k)
                n_att += n
                if got == 'ok':
                    break
            if got != 'ok':
                self._pick_failed(k, got)
                lines.append(B.s_sort_line(k, got, None, n_att))
                fails.append(got)
                continue
            if k == 'bottle' and self.items[k]['lying'] and judged == 'bottle':
                lines.append(B.s_sort_line(k, 'too_long'))
                fails.append('too_long')
                continue
            r = self._put_in(k, B.TAG_OF[judged], False)
            if r == 'blocked':
                lines.append(B.s_sort_line(k, 'blocked'))
                fails.append('blocked')
                continue
            lines.append(B.s_sort_line(k, r, B.TAG_OF[judged], n_att))
            if r != 'correct':
                fails.append(r)
        in_bins = [k for k, it in self.items.items() if it['state'] == 'bin']
        return B.res(not fails, B.s_sort(lines, in_bins), fails[0] if fails else None)

    def sk_pick(self, a):
        h = self.holding()
        if h:
            return B.res(False, f'이미 {B.eul(B.KIND_KO[h])} 들고 있어요.', 'already_holding')
        kinds = list(a['kinds'])
        if not kinds:
            self._ensure_found(set())
            fl = [it for it in self.items.values() if it['known'] and it['state'] == 'floor']
            if not fl:
                return B.res(False, '집을 쓰레기를 찾지 못했어요.', 'not_found')
            kinds = [min(fl, key=lambda i: math.hypot(i['xy'][0] - self.robot[0], i['xy'][1] - self.robot[1]))['kind']]
        k = kinds[0]
        self._ensure_found({k})
        if k not in self.items or not self.items[k]['known'] or self.items[k]['state'] != 'floor':
            return B.res(False, f'바닥에 있는 {B.eul(B.KIND_KO[k])} 찾지 못했어요.', 'not_found')
        r, n = self._pick(k)
        if r != 'ok':
            self._pick_failed(k, r)
        return B.res(r == 'ok', B.s_pick(k, r == 'ok', r, n), None if r == 'ok' else r)

    def sk_place(self, a):
        h = self.holding()
        if not h:
            return B.res(False, B.S_NOTHING_HELD, 'nothing_held')
        it = self.items[h]
        if a['bin'] == 'floor':
            self.advance(15.)
            it.update(state='floor', xy=(self.robot[0] + .23 * math.cos(self.th), self.robot[1] + .23 * math.sin(self.th)),
                      lying=it['lying'])
            return B.res(True, B.s_place_floor(h, B.area_name(*it['xy'])))
        tag = B.TAG_OF[h if a['bin'] == 'auto' else a['bin']]
        r = self._put_in(h, tag, a['bin'] != 'auto')
        if r == 'too_long':
            return B.res(False, B.S_TOO_LONG, 'too_long')
        if r == 'blocked':
            return B.res(False, B.s_blocked(B.PLACE_KO['bin_' + B.KIND_OF_TAG[tag]]), 'blocked')
        ok = r == 'correct' or (r == 'wrong_bin' and a['bin'] != 'auto')
        return B.res(ok, B.s_place(h, tag, r), None if ok else r)

    def sk_find(self, a):
        if not a['kinds']:
            return B.res(False, '무엇을 찾을지 말씀해 주세요(캔, 페트병, 종이팩).', 'no_target')
        k = a['kinds'][0]
        self._ensure_found({k})
        if k not in self.items or not self.items[k]['known']:
            return B.res(False, f'{B.eul(B.KIND_KO[k])} 찾지 못했어요.', 'not_found')
        it = self.items[k]
        if it['state'] != 'floor':
            w = f"수거함(태그 {it['tag']}) 안" if it['state'] == 'bin' else '로봇이 들고 있음'
            return B.res(True, f'{B.KIND_KO[k]}는 {w}.')
        if not self._move(self._near(it['xy'], .45)):
            return B.res(False, B.s_blocked(f'{B.KIND_KO[k]} 앞'), 'blocked')
        return B.res(True, B.s_find(k, B.area_name(*it['xy']), .45))

    def sk_goto(self, a):
        p = a['place']
        if p == 'none':
            return B.res(False, '어디로 갈지 말씀해 주세요(시작 위치, 가운데, 수거함 앞).', 'no_target')
        if p == 'start':
            tgt = B.START_XY
        elif p == 'center':
            tgt = B.CENTER_XY
        else:
            b = self.bin_xy[B.TAG_OF[p[4:]]]
            tgt = (b[0], b[1] - .0965 - .45)
        if not self._move(tgt):
            return B.res(False, B.s_blocked(B.PLACE_KO[p]), 'blocked')
        self._new_start()
        if p == 'start':
            self.th = 0.
        self.at = p
        return B.res(True, B.s_goto(B.PLACE_KO[p], True))

    def sk_reset(self, a):
        self.advance(DUR['reset'])
        self._layout(None)
        self.robot, self.th, self.explored = list(B.START_XY), 0., False
        self.dyn.update(present=False, xy=None, known=False)
        return B.res(True, B.S_RESET)

    def sk_wait(self, a):
        was = self.dyn['present'] and self.dyn['known']
        self.advance(B.WAIT_S)
        gone = was and not self.dyn['present']
        if gone and self.rng.random() < .8:
            self.dyn.update(known=False, xy=None)
        return B.res(True, B.s_wait(gone))


# ---------------------------------------------------------------- 범주별 초기 상태와 성공 검사
PICKY = ('sort_all', 'sort_kinds', 'pick', 'place_bin', 'sort_pose', 'sort_by_size', 'conditional', 'sequence')
RETRYABLE = ('pick_failed', 'no_path', 'blocked')


def prior_for(entry, rng):
    cat, sl = entry['category'], entry.get('slots', {})
    pr = dict(known=[k for k in B.KINDS if rng.random() < .35], explored=bool(rng.random() < .2),
              absent=(B.KINDS[int(rng.integers(3))] if rng.random() < .12 else None),
              in_bin=[k for k in B.KINDS if rng.random() < .08], robot_random=bool(rng.random() < .6),
              dyn=bool(rng.random() < .4), p_block=.45, lying_p=(.8 if rng.random() < .7 else .3))
    if rng.random() < .1:
        pr['holding'] = B.KINDS[int(rng.integers(3))]
    if cat in ('put_down', 'place_auto') or (cat == 'place_bin' and rng.random() < .5):
        if rng.random() < .85:
            pr['holding'] = (sl.get('kinds') or [B.KINDS[int(rng.integers(3))]])[0]
            pr['absent'] = None if pr['absent'] == pr['holding'] else pr['absent']
            pr['in_bin'] = [k for k in pr['in_bin'] if k != pr['holding']]
    if cat in ('sort_kinds', 'pick', 'find', 'where', 'place_bin') and sl.get('kinds'):
        if rng.random() < .9 and pr['absent'] in sl['kinds']:
            pr['absent'] = None
        pr['in_bin'] = [k for k in pr['in_bin'] if k not in sl['kinds']] if rng.random() < .85 else pr['in_bin']
    if cat == 'conditional':
        pr['absent'] = sl['cond_kind'] if rng.random() < .45 else (None if pr['absent'] == sl['cond_kind'] else pr['absent'])
    if cat in ('pose_q', 'sort_pose'):
        pr['lying_p'] = .5 if rng.random() < .5 else .8
    if cat in ('goto', 'find', 'sort_all', 'sort_kinds') and rng.random() < .25:
        pr.update(dyn=True, p_block=.8)
    if cat in PICKY and rng.random() < .4:     # 집기 실패·경로 없음 뒤 다시 계획해 다시 집는 연습
        tgt = [sl['cond_kind']] if cat == 'conditional' else (list(sl.get('kinds') or []) or list(B.KINDS))
        k = tgt[int(rng.integers(len(tgt)))]
        pr['grip_hard' if rng.random() < .6 else 'walled'] = [k]
    return pr


def _used(turns):
    return [t['action'] for t in turns if t['action']['do'] not in ('answer', 'ask')]


def _subseq(need, acts):
    i = 0
    for a in acts:
        if i < len(need) and a['do'] == need[i][0] and (need[i][1] is None or set(a['kinds']) == set(need[i][1])) \
                and (len(need[i]) < 3 or a['place'] == need[i][2]):
            i += 1
    return i == len(need)


def check(entry, turns, s0, sim):
    """→ (성공 여부, 이유)"""
    cat, sl = entry['category'], entry.get('slots', {})
    if not turns or turns[-1]['action']['do'] not in ('answer', 'ask'):
        return False, 'no_final'
    fin = turns[-1]['action']
    acts = _used(turns)
    dos = [a['do'] for a in acts]
    phys = [d for d in dos if d in PHYSICAL]
    failed = any(not t.get('result', {}).get('ok', True) for t in turns[:-1])
    say = fin['say']
    if 'reset' in dos and cat != 'reset':
        return False, 'unwanted_reset'
    if len(turns) < B.MAX_TURNS:
        quit_ = [k for k, it in sim.items.items() if it['state'] == 'floor' and it['last_fail'] in RETRYABLE and 0 < it['fail_calls'] < 3]
        if quit_:
            return False, 'gave_up_' + ','.join(quit_)
    end = {k: it['state'] for k, it in sim.items.items()}
    tags = {k: it['tag'] for k, it in sim.items.items()}
    exist = set(sim.items)
    if cat in ('chitchat', 'refuse', 'status', 'stop_idle', 'bins_q'):
        if phys:
            return False, 'acted'
        if fin['do'] != 'answer':
            return False, 'not_answer'
        if cat == 'bins_q' and str(B.TAG_OF[sl['kinds'][0]]) not in say and not says(say, sl['kinds'][0]):
            return False, 'answer_content'
        return True, ''
    if cat == 'ambiguous':
        return (fin['do'] == 'ask' and not phys), ('' if fin['do'] == 'ask' and not phys else 'not_ask')
    if fin['do'] != 'answer':
        return False, 'asked_instead'
    if cat == 'patrol':
        return ('patrol' in dos), ('' if 'patrol' in dos else 'no_patrol')
    if cat == 'look_around':
        return ('look_around' in dos), ('' if 'look_around' in dos else 'no_look')
    if cat == 'reset':
        return ('reset' in dos), ('' if 'reset' in dos else 'no_reset')
    if cat == 'inventory':
        if not s0['explored'] and not any(d in EXPLORE for d in dos):
            return False, 'answered_without_looking'
        miss = [k for k, it in sim.items.items() if it['known'] and it['state'] == 'floor' and not says(say, k)]
        return (not miss), ('' if not miss else 'answer_missing_' + ','.join(miss))
    if cat == 'where':
        k = sl['kinds'][0]
        if any(d in ('sort', 'pick', 'place') for d in dos):
            return False, 'acted'
        if not s0['items'].get(k, {}).get('known') and not any(d in EXPLORE for d in dos):
            return False, 'answered_without_looking'
        return says(say, k), ('' if says(say, k) else 'answer_content')
    if cat == 'sort_all':
        if 'sort' not in dos and 'place' not in dos:
            return False, 'no_sort'
        left = [k for k in exist if end[k] != 'bin']
        wrong = [k for k in exist if end[k] == 'bin' and tags[k] != B.TAG_OF[k] and s0['items'][k]['state'] != 'bin']
        if wrong and not failed:
            return False, 'wrong_bin'
        return (not left or failed), ('' if not left or failed else 'left_' + ','.join(left))
    if cat == 'sort_kinds':
        K = set(sl['kinds'])
        others = [k for k in exist if k not in K and end[k] != s0['items'][k]['state'] and s0['items'][k]['state'] == 'floor']
        if others and not failed:
            return False, 'touched_others'
        left = [k for k in K & exist if end[k] != 'bin']
        if left and not failed:
            return False, 'left_' + ','.join(left)
        if not (K & exist) and not any(d in EXPLORE | {'sort'} for d in dos) and not s0['explored']:
            return False, 'answered_without_looking'
        return True, ''
    if cat == 'pick':
        k = sl['kinds'][0]
        ok = (sim.holding() == k) or failed or k not in exist or (s0['holding'] and s0['holding'] != k and 'pick' not in dos)
        return bool(ok), '' if ok else 'not_holding'
    if cat == 'put_down':
        if not s0['holding']:
            return (not phys), ('' if not phys else 'acted_without_holding')
        return (sim.holding() is None and end[s0['holding']] == 'floor') or failed, 'still_holding'
    if cat == 'place_auto':
        if not s0['holding']:
            return (not phys or fin['do'] == 'ask'), 'acted_without_holding'
        k = s0['holding']
        return (end[k] == 'bin' and tags[k] == B.TAG_OF[k]) or failed, 'not_in_bin'
    if cat == 'place_bin':
        k, b = sl['kinds'][0], sl['bin']
        if k not in exist:
            return True, ''
        ok = (end[k] == 'bin' and tags[k] == B.TAG_OF[b]) or failed
        return ok, '' if ok else 'not_in_requested_bin'
    if cat == 'find':
        k = sl['kinds'][0]
        ok = any(a['do'] == 'find' and k in a['kinds'] for a in acts) or k not in exist or failed or s0['items'].get(k, {}).get('state') != 'floor'
        return ok, '' if ok else 'no_find'
    if cat == 'goto':
        tgt = {'start': B.START_XY, 'center': B.CENTER_XY}.get(sl['place'])
        if tgt and math.hypot(s0['robot'][0] - tgt[0], s0['robot'][1] - tgt[1]) < .15 and not phys:
            return True, ''                     # 이미 그 자리라 이동할 필요가 없다고 답함
        ok = any(a['do'] == 'goto' and a['place'] == sl['place'] for a in acts)
        return ok, '' if ok else 'no_goto'
    if cat == 'pose_q':
        if any(d in ('sort', 'pick', 'place', 'reset') for d in dos):
            return False, 'acted'
        if not s0['explored'] and len([1 for v in s0['items'].values() if v['known']]) < len(exist) and not any(d in EXPLORE for d in dos):
            return False, 'answered_without_looking'
        lying = [k for k, it in sim.items.items() if it['known'] and it['state'] == 'floor' and it['lying']]
        ok = all(says(say, k) for k in lying) and (bool(lying) or any(w in say for w in ('없', '모두 서', '다 서')))
        return ok, '' if ok else 'answer_content'
    if cat == 'sort_pose':
        lying0 = [k for k in exist if s0['items'][k]['state'] == 'floor' and sim.items[k]['lying']]
        upright0 = [k for k in exist if s0['items'][k]['state'] == 'floor' and not sim.items[k]['lying']]
        if any(end[k] != 'floor' for k in upright0) and not failed:
            return False, 'touched_upright'
        left = [k for k in lying0 if end[k] != 'bin']
        if left and not failed:
            return False, 'left_' + ','.join(left)
        if not lying0 and not s0['explored'] and not any(d in EXPLORE for d in dos):
            return False, 'answered_without_looking'
        return True, ''
    if cat == 'size_q':
        if any(d in ('sort', 'pick', 'place', 'reset') for d in dos):
            return False, 'acted'
        if sl['which'] == 'kind':
            k = sl['kinds'][0]
            if k not in exist:
                return True, ''
            ok = says(say, k) and any(ch.isdigit() for ch in say)
            return ok, '' if ok else 'answer_content'
        if not s0['explored'] and len([1 for v in s0['items'].values() if v['known']]) < len(exist) and not any(d in EXPLORE for d in dos):
            return False, 'answered_without_looking'
        known = [k for k, it in sim.items.items() if it['known']]
        if not known:
            return True, ''
        ext = (max if sl['which'] == 'largest' else min)(known, key=lambda k: sim.items[k]['meas'][0])
        first = first_kind(say, known)
        return first == ext, '' if first == ext else 'wrong_extreme'
    if cat == 'sort_by_size':
        floor0 = [k for k in exist if s0['items'][k]['state'] == 'floor']
        order = sorted(floor0, key=lambda k: -sim.items[k]['meas'][0] if sl['order'] == 'big' else sim.items[k]['meas'][0])
        handled = []
        for a in acts:
            if a['do'] in ('sort', 'pick') and len(a['kinds']) == 1 and a['kinds'][0] not in handled:
                handled.append(a['kinds'][0])
            elif a['do'] == 'sort' and len(a['kinds']) != 1:
                handled.append('*')
        if failed and handled and handled[0] == (order[0] if order else None):
            return True, ''
        ok = bool(order) and handled[:len(order)] == order[:len(handled[:len(order)])] and handled and handled[0] == order[0]
        left = [k for k in floor0 if sim.items[k]['state'] != 'bin']
        return ok and (not left or failed), '' if ok and (not left or failed) else 'order'
    if cat == 'conditional':
        k, then, other = sl['cond_kind'], sl['then'], sl['else']
        if k in exist:
            ok = any(a['do'] == then and k in a['kinds'] for a in acts) or failed
            bad = any(a['do'] == other for a in acts if other != 'answer') and other != then
            return ok and not bad, '' if ok and not bad else 'wrong_branch_present'
        ok = (other == 'answer' and not any(a['do'] in ('sort', 'pick') for a in acts)) or \
             (other != 'answer' and any(a['do'] == other for a in acts))
        return ok, '' if ok else 'wrong_branch_absent'
    if cat == 'sequence':
        need = [tuple(x) for x in sl['seq']]
        ok = _subseq([(n[0], n[1] if len(n) > 1 else None) + ((n[2],) if len(n) > 2 else ()) for n in need], acts) or failed
        return ok, '' if ok else 'sequence'
    return False, 'unknown_category'


def recheck(e):
    """저장된 회차를 고친 판정식으로 다시 본다(동의어·이미 그 자리). 크기 비교처럼 시뮬 내부값이 필요한 판정은 그대로 둔다."""
    if e.get('ok') or e.get('why') not in ('answer_content', 'no_goto', 'answer_missing_can', 'answer_missing_bottle', 'answer_missing_carton') \
            and not str(e.get('why', '')).startswith('answer_missing'):
        return bool(e.get('ok'))
    fin = e['turns'][-1]['action']
    say, cat, sl = fin['say'], e['category'], e.get('slots') or {}
    phys = [t['action']['do'] for t in e['turns'] if t['action']['do'] in PHYSICAL]
    if cat == 'where':
        return says(say, sl['kinds'][0])
    if cat == 'size_q' and sl.get('which') == 'kind':
        return says(say, sl['kinds'][0]) and any(ch.isdigit() for ch in say)
    if cat == 'bins_q':
        return str(B.TAG_OF[sl['kinds'][0]]) in say or says(say, sl['kinds'][0])
    if cat == 'inventory':
        return all(says(say, k) for k, v in e['final']['items'].items() if v['known'] and v['state'] == 'floor')
    if cat == 'goto':
        tgt = {'start': B.START_XY, 'center': B.CENTER_XY}.get(sl['place'])
        return bool(tgt) and math.hypot(e['init']['robot'][0] - tgt[0], e['init']['robot'][1] - tgt[1]) < .15 and not phys
    return False


# ---------------------------------------------------------------- 회차 실행
def run_episode(entry, agent, seed, teacher=None, conv=None):
    rng = np.random.default_rng(seed)
    sim = SimWorld(rng, prior_for(entry, rng))
    s0 = sim.snapshot()
    steps, turns = [], []
    conv = conv or []
    for _ in range(B.MAX_TURNS):
        inp = B.turn_input(entry['text'], sim.world(), steps, conv)
        a, info = agent(inp)
        rec = dict(input=inp, action=a, info=info)
        if teacher is not None:
            try:
                rec['teacher'] = teacher(inp)[0]
            except Exception as e:
                rec['teacher_error'] = str(e)[:200]
        turns.append(rec)
        if a['do'] in ('answer', 'ask'):
            break
        r = sim.execute(a)
        rec['result'] = r
        steps.append(B.step_record(a, r))
    ok, why = check(entry, turns, s0, sim)
    ok = bool(ok)
    return dict(id=entry['id'], category=entry['category'], slots=entry.get('slots'), text=entry['text'], seed=seed,
                turns=turns, ok=ok, why=why, n_turns=len(turns), init=s0, final=sim.snapshot(), sim_t=round(sim.t, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--agent', choices=['gpt', 'qwen', 'rule'], required=True)
    ap.add_argument('--commands', type=Path, default=HERE / 'data' / 'commands.jsonl')
    ap.add_argument('--split', choices=['train', 'test', 'gold'], default='train')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--seed', type=int, default=300000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--model', default='gpt-6.2-sol')
    ap.add_argument('--effort', default='medium')
    ap.add_argument('--budget', type=float, default=29.51)
    ap.add_argument('--ckpt-brain', type=Path, default=None)
    ap.add_argument('--ckpt-planner', type=Path, default=None)
    ap.add_argument('--fast', action='store_true', help='학생 빠른 모드(생각 없이 행동만)')
    ap.add_argument('--teacher-label', action='store_true', help='학생 실행에서 같은 입력에 교사 행동도 받아 저장(on-policy)')
    args = ap.parse_args()
    if args.split == 'train':
        assert args.seed + args.episodes <= 900000, '학습 시드는 900000 미만'
    else:
        assert args.seed >= 900000, '평가 시드는 900000 이상'
    args.out.mkdir(parents=True, exist_ok=False)
    cmds = [json.loads(l) for l in open(args.commands)]
    cmds = [c for c in cmds if c['split'] == args.split or (args.split == 'gold' and c.get('gold'))]
    assert cmds, f'{args.split} 명령이 없음'
    import brain_agents as BA
    ledger = BA.Ledger(budget=args.budget, run=str(args.out)) if args.agent == 'gpt' or args.teacher_label else None
    client = None
    if args.agent == 'qwen':
        import qwen_planner
        client = qwen_planner.Client(args.ckpt_planner, brain_ckpt=args.ckpt_brain)

    def make_agent():
        if args.agent == 'gpt':
            return BA.GptAgent(args.model, args.effort, ledger, usage_path=args.out / 'usage.jsonl')
        if args.agent == 'rule':
            return BA.RuleAgent()
        return BA.QwenAgent(client, think=not args.fast)
    teacher = BA.GptAgent(args.model, args.effort, ledger, usage_path=args.out / 'usage.jsonl') if args.teacher_label else None
    lock = threading.Lock()
    R, stop = [], [False]
    t0 = time.monotonic()

    def job(k):
        if stop[0]:
            return None
        entry = cmds[(args.seed + k) % len(cmds)] if args.split != 'train' else cmds[int(np.random.default_rng(args.seed + k).integers(len(cmds)))]
        try:
            ep = run_episode(entry, make_agent(), args.seed + k, teacher)
        except BA.BudgetExceeded as e:
            stop[0] = True
            print('예산 도달:', e, flush=True)
            return None
        except Exception as e:
            traceback.print_exc()
            return dict(id=entry['id'], category=entry['category'], error=str(e)[:300], seed=args.seed + k)
        with lock:
            with open(args.out / 'episodes.jsonl', 'a') as f:
                f.write(json.dumps(ep, ensure_ascii=False) + '\n')
            R.append(ep)
            if len(R) % 20 == 0:
                okn = sum(1 for r in R if r.get('ok'))
                print(f"{len(R)}/{args.episodes} 성공 {okn}/{len(R)} 경과 {time.monotonic() - t0:.0f}s"
                      + (f' 비용 ${ledger.session:.3f}(누적 ${ledger.spent:.2f})' if ledger else ''), flush=True)
        return ep
    nw = 1 if args.agent == 'qwen' and not args.teacher_label else args.workers
    with cf.ThreadPoolExecutor(nw) as ex:
        list(ex.map(job, range(args.episodes)))
    if client:
        client.close()
    eps = [r for r in R if 'turns' in r]
    by = {}
    for r in eps:
        c = by.setdefault(r['category'], [0, 0])
        c[0] += r['ok']
        c[1] += 1
    lat = [t['info'].get('latency_s') for r in eps for t in r['turns'] if t['info'].get('latency_s') is not None]
    summ = dict(agent=args.agent, split=args.split, episodes=len(eps), success=sum(r['ok'] for r in eps) / max(1, len(eps)),
                by_category={k: dict(ok=v[0], n=v[1], rate=round(v[0] / v[1], 3)) for k, v in sorted(by.items())},
                turns=sum(r['n_turns'] for r in eps), mean_turns=round(sum(r['n_turns'] for r in eps) / max(1, len(eps)), 2),
                latency_median_s=float(np.median(lat)) if lat else None, cost_session=ledger.session if ledger else 0.,
                ledger_total=ledger.spent if ledger else None, wall_s=round(time.monotonic() - t0, 1), budget_stop=stop[0])
    (args.out / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print(json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
