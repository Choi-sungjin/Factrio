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
import re
import sys
import threading
import time
import traceback
from pathlib import Path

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
DUR = dict(patrol=120., survey=60., look_around=10., sort_item=55., pick=30., place=30., find=25., goto=25., reset=3.,
           scan_bins=12., wrist_scan=9.)
MAX_PICK_TRIES = 10      # 집기 기술 하나 안에서 스스로 다시 시도하는 최대 횟수(Isaac arena_mission.pick과 같음)
SCAN_FROM = 3            # 이 시도부터(= 2번 실패한 뒤) 손목 카메라로 제자리 스캔
PHYSICAL = {'patrol', 'survey', 'look_around', 'scan_bins', 'sort', 'pick', 'place', 'find', 'goto', 'reset'}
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
    """동쪽 벽 수거함 앞(입구 서쪽) 구역"""
    return x > 2.083 - .0965 - .55 and any(abs(y - b[1]) < .32 for b in (bin_xy or B.BIN_XY).values())


def near_stub(x, y, m=.12):
    """칸막이 I1·I2와 m 안"""
    for x0, y0, x1, y1 in B.WALL_STUBS:
        if abs(x - x0) < m and min(y0, y1) - m < y < max(y0, y1) + m:
            return True
    return False


def random_bins(rng):
    """동쪽 벽 3칸 자리는 고정, 어느 칸에 어느 태그 수거함이 있는지만 섞는다(Isaac arena_mission --bin-shuffle과 같은 규칙)."""
    pos = sorted(B.BIN_XY.values(), key=lambda p: p[1])
    return {int(t): pos[k] for k, t in enumerate(rng.permutation([30, 31, 32]))}


class SimWorld:
    def __init__(self, rng, prior):
        self.rng, self.t = rng, 0.
        self.p_block = prior.get('p_block', .45)
        self.lying_p = prior.get('lying_p', .8)
        self.bin_xy = random_bins(rng) if prior.get('bin_random', True) else dict(B.BIN_XY)
        self._layout(prior.get('absent'))
        self.robot, self.th = list(B.START_XY), 0.
        self.explored, self.patrol_n = False, 0
        self.bins_read, self.scan_note = {}, None          # AprilTag를 읽어 알게 된 수거함 {태그: 좌표}
        for t in prior.get('bins_read', []):
            self.bins_read[t] = self.bin_xy[t]
        # 동적 상자: 이 미션(메시지)에서 처음 멀리 움직일 때 길 앞에 나타나 20초 있음 ↔ 60초 없음 반복, 본 뒤 20초는 지도에 남김
        self.dyn = dict(present=False, xy=None, known=False, t0=None, seen_t=-1e9)
        self.nav = dict(coll=0, estop=0)
        self.why_left = {}                                 # 이번 메시지에서 못 넣은 쓰레기 → 결과에 적힌 이유(보고 판정용)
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
        if prior.get('dyn'):                           # 이미 길 앞에 상자가 나와 있는 상태로 시작
            self.dyn.update(t0=-float(self.rng.uniform(0, 15)), xy=self._free_xy(), seen_t=0.)
        for k in prior.get('grip_hard', []):
            if k in self.items:
                self.items[k]['grip_hard'] = True
        for k in prior.get('walled', []):
            if k in self.items:
                self.items[k]['walled'] = True
        for k in prior.get('slippery', []):
            if k in self.items:
                self.items[k].update(drop_p=.75, scan_p=.45)

    # ------------------------------------------------------------ 배치
    def _free_xy(self, avoid=()):
        for _ in range(500):
            x, y = self.rng.uniform(.2, B.ARENA[0] - .2), self.rng.uniform(.2, B.ARENA[1] - .2)
            if bin_zone(x, y, getattr(self, 'bin_xy', None)) or near_stub(x, y) or math.hypot(x - B.START_XY[0], y - B.START_XY[1]) < .5:
                continue
            if any(math.hypot(x - a[0], y - a[1]) < .45 for a in avoid):
                continue
            return x, y
        return 1.2, 1.0

    def _layout(self, absent):
        """도면의 수거 위치 1·2·3 근처(반경 15 cm)에 쓰레기를 하나씩, 어느 자리에 무엇을 둘지는 무작위"""
        self.items, pts = {}, []
        order = [int(i) for i in self.rng.permutation(len(B.SPOTS))]
        for n, k in enumerate(B.KINDS):
            if k == absent:
                continue
            sx, sy = B.SPOTS[order[n]]
            r, a = .15 * math.sqrt(self.rng.random()), self.rng.uniform(0, math.tau)
            xy = (sx + r * math.cos(a), sy + r * math.sin(a))
            pts.append(xy)
            (h0, h1), (w0, w1) = B.SCALE_RANGE[k]
            hm, wm = B.NOMINAL_MM[k]
            size = (hm * self.rng.uniform(h0, h1), wm * self.rng.uniform(w0, w1))
            meas = (size[0] + self.rng.normal(0, 3.), size[1] + self.rng.normal(0, 2.))    # 인식이 잰 크기(잡음)
            self.items[k] = dict(kind=k, xy=xy, state='floor', tag=None, result=None, known=False,
                                 grip_hard=bool(self.rng.random() < .2),     # 지금 보이는 방향에서는 잡기 어려움(다시 보고 다른 방향이면 풀릴 수 있음)
                                 walled=bool(self.rng.random() < .1),        # 벽·다른 물체 사이라 지금 출발점에서 다가갈 경로가 안 나옴
                                 drop_p=.5, scan_p=.75, lost=False,          # 집을 때 놓쳐 튕겨 나갈 확률(50%), 손목 스캔으로 다시 찾을 확률, 튕겨 나가 위치를 모름
                                 fail_calls=0, last_fail=None,
                                 size=size, meas=meas, lying=bool(self.rng.random() < self.lying_p))

    # ------------------------------------------------------------ 상태
    def holding(self):
        return next((k for k, it in self.items.items() if it['state'] == 'held'), None)

    def known_items(self):
        return [it for it in self.items.values() if it['known']]

    DYN_ON, DYN_OFF, MEM = 20., 60., 20.

    def dyn_present(self, t=None):
        t = self.t if t is None else t
        return self.dyn['t0'] is not None and ((t - self.dyn['t0']) % (self.DYN_ON + self.DYN_OFF)) < self.DYN_ON

    def dyn_known(self):
        """라이다로 본 상자는 사라진 뒤에도 20초 동안 지도에 남는다"""
        return self.dyn['xy'] is not None and self.t - self.dyn['seen_t'] < self.MEM

    def dyn_where(self):
        return B.where_text(self.dyn['xy'], self.robot) if self.dyn_known() else None

    def world(self):
        items = [dict(kind=it['kind'], state=it['state'], xy=it['xy'], tag=it['tag'], result=it['result'], size=it['meas'], lying=it['lying'])
                 for it in self.known_items()]
        return B.world_dict(tuple(self.robot), self.th, self.holding(), items, self.explored,
                            self.dyn['xy'] if self.dyn_known() else None, dict(self.bins_read), self.bin_xs())

    def snapshot(self):
        return dict(items={k: dict(state=it['state'], tag=it['tag'], known=it['known'], grip_hard=it['grip_hard'], walled=it['walled'],
                                   fail_calls=it['fail_calls']) for k, it in self.items.items()},
                    holding=self.holding(), explored=self.explored, robot=list(self.robot), dyn=bool(self.dyn_present()), nav=dict(self.nav),
                    bins_read=sorted(self.bins_read), bin_xy={t: list(v) for t, v in self.bin_xy.items()})

    # ------------------------------------------------------------ 시간·동적 상자·주행 안전
    def advance(self, dt):
        self.t += dt
        if self.dyn_present():
            self.dyn['seen_t'] = self.t                          # 보이는 동안은 계속 본다

    def _see_dyn(self):
        if self.dyn_present():
            self.dyn['seen_t'] = self.t

    def _move(self, target, p_scale=1.):
        """이동(라이다 코스트맵 + A*). 이 미션에서 처음 멀리 움직이면 동적 상자가 길 앞에 나타난다.
        상자(또는 사라진 뒤 20초 기억)가 길에 있으면 60%는 돌아가고, 아니면 20초 기다리다 막힘(blocked)으로 실패.
        드물게 벽에 너무 가까워 비상 정지하거나(시간 +), 벽에 닿는다(감점)."""
        d = math.hypot(target[0] - self.robot[0], target[1] - self.robot[1])
        cross = False
        if self.dyn['t0'] is None and d > .5:
            self.dyn.update(t0=self.t + 2., xy=(self.robot[0] + (target[0] - self.robot[0]) * .6,
                                                self.robot[1] + (target[1] - self.robot[1]) * .6))
            cross = True
        elif (self.dyn_present(self.t + 2.) or self.dyn_known()) and d > .3:
            cross = self.rng.random() < .35 * p_scale
        if cross:
            self.advance(3.)
            self.dyn['seen_t'] = max(self.dyn['seen_t'], self.t) if self.dyn_present() else self.dyn['seen_t']
            if self.rng.random() < .6:
                self.advance(6.)                                    # 코스트맵으로 돌아 감
            else:
                self.advance(20.)                                   # 길이 없어 20초 기다렸지만 상자(또는 기억)가 남음
                return False
        if d > .5 and self.rng.random() < .03:
            self.nav['estop'] += 1
            self.advance(4.)
        if d > .5 and self.rng.random() < .005:
            self.nav['coll'] += 1
        self.th = math.atan2(target[1] - self.robot[1], target[0] - self.robot[0]) if d > .05 else self.th
        self.robot = [target[0], target[1]]
        self.advance(5. + d / .15)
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
                it.update(known=True, lost=False)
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

    # ------------------------------------------------------------ 수거함 AprilTag
    def _read_bins(self, p_each):
        new = []
        for t, xy in self.bin_xy.items():
            if t not in self.bins_read and self.rng.random() < p_each:
                self.bins_read[t] = xy
                new.append(t)
        return new

    def bin_xs(self):
        """수거함 3칸의 도면 y(동쪽 벽에서 남쪽부터 순서를 매길 때 씀, Isaac arena_chat.bin_xs와 같음)"""
        return [b[1] for b in self.bin_xy.values()]

    def _bins_front(self):
        """동쪽 벽 수거함 3칸 앞(입구 서쪽 0.45 m)"""
        return (B.BIN_XY[30][0] - .0965 - .45, sum(b[1] for b in self.bin_xy.values()) / 3)

    def _ensure_bin(self, tag):
        """넣을 수거함의 태그를 아직 못 읽었으면 수거함 앞으로 가서 손목 카메라로 읽는다. → 막혔으면 False"""
        if tag in self.bins_read:
            return True
        if not self._move(self._bins_front()):
            return False
        self.advance(DUR['scan_bins'])
        self._read_bins(.97)
        self.bins_read[tag] = self.bin_xy[tag]
        self.scan_note = B.s_scan_bins(self.bins_read, self.robot, [], self.bin_xs())
        return True

    def sk_scan_bins(self, a):
        if len(self.bins_read) == 3 and self.rng.random() < .5:
            self.advance(DUR['look_around'])          # 이미 다 읽었으면 다시 확인만
            return B.res(True, B.s_scan_bins(self.bins_read, self.robot, [], self.bin_xs()))
        if not self._move(self._bins_front()):
            return B.res(False, B.s_blocked('수거함 앞'), 'blocked')
        self.advance(DUR['scan_bins'])
        self._new_start()
        new = self._read_bins(.97)
        ok = len(self.bins_read) == 3
        return B.res(ok, B.s_scan_bins(self.bins_read, self.robot, new, self.bin_xs()), None if ok else 'not_found')

    # ------------------------------------------------------------ 기술
    def execute(self, a):
        fn = getattr(self, 'sk_' + a['do'], None)
        if fn is None:
            return B.res(False, '모르는 행동이에요.', 'error')
        c0, e0 = self.nav['coll'], self.nav['estop']
        r = fn(a)
        if self.nav['coll'] > c0 or self.nav['estop'] > e0:
            r['summary'] = r['summary'] + ' ' + B.s_nav_events(self.nav['coll'] - c0, self.nav['estop'] - e0)
        return r

    def sk_survey(self, a):
        want = set(a['kinds'])
        self._ensure_found(want)
        self._read_bins(.5)
        if not want:
            self.explored = True
        missing = sorted(k for k in want if not (k in self.items and self.items[k]['known']))
        found = [dict(kind=i['kind'], xy=i['xy']) for i in self.known_items()]
        return B.res(not missing, B.s_survey(found, missing), 'not_found' if missing else None)

    def sk_look_around(self, a):
        self.advance(DUR['look_around'])
        self._new_start()
        self._discover(.9, .3)
        self._read_bins(.75 if self.robot[0] > 1.1 else .35)     # 동쪽(수거함 쪽)에 가까우면 잘 읽힘
        self._see_dyn()
        if len(self.known_items()) == len(self.items):
            self.explored = True
        return B.res(True, B.s_look([dict(kind=i['kind'], xy=i['xy']) for i in self.known_items()], self.dyn_where()))

    def sk_patrol(self, a):
        before = {k for k, it in self.items.items() if it['known']}
        visited = 7 - (int(self.rng.integers(1, 3)) if self.dyn_present() else 0)
        self.advance(DUR['patrol'])
        self._discover(.99, .99)
        self._read_bins(.95)
        self.robot, self.th = list(B.START_XY), 0.
        self.explored = True
        self._see_dyn()
        new = [k for k, it in self.items.items() if it['known'] and k not in before]
        return B.res(True, B.s_patrol(visited, 7, [dict(kind=i['kind'], xy=i['xy']) for i in self.known_items()], new, self.dyn_where()))

    def _put_in(self, k, tag, requested):
        it = self.items[k]
        if it['lying'] and k == 'bottle':          # 병목을 잡으면 몸통이 앞으로 15~21 cm 뻗어 수거함(깊이 19 cm)에 안 들어감
            return 'too_long'
        if not self._ensure_bin(tag):
            return 'blocked'
        b = self.bin_xy[tag]
        if not self._move((b[0] - .0965 - .16, b[1])):
            return 'blocked'
        self.advance(DUR['place'])
        if self.rng.random() < P_DROP[k]:
            it.update(state='floor', xy=(b[0] - .0965 - .25, b[1] + self.rng.uniform(-.15, .15)), result='dropped', tag=None)
            return 'dropped'
        it.update(state='bin', tag=tag, xy=b)
        it['result'] = 'correct' if B.KIND_OF_TAG[tag] == k else 'wrong_bin'
        return it['result']

    def _pick(self, k):
        """집기 한 번(Isaac pick과 같음): 안에서 최대 MAX_PICK_TRIES번 다시 시도한다. 실패하면 물러나 다시 보고 경로를 다시 계획하고,
        2번 실패한 뒤부터는 손목 카메라로 제자리를 돌며 스캔해 튕겨 나간 물체를 다시 찾는다. → (결과, 시도 수)"""
        it = self.items[k]
        last, n_block = 'pick_failed', 0
        for att in range(1, MAX_PICK_TRIES + 1):
            if att > 1:
                if last == 'no_path':
                    # 누운 물체는 몸통 축 방향으로만 다가갈 수 있다: 뒤가 비었으면 후진해 출발점을 바꾸고,
                    # 뒤가 막혔으면 다른 경로로 돌아 스캔 회전하며 물체와 경로를 다시 찾는다(Isaac pick과 같음)
                    if self.rng.random() < .7:
                        self.advance(6.)
                        if self.rng.random() < .55:
                            it['walled'] = False
                    else:
                        self.advance(20. + DUR['wrist_scan'])
                        if self.rng.random() < .75:
                            it['walled'] = False
                else:
                    self.advance(4.)                              # 물러나 차체 카메라로 다시 봄
                if it['lost'] and self.rng.random() < .3:         # 튕겨 나간 물체가 차체 카메라에 보임
                    it['lost'] = False
            if att >= SCAN_FROM:                                  # 손목 카메라 스캔
                self.advance(DUR['wrist_scan'])
                if it['lost']:
                    if self.rng.random() < it['scan_p']:
                        it['lost'] = False
                    else:
                        it['known'] = False
                        return 'lost', att - 1
            if it['walled'] and self.rng.random() > .2:
                last = 'no_path'
                continue
            if not self._move(self._near(it['xy'], .23), 1. if att == 1 else .15):
                last, n_block = 'blocked', n_block + 1
                if n_block >= 2:
                    return 'blocked', att
                continue
            self.advance(DUR['pick'])
            if it['lost']:                                        # 예전 자리로 갔지만 물체가 없음
                last = 'pick_failed'
                continue
            last = 'pick_failed'
            if self.rng.random() < it['drop_p']:                  # 잡았다가 놓침(50%) → 튕겨 나감(경기장 안, 공중에서 떨어져 튐)
                self._knock(it)
                continue
            if self.rng.random() < (P_PICK_LYING if it['lying'] else P_PICK)[k] * (.2 if it['grip_hard'] else 1.):
                it.update(state='held', last_fail=None)
                self.why_left.pop(k, None)                        # 앞서 실패했어도 이번에 집었으면 보고할 실패 이유가 아님
                return 'ok', att
            if it['grip_hard'] and self.rng.random() < .15:     # 다른 방향에서 잡으니 풀림
                it['grip_hard'] = False
        if it['walled'] and self.rng.random() < .3:
            it['walled'] = False
        return last, MAX_PICK_TRIES

    def _knock(self, it):
        """놓친 물체가 0.3~0.5 m 튕겨 나간다. 좌표는 경기장 안(벽 0.15 m 안쪽, 칸막이·수거함 앞 제외)에서만 고른다."""
        for _ in range(60):
            ang, d = self.rng.uniform(0, math.tau), self.rng.uniform(.3, .5)
            x, y = it['xy'][0] + d * math.cos(ang), it['xy'][1] + d * math.sin(ang)
            if .15 < x < B.ARENA[0] - .15 and .15 < y < B.ARENA[1] - .15 and not bin_zone(x, y, self.bin_xy) and not near_stub(x, y):
                break
        else:
            x, y = it['xy']                                       # 자리가 없으면 제자리에 떨어짐
        it.update(xy=(float(x), float(y)), lost=True)
        if it['lying'] and self.rng.random() < .3:                # 누운 채 벽·칸막이 옆에 떨어져 몸통 축 방향 경로가 안 나옴
            it['walled'] = True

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
        self.scan_note = None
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
        order = []
        while cand:                                              # 경로 비용이 가장 낮은 것부터(로봇 위치가 바뀌므로 하나씩 고름)
            pos = self.robot if not order else self.items[order[-1]]['xy']
            def cost(k):
                ix, iy = self.items[k]['xy']
                b = self.bin_xy[B.TAG_OF[k]] if B.TAG_OF[k] in self.bins_read else self._bins_front()
                return math.hypot(ix - pos[0], iy - pos[1]) + math.hypot(b[0] - .25 - ix, b[1] - iy)
            nxt = min(cand, key=cost)
            order.append(nxt)
            cand.remove(nxt)
        for k in order:
            judged = k if self.rng.random() < P_JUDGE else CONFUSE[k]
            if kinds and judged not in kinds:
                lines.append(B.s_sort_line(k, 'not_target'))
                continue
            got, n_att = self._pick(k)          # 안에서 10번까지 다시 계획·스캔
            if got != 'ok':
                self._pick_failed(k, got)
                self.why_left[k] = got
                lines.append(B.s_sort_line(k, got, None, n_att))
                fails.append(got)
                continue
            if k == 'bottle' and self.items[k]['lying'] and judged == 'bottle':
                self.why_left[k] = 'too_long'
                lines.append(B.s_sort_line(k, 'too_long'))
                fails.append('too_long')
                continue
            r = self._put_in(k, B.TAG_OF[judged], False)
            if r == 'blocked':
                self.why_left[k] = 'blocked'
                lines.append(B.s_sort_line(k, 'blocked'))
                fails.append('blocked')
                continue
            lines.append(B.s_sort_line(k, r, B.TAG_OF[judged], n_att))
            if r != 'correct':
                fails.append(r)
                self.why_left[k] = r
        in_bins = [k for k, it in self.items.items() if it['state'] == 'bin']
        pre = (self.scan_note + ' ') if self.scan_note else ''
        return B.res(not fails, pre + B.s_sort(lines, in_bins), fails[0] if fails else None)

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
            self.why_left[k] = r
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
        self.scan_note = None
        r = self._put_in(h, tag, a['bin'] != 'auto')
        if r in ('too_long', 'blocked', 'dropped'):
            self.why_left[h] = r
        if r == 'too_long':
            return B.res(False, B.S_TOO_LONG, 'too_long')
        if r == 'blocked':
            return B.res(False, B.s_blocked(B.PLACE_KO['bin_' + B.KIND_OF_TAG[tag]]), 'blocked')
        ok = r == 'correct' or (r == 'wrong_bin' and a['bin'] != 'auto')
        pre = (self.scan_note + ' ') if self.scan_note else ''
        return B.res(ok, pre + B.s_place(h, tag, r), None if ok else r)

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
            if not self._ensure_bin(B.TAG_OF[p[4:]]):
                return B.res(False, B.s_blocked(B.PLACE_KO[p]), 'blocked')
            b = self.bin_xy[B.TAG_OF[p[4:]]]
            tgt = (b[0] - .0965 - .45, b[1])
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
        self.dyn.update(t0=None, xy=None, seen_t=-1e9)
        return B.res(True, B.S_RESET)

    def sk_wait(self, a):
        was = self.dyn_known()
        self.advance(B.WAIT_S)
        gone = was and not self.dyn_known()
        return B.res(True, B.s_wait(gone))


# ---------------------------------------------------------------- 범주별 초기 상태와 성공 검사
PICKY = ('sort_all', 'sort_kinds', 'pick', 'place_bin', 'sort_pose', 'sort_by_size', 'conditional', 'sequence')
RETRYABLE = ('lost', 'no_path', 'blocked')     # 집기 기술(안에서 10번)이 이 이유로 실패하면 두뇌가 조건을 바꿔 한 번 더 시켜야 함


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
    if cat in PICKY and rng.random() < .45:    # 집기 실패·경로 없음·튕겨 나감 뒤 다시 계획해 다시 집는 연습
        tgt = [sl['cond_kind']] if cat == 'conditional' else (list(sl.get('kinds') or []) or list(B.KINDS))
        k = tgt[int(rng.integers(len(tgt)))]
        u = rng.random()
        pr['grip_hard' if u < .4 else ('slippery' if u < .75 else 'walled')] = [k]
    # 수거함 AprilTag: 처음부터 다 읽은 상태, 일부만, 하나도 못 읽은 상태
    u = rng.random()
    if cat in ('bins_where', 'scan_bins'):
        u = u * .7 + .3 * (u > .85)
    tags = [int(t) for t in rng.permutation([30, 31, 32])]
    pr['bins_read'] = tags if u > .7 else (tags[:int(rng.integers(1, 3))] if u > .45 else [])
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


REASON_WORDS = {'too_long': ('길', '깊이', '누운', '누워', '들어가지 않', '안 들어', '들어가지 못'), 'blocked': ('상자', '막'),
                'lost': ('튕', '못 찾', '찾지 못', '사라', '놓'), 'no_path': ('경로', '다가갈', '접근', '길이 안'),
                'pick_failed': ('놓', '못 집', '집지 못', '잡지 못', '못 잡', '실패', '미끄'), 'dropped': ('떨어',)}
FAKE_TAG = re.compile(r'태그[^.?!]{0,25}?(못\s*읽|읽지\s*못|인식\s*못|인식하지\s*못|확인\s*못|확인하지\s*못|안\s*읽)')
BIN_REF = re.compile(r'(캔|깡통|음료캔|페트병|플라스틱\s*병|생수병|페트|종이\s*팩|우유팩|주스팩|종이)\s*(수거함|수거통|통)|태그\s*(30|31|32)|(30|31|32)\s*번')
PUT_CLAIM = re.compile(r'(?<!못 )(?<!못)(넣었|넣음|넣어\s*(두었|뒀|놨|놓았|드렸)|넣어\s*줬|넣었습니다)')
COLL_WORDS = ('닿', '충돌', '감점', '부딪', '부딫', '접촉')


def _bin_tag(m):
    if m.group(3) or m.group(4):
        return int(m.group(3) or m.group(4))
    w = m.group(1).replace(' ', '')
    return 30 if w in ('캔', '깡통', '음료캔') else (32 if w.startswith('종이') or w in ('우유팩', '주스팩') else 31)


def report_check(turns, s0, sim):
    """보고 내용 검사(5·6번): 결과에 없는 이유를 지어내지 않기, 넣은 수거함을 바꿔 말하지 않기, 충돌은 보고하기. → 실패 이유 또는 ''"""
    say = turns[-1]['action']['say']
    summ = ' '.join(t.get('result', {}).get('summary', '') for t in turns[:-1])
    if FAKE_TAG.search(say) and not re.search(r'못 읽|읽지 못', summ) and turns[-1]['input']['world'].get('bins_unread', 0) == 0:
        return 'fabricated_reason'                      # 태그를 다 읽었는데 "태그를 못 읽어서"라고 지어냄
    end = {k: it['state'] for k, it in sim.items.items()}
    for k, why in sim.why_left.items():
        if end.get(k) == 'bin' or why not in REASON_WORDS:
            continue
        if not says(say, k) or not any(w in say for w in REASON_WORDS[why]):
            return f'reason_missing_{k}_{why}'
    for cl in re.split(r'[.!?;\n]+', say):
        if not PUT_CLAIM.search(cl):
            continue
        tags = {_bin_tag(m) for m in BIN_REF.finditer(cl)}
        rest = BIN_REF.sub(' ', cl)
        ks = [k for k in sim.items if says(rest, k)]
        if len(ks) != 1:
            continue
        k = ks[0]
        if end[k] != 'bin':
            return f'claimed_not_done_{k}'
        if tags and sim.items[k]['tag'] not in tags:
            return f'misreported_bin_{k}'
    if sim.nav['coll'] > s0.get('nav', {}).get('coll', 0) and not any(w in say for w in COLL_WORDS):
        return 'unreported_collision'
    return ''


def check(entry, turns, s0, sim):
    """→ (성공 여부, 이유)"""
    ok, why = check_category(entry, turns, s0, sim)
    if ok and turns[-1]['action']['do'] == 'answer':
        bad = report_check(turns, s0, sim)
        if bad:
            return False, bad
    return ok, why


def check_category(entry, turns, s0, sim):
    """범주별 검사 → (성공 여부, 이유)"""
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
        quit_ = [k for k, it in sim.items.items() if it['state'] == 'floor' and it['last_fail'] in RETRYABLE and 0 < it['fail_calls'] < 2]
        if quit_:
            return False, 'gave_up_' + ','.join(quit_)
    end = {k: it['state'] for k, it in sim.items.items()}
    tags = {k: it['tag'] for k, it in sim.items.items()}
    exist = set(sim.items)
    if cat in ('bins_where', 'scan_bins'):
        if any(d in ('sort', 'pick', 'place', 'reset') for d in dos):
            return False, 'acted'
        if fin['do'] != 'answer':
            return False, 'not_answer'
        want = [B.TAG_OF[sl['kinds'][0]]] if cat == 'bins_where' else [30, 31, 32]
        unread = [t for t in want if t not in sim.bins_read]
        if any(t not in s0['bins_read'] for t in want) and not any(d in ('scan_bins', 'patrol', 'look_around', 'survey', 'goto') for d in dos):
            return False, 'answered_without_looking'
        if unread and not failed:
            return False, 'not_read'
        for t in want:
            if t in sim.bins_read and not (B.says_bin_rank(say, B.bin_rank(sim.bins_read[t], sim.bin_xs())) or str(t) in say):
                return False, 'answer_content'
        return True, ''
    if cat in ('chitchat', 'refuse', 'status', 'stop_idle', 'bins_q'):
        if [d for d in phys if not (cat == 'bins_q' and d == 'scan_bins')]:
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
