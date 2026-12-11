"""Isaac 경기장 대화형 실행.

사용자가 보낸 한국어 메시지 → robot_brain(GPT VLM 또는 규칙)이 기술 순서로 바꿈 → 로봇이 Isaac 안에서 수행.
메시지는 127.0.0.1:<포트>(기본 47615)의 줄 단위 JSON으로 주고받는다. 클라이언트는 robot_chat.py.

기술: patrol(순찰), survey(못 찾은 쓰레기 찾기), look_around(제자리 둘러보기), sort(분리수거, 종류 지정 가능),
      pick(집어 들기), place(수거함·바닥에 놓기), find(그 물체 앞으로 가서 보여 주기), goto(시작·가운데·수거함 앞),
      reset(쓰레기·상자 새로 배치), stop(멈춤).
작업 중에 "멈춰"가 오면 다음 갱신에서 멈추고, "지금 뭐 해?" 같은 상태 질문은 바로 답한다. 다른 메시지는 끝난 뒤 처리한다.
작업마다 영상 프레임을 <기록>/tasks/NNN/에 저장하고 끝나면 2배속 mp4로 묶는다.
"""
import json
import math
import queue
import socket
import subprocess
import threading
import time
import traceback
from collections import deque

import numpy as np
from pxr import Gf, UsdGeom

import arena_mission as AM
import brain_agents as BA
import brain_io as B
import robot_brain as RB

KIND_KO = AM.KIND_KO
RESULT_KO = {'correct': '맞는 수거함에 넣음', 'wrong_bin': '다른 수거함에 들어감', 'dropped': '수거함 밖으로 떨어짐',
             'place_failed': '수거함까지 못 감', 'not_target': '요청한 종류가 아니라고 판단해 그대로 둠', 'skipped': '건너뜀',
             'slipped': '옮기다 손에서 빠져 바닥에 떨어짐',
             'pick_failed': '집기 실패'}
TASK_KO = dict(patrol='순찰', survey='쓰레기 찾기', look_around='둘러보기', sort='분리수거', pick='집기', place='놓기',
               find='찾아가기', goto='이동', reset='재배치', wait='기다리기', scan_bins='수거함 태그 읽기')


class ChatServer:
    def __init__(self, port, log_path):
        self.inq = queue.Queue()
        self.conns, self.lock, self.log_path, self.hello = [], threading.Lock(), log_path, ''
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('127.0.0.1', port))
        self.sock.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            c, _ = self.sock.accept()
            with self.lock:
                self.conns.append(c)
            if self.hello:
                self._send(c, dict(type='robot', text=self.hello))
            threading.Thread(target=self._read, args=(c,), daemon=True).start()

    def _read(self, c):
        try:
            for line in c.makefile('r', encoding='utf-8'):
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(m.get('text', '')).strip():
                    self.inq.put((m.get('id') or f'm{time.time():.3f}', m['text'].strip()))
        except OSError:
            pass
        with self.lock:
            if c in self.conns:
                self.conns.remove(c)

    def _send(self, c, rec):
        try:
            c.sendall((json.dumps(rec, ensure_ascii=False) + '\n').encode())
            return True
        except OSError:
            return False

    def say(self, kind, text, **kw):
        rec = dict(type=kind, text=text, t=round(time.time(), 2), **kw)
        if kind != 'done':
            print(f'[chat] {kind}: {text}', flush=True)
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
        with self.lock:
            self.conns = [c for c in self.conns if self._send(c, rec)]


def serve(app, timeline, args, out, T):
    st, S = T.st, AM.S
    ox, oy = T.ox, T.oy
    srv = ChatServer(args.chat_port, out / 'chat.jsonl')
    history, pending = [], deque()
    state = dict(explored_all=False, task=None, task_ko='', n_task=0)
    p0, q0 = T.body.get_world_poses()
    p0, q0 = p0.numpy()[0].astype(float), q0.numpy()[0].astype(float)
    x0, y0, th0 = T.pose()
    TAG_OF = {b['kind']: t for t, b in S['bins'].items()}
    mrng = np.random.default_rng((args.seed or 0) + 31337)
    for it in S['items']:            # 인식이 잰 크기(길이·폭 mm, 잡음은 물체마다 고정)
        it['meas'] = (it['dims'][0] * 1000 + mrng.normal(0, 3.), (it['dims'][1] + it['dims'][2]) * 500 + mrng.normal(0, 2.))
    st['record'] = False
    st['seed'] = args.seed
    # 해석기
    if args.brain == 'qwen':
        if T.client is None or not getattr(args, 'brain_ckpt', None):
            raise SystemExit('--brain qwen에는 --mission-planner qwen과 --brain-ckpt가 필요합니다')
        make_agent = lambda: BA.QwenAgent(T.client, think=not getattr(args, 'brain_fast', False))    # noqa: E731
    elif args.brain == 'gpt':
        ledger = BA.Ledger(key=f'chat-live:{args.brain_model}', budget=args.brain_budget, run=str(out))
        gpt = BA.GptAgent(args.brain_model, args.brain_effort, ledger, usage_path=out / 'brain_usage.jsonl')
        make_agent = lambda: gpt                                                                 # noqa: E731
    else:
        make_agent = BA.RuleAgent
    label = make_agent().label

    if not args.headless:   # GUI 화면은 경기장 위 카메라로
        try:
            from omni.kit.viewport.utility import get_active_viewport
            get_active_viewport().camera_path = '/World/Cameras/MissionTop'
        except Exception as e:
            print('[chat] viewport camera not set:', e, flush=True)
    for _ in range(30):
        T.arm_go(T.HP, T.HPI, AM.OPEN, 1)

    # ---------------------------------------------------------------- 상태(로봇이 아는 것만)
    def rel(p):
        """시뮬 세계 좌표 → 두뇌·대화에 보이는 도면 좌표(m). 도면은 시뮬 1세트를 반시계 90° 돌린 것:
        도면 x = 시뮬 y, 도면 y = 1.862 − 시뮬 x (원점은 도면 남서 기둥). 수거함은 도면 동쪽 벽"""
        rx, ry = float(p[0]) - ox, float(p[1]) - oy
        return (ry, 1.862 - rx)

    def from_rel(q):
        """도면 좌표 → 시뮬 세계 좌표"""
        return (ox + 1.862 - q[1], oy + q[0])

    def holding():
        return next((it for it in S['items'] if it['state'] == 'held'), None)

    def known_items():
        out_ = []
        for it in S['items']:
            if it['name'] not in T.found:
                continue
            c = T.item_center(it)
            tag = T.where(it) if it['state'] == 'bin' else None
            out_.append(dict(kind=it['kind'], state=it['state'], xy=rel(c), tag=tag, result=it.get('result'), size=it['meas'],
                             lying=bool(it['state'] == 'floor' and T.is_lying(it))))
        return out_

    def dyn_xy():
        D = st['dyn']
        return rel(D['krect'][:2]) if D['known'] and D['krect'] else None

    def world():
        x, y, th = T.pose()
        h = holding()
        return B.world_dict(rel((x, y)), th - math.pi / 2, h['kind'] if h else None, known_items(),
                            state['explored_all'] or len(T.found) == len(S['items']), dyn_xy(), bins_read(), bin_xs())

    def bins_read():
        return {t: rel(xy) for t, xy in st['bins_read'].items()}

    def bin_xs():
        """도면 동쪽 벽 수거함 3칸의 도면 y(남쪽부터 순서를 매길 때 씀)"""
        return [rel((b['x'], b['y']))[1] for b in S['bins'].values()]

    def scan_note(before):
        """이번 기술에서 새로 읽은 태그가 있으면 결과 앞에 붙일 문장"""
        new = [t for t in st['bins_read'] if t not in before]
        return (B.s_scan_bins(bins_read(), rel(T.pose()[:2]), new, bin_xs()) + ' ') if new else ''

    def cams():
        ims = []
        for a in S['anns'][1:]:
            d = a.get_data()
            ims.append(np.asarray(d)[:, :, :3].astype(np.uint8) if d is not None and getattr(d, 'size', 0) else None)
        return ims

    def dyn_where():
        d = dyn_xy()
        return B.where_text(d, rel(T.pose()[:2])) if d else None

    def found_list():
        return [dict(kind=i['kind'], xy=i['xy']) for i in known_items()]

    def status_text():
        w = world()
        known = ', '.join(f"{i['kind_ko']}({i['where']})" for i in w['known_items']) or '아직 없음'
        doing = f"지금 {state['task_ko']} 중이에요({st.get('caption', '')}). " if state['task'] else '지금은 쉬고 있어요. '
        return doing + f"찾은 쓰레기: {known}. 로봇 위치: {w['robot']['area']}."

    # ---------------------------------------------------------------- 실행 보조
    def think(fn):
        box = {}

        def run():
            try:
                box['r'] = fn()
            except Exception as e:
                box['e'] = e
        th = threading.Thread(target=run, daemon=True)
        th.start()
        while th.is_alive():
            T.step()
        if 'e' in box:
            raise box['e']
        return box['r']

    def poll():
        while True:
            try:
                mid, text = srv.inq.get_nowait()
            except queue.Empty:
                return
            srv.say('user', text, ref=mid)
            if RB.is_stop(text):
                st['cancel'] = True
                pending.clear()
                srv.say('robot', '네, 멈출게요.', ref=mid)
                srv.say('done', '', ref=mid)
            elif RB.is_status(text):
                srv.say('robot', status_text(), ref=mid)
                srv.say('done', '', ref=mid)
            else:
                pending.append((mid, text, True))
                srv.say('robot', '지금 하던 일을 마치고 이어서 할게요.', ref=mid)

    def begin_task(text):
        state['n_task'] += 1
        d = out / 'tasks' / f"{state['n_task']:03d}"
        (d / 'frames').mkdir(parents=True, exist_ok=True)
        st.update(frame_dir=d / 'frames', nframe=0, record=True, command=text, poll=poll, cancel=False)
        state['task'] = True
        if getattr(args, 'dyn_mode', 'random') == 'mission':      # 미션(이 메시지의 작업)마다 동적 상자 한 번
            T.dyn_arm()
            st['dyn']['t_ready'] = T.timeline.get_current_time() + 2.
        return d

    def end_task(d, skills):
        st.update(record=False, poll=None, cancel=False)
        if getattr(args, 'dyn_mode', 'random') == 'mission':
            T.dyn_disarm()
        state['task'] = None
        name = d.parent / (d.name + '_' + '+'.join(dict.fromkeys(skills))[:40] + '.mp4')
        if st['nframe'] > 10:
            subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', '30', '-i', str(d / 'frames' / '%05d.jpg'),
                              '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', str(name)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def floor_items(kinds=None):
        return [it for it in S['items'] if it['name'] in T.found and it['state'] == 'floor' and (not kinds or it['kind'] in kinds)]

    def ensure_found(kinds):
        want = set(kinds)
        if want and all(any(i['kind'] == k and i['name'] in T.found for i in S['items']) for k in want):
            return True
        if not want and state['explored_all']:
            return True
        ok, full = T.explore(want or None)
        if full or len(T.found) == len(S['items']):
            state['explored_all'] = True
        return ok

    def free_near(pt):
        occ = T.occupancy()
        d = (T.X - pt[0]) ** 2 + (T.Y - pt[1]) ** 2
        d[occ] = 1e9
        i = np.unravel_index(np.argmin(d), d.shape)
        return float(T.X[i]), float(T.Y[i])

    # ---------------------------------------------------------------- 기술(결과 문장은 brain_io 공용)
    def sk_survey(a):
        want = set(a['kinds'])
        st['caption'] = '쓰레기 찾는 중'
        ensure_found(want)
        if not want:
            state['explored_all'] = True
        T.hold(.5)
        missing = sorted(k for k in want if not any(i['kind'] == k and i['name'] in T.found for i in S['items']))
        return B.res(not missing, B.s_survey(found_list(), missing), 'not_found' if missing else None)

    def sk_look_around(a):
        st['caption'] = '제자리에서 둘러보기'
        st['explore'] = T.detect
        try:
            T.scan(full=True)
        finally:
            st['explore'] = None
        if len(T.found) == len(S['items']):
            state['explored_all'] = True
        return B.res(True, B.s_look(found_list(), dyn_where()))

    def sk_patrol(a):
        before = set(T.found)
        pts = [(ox + vx, oy + vy) for vx, vy in T.VIEWPOINTS]
        route, cur = [], T.pose()[:2]
        while pts:
            nxt = min(pts, key=lambda p: math.hypot(p[0] - cur[0], p[1] - cur[1]))
            pts.remove(nxt)
            route.append(nxt)
            cur = nxt
        st['explore'] = T.detect
        visited = 0
        try:
            for k, vp in enumerate(route, 1):
                if T.occupancy()[T.cell(vp)]:
                    continue
                st['caption'] = f'순찰 중: 관측 지점 {k}/{len(route)}'
                if T.nav_to(vp):
                    visited += 1
                T.scan(full=True, rate=1.0)
            st['caption'] = '순찰 끝: 시작 위치로 돌아가는 중'
            T.nav_to((x0, y0))
            T.face(th0)
        finally:
            st['explore'] = None
        state['explored_all'] = True
        new = [i['kind'] for i in S['items'] if i['name'] in T.found and i['name'] not in before]
        return B.res(True, B.s_patrol(visited, len(route), found_list(), new, dyn_where()))

    def place_held(bin_):
        it = holding()
        if it is None:
            return B.res(False, B.S_NOTHING_HELD, 'nothing_held')
        lying_held = bool((it.get('G') or {}).get('lying'))
        if bin_ == 'floor':
            G = it.get('G') or T.grasp_of(it)
            st['caption'] = f"{KIND_KO[it['kind']]} 내려놓기"
            T.arm_go((G['stand'], 0., G['z'] + .01), G['pitch'], AM.CLOSED, 10)
            T.arm_grip(AM.OPEN, 8)
            T.hold(.5)
            T.arm_go((G['stand'] - .04, 0., G['z'] + .10), G['pitch'], AM.OPEN, 8)
            T.arm_go(T.HP, T.HPI, AM.OPEN, 10)
            T.backoff(.2)
            c = T.item_center(it)
            it['state'], it['xy0'] = 'floor', (float(c[0]), float(c[1]))
            return B.res(True, B.s_place_floor(it['kind'], B.area_name(*rel(c))))
        if lying_held and it['kind'] == 'bottle':
            return B.res(False, B.S_TOO_LONG, 'too_long')
        tag = TAG_OF[it['kind'] if bin_ == 'auto' else bin_]
        if tag not in st['bins_read'] and T.scan_bins(want=tag) is None:
            return B.res(False, B.s_blocked('수거함 앞'), 'blocked')
        pl = T.place(it, tag)
        T.hold(1.)
        if pl.get('why') == 'slipped':                 # 옮기는 중 손에서 빠져 바닥에 있음
            c = T.item_center(it)
            it['state'], it['xy0'], it['kxy'], it['result'] = 'floor', (float(c[0]), float(c[1])), (float(c[0]), float(c[1])), 'slipped'
            T.dlog('place', item=it['kind'], target_tag=tag, landed_tag=None, result='slipped', by='chat', **pl)
            return B.res(False, B.s_place(it['kind'], tag, 'slipped'), 'dropped')
        got = T.where(it)
        it['state'] = 'bin' if got else ('held' if not pl['ok'] else 'floor')
        it['result'] = 'place_failed' if not pl['ok'] else ('correct' if got is not None and S['bins'][got]['kind'] == it['kind']
                        else ('wrong_bin' if got is not None else 'dropped'))
        T.dlog('place', item=it['kind'], target_tag=tag, landed_tag=got, result=it['result'], by='chat', **pl)
        if not pl['ok']:
            return B.res(False, B.s_blocked(B.PLACE_KO['bin_' + S['bins'][tag]['kind']]) if st.get('blocked') else B.s_place(it['kind'], tag, 'place_failed'),
                         'blocked' if st.get('blocked') else 'place_failed')
        ok = it['result'] == 'correct' or (it['result'] == 'wrong_bin' and bin_ != 'auto')
        return B.res(ok, B.s_place(it['kind'], tag, it['result']), None if ok else it['result'])

    def sk_place(a):
        before = set(st['bins_read'])
        r = place_held(a['bin'])
        r['summary'] = scan_note(before) + r['summary']
        return r

    def sk_scan_bins(a):
        before = set(st['bins_read'])
        got = T.scan_bins()
        if got is None:
            return B.res(False, B.s_blocked('수거함 앞'), 'blocked')
        ok = len(st['bins_read']) == len(S['bins'])
        return B.res(ok, B.s_scan_bins(bins_read(), rel(T.pose()[:2]), [t for t in st['bins_read'] if t not in before], bin_xs()),
                     None if ok else 'not_found')

    def sk_sort(a):
        before = set(st['bins_read'])
        r = sort_(a)
        r['summary'] = scan_note(before) + r['summary']
        return r

    def sort_(a):
        kinds = set(a['kinds']) or None
        lines, fails = [], []
        h = holding()
        if h is not None and (not kinds or h['kind'] in kinds):
            r = place_held('auto')
            lines.append(B.s_sort_line(h['kind'], h.get('result') or r.get('reason') or 'place_failed', TAG_OF[h['kind']]))
            if not r['ok']:
                fails.append(r.get('reason'))
        st['caption'] = '분리수거할 쓰레기 찾는 중'
        ensure_found(kinds or set())
        cand = [i for i in floor_items() if not kinds or i['kind'] in kinds or AM.PL.CONFUSE.get(i['kind']) in kinds]
        if not cand:
            if lines:
                return B.res(not fails, B.s_sort(lines, [i['kind'] for i in S['items'] if i['state'] == 'bin']), fails[0] if fails else None)
            return B.res(False, B.s_sort_none(sorted(kinds or [])), 'not_found')
        res = T.sort_items(kinds=kinds)
        for r in res:
            lines.append(B.s_sort_line(r['kind'], r['result'], r.get('target_tag'), r.get('attempts', 1)))
            if r['result'] not in ('correct', 'not_target'):
                fails.append(r['result'])
        T.arm_go(T.HP, T.HPI, AM.OPEN, 4)
        in_bins = [i['kind'] for i in S['items'] if i['state'] == 'bin']
        return B.res(not fails, B.s_sort(lines, in_bins), fails[0] if fails else None)

    def sk_pick(a):
        h = holding()
        if h is not None:
            return B.res(False, f"이미 {B.eul(KIND_KO[h['kind']])} 들고 있어요.", 'already_holding')
        kinds = a['kinds']
        if not kinds:
            ensure_found(set())
            its = floor_items()
            if not its:
                return B.res(False, '집을 쓰레기를 찾지 못했어요.', 'not_found')
            x, y, _ = T.pose()
            kinds = [min(its, key=lambda i: math.hypot(T.item_center(i)[0] - x, T.item_center(i)[1] - y))['kind']]
        k = kinds[0]
        ensure_found({k})
        its = floor_items({k})
        if not its:
            return B.res(False, f'바닥에 있는 {B.eul(KIND_KO[k])} 찾지 못했어요.', 'not_found')
        it = its[0]
        it['tries'] = it.get('tries', 0) + 1
        r = T.pick(it)                               # 안에서 10번까지(2번 실패 뒤부터 손목 카메라 스캔) 다시 시도
        T.dlog('pick', item=it['kind'], tries=it['tries'], by='chat', **{x: v for x, v in r.items() if x != 'dir'})
        n = r.get('attempts', 1)
        if r['ok']:
            return B.res(True, B.s_pick(k, True, attempts=n))
        if r.get('why') == 'pick_failed':
            T.backoff(.2)
        why = r.get('why') if r.get('why') in ('blocked', 'no_path', 'lost') else 'pick_failed'
        return B.res(False, B.s_pick(k, False, why, n), why)

    def sk_find(a):
        if not a['kinds']:
            return B.res(False, '무엇을 찾을지 말씀해 주세요(캔, 페트병, 종이팩).', 'no_target')
        k = a['kinds'][0]
        ensure_found({k})
        it = next((i for i in S['items'] if i['kind'] == k and i['name'] in T.found), None)
        if it is None:
            return B.res(False, f'{B.eul(KIND_KO[k])} 찾지 못했어요.', 'not_found')
        if it['state'] != 'floor':
            w = f"수거함(태그 {T.where(it)}) 안" if it['state'] == 'bin' else '로봇이 들고 있음'
            return B.res(True, f'{KIND_KO[k]}는 {w}.')
        st['caption'] = f'{KIND_KO[k]} 앞으로 가는 중'
        c = T.item_center(it)
        pts = T.ring_plan(c, it['name'])
        if pts is None or not T.follow(pts, lambda: T.ring_plan(c, it['name'])):
            if st.get('blocked'):
                return B.res(False, B.s_blocked(f'{KIND_KO[k]} 앞'), 'blocked')
        x, y, _ = T.pose()
        T.face(math.atan2(c[1] - y, c[0] - x))
        st['caption'] = f'{KIND_KO[k]} 여기 있어요'
        T.hold(1.5)
        return B.res(True, B.s_find(k, B.area_name(*rel(c)), math.hypot(c[0] - x, c[1] - y)))

    def sk_goto(a):
        pl = a['place']
        yaw = None
        if pl == 'start':
            target, yaw = (x0, y0), th0
        elif pl == 'center':
            target = free_near(from_rel(B.CENTER_XY))
        elif pl.startswith('bin_'):
            tag = TAG_OF[pl[4:]]
            if tag not in st['bins_read'] and T.scan_bins(want=tag) is None:
                return B.res(False, B.s_blocked(B.PLACE_KO[pl]), 'blocked')
            b = S['bins'][tag]
            bx = st['bins_read'].get(tag, (b['x'], b['y']))[0]
            target, yaw = free_near((bx, b['y'] - .0965 - .45)), math.pi / 2
        else:
            return B.res(False, '어디로 갈지 말씀해 주세요(시작 위치, 가운데, 수거함 앞).', 'no_target')
        name = B.PLACE_KO[pl]
        st['caption'] = f'{B.ro(name)} 이동'
        ok = T.nav_to(target)
        if ok and yaw is not None:
            T.face(yaw)
        if not ok:
            return B.res(False, B.s_blocked(name) if st.get('blocked') else B.s_goto(name, False), 'blocked' if st.get('blocked') else 'error')
        return B.res(True, B.s_goto(name, True))

    def sk_wait(a):
        was = st['dyn']['known']
        st['caption'] = f'{B.WAIT_S:.0f}초 기다리는 중'
        T.hold(B.WAIT_S)
        return B.res(True, B.s_wait(was and not st['dyn']['known']))

    def sk_reset(a):
        st['caption'] = '쓰레기를 새로 배치하는 중'
        seed = int(time.time() * 1000) % 1000000
        rng = np.random.default_rng(seed)
        walls = [b for b in S['boxes'] if ox - .1 < b[0] < ox + 1.97 and oy - .1 < b[1] < oy + 2.31]
        lying = {it['kind']: bool(rng.random() < getattr(args, 'lying_p', .5)) for it in S['items']}
        lay = AM.random_layout(seed, ox, oy, S['start'], walls, S['bins'], [it['kind'] for it in S['items']], n_obst=0, lying=lying)
        if getattr(args, 'spots', False):
            lay['items'] = AM.spots_layout(seed, ox, oy, [it['kind'] for it in S['items']])
        T.drive(0., 0.)
        T.arm_go(T.HP, T.HPI, AM.OPEN, 6)
        T.body.set_world_poses(positions=[p0], orientations=[q0])
        T.body.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
        for it in S['items']:
            x, y, yaw, cst = lay['items'][it['kind']]
            h0, wx0, wy0 = AM.NOMINAL[it['kind']]
            sx, sy, sz = it['dims'][1] / wx0, it['dims'][2] / wy0, it['dims'][0] / h0
            if lying[it['kind']]:
                m = AM.lying_matrix(x, y, yaw, it['dims'][0], it['dims'][1] / 2, sx, sy, sz)
            else:
                m = Gf.Matrix4d(1.).SetScale(Gf.Vec3d(sx, sy, sz)) * S['item_world_matrix'](x, y, yaw, it['asset'], False)
            t = m.ExtractTranslation()
            q = Gf.Matrix4d(m).RemoveScaleShear().ExtractRotationQuat()
            it['rp'].set_world_poses(positions=[[t[0], t[1], t[2]]], orientations=[[q.GetReal(), *q.GetImaginary()]])
            it['rp'].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
            it.update(state='floor', xy0=(x, y), wall_cost=cst, tries=0, kxy=None, forced_fail=0)
            it.pop('result', None)
            it.pop('G', None)
        S['layout'] = lay
        D = st['dyn']                                    # 동적 상자도 치우고 다음 등장은 새로 센다
        if D['present']:
            T.dyn_put(None)
        D.update(present=False, rect=None, known=False, krect=None, t_next=None)
        T.map_rev[0] += 1
        T.rebuild_static()
        T.rebuild_blockers()
        T.found.clear()
        st['seen_boxes'].clear()
        state['explored_all'] = False
        st['seed'] = seed
        T.hold(1.5)
        T.dlog('reset', seed=seed, lying=lying)
        return B.res(True, B.S_RESET)

    SKILLS = dict(survey=sk_survey, look_around=sk_look_around, scan_bins=sk_scan_bins, patrol=sk_patrol, place=sk_place, sort=sk_sort,
                  pick=sk_pick, find=sk_find, goto=sk_goto, reset=sk_reset, wait=sk_wait)

    # ---------------------------------------------------------------- 메시지 하나 = 생각하고 행동하는 고리(최대 MAX_TURNS)
    def handle(mid, text, echoed=False):
        if not echoed:
            srv.say('user', text, ref=mid)
        agent = make_agent()
        steps, used, d = [], [], None
        tm = dict(t0=time.monotonic(), think_s=0., n_think=0, exec_s=0., exec_sim_s=0., skills=[])
        st['note'] = ''
        try:
            for turn in range(B.MAX_TURNS):
                # 학생 두뇌는 지난 대화 없이 학습했다(텍스트 시뮬 입력의 recent_conversation이 늘 빈 목록) → 같은 조건으로 묻는다
                inp = B.turn_input(text, world(), steps, history if args.brain == 'gpt' else [])
                ims = cams() if args.brain == 'gpt' else ()
                st['caption'] = '생각하는 중'
                tw0, ts0 = time.monotonic(), T.timeline.get_current_time()
                try:
                    a, info = think(lambda: agent(inp, ims))
                except Exception as e:
                    traceback.print_exc()
                    a, info = BA.RuleAgent()(inp)
                    info = dict(info, by=f'규칙(대체: {type(e).__name__})')
                think_s = time.monotonic() - tw0
                tm['think_s'] += think_s
                tm['n_think'] += 1
                T.dlog('chat_turn', text=text, turn=turn, action=a, info=info, think_wall_s=round(think_s, 2))
                if a['thought']:
                    srv.say('think', a['thought'], ref=mid, by=info.get('by'), latency_s=info.get('latency_s'))
                if a['do'] in ('answer', 'ask'):
                    srv.say('robot', a['say'], ref=mid, by=info.get('by'))
                    history.append(dict(user=text, robot=a['say']))
                    break
                if a['say']:
                    srv.say('robot', a['say'], ref=mid)
                if d is None:
                    d = begin_task(text)
                state['task_ko'] = TASK_KO.get(a['do'], a['do'])
                st['note'] = a['thought'][:80]
                used.append(a['do'])
                srv.say('act', a['do'] + (f"({','.join(a['kinds'])})" if a['kinds'] else '') + (f" bin={a['bin']}" if a['do'] == 'place' else '')
                        + (f" place={a['place']}" if a['do'] == 'goto' else ''), ref=mid)
                tw0, ts0 = time.monotonic(), T.timeline.get_current_time()
                c0, e0 = st['collisions'], st['estops']
                r = SKILLS[a['do']](a)
                if st['collisions'] > c0 or st['estops'] > e0:
                    r['summary'] = r['summary'] + ' ' + B.s_nav_events(st['collisions'] - c0, st['estops'] - e0)
                exec_s, exec_sim = time.monotonic() - tw0, T.timeline.get_current_time() - ts0
                tm['exec_s'] += exec_s
                tm['exec_sim_s'] += exec_sim
                tm['skills'].append((a['do'], round(exec_s, 1), round(exec_sim, 1)))
                steps.append(B.step_record(a, r))
                T.dlog('chat_step', text=text, action=a, result=r, exec_wall_s=round(exec_s, 2), exec_sim_s=round(exec_sim, 2))
                srv.say('result', r['summary'], ref=mid, ok=r['ok'], exec_s=round(exec_s, 1), exec_sim_s=round(exec_sim, 1))
            else:
                srv.say('robot', '할 일이 길어져 여기서 멈출게요. 이어서 시켜 주세요.', ref=mid)
                history.append(dict(user=text, robot='(턴 한도)'))
        except AM.Cancelled:
            st.update(poll=None, explore=None)
            T.drive(0., 0.)
            for it in S['items']:
                if it['state'] == 'held' and T.item_pos(it)[2] < .035:
                    it['state'] = 'bin' if T.where(it) else 'floor'
            if holding() is None:
                T.arm_go(T.HP, T.HPI, AM.OPEN, 6)
            msg = '멈췄어요.' + (f" {RB.eul(KIND_KO[holding()['kind']])} 들고 있어요." if holding() else '')
            srv.say('robot', msg, ref=mid)
            history.append(dict(user=text, robot=msg))
        except Exception as e:
            traceback.print_exc()
            st.update(poll=None, explore=None)
            T.drive(0., 0.)
            srv.say('robot', f'하다가 문제가 생겨 멈췄어요({type(e).__name__}: {e}).', ref=mid)
        finally:
            if d is not None:
                end_task(d, used)
            total = time.monotonic() - tm['t0']
            T.dlog('chat_timing', text=text, total_wall_s=round(total, 2), think_wall_s=round(tm['think_s'], 2), n_think=tm['n_think'],
                   exec_wall_s=round(tm['exec_s'], 2), exec_sim_s=round(tm['exec_sim_s'], 2), skills=tm['skills'])
            srv.say('timing', '', ref=mid, total_s=round(total, 1), think_s=round(tm['think_s'], 1), n_think=tm['n_think'],
                    exec_s=round(tm['exec_s'], 1), exec_sim_s=round(tm['exec_sim_s'], 1))
        st['caption'] = '명령을 기다리는 중'
        srv.say('done', '', ref=mid)

    srv.hello = (f'준비됐어요(두뇌 {label}). 예: "맵을 순찰해줘", "분리수거할 대상들이 무엇이 있어?", "분리수거해줘", '
                 '"페트병만 분리수거해줘", "누워 있는 것만 치워줘", "큰 것부터 버려줘", "캔 집어줘", "시작 위치로 돌아가", "멈춰"')
    srv.say('robot', srv.hello)
    print(f'[chat] ready port={args.chat_port} brain={label} out={out}', flush=True)
    st['caption'] = '명령을 기다리는 중'
    while app.is_running():
        if pending:
            mid, text, echoed = pending.popleft()
        else:
            try:
                mid, text = srv.inq.get_nowait()
                echoed = False
            except queue.Empty:
                T.step()
                continue
        try:
            handle(mid, text, echoed)
        except Exception as e:
            traceback.print_exc()
            srv.say('robot', f'처리하다 오류가 났어요({type(e).__name__}).', ref=mid)
            srv.say('done', '', ref=mid)
