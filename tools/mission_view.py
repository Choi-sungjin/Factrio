#!/usr/bin/env python3
"""요약 미션 로그: 물품 단위(T0·페트병) 진행과 GPT/Gemini/SmolVLA 호출(입력·출력)을 시간순으로 표시합니다.

기본: tools/mission_digest.py 형식 — 물품별 결과 줄 + 모델 호출 입력/출력, 세부 이벤트는 숨김(mission.log에 원문).
회차 결과 이벤트가 오면(또는 Ctrl+C) 회차 폴더에 summary.md, mission_brief.log를 씁니다.

--all: 예전 원문 보기. Reads logs/real_runs/<stamp>/{mission,gpt}.log (or logs/isaac_runs/...) and prints
  - mission [Run ...] events with the run prefix stripped and repeated noise folded
    (tag re-reads, empty search captures, "sending goal"),
  - each gpt_action request as one block: instruction, input (image file, depth grid, exact prompt
    text when gpt_frames/<id>.json has it), GPT output (action / target / observation / reasoning),
    latency + tokens, checks/warnings, and the final result.

  tools/mission_view.py                      # latest logs/real_runs/* run
  tools/mission_view.py logs/real_runs/<stamp>
  tools/mission_view.py -f                   # follow a live run (Ctrl+C to stop)
  tools/mission_view.py --prompt             # also print the full text prompt sent to GPT
  tools/mission_view.py --all                # no folding / filtering of mission lines
"""
import argparse
import glob
import json
import os
import re
import signal
import sys
import time
from datetime import datetime

HEAD = re.compile(r'^\[(INFO|WARN|ERROR|DEBUG|FATAL)\] \[(\d+\.\d+)\] \[([^\]]+)\]: ?(.*)$')
ANSI = re.compile(r'\x1b\[[0-9;]*m')
RUN_PREFIX = re.compile(r'^\[Run (\S+) \| (\w+)\] ')

C = {'dim': '\033[2m', 'b': '\033[1m', 'red': '\033[31m', 'grn': '\033[32m', 'yel': '\033[33m',
     'cyn': '\033[36m', 'mag': '\033[35m', 'x': '\033[0m'}


def col(s, *names):
    if not sys.stdout.isatty():
        return s
    return ''.join(C[n] for n in names) + s + C['x']


def hms(ts):
    return datetime.fromtimestamp(ts).strftime('%H:%M:%S')


def short(s, n):
    s = ' '.join(s.split())
    return s if len(s) <= n else s[:n - 1] + '…'


class Record:
    __slots__ = ('src', 'level', 'ts', 'node', 'msg', 'cont')

    def __init__(self, src, level, ts, node, msg):
        self.src, self.level, self.ts, self.node, self.msg, self.cont = src, level, ts, node, msg, []


class Reader:
    """Incremental reader: yields complete records (a header line plus its continuation lines)."""

    def __init__(self, path, src):
        self.path, self.src, self.pos, self.buf, self.pending, self.last_data = path, src, 0, '', None, time.time()

    def poll(self, flush_idle_s=None):
        out = []
        if os.path.exists(self.path):
            with open(self.path, encoding='utf-8', errors='replace') as f:
                f.seek(self.pos)
                data = f.read()
                self.pos = f.tell()
            if data:
                self.last_data = time.time()
                self.buf += data
                *lines, self.buf = self.buf.split('\n')
                for line in lines:
                    line = ANSI.sub('', line)
                    m = HEAD.match(line)
                    if m:
                        if self.pending:
                            out.append(self.pending)
                        self.pending = Record(self.src, m[1], float(m[2]), m[3], ANSI.sub('', m[4]))
                    elif self.pending is not None:
                        self.pending.cont.append(line)
        if self.pending and (flush_idle_s is None or time.time() - self.last_data > flush_idle_s):
            out.append(self.pending)
            self.pending = None
        return out


# ---------------------------------------------------------------- mission lines
# Lines that repeat a lot and say little; folded into "… N similar lines" unless --all.
FOLD = [
    (re.compile(r'^LOC3D: (wrist tag read|holding an item: Pi-camera tag read)'), 'tag read'),
    (re.compile(r'^(SEARCH|VERIFY): capture \S+: 0 detections'), 'empty capture'),
    (re.compile(r'^SEARCH: capture \S+: \d+ detections'), 'capture'),
]
DROP = [re.compile(r'^NAV: sending goal'), re.compile(r'^VLA_ACT: gpt_action go ->')]
TAG_COLOR = {'FAIL': ('red',), 'VERIFY': ('grn',), 'PICK': ('grn',), 'VLA_ACT': ('mag',), 'NAV': ('dim',)}


class MissionView:
    def __init__(self, show_all):
        self.show_all, self.fold_key, self.fold_n, self.fold_last, self.run_shown = show_all, None, 0, None, None

    def flush(self):
        out = []
        if self.fold_n > 1:
            out.append('          ' + col(f'… {self.fold_key} {self.fold_n - 1}줄 더 생략 (마지막: '
                                          f'{short(self.fold_last, 90)})', 'dim'))
        self.fold_key, self.fold_n, self.fold_last = None, 0, None
        return out

    def render(self, r):
        m = RUN_PREFIX.match(r.msg)
        out = []
        if not m:
            if r.msg.startswith('[미션]'):
                shade = 'red' if '[실패]' in r.msg else ('yel' if '[주의]' in r.msg or '[대기]' in r.msg else 'cyn')
                out += self.flush() + [col(f'{hms(r.ts)}  {r.msg}', shade)]
            elif self.show_all or 'far read' in r.msg:
                out += self.flush() + [f'{hms(r.ts)}  {col(r.msg, "dim")}']
            return out
        run, kind = m[1], m[2]
        msg = r.msg[m.end():]
        if run != self.run_shown:
            self.run_shown = run
            out += self.flush() + ['', col(f'━━━━ {run} ({kind}) ━━━━', 'b')]
        if not self.show_all:
            if any(p.match(msg) for p in DROP):
                return out
            # bins: / targets: tails are long and repeat; keep them only on result lines
            if not re.match(r'^(FAIL: run ended|SUCCESS|HOLD_STOP|SEARCH: drop search|SEARCH: .*found)', msg):
                msg = re.sub(r' \| (bins|targets): .*$', '', msg)
            msg = re.sub(r' \| place_check=\{.*$', '', msg)
            for pat, key in FOLD:
                if pat.match(msg):
                    if key == self.fold_key:
                        self.fold_n += 1
                        self.fold_last = msg
                        return out
                    out += self.flush()
                    self.fold_key, self.fold_n, self.fold_last = key, 1, msg
                    break
            else:
                out += self.flush()
            if self.fold_n > 1:
                return out
        tag = msg.split(':', 1)[0]
        line = f'{hms(r.ts)}  {msg}'
        out.append(col(line, *TAG_COLOR.get(tag, ())) if tag in TAG_COLOR else line)
        return out


# ---------------------------------------------------------------- gpt lines
class GptView:
    def __init__(self, frames_dir, show_prompt):
        self.frames_dir, self.show_prompt = frames_dir, show_prompt
        self.run_id = None
        self.step = 1
        self.resp = {}

    def block(self, s):
        return '          │ ' + s

    def render(self, r):
        msg = r.msg.strip()
        out = []
        m = re.match(r'^#+ run (\d+) #+$', msg)
        if m:
            self.run_id, self.step = m[1], 1
            return out
        m = re.match(r'^instruction: "(.*)"$', msg)
        if m:
            out.append(f'{hms(r.ts)}  ' + col(f'┌─ GPT 요청 (run {self.run_id})  지시: "{m[1]}"', 'cyn', 'b'))
            return out
        m = re.match(r'^-+ step (\d+)/\d+ -+$', msg)
        if m:
            self.step = int(m[1])
            if self.step > 1:
                out.append(self.block(col(f'── {self.step}단계 판단', 'dim')))
            return out
        if msg.startswith('[1/5 INPUT] obstacle depth grid'):
            vals = [float(v) for line in r.cont for v in line.split() if re.fullmatch(r'-?\d+\.\d+', v)]
            near = [v for v in vals if v > 0]
            grid = f'가장 가까운 장애물 {min(near):.2f} m ({len(near)}/{len(vals)}칸)' if near else '장애물 없음'
            img = f'gpt_frames/{self.run_id}_{self.step}.jpg'
            out.append(self.block(f'입력: 손목 이미지 {img} + depth 그리드({grid})'))
            if self.show_prompt:
                out += self.prompt_lines()
            return out
        m = re.match(r'^\[3/5 GPT RESPONSE\] request ([\d.]+) s$', msg)
        if m:
            self.resp = {'t': m[1]}
            return out
        m = re.search(r'tokens in (\d+) / out (\d+)', msg)
        if m and msg.startswith('[3/5 GPT RESPONSE]'):
            self.resp.update(tin=m[1], tout=m[2])
            return out
        if msg == '{' and r.cont:
            try:
                j = json.loads('{\n' + '\n'.join(r.cont))
            except json.JSONDecodeError:
                return out
            out += self.render_output(j)
            return out
        m = re.match(r'^\[GRASP CHECK\] (\{.*\})$', msg)
        if m:
            try:
                j = json.loads(m[1])
                ok = '들고 있음' if j.get('holding') else '못 듦'
                out.append(f'{hms(r.ts)}  ' + col(f'◆ GPT 파지 확인: {ok} — {short(j.get("reason", ""), 110)}',
                                                  'grn' if j.get('holding') else 'red'))
            except json.JSONDecodeError:
                pass
            return out
        m = re.match(r'^\[5/5 VERIFY\] image: (.*)$', msg)
        if m:
            out.append(self.block(col(f'GPT 배치 확인: {short(m[1], 120)}', 'grn')))
            return out
        m = re.match(r'^result\s+: (.*)$', msg)
        if m:
            res = m[1]
            good = re.match(r'(picked|placed)', res)
            out.append(f'{hms(r.ts)}  ' + col(f'└─ 결과: {res}', 'grn' if good else 'red', 'b'))
            return out
        if re.match(r'^\[(HOLD|CANCEL)\]', msg):
            out.append(self.block(col(short(msg, 120), 'dim')))
            return out
        if re.match(r'^\[(4/5 CHECK|PICK/RAG|PLACE/RAG)\] .*(ACCEPT|REJECT|no plan)', msg):
            out.append(self.block(col(short(msg, 150), 'dim')))
            return out
        if r.level in ('WARN', 'ERROR') and 'open retry' not in msg:
            out.append(self.block(col(short(msg, 150), 'yel' if r.level == 'WARN' else 'red')))
        return out

    def render_output(self, j):
        t = self.resp
        meta = f'{t.get("t", "?")} s'
        if 'tin' in t:
            meta += f', 토큰 {t["tin"]}/{t["tout"]}'
        act = j.get('action', '?')
        act = {'pick': '집기', 'place': '놓기', 'bin_place': '수거함 배치', 'go_to': '이동',
               'approach': '접근', 'search': '탐색', 'stop': '정지', 'hold': '보류'}.get(act, '보류')
        tgt = j.get('target_name') or '지정 없음'
        tgt = {'can': '캔', 'pet_bottle': '페트병', 'pet': '페트병', 'paper_pack': '종이팩',
               'paper': '종이팩'}.get(str(tgt).lower(), tgt)
        px = ''
        if isinstance(j.get('target_u'), (int, float)) and j['target_u'] >= 0:
            px = f' 픽셀 ({j["target_u"]:.2f}, {j.get("target_v", -1):.2f})'
        extra = ' '.join(f'{k}={j[k]}' for k in ('posture', 'width_class', 'angle_deg')
                         if j.get(k) not in (None, 'none', -1, 0, ''))
        out = [self.block(col(f'판단: {act} | 대상={tgt}{px}  {extra}', 'b') + col(f'  (응답 {meta})', 'dim'))]
        self.resp = {}
        return out

    def prompt_lines(self):
        p = os.path.join(self.frames_dir, f'{self.run_id}_{self.step}.json')
        try:
            with open(p, encoding='utf-8') as f:
                prompt = json.load(f).get('prompt')
        except (OSError, json.JSONDecodeError):
            prompt = None
        if not prompt:
            return [self.block(col('(프롬프트 원문 없음: 이 버전 gpt_action은 저장 안 함)', 'dim'))]
        return [self.block(col('  ' + line, 'dim')) for line in prompt.rstrip().split('\n')]


class PolicyView:
    """Show only meaningful model/policy status lines in the launcher's shared format."""

    KEEP = (
        '[준비 완료]', '[설정]', '[시작]', '[진행]', '[판단]', '[완료]', '[집기 완료]',
        '[완료 대기]', '[명령 승인]', '[명령 거부]', '[실행 차단]', '[후방 통과]',
        '[후방 대기]', '[후방 차단]', '[후방 확인 종료]', '[집기 보류]', '[배치 확인',
        '[배치 미확인]', '[이동 중단]', '[동작 보류]', '[대상 확인]', '[수거함', '[취소]',
        '[지시 수신]', '[중지]',
    )

    def render(self, r):
        msg = r.msg.strip()
        if not msg:
            return []
        if r.level == 'INFO' and not msg.startswith(self.KEEP):
            return []
        if r.level == 'DEBUG':
            return []

        label = 'SmolVLA' if r.src == 'v' else ('Gemini' if 'gemini' in r.node.lower() else 'GPT')
        tag = re.match(r'^\[([^\]]+)\]', msg)
        if tag and tag[1] in {'준비 완료', '설정', '시작', '진행', '판단', '완료', '집기 완료',
                              '완료 대기', '명령 승인', '명령 거부', '실행 차단', '후방 통과',
                              '후방 대기', '후방 차단', '후방 확인 종료', '집기 보류', '배치 확인',
                              '배치 미확인', '이동 중단', '동작 보류', '대상 확인', '취소'}:
            level = tag[1]
        else:
            level = {'INFO': '진행', 'WARN': '주의', 'ERROR': '오류', 'FATAL': '오류'}.get(r.level, '정보')

        color = 'red' if r.level in ('ERROR', 'FATAL') else ('yel' if r.level == 'WARN' else 'cyn')
        line = f'{hms(r.ts)}  [{level}] [{label}] {short(msg, 180)}'
        return [col(line, color)]


def latest_run():
    runs = sorted(glob.glob('logs/real_runs/*/mission.log') + glob.glob('logs/isaac_runs/*/mission.log'),
                  key=os.path.getmtime)
    if not runs:
        sys.exit('mission.log 있는 로그 폴더가 없습니다. 경로를 지정하세요.')
    return os.path.dirname(runs[-1])


def digest_view(d, a):
    """Item-centric view (tools/mission_digest.py) over mission.log + gpt.log + vla.log; writes summary.md."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mission_digest as md
    dg = md.Digest(d)
    tty = sys.stdout.isatty()
    srcs = [('m', os.path.join(d, 'mission.log'))]
    if not a.no_gpt:
        srcs += [('g', os.path.join(d, 'gpt.log')), ('v', os.path.join(d, 'vla.log'))]
    pos = {k: 0 for k, _ in srcs}
    buf = {k: '' for k, _ in srcs}
    written = [None]

    def poll():
        recs = []
        for k, path in srcs:
            if not os.path.exists(path):
                continue
            with open(path, encoding='utf-8', errors='replace') as f:
                f.seek(pos[k])
                data = f.read()
                pos[k] = f.tell()
            *lines, buf[k] = (buf[k] + data).split('\n')
            for line in lines:
                if k == 'v' and '[SmolVLA] 모델 실행' in line:
                    dg.feed_vla(None, '', 'INFO', line.strip())
                    continue
                if k == 'm':
                    p = md.parse_mission_line(line)
                    if p:
                        recs.append((p[0], 0, 'm', p))
                else:
                    m = md.ROS_HEAD.match(md.ANSI.sub('', line))
                    if m:
                        recs.append((float(m[2]), 1, k, (m[3], m[1], m[4].strip())))
        for t, _, k, p in sorted(recs, key=lambda r: (r[0], r[1])):
            for txt, c in md.feed(dg, k, t, p):
                print(md.paint(txt, c, tty), flush=True)
        if a.follow and dg.final is not None and written[0] != dg.final:
            write()
            written[0] = dg.final

    def write():
        try:
            md.write_files(dg, d)
            print(col(f'          → 요약 저장: {d}/summary.md', 'dim'), flush=True)
        except OSError as e:
            print(col(f'          요약 저장 실패: {e}', 'yel'), flush=True)

    if not a.follow:
        poll()
        return
    try:
        while True:
            poll()
            time.sleep(0.3)
    except KeyboardInterrupt:
        poll()
        if dg.t0 is not None:
            write()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir', nargs='?', help='run log folder (default: latest logs/real_runs/*)')
    ap.add_argument('-f', '--follow', action='store_true', help='follow a live run')
    ap.add_argument('--prompt', action='store_true', help='print the full text prompt sent to GPT')
    ap.add_argument('--all', action='store_true', help='old raw view: every mission line + GPT blocks (no digest)')
    ap.add_argument('--no-gpt', action='store_true', help='mission events only')
    a = ap.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    d = a.dir or latest_run()
    print(col(f'{datetime.now().strftime("%H:%M:%S")}  [정보] [미션] 로그 보기 | {d}', 'dim'))
    if not a.all:
        return digest_view(d, a)
    readers = [Reader(os.path.join(d, 'mission.log'), 'm')]
    if not a.no_gpt:
        readers.append(Reader(os.path.join(d, 'gpt.log'), 'g'))
        readers.append(Reader(os.path.join(d, 'vla.log'), 'v'))
    mv, gv, pv = MissionView(a.all), GptView(os.path.join(d, 'gpt_frames'), a.prompt), PolicyView()

    def emit(recs):
        for r in sorted(recs, key=lambda r: r.ts):
            if r.src == 'm':
                lines = mv.render(r)
            elif r.src == 'g':
                lines = gv.render(r)
                if not lines:
                    lines = pv.render(r)
            else:
                lines = pv.render(r)
            for line in lines:
                print(line, flush=True)

    if not a.follow:
        emit([r for rd in readers for r in rd.poll()])
        for line in mv.flush():
            print(line)
        return
    try:
        while True:
            # In follow mode, hold back the last record of each file until the file is idle 1 s
            # (its JSON / grid continuation lines may still be coming).
            emit([r for rd in readers for r in rd.poll(flush_idle_s=1.0)])
            time.sleep(0.2)
    except KeyboardInterrupt:
        for line in mv.flush():
            print(line)


if __name__ == '__main__':
    main()
