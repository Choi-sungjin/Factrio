#!/usr/bin/env python3
"""물품 단위 미션 요약: mission.log(원문 이벤트)에서 사람이 읽을 기록과 summary.md를 만듭니다.

입력 (회차 폴더 logs/real_runs/<stamp> 또는 logs/isaac_runs/<stamp>):
  mission.log    "[Run <id> | <mode>] STATE: detail" 원문 이벤트 (예전 "[미션] 회차=… | 상세=…" 형식도 읽음)
  launcher.log   런처 단계·노드 기동 (있으면)
  gpt.log        GPT / Gemini 조작 노드 (모델 이름, 요청 시작·결과)
  vla.log        SmolVLA 추론기·명령 검사기 (지시, 명령 승인·거부)
  *.log          launch 출력 (process started / died)
  gpt_frames/    GPT·Gemini 호출마다 입력 이미지·depth·프롬프트·응답 (<id>.json/.jpg/_depth.png)

출력:
  터미널         물품 라벨(T0·페트병)로 묶은 결과 줄 + 모델 호출(누가, 무슨 입력, 무슨 출력)
  mission_brief.log  위와 같은 내용 (색 없음)
  summary.md     노드 기동, 물품별 결과 표, 모델 호출 표, 전체 기록

  tools/mission_digest.py                         # 가장 최근 회차 폴더
  tools/mission_digest.py logs/real_runs/<stamp>
  tools/mission_digest.py <dir> --write --quiet   # 파일만 씀 (런처 종료 시)

mission.log 원문은 그대로 두고 이 요약은 언제든 다시 만들 수 있습니다 (판정 재계산은 tools/run_recalc.py).
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

ANSI = re.compile(r'\x1b\[[0-9;]*m')
ROS_HEAD = re.compile(r'^\[(INFO|WARN|ERROR|DEBUG|FATAL)\] \[(\d+\.\d+)\] \[([^\]]+)\]: ?(.*)$')
# launch-wrapped node line: "[trash_search_node-1] [INFO] [1797.1] [trash_search_node]: msg"
LAUNCH_WRAPPED = re.compile(r'^\[([\w.-]+)-\d+\] (\[(?:INFO|WARN|ERROR|FATAL)\] \[\d+\.\d+\] .*)$')
RUN_EVENT = re.compile(r'^\[Run (\S+) \| (\S+)\] ([A-Z_0-9]+): (.*)$')
KO_EVENT = re.compile(r'^\[미션\] 회차=(\S+) \| \[([^\]]+)\] .*?\| 상세=(.*)$')
KO_STATE = {'시작': 'START', '완료': 'SUCCESS', '실패': 'FAIL', '대기': 'HOLD_STOP', '주의': 'WARN', '이동': 'NAV',
            '탐색': 'SEARCH', '위치 확인': 'LOC3D', '조작': 'PICK', '결과 확인': 'VERIFY', '모델 명령': 'VLA_ACT',
            '진행': 'OTHER'}
FINAL = re.compile(r'collected=(\d+)/(\d+), unverified=(\d+)')

BIN_NAME = {30: '캔통(30)', 31: 'PET통(31)', 32: '종이통(32)'}
KIND_BIN = {'캔': 30, '페트병': 31, '종이팩': 32}
MODE_KO = {'practice': '연습', 'unit_eval': '평가 단위', 'full_eval': '평가 전체', 'eval': '평가'}


def kind_of(text):
    """'red can' / 'pet_bottle' / '투명 페트병' / 'carton' -> 캔 / 페트병 / 종이팩 (None if unknown)."""
    s = (text or '').lower()
    if re.search(r'(?<![a-z])can(?![a-z])|캔|coca|cola|soda|beverage can|aluminum', s):
        return '캔'
    if re.search(r'(?<![a-z])(pet|bottle)|페트|병', s):
        return '페트병'
    if re.search(r'carton|paper|pack|pouch|milk|juice box|종이|팩', s):
        return '종이팩'
    return None


def short(s, n):
    s = ' '.join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + '…'


def mmss(dt):
    dt = max(0.0, dt)
    return f'{int(dt // 60):02d}:{int(dt % 60):02d}'


def num(pat, s, cast=float, default=None):
    m = re.search(pat, s)
    return cast(m[1]) if m else default


class Item:
    def __init__(self, tid):
        self.id = tid
        self.kind = None          # from the candidate check (Gemini / GPT)
        self.kind_src = ''
        self.grasp_class = ''     # from the pick result
        self.pos = None
        self.status = 'candidate'
        self.order = None         # 1.. in the order the robot first went for it
        self.visits = 0
        self.tries = []           # dicts: visit, k, n, backend, ok, text
        self.bin = None
        self.place = ''           # 성공 / 미확인 / 바닥 내려놓음 / ...
        self.error_mm = None
        self.t_first = None
        self.t_last = None
        self.notes = []
        self.models = []          # model call ids touching this item

    @property
    def label(self):
        k = self.kind or '종류?'
        return f'T{self.id}·{k}'


class ModelCall:
    def __init__(self, t, model, purpose, item, instruction, inputs, output, extra=''):
        self.t, self.model, self.purpose, self.item = t, model, purpose, item
        self.instruction, self.inputs, self.output, self.extra = instruction, inputs, output, extra


class Digest:
    def __init__(self, run_dir='', env=''):
        self.dir = run_dir
        self.env = env or ('Isaac' if 'isaac_runs' in run_dir else '실물')
        self.frames_dir = os.path.join(run_dir, 'gpt_frames') if run_dir else ''
        self.lines = []           # (t, text, colour) brief
        self.run_id = None
        self.mode = ''
        self.t0 = None
        self.t_end = None
        self.start_detail = ''
        self.items = {}
        self.cur = None           # current item id
        self.delivering = None    # item id being carried to a bin
        self.bins = {}
        self.bins_shown = ''
        self.open_shown = ''
        self.final = None         # (state, detail)
        self.counts = {'nav_fail': 0, 'redock': 0, 'safety_stop': 0, 'rejected_cands': 0}
        self.calls = []
        self.policy_model = {'gpt': '', 'gemini': ''}
        self.policy_node = ''     # gemini_action_node / gpt_action_node
        self.vla_model = ''
        self.vla_ckpt = ''
        self.vla_req = None       # open VLA request dict
        self.pol_req = {}         # policy request id -> dict
        self.used_frames = set()
        self.nodes = []           # (t or None, text)
        self.pending_cand = {}    # capture label -> [(tid, status, category, reason)]
        # self-measured accuracy inputs (not ground truth)
        self.recheck_mm = []      # search position vs look re-check, mm
        self.approach_mm = []     # (actual, want) mm
        self.dock_mm = []         # bin stop error, mm
        self.cands = []           # (tid, status, kind, model)
        self.truth = None         # Isaac /sim/items (load_truth)

    # ------------------------------------------------------------ output helpers
    def at(self, t):
        return f'+{mmss(t - self.t0)}' if (self.t0 is not None and t is not None) else '      '

    def out(self, t, text, colour=''):
        self.lines.append((t, f'{self.at(t)} {text}', colour))
        return [(f'{self.at(t)} {text}', colour)]

    def sub(self, text, colour='dim'):
        self.lines.append((None, f'        {text}', colour))
        return [(f'        {text}', colour)]

    def item(self, tid):
        if tid not in self.items:
            self.items[tid] = Item(tid)
        return self.items[tid]

    def il(self, it):
        return f'[{it.label}]'

    def model_name(self):
        if 'gemini' in self.policy_node:
            return 'Gemini'
        if 'gpt' in self.policy_node:
            return 'GPT'
        return 'GPT/Gemini'

    # ------------------------------------------------------------ node startup
    def feed_node(self, t, text):
        self.nodes.append((t, text))

    # ------------------------------------------------------------ mission events
    def feed_event(self, t, run_id, mode, state, detail):
        res = []
        if state == 'START' or (self.run_id and run_id != self.run_id and state != 'START'):
            if self.run_id and run_id != self.run_id:
                res += self.out(t, f'── 새 회차 {run_id} ──', 'b')
            self.__init_run(t, run_id, mode, detail)
            m = re.search(r'target_count=(\d+) max_retries=(\d+)', detail)
            batt = num(r'battery=([\d.]+)V', detail)
            txt = f'[회차 {run_id} | {MODE_KO.get(mode, mode)} | {self.env}] 시작'
            if m:
                txt += f' — 목표 {m[1]}개, 재시도 {m[2]}회'
            if batt:
                txt += f', 배터리 {batt:.2f} V'
            m = re.search(r"instruction='([^']*)'", detail)
            if m:
                txt += f', 지시 "{m[1]}"'
            return res + self.out(t, txt, 'b')
        if self.t0 is None:
            self.__init_run(t, run_id, mode, '')
        self.t_end = t
        d = detail
        try:
            return res + self.handle(t, state, d)
        except Exception as e:  # never break the live view on an odd line
            return res + self.out(t, f'[요약 오류] {type(e).__name__}: {short(d, 120)}', 'yel')

    def __init_run(self, t, run_id, mode, detail):
        keep = (self.nodes, self.policy_node, self.policy_model, self.vla_model, self.vla_ckpt, self.lines,
                getattr(self, 'ready_mode', ''))
        self.__init__(self.dir, self.env)
        (self.nodes, self.policy_node, self.policy_model, self.vla_model, self.vla_ckpt, self.lines,
         self.ready_mode) = keep
        self.run_id, self.mode, self.t0, self.t_end, self.start_detail = run_id, mode, t, t, detail

    def touch(self, it, t):
        it.t_first = it.t_first if it.t_first is not None else t
        it.t_last = t

    def handle(self, t, state, d):
        R = []
        # ---------------- search: scans, candidate checks, target lists
        m = re.match(r'^(\w+): scanning (\d+) frames', d)
        if m:
            name = m[1].upper() if m[1].startswith('v') else m[1]
            return self.out(t, f'[탐색] {name} 스캔 {m[2]}장')
        m = re.match(r'^explore (x\d+) -> \((-?\d+), (-?\d+)\) mm (-?\d+) deg: (.*?)(, path|$)', d)
        if m:
            return self.out(t, f'[탐색] 추가 뷰포인트 {m[1]} ({m[2]}, {m[3]}) mm {m[4]}° — {m[5]}')
        if d.startswith('explore done'):
            return self.out(t, f'[탐색] 추가 탐색 끝: {short(d.split(":", 1)[1], 90)}')
        if d.startswith('no candidate targets left'):
            return self.out(t, '[탐색] 남은 후보 없음')
        m = re.match(r'^retry pass (\d+)/(\d+): (.*)', d)
        if m:
            return self.out(t, f'[탐색] 재시도 패스 {m[1]}/{m[2]}: {short(m[3], 110)}', 'yel')
        m = re.match(r'^candidate #(\d+) \(([^,]+), ([\d.]+) s\): status=(\w+) category=(\w+) prior=\w+ -> (\w+)'
                     r'(?: \((.*?)\))?(?: \| cand_check=.*)?$', d)
        if m:
            return self.cand_check(t, int(m[1]), m[2], float(m[3]), m[4], m[5], m[6], m[7] or '')
        m = re.match(r'^targets after ([^:]+): (.*)$', d)
        if m:
            self.parse_targets(m[2])
            return self.show_open(t, m[1])
        m = re.match(r'^(?:bins after search|[\w_]+: Pi-camera tag read.*?\| bins): (.*)$', d)
        if m:
            return self.parse_bins(t, m[1])
        m = re.search(r'\| bins: (.*)$', d)
        if m:
            self.store_bins(m[1])
        m = re.match(r'^target #(\d+) -> (\w+)$', d)
        if m:
            return self.target_state(t, int(m[1]), m[2])
        m = re.match(r'^target #(\d+) unreachable (\d+)x: skipped', d)
        if m:
            it = self.item(int(m[1]))
            it.notes.append('경로 없음')
            return self.out(t, f'{self.il(it)} 건너뜀: Nav2 경로 없음 ({m[2]}회)', 'yel')
        m = re.match(r'^target #(\d+) is bin tag (\d+): skipped', d)
        if m:
            it = self.item(int(m[1]))
            it.status, it.kind = 'bin', None
            it.notes.append(f'수거함 {m[2]}')
            return []
        # ---------------- approach / re-check
        m = re.match(r'^target_(\d+): (?:side-reach )?approach ok[^;]*; target \((-?\d+), (-?\d+)\) mm is '
                     r'(?:r_j1=)?(\d+) mm(?: ahead)? \(want (\d+)\)(.*)$', d)
        if m:
            it = self.item(int(m[1]))
            self.touch(it, t)
            side = ' 옆 접근,' if 'side-reach' in d else ''
            j1 = num(r'joint1 ([-+\d.]+) deg', d)
            j1s = f' 팔 회전 {j1:+.0f}°,' if j1 is not None and side else ''
            self.approach_mm.append((int(m[4]), int(m[5])))
            return self.out(t, f'{self.il(it)} 접근 도착 ({side}{j1s} 거리 {m[4]}/{m[5]} mm)'.replace('(,', '(')
                            .replace('( ', '('))
        m = re.match(r'^target #(\d+) still there \(posture (\d+), (\d+) mm from the search position\)', d)
        if m:
            it = self.item(int(m[1]))
            self.touch(it, t)
            self.recheck_mm.append(int(m[3]))
            return self.out(t, f'{self.il(it)} 재확인: 있음 (탐색 위치와 {m[3]} mm 차이)')
        m = re.match(r'^target #(\d+) gone: (.*)$', d)
        if m:
            it = self.item(int(m[1]))
            self.touch(it, t)
            it.notes.append('재확인 사라짐')
            return self.out(t, f'{self.il(it)} 재확인: 사라짐 ({"빈 바닥" if "bare floor" in m[2] else short(m[2], 60)})',
                            'yel')
        m = re.match(r'^target_(\d+): old spot is bare', d)
        if m:
            return self.sub('→ 주변 재탐색 후 방향 바꿔 다시 접근')
        # ---------------- pick
        m = re.match(r'^starting (pick_item_\d+_try_(\d+)|place_bin_\d+|set_down_target_\d+) \| instruction: (.*)$', d)
        if m:
            self.vla_pending_instr = m[3]
            return []
        m = re.match(r'^(pick_item_\d+_try_(\d+)): backend (\w+) -> (\S+)$', d)
        if m:
            self.last_backend = m[3]
            self.last_try_res = m[4]
            if m[4] in ('DONE',):
                return []
            it = self.item(self.cur) if self.cur is not None else None
            if m[4] == 'HOLD':
                txt = f'집기 {m[2]} ({self.backend_name(m[3])}): 보류(HOLD) — 대상 없음/모호 판단'
            else:
                txt = f'집기 {m[2]} ({self.backend_name(m[3])}): {m[4]}'
            if it:
                it.tries.append({'visit': it.visits, 'k': int(m[2]), 'backend': m[3], 'ok': False, 'text': m[4]})
                return self.out(t, f'{self.il(it)} 방문{it.visits} {txt}', 'yel') + self.flush_model(t, it)
            return self.out(t, f'[집기] {txt}', 'yel')
        m = re.match(r"^grasp_confirmed class='([^']*)'.*? on try (\d+)/(\d+) by (\w+), (.*)$", d)
        if m:
            return self.grasp(t, True, m[1], int(m[2]), int(m[3]), m[4], m[5], '')
        m = re.match(r'^grasp_failed \(([^)]*)\) on try (\d+)/(\d+), (.*)$', d)
        if m:
            return self.grasp(t, False, '', int(m[2]), int(m[3]), getattr(self, 'last_backend', ''), m[4], m[1])
        m = re.match(r'^(pick_\w+) at pick_item_\d+_try_(\d+): (.*)$', d)
        if m:
            it = self.item(self.cur) if self.cur is not None else None
            reason = m[3]
            js = re.search(r'jaw span (\d+) mm > grip max (\d+) mm', reason)
            if js:
                reason = f'집게 폭 {js[1]} mm > 최대 {js[2]} mm'
            return self.sub(f'거부 사유 ({m[1]}): {short(reason, 100)}', 'yel') if it else []
        m = re.match(r'^retry_recovery #(\d+)', d)
        if m:
            return []
        m = re.match(r'^target_(\d+): pick missed -> ', d)
        if m:
            it = self.item(int(m[1]))
            it.notes.append(f'방문{it.visits} 집기 실패')
            return self.out(t, f'{self.il(it)} 방문{it.visits} 끝: 집기 실패 → 후보로 되돌림', 'yel')
        m = re.match(r'^(\d+) trash or hold gate at target_(\d+)', d)
        if m:
            it = self.item(int(m[2]))
            it.notes.append('VLA HOLD')
            return self.out(t, f'{self.il(it)} 보류 게이트: 대상 {m[1]}개 판단 → 이 물품 중단', 'yel')
        m = re.match(r'^target_(\d+): VLA hold after approach', d)
        if m:
            return self.sub('→ VLA 보류: 1회 재관측 예약')
        # ---------------- deliver
        m = re.match(r'^bin tag (\d+) at \((-?\d+), (-?\d+)\) mm', d)
        if m:
            tag = int(m[1])
            tid = self.delivering if self.delivering is not None else self.cur
            if tid is None:
                return []
            it = self.item(tid)
            first = it.bin != tag
            it.bin = tag
            self.touch(it, t)
            return self.out(t, f'{self.il(it)} {BIN_NAME.get(tag, tag)}(으)로 이동 (통 위치 ({m[2]}, {m[3]}) mm)') \
                if first else []
        m = re.match(r'^(bin_(?:tag|pocket)_(\d+)): (?:parked at ([\d.]+) m from the map tag pose|in the bay [^:]*: '
                     r'(\d+) mm from stop, heading ([-+\d]+) deg|dock heading align done -> ([-+\d]+) deg off target '
                     r'yaw \(pos err (\d+) mm\))', d)
        if m:
            it = self.item(self.delivering) if self.delivering is not None else None
            if not it:
                return []
            name = BIN_NAME.get(int(m[2]), m[2])
            if m[7]:
                self.dock_mm.append(int(m[7]))
            if m[3]:
                return self.out(t, f'{self.il(it)} {name} 앞 정지 (태그에서 {float(m[3]) * 1000:.0f} mm)')
            if m[4]:
                self.dock_mm.append(int(m[4]))
                return self.out(t, f'{self.il(it)} {name} 칸 진입 (정지 오차 {m[4]} mm, 방향 {m[5]}°)')
            return self.out(t, f'{self.il(it)} {name} 방향 맞춤 (오차 {m[7]} mm, {m[6]}°)')
        m = re.match(r'^bin_tag_(\d+): observed pocket place target outside arm range \(r_j1=(\d+) mm, yaw=([-+\d]+) '
                     r'deg\)', d)
        if m:
            it = self.item(self.delivering) if self.delivering is not None else None
            return self.out(t, f'{self.il(it) if it else "[하역]"} 놓기 보류: 팔 도달 밖 (r={m[2]} mm, {m[3]}°), '
                               '계속 들고 있음', 'yel')
        m = re.match(r'^bin_tag_(\d+): measured target out of reach -> re-dock (\d+)/(\d+)', d)
        if m:
            self.counts['redock'] += 1
            return self.sub(f'→ 다시 도킹 {m[2]}/{m[3]}')
        m = re.match(r"^gpt_action <- '([^']*)'(.*?)\(request (\d+)\)$", d)
        if m:
            return self.policy_request_from_mission(t, m[1], m[2], m[3])
        m = re.match(r'^gpt_action -> (\S+)', d)
        if m:
            return []
        m = re.match(r'^graceful over-lip place into bin \(tag=(\d+)\)', d)
        if m:
            it = self.item(self.delivering) if self.delivering is not None else None
            return self.out(t, f'{self.il(it) if it else "[하역]"} {BIN_NAME.get(int(m[1]), m[1])}에 놓기 '
                               '(미션 고정 궤적, 모델 없음)')
        m = re.match(r'^camera_confirmed in bin tag (\d+): item (\d+) mm from the bin centre \(along ([-+\d]+), across '
                     r'([-+\d]+) mm\), (.*?)(?: \| place_check=.*)?$', d)
        if m:
            it = self.item(self.delivering) if self.delivering is not None else None
            if it:
                it.place, it.error_mm, it.bin = '성공', int(m[2]), int(m[1])
                self.touch(it, t)
            inside = '상자 안' if 'inside' in m[5] else short(m[5], 40)
            return self.out(t, f'{self.il(it) if it else "[배치]"} 배치 확인: 성공 — 통 중심에서 {m[2]} mm '
                               f'(앞뒤 {m[3]}, 좌우 {m[4]}), {inside}', 'grn')
        m = re.match(r'^camera_confirmed valid_depth_pts=(\d+)', d)
        if m:
            it = self.item(self.delivering) if self.delivering is not None else None
            if it:
                it.place = '성공'
                self.touch(it, t)
            return self.out(t, f'{self.il(it) if it else "[배치]"} 배치 확인: 성공 (depth 점 {m[1]}개, 오차 측정 없음)',
                            'grn')
        m = re.match(r'^placed, not confirmed in (?:bin tag (\d+): )?(.*?)(?: \| place_check=.*)?$', d)
        if m:
            it = self.item(self.delivering) if self.delivering is not None else None
            if it:
                it.place = '미확인'
                if m[1]:
                    it.bin = int(m[1])
                self.touch(it, t)
            why = m[2].replace('image check: not in the bin', '손목 영상 "통 안 아님"')
            return self.out(t, f'{self.il(it) if it else "[배치]"} 배치 확인: 미확인 — {short(why, 90)}', 'yel')
        m = re.match(r'^bin_tag_\d+: item not in the bin, but no 3D item point', d)
        if m:
            return self.sub('물체 3D 점 없음 → 낙하 후보로 다시 등록 안 함')
        m = re.match(r'^completed_items=(\d+)/(\d+)(?:, unverified (\d+))?', d)
        if m:
            self.delivering = None
            u = f', 미확인 {m[3]}' if m[3] else ''
            return self.sub(f'누적 {m[1]}/{m[2]} 확인{u}', 'b')
        m = re.match(r'^verified delivery class=', d)
        if m:
            return []
        m = re.match(r'^target_(\d+): bin unreachable -> set the item down at ~\((-?\d+), (-?\d+)\) mm: (\w+)', d)
        if m:
            it = self.item(int(m[1]))
            it.place = '바닥 내려놓음'
            it.notes.append(f'통 도달 실패 → ({m[2]}, {m[3]}) 바닥')
            self.delivering = None
            return self.out(t, f'{self.il(it)} 통 도달 실패 → 바닥 ({m[2]}, {m[3]}) mm에 내려놓음 ({m[4]})', 'yel')
        m = re.match(r'^target_(\d+): .*set aside.*~\((-?\d+), (-?\d+)\) mm: (\w+)', d)
        if m:
            it = self.item(int(m[1]))
            it.place = '옆에 내려놓음'
            self.delivering = None
            return self.out(t, f'{self.il(it)} 옆 바닥 ({m[2]}, {m[3]}) mm에 내려놓음 ({m[4]})', 'yel')
        # ---------------- rear camera checks (Gemini)
        m = re.match(r'^rear camera check before (.*?) at (\S+?)(?: \(.*?\))?: Gemini (\w+)(.*?)\| (\{.*)$', d)
        if m:
            return self.rear_check(t, m[1], m[2], m[3], m[4], m[5])
        # ---------------- navigation failures, return, safety
        m = re.match(r'^Nav2 (aborted/canceled|stalled) at (.*?)(?: \(error (\d+): (?:[^"]*?"([^"]+)"[^)]*|([^)]*))\))?'
                     r'(?:: (.*))?$', d)
        if m and state == 'FAIL':
            self.counts['nav_fail'] += 1
            why = m[4] or m[5] or m[6] or m[1]
            return self.out(t, f'[이동] 실패: {short(m[2], 50)} — {short(why, 60)}', 'yel')
        if d.startswith('returning to start_xyyaw'):
            return self.out(t, '[귀환] 시작점으로 이동')
        if d.startswith('arrived at start_home'):
            return self.out(t, '[귀환] 시작점 도착')
        if 'manual_safety_stop' in d and state == 'NAV':
            return self.sub(f'(안전 정지로 멈춤: {short(d, 80)})', 'red')
        # ---------------- final result
        if state in ('SUCCESS', 'FAIL', 'HOLD_STOP') and FINAL.search(d):
            self.final = (state, d)
            self.t_end = t
            m = FINAL.search(d)
            m2 = re.search(r'\| targets: (.*)$', d)
            if m2:
                self.parse_targets(m2[1])
            verdict = {'SUCCESS': '성공', 'FAIL': '실패 (일부)', 'HOLD_STOP': '보류 종료'}[state]
            head = d.split(',')[0]
            return self.out(t, f'━━ 회차 결과: {verdict} — 확인 {m[1]}/{m[2]}, 미확인 {m[3]} | {short(head, 60)} '
                               f'| {mmss(t - self.t0)} ━━', 'red' if state != 'SUCCESS' else 'grn')
        if state == 'HOLD_STOP' and d.startswith('STUCK'):
            return self.out(t, f'[정지] 갇힘: {short(d, 100)}', 'red')
        # ---------------- everything else: hidden detail; unknown failures stay visible, shortened
        if state in ('FAIL', 'HOLD_STOP'):
            it = self.item(self.cur) if self.cur is not None and self.items[self.cur].status in ('approaching',
                                                                                                 'picked') else None
            body = re.sub(r' \| (dock_fix|place_check|cand_check)=\{.*$', '', d)
            return self.out(t, f'{self.il(it) if it else "[" + ("실패" if state == "FAIL" else "정지") + "]"} '
                               f'{"실패" if it else ""} {short(body, 130)}'.replace('  ', ' '), 'red')
        if state == 'WARN':
            return self.out(t, f'[주의] {short(d, 130)}', 'yel')
        return R

    # ------------------------------------------------------------ helpers for handle()
    def backend_name(self, b):
        if b == 'vla':
            return 'VLA SmolVLA'
        if b == 'gpt_action':
            return self.model_name()
        return b

    def cand_check(self, t, tid, cap, latency, status, category, action, reason):
        it = self.item(tid)
        k = kind_of(category) if status == 'trash' else None
        if k:
            it.kind, it.kind_src = k, 'cand'
        if action.startswith('mark_gone') or status != 'trash':
            self.counts['rejected_cands'] += 1
            it.status = 'not_trash'
        self.pending_cand.setdefault(cap, []).append((tid, status, category, reason))
        frame = self.find_frame(f'_cand_{cap}_s')
        model = self.frame_model(frame) or self.model_name()
        self.cands.append((tid, status, kind_of(category) if status == 'trash' else None, model))
        verdict = f'쓰레기·{k or category}' if status == 'trash' else '쓰레기 아님'
        files = []
        if frame:
            files.append(os.path.basename(frame).replace('.json', '.jpg'))
        box = ''
        j = self.load(frame)
        if j:
            mb = re.search(rf'#{tid}: box_1000=\[([^\]]*)\], range=(\d+) mm', j.get('prompt', ''))
            if mb:
                box = f' 상자 #{tid} 거리 {mb[2]} mm'
        call = ModelCall(t, model, '후보 확인', it.label, f'candidate_check {cap}',
                         f'손목 영상 {", ".join(files) or "(파일 없음)"}{box}', f'{verdict} — {reason}',
                         f'{latency:.2f} s')
        self.calls.append(call)
        it.models.append(len(self.calls) - 1)
        colour = 'grn' if status == 'trash' else 'dim'
        return self.out(t, f'[후보 확인] {model} · {cap} → {it.label if k else f"T{tid}"}: {verdict} '
                           f'({short(reason, 70)})', colour) + \
            self.sub(f'└ 입력: {call.inputs} | 응답 {latency:.2f} s')

    def parse_targets(self, s):
        for m in re.finditer(r'#(\d+) (\w+) \((-?\d+), (-?\d+)\) mm h(\d+) (\d+)x(\d+) mm seen (\d+)', s):
            it = self.item(int(m[1]))
            it.pos = (int(m[3]), int(m[4]))
            if getattr(it, 'pos0', None) is None:
                it.pos0 = it.pos   # first reported search position (before any pick / push)
            if it.status not in ('not_trash', 'bin'):
                it.status = m[2]
            it.size = f'h{m[5]} {m[6]}x{m[7]}'

    def show_open(self, t, where):
        opn = [it for it in self.items.values() if it.status in ('candidate', 'blocked', 'approaching')]
        txt = ', '.join(f'{it.label} ({it.pos[0]}, {it.pos[1]})' for it in opn if it.pos) or '없음'
        if txt == self.open_shown:
            return []
        self.open_shown = txt
        rej = self.counts['rejected_cands']
        return self.out(t, f'[탐색] {where} 후 열린 후보: {txt}' + (f' | 쓰레기 아님 제외 {rej}' if rej else ''), 'grn')

    def store_bins(self, s):
        for m in re.finditer(r'tag (\d+) \((-?\d+), (-?\d+)\) mm (-?\d+) deg', s):
            self.bins[int(m[1])] = (int(m[2]) / 1000.0, int(m[3]) / 1000.0, float(m[4]))

    def parse_bins(self, t, s):
        self.store_bins(s)
        parts = []
        for m in re.finditer(r'tag (\d+) (?:\((-?\d+), (-?\d+)\) mm[^;]*?(far|inferred|n=\d+)?[^;]*|unseen)', s):
            tag = int(m[1])
            if m[2]:
                src = {'far': '원거리', 'inferred': '추정'}.get(m[4] or '', '')
                parts.append(f'{BIN_NAME.get(tag, tag)} ({m[2]}, {m[3]}){" " + src if src else ""}')
            else:
                parts.append(f'{BIN_NAME.get(tag, tag)} 미확인')
        txt = ' / '.join(parts)
        if not txt or txt == self.bins_shown:
            return []
        self.bins_shown = txt
        return self.out(t, f'[통] {txt} mm')

    def target_state(self, t, tid, st):
        it = self.item(tid)
        prev = it.status
        it.status = st
        R = []
        if st == 'approaching':
            it.visits += 1
            self.touch(it, t)
            if self.cur != tid or prev != 'approaching':
                if it.order is None:
                    it.order = 1 + sum(1 for x in self.items.values() if x.order is not None)
                need = num(r'target_count=(\d+)', self.start_detail, int, 0)
                dest = BIN_NAME.get(KIND_BIN.get(it.kind or '', 0), '통 미정')
                pos = f' ({it.pos[0]}, {it.pos[1]}) mm' if it.pos else ''
                again = f' (방문{it.visits})' if it.visits > 1 else ''
                frac = f'{it.order}/{need}' if need and it.order <= need else f'{it.order} (목표 {need}개 초과: 다시 등록된 물품 포함)' \
                    if need else f'{it.order}'
                R += self.out(t, f'━━ 물품 {frac} · {it.label}{pos} → {dest}'
                                 f'{again} ━━', 'b')
            self.cur = tid
        elif st == 'picked':
            self.delivering = tid
            it.status = 'picked'
        elif st == 'skipped' and prev in ('candidate', 'approaching', 'blocked') and self.cur == tid:
            pass
        return R

    def grasp(self, t, ok, cls, k, n, backend, grip_txt, why):
        it = self.item(self.cur) if self.cur is not None else None
        g = num(r'gripper ([-\d.]+) mm', grip_txt)
        cur = num(r'current ([\d.]+) A', grip_txt)
        meas = []
        if g is not None:
            meas.append(f'그리퍼 {g:.1f} mm')
        if cur is not None:
            meas.append(f'전류 {cur:.2f} A')
        name = self.backend_name(backend)
        R = []
        if ok:
            newk = kind_of(cls)
            note = f', 분류 {cls}'
            if it:
                it.grasp_class = cls
                if newk and it.kind and newk != it.kind:
                    note += f' (후보 확인 {it.kind} → 집기 분류 {newk})'
                if newk:
                    it.kind, it.kind_src = newk, 'grasp'
                it.tries.append({'visit': it.visits, 'k': k, 'backend': backend, 'ok': True, 'text': '성공'})
                self.touch(it, t)
            R += self.out(t, f'{self.il(it) if it else "[집기]"} 방문{it.visits if it else "?"} 집기 {k}/{n} ({name}): '
                             f'성공 — {", ".join(meas)}{note}', 'grn')
        else:
            if it:
                it.tries.append({'visit': it.visits, 'k': k, 'backend': backend, 'ok': False, 'text': why})
                self.touch(it, t)
            closed = ' (끝까지 닫힘)' if g is not None and g < -7.5 else ''
            res = '실패' if why in ('DONE', '') else f'실패 ({why})'
            R += self.out(t, f'{self.il(it) if it else "[집기]"} 방문{it.visits if it else "?"} 집기 {k}/{n} ({name}): '
                             f'{res} — {", ".join(meas)}{closed}', 'yel')
        return R + (self.flush_model(t, it) if it else [])

    def rear_check(self, t, what, where, verdict, rest, js):
        fid = num(r'"id":"([^"]+)"', js, str)
        try:
            raw = json.loads(js).get('raw')
            resp = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except (json.JSONDecodeError, TypeError, AttributeError):
            resp = {}
        if not resp and fid:
            resp = (self.load(os.path.join(self.frames_dir, f'{fid}.json')) or {}).get('response') or {}
        grant = num(r'granted (\d+) mm', rest, int)
        frame = os.path.join(self.frames_dir, f'{fid}.json') if fid else None
        if frame and not os.path.exists(frame):
            frame = None
        if frame:
            self.used_frames.add(frame)
        model = self.frame_model(frame) or 'Gemini'
        reason = resp.get('reason', '') if isinstance(resp, dict) else ''
        call = ModelCall(t, model, '후방 확인', self.items[self.cur].label if self.cur in self.items else '',
                         'rear_check', f'후방 영상 {os.path.basename(frame).replace(".json", ".jpg") if frame else fid}',
                         f'{verdict}{f" → {grant} mm 허용" if grant else ""} — {reason}')
        self.calls.append(call)
        return self.out(t, f'[후방 확인] {model} · {what}: {verdict}{f" ({grant} mm 허용)" if grant else ""} | 입력 '
                           f'{call.inputs.replace("후방 영상 ", "")}', 'dim')

    # ------------------------------------------------------------ model calls (policy / VLA logs)
    def policy_request_from_mission(self, t, instr, tags, req):
        it = self.item(self.delivering if self.delivering is not None else self.cur) \
            if (self.delivering is not None or self.cur is not None) else None
        if '수거함' in instr:
            purpose = '놓기'
        elif '내려놔' in instr:
            purpose = '바닥 내려놓기'
        else:
            return []    # pick requests: the pick result line carries the model I/O
        extra = ' [곧게 맞춤만]' if 'straight_trim_only' in tags else ''
        return self.out(t, f'{self.il(it) if it else "[하역]"} {purpose} 요청 #{req} → {self.model_name()} '
                           f'"{instr}"{extra}')

    def feed_policy(self, t, node, level, msg):
        """gpt.log (gpt_action_node / gemini_action_node)."""
        R = []
        if 'gemini' in node or 'gpt' in node:
            self.policy_node = node
        m = re.match(r'^\[준비 완료\] (GPT|Gemini) 조작 노드 \| 모델=([^ |]+)', msg)
        if m:
            self.policy_model[m[1].lower()] = m[2]
            return []
        m = re.match(r'^\[시작\] 회차=(\S+) \| 지시=(.*)$', msg)
        if m:
            self.pol_req[m[1]] = {'t': t, 'instr': m[2], 'steps': 0, 'lat': []}
            return []
        m = re.match(r'^\[판단\] (?:Gemini|GPT) 응답 수신 \| ([\d.]+)초', msg)
        if m and self.pol_req:
            last = list(self.pol_req.values())[-1]
            last['lat'].append(float(m[1]))
            return []
        m = re.match(r'^\[완료\] 회차=(\S+) \| 결과=([^|]+?) \|.*?소요=([\d.]+)초', msg)
        if m:
            req = self.pol_req.pop(m[1], {'t': t, 'instr': '?', 'lat': []})
            return self.policy_call(t, m[1], req, m[2].strip(), float(m[3]))
        return R

    def policy_call(self, t, rid, req, result, total):
        model = self.model_name()
        mname = self.policy_model.get(model.lower(), '')
        instr = req['instr']
        if '수거함' in instr:
            purpose = '놓기 확인'
        elif '내려놔' in instr:
            purpose = '바닥 내려놓기'
        else:
            purpose = '집기 판단'
        tid = self.delivering if (purpose != '집기 판단' and self.delivering is not None) else self.cur
        it = self.items.get(tid) if tid is not None else None
        # frames: <rid>_<step>.{json,jpg,_depth.png} for decisions; *_place*.json in [start, end] for bin places
        inputs, outputs = [], []
        steps = sorted(glob.glob(os.path.join(self.frames_dir, f'{rid}_[0-9]*.json')),
                       key=lambda p: int(re.search(r'_(\d+)\.json$', p)[1]) if re.search(r'_(\d+)\.json$', p) else 0)
        for p in steps:
            self.used_frames.add(p)
            j = self.load(p) or {}
            base = os.path.basename(p)[:-5]
            files = [f for f in (f'{base}.jpg', f'{base}_depth.png') if os.path.exists(os.path.join(self.frames_dir, f))]
            grid = self.grid_summary(j.get('prompt', ''))
            rag = ' + cuRobo RAG 참조' if 'RAG REFERENCES' in j.get('prompt', '') else ''
            inputs.append(f'{" + ".join(files) or base}{grid}{rag} (프롬프트 {len(j.get("prompt", ""))}자)')
            outputs.append(self.decision_text(j.get('response')))
        if purpose != '집기 판단':
            t_end = int(t) + 2
            for p in sorted(glob.glob(os.path.join(self.frames_dir, '*_place*.json'))):
                ts = int(os.path.basename(p).split('_')[0])
                if int(req['t']) - 1 <= ts <= t_end and p not in self.used_frames:
                    self.used_frames.add(p)
                    j = self.load(p) or {}
                    base = os.path.basename(p)[:-5]
                    if j.get('instruction', '').startswith('place_check'):
                        inputs.append(f'놓은 뒤 손목 영상 {base}.jpg + {base}_depth.png')
                        r = j.get('response') or {}
                        if isinstance(r, dict):
                            outputs.append(f'통 안={r.get("in_bin")} 물체 픽셀 ({r.get("item_u")}, {r.get("item_v")}) — '
                                           f'{r.get("reason", "")}')
                    elif base.endswith('_place_pre'):
                        inputs.append(f'놓기 전 {base}.jpg')
        lat = f'응답 {", ".join(f"{x:.2f}" for x in req.get("lat", []))} s, ' if req.get('lat') else ''
        call = ModelCall(t, f'{model}{f" ({mname})" if mname else ""}', purpose, it.label if it else '',
                         instr, ' / '.join(inputs) or '(저장된 입력 없음)', ' / '.join(o for o in outputs if o) or result,
                         f'{lat}전체 {total:.2f} s → {result}')
        self.calls.append(call)
        if it:
            it.models.append(len(self.calls) - 1)
        self.pending_call = call
        if purpose == '집기 판단':
            return []    # shown under the pick result line (flush_model)
        return self.call_lines(call)

    def call_lines(self, c):
        return (self.sub(f'├ {c.model} 입력: 지시 "{c.instruction}" + {c.inputs}', 'cyn') +
                self.sub(f'└ {c.model} 출력: {short(c.output, 160)}{f" | {c.extra}" if c.extra else ""}', 'cyn'))

    def flush_model(self, t, it):
        """After a pick result: the model call(s) that made it (GPT/Gemini decision or VLA episode)."""
        R = []
        c = getattr(self, 'pending_call', None)
        if c is not None and c.purpose == '집기 판단':
            R += self.call_lines(c)
            self.pending_call = None
        v = self.vla_req
        if v is not None and (v.get('done') or v['ok'] or v['rej'] or v['block']):
            w = ', '.join(x for x in (self.vla_ckpt and f'가중치 {self.vla_ckpt}', self.vla_model) if x)
            c = ModelCall(v['t'], f'VLA SmolVLA{f" ({w})" if w else ""}', '집기 실행', it.label,
                          v['instr'], f'{v.get("cam", "손목")} RGB-D 실시간 + 관절 상태 (원본: bag /rgbd/frame, '
                          '/vla/model_raw)', f'명령 승인 {v["ok"]} / 거부 {v["rej"]} / 차단 {v["block"]}'
                          + (f' (거부 사유: {short("; ".join(v["why"]), 80)})' if v['why'] else ''),
                          v.get('end', ''))
            self.calls.append(c)
            it.models.append(len(self.calls) - 1)
            R += self.call_lines(c)
            self.vla_req = None
        return R

    def feed_vla(self, t, node, level, msg):
        m = re.match(r'^\[준비 완료\] SmolVLA \| 모델=([^ |]+)', msg) or \
            re.match(r'^VLA worker ready \| ckpt=\S*?checkpoints/(\S+?)/?(?:\s|$)', msg)
        if m:
            self.vla_model = m[1]
            return []
        m = re.match(r"^Started VLA instruction: raw='([^']*)'.*?\(cam=([^)]+)\)", msg)
        if m:
            msg = f'[지시 수신] {m[1]} | 카메라={m[2]}'
        elif msg.startswith('[ACCEPT]'):
            msg = '[명령 승인]'
        elif msg.startswith('[REJECT]'):
            msg = '[명령 거부] 사유=' + (num(r'reason=(.*)$', msg, str) or msg[9:])
        m = re.search(r'\[시작\] \[SmolVLA\] 모델 실행 \|.*가중치=([^ |]+)', msg)
        if m:
            self.vla_ckpt = m[1]
            return []
        m = re.match(r'^\[지시 수신\] (.*?)(?: \| 카메라=(\S+))?$', msg)
        if m:
            self.vla_req = {'t': t, 'instr': m[1], 'cam': m[2] or '손목', 'ok': 0, 'rej': 0, 'block': 0, 'why': [],
                            'done': False}
            return []
        v = self.vla_req
        if v is None:
            return []
        if msg.startswith('[명령 승인]'):
            v['ok'] += 1
        elif msg.startswith('[명령 거부]'):
            v['rej'] += 1
            w = num(r'사유=(.*)$', msg, str)
            if w and w not in v['why']:
                v['why'].append(w)
        elif msg.startswith('[실행 차단]'):
            v['block'] += 1
            w = num(r'사유=(.*)$', msg, str)
            if w and w not in v['why']:
                v['why'].append(w)
        elif msg.startswith('[집기 완료]'):
            v['done'], v['end'] = True, short(msg[len('[집기 완료] '):], 60)
        elif msg.startswith('[중지]'):
            v['done'] = True
            v.setdefault('end', '중지')
        return []

    # ------------------------------------------------------------ frames
    def find_frame(self, needle):
        if not self.frames_dir or not os.path.isdir(self.frames_dir):
            return None
        hits = sorted(p for p in glob.glob(os.path.join(self.frames_dir, f'*{needle}*.json')))
        for p in hits:
            if p not in self.used_frames:
                self.used_frames.add(p)
                return p
        return hits[-1] if hits else None

    @staticmethod
    def load(p):
        if not p:
            return None
        try:
            with open(p, encoding='utf-8') as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def frame_model(self, p):
        j = self.load(p)
        if not j:
            return None
        mdl = str(j.get('model', ''))
        return 'Gemini' if 'gemini' in mdl else ('GPT' if mdl else None)

    @staticmethod
    def grid_summary(prompt):
        m = re.search(r'Obstacle depth grid[^\n]*\n((?:\s*[-\d.]+(?:\s+[-\d.]+)+\n)+)', prompt or '')
        if not m:
            return ''
        vals = [float(v) for v in m[1].split()]
        near = [v for v in vals if v > 0]
        return f' + depth 그리드({f"최근접 {min(near):.2f} m, {len(near)}/{len(vals)}칸" if near else "장애물 없음"})'

    @staticmethod
    def decision_text(r):
        if not isinstance(r, dict):
            return short(r, 120) if r else ''
        act = {'pick': '집기', 'place': '놓기', 'bin_place': '수거함 배치', 'go_to': '이동', 'approach': '접근',
               'search': '탐색', 'stop': '정지', 'hold': '보류'}.get(r.get('action'), r.get('action', '?'))
        out = f'{act} | 대상 {r.get("target_name") or "없음"}'
        if isinstance(r.get('target_u'), (int, float)) and r['target_u'] >= 0:
            out += f' 픽셀 ({r["target_u"]:.2f}, {r.get("target_v", -1):.2f})'
        for k in ('posture', 'width_class'):
            if r.get(k) not in (None, '', 'none'):
                out += f' {k}={r[k]}'
        if r.get('observation'):
            out += f' — {r["observation"]}'
        return out

    # ------------------------------------------------------------ summary.md
    def item_rows(self):
        rows = []
        for it in sorted(self.items.values(), key=lambda x: (x.order is None, x.order or 0, x.id)):
            if it.status in ('not_trash', 'bin'):
                continue
            pos = f'({it.pos[0]}, {it.pos[1]})' if it.pos else '-'
            ok = [x for x in it.tries if x['ok']]
            bad = [x for x in it.tries if not x['ok']]
            if ok:
                o = ok[0]
                pick = f'{self.backend_name(o["backend"])} 방문{o["visit"]} {o["k"]}회째 성공'
                if bad:
                    pick += f' (실패 {len(bad)})'
            elif bad:
                hold = sum(1 for x in bad if x['text'] == 'HOLD')
                pick = f'실패 {len(bad) - hold}회' + (f', HOLD {hold}' if hold else '') + \
                    f' ({", ".join(sorted({self.backend_name(x["backend"]) for x in bad}))})'
            else:
                pick = '-'
            verdict = it.place or {'picked': '들고 있음/미완', 'gone': '사라짐', 'skipped': '건너뜀',
                                   'blocked': '막힘(미해결)', 'candidate': '미방문' if not it.visits else '미완',
                                   'approaching': '미완'}.get(it.status, it.status)
            if '재확인 사라짐' in it.notes and not it.place:
                verdict = f'사라짐 ×{it.notes.count("재확인 사라짐")}'
            err = f'{it.error_mm} mm' if it.error_mm is not None else '-'
            dur = mmss(it.t_last - it.t_first) if it.t_first is not None else '-'
            kind = it.kind or '?'
            if it.grasp_class and kind_of(it.grasp_class) != kind:
                kind += f' ({it.grasp_class})'
            rows.append((f'T{it.id}', kind, pos, it.visits or '-', pick, BIN_NAME.get(it.bin, '-') if it.bin else '-',
                         verdict, err, dur))
        return rows

    def node_lines(self):
        return [f'{datetime.fromtimestamp(t).strftime("%H:%M:%S") if t else "        "}  {txt}'
                for t, txt in self.nodes]

    def summary_md(self):
        L = [f'# 미션 요약 — {os.path.basename(self.dir.rstrip("/")) or "?"}', '']
        st = self.final[0] if self.final else None
        verdict = {'SUCCESS': '성공', 'FAIL': '실패 (일부)', 'HOLD_STOP': '보류 종료'}.get(st, '결과 이벤트 없음 (중단)')
        start = datetime.fromtimestamp(self.t0).strftime('%Y-%m-%d %H:%M:%S') if self.t0 else '?'
        m = FINAL.search(self.final[1]) if self.final else None
        L += ['| 항목 | 값 |', '|---|---|',
              f'| 회차 ID | `{self.run_id}` |', f'| 모드 / 환경 | {MODE_KO.get(self.mode, self.mode)} / {self.env} |',
              f'| 시작 | {start} |',
              f'| 소요 | {mmss((self.t_end or self.t0 or 0) - (self.t0 or 0))} |',
              f'| 결과 | **{verdict}**' + (f' — 확인 {m[1]}/{m[2]}, 미확인 {m[3]}' if m else '') + ' |',
              f'| 집기 모델 | {self.models_used("집기")} |', f'| 놓기·확인 모델 | {self.models_used("놓기")} |',
              f'| Nav2 실패 / 재도킹 / 쓰레기 아님 제외 | {self.counts["nav_fail"]} / {self.counts["redock"]} / '
              f'{self.counts["rejected_cands"]} |', '']
        if self.final:
            L += ['결과 이벤트 원문:', '', '```', self.final[1], '```', '']
        L += ['## 물품별 결과', '',
              '| 물품 | 종류 | 위치 (mm, 지도) | 방문 | 집기 | 하역 통 | 배치 판정 | 통 중심 오차 | 소요 |',
              '|---|---|---|---|---|---|---|---|---|']
        L += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in self.item_rows()]
        L += ['', '종류: 후보 확인(GPT/Gemini) 분류, 집기 후 분류가 다르면 괄호. 배치 오차는 손목 depth로 잰 물체 윗면 중심 기준.', '']
        L += self.accuracy_md()
        if self.calls:
            L += ['## 모델 호출 (누가 · 무슨 입력 · 무슨 출력)', '',
                  '| 시각 | 물품 | 모델 | 용도 | 지시 | 입력 | 출력 | 소요/결과 |', '|---|---|---|---|---|---|---|---|']
            for c in self.calls:
                cells = [self.at(c.t), c.item or '-', c.model, c.purpose, c.instruction, c.inputs, c.output, c.extra]
                L.append('| ' + ' | '.join(short(x, 220).replace('|', '/') for x in cells) + ' |')
            L += ['', f'입력 파일은 `gpt_frames/` (GPT·Gemini 프롬프트 원문은 같은 이름 .json의 `prompt`). '
                      'VLA 입력 영상·원출력은 bag의 `/rgbd/frame`, `/vla/model_raw`.', '']
        if self.nodes:
            L += ['## 노드 기동', '', '```'] + self.node_lines() + ['```', '']
        L += ['## 진행 기록', '', '```'] + [ANSI.sub('', x[1]) for x in self.lines] + ['```', '',
              '원문 이벤트: `mission.log` (`/mission/events`와 같은 내용). 이 파일은 `tools/mission_digest.py`로 다시 만들 수 있음.']
        return '\n'.join(L) + '\n'

    # ------------------------------------------------------------ accuracy
    def accuracy_md(self):
        """정확도: Isaac 진실값 비교(있을 때) + 자체 측정(진실값 아님)."""
        L = ['## 정확도', '']
        L += self.truth_md()
        L += ['### 자체 측정 (모든 회차, 진실값 아님 — 로봇 자신의 관측끼리 비교)', '',
              '| 항목 | 값 | 기준 |', '|---|---|---|']

        def stat(v):
            return f'평균 {sum(v) / len(v):.0f} / 최대 {max(v):.0f} mm (n={len(v)})' if v else '-'
        by = {}
        for it in self.items.values():
            for x in it.tries:
                b = by.setdefault(self.backend_name(x['backend']), [0, 0])
                b[1] += 1
                b[0] += 1 if x['ok'] else 0
        for name, (ok, n) in sorted(by.items()):
            L.append(f'| 집기 성공률 · {name} | {ok}/{n} ({100 * ok / n:.0f}%) | 그리퍼 간격·전류로 들고 있음 확인 |')
        placed = [it for it in self.items.values() if it.place in ('성공', '미확인')]
        ok = [it for it in placed if it.place == '성공']
        if placed:
            L.append(f'| 수거함 배치 확인률 | {len(ok)}/{len(placed)} ({100 * len(ok) / len(placed):.0f}%) | '
                     '놓은 뒤 손목 영상(모델) + depth 3D가 통 상자 안 |')
        err = [it.error_mm for it in ok if it.error_mm is not None]
        L.append(f'| 통 중심 오차 | {stat(err)} | 물체 윗면 중심 ↔ 태그로 추정한 통 중심 (태그 위치 수 cm 오차 포함) |')
        L.append(f'| 3D 위치 재현성 | {stat(self.recheck_mm)} | 탐색 때 위치 ↔ 다가가서 재확인한 위치 |')
        app = [abs(a - w) for a, w in self.approach_mm]
        L.append(f'| 접근 거리 오차 | {stat(app)} | 도착 후 대상까지 거리 ↔ 목표 거리 |')
        L.append(f'| 수거함 정차 오차 | {stat(self.dock_mm)} | 정지 위치 ↔ 목표 정지 위치 |')
        kept = [c for c in self.cands if c[1] == 'trash']
        if self.cands:
            gone = sum(1 for c in kept if '재확인 사라짐' in self.items[c[0]].notes)
            seen = sum(1 for c in kept if self.items[c[0]].visits)
            L.append(f'| 후보 확인 판정 | 쓰레기 {len(kept)} / 아님 {len(self.cands) - len(kept)} | '
                     f'{", ".join(sorted({c[3] for c in self.cands}))} 판정 수 (정답 여부는 진실값 필요) |')
            if seen:
                L.append(f'| 쓰레기 판정 후 재확인에서 사라짐 | {gone}/{seen} | 오검출 또는 밀림 (구분 불가) |')
        agree = [(it.kind, kind_of(it.grasp_class)) for it in self.items.values()
                 if it.grasp_class and any(c[0] == it.id and c[2] for c in self.cands)]
        if agree:
            first = {c[0]: c[2] for c in self.cands if c[2]}
            same = sum(1 for it in self.items.values() if it.grasp_class and first.get(it.id)
                       and kind_of(it.grasp_class) == first[it.id])
            n = sum(1 for it in self.items.values() if it.grasp_class and first.get(it.id))
            L.append(f'| 종류 일치 (후보 확인 ↔ 집기 분류) | {same}/{n} | 두 모델 판단끼리 비교 |')
        L += ['', 'VLM 유형별 정확도(정상/모호/부재)와 자율 성공률은 사전 지정한 평가 회차끼리 모아 계산 '
                  '(CLAUDE.md 시험·집계 규칙). 이 회차 하나의 값이 아님.', '']
        return L

    def truth_md(self):
        T = self.truth
        if T is None:
            why = '실물 회차라 진실값 없음 — 위치·배치 오차는 줄자 실측으로 별도 기록' if self.env == '실물' else \
                (getattr(self, 'truth_note', '') or 'bag에 /sim/items 없음')
            return [f'### 진실값 비교: 없음 ({why})', '']
        L = ['### 진실값 비교 (Isaac `/sim/items`, 지도 좌표)', '']
        start, end, kinds = T['start'], T['end'], T['kinds']
        dets = [it for it in self.items.values() if getattr(it, 'pos0', None) and it.status != 'bin']

        def near(p, pool, r=0.15):
            best = None
            for name, q in pool.items():
                d = ((p[0] / 1000.0 - q[0]) ** 2 + (p[1] / 1000.0 - q[1]) ** 2) ** 0.5
                if d <= r and (best is None or d < best[1]):
                    best = (name, d)
            return best
        match = {it.id: near(it.pos0, start) for it in dets}
        L += ['| 진실 물품 | 진짜 종류 | 진실 위치 (mm) | 찾은 후보 | 위치 오차 | 후보 확인 판정 | 종류 판단 | 끝 위치 | 실제로 통 안 | 로봇 판정 |',
              '|---|---|---|---|---|---|---|---|---|---|']
        found_err, cand_ok, kind_ok, place_ok = [], [0, 0], [0, 0], [0, 0]
        for name in sorted(start):
            q = start[name]
            hits = [it for it in dets if match[it.id] and match[it.id][0] == name]
            it = min(hits, key=lambda x: match[x.id][1]) if hits else None
            real = kinds.get(name, '?')
            e = q_end = end.get(name, q)
            inb = self.in_bin(q_end)
            truth_in = f'{BIN_NAME.get(inb, inb)}' + ('' if inb is None or KIND_BIN.get(real) == inb else ' (틀린 통)') \
                if inb is not None else '아니오'
            if it:
                d = match[it.id][1] * 1000
                found_err.append(d)
                cc = [c for c in self.cands if c[0] == it.id]
                ccs = (('쓰레기' if cc[0][1] == 'trash' else '아님 ✗') if cc else '-')
                kind_said = kind_of(it.grasp_class) or (cc[0][2] if cc else None)
                if kind_said:
                    kind_ok[1] += 1
                    kind_ok[0] += kind_said == real
                robot = it.place or '-'
                if it.place in ('성공', '미확인'):
                    place_ok[1] += 1
                    place_ok[0] += (it.place == '성공') == (inb is not None)
                row = [name, real, f'({q[0] * 1000:.0f}, {q[1] * 1000:.0f})', f'T{it.id}', f'{d:.0f} mm', ccs,
                       f'{kind_said or "-"}{"" if not kind_said or kind_said == real else " ✗"}',
                       f'({e[0] * 1000:.0f}, {e[1] * 1000:.0f})', truth_in, robot]
            else:
                row = [name, real, f'({q[0] * 1000:.0f}, {q[1] * 1000:.0f})', '못 찾음', '-', '-', '-',
                       f'({e[0] * 1000:.0f}, {e[1] * 1000:.0f})', truth_in, '-']
            L.append('| ' + ' | '.join(row) + ' |')
        # candidate-check confusion: every checked blob, trash or not, against the true items
        tp = fp = fn = tn = 0
        for tid, st, _, _ in self.cands:
            it = self.items.get(tid)
            hit = bool(it and getattr(it, 'pos0', None) and near(it.pos0, start))
            if st == 'trash':
                tp, fp = tp + hit, fp + (not hit)
            else:
                fn, tn = fn + hit, tn + (not hit)
        n_found = len({match[i][0] for i in match if match[i]})
        L += ['', '| 지표 | 값 |', '|---|---|',
              f'| 검출률 (진실 물품 중 후보로 찾음, 0.15 m 이내) | {n_found}/{len(start)} |']
        if found_err:
            L.append(f'| 탐색 위치 오차 (후보 ↔ 진실 중심) | 평균 {sum(found_err) / len(found_err):.0f} / '
                     f'최대 {max(found_err):.0f} mm |')
        if tp + fp + fn + tn:
            L.append(f'| 후보 확인 정확도 (쓰레기/아님) | {tp + tn}/{tp + fp + fn + tn} '
                     f'({100 * (tp + tn) / (tp + fp + fn + tn):.0f}%) — 맞는 쓰레기 {tp}, 오검출 {fp}, 놓침 {fn}, 맞는 아님 {tn} |')
        if kind_ok[1]:
            L.append(f'| 종류 정답률 (집기 분류, 없으면 후보 확인) | {kind_ok[0]}/{kind_ok[1]} |')
        if place_ok[1]:
            L.append(f'| 배치 판정 일치 (로봇 성공/미확인 ↔ 실제 통 안) | {place_ok[0]}/{place_ok[1]} |')
        n_in = sum(1 for name in start if self.in_bin(end.get(name, start[name])) is not None)
        L += [f'| 실제로 통 안에 들어간 물품 | {n_in}/{len(start)} |', '',
              f'진실값: bag `/sim/items` 처음·마지막 메시지의 `items_centre_map`, 종류는 isaac.log props. '
              f'"실제로 통 안"은 끝 위치가 미션이 태그로 등록한 통 상자(246×196 mm + 20 mm) 안인지 — 통 자체의 진실 위치는 '
              f'기록되지 않아 태그 추정 오차(수 cm)가 섞임.', '']
        return L

    def in_bin(self, q):
        import math
        for tag, (x, y, yaw) in self.bins.items():
            a = math.radians(yaw)
            cx, cy = x - 0.0965 * math.cos(a), y - 0.0965 * math.sin(a)
            dx, dy = q[0] - cx, q[1] - cy
            along = dx * math.cos(a) + dy * math.sin(a)        # tag normal: bin depth 196 mm
            across = -dx * math.sin(a) + dy * math.cos(a)      # along the wall: 246 mm
            if abs(along) <= 0.098 + 0.02 and abs(across) <= 0.123 + 0.02:
                return tag
        return None

    def models_used(self, which):
        names = sorted({c.model for c in self.calls if which in c.purpose or (which == '집기' and c.purpose == '집기 실행')})
        return ', '.join(names) or '-'


# ---------------------------------------------------------------- file parsing
def parse_mission_line(line):
    """-> (ts, kind, payload) kind in event / safety / ready / None."""
    line = ANSI.sub('', line.rstrip('\n'))
    m = ROS_HEAD.match(line)
    if not m:
        return None
    ts, msg = float(m[2]), m[4]
    e = RUN_EVENT.match(msg)
    if e:
        return ts, 'event', (e[1], e[2], e[3], e[4])
    e = KO_EVENT.match(msg)
    if e:
        st = KO_STATE.get(e[2], 'OTHER')
        d = e[3]
        if st == 'OTHER' and d.startswith('placed, not confirmed'):
            st = 'UNVERIFIED'
        return ts, 'event', (e[1], '', st, d)
    if 'SAFETY STOP' in msg or '[안전 정지]' in msg:
        return ts, 'safety', msg
    if msg.startswith('[준비 완료]') or 'mission_node ready' in msg:
        return ts, 'ready', msg
    return None


def node_records(run_dir):
    """Node start-up / ready / died lines from the launcher and every node log."""
    recs = []
    lp = os.path.join(run_dir, 'launcher.log')
    if os.path.exists(lp):
        for line in open(lp, encoding='utf-8', errors='replace'):
            m = re.match(r'^(\d+\.\d+) \[([^\]]+)\] \[([^\]]+)\] (.*)$', line.rstrip('\n'))
            if not m:
                continue
            if m[2] == '기동':
                cmd = re.sub(r"source '[^']*\.env'", 'source .env', m[4])
                recs.append((float(m[1]), f'[기동] {m[3]}.log ← {short(cmd, 150)}'))
            elif m[2] in ('완료', '오류', '주의', '시작'):
                recs.append((float(m[1]), f'[{m[2]}] {m[3]}: {short(m[4], 120)}'))
    for p in sorted(glob.glob(os.path.join(run_dir, '*.log'))):
        name = os.path.basename(p)
        if name in ('launcher.log', 'mission_brief.log'):
            continue
        started = []
        for line in open(p, encoding='utf-8', errors='replace'):
            line = ANSI.sub('', line.rstrip('\n'))
            w = LAUNCH_WRAPPED.match(line)
            if w:
                line = w[2]
            m = re.match(r'^\[INFO\] \[([\w.-]+?)-\d+\]: process started with pid', line)
            if m:
                started.append(m[1])
                continue
            m = re.match(r'^\[(?:ERROR|INFO)\] \[([\w.-]+?)-\d+\]: process has (died|finished cleanly)', line)
            if m and m[2] == 'died':
                code = num(r'exit code (-?\d+)', line, int)
                why = '종료 신호(중단 시)' if code in (-2, -9, -15, 130, 137, 143) else f'비정상 종료 (exit code {code})'
                recs.append((None, f'[종료] {name}: {m[1]} {why}'))
                continue
            m = ROS_HEAD.match(line)
            if m and (m[4].startswith('[준비 완료]') or re.search(r'\bready\b', m[4][:60]) or
                      'Managed nodes are active' in m[4] or 'Starting recording' in m[4]):
                recs.append((float(m[2]), f'[준비] {name}: {m[3]} — {short(ANSI.sub("", m[4]), 110)}'))
        if started:
            recs.append((None, f'[프로세스] {name}: {", ".join(started)}'))
    timed = sorted((r for r in recs if r[0] is not None), key=lambda r: r[0])
    return timed + [r for r in recs if r[0] is None]


def read_ros_lines(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, encoding='utf-8', errors='replace'):
        line = ANSI.sub('', line.rstrip('\n'))
        m = ROS_HEAD.match(line)
        if m:
            out.append((float(m[2]), m[3], m[1], m[4].strip()))
    return out


def digest_dir(run_dir):
    """Offline: all records of a run folder merged by time."""
    dg = Digest(run_dir)
    for t, txt in node_records(run_dir):
        dg.feed_node(t, txt)
    recs = []
    for line in open(os.path.join(run_dir, 'mission.log'), encoding='utf-8', errors='replace'):
        p = parse_mission_line(line)
        if p:
            recs.append((p[0], 0, 'm', p))
    for t, node, lvl, msg in read_ros_lines(os.path.join(run_dir, 'gpt.log')):
        recs.append((t, 1, 'g', (node, lvl, msg)))
    for t, node, lvl, msg in read_ros_lines(os.path.join(run_dir, 'vla.log')):
        recs.append((t, 1, 'v', (node, lvl, msg)))
    vp = os.path.join(run_dir, 'vla.log')
    if os.path.exists(vp):   # "14:34:20 [시작] [SmolVLA] … 가중치=best" (plain launcher print)
        for line in open(vp, encoding='utf-8', errors='replace'):
            if '[SmolVLA] 모델 실행' in line:
                dg.feed_vla(None, '', 'INFO', line.strip())
    out = []
    for t, _, src, p in sorted(recs, key=lambda r: (r[0], r[1])):
        out += feed(dg, src, t, p)
    return dg, out


def feed(dg, src, t, p):
    if src == 'm':
        kind = p[1]
        if kind == 'event':
            run, mode, st, d = p[2]
            return dg.feed_event(t, run, mode or getattr(dg, 'ready_mode', ''), st, d)
        if kind == 'ready':
            m = re.search(r'모드=(\S+)', p[2]) or re.search(r'mode=(\w+)', p[2])
            if m:
                dg.ready_mode = {v: k for k, v in MODE_KO.items()}.get(m[1], m[1])
            return []
        if kind == 'safety' and dg.t0 is not None:
            dg.counts['safety_stop'] += 1
            return dg.out(t, '[안전 정지] 수동 중단 요청', 'red')
        return []
    node, lvl, msg = p
    if src == 'g':
        return dg.feed_policy(t, node, lvl, msg)
    return dg.feed_vla(t, node, lvl, msg)


COL = {'dim': '\033[2m', 'b': '\033[1m', 'red': '\033[31m', 'grn': '\033[32m', 'yel': '\033[33m', 'cyn': '\033[36m'}


def paint(text, colour, tty):
    return f'{COL[colour]}{text}\033[0m' if tty and colour in COL else text


def load_truth(run_dir):
    """Isaac ground truth: (first, last) /sim/items items_centre_map + kinds from isaac.log. None for real runs."""
    if 'isaac_runs' not in run_dir:
        # real runs have no /sim/items; opening the bag while the recorder still writes it made rosbag2 print
        # "Could not open ... with 'mcap'" errors on the terminal at the result event (the bag itself was fine)
        return None, ''
    bag = os.path.join(run_dir, 'bag')
    if not os.path.isdir(bag):
        return None, 'bag 없음 (BAG=1로 실행해야 진실값 비교 가능)' if 'isaac_runs' in run_dir else ''
    kinds = {}
    ip = os.path.join(run_dir, 'isaac.log')
    if os.path.exists(ip):
        for line in open(ip, encoding='utf-8', errors='replace'):
            if 'floor items' in line:
                for m in re.finditer(r'(Item\d+):([\w-]+)', line):
                    kinds[m[1]] = kind_of(m[2]) or m[2]
    try:
        import warnings
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from std_msgs.msg import String
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        meta = glob.glob(os.path.join(bag, '*.mcap')) + glob.glob(os.path.join(bag, '*.db3'))
        sid = 'mcap' if any(p.endswith('.mcap') for p in meta) else ''
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=sid), rosbag2_py.ConverterOptions('', ''))
        if '/sim/items' not in {t.name for t in r.get_all_topics_and_types()}:
            return None, 'bag에 /sim/items 없음'
        r.set_filter(rosbag2_py.StorageFilter(topics=['/sim/items']))
        first = last = None
        while r.has_next():
            _, data, _ = r.read_next()
            j = json.loads(deserialize_message(data, String).data)
            pos = j.get('items_centre_map') or j.get('items_map')
            if pos:
                first = first or pos
                last = pos
    except Exception as e:   # bag still open (live run) / no ROS env
        return None, f'bag 읽기 실패: {type(e).__name__}'
    if not first:
        return None, '/sim/items에 지도 좌표 없음'
    return {'start': first, 'end': last, 'kinds': kinds}, ''


def write_files(dg, run_dir):
    dg.nodes = node_records(run_dir)   # node logs keep growing during a live run
    if dg.truth is None:
        dg.truth, dg.truth_note = load_truth(run_dir)
    with open(os.path.join(run_dir, 'mission_brief.log'), 'w', encoding='utf-8') as f:
        for _, txt, _ in dg.lines:
            f.write(ANSI.sub('', txt) + '\n')
    with open(os.path.join(run_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(dg.summary_md())


def latest_run():
    runs = sorted(glob.glob('logs/real_runs/*/mission.log') + glob.glob('logs/isaac_runs/*/mission.log'),
                  key=os.path.getmtime)
    if not runs:
        sys.exit('mission.log 있는 로그 폴더가 없습니다. 경로를 지정하세요.')
    return os.path.dirname(runs[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir', nargs='?', help='run log folder (default: latest)')
    ap.add_argument('--write', action='store_true', help='write mission_brief.log + summary.md into the folder')
    ap.add_argument('--quiet', action='store_true', help='no terminal output')
    a = ap.parse_args()
    d = a.dir or latest_run()
    if not os.path.exists(os.path.join(d, 'mission.log')):
        sys.exit(f'{d}/mission.log 없음')
    dg, lines = digest_dir(d)
    if not a.quiet:
        tty = sys.stdout.isatty()
        for t, txt in dg.nodes:
            print(paint(f'{datetime.fromtimestamp(t).strftime("%H:%M:%S") if t else "        "}  {txt}', 'dim', tty))
        for txt, c in lines:
            print(paint(txt, c, tty))
        print()
        for r in dg.item_rows():
            print('  ' + ' | '.join(str(c) for c in r))
    if a.write:
        write_files(dg, d)
        if not a.quiet:
            print(f'\n→ {d}/summary.md, mission_brief.log')


if __name__ == '__main__':
    main()
