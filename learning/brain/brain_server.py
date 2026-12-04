"""실물 로봇용 두뇌 서버: Qwen2.5-1.5B 두뇌 v5(로컬 GPU)를 HTTP JSON으로 연다. 클라우드 API는 쓰지 않는다.

로봇(pa18)의 분리수거 미션 노드가 명령 해석과 결과 보고를 여기에 묻는다(`factrio_policy/brain_client`).
실물 로봇은 Isaac 경기장처럼 기술을 하나씩 부를 수 없고 미션 노드가 찾기·집기·넣기를 한 번에 하므로,
두뇌가 고를 수 있는 행동을 sort(분리수거, 종류 지정) / answer(답) / ask(되묻기)로 좁힌다.

  POST /v1/intent  {"instruction": "캔만 분리수거해줘"}
    → {"do": "sort", "kinds": ["can"], "is_recycle": true, "target_filter": "can", "say": "", "thought": ..., "latency_ms": ...}
       멈춰·정지·그만이면 두뇌를 거치지 않고 {"do": "stop", "cancel": true}
  POST /v1/report  {"instruction": ..., "kinds": [...], "events": [{"state": "PICK_SUCCESS", "reason": ...}, ...]}
    → {"say": 결과 보고 문장, "summary": 두뇌에 준 결과 문장, ...}
  GET  /health

사용: python3 learning/brain/brain_server.py [--port 47620] [--fast]
  어댑터: BRAIN_CKPT, PLANNER 환경 변수(기본은 distill 폴더). Qwen 작업자를 다른 PC GPU에서 돌리려면 QWEN_REMOTE 등(qwen_planner.py).
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _d in ('learning/planner', 'learning/brain'):
    if str(_REPO / _d) not in sys.path:
        sys.path.append(str(_REPO / _d))

import brain_io as B  # noqa: E402

DIST = Path(os.environ.get('DIST', Path.home() / 'waffle_mpx/learning_runs/trash-compare/distill'))
STOP = re.compile(r'(멈춰|멈추|정지|그만|스톱|stop)', re.I)
INTENT_DO = ['sort', 'answer', 'ask']
# 미션 노드 사건 → 두뇌에 줄 결과 문장 조각
EVENT_KO = {
    'PICK_SUCCESS': '집기 성공', 'PICK_MISSED': '집기 실패(놓침)', 'PLACED_IN_BIN': '수거함에 넣음', 'MISSION_DONE': '미션 끝', 'IGNORED': '분리수거 명령이 아니라 하지 않음',
    'SENSOR_TIMEOUT': '센서 준비 안 됨(브링업 확인 필요)', 'ERROR': '오류', 'DRY_RUN_DONE': '시험 모드(움직임 없음)로 확인만 함',
    'DRY_RUN_COMPLETE': '시험 모드 확인 끝', 'APPROACH_RETRY': '접근 중단 후 다시 찾음', 'RETRY_DEPTH': '거리 측정을 위해 더 다가감',
    'SCAN_BIN_TAG': '수거함 태그 읽음', 'CANCELLED': '사용자가 멈춤',
}


def real_world():
    """실물 로봇이 미션을 시작할 때 두뇌가 보는 상태: 아직 아무것도 찾지 않았고 수거함 태그도 읽지 않음"""
    return B.world_dict(B.START_XY, 0., None, [], False, None, bins_read={})


def summarize(events, kinds):
    """미션 노드 사건 목록 → 두뇌가 학습 때 본 형식의 결과 문장(종류별 결과 + 수거함에 든 것).
    사건 문장: APPROACH_TARGET "<kind> at ...", PICK_SUCCESS "Holding <kind> ...", PICK_MISSED(종류 없음 → 직전 대상),
    PLACED_IN_BIN "Placed <kind> into AprilTag <tag> ...", BIN_TAG_NOT_FOUND "AprilTag <tag> not visible ...".
    다리 노드가 사건마다 붙인 target(그 차례에 시킨 종류)으로 아무것도 못 한 종류(not_found)를 안다."""
    res, tags, tries, order, cur = {}, {}, {}, [], None

    def note(k, r, tag=None):
        if k not in B.KINDS:
            return
        if k not in order:
            order.append(k)
        if res.get(k) != 'correct':
            res[k] = r
        if tag:
            tags[k] = tag
    extra = []
    for e in events:
        st, why = e.get('state', ''), str(e.get('reason', ''))
        m = re.match(r'\s*(?:Holding|Placed)?\s*(can|bottle|carton)\b', why)
        if st == 'APPROACH_TARGET' and m:
            cur = m.group(1)
            tries[cur] = tries.get(cur, 0) + 1
        elif st == 'PICK_SUCCESS' and m:
            cur = m.group(1)
            note(cur, 'place_failed')               # 넣기 사건이 오면 바뀜
        elif st == 'PICK_MISSED' and cur:
            note(cur, 'pick_failed')
        elif st == 'PLACED_IN_BIN' and m:
            t = re.search(r'AprilTag\s+(\d+)', why)
            tag = int(t.group(1)) if t else None
            k = m.group(1)
            note(k, 'correct' if tag is None or B.TAG_OF.get(k) == tag else 'wrong_bin', tag)
        elif st == 'BIN_TAG_NOT_FOUND' and cur:
            note(cur, 'place_failed')
        elif st in ('SENSOR_TIMEOUT', 'ERROR', 'DRY_RUN_DONE', 'DRY_RUN_COMPLETE', 'CANCELLED'):
            extra.append(f"{EVENT_KO.get(st, st)}({why[:80]})")
    targets = [e.get('target') for e in events if e.get('target')]
    for k in list(dict.fromkeys(targets)) or kinds:
        if k in B.KINDS and k not in res:
            order.append(k)
            res[k] = 'not_found'
    lines = [f'{B.KIND_KO[k]}: 경기장을 찾아봤지만 못 찾음' if res[k] == 'not_found' else
             B.s_sort_line(k, res[k], tags.get(k) or B.TAG_OF.get(k), max(1, tries.get(k, 1))) for k in order]
    text = B.s_sort(lines, [k for k in order if res[k] in ('correct', 'wrong_bin')])
    if not kinds:
        text += ' 시킨 대상은 찾은 쓰레기 전부였어요.'
    return text + (' 참고: ' + ', '.join(extra) + '.' if extra else '')


class Brain:
    def __init__(self, think=True):
        import qwen_planner
        brain = Path(os.environ.get('BRAIN_CKPT', DIST / 'brain/student-brain-v5/adapter'))
        planner = Path(os.environ.get('PLANNER', DIST / 'student-planner-arena/adapter'))
        self.client = qwen_planner.Client(planner, brain_ckpt=brain)
        self.think = think
        self.model = f'qwen2.5-1.5b+{brain.parent.name}' + ('' if think else '(fast)')
        self.lock = threading.Lock()
        log_dir = Path(os.environ.get('RUNS', Path.home() / 'waffle_mpx/learning_runs')) / 'brain-server'
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log = (log_dir / 'requests.jsonl').open('a')

    def turn(self, message, steps, allowed):
        inp = B.turn_input(message, real_world(), steps, [])
        out = self.client.brain(inp, think=self.think, allowed=allowed)
        return B.norm_action(out['action']), out

    def intent(self, instruction):
        t0 = time.monotonic()
        if STOP.search(instruction or ''):
            return dict(do='stop', cancel=True, is_recycle=False, recycle_prob=0., target_filter='all', kinds=[], say='멈출게요.',
                        thought='멈춤 명령이라 바로 멈춘다.', model=self.model, latency_ms=round((time.monotonic() - t0) * 1000, 1))
        a, out = self.turn(instruction, [], INTENT_DO)
        kinds = [k for k in a['kinds'] if k in B.KINDS]
        sort = a['do'] == 'sort'
        return dict(do=a['do'], kinds=kinds, is_recycle=sort, recycle_prob=1. if sort else 0.,
                    target_filter=kinds[0] if sort and len(kinds) == 1 else 'all', say=a['say'], thought=a['thought'],
                    scores=out.get('scores'), model=self.model, latency_ms=round((time.monotonic() - t0) * 1000, 1))

    def report(self, instruction, kinds, events):
        t0 = time.monotonic()
        summary = summarize(events, kinds)
        ok = any(e.get('state') == 'PLACED_IN_BIN' for e in events) and not any(e.get('state') in ('ERROR', 'SENSOR_TIMEOUT') for e in events)
        step = B.step_record(dict(do='sort', kinds=kinds, bin='auto', place='none'), dict(ok=ok, reason=None if ok else 'error', summary=summary))
        a, _ = self.turn(instruction, [step], ['answer'])
        return dict(say=a['say'], thought=a['thought'], summary=summary, model=self.model, latency_ms=round((time.monotonic() - t0) * 1000, 1))

    def record(self, path, req, res):
        self.log.write(json.dumps(dict(t=time.strftime('%Y-%m-%d %H:%M:%S'), path=path, req=req, res=res), ensure_ascii=False) + '\n')
        self.log.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=47620)
    ap.add_argument('--fast', action='store_true', help='빠른 모드(생각 없이 행동만)')
    a = ap.parse_args()
    brain = Brain(think=not a.fast)

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                self._send(200, dict(ok=True, model=brain.model))
            else:
                self._send(404, dict(error='not found'))

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0)) or 0) or b'{}')
                with brain.lock:
                    if self.path == '/v1/intent':
                        res = brain.intent(str(req.get('instruction', '')))
                    elif self.path == '/v1/report':
                        res = brain.report(str(req.get('instruction', '')), [k for k in req.get('kinds', []) if k in B.KINDS],
                                           list(req.get('events', []))[-40:])
                    else:
                        return self._send(404, dict(error='not found'))
                brain.record(self.path, req, res)
                print(f"[brain] {self.path} {req.get('instruction', '')!r} → {res.get('do', '')} {res.get('kinds', '')} "
                      f"{res.get('say', '')[:60]!r} {res.get('latency_ms')} ms", flush=True)
                self._send(200, res)
            except Exception as e:  # noqa: BLE001
                self._send(500, dict(error=f'{type(e).__name__}: {e}'))

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f'[brain] ready http://{a.host}:{a.port} model={brain.model}', flush=True)
    try:
        srv.serve_forever()
    finally:
        brain.client.close()


if __name__ == '__main__':
    main()
