#!/usr/bin/env python3
"""Direct OpenAI Responses API autonomous mission runner for Astra robot.

Replaces Codex CLI to eliminate:
  - ~18k-token Codex CLI system prompt overhead
  - O(N^2) image accumulation (sliding window keeps only last N turns' images)
  - Wasted `wait` polling turns (direct synchronous MCP backend execution)
Streams live reasoning, tool calls, and token telemetry to Foxglove (/astra/codex_log & /astra/codex_latest).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any

import requests

_PKG_PARENT = str(pathlib.Path(__file__).resolve().parents[1])
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from factrio_mcp.mcp_server import Backend, TOOLS

API_URL = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/') + '/responses'
DEFAULT_MISSION_PROMPT = (
    '경기장 내 3종 재활용 쓰레기(캔=30, 페트병=31, 종이팩=32)를 모두 찾아 올바른 수거함에 분리수거한 뒤 '
    '시작 좌표로 stow 상태 복귀 후 stop()으로 미션을 완료하세요. '
    '먼저 observe()로 시작 좌표를 기록하고 scan_panorama(stow_after=true)로 전체를 스캔한 뒤 진행하세요.'
)


def _load_api_key() -> str:
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if key:
        return key
    auth_path = pathlib.Path.home() / '.codex' / 'auth.json'
    if auth_path.exists():
        data = json.loads(auth_path.read_text(encoding='utf-8'))
        key = str(data.get('OPENAI_API_KEY') or '').strip()
        if key:
            return key
    raise RuntimeError('OPENAI_API_KEY not found in env or ~/.codex/auth.json')


def _build_responses_tools() -> list[dict[str, Any]]:
    out = []
    for t in TOOLS:
        out.append({
            'type': 'function',
            'name': t['name'],
            'description': t['description'],
            'parameters': t['inputSchema'],
        })
    return out


def _prune_old_images(history: list[dict[str, Any]], keep_last_n: int = 2) -> int:
    """Keep input_image items only in the most recent `keep_last_n` user/tool-image messages;
    replace older images with a compact 1-line placeholder to prevent O(N^2) vision token blowup."""
    img_msg_indices = []
    for idx, item in enumerate(history):
        content = item.get('content')
        if isinstance(content, list) and any(isinstance(c, dict) and c.get('type') == 'input_image' for c in content):
            img_msg_indices.append(idx)
    to_prune = set(img_msg_indices[:-keep_last_n]) if keep_last_n > 0 else set(img_msg_indices)
    for idx in to_prune:
        new_content = []
        for c in history[idx]['content']:
            if isinstance(c, dict) and c.get('type') == 'input_image':
                new_content.append({'type': 'input_text', 'text': '[이전 이미지 생략됨]'})
            else:
                new_content.append(c)
        history[idx]['content'] = new_content
    active = 0
    for item in history:
        content = item.get('content')
        if isinstance(content, list):
            active += sum(1 for c in content if isinstance(c, dict) and c.get('type') == 'input_image')
    return active


def _call_responses_api(
    api_key: str,
    model: str,
    reasoning_effort: str,
    service_tier: str,
    instructions: str,
    tools: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'model': model,
        'instructions': instructions,
        'tools': tools,
        'input': history,
        'store': False,
    }
    if reasoning_effort and reasoning_effort != 'none':
        payload['reasoning'] = {'effort': reasoning_effort}
    if service_tier and service_tier != 'default':
        payload['service_tier'] = service_tier
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    resp = requests.post(API_URL, headers=headers, json=payload, timeout=120)
    if resp.status_code >= 400:
        raise RuntimeError(f'OpenAI API {resp.status_code}: {resp.text[:500]}')
    return resp.json()


def _estimate_turn_cost(model: str, service_tier: str, u_in: int, u_cached: int, u_out: int) -> float:
    # Approximate dashboard rates ($/1M tokens)
    if 'terra' in model:
        rate_in, rate_cch, rate_out = 0.25, 0.06, 1.50
    elif service_tier == 'ultrafast':
        rate_in, rate_cch, rate_out = 2.00, 0.45, 8.00
    else:
        rate_in, rate_cch, rate_out = 1.25, 0.25, 5.00
    uncached = max(0, u_in - u_cached)
    return (uncached * rate_in + u_cached * rate_cch + u_out * rate_out) / 1_000_000.0


def main() -> int:
    ap = argparse.ArgumentParser(description='Direct OpenAI API interactive/autonomous runner for Astra')
    ap.add_argument('--model', default=os.environ.get('ASTRA_REAL_MODEL', 'gpt-6.2-sol'), help='Smart tier model (panorama & error recovery)')
    ap.add_argument('--fast-model', default=os.environ.get('ASTRA_FAST_MODEL', 'gpt-6.1-terra'), help='Cheap tier model (routine turns; set same as --model to disable routing)')
    ap.add_argument('--reasoning', default=os.environ.get('ASTRA_REAL_REASONING', 'medium'))
    ap.add_argument('--service-tier', default=os.environ.get('ASTRA_SERVICE_TIER', 'ultrafast'))
    ap.add_argument('--keep-images', type=int, default=int(os.environ.get('ASTRA_KEEP_IMAGES', '1')))
    ap.add_argument('--keep-turns', type=int, default=int(os.environ.get('ASTRA_KEEP_TURNS', '4')), help='Max recent tool turns to keep in history before 0ms in-memory compaction')
    ap.add_argument('--image-detail', default=os.environ.get('ASTRA_IMAGE_DETAIL', 'low'), choices=['low', 'high', 'auto'])
    ap.add_argument('--max-turns', type=int, default=60)
    ap.add_argument('--prompt', default='', help='Optional initial prompt (empty = interactive REPL)')
    ap.add_argument('--once', action='store_true', help='Exit after completing the initial prompt (non-interactive)')
    args = ap.parse_args()

    api_key = _load_api_key()
    agents_md = pathlib.Path(__file__).resolve().parents[1] / 'config' / 'AGENTS.md'
    instructions = agents_md.read_text(encoding='utf-8').strip()
    tools = _build_responses_tools()

    log_path = f'/tmp/astra_agent_{int(time.time())}.jsonl'
    log_f = open(log_path, 'w', encoding='utf-8')

    backend = Backend()
    print(
        f'[astra_agent] smart={args.model}({args.service_tier}) fast={args.fast_model} reasoning={args.reasoning} '
        f'keep_turns={args.keep_turns} keep_images={args.keep_images} detail={args.image_detail} log={log_path}',
        flush=True,
    )
    print('[astra_agent] 대화형 모드 준비 완료! (명령어: /mission 자동3종미션, /stop 긴급정지, /tokens 토큰확인, /reset 대화초기화, /quit 종료)', flush=True)

    # Notify Foxglove that direct Python agent started
    try:
        backend.call({
            'op': 'codex_log',
            'source': 'agent',
            'msg': f'Direct Agent ready (smart={args.model}, fast={args.fast_model}, keep_turns={args.keep_turns})',
            'tokens': {'turn': 0, 'model': f'{args.model}/{args.fast_model}', 'total_tokens': 0, 'est_cost_usd': 0.0},
        })
    except Exception:
        pass

    history: list[dict[str, Any]] = []
    completed_log: list[str] = []
    start_pose_memo: dict[str, Any] = {}
    tot_in = tot_cached = tot_out = 0
    tot_cost = 0.0
    turn = 0
    t_start = time.monotonic()

    def _compact_history(latest_state: dict[str, Any] | None = None, force: bool = False):
        """0ms in-memory history compaction: keeps context capped at ~3-7k tokens so re-reads per write stay ~5-8x instead of 40x+."""
        nonlocal history
        # Count function_call items in history
        fc_indices = [idx for idx, it in enumerate(history) if it.get('type') == 'function_call']
        if not force and len(fc_indices) <= args.keep_turns:
            return
        # Keep the last `keep_turns` tool turns (from the `keep_turns`-th from last function_call onward)
        if force:
            tail = []
        else:
            cut_idx = fc_indices[-args.keep_turns]
            tail = history[cut_idx:]
        summary_obj = {
            'mission_goal': '3종 분리수거(can=30, pet=31, paper=32) 완료 후 시작 좌표 stow 복귀 -> stop()',
            'start_pose': start_pose_memo or None,
            'completed_steps': completed_log[-10:],
            'latest_state': latest_state or {},
        }
        header_msg = {
            'role': 'user',
            'content': [{
                'type': 'input_text',
                'text': '[메모리 압축 요약 — 이전 턴 히스토리 생략]\n' + json.dumps(summary_obj, ensure_ascii=False),
            }],
        }
        history = [header_msg] + tail

    def _run_user_message(user_text: str):
        nonlocal tot_in, tot_cached, tot_out, tot_cost, turn
        history.append({'role': 'user', 'content': [{'type': 'input_text', 'text': user_text}]})
        use_smart = True  # First turn of user request uses smart model; routine ok turns route to fast_model
        for _ in range(args.max_turns):
            turn += 1
            active_imgs = _prune_old_images(history, keep_last_n=args.keep_images)
            cur_model = args.model if use_smart else args.fast_model
            cur_tier = args.service_tier if cur_model == args.model else 'default'
            t0 = time.monotonic()
            data = _call_responses_api(
                api_key=api_key,
                model=cur_model,
                reasoning_effort=args.reasoning,
                service_tier=cur_tier,
                instructions=instructions,
                tools=tools,
                history=history,
            )
            dt_llm = time.monotonic() - t0
            usage = data.get('usage') or {}
            u_in = int(usage.get('input_tokens', 0))
            u_out = int(usage.get('output_tokens', 0))
            u_cch = int((usage.get('input_tokens_details') or {}).get('cached_tokens', 0))
            tot_in += u_in
            tot_cached += u_cch
            tot_out += u_out
            tot_cost += _estimate_turn_cost(cur_model, cur_tier, u_in, u_cch, u_out)
            est_cost = tot_cost

            output_items = data.get('output') or []
            assistant_texts = []
            func_calls = []

            for item in output_items:
                itype = item.get('type')
                if itype == 'message':
                    history.append({'role': 'assistant', 'content': item.get('content', [])})
                    for c in item.get('content') or []:
                        if isinstance(c, dict) and c.get('type') in ('output_text', 'text'):
                            assistant_texts.append(str(c.get('text', '')).strip())
                elif itype == 'function_call':
                    history.append({
                        'type': 'function_call',
                        'call_id': item['call_id'],
                        'name': item['name'],
                        'arguments': item['arguments'],
                    })
                    func_calls.append(item)

            ai_msg = ' '.join(t for t in assistant_texts if t)
            tok_summary = {
                'turn': turn,
                'model': f'{cur_model} ({cur_tier})',
                'last_in': u_in,
                'last_cached': u_cch,
                'last_out': u_out,
                'total_in': tot_in,
                'total_out': tot_out,
                'total_tokens': tot_in + tot_out,
                'cache_pct': round(100.0 * tot_cached / max(1, tot_in), 1),
                'active_images': active_imgs,
                'est_cost_usd': round(est_cost, 4),
                'elapsed_s': round(time.monotonic() - t_start, 1),
            }
            print(
                f'[T{turn:02d} | {cur_model} | {dt_llm:.1f}s | in={u_in:,}(cch={u_cch:,}) out={u_out} | '
                f'tot={tot_in+tot_out:,} (${est_cost:.3f}) | imgs={active_imgs}] {ai_msg}',
                flush=True,
            )
            log_f.write(json.dumps({'turn': turn, 'tokens': tok_summary, 'ai': ai_msg, 'calls': [c['name'] for c in func_calls]}, ensure_ascii=False) + '\n')
            log_f.flush()

            try:
                backend.call({
                    'op': 'codex_log',
                    'source': 'ai',
                    'msg': f'[T{turn} | {tot_in+tot_out:,} tok | ${est_cost:.3f}] {ai_msg[:300]}' if ai_msg else f'[T{turn} | {tot_in+tot_out:,} tok | ${est_cost:.3f}] calling {[c["name"] for c in func_calls]}',
                    'ai_text': ai_msg[:400],
                    'tokens': tok_summary,
                })
            except Exception:
                pass

            if not func_calls:
                break

            # Execute tool calls synchronously and feed back results + latest images
            pending_images = []
            last_state_seen = None
            dropped_item_ok = False
            next_use_smart = False
            for fc in func_calls:
                fname = fc['name']
                call_id = fc['call_id']
                try:
                    fargs = json.loads(fc['arguments']) if fc.get('arguments') else {}
                except Exception:
                    fargs = {}
                print(f'  -> {fname}({json.dumps(fargs, ensure_ascii=False)[:140]})', flush=True)
                t_tool = time.monotonic()
                res = backend.call({'op': fname, **fargs})
                dt_tool = time.monotonic() - t_tool
                imgs = res.get('images') or []
                st_now = res.get('state') if isinstance(res.get('state'), dict) else {}
                if st_now:
                    last_state_seen = st_now
                    if not start_pose_memo and st_now.get('pose_map'):
                        start_pose_memo.update(st_now['pose_map'])
                text_payload = {
                    'ok': res.get('ok', False),
                    'message': res.get('message', ''),
                    'viewed_images': [im.get('camera', 'img') for im in imgs],
                    'state': st_now,
                }
                print(f'  <- {fname} ({dt_tool:.1f}s) ok={text_payload["ok"]} msg={str(text_payload["message"])[:140]}', flush=True)
                # Escalate next turn to smart model (gpt-6.2-sol) ONLY on panorama analysis or failure recovery
                if (not text_payload['ok']) or fname == 'scan_panorama':
                    next_use_smart = True
                if fname in ('scan_panorama', 'grasp_at', 'approach_and_grasp', 'drop_in_bin', 'run_batch', 'stop'):
                    completed_log.append(f'{fname}: {"OK" if text_payload["ok"] else "FAIL"} ({str(text_payload["message"])[:90]})')
                if fname == 'drop_in_bin' and text_payload['ok']:
                    dropped_item_ok = True
                history.append({
                    'type': 'function_call_output',
                    'call_id': call_id,
                    'output': json.dumps(text_payload, ensure_ascii=False),
                })
                for im in imgs:
                    b64 = im.get('jpeg') or ''
                    if len(b64) > 50:
                        cam = im.get('camera', 'cam')
                        det = 'auto' if 'panorama' in cam or fname == 'scan_panorama' else args.image_detail
                        pending_images.append((cam, b64, det))

            use_smart = next_use_smart
            # 0ms in-memory compaction: full reset right after each successful bin drop, or sliding window every N turns
            if dropped_item_ok:
                _compact_history(latest_state=last_state_seen, force=True)
            else:
                _compact_history(latest_state=last_state_seen, force=False)

            if pending_images:
                img_content: list[dict[str, Any]] = [
                    {'type': 'input_text', 'text': f'최신 카메라 영상 ({", ".join(c for c, _, _ in pending_images)}):'}
                ]
                for cam, b64, det in pending_images:
                    img_content.append({
                        'type': 'input_image',
                        'image_url': f'data:image/jpeg;base64,{b64}',
                        'detail': det,
                    })
                history.append({'role': 'user', 'content': img_content})

    try:
        if args.prompt:
            _run_user_message(args.prompt)
            if args.once:
                return 0
        while True:
            try:
                user_in = input('\nYou> ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\n[astra_agent] 종료합니다.')
                break
            if not user_in:
                continue
            if user_in in ('/quit', '/exit', 'quit', 'exit'):
                break
            if user_in == '/stop':
                print('  <- stop:', backend.call({'op': 'stop'}).get('message'))
                continue
            if user_in == '/reset':
                history.clear()
                print('[astra_agent] 대화 히스토리를 초기화했습니다 (누적 토큰 카운터는 유지).')
                continue
            if user_in == '/tokens':
                print(f'[tokens] turns={turn} in={tot_in:,} (cached={tot_cached:,}) out={tot_out:,} total={tot_in+tot_out:,} est=${tot_cost:.4f}')
                continue
            if user_in == '/mission':
                user_in = DEFAULT_MISSION_PROMPT
            try:
                _run_user_message(user_in)
            except KeyboardInterrupt:
                print('\n[astra_agent] 사용자 중단 — 로봇 정지 중...')
                backend.call({'op': 'stop'})
            except Exception as exc:
                print(f'[astra_agent] ERROR: {exc}', flush=True)
    finally:
        log_f.close()
        backend.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
