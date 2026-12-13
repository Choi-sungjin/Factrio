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
GEMINI_API_BASE = os.environ.get('GEMINI_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta').rstrip('/')
ANTHROPIC_API_URL = os.environ.get('ANTHROPIC_BASE_URL', 'https://api.anthropic.com/v1').rstrip('/') + '/messages'
DEFAULT_MISSION_PROMPT = (
    '경기장 내 3종 재활용 쓰레기(캔=30, 페트병=31, 종이팩=32)를 모두 찾아 올바른 수거함에 분리수거한 뒤 '
    '시작 좌표로 stow 상태 복귀 후 stop()으로 미션을 완료하세요. '
    '먼저 observe()로 시작 좌표를 기록하고 scan_panorama(stow_after=true)로 전체를 스캔한 뒤 진행하세요.'
)


def _load_dotenv_var(*names: str) -> str:
    """Search common .env files for any of `names` if not already set in os.environ."""
    for name in names:
        val = os.environ.get(name, '').strip()
        if val:
            return val
    repo_root = pathlib.Path(__file__).resolve().parents[4]
    candidates = [
        pathlib.Path.cwd() / '.env',
        repo_root / '.env',
        pathlib.Path.home() / 'Factrio' / '.env',
        pathlib.Path.home() / 'Documents' / 'Factrio' / '.env',
        pathlib.Path.home() / '.gemini' / '.env',
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding='utf-8').splitlines():
                line = raw_line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, v = line.split('=', 1)
                k = k.strip().removeprefix('export ').strip()
                v = v.strip().strip('"').strip("'")
                if k in names and v:
                    return v
        except Exception:
            continue
    return ''


def _load_api_key(provider: str = 'openai') -> str:
    if provider == 'gemini':
        key = _load_dotenv_var('GEMINI_API_KEY', 'GOOGLE_API_KEY')
        if key:
            return key
        raise RuntimeError('GEMINI_API_KEY (or GOOGLE_API_KEY) not found in environment or .env')
    if provider == 'anthropic':
        key = _load_dotenv_var('ANTHROPIC_API_KEY')
        if key:
            return key
        raise RuntimeError('ANTHROPIC_API_KEY not found in environment or .env')
    key = _load_dotenv_var('OPENAI_API_KEY')
    if key:
        return key
    auth_path = pathlib.Path.home() / '.codex' / 'auth.json'
    if auth_path.exists():
        data = json.loads(auth_path.read_text(encoding='utf-8'))
        key = str(data.get('OPENAI_API_KEY') or '').strip()
        if key:
            return key
    raise RuntimeError('OPENAI_API_KEY not found in env, .env, or ~/.codex/auth.json')


def _build_responses_tools() -> list[dict[str, Any]]:
    out = []
    for t in TOOLS:
        out.append({
            'type': 'function',
            'name': t['name'],
            'description': t['description'],
            'parameters': t['inputSchema'],
        })
    out.append({
        'type': 'function',
        'name': 'finish_mission',
        'description': 'Return to saved start pose in stow and call stop() in 1 call (use once all 3 items are dropped).',
        'parameters': {'type': 'object', 'properties': {}},
    })
    return out


def _round_compact(obj: Any) -> Any:
    """Recursively round floats to 3 decimals and drop empty dict/list entries to cut JSON tokens."""
    if isinstance(obj, float):
        return round(obj, 3)
    if isinstance(obj, list):
        return [_round_compact(v) for v in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if v is None or v == [] or v == {}:
                continue
            out[k] = _round_compact(v)
        return out
    return obj


def _trim_state(st: dict[str, Any], ok: bool) -> dict[str, Any]:
    if not st:
        return {}
    trimmed = dict(st)
    if ok:
        # Routine ok=True turns do not need raw 4-joint angles or verbose metadata
        for drop_k in ('arm_joints', 'joints', 'arm_joint_names'):
            trimmed.pop(drop_k, None)
    return _round_compact(trimmed)


def _compact_json(obj: Any) -> str:
    return json.dumps(_round_compact(obj), ensure_ascii=False, separators=(',', ':'))


def _should_attach_images(fname: str, res: dict[str, Any], fargs: dict[str, Any] | None = None) -> bool:
    """Attach the latest image on visual/navigation/grasp turns so AI judges visually;
    skip only on pure non-visual actuator calls (set_gripper, stow/carry, stop, finish_mission)."""
    if not res.get('ok', False):
        return True
    if fname == 'move_arm' and isinstance(fargs, dict) and fargs.get('preset') in ('stow', 'carry'):
        return False
    if fname in ('set_gripper', 'stop', 'finish_mission'):
        return False
    return True


def _count_image_messages(history: list[dict[str, Any]]) -> int:
    cnt = 0
    for item in history:
        content = item.get('content')
        if isinstance(content, list) and any(isinstance(c, dict) and c.get('type') == 'input_image' for c in content):
            cnt += 1
    return cnt


def _count_active_images(history: list[dict[str, Any]]) -> int:
    active = 0
    for item in history:
        content = item.get('content')
        if isinstance(content, list):
            active += sum(1 for c in content if isinstance(c, dict) and c.get('type') == 'input_image')
    return active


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
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                wait_s = 2 ** (attempt + 1)
                print(f'[astra_agent] OpenAI API {resp.status_code}, retrying in {wait_s}s ({attempt+1}/3)...', flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f'OpenAI API {resp.status_code}: {resp.text[:500]}')
            return resp.json()
        except requests.RequestException as exc:
            last_err = exc
            if attempt < 2:
                wait_s = 2 ** (attempt + 1)
                print(f'[astra_agent] Network error ({exc}), retrying in {wait_s}s ({attempt+1}/3)...', flush=True)
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f'OpenAI API failed after 3 attempts: {last_err}')


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Convert JSON Schema to Gemini v1beta FunctionDeclaration Schema."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ('additionalProperties', '$schema', 'default', 'title'):
            continue
        if k == 'type':
            if isinstance(v, list):
                non_null = [t for t in v if t != 'null']
                out['type'] = (non_null[0] if non_null else 'string').upper()
                if 'null' in v:
                    out['nullable'] = True
            elif isinstance(v, str):
                out['type'] = v.upper()
        elif k == 'properties' and isinstance(v, dict):
            props = {pk: _sanitize_gemini_schema(pv) for pk, pv in v.items()}
            if props:
                out['properties'] = props
        elif k == 'items':
            out['items'] = _sanitize_gemini_schema(v)
        elif k == 'enum' and isinstance(v, list):
            out['enum'] = [str(e) for e in v]
        elif k in ('description', 'required', 'nullable'):
            out[k] = v
    return out


def _build_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decls = []
    for t in tools:
        decl: dict[str, Any] = {
            'name': t['name'],
            'description': t.get('description', ''),
        }
        params = _sanitize_gemini_schema(t.get('parameters') or {})
        if isinstance(params, dict) and params.get('properties'):
            decl['parameters'] = params
        decls.append(decl)
    return [{'functionDeclarations': decls}]


def _history_to_gemini_contents(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate canonical Responses-API history into alternating Gemini user/model contents."""
    call_id_to_name: dict[str, str] = {}
    contents: list[dict[str, Any]] = []

    def _append_parts(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]['role'] == role:
            contents[-1]['parts'].extend(parts)
        else:
            contents.append({'role': role, 'parts': list(parts)})

    for item in history:
        itype = item.get('type')
        role = item.get('role')
        if role == 'user':
            parts: list[dict[str, Any]] = []
            for c in item.get('content') or []:
                if not isinstance(c, dict):
                    continue
                ct = c.get('type')
                if ct in ('input_text', 'text'):
                    txt = str(c.get('text', ''))
                    if txt:
                        parts.append({'text': txt})
                elif ct == 'input_image':
                    url = str(c.get('image_url', ''))
                    if ',' in url:
                        b64 = url.split(',', 1)[1]
                        mime = 'image/jpeg'
                        if url.startswith('data:') and ';' in url:
                            mime = url[5:url.index(';')]
                        parts.append({'inlineData': {'mimeType': mime, 'data': b64}})
            _append_parts('user', parts)
        elif role == 'assistant':
            parts = []
            for c in item.get('content') or []:
                if isinstance(c, dict) and c.get('type') in ('output_text', 'text'):
                    txt = str(c.get('text', '')).strip()
                    if txt:
                        parts.append({'text': txt})
            _append_parts('model', parts)
        elif itype == 'function_call':
            cid = str(item.get('call_id', ''))
            fname = str(item.get('name', ''))
            if cid:
                call_id_to_name[cid] = fname
            try:
                fargs = json.loads(item['arguments']) if isinstance(item.get('arguments'), str) and item['arguments'] else (item.get('arguments') or {})
            except Exception:
                fargs = {}
            fc_part: dict[str, Any] = {'functionCall': {'name': fname, 'args': fargs}}
            if item.get('thought_signature'):
                fc_part['thoughtSignature'] = item['thought_signature']
            _append_parts('model', [fc_part])
        elif itype == 'function_call_output':
            cid = str(item.get('call_id', ''))
            if cid and cid not in call_id_to_name:
                continue
            fname = call_id_to_name.get(cid, 'tool')
            raw_out = item.get('output', '')
            try:
                parsed = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
                if not isinstance(parsed, dict):
                    parsed = {'result': parsed}
            except Exception:
                parsed = {'result': str(raw_out)}
            _append_parts('user', [{'functionResponse': {'name': fname, 'response': parsed}}])
    return contents


def _call_gemini_api(
    api_key: str,
    model: str,
    reasoning_effort: str,
    instructions: str,
    tools: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    url = f'{GEMINI_API_BASE}/models/{model}:generateContent'
    gen_cfg: dict[str, Any] = {'temperature': 0.2}
    if any(tok in model.lower() for tok in ('2.5', '3', 'carbon')):
        budget_map = {'none': 0, 'minimal': 512, 'low': 1024, 'medium': 4096, 'high': 8192}
        if reasoning_effort in budget_map:
            gen_cfg['thinkingConfig'] = {'thinkingBudget': budget_map[reasoning_effort]}
    payload: dict[str, Any] = {
        'systemInstruction': {'parts': [{'text': instructions}]},
        'contents': _history_to_gemini_contents(history),
        'tools': _build_gemini_tools(tools),
        'generationConfig': gen_cfg,
    }
    headers = {
        'x-goog-api-key': api_key,
        'Content-Type': 'application/json',
    }
    last_err: Exception | None = None
    raw: dict[str, Any] | None = None
    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                wait_s = 2 ** (attempt + 1)
                print(f'[astra_agent] Gemini API {resp.status_code}, retrying in {wait_s}s ({attempt+1}/3)...', flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f'Gemini API {resp.status_code}: {resp.text[:500]}')
            raw = resp.json()
            break
        except requests.RequestException as exc:
            last_err = exc
            if attempt < 2:
                wait_s = 2 ** (attempt + 1)
                print(f'[astra_agent] Gemini network error ({exc}), retrying in {wait_s}s ({attempt+1}/3)...', flush=True)
                time.sleep(wait_s)
                continue
            raise
    if raw is None:
        raise RuntimeError(f'Gemini API failed after 3 attempts: {last_err}')

    # Normalize Gemini response to match OpenAI Responses API structure
    usage_meta = raw.get('usageMetadata') or {}
    u_in = int(usage_meta.get('promptTokenCount', 0))
    u_cch = int(usage_meta.get('cachedContentTokenCount', 0))
    u_out = int(usage_meta.get('candidatesTokenCount', 0)) + int(usage_meta.get('thoughtsTokenCount', 0))

    output_items: list[dict[str, Any]] = []
    candidates = raw.get('candidates') or []
    parts = ((candidates[0].get('content') or {}).get('parts') or []) if candidates else []
    text_chunks: list[dict[str, Any]] = []
    fc_idx = 0
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get('thought'):
            continue
        if 'text' in part and part['text']:
            text_chunks.append({'type': 'output_text', 'text': str(part['text'])})
        if 'functionCall' in part and isinstance(part['functionCall'], dict):
            fc = part['functionCall']
            fc_idx += 1
            fc_item: dict[str, Any] = {
                'type': 'function_call',
                'call_id': f'gemini_call_{int(time.time() * 1000)}_{fc_idx}',
                'name': str(fc.get('name', '')),
                'arguments': json.dumps(fc.get('args') or {}, ensure_ascii=False),
            }
            if part.get('thoughtSignature'):
                fc_item['thought_signature'] = part['thoughtSignature']
            output_items.append(fc_item)
    if text_chunks:
        output_items.insert(0, {'type': 'message', 'content': text_chunks})

    return {
        'usage': {
            'input_tokens': u_in,
            'output_tokens': u_out,
            'input_tokens_details': {'cached_tokens': u_cch},
        },
        'output': output_items,
    }


def _build_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in tools:
        schema = t.get('parameters') or {'type': 'object', 'properties': {}}
        out.append({
            'name': t['name'],
            'description': t.get('description', ''),
            'input_schema': schema,
        })
    if out:
        out[-1]['cache_control'] = {'type': 'ephemeral'}
    return out


def _history_to_anthropic_messages(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate canonical Responses-API history into alternating Anthropic user/assistant messages."""
    seen_call_ids: set[str] = set()
    messages: list[dict[str, Any]] = []

    def _append_blocks(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if messages and messages[-1]['role'] == role:
            messages[-1]['content'].extend(blocks)
        else:
            messages.append({'role': role, 'content': list(blocks)})

    for item in history:
        itype = item.get('type')
        role = item.get('role')
        if role == 'user':
            blocks: list[dict[str, Any]] = []
            for c in item.get('content') or []:
                if not isinstance(c, dict):
                    continue
                ct = c.get('type')
                if ct in ('input_text', 'text'):
                    txt = str(c.get('text', ''))
                    if txt:
                        blocks.append({'type': 'text', 'text': txt})
                elif ct == 'input_image':
                    url = str(c.get('image_url', ''))
                    if ',' in url:
                        b64 = url.split(',', 1)[1]
                        mime = 'image/jpeg'
                        if url.startswith('data:') and ';' in url:
                            mime = url[5:url.index(';')]
                        blocks.append({
                            'type': 'image',
                            'source': {'type': 'base64', 'media_type': mime, 'data': b64},
                        })
            _append_blocks('user', blocks)
        elif role == 'assistant':
            blocks = []
            for c in item.get('content') or []:
                if isinstance(c, dict) and c.get('type') in ('output_text', 'text'):
                    txt = str(c.get('text', '')).strip()
                    if txt:
                        blocks.append({'type': 'text', 'text': txt})
            _append_blocks('assistant', blocks)
        elif itype == 'function_call':
            cid = str(item.get('call_id', ''))
            if cid:
                seen_call_ids.add(cid)
            try:
                fargs = json.loads(item['arguments']) if isinstance(item.get('arguments'), str) and item['arguments'] else (item.get('arguments') or {})
            except Exception:
                fargs = {}
            _append_blocks('assistant', [{
                'type': 'tool_use',
                'id': cid,
                'name': str(item.get('name', '')),
                'input': fargs if isinstance(fargs, dict) else {},
            }])
        elif itype == 'function_call_output':
            cid = str(item.get('call_id', ''))
            if cid and cid not in seen_call_ids:
                continue
            raw_out = item.get('output', '')
            out_str = raw_out if isinstance(raw_out, str) else _compact_json(raw_out)
            _append_blocks('user', [{
                'type': 'tool_result',
                'tool_use_id': cid,
                'content': out_str,
            }])
    return messages


def _call_anthropic_api(
    api_key: str,
    model: str,
    reasoning_effort: str,
    instructions: str,
    tools: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    effort_set = {'low', 'medium', 'high'}
    use_thinking = reasoning_effort in effort_set and ('3-5' not in model and '3.5' not in model)
    payload: dict[str, Any] = {
        'model': model,
        'max_tokens': 4096,
        'system': [{'type': 'text', 'text': instructions, 'cache_control': {'type': 'ephemeral'}}],
        'tools': _build_anthropic_tools(tools),
        'messages': _history_to_anthropic_messages(history),
    }
    if use_thinking:
        payload['thinking'] = {'type': 'adaptive'}
        payload['output_config'] = {'effort': reasoning_effort}
    else:
        payload['temperature'] = 0.2
    headers = {
        'x-api-key': api_key,
        'anthropic-version': '2023-06-01',
        'Content-Type': 'application/json',
    }
    last_err: Exception | None = None
    raw: dict[str, Any] | None = None
    for attempt in range(3):
        try:
            resp = requests.post(ANTHROPIC_API_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code in (429, 500, 502, 503, 504, 529) and attempt < 2:
                wait_s = 2 ** (attempt + 1)
                print(f'[astra_agent] Anthropic API {resp.status_code}, retrying in {wait_s}s ({attempt+1}/3)...', flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f'Anthropic API {resp.status_code}: {resp.text[:500]}')
            raw = resp.json()
            break
        except requests.RequestException as exc:
            last_err = exc
            if attempt < 2:
                wait_s = 2 ** (attempt + 1)
                print(f'[astra_agent] Anthropic network error ({exc}), retrying in {wait_s}s ({attempt+1}/3)...', flush=True)
                time.sleep(wait_s)
                continue
            raise
    if raw is None:
        raise RuntimeError(f'Anthropic API failed after 3 attempts: {last_err}')

    usage = raw.get('usage') or {}
    u_cch = int(usage.get('cache_read_input_tokens', 0))
    u_in = int(usage.get('input_tokens', 0)) + int(usage.get('cache_creation_input_tokens', 0)) + u_cch
    u_out = int(usage.get('output_tokens', 0))

    output_items: list[dict[str, Any]] = []
    text_chunks: list[dict[str, Any]] = []
    for block in raw.get('content') or []:
        if not isinstance(block, dict):
            continue
        btype = block.get('type')
        if btype == 'text' and block.get('text'):
            text_chunks.append({'type': 'output_text', 'text': str(block['text'])})
        elif btype == 'tool_use':
            output_items.append({
                'type': 'function_call',
                'call_id': str(block.get('id', '')),
                'name': str(block.get('name', '')),
                'arguments': json.dumps(block.get('input') or {}, ensure_ascii=False),
            })
    if text_chunks:
        output_items.insert(0, {'type': 'message', 'content': text_chunks})

    return {
        'usage': {
            'input_tokens': u_in,
            'output_tokens': u_out,
            'input_tokens_details': {'cached_tokens': u_cch},
        },
        'output': output_items,
    }


def _estimate_cost(model: str, service_tier: str, tot_in: int, tot_cached: int, tot_out: int) -> float:
    # Approximate dashboard rates ($/1M tokens)
    ml = model.lower()
    if 'claude' in ml or 'fable' in ml:
        if 'haiku' in ml:
            rate_in, rate_cch, rate_out = 0.80, 0.08, 4.00
        elif 'opus' in ml:
            rate_in, rate_cch, rate_out = 15.00, 1.50, 75.00
        else:  # sonnet / fable5.2
            rate_in, rate_cch, rate_out = 3.00, 0.30, 15.00
    elif 'gemini' in ml or 'carbon' in ml:
        if 'lite' in ml:
            rate_in, rate_cch, rate_out = 0.10, 0.025, 0.40
        elif 'pro' in ml:
            rate_in, rate_cch, rate_out = 1.25, 0.31, 10.00
        else:  # gemini-2.5-flash / gemini-2.0-flash / gemini-3-flash
            rate_in, rate_cch, rate_out = 0.30, 0.075, 2.50
    elif 'terra' in ml:
        rate_in, rate_cch, rate_out = 0.25, 0.06, 1.50
    elif service_tier == 'ultrafast':
        rate_in, rate_cch, rate_out = 2.00, 0.45, 8.00
    else:
        rate_in, rate_cch, rate_out = 1.25, 0.25, 5.00
    uncached = max(0, tot_in - tot_cached)
    return (uncached * rate_in + tot_cached * rate_cch + tot_out * rate_out) / 1_000_000.0


def main() -> int:
    ap = argparse.ArgumentParser(description='Direct OpenAI / Gemini / Anthropic API interactive & autonomous runner for Astra')
    ap.add_argument('--provider', default=os.environ.get('ASTRA_PROVIDER', 'auto'), choices=['auto', 'openai', 'gemini', 'anthropic'])
    ap.add_argument('--model', default=os.environ.get('ASTRA_REAL_MODEL', 'gpt-6.2-sol'))
    ap.add_argument('--reasoning', default=os.environ.get('ASTRA_REAL_REASONING', 'medium'))
    ap.add_argument('--service-tier', default=os.environ.get('ASTRA_SERVICE_TIER', 'ultrafast'))
    ap.add_argument('--keep-images', type=int, default=int(os.environ.get('ASTRA_KEEP_IMAGES', '1')), help='Max recent images to keep in history (default 1 = latest only)')
    ap.add_argument('--keep-turns', type=int, default=int(os.environ.get('ASTRA_KEEP_TURNS', '6')), help='Sliding window of recent tool turns to keep before 0ms compaction')
    ap.add_argument('--image-detail', default=os.environ.get('ASTRA_IMAGE_DETAIL', 'high'), choices=['low', 'high', 'auto'])
    ap.add_argument('--max-turns', type=int, default=0, help='Max tool turns per prompt (0 = unlimited)')
    ap.add_argument('--prompt', default='', help='Optional initial prompt (empty = interactive REPL)')
    ap.add_argument('--once', action='store_true', help='Exit after completing the initial prompt (non-interactive)')
    args = ap.parse_args()

    provider = args.provider
    model_aliases = {
        'fable5.2': 'claude-fable-5-2',
        'fable-5.2': 'claude-fable-5-2',
        'fable-5-2': 'claude-fable-5-2',
        'carbon': 'gemini-4-carbon',
        'gemini-4-carbon': 'gemini-4-carbon',
    }
    if args.model.lower() in model_aliases:
        args.model = model_aliases[args.model.lower()]
    ml = args.model.lower()
    if provider == 'auto':
        if ml.startswith(('gemini', 'carbon')):
            provider = 'gemini'
        elif ml.startswith(('claude', 'fable')):
            provider = 'anthropic'
        else:
            provider = 'openai'
    elif provider == 'gemini' and not ml.startswith(('gemini', 'carbon')):
        args.model = os.environ.get('ASTRA_GEMINI_MODEL', 'gemini-4-carbon')
    elif provider == 'anthropic' and not ml.startswith(('claude', 'fable')):
        args.model = os.environ.get('ASTRA_ANTHROPIC_MODEL', 'claude-fable-5-2')

    api_key = _load_api_key(provider)
    agents_md = pathlib.Path(__file__).resolve().parents[1] / 'config' / 'AGENTS.md'
    instructions = agents_md.read_text(encoding='utf-8').strip()
    tools = _build_responses_tools()

    log_path = f'/tmp/astra_agent_{int(time.time())}.jsonl'
    log_f = open(log_path, 'w', encoding='utf-8')

    backend = Backend()
    print(
        f'[astra_agent] provider={provider} model={args.model} reasoning={args.reasoning} tier={args.service_tier} '
        f'keep_images={args.keep_images} detail={args.image_detail} log={log_path}',
        flush=True,
    )
    print('[astra_agent] 대화형 모드 준비 완료! (명령어: /mission 자동3종미션, /stop 긴급정지, /tokens 토큰확인, /reset 대화초기화, /quit 종료)', flush=True)

    # Notify Foxglove that direct Python agent started
    try:
        backend.call({
            'op': 'codex_log',
            'source': 'agent',
            'msg': f'Direct Python Agent ready ({args.model}/{args.reasoning}/{args.service_tier}, keep_img={args.keep_images})',
            'tokens': {'turn': 0, 'model': args.model, 'total_tokens': 0, 'est_cost_usd': 0.0},
        })
    except Exception:
        pass

    history: list[dict[str, Any]] = []
    completed_log: list[str] = []
    dropped_log: list[str] = []
    start_pose_memo: dict[str, Any] = {}
    tot_in = tot_cached = tot_out = 0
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
            # Never split a parallel tool-call turn: walk back to the first function_call / assistant msg of that turn
            while cut_idx > 0 and (
                history[cut_idx - 1].get('type') == 'function_call'
                or history[cut_idx - 1].get('role') == 'assistant'
            ):
                cut_idx -= 1
            tail = history[cut_idx:]
        summary_obj = {
            'mission_goal': '3종 분리수거(can=30, pet=31, paper=32) 완료 후 시작 좌표 stow 복귀 -> stop()',
            'start_pose': start_pose_memo or None,
            'dropped_history': dropped_log,
            'completed_steps': completed_log[-10:],
            'latest_state': latest_state or {},
        }
        header_msg = {
            'role': 'user',
            'content': [{
                'type': 'input_text',
                'text': '[메모리 압축 요약 — 이전 턴 히스토리 생략]\n' + _compact_json(summary_obj),
            }],
        }
        history = [header_msg] + tail

    def _bootstrap_mission_message(prompt_text: str) -> list[dict[str, Any]]:
        """Pre-run observe() + scan_panorama(stow_after=True) in Python to save 2-3 LLM turns."""
        print('[astra_agent] 사전 실행 중: observe() -> scan_panorama(stow_after=true)...', flush=True)
        obs = backend.call({'op': 'observe'})
        obs_st = obs.get('state') if isinstance(obs.get('state'), dict) else {}
        if obs_st.get('pose_map'):
            start_pose_memo.clear()
            start_pose_memo.update(obs_st['pose_map'])
        pano = backend.call({'op': 'scan_panorama', 'stow_after': True})
        pano_st = pano.get('state') if isinstance(pano.get('state'), dict) else {}
        if not start_pose_memo and pano_st.get('pose_map'):
            start_pose_memo.update(pano_st['pose_map'])
        completed_log.append(f'scan_panorama: {"OK" if pano.get("ok") else "FAIL"} ({str(pano.get("message", ""))[:80]})')
        boot_info = {
            'start_pose': start_pose_memo or None,
            'panorama_ok': bool(pano.get('ok', False)),
            'panorama_msg': pano.get('message', ''),
            'state': _trim_state(pano_st or obs_st, ok=bool(pano.get('ok', False))),
        }
        print(f'  <- bootstrap done: start_pose={start_pose_memo} pano_ok={boot_info["panorama_ok"]}', flush=True)
        content: list[dict[str, Any]] = [{
            'type': 'input_text',
            'text': f'{prompt_text}\n\n[사전 observe+scan_panorama 완료]\n{_compact_json(boot_info)}',
        }]
        for im in (pano.get('images') or []):
            b64 = im.get('jpeg') or ''
            if len(b64) > 50:
                content.append({
                    'type': 'input_image',
                    'image_url': f'data:image/jpeg;base64,{b64}',
                    'detail': 'auto',
                })
        return content

    def _exec_finish_mission() -> dict[str, Any]:
        """Return to saved start_pose in stow and call stop() in 1 tool call."""
        msgs = []
        r_stow = backend.call({'op': 'move_arm', 'preset': 'stow'})
        msgs.append(f'stow={r_stow.get("ok")}')
        last_res = r_stow
        if start_pose_memo and 'x' in start_pose_memo and 'y' in start_pose_memo:
            nav_args: dict[str, Any] = {'op': 'navigate_to', 'x': float(start_pose_memo['x']), 'y': float(start_pose_memo['y'])}
            yaw_val = start_pose_memo.get('yaw_rad', start_pose_memo.get('yaw'))
            if yaw_val is not None:
                nav_args['yaw'] = float(yaw_val)
            r_nav = backend.call(nav_args)
            msgs.append(f'return_nav={r_nav.get("ok")}({str(r_nav.get("message", ""))[:60]})')
            last_res = r_nav
            if not r_nav.get('ok'):
                return {'ok': False, 'message': ' | '.join(msgs), 'state': r_nav.get('state', {}), 'images': r_nav.get('images', [])}
        r_stop = backend.call({'op': 'stop'})
        msgs.append(f'stop={r_stop.get("ok")}')
        return {'ok': bool(r_stop.get('ok', True)), 'message': ' | '.join(msgs), 'state': r_stop.get('state') or last_res.get('state') or {}, 'images': []}

    def _run_user_message(user_text: str, prebuilt_content: list[dict[str, Any]] | None = None):
        nonlocal tot_in, tot_cached, tot_out, turn
        content = prebuilt_content if prebuilt_content is not None else [{'type': 'input_text', 'text': user_text}]
        history.append({'role': 'user', 'content': content})
        step_i = 0
        while args.max_turns <= 0 or step_i < args.max_turns:
            step_i += 1
            turn += 1
            if _count_image_messages(history) > args.keep_images:
                _prune_old_images(history, keep_last_n=args.keep_images)
            active_imgs = _count_active_images(history)
            t0 = time.monotonic()
            if provider == 'gemini':
                data = _call_gemini_api(
                    api_key=api_key,
                    model=args.model,
                    reasoning_effort=args.reasoning,
                    instructions=instructions,
                    tools=tools,
                    history=history,
                )
            elif provider == 'anthropic':
                data = _call_anthropic_api(
                    api_key=api_key,
                    model=args.model,
                    reasoning_effort=args.reasoning,
                    instructions=instructions,
                    tools=tools,
                    history=history,
                )
            else:
                data = _call_responses_api(
                    api_key=api_key,
                    model=args.model,
                    reasoning_effort=args.reasoning,
                    service_tier=args.service_tier,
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
            est_cost = _estimate_cost(args.model, args.service_tier, tot_in, tot_cached, tot_out)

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
                    fc_hist = {
                        'type': 'function_call',
                        'call_id': item['call_id'],
                        'name': item['name'],
                        'arguments': item['arguments'],
                    }
                    if item.get('thought_signature'):
                        fc_hist['thought_signature'] = item['thought_signature']
                    history.append(fc_hist)
                    func_calls.append(item)

            ai_msg = ' '.join(t for t in assistant_texts if t)
            tok_summary = {
                'turn': turn,
                'model': f'{args.model} ({args.service_tier})',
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
                f'[T{turn:02d} | {dt_llm:.1f}s | in={u_in:,}(cch={u_cch:,}) out={u_out} | '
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
            for fc in func_calls:
                fname = fc['name']
                call_id = fc['call_id']
                try:
                    fargs = json.loads(fc['arguments']) if fc.get('arguments') else {}
                except Exception:
                    fargs = {}
                print(f'  -> {fname}({json.dumps(fargs, ensure_ascii=False)[:140]})', flush=True)
                t_tool = time.monotonic()
                if fname == 'finish_mission':
                    res = _exec_finish_mission()
                elif fname == 'run_batch' and isinstance(fargs.get('steps'), list) and any(
                    isinstance(s, dict) and (s.get('op') == 'finish_mission' or s.get('tool') == 'finish_mission')
                    for s in fargs['steps']
                ):
                    pre_steps = [s for s in fargs['steps'] if not (isinstance(s, dict) and (s.get('op') == 'finish_mission' or s.get('tool') == 'finish_mission'))]
                    if pre_steps:
                        res = backend.call({'op': 'run_batch', 'steps': pre_steps})
                        if res.get('ok'):
                            fin = _exec_finish_mission()
                            fin['message'] = f'{res.get("message", "")} | finish_mission: {fin.get("message", "")}'
                            res = fin
                    else:
                        res = _exec_finish_mission()
                else:
                    res = backend.call({'op': fname, **fargs})
                dt_tool = time.monotonic() - t_tool
                raw_imgs = res.get('images') or []
                attach_imgs = _should_attach_images(fname, res, fargs)
                imgs = raw_imgs if attach_imgs else []
                st_now = res.get('state') if isinstance(res.get('state'), dict) else {}
                if st_now:
                    last_state_seen = st_now
                    if not start_pose_memo and st_now.get('pose_map'):
                        start_pose_memo.update(st_now['pose_map'])
                ok_flag = bool(res.get('ok', False))
                text_payload: dict[str, Any] = {
                    'ok': ok_flag,
                    'msg': res.get('message', ''),
                    'state': _trim_state(st_now, ok=ok_flag),
                }
                if imgs:
                    text_payload['imgs'] = [im.get('camera', 'img') for im in imgs]
                print(f'  <- {fname} ({dt_tool:.1f}s) ok={ok_flag} imgs={len(imgs)}/{len(raw_imgs)} msg={str(text_payload["msg"])[:140]}', flush=True)
                if fname in ('scan_panorama', 'grasp_at', 'approach_and_grasp', 'drop_in_bin', 'run_batch', 'finish_mission', 'stop'):
                    completed_log.append(f'{fname}: {"OK" if ok_flag else "FAIL"} ({str(text_payload["msg"])[:90]})')
                if fname == 'drop_in_bin' and ok_flag:
                    dropped_item_ok = True
                    dropped_log.append(f'T{turn:02d} drop_in_bin(tag={fargs.get("tag_id")}): {str(text_payload["msg"])[:90]}')
                elif fname == 'run_batch' and ok_flag:
                    steps_arg = fargs.get('steps') or []
                    if any(isinstance(s, dict) and (s.get('op') == 'drop_in_bin' or s.get('tool') == 'drop_in_bin') for s in steps_arg):
                        dropped_item_ok = True
                        dropped_log.append(f'T{turn:02d} run_batch(drop_in_bin): {str(text_payload["msg"])[:90]}')
                history.append({
                    'type': 'function_call_output',
                    'call_id': call_id,
                    'output': _compact_json(text_payload),
                })
                for im in imgs:
                    b64 = im.get('jpeg') or ''
                    if len(b64) > 50:
                        cam = im.get('camera', 'cam')
                        det = 'high' if 'panorama' in cam or fname == 'scan_panorama' else args.image_detail
                        pending_images.append((cam, b64, det))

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
                est = _estimate_cost(args.model, args.service_tier, tot_in, tot_cached, tot_out)
                print(f'[tokens] turns={turn} in={tot_in:,} (cached={tot_cached:,}) out={tot_out:,} total={tot_in+tot_out:,} est=${est:.4f}')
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
        if hasattr(backend, 'close'):
            backend.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
