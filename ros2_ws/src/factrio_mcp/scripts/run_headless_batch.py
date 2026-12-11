#!/usr/bin/env python3
"""Automated headless multi-session randomized recycling benchmark for factrio_mcp + factrio_navigation."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

BINS_SIM = {
    'set_1/Item1': ('can', 30, -0.443, -0.119),
    'set_1/Item2': ('pet', 31, -0.929, -0.119),
    'set_1/Item3': ('paper', 32, -1.417, -0.119),
}

MISSION_PROMPT = (
    '분리수거 미션을 수행해줘. 바닥의 재활용 물체 3개(캔, 페트병, 종이팩)를 모두 찾아 '
    '각각의 수거통(태그 30=캔, 태그 31=페트병, 태그 32=종이팩)에 투입해. '
    '모든 물체 투입이 끝나면 최종 결과를 보고해.'
)


def run_cmd(cmd, *, cwd=None, env=None, timeout=None, check=False, capture=True):
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        timeout=timeout,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def wait_nav2_ready(container: str, timeout_s: float = 40.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = run_cmd([
            'docker', 'exec',
            '-e', 'ROS_DOMAIN_ID=82', '-e', 'ROS_LOCALHOST_ONLY=1',
            container, 'bash', '-c',
            'source /opt/ros/lyrical/setup.bash && source /astra/install-exp/setup.bash '
            '&& ros2 action list 2>/dev/null | grep -qx /navigate_to_pose '
            '&& ros2 lifecycle get /bt_navigator 2>/dev/null | grep -qi active',
        ], timeout=12)
        if r.returncode == 0:
            return True
        time.sleep(2.0)
    return False


def launch_nav2(container: str, nav_log_in_container: str) -> None:
    cmd = (
        'source /opt/ros/lyrical/setup.bash && source /astra/install-exp/setup.bash && '
        'exec ros2 launch factrio_navigation navigation.launch.xml '
        'map:=/astra/install-exp/astra_bringup/share/astra_bringup/maps/arena.yaml '
        'use_sim_time:=true amcl_settle:=false '
        'init_x:=-1.442 init_y:=-1.822 init_yaw_deg:=0.0 '
        f'> "{nav_log_in_container}" 2>&1'
    )
    run_cmd([
        'docker', 'exec', '-d',
        '-e', 'ROS_DOMAIN_ID=82', '-e', 'ROS_LOCALHOST_ONLY=1',
        container, 'bash', '-c', cmd,
    ], check=True)


def analyze_physics(physics_path: Path) -> dict:
    if not physics_path.is_file():
        return {'error': 'missing physics.jsonl'}
    first_items = {}
    last_items = {}
    base_contacts = 0
    wall_or_bin_contacts = []
    last_t_sim = 0.0
    with physics_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            t = ev.get('type')
            if 't_sim' in ev:
                last_t_sim = max(last_t_sim, float(ev['t_sim']))
            if t == 'sample':
                items = ev.get('items') or {}
                for k, v in items.items():
                    p = v.get('p') if isinstance(v, dict) else None
                    if p and len(p) >= 3:
                        if k not in first_items:
                            first_items[k] = [round(float(x), 4) for x in p[:3]]
                        last_items[k] = [round(float(x), 4) for x in p[:3]]
            elif t == 'contact' and ev.get('event') == 'found':
                part = ev.get('part', '')
                other = str(ev.get('other', ''))
                if part in ('base', 'wheel_left', 'wheel_right', 'arm', 'wrist'):
                    if not any(s in other.lower() for s in ('floor', 'ground', 'carpet')):
                        base_contacts += 1
                        if len(wall_or_bin_contacts) < 25:
                            wall_or_bin_contacts.append({
                                't_sim': round(float(ev.get('t_sim', 0.0)), 2),
                                'part': part,
                                'other': other,
                            })
    item_results = {}
    in_correct_bin = 0
    for key, (kind, tag_id, bx, by) in BINS_SIM.items():
        p0 = first_items.get(key)
        p1 = last_items.get(key)
        if p1 is None:
            item_results[kind] = {'status': 'missing'}
            continue
        dx = abs(p1[0] - bx)
        dy = abs(p1[1] - by)
        dist = round(math.hypot(p1[0] - bx, p1[1] - by), 4)
        moved = round(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 4) if p0 else 0.0
        inside = (dx <= 0.145) and (dy <= 0.145)
        if inside:
            in_correct_bin += 1
        item_results[kind] = {
            'tag_id': tag_id,
            'start_xyz': p0,
            'end_xyz': p1,
            'moved_m': moved,
            'dist_to_bin_m': dist,
            'in_correct_bin': inside,
        }
    return {
        'sim_duration_s': round(last_t_sim, 2),
        'items_in_correct_bin': in_correct_bin,
        'items': item_results,
        'non_floor_contacts': base_contacts,
        'contact_samples': wall_or_bin_contacts[:10],
    }


def analyze_codex_events(events_path: Path) -> dict:
    stats = {
        'mcp_calls': {},
        'navigate_ok': 0,
        'navigate_fail': 0,
        'grasp_ok': 0,
        'grasp_fail': 0,
        'ik_fail': 0,
        'rag_calls': 0,
        'failures': [],
        'final_message': '',
    }
    if not events_path.is_file():
        return stats
    with events_path.open() as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith('{'):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get('type', '')
            item = ev.get('item') if isinstance(ev.get('item'), dict) else {}
            it = item.get('type', '')
            if et == 'item.completed' and it == 'agent_message':
                stats['final_message'] = (item.get('text') or '')[:500]
            if et == 'item.completed' and it == 'mcp_tool_call':
                tool = item.get('tool', 'unknown')
                stats['mcp_calls'][tool] = stats['mcp_calls'].get(tool, 0) + 1
                if tool == 'search_knowledge':
                    stats['rag_calls'] += 1
                res = item.get('result') or {}
                txts = [c.get('text', '') for c in (res.get('content') or []) if isinstance(c, dict) and c.get('type') == 'text']
                body = ' '.join(txts)
                ok = True
                msg = ''
                try:
                    j = json.loads(txts[0]) if txts else {}
                    if isinstance(j, dict) and 'ok' in j:
                        ok = bool(j['ok'])
                        msg = str(j.get('message', ''))
                except Exception:
                    pass
                if tool == 'navigate_to':
                    if ok:
                        stats['navigate_ok'] += 1
                    else:
                        stats['navigate_fail'] += 1
                        stats['failures'].append(f'navigate_to: {msg[:140]}')
                elif tool == 'grasp_at':
                    if ok:
                        stats['grasp_ok'] += 1
                    else:
                        stats['grasp_fail'] += 1
                        stats['failures'].append(f'grasp_at: {msg[:140]}')
                elif tool == 'move_arm' and not ok:
                    if 'IK unreachable' in msg:
                        stats['ik_fail'] += 1
                    stats['failures'].append(f'move_arm: {msg[:140]}')
                elif not ok and msg:
                    stats['failures'].append(f'{tool}: {msg[:140]}')
    return stats


def run_trial(root: Path, seed: int, trial_timeout: int, model: str, effort: str, container: str) -> dict:
    ts = time.strftime('%Y%m%d-%H%M%S')
    run_id = f'headless-seed{seed}-{ts}'
    run_dir = root / 'results' / 'sort-mission' / run_id
    print(f'\n=== [TRIAL seed={seed}] id={run_id} ===', flush=True)
    t_start = time.monotonic()

    # 1. Start headless randomized Isaac Sim + astra_bringup via start_mission.sh
    sm = run_cmd(
        ['bash', str(root / 'src' / 'astra_sim' / 'start_mission.sh'), '--headless', '--seed', str(seed), '--id', run_id],
        cwd=str(root),
        env={**os.environ, 'ASTRA_SKIP_VISUAL_STEP': '1'},
        timeout=200,
    )
    if sm.returncode != 0:
        return {
            'seed': seed,
            'run_id': run_id,
            'status': 'sim_start_failed',
            'output': (sm.stdout or '')[-1200:],
        }

    # Capture randomized spawn line from journalctl
    jout = run_cmd(['journalctl', '--user', '-u', 'astrav2-sim', '-n', '40', '--no-pager', '-o', 'cat'], timeout=10).stdout or ''
    rand_line = next((ln for ln in jout.splitlines() if 'randomized items:' in ln), '')
    print(f'[seed={seed}] {rand_line or "spawned"}', flush=True)

    # 2. Launch factrio_navigation (Nav2 + TrashMarkLayer)
    nav_log_container = f'/astra/results/sort-mission/{run_id}/nav2.log'
    launch_nav2(container, nav_log_container)
    if not wait_nav2_ready(container, timeout_s=45.0):
        return {
            'seed': seed,
            'run_id': run_id,
            'status': 'nav2_start_failed',
        }
    print(f'[seed={seed}] Nav2 ready, launching headless codex exec (timeout={trial_timeout}s)...', flush=True)

    # 3. Run Codex non-interactively
    codex_bin = os.environ.get('CODEX_BIN', '/home/pa12/.local/bin/codex')
    mcp_cfg_dir = root / 'ros2_ws' / 'src' / 'factrio_mcp' / 'config'
    mcp_server = root / 'ros2_ws' / 'src' / 'factrio_mcp' / 'factrio_mcp' / 'mcp_server.py'
    events_path = run_dir / 'codex_events.jsonl'
    codex_cmd = [
        codex_bin, 'exec',
        '--json',
        '--skip-git-repo-check',
        '-C', str(mcp_cfg_dir),
        '-s', 'danger-full-access',
        '-m', model,
        '-c', f'model_reasoning_effort="{effort}"',
        '-c', 'mcp_servers.astra_robot.command="/usr/bin/python3"',
        '-c', f'mcp_servers.astra_robot.args=["{mcp_server}"]',
        '-c', 'mcp_servers.astra_robot.env.ASTRA_LOCAL_DOCKER="1"',
        '-c', 'mcp_servers.astra_robot.env.ASTRA_WALL_TIME="0"',
        '-c', f'mcp_servers.astra_robot.env.ASTRA_SIM_CONTAINER="{container}"',
        '-c', 'mcp_servers.astra_robot.env.ASTRA_SIM_ROS_DOMAIN_ID="82"',
        '-c', 'mcp_servers.astra_robot.env.ASTRA_ROS_LOCALHOST_ONLY="1"',
        '-c', 'mcp_servers.astra_robot.startup_timeout_sec=30',
        '-c', 'mcp_servers.astra_robot.tool_timeout_sec=300',
        MISSION_PROMPT,
    ]

    codex_status = 'completed'
    try:
        with events_path.open('w') as ef:
            proc = subprocess.run(
                codex_cmd,
                cwd=str(mcp_cfg_dir),
                stdin=subprocess.DEVNULL,
                stdout=ef,
                stderr=subprocess.STDOUT,
                timeout=trial_timeout,
            )
            if proc.returncode != 0:
                codex_status = f'exit_{proc.returncode}'
    except subprocess.TimeoutExpired:
        codex_status = 'timeout'

    wall_s = round(time.monotonic() - t_start, 1)
    # 4. Stop sim cleanly so physics.jsonl flushes completely
    run_cmd(['systemctl', '--user', 'stop', 'astrav2-sim'], timeout=20)
    time.sleep(1.5)

    phys = analyze_physics(run_dir / 'physics.jsonl')
    cdx = analyze_codex_events(events_path)
    result = {
        'seed': seed,
        'run_id': run_id,
        'codex_status': codex_status,
        'wall_s': wall_s,
        'randomized_spawn': rand_line,
        'physics': phys,
        'codex': cdx,
    }
    (run_dir / 'trial_summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(
        f'[seed={seed}] DONE status={codex_status} wall={wall_s}s '
        f'bins={phys.get("items_in_correct_bin")}/3 '
        f'grasp={cdx["grasp_ok"]}/{cdx["grasp_ok"] + cdx["grasp_fail"]} '
        f'nav={cdx["navigate_ok"]}/{cdx["navigate_ok"] + cdx["navigate_fail"]} '
        f'contacts={phys.get("non_floor_contacts")}',
        flush=True,
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('/home/pa12/Documents/AstraV2'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[101, 202, 303])
    ap.add_argument('--trial-timeout', type=int, default=360)
    ap.add_argument('--model', default='gpt-6.1-terra')
    ap.add_argument('--effort', default='medium')
    ap.add_argument('--container', default='astrav2-experiment')
    args = ap.parse_args()

    batch_id = time.strftime('batch-%Y%m%d-%H%M%S')
    batch_dir = args.root / 'results' / 'headless-batch' / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for seed in args.seeds:
        res = run_trial(args.root, seed, args.trial_timeout, args.model, args.effort, args.container)
        results.append(res)
        (batch_dir / 'summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f'\n=== BATCH COMPLETE: {batch_dir / "summary.json"} ===', flush=True)


if __name__ == '__main__':
    main()
