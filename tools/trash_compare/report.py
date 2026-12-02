"""최종 비교 보고서(RESULTS.md)와 조건별 영상 모음.
사용: python3 report.py   → ~/factory/trash_compare/RESULTS.md, videos/조건_방N_회차K_성공수of3.mp4
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import load, summarize  # noqa: E402

BASE = Path(os.environ.get('TRASH_RUNS', Path.home() / 'waffle_mpx/learning_runs/trash-compare'))
HERE = Path(os.environ.get('REPORT_DIR', Path(__file__).resolve().parent))   # RESULTS.md·videos/를 쓸 곳
CONDS = [  # (이름, 실행 폴더, 짧은 이름)
    ('교사 (정답 좌표 IK, 고정 궤적 기준)', 'eval-teacher', 'teacher'),
    ('GPT-6.2 Astra (추론 low)', 'eval-gpt-astra-low', 'astra-low'),
    ('GPT-6.2 Sol ultrafast (추론 low)', 'eval-gpt-sol-ultrafast', 'sol-ultrafast'),
    ('SmolVLA (시연 240개로 미세조정, 4스텝마다 추론)', 'eval-smolvla', 'smolvla'),
    ('SmolVLA (같은 모델, 매 스텝 재추론)', 'eval-smolvla-n1', 'smolvla-n1'),
]
KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
STAGE = {'success': '성공', 'dropped': '운반 중 떨어뜨림', 'pick_fail': '집기 실패', 'place_fail': '놓기 실패', 'nav_or_tag': '주행·태그'}


def f(v, d=1, unit=''):
    return '-' if v is None else f'{v:.{d}f}{unit}'


def main():
    rows, eps_by = [], {}
    for name, folder, short in CONDS:
        d = BASE / folder
        if not d.exists():
            continue
        r = summarize(name, [str(d)])
        r['short'], r['folder'] = short, folder
        rows.append(r)
        eps_by[short] = {(e['env'], e['episode']): e for e in load([str(d)])}
    out = ['# 쓰레기 분리수거 비교 실험 결과 (Isaac Sim)', '',
           '- 같은 배치 9개(시드 5000, 방 3개 × 3회차, 회차마다 캔·페트병·종이팩 3개)를 모든 조건이 똑같이 수행.',
           '- 주행·AprilTag로 수거함 찾기·처리 순서는 공통. 비교 대상은 "pick up the X" / "put the X in the bin" 팔 동작.',
           '- 시간: 시뮬 = 물리 시간(동작), 응답 대기 = 정책 호출 벽시계 시간(시뮬은 멈춤), 실물 환산 = 둘의 합(로봇이 서서 답을 기다린다고 볼 때).',
           '- 비용은 API 응답 usage × 공식 단가(2026-11-30 확인) 추정치.', '',
           '## 조건별 요약 (회차 평균)', '',
           '| 조건 | 쓰레기 성공 | 회차 전부 성공 | 캔 | 페트병 | 종이팩 | 시뮬 s | 응답 대기 s | 실물 환산 s | 집기 s | 놓기 s | API 호출 | API 비용 | 성공 1개당 | 평균 응답 s |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['condition']} | {r['item_success']}/{r['items']} ({f(100 * (r['item_success_rate'] or 0), 0)}%) | "
                   f"{r['episode_all_success']}/{r['episodes']} | {r['per_kind']['can']} | {r['per_kind']['bottle']} | {r['per_kind']['carton']} | "
                   f"{f(r['mean_episode_sim_s'])} | {f(r['mean_episode_infer_wall_s'])} | {f(r['mean_episode_real_equiv_s'])} | "
                   f"{f(r['mean_pick_sim_s'])} | {f(r['mean_place_sim_s'])} | {r['api_calls'] or '-'} | "
                   f"{'$' + f(r['api_cost_usd'], 2) if r['api_calls'] else '-'} | "
                   f"{'$' + f(r['api_cost_per_item_success_usd'], 2) if r['api_cost_per_item_success_usd'] else '-'} | {f(r['api_mean_latency_s'])} |")
    out += ['', '## 실패 단계', '', '| 조건 | ' + ' | '.join(STAGE.values()) + ' |', '|---|' + '---|' * len(STAGE)]
    for r in rows:
        out.append(f"| {r['condition']} | " + ' | '.join(str(r['failure_stages'].get(k, 0)) for k in STAGE) + ' |')
    keys = sorted({k for v in eps_by.values() for k in v})
    out += ['', '## 같은 배치끼리 비교 (회차별 성공 수 / 3)', '',
            '| 배치 (방, 회차) | 처리 순서 | ' + ' | '.join(r['short'] for r in rows) + ' |', '|---|---|' + '---|' * len(rows)]
    for k in keys:
        any_ep = next(v[k] for v in eps_by.values() if k in v)
        order = '→'.join(KO[x] for x in any_ep['order'])
        cells = []
        for r in rows:
            e = eps_by[r['short']].get(k)
            cells.append('-' if e is None else f"{e['successes']} ({' '.join(('○' if x['success'] else '×') for x in e['results'])})")
        out.append(f'| 방 {k[0]}, 회차 {k[1] + 1} | {order} | ' + ' | '.join(cells) + ' |')
    vids = HERE / 'videos'
    vids.mkdir(exist_ok=True)
    out += ['', '## 영상·판단 기록', '']
    for r in rows:
        lines = []
        for (env, ep), e in sorted(eps_by[r['short']].items()):
            src = BASE / r['folder'] / f'env{env:02d}-ep{ep:02d}' / 'video_2x.mp4'
            if src.exists():
                dst = vids / f"{r['short']}_room{env}_ep{ep + 1}_{e['successes']}of3.mp4"
                if not dst.exists():
                    shutil.copy2(src, dst)
                lines.append(f'[{dst.name}](videos/{dst.name})')
        bag = BASE / r['folder'] / 'bag'
        out.append(f"- **{r['condition']}**: " + (', '.join(lines) if lines else '영상 없음')
                   + (f"  · bag `{bag}`" if bag.exists() else ''))
    (HERE / 'RESULTS.md').write_text('\n'.join(out) + '\n')
    (HERE / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
