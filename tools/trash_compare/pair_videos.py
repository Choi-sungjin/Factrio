"""같은 배치를 맡은 두 모델의 실물 환산 영상을 위아래로 붙인다(먼저 끝난 쪽은 마지막 화면 유지).
사용: python3 pair_videos.py 실행폴더  → 실행폴더/pairs/배치방R_회차E.mp4
"""
import glob
import json
import subprocess
import sys
from pathlib import Path

RUN = Path(sys.argv[1]).expanduser()
out_dir = RUN / 'pairs'
out_dir.mkdir(exist_ok=True)


def dur(p):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                                capture_output=True, text=True).stdout.strip() or 0)


eps = {}
for f in glob.glob(f'{RUN}/env*-ep*/decisions.jsonl'):      # 중단된 회차도 짝짓도록 판단 기록의 시작 사건에서 읽는다
    with open(f) as fh:
        r = json.loads(fh.readline())
    if r.get('kind') != 'episode_start':
        continue
    eps.setdefault((r['layout_room'], r['episode']), []).append((r['env'], r['arm'], Path(f).parent))
for (room, ep), lst in sorted(eps.items()):
    lst.sort()
    vids = [(arm, d / 'video_realtime_2x.mp4') for _, arm, d in lst if (d / 'video_realtime_2x.mp4').exists()]
    if len(vids) < 2:
        continue
    (a1, v1), (a2, v2) = vids[:2]
    d1, d2 = dur(v1), dur(v2)
    T = max(d1, d2)
    out = out_dir / f'배치방{room}_회차{ep + 1}.mp4'
    flt = (f'[0:v]scale=960:432,tpad=stop_mode=clone:stop_duration={T - d1 + .1:.2f}[a];'
           f'[1:v]scale=960:432,tpad=stop_mode=clone:stop_duration={T - d2 + .1:.2f}[b];'
           f'[a][b]vstack=inputs=2,trim=duration={T:.2f}[v]')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(v1), '-i', str(v2), '-filter_complex', flt,
                    '-map', '[v]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', str(out)], check=True)
    print(f'{out.name}: 위 {a1} {d1:.0f}s · 아래 {a2} {d2:.0f}s (2배속 영상 길이, 차이 {abs(d1 - d2):.0f}s = 실제 {2 * abs(d1 - d2):.0f}s)')
