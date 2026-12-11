"""같은 일을 한 여러 모델의 실물 환산 영상을 2x2 한 화면으로(먼저 끝난 쪽은 마지막 화면 유지).
사용: python3 quad_video.py 쓰레기종류 출력.mp4 실행폴더:방 [실행폴더:방 ...]   (최대 4개, 왼쪽 위부터)
- 회차에 그 쓰레기만 있으면 video_realtime_2x.mp4를 그대로 쓴다.
- 다른 쓰레기까지 이어진 회차는 남아 있는 프레임(video/)과 api_usage.jsonl로, 그 쓰레기 판정 1초 뒤까지 잘라 다시 만든다.
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

BASE = Path.home() / 'waffle_mpx/learning_runs/trash-compare'
kind, out = sys.argv[1], Path(sys.argv[2])
srcs = []
for spec in sys.argv[3:7]:
    run, env = spec.rsplit(':', 1)
    d = BASE / run / f'env{int(env):02d}-ep00'
    ev = [json.loads(x) for x in open(d / 'decisions.jsonl')]
    start = ev[0]
    order = start['layout']['order']
    if order == [kind]:
        srcs.append(d / 'video_realtime_2x.mp4')
        continue
    res = next(e for e in ev if e['kind'] == 'item_result' and e['item'] == kind)
    k_end = math.ceil((res['t_sim'] - start['t_sim']) / .25) + 4
    v = d / 'video'
    lines = (v / 'realtime.txt').read_text().splitlines()
    keep = []
    for j in range(0, len(lines) - 1, 2):
        name = lines[j].split("'")[1]
        k = int(re.match(r'h?(\d+)', name).group(1))
        if k > k_end:
            break
        keep += lines[j:j + 2]
    keep.append(f"file '{k_end:05d}.jpg'")
    (v / f'realtime_{kind}.txt').write_text('\n'.join(keep) + '\n')
    clip = d / f'video_realtime_2x_{kind}.mp4'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(v / f'realtime_{kind}.txt'),
                    '-fps_mode', 'cfr', '-r', '8', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(clip)], check=True)
    srcs.append(clip)


def dur(p):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                                capture_output=True, text=True).stdout.strip())


ds = [dur(s) for s in srcs]
T = max(ds)
args, flt = [], []
for n, (s, dd) in enumerate(zip(srcs, ds)):
    args += ['-i', str(s)]
    flt.append(f'[{n}:v]scale=960:432,tpad=stop_mode=clone:stop_duration={T - dd + .1:.2f}[v{n}]')
while len(flt) < 4:                                  # 칸이 비면 검은 화면
    n = len(flt)
    args += ['-f', 'lavfi', '-t', f'{T:.2f}', '-i', 'color=c=black:s=960x432:r=8']
    flt.append(f'[{n}:v]null[v{n}]')
flt.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,trim=duration=' + f'{T:.2f}[v]')
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', *args, '-filter_complex', ';'.join(flt), '-map', '[v]',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', str(out)], check=True)
for s, dd in zip(srcs, ds):
    print(f'{s.parent.parent.name}/{s.parent.name}: {dd:.0f}s (실제 {2 * dd:.0f}s)')
print(f'→ {out} ({T:.0f}s)')
