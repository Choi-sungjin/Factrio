"""중단돼 인코딩되지 못한 회차의 영상 프레임(video/)으로 영상 두 개를 만든다.
- video_2x.mp4: 시뮬 시간 2배속
- video_realtime_2x.mp4: 응답 대기만큼 화면을 멈춘 실물 환산 2배속(대기 시간은 api_usage.jsonl의 호출 순서대로)
사용: python3 finish_videos.py 실행폴더
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

RUN = Path(sys.argv[1]).expanduser()
usage = [json.loads(x) for x in open(RUN / 'api_usage.jsonl')] if (RUN / 'api_usage.jsonl').exists() else []
for d in sorted(RUN.glob('env*-ep*')):
    v = d / 'video'
    if not v.is_dir():
        continue
    env, ep = map(int, re.findall(r'env(\d+)-ep(\d+)', d.name)[0])
    frames = sorted(p for p in v.glob('[0-9]*.jpg'))
    while frames:                                  # 중단 순간 쓰다 만 마지막 프레임은 버린다
        try:
            Image.open(frames[-1]).verify()
            break
        except Exception:
            frames.pop()
    n = len(frames)
    lat = [u['latency'] for u in usage if u.get('env') == env and u.get('episode') == ep]
    holds = {}
    for p in v.glob('h*.jpg'):
        k, idx = map(int, re.findall(r'h(\d+)_(\d+)', p.stem)[0])
        if k < n and idx < len(lat):
            holds.setdefault(k, []).append((idx, p.name, lat[idx]))
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', '8', '-i', str(v / '%05d.jpg'), '-frames:v', str(n),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(d / 'video_2x.mp4')], check=True)
    lines = []
    for k in range(n):
        lines += [f"file '{k:05d}.jpg'", 'duration 0.125']
        for _, name, sec in sorted(holds.get(k, [])):
            lines += [f"file '{name}'", f'duration {max(.125, sec / 2):.3f}']
    lines.append(f"file '{n - 1:05d}.jpg'")
    (v / 'realtime.txt').write_text('\n'.join(lines) + '\n')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(v / 'realtime.txt'),
                    '-fps_mode', 'cfr', '-r', '8', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    str(d / 'video_realtime_2x.mp4')], check=True)
    wait = sum(s for h in holds.values() for _, _, s in h)
    print(f'{d.name}: 프레임 {n}장, 대기 멈춤 {sum(map(len, holds.values()))}번(호출 기록 {len(lat)}번) 합 {wait:.0f}s '
          f'→ 시뮬 영상 {n / 8:.0f}s, 실물 환산 영상 {n / 8 + wait / 2:.0f}s')
