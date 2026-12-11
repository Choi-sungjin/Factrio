#!/usr/bin/env python3
"""sysroot 안 절대 경로 심볼릭 링크(/lib/..., /etc/alternatives/...)를 sysroot 안을 가리키는 상대 링크로 바꾼다.
사용: fix_sysroot_links.py <sysroot>"""
import os
import sys

root = os.path.abspath(sys.argv[1])
n = 0
for d, dirs, files in os.walk(root):
    for name in dirs + files:
        p = os.path.join(d, name)
        if not os.path.islink(p):
            continue
        t = os.readlink(p)
        if not t.startswith('/'):
            continue
        new = os.path.relpath(root + t, d)
        os.unlink(p)
        os.symlink(new, p)
        n += 1
print(f'절대 링크 {n}개를 상대 링크로 바꿈')
