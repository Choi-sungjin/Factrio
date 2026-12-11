#!/bin/bash
# arm64 sysroot 이미지를 만들고(QEMU) $SYSROOT 디렉터리로 푼다. 처음 한 번, 또는 의존 패키지가 바뀔 때.
set -eo pipefail
source "$(dirname "$0")/env.sh"
docker build --platform linux/arm64 -f "$HERE/Dockerfile.sysroot" -t "$SYSROOT_IMAGE" "$SRC"
cid=$(docker create --platform linux/arm64 "$SYSROOT_IMAGE")
trap 'docker rm -f "$cid" >/dev/null' EXIT
rm -rf "$SYSROOT.new" && mkdir -p "$SYSROOT.new"
# --anchored: 없으면 usr/include/aarch64-linux-gnu/sys/* 까지 빠진다
docker export "$cid" | tar -x -C "$SYSROOT.new" --anchored --exclude='dev/*' --exclude='proc/*' --exclude='sys/*' 2>/dev/null || true
python3 "$HERE/fix_sysroot_links.py" "$SYSROOT.new"
rm -rf "$SYSROOT" && mv "$SYSROOT.new" "$SYSROOT"
du -sh "$SYSROOT"
