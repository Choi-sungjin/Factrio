#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 [empty-workspace]" >&2
  echo 'Default: $WAFFLE_MPX_WS or ~/waffle_mpx' >&2
}
if (( $# == 1 )) && [[ $1 == --help || $1 == -h ]]; then
  usage
  exit 0
fi
if (( $# > 1 )) || { (( $# == 1 )) && [[ -z $1 || $1 == -* ]]; }; then
  usage
  exit 2
fi

ws=${1:-${WAFFLE_MPX_WS:-"$HOME/waffle_mpx"}}
overlay="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../robot/pa18/hardware" && pwd)"
base=9fbf0c14e443698347ad79e99c6ed57147b557de
upstream=https://github.com/SpartaPA/waffle-mpx-lyrical.git

mkdir -p -- "$ws"
ws="$(cd -- "$ws" && pwd -P)"
first_entry="$(find "$ws" -mindepth 1 -maxdepth 1 -printf x -quit)"
if [[ -n "$first_entry" ]]; then
  echo "Workspace must be empty. Choose a new directory: $ws" >&2
  exit 1
fi

# Stage on the destination filesystem so a failed download or patch cannot leave a partial src.
stage="$(mktemp -d -- "$ws/.pa18-XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
git clone --no-checkout -- "$upstream" "$stage/src"
git -C "$stage/src" checkout --quiet --detach "$base"
git -C "$stage/src" apply --check "$overlay/pa18.patch"
git -C "$stage/src" apply "$overlay/pa18.patch"
cp -a -- "$overlay/turtlebot3_manipulation_description/." "$stage/src/turtlebot3_manipulation_description/"
mv -nT -- "$stage/src" "$ws/src"
if [[ -d "$stage/src" ]]; then
  echo "Another process created $ws/src. Existing sources were preserved." >&2
  exit 1
fi
printf 'Prepared PA18 ROS sources at %s/src (upstream %s)\n' "$ws" "$base"
