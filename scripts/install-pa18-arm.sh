#!/usr/bin/env bash
set -eo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
src="$repo/robot/pa18"
base="$HOME/.local/share/factrio-pa18"
case "$#:$1" in
    0:) mkdir -p "$base/releases"
        dest=$(mktemp -d "$base/releases/arm-XXXXXXXX") ;;
    2:--build-only) mkdir -- "$2"
        dest=$(cd -- "$2" && pwd -P) ;;
    *) echo "사용법: $0 [--build-only 새_폴더]" >&2; exit 2 ;;
esac
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
source /opt/ros/lyrical/setup.bash
profile="$src/native_fr/profiles/settle"
(cd "$profile" && sha256sum --check --quiet SHA256SUMS)
cmake -S "$src/native_fr" -B "$build" -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-1}"
mkdir -p "$dest"/{st_return,forward}
install -m644 "$src"/*.py "$dest/"
install -m755 "$src/forward.sh" "$dest/"
install -m644 "$src"/st_return/{planner.py,ruckig_forward.py,routine_path.py,routine_policy.json,meshes.npz} "$dest/st_return/"
c++ -std=c++17 -O2 -fPIC -shared -I/usr/include/eigen3 -I"$src/native_fr/src" \
    "$src/st_return/check.cpp" "$src/native_fr/src/geometry.cpp" -lfcl -lcrypto -o "$dest/st_return/check.so"
arch=$(gcc -print-multiarch)
c++ -std=c++17 -O2 -fPIC -shared -I/opt/ros/lyrical/include -I"$src/native_fr/src" \
    "$src/st_return/ruckig_profile.cpp" "$src/native_fr/src/geometry.cpp" \
    -L"/opt/ros/lyrical/lib/$arch" -Wl,-rpath,"/opt/ros/lyrical/lib/$arch" -lruckig -lcrypto -o "$dest/st_return/ruckig_profile.so"
install -m755 "$build"/{fr_native,fr_recorder,fr_timing} "$src/native_fr/fr.sh" "$dest/forward/"
install -m644 "$profile"/{plan.bin,plan.npz,scene.json,command.npz,collision.npz,certification.json} "$dest/forward/"
ln -s ../forward/plan.bin "$dest/st_return/plan.bin"
(cd "$dest/forward" && cat "$profile/SHA256SUMS" > fr_native.sha256 && sha256sum fr_native fr_recorder fr_timing fr.sh >> fr_native.sha256 && ./fr.sh --check)
(cd "$dest" && /usr/bin/python3 - <<'PY'
import dr, jog, standby, lotion_cycle
from itertools import product
import numpy as np
from routine import load_policy
from st_return.routine_path import poses
load_policy()
from st_return.ruckig_forward import forward_model
forward_model()
from jacobian_approach import REST
from st_return.planner import collision_check
if not collision_check()(REST):
    raise SystemExit("대기자세 충돌 모델 검사 실패")
# Verify the four-axis encoder neighbourhood that straddled the original fold.
tick = 2*np.pi/4096
standby = poses()["st"]
offsets = tick*np.array(list(product(range(-4, 5), repeat=4)))
if not collision_check()(standby+offsets):
    raise SystemExit("루틴 대기자세의 엔코더 변동 범위에서 간격 부족")
PY
)
if (( $# )); then echo "빌드 및 경로 확인 성공 $dest"; exit 0; fi

exec 9>>/tmp/pa18-policy-motion.lock
flock -n 9 || { echo '팔 명령이 실행 중이야. 끝나면 다시 설치해.' >&2; exit 75; }
systemctl --user show-environment >/dev/null
units="$HOME/.config/systemd/user"
mkdir -p "$units" "$HOME/.config/pa18" "$HOME/api_grasp/runs"
# Rename within the release filesystem, even when /tmp is a separate mount.
ln -s "$dest" "$dest.next"
mv -Tf "$dest.next" "$base/current"
install -m644 "$src"/units/*.service "$units/"
install -m644 "$repo/scripts/pa18-shortcuts.bash" "$HOME/.config/pa18/shortcuts.bash"
line='source "$HOME/.config/pa18/shortcuts.bash"'
touch "$HOME/.bashrc"
if [[ $(tail -n 1 "$HOME/.bashrc") != "$line" ]]; then printf '\n%s\n' "$line" >> "$HOME/.bashrc"; fi
systemctl --user daemon-reload
systemctl --user enable pa18-{arm-commands,fr}.service
systemctl --user restart pa18-{arm-commands,fr}.service
ready=false
for ((i=0; i<150; i++)); do
    if "$dest/forward/fr_native" status >/dev/null 2>&1 &&
        /usr/bin/python3 -c 'import os,socket; s=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET); s.connect("\0pa18-arm-commands-v1-"+str(os.getuid()))' 2>/dev/null; then
        ready=true; break
    fi
    sleep .2
done
"$ready" || { echo '팔 명령 서버 시작 실패. journalctl --user -u pa18-fr -u pa18-arm-commands -n 30' >&2; exit 1; }
echo '설치했어. 현재 터미널에서 source ~/.bashrc 를 실행해.'
