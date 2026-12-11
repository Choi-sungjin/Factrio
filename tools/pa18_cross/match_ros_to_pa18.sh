#!/bin/bash
# sysroot의 ROS 패키지(ros-lyrical-*) 중 pa18과 상위 버전이 다른 것을 pa18에 깔린 파일로 바꿔 끼운다.
# 헤더는 새 버전, 라이브러리는 pa18의 옛 버전이면 인라인 코드가 어긋나 실행 중에 깨진다
# (2026-12-07: hardware_interface 6.14 헤더로 빌드한 GyroDiffDriveController가 pa18 6.10.1에서 bad_function_call).
# pa18 쪽을 올리지 않는 이유: pa18에서 직접 빌드한 turtlebot3_manipulation_hardware 등이 같은 이유로 깨진다.
#   tools/pa18_cross/match_ros_to_pa18.sh          # 다른 것만 보여 준다
#   tools/pa18_cross/match_ros_to_pa18.sh --apply  # 바꿔 끼우고, 링크 고치고, QEMU 이미지도 갱신
# 빌드 날짜만 다른 것(상위 버전 같음)은 그대로 둔다. sysroot에만 있는 개발 패키지(nav2 등)도 그대로 둔다.
set -eo pipefail
source "$(dirname "$0")/env.sh"
apply=0; [ "$1" = "--apply" ] && apply=1
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"${PA18_SSH[@]}" "$PA18_HOST" "dpkg-query -W -f '\${db:Status-Abbrev} \${Package} \${Version}\n' 'ros-lyrical-*' 2>/dev/null | awk '\$1==\"ii\"{print \$2, \$3}' | sort" > "$tmp/pa18.txt"
awk '$1=="Package:"{n=$2} $1=="Status:"{st=$4} $1=="Version:"&&n~/^ros-lyrical-/&&st=="installed"{print n,$2}' \
  "$SYSROOT/var/lib/dpkg/status" | sort > "$tmp/sys.txt"
join "$tmp/sys.txt" "$tmp/pa18.txt" | awk '{split($2,a,"-"); split($3,b,"-"); if (a[1]!=b[1]) print}' > "$tmp/diff.txt"
if [ ! -s "$tmp/diff.txt" ]; then echo "ROS 패키지 상위 버전 모두 같음"; exit 0; fi
echo "== 상위 버전이 다른 ROS 패키지 $(wc -l < "$tmp/diff.txt")개(sysroot → pa18)"
awk '{split($2,a,"-"); split($3,b,"-"); printf "  %-40s %s → %s\n", $1, a[1], b[1]}' "$tmp/diff.txt"
[ $apply = 1 ] || { echo "바꾸려면 --apply"; exit 0; }

for p in $(awk '{print $1}' "$tmp/diff.txt"); do
  lst=$(ls "$SYSROOT/var/lib/dpkg/info/$p.list" "$SYSROOT/var/lib/dpkg/info/$p:arm64.list" 2>/dev/null | head -1 || true)
  # 1) sysroot의 새 버전 파일을 지운다(새 버전에만 있는 헤더가 남지 않게). 폴더는 남긴다.
  if [ -n "$lst" ]; then
    while IFS= read -r f; do
      if [ -f "$SYSROOT$f" ] || [ -L "$SYSROOT$f" ]; then rm -f "$SYSROOT$f"; fi
    done < "$lst"
  fi
  # 2) pa18에 깔린 파일을 그대로 받는다
  "${PA18_SSH[@]}" "$PA18_HOST" "dpkg -L $p | while IFS= read -r f; do [ -f \"\$f\" ] || [ -L \"\$f\" ] && echo \"\$f\"; done > /tmp/m.lst; tar -cf - -T /tmp/m.lst --no-recursion 2>/dev/null; rm -f /tmp/m.lst" \
    | tar -xf - -C "$SYSROOT"
  # 3) 파일 목록과 dpkg 상태의 버전도 pa18에 맞춘다(다음 비교에서 다시 나오지 않게)
  "${PA18_SSH[@]}" "$PA18_HOST" "dpkg -L $p" > "${lst:-$SYSROOT/var/lib/dpkg/info/$p.list}"
  v=$(awk -v p="$p" '$1==p{print $3}' "$tmp/diff.txt")
  python3 -I - "$SYSROOT/var/lib/dpkg/status" "$p" "$v" <<'EOF'
import sys
path, pkg, ver = sys.argv[1:]
blocks = open(path).read().split('\n\n')
for i, b in enumerate(blocks):
    if b.startswith(f'Package: {pkg}\n'):
        blocks[i] = '\n'.join(f'Version: {ver}' if l.startswith('Version: ') else l for l in b.split('\n'))
open(path, 'w').write('\n\n'.join(blocks))
EOF
  echo "  $p → $v"
done
python3 "$HERE/fix_sysroot_links.py" "$SYSROOT"
# 크로스 빌드 build/ 폴더는 이전 헤더로 만든 것이다. 받은 파일의 시각이 더 옛날이라 make가 다시 컴파일하지 않으니 지운다.
for p in $PKGS; do case " ${PA18_MSG_PKGS:-factrio_interfaces explore_lite_msgs} " in *" $p "*) ;; *) rm -rf "$CROSS_WS/build/$p" ;; esac; done
echo "== QEMU 확인용 이미지 갱신(이전 이미지는 ${SYSROOT_IMAGE}-before-match 태그로 남긴다)"
docker image inspect "${SYSROOT_IMAGE}-before-match" >/dev/null 2>&1 || docker tag "$SYSROOT_IMAGE" "${SYSROOT_IMAGE}-before-match"
tar -C "$SYSROOT" -c . | docker import --platform linux/arm64 - "$SYSROOT_IMAGE" > /dev/null
echo "끝. 다음: cross_build.sh(메시지 패키지 빼고 다시 빌드) → qemu_check.sh → deploy.sh"
