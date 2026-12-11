#!/bin/bash
# pa18이 켜진 뒤 한 번: PC sysroot를 pa18 실물과 맞춘다.
#   1) OS·컴파일러·핵심 패키지 버전 비교
#   2) factrio_interfaces 메시지 정의 비교 + pa18에 설치된 install로 바꿔 끼우기(메시지 구조가 정확히 같아야 한다)
#   3) --full: 버전이 다를 때 /opt/ros/lyrical, /usr/include, /usr/lib/aarch64-linux-gnu 를 pa18에서 통째로 받는다(수 GB)
#   tools/pa18_cross/sync_from_pa18.sh [--full]
set -eo pipefail
source "$(dirname "$0")/env.sh"
full=0; [ "$1" = "--full" ] && full=1
"${PA18_SSH[@]}" "$PA18_HOST" true || { echo "pa18 접속 안 됨($PA18_HOST)"; exit 1; }
pk="ros-lyrical-rclcpp ros-lyrical-rcl ros-lyrical-rmw ros-lyrical-tf2-ros ros-lyrical-rmw-cyclonedds-cpp ros-lyrical-rosidl-typesupport-cpp libopencv-dev libsqlite3-dev nlohmann-json3-dev libc6 libstdc++6 g++-15"
q='. /etc/os-release; echo "os $VERSION_ID $VERSION_CODENAME $(uname -m)"; gcc --version | head -1 | sed "s/^/gcc /"; dpkg-query -W -f "\${Package} \${Version}\n" '"$pk"' 2>/dev/null | sort'
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"${PA18_SSH[@]}" "$PA18_HOST" "$q" > "$tmp/pa18.txt"
docker run --rm --platform linux/arm64 "$SYSROOT_IMAGE" bash -c "${q/uname -m/echo aarch64}" > "$tmp/sysroot.txt"
echo "== 버전 비교(왼쪽 sysroot, 오른쪽 pa18)"
if diff "$tmp/sysroot.txt" "$tmp/pa18.txt" > "$tmp/ver.diff"; then echo "  모두 같음"; else cat "$tmp/ver.diff"; echo "  → 다르면 --full로 받는 걸 권함"; fi

echo "== factrio_interfaces 메시지 정의(왼쪽 이 저장소, 오른쪽 pa18 ~/Factrio)"
mkdir -p "$tmp/if"
rsync -a -e "${PA18_SSH[*]}" "$PA18_HOST:Factrio/ros2_ws/src/factrio_interfaces/" "$tmp/if/" \
  --include='*/' --include='*.msg' --include='*.srv' --include='*.action' --exclude='*'
# 한글 로캘이면 diff가 "파일 ... 다릅니다"로 출력해 grep이 못 찾고 pipefail로 스크립트가 끝난다 → LC_ALL=C
if LC_ALL=C diff -r "$SRC/factrio_interfaces" "$tmp/if" -x CMakeLists.txt -x package.xml -q > "$tmp/if.diff" 2>&1; then echo "  같음"
else { grep -E "^(Files|Only)" "$tmp/if.diff" || cat "$tmp/if.diff"; } | sed 's#'"$SRC"'/##; s#'"$tmp"'/if#pa18#'
  echo "  → 다른 정의는 크로스 빌드 결과(이 저장소 정의)를 pa18 factrio_brain_ws에 함께 보내 덮어쓴다"; fi

echo "== pa18 factrio_interfaces install → sysroot"
rsync -a --delete -e "${PA18_SSH[*]}" "$PA18_HOST:Factrio/ros2_ws/install/factrio_interfaces/" \
  "$SYSROOT/home/pa18/Factrio/ros2_ws/install/factrio_interfaces/"
for f in setup.sh local_setup.sh _local_setup_util_sh.py; do
  rsync -a -e "${PA18_SSH[*]}" "$PA18_HOST:Factrio/ros2_ws/install/$f" "$SYSROOT/home/pa18/Factrio/ros2_ws/install/" 2>/dev/null || true
done

if [ $full = 1 ]; then
  echo "== --full: pa18 시스템 라이브러리·헤더·ROS 받기"
  for d in /opt/ros/lyrical /usr/include /usr/lib/aarch64-linux-gnu /usr/lib/gcc/aarch64-linux-gnu; do
    mkdir -p "$SYSROOT$d"
    rsync -a --delete -e "${PA18_SSH[*]}" "$PA18_HOST:$d/" "$SYSROOT$d/" || echo "  $d 일부 못 받음(권한) — 계속"
  done
  python3 "$HERE/fix_sysroot_links.py" "$SYSROOT"
  echo "== QEMU 확인용 이미지 갱신"
  tar -C "$SYSROOT" -c . | docker import --platform linux/arm64 - "$SYSROOT_IMAGE"
fi
echo "== ROS 패키지 전체 버전(위 비교는 핵심 패키지만 본다)"
"$HERE/match_ros_to_pa18.sh" | sed 's/^/  /'
echo "끝. 다르면 match_ros_to_pa18.sh --apply. 다음: cross_build.sh → qemu_check.sh → deploy.sh"
