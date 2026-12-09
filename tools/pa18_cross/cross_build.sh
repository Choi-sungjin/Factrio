#!/bin/bash
# PC에서 pa18(aarch64)용으로 미션·브리지 노드를 크로스 빌드한다. 결과: $CROSS_WS/install/<패키지>
#   tools/pa18_cross/cross_build.sh            # 두 패키지
#   PA18_PKGS=factrio_brain_mission tools/pa18_cross/cross_build.sh
set -eo pipefail
source "$(dirname "$0")/env.sh"
[ -d "$SYSROOT/opt/ros/lyrical" ] || { echo "sysroot 없음: $SYSROOT (build_sysroot.sh 먼저)"; exit 1; }
mkdir -p "$CROSS_WS"
mounts=(-v "$SYSROOT:/sysroot:ro" -v "$CROSS_WS:/home/pa18/factrio_brain_ws")
for p in $PKGS; do
  d=$(pkg_path "$p"); [ -n "$d" ] || { echo "$p 소스를 못 찾음"; exit 1; }
  mounts+=(-v "$d:/home/pa18/factrio_brain_ws/src/$p:ro")
done
t0=$(date +%s)
# 메시지 패키지는 rosidl 파이썬 생성기가 대상 NumPy 헤더를 요구해 순수 크로스 빌드가 안 된다 →
# arm64 sysroot 컨테이너(QEMU)에서 같은 작업 공간·같은 설치 경로로 먼저 빌드한다(작은 패키지라 수십 초)
MSG_PKGS="${PA18_MSG_PKGS:-factrio_interfaces explore_lite_msgs}"
msg_sel=""; rest=""
for p in $PKGS; do case " $MSG_PKGS " in *" $p "*) msg_sel="$msg_sel $p" ;; *) rest="$rest $p" ;; esac; done
if [ -n "$msg_sel" ]; then
  qm=(-v "$CROSS_WS:/home/pa18/factrio_brain_ws")
  for p in $msg_sel; do qm+=(-v "$(pkg_path "$p"):/home/pa18/factrio_brain_ws/src/$p:ro"); done
  docker run --rm --platform linux/arm64 --user "$(id -u):$(id -g)" -e HOME=/tmp "${qm[@]}" \
    -v "$SYSROOT/home/pa18/Factrio/ros2_ws/install:/home/pa18/Factrio/ros2_ws/install:ro" \
    -w /home/pa18/factrio_brain_ws "$SYSROOT_IMAGE" bash -c "
    set -e; source /opt/ros/lyrical/setup.sh
    for p in $msg_sel; do rm -rf build/\$p; done   # 크로스 툴체인이 박힌 CMake 캐시가 남아 있으면 깨진다
    colcon build --packages-select $msg_sel --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF" | grep -E "Finished|Failed" || true
  PKGS="$rest"
fi
# root로 띄워 sysroot /usr/include 아래 폴더 중 컨테이너에 없는 것을 링크한다(ament·nav2 CMake 설정에 /usr/include/<x> 절대
# 경로가 박혀 있다: opencv4, nlohmann, uuid ...). 끝나면 결과물 소유자를 호출한 사용자로 돌려놓는다.
docker run --rm -e HOME=/tmp "${mounts[@]}" -w /home/pa18/factrio_brain_ws "$CROSS_IMAGE" bash -c "
  set -e
  trap 'chown -R $(id -u):$(id -g) /home/pa18/factrio_brain_ws/build /home/pa18/factrio_brain_ws/install /home/pa18/factrio_brain_ws/log 2>/dev/null' EXIT
  for d in /sysroot/usr/include/*; do n=/usr/include/\$(basename \$d); [ -e \$n ] || ln -s \$d \$n; done
  source /opt/ros/lyrical/setup.sh
  source /home/pa18/Factrio/ros2_ws/install/setup.sh
  [ -f install/setup.sh ] && source install/setup.sh
  colcon build --packages-select $PKGS --parallel-workers \$(nproc) \
    --cmake-args -DCMAKE_TOOLCHAIN_FILE=/toolchain-aarch64.cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
  for p in $PKGS; do file -b install/\$p/lib/\$p/* | sed \"s/^/\$p: /\" | cut -c1-110; done
"
echo "크로스 빌드 $(( $(date +%s) - t0 )) s"
