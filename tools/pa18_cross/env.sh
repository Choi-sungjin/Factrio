# pa18 크로스 빌드 공통 설정(다른 스크립트가 source 한다). 환경 변수로 바꿀 수 있다.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SRC="$REPO/ros2_ws/src"
PKGS="${PA18_PKGS:-factrio_interfaces factrio_brain_mission factrio_brain_bridge explore_lite_msgs explore_lite factrio_navigation factrio_base_controller factrio_bringup}"
# 패키지 이름 → 소스 경로(package.xml의 <name>으로 찾는다. explore는 third_party_m_explore 아래)
pkg_path() { grep -l "<name>$1</name>" "$SRC"/*/package.xml "$SRC"/*/*/package.xml 2>/dev/null | head -1 | xargs -r dirname; }
SYSROOT="${PA18_SYSROOT:-$HOME/.cache/factrio/pa18_sysroot}"     # arm64 루트 파일 시스템 사본(수 GB, 저장소 밖)
CROSS_WS="${PA18_CROSS_WS:-$HOME/.cache/factrio/pa18_brain_ws}"  # 컨테이너 안 /home/pa18/factrio_brain_ws
SYSROOT_IMAGE="${PA18_SYSROOT_IMAGE:-factrio/pa18-sysroot:26.04}"
CROSS_IMAGE="${PA18_CROSS_IMAGE:-factrio/pa18-cross:26.04}"
PA18_HOST="${PA18_HOST:-pa18@pa18.local}"   # IP는 DHCP로 바뀐다(12-05 .246 → 12-07 .225). mDNS가 늦으면 PA18_HOST=pa18@<IP>로 덮어쓴다
PA18_SSH=(ssh -o HostKeyAlias=pa18.local -o ConnectTimeout=10)
