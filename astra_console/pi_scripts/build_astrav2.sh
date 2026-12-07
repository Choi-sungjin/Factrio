#!/usr/bin/env bash
set -euo pipefail

die() { echo "[build_astrav2] ERROR: $*" >&2; exit 1; }
log() { echo "[build_astrav2] $*"; }
pkg_xml_field() { sed -n "s:.*<$2>[[:space:]]*\([^<]*[^<[:space:]]\)[[:space:]]*</$2>.*:\1:p" "$1/package.xml" | head -n1; }

[[ $# -eq 1 && "$1" != "-h" && "$1" != "--help" ]] || {
  echo "Usage: build_astrav2.sh <out> (env: ASTRA_SOURCE_ROOT, ASTRA_ARTIFACT_DIR, CMAKE_BUILD_PARALLEL_LEVEL=1)"
  [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && exit 0 || exit 2
}

ROS_DISTRO_EXPECTED="lyrical"
ROS_UNDERLAY="/opt/ros/${ROS_DISTRO_EXPECTED}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT_PATH="${SCRIPT_DIR}/${BASH_SOURCE[0]##*/}"
DEFAULT_SRC="$({ cd "${SCRIPT_DIR}/../.." 2>/dev/null && pwd -P; } || echo "${SCRIPT_DIR}")"
SRC_ROOT="${ASTRA_SOURCE_ROOT:-${DEFAULT_SRC}}"
[[ -d "${SRC_ROOT}" ]] || die "source root not found: ${SRC_ROOT}"
SRC_ROOT="$(cd "${SRC_ROOT}" && pwd -P)"
mkdir -p -- "$1"; OUT="$(cd "$1" && pwd -P)"

[[ "$(uname -s)" == "Linux" && "$(uname -m)" == "aarch64" ]] || die "Linux aarch64 required"
! command -v dpkg >/dev/null 2>&1 || [[ "$(dpkg --print-architecture)" == "arm64" ]] || die "dpkg arm64 required"
[[ -r /etc/os-release ]] && . /etc/os-release || die "/etc/os-release missing"
[[ "${ID:-}" == "ubuntu" && "${VERSION_ID:-}" == "26.04" ]] || die "Ubuntu 26.04 required (got ${PRETTY_NAME:-unknown})"
[[ -r "${ROS_UNDERLAY}/setup.bash" ]] || die "ROS 2 ${ROS_DISTRO_EXPECTED} not found at ${ROS_UNDERLAY}"
for t in colcon cmake python3 tar gzip sha256sum find sort xargs sed dpkg-query mktemp; do command -v "${t}" >/dev/null 2>&1 || die "missing tool: ${t}"; done
command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 || die "missing C++ compiler"

PACKAGES=(astra_interfaces astra_camera astra_mission astra_manipulation astra_bringup waffle_description waffle_hardware waffle_bringup pi_d435_bridge)
declare -A PKG_REL=(
  [astra_interfaces]="src/astra_interfaces" [astra_camera]="src/astra_camera" [astra_mission]="src/astra_mission"
  [astra_manipulation]="src/astra_manipulation" [astra_bringup]="src/astra_bringup"
  [waffle_description]="waffle-rmx52/ros2_ws/src/waffle_description" [waffle_hardware]="waffle-rmx52/ros2_ws/src/waffle_hardware"
  [waffle_bringup]="waffle-rmx52/ros2_ws/src/waffle_bringup" [pi_d435_bridge]="astra_console/pi_scripts/pi_d435_bridge"
)
EXTERNAL_REL=(waffle-rmx52/model/waffle.urdf waffle-rmx52/model/waffle.srdf waffle-rmx52/model/meshes sim/config/project3_arena_quad_layout.json sim/config/mission_props.json)
TOOL_REL=(src/experiments/visual_session.py src/experiments/bin_egress.py src/experiments/map_lookup.py src/experiments/visual_events.py)

BASE_PATHS=()
REL_HASH_INPUTS=("${EXTERNAL_REL[@]}" "${TOOL_REL[@]}")
for pkg in "${PACKAGES[@]}"; do
  rel="${PKG_REL[$pkg]}"
  dir="${SRC_ROOT}/${rel}"
  [[ -f "${dir}/package.xml" && ! -e "${dir}/COLCON_IGNORE" ]] || die "invalid package ${pkg}: ${dir}"
  [[ "$(pkg_xml_field "${dir}" name)" == "${pkg}" ]] || die "${dir}/package.xml name mismatch"
  case "${OUT}/" in "${dir}/"*) die "output dir inside package ${pkg}";; esac
  BASE_PATHS+=("${dir}")
  REL_HASH_INPUTS+=("${rel}")
done
SCRIPT_IN_SRC=false
if [[ -f "${SCRIPT_PATH}" && "${SCRIPT_PATH}" == "${SRC_ROOT}/"* ]]; then
  REL_HASH_INPUTS+=("${SCRIPT_PATH#"${SRC_ROOT}/"}")
  SCRIPT_IN_SRC=true
fi
for rel in "${EXTERNAL_REL[@]}" "${TOOL_REL[@]}"; do [[ -e "${SRC_ROOT}/${rel}" ]] || die "missing input: ${SRC_ROOT}/${rel}"; done
case "${OUT}/" in /opt/*|/usr/*|/etc/*|/|"${SRC_ROOT}/") die "invalid output dir ${OUT}";; esac
MARKER="${OUT}/.astrav2_build_out"
[[ -z "$(ls -A "${OUT}")" || -f "${MARKER}" ]] || die "${OUT} is non-empty and not owned by build_astrav2.sh"
touch -- "${MARKER}"

PARALLEL="${CMAKE_BUILD_PARALLEL_LEVEL:-1}"
[[ "${PARALLEL}" =~ ^[1-9][0-9]*$ ]] || die "invalid CMAKE_BUILD_PARALLEL_LEVEL: ${PARALLEL}"
export CMAKE_BUILD_PARALLEL_LEVEL="${PARALLEL}" MAKEFLAGS="-j${PARALLEL}"

set +u; source "${ROS_UNDERLAY}/setup.bash"; set -u
[[ "${ROS_DISTRO:-}" == "${ROS_DISTRO_EXPECTED}" ]] || die "unexpected ROS_DISTRO=${ROS_DISTRO:-}"

ARTIFACT_DIR="${ASTRA_ARTIFACT_DIR:-${OUT}/dist}"
mkdir -p -- "${ARTIFACT_DIR}"; ARTIFACT_DIR="$(cd "${ARTIFACT_DIR}" && pwd -P)"

log "building ${#PACKAGES[@]} packages (parallel=${PARALLEL}) into ${OUT}"
colcon --log-base "${OUT}/log" build \
  --base-paths "${BASE_PATHS[@]}" --packages-select "${PACKAGES[@]}" \
  --build-base "${OUT}/build" --install-base "${OUT}/install" \
  --merge-install --executor sequential --event-handlers console_cohesion+ \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=OFF

for pkg in "${PACKAGES[@]}"; do [[ -f "${OUT}/install/share/${pkg}/package.xml" && -f "${OUT}/install/share/ament_index/resource_index/packages/${pkg}" ]] || die "missing ${pkg} in install"; done
[[ -f "${OUT}/install/setup.bash" ]] || die "install/setup.bash missing"

GIT_REV="$(git -C "${SRC_ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unavailable)"
VERSION="$(pkg_xml_field "${SRC_ROOT}/${PKG_REL[astra_bringup]}" version)"
BUNDLE="astrav2-${VERSION}-ubuntu26.04-${ROS_DISTRO_EXPECTED}-arm64"
TARBALL="${BUNDLE}.tar.gz"
STAGE_TMP="$(mktemp -d)"
TAR_TMP="$(mktemp "${ARTIFACT_DIR}/.${TARBALL}.XXXXXX")"
SHA_TMP="$(mktemp "${ARTIFACT_DIR}/.${TARBALL}.sha256.XXXXXX")"
README_TMP="$(mktemp "${ARTIFACT_DIR}/.README.txt.XXXXXX")"
DEPS_TMP="$(mktemp "${ARTIFACT_DIR}/.DEPENDENCIES.txt.XXXXXX")"
BUILD_INFO_TMP="$(mktemp "${ARTIFACT_DIR}/.BUILD_INFO.txt.XXXXXX")"
trap 'rm -rf -- "${STAGE_TMP}" "${TAR_TMP}" "${SHA_TMP}" "${README_TMP}" "${DEPS_TMP}" "${BUILD_INFO_TMP}"' EXIT

BUNDLE_DIR="${STAGE_TMP}/${BUNDLE}"
mkdir -p -- "${BUNDLE_DIR}/tools"
cp -a -- "${OUT}/install" "${BUNDLE_DIR}/install"
for rel in "${TOOL_REL[@]}"; do cp -a -- "${SRC_ROOT}/${rel}" "${BUNDLE_DIR}/tools/"; done
(cd "${SRC_ROOT}" && find "${REL_HASH_INPUTS[@]}" -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 | LC_ALL=C sort -zu | xargs -0 -r sha256sum) > "${BUNDLE_DIR}/SOURCE_SHA256.txt"
if [[ "${SCRIPT_IN_SRC}" == "false" && -f "${SCRIPT_PATH}" ]]; then
  sha256sum -- "${SCRIPT_PATH}" >> "${BUNDLE_DIR}/SOURCE_SHA256.txt"
fi
BUILD_TIMESTAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
DEB_ARCH="$(dpkg --print-architecture 2>/dev/null || uname -m)"
CXX_BIN="$(command -v c++ 2>/dev/null || command -v g++ 2>/dev/null)"
CXX_VERSION="$("${CXX_BIN}" --version 2>/dev/null | sed -n '1p')"
{
  printf 'bundle=%s\n' "${BUNDLE}"
  printf 'version=%s\n' "${VERSION}"
  printf 'timestamp=%s\n' "${BUILD_TIMESTAMP}"
  printf 'git_revision=%s\n' "${GIT_REV}"
  printf 'debian_arch=%s\n' "${DEB_ARCH}"
  printf 'os=%s\n' "${PRETTY_NAME:-${ID:-unknown} ${VERSION_ID:-unknown}}"
  printf 'compiler=%s\n' "${CXX_VERSION:-unknown}"
  printf 'packages:\n'
  for pkg in "${PACKAGES[@]}"; do
    printf '  %s\t%s\n' "${pkg}" "$(pkg_xml_field "${SRC_ROOT}/${PKG_REL[$pkg]}" version)"
  done
} > "${BUNDLE_DIR}/BUILD_INFO.txt"

RUNTIME_APT_DEPS=(ros-lyrical-ros-base ros-lyrical-moveit ros-lyrical-navigation2 ros-lyrical-nav2-bringup ros-lyrical-ros2-control ros-lyrical-ros2-controllers ros-lyrical-dynamixel-sdk ros-lyrical-realsense2-camera ros-lyrical-librealsense2 ros-lyrical-camera-ros ros-lyrical-coin-d4-driver ros-lyrical-slam-toolbox ros-lyrical-robot-state-publisher ros-lyrical-joint-state-publisher ros-lyrical-xacro ros-lyrical-cv-bridge ros-lyrical-image-transport libgstrtspserver-1.0-0 gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav python3-opencv python3-numpy python3-pil)
MISSING_DEPS=()
: > "${BUNDLE_DIR}/runtime-deps.txt"
for dep in "${RUNTIME_APT_DEPS[@]}"; do
  if line="$(dpkg-query -W -f='${db:Status-Abbrev}\t${Version}\n' "${dep}" 2>/dev/null)" && [[ "${line%%$'\t'*}" == ii* ]]; then
    printf '%s\t%s\n' "${dep}" "${line#*$'\t'}" >> "${BUNDLE_DIR}/runtime-deps.txt"
  else
    printf '%s\tbuild-host missing\n' "${dep}" >> "${BUNDLE_DIR}/runtime-deps.txt"
    MISSING_DEPS+=("${dep}")
  fi
done

cat > "${BUNDLE_DIR}/README.txt" <<EOF
AstraV2 배포 번들 (${BUNDLE})
대상: Ubuntu 26.04 arm64 / ROS 2 ${ROS_DISTRO_EXPECTED} (${ROS_UNDERLAY})
1. 설치/실행: sha256sum -c ${TARBALL}.sha256 && mkdir -p ~/astrav2 && tar -xzf ${TARBALL} -C ~/astrav2
   source ${ROS_UNDERLAY}/setup.bash && source ~/astrav2/${BUNDLE}/install/setup.bash
   포함: install/, tools/(visual_session.py bin_egress.py map_lookup.py visual_events.py), SOURCE_SHA256.txt, runtime-deps.txt, BUILD_INFO.txt
2. 타겟 런타임 의존성 수동 설치(자동 설치 안 함; 매니페스트 전체 패키지 설치): sudo apt update && cut -f1 ~/astrav2/${BUNDLE}/runtime-deps.txt | xargs -r sudo apt install -y
3. 시뮬레이션 vs 실기: 시뮬레이션 런치(astra_bringup)는 /astra/sim_obstacle planning scene 전용이므로 실기 로봇에서 절대 실행 금지(never run sim bringup on real).
   실제 로봇 테스트 전 반드시 실기 하드웨어 시작 프로파일(physical hardware startup profile: Pi OpenCR/카메라, 오프보드 GPU cuMotion), physical clock(use_sim_time:=false)/physical domain(ROS_DOMAIN_ID), 검증된 정합 실측 depth(verified/registered real depth), 실측 카메라 TF(measured camera TF)를 구성해야 함.
4. 카메라: 공식 ros-lyrical-realsense2-camera (align_depth.enable:=true, 640x480x30) 사용, RGB 및 verified/registered real depth image_raw·camera_info를 DDS로 /astra/source/d435/{rgb,depth}/{image_raw,camera_info}로 리매핑(camera_info goes over DDS too)
   Pi V2 CSI는 camera_ros(camera_info DDS 전송 포함) + 캘리브레이션된 외부 depth 및 measured camera TF 필수; 레거시 pi_d435_bridge는 축소 RGB 전용
EOF

tar -C "${STAGE_TMP}" --sort=name --owner=0 --group=0 --numeric-owner -cf - "${BUNDLE}" | gzip -n -9 > "${TAR_TMP}"
chmod 0644 "${TAR_TMP}"
mv -f -- "${TAR_TMP}" "${ARTIFACT_DIR}/${TARBALL}"
(cd "${ARTIFACT_DIR}" && sha256sum -- "${TARBALL}") > "${SHA_TMP}"
chmod 0644 "${SHA_TMP}"
mv -f -- "${SHA_TMP}" "${ARTIFACT_DIR}/${TARBALL}.sha256"
cat -- "${BUNDLE_DIR}/README.txt" > "${README_TMP}"
chmod 0644 "${README_TMP}"
mv -f -- "${README_TMP}" "${ARTIFACT_DIR}/README.txt"
cat -- "${BUNDLE_DIR}/runtime-deps.txt" > "${DEPS_TMP}"
chmod 0644 "${DEPS_TMP}"
mv -f -- "${DEPS_TMP}" "${ARTIFACT_DIR}/DEPENDENCIES.txt"
cat -- "${BUNDLE_DIR}/BUILD_INFO.txt" > "${BUILD_INFO_TMP}"
chmod 0644 "${BUILD_INFO_TMP}"
mv -f -- "${BUILD_INFO_TMP}" "${ARTIFACT_DIR}/BUILD_INFO.txt"
log "archive: ${ARTIFACT_DIR}/${TARBALL} (sha256: $(cut -d' ' -f1 "${ARTIFACT_DIR}/${TARBALL}.sha256"))"
log "exposed: ${ARTIFACT_DIR}/README.txt ${ARTIFACT_DIR}/DEPENDENCIES.txt ${ARTIFACT_DIR}/BUILD_INFO.txt"
[[ ${#MISSING_DEPS[@]} -eq 0 ]] || log "build-host missing runtime deps (install manually with apt): sudo apt update && sudo apt install -y ${MISSING_DEPS[*]}"
