#!/usr/bin/env bash
# pa18을 다시 켠 뒤, 브링업을 켜기 전에 한 번 실행한다(2026-12-08 전원 단자 사고 뒤).
#   1) 팔 속도 프로파일 400 -> 193 (설치본·소스 xacro)
#   2) 그리퍼 드라이버를 관절·그리퍼 한 패킷 쓰기 이전으로(.bak-20261208-onewrite) 되돌리고 다시 빌드
#   3) 차체 뒤로 넘기는 자세를 막는 미션 노드 배포(크로스 빌드 결과)
# 브링업·미션 노드는 켜지 않는다. 팔·바퀴도 움직이지 않는다.
# 사용: PA18_HOST=pa18@<주소> tools/pa18_cross/safe_restore.sh
set -euo pipefail
HOST="${PA18_HOST:-pa18@pa18.local}"
SSH=(ssh -o BatchMode=yes -o HostKeyAlias=pa18.local "$HOST")
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "[1/4] pa18 접속 확인: $HOST"
"${SSH[@]}" 'hostname; tmux ls 2>/dev/null || echo "tmux 세션 없음"'

echo "[2/4] 팔 속도 프로파일 -> 193"
"${SSH[@]}" 'for f in ~/Factrio/ros2_ws/src/factrio_description/urdf/turtlebot3_manipulation_system.ros2_control.xacro \
                     ~/Factrio/ros2_ws/install/factrio_description/share/factrio_description/urdf/turtlebot3_manipulation_system.ros2_control.xacro; do
  [ -f "$f" ] || continue
  sed -i "s|dxl_joints_profile_velocity\">[0-9]*<|dxl_joints_profile_velocity\">193<|; s|dxl_joints_profile_acceleration\">[0-9]*<|dxl_joints_profile_acceleration\">51<|" "$f"
  grep -n "dxl_joints_profile" "$f"
done'

echo "[3/4] 그리퍼 드라이버를 한 패킷 쓰기 이전으로 되돌리고 빌드"
"${SSH[@]}" 'set -e; cd ~/waffle_mpx/src/turtlebot3_manipulation_hardware
for f in src/opencr.cpp include/turtlebot3_manipulation_hardware/opencr.hpp src/turtlebot3_manipulation_system.cpp; do
  if [ -f "$f.bak-20261208-onewrite" ]; then cp "$f.bak-20261208-onewrite" "$f"; echo "되돌림 $f"; fi
done
grep -c set_arm_and_gripper src/turtlebot3_manipulation_system.cpp || true
cd ~/waffle_mpx && source ~/Factrio/scripts/ros_env.sh >/dev/null 2>&1
MAKEFLAGS=-j2 colcon build --packages-select turtlebot3_manipulation_hardware 2>&1 | grep -E "error|Finished|Summary"'

echo "[4/4] 미션 노드 배포(차체 뒤 자세 금지 포함)"
PA18_PKGS=factrio_brain_mission PA18_HOST="$HOST" "$HERE/deploy.sh"

echo "끝. 브링업은 켜지 않았다. 켜기 전에 전원 케이블이 팔 궤적 밖으로 묶였는지 확인한다."
