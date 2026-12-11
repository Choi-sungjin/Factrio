#!/usr/bin/env bash
# 미션에 쓰는 로봇(TurtleBot3 Waffle Pi + OpenMANIPULATOR-X, 손목 D435·차체 Pi 카메라)을 Isaac USD로 만든다.
# 지금 미션은 factrio_description을 커밋 1f5a7bf에서 xacro(use_sim:=true)로 바꾼 URDF를 쓴다.
# 새 PC에 ROS·xacro가 없어도 되게, 그 URDF를 mission/robot/factrio.urdf.in(메시 경로만 @DESC@)으로 넣어 두고
# 메시는 같은 커밋에서 git archive로 꺼낸다. → $ROBOT_DIR/{factrio_description/, factrio.urdf, waffle.usda, converted/}
set -euo pipefail
. "$(dirname "$0")/env.sh"
REV=${ROBOT_REV:-1f5a7bf}
mkdir -p "$ROBOT_DIR"
cd "$MISSION_REPO"
if ! git cat-file -e "$REV^{commit}" 2>/dev/null; then
  echo "커밋 $REV가 없습니다. 전체 이력으로 받으세요: git fetch --unshallow (또는 git fetch origin develop)"; exit 1
fi
rm -rf "$ROBOT_DIR/factrio_description"
git archive "$REV" ros2_ws/src/factrio_description | tar -x -C "$ROBOT_DIR" --strip-components=2
sed "s|@DESC@|$ROBOT_DIR/factrio_description|g" mission/robot/factrio.urdf.in > "$ROBOT_DIR/factrio.urdf"
echo "URDF: $ROBOT_DIR/factrio.urdf (factrio_description @ $REV)"
echo "$REV ros2_ws/src/factrio_description, xacro use_sim:=true (mission/robot/factrio.urdf.in)" > "$ROBOT_DIR/SOURCE.txt"
OMNI_KIT_ACCEPT_EULA=YES "$ISAAC_PY" sim/arena_chat/make_p3_usd.py "$ROBOT_DIR/factrio.urdf" "$ROBOT_DIR" 2>&1 | grep -a "\[p3usd\]\|Error\|error" | head -20
test -s "$ROBOT_DIR/waffle.usda" && echo "USD: $ROBOT_DIR/waffle.usda ($(du -sh "$ROBOT_DIR/waffle.usda" | cut -f1))"
