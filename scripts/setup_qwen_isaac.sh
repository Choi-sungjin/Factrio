#!/usr/bin/env bash
# 다른 PC에서 증류한 Qwen2.5-1.5B 계획기로 Isaac 분리수거 실험을 돌릴 준비.
#
# 전제
#   - Isaac Lab 6.1 가상환경(기본 ~/pa-course/IsaacLab-6.1/.venv, 다르면 ISAAC_PYTHON 지정)
#   - LeRobot 가상환경(기본 ~/waffle_mpx/.venv-lerobot): 없으면 learning/smolvla/setup_lerobot.sh 먼저
#   - gh 로그인(비공개 저장소 Release 내려받기), uv, unzip
#
# 하는 일
#   1) LeRobot 가상환경에 peft 0.22 설치(없을 때만, torch는 건드리지 않음)
#   2) 기반 모델 Qwen/Qwen2.5-1.5B-Instruct 내려받기(약 3.1 GB, 한 번만)
#   3) Release에서 학생 계획기 어댑터(planner-qwen-op1)와 Isaac 장면(isaac-scene-waffle-v1)을 받아 체크섬 확인 후 풀기
#   4) 계획기에 판단 한 번을 물어 동작 확인
#
# 사용: scripts/setup_qwen_isaac.sh   (받는 곳: FACTRIO_ASSETS, 기본 ~/factrio_assets)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
V=${LEROBOT_VENV:-$HOME/waffle_mpx/.venv-lerobot}
ASSETS=${FACTRIO_ASSETS:-$HOME/factrio_assets}
GH_REPO=Choi-sungjin/Factrio

# 1) LeRobot 가상환경과 peft
if [ ! -x "$V/bin/python" ]; then
  echo "LeRobot 가상환경이 없습니다: $V"
  echo "먼저 learning/smolvla/setup_lerobot.sh 를 실행하세요(다른 곳이면 LEROBOT_VENV 지정)."
  exit 1
fi
if ! "$V/bin/python" -c 'import peft' 2>/dev/null; then
  echo "[1/4] peft 0.22.0 설치(--no-deps)"
  uv pip install --python "$V/bin/python" --no-deps "peft==0.22.0"
else
  echo "[1/4] peft 있음: $("$V/bin/python" -c 'import peft;print(peft.__version__)')"
fi

# 2) 기반 모델
echo "[2/4] Qwen/Qwen2.5-1.5B-Instruct 내려받기(이미 있으면 건너뜀)"
HF_HUB_OFFLINE=0 "$V/bin/hf" download Qwen/Qwen2.5-1.5B-Instruct --quiet >/dev/null

# 3) 어댑터와 장면
mkdir -p "$ASSETS"
for TAG in planner-qwen-op1 isaac-scene-waffle-v1; do
  echo "[3/4] Release $TAG 받기 → $ASSETS/$TAG"
  mkdir -p "$ASSETS/$TAG"
  gh release download "$TAG" -R "$GH_REPO" -D "$ASSETS/$TAG" --clobber
  (cd "$ASSETS/$TAG" && sha256sum -c SHA256SUMS && unzip -oq ./*.zip -d "$ASSETS")
done
ADAPTER="$ASSETS/qwen2.5-1.5b-trash-planner-lora-op1/adapter"
SCENE="$ASSETS/isaac-scene-waffle/scene.usda"
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "어댑터 풀기 실패: $ADAPTER"; exit 1; }
[ -f "$SCENE" ] || { echo "장면 풀기 실패: $SCENE"; exit 1; }

# 4) 동작 확인: 계획기에 판단 한 번
echo "[4/4] 학생 계획기 판단 한 번"
LEROBOT_PY="$V/bin/python" python3 - "$REPO/learning/planner" "$ADAPTER" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import planner_layer as PL, qwen_planner
c = qwen_planner.Client(sys.argv[2])
scene = [dict(id=1, candidates=[dict(material='can', confidence=.55), dict(material='bottle', confidence=.42)],
              height_mm=67, width_mm=30, position_mm=[250, 24], slot='middle', shape='unclear',
              appearance='partly occluded, colours unclear', looked_closely=False)]
out = c(PL.planner_input('Sort the three kinds of trash', scene, []))
print(f"  {out['latency']:.2f}s", out['action'])
c.close()
PY

cat <<EOF

준비 끝.
  어댑터: $ADAPTER
  장면:   $SCENE
Isaac 실행 예(방 3개 × 1회차, 팔은 정답 좌표 IK 교사, 상위 판단은 Qwen):
  sim/trash_compare/run.sh qwen-teacher-try --controller teacher --planner qwen --planner-ckpt $ADAPTER --envs 3 --episodes 1 --seed 5000 --video
EOF
