#!/usr/bin/env bash
# 새 PC 미션 환경 점검·설치. 여러 번 돌려도 된다(이미 된 단계는 건너뜀).
#   1) 시스템 패키지  2) Isaac Sim 6.1 파이썬  3) LeRobot 가상환경(Qwen·VLA 작업 프로세스)
#   4) 로봇 USD  5) 모델(어댑터·기본 모델)  6) 요약
# 사용: bash mission/setup_pc.sh            (필요하면 sudo apt 명령을 안내만 하고 멈춘다)
#       SETUP_APT=1 bash mission/setup_pc.sh  (sudo apt install까지 실행)
set -uo pipefail
. "$(dirname "$0")/env.sh"
ok() { printf '  [OK] %s\n' "$*"; }
no() { printf '  [필요] %s\n' "$*"; NEED=1; }
NEED=0
mkdir -p "$MISSION_HOME/models" "$RUNS"

echo "1) 시스템 패키지"
PKGS="python3-opencv fonts-noto-cjk ffmpeg git uv"
MISS=$(for p in python3-opencv fonts-noto-cjk ffmpeg git; do dpkg -s $p >/dev/null 2>&1 || echo $p; done)
command -v uv >/dev/null || MISS="$MISS uv(pip로 설치: pipx install uv 또는 curl -LsSf https://astral.sh/uv/install.sh | sh)"
if [ -z "$MISS" ]; then ok "$PKGS"
elif [ "${SETUP_APT:-0}" = 1 ]; then sudo apt-get install -y python3-opencv fonts-noto-cjk ffmpeg git && ok "apt 설치"
else no "설치: sudo apt install python3-opencv fonts-noto-cjk ffmpeg git   (빠짐: $MISS)"; fi
. /etc/os-release 2>/dev/null; [ "${VERSION_ID:-}" = 24.04 ] && ok "Ubuntu 24.04" || echo "  [주의] Ubuntu ${VERSION_ID:-?}: AprilTag 읽기는 시스템 python3-opencv(파이썬 3.12용)를 쓴다. 24.04가 아니면 Isaac 가상환경에 opencv-contrib-python-headless를 넣을 것"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/  GPU: /' || no "NVIDIA 드라이버(nvidia-smi)"

echo "2) Isaac Sim 6.1 파이썬: $ISAAC_PY"
if [ -x "$ISAAC_PY" ] && "$ISAAC_PY" -c "import isaacsim" 2>/dev/null; then
  ok "$("$ISAAC_PY" -c 'import importlib.metadata as m; print("isaacsim", m.version("isaacsim"), "/ torch", m.version("torch"))' 2>/dev/null)"
  PYTHONPATH=/usr/lib/python3/dist-packages "$ISAAC_PY" -c "import cv2; assert hasattr(cv2, 'aruco')" 2>/dev/null \
    && ok "OpenCV(aruco) 읽힘" || no "Isaac 파이썬에서 cv2.aruco가 안 읽힘(python3-opencv 또는 opencv-contrib-python-headless)"
else
  no "Isaac Sim 6.1 + Isaac Lab 가상환경이 없음. mission/README.md의 'Isaac Sim 설치' 절대로 설치하고 ISAAC_PY를 ~/.factrio_mission.env에 적을 것"
fi

echo "3) LeRobot 가상환경: $LEROBOT_PY"
if [ ! -x "$LEROBOT_PY" ] && [ -x "$ISAAC_PY" ] && command -v uv >/dev/null; then
  V=$(dirname "$(dirname "$LEROBOT_PY")")
  ISITE=$("$ISAAC_PY" -c 'import site; print(site.getsitepackages()[0])')
  uv venv "$V" --python 3.12 -q
  # torch·CUDA 라이브러리는 Isaac 환경 것을 빌려 쓴다(같은 torch 2.11+cu128, 수 GB 절약)
  uv pip install --python "$V/bin/python" --dry-run "lerobot[smolvla,dataset,training,peft]==0.7.0" "peft==0.22.0" "transformers==5.22.2" 2>&1 \
    | sed -n 's/^ + //p' | grep -v -E '^(torch|torchvision|torchaudio|triton|nvidia-)' > "$V/requirements_notorch.txt"
  uv pip install --python "$V/bin/python" --no-deps -r "$V/requirements_notorch.txt"
  echo "$ISITE" > "$("$V/bin/python" -c 'import site; print(site.getsitepackages()[0])')/zz_isaac_torch.pth"
fi
if [ -x "$LEROBOT_PY" ] && "$LEROBOT_PY" -c "import torch, transformers, peft, lerobot, datasets; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy" 2>/dev/null; then
  ok "$("$LEROBOT_PY" -c 'import torch, transformers, peft, lerobot; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "/ transformers", transformers.__version__, "/ peft", peft.__version__, "/ lerobot", lerobot.__version__)')"
else no "LeRobot 가상환경(uv와 Isaac 파이썬이 있으면 이 스크립트가 만듦)"; fi

echo "4) 로봇 USD: $ROBOT_DIR"
if [ -s "$ROBOT_DIR/waffle.usda" ] && [ -s "$ROBOT_DIR/factrio.urdf" ]; then ok "$(cat "$ROBOT_DIR/SOURCE.txt" 2>/dev/null)"
elif [ -x "$ISAAC_PY" ]; then bash "$MISSION_REPO/mission/build_robot.sh" && ok "만듦" || no "로봇 USD 만들기 실패"
else no "Isaac 파이썬이 있어야 만들 수 있음"; fi

echo "5) 모델"
for d in "$BRAIN_CKPT" "$PLANNER"; do
  [ -f "$d/adapter_config.json" ] && ok "$d" || no "어댑터 없음: $d  (예전 PC에서 mission/pack_models.sh → 여기서 mission/fetch_models.sh 묶음.tar)"
done
QB=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/* 2>/dev/null | head -1)
[ -n "$QB" ] && ok "Qwen2.5-1.5B-Instruct 기본 모델" || no "Qwen2.5-1.5B-Instruct 기본 모델: HF_HUB_OFFLINE=0 $(dirname "$LEROBOT_PY")/hf download Qwen/Qwen2.5-1.5B-Instruct (또는 묶음에 포함)"

echo "6) 요약"
if [ $NEED = 0 ]; then
  echo "  준비 끝. 다음: source mission/env.sh && bash sim/arena_chat/go.sh 분리수거해줘   /   python3 mission/eval_mission.py --seeds 1-5"
else
  echo "  [필요] 항목을 처리하고 다시 돌리세요."
fi
