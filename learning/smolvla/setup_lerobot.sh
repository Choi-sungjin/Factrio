#!/usr/bin/env bash
# LeRobot(SmolVLA)용 별도 가상환경. Isaac 환경은 건드리지 않는다.
# PyTorch·torchvision·CUDA 라이브러리는 새로 받지 않고 Isaac 환경(torch 2.11+cu128) 것을 .pth로 빌려 쓴다.
set -euo pipefail
V="$HOME/waffle_mpx/.venv-lerobot"
ISAAC_SITE="$HOME/pa-course/IsaacLab-6.1/.venv/lib/python3.12/site-packages"
OUT="$HOME/waffle_mpx/learning_runs/trash-compare/setup"
mkdir -p "$OUT"
[ -d "$V" ] || uv venv "$V" --python 3.12 -q

# 1) 설치 예정 목록에서 torch 계열만 뺀다.
uv pip install --python "$V/bin/python" --dry-run "lerobot[smolvla]" 2>&1 \
  | sed -n 's/^ + //p' > "$OUT/lerobot_full.txt"
grep -v -E '^(torch|torchvision|torchaudio|triton|nvidia-)' "$OUT/lerobot_full.txt" > "$OUT/lerobot_nodeps.txt"
echo "전체 $(wc -l < "$OUT/lerobot_full.txt")개 중 설치 $(wc -l < "$OUT/lerobot_nodeps.txt")개 (torch 계열 제외)"

# 2) 의존성 해석 없이 정확한 버전으로 설치.
uv pip install --python "$V/bin/python" --no-deps -r "$OUT/lerobot_nodeps.txt"

# 3) Isaac 환경의 torch를 뒤쪽 경로로 붙인다(새 환경 패키지가 먼저 잡힘).
SITE="$("$V/bin/python" -c 'import site;print(site.getsitepackages()[0])')"
echo "$ISAAC_SITE" > "$SITE/zz_isaac_torch.pth"

# 4) 확인
"$V/bin/python" - <<'PY'
import torch, transformers, lerobot
print("torch", torch.__version__, torch.__file__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__, "lerobot", lerobot.__version__)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401
print("SmolVLAPolicy import OK")
PY

# 5) smolvla_base 가중치 내려받기
"$V/bin/hf" download lerobot/smolvla_base --quiet && echo "smolvla_base 다운로드 완료"
du -sh "$V" ~/.cache/huggingface/hub/models--lerobot--smolvla_base 2>/dev/null || true
df -h ~ | tail -1
