# 미션 환경 경로(새 PC 기본값). 쓰는 법: source mission/env.sh
# 이미 정한 환경 변수가 있으면 그 값을 그대로 둔다. 바꿀 것은 이 파일을 고치지 말고 ~/.factrio_mission.env에 적는다.
[ -f "$HOME/.factrio_mission.env" ] && . "$HOME/.factrio_mission.env"

export MISSION_REPO="${MISSION_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export MISSION_HOME="${MISSION_HOME:-$HOME/factrio_mission}"          # 저장소 밖 데이터(로봇 USD, 어댑터, 기록)

export ISAAC_PY="${ISAAC_PY:-$HOME/IsaacLab/.venv/bin/python}"        # Isaac Sim 6.1 + Isaac Lab 가상환경의 파이썬
export LEROBOT_PY="${LEROBOT_PY:-$MISSION_HOME/.venv-lerobot/bin/python}"   # transformers + peft + lerobot(Qwen·VLA 작업 프로세스)
export ROBOT_DIR="${ROBOT_DIR:-$MISSION_HOME/robot}"                  # factrio.urdf, waffle.usda (mission/build_robot.sh가 만듦)
export RUNS="${RUNS:-$MISSION_HOME/runs}"                             # 미션 기록(run.log, decisions.jsonl, summary.json, 영상)
export BRAIN_CKPT="${BRAIN_CKPT:-$MISSION_HOME/models/student-brain-v5/adapter}"      # Qwen 두뇌 v5 LoRA
export PLANNER="${PLANNER:-$MISSION_HOME/models/student-planner-arena/adapter}"      # Qwen 계획기 LoRA
export GO_REMOTE_HOST="${GO_REMOTE_HOST:-none}"                       # Qwen 작업자를 이 PC에서만(원격 GPU를 쓰려면 사용자@호스트)
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"                          # 실행 중에는 인터넷을 쓰지 않는다(모델은 미리 받아 둠)
mkdir -p "$RUNS" 2>/dev/null || true
