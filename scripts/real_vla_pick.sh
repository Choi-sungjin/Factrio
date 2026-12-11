#!/usr/bin/env bash
# One-click standalone VLA + C++ ActionAdapter real-robot pick runner (single terminal!):
#   1) RPi hardware bringup over SSH (reuses existing `sbr` if already up, or starts it automatically)
#   2) Verifies Wi-Fi FastDDS (/joint_states, /rgbd/frame) & battery voltage
#   3) Moves arm to `look` observation pose + opens gripper (`0.0192 m`)
#   4) Launches SmolVLA GPU worker (`vla_infer_worker.py`) + C++ `vla_policy_node` (`ActionAdapter`)
#   5) Sends `/vla/instruction`, streams live `[ACCEPT]` / `[REJECT]` / `[HOLD]` / `[DONE]`,
#      then automatically publishes `/vla/stop` on completion (or Ctrl+C) and exits cleanly.
#
# Usage:
#   bash scripts/real_vla_pick.sh                          # default: "pick nearest trash"
#   bash scripts/real_vla_pick.sh "캔 집어"                # specific target ("페트병 집어", "종이팩 집어", ...)
#   ENABLE_BASE=false bash scripts/real_vla_pick.sh        # lock wheels, move arm & gripper only
#   DRY_RUN=true bash scripts/real_vla_pick.sh             # check ActionAdapter accept/reject without moving motors
#   ROBOT_SSH=jje5976@<로봇_IP> bash scripts/real_vla_pick.sh
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/log_style.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

INSTRUCTION="${1:-pick nearest trash}"
DRY_RUN="${DRY_RUN:-false}"
ENABLE_BASE="${ENABLE_BASE:-true}"
TIMEOUT_S="${TIMEOUT_S:-25}"
VLA_CHECKPOINT="${VLA_CHECKPOINT:-$ROOT/logs/checkpoints/smolvla_curobo_v7/best}"
VLA_DUMMY="${VLA_DUMMY:-false}"
SKIP_LOOK="${SKIP_LOOK:-}"
if [[ -z "$SKIP_LOOK" ]]; then
  case "${INSTRUCTION,,}" in
    *내려놔*|*내려놓*|*바닥에*|*넣어*|*수거함*|*통에*|*place*|*put*|*set\ *|*down*|*bin*|*floor*)
      SKIP_LOOK="1"
      ;;
    *)
      SKIP_LOOK="0"
      ;;
  esac
fi

# 1. Load ROS 2 + FastDDS Wi-Fi static-peer environment
set +u
source "$ROOT/scripts/ros_env.sh"
if [[ -f "$ROOT/scripts/shortcuts.bash" ]]; then
  source "$ROOT/scripts/shortcuts.bash"
  _factrio_setup_ros_env || true
fi
set -u

if pgrep -u "$UID" -f "rgbd_relay_node" >/dev/null 2>&1; then
  factrio_log 오류 SmolVLA "PC에서 RGB-D 중계 노드가 실행 중입니다. 먼저 종료하세요." >&2
  exit 1
fi
if pgrep -u "$UID" -f "vla_policy_node|vla_infer_worker[.]py" >/dev/null 2>&1; then
  factrio_log 진행 SmolVLA "기존 추론·명령 노드를 종료합니다"
  pkill -INT -u "$UID" -f "vla_policy_node|vla_infer_worker[.]py" 2>/dev/null || true
  sleep 2
fi

ros2 daemon stop >/dev/null 2>&1 || true
pkill -u "$UID" -f "ros2-daemon" >/dev/null 2>&1 || true
if command -v fastdds >/dev/null 2>&1; then
  fastdds shm clean >/dev/null 2>&1 || true
fi
rm -f /dev/shm/fastdds_* 2>/dev/null || true

# 2. Resolve RPi SSH target (saves ROBOT_SSH if provided, same as `sbr`)
CONF_FILE="${HOME}/.config/factrio/robot_ssh.conf"
TARGET="${ROBOT_SSH:-}"
if [[ -n "$TARGET" ]]; then
  [[ "$TARGET" == *@tb3jje ]] && TARGET="${TARGET}.local"
  mkdir -p "$(dirname "$CONF_FILE")"
  printf '%s\n' "$TARGET" > "$CONF_FILE"
elif [[ -f "$CONF_FILE" ]]; then
  TARGET="$(cat "$CONF_FILE")"
fi
TARGET="${TARGET:-jje5976@tb3jje.local}"
[[ "$TARGET" == *@tb3jje ]] && TARGET="${TARGET}.local"
HOST_ONLY="${TARGET#*@}"
RPI_IPV4="$(getent ahostsv4 "$HOST_ONLY" 2>/dev/null | awk '$1 ~ /^[0-9]+\./ {print $1; exit}' || true)"
if [[ -z "$RPI_IPV4" && "$HOST_ONLY" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  RPI_IPV4="$HOST_ONLY"
fi
if [[ -n "$RPI_IPV4" ]]; then
  export ROS_STATIC_PEERS="$RPI_IPV4"
fi
PC_PEER="$(ip -4 route get "${ROS_STATIC_PEERS:-10.2.170.1}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' || true)"
PC_PEER="${PC_PEER:-$(hostname -I | awk '{print $1}')}"

RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
RUN_ID="vla_real_${RUN_STAMP}"
LOG="$ROOT/logs/vla_real_runs/$RUN_STAMP"
mkdir -p "$LOG"

factrio_banner SmolVLA "실물 집기 실행 준비"
factrio_log 정보 SmolVLA "모델=$(basename "$VLA_CHECKPOINT") | 실행=$([ "$DRY_RUN" = true ] && echo 시험 || echo 실물) | 베이스=$ENABLE_BASE"
factrio_log 정보 SmolVLA "지시=$INSTRUCTION | 제한=${TIMEOUT_S}초 | 로그=$LOG"
factrio_log 정보 SmolVLA "중단하려면 Ctrl+C (중단 신호 전송 후 종료)"

set -m
GROUPS_=()
OWNED_RPI_BRINGUP=0

stop_all() {
  trap - EXIT INT TERM HUP
  echo ""
  factrio_log 주의 SmolVLA "중단 신호 전송 및 프로세스 종료 중"
  timeout 2 ros2 topic pub --once --no-daemon /vla/stop std_msgs/msg/String "{data: 'stop'}" >/dev/null 2>&1 || true
  for g in "${GROUPS_[@]}"; do kill -INT -- -"$g" 2>/dev/null || true; done
  if [[ "$OWNED_RPI_BRINGUP" == "1" && "${KEEP_RPI:-1}" != "1" ]]; then
    ssh -o ConnectTimeout=3 "$TARGET" \
      "pkill -INT -u \$UID -f 'ros2 launch (turtlebot3_manipulation_bringup|factrio_bringup) robot.launch.py' || true" \
      </dev/null >/dev/null 2>&1 || true
  fi
  sleep 2
  for g in "${GROUPS_[@]}"; do kill -TERM -- -"$g" 2>/dev/null || true; done
  sleep 1
  for g in "${GROUPS_[@]}"; do kill -KILL -- -"$g" 2>/dev/null || true; done
  factrio_log 완료 SmolVLA "종료 완료 | 로그=$LOG | 로봇 구동 노드는 유지"
}
trap stop_all EXIT INT TERM HUP

wait_for() {
  local t=0
  until grep -qE "$2" "$1" 2>/dev/null; do
    sleep 1; t=$((t + 1))
    if [[ $t -ge "$3" ]]; then
      factrio_log 오류 SmolVLA "준비 시간 초과 | 대상=$(basename "$1" .log)" >&2
      tail -20 "$1" >&2 || true
      exit 1
    fi
  done
}

# 3. Check / start RPi hardware bringup over SSH
if ! RPI_RUNNING="$(ssh -o ConnectTimeout=6 "$TARGET" \
  "pgrep -u \$UID -f 'ros2 launch (turtlebot3_manipulation_bringup|factrio_bringup) robot.launch.py' || true" </dev/null)"; then
  factrio_log 오류 로봇 "SSH 연결 실패: $TARGET | 로봇 전원과 네트워크를 확인하세요." >&2
  factrio_log 정보 로봇 "mDNS가 안 되면 ROBOT_SSH=jje5976@로봇_IP 환경 변수를 지정하세요." >&2
  exit 1
fi

if [[ -n "$RPI_RUNNING" && "${RESTART_RPI:-0}" != "1" ]]; then
  factrio_log 정보 로봇 "구동 노드 재사용 | PID=$(echo "$RPI_RUNNING" | tr '\n' ' ')"
else
  if [[ -n "$RPI_RUNNING" ]]; then
    factrio_log 진행 로봇 "기존 구동 노드 재시작"
    ssh -o ConnectTimeout=5 "$TARGET" \
      "pkill -INT -u \$UID -f 'ros2 launch (turtlebot3_manipulation_bringup|factrio_bringup) robot.launch.py' || true; sleep 4" \
      </dev/null
  fi
  factrio_log 진행 로봇 "하드웨어 구동 노드 시작"
  OWNED_RPI_BRINGUP=1
  ssh -o ServerAliveInterval=10 "$TARGET" \
    "ROS_DOMAIN_ID='$ROS_DOMAIN_ID' PC_PEER='$PC_PEER' bash -lc '
      set +u
      source \"\$HOME/waffle_mpx/src/tools/lyrical_env.bash\"
      source \"\$HOME/Factrio/ros2_ws/install/local_setup.bash\"
      set -u
      export ROS_DOMAIN_ID=\"$ROS_DOMAIN_ID\"
      export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
      export ROS_STATIC_PEERS=\"\${SSH_CLIENT%% *}\"
      [[ -n \"\${ROS_STATIC_PEERS}\" ]] || export ROS_STATIC_PEERS=\"$PC_PEER\"
      if [[ -f \"\$HOME/Factrio/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml\" ]]; then
        export FASTDDS_DEFAULT_PROFILES_FILE=\"\$HOME/Factrio/ros2_ws/src/factrio_bringup/config/fastdds_wifi.xml\"
      fi
      exec ros2 launch factrio_bringup robot.launch.py \
        mode:=hardware opencr_port:=/dev/ttyACM0 lidar_port:=/dev/ttyUSB0 \
        color_profile:=424,240,15 depth_profile:=424,240,15 sigterm_timeout:=30
    '" </dev/null > "$LOG/bringup.log" 2>&1 &
  GROUPS_+=($!)
  wait_for "$LOG/bringup.log" "Configured and activated .*diff_drive" 120
fi

# 4. Verify live topics & battery
factrio_log 진행 센서 "관절 상태·RGB-D 영상 수신 확인"
for tp_ty in /joint_states:sensor_msgs/msg/JointState /rgbd/frame:factrio_interfaces/msg/RgbdFrame; do
  tp="${tp_ty%%:*}"
  ok=0
  for _ in 1 2 3; do
    if timeout 12 ros2 topic echo --once --no-daemon "$tp" "${tp_ty#*:}" >/dev/null 2>&1; then ok=1; break; fi
    factrio_log 주의 센서 "$tp 수신 대기 중"
  done
  if [[ $ok != 1 ]]; then
    factrio_log 오류 센서 "$tp 수신 실패 | ROS 도메인=$ROS_DOMAIN_ID" >&2
    exit 1
  fi
done

BATT_V="$(timeout 10 ros2 topic echo --once --no-daemon --field values /battery_broadcaster/values control_msgs/msg/Float64Values 2>/dev/null | head -1 | \
  python3 -c "import re,sys; n=re.findall(r'[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?', sys.stdin.read().split('[',1)[-1]); print(f'{float(n[0]):.2f}' if n else '')" 2>/dev/null || true)"
if [[ -n "$BATT_V" ]]; then
  if python3 -c "import sys; sys.exit(0 if float('$BATT_V') < float('${BATTERY_MIN_V:-11.4}') else 1)"; then
    factrio_log 오류 배터리 "전압 ${BATT_V}V | 기준 ${BATTERY_MIN_V:-11.4}V 미만입니다. 충전 후 다시 실행하세요." >&2
    exit 1
  fi
  factrio_log 완료 센서 "토픽 수신 완료 | 배터리=${BATT_V}V"
else
  factrio_log 완료 센서 "토픽 수신 완료 | 배터리 전압은 미수신"
fi

# 5. Move arm to `look` observation pose + open gripper before VLA starts
if [[ "$SKIP_LOOK" != "1" && "$DRY_RUN" != "true" ]]; then
  factrio_log 진행 팔 "관측 자세로 이동"
  ros2 run factrio_manipulation arm_jog_node \
    --ros-args --params-file "$ROOT/ros2_ws/src/factrio_manipulation/config/jog.yaml" \
    -p preset:=look
  sleep 0.5
fi

# 6. Launch SmolVLA GPU worker + C++ vla_policy_node (`ActionAdapter`)
factrio_log 진행 SmolVLA "모델 추론기와 명령 검사기 시작"
bash "$ROOT/scripts/vla_policy.sh" \
  "checkpoint:=$VLA_CHECKPOINT" "dummy:=$VLA_DUMMY" "run_id:=$RUN_ID" \
  use_sim_time:=false env:=real "dry_run:=$DRY_RUN" "enable_base:=$ENABLE_BASE" \
  > "$LOG/vla.log" 2>&1 &
GROUPS_+=($!)
wait_for "$LOG/vla.log" "\[준비 완료\] SmolVLA 명령 검사기" 30
wait_for "$LOG/vla.log" "\[준비 완료\] SmolVLA \| 모델=" 90
factrio_log 완료 SmolVLA "모델 추론기와 명령 검사기 준비 완료"

# 7. Trigger `/vla/instruction`, stream live ActionAdapter results, and auto-stop on `/vla/done` or HOLD
python3 - "$INSTRUCTION" "$TIMEOUT_S" "$LOG/trace.jsonl" << 'PY'
import json
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from factrio_interfaces.msg import ActionCandidate, VlmDecision

instruction = sys.argv[1]
timeout_s = float(sys.argv[2])
trace_path = Path(sys.argv[3])

rclpy.init()
node = Node("vla_oneclick_driver")

inst_pub = node.create_publisher(String, "/vla/instruction", 10)
stop_pub = node.create_publisher(String, "/vla/stop", 10)

state = {
    "steps": 0,
    "accepted": 0,
    "rejected": 0,
    "hold_streak": 0,
    "done": False,
    "hold_triggered": False,
    "last_cls": "",
}
t0 = None
trace_fp = trace_path.open("w", encoding="utf-8")

def on_vlm(msg: VlmDecision):
    state["last_cls"] = f"HOLD({msg.hold_reason})" if msg.hold else msg.target_class

def on_cand(msg: ActionCandidate):
    if t0 is None:
        return
    dt = time.monotonic() - t0
    state["steps"] += 1
    raw = [round(float(x), 4) for x in msg.raw_output]
    cmd = [round(float(x), 4) for x in msg.command]
    trace_fp.write(json.dumps({
        "t_s": round(dt, 3),
        "step": state["steps"],
        "accepted": bool(msg.accepted),
        "sent": bool(msg.command_sent),
        "reject_reason": msg.reject_reason,
        "vlm": state["last_cls"],
        "raw": raw,
        "cmd": cmd,
    }, ensure_ascii=False) + "\n")
    trace_fp.flush()

    if msg.accepted:
        state["accepted"] += 1
        state["hold_streak"] = 0
        gate = raw[7] if len(raw) >= 8 else 0.0
        grip_mm = (cmd[6] if len(cmd) >= 7 else (cmd[4] if len(cmd) >= 5 else 0.0)) * 1000.0
        vx = cmd[0] if len(cmd) >= 7 else 0.0
        wz = cmd[1] if len(cmd) >= 7 else 0.0
        print(
            f"  [+{dt:5.2f}s #{state['steps']:03d}] ACCEPT (sent={msg.command_sent}) | "
            f"cls={state['last_cls'] or '-'} | vx={vx:+.3f} wz={wz:+.2f} | grip={grip_mm:+.1f}mm | gate={gate:+.2f}",
            flush=True,
        )
    else:
        state["rejected"] += 1
        print(
            f"  [+{dt:5.2f}s #{state['steps']:03d}] REJECT (sent=False) | reason='{msg.reject_reason}'",
            flush=True,
        )
        if "vla_hold_gate" in msg.reject_reason:
            state["hold_streak"] += 1
            if state["hold_streak"] >= 5:
                state["hold_triggered"] = True

def on_done(msg: String):
    if t0 is None:
        return
    dt = time.monotonic() - t0
    state["done"] = True
    print(f"\n  >>> [+{dt:5.2f}s] /vla/done 수신! 파지 완료 ('{msg.data}') <<<", flush=True)

node.create_subscription(VlmDecision, "/perception/vlm_decision", on_vlm, 10)
node.create_subscription(ActionCandidate, "/vla/action_candidate", on_cand, 20)
node.create_subscription(String, "/vla/done", on_done, 10)

t_wait = time.monotonic()
while inst_pub.get_subscription_count() < 2 and (time.monotonic() - t_wait) < 8.0:
    rclpy.spin_once(node, timeout_sec=0.1)

t0 = time.monotonic()
m = String()
m.data = instruction
inst_pub.publish(m)
print(f"\n[real_vla_pick] 지시 전송 완료: '{instruction}' (최대 {timeout_s:.0f}초 실행)\n", flush=True)

try:
    while (time.monotonic() - t0) < timeout_s:
        rclpy.spin_once(node, timeout_sec=0.05)
        if state["done"]:
            break
        if state["hold_triggered"]:
            print("\n  >>> [HOLD_STOP] 5스텝 연속 모호/부재(vla_hold_gate) 판정 -> 동작 차단 및 종료 <<<", flush=True)
            break
finally:
    sm = String()
    sm.data = "stop"
    stop_pub.publish(sm)
    for _ in range(5):
        rclpy.spin_once(node, timeout_sec=0.05)
    trace_fp.close()
    elapsed = time.monotonic() - t0
    outcome = "DONE" if state["done"] else ("HOLD" if state["hold_triggered"] else "TIMEOUT")
    print(
        f"\n[real_vla_pick] 결과={outcome} | 경과={elapsed:.2f}s | "
        f"총 {state['steps']}스텝 (통과 {state['accepted']}, 거부 {state['rejected']}) | 기록={trace_path}",
        flush=True,
    )
    node.destroy_node()
    rclpy.shutdown()
PY
