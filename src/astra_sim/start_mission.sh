#!/usr/bin/env bash
set -eo pipefail

RUN=0
MEASURE=1
HEADLESS=0
SEED=""
ID=""
ID_SET=0
RUN_TIMEOUT=600

usage() {
  echo "usage: $0 [--legacy-run] [--no-measure] [--id ID] [--timeout SEC]"
  echo "  (no mode flag)  normal Astra visual mode: mission:=true legacy_sort:=false, waits for /visual_step,"
  echo "                  then give Astra the mission from the Mac with astra_console/start_astra_sim.sh"
  echo "  --legacy-run    scripted legacy sort: mission:=true legacy_sort:=true, waits for /sort_mission/run,"
  echo "                  then runs experiments/run_sort.py"
  echo "  --run           same as --legacy-run (kept for backwards compatibility)"
  echo "  --no-measure    do not record physics.jsonl"
  echo "  --id ID         run directory name under results/sort-mission"
  echo "  --timeout SEC   legacy run timeout (default 600, --legacy-run only)"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --legacy-run|--run)
      RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --no-measure)
      MEASURE=0
      shift
      ;;
    --headless)
      HEADLESS=1
      shift
      ;;
    --seed)
      [ "$#" -ge 2 ] || { echo "missing value for --seed" >&2; exit 2; }
      SEED="$2"
      shift 2
      ;;
    --id)
      [ "$#" -ge 2 ] || { echo "missing value for --id" >&2; exit 2; }
      ID="$2"
      ID_SET=1
      shift 2
      ;;
    --timeout)
      [ "$#" -ge 2 ] || { echo "missing value for --timeout" >&2; exit 2; }
      RUN_TIMEOUT="$2"
      shift 2
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$RUN" -eq 1 ]; then
  LEGACY_SORT=true
else
  LEGACY_SORT=false
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [ "$ID_SET" -eq 0 ]; then
  ID="${ASTRA_RUN_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
fi
if ! (LC_ALL=C; [[ "$ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]); then
  echo "invalid id: $ID" >&2
  exit 2
fi
if ! (LC_ALL=C; [[ "$RUN_TIMEOUT" =~ ^[1-9][0-9]*$ ]]); then
  echo "invalid timeout: $RUN_TIMEOUT" >&2
  exit 2
fi

mkdir -p "$ROOT/results/sort-mission"
OUT="$ROOT/results/sort-mission/$ID"
if ! mkdir "$OUT" 2>/dev/null; then
  echo "run dir already exists: $OUT" >&2
  exit 1
fi

docker restart -t 2 astrav2-experiment >/dev/null
docker exec astrav2-experiment bash -c 'source /astra/install-exp/setup.bash && python3 -c "from ament_index_python.packages import get_package_share_directory as s
for p in (\"astra_bringup\",\"astra_camera\",\"astra_interfaces\",\"astra_manipulation\",\"astra_mission\",\"waffle_bringup\",\"waffle_description\",\"isaac_ros_cumotion\"): s(p)"'

ln -sfn "$ID" "$ROOT/results/sort-mission/latest"
systemctl --user stop astrav2-sim 2>/dev/null || true
systemctl --user reset-failed astrav2-sim 2>/dev/null || true

SIM_ARGS=(
  --user
  --unit=astrav2-sim
  --collect
  --property=TimeoutStopSec=12s
  --working-directory="$ROOT"
  --setenv=DISPLAY=:1
  --setenv=XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
  --setenv=ASTRA_ROS_DOMAIN_ID=82
  --setenv=ROS_LOCALHOST_ONLY=1
  --setenv=LD_LIBRARY_PATH="$ROOT/runtime/isaac-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  --setenv=PYTHONUNBUFFERED=1
)
if [ "$MEASURE" -eq 1 ]; then
  SIM_ARGS+=(--setenv=ASTRA_MEASURE="$OUT/physics.jsonl")
fi

RUN_PY_ARGS=()
if [ "$HEADLESS" -eq 1 ]; then
  RUN_PY_ARGS+=(--headless --renderer full)
fi
if [ -n "$SEED" ]; then
  RUN_PY_ARGS+=(--seed "$SEED")
fi
systemd-run "${SIM_ARGS[@]}" /bin/bash "$ROOT/src/astra_sim/run.sh" "${RUN_PY_ARGS[@]}" >/dev/null

INV_ID="$(systemctl --user show astrav2-sim -p InvocationID --value)"
PORT=""
for _ in $(seq 1 90); do
  if ! systemctl --user is-active -q astrav2-sim; then
    echo "astrav2-sim stopped before SIM READY" >&2
    journalctl --user _SYSTEMD_INVOCATION_ID="$INV_ID" -n 40 --no-pager >&2 || true
    exit 1
  fi
  if [ -c /tmp/astrav2-opencr ] \
    && journalctl --user _SYSTEMD_INVOCATION_ID="$INV_ID" -o cat --no-pager | grep -q 'SIM READY' \
    && { [ "$MEASURE" -eq 0 ] || { [ -s "$OUT/physics.jsonl" ] && grep -q '"type":"validation"' "$OUT/physics.jsonl"; }; }; then
    CAND="$(readlink -e /tmp/astrav2-opencr || true)"
    if [ -n "$CAND" ] && [ -c "$CAND" ]; then
      PORT="$CAND"
      break
    fi
  fi
  sleep 1
done

if [ -z "$PORT" ]; then
  echo "timed out waiting for Isaac SIM READY and OpenCR PTY" >&2
  journalctl --user _SYSTEMD_INVOCATION_ID="$INV_ID" -n 40 --no-pager >&2 || true
  exit 1
fi

ASTRA_TTY="/host-pts/${PORT##*/}"
docker exec -e ASTRA_TTY="$ASTRA_TTY" astrav2-experiment test -c "$ASTRA_TTY"

docker exec -d -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 -e ASTRA_TTY="$ASTRA_TTY" -e ASTRA_LEGACY_SORT="$LEGACY_SORT" -e ASTRA_RUN_ID="$ID" astrav2-experiment \
  bash -c 'source /astra/install-exp/setup.bash && NAV="$ASTRA_LEGACY_SORT"; exec ros2 launch astra_bringup astra.launch.py opencr_port:="$ASTRA_TTY" mission:=true legacy_sort:="$ASTRA_LEGACY_SORT" navigation:="$NAV" known_items:="$NAV" > "/astra/results/sort-mission/$ASTRA_RUN_ID/ros.log" 2>&1'

for n in $(seq 1 90); do
  if [ -f "$OUT/ros.log" ]; then
    if [ "$n" -eq 18 ] && ! grep -q 'createLaserObject' "$OUT/ros.log"; then
      (
        docker exec -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 astrav2-experiment bash -c \
          'source /astra/install-exp/setup.bash && for n in map_server items_map_server amcl; do s=$(timeout 4 ros2 lifecycle get /$n 2>/dev/null || true); if [[ $s = unconfigured* ]]; then timeout 5 ros2 lifecycle set /$n configure || true; fi; done; for n in map_server items_map_server amcl; do s=$(timeout 4 ros2 lifecycle get /$n 2>/dev/null || true); if [[ $s = inactive* ]]; then timeout 5 ros2 lifecycle set /$n activate || true; fi; done'
      ) >/dev/null 2>&1 &
    fi
    if [ "$n" -eq 20 ] && grep -q 'failed to send response to /cumotion_container/_container/load_node' "$OUT/ros.log" && ! grep -q 'Initializing IkSolverImpl' "$OUT/ros.log"; then
      docker exec -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 astrav2-experiment bash -c \
        'source /astra/install-exp/setup.bash && ros2 component load /cumotion_container isaac_ros_cumotion nvidia::isaac_ros::cumotion::CumotionPlanner --node-name cumotion_planner --no-daemon --spin-time 2 --timeout 8 -p urdf_file_path:=/tmp/astrav2/waffle_cumotion.urdf -p xrdf_file_path:=/astra/install-exp/astra_bringup/share/astra_bringup/config/waffle.xrdf -p read_esdf_world:=false' >/dev/null 2>&1 || true
    fi
    if [ "$n" -eq 22 ] && grep -q 'Could not contact service /controller_manager/load_controller' "$OUT/ros.log" && ! grep -q '7/7 joints' "$OUT/ros.log"; then
      (
        docker exec -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 astrav2-experiment bash -c \
          'source /astra/install-exp/setup.bash && python3 -c "import os,pathlib,signal,subprocess
for p in pathlib.Path(\"/proc\").glob(\"[0-9]*\"):
  try: a=[s.decode() for s in (p/\"cmdline\").read_bytes().split(chr(0).encode()) if s]
  except FileNotFoundError: continue
  if len(a)>=2 and a[1].endswith(\"/controller_manager/spawner\"):
    os.kill(int(p.name),signal.SIGTERM);subprocess.run(a,timeout=42);break"'
      ) >/dev/null 2>&1 &
    fi
    if [ "$n" -gt 16 ] && [ $((n % 8)) -eq 0 ] && grep -q 'Could not contact service /controller_manager/switch_controller' "$OUT/ros.log" && ! grep -q '7/7 joints' "$OUT/ros.log"; then
      docker exec -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 astrav2-experiment bash -c \
        'source /astra/install-exp/setup.bash && timeout 10 ros2 control switch_controllers --activate joint_state_broadcaster diff_drive_controller arm_controller gripper_controller profile_controller imu_broadcaster --strict' >/dev/null 2>&1 || true
    fi
    if grep -q 'IkSolverImpl initialized successfully' "$OUT/ros.log" \
      && grep -q '7/7 joints' "$OUT/ros.log" \
      && grep -q 'Receiving from rtsp://127.0.0.1:8554/d435/depth' "$OUT/ros.log" \
      && grep -q 'createLaserObject' "$OUT/ros.log"; then
      break
    fi
  fi
  sleep 1
done

docker exec -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 -e ASTRA_LEGACY_SORT="$LEGACY_SORT" -e ASTRA_SKIP_VISUAL_STEP="${ASTRA_SKIP_VISUAL_STEP:-0}" astrav2-experiment bash -c \
  'source /astra/install-exp/setup.bash && python3 - << "PY"
import os, sys, time, rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from astra_interfaces.srv import Inspect, SortArm
from controller_manager_msgs.srv import ListControllers
from lifecycle_msgs.srv import GetState, ChangeState
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformListener

LEGACY = os.environ.get("ASTRA_LEGACY_SORT") == "true"
VISUAL_STEP = "/visual_step"
CONTROLLERS = {
    "joint_state_broadcaster",
    "diff_drive_controller",
    "arm_controller",
    "gripper_controller",
    "profile_controller",
    "imu_broadcaster",
}
LIFECYCLE = (
    ("map_server", "items_map_server", "amcl", "controller_server", "planner_server",
     "behavior_server", "bt_navigator", "velocity_smoother", "collision_monitor")
    if LEGACY else ("map_server", "amcl")
)
ACTIONS = {
    "/arm_controller/follow_joint_trajectory",
    "/gripper_controller/follow_joint_trajectory",
    "/cumotion/move_group",
    "/grasp_server/grasp",
}
if LEGACY:
    ACTIONS.update({"/navigate_to_pose", "/sort_mission/run"})
CAMERAS = (
    "/camera/color/image_raw",
    "/camera/aligned_depth_to_color/image_raw",
    "/pi_camera/image_raw",
    "/pi_camera/depth/image_raw",
)

rclpy.init()
node = Node("mission_ready_check")
list_cli = node.create_client(ListControllers, "/controller_manager/list_controllers")
lc_cli = {n: (node.create_client(GetState, f"/{n}/get_state"), node.create_client(ChangeState, f"/{n}/change_state")) for n in LIFECYCLE}
inspect_cli = node.create_client(Inspect, "/sort_vision/inspect")
sort_arm_cli = node.create_client(SortArm, "/grasp_server/sort_arm")
sort_mission_act = None
if LEGACY:
    from astra_interfaces.action import SortMission
    sort_mission_act = ActionClient(node, SortMission, "/sort_mission/run")

qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
tf_buf = Buffer()
tf_listener = TransformListener(tf_buf, node)
last_odom = None
last_clock = None
cam_ts = {}

def on_odom(msg):
    global last_odom
    last_odom = time.monotonic()

def on_clock(msg):
    global last_clock
    if msg.clock.sec > 0 or msg.clock.nanosec > 0:
        last_clock = time.monotonic()

def make_cam_cb(topic):
    def cb(msg):
        if msg.width > 0 and msg.height > 0 and len(msg.data) > 0:
            cam_ts[topic] = time.monotonic()
    return cb

node.create_subscription(Odometry, "/odom", on_odom, qos)
node.create_subscription(Clock, "/clock", on_clock, qos)
for cam_topic in CAMERAS:
    node.create_subscription(Image, cam_topic, make_cam_cb(cam_topic), qos)

def call(cli, req, timeout=4.0):
    if not cli.service_is_ready() and not cli.wait_for_service(timeout_sec=0.05):
        return None
    fut = cli.call_async(req)
    end = time.monotonic() + timeout
    while not fut.done() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    return fut.result() if fut.done() else None

deadline = time.monotonic() + 75.0
missing_ctrl, missing_lc, missing_srv, missing_act = set(), set(), set(), set()
missing_tf, missing_odom, missing_clock, missing_cam = True, True, True, list(CAMERAS)
while time.monotonic() < deadline:
    res = call(list_cli, ListControllers.Request())
    active = {c.name for c in res.controller if c.state == "active"} if res else set()
    missing_ctrl = CONTROLLERS - active

    missing_lc = set()
    for name, (gcli, ccli) in lc_cli.items():
        st_res = call(gcli, GetState.Request(), timeout=2.0)
        st = st_res.current_state.id if st_res else 0
        if st in (1, 2):
            creq = ChangeState.Request()
            creq.transition.id = 1 if st == 1 else 3
            call(ccli, creq, timeout=6.0)
            st_res = call(gcli, GetState.Request(), timeout=2.0)
            st = st_res.current_state.id if st_res else 0
        if st != 3:
            missing_lc.add(name)

    missing_srv = {
        name
        for name, cli in (
            ("/sort_vision/inspect", inspect_cli),
            ("/grasp_server/sort_arm", sort_arm_cli),
        )
        if not cli.service_is_ready()
    }
    if not LEGACY and os.environ.get("ASTRA_SKIP_VISUAL_STEP") != "1":
        srvs = dict(node.get_service_names_and_types())
        if not any(t.endswith("/VisualStep") for t in srvs.get(VISUAL_STEP, ())):
            missing_srv.add(VISUAL_STEP)

    acts = {name for name, types in node.get_action_names_and_types() if types}
    missing_act = ACTIONS - acts
    if sort_mission_act is not None and not sort_mission_act.wait_for_server(timeout_sec=0.15):
        missing_act.add("/sort_mission/run")

    drain_end = min(deadline, time.monotonic() + 0.15)
    while time.monotonic() < drain_end:
        rclpy.spin_once(node, timeout_sec=0.02)

    now = time.monotonic()
    try:
        missing_tf = not tf_buf.can_transform("map", "base_footprint", Time())
    except Exception:
        missing_tf = True
    missing_odom = last_odom is None or (now - last_odom) > 2.0
    missing_clock = last_clock is None or (now - last_clock) > 2.0
    missing_cam = [t for t in CAMERAS if t not in cam_ts or (now - cam_ts[t]) > 5.0]

    if (
        not missing_ctrl
        and not missing_lc
        and not missing_srv
        and not missing_act
        and not missing_tf
        and not missing_odom
        and not missing_clock
        and not missing_cam
    ):
        if sort_mission_act is not None:
            sort_mission_act.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
        sys.exit(0)

print(
    f"not ready: controllers={sorted(missing_ctrl)} lifecycle={sorted(missing_lc)} "
    f"services={sorted(missing_srv)} actions={sorted(missing_act)} "
    f"tf_missing={missing_tf} odom_missing={missing_odom} clock_missing={missing_clock} "
    f"cameras_missing={missing_cam}",
    file=sys.stderr,
)
if sort_mission_act is not None:
    sort_mission_act.destroy()
node.destroy_node()
rclpy.try_shutdown()
sys.exit(1)
PY'

if [ "$RUN" -eq 1 ]; then
  echo "READY mode=legacy-run id=$ID dir=results/sort-mission/$ID"
  exec docker exec -e ROS_DOMAIN_ID=82 -e ROS_LOCALHOST_ONLY=1 -e ASTRA_RUN_ID="$ID" -e ASTRA_RUN_TIMEOUT="$RUN_TIMEOUT" astrav2-experiment bash -c \
    'source /astra/install-exp/setup.bash && exec python3 /astra/src/experiments/run_sort.py --out "/astra/results/sort-mission/$ASTRA_RUN_ID/events.jsonl" --timeout "$ASTRA_RUN_TIMEOUT"'
fi

echo "READY mode=visual id=$ID dir=results/sort-mission/$ID"
echo "Astra is waiting for a mission on /visual_step (ROS_DOMAIN_ID 82)."
echo "On the Mac, from the Astra checkout, give Astra the mission with:"
echo "  ./astra_console/start_astra_sim.sh --ros-domain-id 82"
