#!/bin/bash
# PC 디지털 트윈 한 번에 켜기/끄기. 실물 pa18과 같은 토픽을 ROS_DOMAIN_ID 43(localhost 전용)에서 낸다.
#   sim/pa18_twin/twin.sh up [Isaac 인자...]   예) up --item-pose fallen --seed 3 --pose 0.25,0.10,160
#   sim/pa18_twin/twin.sh mission [x86|arm64]   미션 노드만 다시 켜기(기본 x86, arm64는 크로스 빌드 결과를 QEMU로)
#   sim/pa18_twin/twin.sh down | status
#   sim/pa18_twin/twin.sh pick '<요청 JSON>' [제한 초]
#   sim/pa18_twin/twin.sh nav up explore|localize [지도]   Nav2·SLAM 스택(resolute 컨테이너, pa18과 같은 1.5.3)
#   sim/pa18_twin/twin.sh nav explore-localize               탐사 → 지도 저장 → localize로 다시 띄우기(사람 개입 없이)
#   sim/pa18_twin/twin.sh nav check <check_이름> [-p 이름:=값 ...]   factrio_navigation 검사 실행(결과 $LOG/checks.jsonl)
#   sim/pa18_twin/twin.sh nav down
#   미션 노드 주행 백엔드: NAV_BACKEND=nav2 twin.sh mission x86 (기본 astar). Nav2 스택이 켜져 있으면 바퀴 명령은 /cmd_vel_mission
# 구성: setsid 프로세스 그룹(로그·pid는 ~/.cache/factrio/twin) — isaac(경기장) · ctrl(robot_state_publisher·ros2_control) · relay(rgbd_relay_node)
#       · brain(PC 두뇌 서버, Qwen 지연 적재) · mission(brain_mission_node, dry_run:=false use_sim_time:=true)
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LOG="${TWIN_LOG:-$HOME/.cache/factrio/twin}"
mkdir -p "$LOG/rag" "$LOG/bags"
ENV="export ROS_DOMAIN_ID=43 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; source /opt/ros/lyrical/setup.bash"
WS="source $REPO/ros2_ws/install/setup.bash"
win() {   # 이름, 명령: 새 프로세스 그룹으로 띄우고 pid 기록
  setsid bash -c "$2" > "$LOG/$1.log" 2>&1 < /dev/null &
  echo $! > "$LOG/$1.pid"
}
stop() { if [ -f "$LOG/$1.pid" ]; then kill -TERM -- "-$(cat "$LOG/$1.pid")" 2>/dev/null || true; fi; rm -f "$LOG/$1.pid"; }   # 이미 없는 프로세스면 넘어간다(set -e)
alive() { [ -f "$LOG/$1.pid" ] && kill -0 "$(cat "$LOG/$1.pid")" 2>/dev/null; }
wait_for() { for _ in $(seq 1 "${3:-120}"); do grep -qE "$2" "$LOG/$1.log" 2>/dev/null && return 0; sleep 1; done; echo "$1: '$2' 안 나옴(로그 $LOG/$1.log)"; return 1; }

mission() {
  stop mission; docker rm -f twin-mission-arm64 >/dev/null 2>&1 || true; sleep 1
  local cmd_topic=/cmd_vel
  docker ps --format '{{.Names}}' | grep -qx twin-nav && cmd_topic=/cmd_vel_mission
  local args="dry_run:=false use_sim_time:=true brain_url:=http://127.0.0.1:47620 rag_dir:=$LOG/rag bag_dir:=$LOG/bags"
  args="$args nav_backend:=${NAV_BACKEND:-astar} cmd_vel_topic:=$cmd_topic"
  if [ "${1:-x86}" = arm64 ]; then
    source "$REPO/tools/pa18_cross/env.sh"
    win mission "docker run --rm --name twin-mission-arm64 --platform linux/arm64 --network host --ipc host -e ROS_DOMAIN_ID=43 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ${DDS_ARGS[*]} -e HOME=/tmp -v $SYSROOT/home/pa18/Factrio/ros2_ws/install:/home/pa18/Factrio/ros2_ws/install:ro -v $CROSS_WS/install:/home/pa18/factrio_brain_ws/install:ro -v $LOG:$LOG $SYSROOT_IMAGE bash -c \"source /opt/ros/lyrical/setup.sh; source /home/pa18/Factrio/ros2_ws/install/setup.sh; source /home/pa18/factrio_brain_ws/install/setup.sh; exec /home/pa18/factrio_brain_ws/install/factrio_brain_mission/lib/factrio_brain_mission/brain_mission_node --ros-args -p dry_run:=false -p use_sim_time:=true -p brain_url:=http://127.0.0.1:47620 -p rag_dir:=$LOG/rag -p bag_dir:=$LOG/bags -p nav_backend:=${NAV_BACKEND:-astar} -p cmd_vel_topic:=$cmd_topic\""
  else
    win mission "$ENV; $WS; ros2 launch factrio_brain_mission brain_mission.launch.xml $args"
  fi
  wait_for mission "brain_mission_node ready" 180
}


NAV_IMAGE="${PA18_NAV_IMAGE:-factrio/pa18-nav:26.04}"
NAV_WS="${PA18_NAV_WS:-$HOME/.cache/factrio/nav_ws}"
# 호스트 노드와 같은 Cyclone 설정(네트워크 장치 고정)을 컨테이너에도: 유선·Wi-Fi가 같이 켜지면 컨테이너가 다른 장치를 골라
# 호스트와 데이터가 안 오갔다(12-07: Nav2가 odom TF를 못 받음)
DDS_ARGS=()
if [ -n "${CYCLONEDDS_URI:-}" ] && [ -f "${CYCLONEDDS_URI#file://}" ]; then
  DDS_ARGS=(-e CYCLONEDDS_URI=file:///cyclonedds.xml -v "${CYCLONEDDS_URI#file://}:/cyclonedds.xml:ro")
fi
nav_run() {   # 이름, 명령 — Nav2 컨테이너 안에서(호스트 네트워크, 도메인 43)
  docker run -d --rm --name "$1" --network host --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e ROS_DOMAIN_ID=43 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp "${DDS_ARGS[@]}" \
    -v "$NAV_WS:/ws" -v "$LOG/maps:/maps" -v "$LOG:/twinlog" "$NAV_IMAGE" bash -c "source /ws/install/setup.bash && $2" >/dev/null
}
nav() {
  mkdir -p "$LOG/maps"
  case "${1:-}" in
    up)
      local mode="${2:-localize}" map="${3:-/maps/arena}" pose="${4:-}"
      docker rm -f twin-nav >/dev/null 2>&1 || true
      nav_run twin-nav "ros2 launch factrio_navigation bringup.launch.py mode:=$mode map:=$map ${pose:+start_pose:=$pose} use_sim_time:=true map_dir:=/maps map_name:=arena > /twinlog/nav_$mode.log 2>&1"
      for _ in $(seq 1 90); do grep -q "lifecycle_manager_navigation\]: .*Managed nodes are active" "$LOG/nav_$mode.log" 2>/dev/null && break; sleep 2; done
      grep -q "lifecycle_manager_navigation\]: .*Managed nodes are active" "$LOG/nav_$mode.log" && echo "Nav2 스택 켜짐($mode)" || { echo "Nav2 스택이 활성화되지 않음: $LOG/nav_$mode.log"; return 1; }
      ;;
    explore-localize)
      rm -f "$LOG/maps/arena_explore.json"
      nav up explore || return 1
      local t0=$(date +%s)
      until [ -f "$LOG/maps/arena_explore.json" ]; do
        sleep 5
        [ $(( $(date +%s) - t0 )) -gt "${EXPLORE_WALL_TIMEOUT:-3600}" ] && { echo "탐사가 끝나지 않음"; return 1; }
      done
      cat "$LOG/maps/arena_explore.json" | head -c 600; echo
      grep -q '"ok":true' "$LOG/maps/arena_explore.json" || { echo "지도 저장 실패"; return 1; }
      local pose
      pose=$(python3 -c "import json; p=json.load(open('$LOG/maps/arena_explore.json')).get('final_pose'); print(','.join(map(str, p)) if p else '')")
      echo "localize 시작 자세(탐사 끝): ${pose:-원점}"
      nav up localize /maps/arena "$pose"
      ;;
    explore-script)   # pa18용 스크립트(explore_then_localize.sh)를 그대로 돌려 본다. 지도 이름은 ${2:-arena_e2l}(기존 arena 지도는 건드리지 않음)
      local name="${2:-arena_e2l}"
      rm -f "$LOG/maps/${name}_explore.json"
      docker rm -f twin-nav >/dev/null 2>&1 || true
      rm -f "$LOG/nav_e2l.log"   # 지난 로그의 "활성화" 줄을 새 것으로 착각하지 않게(한 번 그랬다)
      nav_run twin-nav "ros2 run factrio_navigation explore_then_localize.sh /maps $name use_sim_time:=true > /twinlog/nav_e2l.log 2>&1"
      local t0=$(date +%s)
      until [ "$(grep -c 'lifecycle_manager_navigation\]: .*Managed nodes are active' "$LOG/nav_e2l.log" 2>/dev/null || true)" -ge 2 ] 2>/dev/null; do
        sleep 5
        grep -q "\[explore_then_localize\].*\(실패\|끝나지 않음\|먼저 끝남\)" "$LOG/nav_e2l.log" 2>/dev/null && { grep "\[explore_then_localize\]" "$LOG/nav_e2l.log"; return 1; }
        [ $(( $(date +%s) - t0 )) -gt "${EXPLORE_WALL_TIMEOUT:-3600}" ] && { echo "탐사→localize가 끝나지 않음"; return 1; }
      done
      grep "\[explore_then_localize\]" "$LOG/nav_e2l.log"
      head -c 600 "$LOG/maps/${name}_explore.json"; echo
      echo "Nav2 스택 켜짐(localize, 스크립트)"
      ;;
    check)
      shift
      local c="$1"; shift
      docker exec twin-nav bash -c "source /ws/install/setup.bash && ros2 run factrio_navigation $c --ros-args -p use_sim_time:=true -p out:=/twinlog/checks.jsonl $*"
      ;;
    restart)   # localize 스택을 다시 띄운다(설정을 바꾼 뒤·노드를 죽인 시험 뒤)
      # 시작 자세: $LOG/maps/map_world.json(지도↔월드, 지도를 경기장 벽에 맞춰 구함)이 있으면 /sim/ground_truth로,
      # 없으면 지금 map→base_footprint TF로. 노드를 죽인 뒤에는 TF가 틀릴 수 있어 앞쪽이 정확하다.
      local pose
      pose=$(docker exec twin-nav bash -c "source /ws/install/setup.bash && timeout 15 python3 - <<'PY'
import json, math, os, rclpy, tf2_ros
from rclpy.time import Time
from nav_msgs.msg import Odometry
rclpy.init(); n = rclpy.create_node('pose_probe', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
b = tf2_ros.Buffer(); tf2_ros.TransformListener(b, n); gt = []
n.create_subscription(Odometry, '/sim/ground_truth', lambda m: gt.append(m), 10)
mw = '/maps/map_world.json'
for _ in range(100):
    rclpy.spin_once(n, timeout_sec=0.1)
    if os.path.exists(mw) and gt:
        T = json.load(open(mw))['map_to_world']; g = gt[-1].pose.pose; q = g.orientation
        wy = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        dx, dy = g.position.x - T['tx'], g.position.y - T['ty']; c, s = math.cos(T['yaw']), math.sin(T['yaw'])
        print(f'{c*dx+s*dy:.3f},{-s*dx+c*dy:.3f},{math.remainder(wy-T[\"yaw\"], 2*math.pi):.3f}'); break
    if not os.path.exists(mw) and b.can_transform('map', 'base_footprint', Time()):
        t = b.lookup_transform('map', 'base_footprint', Time()).transform; q = t.rotation
        print(f'{t.translation.x:.3f},{t.translation.y:.3f},{math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)):.3f}'); break
PY" 2>/dev/null | tail -1)
      echo "다시 띄울 자세: ${pose:-모름(원점)}"
      nav up localize /maps/arena "$pose"
      ;;
    down) docker rm -f twin-nav >/dev/null 2>&1 || true; echo "Nav2 스택 끔" ;;
    *) echo "nav up|explore-localize|explore-script|check|restart|down"; return 1 ;;
  esac
}

case "${1:-status}" in
  up)
    shift
    alive isaac && { echo "이미 켜져 있음(twin.sh down 먼저)"; exit 1; }
    win isaac "$ENV; cd $REPO && sim/launch/run_isaac_arena.sh --headless --urdf $HOME/waffle_mpx/simulation/factrio_dev/factrio.urdf --robot-usd $HOME/waffle_mpx/simulation/factrio_dev/waffle.usda $*"
    wait_for isaac "bridge active" 400
    win ctrl "source $HOME/waffle_mpx/src/tools/lyrical_env.bash >/dev/null 2>&1; export ROS_DOMAIN_ID=43 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; ros2 launch $HERE/pa18_twin.launch.py"
    wait_for ctrl "Configured and activated|Velocity command timed out" 300
    win relay "$ENV; $WS; ros2 run factrio_perception rgbd_relay_node --ros-args -p use_sim_time:=true -p rate_hz:=5.0"
    if ! curl -s -m 2 http://127.0.0.1:47620/health >/dev/null; then
      win brain "cd $REPO && BRAIN_LAZY_QWEN=1 python3 learning/brain/brain_server.py --port 47620"
      wait_for brain "ready" 120
    fi
    mission x86
    grep -aE "\[props\]|start jitter" "$LOG/isaac.log" | cut -c1-260
    echo "트윈 켜짐. 로그: $LOG"
    ;;
  mission) mission "${2:-x86}" ;;
  nav) shift; nav "$@" ;;
  pick)
    eval "$ENV"; source "$REPO/ros2_ws/install/setup.bash"
    python3 "$REPO/ros2_ws/src/factrio_brain_mission/scripts/pick_test_drive.py" "$2" "${3:-1500}" "$LOG/pick_$(date +%H%M%S).json"
    ;;
  down)
    docker rm -f twin-mission-arm64 twin-nav >/dev/null 2>&1 || true
    for n in mission relay ctrl isaac brain; do stop $n; done
    sleep 2; pkill -f "[r]un_isaac_arena.py" 2>/dev/null || true
    echo "트윈 끔(두뇌 서버는 이 스크립트로 켰을 때만 꺼짐)"
    ;;
  viz)   # Foxglove 브리지: Foxglove 데스크톱에서 "Foxglove WebSocket" ws://localhost:8765 로 연다(도메인 43, 시뮬 시간)
    docker rm -f twin-viz >/dev/null 2>&1 || true
    nav_run twin-viz "ros2 run foxglove_bridge foxglove_bridge --ros-args -p port:=8765 -p use_sim_time:=true \
      -p send_buffer_limit:=50000000 > /twinlog/viz.log 2>&1"
    for _ in $(seq 1 30); do grep -q "Server listening on port" "$LOG/viz.log" 2>/dev/null && break; sleep 1; done
    grep -q "Server listening on port" "$LOG/viz.log" && echo "Foxglove 브리지 켜짐: ws://localhost:8765" || { echo "브리지 안 뜸: $LOG/viz.log"; exit 1; }
    ;;
  viz-down) docker rm -f twin-viz twin-rec >/dev/null 2>&1 || true; echo "Foxglove 브리지·기록 끔" ;;
  record)   # MCAP 기록 시작: twin.sh record <이름> (끄기는 twin.sh record-stop). Foxglove로 열어 다시 본다
    name="${2:-run_$(date +%H%M%S)}"
    mkdir -p "$LOG/mcap"
    docker rm -f twin-rec >/dev/null 2>&1 || true
    nav_run twin-rec "ros2 bag record -s mcap -o /twinlog/mcap/$name --topics /tf /tf_static /clock /scan /scan_filtered /map \
      /local_costmap/costmap /global_costmap/costmap /plan /local_plan /cmd_vel /cmd_vel_nav /cmd_vel_mux /cmd_vel_mission \
      /collision_monitor_state /odom /sim/ground_truth /joint_states /rosout /brain_mission/events /brain_mission/state /brain_mission/wrist/compressed \
      /local_costmap/published_footprint /collision_monitor/stop_polygon /collision_monitor/slowdown_polygon \
      /mission/dual_cam/image_raw /pi_camera/image_raw /camera/color/image_raw /throw_viz/markers /throw_viz/status /sim/items > /twinlog/rec.log 2>&1"
    echo "기록 중: $LOG/mcap/$name"
    ;;
  record-stop) docker kill -s INT twin-rec >/dev/null 2>&1; sleep 3; docker rm -f twin-rec >/dev/null 2>&1 || true; ls -1t "$LOG/mcap" | head -1 ;;
  status) for n in isaac ctrl relay brain mission; do alive $n && echo "$n: 실행 중" || echo "$n: 꺼짐"; done
    for c in twin-nav twin-viz twin-rec; do docker ps --format '{{.Names}}' | grep -qx $c && echo "$c: 실행 중"; done ;;
esac
