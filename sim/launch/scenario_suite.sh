#!/usr/bin/env bash
# Scenario suite: the full Isaac mission (isaac_mission.sh) once per scenario of docs/scenario-matrix.md, one after the
# other, each judged automatically:
#   END   the run left its result event (SUCCESS / FAIL ... partial / HOLD_STOP ...) -> collected, time, recoveries
#   HANG  no new mission event for HANG_MIN minutes of wall time (the "never stop half-way" check) -> stopped
#   TIMEOUT  no result within MAX_MIN minutes of wall time -> stopped
#   CLOCK_SLOW  mission_node refused the start (/clock < min_clock_rate): run again once after 30 s (CLOCK_RETRIES)
# Sim only (own ROS domain, localhost; nothing reaches a robot). Needs AC power (Isaac on battery ~0.12x).
#
#   sim/launch/scenario_suite.sh                 # every scenario below
#   sim/launch/scenario_suite.sh S02 S05 S09     # only these
#   BAG=1 sim/launch/scenario_suite.sh S01       # + bag per run and tools/run_recalc.py on it
# Env: HANG_MIN (10), MAX_MIN (120), CLOCK_RETRIES (1), MISSION_ARGS (extra mission_node params for every run).
# Output: logs/scenario_suite/<stamp>/summary.md (+ the per-run logs/isaac_runs/<stamp>/ it links).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
set +u   # ROS setup scripts read unset variables; tools/run_recalc.py needs rosbag2_py + factrio_interfaces
source /opt/ros/lyrical/setup.bash
source "$ROOT/ros2_ws/install/setup.bash"
set -u
CLOCK_RETRIES="${CLOCK_RETRIES:-1}"
HANG_MIN="${HANG_MIN:-10}"
MAX_MIN="${MAX_MIN:-120}"

# id | isaac args | what it checks (docs/scenario-matrix.md). Item xy = set frame mm, order can;PET;paper.
SCENARIOS=(
  "S01|--seed 7 --shuffle-bins|baseline: 3 items, shuffled bins"
  "S02|--seed 7 --shuffle-bins --item-xy 1000,1000,20;600,400,30;1640,1660,0|paper hidden behind the east divider (fixed scans miss it) -> exploration"
  "S03|--seed 7 --shuffle-bins --item-xy 1000,1000,20;190,1900,45;600,400,0|PET in the north-west corner beside the paper bin (scan gap)"
  "S04|--seed 7 --shuffle-bins --item-xy 1000,1000,20;600,400,30;90,1000,90|paper 5 cm from the west wall (known gap: wall margin 12 cm)"
  "S05|--seed 11 --shuffle-bins --bin-jitter-mm 60 --bin-yaw-jitter-deg 8|bins off their slots by up to 6 cm / 8 deg"
  "S06|--seed 12 --shuffle-bins --bin-jitter-mm 120 --bin-yaw-jitter-deg 12|bins off their slots by up to 12 cm / 12 deg"
  "S07|--seed 7 --shuffle-bins --obstacle bypass|static box in the middle corridor, detour possible"
  "S08|--seed 7 --shuffle-bins --obstacle blocking|box blocking the corridor to the bins"
  "S09|--seed 7 --shuffle-bins --obstacle dynamic --obstacle-period 15|box appearing / disappearing every 15 s"
  "S10|--vlm-case ambiguous --shuffle-bins|two identical cans side by side (HOLD, then re-observe)"
  "S11|--vlm-case absent --shuffle-bins|only 2 items for target_count 3 (must end, partial)"
  "S12|--seed 21 --shuffle-bins --item-pose fallen|every item lying (grasp orientation / re-approach)"
  "S13|--seed 22 --shuffle-bins --item-deform crushed|crushed items (low, odd footprints)"
  "S14|--seed 7 --shuffle-bins --item-xy 1000,1000,0;1080,1030,90;600,400,30|can and PET 8 cm apart (merge / duplicate / ambiguity)"
  "S15|--seed 31 --shuffle-bins --start-jitter|robot start pose jittered"
  "S16|--seed 7 --shuffle-bins --obstacle-xy 1390,1250,0|box between the start and the east bin: its tag unread at the start -> read later"
  "S17|--seed 7 --shuffle-bins --item-pose upright --item-xy 1000,1000,20;600,400,30;933,1800,0|paper pack standing 19 cm in front of the middle bin: hides its tag, on the bin route"
  "S18|--seed 7 --shuffle-bins --item-pose upright --item-xy 933,1870,0;600,400,30;1000,1000,20|can 11 cm in front of the middle bin (inside the bin exclusion circle: known gap)"
  "S19|--seed 7 --shuffle-bins --obstacle-xy 1441,1801,0|box inside the south bin bay (map 1.30, -0.17): that bin cannot be reached -> set-down on open floor, other items first, partial end, no STUCK"
)

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/logs/scenario_suite/$STAMP"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.md"
{
  echo "# Scenario suite $STAMP"
  echo
  echo "HANG_MIN=$HANG_MIN MAX_MIN=$MAX_MIN MISSION_ARGS='${MISSION_ARGS:-}' BAG=${BAG:-0}"
  echo
  echo "| id | verdict | result | collected | ROS s | recoveries | run log |"
  echo "|---|---|---|---|---|---|---|"
} > "$SUMMARY"

FINAL_RE='\] (SUCCESS|FAIL|HOLD_STOP): (search mission finished|run ended early|bin delivery failed|no graspable|mission loop finished|clock too slow)'
want=("$@")
CUR_PID=""
trap '[ -n "$CUR_PID" ] && kill -INT "$CUR_PID" 2>/dev/null; wait "$CUR_PID" 2>/dev/null; exit 130' INT TERM

for row in "${SCENARIOS[@]}"; do
  IFS='|' read -r id args what <<< "$row"
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " =~ " $id " ]]; then continue; fi
  for attempt in $(seq 0 "$CLOCK_RETRIES"); do
  again=""; [ "$attempt" -gt 0 ] && again=" (again, attempt $((attempt + 1)))"
  echo "[suite] $id: $what$again"
  echo "[suite]      isaac_mission.sh $args"
  # shellcheck disable=SC2086
  "$HERE/isaac_mission.sh" $args > "$OUT/$id.out" 2>&1 &
  CUR_PID=$!
  log=""
  for _ in $(seq 1 60); do
    log=$(grep -oE 'logs [^ ]+' "$OUT/$id.out" 2>/dev/null | head -1 | cut -d' ' -f2)
    [ -n "$log" ] && break
    sleep 2
  done
  verdict="TIMEOUT"; t0=$(date +%s); last_n=-1; last_t=$t0
  while kill -0 "$CUR_PID" 2>/dev/null; do
    sleep 10
    now=$(date +%s)
    if [ -n "$log" ] && grep -qE "$FINAL_RE" "$log/mission.log" 2>/dev/null; then verdict="END"; sleep 5; break; fi
    n=$(grep -c '\[Run ' "$log/mission.log" 2>/dev/null); n=${n:-0}
    if [ "$n" != "$last_n" ]; then last_n=$n; last_t=$now; fi
    if [ "$n" -gt 0 ] && [ $((now - last_t)) -ge $((HANG_MIN * 60)) ]; then verdict="HANG"; break; fi
    if [ $((now - t0)) -ge $((MAX_MIN * 60)) ]; then verdict="TIMEOUT"; break; fi
  done
  kill -0 "$CUR_PID" 2>/dev/null || { [ "$verdict" = TIMEOUT ] && verdict="STACK_EXIT"; }
  kill -INT "$CUR_PID" 2>/dev/null; wait "$CUR_PID" 2>/dev/null; CUR_PID=""

  ml="$log/mission.log"
  final=$(grep -E "$FINAL_RE" "$ml" 2>/dev/null | tail -1 | sed -E 's/.*\] (SUCCESS|FAIL|HOLD_STOP): /\1: /' | cut -c1-90)
  collected=$(grep -oE 'collected=[0-9]+/[0-9]+, unverified=[0-9]+' <<< "$(grep -E "$FINAL_RE" "$ml" 2>/dev/null | tail -1)")
  t_start=$(grep -m1 '\] START: ' "$ml" 2>/dev/null | grep -oE '^\[[A-Z]+\] \[[0-9]+' | grep -oE '[0-9]+$')
  t_end=$(grep -E "$FINAL_RE" "$ml" 2>/dev/null | tail -1 | grep -oE '^\[[A-Z]+\] \[[0-9]+' | grep -oE '[0-9]+$')
  dur=""; [ -n "$t_start" ] && [ -n "$t_end" ] && dur=$((t_end - t_start))
  grep -q 'clock too slow' <<< "$final" && verdict="CLOCK_SLOW"
  rec="stuck $(grep -c 'stuck suspected' "$ml" 2>/dev/null), STUCK $(grep -c 'HOLD_STOP: STUCK' "$ml" 2>/dev/null), retry pass $(grep -c 'retry pass [0-9]' "$ml" 2>/dev/null), bin forgotten $(grep -c 'forgotten' "$ml" 2>/dev/null), budget $(grep -c 'budget spent' "$ml" 2>/dev/null), dup $(grep -c 'duplicate suspect' "$ml" 2>/dev/null)"
  echo "| $id | $verdict | ${final:-none} | ${collected:-} | ${dur:-} | $rec | ${log#$ROOT/} |" >> "$SUMMARY"
  if [ "${BAG:-0}" = 1 ] && [ -d "$log/bag" ]; then
    python3 "$ROOT/tools/run_recalc.py" "$log/bag" > "$log/run_recalc.txt" 2>&1
    echo "[suite] $id recompute: $(tail -2 "$log/run_recalc.txt" | head -1)"
  fi
  echo "[suite] $id -> $verdict ${final:-}"
  sleep 10   # Isaac / DDS teardown before the next run
  [ "$verdict" = CLOCK_SLOW ] || break
  [ "$attempt" -lt "$CLOCK_RETRIES" ] && { echo "[suite] $id: /clock too slow at the start, again in 30 s"; sleep 30; }
  done
done
echo "[suite] summary: $SUMMARY"
cat "$SUMMARY"
