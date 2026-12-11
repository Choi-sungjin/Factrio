# factrio_navigation

pa18 주행 스택이다. 라이다로 벽, 로봇 자기 몸, 움직이는 장애물을 구분해 코스트맵에 반영하고 Nav2로 피하며 이동한다.
처음 보는 공간은 프런티어 탐사로 지도를 만들어 저장하고, 그 뒤에는 저장한 지도로 위치추정하며 미션을 돈다.

## 구조

```
/scan → scan_self_filter(laser_filters 상자 4개) → /scan_filtered
/scan_filtered → slam_toolbox(explore: online async 지도 만들기 / localize: 저장 지도 위치추정) → /map, map→odom
/map → explore_lite(explore 모드) → NavigateToPose
bt_navigator(전용 트리) → planner_server(Smac 2D, 글로벌 5 Hz: static(/map) + obstacle(/scan_filtered·가상 장애물) + inflation)
             → controller_server(MPPI, 로컬 3×3 m rolling: obstacle marking+clearing + inflation)
controller·behavior → cmd_vel_nav → velocity_smoother → cmd_vel_nav_smoothed ─┐
brain_mission_node 보정 주행 → cmd_vel_mission ───────────────────────────────┼→ twist_mux → cmd_vel_mux
텔레옵 → cmd_vel_teleop ──────────────────────────────────────────────────────┘
cmd_vel_mux → collision_monitor(Stop·Slowdown·Approach, /scan_filtered) → /cmd_vel → diff_drive_controller
```

모든 바퀴 명령은 TwistStamped다(diff_drive_controller가 TwistStamped만 받고, twist_mux는 `use_stamped: true`).
twist_mux 우선순위는 텔레옵 100 > 미션 50 > Nav2 10이고, 입력 시간 제한은 0.5 s다.

## 설계

| 결정 | 내용 |
|---|---|
| Nav2 → 미션 주행기 넘겨받기 | 미션 노드 `nav_backend:=nav2`에서 Nav2가 `nav2_stall_s`(15 s) 동안 목표 쪽으로 2 cm도 못 다가가거나 막힘·시간 초과로 끝나면, 목표까지 `nav2_handoff_m`(3 m) 안일 때 남은 구간을 미션 A* 주행기가 `cmd_vel_mission`으로 맡는다(`NAV_HANDOFF` 이벤트, 결과 `info.nav2_result`·`handoff_result`). 트윈에서 MPPI가 벽 두 개에서 0.32 m인 구석 목표 앞, 칸막이 끝이 0.33 m 앞인 출발점에서 제자리로 떨다 진척 검사·시간 초과로 끝났다 |
| MPPI 충돌 직전 기준 | CostCritic `near_collision_cost: 254`(실제 치명). 253(내접)이면 footprint 모서리가 벽에서 6 cm인 구석 목표 자체가 충돌 직전이 되어 0.18 m 앞에서 멈췄다(트윈, 세 번 중 두 번). 바꾼 뒤 같은 목표 97 s·0.150 m로 도착(한 번) |
| 경로 검사(행동 트리) | `behavior_trees/navigate_to_pose_factrio.xml` = Nav2 기본 트리에서 `ValidatePath` 한 줄만 바꾼 사본. SmacPlanner2D는 중심점으로 계획하는데 기본 검사는 footprint 전체라, 벽 옆 경로가 만들어지자마자 무효 → 매초 재계획 → MPPI가 제자리에서 떨다 "Failed to make progress"였다(목표 2개에 무효 380번). 중심 둘레 4 cm·앞 1.5 m만 검사해 "길 위에 새 장애물"만 본다. 몸 간격은 MPPI CostCritic(footprint)과 collision_monitor |
| 코스트맵 갱신 | 전역 5 Hz(지도 약 50×50칸). `is_path_valid`는 응답 전에 다음 갱신을 기다려서(`waitUntilCurrent`) 1 Hz면 BT 대기(`default_server_timeout: 200` ms)를 늘 넘겼다 |
| 낮은 집을 물체·쓰레기 | Nav2 코스트맵에는 넣지 않는다. 집기 대상은 장애물이 아니라 집을 대상이고 밀고 지나가도 된다. 미션 노드 A*만 어프로치 계획 때 대상 둘레를 피하고, 길이 없으면 그 둘레를 빼고 다시 계획해 밀고 지나간다(`push_low_objects`, `NAV_PUSH`). 수거함처럼 거리를 두는 목표는 고리가 다 막히면 바깥으로 0.10 m까지 넓힌다(`NAV_RING`). `publish_virtual_obstacles:=true`면 예전처럼 점구름을 낸다 |
| 자기 몸 | `config/self_filter.yaml`. 차체는 footprint(앞 모서리를 깎은 육각형) 안쪽 계단 상자 셋(`base_link`), 팔 상자는 `link1`·`link2`·`link3` 프레임 기준이라 TF를 따라 움직인다. 라이다 빔(0.132 m)에 실제로 걸리는 건 라이다 바로 뒤 link1·link2다. SLAM도 `/scan_filtered`를 쓴다 |
| footprint | 주행 중 팔은 **lk(스캔용 정면 보기) 자세**다. lk 팔은 차체 안(x −0.181~0.096, \|y\| 0.068)이라 차체 + 앞 카메라 브래킷 고정 다각형 하나를 쓴다. 미션 노드는 Nav2 이동 전에 팔이 lk인지 검사하고(`nav2_lk_tol_rad`, 기본 0.15), 아니면 거부한다 |
| 움직이는 장애물 | 로컬 코스트맵 obstacle 층의 marking + clearing(raytrace)으로 지나간 자리를 지운다. 글로벌 static 층에는 SLAM 지도만 들어간다. collision_monitor는 Nav2 아래 독립 안전층이다 |
| 정지 영역 | collision_monitor Stop은 footprint + 3 cm(미션 직진 구간 검사 여유와 같음)이고 **속도·방향형**(`velocity_polygon`)이다. Nav2 순항(vx > 0.085)이면 앞판 끝에서 0.25 m 앞까지(요구 d: 0.2 m 앞 물체에서 collision_monitor가 정지), 느린 전진(미션 정밀 주행은 `max_linear` 0.08이라 늘 여기)이면 앞쪽 절반 footprint + 3 cm, 후진이면 뒤쪽 절반 + 3 cm, 제자리 회전·정지면 footprint + 2 cm 전체를 본다. 회전 영역이 + 3 cm면 뒤 모서리 반경 0.30 m라, 벽 두 개에서 0.32 m인 집기 사전 자세에서 회전이 막혀 42° 틀어진 채 들어가다 구석에 끼었다(트윈). 고정 다각형이면 뒤 모서리에 벽이 붙은 채 앞으로 빠져나가는 명령까지 막혀 구석에서 영영 못 나왔다(트윈에서 확인). 자기 몸 차체 상자는 footprint 그대로라 정지 영역마다 바깥 띠(회전 2 cm, 앞·뒤 3 cm)에 든 점만 Stop을 건다. 상자를 footprint보다 크게 잡으면 정지 영역이 상자 안에 묻혀 Stop이 걸리지 않는다(QA에서 찾음) |
| 스캔 끊김 | collision_monitor `source_timeout: 0.5` → `/scan_filtered`가 끊기면 멈춘다 |
| 자동 SLAM·루프 클로저 | explore_lite(`third_party_m_explore`, robo-friends/m-explore-ros2 `main` 소스)로 탐사. slam_toolbox `do_loop_closing: true`. `explore_supervisor_node`가 진짜 완료를 받으면 **출발점으로 돌아와**(처음 본 곳을 다시 보게 해 고리를 닫게. 단 트윈의 작은 경기장에서는 루프 클로저 이벤트가 한 번도 안 나왔다 — 아래 한계) `loop_closure_settle_s`만큼 기다린 뒤 `serialize_map` + `save_map`으로 저장하고, `/slam_toolbox/loop_closure_event`로 센 루프 클로저 수·시각, 복귀 결과, 포기한 프런티어를 `<map>_explore.json`에 남긴다. 저장 성공은 서비스 응답 내용과 파일 수정 시각(이번 저장보다 새것)으로 확인한다 |
| slam_toolbox | 2.10은 lifecycle 노드인데 bond로 묶으면 activate 중 `bad_weak_ptr`로 실패한다. 그래서 bond 없는 `lifecycle_manager_slam`(bond_timeout 0)이 따로 configure·activate 한다(`use_lifecycle_manager: false`) |
| 두 가지 지도 방식 | develop의 실물 경로(`navigation.launch.xml`: Cartographer로 만든 `maps/project3_arena_real` + AMCL, `config/nav2_params.yaml`)는 그대로 있다. 이 문서의 스택은 `launch/bringup.launch.py` + `config/nav2_slam_params.yaml`(slam_toolbox 자동 탐사·위치추정)이다. footprint는 실물 앞 카메라 브래킷을 넣어 앞 0.18 m(develop 직사각형은 앞 0.125 m) |
| 파이 부하 | MPPI batch 400·40스텝·10 Hz, 로컬 코스트맵 5 Hz. SLAM을 PC로 빼려면 `run_slam:=false`로 띄우고 PC에서 slam_toolbox만 실행 |

## 실행

```bash
ros2 launch factrio_navigation bringup.launch.py mode:=explore map_dir:=~/factrio_maps map_name:=arena
ros2 launch factrio_navigation bringup.launch.py mode:=localize map:=~/factrio_maps/arena
# 탐사 → 저장 → 탐사 끝 자세에서 localize까지 한 번에(처음 보는 공간)
ros2 run factrio_navigation explore_then_localize.sh ~/factrio_maps arena
# 미션 노드를 Nav2로: 바퀴 명령은 자동으로 twist_mux 입력 /cmd_vel_mission(nav2인데 /cmd_vel을 주면 거부하고 바꾼다)
ros2 launch factrio_brain_mission brain_mission.launch.xml nav_backend:=nav2
```

Nav2 스택을 켠 동안에는 `/cmd_vel`에 collision_monitor만 쓴다. `approach_controller_node`·`motor_accel_tuner_node`·`gpt_action_node`는 `/cmd_vel`에 직접 쓰니 **같이 켜지 않는다**.

pa18에는 바이너리로 `ros-lyrical-navigation2 ros-lyrical-nav2-bringup ros-lyrical-slam-toolbox ros-lyrical-laser-filters ros-lyrical-twist-mux`를 깔고, explore_lite와 이 패키지는 PC에서 크로스 빌드해 보낸다(`tools/pa18_cross`).

## 검사 (C++, `factrio_nav_check` 라이브러리)

`include/factrio_navigation/nav_check.hpp`: footprint 판정, 스캔·코스트맵 검사, Nav2 목표, 팔 궤적, 트윈 장애물, 결과 JSON Lines.

| 실행 파일 | 검증 | 통과 조건 |
|---|---|---|
| `check_self_filter` | a 자기 몸 | joint1 −175°→+175°(lk·HOME, 로봇은 트인 자리) 동안 `/scan_filtered` footprint+5 cm 안 점 0, 로컬 코스트맵 footprint 안 치명 칸 0 |
| `check_goals` | b 지도 위 목표 | 목표마다 0.15 m·15° 안 도착 |
| `check_obstacle mode:=crossing` | c 움직이는 장애물 | 로봇이 움직이는 동안 접촉 0(시험 상자는 물리 없이 지나가니 멈춘 로봇과 겹치는 건 로봇 책임 아님), 목표 도착, 상자가 떠나고 5 s 안에 그 자리 치명 칸 0 |
| `check_obstacle mode:=sudden` | d 코앞 장애물 | 순항(명령 > `sudden_min_v` 0.10 m/s) 중 앞판 0.2 m 앞에 갑자기 나타나면 1.5 s 안에 정지, 접촉 0, 그 사이 `/collision_monitor_state`에 STOP |
| `check_mux` | e mux | 동시 입력이면 미션 쪽만, 미션이 멈추면 1 s 안에 Nav2로 |
| `check_edge cases:=f1,f2,f3,f4` / `f5` / `f6` | f 비정상 입력 | 장애물·모르는 칸·도달 불가 목표 실패 처리, 팔 lk 아니면 거부, 스캔 끊김 1 s·TF 끊김 3 s 안에 정지 |
| `check_pick label:=astar\|nav2` | g 회귀 | 스캔 → 어프로치 → 집기 → 내려놓기 성공. 예전 기준과 같은 장면(`--pose=-0.10,-0.45,150`, 시험 상자 없음)에서 돌린다 |

트윈에서: `sim/pa18_twin/twin.sh nav check check_self_filter`(결과 `~/.cache/factrio/twin/checks.jsonl`). 최종 결과 정리는 `test_results/twin_2026-12-05.md`.

## 한계

- **라이다 평면(0.132 m)보다 낮은 물체는 안 보인다**: 누운 캔, 종이팩, 케이블 등. collision_monitor는 못 본다. 집을 대상 물체만 미션 노드가 손목 D435로 보고 가상 장애물로 코스트맵에 넣는다(다른 낮은 물체는 안 들어간다). 나중 후보는 D435 깊이를 obstacle 층 소스로 추가하는 것이다.
- 팔을 편 채 이동하는 경우(동적 footprint)는 이번 범위가 아니다. lk 자세에서만 Nav2로 움직인다.
- **MPPI가 좁은 자리에서 약하다**: 벽 두 개에서 0.32 m인 구석 목표는 오늘 9번 중 4번 0.18~0.19 m 앞에서 진척 실패로 끝났고(설정 변경 뒤 6번 중 4번), 칸막이 끝이 0.33 m 앞인 출발점에서는 0.65 m 중 0.05 m만 가고 멈췄다. 미션 이동은 넘겨받기로 끝까지 가지만, Nav2만 쓰는 이동(탐사·텔레옵 목표)은 이런 자리에서 실패할 수 있다. MPPI 가중치·팽창 조정이 남은 일이다(반경 0.45·기울기 4.0·이동 비용 3.0 한 번 시험: 효과 없음). 자세한 기록은 `test_results/twin_2026-12-05.md`
- 좁은 틈(양옆·뒤 간격 3~4 cm)에 끼면 MPPI가 모든 궤적을 충돌로 보고 실패한다(`Optimizer fail to compute path`). 기본 복구 행동(후진·회전)도 막힌다. 트윈에서는 텔레옵으로 앞으로 곧게 빼냈다. 실물에서도 그때는 사람이 텔레옵으로 꺼낸다.
- **루프 클로저가 트윈에서 확인되지 않았다**: 1.9×2.2 m 경기장에서 탐사 + 출발점 복귀를 5번 돌렸고 `/slam_toolbox/loop_closure_event`는 0번이었다(바로 잇기·탐색 반경을 0.4/0.8, 0.12/1.0으로 줄여도 0번). karto는 다시 지나간 곳을 근처 체인 잇기로 먼저 묶어 루프 클로저 후보가 안 생긴다. 지도는 매번 4.26~4.32 m²로 정상이었다. 더 큰 실물 경기장에서 다시 본다.
- explore_lite는 Nav2가 실패한 프런티어를 다시 시도하지 않는다. 그 목록은 `<map>_explore.json`의 `failed_frontiers`에 남는다.
