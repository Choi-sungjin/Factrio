//! pa18 주행 스택을 터미널에서 단계별로 보여 준다(외부 크레이트 없음).
//!   cargo run --release --manifest-path tools/nav_stack_viz/Cargo.toml
//! 메뉴: 1 구조도 / 2 시나리오 시퀀스 / 3 속도별 정지 영역 / q 끝

use std::io::{self, BufRead, Write};

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const CYAN: &str = "\x1b[36m";

/// 구조도의 한 칸: 이름, 하는 일, 내는 토픽
struct Node {
    key: &'static str,
    name: &'static str,
    role: &'static str,
    out: &'static str,
}

const NODES: &[Node] = &[
    Node { key: "lidar", name: "LDS-03 라이다", role: "360° 거리, 빔 높이 0.132 m", out: "/scan" },
    Node { key: "filter", name: "scan_self_filter", role: "laser_filters 상자 4개(차체=footprint, link1·2·3은 TF 따라)", out: "/scan_filtered" },
    Node { key: "slam", name: "slam_toolbox", role: "explore: 지도 만들기 / localize: 저장 지도 위치추정", out: "/map, map→odom" },
    Node { key: "explore", name: "explore_lite + 감독", role: "프런티어 목표, 가짜 완료 거르기, 지도 저장", out: "NavigateToPose" },
    Node { key: "mission", name: "brain_mission_node", role: "nav_backend nav2: lk 검사 → NavigateToPose, 막히면 A* 넘겨받기", out: "NavigateToPose, /cmd_vel_mission" },
    Node { key: "bt", name: "bt_navigator(전용 트리)", role: "1 Hz 재계획 확인, ValidatePath는 중심 4 cm·앞 1.5 m", out: "ComputePath/FollowPath" },
    Node { key: "planner", name: "planner_server", role: "Smac 2D, 전역 코스트맵 5 Hz(static+obstacle+가상+inflation)", out: "/plan" },
    Node { key: "ctrl", name: "controller_server", role: "MPPI 10 Hz, 로컬 3×3 m(marking+clearing)", out: "cmd_vel_nav" },
    Node { key: "smooth", name: "velocity_smoother", role: "0.15 m/s 상한", out: "cmd_vel_nav_smoothed" },
    Node { key: "mux", name: "twist_mux", role: "텔레옵 100 > 미션 50 > Nav2 10, 0.5 s 시간 제한", out: "cmd_vel_mux" },
    Node { key: "cm", name: "collision_monitor", role: "속도별 Stop + Slowdown + Approach, 스캔 0.5 s 끊기면 정지", out: "/cmd_vel" },
    Node { key: "dd", name: "diff_drive_controller", role: "명령 0.5 s 끊기면 정지", out: "바퀴" },
];

fn node(key: &str) -> &'static Node {
    NODES.iter().find(|n| n.key == key).expect("알 수 없는 노드")
}

fn wait(prompt: &str) -> bool {
    print!("{DIM}{prompt}{RESET}");
    io::stdout().flush().ok();
    let mut s = String::new();
    if io::stdin().lock().read_line(&mut s).unwrap_or(0) == 0 {
        return false;
    }
    !s.trim().eq_ignore_ascii_case("q")
}

fn diagram(active: &[&str]) {
    let mark = |k: &str| active.contains(&k);
    let b = |k: &str| {
        let n = node(k);
        if mark(k) {
            format!("{GREEN}{BOLD}[{}]{RESET}", n.name)
        } else {
            format!("[{}]", n.name)
        }
    };
    println!();
    println!("  {} ─/scan─▶ {} ─/scan_filtered─┬─▶ {}", b("lidar"), b("filter"), b("slam"));
    println!("                                                     ├─▶ 코스트맵(로컬·전역)");
    println!("                                                     └─▶ {}", b("cm"));
    println!("  {} ─▶ {} ◀── {}", b("explore"), b("bt"), b("mission"));
    println!("      {} ─/plan─▶ {}", b("planner"), b("ctrl"));
    println!("      {} ─▶ {} ─▶ {}", b("ctrl"), b("smooth"), b("mux"));
    println!("      {} ─/cmd_vel_mission─▶ {} ─▶ {} ─/cmd_vel─▶ {}", b("mission"), b("mux"), b("cm"), b("dd"));
    println!();
}

fn show_structure() {
    diagram(&[]);
    for (i, n) in NODES.iter().enumerate() {
        println!("  {CYAN}{:>2}{RESET} {BOLD}{:<24}{RESET} {:<52} {DIM}→ {}{RESET}", i + 1, n.name, n.role, n.out);
    }
    println!();
}

/// 시나리오 한 단계: 켜지는 노드들과 설명
struct Step {
    active: &'static [&'static str],
    text: &'static str,
}

struct Scenario {
    title: &'static str,
    steps: &'static [Step],
}

const SCENARIOS: &[Scenario] = &[
    Scenario {
        title: "평소 주행(미션이 집기 사전 자세로)",
        steps: &[
            Step { active: &["mission"], text: "미션: 팔이 lk 자세인지 본다(관절 오차 0.15 rad 넘으면 rejected). 목표는 odom 프레임" },
            Step { active: &["mission", "bt"], text: "NavigateToPose 전송 → bt_navigator가 전용 트리로 실행" },
            Step { active: &["bt", "planner"], text: "Smac 2D가 전역 코스트맵(5 Hz) 위에 경로. 1 Hz로 ValidatePath(중심 4 cm·앞 1.5 m)" },
            Step { active: &["planner", "ctrl"], text: "MPPI가 로컬 코스트맵(3×3 m) 위에서 궤적 400개 × 40스텝을 굴려 명령" },
            Step { active: &["ctrl", "smooth", "mux"], text: "cmd_vel_nav → velocity_smoother → twist_mux(Nav2 우선순위 10)" },
            Step { active: &["mux", "cm", "dd"], text: "collision_monitor가 속도에 맞는 Stop 영역을 보고 통과시키면 /cmd_vel → 바퀴" },
        ],
    },
    Scenario {
        title: "코앞 장애물(검증 d)",
        steps: &[
            Step { active: &["lidar", "filter"], text: "Nav2 순항 0.15 m/s 중 앞판 0.2 m 앞에 상자가 나타남 → /scan_filtered에 점" },
            Step { active: &["cm"], text: "vx > 0.085라 forward_fast 영역(앞판 끝 +0.25 m)에 점 3개 이상 → STOP" },
            Step { active: &["cm", "dd"], text: "/cmd_vel 0 → 바퀴 정지. 같은 때 로컬 코스트맵에도 상자가 찍혀 MPPI도 멈춘다" },
            Step { active: &["ctrl"], text: "상자가 사라지면 광선이 그 칸을 지워(clearing) 다시 출발" },
        ],
    },
    Scenario {
        title: "Nav2가 막혀 미션 A*가 넘겨받음",
        steps: &[
            Step { active: &["mission", "bt", "ctrl"], text: "Nav2 주행 중 15 s 동안 목표 쪽으로 2 cm도 못 다가감(MPPI가 제자리에서 떨기)" },
            Step { active: &["mission"], text: "미션이 Nav2 목표를 취소(stalled). 목표까지 3 m 안이면 NAV_HANDOFF" },
            Step { active: &["mission", "mux"], text: "미션 A*(라이다로 본 빈 칸만)가 /cmd_vel_mission으로 직접 몬다(우선순위 50)" },
            Step { active: &["mux", "cm", "dd"], text: "미션 속도는 0.08 이하라 forward_slow(+3 cm)·회전(+2 cm) 영역만 본다 → 구석에도 들어간다" },
        ],
    },
    Scenario {
        title: "처음 보는 공간: 탐사 → 저장 → localize",
        steps: &[
            Step { active: &["slam", "explore"], text: "explore_then_localize.sh가 mode:=explore로 띄움(작업 제어로 런치를 자기 프로세스 그룹에)" },
            Step { active: &["explore", "bt", "ctrl"], text: "explore_lite가 프런티어를 목표로 보냄. 감독 노드가 이른 '완료'를 거르고 다시 건다" },
            Step { active: &["slam", "explore"], text: "진짜 완료 → serialize_map + save_map, <map>_explore.json에 final_pose" },
            Step { active: &["slam"], text: "탐사 런치 그룹을 INT→TERM→KILL로 끄고 final_pose에서 mode:=localize" },
        ],
    },
    Scenario {
        title: "입력이 끊김(검증 f5·f6)",
        steps: &[
            Step { active: &["filter"], text: "f5: scan_self_filter가 죽음 → /scan_filtered 끊김" },
            Step { active: &["cm", "dd"], text: "collision_monitor source_timeout 0.5 s → 정지(트윈 0.52 s)" },
            Step { active: &["slam"], text: "f6: slam_toolbox가 죽음 → map→odom 끊김" },
            Step { active: &["bt", "ctrl", "dd"], text: "Nav2가 'Failed to transform end pose'로 중단, 명령이 끊겨 정지(트윈 0.72 s)" },
        ],
    },
];

fn run_scenario(sc: &Scenario) {
    println!("\n{BOLD}▶ {}{RESET}", sc.title);
    for (i, st) in sc.steps.iter().enumerate() {
        diagram(st.active);
        println!("  {YELLOW}단계 {}/{}{RESET} {}", i + 1, sc.steps.len(), st.text);
        if !wait("  Enter 다음, q 그만 > ") {
            return;
        }
    }
}

/// 점이 다각형 안인지(짝수-홀수 규칙)
fn inside(poly: &[(f64, f64)], x: f64, y: f64) -> bool {
    let mut c = false;
    let n = poly.len();
    for i in 0..n {
        let (ax, ay) = poly[i];
        let (bx, by) = poly[(i + n - 1) % n];
        if (ay > y) != (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax {
            c = !c;
        }
    }
    c
}

const FOOTPRINT: &[(f64, f64)] = &[(0.18, 0.095), (0.18, -0.095), (0.075, -0.155), (-0.205, -0.155), (-0.205, 0.155), (0.075, 0.155)];

fn stop_zone(vx: f64) -> (&'static str, Vec<(f64, f64)>) {
    if vx.abs() <= 0.02 {
        ("rotation(+2 cm 전체)", vec![(0.20, 0.115), (0.20, -0.115), (0.095, -0.175), (-0.225, -0.175), (-0.225, 0.175), (0.095, 0.175)])
    } else if vx > 0.085 {
        ("forward_fast(앞판 끝 +0.25 m)", vec![(0.43, 0.185), (0.43, -0.185), (-0.05, -0.185), (-0.05, 0.185)])
    } else if vx > 0.0 {
        ("forward_slow(+3 cm 앞쪽 절반)", vec![(0.21, 0.125), (0.21, -0.125), (0.105, -0.185), (-0.05, -0.185), (-0.05, 0.185), (0.105, 0.185)])
    } else {
        ("backward(+3 cm 뒤쪽 절반)", vec![(0.05, 0.185), (0.05, -0.185), (-0.235, -0.185), (-0.235, 0.185)])
    }
}

fn show_zone(vx: f64) {
    let (name, zone) = stop_zone(vx);
    println!("\n  vx = {vx:.3} m/s → {BOLD}{name}{RESET}   (위가 로봇 앞, 칸 1 cm·2 cm)");
    println!("  {GREEN}#{RESET} footprint(=자기 몸 필터 상자)  {RED}S{RESET} Stop 영역(필터 바깥 띠만 감지)  {DIM}.{RESET} 빈 곳");
    let mut y_rows = Vec::new();
    let mut xr = 0.44;
    while xr >= -0.26 {
        y_rows.push(xr);
        xr -= 0.02;
    }
    for x in y_rows {
        let mut line = String::from("  ");
        let mut yy = 0.22;
        while yy >= -0.22 {
            let ch = if inside(FOOTPRINT, x, yy) {
                format!("{GREEN}#{RESET}")
            } else if inside(&zone, x, yy) {
                format!("{RED}S{RESET}")
            } else {
                format!("{DIM}.{RESET}")
            };
            line.push_str(&ch);
            yy -= 0.01;
        }
        if (x - 0.18).abs() < 0.011 {
            line.push_str("  ← 앞판·브래킷 끝 x 0.18");
        }
        if x.abs() < 0.011 {
            line.push_str("  ← base_footprint");
        }
        println!("{line}");
    }
}

fn zone_menu() {
    loop {
        print!("\n  속도 vx(m/s) 입력(예 0.15, 0.05, 0, -0.05), 빈 줄이면 돌아감 > ");
        io::stdout().flush().ok();
        let mut s = String::new();
        if io::stdin().lock().read_line(&mut s).unwrap_or(0) == 0 {
            return;
        }
        let t = s.trim();
        if t.is_empty() {
            return;
        }
        match t.parse::<f64>() {
            Ok(v) => show_zone(v),
            Err(_) => println!("  숫자를 넣어 줘"),
        }
    }
}

fn main() {
    loop {
        println!("\n{BOLD}pa18 주행 스택{RESET}  1 구조도  2 시나리오  3 속도별 정지 영역  q 끝");
        print!("> ");
        io::stdout().flush().ok();
        let mut s = String::new();
        if io::stdin().lock().read_line(&mut s).unwrap_or(0) == 0 {
            break;
        }
        match s.trim() {
            "1" => show_structure(),
            "2" => {
                for (i, sc) in SCENARIOS.iter().enumerate() {
                    println!("  {CYAN}{}{RESET} {}", i + 1, sc.title);
                }
                print!("  번호 > ");
                io::stdout().flush().ok();
                let mut k = String::new();
                io::stdin().lock().read_line(&mut k).ok();
                if let Ok(i) = k.trim().parse::<usize>() {
                    if (1..=SCENARIOS.len()).contains(&i) {
                        run_scenario(&SCENARIOS[i - 1]);
                    }
                }
            }
            "3" => zone_menu(),
            "q" | "Q" => break,
            _ => {}
        }
    }
}
