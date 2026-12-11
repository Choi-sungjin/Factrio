// 검증 f — 비정상·경계 입력. cases:="f1,f2,f3,f4" 처럼 고른다(f5·f6은 노드를 죽이니 따로, 끝나면 스택을 다시 띄운다).
//  f1 장애물 칸 목표   f2 모르는 칸 목표   f3 지도 밖 도달 불가 목표   → Nav2가 실패로 끝내야(성공이면 실패)
//  f4 팔이 lk가 아닌데 미션 노드 이동 요청(/brain_mission/nav_test, nav_backend:=nav2) → result "rejected"
//  f5 /scan_filtered 끊김(scan_self_filter 종료) → 1.0 s 안에 /cmd_vel 정지(collision_monitor source_timeout)
//  f6 map→odom TF 끊김(slam_toolbox 종료) → 3.0 s 안에 /cmd_vel 정지, 목표는 성공하지 않음
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

#include "check_common.hpp"

using factrio_navigation::check::Probe;
using factrio_navigation::check::Report;
using factrio_navigation::check::make_probe;
using factrio_navigation::check::out_path;
using factrio_navigation::check::robot_pose;
using factrio_navigation::check::footprint_lk;
using factrio_navigation::check::distance_outside;
using factrio_navigation::check::json_escape;
using factrio_navigation::check::kLook;
namespace
{
// /map에서 로봇과 min_d 넘게 떨어진, 값이 want인 가장 가까운 칸(지도 프레임)
bool find_cell(const nav_msgs::msg::OccupancyGrid & g, int want, double rx, double ry, double min_d, double & x, double & y)
{
  double best = 1e9;
  for (unsigned j = 0; j < g.info.height; ++j) {
    for (unsigned i = 0; i < g.info.width; ++i) {
      const int v = g.data[j * g.info.width + i];
      if ((want == 100 && v < 65) || (want == -1 && v != -1)) {continue;}
      // 모르는 칸 시험은 점유 칸에서 0.35 m 넘게 떨어진 곳(벽 옆 팽창 치명 칸으로 거절되는 것과 구분)
      if (want == -1) {
        const int r = static_cast<int>(std::ceil(0.35 / g.info.resolution));
        bool near_occ = false;
        for (int dj = -r; dj <= r && !near_occ; ++dj) {
          for (int di = -r; di <= r && !near_occ; ++di) {
            const int ii = static_cast<int>(i) + di, jj = static_cast<int>(j) + dj;
            if (ii < 0 || jj < 0 || ii >= static_cast<int>(g.info.width) || jj >= static_cast<int>(g.info.height)) {continue;}
            near_occ = g.data[jj * g.info.width + ii] >= 65;
          }
        }
        if (near_occ) {continue;}
      }
      const double cx = g.info.origin.position.x + (i + 0.5) * g.info.resolution;
      const double cy = g.info.origin.position.y + (j + 0.5) * g.info.resolution;
      const double d = std::hypot(cx - rx, cy - ry);
      if (d > min_d && d < best) {best = d; x = cx; y = cy;}
    }
  }
  return best < 1e8;
}
}  // namespace

int main(int argc, char ** argv)
{
  auto p = make_probe("check_edge", argc, argv);
  const auto out = out_path(*p);
  const auto cases = p->declare_parameter<std::string>("cases", "f1,f2,f3,f4");
  const auto has = [&](const std::string & c) {return cases.find(c) != std::string::npos;};
  double rx, ry, ryaw;
  if (!p->wait_until([&] {return robot_pose(*p, "map", rx, ry, ryaw);}, 15.0)) {
    Report r("f_edge");
    r.fail("no map->base_footprint TF");
    r.save(out);
    rclcpp::shutdown();
    return 1;
  }
  p->arm_to(kLook, 3.0);
  p->sleep_s(3.5);
  int failed = 0;
  auto goal_case = [&](const std::string & name, double x, double y) {
      Report r(name);
      r.set("goal_x", x);
      r.set("goal_y", y);
      const auto res = p->navigate(x, y, 0.0, "map", 60.0);
      r.set("outcome", res.outcome);
      r.set("error_code", res.error_code);
      r.set("error_msg", res.error_msg);
      if (res.outcome == "succeeded") {r.fail("nav2 reported success for an invalid goal");}
      if (res.outcome == "timeout") {r.fail("nav2 did not give up within 60 s");}
      r.save(out);
      failed += !r.pass();
    };
  if (has("f1") || has("f2")) {
    p->wait_until([&] {return p->costmap("map") != nullptr;}, 10.0);
  }
  if (has("f1")) {
    double x, y;
    auto g = p->costmap("map");
    if (g && find_cell(*g, 100, rx, ry, 0.5, x, y)) {goal_case("f1_goal_in_obstacle", x, y);}
    else {Report r("f1_goal_in_obstacle"); r.fail("no occupied cell in /map"); r.save(out); ++failed;}
  }
  if (has("f2")) {
    double x, y;
    auto g = p->costmap("map");
    if (g && find_cell(*g, -1, rx, ry, 0.5, x, y)) {goal_case("f2_goal_in_unknown", x, y);}
    else {Report r("f2_goal_in_unknown"); r.fail("no unknown cell in /map"); r.save(out); ++failed;}
  }
  if (has("f3")) {goal_case("f3_goal_unreachable", rx + 20.0, ry);}
  if (has("f4")) {
    Report r("f4_arm_not_in_lk");
    p->arm_to({0.0, -1.0, 0.7, 0.3}, 3.0);
    p->sleep_s(3.5);
    double ox, oy, oyaw;
    robot_pose(*p, "odom", ox, oy, oyaw);
    std::ostringstream req;
    req << "{\"x\":" << ox + 0.5 * std::cos(oyaw) << ",\"y\":" << oy + 0.5 * std::sin(oyaw) << "}";
    p->clear_string("/brain_mission/nav_test_result");
    p->publish_string("/brain_mission/nav_test", req.str());
    const auto res = p->wait_string("/brain_mission/nav_test_result", 20.0);
    r.set_raw("mission_result", res ? *res : std::string("null"));
    if (!res) {r.fail("no /brain_mission/nav_test_result (is brain_mission_node running with nav_backend:=nav2?)");}
    else if (res->find("\"result\":\"rejected\"") == std::string::npos) {r.fail("mission node did not reject");}
    p->arm_to(kLook, 3.0);
    p->sleep_s(3.5);
    r.save(out);
    failed += !r.pass();
  }
  for (auto [name, kill, limit] : std::vector<std::tuple<std::string, std::string, double>>{
      {"f5", "pkill -f '[_]_node:=scan_self_filter'", 1.0}, {"f6", "pkill -f '[_]_node:=slam_toolbox'", 3.0}}) {
    if (!has(name)) {continue;}
    Report r(name == "f5" ? "f5_scan_lost" : "f6_tf_lost");
    robot_pose(*p, "map", rx, ry, ryaw);
    bool killed = false;
    double t_kill = -1, t_stop = -1;
    const auto res = p->navigate(rx + 1.2 * std::cos(ryaw), ry + 1.2 * std::sin(ryaw), ryaw, "map", 30.0, [&]() {
        auto c = p->cmd("out");
        const double v = c ? c->twist.linear.x : 0.0;
        if (!killed && v > 0.05) {killed = true; t_kill = p->now_s(); r.set("kill_rc", std::system(kill.c_str()));}
        if (killed && t_stop < 0 && std::abs(v) < 0.01 && p->cmd_time("out") > t_kill) {t_stop = p->now_s();}
        if (killed && t_stop < 0 && p->now_s() - t_kill > limit && p->now_s() - p->cmd_time("out") > 0.6) {
          t_stop = std::max(p->cmd_time("out"), t_kill) + 0.5;
        }
        return killed && p->now_s() - t_kill > limit + 3.0;
      });
    // Nav2가 입력을 잃고 먼저 목표를 끝내면 위 콜백이 더 안 불린다 → 끝난 뒤에도 제한 시간까지 /cmd_vel을 지켜본다
    while (killed && t_stop < 0 && p->now_s() - t_kill <= limit + 1.0 && rclcpp::ok()) {
      auto c = p->cmd("out");
      const double v = c ? c->twist.linear.x : 0.0;
      if (std::abs(v) < 0.01 && p->cmd_time("out") > t_kill) {t_stop = p->now_s();}
      // 명령이 끊기면 diff_drive_controller cmd_vel_timeout(0.5 s, pa18 브링업 설정) 뒤에 바퀴가 선다
      else if (p->now_s() - p->cmd_time("out") > 0.6) {t_stop = std::max(p->cmd_time("out"), t_kill) + 0.5;}
      p->sleep_s(0.05);
    }
    r.set("outcome", res.outcome);
    r.set("error_msg", res.error_msg);
    r.set("stop_after_s", t_stop > 0 ? t_stop - t_kill : -1.0);
    if (!killed) {r.fail("robot never moved, nothing was killed");}
    else if (t_stop < 0 || t_stop - t_kill > limit) {r.fail("wheels not stopped within " + std::to_string(limit) + " s");}
    if (res.outcome == "succeeded") {r.fail("goal succeeded although its input was lost");}
    r.save(out);
    failed += !r.pass();
  }
  rclcpp::shutdown();
  return failed ? 1 : 0;
}
