// 검증 e — twist_mux 우선순위: Nav2 입력(v=0.10)과 미션 보정(v=0.04)을 동시에 내면 /cmd_vel_mux에는 미션 쪽만.
//   미션을 멈추면 timeout(0.5 s) 뒤 Nav2 쪽으로 돌아간다. 바퀴로 가는 /cmd_vel도 같이 기록(collision_monitor 뒤).
#include <cmath>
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

int main(int argc, char ** argv)
{
  auto p = make_probe("check_mux", argc, argv);
  const auto out = out_path(*p);
  Report rep("e_twist_mux");
  const double vn = 0.10, vm = 0.04;
  int both = 0, both_mission = 0, after = 0, after_nav = 0, out_n = 0, out_match = 0;
  const double t0 = p->now_s();
  while (p->now_s() - t0 < 3.0 && rclcpp::ok()) {
    p->publish_twist("/cmd_vel_nav_smoothed", vn, 0.0);
    p->publish_twist("/cmd_vel_mission", vm, 0.0);
    p->sleep_s(0.05);
    if (p->now_s() - t0 < 0.5) {continue;}
    if (auto c = p->cmd("mux")) {++both; both_mission += std::abs(c->twist.linear.x - vm) < 1e-6;}
    if (auto c = p->cmd("out")) {++out_n; out_match += c->twist.linear.x <= vm + 1e-6;}
  }
  const double t1 = p->now_s();
  double switch_s = -1;
  while (p->now_s() - t1 < 2.5 && rclcpp::ok()) {
    p->publish_twist("/cmd_vel_nav_smoothed", vn, 0.0);
    p->sleep_s(0.05);
    auto c = p->cmd("mux");
    if (c && switch_s < 0 && std::abs(c->twist.linear.x - vn) < 1e-6) {switch_s = p->now_s() - t1;}
    if (p->now_s() - t1 > 1.0 && c) {++after; after_nav += std::abs(c->twist.linear.x - vn) < 1e-6;}
  }
  for (int k = 0; k < 10; ++k) {p->publish_twist("/cmd_vel_nav_smoothed", 0.0, 0.0); p->sleep_s(0.05);}
  rep.set("both_samples", both);
  rep.set("both_mission_samples", both_mission);
  rep.set("cmd_vel_samples", out_n);
  rep.set("cmd_vel_not_above_mission", out_match);
  rep.set("switch_to_nav_after_s", switch_s);
  rep.set("after_samples", after);
  rep.set("after_nav_samples", after_nav);
  if (both < 10 || both_mission < 0.95 * both) {rep.fail("mission did not win while both published");}
  if (switch_s < 0 || switch_s > 1.0) {rep.fail("did not fall back to nav within 1.0 s after mission stopped");}
  if (after < 5 || after_nav < 0.95 * after) {rep.fail("nav command not passed after mission stopped");}
  rep.save(out);
  rclcpp::shutdown();
  return rep.pass() ? 0 : 1;
}
