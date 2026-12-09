// 검증 b(뒷부분) — 지도 위 목표 도착: goals:="x,y,yaw_deg;..."(map), 목표마다 0.15 m·15° 안.
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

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
  auto p = make_probe("check_goals", argc, argv);
  const auto out = out_path(*p);
  const auto goals_s = p->declare_parameter<std::string>("goals", "");
  const double tol_xy = p->declare_parameter<double>("tol_xy", 0.15);
  const double tol_yaw = p->declare_parameter<double>("tol_yaw_deg", 15.0) * M_PI / 180;
  const double timeout = p->declare_parameter<double>("timeout_s", 180.0);
  Report rep("b_goals");
  std::vector<std::vector<double>> goals;
  std::stringstream ss(goals_s);
  std::string item;
  while (std::getline(ss, item, ';')) {
    std::vector<double> g;
    std::stringstream is(item);
    std::string v;
    while (std::getline(is, v, ',')) {g.push_back(std::stod(v));}
    if (g.size() == 3) {goals.push_back(g);}
  }
  if (goals.empty()) {rep.fail("no goals"); rep.save(out); rclcpp::shutdown(); return 1;}
  p->arm_to(kLook, 3.0);
  p->sleep_s(3.5);
  std::ostringstream arr;
  arr << "[";
  int reached = 0;
  for (size_t i = 0; i < goals.size(); ++i) {
    const auto & g = goals[i];
    const auto r = p->navigate(g[0], g[1], g[2] * M_PI / 180, "map", timeout);
    p->sleep_s(1.0);
    double x = NAN, y = NAN, yaw = NAN;
    robot_pose(*p, "map", x, y, yaw);
    const double exy = std::hypot(x - g[0], y - g[1]);
    const double eyaw = std::abs(std::remainder(yaw - g[2] * M_PI / 180, 2 * M_PI));
    const bool ok = r.outcome == "succeeded" && exy <= tol_xy && eyaw <= tol_yaw;
    reached += ok;
    arr << (i ? "," : "") << "{\"goal\":[" << g[0] << "," << g[1] << "," << g[2] << "],\"outcome\":\"" << r.outcome
        << "\",\"secs\":" << r.secs << ",\"err_xy\":" << exy << ",\"err_yaw_deg\":" << eyaw * 180 / M_PI
        << ",\"error_msg\":\"" << json_escape(r.error_msg) << "\",\"ok\":" << (ok ? "true" : "false") << "}";
    if (!ok) {rep.fail("goal " + std::to_string(i) + " " + r.outcome + " err " + std::to_string(exy) + " m");}
  }
  arr << "]";
  rep.set_raw("goals", arr.str());
  rep.set("reached", reached);
  rep.save(out);
  rclcpp::shutdown();
  return rep.pass() ? 0 : 1;
}
