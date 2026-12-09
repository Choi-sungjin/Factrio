// 검증 a — 자기 몸: 팔 joint1을 -175°→+175°로 돌리는 동안
//   /scan_filtered에 footprint+margin(5 cm) 안 점 0개, 로컬 코스트맵 footprint 안 치명 칸 0개.
//   비교용으로 필터 전 /scan의 같은 값도 기록한다. 자세는 lk(주행)와 HOME(먼 단 스캔) 두 가지.
#include <cmath>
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
  auto p = make_probe("check_self_filter", argc, argv);
  const auto out = out_path(*p);
  const double margin = p->declare_parameter<double>("margin", 0.05);
  const double sweep_s = p->declare_parameter<double>("sweep_s", 30.0);
  const auto fp = footprint_lk();
  Report rep("a_self_filter");
  rep.set("margin_m", margin);
  rep.set("sweep_s", sweep_s);
  if (!p->wait_until([&] {return p->scan("filtered") && p->scan("raw");}, 20.0)) {
    rep.fail("no /scan or /scan_filtered");
    rep.save(out);
    rclcpp::shutdown();
    return 1;
  }
  struct Tier {std::string name; std::vector<double> q;};
  const std::vector<Tier> tiers{{"lk", kLook}, {"home", {0.0, -1.0, 0.7, 0.3}}};
  int total_frames = 0, worst_filtered = 0, worst_raw = 0, worst_lethal = 0, costmap_frames = 0;
  double nearest_filtered = 1e9;
  for (const auto & t : tiers) {
    auto q0 = t.q, q1 = t.q;
    q0[0] = -175.0 * M_PI / 180.0;   // −175° → +175°(요구 범위)
    q1[0] = 175.0 * M_PI / 180.0;
    p->arm_to(q0, 6.0);
    p->sleep_s(7.0);
    p->arm_to(q1, sweep_s);
    const double t0 = p->now_s();
    int last_n = p->scan_count("filtered");
    int tier_filtered = 0, tier_raw = 0, tier_lethal = 0;
    while (p->now_s() - t0 < sweep_s + 1.0 && rclcpp::ok()) {
      p->sleep_s(0.05);
      const int n = p->scan_count("filtered");
      if (n == last_n) {continue;}
      last_n = n;
      auto f = p->scan("filtered");
      auto r = p->scan("raw");
      double nf = 1e9;
      const int cf = p->scan_points_in(*f, fp, margin, &nf);
      const int cr = r ? p->scan_points_in(*r, fp, margin) : -1;
      if (cf < 0) {continue;}
      ++total_frames;
      nearest_filtered = std::min(nearest_filtered, nf);
      tier_filtered = std::max(tier_filtered, cf);
      tier_raw = std::max(tier_raw, cr);
      if (auto g = p->costmap("local")) {
        const int cl = p->lethal_in(*g, fp, 0.0);
        if (cl >= 0) {++costmap_frames; tier_lethal = std::max(tier_lethal, cl);}
      }
    }
    rep.set(t.name + "_max_filtered_points", tier_filtered);
    rep.set(t.name + "_max_raw_points", tier_raw);
    rep.set(t.name + "_max_lethal_cells", tier_lethal);
    worst_filtered = std::max(worst_filtered, tier_filtered);
    worst_raw = std::max(worst_raw, tier_raw);
    worst_lethal = std::max(worst_lethal, tier_lethal);
  }
  p->arm_to(kLook, 4.0);
  rep.set("scan_frames", total_frames);
  rep.set("costmap_frames", costmap_frames);
  rep.set("nearest_filtered_point_outside_footprint_m", nearest_filtered);
  if (total_frames < 20) {rep.fail("too few /scan_filtered frames: " + std::to_string(total_frames));}
  if (costmap_frames < 5) {rep.fail("too few local costmap frames: " + std::to_string(costmap_frames));}
  if (worst_filtered > 0) {rep.fail("/scan_filtered has " + std::to_string(worst_filtered) + " points within footprint+margin");}
  if (worst_lethal > 0) {rep.fail("local costmap has " + std::to_string(worst_lethal) + " lethal cells inside the footprint");}
  rep.save(out);
  p->sleep_s(4.0);
  rclcpp::shutdown();
  return rep.pass() ? 0 : 1;
}
