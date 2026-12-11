// 검증 g — 회귀: 기존 집기 흐름(scan_around → 어프로치 → 집기 → 내려놓기)을 /brain_mission/pick_test로 보내고 결과를 모은다.
//   label:=astar|nav2 (미션 노드를 어느 nav_backend로 띄웠는지 기록용), request:=<pick_test JSON>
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
  auto p = make_probe("check_pick", argc, argv);
  const auto out = out_path(*p);
  const auto label = p->declare_parameter<std::string>("label", "astar");
  const auto req = p->declare_parameter<std::string>("request",
    "{\"scan\":true,\"kind\":\"any\",\"profiles\":[\"quintic_fast\"],\"place_back\":true,\"hold_s\":1.0}");
  const double timeout = p->declare_parameter<double>("timeout_s", 1500.0);
  const int want = p->declare_parameter<int>("results", 2);   // 어프로치 1 + 방식 수
  Report rep("g_pick_regression_" + label);
  rep.set("request", req);
  std::string all = "[";
  int got = 0, ok = 0;
  p->clear_string("/brain_mission/pick_test_result");
  p->sleep_s(1.0);
  p->publish_string("/brain_mission/pick_test", req);
  const double t0 = p->now_s();
  while (got < want && p->now_s() - t0 < timeout && rclcpp::ok()) {
    auto r = p->wait_string("/brain_mission/pick_test_result", timeout - (p->now_s() - t0));
    if (!r) {break;}
    p->clear_string("/brain_mission/pick_test_result");
    all += (got ? "," : "") + *r;
    ++got;
    const bool this_ok = r->find("\"ok\":true") != std::string::npos;
    ok += this_ok;
    if (!this_ok) {break;}   // 어프로치가 실패하면 그 뒤 방식은 오지 않는다
  }
  all += "]";
  rep.set_raw("results", all);
  rep.set("received", got);
  rep.set("ok", ok);
  rep.set("secs", p->now_s() - t0);
  if (got < want || ok < want) {
    rep.fail("pick flow did not finish ok (" + std::to_string(ok) + "/" + std::to_string(want) + ")");
  }
  rep.save(out);
  rclcpp::shutdown();
  return rep.pass() ? 0 : 1;
}
