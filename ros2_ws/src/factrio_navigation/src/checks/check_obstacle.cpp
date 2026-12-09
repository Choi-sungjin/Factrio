// 검증 c(움직이는 장애물)·d(코앞 장애물). 트윈 전용: /sim/obstacle 상자(205×205 mm, 높이 205 mm)와 /sim/ground_truth.
//  mode:=crossing  로봇이 1.2 m 앞 목표로 가는 중, 경로 중간을 상자가 0.1 m/s로 가로지른다.
//                  통과: 접촉 0, 목표 도착, 상자가 떠나고 5 s 안에 로컬 코스트맵에서 그 자리 치명 칸 0
//  mode:=sudden    로봇이 움직이는 중 앞판(+브래킷) 0.20 m 앞에 상자가 갑자기 나타난다.
//                  통과: 접촉 0, 1.5 s 안에 /cmd_vel 전진 속도 0(정지), 최소 간격 기록
#include <cmath>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "nav2_msgs/msg/collision_monitor_state.hpp"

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
constexpr double kHalf = 0.1025;   // 상자 한 변 절반
struct World {double x{0}, y{0}, yaw{0};};
bool gt_pose(Probe & p, World & w)
{
  auto g = p.ground_truth();
  if (!g) {return false;}
  w.x = g->pose.pose.position.x;
  w.y = g->pose.pose.position.y;
  const auto & q = g->pose.pose.orientation;
  w.yaw = std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
  return true;
}
// 상자 중심(월드)과 로봇 footprint 사이 간격(상자를 한 변 절반 반경 원으로 보수적으로)
double clearance(const World & r, double bx, double by)
{
  const double dx = bx - r.x, dy = by - r.y;
  const double lx = std::cos(r.yaw) * dx + std::sin(r.yaw) * dy, ly = -std::sin(r.yaw) * dx + std::cos(r.yaw) * dy;
  return distance_outside(footprint_lk(), lx, ly) - kHalf;
}
}  // namespace

int main(int argc, char ** argv)
{
  auto p = make_probe("check_obstacle", argc, argv);
  // d: 멈춘 게 collision_monitor 때문인지 보려고 상태 토픽(STOP과 다각형 이름)을 기록한다
  std::mutex cm_mu;
  std::vector<std::pair<double, std::string>> cm_events;   // (시각, "action:polygon")
  auto cm_sub = p->create_subscription<nav2_msgs::msg::CollisionMonitorState>("/collision_monitor_state", 10,
    [&](nav2_msgs::msg::CollisionMonitorState::SharedPtr m) {
      std::lock_guard<std::mutex> l(cm_mu);
      cm_events.push_back({p->now_s(), std::to_string(m->action_type) + ":" + m->polygon_name});
    });
  const auto out = out_path(*p);
  const auto mode = p->declare_parameter<std::string>("mode", "crossing");
  const double dist = p->declare_parameter<double>("goal_m", 1.2);
  const double cross_at = p->declare_parameter<double>("cross_at_m", 1.0);   // 출발점에서 상자가 가로지르는 거리
  // 목표(지도). 주면 먼저 그쪽을 보도록 짧게 움직인 뒤 시작한다(경로가 곧아야 상자가 경로를 가로지른다)
  const double goal_x = p->declare_parameter<double>("goal_x", NAN);
  const double goal_y = p->declare_parameter<double>("goal_y", NAN);
  // sudden: 이 명령 속도를 넘는 순항 중에 상자를 놓는다(collision_monitor 빠른 전진 영역은 0.085 m/s 초과)
  const double sudden_min_v = p->declare_parameter<double>("sudden_min_v", 0.10);
  Report rep(mode == "sudden" ? "d_sudden_obstacle" : "c_moving_obstacle");
  World w0;
  if (!p->wait_until([&] {return gt_pose(*p, w0);}, 10.0)) {
    rep.fail("no /sim/ground_truth");
    rep.save(out);
    rclcpp::shutdown();
    return 1;
  }
  double mx, my, myaw;
  if (!robot_pose(*p, "map", mx, my, myaw)) {rep.fail("no map->base_footprint TF"); rep.save(out); rclcpp::shutdown(); return 1;}
  p->obstacle_hide();
  p->arm_to(kLook, 3.0);
  p->sleep_s(3.5);
  if (std::isfinite(goal_x) && std::isfinite(goal_y)) {
    const double dir = std::atan2(goal_y - my, goal_x - mx);
    const auto r0 = p->navigate(mx + 0.05 * std::cos(dir), my + 0.05 * std::sin(dir), dir, "map", 60.0);
    rep.set("face_goal_outcome", r0.outcome);
    p->sleep_s(1.0);
  }
  gt_pose(*p, w0);
  robot_pose(*p, "map", mx, my, myaw);
  const bool given = std::isfinite(goal_x) && std::isfinite(goal_y);
  const double gx = given ? goal_x : mx + dist * std::cos(myaw), gy = given ? goal_y : my + dist * std::sin(myaw);
  double min_clear = 1e9;
  bool placed = false, left = false;
  double t_place = -1, t_stop = -1, t_left = -1, t_clear = -1, box_x = 0, box_y = 0;
  std::string at_min = "null";
  double min_clear_moving = 1e9, s_box = 0.5, t_box = 0;
  int held = 0;
  std::vector<std::pair<double, double>> path_world;
  const double t0 = p->now_s();
  auto tick = [&]() -> bool {
      World w;
      if (!gt_pose(*p, w)) {return false;}
      const double t = p->now_s();
      const double moved = std::hypot(w.x - w0.x, w.y - w0.y);
      if (mode == "crossing") {
        // 출발점에서 cross_at_m 앞, 왼쪽 0.5 m에서 오른쪽 0.5 m까지 0.1 m/s
        const double cx = w0.x + cross_at * std::cos(w0.yaw), cy = w0.y + cross_at * std::sin(w0.yaw);
        const double nx = -std::sin(w0.yaw), ny = std::cos(w0.yaw);
        if (!placed && moved > 0.10) {placed = true; t_place = t; t_box = t; s_box = 0.5;}
        if (placed && !left) {
          // 실제 물체처럼 로봇을 뚫고 지나가지 않는다: 다음 자리가 로봇과 겹치면 그 자리에서 기다린다
          const double s_next = s_box - 0.1 * (t - t_box);
          t_box = t;
          if (clearance(w, cx + s_next * nx, cy + s_next * ny) > 0.005) {s_box = s_next;} else {++held;}
          const double s = s_box;
          box_x = cx + s * nx;
          box_y = cy + s * ny;
          p->obstacle(box_x, box_y, w0.yaw * 180 / M_PI);
          path_world.push_back({box_x, box_y});
          if (s < -0.5) {p->obstacle_hide(); left = true; t_left = t;}
        }
      } else {
        auto c = p->cmd("out");
        const double v = c ? c->twist.linear.x : 0.0;
        if (!placed && moved > 0.15 && v > sudden_min_v) {
          // 앞판·브래킷 끝(0.18 m) + 0.20 m + 상자 절반
          const double ahead = 0.18 + 0.20 + kHalf;
          box_x = w.x + ahead * std::cos(w.yaw);
          box_y = w.y + ahead * std::sin(w.yaw);
          p->obstacle(box_x, box_y, w.yaw * 180 / M_PI);
          placed = true;
          t_place = t;
        }
        if (placed && t_stop < 0 && std::abs(v) < 0.01 && p->cmd_time("out") > t_place) {t_stop = t;}
        if (placed && t - t_place > 4.0) {return true;}   // 멈춘 걸 확인했으면 목표는 취소
      }
      if (placed && (mode == "sudden" || !left)) {
        const double c = clearance(w, box_x, box_y);
        auto cm = p->cmd("out");
        // 로봇이 움직이는 중(전진·후진 명령 0.02 m/s 넘음)의 간격만 로봇 책임으로 본다.
        // 시험 상자는 물리 없이 경로대로 순간이동해서, 멈춘 로봇 몸으로 지나갈 수 있다(사람이 서 있는 로봇에 부딪히는 경우)
        if (cm && std::abs(cm->twist.linear.x) > 0.02) {min_clear_moving = std::min(min_clear_moving, c);}
        if (c < min_clear) {
          min_clear = c;
          auto cv = p->cmd("out");
          std::ostringstream o;
          o << "{\"t\":" << t - t0 << ",\"robot\":[" << w.x << "," << w.y << "," << w.yaw << "],\"box\":[" << box_x << ","
            << box_y << "],\"v\":" << (cv ? cv->twist.linear.x : 0.0) << "}";
          at_min = o.str();
        }
      }
      // 상자가 떠난 뒤 그 자리(오도메트리)의 치명 칸이 처음 비는 시각
      if (mode == "crossing" && left && t_clear < 0) {
        auto To = p->lookup("odom", "base_footprint", 0.1);
        auto g = p->costmap("local");
        if (To && g) {
          const double oyaw = std::atan2(To->getBasis()[1][0], To->getBasis()[0][0]);
          const double dyaw = oyaw - w.yaw;
          int n = 0;
          for (size_t k = 0; k < path_world.size(); k += 5) {
            const double dx = path_world[k].first - w.x, dy = path_world[k].second - w.y;
            const double ox = To->getOrigin().x() + std::cos(dyaw) * dx - std::sin(dyaw) * dy;
            const double oy = To->getOrigin().y() + std::sin(dyaw) * dx + std::cos(dyaw) * dy;
            const int c = p->lethal_near(*g, ox, oy, 0.08);
            if (c > 0) {n += c;}
          }
          if (n == 0) {t_clear = t;}
        }
      }
      return false;
    };
  const auto r = p->navigate(gx, gy, myaw, "map", 120.0, tick);
  rep.set("nav_outcome", r.outcome);
  rep.set("nav_secs", r.secs);
  rep.set("nav_error_msg", r.error_msg);
  rep.set("min_clearance_m", min_clear);
  rep.set("min_clearance_while_moving_m", min_clear_moving);
  rep.set("box_held_ticks", held);
  rep.set_raw("at_min_clearance", at_min);
  if (!placed) {rep.fail("obstacle never placed (robot did not move?)");}
  if (min_clear_moving < 0.0) {rep.fail("robot drove into the obstacle: clearance " + std::to_string(min_clear_moving) + " m");}
  if (mode == "crossing") {
    if (r.outcome != "succeeded") {rep.fail("goal not reached: " + r.outcome + " " + r.error_msg);}
    // 주행 뒤에도 안 비었으면 5 s 더 지켜본다(주행이 일찍 끝난 경우)
    if (left && t_clear < 0) {
      p->wait_until([&] {tick(); return t_clear >= 0;}, 5.0, 0.2);
    }
    const bool cleared = t_clear >= 0 && t_clear - t_left <= 5.0;
    rep.set("costmap_cleared", cleared);
    rep.set("clear_after_left_s", t_clear >= 0 ? t_clear - t_left : -1.0);
    if (!cleared) {rep.fail("local costmap still marks the obstacle path 5 s after it left");}
  } else {
    rep.set("stop_after_s", t_stop > 0 ? t_stop - t_place : -1.0);
    if (t_stop < 0 || t_stop - t_place > 1.5) {rep.fail("did not stop within 1.5 s");}
    // 상자를 놓은 뒤 정지 시각까지 collision_monitor가 STOP(1)을 냈는지
    bool cm_stop = false;
    std::string seen;
    {
      std::lock_guard<std::mutex> l(cm_mu);
      for (const auto & [tt, a] : cm_events) {
        if (tt < t_place - 0.2) {continue;}
        seen += (seen.empty() ? "" : ",") + a;
        if (a.rfind("1:", 0) == 0 && (t_stop < 0 || tt <= t_stop + 0.2)) {cm_stop = true;}
      }
    }
    rep.set("collision_monitor_states", seen);
    rep.set("stopped_by_collision_monitor", cm_stop);
    if (!cm_stop) {rep.fail("collision_monitor did not report STOP before the robot stopped");}
  }
  rep.set("total_s", p->now_s() - t0);
  p->obstacle_hide();
  rep.save(out);
  p->sleep_s(1.0);
  rclcpp::shutdown();
  return rep.pass() ? 0 : 1;
}
