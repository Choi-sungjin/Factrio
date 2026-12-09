#include "factrio_navigation/nav_check.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>

#include "rosgraph_msgs/msg/clock.hpp"

namespace factrio_navigation::check
{

Polygon footprint_lk()
{
  return {{0.18, 0.095}, {0.18, -0.095}, {0.075, -0.155}, {-0.205, -0.155}, {-0.205, 0.155}, {0.075, 0.155}};
}

Polygon parse_polygon(const std::string & text)
{
  Polygon p;
  std::regex re(R"(\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\])");
  for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) {
    p.push_back({std::stod((*it)[1]), std::stod((*it)[2])});
  }
  return p;
}

bool inside(const Polygon & poly, double x, double y)
{
  bool in = false;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const auto & a = poly[i];
    const auto & b = poly[j];
    if (((a.y > y) != (b.y > y)) && (x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x)) {in = !in;}
  }
  return in;
}

double distance_outside(const Polygon & poly, double x, double y)
{
  if (inside(poly, x, y)) {return 0.0;}
  double best = 1e9;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const double ax = poly[j].x, ay = poly[j].y, bx = poly[i].x, by = poly[i].y;
    const double dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy;
    const double t = L2 > 0 ? std::clamp(((x - ax) * dx + (y - ay) * dy) / L2, 0.0, 1.0) : 0.0;
    best = std::min(best, std::hypot(x - (ax + t * dx), y - (ay + t * dy)));
  }
  return best;
}

std::string json_escape(const std::string & s)
{
  std::string o;
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\t': o += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {o += ' ';} else {o += c;}
    }
  }
  return o;
}

Report::Report(std::string name)
: name_(std::move(name)) {}

void Report::set(const std::string & key, double v)
{
  std::ostringstream o;
  if (std::isfinite(v)) {o << v;} else {o << "null";}
  kv_.push_back({key, o.str()});
}
void Report::set(const std::string & key, int v) {kv_.push_back({key, std::to_string(v)});}
void Report::set(const std::string & key, bool v) {kv_.push_back({key, v ? "true" : "false"});}
void Report::set(const std::string & key, const std::string & v) {kv_.push_back({key, "\"" + json_escape(v) + "\""});}
void Report::set_raw(const std::string & key, const std::string & json) {kv_.push_back({key, json});}
void Report::fail(const std::string & why) {pass_ = false; why_.push_back(why);}

std::string Report::json() const
{
  std::ostringstream o;
  o << "{\"check\":\"" << json_escape(name_) << "\",\"pass\":" << (pass_ ? "true" : "false") << ",\"why\":[";
  for (size_t i = 0; i < why_.size(); ++i) {o << (i ? "," : "") << "\"" << json_escape(why_[i]) << "\"";}
  o << "]";
  for (auto & [k, v] : kv_) {o << ",\"" << json_escape(k) << "\":" << v;}
  o << "}";
  return o.str();
}

void Report::save(const std::string & path) const
{
  const auto j = json();
  std::cout << j << std::endl;
  if (!path.empty()) {std::ofstream(path, std::ios::app) << j << "\n";}
}

// ---------------------------------------------------------------- Probe
Probe::Probe(const std::string & name, const rclcpp::NodeOptions & opt)
: rclcpp::Node(name, opt)
{
  tf_buf_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_buf_->setUsingDedicatedThread(true);   // start()의 실행기 스레드가 /tf를 받는다
  tf_lis_ = std::make_shared<tf2_ros::TransformListener>(*tf_buf_, this, false);
  const auto sq = rclcpp::SensorDataQoS();
  for (auto [key, topic] : std::vector<std::pair<std::string, std::string>>{{"raw", "/scan"}, {"filtered", "/scan_filtered"}}) {
    subs_.push_back(create_subscription<sensor_msgs::msg::LaserScan>(topic, sq,
      [this, key = key](sensor_msgs::msg::LaserScan::SharedPtr m) {
        std::lock_guard<std::mutex> l(mu_); scans_[key] = m; ++scan_n_[key];
      }));
  }
  const auto latched = rclcpp::QoS(1).transient_local().reliable();
  for (auto [key, topic] : std::vector<std::pair<std::string, std::string>>{
      {"local", "/local_costmap/costmap"}, {"global", "/global_costmap/costmap"}, {"map", "/map"}}) {
    subs_.push_back(create_subscription<nav_msgs::msg::OccupancyGrid>(topic, key == "local" ? rclcpp::QoS(1) : latched,
      [this, key = key](nav_msgs::msg::OccupancyGrid::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); grids_[key] = m;}));
  }
  for (auto [key, topic] : std::vector<std::pair<std::string, std::string>>{
      {"out", "/cmd_vel"}, {"mux", "/cmd_vel_mux"}, {"nav", "/cmd_vel_nav_smoothed"}, {"mission", "/cmd_vel_mission"}}) {
    subs_.push_back(create_subscription<geometry_msgs::msg::TwistStamped>(topic, 20,
      [this, key = key](geometry_msgs::msg::TwistStamped::SharedPtr m) {
        std::lock_guard<std::mutex> l(mu_); cmds_[key] = m; cmd_t_[key] = get_clock()->now().seconds();
      }));
  }
  subs_.push_back(create_subscription<nav_msgs::msg::Odometry>("/odom", 20,
    [this](nav_msgs::msg::Odometry::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); odom_ = m;}));
  subs_.push_back(create_subscription<nav_msgs::msg::Odometry>("/sim/ground_truth", 20,
    [this](nav_msgs::msg::Odometry::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); gt_ = m;}));
  subs_.push_back(create_subscription<sensor_msgs::msg::JointState>("/joint_states", 20,
    [this](sensor_msgs::msg::JointState::SharedPtr m) {
      std::lock_guard<std::mutex> l(mu_);
      for (size_t k = 0; k < m->name.size() && k < m->position.size(); ++k) {joints_[m->name[k]] = m->position[k];}
    }));
  for (auto topic : {"/brain_mission/nav_test_result", "/brain_mission/pick_test_result"}) {
    subs_.push_back(create_subscription<std_msgs::msg::String>(topic, 10,
      [this, t = std::string(topic)](std_msgs::msg::String::SharedPtr m) {
        std::lock_guard<std::mutex> l(mu_);
        strings_[t] = m->data;
      }));
  }
  arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>("/arm_controller/joint_trajectory", 10);
  obs_pub_ = create_publisher<geometry_msgs::msg::PointStamped>("/sim/obstacle", 5);
  nav_ = rclcpp_action::create_client<nav2_msgs::action::NavigateToPose>(this, "navigate_to_pose");
}

Probe::~Probe()
{
  if (exec_) {exec_->cancel();}
  if (spin_.joinable()) {spin_.join();}
}

void Probe::start()
{
  exec_ = std::make_shared<rclcpp::executors::MultiThreadedExecutor>(rclcpp::ExecutorOptions(), 2);
  exec_->add_node(shared_from_this());
  spin_ = std::thread([this]() {exec_->spin();});
  // 시뮬 시간이면 첫 /clock을 받을 때까지 기다린다(시각 0에서 잰 대기 시간이 첫 /clock에 바로 시간 초과로 끝나던 문제)
  for (int k = 0; k < 200 && get_clock()->now().nanoseconds() == 0; ++k) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

double Probe::now_s() {return get_clock()->now().seconds();}

void Probe::sleep_s(double s)
{
  const double t0 = now_s();
  // 시뮬 시계가 아직 안 왔으면(0) 벽시계로라도 기다린다
  while (rclcpp::ok()) {
    const double t = now_s();
    if (t0 > 0 && t - t0 >= s) {break;}
    if (t0 <= 0) {std::this_thread::sleep_for(std::chrono::duration<double>(s)); break;}
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

bool Probe::wait_until(const std::function<bool()> & cond, double timeout_s, double poll_s)
{
  const double t0 = now_s();
  while (rclcpp::ok()) {
    if (cond()) {return true;}
    if (now_s() - t0 > timeout_s) {return false;}
    sleep_s(poll_s);
  }
  return false;
}

std::optional<tf2::Transform> Probe::lookup(const std::string & target, const std::string & source, double timeout_s)
{
  try {
    const auto t = tf_buf_->lookupTransform(target, source, tf2::TimePointZero,
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(timeout_s)));
    tf2::Transform tr;
    tr.setOrigin({t.transform.translation.x, t.transform.translation.y, t.transform.translation.z});
    tr.setRotation({t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w});
    return tr;
  } catch (const std::exception &) {
    return std::nullopt;
  }
}

sensor_msgs::msg::LaserScan::SharedPtr Probe::scan(const std::string & w) {std::lock_guard<std::mutex> l(mu_); return scans_[w];}
int Probe::scan_count(const std::string & w) {std::lock_guard<std::mutex> l(mu_); return scan_n_[w];}
nav_msgs::msg::OccupancyGrid::SharedPtr Probe::costmap(const std::string & w)
{
  std::lock_guard<std::mutex> l(mu_);
  return grids_[w];
}
geometry_msgs::msg::TwistStamped::SharedPtr Probe::cmd(const std::string & w)
{
  std::lock_guard<std::mutex> l(mu_);
  return cmds_[w];
}
double Probe::cmd_time(const std::string & w) {std::lock_guard<std::mutex> l(mu_); return cmd_t_.count(w) ? cmd_t_[w] : -1.0;}
nav_msgs::msg::Odometry::SharedPtr Probe::odom() {std::lock_guard<std::mutex> l(mu_); return odom_;}
nav_msgs::msg::Odometry::SharedPtr Probe::ground_truth() {std::lock_guard<std::mutex> l(mu_); return gt_;}
std::map<std::string, double> Probe::joints() {std::lock_guard<std::mutex> l(mu_); return joints_;}

int Probe::scan_points_in(const sensor_msgs::msg::LaserScan & s, const Polygon & fp, double margin, double * nearest)
{
  auto T = lookup("base_footprint", s.header.frame_id, 0.3);
  if (!T) {return -1;}
  int n = 0;
  double best = 1e9;
  for (size_t k = 0; k < s.ranges.size(); ++k) {
    const double r = s.ranges[k];
    if (!std::isfinite(r) || r < s.range_min || r > s.range_max) {continue;}
    const double a = s.angle_min + k * s.angle_increment;
    const tf2::Vector3 p = (*T) * tf2::Vector3(r * std::cos(a), r * std::sin(a), 0.0);
    const double d = distance_outside(fp, p.x(), p.y());
    best = std::min(best, d);
    if (d <= margin) {++n;}
  }
  if (nearest) {*nearest = best;}
  return n;
}

int Probe::lethal_in(const nav_msgs::msg::OccupancyGrid & g, const Polygon & fp, double margin)
{
  auto T = lookup("base_footprint", g.header.frame_id, 0.3);
  if (!T) {return -1;}
  int n = 0;
  const auto & info = g.info;
  for (unsigned j = 0; j < info.height; ++j) {
    for (unsigned i = 0; i < info.width; ++i) {
      if (g.data[j * info.width + i] < 100) {continue;}
      const double x = info.origin.position.x + (i + 0.5) * info.resolution;
      const double y = info.origin.position.y + (j + 0.5) * info.resolution;
      const tf2::Vector3 p = (*T) * tf2::Vector3(x, y, 0.0);
      if (distance_outside(fp, p.x(), p.y()) <= margin) {++n;}
    }
  }
  return n;
}

int Probe::lethal_near(const nav_msgs::msg::OccupancyGrid & g, double x, double y, double r)
{
  int n = 0;
  const auto & info = g.info;
  for (unsigned j = 0; j < info.height; ++j) {
    for (unsigned i = 0; i < info.width; ++i) {
      if (g.data[j * info.width + i] < 100) {continue;}
      const double cx = info.origin.position.x + (i + 0.5) * info.resolution;
      const double cy = info.origin.position.y + (j + 0.5) * info.resolution;
      if (std::hypot(cx - x, cy - y) <= r) {++n;}
    }
  }
  return n;
}

Probe::NavResult Probe::navigate(double x, double y, double yaw, const std::string & frame, double timeout_s,
  const std::function<bool()> & on_tick)
{
  NavResult r;
  if (!nav_->wait_for_action_server(std::chrono::seconds(5))) {r.outcome = "no_server"; return r;}
  nav2_msgs::action::NavigateToPose::Goal goal;
  goal.pose.header.frame_id = frame;
  goal.pose.pose.position.x = x;
  goal.pose.pose.position.y = y;
  goal.pose.pose.orientation.z = std::sin(yaw / 2);
  goal.pose.pose.orientation.w = std::cos(yaw / 2);
  // 스택을 막 띄운 직후에는 bt_navigator가 목표를 거절할 수 있다 → 2 s 간격으로 3번까지 다시 보낸다
  rclcpp_action::ClientGoalHandle<nav2_msgs::action::NavigateToPose>::SharedPtr gh;
  for (int attempt = 0; attempt < 3 && !gh; ++attempt) {
    if (attempt) {sleep_s(2.0);}
    auto fut = nav_->async_send_goal(goal);
    if (fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {gh = fut.get();}
  }
  if (!gh) {r.outcome = "rejected"; return r;}
  auto res = nav_->async_get_result(gh);
  const double t0 = now_s();
  while (res.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready) {
    if (on_tick && on_tick()) {nav_->async_cancel_goal(gh);}
    if (now_s() - t0 > timeout_s) {
      nav_->async_cancel_goal(gh);
      r.outcome = "timeout";
      r.secs = now_s() - t0;
      return r;
    }
  }
  const auto w = res.get();
  r.secs = now_s() - t0;
  r.outcome = w.code == rclcpp_action::ResultCode::SUCCEEDED ? "succeeded" :
    w.code == rclcpp_action::ResultCode::CANCELED ? "canceled" : "aborted";
  if (w.result) {r.error_code = w.result->error_code; r.error_msg = w.result->error_msg;}
  return r;
}

void Probe::arm_path(const std::vector<std::vector<double>> & qs, const std::vector<double> & times)
{
  trajectory_msgs::msg::JointTrajectory t;
  t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
  for (size_t k = 0; k < qs.size(); ++k) {
    trajectory_msgs::msg::JointTrajectoryPoint p;
    p.positions = qs[k];
    p.time_from_start = rclcpp::Duration::from_seconds(times[k]);
    t.points.push_back(p);
  }
  arm_pub_->publish(t);
}

void Probe::arm_to(const std::vector<double> & q, double secs) {arm_path({q}, {secs});}

void Probe::obstacle(double x, double y, double yaw_deg)
{
  geometry_msgs::msg::PointStamped m;
  m.header.frame_id = "world";
  m.point.x = x;
  m.point.y = y;
  // 트윈 규약: z < 0이면 "숨기기"라 방향은 0~360°로 보낸다(음수 방향이 숨기기로 처리되던 문제)
  m.point.z = std::fmod(std::fmod(yaw_deg, 360.0) + 360.0, 360.0);
  obs_pub_->publish(m);
}

void Probe::obstacle_hide()
{
  geometry_msgs::msg::PointStamped m;
  m.point.z = -1.0;
  obs_pub_->publish(m);
}

void Probe::publish_twist(const std::string & topic, double v, double w)
{
  auto & p = twist_pubs_[topic];
  if (!p) {p = create_publisher<geometry_msgs::msg::TwistStamped>(topic, 10);}
  geometry_msgs::msg::TwistStamped m;
  m.header.stamp = get_clock()->now();
  m.header.frame_id = "base_footprint";
  m.twist.linear.x = v;
  m.twist.angular.z = w;
  p->publish(m);
}

void Probe::publish_string(const std::string & topic, const std::string & data)
{
  auto & p = str_pubs_[topic];
  if (!p) {p = create_publisher<std_msgs::msg::String>(topic, 10);}
  std_msgs::msg::String m;
  m.data = data;
  p->publish(m);
}

void Probe::clear_string(const std::string & topic)
{
  std::lock_guard<std::mutex> l(mu_);
  strings_.erase(topic);
}

std::optional<std::string> Probe::wait_string(const std::string & topic, double timeout_s)
{
  std::optional<std::string> out;
  wait_until([&] {
      std::lock_guard<std::mutex> l(mu_);
      auto it = strings_.find(topic);
      if (it != strings_.end()) {out = it->second; return true;}
      return false;
    }, timeout_s, 0.1);
  return out;
}

}  // namespace factrio_navigation::check
