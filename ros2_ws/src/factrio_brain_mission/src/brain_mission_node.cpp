// 두뇌 미션 노드(brain_mission_node): PA18 실물에서 두뇌 v5(PC 로컬 Qwen, learning/brain/brain_server.py)가
// 기술을 하나씩 고르면 수행하고, 결과를 보고 다시 묻는다(Isaac 경기장 arena_chat과 같은 닫힌 고리). 클라우드 API 없음.
//
//   /brain/instruction (std_msgs/String) 한국어 명령 → 두뇌 /v1/turn ↔ 기술 수행 … → /brain/reply(답·보고)
//   기술(1단계): survey·look_around(제자리 돌며 깊이로 바닥 물체 찾기 → PC SmolVLM2로 종류 판별),
//                scan_bins(차체 Pi 카메라 AprilTag 30·31·32), find(물체 앞으로), goto(시작·가운데·수거함 앞), wait
//                sort·pick·place는 2단계(지금은 "준비 안 됨"으로 두뇌에 알림)
//   주행: /scan 라이다를 오도메트리 격자(4 cm, 본 장애물 memory_s초 기억)에 쌓고 차체 반경만큼 부풀려 A* →
//         경로를 따라가다 앞이 막히면 미리 멈추고 다시 계획, 길이 없으면 장애물이 사라질 때까지 기다렸다가 다시 확인
//   dry_run(기본 true): /cmd_vel·팔 명령을 내지 않고 경로·인식만 계산
//   멈춤: /brain/instruction에 "멈춰·정지·그만" 또는 /brain_mission/cancel

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "factrio_brain_mission/arm_ik.hpp"
#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_interfaces/msg/run_event.hpp"

using namespace std::chrono_literals;
using nlohmann::json;

namespace
{
size_t write_cb(char * p, size_t s, size_t n, void * u)
{
  static_cast<std::string *>(u)->append(p, s * n);
  return s * n;
}

double wrap(double a) {return std::atan2(std::sin(a), std::cos(a));}

// ROS 바이트 배열 → OpenCV 디코드
template<class V>
cv::Mat decode(V & data, int flags)
{
  if (data.empty()) {return cv::Mat();}
  return cv::imdecode(cv::Mat(1, static_cast<int>(data.size()), CV_8UC1, data.data()), flags);
}

std::string b64(const std::vector<uchar> & in)
{
  static const char * t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  int val = 0, bits = -6;
  for (uchar c : in) {
    val = (val << 8) + c;
    bits += 8;
    while (bits >= 0) {out.push_back(t[(val >> bits) & 0x3F]); bits -= 6;}
  }
  if (bits > -6) {out.push_back(t[((val << 8) >> (bits + 8)) & 0x3F]);}
  while (out.size() % 4) {out.push_back('=');}
  return out;
}

struct Item
{
  std::string kind;
  double x{0}, y{0};      // odom
  bool lying{false};
  double height{0};
  double axis{0};          // 누운 물체의 긴 축 방향(오도메트리 rad)
  std::string state{"floor"};
  std::string result;      // 분리수거 결과(correct·pick_failed·…)
  int tag{0};
};

struct Pose {double x{0}, y{0}, yaw{0};};

constexpr double kRes = 0.04;     // 격자 4 cm
constexpr int kN = 200;           // 8 m × 8 m, 원점(오도메트리 0,0) 가운데
}  // namespace

class BrainMission : public rclcpp::Node
{
public:
  BrainMission()
  : Node("brain_mission_node"), tf_buf_(get_clock()), tf_lis_(tf_buf_)
  {
    url_ = declare_parameter<std::string>("brain_url", "");
    if (url_.empty()) {
      const char * v = std::getenv("FACTRIO_BRAIN_URL");
      url_ = (v && *v) ? v : "http://localhost:47620";
    }
    dry_run_ = declare_parameter<bool>("dry_run", true);
    memory_s_ = declare_parameter<double>("memory_s", 20.0);
    inflate_m_ = declare_parameter<double>("inflate_m", 0.20);
    vmax_ = declare_parameter<double>("max_linear", 0.08);
    wmax_ = declare_parameter<double>("max_angular", 0.6);
    stop_m_ = declare_parameter<double>("stop_margin_m", 0.12);      // 차체 앞 모서리에서 이만큼 안에 장애물이면 미리 멈춤
    wait_s_ = declare_parameter<double>("wait_s", 150.0);
    tag_m_ = declare_parameter<double>("tag_size_m", 0.048);
    max_turns_ = declare_parameter<int>("max_turns", 8);
    grasp_x_ = declare_parameter<double>("grasp_x_m", 0.22);          // 집을 때 물체 중심의 base_link x
    approach_m_ = declare_parameter<double>("approach_m", 0.30);       // 집기 전 멈추는 거리(물체 중심에서)
    grip_open_ = declare_parameter<double>("gripper_open_m", 0.019);
    grip_closed_ = declare_parameter<double>("gripper_closed_m", -0.0084);
    hold_margin_ = declare_parameter<double>("holding_margin_m", 0.003); // 닫힌 값보다 이만큼 더 열려 있으면 쥔 것
    place_x_ = declare_parameter<double>("place_x_m", 0.24);
    place_z_ = declare_parameter<double>("place_z_m", 0.24);
    bin_gap_m_ = declare_parameter<double>("bin_gap_m", 0.05);        // 넣기 전 차체 앞 모서리와 수거함 사이
    arm_vel_ = declare_parameter<double>("arm_max_vel_rad_s", 0.5);
    {
      factrio_brain_mission::ArmGeometry g;                           // PA18 관절 한계(arm_positions.xacro, 손목 카메라 브래킷 −1.30)
      g.limits = {{{-3.1415, 3.14}, {-2.0755, 1.8545}, {-2.0417, 1.5708}, {-1.30, 2.1813}}};
      ik_ = factrio_brain_mission::ArmIk(g);
    }
    hit_t_.assign(kN * kN, -1e9);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    auto sq = rclcpp::SensorDataQoS();
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>("/scan", sq,
        [this](sensor_msgs::msg::LaserScan::SharedPtr m) {on_scan(m);});
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>("/odom", 20,
        [this](nav_msgs::msg::Odometry::SharedPtr m) {
          tf2::Quaternion q(m->pose.pose.orientation.x, m->pose.pose.orientation.y, m->pose.pose.orientation.z,
          m->pose.pose.orientation.w);
          double r, p, y;
          tf2::Matrix3x3(q).getRPY(r, p, y);
          std::lock_guard<std::mutex> l(mu_);
          pose_ = {m->pose.pose.position.x, m->pose.pose.position.y, y};
          have_odom_ = true;
          odom_t_ = std::chrono::steady_clock::now();
        });
    rgbd_sub_ = create_subscription<factrio_interfaces::msg::RgbdFrame>("/rgbd/frame", sq,
        [this](factrio_interfaces::msg::RgbdFrame::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); rgbd_ = m; rgbd_t_ = now_s();});
    body_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>("/body_cam/image_raw/compressed", sq,
        [this](sensor_msgs::msg::CompressedImage::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); body_ = m; body_t_ = now_s();});
    binfo_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>("/body_cam/camera_info", sq,
        [this](sensor_msgs::msg::CameraInfo::SharedPtr m) {std::lock_guard<std::mutex> l(mu_); binfo_ = m;});
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>("/joint_states", sq,
        [this](sensor_msgs::msg::JointState::SharedPtr m) {
          std::lock_guard<std::mutex> l(mu_);
          for (size_t k = 0; k < m->name.size() && k < m->position.size(); ++k) {
            const auto & n = m->name[k];
            if (n.size() == 6 && n.rfind("joint", 0) == 0 && n[5] >= '1' && n[5] <= '4') {q_[n[5] - '1'] = m->position[k]; have_q_ = true;}
            if (n == "gripper_left_joint") {grip_q_ = m->position[k];}
          }
        });
    instr_sub_ = create_subscription<std_msgs::msg::String>("/brain/instruction", 10,
        [this](std_msgs::msg::String::SharedPtr m) {on_instruction(m->data);});
    cancel_sub_ = create_subscription<std_msgs::msg::Empty>("/brain_mission/cancel", 10,
        [this](std_msgs::msg::Empty::SharedPtr) {cancel_ = true;});
    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/cmd_vel", 10);
    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>("/arm_controller/joint_trajectory", 10);
    grip_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>("/gripper_controller/joint_trajectory", 10);
    reply_pub_ = create_publisher<std_msgs::msg::String>("/brain/reply", 10);
    event_pub_ = create_publisher<factrio_interfaces::msg::RunEvent>("/brain_mission/events", 20);
    RCLCPP_INFO(get_logger(), "brain_mission_node ready (brain=%s, dry_run=%s)", url_.c_str(), dry_run_ ? "true" : "false");
  }

  ~BrainMission() override
  {
    cancel_ = true;
    if (worker_.joinable()) {worker_.join();}
    stop_base();
  }

private:
  // ---------------------------------------------------------------- 공용
  double now_s() {return get_clock()->now().seconds();}

  Pose pose()
  {
    std::lock_guard<std::mutex> l(mu_);
    return pose_;
  }

  void event(const std::string & st, const std::string & why)
  {
    factrio_interfaces::msg::RunEvent e;
    e.header.stamp = get_clock()->now();
    e.run_id = run_id_;
    e.state = st;
    e.reason = why;
    event_pub_->publish(e);
    RCLCPP_INFO(get_logger(), "[%s] %s", st.c_str(), why.c_str());
  }

  void reply(const std::string & t)
  {
    if (t.empty()) {return;}
    std_msgs::msg::String m;
    m.data = t;
    reply_pub_->publish(m);
    RCLCPP_INFO(get_logger(), "[REPLY] %s", t.c_str());
  }

  bool http(const std::string & path, const json & body, json & out, long timeout_s = 60)
  {
    CURL * c = curl_easy_init();
    if (!c) {return false;}
    std::string resp, payload = body.dump(), full = url_ + path;
    curl_slist * h = curl_slist_append(nullptr, "Content-Type: application/json");
    curl_easy_setopt(c, CURLOPT_URL, full.c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &resp);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, timeout_s);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 5L);
    const CURLcode rc = curl_easy_perform(c);
    long st = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
    curl_slist_free_all(h);
    curl_easy_cleanup(c);
    if (rc != CURLE_OK || st != 200) {
      RCLCPP_ERROR(get_logger(), "brain %s: %s HTTP %ld %s", path.c_str(), curl_easy_strerror(rc), st, resp.substr(0, 160).c_str());
      return false;
    }
    try {out = json::parse(resp);} catch (...) {return false;}
    return true;
  }

  // ---------------------------------------------------------------- 라이다 격자
  bool cell(double x, double y, int & i, int & j)
  {
    i = static_cast<int>(std::floor(x / kRes)) + kN / 2;
    j = static_cast<int>(std::floor(y / kRes)) + kN / 2;
    return i >= 0 && j >= 0 && i < kN && j < kN;
  }

  void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr & m)
  {
    Pose p;
    {
      std::lock_guard<std::mutex> l(mu_);
      if (!have_odom_) {return;}
      p = pose_;
      scan_ = m;
    }
    const double t = now_s();
    const double lx = p.x - 0.036 * std::cos(p.yaw), ly = p.y - 0.036 * std::sin(p.yaw);   // base_scan(-0.036, 0)
    std::lock_guard<std::mutex> l(grid_mu_);
    for (size_t k = 0; k < m->ranges.size(); ++k) {
      const double r = m->ranges[k];
      if (!std::isfinite(r) || r < 0.12 || r > 3.5) {continue;}
      const double a = p.yaw + m->angle_min + k * m->angle_increment;
      int i, j;
      if (cell(lx + r * std::cos(a), ly + r * std::sin(a), i, j)) {hit_t_[j * kN + i] = t;}
    }
  }

  // 차체 반경만큼 부풀린 점유 격자(지금 서 있는 자리는 비움)
  std::vector<uint8_t> occupancy(const Pose & p)
  {
    std::vector<uint8_t> raw(kN * kN, 0), occ(kN * kN, 0);
    const double t = now_s();
    {
      std::lock_guard<std::mutex> l(grid_mu_);
      for (int k = 0; k < kN * kN; ++k) {raw[k] = (t - hit_t_[k]) < memory_s_;}
    }
    const int rr = static_cast<int>(std::ceil(inflate_m_ / kRes));
    std::vector<std::pair<int, int>> disk;
    for (int di = -rr; di <= rr; ++di) {
      for (int dj = -rr; dj <= rr; ++dj) {
        if (di * di + dj * dj <= rr * rr) {disk.emplace_back(di, dj);}
      }
    }
    for (int j = 0; j < kN; ++j) {
      for (int i = 0; i < kN; ++i) {
        if (!raw[j * kN + i]) {continue;}
        for (auto [di, dj] : disk) {
          const int a = i + di, b = j + dj;
          if (a >= 0 && b >= 0 && a < kN && b < kN) {occ[b * kN + a] = 1;}
        }
      }
    }
    int ci, cj;
    if (cell(p.x, p.y, ci, cj)) {
      const int cr = static_cast<int>(std::ceil(0.22 / kRes));
      for (int di = -cr; di <= cr; ++di) {
        for (int dj = -cr; dj <= cr; ++dj) {
          const int a = ci + di, b = cj + dj;
          if (di * di + dj * dj <= cr * cr && a >= 0 && b >= 0 && a < kN && b < kN) {occ[b * kN + a] = 0;}
        }
      }
    }
    return occ;
  }

  // 목표점에서 standoff 거리 고리(±4 cm) 중 빈 칸까지 A*. → 오도메트리 경유점(빈 벡터면 길 없음)
  std::vector<std::pair<double, double>> plan(const Pose & p, double tx, double ty, double standoff)
  {
    const auto occ = occupancy(p);
    int si, sj;
    if (!cell(p.x, p.y, si, sj)) {return {};}
    auto goal = [&](int i, int j) {
        const double x = (i - kN / 2 + 0.5) * kRes, y = (j - kN / 2 + 0.5) * kRes;
        const double d = std::hypot(x - tx, y - ty);
        return standoff > 0 ? std::abs(d - standoff) <= 0.04 : d <= 0.05;
      };
    std::vector<double> dist(kN * kN, 1e18);
    std::vector<int> prev(kN * kN, -1);
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    dist[sj * kN + si] = 0;
    pq.push({0, sj * kN + si});
    int end = -1;
    while (!pq.empty()) {
      auto [d, c] = pq.top();
      pq.pop();
      if (d > dist[c]) {continue;}
      const int i = c % kN, j = c / kN;
      if (goal(i, j) && !occ[c]) {end = c; break;}
      for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
          if (!di && !dj) {continue;}
          const int a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= kN || b >= kN) {continue;}
          const int n = b * kN + a;
          if (occ[n]) {continue;}
          const double nd = d + std::hypot(di, dj);
          if (nd < dist[n]) {dist[n] = nd; prev[n] = c; pq.push({nd, n});}
        }
      }
    }
    if (end < 0) {return {};}
    std::vector<int> cells;
    for (int c = end; c >= 0; c = prev[c]) {cells.push_back(c);}
    std::reverse(cells.begin(), cells.end());
    auto clear = [&](int a, int b) {                         // 두 칸 사이 직선이 비었는지
        const int ai = a % kN, aj = a / kN, bi = b % kN, bj = b / kN;
        const int k = std::max({std::abs(bi - ai), std::abs(bj - aj), 1});
        for (int s = 0; s <= k; ++s) {
          const int x = ai + (bi - ai) * s / k, y = aj + (bj - aj) * s / k;
          if (occ[y * kN + x]) {return false;}
        }
        return true;
      };
    std::vector<std::pair<double, double>> pts;
    size_t i = 0;
    while (i + 1 < cells.size()) {
      size_t j = cells.size() - 1;
      while (j > i + 1 && !clear(cells[i], cells[j])) {--j;}
      pts.emplace_back((cells[j] % kN - kN / 2 + 0.5) * kRes, (cells[j] / kN - kN / 2 + 0.5) * kRes);
      i = j;
    }
    return pts;
  }

  // ---------------------------------------------------------------- 주행
  void twist(double v, double w)
  {
    if (dry_run_) {return;}
    geometry_msgs::msg::TwistStamped t;
    t.header.stamp = get_clock()->now();
    t.header.frame_id = "base_link";
    t.twist.linear.x = v;
    t.twist.angular.z = w;
    cmd_pub_->publish(t);
  }

  void stop_base()
  {
    for (int k = 0; k < 3; ++k) {twist(0, 0); std::this_thread::sleep_for(30ms);}
  }

  // 차체 앞 모서리(0.125 m)에서 margin 안, 폭 ±0.19 m에 라이다 점이 있으면 true
  bool front_blocked(double margin)
  {
    sensor_msgs::msg::LaserScan::SharedPtr s;
    {
      std::lock_guard<std::mutex> l(mu_);
      s = scan_;
    }
    if (!s) {return false;}
    for (size_t k = 0; k < s->ranges.size(); ++k) {
      const double r = s->ranges[k];
      if (!std::isfinite(r) || r < 0.12) {continue;}
      const double a = s->angle_min + k * s->angle_increment;
      const double x = -0.036 + r * std::cos(a), y = r * std::sin(a);
      if (x > 0.10 && x < 0.125 + margin && std::abs(y) < 0.19) {return true;}
    }
    return false;
  }

  bool rotate_to(double yaw, double tol = 0.06)
  {
    if (dry_run_) {return true;}
    const auto t0 = std::chrono::steady_clock::now();
    while (!cancel_ && std::chrono::steady_clock::now() - t0 < 15s) {
      if (!odom_fresh()) {event("NAV_ERROR", "odometry stale; stopping"); break;}
      const double e = wrap(yaw - pose().yaw);
      if (std::abs(e) < tol) {break;}
      twist(0, std::clamp(1.5 * e, -wmax_, wmax_));
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    return !cancel_;
  }

  // 목표까지 A* 경로를 따라감. 앞이 막히면 멈추고 다시 계획, 길이 없으면 기다렸다가 다시. → "ok" | "no_path" | "blocked" | "cancelled"
  std::string navigate(double tx, double ty, double standoff, int & estops, json & info)
  {
    const auto t_start = std::chrono::steady_clock::now();
    double waited = 0;
    int replans = 0;
    while (!cancel_) {
      const Pose p = pose();
      if (std::hypot(p.x - tx, p.y - ty) <= standoff + 0.05) {info["replans"] = replans; return "ok";}
      auto pts = plan(p, tx, ty, standoff);
      if (pts.empty()) {
        if (waited >= wait_s_) {info["waited_s"] = waited; return occupancy_static_blocked() ? "no_path" : "blocked";}
        if (waited == 0) {event("NAV_WAIT", "no path; waiting for the obstacle to clear");}
        stop_base();
        std::this_thread::sleep_for(1s);
        waited += 1.0;
        continue;
      }
      info["path_points"] = pts.size();
      if (dry_run_) {
        json path = json::array();
        for (auto & q : pts) {path.push_back({std::round(q.first * 1000) / 1000, std::round(q.second * 1000) / 1000});}
        info["path"] = path;
        event("NAV_PLAN", "dry_run path " + std::to_string(pts.size()) + " points to (" + std::to_string(tx).substr(0, 5) +
          ", " + std::to_string(ty).substr(0, 5) + ")");
        return "ok";
      }
      bool replan = false;
      for (size_t k = 0; k < pts.size() && !cancel_ && !replan; ++k) {
        const auto [wx, wy] = pts[k];
        const auto t_seg = std::chrono::steady_clock::now();
        while (!cancel_) {
          if (!odom_fresh()) {stop_base(); event("NAV_ERROR", "odometry stale; stopping"); info["error"] = "odom stale"; return "blocked";}
          const Pose q = pose();
          const double dx = wx - q.x, dy = wy - q.y, d = std::hypot(dx, dy);
          if (d < 0.05) {break;}
          const double e = wrap(std::atan2(dy, dx) - q.yaw);
          double v = std::abs(e) > 0.4 ? 0.0 : std::min(vmax_, 0.6 * d + 0.03);
          if (v > 0 && front_blocked(stop_m_)) {                  // 비상 정지 전에 미리 멈추고 다시 계획
            stop_base();
            ++estops;
            event("NAV_STOP", "obstacle ahead; replanning");
            std::this_thread::sleep_for(700ms);
            replan = true;
            break;
          }
          twist(v, std::clamp(1.5 * e, -wmax_, wmax_));
          std::this_thread::sleep_for(50ms);
          if (std::chrono::steady_clock::now() - t_seg > 30s) {replan = true; break;}
        }
      }
      stop_base();
      if (!replan) {info["replans"] = replans; return "ok";}     // 계획한 경로 끝(목표 고리)까지 왔으면 도착
      ++replans;
      if (std::chrono::steady_clock::now() - t_start > 180s) {info["replans"] = replans; return "blocked";}
    }
    stop_base();
    return "cancelled";
  }

  bool occupancy_static_blocked() {return true;}   // 동적·정적 구분은 아직 없음(기다린 뒤에도 길이 없으면 경로 없음)

  // ---------------------------------------------------------------- 인식
  std::optional<tf2::Transform> tf_to_base(const std::string & frame)
  {
    try {
      const auto t = tf_buf_.lookupTransform("base_link", frame, tf2::TimePointZero, 200ms);
      tf2::Transform tr;
      tr.setOrigin({t.transform.translation.x, t.transform.translation.y, t.transform.translation.z});
      tr.setRotation({t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w});
      return tr;
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "tf %s->base_link: %s", frame.c_str(), e.what());
      return std::nullopt;
    }
  }

  factrio_interfaces::msg::RgbdFrame::SharedPtr fresh_rgbd(double after_s, double timeout = 3.0)
  {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(timeout)) {
      {
        std::lock_guard<std::mutex> l(mu_);
        if (rgbd_ && rgbd_t_ >= after_s) {return rgbd_;}
      }
      std::this_thread::sleep_for(50ms);
    }
    std::lock_guard<std::mutex> l(mu_);
    return rgbd_;
  }

  // 깊이로 바닥 위 물체 덩어리를 찾고, 잘라 낸 영상을 PC SmolVLM2에 물어 종류를 정한다
  std::vector<Item> detect_trash(json & dbg, bool classify = true)
  {
    std::vector<Item> out;
    auto f = fresh_rgbd(now_s() + 0.1);
    if (!f) {dbg["error"] = "no /rgbd/frame"; return out;}
    cv::Mat color = decode(f->color.data, cv::IMREAD_COLOR);
    cv::Mat depth = decode(f->depth.data, cv::IMREAD_UNCHANGED);
    if (color.empty() || depth.empty()) {dbg["error"] = "decode failed"; return out;}
    const std::string frame = f->camera_info.header.frame_id.empty() ? "camera_color_optical_frame" : f->camera_info.header.frame_id;
    auto T = tf_to_base(frame);
    if (!T) {dbg["error"] = "no tf " + frame; return out;}
    const double sx = static_cast<double>(depth.cols) / color.cols;
    const auto & K = f->camera_info.k;
    const double fx = K[0] * sx, fy = K[4] * sx, cx = K[2] * sx, cy = K[5] * sx;
    if (fx <= 0) {dbg["error"] = "no intrinsics"; return out;}
    // 3 cm 칸에 점을 모은다
    const double cr = 0.03;
    struct Cell {int n{0}; double sx{0}, sy{0}, zmax{0}; int u0{1 << 20}, v0{1 << 20}, u1{-1}, v1{-1};};
    std::map<std::pair<int, int>, Cell> cells;
    for (int v = 0; v < depth.rows; v += 1) {
      for (int u = 0; u < depth.cols; u += 1) {
        const uint16_t mm = depth.at<uint16_t>(v, u);
        if (mm == 0 || mm > 2000) {continue;}
        const double z = mm / 1000.0;
        const tf2::Vector3 pb = (*T) * tf2::Vector3((u - cx) / fx * z, (v - cy) / fy * z, z);
        if (pb.z() < 0.015 || pb.z() > 0.30 || pb.x() < 0.12 || pb.x() > 1.8 || std::abs(pb.y()) > 1.2) {continue;}
        auto & c = cells[{static_cast<int>(std::floor(pb.x() / cr)), static_cast<int>(std::floor(pb.y() / cr))}];
        ++c.n;
        c.sx += pb.x();
        c.sy += pb.y();
        c.zmax = std::max(c.zmax, pb.z());
        const int uc = static_cast<int>(u / sx), vc = static_cast<int>(v / sx);
        c.u0 = std::min(c.u0, uc); c.v0 = std::min(c.v0, vc); c.u1 = std::max(c.u1, uc); c.v1 = std::max(c.v1, vc);
      }
    }
    // 이웃 칸을 이어 덩어리로
    std::map<std::pair<int, int>, int> label;
    int nl = 0;
    json clusters = json::array();
    const Pose p = pose();
    for (auto & [key, c0] : cells) {
      if (c0.n < 2 || label.count(key)) {continue;}
      std::vector<std::pair<int, int>> stack{key}, members;
      label[key] = ++nl;
      while (!stack.empty()) {
        auto k = stack.back();
        stack.pop_back();
        members.push_back(k);
        for (int di = -1; di <= 1; ++di) {
          for (int dj = -1; dj <= 1; ++dj) {
            std::pair<int, int> nk{k.first + di, k.second + dj};
            auto it = cells.find(nk);
            if (it != cells.end() && it->second.n >= 2 && !label.count(nk)) {label[nk] = nl; stack.push_back(nk);}
          }
        }
      }
      int n = 0, u0 = 1 << 20, v0 = 1 << 20, u1 = -1, v1 = -1, i0 = 1 << 20, i1 = -(1 << 20), j0 = 1 << 20, j1 = -(1 << 20);
      double sx2 = 0, sy2 = 0, zmax = 0, cxx = 0, cyy = 0, cxy = 0, mx = 0, my = 0;
      for (auto & k : members) {mx += k.first; my += k.second;}
      mx /= members.size(); my /= members.size();
      for (auto & k : members) {
        const auto & c = cells[k];
        cxx += (k.first - mx) * (k.first - mx); cyy += (k.second - my) * (k.second - my); cxy += (k.first - mx) * (k.second - my);
        n += c.n; sx2 += c.sx; sy2 += c.sy; zmax = std::max(zmax, c.zmax);
        u0 = std::min(u0, c.u0); v0 = std::min(v0, c.v0); u1 = std::max(u1, c.u1); v1 = std::max(v1, c.v1);
        i0 = std::min(i0, k.first); i1 = std::max(i1, k.first); j0 = std::min(j0, k.second); j1 = std::max(j1, k.second);
      }
      const double ex = (i1 - i0 + 1) * cr, ey = (j1 - j0 + 1) * cr;
      json cj = {{"n", n}, {"ex", ex}, {"ey", ey}, {"zmax", zmax}};
      if (n < 15 || ex > 0.28 || ey > 0.28 || zmax < 0.03 || zmax > 0.25) {cj["skip"] = true; clusters.push_back(cj); continue;}
      const double bx = sx2 / n, by = sy2 / n;
      // 영상 잘라 내기(가장자리 30% 여유, 최소 64 px)
      const int w = std::max(64, static_cast<int>((u1 - u0) * 1.6)), h = std::max(64, static_cast<int>((v1 - v0) * 1.6));
      const int uc = (u0 + u1) / 2, vc = (v0 + v1) / 2;
      cv::Rect roi(std::max(0, uc - w / 2), std::max(0, vc - h / 2), 0, 0);
      roi.width = std::min(w, color.cols - roi.x);
      roi.height = std::min(h, color.rows - roi.y);
      std::vector<uchar> jpg;
      cv::imencode(".jpg", color(roi), jpg, {cv::IMWRITE_JPEG_QUALITY, 90});
      json r;
      std::string kind = classify ? "none" : "object";
      if (classify && http("/v1/classify", json{{"jpeg_b64", b64(jpg)}}, r, 90)) {kind = r.value("kind", std::string("none"));}
      cj["kind"] = kind;
      cj["scores"] = r.value("scores", json::object());
      cj["base"] = {bx, by};
      clusters.push_back(cj);
      if (kind == "none") {continue;}
      Item it;
      it.kind = kind;
      it.x = p.x + std::cos(p.yaw) * bx - std::sin(p.yaw) * by;
      it.y = p.y + std::sin(p.yaw) * bx + std::cos(p.yaw) * by;
      it.height = zmax;
      it.lying = zmax < 0.075;
      it.axis = p.yaw + 0.5 * std::atan2(2 * cxy, cxx - cyy);      // 덩어리 칸 분포의 긴 축(base → 오도메트리)
      out.push_back(it);
    }
    dbg["clusters"] = clusters;
    return out;
  }

  // 차체 Pi 카메라에서 AprilTag 30·31·32 → 오도메트리 위치
  std::map<int, std::pair<double, double>> detect_tags(json & dbg)
  {
    std::map<int, std::pair<double, double>> out;
    sensor_msgs::msg::CompressedImage::SharedPtr img;
    sensor_msgs::msg::CameraInfo::SharedPtr info;
    {
      std::lock_guard<std::mutex> l(mu_);
      img = body_;
      info = binfo_;
    }
    if (!img || !info) {dbg["error"] = "no body cam"; return out;}
    cv::Mat gray = decode(img->data, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {return out;}
    static cv::aruco::ArucoDetector det(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11));
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
    det.detectMarkers(gray, corners, ids);
    auto T = tf_to_base(info->header.frame_id.empty() ? "pi_camera_optical_frame" : info->header.frame_id);
    if (!T) {return out;}
    cv::Mat K = (cv::Mat_<double>(3, 3) << info->k[0], 0, info->k[2], 0, info->k[4], info->k[5], 0, 0, 1);
    cv::Mat D = cv::Mat(info->d).clone();
    const float s = static_cast<float>(tag_m_ / 2);
    std::vector<cv::Point3f> obj{{-s, s, 0}, {s, s, 0}, {s, -s, 0}, {-s, -s, 0}};
    const Pose p = pose();
    json seen = json::array();
    for (size_t k = 0; k < ids.size(); ++k) {
      seen.push_back(ids[k]);
      if (ids[k] < 30 || ids[k] > 32) {continue;}
      cv::Vec3d rv, tv;
      if (!cv::solvePnP(obj, corners[k], K, D.empty() ? cv::Mat() : D, rv, tv, false, cv::SOLVEPNP_IPPE_SQUARE)) {continue;}
      const tf2::Vector3 pb = (*T) * tf2::Vector3(tv[0], tv[1], tv[2]);
      out[ids[k]] = {p.x + std::cos(p.yaw) * pb.x() - std::sin(p.yaw) * pb.y(), p.y + std::sin(p.yaw) * pb.x() + std::cos(p.yaw) * pb.y()};
    }
    dbg["tags_seen"] = seen;
    return out;
  }

  // ---------------------------------------------------------------- 팔(PA18, develop arm_ik 닫힌 형식 IK)
  bool arm_to(const factrio_brain_mission::Joints & q, double min_s = 1.0)
  {
    std::array<double, 4> cur;
    {
      std::lock_guard<std::mutex> l(mu_);
      cur = q_;
    }
    double dmax = 0;
    for (int k = 0; k < 4; ++k) {dmax = std::max(dmax, std::abs(q[k] - cur[k]));}
    const double dur = std::max(min_s, dmax / arm_vel_);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "[%.3f, %.3f, %.3f, %.3f] in %.1f s", q[0], q[1], q[2], q[3], dur);
    event("ARM", std::string(dry_run_ ? "dry_run " : "") + buf);
    if (dry_run_) {return true;}
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.assign(q.begin(), q.end());
    pt.time_from_start = rclcpp::Duration::from_seconds(dur);
    t.points.push_back(pt);
    arm_pub_->publish(t);
    std::this_thread::sleep_for(std::chrono::duration<double>(dur + 0.4));
    std::lock_guard<std::mutex> l(mu_);
    for (int k = 0; k < 4; ++k) {if (std::abs(q_[k] - q[k]) > 0.15) {return false;}}
    return true;
  }

  // 손끝(end_effector_link)을 base_link 점으로. 자세(pitch)는 후보를 차례로 시도
  std::optional<factrio_brain_mission::Joints> ik_any(double x, double y, double z, const std::vector<double> & pitches)
  {
    for (double pt : pitches) {
      auto q = ik_.inverse({x, y, z}, pt);
      if (q && ik_.margin(*q) > 0.05) {return q;}
    }
    return std::nullopt;
  }

  double gripper(double pos, double dur = 0.9)
  {
    event("GRIPPER", std::string(dry_run_ ? "dry_run " : "") + std::to_string(pos).substr(0, 7));
    if (dry_run_) {return pos;}
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {pos};
    pt.time_from_start = rclcpp::Duration::from_seconds(dur);
    t.points.push_back(pt);
    grip_pub_->publish(t);
    std::this_thread::sleep_for(std::chrono::duration<double>(dur + 0.5));
    std::lock_guard<std::mutex> l(mu_);
    return grip_q_;
  }

  bool stow() {return arm_to({-0.002, -2.054, 1.502, 0.128}, 2.0);}           // PA18 접은 자세(arm_initial)
  bool carry() {auto q = ik_any(0.12, 0.0, 0.26, {0.6, 0.3, 0.9}); return q && arm_to(*q, 1.2);}
  bool look() {auto q = ik_any(0.16, 0.0, 0.26, {1.1, 0.9, 1.3}); return q && arm_to(*q, 1.2);}

  // 오도메트리로 곧게 dist만큼(앞이 막히면 멈춤)
  bool drive_straight(double dist, double v = 0.05)
  {
    if (dry_run_ || std::abs(dist) < 0.01) {return true;}
    const Pose p0 = pose();
    const auto t0 = std::chrono::steady_clock::now();
    while (!cancel_ && std::chrono::steady_clock::now() - t0 < 15s) {
      const Pose q = pose();
      const double moved = std::hypot(q.x - p0.x, q.y - p0.y);
      if (moved >= std::abs(dist) - 0.005) {break;}
      if (dist > 0 && front_blocked(0.02)) {break;}
      twist(dist > 0 ? v : -v, 0);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    return !cancel_;
  }

  // 차체 앞 ±10° 라이다 최소 거리에서 앞 모서리(0.125)를 뺀 값
  double front_gap()
  {
    sensor_msgs::msg::LaserScan::SharedPtr s;
    {
      std::lock_guard<std::mutex> l(mu_);
      s = scan_;
    }
    double best = 9;
    if (!s) {return best;}
    for (size_t k = 0; k < s->ranges.size(); ++k) {
      const double r = s->ranges[k], a = s->angle_min + k * s->angle_increment;
      if (std::isfinite(r) && r > 0.12 && std::abs(wrap(a)) < 0.18) {best = std::min(best, -0.036 + r * std::cos(a) - 0.125);}
    }
    return best;
  }

  // 집기: 다가가기(누운 것은 축 방향) → 가까이 보기로 위치 다시 재기 → 맞춰 서기 → IK로 쥐기 → 쥐었는지 확인. 최대 3번
  std::string pick_item(Item & it, json & info, int & attempts, int & estops)
  {
    std::string last = "pick_failed";
    for (attempts = 1; attempts <= 3 && !cancel_; ++attempts) {
      const Pose p = pose();
      json nav;
      std::string r;
      if (it.lying) {                                  // 손가락이 지름을 가로지르게: 긴 축 끝 쪽에서 다가감
        const double ex = std::cos(it.axis), ey = std::sin(it.axis);
        const double c1x = it.x + ex * approach_m_, c1y = it.y + ey * approach_m_, c2x = it.x - ex * approach_m_, c2y = it.y - ey * approach_m_;
        const bool first = std::hypot(c1x - p.x, c1y - p.y) <= std::hypot(c2x - p.x, c2y - p.y);
        r = navigate(first ? c1x : c2x, first ? c1y : c2y, 0.0, estops, nav);
      } else {
        r = navigate(it.x, it.y, approach_m_, estops, nav);
      }
      info["nav_" + std::to_string(attempts)] = nav;
      if (r == "cancelled") {return r;}
      if (r != "ok") {last = r; continue;}
      Pose q = pose();
      rotate_to(std::atan2(it.y - q.y, it.x - q.x));
      look();
      std::this_thread::sleep_for(800ms);
      json d;
      auto close = detect_trash(d, false);
      q = pose();
      const double ebx = std::cos(q.yaw) * (it.x - q.x) + std::sin(q.yaw) * (it.y - q.y);
      const double eby = -std::sin(q.yaw) * (it.x - q.x) + std::cos(q.yaw) * (it.y - q.y);
      const Item * m = nullptr;
      double bd = 0.18;
      double mbx = 0, mby = 0;
      for (auto & c : close) {
        const double bx = std::cos(q.yaw) * (c.x - q.x) + std::sin(q.yaw) * (c.y - q.y);
        const double by = -std::sin(q.yaw) * (c.x - q.x) + std::cos(q.yaw) * (c.y - q.y);
        const double dd = std::hypot(bx - ebx, by - eby);
        if (dd < bd) {bd = dd; m = &c; mbx = bx; mby = by;}
      }
      if (!m && !dry_run_) {last = "pick_failed"; info["not_there_" + std::to_string(attempts)] = true; continue;}
      if (!m) {mbx = ebx; mby = eby;}
      const double height = m ? m->height : it.height;
      // 물체가 손 앞(grasp_x, 0)에 오게 돌고 다가감
      rotate_to(q.yaw + std::atan2(mby, mbx));
      drive_straight(std::hypot(mbx, mby) - grasp_x_);
      const bool lying = height < 0.075;
      const double z = lying ? std::max(0.02, height * 0.5) : std::clamp(height * 0.55, 0.04, 0.09);
      const std::vector<double> pitches = lying ? std::vector<double>{1.45, 1.3, 1.15, 1.0} : std::vector<double>{0.0, 0.2, -0.2, 0.4};
      auto qg = ik_any(grasp_x_, 0.0, z, pitches);
      auto qp = lying ? ik_any(grasp_x_, 0.0, z + 0.07, pitches) : ik_any(grasp_x_ - 0.06, 0.0, z + 0.02, pitches);
      if (!qg || !qp) {info["ik_" + std::to_string(attempts)] = "no IK solution"; last = "pick_failed"; continue;}
      gripper(grip_open_);
      arm_to(*qp, 1.5);
      arm_to(*qg, 1.5);
      const double gq = gripper(grip_closed_, 1.2);
      const bool holding = dry_run_ || gq > grip_closed_ + hold_margin_;
      info["gripper_" + std::to_string(attempts)] = gq;
      carry();
      if (holding) {it.state = "held"; holding_ = it.kind; return "ok";}
      gripper(grip_open_);
      drive_straight(-0.10);
      last = "pick_failed";
    }
    attempts = std::min(attempts, 3);
    return last;
  }

  // 들고 있는 것을 태그 수거함에 넣기: 수거함 앞(0.45 m) → 마주 보고 bin_gap까지 다가감 → IK로 수거함 위 → 놓기 → 물러나기
  std::string place_held(int tag, json & info, int & estops)
  {
    if (!bins_.count(tag)) {
      json d;
      for (auto & [t, xy] : detect_tags(d)) {bins_[t] = xy;}
      if (!bins_.count(tag)) {return "no_bin";}
    }
    const auto [bx, by] = bins_[tag];
    json nav;
    const auto r = navigate(bx, by, 0.45, estops, nav);
    info["nav"] = nav;
    if (r != "ok") {return r;}
    const Pose q = pose();
    rotate_to(std::atan2(by - q.y, bx - q.x));
    for (int k = 0; k < 60 && !cancel_ && !dry_run_ && front_gap() > bin_gap_m_; ++k) {twist(0.04, 0); std::this_thread::sleep_for(50ms);}
    stop_base();
    auto qp = ik_any(place_x_, 0.0, place_z_, {0.6, 0.3, 0.9, 0.0, 1.1});
    if (!qp) {info["ik"] = "no IK solution"; return "place_failed";}
    arm_to(*qp, 1.5);
    gripper(grip_open_);
    std::this_thread::sleep_for(500ms);
    carry();
    drive_straight(-0.20);
    stow();
    holding_.clear();
    return "ok";
  }

  void merge(const Item & it)
  {
    for (auto & e : items_) {
      if (e.kind == it.kind && std::hypot(e.x - it.x, e.y - it.y) < 0.30) {e = it; return;}
    }
    items_.push_back(it);
  }

  // ---------------------------------------------------------------- 기술
  json skill(const json & a)
  {
    const std::string act = a.value("do", std::string("answer"));
    std::vector<std::string> kinds;
    for (auto & k : a.value("kinds", json::array())) {kinds.push_back(k.get<std::string>());}
    json data = {{"dry_run", dry_run_}};
    int estops = 0;
    auto done = [&](bool ok, const std::string & reason) {
        data["estops"] = estops;
        return json{{"ok", ok}, {"reason", reason.empty() ? json() : json(reason)}, {"data", data}};
      };
    if (act == "survey" || act == "look_around") {
      const Pose p0 = pose();
      const int views = dry_run_ ? 1 : 8;
      json dbg = json::array();
      for (int v = 0; v < views && !cancel_; ++v) {
        if (v) {rotate_to(p0.yaw + v * M_PI / 4); std::this_thread::sleep_for(600ms);}
        json d;
        for (auto & it : detect_trash(d)) {merge(it);}
        dbg.push_back(d);
      }
      if (!dry_run_) {rotate_to(p0.yaw);}
      json found = json::array();
      std::vector<std::string> have;
      for (auto & it : items_) {
        if (it.state == "floor") {found.push_back({{"kind", it.kind}, {"x", it.x}, {"y", it.y}}); have.push_back(it.kind);}
      }
      json missing = json::array();
      for (auto k : {"can", "bottle", "carton"}) {
        const bool want = kinds.empty() || std::find(kinds.begin(), kinds.end(), k) != kinds.end();
        if (want && std::find(have.begin(), have.end(), k) == have.end()) {missing.push_back(k);}
      }
      data["found"] = found;
      data["missing"] = missing;
      data["debug"] = dbg;
      explored_ = true;
      return done(!found.empty(), found.empty() ? "not_found" : "");
    }
    if (act == "scan_bins") {
      const Pose p0 = pose();
      const int views = dry_run_ ? 1 : 8;
      json newly = json::array();
      for (int v = 0; v < views && !cancel_ && bins_.size() < 3; ++v) {
        if (v) {rotate_to(p0.yaw + v * M_PI / 4); std::this_thread::sleep_for(600ms);}
        json d;
        for (auto & [t, xy] : detect_tags(d)) {
          if (!bins_.count(t)) {newly.push_back(t);}
          bins_[t] = xy;
        }
      }
      if (!dry_run_) {rotate_to(p0.yaw);}
      json read = json::object();
      for (auto & [t, xy] : bins_) {read[std::to_string(t)] = {xy.first, xy.second};}
      data["read"] = read;
      data["newly"] = newly;
      return done(!bins_.empty(), bins_.empty() ? "not_found" : "");
    }
    if (act == "find") {
      const std::string k = kinds.empty() ? "can" : kinds[0];
      data["kind"] = k;
      const Pose p = pose();
      const Item * best = nullptr;
      for (auto & it : items_) {
        if (it.kind == k && it.state == "floor" && (!best || std::hypot(it.x - p.x, it.y - p.y) < std::hypot(best->x - p.x, best->y - p.y))) {best = &it;}
      }
      if (!best) {return done(false, "not_found");}
      json info;
      const auto r = navigate(best->x, best->y, 0.35, estops, info);
      const Pose q = pose();
      data["x"] = best->x;
      data["y"] = best->y;
      data["dist"] = std::hypot(best->x - q.x, best->y - q.y);
      data["nav"] = info;
      if (r == "ok") {rotate_to(std::atan2(best->y - q.y, best->x - q.x));}
      return done(r == "ok", r == "ok" ? "" : r);
    }
    if (act == "goto") {
      const std::string place = a.value("place", std::string("start"));
      double tx = 0, ty = 0, so = 0;
      if (place == "center") {tx = 0.638; ty = 0.438;}           // 경기장 가운데(출발점 기준, 두뇌 학습 경기장과 같음)
      else if (place.rfind("bin_", 0) == 0) {
        const int tag = place == "bin_can" ? 30 : place == "bin_bottle" ? 31 : 32;
        if (!bins_.count(tag)) {data["unknown_bin"] = tag; return done(false, "not_found");}
        tx = bins_[tag].first; ty = bins_[tag].second; so = 0.40;
      }
      json info;
      const auto r = navigate(tx, ty, so, estops, info);
      data["nav"] = info;
      return done(r == "ok", r == "ok" ? "" : r);
    }
    if (act == "wait") {
      for (int k = 0; k < 150 && !cancel_; ++k) {std::this_thread::sleep_for(100ms);}
      return done(true, "");
    }
    if (act == "pick" || act == "place" || act == "sort") {
      static const std::map<std::string, int> tag_of{{"can", 30}, {"bottle", 31}, {"carton", 32}};
      auto ensure_found = [&]() {
          bool any = false;
          for (auto & it : items_) {
            if (it.state == "floor" && (kinds.empty() || std::find(kinds.begin(), kinds.end(), it.kind) != kinds.end())) {any = true;}
          }
          if (!any) {json s = skill(json{{"do", "survey"}, {"kinds", kinds}});}
        };
      auto next_item = [&]() -> Item * {                        // 로봇→물체 + 물체→수거함 거리가 짧은 것부터(시뮬의 코스트순)
          Item * best = nullptr;
          double bc = 1e9;
          const Pose p = pose();
          for (auto & it : items_) {
            if (it.state != "floor" || !it.result.empty()) {continue;}
            if (!kinds.empty() && std::find(kinds.begin(), kinds.end(), it.kind) == kinds.end()) {continue;}
            double c = std::hypot(it.x - p.x, it.y - p.y);
            const int tg = tag_of.at(it.kind);
            if (bins_.count(tg)) {c += std::hypot(bins_[tg].first - it.x, bins_[tg].second - it.y);}
            if (c < bc) {bc = c; best = &it;}
          }
          return best;
        };
      json results = json::array();
      if (act == "place") {
        if (holding_.empty()) {data["nothing_held"] = true; return done(false, "nothing_held");}
        const std::string bin = a.value("bin", std::string("auto"));
        const int tg = (bin == "auto" || !tag_of.count(bin)) ? tag_of.at(holding_) : tag_of.at(bin);
        const std::string k = holding_;
        json info;
        const auto r = place_held(tg, info, estops);
        for (auto & it : items_) {if (it.state == "held") {it.state = r == "ok" ? "bin" : "held"; it.tag = tg; it.result = r == "ok" ? "correct" : "place_failed";}}
        data["kind"] = k; data["tag"] = tg; data["result"] = r == "ok" ? "correct" : "place_failed"; data["info"] = info;
        return done(r == "ok", r == "ok" ? "" : (r == "no_bin" ? "not_found" : "place_failed"));
      }
      ensure_found();
      // 한 번만 집기(pick) 또는 전부(sort)
      for (int guard = 0; guard < 6 && !cancel_; ++guard) {
        Item * it = next_item();
        if (!it) {break;}
        if (it->kind == "bottle" && it->lying) {                 // 누운 페트병은 수거함 깊이(19 cm)보다 길어 넣지 못함(시뮬과 같음)
          it->result = "too_long";
          results.push_back({{"kind", it->kind}, {"result", "too_long"}});
          if (act == "pick") {break;}
          continue;
        }
        const int tg = tag_of.at(it->kind);
        if (act == "sort" && !bins_.count(tg)) {json s = skill(json{{"do", "scan_bins"}});}
        int att = 0;
        json info;
        const auto pr = pick_item(*it, info, att, estops);
        if (pr == "cancelled") {break;}
        if (pr != "ok") {
          it->result = pr == "no_path" ? "no_path" : pr == "blocked" ? "blocked" : "pick_failed";
          results.push_back({{"kind", it->kind}, {"result", it->result}, {"attempts", att}, {"info", info}});
          if (act == "pick") {break;}
          continue;
        }
        if (act == "pick") {
          results.push_back({{"kind", it->kind}, {"result", "held"}, {"attempts", att}, {"info", info}});
          break;
        }
        json pinfo;
        const auto r = place_held(tg, pinfo, estops);
        it->state = r == "ok" ? "bin" : "held";
        it->tag = tg;
        it->result = r == "ok" ? "correct" : "place_failed";
        results.push_back({{"kind", it->kind}, {"result", it->result}, {"tag", tg}, {"attempts", att}, {"info", info}, {"place", pinfo}});
        if (r != "ok") {break;}                                  // 들고 있는 채로 두뇌에 알림
      }
      json in_bins = json::array();
      for (auto & it : items_) {if (it.state == "bin") {in_bins.push_back(it.kind);}}
      data["results"] = results;
      data["in_bins"] = in_bins;
      data["holding"] = holding_;
      if (act == "pick") {
        const bool ok = !results.empty() && results.back().value("result", std::string()) == "held";
        data["kind"] = results.empty() ? (kinds.empty() ? "can" : kinds[0]) : results.back().value("kind", std::string("can"));
        data["attempts"] = results.empty() ? 0 : results.back().value("attempts", 1);
        return done(ok, ok ? "" : (results.empty() ? "not_found" : results.back().value("result", std::string("pick_failed"))));
      }
      bool all_ok = !results.empty();
      for (auto & r : results) {if (r.value("result", std::string()) != "correct") {all_ok = false;}}
      return done(all_ok, results.empty() ? "not_found" : (all_ok ? "" : "error"));
    }
    return done(false, "error");
  }

  json facts()
  {
    const Pose p = pose();
    json its = json::array();
    for (auto & it : items_) {
      its.push_back({{"kind", it.kind}, {"x", it.x}, {"y", it.y}, {"state", it.state}, {"lying", it.lying},
        {"tag", it.tag ? json(it.tag) : json()}, {"result", it.result.empty() ? json() : json(it.result)}});
    }
    json bins = json::object();
    for (auto & [t, xy] : bins_) {bins[std::to_string(t)] = {xy.first, xy.second};}
    return {{"robot", {{"x", p.x}, {"y", p.y}, {"yaw", p.yaw}}}, {"items", its}, {"bins", bins},
      {"holding", holding_.empty() ? json() : json(holding_)},
      {"explored_all", explored_}};
  }

  // ---------------------------------------------------------------- 명령 → 두뇌 고리
  static bool stop_words(const std::string & t)
  {
    for (const char * w : {"멈춰", "멈추", "정지", "그만", "스톱"}) {
      if (t.find(w) != std::string::npos) {return true;}
    }
    return false;
  }

  void on_instruction(const std::string & text)
  {
    RCLCPP_INFO(get_logger(), "[USER] %s", text.c_str());
    if (stop_words(text)) {
      cancel_ = true;
      stop_base();
      reply("멈출게요.");
      return;
    }
    if (busy_.exchange(true)) {
      reply("지금 하던 일이 끝난 뒤에 다시 말씀해 주세요.");
      return;
    }
    if (worker_.joinable()) {worker_.join();}
    cancel_ = false;
    worker_ = std::thread([this, text]() {
        run_id_ = std::to_string(static_cast<long>(now_s()));
        json steps = json::array();
        for (int turn = 0; turn < max_turns_ && !cancel_; ++turn) {
          json r;
          if (!http("/v1/turn", json{{"message", text}, {"facts", facts()}, {"steps", steps}}, r)) {
            reply("두뇌 서버에 연결하지 못했어요(" + url_ + ").");
            break;
          }
          const json a = r.value("action", json::object());
          const std::string act = a.value("do", std::string("answer"));
          event("BRAIN", "do=" + act + " kinds=" + a.value("kinds", json::array()).dump() + " place=" + a.value("place", std::string()) +
            " thought=" + a.value("thought", std::string()));
          if (act == "answer" || act == "ask") {reply(a.value("say", std::string())); break;}
          json res = skill(a);
          event("SKILL_DONE", act + " ok=" + (res.value("ok", false) ? std::string("true") : std::string("false")) +
            " reason=" + (res["reason"].is_null() ? std::string("-") : res["reason"].get<std::string>()));
          steps.push_back({{"do", act}, {"kinds", a.value("kinds", json::array())}, {"bin", a.value("bin", std::string("auto"))},
            {"place", a.value("place", std::string("none"))}, {"result", res}});
        }
        if (cancel_) {stop_base(); event("CANCELLED", "stopped by user");}
        busy_ = false;
      });
  }

  // ---------------------------------------------------------------- 멤버
  std::string url_, run_id_;
  bool dry_run_{true};
  double memory_s_, inflate_m_, vmax_, wmax_, stop_m_, wait_s_, tag_m_;
  int max_turns_{8};
  double grasp_x_, approach_m_, grip_open_, grip_closed_, hold_margin_, place_x_, place_z_, bin_gap_m_, arm_vel_;
  factrio_brain_mission::ArmIk ik_;
  std::array<double, 4> q_{{0, 0, 0, 0}};
  double grip_q_{0};
  bool have_q_{false};
  std::string holding_;
  tf2_ros::Buffer tf_buf_;
  tf2_ros::TransformListener tf_lis_;
  std::mutex mu_, grid_mu_;
  Pose pose_;
  bool have_odom_{false};
  std::chrono::steady_clock::time_point odom_t_{};

  bool odom_fresh()
  {
    std::lock_guard<std::mutex> l(mu_);
    return have_odom_ && std::chrono::steady_clock::now() - odom_t_ < 500ms;
  }
  sensor_msgs::msg::LaserScan::SharedPtr scan_;
  factrio_interfaces::msg::RgbdFrame::SharedPtr rgbd_;
  sensor_msgs::msg::CompressedImage::SharedPtr body_;
  sensor_msgs::msg::CameraInfo::SharedPtr binfo_;
  double rgbd_t_{0}, body_t_{0};
  std::vector<double> hit_t_;
  std::vector<Item> items_;
  std::map<int, std::pair<double, double>> bins_;
  bool explored_{false};
  std::atomic<bool> busy_{false}, cancel_{false};
  std::thread worker_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::RgbdFrame>::SharedPtr rgbd_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr body_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr binfo_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr instr_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_, grip_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr reply_pub_;
  rclcpp::Publisher<factrio_interfaces::msg::RunEvent>::SharedPtr event_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<BrainMission>();
  rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 3);
  ex.add_node(node);
  ex.spin();
  rclcpp::shutdown();
  return 0;
}
