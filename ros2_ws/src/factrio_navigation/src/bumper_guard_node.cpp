// bumper_guard_node — robot-local LiDAR bumper gate between /cmd_vel and diff_drive_controller (robot.launch.py).
//
// Why: collision_monitor runs on the PC, so its stop arrives one Wi-Fi round trip late (0.2-0.3 s, more in
//   bursts), and approach_controller / gpt_action / mission_node publish /cmd_vel directly, bypassing it.
//   Idea from feat/astra-real-robot pi_lidar_estop.py (7ff8045); that script injected 50 Hz zero commands onto
//   /cmd_vel next to the real publishers (last writer wins). Here the guard is the only /cmd_vel consumer and
//   republishes to the controller, so a stop is never raced.
// Rules (base_footprint, LiDAR at lidar_x):
//   - points inside the body box are ignored (self-hits), points outside a corridor of half-width corridor_half_y
//     in front of front_x / behind rear_x are ignored
//   - clearance = 10th percentile of the corridor distances (single noisy rays do not trigger), and at least
//     min_hits rays must be closer than margin + hit_band_m
//   - vx > +min_vx and front clearance < max(front_min_m, front_base_m + front_gain_s * vx): linear.x -> 0
//     vx < -min_vx and rear clearance < max(rear_min_m, rear_base_m + rear_gain_s * |vx|): linear.x -> 0
//     angular.z always passes (in-place turns and backing away from a front obstacle stay allowed)
//   - missing, empty, or stale scan: stop all motion until a fresh non-empty scan arrives.
// Subscribes cmd_vel_in (TwistStamped) and scan. Publishes cmd_vel_out and ~/active (std_msgs/Bool, on change and
//   at 2 Hz) so mission logs and bags record every intervention.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "std_msgs/msg/bool.hpp"

namespace factrio_navigation
{

using geometry_msgs::msg::TwistStamped;

class BumperGuardNode : public rclcpp::Node
{
public:
  BumperGuardNode()
  : Node("bumper_guard")
  {
    const auto in_topic = declare_parameter<std::string>("cmd_vel_in", "/cmd_vel");
    const auto out_topic = declare_parameter<std::string>("cmd_vel_out", "/diff_drive_controller/cmd_vel");
    const auto scan_topic = declare_parameter<std::string>("scan", "/scan");
    lidar_x_ = declare_parameter<double>("lidar_x", -0.036);
    // body box = footprint (front +0.085, rear -0.200, sides +-0.155) shrunk by 5 mm
    front_x_ = declare_parameter<double>("front_x", 0.085);
    rear_x_ = declare_parameter<double>("rear_x", -0.200);
    body_half_y_ = declare_parameter<double>("body_half_y", 0.150);
    corridor_half_y_ = declare_parameter<double>("corridor_half_y", 0.170);
    corridor_len_m_ = declare_parameter<double>("corridor_len_m", 0.50);
    min_range_ = declare_parameter<double>("min_range", 0.10);
    // Two-regime continuous front margin:
    //   - Fine parking (vx <= front_fine_vx_ = 0.085 m/s): max(0.032, 0.014 + 0.28 * vx) <= 38 mm, allowing 0.33 m bin
    //     parking (~44 mm clearance) cleanly without premature zeroing (real 20261210-162400 deadlocked at 61 mm).
    //   - Cruise braking (vx > front_fine_vx_): 0.038 + front_gain_s_ * (vx - front_fine_vx_) -> 148 mm at 0.21 m/s.
    front_min_m_ = declare_parameter<double>("front_min_m", 0.032);
    front_base_m_ = declare_parameter<double>("front_base_m", 0.014);
    front_fine_vx_ = declare_parameter<double>("front_fine_vx", 0.085);
    front_fine_gain_s_ = declare_parameter<double>("front_fine_gain_s", 0.28);
    front_gain_s_ = declare_parameter<double>("front_gain_s", 0.88);
    rear_min_m_ = declare_parameter<double>("rear_min_m", 0.035);
    rear_base_m_ = declare_parameter<double>("rear_base_m", 0.018);
    rear_gain_s_ = declare_parameter<double>("rear_gain_s", 0.35);
    min_vx_ = declare_parameter<double>("min_vx", 0.01);
    min_hits_ = declare_parameter<int>("min_hits", 3);
    hit_band_m_ = declare_parameter<double>("hit_band_m", 0.02);
    scan_timeout_s_ = declare_parameter<double>("scan_timeout_s", 1.0);

    pub_ = create_publisher<TwistStamped>(out_topic, 10);
    active_pub_ = create_publisher<std_msgs::msg::Bool>("~/active", 10);
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::LaserScan::ConstSharedPtr m) {on_scan(*m);});
    cmd_sub_ = create_subscription<TwistStamped>(
      in_topic, 10, [this](TwistStamped::UniquePtr m) {on_cmd(std::move(m));});
    timer_ = create_wall_timer(std::chrono::milliseconds(500), [this]() {publish_active();});
    RCLCPP_INFO(
      get_logger(),
      "%s -> %s, corridor |y| <= %.3f m x %.2f m, front margin fine<=%.3fm/s: max(%.3f, %.3f+%.2f*vx), cruise: +%.2f*(vx-%.3f)",
      in_topic.c_str(), out_topic.c_str(), corridor_half_y_, corridor_len_m_, front_fine_vx_, front_min_m_,
      front_base_m_, front_fine_gain_s_, front_gain_s_, front_fine_vx_);
  }

private:
  // 10th percentile of d, or +inf when empty
  static double low_percentile(std::vector<double> & d)
  {
    if (d.empty()) {return std::numeric_limits<double>::infinity();}
    const size_t k = static_cast<size_t>(0.10 * static_cast<double>(d.size() - 1));
    std::nth_element(d.begin(), d.begin() + static_cast<long>(k), d.end());
    return d[k];
  }

  void on_scan(const sensor_msgs::msg::LaserScan & m)
  {
    // +inf is a valid no-return reading; NaN, -inf and out-of-range values are not.
    const bool usable = std::any_of(m.ranges.begin(), m.ranges.end(), [&m, this](float r) {
      return (std::isinf(r) && r > 0.0f) ||
             (std::isfinite(r) && r >= std::max(min_range_, static_cast<double>(m.range_min)) && r <= m.range_max);
    });
    if (!usable) {
      scan_received_ = false;
      return;
    }
    front_d_.clear();
    rear_d_.clear();
    const double rmin = std::max(min_range_, static_cast<double>(m.range_min));
    for (size_t i = 0; i < m.ranges.size(); ++i) {
      const double r = m.ranges[i];
      if (!std::isfinite(r) || r < rmin || r > m.range_max) {continue;}
      const double a = m.angle_min + static_cast<double>(i) * m.angle_increment;
      const double x = lidar_x_ + r * std::cos(a);
      const double y = r * std::sin(a);
      if (std::abs(y) > corridor_half_y_) {continue;}
      if (x > front_x_ && x < front_x_ + corridor_len_m_) {
        front_d_.push_back(x - front_x_);
      } else if (x < rear_x_ && x > rear_x_ - corridor_len_m_) {
        rear_d_.push_back(rear_x_ - x);
      }
      // |y| <= body_half_y_ between rear_x_ and front_x_: own body, ignored
    }
    front_all_ = front_d_;
    rear_all_ = rear_d_;
    front_clear_ = low_percentile(front_d_);
    rear_clear_ = low_percentile(rear_d_);
    scan_rx_ = std::chrono::steady_clock::now();
    scan_received_ = true;
  }

  static int count_below(const std::vector<double> & d, double lim)
  {
    return static_cast<int>(std::count_if(d.begin(), d.end(), [lim](double v) {return v < lim;}));
  }

  void on_cmd(TwistStamped::UniquePtr m)
  {
    const double vx = m->twist.linear.x;
    const bool scan_ok = scan_received_ &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - scan_rx_).count() < scan_timeout_s_;
    bool block = false;
    double clear = 0.0, margin = 0.0;
    const char * side = "";
    if (!scan_ok) {
      block = true;
      m->twist = geometry_msgs::msg::Twist();
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "missing, empty, or stale scan: all motion stopped");
    } else if (vx > min_vx_) {
      const double fine_cap = std::max(front_min_m_, front_base_m_ + front_fine_gain_s_ * std::min(vx, front_fine_vx_));
      margin = (vx <= front_fine_vx_) ? fine_cap : (fine_cap + front_gain_s_ * (vx - front_fine_vx_));
      clear = front_clear_;
      side = "FRONT";
      block = clear < margin && count_below(front_all_, margin + hit_band_m_) >= min_hits_;
    } else if (vx < -min_vx_) {
      margin = std::max(rear_min_m_, rear_base_m_ + rear_gain_s_ * -vx);
      clear = rear_clear_;
      side = "REAR";
      block = clear < margin && count_below(rear_all_, margin + hit_band_m_) >= min_hits_;
    }
    if (block) {
      m->twist.linear.x = 0.0;
      if (scan_ok) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000, "%s clearance %.1f cm < %.1f cm at vx %+.2f m/s: linear stopped", side,
          clear * 100.0, margin * 100.0, vx);
      }
    }
    if (block != active_) {
      active_ = block;
      if (!block) {RCLCPP_INFO(get_logger(), "cleared");}
      publish_active();
    }
    pub_->publish(std::move(m));
  }

  void publish_active()
  {
    std_msgs::msg::Bool b;
    b.data = active_;
    active_pub_->publish(b);
  }

  double lidar_x_, front_x_, rear_x_, body_half_y_, corridor_half_y_, corridor_len_m_, min_range_;
  double front_min_m_, front_base_m_, front_fine_vx_{0.085}, front_fine_gain_s_{0.28}, front_gain_s_;
  double rear_min_m_, rear_base_m_, rear_gain_s_;
  double min_vx_, hit_band_m_, scan_timeout_s_;
  int min_hits_;
  std::vector<double> front_d_, rear_d_, front_all_, rear_all_;
  double front_clear_{std::numeric_limits<double>::infinity()};
  double rear_clear_{std::numeric_limits<double>::infinity()};
  std::chrono::steady_clock::time_point scan_rx_{};
  bool scan_received_{false};
  bool active_{false};
  rclcpp::Publisher<TwistStamped>::SharedPtr pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr active_pub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<TwistStamped>::SharedPtr cmd_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::BumperGuardNode>());
  rclcpp::shutdown();
  return 0;
}
