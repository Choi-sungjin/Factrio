#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "std_msgs/msg/bool.hpp"

using namespace std::chrono_literals;

namespace {

double monotonic_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

double percentile10(std::vector<float>& values) {
  if (values.empty()) {
    return 9.9;
  }
  std::sort(values.begin(), values.end());
  const double idx = 0.10 * static_cast<double>(values.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return static_cast<double>(values[lo]) * (1.0 - frac) +
         static_cast<double>(values[hi]) * frac;
}

}  // namespace

class PiLidarEstop : public rclcpp::Node {
 public:
  PiLidarEstop() : Node("pi_lidar_estop") {
    auto be_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", be_qos,
        [this](const sensor_msgs::msg::LaserScan::SharedPtr msg) { on_scan(msg); });
    cmd_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
        "/cmd_vel", be_qos,
        [this](const geometry_msgs::msg::TwistStamped::SharedPtr msg) { on_cmd_vel(msg); });
    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/cmd_vel", 10);
    state_pub_ = create_publisher<std_msgs::msg::Bool>("/pi_estop/active", 10);

    timer_ = create_wall_timer(20ms, [this]() { tick(); });
    RCLCPP_INFO(get_logger(), "pi_lidar_estop started (C++ Pi-local 50 Hz bumper corridor guard)");
  }

 private:
  bool check_hazard(double vx, double now, std::string* reason_out = nullptr) const {
    if ((now - scan_t_) >= 1.0) {
      return false;
    }
    char buf[160];
    if (vx > 0.015) {
      const double margin_f =
          (vx <= 0.10) ? 0.05 : std::max(0.09, 0.05 + 0.65 * (vx - 0.10));
      if (front_clear_m_ < margin_f && front_hits_ >= 3) {
        if (reason_out) {
          std::snprintf(buf, sizeof(buf),
                        "FRONT bumper clearance %.1fcm < %.1fcm (vx=%+.2f)",
                        front_clear_m_ * 100.0, margin_f * 100.0, vx);
          *reason_out = buf;
        }
        return true;
      }
    } else if (vx < -0.015) {
      const double margin_b = std::max(0.12, 0.10 + 0.35 * std::abs(vx));
      if (back_clear_m_ < margin_b && back_hits_ >= 3) {
        if (reason_out) {
          std::snprintf(buf, sizeof(buf),
                        "REAR bumper clearance %.1fcm < %.1fcm (vx=%+.2f)",
                        back_clear_m_ * 100.0, margin_b * 100.0, vx);
          *reason_out = buf;
        }
        return true;
      }
    }
    return false;
  }

  void publish_zero_cmd() {
    geometry_msgs::msg::TwistStamped stop_msg;
    stop_msg.header.stamp = get_clock()->now();
    stop_msg.header.frame_id = "pi_lidar_estop";
    cmd_pub_->publish(stop_msg);
  }

  void on_cmd_vel(const geometry_msgs::msg::TwistStamped::SharedPtr& msg) {
    if (msg->header.frame_id == "pi_lidar_estop") {
      return;
    }
    const double vx = msg->twist.linear.x;
    const double now = monotonic_sec();
    last_ext_vx_ = vx;
    last_ext_t_ = now;
    if (check_hazard(vx, now)) {
      publish_zero_cmd();
    }
  }

  void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr& msg) {
    if (msg->ranges.empty()) {
      return;
    }
    const float r_min = std::max(0.105f, msg->range_min);
    const float r_max = msg->range_max;

    std::vector<float> f_dists;
    std::vector<float> b_dists;
    f_dists.reserve(64);
    b_dists.reserve(64);
    int f_hits = 0;
    int b_hits = 0;

    const size_t n = msg->ranges.size();
    for (size_t i = 0; i < n; ++i) {
      const float r = msg->ranges[i];
      if (!std::isfinite(r) || r < r_min || r > r_max) {
        continue;
      }
      const float a = msg->angle_min + static_cast<float>(i) * msg->angle_increment;
      const float xb = -0.064f + r * std::cos(a);
      const float yb = r * std::sin(a);

      // Exclude robot footprint [-0.20, +0.095] x [-0.165, +0.165]
      if (xb >= -0.20f && xb <= 0.095f && std::abs(yb) <= 0.165f) {
        continue;
      }
      // Front corridor in front of +0.095 m bumper, half-width 0.175 m
      if (xb > 0.095f && xb < 0.60f && std::abs(yb) <= 0.175f) {
        const float d = xb - 0.095f;
        f_dists.push_back(d);
        if (d < 0.20f) {
          ++f_hits;
        }
      } else if (xb < -0.20f && xb > -0.60f && std::abs(yb) <= 0.195f) {
        // Rear corridor behind -0.20 m bumper, half-width 0.195 m
        const float d = -0.20f - xb;
        b_dists.push_back(d);
        if (d < 0.18f) {
          ++b_hits;
        }
      }
    }

    front_clear_m_ = f_dists.empty() ? 9.9 : percentile10(f_dists);
    front_hits_ = f_hits;
    back_clear_m_ = b_dists.empty() ? 9.9 : percentile10(b_dists);
    back_hits_ = b_hits;
    scan_t_ = monotonic_sec();
  }

  void tick() {
    const double now = monotonic_sec();
    const bool cmd_fresh = (now - last_ext_t_) < 0.45;
    const double vx = cmd_fresh ? last_ext_vx_ : 0.0;

    std::string reason;
    const bool trigger = check_hazard(vx, now, &reason);

    if (trigger) {
      publish_zero_cmd();
      if (!active_ || (now - last_log_t_ > 1.0)) {
        RCLCPP_WARN(get_logger(), "[PI_ESTOP] BRAKING! %s", reason.c_str());
        last_log_t_ = now;
      }
    } else if (active_) {
      RCLCPP_INFO(get_logger(), "[PI_ESTOP] Cleared.");
    }

    active_ = trigger;
    std_msgs::msg::Bool state;
    state.data = trigger;
    state_pub_->publish(state);
  }

  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr state_pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  double last_ext_vx_ = 0.0;
  double last_ext_t_ = 0.0;
  double front_clear_m_ = 9.9;
  int front_hits_ = 0;
  double back_clear_m_ = 9.9;
  int back_hits_ = 0;
  double scan_t_ = 0.0;
  bool active_ = false;
  double last_log_t_ = 0.0;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<PiLidarEstop>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
