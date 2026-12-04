// Subscribe-only heading check: how much does wheel-encoder odometry drift in rotation, and would the
// IMU do better? Rotate the robot in place (teleop), stop, repeat. For every motion segment (ends when
// the robot is still for `still_s`) it prints the heading change measured four ways:
//   lidar        reference: /scan range profile aligned by circular shift to a keyframe (re-keyed every
//                `keyframe_deg`, so shift errors add up ~once per keyframe, not once per scan)
//   encoder      /odom (diff_drive_controller, wheels only)
//   imu_gyro     /imu angular_velocity.z integrated, bias taken while still
//   imu_orient   /imu orientation yaw (if the IMU fills it)
// and each one's error vs lidar in %. Also appends a CSV row per segment to `csv_path`.
// Publishes nothing.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

namespace factrio_navigation
{

class OdomImuCompareNode : public rclcpp::Node
{
public:
  OdomImuCompareNode()
  : Node("odom_imu_compare_readonly")
  {
    still_s_ = declare_parameter<double>("still_s", 1.0);
    still_w_ = declare_parameter<double>("still_w_rad_s", 0.02);
    bin_deg_ = declare_parameter<double>("scan_bin_deg", 1.0);
    search_deg_ = declare_parameter<double>("scan_search_deg", 10.0);
    keyframe_deg_ = declare_parameter<double>("keyframe_deg", 20.0);
    max_range_ = declare_parameter<double>("scan_max_range_m", 3.0);
    std::string csv = declare_parameter<std::string>("csv_path", "");
    if (csv.empty()) {
      std::time_t now = std::time(nullptr);
      std::ostringstream name;
      name << "logs/odom_imu/" << std::put_time(std::localtime(&now), "%Y%m%d-%H%M%S") << ".csv";
      csv = name.str();
    }
    std::filesystem::create_directories(std::filesystem::path(csv).parent_path());
    csv_.open(csv);
    csv_ << "segment,duration_s,lidar_deg,encoder_deg,imu_gyro_deg,imu_orient_deg,"
      "encoder_err_pct,imu_gyro_err_pct,imu_orient_err_pct\n";

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", rclcpp::SensorDataQoS(), [this](const nav_msgs::msg::Odometry & m) {
        std::lock_guard<std::mutex> lock(mutex_);
        const double yaw = yaw_of(m.pose.pose.orientation);
        if (enc_prev_) {
          enc_yaw_ += wrap(yaw - *enc_prev_);
        }
        enc_prev_ = yaw;
        enc_w_ = m.twist.twist.angular.z;
        on_motion(stamp_s(m.header.stamp));
      });

    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      "/imu", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::Imu & m) {
        std::lock_guard<std::mutex> lock(mutex_);
        const double t = stamp_s(m.header.stamp);
        const double wz = m.angular_velocity.z;
        if (still_) {  // running gyro bias while the robot is still
          bias_sum_ += wz;
          ++bias_n_;
        }
        const double bias = bias_n_ > 0 ? bias_sum_ / bias_n_ : 0.0;
        if (imu_t_ && t > *imu_t_ && t - *imu_t_ < 0.5) {
          gyro_yaw_ += (wz - bias) * (t - *imu_t_);
        }
        imu_t_ = t;
        if (m.orientation_covariance[0] >= 0.0 && (m.orientation.w != 0.0 || m.orientation.z != 0.0)) {
          const double yaw = yaw_of(m.orientation);
          if (orient_prev_) {
            orient_yaw_ += wrap(yaw - *orient_prev_);
          }
          orient_prev_ = yaw;
          has_orient_ = true;
        }
      });

    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::LaserScan & m) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto prof = profile(m);
        if (key_profile_.empty()) {
          key_profile_ = std::move(prof);
          key_yaw_ = lidar_abs_;
          return;
        }
        // search around the last estimate relative to the keyframe
        if (const auto s = best_shift(key_profile_, prof, lidar_abs_ - key_yaw_)) {
          lidar_abs_ = key_yaw_ + *s;
          if (std::abs(*s) >= keyframe_deg_ * M_PI / 180.0) {
            key_profile_ = std::move(prof);
            key_yaw_ = lidar_abs_;
          }
        }
      });

    RCLCPP_INFO(
      get_logger(), "subscribe-only; rotate in place, stop for %.1f s to close a segment -> %s",
      still_s_, csv.c_str());
  }

private:
  template<typename Q>
  static double yaw_of(const Q & q)
  {
    return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  }
  static double wrap(double a) {return std::atan2(std::sin(a), std::cos(a));}
  static double stamp_s(const builtin_interfaces::msg::Time & t) {return t.sec + t.nanosec * 1e-9;}
  static double deg(double r) {return r * 180.0 / M_PI;}

  // range profile on a fixed angular grid (bins of bin_deg over 360 deg), NaN where invalid
  std::vector<double> profile(const sensor_msgs::msg::LaserScan & m) const
  {
    const int n = static_cast<int>(std::round(360.0 / bin_deg_));
    std::vector<double> p(n, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < m.ranges.size(); ++i) {
      const double r = m.ranges[i];
      if (!std::isfinite(r) || r < m.range_min || r > std::min<double>(m.range_max, max_range_)) {
        continue;
      }
      double a = deg(m.angle_min + i * m.angle_increment);
      a = std::fmod(std::fmod(a, 360.0) + 360.0, 360.0);
      p[static_cast<int>(a / bin_deg_) % n] = r;
    }
    return p;
  }

  // robot rotation between two profiles [rad]: the scene appears shifted by -rotation
  std::optional<double> best_shift(
    const std::vector<double> & a, const std::vector<double> & b, double center_rad) const
  {
    const int n = static_cast<int>(a.size());
    const int k = static_cast<int>(std::round(search_deg_ / bin_deg_));
    const int c0 = static_cast<int>(std::round(center_rad * 180.0 / M_PI / bin_deg_));
    std::vector<double> cost(2 * k + 1, std::numeric_limits<double>::infinity());
    for (int s = -k; s <= k; ++s) {
      double sum = 0.0;
      int cnt = 0;
      for (int i = 0; i < n; ++i) {
        const double ra = a[i], rb = b[((i - (s + c0)) % n + n) % n];
        if (std::isfinite(ra) && std::isfinite(rb)) {
          sum += std::abs(ra - rb);
          ++cnt;
        }
      }
      if (cnt > n / 4) {
        cost[s + k] = sum / cnt;
      }
    }
    const int best = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
    if (!std::isfinite(cost[best])) {
      return std::nullopt;
    }
    double sub = 0.0;  // parabolic sub-bin refinement
    if (best > 0 && best < 2 * k && std::isfinite(cost[best - 1]) && std::isfinite(cost[best + 1])) {
      const double den = cost[best - 1] - 2.0 * cost[best] + cost[best + 1];
      if (den > 1e-9) {
        sub = 0.5 * (cost[best - 1] - cost[best + 1]) / den;
      }
    }
    return (c0 + best - k + sub) * bin_deg_ * M_PI / 180.0;
  }

  void on_motion(double t)
  {
    const bool moving = std::abs(enc_w_) > still_w_;
    if (moving) {
      if (still_) {  // a segment starts: zero all accumulators
        still_ = false;
        seg_t0_ = t;
        enc_yaw_ = gyro_yaw_ = orient_yaw_ = 0.0;
        lidar_seg0_ = lidar_abs_;
      }
      last_move_t_ = t;
      return;
    }
    if (!still_ && t - last_move_t_ >= still_s_) {
      still_ = true;
      report(last_move_t_ - seg_t0_);
    }
  }

  void report(double duration)
  {
    ++segment_;
    lidar_yaw_ = lidar_abs_ - lidar_seg0_;
    auto pct = [this](double v) {
        return std::abs(lidar_yaw_) > 0.2 ? 100.0 * (v - lidar_yaw_) / std::abs(lidar_yaw_) :
               std::numeric_limits<double>::quiet_NaN();
      };
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << "SEG " << segment_ << " (" << duration << " s): lidar "
      << std::showpos << deg(lidar_yaw_) << " deg | encoder " << deg(enc_yaw_) << " (" << pct(enc_yaw_)
      << "%) | imu_gyro " << deg(gyro_yaw_) << " (" << pct(gyro_yaw_) << "%)";
    if (has_orient_) {
      s << " | imu_orient " << deg(orient_yaw_) << " (" << pct(orient_yaw_) << "%)";
    }
    RCLCPP_INFO(get_logger(), "%s", s.str().c_str());
    csv_ << segment_ << ',' << duration << ',' << deg(lidar_yaw_) << ',' << deg(enc_yaw_) << ','
         << deg(gyro_yaw_) << ',' << (has_orient_ ? deg(orient_yaw_) : NAN) << ',' << pct(enc_yaw_)
         << ',' << pct(gyro_yaw_) << ',' << (has_orient_ ? pct(orient_yaw_) : NAN) << '\n';
    csv_.flush();
  }

  double still_s_, still_w_, bin_deg_, search_deg_, keyframe_deg_, max_range_;
  double lidar_abs_{0.0}, lidar_seg0_{0.0}, key_yaw_{0.0};
  std::vector<double> key_profile_;
  std::mutex mutex_;
  std::ofstream csv_;
  std::optional<double> enc_prev_, orient_prev_, imu_t_;
  double enc_w_{0.0}, enc_yaw_{0.0}, gyro_yaw_{0.0}, orient_yaw_{0.0}, lidar_yaw_{0.0};
  double bias_sum_{0.0};
  long bias_n_{0};
  bool has_orient_{false}, still_{true};
  double seg_t0_{0.0}, last_move_t_{0.0};
  int segment_{0};
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::OdomImuCompareNode>());
  rclcpp::shutdown();
  return 0;
}
