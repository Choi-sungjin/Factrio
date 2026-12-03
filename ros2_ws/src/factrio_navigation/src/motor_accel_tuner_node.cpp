#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

using namespace std::chrono_literals;

namespace factrio_navigation
{

namespace
{

struct Sample
{
  double t_s{0.0};
  std::string phase;
  double cmd_v{0.0};
  double cmd_w{0.0};
  double lim_v{0.0};
  double lim_w{0.0};
  double odom_v{0.0};
  double odom_w{0.0};
  double dist_m{0.0};
  double yaw_deg{0.0};
  double imu_yaw_deg{0.0};
  double pitch_deg{0.0};
  double pitch_rate_dps{0.0};
};

double quatToYaw(double x, double y, double z, double w)
{
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

double quatToPitch(double x, double y, double z, double w)
{
  const double sinp = std::clamp(2.0 * (w * y - z * x), -1.0, 1.0);
  return std::asin(sinp);
}

double wrapAngle(double rad)
{
  while (rad > M_PI) {
    rad -= 2.0 * M_PI;
  }
  while (rad < -M_PI) {
    rad += 2.0 * M_PI;
  }
  return rad;
}

}  // namespace

class MotorAccelTunerNode : public rclcpp::Node
{
public:
  MotorAccelTunerNode()
  : Node("motor_accel_tuner_node")
  {
    const auto cmd_topic = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    const auto lim_topic = declare_parameter<std::string>(
      "limited_cmd_topic", "/diff_drive_controller/cmd_vel_out");
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/odom");
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/imu");
    base_frame_id_ = declare_parameter<std::string>("base_frame_id", "base_link");

    rate_hz_ = std::max(10.0, declareNumber("rate_hz", 50.0));
    use_imu_heading_ = declare_parameter<bool>("use_imu_heading", true);
    hold_heading_in_linear_ = declare_parameter<bool>("hold_heading_in_linear", true);
    k_heading_hold_ = std::clamp(declareNumber("k_heading_hold", 2.0), 0.0, 5.0);
    enable_slip_escape_ = declare_parameter<bool>("enable_slip_escape", true);
    max_escape_attempts_ = static_cast<int>(
      std::clamp<int64_t>(declare_parameter<int64_t>("max_escape_attempts", 2), 0, 5));
    profile_mode_ = declare_parameter<std::string>("profile_mode", "linear_trapezoid");

    const double raw_lin = declareNumber("target_linear_mps", 0.235);
    linear_sign_ = (raw_lin < 0.0) ? -1.0 : 1.0;
    target_linear_ = std::abs(raw_lin);
    accel_linear_ = std::max(0.02, std::abs(declareNumber("accel_linear_mps2", 0.28)));
    decel_linear_ = std::max(0.02, std::abs(declareNumber("decel_linear_mps2", 0.30)));

    target_angle_deg_ = declareNumber("target_angle_deg", 90.0);
    const double raw_ang = declareNumber("target_angular_rps", 0.85);
    angular_sign_ = (raw_ang < 0.0) ? -1.0 : 1.0;
    target_angular_ = std::abs(raw_ang);
    min_angular_ = std::clamp(
      std::abs(declareNumber("min_angular_rps", 0.12)), 0.02, target_angular_);
    accel_angular_ = std::max(
      0.05, std::abs(declareNumber("accel_angular_rps2", 1.20)));
    decel_angular_ = std::max(
      0.05, std::abs(declareNumber("decel_angular_rps2", 0.65)));
    yaw_tolerance_deg_ = std::max(0.05, std::abs(declareNumber("yaw_tolerance_deg", 0.2)));
    turn_lookahead_s_ = std::clamp(declareNumber("turn_lookahead_s", 0.11), 0.0, 0.35);
    turn_timeout_s_ = std::max(2.0, declareNumber("turn_timeout_s", 15.0));

    slalom_straight_m_ = std::max(0.05, declareNumber("slalom_straight_m", 0.25));
    slalom_turn_deg_ = std::clamp(std::abs(declareNumber("slalom_turn_deg", 55.0)), 10.0, 120.0);
    slalom_radius_m_ = std::max(0.12, declareNumber("slalom_radius_m", 0.22));
    slalom_finish_m_ = std::max(0.05, declareNumber("slalom_finish_m", 0.15));

    cruise_s_ = std::max(0.1, declareNumber("cruise_s", 2.0));
    pause_s_ = std::max(0.2, declareNumber("pause_s", 1.0));
    settle_s_ = std::max(0.3, declareNumber("settle_s", 1.5));
    max_travel_m_ = std::max(0.1, declareNumber("max_travel_m", 1.50));
    csv_path_ = declare_parameter<std::string>("csv_path", "logs/motor_tune_latest.csv");

    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_topic, 10);
    lim_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      lim_topic, 10,
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        lim_v_ = msg->twist.linear.x;
        lim_w_ = msg->twist.angular.z;
        has_lim_ = true;
      });

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic, rclcpp::QoS(10),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto & p = msg->pose.pose.position;
        const auto & q = msg->pose.pose.orientation;
        odom_x_ = p.x;
        odom_y_ = p.y;
        const double yaw = quatToYaw(q.x, q.y, q.z, q.w);
        if (has_odom_) {
          cum_odom_yaw_rad_ += wrapAngle(yaw - odom_yaw_);
        }
        odom_yaw_ = yaw;
        odom_v_ = msg->twist.twist.linear.x;
        odom_w_ = msg->twist.twist.angular.z;
        has_odom_ = true;
      });

    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto & q = msg->orientation;
        imu_pitch_rad_ = quatToPitch(q.x, q.y, q.z, q.w);
        imu_wy_rps_ = msg->angular_velocity.y;
        imu_wz_rps_ = msg->angular_velocity.z;
        const double stamp_s =
          static_cast<double>(msg->header.stamp.sec) +
          1e-9 * static_cast<double>(msg->header.stamp.nanosec);
        const double iyaw = quatToYaw(q.x, q.y, q.z, q.w);
        if (has_imu_) {
          cum_imu_yaw_rad_ += wrapAngle(iyaw - imu_yaw_);
          if (last_imu_stamp_s_ > 0.0) {
            const double dt_imu = std::clamp(stamp_s - last_imu_stamp_s_, 0.0, 0.05);
            cum_gyro_yaw_rad_ += (imu_wz_rps_ - gyro_bias_wz_) * dt_imu;
          }
        }
        last_imu_stamp_s_ = stamp_s;
        imu_yaw_ = iyaw;
        if (calibrating_gyro_) {
          gyro_bias_sum_ += imu_wz_rps_;
          gyro_bias_count_++;
        }
        has_imu_ = true;
      });
  }

  int run(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    if (!waitForOdom(exec, 10.0)) {
      RCLCPP_ERROR(
        get_logger(),
        "Timed out waiting for /odom. Start robot bringup (`br`) before running motor tuner.");
      return 1;
    }
    calibrateImuAtRest(exec, 0.35);

    if (profile_mode_ == "turn_angle") {
      return runTurnAngleClosedLoop(exec);
    }
    if (profile_mode_ == "slalom") {
      return runSlalomClosedLoop(exec);
    }
    return runTimeProfile(exec);
  }

  void sendZeroStop()
  {
    for (int i = 0; i < 8; ++i) {
      publishTwist(0.0, 0.0);
      std::this_thread::sleep_for(20ms);
    }
  }

private:
  double declareNumber(const std::string & name, double default_val)
  {
    rcl_interfaces::msg::ParameterDescriptor desc;
    desc.dynamic_typing = true;
    const rclcpp::ParameterValue val = declare_parameter(
      name, rclcpp::ParameterValue(default_val), desc);
    if (val.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) {
      return static_cast<double>(val.get<int64_t>());
    }
    return val.get<double>();
  }

  int runTimeProfile(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    double x0 = 0.0, y0 = 0.0, pitch0 = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      x0 = odom_x_;
      y0 = odom_y_;
      cum_odom_yaw_rad_ = 0.0;
      cum_imu_yaw_rad_ = 0.0;
      cum_gyro_yaw_rad_ = 0.0;
      pitch0 = imu_pitch_rad_;
    }

    RCLCPP_INFO(
      get_logger(),
      "Starting motor tuning profile='%s' (rate=%.0f Hz, max_travel=%.2f m, imu=%s)",
      profile_mode_.c_str(), rate_hz_, max_travel_m_, has_imu_ ? "online" : "not_detected");

    const double dt = 1.0 / rate_hz_;
    const auto t_start = std::chrono::steady_clock::now();
    double brake_start_dist = -1.0;
    bool safety_tripped = false;
    const bool is_roundtrip = (profile_mode_ == "forward_reverse");
    const double leg_s =
      target_linear_ / accel_linear_ + cruise_s_ + target_linear_ / decel_linear_;
    const double total_duration = is_roundtrip ? (leg_s + pause_s_ + leg_s + 3.5) : computeTotalDuration();
    double fused_x_m = 0.0;
    double fused_y_m = 0.0;
    bool rt_returned = false;
    double rt_settle_s = 0.0;

    while (rclcpp::ok()) {
      exec.spin_some();
      const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      if (t > total_duration) {
        break;
      }

      std::string phase;
      double cmd_v = 0.0, cmd_w = 0.0;
      evalProfile(t, phase, cmd_v, cmd_w);

      double dist = 0.0, dyaw_deg = 0.0, imu_yaw_deg = 0.0, ctrl_yaw_rad = 0.0;
      double ov = 0.0, ow = 0.0, lv = cmd_v, lw = cmd_w;
      double pitch_deg = 0.0, wy_dps = 0.0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        dist = std::hypot(odom_x_ - x0, odom_y_ - y0);
        dyaw_deg = cum_odom_yaw_rad_ * 180.0 / M_PI;
        // Pure bias-calibrated gyro avoids Madgwick accel-tilt yaw coupling during linear accel/decel;
        // 50/50 blend with calibrated wheel odom eliminates both slip spikes and long-term drift.
        ctrl_yaw_rad = (use_imu_heading_ && has_imu_) ?
          (0.5 * cum_gyro_yaw_rad_ + 0.5 * cum_odom_yaw_rad_) :
          cum_odom_yaw_rad_;
        imu_yaw_deg = (has_imu_ ? cum_gyro_yaw_rad_ : cum_imu_yaw_rad_) * 180.0 / M_PI;
        ov = odom_v_;
        ow = odom_w_;
        if (has_lim_) {
          lv = lim_v_;
          lw = lim_w_;
        }
        if (has_imu_) {
          pitch_deg = (imu_pitch_rad_ - pitch0) * 180.0 / M_PI;
          wy_dps = imu_wy_rps_ * 180.0 / M_PI;
        }
      }

      fused_x_m += ov * std::cos(ctrl_yaw_rad) * dt;
      fused_y_m += ov * std::sin(ctrl_yaw_rad) * dt;

      // Closed-loop longitudinal return to exact x=0.000 m on forward_reverse (`rt`)
      if (is_roundtrip && t >= leg_s + pause_s_) {
        const double speed_back = std::max(0.0, -ov);
        const double stop_dist = speed_back * 0.10 + (speed_back * speed_back) / (2.0 * 0.24);
        if (!rt_returned) {
          if (fused_x_m <= std::max(0.002, stop_dist)) {
            cmd_v = 0.0;
            phase = "rev_decel";
            if (std::abs(ov) < 0.008 && std::abs(fused_x_m) <= 0.015) {
              rt_returned = true;
            } else if (fused_x_m < -0.004 && std::abs(ov) < 0.015) {
              // Gentle creep forward if slightly past 0
              cmd_v = std::clamp(-1.2 * fused_x_m, 0.03, 0.07);
              phase = "rev_trim";
            }
          } else {
            const double v_bound = std::sqrt(2.0 * 0.20 * std::max(0.0, fused_x_m - 0.01));
            const double elapsed_rev = t - (leg_s + pause_s_);
            const double v_ramp = std::min(target_linear_, accel_linear_ * elapsed_rev);
            cmd_v = -std::clamp(std::min(v_bound, v_ramp), 0.04, target_linear_);
            phase = (v_bound < target_linear_) ? "rev_decel" : "rev_cruise";
          }
        } else {
          cmd_v = 0.0;
          phase = "settle";
        }
      }

      // Active cross-track (y -> 0) + heading-hold (yaw -> 0) during straight/reverse runs
      const bool is_pure_linear =
        (profile_mode_ != "angular_step" && profile_mode_ != "angular_trapezoid");
      if (is_pure_linear && hold_heading_in_linear_) {
        if (std::abs(cmd_v) > 0.01 || std::abs(ov) > 0.015) {
          const double s_dir =
            (std::abs(cmd_v) > 0.01) ? ((cmd_v > 0.0) ? 1.0 : -1.0) : ((ov >= 0.0) ? 1.0 : -1.0);
          const double yaw_ref = std::clamp(-s_dir * 3.0 * fused_y_m, -0.14, 0.14);
          cmd_w = std::clamp(k_heading_hold_ * (yaw_ref - ctrl_yaw_rad), -0.35, 0.35);
        } else if (is_roundtrip && rt_returned) {
          // Final stationary heading check (1.0 deg deadband avoids left-right hunting)
          if (std::abs(ctrl_yaw_rad) > 0.0175 && rt_settle_s < 0.01) {
            cmd_w = std::clamp(1.1 * (-ctrl_yaw_rad), -0.14, 0.14);
          } else {
            cmd_w = 0.0;
            rt_settle_s += dt;
            if (rt_settle_s >= 0.45) {
              publishTwist(0.0, 0.0);
              samples_.push_back(
                {t, phase, 0.0, 0.0, lv, lw, ov, ow, std::hypot(fused_x_m, fused_y_m),
                  dyaw_deg, imu_yaw_deg, pitch_deg, wy_dps});
              break;
            }
          }
        }
      }

      if (dist >= max_travel_m_) {
        if (!safety_tripped) {
          RCLCPP_WARN(
            get_logger(),
            "Safety fence reached (%.3f m >= %.3f m). Commanding immediate zero!",
            dist, max_travel_m_);
          safety_tripped = true;
        }
        phase = "safety_stop";
        cmd_v = 0.0;
        cmd_w = 0.0;
      }

      if ((phase == "decel" || phase == "step_stop" || phase == "safety_stop") &&
        brake_start_dist < 0.0)
      {
        brake_start_dist = dist;
      }

      publishTwist(cmd_v, cmd_w);
      samples_.push_back(
        {t, phase, cmd_v, cmd_w, lv, lw, ov, ow, dist, dyaw_deg, imu_yaw_deg, pitch_deg, wy_dps});

      if (safety_tripped && std::abs(ov) < 0.005 && std::abs(ow) < 0.01) {
        break;
      }

      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }

    sendZeroStop();
    summarizeAndExport(brake_start_dist);
    return 0;
  }

  int runTurnAngleClosedLoop(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    double x0 = 0.0, y0 = 0.0, pitch0 = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      x0 = odom_x_;
      y0 = odom_y_;
      cum_odom_yaw_rad_ = 0.0;
      cum_imu_yaw_rad_ = 0.0;
      pitch0 = imu_pitch_rad_;
    }

    const double target_rad = target_angle_deg_ * M_PI / 180.0;
    const double primary_dir = (target_rad >= 0.0) ? 1.0 : -1.0;
    constexpr double kAcceptBandRad = 1.2 * M_PI / 180.0;   // <= 1.2 deg on first stop -> done in ONE glide!
    constexpr double kTrimStopRad = 0.6 * M_PI / 180.0;

    const bool imu_ctrl = use_imu_heading_ && has_imu_;
    RCLCPP_INFO(
      get_logger(),
      "Starting closed-loop in-place turn: target=%+.1f deg (feedback=%s, max_w=%.2f rad/s, decel=%.2f rad/s^2)",
      target_angle_deg_, imu_ctrl ? "IMU_SLIP_COMPENSATED" : "ODOM", target_angular_, decel_angular_);

    const double dt = 1.0 / rate_hz_;
    const auto t_start = std::chrono::steady_clock::now();
    bool primary_stopped = false;
    bool in_recovery_trim = false;
    double trim_dir = 0.0;
    bool converged = false;
    double post_converge_s = 0.0;
    double prev_w_mag = 0.0;
    double brake_start_yaw_deg = -1.0;

    while (rclcpp::ok()) {
      exec.spin_some();
      const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

      double dist = 0.0, odom_yaw_rad = 0.0, imu_yaw_rad = 0.0;
      double ov = 0.0, ow = 0.0, lv = 0.0, lw = 0.0, iwz = 0.0;
      double pitch_deg = 0.0, wy_dps = 0.0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        dist = std::hypot(odom_x_ - x0, odom_y_ - y0);
        odom_yaw_rad = cum_odom_yaw_rad_;
        imu_yaw_rad = cum_imu_yaw_rad_;
        ov = odom_v_;
        ow = odom_w_;
        iwz = imu_wz_rps_;
        if (has_lim_) {
          lv = lim_v_;
          lw = lim_w_;
        }
        if (has_imu_) {
          pitch_deg = (imu_pitch_rad_ - pitch0) * 180.0 / M_PI;
          wy_dps = imu_wy_rps_ * 180.0 / M_PI;
        }
      }

      const double ctrl_yaw_rad = imu_ctrl ? imu_yaw_rad : odom_yaw_rad;
      const double err_rad = target_rad - ctrl_yaw_rad;
      const double abs_err = std::abs(err_rad);
      const double meas_w = imu_ctrl ? iwz : (has_lim_ ? lw : ow);
      const double active_w = std::abs(meas_w);
      const double predicted_coast_rad =
        active_w * turn_lookahead_s_ + (active_w * active_w) / (2.0 * 1.30);

      std::string phase = "turn_cruise";
      double cmd_w = 0.0;

      if (t > turn_timeout_s_ && !converged) {
        RCLCPP_WARN(
          get_logger(), "Turn timed out at %.2f s (yaw=%.2f deg)", t, ctrl_yaw_rad * 180.0 / M_PI);
        converged = true;
        phase = "timeout_stop";
      } else if (!primary_stopped) {
        // Single smooth primary glide (no oscillation!)
        const double signed_rem = primary_dir * err_rad;
        if (signed_rem <= std::max(0.004, predicted_coast_rad)) {
          primary_stopped = true;
          phase = "settle";
          cmd_w = 0.0;
        } else {
          constexpr double kCreepLeadRad = 0.07;  // ~4 deg smooth final glide
          const double rem_eff = std::max(0.0, signed_rem - kCreepLeadRad);
          const double w_decel_bound = std::sqrt(2.0 * decel_angular_ * rem_eff);
          double w_mag = std::clamp(w_decel_bound, min_angular_, target_angular_);
          if (w_decel_bound < target_angular_) {
            phase = "decel";
            if (brake_start_yaw_deg < 0.0) {
              brake_start_yaw_deg = std::abs(ctrl_yaw_rad * 180.0 / M_PI);
            }
          } else if (prev_w_mag + 1e-3 < target_angular_) {
            phase = "accel";
          }
          w_mag = std::min(w_mag, prev_w_mag + accel_angular_ * dt);
          prev_w_mag = w_mag;
          cmd_w = primary_dir * w_mag;
        }
      } else if (!converged) {
        // Wait until primary coast finishes; accept immediately if within 1.2 deg,
        // or do AT MOST ONE unidirectional recovery pass if Wi-Fi lag caused >1.2 deg error.
        if (!in_recovery_trim) {
          cmd_w = 0.0;
          phase = "settle";
          if (active_w < 0.02) {
            if (abs_err <= kAcceptBandRad) {
              converged = true;
            } else {
              in_recovery_trim = true;
              trim_dir = (err_rad >= 0.0) ? 1.0 : -1.0;
            }
          }
        } else {
          const double signed_trim_rem = trim_dir * err_rad;
          if (signed_trim_rem <= std::max(kTrimStopRad, predicted_coast_rad)) {
            converged = true;
            phase = "settle";
            cmd_w = 0.0;
          } else {
            phase = "trim";
            cmd_w = trim_dir * std::clamp(1.2 * signed_trim_rem, 0.09, 0.18);
          }
        }
      } else {
        phase = "settle";
        cmd_w = 0.0;
        post_converge_s += dt;
        if (post_converge_s >= std::min(settle_s_, 0.6)) {
          break;
        }
      }

      if (!has_lim_) {
        lw = cmd_w;
      }

      publishTwist(0.0, cmd_w);
      samples_.push_back(
        {t, phase, 0.0, cmd_w, lv, lw, ov, ow, dist, odom_yaw_rad * 180.0 / M_PI,
          imu_yaw_rad * 180.0 / M_PI, pitch_deg, wy_dps});

      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }

    sendZeroStop();
    summarizeTurnAndExport(brake_start_yaw_deg);
    return 0;
  }

  int runSlalomClosedLoop(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    double x0 = 0.0, y0 = 0.0, pitch0 = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      x0 = odom_x_;
      y0 = odom_y_;
      cum_odom_yaw_rad_ = 0.0;
      cum_imu_yaw_rad_ = 0.0;
      pitch0 = imu_pitch_rad_;
    }

    // Effective track width (0.288 * 1.0513 = 0.3028 m) -> keep outer wheel safely <= 0.225 m/s
    constexpr double kEffTrackM = 0.3028;
    constexpr double kWheelSafeMps = 0.225;
    const double v_straight = std::min(target_linear_, 0.22);
    const double v_corner = std::min(
      v_straight, kWheelSafeMps / (1.0 + 0.5 * kEffTrackM / slalom_radius_m_));
    const double w_corner = v_corner / slalom_radius_m_;
    const double turn_rad = slalom_turn_deg_ * M_PI / 180.0;
    const bool imu_ctrl = use_imu_heading_ && has_imu_;

    RCLCPP_INFO(
      get_logger(),
      "Starting slalom (feedback=%s, straight %.2fm -> right -%.0fdeg -> left +%.0fdeg -> finish %.2fm): "
      "v_str=%.2f m/s, v_crn=%.2f m/s, w_crn=%.2f rad/s (R=%.2fm)",
      imu_ctrl ? "IMU_SLIP_COMPENSATED" : "ODOM",
      slalom_straight_m_, slalom_turn_deg_, slalom_turn_deg_, slalom_finish_m_,
      v_straight, v_corner, w_corner, slalom_radius_m_);

    enum class Stage { STRAIGHT_1, TURN_RIGHT, TURN_LEFT, FINISH_STRAIGHT, SETTLE };
    Stage stage = Stage::STRAIGHT_1;

    const double dt = 1.0 / rate_hz_;
    const auto t_start = std::chrono::steady_clock::now();
    double prev_ox = x0, prev_oy = y0;
    double fused_fwd_m = 0.0, fused_lat_m = 0.0;
    double finish_start_fwd = 0.0, finish_start_lat = 0.0;
    double settle_start_s = 0.0;
    double min_yaw_deg = 0.0;
    double max_outer_wheel_mps = 0.0;
    double slip_timer_s = 0.0;
    double escape_start_s = -1.0;
    int escape_attempts = 0;

    while (rclcpp::ok()) {
      exec.spin_some();
      const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      if (t > turn_timeout_s_ + 5.0) {
        RCLCPP_WARN(get_logger(), "Slalom timed out at %.2f s", t);
        break;
      }

      double ox = 0.0, oy = 0.0, dist = 0.0, odom_yaw_rad = 0.0, imu_yaw_rad = 0.0;
      double ov = 0.0, ow = 0.0, lv = 0.0, lw = 0.0, iwz = 0.0;
      double pitch_deg = 0.0, wy_dps = 0.0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ox = odom_x_;
        oy = odom_y_;
        odom_yaw_rad = cum_odom_yaw_rad_;
        imu_yaw_rad = cum_imu_yaw_rad_;
        ov = odom_v_;
        ow = odom_w_;
        iwz = imu_wz_rps_;
        if (has_lim_) {
          lv = lim_v_;
          lw = lim_w_;
        }
        if (has_imu_) {
          pitch_deg = (imu_pitch_rad_ - pitch0) * 180.0 / M_PI;
          wy_dps = imu_wy_rps_ * 180.0 / M_PI;
        }
      }

      const double ctrl_yaw_rad = imu_ctrl ? imu_yaw_rad : odom_yaw_rad;
      // Only integrate wheel forward arc ds when NOT spinning in place stuck!
      const bool wheel_spinning_stuck =
        (imu_ctrl && std::abs(ow) > 0.25 && std::abs(iwz) < 0.04);
      const double step_ds = std::copysign(
        std::hypot(ox - prev_ox, oy - prev_oy), (ov >= 0.0 ? 1.0 : -1.0));
      prev_ox = ox;
      prev_oy = oy;
      if (!wheel_spinning_stuck && std::abs(step_ds) < 0.05) {
        fused_fwd_m += step_ds * std::cos(ctrl_yaw_rad);
        fused_lat_m += step_ds * std::sin(ctrl_yaw_rad);
      }
      dist = std::hypot(fused_fwd_m, fused_lat_m);

      min_yaw_deg = std::min(min_yaw_deg, ctrl_yaw_rad * 180.0 / M_PI);
      max_outer_wheel_mps = std::max(
        max_outer_wheel_mps, std::abs(ov) + 0.5 * kEffTrackM * std::abs(ow));

      if (dist >= max_travel_m_ && stage != Stage::SETTLE) {
        RCLCPP_WARN(
          get_logger(), "Safety fence reached (%.3f m >= %.3f m). Stopping!", dist, max_travel_m_);
        stage = Stage::SETTLE;
        settle_start_s = t;
      }

      // Slip / high-center detector & automatic unstick escape
      if (enable_slip_escape_ && stage != Stage::SETTLE && escape_start_s < 0.0) {
        if (wheel_spinning_stuck) {
          slip_timer_s += dt;
          if (slip_timer_s >= 0.35) {
            slip_timer_s = 0.0;
            if (escape_attempts < max_escape_attempts_) {
              ++escape_attempts;
              escape_start_s = t;
              RCLCPP_WARN(
                get_logger(),
                "Wheel slip/lift detected (odom_w=%+.2f, imu_wz=%+.2f rad/s)! "
                "Executing unstick escape #%d/%d...",
                ow, iwz, escape_attempts, max_escape_attempts_);
            } else {
              RCLCPP_ERROR(
                get_logger(),
                "Still stuck on uneven floor after %d escape attempts. Stopping safely.",
                max_escape_attempts_);
              stage = Stage::SETTLE;
              settle_start_s = t;
            }
          }
        } else {
          slip_timer_s = 0.0;
        }
      }

      double cmd_v = 0.0, cmd_w = 0.0;
      std::string phase;

      if (escape_start_s >= 0.0) {
        const double te = t - escape_start_s;
        // Need ~0.6s for SpeedLimiter (+0.14 -> 0) plus ~0.9s actual reverse (-0.18 m/s) to clear bump
        if (te < 1.50) {
          phase = "escape_back";
          cmd_v = -0.18;
          cmd_w = 0.0;
        } else if (te < 2.60) {
          phase = "escape_fwd";
          cmd_v = 0.20;
          if (stage == Stage::TURN_RIGHT) {
            cmd_w = -0.25;
          } else if (stage == Stage::TURN_LEFT) {
            cmd_w = +0.25;
          } else {
            cmd_w = 0.0;
          }
        } else {
          escape_start_s = -1.0;
        }
      }

      if (escape_start_s < 0.0 && stage == Stage::STRAIGHT_1) {
        phase = "straight_1";
        if (fused_fwd_m >= slalom_straight_m_) {
          stage = Stage::TURN_RIGHT;
        } else {
          cmd_v = v_straight;
          cmd_w = std::clamp(k_heading_hold_ * (0.0 - ctrl_yaw_rad), -0.4, 0.4);
        }
      }

      if (escape_start_s < 0.0 && stage == Stage::TURN_RIGHT) {
        phase = "turn_right";
        const double active_w = std::abs(imu_ctrl ? iwz : (has_lim_ ? lw : ow));
        const double flip_lead_rad =
          active_w * turn_lookahead_s_ + (active_w * active_w) / (2.0 * 0.90);
        if (ctrl_yaw_rad <= -(turn_rad - flip_lead_rad)) {
          stage = Stage::TURN_LEFT;
        } else {
          cmd_v = v_corner;
          cmd_w = -w_corner;
        }
      }

      if (escape_start_s < 0.0 && stage == Stage::TURN_LEFT) {
        phase = "turn_left";
        const double rem_to_zero = 0.0 - ctrl_yaw_rad;
        const double active_w = std::abs(imu_ctrl ? iwz : (has_lim_ ? lw : ow));
        const double align_lead_rad = active_w * turn_lookahead_s_ + 0.025;
        if (rem_to_zero <= align_lead_rad) {
          stage = Stage::FINISH_STRAIGHT;
          finish_start_fwd = fused_fwd_m;
          finish_start_lat = fused_lat_m;
        } else {
          cmd_v = v_corner;
          const double w_taper = std::clamp(2.4 * rem_to_zero, 0.12, w_corner);
          cmd_w = w_taper;
        }
      }

      if (escape_start_s < 0.0 && stage == Stage::FINISH_STRAIGHT) {
        phase = "finish_straight";
        const double seg_d = std::hypot(
          fused_fwd_m - finish_start_fwd, fused_lat_m - finish_start_lat);
        const double rem_d = slalom_finish_m_ - seg_d;
        const double stop_d = std::abs(ov) * turn_lookahead_s_ + (ov * ov) / (2.0 * 0.26);
        if (rem_d <= std::max(0.01, stop_d)) {
          stage = Stage::SETTLE;
          settle_start_s = t;
          phase = "settle";
        } else {
          cmd_v = std::clamp(std::sqrt(2.0 * decel_linear_ * rem_d), 0.06, v_corner);
          cmd_w = std::clamp(2.2 * (0.0 - ctrl_yaw_rad), -0.5, 0.5);
        }
      }

      if (stage == Stage::SETTLE) {
        phase = "settle";
        cmd_v = 0.0;
        cmd_w = 0.0;
        if (t - settle_start_s >= settle_s_) {
          break;
        }
      }

      if (!has_lim_) {
        lv = cmd_v;
        lw = cmd_w;
      }

      publishTwist(cmd_v, cmd_w);
      samples_.push_back(
        {t, phase, cmd_v, cmd_w, lv, lw, ov, ow, dist, odom_yaw_rad * 180.0 / M_PI,
          imu_yaw_rad * 180.0 / M_PI, pitch_deg, wy_dps});

      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }

    sendZeroStop();
    summarizeSlalomAndExport(min_yaw_deg, fused_fwd_m, fused_lat_m, max_outer_wheel_mps);
    return 0;
  }

  bool waitForOdom(rclcpp::executors::SingleThreadedExecutor & exec, double timeout_s)
  {
    const auto t0 = std::chrono::steady_clock::now();
    while (rclcpp::ok()) {
      exec.spin_some();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (has_odom_) {
          return true;
        }
      }
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >
        timeout_s)
      {
        return false;
      }
      std::this_thread::sleep_for(20ms);
    }
    return false;
  }

  void calibrateImuAtRest(rclcpp::executors::SingleThreadedExecutor & exec, double window_s)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      gyro_bias_sum_ = 0.0;
      gyro_bias_count_ = 0;
      calibrating_gyro_ = true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    while (rclcpp::ok() &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < window_s)
    {
      exec.spin_some();
      std::this_thread::sleep_for(10ms);
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      calibrating_gyro_ = false;
      if (gyro_bias_count_ >= 5) {
        gyro_bias_wz_ = gyro_bias_sum_ / static_cast<double>(gyro_bias_count_);
      }
      cum_imu_yaw_rad_ = 0.0;
      cum_gyro_yaw_rad_ = 0.0;
    }
  }

  void publishTwist(double v, double w)
  {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now();
    msg.header.frame_id = base_frame_id_;
    msg.twist.linear.x = v;
    msg.twist.angular.z = w;
    cmd_pub_->publish(msg);
  }

  double computeTotalDuration() const
  {
    if (profile_mode_ == "linear_step" || profile_mode_ == "reverse_step" ||
      profile_mode_ == "angular_step")
    {
      return cruise_s_ + settle_s_;
    }
    if (profile_mode_ == "angular_trapezoid") {
      const double ta = target_angular_ / accel_angular_;
      const double td = target_angular_ / decel_angular_;
      return ta + cruise_s_ + td + settle_s_;
    }
    if (profile_mode_ == "forward_reverse") {
      const double ta = target_linear_ / accel_linear_;
      const double td = target_linear_ / decel_linear_;
      const double leg = ta + cruise_s_ + td;
      return leg + pause_s_ + leg + settle_s_;
    }
    const double ta = target_linear_ / accel_linear_;
    const double td = target_linear_ / decel_linear_;
    return ta + cruise_s_ + td + settle_s_;
  }

  static double evalSingleTrapezoid(
    double t, double target, double accel, double cruise_s, double decel, std::string & phase)
  {
    const double ta = target / accel;
    const double td = target / decel;
    if (t < 0.0) {
      phase = "idle";
      return 0.0;
    } else if (t < ta) {
      phase = "accel";
      return accel * t;
    } else if (t < ta + cruise_s) {
      phase = "cruise";
      return target;
    } else if (t < ta + cruise_s + td) {
      phase = "decel";
      return std::max(0.0, target - decel * (t - ta - cruise_s));
    }
    phase = "settle";
    return 0.0;
  }

  void evalProfile(double t, std::string & phase, double & cmd_v, double & cmd_w) const
  {
    cmd_v = 0.0;
    cmd_w = 0.0;

    if (profile_mode_ == "linear_step" || profile_mode_ == "reverse_step") {
      const double sign = (profile_mode_ == "reverse_step") ? -1.0 : linear_sign_;
      if (t < cruise_s_) {
        phase = "step_cruise";
        cmd_v = sign * target_linear_;
      } else {
        phase = "step_stop";
        cmd_v = 0.0;
      }
      return;
    }

    if (profile_mode_ == "angular_step") {
      if (t < cruise_s_) {
        phase = "step_cruise";
        cmd_w = angular_sign_ * target_angular_;
      } else {
        phase = "step_stop";
        cmd_w = 0.0;
      }
      return;
    }

    if (profile_mode_ == "angular_trapezoid") {
      cmd_w = angular_sign_ * evalSingleTrapezoid(
        t, target_angular_, accel_angular_, cruise_s_, decel_angular_, phase);
      return;
    }

    if (profile_mode_ == "reverse_trapezoid") {
      cmd_v = -evalSingleTrapezoid(
        t, target_linear_, accel_linear_, cruise_s_, decel_linear_, phase);
      return;
    }

    if (profile_mode_ == "forward_reverse") {
      const double ta = target_linear_ / accel_linear_;
      const double td = target_linear_ / decel_linear_;
      const double leg = ta + cruise_s_ + td;
      if (t < leg) {
        cmd_v = evalSingleTrapezoid(
          t, target_linear_, accel_linear_, cruise_s_, decel_linear_, phase);
        phase = "fwd_" + phase;
      } else if (t < leg + pause_s_) {
        phase = "pause";
        cmd_v = 0.0;
      } else {
        std::string sub;
        cmd_v = -evalSingleTrapezoid(
          t - leg - pause_s_, target_linear_, accel_linear_, cruise_s_, decel_linear_, sub);
        phase = (sub == "settle") ? "settle" : ("rev_" + sub);
      }
      return;
    }

    cmd_v = linear_sign_ * evalSingleTrapezoid(
      t, target_linear_, accel_linear_, cruise_s_, decel_linear_, phase);
  }

  void exportCsv() const
  {
    if (csv_path_.empty()) {
      return;
    }
    try {
      std::filesystem::path p(csv_path_);
      if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
      }
      std::ofstream ofs(p);
      ofs << "t_s,phase,cmd_v_mps,cmd_w_rps,lim_v_mps,lim_w_rps,odom_v_mps,odom_w_rps,"
             "dist_m,yaw_deg,imu_yaw_deg,imu_pitch_deg,imu_pitch_rate_dps\n";
      ofs << std::fixed << std::setprecision(5);
      for (const auto & s : samples_) {
        ofs << s.t_s << "," << s.phase << "," << s.cmd_v << "," << s.cmd_w << ","
            << s.lim_v << "," << s.lim_w << ","
            << s.odom_v << "," << s.odom_w << "," << s.dist_m << "," << s.yaw_deg << ","
            << s.imu_yaw_deg << "," << s.pitch_deg << "," << s.pitch_rate_dps << "\n";
      }
      std::cout << "  CSV saved to          : " << csv_path_ << "\n";
    } catch (const std::exception & e) {
      std::cerr << "  Failed to write CSV '" << csv_path_ << "': " << e.what() << "\n";
    }
  }

  void summarizeTurnAndExport(double brake_start_yaw_deg) const
  {
    if (samples_.size() < 3) {
      return;
    }

    double peak_w = 0.0;
    double peak_accel = 0.0;
    double peak_decel = 0.0;
    double max_xy_drift_m = 0.0;
    double peak_abs_pitch_deg = 0.0;
    double peak_abs_pitch_rate_dps = 0.0;
    double lim_sq_err_sum = 0.0;

    for (size_t i = 0; i < samples_.size(); ++i) {
      const auto & s = samples_[i];
      peak_w = std::max(peak_w, std::abs(s.odom_w));
      max_xy_drift_m = std::max(max_xy_drift_m, s.dist_m);
      peak_abs_pitch_deg = std::max(peak_abs_pitch_deg, std::abs(s.pitch_deg));
      peak_abs_pitch_rate_dps = std::max(peak_abs_pitch_rate_dps, std::abs(s.pitch_rate_dps));
      lim_sq_err_sum += (s.lim_w - s.odom_w) * (s.lim_w - s.odom_w);

      if (i >= 5) {
        const double dt_win = samples_[i].t_s - samples_[i - 5].t_s;
        if (dt_win > 1e-3) {
          const double dw_dt = (std::abs(s.odom_w) - std::abs(samples_[i - 5].odom_w)) / dt_win;
          peak_accel = std::max(peak_accel, dw_dt);
          peak_decel = std::min(peak_decel, dw_dt);
        }
      }
    }

    const double lim_rmse = std::sqrt(lim_sq_err_sum / static_cast<double>(samples_.size()));
    const double final_odom_yaw_deg = samples_.back().yaw_deg;
    const double final_imu_yaw_deg = samples_.back().imu_yaw_deg;
    const double odom_err_deg = final_odom_yaw_deg - target_angle_deg_;
    const double brake_span_deg =
      (brake_start_yaw_deg >= 0.0) ?
      std::max(0.0, std::abs(final_odom_yaw_deg) - brake_start_yaw_deg) : 0.0;

    std::cout << "\n==============================================================\n"
              << " In-Place Rotation Summary (turn_angle)\n"
              << "--------------------------------------------------------------\n"
              << std::fixed << std::setprecision(3)
              << "  Target angle          : " << std::showpos << target_angle_deg_ << std::noshowpos
              << " deg\n"
              << "  Odom final angle      : " << std::showpos << final_odom_yaw_deg << " deg  (error: "
              << odom_err_deg << " deg)\n" << std::noshowpos;
    if (has_imu_) {
      const double odom_vs_imu_deg = final_odom_yaw_deg - final_imu_yaw_deg;
      std::cout << "  IMU gyro angle        : " << std::showpos << final_imu_yaw_deg
                << " deg  (odom - imu: " << odom_vs_imu_deg << " deg)\n" << std::noshowpos;
    }
    std::cout << "  Peak angular speed    : " << peak_w << " rad/s (" << (peak_w * 180.0 / M_PI)
              << " deg/s)\n"
              << "  Limiter->odom RMSE    : " << lim_rmse << " rad/s\n"
              << "  Measured peak accel   : +" << peak_accel << " rad/s^2\n"
              << "  Measured peak decel   : " << peak_decel << " rad/s^2\n"
              << "  Decel arc             : " << brake_span_deg << " deg\n"
              << "  Center XY drift (max) : " << (max_xy_drift_m * 1000.0) << " mm\n"
              << "  Max IMU pitch tilt    : " << peak_abs_pitch_deg << " deg\n"
              << "  Max IMU pitch rate    : " << peak_abs_pitch_rate_dps << " deg/s\n";
    exportCsv();
    std::cout << "==============================================================\n";
  }

  void summarizeSlalomAndExport(
    double min_yaw_deg, double final_fwd_m, double final_lat_m, double max_outer_wheel_mps) const
  {
    if (samples_.size() < 3) {
      return;
    }

    double lim_v_sq = 0.0, lim_w_sq = 0.0;
    double peak_abs_pitch_deg = 0.0, peak_abs_pitch_rate_dps = 0.0;
    for (const auto & s : samples_) {
      lim_v_sq += (s.lim_v - s.odom_v) * (s.lim_v - s.odom_v);
      lim_w_sq += (s.lim_w - s.odom_w) * (s.lim_w - s.odom_w);
      peak_abs_pitch_deg = std::max(peak_abs_pitch_deg, std::abs(s.pitch_deg));
      peak_abs_pitch_rate_dps = std::max(peak_abs_pitch_rate_dps, std::abs(s.pitch_rate_dps));
    }
    const double n = static_cast<double>(samples_.size());
    const double final_yaw_deg = samples_.back().yaw_deg;
    const double final_imu_yaw_deg = samples_.back().imu_yaw_deg;

    // Theoretical S-curve displacement: 2 arcs of radius R & angle theta + 2 straights
    const double th = slalom_turn_deg_ * M_PI / 180.0;
    const double ref_fwd_m = slalom_straight_m_ + 2.0 * slalom_radius_m_ * std::sin(th) +
      slalom_finish_m_;
    const double ref_lat_m = -2.0 * slalom_radius_m_ * (1.0 - std::cos(th));

    std::cout << "\n==============================================================\n"
              << " Continuous Straight -> Right -> Left Summary (slalom)\n"
              << "--------------------------------------------------------------\n"
              << std::fixed << std::setprecision(3)
              << "  Peak right-turn angle : " << std::showpos << min_yaw_deg << " deg  (target: -"
              << std::noshowpos << slalom_turn_deg_ << " deg)\n"
              << "  Final heading (odom)  : " << std::showpos << final_yaw_deg
              << " deg  (target: +0.000 deg)\n" << std::noshowpos;
    if (has_imu_) {
      std::cout << "  Final heading (IMU)   : " << std::showpos << final_imu_yaw_deg << " deg\n"
                << std::noshowpos;
    }
    std::cout << "  Forward travel (X)    : " << final_fwd_m << " m  (nominal: " << ref_fwd_m
              << " m)\n"
              << "  Lateral shift  (Y)    : " << std::showpos << final_lat_m
              << " m  (nominal: " << ref_lat_m << " m, - = right)\n" << std::noshowpos
              << "  Max outer wheel speed : " << max_outer_wheel_mps << " m/s "
              << (max_outer_wheel_mps <= 0.236 ? "(UNSATURATED)" : "(NEAR SATURATION)") << "\n"
              << "  Limiter->odom RMSE    : " << std::sqrt(lim_v_sq / n) << " m/s, "
              << std::sqrt(lim_w_sq / n) << " rad/s\n"
              << "  Max IMU pitch / rate  : " << peak_abs_pitch_deg << " deg / "
              << peak_abs_pitch_rate_dps << " deg/s\n";
    exportCsv();
    std::cout << "==============================================================\n";
  }

  void summarizeAndExport(double brake_start_dist) const
  {
    if (samples_.size() < 3) {
      return;
    }

    const bool is_angular =
      (profile_mode_ == "angular_trapezoid" || profile_mode_ == "angular_step");
    const double target_mag = is_angular ? target_angular_ : target_linear_;
    double peak_lim = 0.0;
    for (const auto & s : samples_) {
      peak_lim = std::max(peak_lim, std::abs(is_angular ? s.lim_w : s.lim_v));
    }
    const double ref_mag = (has_lim_ && peak_lim > 1e-3) ? std::min(target_mag, peak_lim) :
      target_mag;

    double peak_speed = 0.0;
    double peak_accel = 0.0;
    double peak_decel = 0.0;
    double peak_abs_pitch_deg = 0.0;
    double peak_abs_pitch_rate_dps = 0.0;
    double sq_err_sum = 0.0;
    double lim_sq_err_sum = 0.0;

    double t_10_up = -1.0, t_90_up = -1.0;
    double t_90_dn = -1.0, t_10_dn = -1.0;
    bool reached_cruise = false;

    for (size_t i = 0; i < samples_.size(); ++i) {
      const auto & s = samples_[i];
      const double meas = is_angular ? s.odom_w : s.odom_v;
      const double cmd = is_angular ? s.cmd_w : s.cmd_v;
      const double lim = is_angular ? s.lim_w : s.lim_v;
      peak_speed = std::max(peak_speed, std::abs(meas));
      peak_abs_pitch_deg = std::max(peak_abs_pitch_deg, std::abs(s.pitch_deg));
      peak_abs_pitch_rate_dps = std::max(peak_abs_pitch_rate_dps, std::abs(s.pitch_rate_dps));
      sq_err_sum += (cmd - meas) * (cmd - meas);
      lim_sq_err_sum += (lim - meas) * (lim - meas);

      if (!reached_cruise) {
        if (t_10_up < 0.0 && std::abs(meas) >= 0.10 * ref_mag) {
          t_10_up = s.t_s;
        }
        if (t_90_up < 0.0 && std::abs(meas) >= 0.90 * ref_mag) {
          t_90_up = s.t_s;
          reached_cruise = true;
        }
      } else if (s.phase == "decel" || s.phase == "step_stop" || s.phase == "settle") {
        if (t_90_dn < 0.0 && std::abs(meas) <= 0.90 * ref_mag) {
          t_90_dn = s.t_s;
        }
        if (t_90_dn >= 0.0 && t_10_dn < 0.0 && std::abs(meas) <= 0.10 * ref_mag) {
          t_10_dn = s.t_s;
        }
      }

      if (i >= 5) {
        const double dt_win = samples_[i].t_s - samples_[i - 5].t_s;
        if (dt_win > 1e-3) {
          const double m_prev = is_angular ? samples_[i - 5].odom_w : samples_[i - 5].odom_v;
          const double dv_dt = (meas - m_prev) / dt_win;
          peak_accel = std::max(peak_accel, dv_dt);
          peak_decel = std::min(peak_decel, dv_dt);
        }
      }
    }

    const double rmse = std::sqrt(sq_err_sum / static_cast<double>(samples_.size()));
    const double lim_rmse = std::sqrt(lim_sq_err_sum / static_cast<double>(samples_.size()));
    const double final_dist = samples_.back().dist_m;
    const double final_yaw_deg = samples_.back().yaw_deg;
    const double final_imu_yaw_deg = samples_.back().imu_yaw_deg;
    const double braking_dist_m =
      (brake_start_dist >= 0.0) ? std::max(0.0, final_dist - brake_start_dist) : 0.0;
    const double rise_time_s = (t_10_up >= 0.0 && t_90_up >= t_10_up) ? (t_90_up - t_10_up) : -1.0;
    const double fall_time_s = (t_90_dn >= 0.0 && t_10_dn >= t_90_dn) ? (t_10_dn - t_90_dn) : -1.0;
    const std::string unit = is_angular ? "rad/s" : "m/s";

    std::cout << "\n==============================================================\n"
              << " Motor Accel/Decel Tuning Summary (" << profile_mode_ << ")\n"
              << "--------------------------------------------------------------\n"
              << std::fixed << std::setprecision(3)
              << "  Target / Peak speed   : " << target_mag << " / " << peak_speed << " " << unit
              << "\n"
              << "  Raw cmd->odom RMSE    : " << rmse << " " << unit << "\n"
              << "  Limiter->odom RMSE    : " << lim_rmse << " " << unit
              << (has_lim_ ? " (pure wheel tracking)" : " (cmd_vel_out inactive)") << "\n"
              << "  Measured peak accel   : +" << peak_accel << " " << unit << "^2\n"
              << "  Measured peak decel   : " << peak_decel << " " << unit << "^2\n"
              << "  10%->90% rise time    : "
              << (rise_time_s >= 0.0 ? std::to_string(rise_time_s).substr(0, 5) + " s" : "N/A")
              << "\n"
              << "  90%->10% brake time   : "
              << (fall_time_s >= 0.0 ? std::to_string(fall_time_s).substr(0, 5) + " s" : "N/A")
              << "\n"
              << "  Total displacement    : " << final_dist << " m  (odom yaw: " << final_yaw_deg
              << " deg, imu yaw: " << final_imu_yaw_deg << " deg)\n"
              << "  Braking distance      : " << braking_dist_m << " m\n"
              << "  Max IMU pitch tilt    : " << peak_abs_pitch_deg << " deg\n"
              << "  Max IMU pitch rate    : " << peak_abs_pitch_rate_dps << " deg/s\n";

    exportCsv();
    std::cout << "==============================================================\n";
  }

  std::string base_frame_id_;
  double rate_hz_{50.0};
  bool use_imu_heading_{true};
  bool hold_heading_in_linear_{true};
  double k_heading_hold_{2.0};
  bool enable_slip_escape_{true};
  int max_escape_attempts_{2};
  std::string profile_mode_;
  double linear_sign_{1.0};
  double angular_sign_{1.0};
  double target_linear_{0.235};
  double accel_linear_{0.28};
  double decel_linear_{0.30};

  double target_angle_deg_{90.0};
  double target_angular_{0.85};
  double min_angular_{0.12};
  double accel_angular_{1.20};
  double decel_angular_{0.65};
  double yaw_tolerance_deg_{0.2};
  double turn_lookahead_s_{0.11};
  double turn_timeout_s_{15.0};

  double slalom_straight_m_{0.25};
  double slalom_turn_deg_{55.0};
  double slalom_radius_m_{0.22};
  double slalom_finish_m_{0.15};

  double cruise_s_{2.0};
  double pause_s_{1.0};
  double settle_s_{1.5};
  double max_travel_m_{1.20};
  std::string csv_path_;

  std::mutex mutex_;
  double odom_x_{0.0}, odom_y_{0.0}, odom_yaw_{0.0}, cum_odom_yaw_rad_{0.0};
  double odom_v_{0.0}, odom_w_{0.0};
  double lim_v_{0.0}, lim_w_{0.0};
  double imu_pitch_rad_{0.0}, imu_wy_rps_{0.0}, imu_wz_rps_{0.0}, imu_yaw_{0.0};
  double cum_imu_yaw_rad_{0.0};
  double cum_gyro_yaw_rad_{0.0};
  double last_imu_stamp_s_{-1.0};
  double gyro_bias_wz_{0.0};
  double gyro_bias_sum_{0.0};
  int gyro_bias_count_{0};
  bool calibrating_gyro_{false};
  bool has_odom_{false};
  bool has_lim_{false};
  bool has_imu_{false};

  std::vector<Sample> samples_;

  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr lim_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<factrio_navigation::MotorAccelTunerNode>();
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  const int rc = node->run(exec);
  node->sendZeroStop();
  rclcpp::shutdown();
  return rc;
}
