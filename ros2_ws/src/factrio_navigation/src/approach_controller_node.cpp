// Runs ON THE ROBOT. ApproachPoint action server: drives the base toward a point in the odom
// frame and stops when the camera is `standoff_m` away from it. The control loop runs locally on
// odometry at `rate_hz`, so Wi-Fi delays never reach /cmd_vel.
// Fine mode (goal sets reverse_max_m > 0 or align_final_yaw), used for the last ~10 cm after Nav2:
//   target behind and closer than reverse_max_m -> back up instead of turning round;
//   within `creep_radius_m` -> straight creep on the along-track error only (no chasing the point
//   sideways), done when it is below `tolerance_m`; then optionally turn in place to final_yaw.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include "factrio_interfaces/action/approach_point.hpp"

using ApproachPoint = factrio_interfaces::action::ApproachPoint;
using GoalHandle = rclcpp_action::ServerGoalHandle<ApproachPoint>;
using namespace std::chrono_literals;

namespace factrio_navigation
{

class ApproachControllerNode : public rclcpp::Node
{
public:
  ApproachControllerNode()
  : Node("approach_controller_node")
  {
    rate_hz_ = declare_parameter<double>("rate_hz", 30.0);
    max_linear_ = declare_parameter<double>("max_linear", 0.10);
    min_linear_ = declare_parameter<double>("min_linear", 0.025);
    max_angular_ = declare_parameter<double>("max_angular", 0.6);
    min_angular_ = declare_parameter<double>("min_angular", 0.12);
    k_linear_ = declare_parameter<double>("k_linear", 0.8);
    k_angular_ = declare_parameter<double>("k_angular", 1.5);
    max_accel_ = declare_parameter<double>("max_accel", 0.2);
    turn_in_place_deg_ = declare_parameter<double>("turn_in_place_deg", 25.0);
    tolerance_m_ = declare_parameter<double>("tolerance_m", 0.008);
    timeout_s_ = declare_parameter<double>("timeout_s", 40.0);
    creep_radius_m_ = declare_parameter<double>("creep_radius_m", 0.04);
    yaw_tolerance_deg_ = declare_parameter<double>("yaw_tolerance_deg", 1.0);
    odom_stale_abort_s_ = std::max(0.3, declare_parameter<double>("odom_stale_abort_s", 1.5));
    const auto cmd_vel_topic = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/odom");

    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic, 10);
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic, rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        const auto & q = msg->pose.pose.orientation;
        std::lock_guard<std::mutex> lock(odom_mutex_);
        x_ = msg->pose.pose.position.x;
        y_ = msg->pose.pose.position.y;
        yaw_ = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        vx_ = std::isfinite(msg->twist.twist.linear.x) ? msg->twist.twist.linear.x : 0.0;
        odom_rx_ = std::chrono::steady_clock::now();
      });

    server_ = rclcpp_action::create_server<ApproachPoint>(
      this, "approach_point",
      [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const ApproachPoint::Goal>) {
        return busy_ ? rclcpp_action::GoalResponse::REJECT :
        rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](const std::shared_ptr<GoalHandle>) {return rclcpp_action::CancelResponse::ACCEPT;},
      [this](const std::shared_ptr<GoalHandle> gh) {
        busy_ = true;
        std::thread([this, gh]() {execute(gh); busy_ = false;}).detach();
      });

    RCLCPP_INFO(
      get_logger(), "approach_point action ready (%.0f Hz, max %.2f m/s, %.2f rad/s)", rate_hz_,
      max_linear_, max_angular_);
  }

private:
  bool odom(double & x, double & y, double & yaw, double * vx = nullptr, double * age_s = nullptr)
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    x = x_;
    y = y_;
    yaw = yaw_;
    if (vx) {*vx = vx_;}
    if (odom_rx_.time_since_epoch().count() <= 0) {
      if (age_s) {*age_s = 1e9;}
      return false;
    }
    const double age = std::chrono::duration<double>(std::chrono::steady_clock::now() - odom_rx_).count();
    if (age_s) {*age_s = age;}
    return age < 0.30;
  }

  void publish(double v, double w)
  {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now();
    msg.header.frame_id = "base_link";
    msg.twist.linear.x = v;
    msg.twist.angular.z = w;
    cmd_pub_->publish(msg);
  }

  void stop()
  {
    for (int i = 0; i < 5; ++i) {
      publish(0.0, 0.0);
      std::this_thread::sleep_for(20ms);
    }
  }

  static double wrap(double a)
  {
    return std::atan2(std::sin(a), std::cos(a));
  }

  void execute(const std::shared_ptr<GoalHandle> gh)
  {
    const auto goal = gh->get_goal();
    auto result = std::make_shared<ApproachPoint::Result>();
    auto feedback = std::make_shared<ApproachPoint::Feedback>();
    const double tx = goal->target.point.x, ty = goal->target.point.y;
    const double dt = 1.0 / rate_hz_;
    const bool fine = goal->reverse_max_m > 0.0 || goal->align_final_yaw;
    const auto t0 = std::chrono::steady_clock::now();
    double v_prev = 0.0;
    {
      double ix = 0.0, iy = 0.0, iyaw = 0.0, ivx = 0.0;
      if (odom(ix, iy, iyaw, &ivx)) {
        const double idx = tx - ix, idy = ty - iy;
        const double ifx = std::cos(iyaw) * idx + std::sin(iyaw) * idy;
        const double ify = -std::sin(iyaw) * idx + std::cos(iyaw) * idy;
        const double irem = std::hypot(ifx - goal->camera_offset_m, ify) - goal->standoff_m;
        const bool irev = fine && ifx < 0.0 && std::hypot(ifx, ify) < goal->reverse_max_m;
        const double ierr = irev ? wrap(std::atan2(ify, ifx) - M_PI) : std::atan2(ify, ifx);
        if (irem > tolerance_m_ && std::abs(ierr) <= turn_in_place_deg_ * M_PI / 180.0) {
          if (!irev && ivx > 0.0) {
            v_prev = std::clamp(ivx, 0.0, max_linear_);
          } else if (irev && ivx < 0.0) {
            v_prev = std::clamp(ivx, -max_linear_, 0.0);
          }
        }
      }
    }
    double remaining = 0.0;
    bool creeping = false;
    RCLCPP_INFO(
      get_logger(), "goal: target (%.3f, %.3f) odom, standoff %.3f m%s (v0 %.2f m/s)", tx, ty, goal->standoff_m,
      fine ? (goal->align_final_yaw ? ", fine + final yaw" : ", fine") : "", v_prev);

    auto finish = [&](bool ok, const std::string & msg, double yaw_err) {
        stop();
        result->success = ok;
        result->message = msg;
        result->final_distance_m = remaining + goal->standoff_m;
        result->final_yaw_error_rad = yaw_err;
        result->elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        RCLCPP_INFO(
          get_logger(), "%s: %s (camera->target %.3f m, yaw err %.1f deg, %.2f s)",
          ok ? "SUCCEEDED" : "ABORTED", msg.c_str(), result->final_distance_m, yaw_err * 180.0 / M_PI,
          result->elapsed_s);
        return result;
      };
    auto timed_out = [&]() {
        return std::chrono::steady_clock::now() - t0 > std::chrono::duration<double>(timeout_s_);
      };

    // ---- phase 1: reach the standoff
    while (rclcpp::ok()) {
      if (gh->is_canceling()) {
        gh->canceled(finish(false, "canceled", 0.0));
        return;
      }
      if (timed_out()) {
        gh->abort(finish(false, "timeout", 0.0));
        return;
      }
      double x, y, yaw, odom_age = 0.0;
      if (!odom(x, y, yaw, nullptr, &odom_age)) {
        v_prev = 0.0;
        publish(0.0, 0.0);
        if (odom_age < odom_stale_abort_s_) {
          std::this_thread::sleep_for(std::chrono::duration<double>(dt));
          continue;
        }
        gh->abort(finish(false, "odometry stale", 0.0));
        return;
      }
      // target in the base frame
      const double dx = tx - x, dy = ty - y;
      const double fx = std::cos(yaw) * dx + std::sin(yaw) * dy;
      const double fy = -std::sin(yaw) * dx + std::cos(yaw) * dy;
      const double cam_dist = std::hypot(fx - goal->camera_offset_m, fy);  // camera sits at (offset, 0)
      remaining = cam_dist - goal->standoff_m;
      // back up when the target is close behind (fine mode only)
      const bool reverse = fine && fx < 0.0 && std::hypot(fx, fy) < goal->reverse_max_m;
      const double err = reverse ? wrap(std::atan2(fy, fx) - M_PI) : std::atan2(fy, fx);

      feedback->distance_m = remaining;
      feedback->heading_error_deg = err * 180.0 / M_PI;
      gh->publish_feedback(feedback);

      double v = 0.0, w = 0.0;
      if (fine && (creeping || remaining < creep_radius_m_)) {
        // straight creep on the along-track error only; the lateral residual is reported, not chased
        creeping = true;
        const double along = fx - goal->camera_offset_m - goal->standoff_m;
        if (std::abs(along) <= tolerance_m_) {
          break;
        }
        v = std::copysign(std::clamp(std::abs(k_linear_ * along), min_linear_, max_linear_), along);
        v = std::clamp(v, v_prev - max_accel_ * dt, v_prev + max_accel_ * dt);
      } else {
        if (remaining <= tolerance_m_) {
          break;
        }
        const double dir = reverse ? -1.0 : 1.0;
        if (std::abs(err) > turn_in_place_deg_ * M_PI / 180.0) {
          w = std::copysign(std::clamp(std::abs(k_angular_ * err), min_angular_, max_angular_), err);
        } else {
          v = dir * std::clamp(k_linear_ * remaining, min_linear_, max_linear_) * std::cos(err);
          w = std::clamp(k_angular_ * err, -max_angular_, max_angular_);
        }
        v = dir > 0 ? std::min(v, v_prev + max_accel_ * dt) : std::max(v, v_prev - max_accel_ * dt);
      }
      v_prev = v;
      publish(v, w);
      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }
    if (!rclcpp::ok()) {
      stop();
      return;
    }
    if (!goal->align_final_yaw) {
      gh->succeed(finish(true, "reached standoff", 0.0));
      return;
    }

    // ---- phase 2: turn in place to final_yaw
    stop();
    const double yaw_tol = yaw_tolerance_deg_ * M_PI / 180.0;
    while (rclcpp::ok()) {
      if (gh->is_canceling()) {
        gh->canceled(finish(false, "canceled", 0.0));
        return;
      }
      double x, y, yaw, odom_age = 0.0;
      if (!odom(x, y, yaw, nullptr, &odom_age)) {
        v_prev = 0.0;
        publish(0.0, 0.0);
        if (odom_age < odom_stale_abort_s_) {
          std::this_thread::sleep_for(std::chrono::duration<double>(dt));
          continue;
        }
        gh->abort(finish(false, "odometry stale", 0.0));
        return;
      }
      const double e = wrap(goal->final_yaw - yaw);
      if (timed_out()) {
        gh->abort(finish(false, "timeout (final yaw)", e));
        return;
      }
      feedback->heading_error_deg = e * 180.0 / M_PI;
      gh->publish_feedback(feedback);
      if (std::abs(e) <= yaw_tol) {
        gh->succeed(finish(true, "reached standoff + final yaw", e));
        return;
      }
      publish(0.0, std::copysign(std::clamp(std::abs(k_angular_ * e), min_angular_, max_angular_), e));
      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }
    stop();
  }

  double rate_hz_, max_linear_, min_linear_, max_angular_, min_angular_, k_linear_, k_angular_;
  double max_accel_, turn_in_place_deg_, tolerance_m_, timeout_s_, creep_radius_m_, yaw_tolerance_deg_;
  double odom_stale_abort_s_{1.5};

  std::mutex odom_mutex_;
  double x_{0.0}, y_{0.0}, yaw_{0.0}, vx_{0.0};
  std::chrono::steady_clock::time_point odom_rx_{};
  std::atomic<bool> busy_{false};

  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp_action::Server<ApproachPoint>::SharedPtr server_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::ApproachControllerNode>());
  rclcpp::shutdown();
  return 0;
}
