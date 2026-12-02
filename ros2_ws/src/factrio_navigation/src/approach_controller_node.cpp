// Runs ON THE ROBOT. ApproachPoint action server: drives the base toward a point in the odom
// frame and stops when the camera is `standoff_m` away from it. The control loop runs locally on
// odometry at `rate_hz`, so Wi-Fi delays never reach /cmd_vel.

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
  bool odom(double & x, double & y, double & yaw)
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    x = x_;
    y = y_;
    yaw = yaw_;
    return odom_rx_.time_since_epoch().count() > 0 &&
           std::chrono::steady_clock::now() - odom_rx_ < 300ms;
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

  void execute(const std::shared_ptr<GoalHandle> gh)
  {
    const auto goal = gh->get_goal();
    auto result = std::make_shared<ApproachPoint::Result>();
    auto feedback = std::make_shared<ApproachPoint::Feedback>();
    const double tx = goal->target.point.x, ty = goal->target.point.y;
    const double dt = 1.0 / rate_hz_;
    const auto t0 = std::chrono::steady_clock::now();
    double v_prev = 0.0;
    double remaining = 0.0;
    RCLCPP_INFO(
      get_logger(), "goal: target (%.3f, %.3f) odom, standoff %.3f m", tx, ty, goal->standoff_m);

    auto finish = [&](bool ok, const std::string & msg) {
        stop();
        result->success = ok;
        result->message = msg;
        result->final_distance_m = remaining + goal->standoff_m;
        result->elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        RCLCPP_INFO(
          get_logger(), "%s: %s (camera->target %.3f m, %.2f s)", ok ? "SUCCEEDED" : "ABORTED",
          msg.c_str(), result->final_distance_m, result->elapsed_s);
        return result;
      };

    while (rclcpp::ok()) {
      if (gh->is_canceling()) {
        gh->canceled(finish(false, "canceled"));
        return;
      }
      if (std::chrono::steady_clock::now() - t0 > std::chrono::duration<double>(timeout_s_)) {
        gh->abort(finish(false, "timeout"));
        return;
      }
      double x, y, yaw;
      if (!odom(x, y, yaw)) {
        gh->abort(finish(false, "odometry stale"));
        return;
      }
      // target in the base frame
      const double dx = tx - x, dy = ty - y;
      const double fx = std::cos(yaw) * dx + std::sin(yaw) * dy;
      const double fy = -std::sin(yaw) * dx + std::cos(yaw) * dy;
      const double err = std::atan2(fy, fx);
      const double cam_dist = std::hypot(fx - goal->camera_offset_m, fy);  // camera sits at (offset, 0)
      remaining = cam_dist - goal->standoff_m;

      feedback->distance_m = remaining;
      feedback->heading_error_deg = err * 180.0 / M_PI;
      gh->publish_feedback(feedback);

      if (remaining <= tolerance_m_) {
        gh->succeed(finish(true, "reached standoff"));
        return;
      }

      double v = 0.0, w = 0.0;
      if (std::abs(err) > turn_in_place_deg_ * M_PI / 180.0) {
        w = std::copysign(std::clamp(std::abs(k_angular_ * err), min_angular_, max_angular_), err);
      } else {
        v = std::clamp(k_linear_ * remaining, min_linear_, max_linear_) * std::cos(err);
        w = std::clamp(k_angular_ * err, -max_angular_, max_angular_);
      }
      v = std::min(v, v_prev + max_accel_ * dt);  // smooth start
      v_prev = v;
      publish(v, w);
      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }
    stop();
  }

  double rate_hz_, max_linear_, min_linear_, max_angular_, min_angular_, k_linear_, k_angular_;
  double max_accel_, turn_in_place_deg_, tolerance_m_, timeout_s_;

  std::mutex odom_mutex_;
  double x_{0.0}, y_{0.0}, yaw_{0.0};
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
