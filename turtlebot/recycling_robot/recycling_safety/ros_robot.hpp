#pragma once
#include "recycling_perception/sensors.hpp"
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <moveit_msgs/action/move_group.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <thread>

namespace recycling {
using Twist = geometry_msgs::msg::TwistStamped;
using Navigate = nav2_msgs::action::NavigateToPose;
using MoveGroup = moveit_msgs::action::MoveGroup;
class RosRobot final : public Backend {
  rclcpp::Node &node_;
  const Json &c_;
  Sensors sensors_;
  std::atomic<uint64_t> epoch_{0};
  std::atomic<bool> estop_{false};
  std::atomic<double> grasp_slide_{0};
  std::mutex output_;
  bool nav_active_ = false;
  Twist nav_cmd_{};
  rclcpp::Publisher<Twist>::SharedPtr velocity_;
  rclcpp::Subscription<Twist>::SharedPtr nav_input_;
  rclcpp_action::Client<Navigate>::SharedPtr nav_;
  rclcpp_action::Client<MoveGroup>::SharedPtr arm_;
  void send_locked(double linear, double angular);
  void drive(uint64_t token, double linear, double angular, bool stowed = false);
  void guard(uint64_t token);
  void navigate(const std::string &, const Json &, uint64_t);
  void manipulate(const std::string &, const Json &, uint64_t);
  template <class A, class Poll>
  void run_goal(typename rclcpp_action::Client<A>::SharedPtr client, const typename A::Goal &goal,
                uint64_t token, Poll poll) {
    if (!client || !client->action_server_is_ready())
      throw std::runtime_error("action server unavailable");
    using Handle = rclcpp_action::ClientGoalHandle<A>;
    typename rclcpp_action::Client<A>::SendGoalOptions options;
    options.goal_response_callback = [this, client, token](typename Handle::SharedPtr handle) {
      if (handle && epoch_ != token)
        client->async_cancel_goal(handle);
    };
    auto accepted = client->async_send_goal(goal, options);
    if (accepted.wait_for(1s) != std::future_status::ready) {
      emergency(true);
      // Cover an acknowledgement racing with the timeout; the late callback also checks epoch_.
      if (accepted.wait_for(0s) == std::future_status::ready) {
        if (auto late = accepted.get())
          client->async_cancel_goal(late);
      }
      throw std::runtime_error("goal acceptance timeout; emergency stop latched");
    }
    auto handle = accepted.get();
    if (!handle)
      throw std::runtime_error("goal rejected");
    auto result = client->async_get_result(handle);
    try {
      auto until = Clock::now() + 25s;
      while (result.wait_for(40ms) != std::future_status::ready) {
        guard(token);
        poll();
        if (Clock::now() > until)
          throw std::runtime_error("action timeout");
      }
      auto r = result.get();
      if (r.code != rclcpp_action::ResultCode::SUCCEEDED || !r.result)
        throw std::runtime_error("action failed or cancelled");
      if constexpr (std::is_same_v<A, MoveGroup>) {
        if (r.result->error_code.val != 1)
          throw std::runtime_error("MoveIt error " + std::to_string(r.result->error_code.val));
      } else if (r.result->error_code != 0)
        throw std::runtime_error(r.result->error_msg);
    } catch (...) {
      stop();
      if (result.wait_for(0s) != std::future_status::ready) {
        try {
          client->async_cancel_goal(handle);
          if (result.wait_for(1500ms) != std::future_status::ready)
            emergency(true);
        } catch (...) {
          emergency(true);
        }
      }
      throw;
    }
  }

public:
  RosRobot(rclcpp::Node &, const Json &);
  Json perform(const std::string &, const Json &) override;
  Json status() override;
  void stop() override;
  void emergency(bool on);
};
} // namespace recycling
