// cmd_vel_hold_node — gate between Nav2's collision_monitor and /cmd_vel (ported from Project2 Turtle Ninja cmd_vel_hold).
//
// Why: Nav2 keeps driving its last goal when mission_node dies or after a manual /mission/abort whose goal
//   cancel got lost over Wi-Fi. mission_node publishes /mission/hold (std_msgs/Bool) at 1 Hz: true after abort.
// Rules:
//   - hold false (or never received): Nav2 commands pass unchanged
//   - hold true, or no /mission/hold for hold_timeout_s after one was seen (mission_node gone): every Nav2
//     command is replaced by a zero command. Nothing is published when Nav2 is silent, so approach_controller /
//     gpt_action / mission stop_base, which publish /cmd_vel directly, are never fought with zeros.
//   - hold_timeout_s <= 0: keep the last hold value forever
// Subscribes cmd_vel_in (TwistStamped, collision_monitor output) and hold_topic. Publishes cmd_vel_out.

#include <memory>
#include <string>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"

namespace factrio_navigation
{

using geometry_msgs::msg::TwistStamped;

class CmdVelHoldNode : public rclcpp::Node
{
public:
  CmdVelHoldNode()
  : Node("cmd_vel_hold")
  {
    const auto in_topic = declare_parameter<std::string>("cmd_vel_in", "cmd_vel_safe");
    const auto out_topic = declare_parameter<std::string>("cmd_vel_out", "/cmd_vel");
    const auto hold_topic = declare_parameter<std::string>("hold_topic", "/mission/hold");
    hold_timeout_s_ = declare_parameter<double>("hold_timeout_s", 2.5);

    pub_ = create_publisher<TwistStamped>(out_topic, 10);
    sub_cmd_ = create_subscription<TwistStamped>(in_topic, 10, [this](TwistStamped::ConstSharedPtr m) {
        const bool held = is_held();
        if (held != was_held_) {
          if (held) {
            RCLCPP_WARN(get_logger(), "holding: Nav2 commands -> zero (%s)",
              hold_ ? "/mission/hold true" : "/mission/hold timed out, mission_node gone?");
          } else {
            RCLCPP_WARN(get_logger(), "released: Nav2 commands pass");
          }
          was_held_ = held;
        }
        if (!held) {
          pub_->publish(*m);
          return;
        }
        TwistStamped z;
        z.header = m->header;
        pub_->publish(z);
      });
    sub_hold_ = create_subscription<std_msgs::msg::Bool>(hold_topic, 10, [this](std_msgs::msg::Bool::ConstSharedPtr m) {
        if (!have_hold_ || m->data != hold_) {
          RCLCPP_INFO(get_logger(), "/mission/hold %s", m->data ? "true" : "false");
        }
        hold_ = m->data;
        have_hold_ = true;
        last_hold_ = now();
      });
    RCLCPP_INFO(get_logger(), "%s -> [%s, timeout %.1f s] -> %s", in_topic.c_str(), hold_topic.c_str(),
      hold_timeout_s_, out_topic.c_str());
  }

private:
  bool is_held()
  {
    if (!have_hold_) {return false;}  // Nav2 alone (no mission_node yet): pass
    if (hold_timeout_s_ > 0.0 && (now() - last_hold_).seconds() > hold_timeout_s_) {return true;}
    return hold_;
  }

  double hold_timeout_s_{2.5};
  bool hold_{false}, have_hold_{false}, was_held_{false};
  rclcpp::Time last_hold_{0, 0, RCL_ROS_TIME};
  rclcpp::Publisher<TwistStamped>::SharedPtr pub_;
  rclcpp::Subscription<TwistStamped>::SharedPtr sub_cmd_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_hold_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::CmdVelHoldNode>());
  rclcpp::shutdown();
  return 0;
}
