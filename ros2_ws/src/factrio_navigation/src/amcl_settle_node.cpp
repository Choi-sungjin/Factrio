// amcl_settle_node — settles AMCL while the robot stands still (ported from Project2 Turtle Ninja amcl_settle).
//
// Why: Nav2 AMCL only corrects with the scan after the wheels move update_min_d / update_min_a, and its
//   set_initial_pose parameter starts with zero covariance (all particles on one point). A start placed
//   2-3 cm / 1-2 deg off the taped mark therefore stays off while the robot stands at V1 and scans, and
//   that error goes straight into the map position of every trash candidate.
// What it does:
//   - after AMCL's first /amcl_pose (AMCL drops /initialpose before it is active), re-sends the same start
//     pose (init_x, init_y, init_yaw_deg = AMCL initial_pose) once on /initialpose with init_std_xy /
//     init_std_yaw_deg spread (init_std_xy <= 0: skip)
//   - then calls request_nomotion_update (scan correction without motion) `count` times, every `period` s,
//     only while /odom says the robot stands still
//   - repeats the `count` calls after every /initialpose (RViz 2D Pose Estimate, operator)
// Subscribes /odom, /initialpose, /amcl_pose. Publishes /initialpose (once). Calls `service`.

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_srvs/srv/empty.hpp"

namespace factrio_navigation
{

class AmclSettleNode : public rclcpp::Node
{
public:
  AmclSettleNode()
  : Node("amcl_settle")
  {
    service_ = declare_parameter<std::string>("service", "/request_nomotion_update");
    count_ = static_cast<int>(declare_parameter<int>("count", 15));  // past ~10 the estimate barely changes
    const double period = declare_parameter<double>("period", 0.2);
    still_v_ = declare_parameter<double>("still_v", 0.01);
    still_w_ = declare_parameter<double>("still_w", 0.02);
    init_x_ = declare_parameter<double>("init_x", 0.0);
    init_y_ = declare_parameter<double>("init_y", 0.0);
    init_yaw_ = declare_parameter<double>("init_yaw_deg", 0.0) * M_PI / 180.0;
    init_std_xy_ = declare_parameter<double>("init_std_xy", 0.05);
    init_std_yaw_ = declare_parameter<double>("init_std_yaw_deg", 3.0) * M_PI / 180.0;
    frame_ = declare_parameter<std::string>("frame", "map");
    if (count_ < 0 || !(period > 0.0)) {
      throw std::invalid_argument("amcl_settle: count >= 0 and period > 0");
    }
    seeded_ = !(init_std_xy_ > 0.0);
    left_ = count_;

    pub_init_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/initialpose", 10);
    cli_ = create_client<std_srvs::srv::Empty>(service_);
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>("/odom", 10,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
        const auto & t = m->twist.twist;
        still_ = std::hypot(t.linear.x, t.linear.y) < still_v_ && std::fabs(t.angular.z) < still_w_;
        have_odom_ = true;
      });
    // AMCL publishes amcl_pose transient_local + reliable: a late start still gets the last one
    sub_amcl_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>("/amcl_pose",
      rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable(),
      [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr) {amcl_seen_ = true;});
    sub_init_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>("/initialpose", 10,
      [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr) {
        seeded_ = true;  // never overwrite an operator pose with the launch start pose
        left_ = count_;
        RCLCPP_INFO(get_logger(), "/initialpose received -> %s x%d while standing", service_.c_str(), count_);
      });
    timer_ = create_wall_timer(std::chrono::duration<double>(period), [this] {tick();});
    RCLCPP_INFO(get_logger(), "start (%.3f, %.3f, %.1f deg) spread %.0f cm / %.1f deg, then %s x%d every %.1f s",
      init_x_, init_y_, init_yaw_ * 180.0 / M_PI, init_std_xy_ * 100.0, init_std_yaw_ * 180.0 / M_PI,
      service_.c_str(), count_, period);
  }

private:
  void tick()
  {
    if (busy_) {  // no reply (request lost, AMCL restarted): drop it after 2 s so we never stall
      if ((now() - sent_).seconds() < 2.0) {return;}
      cli_->prune_pending_requests();
      busy_ = false;
      RCLCPP_WARN(get_logger(), "%s: no reply for 2 s, retrying", service_.c_str());
    }
    if (left_ <= 0) {return;}
    if (!have_odom_) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 10000, "waiting for /odom");
      return;
    }
    if (!still_) {return;}  // moving: AMCL corrects by itself
    if (!cli_->service_is_ready() || !amcl_seen_) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 10000, "waiting for AMCL to activate");
      return;
    }
    if (!seeded_) {
      seeded_ = true;
      geometry_msgs::msg::PoseWithCovarianceStamped m;
      m.header.stamp = now();
      m.header.frame_id = frame_;
      m.pose.pose.position.x = init_x_;
      m.pose.pose.position.y = init_y_;
      m.pose.pose.orientation.z = std::sin(init_yaw_ / 2.0);
      m.pose.pose.orientation.w = std::cos(init_yaw_ / 2.0);
      m.pose.covariance[0] = m.pose.covariance[7] = init_std_xy_ * init_std_xy_;
      m.pose.covariance[35] = init_std_yaw_ * init_std_yaw_;
      pub_init_->publish(m);  // our own /initialpose callback resets left_ = count_
      RCLCPP_INFO(get_logger(), "re-seeded AMCL start pose with spread");
      return;  // nomotion from the next tick, after AMCL spawned the new particles
    }
    busy_ = true;
    sent_ = now();
    cli_->async_send_request(std::make_shared<std_srvs::srv::Empty::Request>(),
      [this](rclcpp::Client<std_srvs::srv::Empty>::SharedFuture) {
        busy_ = false;
        if (--left_ == 0) {RCLCPP_INFO(get_logger(), "standing corrections done (%d)", count_);}
      });
  }

  std::string service_, frame_;
  int count_{15};
  double still_v_{0.01}, still_w_{0.02};
  double init_x_{0.0}, init_y_{0.0}, init_yaw_{0.0}, init_std_xy_{0.05}, init_std_yaw_{0.05};
  bool seeded_{false};
  std::atomic<int> left_{0};
  std::atomic<bool> still_{false}, busy_{false}, have_odom_{false}, amcl_seen_{false};
  rclcpp::Time sent_{0, 0, RCL_ROS_TIME};
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub_init_;
  rclcpp::Client<std_srvs::srv::Empty>::SharedPtr cli_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr sub_amcl_, sub_init_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::AmclSettleNode>());
  rclcpp::shutdown();
  return 0;
}
