// ros2_control diff-drive controller for the Waffle Pi base (drop-in for diff_drive_controller):
//   ~/cmd_vel (TwistStamped) -> limited (v, w) -> left/right wheel velocity commands
//   odometry: forward travel from the wheel encoders, rotation from the IMU gyro z
//   publishes ~/odom (nav_msgs/Odometry) and odom -> base_footprint on /tf
// Why: measured 2026-12-04 on the real arena carpet, in-place turns: wheel odometry over-counted
// rotation by 4.2 % (ccw) / 0.5 % (cw), the OpenCR gyro by 0.8 % / 0.2 % (lidar reference).

#pragma once

#include <memory>
#include <string>
#include <vector>

#include <controller_interface/controller_interface.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <realtime_tools/realtime_thread_safe_box.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "factrio_base_controller/gyro_odometry.hpp"

namespace factrio_base_controller
{

class GyroDiffDriveController : public controller_interface::ControllerInterface
{
public:
  controller_interface::CallbackReturn on_init() override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::return_type update(const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  struct Command
  {
    double v{0.0};
    double w{0.0};
    rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
  };

  bool use_imu() const {return !imu_name_.empty();}

  // parameters
  std::string left_name_, right_name_, imu_name_, odom_frame_, base_frame_;
  double separation_{0.288}, left_radius_{0.033}, right_radius_{0.033};
  double cmd_timeout_s_{0.5}, imu_sign_{1.0}, still_wheel_rad_s_{0.02};
  double imu_scale_ccw_{1.0}, imu_scale_cw_{1.0};  // gyro scale per turn direction (lidar-calibrated)
  bool enable_tf_{true}, publish_limited_{false};
  std::vector<double> pose_cov_, twist_cov_;
  SpeedLimiter lin_, ang_;

  // state
  std::unique_ptr<GyroBias> bias_;
  GyroOdometry odom_;
  realtime_tools::RealtimeThreadSafeBox<Command> cmd_box_;
  double last_left_{0.0}, last_right_{0.0};
  double v_prev_{0.0}, v_prev2_{0.0}, w_prev_{0.0}, w_prev2_{0.0};  // last two limited outputs (jerk)
  bool have_last_{false};

  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_sub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<nav_msgs::msg::Odometry>> odom_pub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<tf2_msgs::msg::TFMessage>> tf_pub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<geometry_msgs::msg::TwistStamped>> limited_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_raw_pub_;
  rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr tf_raw_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr limited_raw_pub_;
};

}  // namespace factrio_base_controller
