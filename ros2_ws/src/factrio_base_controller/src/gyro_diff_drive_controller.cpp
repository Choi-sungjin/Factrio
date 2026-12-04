#include "factrio_base_controller/gyro_diff_drive_controller.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <string>

#include <pluginlib/class_list_macros.hpp>

namespace factrio_base_controller
{

using controller_interface::CallbackReturn;
using controller_interface::InterfaceConfiguration;
using controller_interface::interface_configuration_type;

CallbackReturn GyroDiffDriveController::on_init()
{
  // names / geometry (defaults = waffle_mpx hardware_controller_manager.yaml on the robot)
  auto_declare<std::string>("left_wheel_name", "wheel_left_joint");
  auto_declare<std::string>("right_wheel_name", "wheel_right_joint");
  auto_declare<double>("wheel_separation", 0.288);
  auto_declare<double>("wheel_radius", 0.033);
  auto_declare<double>("wheel_separation_multiplier", 1.0);
  auto_declare<double>("left_wheel_radius_multiplier", 1.0);
  auto_declare<double>("right_wheel_radius_multiplier", 1.0);
  auto_declare<std::string>("odom_frame_id", "odom");
  auto_declare<std::string>("base_frame_id", "base_footprint");
  auto_declare<bool>("enable_odom_tf", true);
  auto_declare<double>("cmd_vel_timeout", 0.5);
  auto_declare<bool>("publish_limited_velocity", false);
  auto_declare<std::vector<double>>("pose_covariance_diagonal", {0.001, 0.001, 0.001, 0.001, 0.001, 0.01});
  auto_declare<std::vector<double>>("twist_covariance_diagonal", {0.001, 0.001, 0.001, 0.001, 0.001, 0.01});
  // limits: same names and sign rules as diff_drive_controller (NaN = unlimited)
  for (const char * axis : {"linear.x", "angular.z"}) {
    for (const char * k : {"max_velocity", "min_velocity", "max_acceleration", "max_deceleration",
        "max_acceleration_reverse", "max_deceleration_reverse", "max_jerk", "min_jerk"})
    {
      auto_declare<double>(std::string(axis) + "." + k, std::numeric_limits<double>::quiet_NaN());
    }
  }
  // gyro ("" = no IMU, wheel-only odometry, e.g. Isaac)
  auto_declare<std::string>("imu_sensor_name", "imu");
  auto_declare<double>("imu_yaw_sign", 1.0);
  auto_declare<double>("imu_yaw_scale_ccw", 1.0);  // multiplies bias-free gyro rate when turning left
  auto_declare<double>("imu_yaw_scale_cw", 1.0);   // ... and when turning right
  auto_declare<double>("imu_bias_time_s", 5.0);
  auto_declare<double>("imu_still_hold_s", 1.0);
  auto_declare<double>("imu_track_gate", 0.0087);
  auto_declare<double>("imu_track_tau_s", 20.0);
  auto_declare<double>("still_wheel_rad_s", 0.02);
  return CallbackReturn::SUCCESS;
}

InterfaceConfiguration GyroDiffDriveController::command_interface_configuration() const
{
  return {interface_configuration_type::INDIVIDUAL, {left_name_ + "/velocity", right_name_ + "/velocity"}};
}

InterfaceConfiguration GyroDiffDriveController::state_interface_configuration() const
{
  std::vector<std::string> names = {left_name_ + "/position", right_name_ + "/position"};
  if (use_imu()) {
    names.push_back(imu_name_ + "/angular_velocity.z");
  }
  return {interface_configuration_type::INDIVIDUAL, names};
}

CallbackReturn GyroDiffDriveController::on_configure(const rclcpp_lifecycle::State &)
{
  auto node = get_node();
  auto d = [&](const std::string & n) {return node->get_parameter(n).as_double();};
  left_name_ = node->get_parameter("left_wheel_name").as_string();
  right_name_ = node->get_parameter("right_wheel_name").as_string();
  imu_name_ = node->get_parameter("imu_sensor_name").as_string();
  odom_frame_ = node->get_parameter("odom_frame_id").as_string();
  base_frame_ = node->get_parameter("base_frame_id").as_string();
  separation_ = d("wheel_separation") * d("wheel_separation_multiplier");
  left_radius_ = d("wheel_radius") * d("left_wheel_radius_multiplier");
  right_radius_ = d("wheel_radius") * d("right_wheel_radius_multiplier");
  enable_tf_ = node->get_parameter("enable_odom_tf").as_bool();
  publish_limited_ = node->get_parameter("publish_limited_velocity").as_bool();
  cmd_timeout_s_ = d("cmd_vel_timeout");
  imu_sign_ = d("imu_yaw_sign") >= 0.0 ? 1.0 : -1.0;
  imu_scale_ccw_ = d("imu_yaw_scale_ccw");
  imu_scale_cw_ = d("imu_yaw_scale_cw");
  still_wheel_rad_s_ = d("still_wheel_rad_s");
  pose_cov_ = node->get_parameter("pose_covariance_diagonal").as_double_array();
  twist_cov_ = node->get_parameter("twist_covariance_diagonal").as_double_array();
  auto limiter = [&](const std::string & axis) {
      SpeedLimiter l;
      l.max_v = d(axis + ".max_velocity");
      l.min_v = d(axis + ".min_velocity");
      l.max_acc = d(axis + ".max_acceleration");
      l.max_dec = d(axis + ".max_deceleration");
      l.max_acc_rev = d(axis + ".max_acceleration_reverse");
      l.max_dec_rev = d(axis + ".max_deceleration_reverse");
      l.max_jerk = d(axis + ".max_jerk");
      l.min_jerk = d(axis + ".min_jerk");
      return l;
    };
  lin_ = limiter("linear.x");
  ang_ = limiter("angular.z");
  if (separation_ <= 0.0 || left_radius_ <= 0.0 || right_radius_ <= 0.0 || pose_cov_.size() != 6 ||
    imu_scale_ccw_ < 0.8 || imu_scale_ccw_ > 1.2 || imu_scale_cw_ < 0.8 || imu_scale_cw_ > 1.2 ||
    twist_cov_.size() != 6 || !lin_.valid() || !ang_.valid())
  {
    RCLCPP_ERROR(node->get_logger(), "invalid geometry / covariance (6 values) / gyro scale (0.8-1.2) / limits (diff_drive_controller sign rules: deceleration and acceleration_reverse <= 0, min_jerk <= 0)");
    return CallbackReturn::ERROR;
  }
  bias_ = std::make_unique<GyroBias>(
    d("imu_bias_time_s"), d("imu_still_hold_s"), d("imu_track_gate"), d("imu_track_tau_s"));

  cmd_sub_ = node->create_subscription<geometry_msgs::msg::TwistStamped>(
    "~/cmd_vel", rclcpp::SystemDefaultsQoS(), [this](const geometry_msgs::msg::TwistStamped & m) {
      cmd_box_.set(Command{m.twist.linear.x, m.twist.angular.z, get_node()->now()});
    });
  odom_raw_pub_ = node->create_publisher<nav_msgs::msg::Odometry>("~/odom", rclcpp::SystemDefaultsQoS());
  odom_pub_ = std::make_shared<realtime_tools::RealtimePublisher<nav_msgs::msg::Odometry>>(odom_raw_pub_);
  tf_raw_pub_ = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf", rclcpp::SystemDefaultsQoS());
  tf_pub_ = std::make_shared<realtime_tools::RealtimePublisher<tf2_msgs::msg::TFMessage>>(tf_raw_pub_);
  if (publish_limited_) {
    limited_raw_pub_ = node->create_publisher<geometry_msgs::msg::TwistStamped>(
      "~/cmd_vel_out", rclcpp::SystemDefaultsQoS());
    limited_pub_ = std::make_shared<realtime_tools::RealtimePublisher<geometry_msgs::msg::TwistStamped>>(
      limited_raw_pub_);
  }
  RCLCPP_INFO(
    node->get_logger(), "separation %.4f m, radius L %.5f R %.5f m, rotation from %s (gyro scale ccw %.4f cw %.4f)",
    separation_, left_radius_, right_radius_,
    use_imu() ? (imu_name_ + " gyro (wheels until bias is known)").c_str() : "wheels (no IMU)",
    imu_scale_ccw_, imu_scale_cw_);
  return CallbackReturn::SUCCESS;
}

CallbackReturn GyroDiffDriveController::on_activate(const rclcpp_lifecycle::State &)
{
  cmd_box_.set(Command{0.0, 0.0, get_node()->now()});
  odom_.reset();
  have_last_ = false;
  v_prev_ = v_prev2_ = w_prev_ = w_prev2_ = 0.0;
  return CallbackReturn::SUCCESS;
}

CallbackReturn GyroDiffDriveController::on_deactivate(const rclcpp_lifecycle::State &)
{
  for (auto & ci : command_interfaces_) {
    (void)ci.set_value(0.0);
  }
  return CallbackReturn::SUCCESS;
}

controller_interface::return_type GyroDiffDriveController::update(
  const rclcpp::Time & time, const rclcpp::Duration & period)
{
  const double dt = period.seconds();

  // ---- command: timeout -> stop, then limits, then wheel velocities
  Command cmd = cmd_box_.get();
  if ((get_node()->now() - cmd.stamp).seconds() > cmd_timeout_s_) {
    cmd.v = cmd.w = 0.0;
  }
  const double v = lin_.limit(cmd.v, v_prev_, v_prev2_, dt);
  const double w = ang_.limit(cmd.w, w_prev_, w_prev2_, dt);
  v_prev2_ = v_prev_;
  v_prev_ = v;
  w_prev2_ = w_prev_;
  w_prev_ = w;
  const double half = 0.5 * separation_;
  (void)command_interfaces_[0].set_value((v - w * half) / left_radius_);
  (void)command_interfaces_[1].set_value((v + w * half) / right_radius_);

  // ---- odometry
  const auto left = state_interfaces_[0].get_optional<double>();
  const auto right = state_interfaces_[1].get_optional<double>();
  if (!left || !right || !std::isfinite(*left) || !std::isfinite(*right)) {
    return controller_interface::return_type::OK;  // keep the last pose; commands already written
  }
  if (!have_last_) {
    last_left_ = *left;
    last_right_ = *right;
    have_last_ = true;
    return controller_interface::return_type::OK;
  }
  const double dl = (*left - last_left_) * left_radius_;
  const double dr = (*right - last_right_) * right_radius_;
  last_left_ = *left;
  last_right_ = *right;
  const double ds = 0.5 * (dl + dr);
  double dyaw = (dr - dl) / separation_;

  if (use_imu()) {
    const auto gz = state_interfaces_[2].get_optional<double>();
    const double wheel_rate = dt > 0.0 ?
      std::max(std::abs(dl / left_radius_), std::abs(dr / right_radius_)) / dt : 0.0;
    const bool still = cmd.v == 0.0 && cmd.w == 0.0 && v == 0.0 && w == 0.0 &&
      wheel_rate < still_wheel_rad_s_;
    if (gz && std::isfinite(*gz)) {
      bias_->update(imu_sign_ * *gz, still, dt);
      if (bias_->ready()) {
        const double rate = imu_sign_ * *gz - bias_->bias();
        dyaw = (rate >= 0.0 ? imu_scale_ccw_ : imu_scale_cw_) * rate * dt;
      }
    }
  }
  odom_.integrate(ds, dyaw, dt);

  // ---- publish
  const double qz = std::sin(0.5 * odom_.yaw()), qw = std::cos(0.5 * odom_.yaw());
  nav_msgs::msg::Odometry o;
  o.header.stamp = time;
  o.header.frame_id = odom_frame_;
  o.child_frame_id = base_frame_;
  o.pose.pose.position.x = odom_.x();
  o.pose.pose.position.y = odom_.y();
  o.pose.pose.orientation.z = qz;
  o.pose.pose.orientation.w = qw;
  o.twist.twist.linear.x = odom_.v();
  o.twist.twist.angular.z = odom_.w();
  for (size_t i = 0; i < 6; ++i) {
    o.pose.covariance[i * 7] = pose_cov_[i];
    o.twist.covariance[i * 7] = twist_cov_[i];
  }
  odom_pub_->try_publish(o);
  if (enable_tf_) {
    tf2_msgs::msg::TFMessage tf;
    tf.transforms.resize(1);
    auto & t = tf.transforms[0];
    t.header = o.header;
    t.child_frame_id = base_frame_;
    t.transform.translation.x = odom_.x();
    t.transform.translation.y = odom_.y();
    t.transform.rotation.z = qz;
    t.transform.rotation.w = qw;
    tf_pub_->try_publish(tf);
  }
  if (limited_pub_) {
    geometry_msgs::msg::TwistStamped lim;
    lim.header.stamp = time;
    lim.header.frame_id = base_frame_;
    lim.twist.linear.x = v;
    lim.twist.angular.z = w;
    limited_pub_->try_publish(lim);
  }
  return controller_interface::return_type::OK;
}

}  // namespace factrio_base_controller

PLUGINLIB_EXPORT_CLASS(
  factrio_base_controller::GyroDiffDriveController, controller_interface::ControllerInterface)
