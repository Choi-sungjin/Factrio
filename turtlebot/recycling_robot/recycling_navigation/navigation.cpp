#include "recycling_safety/ros_robot.hpp"
#include <numbers>
namespace recycling {
RosRobot::RosRobot(rclcpp::Node &n, const Json &c) : node_(n), c_(c), sensors_(n, c) {
  if (c_.at("dry_run") == true)
    return;
  auto t = c_.at("topics"), a = c_.at("actions");
  velocity_ = n.create_publisher<Twist>(t.at("cmd_vel").get<std::string>(), 1);
  if (a.at("navigate") != "" && t.at("nav_velocity") != "") {
    auto priv = t.at("nav_velocity").get<std::string>();
    if (n.get_node_topics_interface()->resolve_topic_name(priv) == velocity_->get_topic_name())
      throw std::runtime_error("Nav2 output must be isolated");
    nav_ = rclcpp_action::create_client<Navigate>(&n, a.at("navigate").get<std::string>());
    nav_input_ = n.create_subscription<Twist>(priv, 1, [this](Twist::ConstSharedPtr m) {
      std::lock_guard lock(output_);
      if (nav_active_)
        nav_cmd_ = *m;
    });
  }
  if (a.at("move_group") != "")
    arm_ = rclcpp_action::create_client<MoveGroup>(&n, a.at("move_group").get<std::string>());
}
void RosRobot::send_locked(double v, double w) {
  if (!velocity_)
    return;
  Twist t;
  t.header.stamp = node_.now();
  t.header.frame_id = c_["frames"]["base"];
  t.twist.linear.x = v;
  t.twist.angular.z = w;
  velocity_->publish(t);
}
void RosRobot::drive(uint64_t token, double v, double w, bool stowed) {
  if (stowed && (v < 0 || v > .02 || w != 0 || !c_.value("stowed_approach",false) || !c_.value("use_sim_time",false)))
    throw std::runtime_error("precision approach profile unavailable");
  if (v != 0 || w != 0)
    sensors_.check_depth_clearance(stowed);
  std::lock_guard lock(output_);
  if (epoch_ != token || estop_)
    throw std::runtime_error("stopped");
  if (!std::isfinite(v + w))
    throw std::runtime_error("invalid twist");
  send_locked(std::clamp(v, -.08, .08), std::clamp(w, -.35, .35));
}
void RosRobot::stop() {
  std::lock_guard lock(output_);
  ++epoch_;
  nav_active_ = false;
  send_locked(0, 0);
}
void RosRobot::emergency(bool on) {
  estop_ = on;
  stop();
}
void RosRobot::guard(uint64_t token) {
  if (!rclcpp::ok() || estop_ || epoch_ != token)
    throw std::runtime_error("stopped");
  sensors_.safe();
  const double reference = grasp_slide_.load();
  if (reference > 0 && sensors_.positions().at("gripper_left_joint").get<double>() < reference * .5)
    throw std::runtime_error("gripper unloaded since close; stop and reinspect carton");
  if (velocity_ && (node_.count_publishers(velocity_->get_topic_name()) != 1 ||
                    velocity_->get_subscription_count() != 1))
    throw std::runtime_error("controller output must have one publisher and one subscriber");
}
Json RosRobot::status() {
  Json j = {{"backend", "ros"}, {"dry_run", c_["dry_run"]}, {"estop", estop_.load()}};
  try {
    j["pose"] = sensors_.pose();
    j["joints"] = sensors_.positions();
    if (grasp_slide_ > 0)
      j["grasp_feedback"] = {{"reference_slide_m",grasp_slide_.load()},
          {"current_slide_m",j["joints"]["gripper_left_joint"]}};
  } catch (const std::exception &e) {
    j["feedback_error"] = e.what();
  }
  return j;
}
Json RosRobot::perform(const std::string &n, const Json &a) {
  if (n == "get_robot_status")
    return status();
  if (n == "get_rgb" || n == "get_depth")
    return sensors_.view(n == "get_depth");
  if (n == "get_scan")
    return sensors_.ranges();
  if (n == "get_grasp_alignment")
    return sensors_.alignment(a);
  if (n == "get_robot_pose")
    return sensors_.pose();
  if (n == "get_joint_states")
    return sensors_.positions();
  if (n == "get_map")
    return sensors_.grid();
  if (n == "_observe")
    return sensors_.observe();
  auto token = epoch_.load();
  if (n == "open_gripper" || n == "close_gripper_at" || n == "close_gripper")
    grasp_slide_ = 0;
  guard(token);
  if (c_["dry_run"] == true)
    return {{"executed", false}, {"preview", n}, {"arguments", a}};
  if (n == "close_gripper_at") {
    auto measured = sensors_.alignment(a);
    if (measured["error_m"].get<double>() > .012)
      throw std::runtime_error("jaw alignment exceeds 12 mm: " + measured.dump());
    manipulate("close_gripper", Json::object(), token);
    guard(token);
    double slide=sensors_.positions().at("gripper_left_joint");
    if (c_.value("stowed_approach", false) && slide > .002)
      grasp_slide_=slide;
    return {{"executed",true},{"alignment",measured},{"measured_slide_m",slide}};
  }
  if (n == "move" || n == "approach_stowed" || n == "rotate" || n == "navigate_to")
    navigate(n, a, token);
  else
    manipulate(n, a, token);
  guard(token);
  return {{"executed", true}, {"visual_verification_required", true}};
}
void RosRobot::navigate(const std::string &n, const Json &a, uint64_t token) {
  auto start = sensors_.pose();
  double x = start["x"], y = start["y"], yaw = start["yaw"];
  if (n == "navigate_to") {
    if (!nav_)
      throw std::runtime_error("Nav2 action and isolated velocity input required");
    auto t = sensors_.transform(c_["frames"]["map"], c_["frames"]["base"]);
    if (std::hypot(a["x"].get<double>() - t.transform.translation.x,
                   a["y"].get<double>() - t.transform.translation.y) > 1.)
      throw std::runtime_error("map goal distance limit");
    Navigate::Goal goal;
    auto &p = goal.pose;
    p.header.frame_id = c_["frames"]["map"];
    p.header.stamp = node_.now();
    p.pose.position.x = a["x"];
    p.pose.position.y = a["y"];
    p.pose.orientation.w = std::cos(a["yaw"].get<double>() / 2);
    p.pose.orientation.z = std::sin(a["yaw"].get<double>() / 2);
    {
      std::lock_guard lock(output_);
      nav_cmd_ = Twist{};
      nav_active_ = true;
    }
    double travelled = 0;
    run_goal<Navigate>(nav_, goal, token, [&] {
      auto od = sensors_.pose();
      double nx = od["x"], ny = od["y"];
      travelled += std::hypot(nx - x, ny - y);
      x = nx;
      y = ny;
      if (travelled > 1.5)
        throw std::runtime_error("navigation travel limit");
      Twist cmd;
      {
        std::lock_guard lock(output_);
        cmd = nav_cmd_;
      }
      double age =
          (node_.now() - rclcpp::Time(cmd.header.stamp, node_.get_clock()->get_clock_type())).seconds();
      if (age < 0 || age > .2)
        drive(token, 0, 0);
      else
        drive(token, cmd.twist.linear.x, cmd.twist.angular.z);
    });
  } else {
    const bool stowed = n == "approach_stowed";
    const bool straight = n != "rotate";
    double target = a.at(straight ? "distance" : "angle");
    auto last_tick = Clock::now();
    auto until = last_tick + 8s;
    double integral = 0;
    const double limit = stowed ? .02 : (straight ? .08 : .35);
    for (;;) {
      guard(token);
      auto p = sensors_.pose();
      double dx = p["x"].get<double>() - x, dy = p["y"].get<double>() - y;
      double dyaw = std::remainder(p["yaw"].get<double>() - yaw, 2 * std::numbers::pi);
      double done = straight ? dx * std::cos(yaw) + dy * std::sin(yaw) : dyaw;
      if (std::hypot(dx, dy) > .22 || std::abs(dyaw) > .65)
        throw std::runtime_error("odometry excursion");
      auto error = target - done;
      if (std::abs(error) < (stowed ? .003 : (straight ? .008 : .025)))
        break;
      if (Clock::now() > until)
        throw std::runtime_error("odometry goal timeout");
      // Integrate position error to overcome rolling friction within the same speed envelope.
      const auto tick = Clock::now();
      const double dt = std::min(.1, std::chrono::duration<double>(tick - last_tick).count());
      last_tick = tick;
      if (error * integral < 0)
        integral = 0;
      integral = std::clamp(integral + error * dt, -limit / 2, limit / 2);
      const double command = (straight ? 1.5 : 2.0) * error + 2 * integral;
      drive(token, straight ? (stowed ? std::clamp(command,0.,.02) : command) : 0,
            straight ? 0 : command, stowed);
      std::this_thread::sleep_for(40ms);
    }
  }
  std::lock_guard lock(output_);
  nav_active_ = false;
  send_locked(0, 0);
}
} // namespace recycling
