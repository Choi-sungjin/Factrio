#pragma once
#include "recycling_perception/images.hpp"
#include "recycling_manipulation/pitched.hpp"
#include <opencv2/imgproc.hpp>
#include <numbers>
namespace recycling {
// Deterministic kinematic fixture. Ground truth is used only to render mock sensor data.
class Mock final : public Backend {
  const Json &c_;
  std::mutex mutex_;
  double x_ = 0, y_ = 0, yaw_ = 0;
  Json tip_ = {{"x", .2}, {"y", 0.}, {"z", .12}};
  bool open_ = true, held_ = false, estop_ = false;
  double object_x_ = .25, object_y_ = 0;
  Json pose() const { return {{"x", x_}, {"y", y_}, {"yaw", yaw_}, {"frame", "odom"}}; }
  Json joints() const {
    return {{"cartesian_fixture_m", tip_}, {"gripper_left_joint", open_ ? .019 : 0.}};
  }
  Json info() const {
    return {{"backend", "mock"},
            {"dry_run", true},
            {"pose", pose()},
            {"joints", joints()},
            {"estop", estop_}};
  }
  cv::Mat pixels(bool depth) {
    cv::Mat view(240, 320, depth ? CV_32FC1 : CV_8UC3, depth ? cv::Scalar(2.) : cv::Scalar(80, 85, 90));
    auto draw = [&](double wx, double wy, double h, cv::Scalar col) {
      double dx = wx - x_, dy = wy - y_, f = dx * std::cos(yaw_) + dy * std::sin(yaw_);
      if (f < .03)
        return;
      int u = int(160 - 180 * (-dx * std::sin(yaw_) + dy * std::cos(yaw_)) / f);
      int size = std::clamp(int(h * 140 / f), 3, 60);
      cv::rectangle(view, cv::Rect(u - size, 140 - size, 2 * size, 2 * size),
                    depth ? cv::Scalar(f) : col, cv::FILLED);
    };
    draw(.8, .2, .16, cv::Scalar(215, 70, 30));
    draw(object_x_, object_y_, .03, cv::Scalar(45, 140, 185));
    return view;
  }
  Json image(bool depth) {
    auto result = encode_view(pixels(depth), depth, c_);
    result["stamp_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
    return result;
  }
  Json scan() const {
    std::vector<double> distances;
    for (int i = 0; i < 36; ++i) {
      double a = yaw_ - std::numbers::pi + i * std::numbers::pi / 18;
      double vx = std::cos(a), vy = std::sin(a);
      distances.push_back(
          std::min(((vx >= 0 ? 2 : -2) - x_) / vx, ((vy >= 0 ? 2 : -2) - y_) / (vy == 0 ? 1e-12 : vy)));
      if (vy == 0)
        distances.back() = ((vx >= 0 ? 2 : -2) - x_) / vx;
    }
    return {{"angle_min_rad", -std::numbers::pi},
            {"sector_width_rad", std::numbers::pi / 18},
            {"min_m", distances}};
  }

public:
  explicit Mock(const Json &c) : c_(c) {}
  Json status() override {
    std::lock_guard lock(mutex_);
    return info();
  }
  void stop() override {} // No outstanding drive in the instantaneous kinematic fixture.
  void emergency(bool on) {
    std::lock_guard lock(mutex_);
    estop_ = on;
  }
  Json perform(const std::string &n, const Json &a) override {
    std::lock_guard lock(mutex_);
    if (n == "_observe")
      return {{"rgb", image(false)},
              {"depth", image(true)},
              {"scan", scan()},
              {"pose", pose()},
              {"joints", joints()}};
    if (n == "get_rgb" || n == "get_depth")
      return image(n == "get_depth");
    if (n == "get_grasp_alignment" || n == "close_gripper_at") {
      auto depth = pixels(true);
      int u = std::lround(a["u"].get<double>()*(depth.cols-1)), v = std::lround(a["v"].get<double>()*(depth.rows-1));
      double f = depth.at<float>(v,u);
      const double gx=f+a["dx"].get<double>(), gy=(160-u)*f/180+a["dy"].get<double>(),
                   gz=.035+(140-v)*f/180+a["dz"].get<double>();
      auto dx=gx-tip_["x"].get<double>(), dy=gy-tip_["y"].get<double>(), dz=gz-tip_["z"].get<double>();
      if (n == "get_grasp_alignment")
        return {{"estimated_center_m",{gx,gy,gz}},{"tip_m",tip_},{"correction_m",{dx,dy,dz}},{"error_m",std::hypot(dx,dy,dz)}};
      if (std::hypot(dx,dy,dz) > .012)
        throw std::runtime_error("jaw alignment exceeds 12 mm");
    }
    if (n == "get_scan")
      return scan();
    if (n == "get_robot_pose")
      return pose();
    if (n == "get_robot_status")
      return info();
    if (n == "get_joint_states")
      return joints();
    if (n == "get_map")
      return {{"frame", "odom"}, {"bounds_m", {-2, -2, 2, 2}}};
    if (estop_)
      throw std::runtime_error("emergency stop");
    if (n == "approach_stowed") throw std::runtime_error("precision approach requires the Isaac sensor rig");
    double nx = x_, ny = y_, angle = yaw_;
    if (n == "move") {
      nx += a["distance"].get<double>() * std::cos(yaw_);
      ny += a["distance"].get<double>() * std::sin(yaw_);
    }
    if (n == "rotate")
      angle += a["angle"].get<double>();
    if (n == "navigate_to") {
      nx = a["x"];
      ny = a["y"];
      angle = a["yaw"];
      if (std::hypot(nx - x_, ny - y_) > 1.)
        throw std::runtime_error("goal distance limit");
    }
    if (std::max(std::abs(nx), std::abs(ny)) > 1.68)
      throw std::runtime_error("mock collision clearance");
    x_ = nx;
    y_ = ny;
    yaw_ = std::remainder(angle, 2 * std::numbers::pi);
    if (n == "move_arm" || n == "move_arm_relative" || n == "move_arm_pitched") {
      Json target = a;
      if (n == "move_arm_pitched")
        pitched_joints(a.at("x"),a.at("y"),a.at("z"),a.at("pitch"));
      if (n == "move_arm_relative")
        for (auto k : {"x", "y", "z"})
          target[k] = tip_[k].get<double>() + a.at(std::string("d") + k).get<double>();
      Json xyz = {{"x", target["x"]}, {"y", target["y"]}, {"z", target["z"]}};
      validate("move_arm", xyz);
      tip_ = xyz;
    }
    if (n == "reset_arm")
      tip_ = {{"x", .2}, {"y", 0.}, {"z", .12}};
    double tx = x_ + std::cos(yaw_) * tip_["x"].get<double>() - std::sin(yaw_) * tip_["y"].get<double>();
    double ty = y_ + std::sin(yaw_) * tip_["x"].get<double>() + std::cos(yaw_) * tip_["y"].get<double>();
    if (n == "close_gripper" || n == "close_gripper_at") {
      open_ = false;
      held_ = held_ || (std::hypot(tx - object_x_, ty - object_y_) < .04 && tip_["z"] < .07);
    }
    if (held_) {
      object_x_ = tx;
      object_y_ = ty;
    }
    if (n == "open_gripper") {
      open_ = true;
      held_ = false;
    }
    return {{"mock_executed", true}, {"visual_verification_required", true}};
  }
};
} // namespace recycling
