#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "arm.hpp"
#include "control_msgs/action/follow_joint_trajectory.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "trajectory_msgs/msg/joint_trajectory_point.hpp"

namespace {

using namespace std::chrono_literals;
using Follow = control_msgs::action::FollowJointTrajectory;
using FollowClient = rclcpp_action::Client<Follow>::SharedPtr;

constexpr std::array<const char*, 4> kArmJoints = {"joint1", "joint2", "joint3", "joint4"};
constexpr const char* kGripperJoint = "gripper_left_joint";

enum class Cone { kFront, kBack, kAll };

double Wrap(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

double YawOf(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

std::optional<astra::Joints> SolveAutoPitch(const astra::Arm& arm, double x, double y, double z,
                                            double pitch, bool auto_pitch) {
  if (!auto_pitch) {
    return arm.Solve({x, y, z}, pitch);
  }

  const double preferred = z < 0.12 ? 0.85 : 0.15;
  std::vector<double> candidates;
  for (int d = -30; d <= 30; ++d) {
    const double p = preferred + static_cast<double>(d) * 0.05;
    if (p >= -0.5 && p <= 1.45) {
      candidates.push_back(p);
    }
  }
  std::sort(candidates.begin(), candidates.end(), [preferred](double a, double b) {
    return std::abs(a - preferred) < std::abs(b - preferred);
  });

  for (double p : candidates) {
    if (auto q = arm.Solve({x, y, z}, p)) {
      return q;
    }
  }
  return std::nullopt;
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
    }
    if (c == '\n' || c == '\r') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  return out;
}

class SyncMotion : public rclcpp::Node {
 public:
  SyncMotion()
      : Node("sync_motion"),
        arm_({-2.82, -1.79, -0.94, -1.79}, {2.82, 1.57, 1.38, 2.04}) {
    distance_ = declare_parameter<double>("distance", 0.0);
    angle_ = declare_parameter<double>("angle", 0.0);
    speed_ = declare_parameter<double>("speed", 0.26);
    rot_speed_ = declare_parameter<double>("rot_speed", 1.40);
    stop_dist_ = declare_parameter<double>("stop_dist", 0.20);

    use_arm_xyz_ = declare_parameter<bool>("use_arm_xyz", false);
    arm_x_ = declare_parameter<double>("arm_x", 0.0);
    arm_y_ = declare_parameter<double>("arm_y", 0.0);
    arm_z_ = declare_parameter<double>("arm_z", 0.0);
    arm_pitch_ = declare_parameter<double>("arm_pitch", 0.0);
    auto_pitch_ = declare_parameter<bool>("auto_pitch", true);

    use_arm_joints_ = declare_parameter<bool>("use_arm_joints", false);
    arm_joints_ = declare_parameter<std::vector<double>>("arm_joints", std::vector<double>{});
    arm_duration_ = declare_parameter<double>("arm_duration", 0.85);

    use_gripper_ = declare_parameter<bool>("use_gripper", false);
    gripper_pos_ = declare_parameter<double>("gripper_pos", 0.0);
    gripper_duration_ = declare_parameter<double>("gripper_duration", 0.55);

    cb_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = cb_;

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/odom", rclcpp::QoS(5).reliable(),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
          std::lock_guard lock(mutex_);
          odom_x_ = msg->pose.pose.position.x;
          odom_y_ = msg->pose.pose.position.y;
          odom_yaw_ = YawOf(msg->pose.pose.orientation);
          has_odom_ = true;
        },
        sub_opts);

    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::LaserScan::ConstSharedPtr msg) {
          std::lock_guard lock(mutex_);
          scan_ = msg;
        },
        sub_opts);

    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", rclcpp::QoS(5).reliable(),
        [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
          std::lock_guard lock(mutex_);
          for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
            for (size_t k = 0; k < 4; ++k) {
              if (msg->name[i] == kArmJoints[k]) {
                arm_q_[k] = msg->position[i];
                arm_seen_[k] = true;
              }
            }
          }
        },
        sub_opts);

    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/cmd_vel", 10);
    arm_client_ = rclcpp_action::create_client<Follow>(
        this, "/arm_controller/follow_joint_trajectory", cb_);
    gripper_client_ = rclcpp_action::create_client<Follow>(
        this, "/gripper_controller/follow_joint_trajectory", cb_);
  }

  void Execute() {
    bool wheel_ok = true;
    bool arm_ok = true;
    bool gripper_ok = true;
    std::string wheel_msg = "skipped";
    std::string arm_msg = "skipped";
    std::string gripper_msg = "skipped";

    std::vector<std::thread> threads;
    if (std::abs(angle_) > 0.02 || std::abs(distance_) > 0.008) {
      threads.emplace_back([&]() { wheel_ok = RunWheel(wheel_msg); });
    }
    if (use_arm_xyz_ || use_arm_joints_) {
      threads.emplace_back([&]() { arm_ok = RunArm(arm_msg); });
    }
    if (use_gripper_) {
      threads.emplace_back([&]() { gripper_ok = RunGripper(gripper_msg); });
    }

    for (auto& t : threads) {
      t.join();
    }

    const bool ok = wheel_ok && arm_ok && gripper_ok;
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"wheel\":\"" << JsonEscape(wheel_msg) << "\""
              << ",\"arm\":\"" << JsonEscape(arm_msg) << "\""
              << ",\"gripper\":\"" << JsonEscape(gripper_msg) << "\"}" << std::endl;
  }

 private:
  void PublishTwist(double vx, double wz) {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now();
    msg.header.frame_id = "base_footprint";
    msg.twist.linear.x = vx;
    msg.twist.angular.z = wz;
    cmd_pub_->publish(msg);
  }

  void StopWheels() {
    for (int i = 0; i < 5; ++i) {
      PublishTwist(0.0, 0.0);
      std::this_thread::sleep_for(30ms);
    }
  }

  bool WaitOdom(double& x, double& y, double& yaw) {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard lock(mutex_);
        if (has_odom_) {
          x = odom_x_;
          y = odom_y_;
          yaw = odom_yaw_;
          return true;
        }
      }
      std::this_thread::sleep_for(20ms);
    }
    return false;
  }

  bool GetOdom(double& x, double& y, double& yaw) {
    std::lock_guard lock(mutex_);
    if (!has_odom_) {
      return false;
    }
    x = odom_x_;
    y = odom_y_;
    yaw = odom_yaw_;
    return true;
  }

  std::optional<double> LidarMin(Cone cone) {
    sensor_msgs::msg::LaserScan::ConstSharedPtr scan;
    {
      std::lock_guard lock(mutex_);
      scan = scan_;
    }
    if (!scan) {
      return std::nullopt;
    }

    double best = 0.0;
    bool found = false;
    const double min_r = std::max(0.05, static_cast<double>(scan->range_min));
    const double max_r = static_cast<double>(scan->range_max);
    for (size_t i = 0; i < scan->ranges.size(); ++i) {
      const double r = static_cast<double>(scan->ranges[i]);
      if (!std::isfinite(r) || r < min_r || r > max_r) {
        continue;
      }
      const double a = Wrap(scan->angle_min + static_cast<double>(i) * scan->angle_increment);
      const bool in_cone =
          cone == Cone::kAll ||
          (cone == Cone::kFront && std::abs(a) <= 0.61) ||
          (cone == Cone::kBack && std::abs(a) >= 2.53);
      if (in_cone && (!found || r < best)) {
        best = r;
        found = true;
      }
    }
    return found ? std::optional<double>(best) : std::nullopt;
  }

  bool RunRotate(std::string& msg) {
    double x = 0.0;
    double y = 0.0;
    double prev_yaw = 0.0;
    if (!WaitOdom(x, y, prev_yaw)) {
      msg = "odom_unavailable";
      return false;
    }

    const double spd = std::clamp(std::abs(rot_speed_), 0.1, 1.80);
    const double guard = 0.14;
    const double timeout = std::max(5.0, std::abs(angle_) / std::max(spd, 0.2) * 2.5 + 3.0);
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(static_cast<int64_t>(timeout * 1000.0));

    double acc = 0.0;
    bool done = false;
    std::string reason = "reached";
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      if (const auto near = LidarMin(Cone::kAll); near && *near < guard) {
        reason = "lidar_stop";
        break;
      }
      double cy = 0.0;
      if (!GetOdom(x, y, cy)) {
        reason = "odom_lost";
        break;
      }
      acc += Wrap(cy - prev_yaw);
      prev_yaw = cy;
      const double rem = angle_ - acc;
      if (std::abs(rem) <= 0.02) {
        done = true;
        break;
      }
      const double w = std::abs(rem) > 0.25 ? spd : std::max(0.18, spd * (std::abs(rem) / 0.25));
      PublishTwist(0.0, std::copysign(w, rem));
      std::this_thread::sleep_for(40ms);
    }

    if (!done && reason == "reached") {
      reason = "timeout";
    }
    StopWheels();
    msg = "rotate_" + reason;
    return reason == "reached";
  }

  bool RunDrive(std::string& msg) {
    double sx = 0.0;
    double sy = 0.0;
    double syaw = 0.0;
    if (!WaitOdom(sx, sy, syaw)) {
      msg = "odom_unavailable";
      return false;
    }

    const double spd = std::clamp(std::abs(speed_), 0.03, 0.26);
    const double dir = distance_ >= 0.0 ? 1.0 : -1.0;
    const Cone cone = dir > 0.0 ? Cone::kFront : Cone::kBack;
    const double guard = std::max(dir > 0.0 ? 0.10 : 0.24, stop_dist_);
    const double timeout = std::max(5.0, std::abs(distance_) / std::max(spd, 0.1) * 2.5 + 3.0);
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(static_cast<int64_t>(timeout * 1000.0));

    bool done = false;
    std::string reason = "reached";
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      if (const auto near = LidarMin(cone); near && *near < guard) {
        reason = "lidar_stop";
        break;
      }
      double cx = 0.0;
      double cy = 0.0;
      double cyaw = 0.0;
      if (!GetOdom(cx, cy, cyaw)) {
        reason = "odom_lost";
        break;
      }
      const double moved = (cx - sx) * std::cos(syaw) + (cy - sy) * std::sin(syaw);
      const double rem = std::abs(distance_) - moved * dir;
      if (rem <= 0.008) {
        done = true;
        break;
      }
      const double v = dir * (rem > 0.08 ? spd : std::max(0.05, spd * (rem / 0.08)));
      PublishTwist(v, 0.0);
      std::this_thread::sleep_for(40ms);
    }

    if (!done && reason == "reached") {
      reason = "timeout";
    }
    StopWheels();
    msg = "drive_" + reason;
    return reason == "reached";
  }

  bool RunWheel(std::string& msg) {
    std::string rot_msg;
    std::string drv_msg;
    bool ok = true;

    if (std::abs(angle_) > 0.02) {
      ok = RunRotate(rot_msg);
      if (!ok) {
        StopWheels();
        msg = rot_msg;
        return false;
      }
    }

    if (std::abs(distance_) > 0.008) {
      ok = RunDrive(drv_msg);
      msg = rot_msg.empty() ? drv_msg : rot_msg + "+" + drv_msg;
    } else {
      msg = rot_msg.empty() ? "skipped" : rot_msg;
    }

    StopWheels();
    return ok;
  }

  std::optional<astra::Joints> WaitArmJoints() {
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard lock(mutex_);
        if (arm_seen_[0] && arm_seen_[1] && arm_seen_[2] && arm_seen_[3]) {
          return arm_q_;
        }
      }
      std::this_thread::sleep_for(20ms);
    }
    return std::nullopt;
  }

  bool SendGoal(const FollowClient& client, const Follow::Goal& goal, double wait_sec,
                std::string& msg) {
    if (!client->wait_for_action_server(5s)) {
      msg = "action_unavailable";
      return false;
    }

    auto sent = client->async_send_goal(goal);
    if (sent.wait_for(5s) != std::future_status::ready) {
      msg = "goal_send_timeout";
      return false;
    }
    const auto handle = sent.get();
    if (!handle) {
      msg = "goal_rejected";
      return false;
    }

    auto res = client->async_get_result(handle);
    if (res.wait_for(std::chrono::milliseconds(static_cast<int64_t>(wait_sec * 1000.0))) !=
        std::future_status::ready) {
      client->async_cancel_goal(handle);
      msg = "result_timeout";
      return false;
    }

    const auto wrapped = res.get();
    if (wrapped.code == rclcpp_action::ResultCode::SUCCEEDED) {
      msg = "ok";
      return true;
    }
    msg = "failed";
    return false;
  }

  bool RunArm(std::string& msg) {
    astra::Joints target{};
    if (use_arm_joints_) {
      if (arm_joints_.size() != 4) {
        msg = "invalid_arm_joints";
        return false;
      }
      for (size_t i = 0; i < 4; ++i) {
        target[i] = arm_joints_[i];
      }
    } else {
      const auto solved = SolveAutoPitch(arm_, arm_x_, arm_y_, arm_z_, arm_pitch_, auto_pitch_);
      if (!solved) {
        msg = "ik_unreachable";
        return false;
      }
      target = *solved;
    }

    const double dur = std::max(0.25, arm_duration_);
    const auto q0 = WaitArmJoints();

    Follow::Goal goal;
    goal.trajectory.joint_names.assign(kArmJoints.begin(), kArmJoints.end());

    if (!q0) {
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions.assign(target.begin(), target.end());
      pt.velocities.assign(4, 0.0);
      pt.time_from_start = rclcpp::Duration::from_seconds(dur);
      goal.trajectory.points.push_back(pt);
    } else {
      constexpr int kSteps = 8;
      for (int i = 1; i <= kSteps; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(kSteps);
        const double s2 = s * s;
        const double s3 = s2 * s;
        const double s4 = s3 * s;
        const double u = 10.0 * s3 - 15.0 * s4 + 6.0 * s4 * s;
        const double du = (30.0 * s2 - 60.0 * s3 + 30.0 * s4) / dur;

        trajectory_msgs::msg::JointTrajectoryPoint pt;
        pt.positions.resize(4);
        pt.velocities.resize(4);
        for (size_t k = 0; k < 4; ++k) {
          pt.positions[k] = (*q0)[k] + (target[k] - (*q0)[k]) * u;
          pt.velocities[k] = (target[k] - (*q0)[k]) * du;
        }
        pt.time_from_start = rclcpp::Duration::from_seconds(dur * s);
        goal.trajectory.points.push_back(pt);
      }
    }

    return SendGoal(arm_client_, goal, dur + 6.0, msg);
  }

  bool RunGripper(std::string& msg) {
    const double pos = std::clamp(gripper_pos_, -0.010, 0.023);
    const double dur = std::max(0.2, gripper_duration_);

    Follow::Goal goal;
    goal.trajectory.joint_names = {kGripperJoint};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {pos};
    pt.time_from_start = rclcpp::Duration::from_seconds(dur);
    goal.trajectory.points.push_back(pt);

    return SendGoal(gripper_client_, goal, dur + 4.0, msg);
  }

  astra::Arm arm_;
  double distance_ = 0.0;
  double angle_ = 0.0;
  double speed_ = 0.26;
  double rot_speed_ = 1.40;
  double stop_dist_ = 0.20;
  bool use_arm_xyz_ = false;
  double arm_x_ = 0.0;
  double arm_y_ = 0.0;
  double arm_z_ = 0.0;
  double arm_pitch_ = 0.0;
  bool auto_pitch_ = true;
  bool use_arm_joints_ = false;
  std::vector<double> arm_joints_;
  double arm_duration_ = 0.85;
  bool use_gripper_ = false;
  double gripper_pos_ = 0.0;
  double gripper_duration_ = 0.55;

  rclcpp::CallbackGroup::SharedPtr cb_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  FollowClient arm_client_;
  FollowClient gripper_client_;

  std::mutex mutex_;
  bool has_odom_ = false;
  double odom_x_ = 0.0;
  double odom_y_ = 0.0;
  double odom_yaw_ = 0.0;
  sensor_msgs::msg::LaserScan::ConstSharedPtr scan_;
  astra::Joints arm_q_{};
  std::array<bool, 4> arm_seen_{false, false, false, false};
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<SyncMotion>();
  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(node);
  std::thread spin_thread([&]() { exec.spin(); });

  node->Execute();

  rclcpp::shutdown();
  spin_thread.join();
  return 0;
}
