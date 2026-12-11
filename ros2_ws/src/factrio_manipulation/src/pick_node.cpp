// Runs ON THE PC next to move_group. PickObject action: top-down fingertip pick of an upright object.
//  1. plan   : steepest gripper pitch (90 -> 10 deg) whose grasp keeps every joint >= min_margin from
//              its limit (closed-form IK, tutor's verified approach); pre-grasp = backoff along the axis
//  2. scene  : object as a collision cylinder, floor as a box
//  3. reach  : MoveIt plans a collision-free path to the pre-grasp joints (OMPL) and executes it
//  4. descend: straight line along the gripper axis (IK samples, minimum-jerk timing)
//  5. close  : gripper trajectory; holding if the fingers stop above `holding_threshold`
//  6. lift   : straight back along the gripper axis
// execute=false runs steps 1-3 as planning only; the arm does not move.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/pose.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "factrio_interfaces/action/pick_object.hpp"
#include "factrio_manipulation/arm_fk.hpp"
#include "factrio_manipulation/arm_ik.hpp"

using PickObject = factrio_interfaces::action::PickObject;
using GoalHandle = rclcpp_action::ServerGoalHandle<PickObject>;
using moveit::planning_interface::MoveGroupInterface;
using namespace std::chrono_literals;

namespace factrio_manipulation
{

namespace
{
double min_jerk(double t, double total)
{
  const double r = std::clamp(t / total, 0.0, 1.0);
  return 10 * std::pow(r, 3) - 15 * std::pow(r, 4) + 6 * std::pow(r, 5);
}
double deg(double rad) {return rad * 180.0 / M_PI;}
}  // namespace

struct GraspPlan
{
  double pitch{0.0}, yaw{0.0};
  double sag_comp_z_m{0.0};
  Point tcp{}, pre{};
  Joints grasp{}, pregrasp{};
};

class PickNode : public rclcpp::Node
{
public:
  PickNode()
  : Node("pick_node", rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true))
  {
    auto p = [this](const std::string & n, double d) {return get_parameter_or(n, d);};
    min_margin_ = p("min_margin_deg", 10.0) * M_PI / 180.0;
    fingertip_offset_ = p("fingertip_offset_m", 0.0);  // object axis ahead of end_effector_link
    backoff_ = p("backoff_m", 0.06);                     // pre-grasp distance along the gripper axis
    lift_ = p("lift_m", 0.10);
    descend_s_ = p("descend_s", 2.5);
    lift_s_ = p("lift_s", 2.5);
    gripper_open_ = p("gripper_open_m", 0.019);
    gripper_closed_ = p("gripper_closed_m", -0.010);
    holding_threshold_ = p("holding_threshold_m", -0.007);
    gripper_s_ = p("gripper_s", 2.0);
    velocity_scaling_ = p("velocity_scaling", 0.3);
    floor_z_ = p("floor_z_m", -0.010);                   // floor in base_link (base_footprint is 1 cm below)
    hold_at_grasp_s_ = p("hold_at_grasp_s", 0.0);        // debug: wait open at the grasp pose (measure by hand)
    auto_gravity_sag_comp_ = get_parameter_or("auto_gravity_sag_comp", true);
    structural_sag_z_per_nm_ = p("structural_sag_z_per_nm", 0.0222);
    const auto ksag = get_parameter_or(
      "k_sag_rad_per_nm", std::vector<double>{0.0, 0.0280, 0.0478, 0.0330});
    for (size_t i = 0; i < 4 && i < ksag.size(); ++i) {
      k_sag_rad_per_nm_[i] = ksag[i];
    }
  }

  void init()
  {
    arm_ = std::make_shared<MoveGroupInterface>(shared_from_this(), "arm");
    arm_->setMaxVelocityScalingFactor(velocity_scaling_);
    arm_->setMaxAccelerationScalingFactor(velocity_scaling_);
    arm_->setPlanningTime(5.0);
    arm_->setNumPlanningAttempts(3);
    arm_->setPoseReferenceFrame("base_link");

    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/gripper_controller/joint_trajectory", 10);
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(js_mutex_);
        for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
          for (size_t j = 0; j < 4; ++j) {
            if (msg->name[i] == kArmJoints[j]) {arm_q_[j] = msg->position[i]; arm_seen_ |= 1u << j;}
          }
          if (msg->name[i] == "gripper_left_joint") {
            grip_log_.emplace_back(std::chrono::steady_clock::now(), msg->position[i]);
            if (grip_log_.size() > 200) {grip_log_.erase(grip_log_.begin());}
          }
        }
      });

    server_ = rclcpp_action::create_server<PickObject>(
      this, "pick_object",
      [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const PickObject::Goal>) {
        return busy_ ? rclcpp_action::GoalResponse::REJECT :
        rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](const std::shared_ptr<GoalHandle>) {return rclcpp_action::CancelResponse::ACCEPT;},
      [this](const std::shared_ptr<GoalHandle> gh) {
        busy_ = true;
        std::thread([this, gh]() {execute(gh); busy_ = false;}).detach();
      });
    RCLCPP_INFO(get_logger(), "pick_object action ready (MoveIt group 'arm')");
  }

private:
  // ---------------------------------------------------------------- planning
  Point along(const Point & p, double pitch, double yaw, double d) const
  {
    return {p[0] + d * std::cos(pitch) * std::cos(yaw), p[1] + d * std::cos(pitch) * std::sin(yaw),
      p[2] - d * std::sin(pitch)};
  }

  std::optional<GraspPlan> plan_grasp(const Point & target) const
  {
    const auto & g = ik_.geometry();
    GraspPlan gp;
    gp.yaw = std::atan2(target[1] - g.joint1_y, target[0] - g.joint1_x);
    for (int d = 90; d >= 10; d -= 5) {
      const double pitch = d * M_PI / 180.0;
      const Point tcp_raw = along(target, pitch, gp.yaw, -fingertip_offset_);
      const auto grasp_raw = ik_.inverse(tcp_raw, pitch);
      if (!grasp_raw || ik_.margin(*grasp_raw) < min_margin_) {continue;}

      double sag_dz = 0.0;
      if (auto_gravity_sag_comp_) {
        const auto tau = computeGravityTorquesNm(*grasp_raw);
        Joints q_droop = *grasp_raw;
        for (size_t j = 1; j < 4; ++j) {
          q_droop[j] += k_sag_rad_per_nm_[j] * tau[j];
        }
        const double servo_dz = std::max(
          0.0, computeEndEffectorFk(*grasp_raw).z_m - computeEndEffectorFk(q_droop).z_m);
        const double struct_dz = structural_sag_z_per_nm_ * std::max(0.0, tau[1]);
        sag_dz = std::clamp(servo_dz + struct_dz, 0.0, 0.055);
      }

      const Point tcp = {tcp_raw[0], tcp_raw[1], tcp_raw[2] + sag_dz};
      const auto grasp = ik_.inverse(tcp, pitch);
      if (!grasp || ik_.margin(*grasp) < min_margin_) {continue;}
      const Point pre = along(tcp, pitch, gp.yaw, -backoff_);
      const auto pregrasp = ik_.inverse(pre, pitch);
      if (!pregrasp) {continue;}
      // the whole descent must stay solvable
      bool ok = true;
      for (int i = 1; i < 10 && ok; ++i) {
        ok = ik_.inverse(along(tcp, pitch, gp.yaw, -backoff_ * i / 10.0), pitch).has_value();
      }
      if (!ok) {continue;}
      gp.pitch = pitch;
      gp.sag_comp_z_m = sag_dz;
      gp.tcp = tcp;
      gp.pre = pre;
      gp.grasp = *grasp;
      gp.pregrasp = *pregrasp;
      if (sag_dz > 1e-4) {
        RCLCPP_INFO(
          get_logger(),
          "[PICK] auto gravity-sag Z lift: +%.1f mm applied at x=%.0f mm (cmd z=%.3f m for real z=%.3f m)",
          sag_dz * 1000.0, tcp_raw[0] * 1000.0, tcp[2], tcp_raw[2]);
      }
      return gp;
    }
    return std::nullopt;
  }

  // Straight line along the gripper axis from `from` by `distance` (+ = toward the object).
  std::optional<moveit_msgs::msg::RobotTrajectory> line(
    const Joints & start, const Point & from, double pitch, double yaw, double distance,
    double seconds) const
  {
    moveit_msgs::msg::RobotTrajectory traj;
    auto & jt = traj.joint_trajectory;
    jt.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    const int steps = std::max(2, static_cast<int>(std::round(seconds / 0.05)));
    std::vector<Joints> qs{start};
    std::vector<double> ts{0.0};
    for (int i = 1; i <= steps; ++i) {
      const double t = i * seconds / steps;
      const auto q = ik_.inverse(along(from, pitch, yaw, distance * min_jerk(t, seconds)), pitch);
      if (!q) {return std::nullopt;}
      qs.push_back(*q);
      ts.push_back(t);
    }
    for (size_t i = 0; i < qs.size(); ++i) {
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions.assign(qs[i].begin(), qs[i].end());
      pt.velocities.assign(4, 0.0);
      if (i > 0 && i + 1 < qs.size()) {
        for (size_t j = 0; j < 4; ++j) {
          pt.velocities[j] = (qs[i + 1][j] - qs[i - 1][j]) / (ts[i + 1] - ts[i - 1]);
        }
      }
      pt.time_from_start = rclcpp::Duration::from_seconds(ts[i]);
      jt.points.push_back(pt);
    }
    return traj;
  }

  // ---------------------------------------------------------------- scene
  void add_scene(const Point & target, double radius, double top)
  {
    moveit_msgs::msg::CollisionObject obj;
    obj.header.frame_id = "base_link";
    obj.id = "target_object";
    shape_msgs::msg::SolidPrimitive cyl;
    cyl.type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    const double h = std::max(0.02, top - floor_z_);
    cyl.dimensions = {h, radius};
    geometry_msgs::msg::Pose pose;
    pose.position.x = target[0];
    pose.position.y = target[1];
    pose.position.z = floor_z_ + h / 2;
    pose.orientation.w = 1.0;
    obj.primitives.push_back(cyl);
    obj.primitive_poses.push_back(pose);
    obj.operation = obj.ADD;

    moveit_msgs::msg::CollisionObject floor;
    floor.header.frame_id = "base_link";
    floor.id = "floor";
    shape_msgs::msg::SolidPrimitive box;
    box.type = shape_msgs::msg::SolidPrimitive::BOX;
    box.dimensions = {2.0, 2.0, 0.02};
    geometry_msgs::msg::Pose fp;
    fp.position.x = 0.5;
    fp.position.z = floor_z_ - 0.011;
    fp.orientation.w = 1.0;
    floor.primitives.push_back(box);
    floor.primitive_poses.push_back(fp);
    floor.operation = floor.ADD;
    scene_.applyCollisionObjects({obj, floor});
  }

  void clear_scene()
  {
    if (attached_) {
      arm_->detachObject("target_object");
      attached_ = false;
    }
    scene_.removeCollisionObjects({"target_object"});
  }

  // ---------------------------------------------------------------- gripper
  double gripper_position()
  {
    std::lock_guard<std::mutex> lock(js_mutex_);
    return grip_log_.empty() ? 0.0 : grip_log_.back().second;
  }

  // Send the gripper and return where it stopped (an object stops it early).
  double move_gripper(double position)
  {
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {position};
    pt.time_from_start = rclcpp::Duration::from_seconds(gripper_s_);
    t.points.push_back(pt);
    const double start = gripper_position();
    gripper_pub_->publish(t);
    const auto sent = std::chrono::steady_clock::now();
    const auto deadline = sent + std::chrono::duration<double>(gripper_s_ * 5 + 5);
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(50ms);
      std::lock_guard<std::mutex> lock(js_mutex_);
      if (grip_log_.empty()) {continue;}
      const double now_pos = grip_log_.back().second;
      if (std::abs(now_pos - position) < 0.001) {break;}
      // stopped: moved, trajectory time over, and < 0.3 mm change over the last 0.6 s of messages
      const auto now = std::chrono::steady_clock::now();
      if (now - sent < std::chrono::duration<double>(gripper_s_) || std::abs(now_pos - start) < 0.002) {
        continue;
      }
      double lo = 1e9, hi = -1e9;
      int n = 0;
      bool covered = false;
      for (const auto & [t, v] : grip_log_) {
        if (now - t <= 600ms) {lo = std::min(lo, v); hi = std::max(hi, v); ++n;} else {covered = true;}
      }
      if (covered && n >= 3 && hi - lo < 0.0003) {break;}
    }
    return gripper_position();
  }

  // Where the gripper actually is (end_effector_link from /joint_states) compared with the plan.
  void log_reached(const GraspPlan & gp)
  {
    Joints q;
    {
      std::lock_guard<std::mutex> lock(js_mutex_);
      if (arm_seen_ != 0xF) {
        RCLCPP_WARN(get_logger(), "[PICK] reached: no arm joint_states");
        return;
      }
      q = arm_q_;
    }
    double pitch = 0.0;
    const Point ee = ik_.forward(q, &pitch);
    RCLCPP_INFO(
      get_logger(), "[PICK] reached: joints [%.3f %.3f %.3f %.3f] (planned [%.3f %.3f %.3f %.3f])",
      q[0], q[1], q[2], q[3], gp.grasp[0], gp.grasp[1], gp.grasp[2], gp.grasp[3]);
    RCLCPP_INFO(
      get_logger(), "[PICK] reached: ee (%.3f, %.3f, %.3f) pitch %.0f deg | planned (%.3f, %.3f, %.3f) "
      "pitch %.0f deg | error dx %+.1f dy %+.1f dz %+.1f mm", ee[0], ee[1], ee[2], deg(pitch),
      gp.tcp[0], gp.tcp[1], gp.tcp[2], deg(gp.pitch), (ee[0] - gp.tcp[0]) * 1000,
      (ee[1] - gp.tcp[1]) * 1000, (ee[2] - gp.tcp[2]) * 1000);
  }

  // ---------------------------------------------------------------- action
  void stage(const std::shared_ptr<GoalHandle> & gh, const std::string & s)
  {
    auto fb = std::make_shared<PickObject::Feedback>();
    fb->stage = s;
    gh->publish_feedback(fb);
    RCLCPP_INFO(get_logger(), "[PICK] %s", s.c_str());
  }

  void execute(const std::shared_ptr<GoalHandle> gh)
  {
    const auto goal = gh->get_goal();
    auto result = std::make_shared<PickObject::Result>();
    const auto t0 = std::chrono::steady_clock::now();
    auto done = [&](bool ok, const std::string & msg) {
        result->success = ok;
        result->message = msg;
        result->elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        RCLCPP_INFO(
          get_logger(), "[PICK] %s: %s (holding=%s, gripper %.4f m, %.1f s)", ok ? "DONE" : "FAILED",
          msg.c_str(), result->holding ? "yes" : "no", result->gripper_position_m, result->elapsed_s);
        if (ok) {gh->succeed(result);} else {gh->abort(result);}
      };

    if (goal->target.header.frame_id != "base_link") {
      done(false, "target must be in base_link");
      return;
    }
    const Point target{goal->target.point.x, goal->target.point.y, goal->target.point.z};
    RCLCPP_INFO(
      get_logger(), "[PICK] target (%.3f, %.3f, %.3f) base_link, radius %.3f, top %.3f, execute=%s",
      target[0], target[1], target[2], goal->object_radius_m, goal->object_top_m,
      goal->execute ? "true" : "false");

    // 1. plan
    stage(gh, "plan grasp");
    const auto gp = plan_grasp(target);
    if (!gp) {
      done(false, "no reachable grasp with enough joint margin (move the base closer/farther)");
      return;
    }
    result->pitch_deg = deg(gp->pitch);
    result->pregrasp_joints.assign(gp->pregrasp.begin(), gp->pregrasp.end());
    result->grasp_joints.assign(gp->grasp.begin(), gp->grasp.end());
    RCLCPP_INFO(
      get_logger(), "[PICK] pitch %.0f deg | pregrasp [%.3f %.3f %.3f %.3f] | grasp [%.3f %.3f %.3f %.3f]"
      " | margin %.1f deg", result->pitch_deg, gp->pregrasp[0], gp->pregrasp[1], gp->pregrasp[2],
      gp->pregrasp[3], gp->grasp[0], gp->grasp[1], gp->grasp[2], gp->grasp[3],
      deg(ik_.margin(gp->grasp)));

    // 2. scene
    stage(gh, "update planning scene");
    add_scene(target, goal->object_radius_m, goal->object_top_m);
    std::this_thread::sleep_for(300ms);

    // 3. reach (MoveIt, collision-aware)
    stage(gh, "plan reach to pre-grasp (MoveIt)");
    arm_->setStartStateToCurrentState();
    arm_->setJointValueTarget(std::vector<double>(gp->pregrasp.begin(), gp->pregrasp.end()));
    MoveGroupInterface::Plan reach;
    if (arm_->plan(reach) != moveit::core::MoveItErrorCode::SUCCESS) {
      clear_scene();
      done(false, "MoveIt could not plan a collision-free path to the pre-grasp");
      return;
    }
    RCLCPP_INFO(
      get_logger(), "[PICK] reach plan: %zu points, %.2f s", reach.trajectory.joint_trajectory.points.size(),
      rclcpp::Duration(reach.trajectory.joint_trajectory.points.back().time_from_start).seconds());
    if (!goal->execute) {
      clear_scene();
      done(true, "plan only (execute=false): grasp and reach are feasible");
      return;
    }

    stage(gh, "open gripper");
    move_gripper(gripper_open_);
    stage(gh, "execute reach");
    if (arm_->execute(reach) != moveit::core::MoveItErrorCode::SUCCESS) {
      clear_scene();
      done(false, "reach execution failed");
      return;
    }

    // 4. descend along the gripper axis
    stage(gh, "descend");
    const auto down = line(gp->pregrasp, gp->pre, gp->pitch, gp->yaw, backoff_, descend_s_);
    if (!down || arm_->execute(*down) != moveit::core::MoveItErrorCode::SUCCESS) {
      clear_scene();
      done(false, "descent failed");
      return;
    }

    // measured grasp pose (joint_states -> FK) vs the planned one
    std::this_thread::sleep_for(500ms);
    log_reached(*gp);
    if (hold_at_grasp_s_ > 0) {
      RCLCPP_WARN(get_logger(), "[PICK] holding open at the grasp pose for %.0f s (measure now)", hold_at_grasp_s_);
      std::this_thread::sleep_for(std::chrono::duration<double>(hold_at_grasp_s_));
    }

    // 5. close
    stage(gh, "close gripper");
    result->gripper_position_m = move_gripper(gripper_closed_);
    result->holding = result->gripper_position_m > holding_threshold_;
    if (result->holding) {
      attached_ = arm_->attachObject("target_object", "link5",
        {"link5", "gripper_left_link", "gripper_right_link", "end_effector_link"});
    }

    // 6. lift back along the gripper axis
    stage(gh, "lift");
    const auto up = line(gp->grasp, gp->tcp, gp->pitch, gp->yaw, -lift_, lift_s_);
    if (!up || arm_->execute(*up) != moveit::core::MoveItErrorCode::SUCCESS) {
      done(false, "lift failed");
      return;
    }
    if (!result->holding) {
      move_gripper(gripper_open_);
      clear_scene();
    }
    if (!result->holding) {
      done(false, "missed: gripper closed fully");
      return;
    }
    done(true, "holding the object");
  }

  ArmIk ik_;
  double min_margin_, fingertip_offset_, backoff_, lift_, descend_s_, lift_s_;
  double gripper_open_, gripper_closed_, holding_threshold_, gripper_s_, velocity_scaling_, floor_z_;
  double hold_at_grasp_s_;
  bool auto_gravity_sag_comp_{true};
  double structural_sag_z_per_nm_{0.0222};
  std::array<double, 4> k_sag_rad_per_nm_{0.0, 0.0280, 0.0478, 0.0330};
  static constexpr const char * kArmJoints[4] = {"joint1", "joint2", "joint3", "joint4"};
  Joints arm_q_{};
  unsigned arm_seen_{0};

  std::shared_ptr<MoveGroupInterface> arm_;
  moveit::planning_interface::PlanningSceneInterface scene_;
  std::mutex js_mutex_;
  std::vector<std::pair<std::chrono::steady_clock::time_point, double>> grip_log_;
  std::atomic<bool> busy_{false};
  bool attached_{false};

  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp_action::Server<PickObject>::SharedPtr server_;
};

}  // namespace factrio_manipulation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<factrio_manipulation::PickNode>();
  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(node);
  std::thread spin([&exec]() {exec.spin();});
  node->init();
  spin.join();
  rclcpp::shutdown();
  return 0;
}
