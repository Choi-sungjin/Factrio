#include "arena_config.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "astra_interfaces/action/grasp.hpp"
#include "astra_interfaces/action/sort_mission.hpp"
#include "astra_interfaces/srv/inspect.hpp"
#include "astra_interfaces/srv/sort_arm.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_msgs/action/back_up.hpp"
#include "nav2_msgs/action/compute_path_to_pose.hpp"
#include "nav2_msgs/action/drive_on_heading.hpp"
#include "nav2_msgs/action/follow_path.hpp"
#include "nav2_msgs/action/spin.hpp"
#include "nav2_msgs/msg/collision_monitor_state.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace astra {

using namespace std::chrono_literals;
using BackUp = nav2_msgs::action::BackUp;
using Clock = std::chrono::steady_clock;
using CollisionState = nav2_msgs::msg::CollisionMonitorState;
using ComputePath = nav2_msgs::action::ComputePathToPose;
using DriveOnHeading = nav2_msgs::action::DriveOnHeading;
using FollowPath = nav2_msgs::action::FollowPath;
using Grasp = astra_interfaces::action::Grasp;
using Inspect = astra_interfaces::srv::Inspect;
using Mission = astra_interfaces::action::SortMission;
using MissionHandle = rclcpp_action::ServerGoalHandle<Mission>;
using PointStamped = geometry_msgs::msg::PointStamped;
using PoseStamped = geometry_msgs::msg::PoseStamped;
using SortArm = astra_interfaces::srv::SortArm;
using Spin = nav2_msgs::action::Spin;

constexpr double kShoulderOffsetX = -0.080;
constexpr double kBinTagDepthOffset = 0.0945;
const std::array<std::string, 4> kArmJoints = {"joint1", "joint2", "joint3", "joint4"};
const std::string kGripperJoint = "gripper_left_joint";

struct OdomState {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  double wz = 0.0;
  Clock::time_point stamp;
  bool valid = false;
};

struct JointSnapshot {
  std::array<double, 4> arm{};
  double finger = 0.0;
  bool arm_valid = false;
  bool finger_valid = false;
  Clock::time_point arm_stamp;
  Clock::time_point finger_stamp;
};

struct CollisionSnapshot {
  uint8_t action_type = CollisionState::DO_NOTHING;
  std::string polygon;
  Clock::time_point stamp;
  bool valid = false;
};

struct BusyGuard {
  std::atomic<bool>& flag;
  ~BusyGuard() { flag = false; }
};

double YawFromQuaternion(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

geometry_msgs::msg::Quaternion QuaternionFromYaw(double yaw) {
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  return tf2::toMsg(q);
}

PoseStamped MakePoseStamped(const std::string& frame, const rclcpp::Time& stamp, double x, double y, double z,
                            double yaw) {
  PoseStamped msg;
  msg.header.frame_id = frame;
  msg.header.stamp = stamp;
  msg.pose.position.x = x;
  msg.pose.position.y = y;
  msg.pose.position.z = z;
  msg.pose.orientation = QuaternionFromYaw(yaw);
  return msg;
}

PointStamped MakePointStamped(const std::string& frame, const rclcpp::Time& stamp, double x, double y, double z) {
  PointStamped msg;
  msg.header.frame_id = frame;
  msg.header.stamp = stamp;
  msg.point.x = x;
  msg.point.y = y;
  msg.point.z = z;
  return msg;
}

double PathLength(const nav_msgs::msg::Path& path) {
  double total = 0.0;
  for (size_t i = 1; i < path.poses.size(); ++i) {
    const auto& a = path.poses[i - 1].pose.position;
    const auto& b = path.poses[i].pose.position;
    total += std::hypot(b.x - a.x, b.y - a.y);
  }
  return total;
}

class SortMissionNode : public rclcpp::Node {
 public:
  explicit SortMissionNode(const rclcpp::NodeOptions& options)
      : Node("sort_mission", options),
        mission_props_path_(declare_parameter("mission_props_path", std::string(""))),
        layout_path_(declare_parameter("layout_path", std::string(""))),
        set_name_(declare_parameter("set_name", std::string("set_1"))),
        global_frame_(declare_parameter("global_frame", std::string("map"))),
        base_frame_(declare_parameter("base_frame", std::string("base_footprint"))),
        planner_id_(declare_parameter("planner_id", std::string("GridBased"))),
        controller_id_(declare_parameter("controller_id", std::string("SortPath"))),
        goal_checker_id_(declare_parameter("goal_checker_id", std::string("manipulation_goal_checker"))),
        progress_checker_id_(declare_parameter("progress_checker_id", std::string("progress_checker"))),
        path_handler_id_(declare_parameter("path_handler_id", std::string("PathHandler"))),
        nav_xy_tolerance_(declare_parameter("nav_xy_tolerance", 0.045)),
        nav_yaw_tolerance_(declare_parameter("nav_yaw_tolerance", 0.10)),
        start_xy_tolerance_(declare_parameter("start_xy_tolerance", 0.10)),
        start_yaw_tolerance_(declare_parameter("start_yaw_tolerance", 0.20)),
        bin_dock_offset_(declare_parameter("bin_dock_offset", 0.23)),
        state_timeout_(declare_parameter("state_timeout", 0.5)),
        hold_speed_limit_(declare_parameter("hold_speed_limit", 0.01)),
        hold_turn_limit_(declare_parameter("hold_turn_limit", 0.03)),
        hold_drift_limit_(declare_parameter("hold_drift_limit", 0.01)),
        hold_drift_yaw_limit_(declare_parameter("hold_drift_yaw_limit", 0.02)),
        startup_wait_sec_(declare_parameter("startup_wait_sec", 60.0)) {
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    cb_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = cb_group_;

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/odom", 10, [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) { OnOdom(*msg); }, sub_opts);
    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) { OnJoints(*msg); }, sub_opts);
    collision_sub_ = create_subscription<CollisionState>(
        "/collision_monitor_state", 10,
        [this](CollisionState::ConstSharedPtr msg) { OnCollisionState(*msg); }, sub_opts);

    status_pub_ = create_publisher<std_msgs::msg::String>(
        "~/status", rclcpp::QoS(1).reliable().transient_local());

    compute_path_client_ = rclcpp_action::create_client<ComputePath>(this, "/compute_path_to_pose", cb_group_);
    follow_path_client_ = rclcpp_action::create_client<FollowPath>(this, "/follow_path", cb_group_);
    backup_client_ = rclcpp_action::create_client<BackUp>(this, "/backup", cb_group_);
    drive_client_ = rclcpp_action::create_client<DriveOnHeading>(this, "/drive_on_heading", cb_group_);
    spin_client_ = rclcpp_action::create_client<Spin>(this, "/spin", cb_group_);
    grasp_client_ = rclcpp_action::create_client<Grasp>(this, "/grasp_server/grasp", cb_group_);
    sort_arm_client_ = create_client<SortArm>("/grasp_server/sort_arm", rclcpp::ServicesQoS(), cb_group_);
    inspect_client_ = create_client<Inspect>("/sort_vision/inspect", rclcpp::ServicesQoS(), cb_group_);

    mission_srv_ = rclcpp_action::create_server<Mission>(
        this, "~/run",
        [this](const rclcpp_action::GoalUUID&, Mission::Goal::ConstSharedPtr) {
          return busy_.exchange(true) ? rclcpp_action::GoalResponse::REJECT
                                      : rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [](std::shared_ptr<MissionHandle>) { return rclcpp_action::CancelResponse::ACCEPT; },
        [this](std::shared_ptr<MissionHandle> handle) {
          std::thread([this, handle] { ExecuteMission(handle); }).detach();
        },
        rcl_action_server_get_default_options(), cb_group_);

    std::string err;
    config_loaded_ = LoadArenaConfig(mission_props_path_, layout_path_, set_name_, config_, err);
    if (config_loaded_) {
      PublishStatus("idle", "", "", 0);
      RCLCPP_INFO(get_logger(), "sort_mission ready: set=%s zones=%zu bins=%zu", set_name_.c_str(),
                  config_.zones.size(), config_.bins.size());
    } else {
      PublishStatus("config_error", "", "", 0);
      RCLCPP_WARN(get_logger(), "sort_mission config deferred: %s", err.c_str());
    }
  }

 private:
  void OnOdom(const nav_msgs::msg::Odometry& msg) {
    std::lock_guard lock(state_mutex_);
    odom_.x = msg.pose.pose.position.x;
    odom_.y = msg.pose.pose.position.y;
    odom_.yaw = YawFromQuaternion(msg.pose.pose.orientation);
    odom_.vx = msg.twist.twist.linear.x;
    odom_.vy = msg.twist.twist.linear.y;
    odom_.wz = msg.twist.twist.angular.z;
    odom_.stamp = Clock::now();
    odom_.valid = true;
    state_cv_.notify_all();
  }

  void OnJoints(const sensor_msgs::msg::JointState& msg) {
    std::array<double, 4> arm{};
    int found_arm = 0;
    double finger = 0.0;
    bool found_finger = false;
    for (size_t i = 0; i < msg.name.size() && i < msg.position.size(); ++i) {
      for (size_t j = 0; j < kArmJoints.size(); ++j) {
        if (msg.name[i] == kArmJoints[j]) {
          arm[j] = msg.position[i];
          ++found_arm;
        }
      }
      if (msg.name[i] == kGripperJoint) {
        finger = msg.position[i];
        found_finger = true;
      }
    }
    const auto now = Clock::now();
    std::lock_guard lock(state_mutex_);
    if (found_arm == 4) {
      joints_.arm = arm;
      joints_.arm_valid = true;
      joints_.arm_stamp = now;
    }
    if (found_finger) {
      joints_.finger = finger;
      joints_.finger_valid = true;
      joints_.finger_stamp = now;
    }
    state_cv_.notify_all();
  }

  void OnCollisionState(const CollisionState& msg) {
    std::lock_guard lock(state_mutex_);
    const bool changed = !collision_.valid || collision_.action_type != msg.action_type ||
                         collision_.polygon != msg.polygon_name;
    collision_.action_type = msg.action_type;
    collision_.polygon = msg.polygon_name;
    collision_.stamp = Clock::now();
    collision_.valid = true;
    if (changed && (msg.action_type == CollisionState::STOP || msg.action_type == CollisionState::APPROACH)) {
      RCLCPP_INFO(get_logger(), "collision_monitor action=%u polygon=%s", msg.action_type,
                  msg.polygon_name.c_str());
    }
  }

  bool UseSimTime() const {
    return has_parameter("use_sim_time") && get_parameter("use_sim_time").as_bool();
  }

  void PublishStatus(const std::string& stage, const std::string& object_id, const std::string& kind,
                     uint8_t deposited) {
    std_msgs::msg::String msg;
    msg.data = stage + " object=" + (object_id.empty() ? "-" : object_id) +
               " kind=" + (kind.empty() ? "-" : kind) + " deposited=" + std::to_string(deposited) + "/3";
    status_pub_->publish(msg);
  }

  void PublishFeedback(const std::shared_ptr<MissionHandle>& handle, const std::string& stage,
                       const std::string& object_id, const std::string& kind, uint8_t deposited) {
    auto fb = std::make_shared<Mission::Feedback>();
    fb->stage = stage;
    fb->object_id = object_id;
    fb->kind = kind;
    fb->deposited = deposited;
    handle->publish_feedback(fb);
    PublishStatus(stage, object_id, kind, deposited);
    RCLCPP_INFO(get_logger(), "[%s] obj=%s kind=%s deposited=%u/3", stage.c_str(),
                object_id.empty() ? "-" : object_id.c_str(), kind.empty() ? "-" : kind.c_str(), deposited);
  }

  bool SleepCancelable(const std::shared_ptr<MissionHandle>& handle, double seconds, bool guarded = false,
                       double min_finger = -1.0, std::string* why_out = nullptr) {
    const auto end = Clock::now() + std::chrono::duration<double>(seconds);
    std::string local_why;
    while (Clock::now() < end) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        if (why_out) {
          *why_out = "canceled";
        }
        return false;
      }
      if (guarded && !CheckHeldGripper(min_finger, local_why)) {
        if (why_out) {
          *why_out = local_why;
        }
        return false;
      }
      std::this_thread::sleep_for(50ms);
    }
    return true;
  }

  bool GetBasePoseTf(Pose2D& out, std::string& why) {
    try {
      const auto tf = tf_buffer_->lookupTransform(global_frame_, base_frame_, tf2::TimePointZero,
                                                  tf2::durationFromSec(0.5));
      const auto& t = tf.transform.translation;
      const auto& q = tf.transform.rotation;
      if (!std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(q.x) || !std::isfinite(q.y) ||
          !std::isfinite(q.z) || !std::isfinite(q.w)) {
        why = "non-finite map -> base TF";
        return false;
      }
      if ((tf.header.stamp.sec != 0 || tf.header.stamp.nanosec != 0) && this->now().nanoseconds() > 0) {
        const rclcpp::Time tf_stamp(tf.header.stamp, get_clock()->get_clock_type());
        if ((this->now() - tf_stamp).seconds() > std::max(1.0, state_timeout_)) {
          why = "stale map -> base TF";
          return false;
        }
      }
      out.x = t.x;
      out.y = t.y;
      out.yaw = YawFromQuaternion(q);
      return true;
    } catch (const tf2::TransformException& e) {
      why = std::string("TF lookup failed (") + global_frame_ + " -> " + base_frame_ + "): " + e.what();
      return false;
    }
  }

  std::optional<PoseStamped> TransformPoseToGlobal(const PoseStamped& in, std::string& why) {
    const std::string src_frame = in.header.frame_id.empty() ? base_frame_ : in.header.frame_id;
    if (src_frame == global_frame_) {
      return in;
    }
    try {
      const auto tf = tf_buffer_->lookupTransform(global_frame_, src_frame, tf2::TimePointZero,
                                                  tf2::durationFromSec(1.0));
      PoseStamped out;
      out.header.frame_id = global_frame_;
      out.header.stamp = in.header.stamp;
      tf2::doTransform(in.pose, out.pose, tf);
      return out;
    } catch (const tf2::TransformException& e) {
      why = std::string("transform ") + src_frame + " -> " + global_frame_ + " failed: " + e.what();
      return std::nullopt;
    }
  }

  bool WaitForReady(const std::shared_ptr<MissionHandle>& handle, std::string& why) {
    const auto deadline = Clock::now() + std::chrono::duration<double>(startup_wait_sec_);
    while (Clock::now() < deadline) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      const bool clock_ok = !UseSimTime() || this->now().nanoseconds() > 0;
      const bool servers_ok = compute_path_client_->action_server_is_ready() &&
                              follow_path_client_->action_server_is_ready() &&
                              backup_client_->action_server_is_ready() &&
                              drive_client_->action_server_is_ready() &&
                              spin_client_->action_server_is_ready() &&
                              grasp_client_->action_server_is_ready() &&
                              sort_arm_client_->service_is_ready() &&
                              inspect_client_->service_is_ready();
      bool tf_ok = false;
      if (clock_ok) {
        tf_ok = tf_buffer_->canTransform(global_frame_, base_frame_, tf2::TimePointZero);
      }
      bool state_ok = false;
      {
        std::lock_guard lock(state_mutex_);
        const auto now = Clock::now();
        const auto max_age = std::chrono::duration<double>(state_timeout_);
        state_ok = odom_.valid && joints_.arm_valid && joints_.finger_valid &&
                   (now - odom_.stamp) <= max_age && (now - joints_.arm_stamp) <= max_age &&
                   (now - joints_.finger_stamp) <= max_age;
      }
      if (clock_ok && servers_ok && tf_ok && state_ok) {
        return true;
      }
      std::this_thread::sleep_for(100ms);
    }
    why = "timed out waiting for Nav2, manipulation, vision, TF, odom, or joint_states";
    return false;
  }

  bool WaitForHoldGuard(const std::shared_ptr<MissionHandle>& handle, double timeout_sec, OdomState& anchor_out,
                        std::string& why, bool guarded = false, double min_finger = -1.0) {
    const auto deadline = Clock::now() + std::chrono::duration<double>(timeout_sec);
    const auto max_age = std::chrono::duration<double>(state_timeout_);
    std::optional<std::array<double, 4>> prev_arm;
    int settled_count = 0;

    while (Clock::now() < deadline) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      {
        std::lock_guard lock(state_mutex_);
        const auto now = Clock::now();
        const bool fresh = odom_.valid && joints_.arm_valid && joints_.finger_valid &&
                           (now - odom_.stamp) <= max_age && (now - joints_.arm_stamp) <= max_age &&
                           (now - joints_.finger_stamp) <= max_age;
        if (guarded && joints_.finger_valid && (now - joints_.finger_stamp) <= max_age &&
            joints_.finger < min_finger) {
          why = "gripper closed past held threshold during guarded hold";
          return false;
        }
        const bool base_still = std::abs(odom_.vx) <= hold_speed_limit_ &&
                                std::abs(odom_.vy) <= hold_speed_limit_ &&
                                std::abs(odom_.wz) <= hold_turn_limit_;
        if (fresh && base_still && (!guarded || joints_.finger >= min_finger)) {
          double max_joint_delta = 0.0;
          if (prev_arm) {
            for (size_t i = 0; i < 4; ++i) {
              max_joint_delta = std::max(max_joint_delta, std::abs(joints_.arm[i] - (*prev_arm)[i]));
            }
          }
          prev_arm = joints_.arm;
          if (max_joint_delta <= 0.01) {
            ++settled_count;
            if (settled_count >= 3) {
              anchor_out = odom_;
              return true;
            }
          } else {
            settled_count = 0;
          }
        } else {
          settled_count = 0;
        }
      }
      std::this_thread::sleep_for(50ms);
    }
    why = "hold guard failed: base moving or stale odom/joint_states";
    return false;
  }

  bool CheckOdomAnchor(const OdomState& anchor, std::string& why) {
    std::lock_guard lock(state_mutex_);
    const auto max_age = std::chrono::duration<double>(state_timeout_);
    if (!odom_.valid || (Clock::now() - odom_.stamp) > max_age) {
      why = "stale odometry";
      return false;
    }
    if (std::abs(odom_.vx) > hold_speed_limit_ || std::abs(odom_.vy) > hold_speed_limit_ ||
        std::abs(odom_.wz) > hold_turn_limit_) {
      why = "base velocity exceeded hold guard";
      return false;
    }
    if (std::hypot(odom_.x - anchor.x, odom_.y - anchor.y) > hold_drift_limit_ ||
        std::abs(NormalizeAngle(odom_.yaw - anchor.yaw)) > hold_drift_yaw_limit_) {
      why = "base drifted beyond hold guard";
      return false;
    }
    return true;
  }

  bool CheckHeldGripper(double min_finger, std::string& why) {
    std::lock_guard lock(state_mutex_);
    const auto max_age = std::chrono::duration<double>(state_timeout_);
    const auto now = Clock::now();
    if (!odom_.valid || (now - odom_.stamp) > max_age) {
      why = "stale odometry during guarded transport";
      return false;
    }
    if (!joints_.finger_valid || (now - joints_.finger_stamp) > max_age) {
      why = "stale joint_states during guarded transport";
      return false;
    }
    if (joints_.finger < min_finger) {
      why = "gripper closed past held threshold during transport";
      return false;
    }
    return true;
  }

  bool CheckFreshStates(std::string& why) {
    std::lock_guard lock(state_mutex_);
    const auto max_age = std::chrono::duration<double>(state_timeout_);
    const auto now = Clock::now();
    if (!odom_.valid || (now - odom_.stamp) > max_age) {
      why = "stale odometry";
      return false;
    }
    if (!joints_.arm_valid || !joints_.finger_valid || (now - joints_.arm_stamp) > max_age ||
        (now - joints_.finger_stamp) > max_age) {
      why = "stale joint_states";
      return false;
    }
    return true;
  }

  bool IsGripperEmpty() const { return !carrying_.load(); }

  template <typename ActionT, typename FeedbackCb>
  bool RunAction(const std::shared_ptr<MissionHandle>& mission_handle,
                 const typename rclcpp_action::Client<ActionT>::SharedPtr& client,
                 const typename ActionT::Goal& goal, double sim_timeout_sec, double wall_timeout_sec,
                 bool guarded, double min_finger, const std::optional<OdomState>& anchor,
                 typename ActionT::Result& result_out, std::string& why, FeedbackCb&& on_feedback) {
    if (!client->wait_for_action_server(2s)) {
      why = "action server unavailable";
      return false;
    }

    typename rclcpp_action::Client<ActionT>::SendGoalOptions opts;
    opts.feedback_callback = [&](typename rclcpp_action::ClientGoalHandle<ActionT>::SharedPtr,
                                 const std::shared_ptr<const typename ActionT::Feedback> fb) {
      on_feedback(*fb);
    };

    auto goal_future = client->async_send_goal(goal, opts);
    const auto goal_wall_deadline = Clock::now() + 15s;
    while (goal_future.wait_for(50ms) != std::future_status::ready) {
      if (mission_handle->is_canceling() || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      if (guarded && !CheckHeldGripper(min_finger, why)) {
        return false;
      }
      if (anchor && !CheckOdomAnchor(*anchor, why)) {
        return false;
      }
      if (Clock::now() > goal_wall_deadline) {
        why = "timed out waiting for action goal acceptance";
        return false;
      }
    }

    auto goal_handle = goal_future.get();
    if (!goal_handle) {
      why = "downstream action goal rejected";
      return false;
    }

    auto result_future = client->async_get_result(goal_handle);
    const rclcpp::Time start_ros = this->now();
    const auto start_wall = Clock::now();
    const auto wall_deadline = start_wall + std::chrono::duration<double>(wall_timeout_sec);
    const bool use_sim = UseSimTime();

    auto cancel_and_fail = [&](const std::string& reason) {
      auto cancel_future = client->async_cancel_goal(goal_handle);
      cancel_future.wait_for(2s);
      why = reason;
      return false;
    };

    while (result_future.wait_for(50ms) != std::future_status::ready) {
      if (mission_handle->is_canceling() || !rclcpp::ok()) {
        return cancel_and_fail("canceled");
      }
      if (guarded && !CheckHeldGripper(min_finger, why)) {
        return cancel_and_fail(why);
      }
      if (anchor && !CheckOdomAnchor(*anchor, why)) {
        return cancel_and_fail(why);
      }
      if (use_sim) {
        const rclcpp::Time now_ros = this->now();
        if (now_ros >= start_ros && (now_ros - start_ros).seconds() > sim_timeout_sec) {
          return cancel_and_fail("action sim-time timeout");
        }
      }
      if (Clock::now() > wall_deadline) {
        return cancel_and_fail("action wall-time timeout");
      }
    }

    const auto wrapped = result_future.get();
    if (wrapped.result) {
      result_out = *wrapped.result;
    }
    if (mission_handle->is_canceling() || !rclcpp::ok()) {
      why = "canceled";
      return false;
    }
    if (guarded && !CheckHeldGripper(min_finger, why)) {
      return false;
    }
    if (!wrapped.result) {
      why = "missing downstream action result";
      return false;
    }
    if (wrapped.code == rclcpp_action::ResultCode::SUCCEEDED) {
      return true;
    }
    if (wrapped.code == rclcpp_action::ResultCode::CANCELED) {
      why = "downstream action canceled";
    } else {
      why = "downstream action aborted";
    }
    return false;
  }

  bool PlanPath(const std::shared_ptr<MissionHandle>& handle, const Pose2D& target, bool guarded, double min_finger,
                nav_msgs::msg::Path& path_out, std::string& why) {
    ComputePath::Goal goal;
    goal.goal = MakePoseStamped(global_frame_, this->now(), target.x, target.y, 0.0, target.yaw);
    goal.planner_id = planner_id_;
    goal.use_start = false;

    ComputePath::Result res;
    if (!RunAction<ComputePath>(handle, compute_path_client_, goal, 12.0, 30.0, guarded, min_finger, std::nullopt,
                                res, why, [](const ComputePath::Feedback&) {})) {
      why = "ComputePathToPose failed: " + why;
      return false;
    }
    if (res.path.poses.empty()) {
      why = "ComputePathToPose returned empty path";
      return false;
    }
    path_out = res.path;
    return true;
  }

  bool FollowComputedPath(const std::shared_ptr<MissionHandle>& handle, const nav_msgs::msg::Path& path, bool guarded,
                          double min_finger, std::string& why) {
    FollowPath::Goal goal;
    goal.path = path;
    goal.controller_id = controller_id_;
    goal.goal_checker_id = goal_checker_id_;
    goal.progress_checker_id = progress_checker_id_;
    goal.path_handler_id = path_handler_id_;

    const double length = PathLength(path);
    const double sim_timeout = std::clamp(30.0 + length / 0.06, 45.0, 160.0);
    const double wall_timeout = std::max(100.0, 3.0 * sim_timeout);

    FollowPath::Result res;
    if (!RunAction<FollowPath>(handle, follow_path_client_, goal, sim_timeout, wall_timeout, guarded, min_finger,
                               std::nullopt, res, why, [](const FollowPath::Feedback&) {})) {
      why = "FollowPath failed: " + why;
      return false;
    }
    return true;
  }

  bool NavigateToPose(const std::shared_ptr<MissionHandle>& handle, const Pose2D& target, bool guarded,
                      double min_finger, double wall_margin, double bin_margin, double xy_tol, double yaw_tol,
                      std::string& why, bool allow_position_only = false, bool* position_only_out = nullptr) {
    if (position_only_out) {
      *position_only_out = false;
    }
    if (!IsFootprintClear(config_, target, wall_margin, bin_margin)) {
      why = "target pose violates arena footprint clearance";
      return false;
    }

    for (int attempt = 0; attempt < 3; ++attempt) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      if (guarded ? !CheckHeldGripper(min_finger, why) : !CheckFreshStates(why)) {
        return false;
      }
      Pose2D current;
      if (GetBasePoseTf(current, why)) {
        const double dist = std::hypot(current.x - target.x, current.y - target.y);
        const double dyaw = std::abs(NormalizeAngle(current.yaw - target.yaw));
        if (dist <= xy_tol && dyaw <= yaw_tol) {
          OdomState anchor;
          return WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger);
        }
        if (allow_position_only && dist <= xy_tol) {
          OdomState anchor;
          if (!WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger)) {
            return false;
          }
          if (position_only_out) {
            *position_only_out = true;
          }
          return true;
        }
      }

      nav_msgs::msg::Path path;
      if (!PlanPath(handle, target, guarded, min_finger, path, why)) {
        if (guarded && !CheckHeldGripper(min_finger, why)) {
          return false;
        }
        if (!SleepCancelable(handle, 0.5, guarded, min_finger, &why)) {
          return false;
        }
        continue;
      }

      std::string follow_why;
      const bool followed = FollowComputedPath(handle, path, guarded, min_finger, follow_why);
      if (guarded && !CheckHeldGripper(min_finger, why)) {
        return false;
      }
      if (!followed && follow_why.find("canceled") != std::string::npos) {
        why = follow_why;
        return false;
      }

      if (GetBasePoseTf(current, why)) {
        const double dist = std::hypot(current.x - target.x, current.y - target.y);
        const double dyaw = std::abs(NormalizeAngle(current.yaw - target.yaw));
        if (dist <= xy_tol && dyaw <= yaw_tol) {
          OdomState anchor;
          if (WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger)) {
            return true;
          }
        } else if (allow_position_only && dist <= xy_tol) {
          OdomState anchor;
          if (!WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger)) {
            return false;
          }
          if (position_only_out) {
            *position_only_out = true;
          }
          return true;
        } else {
          why = follow_why.empty() ? "endpoint outside tolerance" : follow_why;
        }
      } else if (!follow_why.empty()) {
        why = follow_why;
      }

      if (!SleepCancelable(handle, 0.5, guarded, min_finger, &why)) {
        return false;
      }
    }
    return false;
  }

  bool IsSegmentClear(const Pose2D& start, double dx, double dy, double wall_margin, double bin_margin,
                      std::string& why) const {
    const double len = std::hypot(dx, dy);
    const int steps = std::max(1, static_cast<int>(std::ceil(len / 0.02)));
    for (int i = 1; i <= steps; ++i) {
      const double u = static_cast<double>(i) / static_cast<double>(steps);
      const Pose2D p{start.x + u * dx, start.y + u * dy, start.yaw};
      if (!IsFootprintClear(config_, p, wall_margin, bin_margin)) {
        why = "linear motion violates arena footprint clearance";
        return false;
      }
    }
    return true;
  }

  bool IsSpinClear(const Pose2D& start, double delta_yaw, double wall_margin, double bin_margin,
                   std::string& why) const {
    const double wrapped = NormalizeAngle(delta_yaw);
    const int steps = std::max(1, static_cast<int>(std::ceil(std::abs(wrapped) / 0.08)));
    for (int i = 0; i <= steps; ++i) {
      const double u = static_cast<double>(i) / static_cast<double>(steps);
      const Pose2D p{start.x, start.y, NormalizeAngle(start.yaw + u * wrapped)};
      if (!IsFootprintClear(config_, p, wall_margin, bin_margin)) {
        why = "spin sweep violates arena footprint clearance";
        return false;
      }
    }
    return true;
  }

  bool RunCheckedBackUp(const std::shared_ptr<MissionHandle>& handle, double dist, double speed, bool guarded,
                        double min_finger, double wall_margin, double bin_margin, std::string& why) {
    if (handle->is_canceling() || !rclcpp::ok()) {
      why = "canceled";
      return false;
    }
    if (guarded ? !CheckHeldGripper(min_finger, why) : !CheckFreshStates(why)) {
      return false;
    }
    OdomState anchor;
    if (!WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger)) {
      return false;
    }
    Pose2D before;
    if (!GetBasePoseTf(before, why)) {
      return false;
    }
    const double dx = -dist * std::cos(before.yaw);
    const double dy = -dist * std::sin(before.yaw);
    if (!IsSegmentClear(before, dx, dy, wall_margin, bin_margin, why)) {
      return false;
    }

    const double sim_timeout = std::max(8.0, 4.0 + dist / std::max(0.02, speed) * 3.0);
    const double wall_timeout = std::max(25.0, 3.0 * sim_timeout);
    BackUp::Goal goal;
    goal.target.x = -std::abs(dist);
    goal.speed = static_cast<float>(std::abs(speed));
    goal.time_allowance = rclcpp::Duration::from_seconds(sim_timeout);

    BackUp::Result res;
    if (!RunAction<BackUp>(handle, backup_client_, goal, sim_timeout, wall_timeout, guarded, min_finger, std::nullopt,
                           res, why, [](const BackUp::Feedback&) {})) {
      why = "BackUp failed: " + why;
      return false;
    }
    if (res.error_code != 0) {
      why = "BackUp returned error_code " + std::to_string(res.error_code);
      return false;
    }
    Pose2D after;
    if (!GetBasePoseTf(after, why)) {
      return false;
    }
    const double traveled =
        -(after.x - before.x) * std::cos(before.yaw) - (after.y - before.y) * std::sin(before.yaw);
    if (traveled < std::max(0.03, 0.55 * dist)) {
      why = "BackUp achieved insufficient displacement";
      return false;
    }
    if (!IsFootprintClear(config_, after, 0.002, 0.002)) {
      why = "BackUp ended in collision clearance violation";
      return false;
    }
    return WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger);
  }

  bool RunCheckedDriveOnHeading(const std::shared_ptr<MissionHandle>& handle, double dist, double speed, bool guarded,
                                double min_finger, double wall_margin, double bin_margin, std::string& why) {
    if (handle->is_canceling() || !rclcpp::ok()) {
      why = "canceled";
      return false;
    }
    if (guarded ? !CheckHeldGripper(min_finger, why) : !CheckFreshStates(why)) {
      return false;
    }
    Pose2D before;
    if (!GetBasePoseTf(before, why)) {
      return false;
    }
    const double dx = dist * std::cos(before.yaw);
    const double dy = dist * std::sin(before.yaw);
    if (!IsSegmentClear(before, dx, dy, wall_margin, bin_margin, why)) {
      return false;
    }

    const double sim_timeout = std::max(8.0, 4.0 + dist / std::max(0.02, speed) * 3.0);
    const double wall_timeout = std::max(25.0, 3.0 * sim_timeout);
    DriveOnHeading::Goal goal;
    goal.target.x = std::abs(dist);
    goal.speed = static_cast<float>(std::abs(speed));
    goal.time_allowance = rclcpp::Duration::from_seconds(sim_timeout);

    DriveOnHeading::Result res;
    if (!RunAction<DriveOnHeading>(handle, drive_client_, goal, sim_timeout, wall_timeout, guarded, min_finger,
                                   std::nullopt, res, why, [](const DriveOnHeading::Feedback&) {})) {
      why = "DriveOnHeading failed: " + why;
      return false;
    }
    if (res.error_code != 0) {
      why = "DriveOnHeading returned error_code " + std::to_string(res.error_code);
      return false;
    }
    Pose2D after;
    if (!GetBasePoseTf(after, why)) {
      return false;
    }
    const double traveled =
        (after.x - before.x) * std::cos(before.yaw) + (after.y - before.y) * std::sin(before.yaw);
    if (traveled < std::max(0.015, 0.50 * dist)) {
      why = "DriveOnHeading achieved insufficient displacement";
      return false;
    }
    OdomState anchor;
    return WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger);
  }

  bool RunCheckedSpin(const std::shared_ptr<MissionHandle>& handle, double delta_yaw, bool guarded, double min_finger,
                      double wall_margin, double bin_margin, std::string& why) {
    if (handle->is_canceling() || !rclcpp::ok()) {
      why = "canceled";
      return false;
    }
    if (guarded ? !CheckHeldGripper(min_finger, why) : !CheckFreshStates(why)) {
      return false;
    }
    const double wrapped = NormalizeAngle(delta_yaw);
    if (std::abs(wrapped) < 0.02) {
      OdomState anchor;
      return WaitForHoldGuard(handle, 2.0, anchor, why, guarded, min_finger);
    }
    Pose2D before;
    if (!GetBasePoseTf(before, why)) {
      return false;
    }
    if (!IsSpinClear(before, wrapped, wall_margin, bin_margin, why)) {
      return false;
    }

    const double sim_timeout = std::max(8.0, 4.0 + std::abs(wrapped) / 0.2 * 2.0);
    const double wall_timeout = std::max(25.0, 3.0 * sim_timeout);
    Spin::Goal goal;
    goal.target_yaw = static_cast<float>(wrapped);
    goal.time_allowance = rclcpp::Duration::from_seconds(sim_timeout);

    Spin::Result res;
    if (!RunAction<Spin>(handle, spin_client_, goal, sim_timeout, wall_timeout, guarded, min_finger, std::nullopt, res,
                         why, [](const Spin::Feedback&) {})) {
      why = "Spin failed: " + why;
      return false;
    }
    if (res.error_code != 0) {
      why = "Spin returned error_code " + std::to_string(res.error_code);
      return false;
    }
    Pose2D after;
    if (!GetBasePoseTf(after, why)) {
      return false;
    }
    OdomState anchor;
    return WaitForHoldGuard(handle, 3.0, anchor, why, guarded, min_finger);
  }

  bool CheckStartPose(std::string& why) {
    Pose2D actual;
    if (!GetBasePoseTf(actual, why)) {
      return false;
    }
    const double dist = std::hypot(actual.x - config_.start_pose.x, actual.y - config_.start_pose.y);
    const double dyaw = std::abs(NormalizeAngle(actual.yaw - config_.start_pose.yaw));
    if (dist > start_xy_tolerance_ || dyaw > start_yaw_tolerance_) {
      char buf[220];
      std::snprintf(buf, sizeof(buf),
                    "official start mismatch: actual (%.3f, %.3f, %.3f) vs expected (%.3f, %.3f, %.3f), "
                    "err=%.3f m / %.3f rad",
                    actual.x, actual.y, actual.yaw, config_.start_pose.x, config_.start_pose.y, config_.start_pose.yaw,
                    dist, dyaw);
      why = buf;
      return false;
    }
    return true;
  }

  template <typename SrvT>
  bool CallService(const std::shared_ptr<MissionHandle>& handle,
                   const typename rclcpp::Client<SrvT>::SharedPtr& client,
                   const typename SrvT::Request::SharedPtr& req, double sim_timeout_sec, double wall_timeout_sec,
                   typename SrvT::Response::SharedPtr& res_out, std::string& why, bool guarded = false,
                   double min_finger = -1.0) {
    if (!client->wait_for_service(3s)) {
      why = "service unavailable";
      return false;
    }
    auto future = client->async_send_request(req);
    const rclcpp::Time start_ros = this->now();
    const auto wall_deadline = Clock::now() + std::chrono::duration<double>(wall_timeout_sec);
    const bool use_sim = UseSimTime();

    while (future.wait_for(50ms) != std::future_status::ready) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      if (guarded && !CheckHeldGripper(min_finger, why)) {
        return false;
      }
      if (use_sim) {
        const rclcpp::Time now_ros = this->now();
        if (now_ros >= start_ros && (now_ros - start_ros).seconds() > sim_timeout_sec) {
          why = "service sim-time timeout";
          return false;
        }
      }
      if (Clock::now() > wall_deadline) {
        why = "service wall-time timeout";
        return false;
      }
    }
    res_out = future.get();
    return res_out != nullptr;
  }

  bool CallSortArm(const std::shared_ptr<MissionHandle>& handle, const std::string& operation,
                   const std::string& object_id, const std::string& bin_id, const PoseStamped& bin_center,
                   std::string& why) {
    if (operation == "look" && !IsGripperEmpty()) {
      why = "wrist look denied while gripper is not empty";
      return false;
    }
    auto req = std::make_shared<SortArm::Request>();
    req->operation = operation;
    req->object_id = object_id;
    req->bin_id = bin_id;
    req->bin_center = bin_center;
    SortArm::Response::SharedPtr res;
    if (!CallService<SortArm>(handle, sort_arm_client_, req, 30.0, 80.0, res, why)) {
      why = "sort_arm(" + operation + ") call failed: " + why;
      return false;
    }
    if (!res->success) {
      why = "sort_arm(" + operation + ") rejected: " + res->message;
      return false;
    }
    return true;
  }

  bool CallInspect(const std::shared_ptr<MissionHandle>& handle, const std::string& mode, const PointStamped& region,
                   const std::string& kind, int32_t tag_id, Inspect::Response& res_out, std::string& why,
                   bool guarded = false, double min_finger = -1.0) {
    auto req = std::make_shared<Inspect::Request>();
    req->mode = mode;
    req->region = region;
    req->kind = kind;
    req->tag_id = tag_id;
    Inspect::Response::SharedPtr res;
    if (!CallService<Inspect>(handle, inspect_client_, req, 20.0, 50.0, res, why, guarded, min_finger)) {
      why = "inspect(" + mode + ") call failed: " + why;
      return false;
    }
    res_out = *res;
    if (!res_out.success) {
      why = "inspect(" + mode + ") failed: " + res_out.message;
      return false;
    }
    return true;
  }

  bool CallGrasp(const std::shared_ptr<MissionHandle>& handle, const std::string& slot_id,
                 const std::string& observed_class, const PoseStamped& observed_pose, const OdomState& anchor,
                 Grasp::Result& result_out, bool& close_attempted_out, std::string& why) {
    close_attempted_out = false;
    Grasp::Goal goal;
    goal.object_id = slot_id;
    goal.observed_class = observed_class;
    goal.target = observed_pose;
    goal.grasp_offset = 0.0;
    goal.fixed_pitch = false;
    goal.pitch = 0.0;
    goal.lift = 0.0;

    std::string last_stage;
    const bool ok = RunAction<Grasp>(
        handle, grasp_client_, goal, 120.0, 260.0, false, -1.0, anchor, result_out, why,
        [this, &slot_id, &close_attempted_out, &last_stage](const Grasp::Feedback& fb) {
          last_stage = fb.stage;
          if (fb.stage == "close" || fb.stage == "lift") {
            close_attempted_out = true;
          }
          RCLCPP_INFO(get_logger(), "grasp[%s]: %s", slot_id.c_str(), fb.stage.c_str());
        });

    if (result_out.success ||
        (result_out.message.find("gripper not closed") == std::string::npos &&
         (last_stage == "close" || last_stage == "lift" ||
          result_out.message.find("gripper closed") != std::string::npos ||
          result_out.message.find("gripper stopped at") != std::string::npos ||
          result_out.message.find("slipped") != std::string::npos ||
          result_out.message.find("lift settled") != std::string::npos))) {
      close_attempted_out = true;
    }

    if (!ok) {
      if (!result_out.message.empty()) {
        why = result_out.message;
      }
      return false;
    }
    if (!result_out.success) {
      why = result_out.message.empty() ? "grasp failed" : result_out.message;
      return false;
    }
    return true;
  }

  std::vector<Pose2D> BuildGraspDockCandidates(const Pose2D& current, double obj_x, double obj_y) const {
    const double base_angle = std::atan2(obj_y - current.y, obj_x - current.x);
    std::vector<Pose2D> out;
    for (double dist : {0.185, 0.200, 0.175}) {
      for (double delta : {0.0, -0.35, 0.35, -0.75, 0.75}) {
        const double yaw = NormalizeAngle(base_angle + delta);
        const Pose2D cand{obj_x - dist * std::cos(yaw), obj_y - dist * std::sin(yaw), yaw};
        if (IsFootprintClear(config_, cand, 0.015, 0.025)) {
          out.push_back(cand);
        }
      }
    }
    return out;
  }

  bool ShouldRefineGraspDock(const Pose2D& base, double obj_x, double obj_y) const {
    const double sx = base.x + kShoulderOffsetX * std::cos(base.yaw);
    const double sy = base.y + kShoulderOffsetX * std::sin(base.yaw);
    const double r_arm = std::hypot(obj_x - sx, obj_y - sy);
    const double az_err = std::abs(NormalizeAngle(std::atan2(obj_y - sy, obj_x - sx) - base.yaw));
    return r_arm < 0.20 || r_arm > 0.265 || az_err > 0.18;
  }

  bool DiscoverInZone(const std::shared_ptr<MissionHandle>& handle, size_t zone_idx, uint8_t deposited,
                      std::string& kind_out, PoseStamped& pose_out, std::string& why) {
    const auto& zone = config_.zones.at(zone_idx);
    const auto candidates = BuildSearchScanCandidates(config_, zone_idx);
    if (candidates.empty()) {
      why = "no collision-free scan poses for zone " + zone.name;
      return false;
    }

    const PointStamped region = MakePointStamped(global_frame_, this->now(), zone.cx, zone.cy, 0.0);
    std::string last_why = "discovery failed";

    for (const auto& scan_pose : candidates) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      PublishFeedback(handle, "navigate_search", zone.slot_id, "", deposited);
      if (!CallSortArm(handle, "stow", zone.slot_id, "", PoseStamped(), last_why)) {
        why = last_why;
        return false;
      }
      if (!NavigateToPose(handle, scan_pose, false, -1.0, 0.020, 0.025, nav_xy_tolerance_, nav_yaw_tolerance_,
                          last_why)) {
        if (handle->is_canceling() || !rclcpp::ok()) {
          why = "canceled";
          return false;
        }
        RCLCPP_WARN(get_logger(), "scan pose failed (%s), trying alternate", last_why.c_str());
        continue;
      }
      OdomState anchor;
      if (!WaitForHoldGuard(handle, 4.0, anchor, last_why)) {
        if (handle->is_canceling() || !rclcpp::ok()) {
          why = "canceled";
          return false;
        }
        continue;
      }
      if (!CallSortArm(handle, "look", zone.slot_id, "", PoseStamped(), last_why)) {
        why = last_why;
        return false;
      }
      if (!WaitForHoldGuard(handle, 4.0, anchor, last_why)) {
        if (handle->is_canceling() || !rclcpp::ok()) {
          why = "canceled";
          return false;
        }
        continue;
      }

      PublishFeedback(handle, "inspect_floor", zone.slot_id, "", deposited);
      Inspect::Response res;
      if (CallInspect(handle, "floor", region, "", 0, res, last_why)) {
        const std::string canonical = CanonicalKind(res.kind);
        if (!canonical.empty() && FindBinForKind(config_, canonical) &&
            TransformPoseToGlobal(res.pose, last_why).has_value()) {
          kind_out = res.kind;
          pose_out = res.pose;
          return true;
        }
        if (canonical.empty()) {
          last_why = "floor inspect returned empty kind";
        } else if (!FindBinForKind(config_, canonical)) {
          last_why = "floor inspect returned unsupported kind '" + res.kind + "'";
        }
      }
      RCLCPP_WARN(get_logger(), "floor inspect failed at scan pose (%s), trying alternate", last_why.c_str());
    }

    why = last_why;
    return false;
  }

  bool DockAndGrasp(const std::shared_ptr<MissionHandle>& handle, size_t zone_idx, uint8_t deposited,
                    std::string& kind_io, PoseStamped& pose_io, double& held_min_finger_out, std::string& why) {
    const auto& zone = config_.zones.at(zone_idx);
    const auto global_pose = TransformPoseToGlobal(pose_io, why);
    if (!global_pose) {
      return false;
    }

    double obj_x = global_pose->pose.position.x;
    double obj_y = global_pose->pose.position.y;
    Pose2D current;
    if (!GetBasePoseTf(current, why)) {
      return false;
    }

    if (ShouldRefineGraspDock(current, obj_x, obj_y)) {
      const auto docks = BuildGraspDockCandidates(current, obj_x, obj_y);
      bool docked = false;
      for (const auto& dock : docks) {
        if (!CallSortArm(handle, "stow", zone.slot_id, "", PoseStamped(), why)) {
          return false;
        }
        PublishFeedback(handle, "refine_grasp_dock", zone.slot_id, kind_io, deposited);
        if (NavigateToPose(handle, dock, false, -1.0, 0.015, 0.025, nav_xy_tolerance_, nav_yaw_tolerance_, why)) {
          docked = true;
          break;
        }
        if (handle->is_canceling() || !rclcpp::ok()) {
          return false;
        }
      }
      if (!docked) {
        if (docks.empty()) {
          why = "no collision-free refined grasp dock pose";
        }
        return false;
      }
    }

    bool close_attempted = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (close_attempted) {
        why = "single physical gripper closure attempt already used";
        return false;
      }
      OdomState anchor;
      if (!WaitForHoldGuard(handle, 4.0, anchor, why)) {
        return false;
      }
      PublishFeedback(handle, "grasp", zone.slot_id, kind_io, deposited);
      Grasp::Result grasp_res;
      bool this_close_attempted = false;
      if (CallGrasp(handle, zone.slot_id, kind_io, pose_io, anchor, grasp_res, this_close_attempted, why)) {
        if (!std::isfinite(grasp_res.gripper) || grasp_res.gripper < -0.003) {
          why = "grasp returned invalid gripper opening";
          return false;
        }
        carrying_ = true;
        held_min_finger_out = std::max(-0.003, grasp_res.gripper - 0.005);
        return true;
      }
      close_attempted = close_attempted || this_close_attempted;
      if (close_attempted || attempt == 1 || handle->is_canceling() || !rclcpp::ok()) {
        return false;
      }
      if (!GetBasePoseTf(current, why)) {
        return false;
      }
      const auto alt_docks = BuildGraspDockCandidates(current, obj_x, obj_y);
      std::optional<Pose2D> next_dock;
      for (const auto& cand : alt_docks) {
        if (std::hypot(cand.x - current.x, cand.y - current.y) >= 0.025 ||
            std::abs(NormalizeAngle(cand.yaw - current.yaw)) >= 0.12) {
          next_dock = cand;
          break;
        }
      }
      if (!next_dock && alt_docks.size() >= 2) {
        next_dock = alt_docks[1];
      }
      if (!next_dock) {
        why = "no distinct pre-grasp dock candidate for retry";
        return false;
      }
      if (!CallSortArm(handle, "stow", zone.slot_id, "", PoseStamped(), why)) {
        return false;
      }
      PublishFeedback(handle, "retry_grasp_dock", zone.slot_id, kind_io, deposited);
      if (!NavigateToPose(handle, *next_dock, false, -1.0, 0.015, 0.025, nav_xy_tolerance_, nav_yaw_tolerance_,
                          why)) {
        return false;
      }
      if (!WaitForHoldGuard(handle, 4.0, anchor, why)) {
        return false;
      }
      if (!CallSortArm(handle, "look", zone.slot_id, "", PoseStamped(), why)) {
        return false;
      }
      if (!WaitForHoldGuard(handle, 4.0, anchor, why)) {
        return false;
      }
      Inspect::Response reinspect;
      const PointStamped region = MakePointStamped(global_frame_, this->now(), obj_x, obj_y, 0.0);
      if (!CallInspect(handle, "floor", region, "", 0, reinspect, why)) {
        return false;
      }
      if (CanonicalKind(reinspect.kind).empty() || !FindBinForKind(config_, reinspect.kind)) {
        why = "pre-grasp re-inspect returned invalid kind";
        return false;
      }
      const auto refreshed = TransformPoseToGlobal(reinspect.pose, why);
      if (!refreshed) {
        return false;
      }
      kind_io = reinspect.kind;
      pose_io = reinspect.pose;
      obj_x = refreshed->pose.position.x;
      obj_y = refreshed->pose.position.y;
    }
    return false;
  }

  bool RefineBinStagingBeforeTag(const std::shared_ptr<MissionHandle>& handle, const BinSpec& bin, double min_finger,
                                 std::string& why) {
    const double out_x = std::cos(bin.yaw);
    const double out_y = std::sin(bin.yaw);
    const double face_yaw = NormalizeAngle(bin.yaw + std::numbers::pi);

    Pose2D cur;
    if (!GetBasePoseTf(cur, why)) {
      return false;
    }
    double yaw_err = NormalizeAngle(face_yaw - cur.yaw);
    if (std::abs(yaw_err) <= 0.10) {
      OdomState anchor;
      return WaitForHoldGuard(handle, 3.0, anchor, why, true, min_finger);
    }

    if (std::abs(yaw_err) < 0.55) {
      double chosen_fwd = 0.0;
      for (double d : {0.075, 0.060, 0.045, 0.030}) {
        const double ex = cur.x + d * std::cos(cur.yaw);
        const double ey = cur.y + d * std::sin(cur.yaw);
        const double dist_out = (ex - bin.x) * out_x + (ey - bin.y) * out_y;
        if (dist_out < bin_dock_offset_ - 0.005) {
          continue;
        }
        std::string tmp_why;
        if (IsSegmentClear(cur, d * std::cos(cur.yaw), d * std::sin(cur.yaw), 0.008, 0.015, tmp_why) &&
            IsSpinClear({ex, ey, cur.yaw}, yaw_err, 0.005, 0.015, tmp_why)) {
          chosen_fwd = d;
          break;
        }
      }
      if (chosen_fwd > 0.0) {
        if (!RunCheckedDriveOnHeading(handle, chosen_fwd, 0.05, true, min_finger, 0.008, 0.015, why)) {
          return false;
        }
        if (!GetBasePoseTf(cur, why)) {
          return false;
        }
        yaw_err = NormalizeAngle(face_yaw - cur.yaw);
      }
    }

    if (std::abs(yaw_err) > 0.10) {
      if (!RunCheckedSpin(handle, yaw_err, true, min_finger, 0.005, 0.015, why)) {
        return false;
      }
      if (!GetBasePoseTf(cur, why)) {
        return false;
      }
      yaw_err = NormalizeAngle(face_yaw - cur.yaw);
      if (std::abs(yaw_err) > 0.10 && std::abs(yaw_err) <= 0.30) {
        if (!RunCheckedSpin(handle, yaw_err, true, min_finger, 0.005, 0.015, why)) {
          return false;
        }
        if (!GetBasePoseTf(cur, why)) {
          return false;
        }
        yaw_err = NormalizeAngle(face_yaw - cur.yaw);
      }
    }

    if (std::abs(yaw_err) > 0.12) {
      why = "bin staging yaw alignment outside tolerance after guarded refinement";
      return false;
    }
    OdomState anchor;
    return WaitForHoldGuard(handle, 3.0, anchor, why, true, min_finger);
  }

  bool ResolveBinCenterFromTag(const BinSpec& bin, const Inspect::Response& tag_res, double& ref_x, double& ref_y,
                               std::string& why) {
    if (!tag_res.success) {
      if (why.empty()) {
        why = "bin tag inspection failed";
      }
      return false;
    }
    if (tag_res.tag_id != bin.tag_id) {
      why = "bin tag mismatch: expected " + std::to_string(bin.tag_id) + ", got " +
            std::to_string(tag_res.tag_id);
      return false;
    }
    if (tag_res.pose.header.frame_id.empty()) {
      why = "bin tag pose missing frame_id";
      return false;
    }
    const auto& p = tag_res.pose.pose.position;
    const auto& q_msg = tag_res.pose.pose.orientation;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(q_msg.x) ||
        !std::isfinite(q_msg.y) || !std::isfinite(q_msg.z) || !std::isfinite(q_msg.w)) {
      why = "bin tag pose has non-finite values";
      return false;
    }
    const auto obs = TransformPoseToGlobal(tag_res.pose, why);
    if (!obs) {
      return false;
    }
    const double ox = obs->pose.position.x;
    const double oy = obs->pose.position.y;
    const double oz = obs->pose.position.z;
    if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) || oz < 0.02 || oz > 0.22) {
      why = "bin tag z out of bounds";
      return false;
    }
    tf2::Quaternion q_tag;
    tf2::fromMsg(obs->pose.orientation, q_tag);
    if (!std::isfinite(q_tag.x()) || !std::isfinite(q_tag.y()) || !std::isfinite(q_tag.z()) ||
        !std::isfinite(q_tag.w()) || q_tag.length2() <= 1e-12) {
      why = "bin tag orientation invalid";
      return false;
    }
    q_tag.normalize();
    const tf2::Vector3 normal = tf2::Matrix3x3(q_tag).getColumn(2);
    const double n_xy = std::hypot(normal.x(), normal.y());
    const double exp_nx = std::cos(bin.yaw);
    const double exp_ny = std::sin(bin.yaw);
    if (n_xy <= 0.5 || std::abs(normal.z()) >= 0.5 ||
        ((normal.x() * exp_nx + normal.y() * exp_ny) / n_xy) < 0.70) {
      why = "bin tag normal inconsistent with bin orientation";
      return false;
    }

    ref_x = ox + kBinTagDepthOffset * exp_nx;
    ref_y = oy + kBinTagDepthOffset * exp_ny;
    if (ref_x <= config_.min_x || ref_x >= config_.max_x || ref_y <= config_.min_y || ref_y >= config_.max_y ||
        std::abs(ref_x - bin.x) > 0.08 || std::abs(ref_y - bin.y) > 0.08 ||
        std::hypot(ref_x - bin.x, ref_y - bin.y) > 0.09) {
      char buf[180];
      std::snprintf(buf, sizeof(buf),
                    "corrected bin center (%.3f, %.3f) out of bounds vs configured (%.3f, %.3f)",
                    ref_x, ref_y, bin.x, bin.y);
      why = buf;
      return false;
    }
    return true;
  }

  bool TransportCheckAndPlace(const std::shared_ptr<MissionHandle>& handle, size_t zone_idx, uint8_t deposited,
                              const std::string& kind, double min_finger, bool& confirmed, std::string& why) {
    const auto& zone = config_.zones.at(zone_idx);
    const BinSpec* bin = FindBinForKind(config_, kind);
    if (!bin) {
      why = "no bin configured for observed kind '" + kind + "'";
      return false;
    }

    PublishFeedback(handle, "transport", zone.slot_id, kind, deposited);
    if (!RunCheckedBackUp(handle, 0.12, 0.06, true, min_finger, 0.005, 0.010, why)) {
      return false;
    }

    const double out_x = std::cos(bin->yaw);
    const double out_y = std::sin(bin->yaw);
    const double in_x = -out_x;
    const double in_y = -out_y;
    const double left_x = -in_y;
    const double left_y = in_x;
    const double face_yaw = NormalizeAngle(bin->yaw + std::numbers::pi);

    bool staged = false;
    for (double stage_d : {0.38, 0.39, 0.40}) {
      const Pose2D stage_pose{bin->x + stage_d * out_x, bin->y + stage_d * out_y, face_yaw};
      bool pos_only = false;
      if (NavigateToPose(handle, stage_pose, true, min_finger, 0.005, 0.015, 0.055, 0.10, why, true, &pos_only)) {
        staged = true;
        break;
      }
      if (!CheckHeldGripper(min_finger, why) || handle->is_canceling() || !rclcpp::ok()) {
        return false;
      }
    }
    if (!staged) {
      return false;
    }

    if (!RefineBinStagingBeforeTag(handle, *bin, min_finger, why)) {
      return false;
    }

    OdomState anchor;
    if (!WaitForHoldGuard(handle, 4.0, anchor, why, true, min_finger)) {
      return false;
    }

    PublishFeedback(handle, "check_bin_tag", zone.slot_id, kind, deposited);
    const PointStamped bin_region = MakePointStamped(global_frame_, this->now(), bin->x, bin->y, 0.10);
    Inspect::Response tag_res;
    if (!CallInspect(handle, "bin", bin_region, kind, bin->tag_id, tag_res, why, true, min_finger)) {
      if (!CheckHeldGripper(min_finger, why) || handle->is_canceling() || !rclcpp::ok()) {
        return false;
      }
      Pose2D cur;
      if (!GetBasePoseTf(cur, why)) {
        return false;
      }
      const double dist_in_front = (bin->x - cur.x) * in_x + (bin->y - cur.y) * in_y;
      const double yaw_err = NormalizeAngle(face_yaw - cur.yaw);
      if (dist_in_front > 0.34) {
        const double step = std::min(0.05, dist_in_front - 0.32);
        if (step >= 0.02) {
          if (!RunCheckedDriveOnHeading(handle, step, 0.05, true, min_finger, 0.008, 0.015, why)) {
            return false;
          }
        }
      } else if (std::abs(yaw_err) > 0.05) {
        if (!RunCheckedSpin(handle, yaw_err, true, min_finger, 0.005, 0.015, why)) {
          return false;
        }
      }
      if (!WaitForHoldGuard(handle, 4.0, anchor, why, true, min_finger)) {
        return false;
      }
      if (!CallInspect(handle, "bin", bin_region, kind, bin->tag_id, tag_res, why, true, min_finger)) {
        return false;
      }
    }
    if (!CheckHeldGripper(min_finger, why)) {
      return false;
    }

    double ref_x = 0.0;
    double ref_y = 0.0;
    if (!ResolveBinCenterFromTag(*bin, tag_res, ref_x, ref_y, why)) {
      return false;
    }

    auto compute_bin_err = [&](const Pose2D& p, double& dist_in_front, double& lat_err, double& yaw_err) {
      dist_in_front = (ref_x - p.x) * in_x + (ref_y - p.y) * in_y;
      lat_err = (ref_x - p.x) * left_x + (ref_y - p.y) * left_y;
      yaw_err = NormalizeAngle(face_yaw - p.yaw);
    };

    Pose2D current;
    if (!GetBasePoseTf(current, why)) {
      return false;
    }
    double dist_in_front = 0.0;
    double lat_err = 0.0;
    double yaw_err = 0.0;
    compute_bin_err(current, dist_in_front, lat_err, yaw_err);

    auto straight_in_dock = [&]() -> bool {
      if (std::abs(yaw_err) > 0.06) {
        if (!RunCheckedSpin(handle, yaw_err, true, min_finger, 0.005, 0.010, why)) {
          return false;
        }
        if (!GetBasePoseTf(current, why)) {
          return false;
        }
        compute_bin_err(current, dist_in_front, lat_err, yaw_err);
      }
      const double fwd = dist_in_front - bin_dock_offset_;
      if (fwd > 0.02 && !RunCheckedDriveOnHeading(handle, fwd, 0.05, true, min_finger, 0.010, 0.001, why)) {
        return false;
      }
      return true;
    };

    const bool already_docked = dist_in_front >= bin_dock_offset_ - 0.02 &&
                                dist_in_front <= bin_dock_offset_ + 0.035 &&
                                std::abs(lat_err) <= 0.035 && std::abs(yaw_err) <= 0.10;
    if (!already_docked) {
      PublishFeedback(handle, "refine_bin_dock", zone.slot_id, kind, deposited);
      bool refined_ok = false;
      if (std::abs(lat_err) <= 0.025 && dist_in_front > bin_dock_offset_ + 0.02 && dist_in_front <= 0.45) {
        if (!straight_in_dock()) {
          return false;
        }
        refined_ok = true;
      } else {
        for (double dy : {bin_dock_offset_, bin_dock_offset_ + 0.025}) {
          const Pose2D cand{ref_x + dy * out_x, ref_y + dy * out_y, face_yaw};
          bool pos_only = false;
          if (NavigateToPose(handle, cand, true, min_finger, 0.015, 0.002, 0.045, 0.10, why, true, &pos_only)) {
            if (pos_only) {
              if (!GetBasePoseTf(current, why)) {
                return false;
              }
              compute_bin_err(current, dist_in_front, lat_err, yaw_err);
              if (std::abs(yaw_err) > 0.10 &&
                  !RunCheckedSpin(handle, yaw_err, true, min_finger, 0.005, 0.002, why)) {
                return false;
              }
            }
            refined_ok = true;
            break;
          }
          if (!CheckHeldGripper(min_finger, why) || handle->is_canceling() || !rclcpp::ok()) {
            return false;
          }
        }
        if (!refined_ok) {
          if (!GetBasePoseTf(current, why)) {
            return false;
          }
          compute_bin_err(current, dist_in_front, lat_err, yaw_err);
          if (std::abs(lat_err) <= 0.045 && dist_in_front > bin_dock_offset_ + 0.02 && dist_in_front <= 0.42) {
            if (!straight_in_dock()) {
              return false;
            }
            refined_ok = true;
          }
        }
      }
      if (!refined_ok) {
        return false;
      }
    }

    if (!GetBasePoseTf(current, why)) {
      return false;
    }
    compute_bin_err(current, dist_in_front, lat_err, yaw_err);
    if (!IsFootprintClear(config_, current, 0.005, 0.001) || dist_in_front < 0.20 || dist_in_front > 0.28 ||
        std::abs(lat_err) > 0.045 || std::abs(yaw_err) > 0.12) {
      why = "final bin dock pose outside safe placement bounds";
      return false;
    }
    if (!WaitForHoldGuard(handle, 4.0, anchor, why, true, min_finger)) {
      return false;
    }

    PublishFeedback(handle, "place", zone.slot_id, kind, deposited);
    const PoseStamped bin_center = MakePoseStamped(global_frame_, this->now(), ref_x, ref_y, 0.0, bin->yaw);
    if (!CallSortArm(handle, "place", zone.slot_id, bin->name, bin_center, why)) {
      return false;
    }
    carrying_ = false;

    if (!WaitForHoldGuard(handle, 4.0, anchor, why)) {
      return false;
    }

    PublishFeedback(handle, "inspect_inside", zone.slot_id, kind, deposited);
    const PointStamped inside_region = MakePointStamped(global_frame_, this->now(), ref_x, ref_y, 0.0);
    Inspect::Response inside_res;
    if (!CallInspect(handle, "inside", inside_region, kind, bin->tag_id, inside_res, why)) {
      if (IsGripperEmpty() && CallSortArm(handle, "look", "", bin->name, bin_center, why) &&
          WaitForHoldGuard(handle, 4.0, anchor, why)) {
        CallInspect(handle, "inside", inside_region, kind, bin->tag_id, inside_res, why);
      }
    }
    confirmed = inside_res.success && CanonicalKind(inside_res.kind) == CanonicalKind(kind);
    if (!confirmed) {
      RCLCPP_WARN(get_logger(), "Released %s in bin %d, inspection unconfirmed: %s", zone.slot_id.c_str(),
                  bin->tag_id, inside_res.message.c_str());
    }
    if (handle->is_canceling() || !rclcpp::ok()) return false;
    if (!CallSortArm(handle, "stow", "", "", PoseStamped(), why)) {
      return false;
    }
    if (!RunCheckedBackUp(handle, 0.12, 0.06, false, -1.0, 0.005, 0.002, why)) {
      return false;
    }
    return true;
  }

  void ExecuteMission(const std::shared_ptr<MissionHandle> handle) {
    BusyGuard guard{busy_};
    carrying_ = false;
    auto result = std::make_shared<Mission::Result>();
    uint8_t deposited = 0;
    std::string pending;

    auto finish = [&](bool success, const std::string& message) {
      result->success = success;
      result->deposited = deposited;
      result->message = message;
      if (handle->is_canceling()) {
        PublishStatus("canceled", "", "", deposited);
        handle->canceled(result);
      } else if (success) {
        PublishStatus("completed", "", "", deposited);
        handle->succeed(result);
      } else {
        PublishStatus("aborted", "", "", deposited);
        handle->abort(result);
      }
    };

    std::string why;
    if (!config_loaded_) {
      config_loaded_ = LoadArenaConfig(mission_props_path_, layout_path_, set_name_, config_, why);
      if (!config_loaded_) {
        finish(false, why);
        return;
      }
    }

    PublishFeedback(handle, "startup", "", "", deposited);
    if (!WaitForReady(handle, why)) {
      finish(false, why);
      return;
    }

    OdomState start_anchor;
    if (!WaitForHoldGuard(handle, 5.0, start_anchor, why)) {
      finish(false, why);
      return;
    }

    if (!CheckStartPose(why)) {
      finish(false, why);
      return;
    }

    if (IsGripperEmpty()) {
      if (!CallSortArm(handle, "stow", "", "", PoseStamped(), why)) {
        finish(false, why);
        return;
      }
    }

    for (size_t i = 0; i < config_.zones.size(); ++i) {
      if (handle->is_canceling() || !rclcpp::ok()) {
        finish(false, "canceled");
        return;
      }

      std::string kind;
      PoseStamped observed_pose;
      if (!DiscoverInZone(handle, i, deposited, kind, observed_pose, why)) {
        finish(false, "zone " + config_.zones[i].name + ": " + why);
        return;
      }

      double held_min_finger = -0.003;
      if (!DockAndGrasp(handle, i, deposited, kind, observed_pose, held_min_finger, why)) {
        finish(false, "zone " + config_.zones[i].name + ": " + why);
        return;
      }

      bool confirmed = false;
      if (!TransportCheckAndPlace(handle, i, deposited, kind, held_min_finger, confirmed, why)) {
        finish(false, "zone " + config_.zones[i].name + ": " + why);
        return;
      }

      if (!confirmed) {
        if (!pending.empty()) pending += ", ";
        pending += config_.zones[i].slot_id + " (" + kind + ")";
        PublishFeedback(handle, "unverified", config_.zones[i].slot_id, kind, deposited);
        continue;
      }
      ++deposited;
      PublishFeedback(handle, "confirmed", config_.zones[i].slot_id, kind, deposited);
    }

    finish(deposited == config_.zones.size(),
           "confirmed " + std::to_string(deposited) + "/" + std::to_string(config_.zones.size()) + " items" +
           (pending.empty() ? "" : "; unverified: " + pending));
  }

  std::string mission_props_path_;
  std::string layout_path_;
  std::string set_name_;
  std::string global_frame_;
  std::string base_frame_;
  std::string planner_id_;
  std::string controller_id_;
  std::string goal_checker_id_;
  std::string progress_checker_id_;
  std::string path_handler_id_;
  double nav_xy_tolerance_;
  double nav_yaw_tolerance_;
  double start_xy_tolerance_;
  double start_yaw_tolerance_;
  double bin_dock_offset_;
  double state_timeout_;
  double hold_speed_limit_;
  double hold_turn_limit_;
  double hold_drift_limit_;
  double hold_drift_yaw_limit_;
  double startup_wait_sec_;

  ArenaConfig config_;
  bool config_loaded_ = false;
  std::atomic<bool> busy_{false};
  std::atomic<bool> carrying_{false};

  std::mutex state_mutex_;
  std::condition_variable state_cv_;
  OdomState odom_;
  JointSnapshot joints_;
  CollisionSnapshot collision_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::CallbackGroup::SharedPtr cb_group_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<CollisionState>::SharedPtr collision_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp_action::Client<ComputePath>::SharedPtr compute_path_client_;
  rclcpp_action::Client<FollowPath>::SharedPtr follow_path_client_;
  rclcpp_action::Client<BackUp>::SharedPtr backup_client_;
  rclcpp_action::Client<DriveOnHeading>::SharedPtr drive_client_;
  rclcpp_action::Client<Spin>::SharedPtr spin_client_;
  rclcpp_action::Client<Grasp>::SharedPtr grasp_client_;
  rclcpp::Client<SortArm>::SharedPtr sort_arm_client_;
  rclcpp::Client<Inspect>::SharedPtr inspect_client_;
  rclcpp_action::Server<Mission>::SharedPtr mission_srv_;
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<astra::SortMissionNode>(rclcpp::NodeOptions());
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
