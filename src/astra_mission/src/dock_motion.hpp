#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <numbers>
#include <string>
#include <utility>

#include "builtin_interfaces/msg/duration.hpp"
#include "nav2_msgs/action/back_up.hpp"
#include "nav2_msgs/action/drive_on_heading.hpp"
#include "nav2_msgs/action/spin.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace astra {

enum class DockStatus {
  kSucceeded,
  kBlocked,
  kAborted,
  kCanceled,
  kTimedOut,
  kTfError,
};

struct DockPose {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
};

struct BinTarget {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
};

struct DockCallbacks {
  std::function<bool()> is_canceled;
  std::function<bool()> is_timed_out;
  std::function<bool(std::string&)> guard;
  std::function<void(const std::string&)> on_stage;
};

struct DockOptions {
  std::string global_frame = "map";
  std::string base_frame = "base_footprint";
  std::string backup_action = "/backup";
  std::string drive_action = "/drive_on_heading";
  std::string spin_action = "/spin";
  double tf_wait_sec = 0.5;
  double max_tf_age_sec = 1.0;
  double server_wait_sec = 2.0;
  double cancel_wait_sec = 2.0;
  double goal_accept_timeout_sec = 10.0;
  double robot_front_x_m = 0.125;
  double bin_half_depth_m = 0.098;
  double map_tf_bias_m = 0.050;
  double lip_safety_margin_m = 0.025;
  double hard_min_lip_clear_m = 0.010;
  double desired_bin_dist_m = 0.315;
  double max_forward_m = 0.075;
  double min_forward_m = 0.015;
  double max_staging_dist_m = 0.85;
  double max_approach_cone_rad = 0.70;
  double max_heading_error_before_advance_rad = 0.55;
  double pre_advance_spin_margin_rad = 0.25;
  double final_yaw_tolerance_rad = 0.06;
  double max_final_yaw_error_rad = 0.12;
  double default_backup_m = 0.12;
  double max_backup_m = 0.50;
  double backup_speed_mps = 0.06;
  double drive_speed_mps = 0.06;
  double backup_sim_timeout_sec = 15.0;
  double drive_sim_timeout_sec = 15.0;
  double spin_sim_timeout_sec = 20.0;
  double wall_timeout_multiplier = 3.0;
};

struct DockResult {
  DockStatus status = DockStatus::kAborted;
  DockPose pose;
  double linear_moved_m = 0.0;
  double angular_moved_rad = 0.0;
  uint16_t nav2_error_code = 0;
  std::string message;

  bool ok() const { return status == DockStatus::kSucceeded; }
};

class DockMotion {
 public:
  using BackUpAction = nav2_msgs::action::BackUp;
  using DriveAction = nav2_msgs::action::DriveOnHeading;
  using SpinAction = nav2_msgs::action::Spin;

  explicit DockMotion(rclcpp::Node& node,
                      rclcpp::CallbackGroup::SharedPtr callback_group = nullptr)
      : DockMotion(node, DockOptions{}, std::move(callback_group)) {}

  DockMotion(rclcpp::Node& node, const DockOptions& options,
             rclcpp::CallbackGroup::SharedPtr callback_group = nullptr)
      : node_(node),
        options_(options),
        callback_group_(callback_group
                            ? std::move(callback_group)
                            : node.create_callback_group(rclcpp::CallbackGroupType::Reentrant)),
        tf_buffer_(std::make_unique<tf2_ros::Buffer>(node.get_clock())),
        tf_listener_(std::make_shared<tf2_ros::TransformListener>(*tf_buffer_)),
        backup_client_(rclcpp_action::create_client<BackUpAction>(&node, options_.backup_action,
                                                                  callback_group_)),
        drive_client_(rclcpp_action::create_client<DriveAction>(&node, options_.drive_action,
                                                                callback_group_)),
        spin_client_(rclcpp_action::create_client<SpinAction>(&node, options_.spin_action,
                                                              callback_group_)) {}

  bool IsReady() const {
    return backup_client_->action_server_is_ready() &&
           drive_client_->action_server_is_ready() &&
           spin_client_->action_server_is_ready() &&
           tf_buffer_->canTransform(options_.global_frame, options_.base_frame, tf2::TimePointZero);
  }

  bool LookupBasePose(DockPose& out, std::string& message) const {
    try {
      const auto tf = tf_buffer_->lookupTransform(
          options_.global_frame, options_.base_frame, tf2::TimePointZero,
          tf2::durationFromSec(options_.tf_wait_sec));
      const auto& t = tf.transform.translation;
      const auto& q = tf.transform.rotation;
      if (!std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(q.x) ||
          !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        message = "non-finite map->base TF";
        return false;
      }
      if ((tf.header.stamp.sec != 0 || tf.header.stamp.nanosec != 0) &&
          node_.now().nanoseconds() > 0) {
        const rclcpp::Time tf_stamp(tf.header.stamp, node_.get_clock()->get_clock_type());
        if ((node_.now() - tf_stamp).seconds() > options_.max_tf_age_sec) {
          message = "stale map->base TF";
          return false;
        }
      }
      out.x = t.x;
      out.y = t.y;
      out.yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
      return true;
    } catch (const tf2::TransformException& e) {
      message = std::string("TF lookup failed (") + options_.global_frame + " -> " +
                options_.base_frame + "): " + e.what();
      return false;
    }
  }

  DockResult BackUp(const DockCallbacks& callbacks = {}) {
    return BackUp(options_.default_backup_m, callbacks);
  }

  DockResult BackUp(double distance_m, const DockCallbacks& callbacks = {}) {
    DockResult res;
    if (!std::isfinite(distance_m) || distance_m <= 0.0 || distance_m > options_.max_backup_m ||
        !std::isfinite(options_.backup_speed_mps) || options_.backup_speed_mps <= 0.0) {
      res.status = DockStatus::kAborted;
      res.message = "invalid backup distance or speed";
      return res;
    }

    DockPose start;
    if (!LookupBasePose(start, res.message)) {
      res.status = DockStatus::kTfError;
      return res;
    }
    res.pose = start;

    NotifyStage(callbacks, "dock_backup");
    BackUpAction::Goal goal;
    goal.target.x = -distance_m;
    goal.target.y = 0.0;
    goal.target.z = 0.0;
    goal.speed = static_cast<float>(options_.backup_speed_mps);
    goal.time_allowance = MakeDuration(options_.backup_sim_timeout_sec);
    goal.disable_collision_checks = false;

    BackUpAction::Result action_res;
    res.status = RunBehaviorAction<BackUpAction>(
        backup_client_, goal, options_.backup_sim_timeout_sec, callbacks,
        BackUpAction::Result::COLLISION_AHEAD, BackUpAction::Result::TIMEOUT,
        BackUpAction::Result::TF_ERROR, action_res, res.nav2_error_code, res.message);

    DockPose end;
    std::string tf_msg;
    if (!LookupBasePose(end, tf_msg)) {
      if (res.ok()) {
        res.status = DockStatus::kTfError;
        res.message = tf_msg;
      }
      return res;
    }
    res.pose = end;

    const double back_disp = -((end.x - start.x) * std::cos(start.yaw) +
                               (end.y - start.y) * std::sin(start.yaw));
    const double yaw_drift = std::abs(NormalizeAngle(end.yaw - start.yaw));
    res.linear_moved_m = back_disp;
    res.angular_moved_rad = NormalizeAngle(end.yaw - start.yaw);

    if (!res.ok()) {
      return res;
    }
    const double min_expected = std::max(distance_m * 0.45, distance_m - 0.06);
    if (back_disp < min_expected || yaw_drift > 0.30) {
      res.status = DockStatus::kAborted;
      res.message = "backup TF verification failed";
      return res;
    }
    res.message = "backup verified by TF";
    return res;
  }

  DockResult DockStep(const BinTarget& bin, const DockCallbacks& callbacks = {}) {
    DockResult res;
    DockPose cur;
    if (!LookupBasePose(cur, res.message)) {
      res.status = DockStatus::kTfError;
      return res;
    }
    res.pose = cur;

    const double min_base_to_lip =
        options_.robot_front_x_m + options_.map_tf_bias_m + options_.lip_safety_margin_m;
    const double min_base_to_bin = options_.bin_half_depth_m + min_base_to_lip;
    const double hard_min_base_to_lip =
        options_.robot_front_x_m + options_.hard_min_lip_clear_m;
    const double approach_yaw = NormalizeAngle(bin.yaw + std::numbers::pi);

    auto lip_distance = [&](const DockPose& p) {
      const double s_center =
          (p.x - bin.x) * std::cos(bin.yaw) + (p.y - bin.y) * std::sin(bin.yaw);
      return s_center - options_.bin_half_depth_m;
    };

    auto warranted_forward = [&](const DockPose& p) {
      const double s_lip = lip_distance(p);
      const double d_center = std::hypot(bin.x - p.x, bin.y - p.y);
      const double avail = std::min({options_.max_forward_m, s_lip - min_base_to_lip,
                                     d_center - min_base_to_bin,
                                     d_center - options_.desired_bin_dist_m});
      return avail >= options_.min_forward_m ? avail : 0.0;
    };

    const double initial_lip = lip_distance(cur);
    const double initial_dist = std::hypot(bin.x - cur.x, bin.y - cur.y);
    double aim_yaw = std::atan2(bin.y - cur.y, bin.x - cur.x);
    if (initial_lip < hard_min_base_to_lip || initial_dist > options_.max_staging_dist_m ||
        std::abs(NormalizeAngle(aim_yaw - approach_yaw)) > options_.max_approach_cone_rad) {
      res.status = DockStatus::kAborted;
      res.message = "staging pose outside safe bin approach envelope";
      return res;
    }

    const DockPose start = cur;
    double forward_m = warranted_forward(cur);
    double heading_err = NormalizeAngle(aim_yaw - cur.yaw);

    if (forward_m > 0.0 &&
        std::abs(heading_err) >= options_.max_heading_error_before_advance_rad) {
      const double margin = std::clamp(
          options_.pre_advance_spin_margin_rad, 0.0,
          std::max(0.0, options_.max_heading_error_before_advance_rad - 0.05));
      const double pre_spin = heading_err - std::copysign(margin, heading_err);
      if (!ExecuteSpin(pre_spin, "dock_pre_spin", callbacks, res)) {
        return res;
      }
      if (!LookupBasePose(cur, res.message)) {
        res.status = DockStatus::kTfError;
        return res;
      }
      res.pose = cur;
      aim_yaw = std::atan2(bin.y - cur.y, bin.x - cur.x);
      heading_err = NormalizeAngle(aim_yaw - cur.yaw);
      forward_m = warranted_forward(cur);
    }

    if (forward_m > 0.0) {
      if (std::abs(heading_err) >= options_.max_heading_error_before_advance_rad) {
        res.status = DockStatus::kAborted;
        res.message = "heading error >= 0.55 rad before forward advance";
        return res;
      }
      const DockPose pre_drive = cur;
      if (!ExecuteDrive(forward_m, callbacks, res)) {
        return res;
      }
      if (!LookupBasePose(cur, res.message)) {
        res.status = DockStatus::kTfError;
        return res;
      }
      res.pose = cur;
      if (lip_distance(cur) < hard_min_base_to_lip ||
          lip_distance(cur) < min_base_to_lip - 0.025) {
        res.status = DockStatus::kAborted;
        res.message = "post-advance pose violated safe bin lip distance";
        return res;
      }
      const double fwd_disp = (cur.x - pre_drive.x) * std::cos(pre_drive.yaw) +
                              (cur.y - pre_drive.y) * std::sin(pre_drive.yaw);
      if (fwd_disp < forward_m - options_.map_tf_bias_m - 0.015) {
        res.status = DockStatus::kAborted;
        res.message = "forward advance TF verification failed";
        return res;
      }
      aim_yaw = std::atan2(bin.y - cur.y, bin.x - cur.x);
      heading_err = NormalizeAngle(aim_yaw - cur.yaw);
    }

    if (std::abs(heading_err) > options_.final_yaw_tolerance_rad) {
      if (!ExecuteSpin(heading_err, "dock_final_spin", callbacks, res)) {
        return res;
      }
      if (!LookupBasePose(cur, res.message)) {
        res.status = DockStatus::kTfError;
        return res;
      }
      res.pose = cur;
      aim_yaw = std::atan2(bin.y - cur.y, bin.x - cur.x);
      heading_err = NormalizeAngle(aim_yaw - cur.yaw);
      if (std::abs(heading_err) > options_.max_final_yaw_error_rad) {
        res.status = DockStatus::kAborted;
        res.message = "final heading outside tolerance after spin";
        return res;
      }
    }

    res.linear_moved_m = std::hypot(cur.x - start.x, cur.y - start.y);
    res.angular_moved_rad = NormalizeAngle(cur.yaw - start.yaw);
    res.status = DockStatus::kSucceeded;
    res.message = "dock motion aligned; caller must confirm bin tag";
    return res;
  }

 private:
  using Clock = std::chrono::steady_clock;

  template <typename ActionT>
  struct ActionState {
    using GoalHandle = rclcpp_action::ClientGoalHandle<ActionT>;
    using WrappedResult = typename GoalHandle::WrappedResult;

    std::mutex mutex;
    std::mutex check_mutex;
    std::condition_variable cv;
    typename GoalHandle::SharedPtr goal_handle;
    bool goal_responded = false;
    bool cancel_requested = false;
    bool cancel_sent = false;
    bool done = false;
    bool exited = false;
    DockStatus abort_status = DockStatus::kAborted;
    std::string abort_reason;
    WrappedResult wrapped_result;
    bool sim_started = false;
    rclcpp::Time start_ros;
    Clock::time_point cancel_deadline;
  };

  template <typename ActionT>
  struct CleanupGuard {
    std::shared_ptr<ActionState<ActionT>> state;
    rclcpp::TimerBase::SharedPtr timer;

    ~CleanupGuard() {
      if (timer) {
        timer->cancel();
      }
      if (state) {
        {
          std::lock_guard lock(state->mutex);
          state->exited = true;
        }
        std::lock_guard check_lock(state->check_mutex);
      }
    }
  };

  static double NormalizeAngle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
  }

  static builtin_interfaces::msg::Duration MakeDuration(double seconds) {
    builtin_interfaces::msg::Duration d;
    const double clamped = std::max(0.0, seconds);
    const auto whole_sec = static_cast<int32_t>(std::floor(clamped));
    const auto nsec = static_cast<uint32_t>(std::llround((clamped - whole_sec) * 1e9));
    d.sec = whole_sec + static_cast<int32_t>(nsec / 1000000000U);
    d.nanosec = nsec % 1000000000U;
    return d;
  }

  static void NotifyStage(const DockCallbacks& callbacks, const std::string& stage) {
    if (callbacks.on_stage) {
      callbacks.on_stage(stage);
    }
  }

  bool UseSimTime() const {
    return node_.has_parameter("use_sim_time") && node_.get_parameter("use_sim_time").as_bool();
  }

  bool ExecuteDrive(double forward_m, const DockCallbacks& callbacks, DockResult& res) {
    NotifyStage(callbacks, "dock_drive_on_heading");
    DriveAction::Goal goal;
    goal.target.x = forward_m;
    goal.target.y = 0.0;
    goal.target.z = 0.0;
    goal.speed = static_cast<float>(options_.drive_speed_mps);
    goal.time_allowance = MakeDuration(options_.drive_sim_timeout_sec);
    goal.disable_collision_checks = false;

    DriveAction::Result action_res;
    res.status = RunBehaviorAction<DriveAction>(
        drive_client_, goal, options_.drive_sim_timeout_sec, callbacks,
        DriveAction::Result::COLLISION_AHEAD, DriveAction::Result::TIMEOUT,
        DriveAction::Result::TF_ERROR, action_res, res.nav2_error_code, res.message);

    DockPose tf_pose;
    std::string tf_msg;
    if (LookupBasePose(tf_pose, tf_msg)) {
      res.pose = tf_pose;
    }
    return res.ok();
  }

  bool ExecuteSpin(double target_yaw_rad, const std::string& stage,
                   const DockCallbacks& callbacks, DockResult& res) {
    NotifyStage(callbacks, stage);
    SpinAction::Goal goal;
    goal.target_yaw = static_cast<float>(target_yaw_rad);
    goal.time_allowance = MakeDuration(options_.spin_sim_timeout_sec);
    goal.disable_collision_checks = false;

    SpinAction::Result action_res;
    res.status = RunBehaviorAction<SpinAction>(
        spin_client_, goal, options_.spin_sim_timeout_sec, callbacks,
        SpinAction::Result::COLLISION_AHEAD, SpinAction::Result::TIMEOUT,
        SpinAction::Result::TF_ERROR, action_res, res.nav2_error_code, res.message);

    DockPose tf_pose;
    std::string tf_msg;
    if (LookupBasePose(tf_pose, tf_msg)) {
      res.pose = tf_pose;
    }
    return res.ok();
  }

  template <typename ActionT>
  DockStatus RunBehaviorAction(
      const typename rclcpp_action::Client<ActionT>::SharedPtr& client,
      const typename ActionT::Goal& goal, double sim_timeout_sec, const DockCallbacks& callbacks,
      uint16_t collision_code, uint16_t timeout_code, uint16_t tf_code,
      typename ActionT::Result& result_out, uint16_t& error_code_out, std::string& message_out) {
    error_code_out = 0;

    if ((callbacks.is_canceled && callbacks.is_canceled()) || !rclcpp::ok()) {
      message_out = "canceled";
      return DockStatus::kCanceled;
    }
    if (callbacks.is_timed_out && callbacks.is_timed_out()) {
      message_out = "caller timeout";
      return DockStatus::kTimedOut;
    }
    if (callbacks.guard && !callbacks.guard(message_out)) {
      return DockStatus::kAborted;
    }

    if (!client->wait_for_action_server(std::chrono::duration<double>(options_.server_wait_sec))) {
      message_out = "Nav2 behavior action server unavailable";
      return DockStatus::kAborted;
    }

    auto state = std::make_shared<ActionState<ActionT>>();
    using GoalHandle = typename ActionState<ActionT>::GoalHandle;
    using WrappedResult = typename ActionState<ActionT>::WrappedResult;

    typename rclcpp_action::Client<ActionT>::SendGoalOptions send_opts;
    send_opts.goal_response_callback = [state, client](const typename GoalHandle::SharedPtr& handle) {
      std::lock_guard lock(state->mutex);
      state->goal_responded = true;
      state->goal_handle = handle;
      if (!handle) {
        state->done = true;
        state->abort_status = DockStatus::kAborted;
        state->abort_reason = "Nav2 behavior goal rejected";
      } else if (state->cancel_requested && !state->cancel_sent) {
        state->cancel_sent = true;
        client->async_cancel_goal(handle);
      }
      state->cv.notify_all();
    };
    send_opts.feedback_callback =
        [](typename GoalHandle::SharedPtr,
           const std::shared_ptr<const typename ActionT::Feedback>&) {};
    send_opts.result_callback = [state](const WrappedResult& wrapped) {
      std::lock_guard lock(state->mutex);
      state->wrapped_result = wrapped;
      state->done = true;
      state->cv.notify_all();
    };

    const bool use_sim = UseSimTime();
    const double wall_timeout_sec =
        std::max(10.0, sim_timeout_sec * options_.wall_timeout_multiplier);
    const auto wall_deadline = Clock::now() + std::chrono::duration<double>(wall_timeout_sec);
    const auto accept_deadline =
        Clock::now() + std::chrono::duration<double>(options_.goal_accept_timeout_sec);
    const double cancel_wait_sec = options_.cancel_wait_sec;
    rclcpp::Node* node_ptr = &node_;

    auto trigger_cancel = [state, client, cancel_wait_sec](DockStatus status,
                                                           const std::string& reason) {
      std::lock_guard lock(state->mutex);
      if (state->done || state->cancel_requested) {
        return;
      }
      state->cancel_requested = true;
      state->abort_status = status;
      state->abort_reason = reason;
      state->cancel_deadline = Clock::now() + std::chrono::duration<double>(cancel_wait_sec);
      if (state->goal_handle && !state->cancel_sent) {
        state->cancel_sent = true;
        client->async_cancel_goal(state->goal_handle);
      }
      state->cv.notify_all();
    };

    auto check_abort = [state, callbacks, use_sim, sim_timeout_sec, wall_deadline,
                        accept_deadline, node_ptr, trigger_cancel]() {
      std::lock_guard check_lock(state->check_mutex);
      {
        std::lock_guard lock(state->mutex);
        if (state->exited || state->done || state->cancel_requested) {
          return;
        }
      }
      if ((callbacks.is_canceled && callbacks.is_canceled()) || !rclcpp::ok()) {
        trigger_cancel(DockStatus::kCanceled, "canceled");
        return;
      }
      if (callbacks.is_timed_out && callbacks.is_timed_out()) {
        trigger_cancel(DockStatus::kTimedOut, "caller timeout");
        return;
      }
      std::string guard_why;
      if (callbacks.guard && !callbacks.guard(guard_why)) {
        trigger_cancel(DockStatus::kAborted, guard_why.empty() ? "guard aborted" : guard_why);
        return;
      }
      if (use_sim) {
        const rclcpp::Time now_ros = node_ptr->now();
        if (now_ros.nanoseconds() > 0) {
          bool sim_timed_out = false;
          {
            std::lock_guard lock(state->mutex);
            if (!state->sim_started) {
              state->start_ros = now_ros;
              state->sim_started = true;
            } else if (now_ros >= state->start_ros &&
                       (now_ros - state->start_ros).seconds() > sim_timeout_sec) {
              sim_timed_out = true;
            }
          }
          if (sim_timed_out) {
            trigger_cancel(DockStatus::kTimedOut, "sim-time timeout");
            return;
          }
        }
      }
      const auto now_wall = Clock::now();
      bool accept_timed_out = false;
      {
        std::lock_guard lock(state->mutex);
        accept_timed_out = !state->goal_responded && now_wall > accept_deadline;
      }
      if (accept_timed_out) {
        trigger_cancel(DockStatus::kTimedOut, "goal acceptance timeout");
        return;
      }
      if (now_wall > wall_deadline) {
        trigger_cancel(DockStatus::kTimedOut, "wall-time timeout");
      }
    };

    client->async_send_goal(goal, send_opts);

    CleanupGuard<ActionT> cleanup{
        state,
        node_.create_wall_timer(
            std::chrono::milliseconds(50), [check_abort]() { check_abort(); }, callback_group_)};

    std::unique_lock lock(state->mutex);
    while (!state->done) {
      if (state->cancel_requested && Clock::now() > state->cancel_deadline) {
        break;
      }
      state->cv.wait_for(lock, std::chrono::milliseconds(50));
      if (!state->done && !state->cancel_requested) {
        lock.unlock();
        check_abort();
        lock.lock();
      }
    }

    if (state->cancel_requested) {
      message_out = state->abort_reason;
      return state->abort_status;
    }
    if (!state->goal_handle) {
      message_out = state->abort_reason.empty() ? "goal rejected" : state->abort_reason;
      return DockStatus::kAborted;
    }

    if (state->wrapped_result.result) {
      result_out = *state->wrapped_result.result;
      error_code_out = result_out.error_code;
    }

    if (state->wrapped_result.code == rclcpp_action::ResultCode::SUCCEEDED &&
        error_code_out == ActionT::Result::NONE) {
      return DockStatus::kSucceeded;
    }

    if (state->wrapped_result.result && !result_out.error_msg.empty()) {
      message_out = result_out.error_msg;
    }

    if (error_code_out == collision_code) {
      if (message_out.empty()) {
        message_out = "behavior blocked by collision check";
      }
      return DockStatus::kBlocked;
    }
    if (error_code_out == timeout_code) {
      if (message_out.empty()) {
        message_out = "behavior server timeout";
      }
      return DockStatus::kTimedOut;
    }
    if (error_code_out == tf_code) {
      if (message_out.empty()) {
        message_out = "behavior server TF error";
      }
      return DockStatus::kTfError;
    }
    if (state->wrapped_result.code == rclcpp_action::ResultCode::CANCELED) {
      if (message_out.empty()) {
        message_out = "downstream behavior canceled";
      }
      return DockStatus::kCanceled;
    }
    if (message_out.empty()) {
      message_out = "downstream behavior aborted";
    }
    return DockStatus::kAborted;
  }

  rclcpp::Node& node_;
  DockOptions options_;
  rclcpp::CallbackGroup::SharedPtr callback_group_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  typename rclcpp_action::Client<BackUpAction>::SharedPtr backup_client_;
  typename rclcpp_action::Client<DriveAction>::SharedPtr drive_client_;
  typename rclcpp_action::Client<SpinAction>::SharedPtr spin_client_;
};

}
