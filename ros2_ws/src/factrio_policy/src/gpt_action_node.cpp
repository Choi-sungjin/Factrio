// GPT action test node.
// RGB-D frame + instruction -> GPT (structured JSON) -> depth lookup / range check -> robot command.
// "Go to <object>": GPT picks the target pixel -> depth gives its 3D position -> the point is fixed in
// the odom frame and sent to the robot's approach controller (ApproachPoint action, closed loop on the
// robot, so Wi-Fi never touches /cmd_vel). While driving, only depth is used (obstacle watch). At the
// end the target is re-measured by projecting the stored point (depth, or odometry when too close)
// and GPT confirms once.
// Every step is printed to the terminal and appended to a CSV. dry_run=true never sends commands.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "factrio_interfaces/action/approach_point.hpp"
#include "factrio_interfaces/action/pick_object.hpp"
#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_policy/openai_client.hpp"

using namespace std::chrono_literals;
using json = nlohmann::json;
using factrio_interfaces::msg::RgbdFrame;
using ApproachPoint = factrio_interfaces::action::ApproachPoint;
using PickObject = factrio_interfaces::action::PickObject;

namespace factrio_policy
{

namespace
{
double secs_since(std::chrono::steady_clock::time_point t)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
double wrap_angle(double a)
{
  while (a > M_PI) {a -= 2 * M_PI;}
  while (a < -M_PI) {a += 2 * M_PI;}
  return a;
}
double deg(double rad) {return rad * 180.0 / M_PI;}
double rad(double d) {return d * M_PI / 180.0;}
}  // namespace

// Distance / bearing of the target measured from the depth image.
struct TargetMeasure
{
  bool pixel_valid{false};
  bool depth_valid{false};
  int u_px{0}, v_px{0};
  double z_m{0.0};        // depth along the optical axis
  double range_m{0.0};    // straight-line distance in the ground plane: hypot(x, z)
  double bearing_deg{0.0};  // + = target is to the LEFT of the camera axis
};

// Everything that happened in one loop step (one GPT call), for logs and CSV.
struct StepRecord
{
  int step{0};
  std::string action;
  double target_u{-1}, target_v{-1};
  TargetMeasure m;
  double cmd_turn_deg{0.0}, cmd_forward_m{0.0};
  double image_age_s{0.0}, request_s{0.0}, execute_s{0.0}, step_s{0.0};
  ChatTiming tm;
  std::string note;
};

class GptActionNode : public rclcpp::Node
{
public:
  GptActionNode()
  : Node("gpt_action_node")
  {
    frame_topic_ = declare_parameter<std::string>("frame_topic", "/rgbd/frame");
    instruction_topic_ = declare_parameter<std::string>("instruction_topic", "/gpt_action/instruction");
    cancel_topic_ = declare_parameter<std::string>("cancel_topic", "/gpt_action/cancel");
    cmd_vel_topic_ = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    cmd_vel_stamped_ = declare_parameter<bool>("cmd_vel_stamped", true);
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/odom");
    arm_topic_ = declare_parameter<std::string>("arm_topic", "/arm_controller/joint_trajectory");
    gripper_topic_ = declare_parameter<std::string>("gripper_topic", "/gripper_controller/joint_trajectory");
    gripper_joint_ = declare_parameter<std::string>("gripper_joint", "gripper_left_joint");

    dry_run_ = declare_parameter<bool>("dry_run", true);
    enable_base_ = declare_parameter<bool>("enable_base", true);
    enable_arm_ = declare_parameter<bool>("enable_arm", false);
    enable_gripper_ = declare_parameter<bool>("enable_gripper", false);

    max_distance_m_ = declare_parameter<double>("max_distance_m", 0.3);
    max_angle_deg_ = declare_parameter<double>("max_angle_deg", 90.0);
    linear_speed_ = declare_parameter<double>("linear_speed", 0.06);
    angular_speed_ = declare_parameter<double>("angular_speed", 0.4);
    max_image_age_s_ = declare_parameter<double>("max_image_age_s", 2.0);
    motion_timeout_s_ = declare_parameter<double>("motion_timeout_s", 15.0);

    // go-to loop
    max_steps_ = declare_parameter<int>("max_steps", 12);
    standoff_m_ = declare_parameter<double>("standoff_m", 0.10);
    standoff_min_m_ = declare_parameter<double>("standoff_min_m", 0.08);
    standoff_max_m_ = declare_parameter<double>("standoff_max_m", 1.0);
    arrive_tolerance_m_ = declare_parameter<double>("arrive_tolerance_m", 0.03);
    pick_arrive_tolerance_m_ = declare_parameter<double>("pick_arrive_tolerance_m", 0.01);
    camera_offset_m_ = declare_parameter<double>("camera_offset_m", 0.117);  // depth origin (camera_link) x
    confirm_with_gpt_ = declare_parameter<bool>("confirm_with_gpt", true);
    approach_action_ = declare_parameter<std::string>("approach_action", "/approach_point");
    obstacle_margin_m_ = declare_parameter<double>("obstacle_margin_m", 0.08);
    obstacle_min_px_ = declare_parameter<int>("obstacle_min_px", 30);
    obstacle_frames_ = declare_parameter<int>("obstacle_frames", 2);
    pick_action_ = declare_parameter<std::string>("pick_action", "/pick_object");
    grasp_x_m_ = declare_parameter<double>("grasp_x_m", 0.232);           // object axis x in base_link to pick
    grasp_below_top_m_ = declare_parameter<double>("grasp_below_top_m", 0.025);
    default_radius_m_ = declare_parameter<double>("default_radius_m", 0.033);
    floor_z_base_m_ = declare_parameter<double>("floor_z_base_m", -0.010);  // floor in base_link
    arrive_angle_deg_ = declare_parameter<double>("arrive_angle_deg", 8.0);
    turn_only_above_deg_ = declare_parameter<double>("turn_only_above_deg", 15.0);
    max_step_distance_m_ = declare_parameter<double>("max_step_distance_m", 0.4);
    search_angle_deg_ = declare_parameter<double>("search_angle_deg", 35.0);
    min_clearance_m_ = declare_parameter<double>("min_clearance_m", 0.25);
    depth_window_px_ = declare_parameter<int>("depth_window_px", 5);
    grid_cols_ = declare_parameter<int>("grid_cols", 6);
    grid_rows_ = declare_parameter<int>("grid_rows", 4);
    settle_s_ = declare_parameter<double>("settle_s", 0.4);
    camera_height_m_ = declare_parameter<double>("camera_height_m", 0.087);
    floor_margin_m_ = declare_parameter<double>("floor_margin_m", 0.03);
    corridor_fraction_ = declare_parameter<double>("corridor_fraction", 0.45);

    arm_joint_names_ = declare_parameter<std::vector<std::string>>(
      "arm_joint_names", {"joint1", "joint2", "joint3", "joint4"});
    arm_pose_names_ = declare_parameter<std::vector<std::string>>("arm_pose_names", {"home", "ready"});
    arm_pose_values_ = declare_parameter<std::vector<double>>(
      "arm_pose_values", {0.0, -1.0, 0.3, 0.7, 0.0, 0.0, 0.0, 0.0});
    arm_move_time_s_ = declare_parameter<double>("arm_move_time_s", 3.0);
    gripper_open_ = declare_parameter<double>("gripper_open", 0.019);
    gripper_close_ = declare_parameter<double>("gripper_close", -0.009);
    gripper_move_time_s_ = declare_parameter<double>("gripper_move_time_s", 1.5);

    save_dir_ = declare_parameter<std::string>("save_dir", "");
    timing_log_ = declare_parameter<std::string>("timing_log", "");
    long timeout_s = declare_parameter<int>("request_timeout_s", 30);

    std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) {
      const char * m = std::getenv("OPENAI_VLM_MODEL");
      model = m ? m : "";
    }
    const char * key = std::getenv("OPENAI_API_KEY");
    if (!key || std::string(key).empty() || model.empty()) {
      throw std::runtime_error(
              "OPENAI_API_KEY / OPENAI_VLM_MODEL not set. Fill .env and run scripts/gpt_action.sh");
    }
    std::string tier = declare_parameter<std::string>("service_tier", "");
    if (tier.empty()) {
      const char * t = std::getenv("OPENAI_SERVICE_TIER");
      tier = t ? t : "";
    }
    std::string transport = declare_parameter<std::string>("transport", "");
    if (transport.empty()) {
      const char * t = std::getenv("OPENAI_TRANSPORT");
      transport = (t && *t) ? t : "http";
    }
    client_ = std::make_unique<OpenAiClient>(key, model, timeout_s, tier, transport);
    if (transport == "websocket") {
      try {
        RCLCPP_INFO(get_logger(), " websocket    : connected in %.3f s (kept open)", client_->warmup());
      } catch (const std::exception & e) {
        RCLCPP_WARN(get_logger(), " websocket    : warmup failed (%s), will retry on request", e.what());
      }
    }

    if (arm_pose_values_.size() != arm_pose_names_.size() * arm_joint_names_.size()) {
      throw std::runtime_error("arm_pose_values size must be arm_pose_names x arm_joint_names");
    }

    frame_sub_ = create_subscription<RgbdFrame>(
      frame_topic_, rclcpp::QoS(1).best_effort(),
      [this](RgbdFrame::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_frame_ = msg;
        latest_frame_rx_ = std::chrono::steady_clock::now();
      });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        const auto & q = msg->pose.pose.orientation;
        std::lock_guard<std::mutex> lock(odom_mutex_);
        odom_x_ = msg->pose.pose.position.x;
        odom_y_ = msg->pose.pose.position.y;
        odom_yaw_ = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        odom_rx_ = std::chrono::steady_clock::now();
      });
    instruction_sub_ = create_subscription<std_msgs::msg::String>(
      instruction_topic_, 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {on_instruction(msg->data);});
    cancel_sub_ = create_subscription<std_msgs::msg::Empty>(
      cancel_topic_, 10, [this](std_msgs::msg::Empty::ConstSharedPtr) {
        cancel_ = true;
        RCLCPP_WARN(get_logger(), "[CANCEL] requested");
      });

    raw_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/raw", 10);
    if (cmd_vel_stamped_) {
      cmd_vel_stamped_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic_, 10);
    } else {
      cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
    }
    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(arm_topic_, 10);
    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(gripper_topic_, 10);
    approach_client_ = rclcpp_action::create_client<ApproachPoint>(this, approach_action_);
    pick_client_ = rclcpp_action::create_client<PickObject>(this, pick_action_);

    RCLCPP_INFO(get_logger(), "==================== gpt_action_node ====================");
    std::string api = client_->transport() == "websocket" ? "Responses API over WebSocket" :
      client_->service_tier().empty() ? "Chat Completions" : "Responses API over HTTP";
    if (!client_->service_tier().empty()) {api += ", service_tier=" + client_->service_tier();}
    RCLCPP_INFO(get_logger(), " model        : %s (%s)", client_->model().c_str(), api.c_str());
    RCLCPP_INFO(get_logger(), " frame        : %s (RGB-D)", frame_topic_.c_str());
    RCLCPP_INFO(get_logger(), " instruction  : %s (std_msgs/String)", instruction_topic_.c_str());
    RCLCPP_INFO(get_logger(), " cancel       : %s (std_msgs/Empty)", cancel_topic_.c_str());
    RCLCPP_INFO(
      get_logger(), " dry_run=%s  base=%s arm=%s gripper=%s",
      dry_run_ ? "true" : "false", enable_base_ ? "on" : "off",
      enable_arm_ ? "on" : "off", enable_gripper_ ? "on" : "off");
    RCLCPP_INFO(
      get_logger(), " go-to: standoff %.2f m, max %d steps, robot-side approach %s, GPT confirm %s",
      standoff_m_, max_steps_, approach_action_.c_str(), confirm_with_gpt_ ? "on" : "off");
    if (!timing_log_.empty()) {
      RCLCPP_INFO(get_logger(), " step log     : %s", timing_log_.c_str());
    }
    RCLCPP_INFO(get_logger(), "==========================================================");
  }

  ~GptActionNode() override
  {
    cancel_ = true;
    if (worker_.joinable()) {
      worker_.join();
    }
  }

private:
  // ------------------------------------------------------------------ instruction loop
  void on_instruction(const std::string & instruction)
  {
    if (busy_.exchange(true)) {
      RCLCPP_WARN(get_logger(), "busy with previous instruction, ignored: \"%s\"", instruction.c_str());
      return;
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    cancel_ = false;
    worker_ = std::thread([this, instruction]() {
        try {
          run(instruction);
        } catch (const std::exception & e) {
          RCLCPP_ERROR(get_logger(), "[ERROR] %s", e.what());
        }
        stop_base();
        busy_ = false;
      });
  }

  void run(const std::string & instruction)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string run_id = std::to_string(std::time(nullptr));
    history_.clear();
    has_target_ = false;
    run_standoff_ = standoff_m_;
    standoff_from_instruction_ = false;
    pick_requested_ = false;
    obj_radius_ = default_radius_m_;
    obj_top_base_ = -1.0;
    RCLCPP_INFO(get_logger(), " ");
    RCLCPP_INFO(get_logger(), "################ run %s ################", run_id.c_str());
    RCLCPP_INFO(get_logger(), "instruction: \"%s\"", instruction.c_str());

    std::string result = "max_steps";
    double last_range = -1.0;
    int step = 1;
    auto ready_after = std::chrono::steady_clock::now();
    for (; step <= max_steps_; ++step) {
      if (cancel_) {
        result = "cancelled";
        break;
      }
      StepRecord rec;
      rec.step = step;
      const std::string outcome = run_step(run_id, instruction, rec, ready_after);
      if (rec.m.depth_valid) {
        last_range = rec.m.range_m;
      }
      append_csv(run_id, instruction, rec);
      ready_after = std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(settle_s_));
      if (outcome != "continue") {
        result = outcome;
        break;
      }
      if (dry_run_) {
        result = "dry_run_single_step";
        break;
      }
    }
    if (pick_requested_ && result == "arrived" && !cancel_) {
      result = do_pick();
    }
    RCLCPP_INFO(get_logger(), "================ run %s summary ================", run_id.c_str());
    RCLCPP_INFO(get_logger(), " result      : %s", result.c_str());
    RCLCPP_INFO(
      get_logger(), " standoff    : %.3f m (%s)", run_standoff_,
      standoff_from_instruction_ ? "from instruction" : "default");
    RCLCPP_INFO(get_logger(), " steps       : %d", std::min(step, max_steps_));
    if (last_range >= 0) {
      RCLCPP_INFO(get_logger(), " last range  : %.3f m (standoff %.2f m)", last_range, run_standoff_);
    }
    RCLCPP_INFO(get_logger(), " total time  : %.2f s", secs_since(t0));
    RCLCPP_INFO(get_logger(), "=================================================");
  }

  // Returns "continue" or a final result.
  std::string run_step(
    const std::string & run_id, const std::string & instruction, StepRecord & rec,
    std::chrono::steady_clock::time_point ready_after)
  {
    const auto t_step = std::chrono::steady_clock::now();
    RCLCPP_INFO(get_logger(), "---------------- step %d/%d ----------------", rec.step, max_steps_);

    // 1. input: wait for a frame captured after the last motion
    RgbdFrame::ConstSharedPtr frame = wait_frame(ready_after);
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      rec.image_age_s = secs_since(latest_frame_rx_);
    }
    const std::string jpeg(frame->color.data.begin(), frame->color.data.end());
    const cv::Mat depth = decode_depth(*frame);
    const std::string grid = depth_grid_text(depth, frame->camera_info);
    RCLCPP_INFO(
      get_logger(), "[1/5 INPUT] color %zu B, depth %dx%d (%zu B), age %.3f s",
      frame->color.data.size(), depth.cols, depth.rows, frame->depth.data.size(), rec.image_age_s);
    RCLCPP_INFO(get_logger(), "[1/5 INPUT] obstacle depth grid (m, floor removed):\n%s", grid.c_str());

    // Verify a previously fixed target without GPT (depth, or odometry when too close for depth).
    std::string verify_note;
    if (has_target_) {
      const TargetMeasure v = project_target(frame->camera_info, depth);
      rec.m = v;
      const double expected = expected_distance();
      const bool close = v.depth_valid ? v.range_m <= run_standoff_ + arrive_tolerance() :
        (v.pixel_valid && expected <= run_standoff_ + arrive_tolerance());
      RCLCPP_INFO(
        get_logger(), "[VERIFY] stored target -> pixel (%d, %d) %s, depth %s %.3f m, odom %.3f m -> %s",
        v.u_px, v.v_px, v.pixel_valid ? "in view" : "OUT OF VIEW", v.depth_valid ? "ok" : "n/a",
        v.range_m, expected, close ? "AT STANDOFF" : "not there yet");
      if (close) {
        rec.action = "verify";
        rec.note = v.depth_valid ? "arrived (depth)" : "arrived (odom, closer than depth min range)";
        if (!confirm_with_gpt_) {
          rec.step_s = secs_since(t_step);
          return "arrived";
        }
        std::ostringstream vn;
        vn << std::fixed << std::setprecision(2) << "The robot reports it stopped "
           << (v.depth_valid ? v.range_m : expected)
           << " m in front of the target it chose. If the requested object is directly in front, "
           << "answer arrived with its center; otherwise answer goto_target or search.";
        verify_note = vn.str();
      }
    }

    // 2-3. GPT
    std::ostringstream user;
    user << "Instruction: " << instruction << "\n"
         << "Step " << rec.step << " of " << max_steps_ << ".\n"
         << "Obstacle depth grid in meters (floor removed; min per cell, rows top->bottom, "
         << "cols left->right, 0 = nothing / no data):\n"
         << grid;
    if (!verify_note.empty()) {
      user << verify_note << "\n";
    }
    if (!history_.empty()) {
      user << "Previous steps:\n";
      for (const auto & h : history_) {user << "- " << h << "\n";}
    }
    RCLCPP_INFO(get_logger(), "[2/5 GPT REQUEST] model=%s, waiting...", client_->model().c_str());
    const auto t_req = std::chrono::steady_clock::now();
    const ChatResult res = client_->chat_with_image(system_prompt(), user.str(), jpeg, schema());
    rec.request_s = secs_since(t_req);
    rec.tm = res.timing;
    RCLCPP_INFO(get_logger(), "[3/5 GPT RESPONSE] request %.3f s", rec.request_s);
    log_timing(rec.tm);
    const json out = json::parse(res.content);
    RCLCPP_INFO(get_logger(), "%s", out.dump(2).c_str());
    std_msgs::msg::String raw;
    raw.data = res.content;
    raw_pub_->publish(raw);
    save(run_id + "_" + std::to_string(rec.step), jpeg, frame->depth.data, instruction, res.content);

    rec.action = out.at("action");
    rec.target_u = out.at("target_u");
    rec.target_v = out.at("target_v");
    apply_requested_standoff(out.at("standoff_m").get<double>(), rec);

    // GPT confirmation at the standoff point
    if (!verify_note.empty()) {
      const TargetMeasure c = measure(rec.target_u, rec.target_v, frame->camera_info, depth);
      if ((rec.action == "arrived" || rec.action == "goto_target" || rec.action == "pick") &&
        c.pixel_valid &&
        std::abs(c.bearing_deg) <= turn_only_above_deg_)
      {
        rec.note = "arrived (verified + GPT confirmed)";
        RCLCPP_INFO(get_logger(), "[4/5 CHECK] ARRIVED: GPT confirms the target in front");
        rec.step_s = secs_since(t_step);
        return "arrived";
      }
      RCLCPP_WARN(get_logger(), "[4/5 CHECK] GPT does not confirm -> re-localize");
      has_target_ = false;
    }

    // 4-5. check + execute
    const auto t_exec = std::chrono::steady_clock::now();
    std::string outcome = decide_and_execute(out, frame->camera_info, depth, rec);
    rec.execute_s = secs_since(t_exec);
    rec.step_s = secs_since(t_step);

    RCLCPP_INFO(
      get_logger(), "[TIMING] image age %.3f | GPT %.3f (server %.3f, net %.3f) | exec %.3f | step %.3f s",
      rec.image_age_s, rec.request_s, rec.tm.server_s, rec.tm.network_s, rec.execute_s, rec.step_s);

    std::ostringstream h;
    h << "step " << rec.step << ": " << rec.action;
    if (rec.m.depth_valid) {
      h << ", target at " << std::fixed << std::setprecision(2) << rec.m.range_m << " m, bearing "
        << std::setprecision(0) << rec.m.bearing_deg << " deg";
    }
    if (std::abs(rec.cmd_turn_deg) > 0 || rec.cmd_forward_m > 0) {
      h << ", executed turn " << std::setprecision(0) << rec.cmd_turn_deg << " deg, forward "
        << std::setprecision(2) << rec.cmd_forward_m << " m";
    }
    if (!rec.note.empty()) {h << " (" << rec.note << ")";}
    history_.push_back(h.str());
    return outcome;
  }

  std::string decide_and_execute(
    const json & out, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    StepRecord & rec)
  {
    const std::string action = rec.action;

    if (action == "pick" && !pick_requested_) {
      pick_requested_ = true;
      RCLCPP_INFO(get_logger(), "[PICK] requested: approach to the grasp position, then pick");
    }
    if (action == "goto_target" || action == "arrived" || action == "pick") {
      rec.m = measure(rec.target_u, rec.target_v, info, depth);
      if (!rec.m.pixel_valid) {
        rec.note = "target pixel missing";
        RCLCPP_WARN(get_logger(), "[4/5 CHECK] REJECT %s: target pixel missing", action.c_str());
        return "continue";
      }
      RCLCPP_INFO(
        get_logger(), "[4/5 MEASURE] pixel (%d, %d) -> depth %s, range %.3f m, bearing %+.1f deg",
        rec.m.u_px, rec.m.v_px, rec.m.depth_valid ? "ok" : "MISSING", rec.m.range_m,
        rec.m.bearing_deg);

      // pick: size the object (and the stop distance) before deciding whether we are there
      if (pick_requested_ && rec.m.depth_valid && !has_target_ &&
        !update_pick_size(rec, info, depth))
      {
        return "pick_unmeasured";
      }

      const bool aligned = std::abs(rec.m.bearing_deg) <= arrive_angle_deg_;
      const bool close = rec.m.depth_valid && rec.m.range_m <= run_standoff_ + arrive_tolerance();
      if (close && aligned) {
        rec.note = "arrived (depth)";
        RCLCPP_INFO(get_logger(), "[4/5 CHECK] ARRIVED: within %.2f m and %.0f deg",
          run_standoff_ + arrive_tolerance(), arrive_angle_deg_);
        if (pick_requested_ && !has_target_) {store_target(rec.m, info);}  // already in front
        return "arrived";
      }
      if (action == "arrived" && close) {
        rec.note = "arrived (model + depth)";
        RCLCPP_INFO(get_logger(), "[4/5 CHECK] ARRIVED: model says arrived, depth agrees");
        if (pick_requested_ && !has_target_) {store_target(rec.m, info);}
        return "arrived";
      }
      if (action == "arrived") {
        RCLCPP_WARN(get_logger(), "[4/5 CHECK] model says arrived but depth disagrees -> keep going");
      }
      if (!enable_base_) {
        rec.note = "base disabled";
        RCLCPP_WARN(get_logger(), "[4/5 CHECK] REJECT: base disabled");
        return "rejected";
      }
      if (!rec.m.depth_valid) {
        // No depth at the target pixel: just face it and look again.
        rec.cmd_turn_deg = std::clamp(rec.m.bearing_deg, -max_angle_deg_, max_angle_deg_);
        rec.note = "no depth at target, turn only";
        RCLCPP_WARN(get_logger(), "[4/5 CHECK] no depth at target -> turn %+.1f deg only", rec.cmd_turn_deg);
        execute_base(rec.cmd_turn_deg, 0.0);
        return "continue";
      }
      return approach(rec, info, depth);
    }

    if (action == "search") {
      if (!enable_base_) {
        RCLCPP_WARN(get_logger(), "[4/5 CHECK] REJECT: base disabled");
        return "rejected";
      }
      const double a = out.at("angle_deg").get<double>();
      const double turn = (a < 0 ? -1.0 : 1.0) * search_angle_deg_;
      rec.cmd_turn_deg = turn;
      RCLCPP_INFO(get_logger(), "[4/5 CHECK] ACCEPT search: turn %+.1f deg", turn);
      execute_base(turn, 0.0);
      return "continue";
    }

    if (action == "not_found") {
      RCLCPP_WARN(get_logger(), "[4/5 CHECK] model gave up: target not found");
      return "not_found";
    }

    // single-shot actions
    const double distance = out.at("distance_m");
    const double angle = out.at("angle_deg");
    const std::string pose = out.at("arm_pose");
    const std::string gripper = out.at("gripper");
    std::vector<std::string> reasons;
    if (action == "move") {
      if (!enable_base_) {reasons.push_back("base disabled");}
      if (std::abs(distance) > max_distance_m_) {reasons.push_back("distance out of range");}
      if (std::abs(angle) > max_angle_deg_) {reasons.push_back("angle out of range");}
      if (distance > 0 && center_clearance(depth, info) > 0 &&
        center_clearance(depth, info) - distance < min_clearance_m_)
      {
        reasons.push_back("obstacle ahead (depth)");
      }
    } else if (action == "arm") {
      if (!enable_arm_) {reasons.push_back("arm disabled");}
      if (pose_index(pose) < 0) {reasons.push_back("unknown arm pose");}
    } else if (action == "gripper") {
      if (!enable_gripper_) {reasons.push_back("gripper disabled");}
      if (gripper != "open" && gripper != "close") {reasons.push_back("invalid gripper value");}
    }
    if (!reasons.empty()) {
      std::string joined;
      for (const auto & r : reasons) {joined += (joined.empty() ? "" : "; ") + r;}
      rec.note = joined;
      RCLCPP_WARN(get_logger(), "[4/5 CHECK] REJECT %s (%s)", action.c_str(), joined.c_str());
      return "rejected";
    }
    RCLCPP_INFO(get_logger(), "[4/5 CHECK] ACCEPT %s", action.c_str());
    if (action == "move") {
      rec.cmd_turn_deg = angle;
      rec.cmd_forward_m = distance;
      execute_base(angle, distance);
      return "done";
    }
    if (action == "arm") {
      execute_arm(pose);
      return "done";
    }
    if (action == "gripper") {
      execute_gripper(gripper == "open");
      return "done";
    }
    RCLCPP_INFO(get_logger(), "[5/5 EXECUTE] stop");
    return "stopped";
  }

  // ------------------------------------------------------------------ approach (robot side)
  // Fix the measured target in the odom frame and let the robot drive to it. Only depth is used
  // while driving (obstacle watch); GPT is not called until the robot stops.
  std::string approach(StepRecord & rec, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth)
  {
    // the first measurement of a pick was taken before the arrival check; re-measure on later steps
    if (pick_requested_ && has_target_ && !update_pick_size(rec, info, depth)) {
      return "pick_unmeasured";
    }
    store_target(rec.m, info);

    const double clearance = center_clearance(depth, info);
    if (std::abs(rec.m.bearing_deg) <= turn_only_above_deg_ && clearance > 0 &&
      clearance < rec.m.range_m - obstacle_margin_m_ && clearance < rec.m.range_m - run_standoff_)
    {
      rec.note = "blocked: obstacle between robot and target";
      RCLCPP_WARN(
        get_logger(), "[4/5 CHECK] BLOCKED: obstacle at %.2f m before the target at %.2f m", clearance,
        rec.m.range_m);
      return "blocked";
    }
    rec.cmd_turn_deg = rec.m.bearing_deg;
    rec.cmd_forward_m = std::max(0.0, rec.m.range_m - run_standoff_);
    RCLCPP_INFO(
      get_logger(), "[4/5 CHECK] ACCEPT approach: target fixed at odom (%.3f, %.3f), %.3f m away, "
      "stop at %.2f m", target_x_, target_y_, rec.m.range_m, run_standoff_);
    if (dry_run_) {
      RCLCPP_INFO(get_logger(), "[5/5 EXECUTE] dry_run -> would approach to %.2f m", run_standoff_);
      return "dry_run";
    }
    if (!approach_client_->wait_for_action_server(2s)) {
      throw std::runtime_error(approach_action_ + " not available (approach_controller_node on robot?)");
    }

    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = target_x_;
    goal.target.point.y = target_y_;
    goal.standoff_m = run_standoff_;
    goal.camera_offset_m = camera_offset_m_;
    auto gh_future = approach_client_->async_send_goal(goal);
    if (gh_future.wait_for(3s) != std::future_status::ready || !gh_future.get()) {
      throw std::runtime_error("approach goal rejected or not acknowledged");
    }
    auto gh = gh_future.get();
    auto result_future = approach_client_->async_get_result(gh);
    RCLCPP_INFO(get_logger(), "[5/5 EXECUTE] approaching on robot (depth-only obstacle watch)...");

    const auto t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_check{};
    std::string stop_reason;
    int obstacle_streak = 0;
    while (result_future.wait_for(100ms) != std::future_status::ready) {
      if (cancel_) {
        stop_reason = "cancelled";
      } else {
        RgbdFrame::ConstSharedPtr f;
        std::chrono::steady_clock::time_point rx;
        {
          std::lock_guard<std::mutex> lock(frame_mutex_);
          f = latest_frame_;
          rx = latest_frame_rx_;
        }
        if (f && rx > last_check) {
          last_check = rx;
          int n_px = 0;
          const cv::Mat d = decode_depth(*f);
          const double c = center_clearance(d, f->camera_info, &n_px);
          const double expected = expected_distance();
          if (c > 0 && c < expected - obstacle_margin_m_ && c < min_clearance_m_) {
            ++obstacle_streak;
            RCLCPP_WARN(
              get_logger(), "[WATCH] obstacle %.3f m (%d px in corridor), target expected %.3f m, "
              "streak %d/%d", c, n_px, expected, obstacle_streak, obstacle_frames_);
            if (obstacle_streak >= obstacle_frames_) {
              stop_reason = "obstacle at " + std::to_string(c).substr(0, 4) + " m";
              const std::string id = "watch_" + std::to_string(std::time(nullptr));
              const std::string jpg(f->color.data.begin(), f->color.data.end());
              save(id, jpg, f->depth.data, "obstacle watch", "{\"clearance_m\": " +
                std::to_string(c) + ", \"expected_m\": " + std::to_string(expected) + "}");
            }
          } else {
            obstacle_streak = 0;
          }
        }
      }
      if (!stop_reason.empty()) {
        RCLCPP_WARN(get_logger(), "[5/5 EXECUTE] cancel approach: %s", stop_reason.c_str());
        approach_client_->async_cancel_goal(gh);
        result_future.wait_for(3s);
        break;
      }
      if (secs_since(t0) > motion_timeout_s_ * 3) {
        approach_client_->async_cancel_goal(gh);
        stop_reason = "timeout";
        break;
      }
    }
    stop_base();
    if (!stop_reason.empty()) {
      rec.note = "approach stopped: " + stop_reason;
      return stop_reason == "cancelled" ? "cancelled" : "blocked";
    }
    const auto wrapped = result_future.get();
    const auto & r = wrapped.result;
    RCLCPP_INFO(
      get_logger(), "[5/5 EXECUTE] robot: %s, %s, camera->target %.3f m (odom), %.2f s",
      r->success ? "SUCCEEDED" : "FAILED", r->message.c_str(), r->final_distance_m, r->elapsed_s);
    if (!r->success) {
      rec.note = "approach failed: " + r->message;
      return "blocked";
    }
    return "continue";
  }

  // Stop distance asked for in the instruction ("20cm 앞까지"), parsed by GPT; -1 = not specified.
  void apply_requested_standoff(double requested, StepRecord & rec)
  {
    if (requested <= 0 || standoff_from_instruction_) {
      return;
    }
    const double clamped = std::clamp(requested, standoff_min_m_, standoff_max_m_);
    run_standoff_ = clamped;
    standoff_from_instruction_ = true;
    rec.note += (rec.note.empty() ? "" : "; ") + std::string("standoff from instruction");
    if (clamped != requested) {
      RCLCPP_WARN(
        get_logger(), "[STANDOFF] instruction asks %.3f m -> clamped to %.3f m [%.2f, %.2f]",
        requested, clamped, standoff_min_m_, standoff_max_m_);
    } else {
      RCLCPP_INFO(get_logger(), "[STANDOFF] from instruction: %.3f m", clamped);
    }
  }

  // A pick needs the object inside the arm's reachable band, so it stops tighter than a plain go-to.
  double arrive_tolerance() const
  {
    return pick_requested_ ? pick_arrive_tolerance_m_ : arrive_tolerance_m_;
  }

  // Fix the measured target point (object surface) in the odom frame.
  void store_target(const TargetMeasure & m, const sensor_msgs::msg::CameraInfo & info)
  {
    double ox, oy, oyaw;
    if (!odom_fresh(ox, oy, oyaw)) {
      throw std::runtime_error("odometry is stale; cannot fix the target in the odom frame");
    }
    const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
    const double x_cam = (m.u_px - cx) * m.z_m / fx;
    const double fwd = camera_offset_m_ + m.z_m;
    const double left = -x_cam;
    target_x_ = ox + std::cos(oyaw) * fwd - std::sin(oyaw) * left;
    target_y_ = oy + std::sin(oyaw) * fwd + std::cos(oyaw) * left;
    target_y_cam_ = (m.v_px - cy) * m.z_m / fy;
    has_target_ = true;
  }

  // Measure the object to pick and set the stop distance so its axis lands at grasp_x_m.
  // False = hold the pick (the pixel is not on a floor-standing object).
  bool update_pick_size(StepRecord & rec, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth)
  {
    if (!measure_object_size(rec.m, info, depth)) {
      rec.note = "pick held: target pixel is not on a floor-standing object";
      RCLCPP_WARN(get_logger(), "[4/5 CHECK] HOLD pick: object size not measurable at the target pixel");
      return false;
    }
    run_standoff_ = std::max(standoff_min_m_, grasp_x_m_ - camera_offset_m_ - obj_radius_);
    RCLCPP_INFO(
      get_logger(), "[PICK] object radius %.3f m, top %.3f m (base_link) -> approach standoff %.3f m",
      obj_radius_, obj_top_base_, run_standoff_);
    return true;
  }

  // Object width (-> radius) and top height from the depth image at the target pixel.
  // The object is the depth-connected region around the pixel (neighbours within 12 mm, floor
  // pixels excluded), so the scan cannot run into a different surface at a similar range. Each
  // pixel gets its own 3D height; top = highest pixel. Returns false when the region is not standing
  // on the floor (its lowest point is well above the floor and not cut off by the image bottom):
  // the pixel is not on a pickable object.
  bool measure_object_size(
    const TargetMeasure & m, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth)
  {
    if (!m.depth_valid) {return true;}
    constexpr int step_mm = 12;             // max depth jump between neighbouring object pixels
    constexpr int span_mm = 100;            // max depth spread from the target (object size bound)
    constexpr double floor_h = 0.015;       // pixels lower than this above the floor are floor
    constexpr double stands_h = 0.03;       // the region must come down to this height
    const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
    const int z_mm = static_cast<int>(m.z_m * 1000);
    auto height = [&](int y, int d) {return camera_height_m_ - (y - cy) * (d / 1000.0) / fy;};
    auto usable = [&](int x, int y, int & d) {
        d = depth.at<uint16_t>(y, x);
        return d > 0 && std::abs(d - z_mm) < span_mm && height(y, d) > floor_h;
      };

    // seeds: pixels in the measurement window at the measured depth
    cv::Mat seen(depth.size(), CV_8U, cv::Scalar(0));
    std::vector<cv::Point> stack;
    const int w = depth_window_px_;
    for (int y = std::max(0, m.v_px - w); y <= std::min(depth.rows - 1, m.v_px + w); ++y) {
      for (int x = std::max(0, m.u_px - w); x <= std::min(depth.cols - 1, m.u_px + w); ++x) {
        int d;
        if (usable(x, y, d) && std::abs(d - z_mm) < step_mm) {
          seen.at<uint8_t>(y, x) = 1;
          stack.emplace_back(x, y);
        }
      }
    }
    if (stack.empty()) {
      RCLCPP_WARN(get_logger(), "[PICK] depth size: no object pixels at the target (floor only?)");
      return false;
    }

    double x_min = 1e9, x_max = -1e9, h_min = 1e9, h_max = -1e9;
    int top_row = depth.rows, bottom_row = -1;
    size_t n = 0;
    while (!stack.empty()) {
      const cv::Point p = stack.back();
      stack.pop_back();
      const int d = depth.at<uint16_t>(p.y, p.x);
      const double xm = (p.x - cx) * (d / 1000.0) / fx, h = height(p.y, d);
      x_min = std::min(x_min, xm);
      x_max = std::max(x_max, xm);
      h_min = std::min(h_min, h);
      h_max = std::max(h_max, h);
      top_row = std::min(top_row, p.y);
      bottom_row = std::max(bottom_row, p.y);
      ++n;
      const cv::Point nb[4] = {{p.x - 1, p.y}, {p.x + 1, p.y}, {p.x, p.y - 1}, {p.x, p.y + 1}};
      for (const auto & q : nb) {
        if (q.x < 0 || q.y < 0 || q.x >= depth.cols || q.y >= depth.rows || seen.at<uint8_t>(q.y, q.x)) {
          continue;
        }
        int dq;
        if (usable(q.x, q.y, dq) && std::abs(dq - d) < step_mm) {
          seen.at<uint8_t>(q.y, q.x) = 1;
          stack.push_back(q);
        }
      }
    }

    const double width = x_max - x_min;
    const bool cut_bottom = bottom_row >= depth.rows - 2;
    RCLCPP_INFO(
      get_logger(), "[PICK] depth size: %zu px, width %.3f m, height %.3f..%.3f m above floor "
      "(rows %d..%d%s)", n, width, h_min, h_max, top_row, bottom_row, cut_bottom ? ", bottom cut off" : "");
    if (h_min > stands_h && !cut_bottom) {
      RCLCPP_WARN(
        get_logger(), "[PICK] region at the target does not reach the floor (lowest %.3f m): "
        "pixel is not on a floor-standing object", h_min);
      return false;
    }
    obj_radius_ = std::clamp(width / 2.0, 0.015, 0.045);
    obj_top_base_ = h_max + floor_z_base_m_;  // floor is at floor_z in base_link
    if (top_row <= 1) {
      RCLCPP_WARN(get_logger(), "[PICK] object top is cut off by the image: height is a lower bound");
    }
    return true;
  }

  // Ask pick_node (MoveIt) to pick the stored target. Plans only unless the arm is enabled.
  std::string do_pick()
  {
    if (!has_target_) {
      RCLCPP_ERROR(get_logger(), "[PICK] no measured target stored in this run -> pick blocked");
      return "pick_no_target";
    }
    double ox, oy, oyaw;
    odom_fresh(ox, oy, oyaw);
    const double dx = target_x_ - ox, dy = target_y_ - oy;
    const double bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;  // stored surface point, base_link
    const double by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
    // object axis = surface point pushed one radius further along the camera ray
    const double rx = bx - camera_offset_m_, ry = by, rn = std::hypot(rx, ry);
    const double ax = bx + obj_radius_ * rx / rn, ay = by + obj_radius_ * ry / rn;
    const double top = obj_top_base_ > 0 ? obj_top_base_ : 0.10;
    const double gz = top - grasp_below_top_m_;
    const bool execute = enable_arm_ && !dry_run_;
    RCLCPP_INFO(
      get_logger(), "[PICK] object axis (%.3f, %.3f) base_link, grasp z %.3f, radius %.3f, top %.3f -> %s",
      ax, ay, gz, obj_radius_, top, execute ? "EXECUTE" : "plan only (enable_arm:=true to move)");
    if (!pick_client_->wait_for_action_server(3s)) {
      RCLCPP_ERROR(get_logger(), "[PICK] %s not available (scripts/moveit.sh + scripts/pick.sh)", pick_action_.c_str());
      return "pick_unavailable";
    }
    PickObject::Goal goal;
    goal.target.header.frame_id = "base_link";
    goal.target.point.x = ax;
    goal.target.point.y = ay;
    goal.target.point.z = gz;
    goal.object_radius_m = obj_radius_;
    goal.object_top_m = top;
    goal.execute = execute;
    auto gh_future = pick_client_->async_send_goal(goal);
    if (gh_future.wait_for(5s) != std::future_status::ready || !gh_future.get()) {
      RCLCPP_ERROR(get_logger(), "[PICK] goal rejected");
      return "pick_rejected";
    }
    auto result_future = pick_client_->async_get_result(gh_future.get());
    while (result_future.wait_for(200ms) != std::future_status::ready) {
      if (cancel_) {
        pick_client_->async_cancel_goal(gh_future.get());
        return "cancelled";
      }
    }
    const auto r = result_future.get().result;
    RCLCPP_INFO(
      get_logger(), "[PICK] %s: %s | pitch %.0f deg | holding %s (gripper %.4f m) | %.1f s",
      r->success ? "OK" : "FAILED", r->message.c_str(), r->pitch_deg, r->holding ? "YES" : "no",
      r->gripper_position_m, r->elapsed_s);
    if (!r->success) {return r->message.rfind("missed", 0) == 0 ? "pick_missed" : "pick_failed";}
    if (!execute) {return "pick_planned";}
    return r->holding ? "picked" : "pick_missed";
  }

  // Camera -> stored target distance predicted from odometry (ground plane).
  double expected_distance()
  {
    double ox, oy, oyaw;
    odom_fresh(ox, oy, oyaw);
    const double dx = target_x_ - ox, dy = target_y_ - oy;
    const double bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
    const double by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
    return std::hypot(bx - camera_offset_m_, by);
  }

  // Project the stored target into the current image and measure depth there.
  TargetMeasure project_target(const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth)
  {
    double ox, oy, oyaw;
    odom_fresh(ox, oy, oyaw);
    const double dx = target_x_ - ox, dy = target_y_ - oy;
    const double bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
    const double by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
    const double z = bx - camera_offset_m_;
    TargetMeasure m;
    m.range_m = std::hypot(z, by);
    if (z <= 0.01) {
      return m;
    }
    const double u = info.k[2] + info.k[0] * (-by) / z;
    const double v = info.k[5] + info.k[4] * target_y_cam_ / z;
    m = measure(u / depth.cols, std::clamp(v / depth.rows, 0.0, 1.0), info, depth);
    if (!m.depth_valid) {
      m.range_m = std::hypot(z, by);
    }
    return m;
  }

  static cv::Mat decode_depth(const RgbdFrame & frame)
  {
    cv::Mat depth = cv::imdecode(
      cv::Mat(1, static_cast<int>(frame.depth.data.size()), CV_8UC1,
      const_cast<uint8_t *>(frame.depth.data.data())), cv::IMREAD_UNCHANGED);
    if (depth.empty() || depth.type() != CV_16UC1) {
      throw std::runtime_error("could not decode 16-bit depth png");
    }
    return depth;
  }

  // ------------------------------------------------------------------ perception helpers
  RgbdFrame::ConstSharedPtr wait_frame(std::chrono::steady_clock::time_point after)
  {
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (latest_frame_ && latest_frame_rx_ >= after) {
          return latest_frame_;
        }
      }
      std::this_thread::sleep_for(20ms);
    }
    std::lock_guard<std::mutex> lock(frame_mutex_);
    if (!latest_frame_) {
      throw std::runtime_error("no RGB-D frame on " + frame_topic_ + " (is rgbd_relay_node running?)");
    }
    if (secs_since(latest_frame_rx_) > max_image_age_s_) {
      throw std::runtime_error("RGB-D frame is too old");
    }
    return latest_frame_;
  }

  TargetMeasure measure(
    double u_norm, double v_norm, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth) const
  {
    TargetMeasure m;
    if (u_norm < 0 || u_norm > 1 || v_norm < 0 || v_norm > 1) {
      return m;
    }
    m.pixel_valid = true;
    m.u_px = std::clamp(static_cast<int>(u_norm * depth.cols), 0, depth.cols - 1);
    m.v_px = std::clamp(static_cast<int>(v_norm * depth.rows), 0, depth.rows - 1);

    const double fx = info.k[0], cx = info.k[2];
    m.bearing_deg = -deg(std::atan2(m.u_px - cx, fx));

    std::vector<uint16_t> vals;
    const int w = depth_window_px_;
    for (int y = std::max(0, m.v_px - w); y <= std::min(depth.rows - 1, m.v_px + w); ++y) {
      for (int x = std::max(0, m.u_px - w); x <= std::min(depth.cols - 1, m.u_px + w); ++x) {
        const uint16_t d = depth.at<uint16_t>(y, x);
        if (d > 0) {vals.push_back(d);}
      }
    }
    if (vals.size() < 5) {
      return m;
    }
    std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
    m.z_m = vals[vals.size() / 2] / 1000.0;
    const double x_m = (m.u_px - cx) * m.z_m / fx;
    m.range_m = std::hypot(x_m, m.z_m);
    m.depth_valid = true;
    return m;
  }

  // True if the depth pixel is something standing up from the floor (not the floor itself).
  bool is_obstacle(int v, uint16_t d_mm, const sensor_msgs::msg::CameraInfo & info) const
  {
    if (d_mm < 100) {return false;}
    const double z = d_mm / 1000.0;
    const double below_camera = (v - info.k[5]) * z / info.k[4];  // +down, meters
    return below_camera < camera_height_m_ - floor_margin_m_;
  }

  // Min obstacle depth per grid cell (floor removed), as text for the prompt and the log.
  std::string depth_grid_text(const cv::Mat & depth, const sensor_msgs::msg::CameraInfo & info) const
  {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    for (int r = 0; r < grid_rows_; ++r) {
      for (int c = 0; c < grid_cols_; ++c) {
        const int x0 = c * depth.cols / grid_cols_, x1 = (c + 1) * depth.cols / grid_cols_;
        const int y0 = r * depth.rows / grid_rows_, y1 = (r + 1) * depth.rows / grid_rows_;
        uint16_t best = 0;
        for (int y = y0; y < y1; y += 2) {
          for (int x = x0; x < x1; x += 2) {
            const uint16_t d = depth.at<uint16_t>(y, x);
            if (is_obstacle(y, d, info) && (best == 0 || d < best)) {best = d;}
          }
        }
        ss << (c ? " " : "  ") << std::setw(5) << best / 1000.0;
      }
      ss << "\n";
    }
    return ss.str();
  }

  // Nearest obstacle (floor removed) in the central corridor the robot drives into. 0 = free.
  // Robust to stray depth pixels (motion blur, flying pixels at edges): the clearance is the distance
  // at which at least `obstacle_min_px` sampled pixels are obstacles.
  double center_clearance(
    const cv::Mat & depth, const sensor_msgs::msg::CameraInfo & info, int * count_out = nullptr) const
  {
    const int x0 = static_cast<int>(depth.cols * (0.5 - corridor_fraction_ / 2));
    const int x1 = static_cast<int>(depth.cols * (0.5 + corridor_fraction_ / 2));
    std::vector<uint16_t> vals;
    for (int y = 0; y < depth.rows; y += 2) {
      for (int x = x0; x < x1; x += 2) {
        const uint16_t d = depth.at<uint16_t>(y, x);
        if (is_obstacle(y, d, info)) {vals.push_back(d);}
      }
    }
    if (count_out) {*count_out = static_cast<int>(vals.size());}
    if (static_cast<int>(vals.size()) < obstacle_min_px_) {
      return 0.0;
    }
    std::nth_element(vals.begin(), vals.begin() + (obstacle_min_px_ - 1), vals.end());
    return vals[obstacle_min_px_ - 1] / 1000.0;
  }

  // ------------------------------------------------------------------ GPT
  json schema() const
  {
    json poses = arm_pose_names_;
    poses.push_back("none");
    return {
      {"type", "object"},
      {"properties", {
          {"observation", {{"type", "string"}, {"description", "what is visible in the image"}}},
          {"reasoning", {{"type", "string"}, {"description", "why this action"}}},
          {"action", {{"type", "string"}, {"enum", {"goto_target", "pick", "arrived", "search", "not_found",
                "move", "arm", "gripper", "stop"}}}},
          {"target_name", {{"type", "string"}, {"description", "object to approach, empty if none"}}},
          {"target_u", {{"type", "number"},
            {"description", "target center x in the image, 0=left 1=right, -1 if not visible"}}},
          {"target_v", {{"type", "number"},
            {"description", "target center y in the image, 0=top 1=bottom, -1 if not visible"}}},
          {"standoff_m", {{"type", "number"},
            {"description", "stop distance from the target asked in the instruction, in meters "
              "(e.g. '20cm 앞' -> 0.2); -1 if the instruction gives no distance"}}},
          {"distance_m", {{"type", "number"}, {"description", "move: forward(+)/backward(-) meters"}}},
          {"angle_deg", {{"type", "number"},
            {"description", "move: turn left(+)/right(-) degrees; search: direction sign"}}},
          {"arm_pose", {{"type", "string"}, {"enum", poses}}},
          {"gripper", {{"type", "string"}, {"enum", {"open", "close", "none"}}}}
        }},
      {"required", {"observation", "reasoning", "action", "target_name", "target_u", "target_v",
          "standoff_m", "distance_m", "angle_deg", "arm_pose", "gripper"}},
      {"additionalProperties", false}
    };
  }

  std::string system_prompt() const
  {
    std::ostringstream ss;
    ss << "You control a TurtleBot3 Waffle Pi mobile robot with a 4-DOF arm. You get the front RGB "
       << "camera image and a coarse depth grid in meters. Choose exactly ONE action per step.\n"
       << "Approaching an object (e.g. 'go in front of the can'):\n"
       << "- goto_target: the object is visible. Set target_u/target_v to the center of the object "
       << "(normalized 0..1). The robot measures distance with depth and moves itself; do not "
       << "estimate distance.\n"
       << "- standoff_m: if the instruction says how close to stop (e.g. '20cm 앞까지', 'half a "
       << "meter away'), give that distance in meters; otherwise -1. The robot stops there.\n"
       << "- arrived: the object is directly in front at the requested distance (default "
       << standoff_m_ << " m). "
       << "Still give target_u/target_v.\n"
       << "- pick: the instruction asks to pick up / grab the object (e.g. '캔 집어'). Give "
       << "target_u/target_v of the object; the robot drives to it and grasps it with the arm.\n"
       << "- search: the object is not visible; the robot turns in place (angle_deg sign: + left, "
       << "- right) and looks again.\n"
       << "- not_found: you searched all around (see previous steps) and it is not there.\n"
       << "If several objects match and the instruction does not say which, use stop.\n"
       << "Other instructions:\n"
       << "- move: turn angle_deg then drive distance_m (|distance_m| <= " << max_distance_m_
       << ", |angle_deg| <= " << max_angle_deg_ << ").\n"
       << "- arm: go to arm_pose. gripper: open or close.\n"
       << "- stop: unclear, unsafe, or ambiguous.\n"
       << "Use -1 for target_u/target_v when no target, 0 or \"none\" for other unused fields. "
       << "Answer in the given JSON schema only.";
    return ss.str();
  }

  // ------------------------------------------------------------------ motion
  void publish_twist(double linear, double angular)
  {
    if (cmd_vel_stamped_) {
      geometry_msgs::msg::TwistStamped msg;
      msg.header.stamp = now();
      msg.twist.linear.x = linear;
      msg.twist.angular.z = angular;
      cmd_vel_stamped_pub_->publish(msg);
    } else {
      geometry_msgs::msg::Twist msg;
      msg.linear.x = linear;
      msg.angular.z = angular;
      cmd_vel_pub_->publish(msg);
    }
  }

  void stop_base()
  {
    for (int i = 0; i < 3; ++i) {
      publish_twist(0.0, 0.0);
      std::this_thread::sleep_for(50ms);
    }
  }

  bool odom_fresh(double & x, double & y, double & yaw)
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    x = odom_x_;
    y = odom_y_;
    yaw = odom_yaw_;
    return odom_rx_.time_since_epoch().count() > 0 && secs_since(odom_rx_) < 0.5;
  }

  void execute_base(double turn_deg, double forward_m)
  {
    if (dry_run_) {
      RCLCPP_INFO(
        get_logger(), "[5/5 EXECUTE] dry_run -> would turn %+.1f deg, drive %.3f m", turn_deg,
        forward_m);
      return;
    }
    if (std::abs(turn_deg) >= 1.0) {rotate(rad(turn_deg));}
    if (std::abs(forward_m) >= 0.01 && !cancel_) {drive(forward_m);}
    stop_base();
  }

  // Closed loop on odometry; falls back to timing if odometry is stale.
  void rotate(double angle)
  {
    double x, y, yaw0;
    const bool use_odom = odom_fresh(x, y, yaw0);
    const double dir = angle > 0 ? 1.0 : -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    const double t_open = std::abs(angle) / angular_speed_;
    double turned = 0.0;
    while (rclcpp::ok() && !cancel_ && secs_since(t0) < motion_timeout_s_) {
      if (use_odom) {
        double yaw;
        odom_fresh(x, y, yaw);
        turned = std::abs(wrap_angle(yaw - yaw0));
        if (turned >= std::abs(angle) - rad(1.0)) {break;}
      } else if (secs_since(t0) >= t_open) {
        break;
      }
      const double remaining = std::abs(angle) - turned;
      const double speed = use_odom ? std::clamp(remaining * 1.5, 0.15, angular_speed_) : angular_speed_;
      publish_twist(0.0, dir * speed);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    RCLCPP_INFO(
      get_logger(), "[5/5 EXECUTE] %s turn %+.1f deg -> %s %.1f deg in %.2f s", cmd_vel_topic_.c_str(),
      deg(angle), use_odom ? "odom" : "timed", use_odom ? dir * deg(turned) : deg(angle), secs_since(t0));
  }

  void drive(double distance)
  {
    double x0, y0, yaw;
    const bool use_odom = odom_fresh(x0, y0, yaw);
    const double dir = distance > 0 ? 1.0 : -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    const double t_open = std::abs(distance) / linear_speed_;
    double moved = 0.0;
    while (rclcpp::ok() && !cancel_ && secs_since(t0) < motion_timeout_s_) {
      if (use_odom) {
        double x, y;
        odom_fresh(x, y, yaw);
        moved = std::hypot(x - x0, y - y0);
        if (moved >= std::abs(distance) - 0.005) {break;}
      } else if (secs_since(t0) >= t_open) {
        break;
      }
      publish_twist(dir * linear_speed_, 0.0);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    RCLCPP_INFO(
      get_logger(), "[5/5 EXECUTE] %s drive %.3f m -> %s %.3f m in %.2f s", cmd_vel_topic_.c_str(),
      distance, use_odom ? "odom" : "timed", use_odom ? dir * moved : distance, secs_since(t0));
  }

  int pose_index(const std::string & name) const
  {
    for (size_t i = 0; i < arm_pose_names_.size(); ++i) {
      if (arm_pose_names_[i] == name) {return static_cast<int>(i);}
    }
    return -1;
  }

  void execute_arm(const std::string & pose)
  {
    const size_t n = arm_joint_names_.size();
    const size_t idx = static_cast<size_t>(pose_index(pose));
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = arm_joint_names_;
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions.assign(
      arm_pose_values_.begin() + static_cast<long>(idx * n),
      arm_pose_values_.begin() + static_cast<long>((idx + 1) * n));
    point.time_from_start = rclcpp::Duration::from_seconds(arm_move_time_s_);
    traj.points.push_back(point);
    if (dry_run_) {
      RCLCPP_INFO(get_logger(), "[5/5 EXECUTE] dry_run -> would move arm to %s", pose.c_str());
      return;
    }
    arm_pub_->publish(traj);
    RCLCPP_INFO(
      get_logger(), "[5/5 EXECUTE] %s pose=%s in %.1f s", arm_topic_.c_str(), pose.c_str(),
      arm_move_time_s_);
    std::this_thread::sleep_for(std::chrono::duration<double>(arm_move_time_s_));
  }

  void execute_gripper(bool open)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = {gripper_joint_};
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {open ? gripper_open_ : gripper_close_};
    point.time_from_start = rclcpp::Duration::from_seconds(gripper_move_time_s_);
    traj.points.push_back(point);
    if (dry_run_) {
      RCLCPP_INFO(get_logger(), "[5/5 EXECUTE] dry_run -> would %s gripper", open ? "open" : "close");
      return;
    }
    gripper_pub_->publish(traj);
    RCLCPP_INFO(
      get_logger(), "[5/5 EXECUTE] %s %s=%.3f m (%s)", gripper_topic_.c_str(),
      gripper_joint_.c_str(), point.positions[0], open ? "open" : "close");
    std::this_thread::sleep_for(std::chrono::duration<double>(gripper_move_time_s_));
  }

  // ------------------------------------------------------------------ logging
  void log_timing(const ChatTiming & tm)
  {
    if (tm.transport == "websocket") {
      RCLCPP_INFO(
        get_logger(),
        "[3/5 GPT RESPONSE] websocket %s | handshake %.3f | first event %.3f | completed %.3f s",
        tm.reused_connection ? "reused" : "NEW", tm.connect_s, tm.ttfb_s, tm.total_s);
    } else {
      RCLCPP_INFO(
        get_logger(), "[3/5 GPT RESPONSE] inference(server) %.3f s | network+queue %.3f s",
        tm.server_s, tm.network_s);
      RCLCPP_INFO(
        get_logger(),
        "[3/5 GPT RESPONSE]   build %.3f | dns %.3f | connect %.3f | tls %.3f | ttfb %.3f | total %.3f s",
        tm.build_s, tm.dns_s, tm.connect_s, tm.tls_s, tm.ttfb_s, tm.total_s);
    }
    RCLCPP_INFO(
      get_logger(), "[3/5 GPT RESPONSE]   up %ld B | down %ld B | tokens in %d / out %d | tier %s | req %s",
      tm.upload_bytes, tm.download_bytes, tm.prompt_tokens, tm.completion_tokens,
      tm.service_tier.empty() ? "-" : tm.service_tier.c_str(), tm.request_id.c_str());
  }

  static std::string csv_escape(const std::string & v)
  {
    std::string out = "\"";
    for (char c : v) {
      if (c == '"') {out += '"';}
      out += c;
    }
    return out + "\"";
  }

  void append_csv(const std::string & run_id, const std::string & instruction, const StepRecord & r)
  {
    if (timing_log_.empty()) {return;}
    const std::string header =
      "run_id,step,model,instruction,dry_run,action,target_u,target_v,depth_valid,range_m,"
      "bearing_deg,standoff_m,cmd_turn_deg,cmd_forward_m,image_age_s,request_s,inference_server_s,"
      "network_s,ttfb_s,upload_bytes,prompt_tokens,completion_tokens,execute_s,step_s,note,"
      "request_id";
    std::filesystem::create_directories(std::filesystem::path(timing_log_).parent_path());
    if (std::filesystem::exists(timing_log_)) {
      std::string first;
      std::getline(std::ifstream(timing_log_), first);
      if (first != header) {  // columns changed: keep the old file, start a new one
        const std::string old = timing_log_ + "." + std::to_string(std::time(nullptr)) + ".old";
        std::filesystem::rename(timing_log_, old);
        RCLCPP_WARN(get_logger(), "CSV columns changed, previous log moved to %s", old.c_str());
      }
    }
    const bool fresh = !std::filesystem::exists(timing_log_);
    std::ofstream f(timing_log_, std::ios::app);
    if (fresh) {
      f << header << '\n';
    }
    f << std::fixed << std::setprecision(4)
      << run_id << ',' << r.step << ',' << client_->model() << ',' << csv_escape(instruction) << ','
      << (dry_run_ ? 1 : 0) << ',' << r.action << ',' << r.target_u << ',' << r.target_v << ','
      << (r.m.depth_valid ? 1 : 0) << ',' << r.m.range_m << ',' << r.m.bearing_deg << ','
      << run_standoff_ << ',' << r.cmd_turn_deg << ',' << r.cmd_forward_m << ',' << r.image_age_s << ',' << r.request_s
      << ',' << r.tm.server_s << ',' << r.tm.network_s << ',' << r.tm.ttfb_s << ','
      << r.tm.upload_bytes << ',' << r.tm.prompt_tokens << ',' << r.tm.completion_tokens << ','
      << r.execute_s << ',' << r.step_s << ',' << csv_escape(r.note) << ',' << r.tm.request_id
      << '\n';
  }

  void save(
    const std::string & id, const std::string & jpeg, const std::vector<uint8_t> & depth_png,
    const std::string & instruction, const std::string & content) const
  {
    if (save_dir_.empty()) {return;}
    std::filesystem::create_directories(save_dir_);
    std::ofstream(save_dir_ + "/" + id + ".jpg", std::ios::binary) << jpeg;
    std::ofstream(save_dir_ + "/" + id + "_depth.png", std::ios::binary).write(
      reinterpret_cast<const char *>(depth_png.data()), static_cast<std::streamsize>(depth_png.size()));
    json rec = {{"instruction", instruction}, {"model", client_->model()},
      {"response", json::parse(content)}};
    std::ofstream(save_dir_ + "/" + id + ".json") << rec.dump(2);
  }

  // ------------------------------------------------------------------ members
  std::string frame_topic_, instruction_topic_, cancel_topic_, cmd_vel_topic_, odom_topic_;
  std::string arm_topic_, gripper_topic_, gripper_joint_;
  bool cmd_vel_stamped_, dry_run_, enable_base_, enable_arm_, enable_gripper_;
  double max_distance_m_, max_angle_deg_, linear_speed_, angular_speed_, max_image_age_s_;
  double motion_timeout_s_;
  int max_steps_;
  double standoff_m_, arrive_tolerance_m_, pick_arrive_tolerance_m_, arrive_angle_deg_, turn_only_above_deg_;
  double standoff_min_m_, standoff_max_m_;
  double run_standoff_{0.10};
  bool standoff_from_instruction_{false};
  double max_step_distance_m_, search_angle_deg_, min_clearance_m_;
  int depth_window_px_, grid_cols_, grid_rows_;
  double settle_s_, camera_height_m_, floor_margin_m_, corridor_fraction_;
  double camera_offset_m_, obstacle_margin_m_;
  int obstacle_min_px_, obstacle_frames_;
  bool confirm_with_gpt_;
  std::string approach_action_;
  bool has_target_{false};
  std::string pick_action_;
  double grasp_x_m_, grasp_below_top_m_, default_radius_m_, floor_z_base_m_;
  bool pick_requested_{false};
  double obj_radius_{0.033}, obj_top_base_{-1.0};
  double target_x_{0.0}, target_y_{0.0}, target_y_cam_{0.0};
  std::vector<std::string> arm_joint_names_, arm_pose_names_;
  std::vector<double> arm_pose_values_;
  double arm_move_time_s_, gripper_open_, gripper_close_, gripper_move_time_s_;
  std::string save_dir_, timing_log_;

  std::unique_ptr<OpenAiClient> client_;
  std::vector<std::string> history_;

  std::mutex frame_mutex_;
  RgbdFrame::ConstSharedPtr latest_frame_;
  std::chrono::steady_clock::time_point latest_frame_rx_{};

  std::mutex odom_mutex_;
  double odom_x_{0.0}, odom_y_{0.0}, odom_yaw_{0.0};
  std::chrono::steady_clock::time_point odom_rx_{};

  std::atomic<bool> busy_{false};
  std::atomic<bool> cancel_{false};
  std::thread worker_;

  rclcpp::Subscription<RgbdFrame>::SharedPtr frame_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr instruction_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr raw_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_stamped_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;
  rclcpp_action::Client<ApproachPoint>::SharedPtr approach_client_;
  rclcpp_action::Client<PickObject>::SharedPtr pick_client_;
};

}  // namespace factrio_policy

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<factrio_policy::GptActionNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("gpt_action_node"), "%s", e.what());
  }
  rclcpp::shutdown();
  return 0;
}
