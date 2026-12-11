// GPT action test node.
// RGB-D frame + instruction -> GPT (structured JSON) -> depth lookup / range check -> robot command.
// "Go to <object>": GPT picks the target pixel -> depth gives its 3D position -> the point is fixed in
// the odom frame and sent to the robot's approach controller (ApproachPoint action, closed loop on the
// robot, so Wi-Fi never touches /cmd_vel). While driving, only depth is used (obstacle watch). At the
// end the target is re-measured by projecting the stored point (depth, or odometry when too close)
// and GPT confirms once.
// Every step is printed to the terminal and appended to a CSV. dry_run=true never sends commands.

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "factrio_interfaces/action/approach_point.hpp"
#include "factrio_interfaces/action/pick_object.hpp"
#include "factrio_interfaces/msg/object_pose.hpp"
#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_policy/curobo_rag_db.hpp"
#include "factrio_policy/grasp_orientation.hpp"
#include "factrio_policy/wall_grasp.hpp"
#include "factrio_policy/gemini_client.hpp"

using namespace std::chrono_literals;
using json = nlohmann::json;
using factrio_interfaces::msg::ObjectPose;
using factrio_interfaces::msg::RgbdFrame;
using ApproachPoint = factrio_interfaces::action::ApproachPoint;
using NavigateToPose = nav2_msgs::action::NavigateToPose;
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
  double range_m{0.0};    // horizontal distance in base_link (or camera when wrist_camera_mode=false)
  double bearing_deg{0.0};  // + = target is to the LEFT of base_link +X
  double base_x_m{0.0};   // measured 3D point in base_link
  double base_y_m{0.0};
  double base_z_m{0.0};
};

// Everything that happened in one loop step (one GPT call), for logs and CSV.
struct StepRecord
{
  int step{0};
  std::string action;
  double target_u{-1}, target_v{-1};
  TargetMeasure m;
  double cmd_turn_deg{0.0}, cmd_forward_m{0.0};
  double frame_wait_s{0.0}, image_age_s{0.0}, vision_prep_s{0.0}, rag_query_s{0.0};
  double request_s{0.0}, measure_3d_s{0.0}, execute_s{0.0}, step_s{0.0};
  ChatTiming tm;
  std::string note;
};

struct PickTiming
{
  bool attempted{false};
  double rag_plan_s{0.0};
  double gripper_open_s{0.0};
  double arm_approach_s{0.0};
  double gripper_close_s{0.0};
  double arm_lift_s{0.0};
  double total_s{0.0};
};

class GeminiActionNode : public rclcpp::Node
{
public:
  GeminiActionNode()
  : Node("gemini_action_node")
  {
    frame_topic_ = declare_parameter<std::string>("frame_topic", "/rgbd/frame");
    pi_cam_topic_ = declare_parameter<std::string>("pi_cam_topic", "/pi_cam/compressed");
    pi_bin_tag_topic_ = declare_parameter<std::string>("pi_bin_tag_topic", "/pi_cam/bin_tag_pose");
    use_pi_cam_for_bins_ = declare_parameter<bool>("use_pi_cam_for_bins", true);
    // false: no Pi-camera tag search / parking at the bin. The caller (factrio_mission) read the tag once, earlier, with
    // the wrist D435 and already parked bin_tag_standoff_m in front of it; the place starts from the standby tuck.
    bin_tag_parking_ = declare_parameter<bool>("bin_tag_parking", true);
    use_nav2_for_bins_ = declare_parameter<bool>("use_nav2_for_bins", true);
    bin_tag_standoff_m_ = declare_parameter<double>("bin_tag_standoff_m", 0.330);
    bin_can_xyyaw_ = declare_parameter<std::vector<double>>("bin_can_xyyaw", {0.488, 0.562, 1.5708});
    bin_pet_xyyaw_ = declare_parameter<std::vector<double>>("bin_pet_xyyaw", {0.002, 0.562, 1.5708});
    bin_paper_xyyaw_ = declare_parameter<std::vector<double>>("bin_paper_xyyaw", {-0.486, 0.562, 1.5708});
    joint_states_topic_ = declare_parameter<std::string>("joint_states_topic", "/joint_states");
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

    wrist_camera_mode_ = declare_parameter<bool>("wrist_camera_mode", true);
    use_rag_db_ = declare_parameter<bool>("use_rag_db", true);
    rag_db_path_ = declare_parameter<std::string>("rag_db_path", "");
    rag_top_k_ = declare_parameter<int>("rag_top_k", 3);
    pick_mode_ = declare_parameter<std::string>("pick_mode", "curobo_rag_arc");
    use_hw_sag_comp_ = declare_parameter<bool>("use_hw_sag_comp", true);
    holding_threshold_m_ = declare_parameter<double>("holding_threshold_m", -0.0063);
    // upright carton jaw-span gate (measured cross-section vs the fixed jaw direction): off since 2026-12-11 -- the
    // jaws square a standing carton up anyway, and the gate only blocked real grasps (115859: 64 vs 63 mm from a
    // clamped 54x42 guess, then 6x pick_unmeasured with the carton against a wall). The measurement is still logged.
    upright_carton_orient_gate_ = declare_parameter<bool>("upright_carton_orient_gate", false);
    // After a lift that the gripper position calls "picked": one fresh wrist RGB frame -> GPT "is an object held
    // between the fingers?" on its own thread -> /gpt_action/grasp_check. Depth cannot see the fingers (too close
    // for the D435), so the image decides. mission_node backs out meanwhile and then reads the answer.
    grasp_check_enabled_ = declare_parameter<bool>("grasp_check_enabled", true);
    gripper_settle_tol_m_ = declare_parameter<double>("gripper_settle_tol_m", 0.0003);
    gripper_settle_window_s_ = declare_parameter<double>("gripper_settle_window_s", 0.15);
    gripper_settle_timeout_s_ = declare_parameter<double>("gripper_settle_timeout_s", 2.5);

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
    camera_y_m_ = declare_parameter<double>("camera_y_m", 0.0325);  // color optical origin y (left of base_link)
    camera_offset_m_ = declare_parameter<double>("camera_offset_m", 0.117);  // depth origin (camera_link) x
    confirm_with_gpt_ = declare_parameter<bool>("confirm_with_gpt", true);
    approach_action_ = declare_parameter<std::string>("approach_action", "/approach_point");
    obstacle_margin_m_ = declare_parameter<double>("obstacle_margin_m", 0.08);
    obstacle_min_px_ = declare_parameter<int>("obstacle_min_px", 30);
    obstacle_frames_ = declare_parameter<int>("obstacle_frames", 2);
    pick_action_ = declare_parameter<std::string>("pick_action", "/pick_object");
    grasp_x_m_ = declare_parameter<double>("grasp_x_m", 0.218);           // lying/crushed axis x in base_link
    grasp_x_upright_m_ = declare_parameter<double>("grasp_x_upright_m", 0.184);  // closer upright dock x in base_link!
    // lying objects: the jaws (no wrist roll) close across joint1 -> object. Wider than grip_max_width()
    // across that direction -> "pick_bad_orientation" (the mission re-approaches along the long axis).
    // finger gap = grip_gap_zero_m + 2 * joint: measured 69 mm between the fingertip inner faces at joint 0.0192
    // (ruler, 2026-12-04) -> 0.069 - 2 * 0.0192 = 0.0306 (URDF says 0.042 / 80 mm: does not match the real
    // gripper). The fingers have to come down past the object with ~3 mm each side (Turtle Ninja target_clear)
    // -> 6 mm clearance
    grip_gap_zero_m_ = declare_parameter<double>("grip_gap_zero_m", 0.0306);
    grip_clear_m_ = declare_parameter<double>("grip_clear_m", 0.006);
    lying_min_grasp_pitch_deg_ = declare_parameter<double>("lying_min_grasp_pitch_deg", 35.0);   // 0 = off
    // every pick arc (approach, grasp, lift) stays this far inside the joint limits: the nearest record ran within
    // 6 deg of one (real 20261209-103502 grid_arc_0066, 20261208-170709 grid_arc_0541 9 deg) and the real arm
    // overshoots its command by a few degrees under sag / tracking lag. Closer -> next record, none -> rejected.
    pick_min_joint_margin_deg_ = declare_parameter<double>("pick_min_joint_margin_deg", 10.0);
    lying_sag_scale_ = declare_parameter<double>("lying_sag_scale", 0.4);   // x sag lift for lying items (1 = full)
    lying_grasp_footprint_mid_ = declare_parameter<bool>("lying_grasp_footprint_mid", true);   // lying: grasp footprint middle
    // lying item pointing at a nearby wall: grasp its free end this far off the wall (wall_grasp.hpp, 2026-12-10)
    // off by default: the RAG wall arcs already grasp items pointing at a wall (Isaac 12-10 wall_arc_0010)
    near_wall_free_end_ = declare_parameter<bool>("near_wall_free_end", false);
    // depth measurement drops points on a fitted wall face (an item touching a wall grew into it)
    wall_face_exclude_ = declare_parameter<bool>("wall_face_exclude", true);
    wall_free_end_min_dist_m_ = declare_parameter<double>("wall_free_end_min_dist_m", 0.065);
    // lying item running off the top of the wrist image (far end unseen: height / axis / centre are partial): answer
    // pick_cut_off instead of grasping when the request allows a re-approach (real 20261210-084716: a fallen can at
    // v 0.08..0.12 -> 10 deg arcs with fk_err 47 mm closed on air twice, then jaw span rejects twice)
    cut_off_reapproach_ = declare_parameter<bool>("cut_off_reapproach", true);
    // lying item: while the mission can still re-approach, a missing >= lying_min_grasp_pitch_deg arc means "move the
    // base" (pick_out_of_reach), not a shallower fallback arc (GPT review 2026-12-10 of real 20261210-084716)
    lying_reapproach_before_low_pitch_ = declare_parameter<bool>("lying_reapproach_before_low_pitch", true);
    joint1_x_m_ = declare_parameter<double>("joint1_x_m", -0.080);   // arm yaw axis in base_link (curobo_rag_db)
    // pick arrival = the RAG arc plan succeeds from the current base pose (arm first); false = the reach-ring estimate
    ik_first_ = declare_parameter<bool>("ik_first", true);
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
    // {"id", "text", "hold": true}: answer GPT step 1 now, then wait for {"go": id} on the instruction topic (or the
    // cancel topic) before anything moves. factrio_mission sends the pick this way while its depth re-check of the
    // same look view runs, so the GPT round trip overlaps the re-check. No go within this (ROS s) -> "cancelled".
    hold_timeout_s_ = declare_parameter<double>("hold_timeout_s", 20.0);
    camera_height_m_ = declare_parameter<double>("camera_height_m", 0.087);
    floor_margin_m_ = declare_parameter<double>("floor_margin_m", 0.03);
    corridor_fraction_ = declare_parameter<double>("corridor_fraction", 0.45);

    arm_joint_names_ = declare_parameter<std::vector<std::string>>(
      "arm_joint_names", {"joint1", "joint2", "joint3", "joint4"});
    arm_pose_names_ = declare_parameter<std::vector<std::string>>("arm_pose_names", {"home", "ready"});
    arm_pose_values_ = declare_parameter<std::vector<double>>(
      "arm_pose_values", {0.0, -1.0, 0.3, 0.7, 0.0, 0.0, 0.0, 0.0});
    arm_move_time_s_ = declare_parameter<double>("arm_move_time_s", 1.5);
    arm_speed_scale_ = std::clamp(declare_parameter<double>("arm_speed_scale", 1.15), 0.50, 1.40);
    gripper_open_ = declare_parameter<double>("gripper_open", 0.0192);
    gripper_close_ = declare_parameter<double>("gripper_close", -0.0084);
    gripper_move_time_s_ = declare_parameter<double>("gripper_move_time_s", 0.70);
    // pick close: the trajectory end (full squeeze target) is reached after this, then wait_gripper_settled() ends the
    // wait as soon as the fingers stop. The 0.70 s open/close time + 0.12 s + settle took 0.98 s on the real robot
    // while the fingers had stopped on the item long before (20261209-115209: settled 0.16 s into the settle wait).
    gripper_close_time_s_ = declare_parameter<double>("gripper_close_time_s", 0.35);

    save_dir_ = declare_parameter<std::string>("save_dir", "");
    timing_log_ = declare_parameter<std::string>("timing_log", "");
    long timeout_s = declare_parameter<int>("request_timeout_s", 45);

    std::string model = declare_parameter<std::string>("model", "");
    if (model.empty()) {
      const char * m = std::getenv("GEMINI_VLM_MODEL");
      model = (m && *m) ? m : "gemini-robotics-er-2-preview";
    }
    const char * key = std::getenv("GEMINI_API_KEY");
    if (!key || std::string(key).empty()) {
      throw std::runtime_error(
              "GEMINI_API_KEY not set. Fill .env and run scripts/gemini_action.sh");
    }
    std::string endpoint = declare_parameter<std::string>("endpoint", "");
    if (endpoint.empty()) {
      const char * ep = std::getenv("GEMINI_ENDPOINT");
      endpoint = (ep && *ep) ? ep : "generate_content";
    }
    std::string action_thinking = declare_parameter<std::string>("action_thinking_level", "");
    if (action_thinking.empty()) {
      const char * at = std::getenv("GEMINI_ACTION_THINKING_LEVEL");
      action_thinking = (at && *at) ? at : "low";
    }
    std::string check_thinking = declare_parameter<std::string>("check_thinking_level", "");
    if (check_thinking.empty()) {
      const char * ct = std::getenv("GEMINI_CHECK_THINKING_LEVEL");
      check_thinking = (ct && *ct) ? ct : "minimal";
    }
    const int max_429_retries = declare_parameter<int>("max_429_retries", 3);
    client_ = std::make_unique<GeminiClient>(
      key, model, timeout_s, endpoint, action_thinking, check_thinking, max_429_retries);

    if (arm_pose_values_.size() != arm_pose_names_.size() * arm_joint_names_.size()) {
      throw std::runtime_error("arm_pose_values size must be arm_pose_names x arm_joint_names");
    }

    if (use_rag_db_ || pick_mode_ == "curobo_rag_arc") {
      rag_db_ = std::make_unique<CuRoboRagDb>(rag_db_path_);
    }

    // Camera topics come over Wi-Fi and every subscribing process gets its own copy (rgbd 424x240 jpeg+png,
    // Pi camera jpeg 3 Hz): with sensors_on_demand they are subscribed only while an instruction runs
    // (Pi camera only for place / bin instructions).
    sensors_on_demand_ = declare_parameter<bool>("sensors_on_demand", true);
    // no rear camera and the LiDAR misses low objects: backward drives (GPT `move` < 0, bin parking trim) refused
    allow_reverse_ = declare_parameter<bool>("allow_reverse", false);
    // arm / base waits and motion timeouts run on ROS time (Isaac /clock with use_sim_time); a stopped /clock is
    // cut off after sim_wall_cap_factor x the wait + 5 s of wall time
    sim_wall_cap_factor_ = std::max(1.0, declare_parameter<double>("sim_wall_cap_factor", 10.0));
    if (!sensors_on_demand_) {set_sensors(true, true);}
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      joint_states_topic_, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
        const auto rx_now = std::chrono::steady_clock::now();
        const int64_t hdr_ns = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
          static_cast<int64_t>(msg->header.stamp.nanosec);
        const double hdr_s = static_cast<double>(hdr_ns) * 1e-9;
        std::lock_guard<std::mutex> lock(js_mutex_);
        for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
          const double pos = msg->position[i];
          if (!std::isfinite(pos)) {continue;}
          for (size_t j = 0; j < 4 && j < arm_joint_names_.size(); ++j) {
            if (msg->name[i] == arm_joint_names_[j]) {
              if (hdr_ns > arm_stamp_ns_[j]) {
                arm_stamp_ns_[j] = hdr_ns;
                arm_q_[j] = pos;
                arm_seen_mask_ |= (1u << j);
                ++arm_seq_[j];
                arm_rx_steady_[j] = rx_now;
              }
            }
          }
          if (msg->name[i] == gripper_joint_) {
            if (hdr_ns > gripper_stamp_ns_) {
              gripper_stamp_ns_ = hdr_ns;
              gripper_pos_m_ = pos;
              gripper_seen_ = true;
              ++gripper_seq_;
              gripper_rx_steady_ = rx_now;
              gripper_stamp_s_ = hdr_s;
              gripper_hist_.push_back({gripper_seq_, hdr_s, rx_now, pos});
              while (gripper_hist_.size() > 120) {gripper_hist_.pop_front();}
              if (lift_watch_active_) {
                lift_watch_min_m_ = std::min(lift_watch_min_m_, pos);
                lift_watch_max_m_ = std::max(lift_watch_max_m_, pos);
                if (pos <= holding_threshold_m_) {lift_watch_dropped_ = true;}
                if (pos >= gripper_open_ - 0.0015) {lift_watch_opened_ = true;}
              }
            }
          }
        }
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
        RCLCPP_WARN(get_logger(), "[취소] 중단 요청 수신");
      });

    raw_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/raw", 10);
    result_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/result", 10);
    grasp_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/grasp_check", 10);
    candidate_check_enabled_ = declare_parameter<bool>("candidate_check_enabled", true);
    if (cmd_vel_stamped_) {
      cmd_vel_stamped_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic_, 10);
    } else {
      cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
    }
    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(arm_topic_, 10);
    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(gripper_topic_, 10);
    approach_client_ = rclcpp_action::create_client<ApproachPoint>(this, approach_action_);
    pick_client_ = rclcpp_action::create_client<PickObject>(this, pick_action_);
    nav_client_ = rclcpp_action::create_client<NavigateToPose>(this, "/navigate_to_pose");
    if (candidate_check_enabled_) {
      cand_check_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/candidate_check", 10);
      cand_frame_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
        "/trash_search_node/candidate_frame", 10,
        [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
          enqueue_candidate_frame(std::move(msg));
        });
      cand_thread_ = std::thread([this]() {candidate_check_worker();});
    }
    // mission_node's rear-reverse check: annotated rear wrist JPEG in (header.frame_id = request id),
    // {"id", "status": clear|obstacle|unclear, "nearest_obstacle_cm", "reason", "request_s"} out
    rear_check_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/rear_check", 10);
    rear_frame_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      "/gpt_action/rear_check_frame", 10,
      [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {start_rear_check(std::move(msg));});

    RCLCPP_INFO(get_logger(), "[준비 완료] Gemini 조작 노드 | 모델=%s | RGB-D 입력=%s",
      client_->model().c_str(), frame_topic_.c_str());
    RCLCPP_INFO(get_logger(), "[설정] 베이스=%s, 팔=%s, 그리퍼=%s | 최대 판단 단계=%d | RAG=%s",
      enable_base_ ? "사용" : "끔", enable_arm_ ? "사용" : "끔",
      enable_gripper_ ? "사용" : "끔", max_steps_, rag_db_ ? "사용" : "끔");
  }

  ~GeminiActionNode() override
  {
    cancel_ = true;
    {
      std::lock_guard<std::mutex> lk(keepalive_mutex_);
      keepalive_stop_ = true;
    }
    keepalive_cv_.notify_all();
    {
      std::lock_guard<std::mutex> lk(cand_mutex_);
      cand_stop_ = true;
      cand_queue_.clear();
    }
    cand_cv_.notify_all();
    if (keepalive_.joinable()) {
      keepalive_.join();
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    if (grasp_thread_.joinable()) {
      grasp_thread_.join();
    }
    if (cand_thread_.joinable()) {
      cand_thread_.join();
    }
    if (rear_thread_.joinable()) {
      rear_thread_.join();
    }
  }

private:
  // ------------------------------------------------------------------ ROS-time waits
  // Elapsed ROS time (= Isaac /clock with use_sim_time, wall time on the robot); expired() also gives up after
  // the wall cap so a stopped /clock cannot hang the worker.
  struct RosTimer
  {
    rclcpp::Clock::SharedPtr clk;
    rclcpp::Time t0;
    std::chrono::steady_clock::time_point w0;
    double cap;
    double elapsed() const {return (clk->now() - t0).seconds();}
    bool expired(double s) const
    {
      return elapsed() >= s ||
             std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() >= cap * std::max(0.0, s) + 5.0;
    }
  };

  RosTimer ros_timer()
  {
    return RosTimer{get_clock(), get_clock()->now(), std::chrono::steady_clock::now(), sim_wall_cap_factor_};
  }

  // wait `s` seconds of ROS time (a trajectory's duration runs at the sim speed); false when cancelled
  bool sleep_ros(double s)
  {
    const auto t = ros_timer();
    while (!t.expired(s)) {
      if (cancel_) {return false;}
      std::this_thread::sleep_for(5ms);
    }
    return true;
  }

  // ------------------------------------------------------------------ instruction loop
  void set_sensors(bool rgbd, bool pi)
  {
    std::lock_guard<std::mutex> lock(sensor_sub_mutex_);
    if (!rgbd) {
      frame_sub_.reset();
    } else if (!frame_sub_) {
      frame_sub_ = create_subscription<RgbdFrame>(
        frame_topic_, rclcpp::QoS(1).best_effort(),
        [this](RgbdFrame::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(frame_mutex_);
          latest_frame_ = msg;
          latest_frame_rx_ = std::chrono::steady_clock::now();
        });
    }
    if (!pi) {
      pi_cam_sub_.reset();
      pi_tag_sub_.reset();
    } else if (!pi_cam_sub_) {
      pi_cam_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
        pi_cam_topic_, rclcpp::QoS(1).best_effort(),
        [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(pi_mutex_);
          latest_pi_jpeg_.assign(reinterpret_cast<const char *>(msg->data.data()), msg->data.size());
          latest_pi_rx_ = std::chrono::steady_clock::now();
        });
      pi_tag_sub_ = create_subscription<ObjectPose>(
        pi_bin_tag_topic_, rclcpp::QoS(5).best_effort(),
        [this](ObjectPose::ConstSharedPtr msg) {
          int tid = -1;
          if (msg->class_name.find("can") != std::string::npos || msg->run_id.find("30") != std::string::npos) {
            tid = 30;
          } else if (msg->class_name.find("pet") != std::string::npos || msg->run_id.find("31") != std::string::npos) {
            tid = 31;
          } else if (msg->class_name.find("paper") != std::string::npos || msg->run_id.find("32") != std::string::npos) {
            tid = 32;
          }
          if (tid > 0) {
            std::lock_guard<std::mutex> lock(pi_mutex_);
            latest_bin_tags_[tid] = {
              {msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z},
              std::chrono::steady_clock::now()};
          }
        });
    }
  }

  // data: plain instruction text (manual `ros2 topic pub`) or {"id": N, "text": "..."} from factrio_mission; the id
  // is echoed in the result so the caller can drop a late result of an older (cancelled) request
  void on_instruction(const std::string & data)
  {
    std::string instruction = data;
    int64_t req_id = -1;
    bool straight_trim_only = false;
    bool reposition_ok = false;
    bool cut_off_ok = false;
    bool mission_pick = false;
    std::optional<std::array<double, 2>> place_xy;
    bool hold = false;
    if (!data.empty() && data.front() == '{') {
      try {
        const auto j = json::parse(data);
        if (j.contains("go")) {   // release of a held request (no new request)
          const int64_t go_id = j["go"].get<int64_t>();
          if (busy_ && go_id == run_req_id_) {
            go_ = true;
          } else {
            RCLCPP_WARN(get_logger(), "다른 회차 실행 중인 신호 무시 | 요청=%ld, 실행=%ld", static_cast<long>(go_id),
              static_cast<long>(run_req_id_.load()));
          }
          return;
        }
        hold = j.value("hold", false);
        instruction = j.value("text", "");
        req_id = j.value("id", int64_t{-1});
        straight_trim_only = j.value("straight_trim_only", false);
        reposition_ok = j.value("reposition_ok", false);
        cut_off_ok = j.contains("cut_off_ok") ? j.value("cut_off_ok", false) : reposition_ok;
        mission_pick = j.value("mission_pick", false);
        // floor place spot in base_link [m] (factrio_mission sets an item aside beside the robot, base not turned)
        if (j.contains("place_base_xy") && j["place_base_xy"].is_array() && j["place_base_xy"].size() == 2) {
          place_xy = std::array<double, 2>{j["place_base_xy"][0].get<double>(), j["place_base_xy"][1].get<double>()};
        }
      } catch (const std::exception &) {}
    }
    if (busy_.exchange(true)) {
      RCLCPP_WARN(get_logger(), "이전 지시 실행 중 | 새 지시 거부: \"%s\"", instruction.c_str());
      std_msgs::msg::String r;
      json out{{"instruction", instruction}, {"result", "busy"}, {"target_name", ""}};
      if (req_id >= 0) {out["id"] = req_id;}
      r.data = out.dump();
      result_pub_->publish(r);
      return;
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    cancel_ = false;
    go_ = false;
    hold_for_go_ = hold;
    run_req_id_ = req_id;
    worker_ = std::thread([this, instruction, req_id, straight_trim_only, reposition_ok, cut_off_ok, mission_pick, place_xy]() {
        run_straight_trim_only_ = straight_trim_only;
        run_reposition_ok_ = reposition_ok;
        run_cut_off_ok_ = cut_off_ok;
        run_mission_pick_ = mission_pick;
        place_base_xy_ = place_xy;
        std::string result;
        if (sensors_on_demand_) {
          const bool pi = is_place_cmd(instruction) && bin_tag_parking_;
          set_sensors(true, pi);
          // discovery + first frames (the Pi relay also starts its sensor on the first subscriber)
          std::this_thread::sleep_for(pi ? 1500ms : 600ms);
        }
        place_check_ = json::object();   // set by this request's bin place check only
        try {
          // a given floor spot needs no GPT step (nothing to find or drive to): place there directly;
          // for bin placement commands, run(instruction) uses place_base_xy_ inside do_place(true) + verification
          result = (place_xy && !is_bin_place_cmd(instruction)) ? do_place(false) : run(instruction);
        } catch (const std::exception & e) {
          RCLCPP_ERROR(get_logger(), "[오류] %s", e.what());
          result = std::string("error: ") + e.what();
        }
        stop_base();
        if (sensors_on_demand_) {set_sensors(false, false);}
        // final outcome for a caller waiting on it (factrio_mission pick_backend / place_backend = gpt_action)
        std_msgs::msg::String r;
        json out{{"instruction", instruction}, {"result", result}, {"target_name", run_target_name_}};
        if (req_id >= 0) {out["id"] = req_id;}
        if (!pick_object_.empty()) {out["object"] = pick_object_;}
        if (!pick_reject_reason_.empty()) {out["reject_reason"] = pick_reject_reason_;}
        if (!place_check_.empty()) {out["place_check"] = place_check_;}
        r.data = out.dump();
        result_pub_->publish(r);
        busy_ = false;
      });
  }

  std::string run(const std::string & instruction)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string run_id = std::to_string(std::time(nullptr));
    history_.clear();
    has_target_ = false;
    run_standoff_ = standoff_m_;
    standoff_from_instruction_ = false;
    pick_requested_ = false;
    place_requested_ = false;
    bin_place_requested_ = false;
    pick_intent_ = is_pick_cmd(instruction);
    place_intent_ = is_place_cmd(instruction);
    obj_radius_ = default_radius_m_;
    obj_top_base_ = -1.0;
    obj_x_base_ = -1.0;
    obj_pts_odom_.clear();
    obj_top_ok_ = false;
    gpt_posture_ = "none";
    gpt_width_class_ = "none";
    gpt_transparent_ = false;
    gpt_axis_uv_ = {-1.0, -1.0, -1.0, -1.0};
    gpt_used_ray_plane_ = false;
    gpt_axis_odom_ok_ = false;
    gpt_center_odom_ok_ = false;
    pick_object_ = json::object();
    place_check_ = json::object();
    pick_reject_reason_.clear();
    run_target_name_.clear();
    RCLCPP_INFO(get_logger(), "[시작] 회차=%s | 지시=%s", run_id.c_str(), instruction.c_str());

    pick_tm_ = PickTiming{};
    std::vector<StepRecord> step_logs;
    std::string result = "max_steps";
    int step = 1;
    auto ready_after = std::chrono::steady_clock::now();
    // Dedicated 4-Stage Unobstructed Front Pi-Camera + Nav2 + AprilTag Precision Bin-Place Pipeline:
    //   1) High `kPoseStandbyRad` carry (0% occlusion on Front Raspberry Pi Camera V2!),
    //   2) Coarse Nav2 `/navigate_to_pose` to pre-configured bin viewpoint (`bin_can/pet/paper_xyyaw`),
    //   3) Precision parking (`bin_tag_standoff_m_ = 0.330 m`) using `/pi_cam/bin_tag_pose` (`solvePnP` 30/31/32),
    //   4) Graceful 20Hz Sport `do_place(true)` -> empty-gripper Wrist-D435 Step 5 placement verification!
    // A bin place comes only with an item in the gripper: never the wrist D435 carry loop below (the item fills its
    // view, 2026-12-08) -> always the Pi pipeline; it places from the nominal pose when no tag is seen.
    if (use_pi_cam_for_bins_ && is_bin_place_cmd(instruction)) {
      result = run_bin_place_with_pi_cam(run_id, instruction);
      const double total_cycle_s = secs_since(t0);
      RCLCPP_INFO(get_logger(), "[완료] 회차=%s | 결과=%s | 전체 소요=%.2f초",
        run_id.c_str(), result_text(result).c_str(), total_cycle_s);
      return result;
    }

    // Pre-scan posture:
    //  - If holding an item and asked to PLACE / BIN-PLACE, keep jaws closed and tilt wrist to `kPoseCarryRad`
    //    ([0.0, -0.42, 0.56, 0.36], +48 deg downward view) so D435 sees the sorting bin / floor without dropping!
    //  - Otherwise, if starting a new visual navigation/pick task while arm is away from pose_look, smoothly return to pose_look!
    if (wrist_camera_mode_ && enable_arm_ && !dry_run_) {
      bool currently_holding = false;
      {
        std::lock_guard<std::mutex> lock(js_mutex_);
        currently_holding = gripper_seen_ && (gripper_pos_m_ > holding_threshold_m_);
      }
      if (is_place_cmd(instruction) && currently_holding) {
        constexpr std::array<double, 4> kPoseCarryRad{0.0, -0.42, 0.56, 0.36};
        const double aligned_s = smooth_align_arm_to(kPoseCarryRad, 2.00, "pre-place carry view");
        if (aligned_s > 0.0) {
          ready_after = std::chrono::steady_clock::now() + 250ms;
        }
      } else if (!is_direct_actuator_cmd(instruction) && !is_place_cmd(instruction)) {
        const auto q_cur = current_arm_q();
        const bool already_floor_scan_pose =
          (q_cur[1] >= -1.35 && q_cur[1] <= -0.35) &&
          (q_cur[2] >= 0.15 && q_cur[2] <= 1.15) &&
          (q_cur[3] >= 0.40 && q_cur[3] <= 1.48) &&
          (std::abs(q_cur[0]) <= 3.02);
        if (!already_floor_scan_pose) {
          const double aligned_s = smooth_align_arm_to(FactrioKinematics::kPoseLookRad, 2.20, "pre-scan pose_look");
          if (aligned_s > 0.0) {
            ready_after = std::chrono::steady_clock::now() + 250ms;
          }
        }
      }
    }
    for (; step <= max_steps_; ++step) {
      if (cancel_) {
        result = "cancelled";
        break;
      }
      StepRecord rec;
      rec.step = step;
      const std::string outcome = run_step(run_id, instruction, rec, ready_after);
      step_logs.push_back(rec);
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
    } else if (place_requested_ && result == "arrived" && !cancel_) {
      result = do_place(bin_place_requested_);
      if (bin_place_requested_ && result == "placed_in_bin" && !dry_run_) {
        const bool ok_ver = verify_bin_placement_empty_wrist(instruction);
        result = ok_ver ? "placed_in_bin_verified" : "placed_in_bin_unverified";
      }
    }
    const double total_cycle_s = secs_since(t0);
    RCLCPP_INFO(get_logger(), "[완료] 회차=%s | 결과=%s | 판단 단계=%d | 전체 소요=%.2f초",
      run_id.c_str(), result_text(result).c_str(), static_cast<int>(step_logs.size()), total_cycle_s);
    return result;
  }

  static std::string result_text(const std::string & result)
  {
    static const std::map<std::string, std::string> labels{
      {"arrived", "목표 위치 도착"}, {"picked", "집기 완료"},
      {"placed_in_bin_verified", "수거함 배치 확인"}, {"placed_in_bin_unverified", "배치 미확인"},
      {"hold_blocked", "안전 정지"}, {"cancelled", "취소"}, {"timeout", "시간 초과"},
      {"max_steps", "판단 단계 한도 도달"}, {"dry_run_single_step", "시험 동작 완료"}};
    const auto it = labels.find(result);
    return it == labels.end() ? result : it->second;
  }

  // Returns "continue" or a final result.
  std::string run_step(
    const std::string & run_id, const std::string & instruction, StepRecord & rec,
    std::chrono::steady_clock::time_point ready_after)
  {
    const auto t_step = std::chrono::steady_clock::now();
    RCLCPP_INFO(get_logger(), "[진행] 판단 단계 %d/%d | 새 RGB-D 관측", rec.step, max_steps_);

    // 1. input: wait for a frame captured after the last motion
    const auto t_wait0 = std::chrono::steady_clock::now();
    RgbdFrame::ConstSharedPtr frame = wait_frame(ready_after);
    rec.frame_wait_s = secs_since(t_wait0);
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      rec.image_age_s = secs_since(latest_frame_rx_);
    }
    const auto t_prep0 = std::chrono::steady_clock::now();
    const std::string jpeg(frame->color.data.begin(), frame->color.data.end());
    const cv::Mat depth = decode_depth(*frame);
    const std::string grid = depth_grid_text(depth, frame->camera_info);
    rec.vision_prep_s = secs_since(t_prep0);
    RCLCPP_INFO(
      get_logger(), "[관측] RGB-D %dx%d | 센서 대기 %.2f초 | 전처리 %.2f초",
      depth.cols, depth.rows,
      rec.frame_wait_s, rec.vision_prep_s);

    // Verify a previously fixed target without GPT (plain go-to only; manipulation intent or active pick/place must run decide_and_execute).
    std::string verify_note;
    if (has_target_ && !pick_intent_ && !place_intent_ && !pick_requested_ && !place_requested_) {
      const TargetMeasure v = project_target(frame->camera_info, depth);
      rec.m = v;
      const double expected = expected_distance();
      const bool close = v.depth_valid ? v.range_m <= run_standoff_ + arrive_tolerance() :
        (v.pixel_valid && expected <= run_standoff_ + arrive_tolerance());
      RCLCPP_DEBUG(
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
    if (use_rag_db_ && rag_db_) {
      const auto t_rag0 = std::chrono::steady_clock::now();
      std::array<double, 3> query_xyz{grasp_x_m_, 0.0, 0.028};
      if (has_target_) {
        double ox = 0.0, oy = 0.0, oyaw = 0.0;
        if (odom_fresh(ox, oy, oyaw)) {
          const double dx = target_x_ - ox, dy = target_y_ - oy;
          query_xyz[0] = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
          query_xyz[1] = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
          query_xyz[2] = std::max(0.012, (obj_top_base_ > 0 ? obj_top_base_ : 0.06) - grasp_below_top_m_);
        }
      }
      const auto rag_recs = rag_db_->retrieveByXyz(query_xyz, "any", 1, rag_top_k_, true);
      user << "\n" << CuRoboRagDb::formatPromptContext(rag_recs, use_hw_sag_comp_);
      rec.rag_query_s = secs_since(t_rag0);
    }
    RCLCPP_INFO(get_logger(), "[판단] Gemini 응답 대기 중");
    const auto t_req = std::chrono::steady_clock::now();
    const ChatResult res = chat(system_prompt(), user.str(), jpeg, schema());
    rec.request_s = secs_since(t_req);
    rec.tm = res.timing;
    RCLCPP_INFO(get_logger(), "[판단] Gemini 응답 수신 | %.2f초", rec.request_s);
    log_timing(rec.tm);
    const json out = json::parse(res.content);
    std_msgs::msg::String raw;
    raw.data = res.content;
    raw_pub_->publish(raw);
    save(run_id + "_" + std::to_string(rec.step), jpeg, frame->depth.data, instruction, res.content, user.str());
    if (hold_for_go_ && rec.step == 1) {
      const auto hold_timer = ros_timer();
      RCLCPP_INFO(get_logger(), "[대기] 판단 완료 | 실행 신호를 기다립니다");
      while (!go_ && !cancel_ && !hold_timer.expired(hold_timeout_s_)) {
        std::this_thread::sleep_for(20ms);
      }
      hold_for_go_ = false;
      if (!go_) {
        RCLCPP_INFO(get_logger(), "[중단] 실행 신호 없이 취소 또는 대기 시간 초과");
        return "cancelled";
      }
      RCLCPP_INFO(get_logger(), "[진행] 실행 신호를 받았습니다");
    }

    rec.action = out.at("action");
    if (out.contains("target_name") && out.at("target_name").is_string() &&
      !out.at("target_name").get<std::string>().empty())
    {
      run_target_name_ = out.at("target_name").get<std::string>();
    }
    rec.target_u = out.at("target_u");
    rec.target_v = out.at("target_v");
    gpt_posture_ = out.value("posture", "none");
    gpt_width_class_ = out.value("width_class", "none");
    gpt_transparent_ = out.value("transparent", false);
    gpt_axis_uv_ = {
      out.value("axis_u1", -1.0),
      out.value("axis_v1", -1.0),
      out.value("axis_u2", -1.0),
      out.value("axis_v2", -1.0)};
    apply_requested_standoff(out.at("standoff_m").get<double>(), rec);

    // GPT confirmation at the standoff point (plain go-to only; pick/place must run decide_and_execute so fresh
    // post-move 3D measurement, size/footprint update, IK reach check, and store_target are never short-circuited)
    if (!verify_note.empty() && !pick_intent_ && !place_intent_ && !pick_requested_ && !place_requested_ &&
      rec.action != "pick" && rec.action != "place" && rec.action != "bin_place")
    {
      const TargetMeasure c = measure(rec.target_u, rec.target_v, frame->camera_info, depth);
      if ((rec.action == "arrived" || rec.action == "goto_target") &&
        c.pixel_valid &&
        std::abs(c.bearing_deg) <= turn_only_above_deg_)
      {
        rec.note = "arrived (verified + GPT confirmed)";
        RCLCPP_DEBUG(get_logger(), "[4/5 CHECK] ARRIVED: GPT confirms the target in front");
        rec.step_s = secs_since(t_step);
        return "arrived";
      }
      RCLCPP_WARN(get_logger(), "[대상 확인] 모델이 도착을 확인하지 못함 | 위치를 다시 확인합니다");
      has_target_ = false;
    }

    // 4-5. check + execute
    const auto t_exec = std::chrono::steady_clock::now();
    std::string outcome = decide_and_execute(out, frame->camera_info, depth, rec);
    rec.execute_s = secs_since(t_exec);
    rec.step_s = secs_since(t_step);

    RCLCPP_DEBUG(
      get_logger(),
      "[TIMING] wait %.3f | age %.3f | prep %.3f | rag %.2f ms | GPT %.3f s (추론 %.3f + 통신/TTFB %.3f + 인코딩 %.3f) | 3D %.2f ms | exec %.3f | step %.3f s",
      rec.frame_wait_s, rec.image_age_s, rec.vision_prep_s, rec.rag_query_s * 1000.0,
      rec.request_s, rec.tm.server_s, rec.tm.network_s, rec.tm.build_s,
      rec.measure_3d_s * 1000.0, rec.execute_s, rec.step_s);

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

  struct OdomPose
  {
    bool ok{false};
    double x{0.0};
    double y{0.0};
    double yaw{0.0};
  };

  std::string decide_and_execute(
    const json & out, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    StepRecord & rec)
  {
    const std::string action = rec.action;

    if ((action == "pick" || (pick_intent_ && (action == "goto_target" || action == "arrived"))) && !pick_requested_) {
      pick_requested_ = true;
      RCLCPP_DEBUG(
        get_logger(), "[집기] requested (VLM action=%s): evaluate 360-deg arm IK first before any base motion",
        action.c_str());
    }
    if ((action == "place" || action == "bin_place") && !place_requested_) {
      place_requested_ = true;
      bin_place_requested_ = (action == "bin_place");
      if (bin_place_requested_ && !standoff_from_instruction_) {
        // Inner AprilTag / back wall of White PLA sorting bin -> stop at ~0.33 m so bin center is at x_base ~0.235 m!
        run_standoff_ = 0.33;
      }
      if (action == "place" && rec.target_u < 0.0) {
        rec.note = "immediate graceful place in front";
        return "arrived";
      }
      RCLCPP_DEBUG(
        get_logger(), "[PLACE] requested (%s): approach target then execute graceful 20Hz place arc",
        bin_place_requested_ ? "over 25mm sorting-bin lip" : "gentle floor set-down");
    }
    if (action == "goto_target" || action == "arrived" || action == "pick" || action == "place" || action == "bin_place") {
      const auto t_meas0 = std::chrono::steady_clock::now();
      gpt_used_ray_plane_ = false;
      rec.m = measure(rec.target_u, rec.target_v, info, depth);
      if (!rec.m.pixel_valid) {
        rec.measure_3d_s = secs_since(t_meas0);
        rec.note = "target pixel missing";
        RCLCPP_WARN(get_logger(), "[명령 거부] %s | 대상 위치를 찾지 못했습니다", action.c_str());
        return run_mission_pick_ ? "not_found" : "continue";
      }
      if (pick_requested_ && wrist_camera_mode_) {
        apply_gpt_hybrid_ray_plane(rec.target_u, rec.target_v, info, depth, rec.m);
      }
      RCLCPP_DEBUG(
        get_logger(), "[4/5 MEASURE] pixel (%d, %d) -> depth %s%s, range %.3f m, bearing %+.1f deg",
        rec.m.u_px, rec.m.v_px, rec.m.depth_valid ? "ok" : "MISSING",
        gpt_used_ray_plane_ ? " (3D wrist-TF ray-plane)" : "", rec.m.range_m,
        rec.m.bearing_deg);

      const OdomPose odom_snap = read_fresh_odom();
      if (!dry_run_ && !odom_snap.ok) {
        rec.measure_3d_s = secs_since(t_meas0);
        rec.note = "odometry stale; motion held";
        RCLCPP_WARN(get_logger(), "[명령 보류] %s | 위치 정보가 오래되어 안전하게 실행할 수 없습니다",
          action.c_str());
        return pick_requested_ ? "pick_unmeasured" : "blocked";
      }

      // pick: always re-size the object from the fresh post-move depth frame using the SAME single odom snapshot
      if (pick_requested_ && rec.m.depth_valid &&
        !update_pick_size(rec, info, depth, odom_snap))
      {
        rec.measure_3d_s = secs_since(t_meas0);
        return "pick_unmeasured";
      }
      rec.measure_3d_s = secs_since(t_meas0);

      const bool aligned = std::abs(rec.m.bearing_deg) <= arrive_angle_deg_;
      const bool close = rec.m.depth_valid && rec.m.range_m <= run_standoff_ + arrive_tolerance();
      if (pick_requested_ && pick_mode_ == "curobo_rag_arc" && rec.m.depth_valid) {
        // Anchor target_x_/target_y_ to this exact `odom_snap` so pre-IK and do_pick() evaluate the identical point!
        store_target_at(rec.m, info, odom_snap);
        const auto gp = resolve_pick_grasp_base(odom_snap.x, odom_snap.y, odom_snap.yaw, false);
        const double ax_est = gp.ax, ay_est = gp.ay, gz = gp.gz;
        const bool is_upright = gp.is_upright;
        const double r_j1 = std::hypot(ax_est - joint1_x_m_, ay_est);
        const double yaw_j1_deg = std::atan2(ay_est, ax_est - joint1_x_m_) * 180.0 / M_PI;
        const bool in_chassis =
          (ax_est >= -0.212 && ax_est <= 0.088 && std::abs(ay_est) <= 0.156) ||
          (std::abs(ax_est) <= 0.050 && std::abs(ay_est) <= 0.184);
        const double r_lo = is_upright ? 0.235 : 0.208;
        const double r_hi = is_upright ? 0.292 : 0.352;
        bool reach = !in_chassis && std::abs(yaw_j1_deg) <= 172.0 && r_j1 >= r_lo && r_j1 <= r_hi;
        std::string ik_reject_why = in_chassis ? "target_inside_chassis_footprint" : "target_outside_reach_ring";
        if (ik_first_ && rag_db_ && !in_chassis) {
          const auto q0 = current_arm_q();
          const std::string ws = detect_nearby_wall_side(ax_est, ay_est, q0);
          const auto plan = plan_pick_rag_arc(ax_est, ay_est, gz, is_upright, q0, ws, false, nullptr);
          reach = plan.success;
          if (!reach) {ik_reject_why = plan.reject_reason;}
          RCLCPP_DEBUG(
            get_logger(), "[4/5 CHECK] IK from here: grasp (%.3f, %+.3f, %.3f) m, r_j1 %.3f m, joint1 %+.1f deg -> %s",
            ax_est, ay_est, gz, r_j1, yaw_j1_deg,
            reach ? "plan found, base stays" : ("no plan (" + plan.reject_reason + "), base moves").c_str());
        }
        if (reach) {
          rec.note = ik_first_ && rag_db_ ? "arrived (arm IK plan from here)" : is_upright ?
            "arrived (360-deg close upright deep-wrap ring)" :
            "arrived (already inside 360-deg cuRobo RAG reach)";
          RCLCPP_DEBUG(
            get_logger(),
            "[4/5 CHECK] ARRIVED IN 360-DEG %s RING: axis ~(%.3f, %+.3f) m (r_j1=%.3f m, yaw_j1=%+.1f deg)",
            is_upright ? "UPRIGHT WRAP" : "CUROBO REACH", ax_est, ay_est, r_j1, yaw_j1_deg);
          return "arrived";
        }
        // Under `mission_pick` (invoked by mission_node after costmap-safe approach), NEVER execute costmap-blind
        // `approach()` / `/cmd_vel` into adjacent walls or trash (real 20261210-162400 target_2: side-reach goto_target
        // spun chassis +85 -> +162 deg into NW wall & carton). Return `pick_out_of_reach` + measured 3D `pick_object_`
        // so `mission_node` repositions safely with full costmap/wall/trash checks!
        if (run_mission_pick_) {
          pick_object_ = json{{"frame", "base_link"}, {"x_m", ax_est}, {"y_m", ay_est}, {"z_m", gz},
            {"height_m", gp.obj_h}, {"upright", is_upright}, {"gpt_posture", gpt_posture_},
            {"width_class", gpt_width_class_}, {"transparent", gpt_transparent_},
            {"ray_plane_3d", gpt_used_ray_plane_}, {"footprint_x_m", ax_est}, {"footprint_y_m", ay_est}};
          if (!is_upright && gpt_axis_odom_ok_) {
            pick_object_["axis_yaw_rad"] = fold_axis(gpt_axis_yaw_odom_ - odom_snap.yaw);
          } else if (!is_upright && obj_pts_odom_.size() >= 8) {
            std::vector<std::array<double, 2>> xy_b;
            xy_b.reserve(obj_pts_odom_.size());
            for (const auto & q : obj_pts_odom_) {
              const double qx = q[0] - odom_snap.x, qy = q[1] - odom_snap.y;
              xy_b.push_back({std::cos(odom_snap.yaw) * qx + std::sin(odom_snap.yaw) * qy,
                              -std::sin(odom_snap.yaw) * qx + std::cos(odom_snap.yaw) * qy});
            }
            const auto fp = footprint_pca(xy_b);
            if (fp.ok) {pick_object_["axis_yaw_rad"] = fp.axis_yaw;}
          }
          pick_reject_reason_ = ik_reject_why;
          rec.note = "mission_pick out of reach (" + ik_reject_why + ") -> delegating costmap reposition to mission_node";
          RCLCPP_WARN(
            get_logger(), "[동작 확인] %s (grasp (%.3f, %+.3f) m, r_j1=%.3f m, yaw_j1=%+.1f deg)",
            rec.note.c_str(), ax_est, ay_est, r_j1, yaw_j1_deg);
          return "pick_out_of_reach";
        }
        // IK/reach rejected this base pose: NEVER let generic close&&aligned below approve it!
        // If too far (`r_j1 > r_hi`) while `range_m` is near `run_standoff_`, tighten `run_standoff_` so `approach()`
        // actually advances into the `[0.265..0.295] m` IK sweet spot; if already dead-ahead & too close to advance,
        // terminate cleanly with `pick_out_of_reach` so `mission_node` repositions instead of zero-motion looping.
        // lying item rejected beyond 0.305 m: pull in too, so the base advances to where >= 35 deg arcs exist for every
        // yaw (RAG v7 sweep: all yaws to 0.33 m, 0.35 m none) instead of answering pick_out_of_reach from the same spot
        if (r_j1 > r_hi || (!is_upright && r_j1 > 0.305)) {
          const double want_r = is_upright ? 0.265 : 0.295;
          const double pull_in = std::max(0.035, r_j1 - want_r);
          run_standoff_ = std::max(standoff_min_m_, std::min(run_standoff_, rec.m.range_m - pull_in));
        }
        if (std::abs(rec.m.bearing_deg) <= arrive_angle_deg_ && rec.m.range_m <= run_standoff_ + 0.008) {
          pick_reject_reason_ = ik_reject_why;
          rec.note = "IK rejected at standoff (" + ik_reject_why + ") and forward approach cannot improve";
          RCLCPP_WARN(get_logger(), "[집기 보류] 도달 범위 밖 | %s", rec.note.c_str());
          return "pick_out_of_reach";
        }
      }
      if (!pick_requested_ || pick_mode_ != "curobo_rag_arc") {
        if (close && aligned) {
          rec.note = "arrived (depth)";
          RCLCPP_DEBUG(get_logger(), "[4/5 CHECK] ARRIVED: within %.2f m and %.0f deg",
            run_standoff_ + arrive_tolerance(), arrive_angle_deg_);
          if (pick_requested_) {store_target_at(rec.m, info, odom_snap);}
          return "arrived";
        }
        if (action == "arrived" && close) {
          rec.note = "arrived (model + depth)";
          RCLCPP_DEBUG(get_logger(), "[4/5 CHECK] ARRIVED: model says arrived, depth agrees");
          if (pick_requested_) {store_target_at(rec.m, info, odom_snap);}
          return "arrived";
        }
      }
      if (action == "arrived") {
        RCLCPP_WARN(get_logger(), "[도착 확인] 거리 센서와 판단이 달라 이동을 계속합니다");
      }
      if (run_mission_pick_) {
        pick_reject_reason_ = rec.m.depth_valid ? "mission_pick_base_blocked" : "no_depth_at_target";
        rec.note = "mission_pick blocks unverified base motion (" + pick_reject_reason_ + ")";
        RCLCPP_WARN(get_logger(), "[동작 보류] 안전 확인 결과 이번 동작을 실행하지 않았습니다.");
        return rec.m.depth_valid ? "pick_out_of_reach" : "pick_unmeasured";
      }
      if (!enable_base_) {
        rec.note = "base disabled";
        RCLCPP_WARN(get_logger(), "[명령 거부] 베이스 이동이 비활성화되어 있습니다");
        return "rejected";
      }
      if (!rec.m.depth_valid) {
        // No depth at the target pixel: just face it and look again.
        rec.cmd_turn_deg = std::clamp(rec.m.bearing_deg, -max_angle_deg_, max_angle_deg_);
        rec.note = "no depth at target, turn only";
        RCLCPP_WARN(get_logger(), "[거리 미확인] 전진 없이 방향만 %+.1f도 조정합니다", rec.cmd_turn_deg);
        execute_base(rec.cmd_turn_deg, 0.0);
        return "continue";
      }
      return approach(rec, info, depth, odom_snap);
    }

    if (action == "search") {
      if (run_mission_pick_) {
        rec.note = "mission_pick: no target visible in wrist view -> not_found (0 base turn)";
        RCLCPP_WARN(get_logger(), "[동작 보류] 안전 확인 결과 이번 동작을 실행하지 않았습니다.");
        return "not_found";
      }
      if (!enable_base_) {
        RCLCPP_WARN(get_logger(), "[명령 거부] 베이스 이동이 비활성화되어 있습니다");
        return "rejected";
      }
      const double a = out.at("angle_deg").get<double>();
      const double turn = (a < 0 ? -1.0 : 1.0) * search_angle_deg_;
      rec.cmd_turn_deg = turn;
      RCLCPP_DEBUG(get_logger(), "[동작 승인] search: turn %+.1f deg", turn);
      execute_base(turn, 0.0);
      return "continue";
    }

    if (action == "not_found") {
      RCLCPP_WARN(get_logger(), "[탐색 종료] 대상을 찾지 못했습니다");
      return "not_found";
    }
    if (action == "hold") {
      rec.note = "HOLD: ambiguous (>=2 candidates) or absent target -> motion blocked";
      RCLCPP_WARN(get_logger(), "[동작 보류] 대상이 모호하거나 보이지 않아 이동을 차단합니다");
      stop_base();
      return "hold_blocked";
    }

    // single-shot actions
    const double distance = out.at("distance_m");
    const double angle = out.at("angle_deg");
    const std::string pose = out.at("arm_pose");
    const std::string gripper = out.at("gripper");
    std::vector<std::string> reasons;
    if (action == "move") {
      if (run_mission_pick_) {reasons.push_back("mission_pick blocks blind base move");}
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
      RCLCPP_WARN(get_logger(), "[명령 거부] 동작=%s | 사유=%s", action.c_str(), joined.c_str());
      return "rejected";
    }
    RCLCPP_DEBUG(get_logger(), "[동작 승인] %s", action.c_str());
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
    RCLCPP_DEBUG(get_logger(), "[동작 실행] stop");
    return "stopped";
  }

  // ------------------------------------------------------------------ approach (robot side)
  // Fix the measured target in the odom frame and let the robot drive to it. Only depth is used
  // while driving (obstacle watch); GPT is not called until the robot stops.
  std::string approach(
    StepRecord & rec, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    const OdomPose & odom_snap)
  {
    // Object size was already measured from this frame in decide_and_execute() using the same single `odom_snap`.
    store_target_at(rec.m, info, odom_snap);

    const double clearance = center_clearance(depth, info);
    if (std::abs(rec.m.bearing_deg) <= turn_only_above_deg_ && clearance > 0 &&
      clearance < rec.m.range_m - obstacle_margin_m_ && clearance < rec.m.range_m - run_standoff_)
    {
      rec.note = "로봇과 대상 사이에 장애물이 있습니다";
      RCLCPP_WARN(
        get_logger(), "[장애물 감지] 거리=%.2fm | 대상까지=%.2fm", clearance,
        rec.m.range_m);
      return "blocked";
    }
    rec.cmd_turn_deg = rec.m.bearing_deg;
    rec.cmd_forward_m = std::max(0.0, rec.m.range_m - run_standoff_);
    RCLCPP_DEBUG(
      get_logger(), "[동작 승인] approach: target fixed at odom (%.3f, %.3f), %.3f m away, "
      "stop at %.2f m", target_x_, target_y_, rec.m.range_m, run_standoff_);
    if (dry_run_) {
      RCLCPP_DEBUG(get_logger(), "[시험 모드] 로봇을 %.2fm까지 접근시킬 예정입니다", run_standoff_);
      return "dry_run";
    }
    // If the arm was turned sideways (`|joint1| > 9 deg`, e.g. after a side-reach arrival), center it to `pose_look`
    // BEFORE rotating/driving the base toward `(target_x_, target_y_)` so the arm never sweeps into a standing target
    // and the wrist camera faces dead-ahead when the base stops at `run_standoff_`!
    if (wrist_camera_mode_ && enable_arm_) {
      const auto q_cur = current_arm_q();
      if (std::abs(q_cur[0] - FactrioKinematics::kPoseLookRad[0]) > 0.16) {
        smooth_align_arm_to(FactrioKinematics::kPoseLookRad, 2.20, "center arm before base approach");
      }
    }
    if (!approach_client_->wait_for_action_server(2000ms)) {
      // Seamless local closed-loop fallback on /odom + /cmd_vel when approach_controller_node is not running
      const bool turn_only = std::abs(rec.m.bearing_deg) > turn_only_above_deg_;
      const double step_turn = std::clamp(rec.m.bearing_deg, -max_angle_deg_, max_angle_deg_);
      const double step_fwd = turn_only ? 0.0 : std::clamp(rec.cmd_forward_m, 0.0, max_step_distance_m_);
      rec.cmd_turn_deg = step_turn;
      rec.cmd_forward_m = step_fwd;
      rec.note += (rec.note.empty() ? "" : "; ") + std::string("direct /cmd_vel+/odom fallback");
      RCLCPP_DEBUG(
        get_logger(),
        "[동작 실행] %s not running -> direct closed-loop base fallback (turn %+.1f deg, drive %.3f m)",
        approach_action_.c_str(), step_turn, step_fwd);
      execute_base(step_turn, step_fwd);
      return "continue";
    }

    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = target_x_;
    goal.target.point.y = target_y_;
    goal.standoff_m = run_standoff_;
    goal.camera_offset_m = wrist_camera_mode_ ? 0.0 : camera_offset_m_;
    auto gh_future = approach_client_->async_send_goal(goal);
    if (gh_future.wait_for(3s) != std::future_status::ready || !gh_future.get()) {
      throw std::runtime_error("approach goal rejected or not acknowledged");
    }
    auto gh = gh_future.get();
    auto result_future = approach_client_->async_get_result(gh);
    RCLCPP_DEBUG(get_logger(), "[진행] 로봇 접근 시작 | 깊이 영상으로 장애물 감시");

    const auto approach_timer = ros_timer();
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
              get_logger(), "[주행 감시] 통로 장애물 %.3fm (%d픽셀) | 대상 예상 거리=%.3fm | "
              "연속 감지=%d/%d회", c, n_px, expected, obstacle_streak, obstacle_frames_);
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
        RCLCPP_WARN(get_logger(), "[이동 중단] 접근 취소 | 사유=%s", stop_reason.c_str());
        approach_client_->async_cancel_goal(gh);
        result_future.wait_for(3s);
        break;
      }
      if (approach_timer.expired(motion_timeout_s_ * 3)) {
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
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] robot: %s, %s, camera->target %.3f m (odom), %.2f s",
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
        get_logger(), "[정지 거리 조정] 요청=%.3fm | 적용=%.3fm (허용 %.2f~%.2fm)",
        requested, clamped, standoff_min_m_, standoff_max_m_);
    } else {
      RCLCPP_DEBUG(get_logger(), "[정지 거리] from instruction: %.3f m", clamped);
    }
  }

  // A pick needs the object inside the arm's reachable band, so it stops tighter than a plain go-to.
  double arrive_tolerance() const
  {
    return pick_requested_ ? pick_arrive_tolerance_m_ : arrive_tolerance_m_;
  }

  std::array<double, 4> current_arm_q() const
  {
    std::lock_guard<std::mutex> lock(js_mutex_);
    return (arm_seen_mask_ == 0xF) ? arm_q_ : FactrioKinematics::kPoseLookRad;
  }

  OdomPose read_fresh_odom()
  {
    OdomPose p;
    p.ok = odom_fresh(p.x, p.y, p.yaw);
    if (!p.ok) {p.x = 0.0; p.y = 0.0; p.yaw = 0.0;}
    return p;
  }

  // Fix the measured target point (object surface) in the odom frame using a single verified OdomPose snapshot.
  void store_target_at(
    const TargetMeasure & m, const sensor_msgs::msg::CameraInfo & info, const OdomPose & odom_snap)
  {
    if (!odom_snap.ok && !dry_run_) {
      throw std::runtime_error("odometry is stale; cannot fix the target in the odom frame");
    }
    const double ox = odom_snap.x, oy = odom_snap.y, oyaw = odom_snap.yaw;
    double fwd = 0.0;
    double left = 0.0;
    if (wrist_camera_mode_) {
      const double obj_h_est = (obj_top_base_ > 0 ? obj_top_base_ : 0.05) - floor_z_base_m_;
      const bool is_upright = pick_requested_ && effective_is_upright(obj_h_est);
      const bool has_blob_ctr = pick_requested_ && (std::abs(obj_x_base_) + std::abs(obj_y_base_) > 0.05);
      // For upright items, resolve_pick_grasp_base() shifts radially outward from the measured front skin `m.base_{x,y}_m`
      // (and overrides with `obj_top_odom_` when the top face is visible); lying items store the 3D blob centroid
      // across all 360-deg turret angles (including side reach where `obj_x_base_ < 0`).
      fwd = (has_blob_ctr && !is_upright) ? obj_x_base_ : m.base_x_m;
      left = (has_blob_ctr && !is_upright) ? obj_y_base_ : m.base_y_m;
      target_z_base_ = m.base_z_m;
    } else {
      const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
      const double x_cam = pick_requested_ ? obj_x_cam_ : (m.u_px - cx) * m.z_m / fx;
      fwd = camera_offset_m_ + m.z_m;
      left = camera_y_m_ - x_cam;
      target_y_cam_ = (m.v_px - cy) * m.z_m / fy;
    }
    target_x_ = ox + std::cos(oyaw) * fwd - std::sin(oyaw) * left;
    target_y_ = oy + std::sin(oyaw) * fwd + std::cos(oyaw) * left;
    has_target_ = true;
  }

  void store_target(const TargetMeasure & m, const sensor_msgs::msg::CameraInfo & info)
  {
    store_target_at(m, info, read_fresh_odom());
  }

  // Physical cross-section priors [m]: {width_m, lying_axis_h_m, lying_top_h_m}
  static std::array<double, 3> width_class_prior_m(const std::string & cls)
  {
    if (cls == "can") {return {0.053, 0.027, 0.054};}
    if (cls == "pet_body") {return {0.055, 0.028, 0.056};}
    // Even when grasping a lying bottle's neck, the body holds the neck axis ~27 mm off the floor!
    if (cls == "pet_neck") {return {0.035, 0.027, 0.045};}
    if (cls == "carton") {return {0.048, 0.025, 0.050};}
    return {0.054, 0.027, 0.054};
  }

  static double class_visible_len_75pct_m(const std::string & cls)
  {
    if (cls == "pet_body" || cls == "pet_neck" || cls == "bottle_neck") {return 0.142;}   // 75% of ~190 mm PET bottle
    if (cls == "can" || cls == "can_body" || cls == "carton") {return 0.090;}             // 75% of ~120 mm can / carton
    return 0.090;
  }

  bool is_transparent_like() const
  {
    return gpt_transparent_ || gpt_width_class_ == "pet_body" || gpt_width_class_ == "pet_neck";
  }

  bool effective_is_upright(double obj_h) const
  {
    if (gpt_posture_ == "lying" && obj_h < 0.088) {return false;}
    if (gpt_posture_ == "upright" && (obj_h >= 0.045 || is_transparent_like())) {return true;}
    return obj_h >= 0.068;
  }

  // Analytical 3D Wrist-TF RGB ray intersection with horizontal plane `z_base = plane_z_m` in `base_link`.
  std::optional<std::array<double, 3>> wrist_ray_plane_base3d(
    double u_norm, double v_norm, double plane_z_m,
    const sensor_msgs::msg::CameraInfo & info, int cols, int rows,
    const std::array<double, 4> & q_arm, double * z_opt_out = nullptr) const
  {
    if (!wrist_camera_mode_ || u_norm < 0.0 || u_norm > 1.0 || v_norm < 0.0 || v_norm > 1.0) {
      return std::nullopt;
    }
    const auto cam = FactrioKinematics::wristColorOpticalPose(q_arm);
    const double u_px = u_norm * static_cast<double>(cols);
    const double v_px = v_norm * static_cast<double>(rows);
    const double y_hat = (v_px - info.k[5]) / info.k[4];
    const double r_z = -std::sin(cam.pitch_rad) - y_hat * std::cos(cam.pitch_rad);
    if (r_z >= -0.08) {return std::nullopt;}
    const double z_opt = (plane_z_m - cam.z_m) / r_z;
    if (z_opt < 0.08 || z_opt > 1.80) {return std::nullopt;}
    if (z_opt_out) {*z_opt_out = z_opt;}
    return FactrioKinematics::wristPixelDepthToBase3d(
      u_px, v_px, z_opt, info.k[0], info.k[4], info.k[2], info.k[5], q_arm);
  }

  double estimate_local_floor_z(
    int u_px, int v_px, double ref_x_b, double ref_y_b, bool has_ref_xy,
    const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    const std::array<double, 4> & q_arm) const
  {
    double local_floor_z = floor_z_base_m_;
    if (!wrist_camera_mode_) {return local_floor_z;}
    const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
    std::vector<double> ring_zs;
    ring_zs.reserve(256);
    for (int y = std::max(0, v_px - 65); y <= std::min(depth.rows - 1, v_px + 65); y += 3) {
      for (int x = std::max(0, u_px - 85); x <= std::min(depth.cols - 1, u_px + 85); x += 3) {
        const uint16_t d = depth.at<uint16_t>(y, x);
        if (d < 120) {continue;}
        const auto pb = FactrioKinematics::wristPixelDepthToBase3d(x, y, d * 0.001, fx, fy, cx, cy, q_arm);
        if (has_ref_xy) {
          const double r_xy = std::hypot(pb[0] - ref_x_b, pb[1] - ref_y_b);
          if (r_xy >= 0.085 && r_xy <= 0.160) {ring_zs.push_back(pb[2]);}
        } else if (std::abs(pb[2] - floor_z_base_m_) <= 0.035) {
          ring_zs.push_back(pb[2]);
        }
      }
    }
    if (ring_zs.size() >= 12) {
      const size_t k15 = ring_zs.size() * 15 / 100;
      std::nth_element(ring_zs.begin(), ring_zs.begin() + static_cast<long>(k15), ring_zs.end());
      local_floor_z = ring_zs[k15];
    }
    return local_floor_z;
  }

  // Repairs stereo IR see-through / dropout on clear PET bottles via live Wrist-TF 3D ray-plane geometry.
  void apply_gpt_hybrid_ray_plane(
    double u_norm, double v_norm,
    const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    TargetMeasure & m)
  {
    const auto q_arm = current_arm_q();
    const auto prior = width_class_prior_m(gpt_width_class_);
    double ref_x = m.base_x_m, ref_y = m.base_y_m;
    bool has_ref = m.depth_valid;
    if (!has_ref) {
      if (const auto p0 = wrist_ray_plane_base3d(u_norm, v_norm, floor_z_base_m_, info, depth.cols, depth.rows, q_arm)) {
        ref_x = (*p0)[0];
        ref_y = (*p0)[1];
        has_ref = true;
      }
    }
    const double local_floor_z = estimate_local_floor_z(m.u_px, m.v_px, ref_x, ref_y, has_ref, info, depth, q_arm);
    const bool depth_is_floor_seethrough = m.depth_valid && (m.base_z_m - local_floor_z) < 0.013;

    if (!m.depth_valid || (depth_is_floor_seethrough && (is_transparent_like() || gpt_posture_ == "lying"))) {
      // First check if a slightly wider window around `(u_px, v_px)` has genuine above-floor object surface pixels
      const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
      std::vector<uint16_t> surf_vals;
      const int win = gpt_posture_ == "upright" ? 16 : 9;
      const int v_lo = gpt_posture_ == "upright" ? std::max(0, m.v_px - 45) : std::max(0, m.v_px - win);
      const int v_hi = gpt_posture_ == "upright" ? std::min(depth.rows - 1, m.v_px + 45) : std::min(depth.rows - 1, m.v_px + win);
      for (int y = v_lo; y <= v_hi; ++y) {
        for (int x = std::max(0, m.u_px - win); x <= std::min(depth.cols - 1, m.u_px + win); ++x) {
          const uint16_t d = depth.at<uint16_t>(y, x);
          if (d < 110) {continue;}
          const auto pb = FactrioKinematics::wristPixelDepthToBase3d(x, y, d * 0.001, fx, fy, cx, cy, q_arm);
          const double h = pb[2] - local_floor_z;
          if (h >= 0.016 && h <= 0.220) {surf_vals.push_back(d);}
        }
      }
      if (surf_vals.size() >= 8) {
        std::nth_element(surf_vals.begin(), surf_vals.begin() + surf_vals.size() / 2, surf_vals.end());
        m.z_m = surf_vals[surf_vals.size() / 2] * 0.001;
        const auto pb = FactrioKinematics::wristPixelDepthToBase3d(m.u_px, m.v_px, m.z_m, fx, fy, cx, cy, q_arm);
        m.base_x_m = pb[0];
        m.base_y_m = pb[1];
        m.base_z_m = pb[2];
        m.range_m = std::hypot(pb[0], pb[1]);
        m.bearing_deg = deg(std::atan2(pb[1], pb[0]));
        m.depth_valid = true;
        return;
      }
      if (gpt_posture_ != "upright") {
        double z_opt = 0.0;
        const double plane_z = local_floor_z + prior[1];
        if (const auto pr = wrist_ray_plane_base3d(u_norm, v_norm, plane_z, info, depth.cols, depth.rows, q_arm, &z_opt)) {
          m.z_m = z_opt;
          m.base_x_m = (*pr)[0];
          m.base_y_m = (*pr)[1];
          m.base_z_m = (*pr)[2];
          m.range_m = std::hypot((*pr)[0], (*pr)[1]);
          m.bearing_deg = deg(std::atan2((*pr)[1], (*pr)[0]));
          m.depth_valid = true;
          gpt_used_ray_plane_ = true;
        }
      }
    }
  }

  // Reconstructs 3D axis & centerline grasp point in odom from GPT's `axis_u1..v2` + `(target_u, target_v)` rays.
  void update_gpt_3d_axis_and_center(
    const TargetMeasure & m, double local_floor_z,
    const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    const std::array<double, 4> & q_arm, const OdomPose & odom_snap)
  {
    gpt_axis_odom_ok_ = false;
    gpt_center_odom_ok_ = false;
    if (!wrist_camera_mode_ || gpt_posture_ == "upright" || (!odom_snap.ok && !dry_run_)) {return;}
    const double ox = odom_snap.x, oy = odom_snap.y, oyaw = odom_snap.yaw;
    const auto prior = width_class_prior_m(gpt_width_class_);
    const double plane_z = local_floor_z + prior[1];
    const double u_t = (static_cast<double>(m.u_px) + 0.5) / static_cast<double>(depth.cols);
    const double v_t = (static_cast<double>(m.v_px) + 0.5) / static_cast<double>(depth.rows);
    const auto pt_opt = wrist_ray_plane_base3d(u_t, v_t, plane_z, info, depth.cols, depth.rows, q_arm);
    std::array<double, 2> ctr_b{
      pt_opt ? (*pt_opt)[0] : m.base_x_m,
      pt_opt ? (*pt_opt)[1] : m.base_y_m};

    if (gpt_axis_uv_[0] >= 0.0 && gpt_axis_uv_[1] >= 0.0 &&
      gpt_axis_uv_[2] >= 0.0 && gpt_axis_uv_[3] >= 0.0 &&
      std::hypot(gpt_axis_uv_[2] - gpt_axis_uv_[0], gpt_axis_uv_[3] - gpt_axis_uv_[1]) >= 0.05)
    {
      const auto p1 = wrist_ray_plane_base3d(
        gpt_axis_uv_[0], gpt_axis_uv_[1], plane_z, info, depth.cols, depth.rows, q_arm);
      const auto p2 = wrist_ray_plane_base3d(
        gpt_axis_uv_[2], gpt_axis_uv_[3], plane_z, info, depth.cols, depth.rows, q_arm);
      if (p1 && p2) {
        const double vx = (*p2)[0] - (*p1)[0], vy = (*p2)[1] - (*p1)[1];
        const double seg_len = std::hypot(vx, vy);
        if (seg_len >= 0.025) {
          const double ux = vx / seg_len, uy = vy / seg_len;
          const double axis_b = fold_axis(std::atan2(vy, vx));
          gpt_axis_yaw_odom_ = fold_axis(axis_b + oyaw);
          gpt_axis_odom_ok_ = true;
          // Project target point onto the 3D centerline and keep away from extreme tips when segment >= 70 mm
          double proj = (ctr_b[0] - (*p1)[0]) * ux + (ctr_b[1] - (*p1)[1]) * uy;
          if (seg_len >= 0.070) {
            proj = std::clamp(proj, 0.22 * seg_len, 0.78 * seg_len);
          } else {
            proj = std::clamp(proj, 0.0, seg_len);
          }
          ctr_b[0] = (*p1)[0] + proj * ux;
          ctr_b[1] = (*p1)[1] + proj * uy;
        }
      }
    }
    const double c = std::cos(oyaw), s = std::sin(oyaw);
    gpt_center_odom_x_ = ox + c * ctr_b[0] - s * ctr_b[1];
    gpt_center_odom_y_ = oy + s * ctr_b[0] + c * ctr_b[1];
    gpt_center_odom_ok_ = true;
  }

  // Measure the object to pick and set the stop distance so its axis lands at grasp_x_m.
  // False = hold the pick (the pixel is not on a floor-standing object).
  bool update_pick_size(
    StepRecord & rec, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    const OdomPose & odom_snap)
  {
    if (!measure_object_size(rec.m, info, depth, odom_snap)) {
      rec.note = "pick held: target pixel is not on a floor-standing object";
      RCLCPP_WARN(get_logger(), "[집기 보류] 대상 크기를 측정하지 못했습니다");
      return false;
    }
    const double cam_off = wrist_camera_mode_ ? 0.0 : camera_offset_m_;
    const double obj_h = obj_top_base_ - floor_z_base_m_;
    const bool is_upright = effective_is_upright(obj_h);
    const double target_grasp_x = is_upright ? grasp_x_upright_m_ : grasp_x_m_;
    run_standoff_ = std::max(standoff_min_m_, target_grasp_x - cam_off - obj_radius_);
    RCLCPP_DEBUG(
      get_logger(),
      "[집기] %s object radius %.3f m, top %.3f m (h=%.3f m) -> target_x %.3f m, approach standoff %.3f m",
      is_upright ? "UPRIGHT" : "LYING/CRUSHED",
      obj_radius_, obj_top_base_, obj_h, target_grasp_x, run_standoff_);
    return true;
  }

  // Object width (-> radius) and top height from the depth image at the target pixel.
  bool measure_object_size(
    const TargetMeasure & m, const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth,
    const OdomPose & odom_snap)
  {
    obj_top_ok_ = false;
    obj_top_pts_odom_.clear();
    obj_top_cut_ = false;
    obj_major_len_m_ = 0.0;
    if (!m.depth_valid) {return true;}
    constexpr int step_mm = 14;             // max depth jump between neighbouring object pixels
    constexpr int span_mm = 95;             // max depth spread from the target (object size bound)
    constexpr double floor_h = 0.009;       // 9 mm above LOCAL carpet plane -> detects crushed cans without leaking!
    constexpr double stands_h = 0.038;      // the region must come down to this height
    constexpr double max_xy_radius_m = 0.105;  // spatial bound around target prevents floor flood-fill leak!
    const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
    const int z_mm = static_cast<int>(m.z_m * 1000);
    const auto q_arm = current_arm_q();

    auto point_base = [&](int x, int y, int d) -> std::array<double, 3> {
        const double dm = d / 1000.0;
        if (wrist_camera_mode_) {
          return FactrioKinematics::wristPixelDepthToBase3d(x, y, dm, fx, fy, cx, cy, q_arm);
        }
        return {
          camera_offset_m_ + dm,
          camera_y_m_ - (x - cx) * dm / fx,
          floor_z_base_m_ + camera_height_m_ - (y - cy) * dm / fy};
      };

    // Estimate local floor Z right around `(m.base_x_m, m.base_y_m)` to cancel 1-2 deg wrist servo sag bias!
    const double local_floor_z = estimate_local_floor_z(
      m.u_px, m.v_px, m.base_x_m, m.base_y_m, true, info, depth, q_arm);
    update_gpt_3d_axis_and_center(m, local_floor_z, info, depth, q_arm, odom_snap);
    const auto prior = width_class_prior_m(gpt_width_class_);

    auto apply_transparent_fallback = [&]() -> bool {
        if (!wrist_camera_mode_ || (!gpt_used_ray_plane_ && !is_transparent_like() && gpt_posture_ == "none")) {
          return false;
        }
        if (gpt_center_odom_ok_ && (odom_snap.ok || dry_run_)) {
          const double dx = gpt_center_odom_x_ - odom_snap.x, dy = gpt_center_odom_y_ - odom_snap.y;
          obj_x_base_ = std::cos(odom_snap.yaw) * dx + std::sin(odom_snap.yaw) * dy;
          obj_y_base_ = -std::sin(odom_snap.yaw) * dx + std::cos(odom_snap.yaw) * dy;
        } else {
          obj_x_base_ = m.base_x_m;
          obj_y_base_ = m.base_y_m;
        }
        obj_radius_ = std::clamp(0.5 * prior[0], 0.014, 0.032);
        obj_top_base_ = local_floor_z + (gpt_posture_ == "upright" ? 0.160 : prior[2]);
        obj_top_ok_ = false;
        obj_pts_odom_.clear();
        obj_x_cam_ = camera_y_m_ - obj_y_base_;
        RCLCPP_DEBUG(
          get_logger(),
          "[집기] hybrid 3D (GPT RGB %s/%s + wrist-TF ray-plane): centre (%.3f, %+.3f) m, radius %.3f m, top %.3f m",
          gpt_posture_.c_str(), gpt_width_class_.c_str(), obj_x_base_, obj_y_base_, obj_radius_, obj_top_base_);
        return true;
      };

    auto height_above_floor = [&](const std::array<double, 3> & pb) {
        return pb[2] - local_floor_z;
      };
    // an item touching a wall grew into it (Isaac 12-10: a lying carton measured 9..165 mm tall -> "upright"):
    // drop points on the wall face (wall line from wall-height points, wall_grasp.hpp)
    // window 0.35 m: on the first look the target pixel can land on the wall itself (Isaac 12-10, 0.369 m estimate
    // -> base crept to r_j1 0.225 m)
    const WallLine meas_wall = wall_face_exclude_ ? fit_wall_near(m.base_x_m, m.base_y_m, q_arm, 0.35) : WallLine{};
    int wall_px = 0;
    auto usable = [&](int x, int y, int & d) {
        d = depth.at<uint16_t>(y, x);
        if (d == 0 || std::abs(d - z_mm) >= span_mm) {return false;}
        const auto pb = point_base(x, y, d);
        if (std::hypot(pb[0] - m.base_x_m, pb[1] - m.base_y_m) > max_xy_radius_m) {return false;}
        if (meas_wall.ok && meas_wall.dist(pb[0], pb[1]) < 0.006) {
          ++wall_px;
          return false;
        }
        return height_above_floor(pb) > floor_h;
      };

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
    if (meas_wall.ok) {
      RCLCPP_DEBUG(get_logger(), "[PICK/WALL] wall %.0f mm from the target: its face is excluded from the object",
        1000.0 * meas_wall.dist(m.base_x_m, m.base_y_m));
    }
    if (stack.empty()) {
      if (apply_transparent_fallback()) {return true;}
      RCLCPP_WARN(get_logger(), "[집기 보류] 대상 위치에서 바닥 외 물체 픽셀을 찾지 못했습니다");
      return false;
    }

    double y_min_b = 1e9, y_max_b = -1e9, h_min = 1e9, h_max = -1e9;
    std::vector<std::array<double, 2>> pts_xy_b;
    std::vector<double> pts_h;
    pts_xy_b.reserve(512);
    int top_row = depth.rows, bottom_row = -1;
    size_t n = 0;
    while (!stack.empty()) {
      const cv::Point p = stack.back();
      stack.pop_back();
      const int d = depth.at<uint16_t>(p.y, p.x);
      const auto pb = point_base(p.x, p.y, d);
      const double h = height_above_floor(pb);
      y_min_b = std::min(y_min_b, pb[1]);
      y_max_b = std::max(y_max_b, pb[1]);
      h_min = std::min(h_min, h);
      h_max = std::max(h_max, h);
      pts_xy_b.push_back({pb[0], pb[1]});
      pts_h.push_back(h);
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

    const double width = y_max_b - y_min_b;
    // 2D PCA for lying / crushed cans, PET bottles, and paper packs -> narrow cross-section width!
    double minor_wid = width;
    double major_len = width;
    if (pts_xy_b.size() >= 8) {
      double mx = 0.0, my = 0.0;
      for (const auto & xy : pts_xy_b) {mx += xy[0]; my += xy[1];}
      mx /= static_cast<double>(pts_xy_b.size());
      my /= static_cast<double>(pts_xy_b.size());
      double cxx = 0.0, cxy = 0.0, cyy = 0.0;
      for (const auto & xy : pts_xy_b) {
        const double dx = xy[0] - mx, dy = xy[1] - my;
        cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
      }
      const double yaw_maj = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
      const double cm = std::cos(yaw_maj), sm = std::sin(yaw_maj);
      double p_maj_lo = 1e9, p_maj_hi = -1e9, p_min_lo = 1e9, p_min_hi = -1e9;
      for (const auto & xy : pts_xy_b) {
        const double pmaj = xy[0] * cm + xy[1] * sm;
        const double pmin = -xy[0] * sm + xy[1] * cm;
        p_maj_lo = std::min(p_maj_lo, pmaj); p_maj_hi = std::max(p_maj_hi, pmaj);
        p_min_lo = std::min(p_min_lo, pmin); p_min_hi = std::max(p_min_hi, pmin);
      }
      major_len = p_maj_hi - p_maj_lo;
      minor_wid = p_min_hi - p_min_lo;
      obj_x_base_ = mx;
      obj_y_base_ = my;
    } else {
      obj_x_base_ = m.base_x_m;
      obj_y_base_ = 0.5 * (y_min_b + y_max_b);
    }
    {
      // footprint in odom: the base may still move before do_pick() checks the jaw orientation
      obj_pts_odom_.clear();
      if (pts_xy_b.size() >= 8 && (odom_snap.ok || dry_run_)) {
        const double c = std::cos(odom_snap.yaw), sn = std::sin(odom_snap.yaw);
        obj_pts_odom_.reserve(pts_xy_b.size());
        for (const auto & q : pts_xy_b) {
          obj_pts_odom_.push_back({odom_snap.x + c * q[0] - sn * q[1], odom_snap.y + sn * q[0] + c * q[1]});
        }
      }
    }
    const bool cut_bottom = bottom_row >= depth.rows - 2;
    obj_major_len_m_ = major_len;
    RCLCPP_DEBUG(
      get_logger(), "[집기] depth size: %zu px, span_y %.3f m (PCA %.3fx%.3f m), height %.3f..%.3f m above floor "
      "(rows %d..%d%s)", n, width, major_len, minor_wid, h_min, h_max, top_row, bottom_row,
      cut_bottom ? ", bottom cut off" : "");
    if (h_min > stands_h && !cut_bottom) {
      if (apply_transparent_fallback()) {return true;}
      RCLCPP_WARN(
        get_logger(), "[집기] region at the target does not reach the floor (lowest %.3f m): "
        "pixel is not on a floor-standing object", h_min);
      return false;
    }
    // On transparent lying bottles, keep GPT's 3D centerline waist instead of a cap-only or half-blob depth centroid!
    if (is_transparent_like() && gpt_posture_ == "lying" && gpt_center_odom_ok_) {
      if (odom_snap.ok || dry_run_) {
        const double dx = gpt_center_odom_x_ - odom_snap.x, dy = gpt_center_odom_y_ - odom_snap.y;
        obj_x_base_ = std::cos(odom_snap.yaw) * dx + std::sin(odom_snap.yaw) * dy;
        obj_y_base_ = -std::sin(odom_snap.yaw) * dx + std::cos(odom_snap.yaw) * dy;
      }
      obj_radius_ = std::clamp(0.5 * prior[0], 0.014, 0.032);
      obj_top_base_ = std::max(h_max, prior[2]) + floor_z_base_m_;
      obj_top_ok_ = false;
      obj_x_cam_ = camera_y_m_ - obj_y_base_;
      RCLCPP_DEBUG(
        get_logger(), "[집기] transparent lying bottle: using GPT 3D centerline (%.3f, %+.3f) m (top z %.3f m)",
        obj_x_base_, obj_y_base_, obj_top_base_);
      return true;
    }
    obj_radius_ = std::clamp(minor_wid / 2.0, 0.014, 0.032);
    obj_top_base_ = h_max + floor_z_base_m_;
    {
      // top face (within 15 mm of the highest point): for a standing item its centre is the item's axis (carton top,
      // PET cap). The all-points centroid sits between the front face and the top, and the old +34 mm front-skin
      // shift then reached past the centre and tipped a standing carton over (Isaac 2026-12-08)
      double sx = 0.0, sy = 0.0;
      int nt = 0;
      std::vector<std::array<double, 2>> top_xy_b;
      for (size_t i = 0; i < pts_h.size(); ++i) {
        if (pts_h[i] >= h_max - 0.015) {
          sx += pts_xy_b[i][0];
          sy += pts_xy_b[i][1];
          ++nt;
          top_xy_b.push_back(pts_xy_b[i]);
        }
      }
      obj_top_ok_ = false;
      obj_top_pts_odom_.clear();
      if (nt >= 15 && top_row > 1 && (odom_snap.ok || dry_run_)) {
        // Use minimum-area bounding box midpoint ONLY on rectangular cartons so partial circular arcs on cans/PET
        // caps keep their unbiased centroid while carton near-corner pixel-density skew is removed.
        const bool rect_top = (gpt_width_class_ == "carton");
        const auto top_rect = rect_top ? upright_rect_footprint(top_xy_b, 25) : Footprint{};
        obj_top_x_base_ = (rect_top && top_rect.ok) ? top_rect.cx : (sx / nt);
        obj_top_y_base_ = (rect_top && top_rect.ok) ? top_rect.cy : (sy / nt);
        const double co = std::cos(odom_snap.yaw), so = std::sin(odom_snap.yaw);
        obj_top_odom_x_ = odom_snap.x + co * obj_top_x_base_ - so * obj_top_y_base_;
        obj_top_odom_y_ = odom_snap.y + so * obj_top_x_base_ + co * obj_top_y_base_;
        obj_top_pts_odom_.reserve(top_xy_b.size());
        for (const auto & q : top_xy_b) {
          obj_top_pts_odom_.push_back({odom_snap.x + co * q[0] - so * q[1], odom_snap.y + so * q[0] + co * q[1]});
        }
        obj_top_ok_ = true;
        RCLCPP_DEBUG(get_logger(), "[집기] top face: %d px, centre (%.3f, %+.3f) m in base_link", nt,
          obj_top_x_base_, obj_top_y_base_);
      }
    }
    obj_x_cam_ = camera_y_m_ - obj_y_base_;
    RCLCPP_DEBUG(
      get_logger(), "[집기] object centre y %+.3f m in base_link (top z %.3f m)",
      obj_y_base_, obj_top_base_);
    if (top_row <= 1) {
      obj_top_cut_ = true;
      RCLCPP_WARN(get_logger(), "[집기 주의] 물체 윗부분이 화면 밖에 있어 높이가 실제보다 작게 측정될 수 있습니다");
    }
    return true;
  }

  static bool is_pick_cmd(const std::string & inst)
  {
    std::string lower = inst;
    for (char & c : lower) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (const char * kw : {"집어", "집기", "파지", "주워", "들고", "pick", "grasp", "grab"}) {
      if (lower.find(kw) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  static bool is_place_cmd(const std::string & inst)
  {
    std::string lower = inst;
    for (char & c : lower) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (const char * kw : {"내려", "놓아", "수거함", "적재함", "통에", "넣어", "하역", "배치", "place", "bin", "drop off"}) {
      if (lower.find(kw) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  static bool is_bin_place_cmd(const std::string & inst)
  {
    std::string lower = inst;
    for (char & c : lower) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (const char * kw : {"수거함", "적재함", "통에", "하역", "bin", "drop off"}) {
      if (lower.find(kw) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  // Maps instruction text to target AprilTag ID (30=can, 31=pet_bottle, 32=paper_pack; -1=any bin tag).
  int target_bin_tag_for_instruction(const std::string & inst, std::vector<double> & nav_xyyaw_out) const
  {
    std::string lower = inst;
    for (char & c : lower) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (lower.find("캔") != std::string::npos || lower.find("can") != std::string::npos) {
      nav_xyyaw_out = bin_can_xyyaw_;
      return 30;
    }
    if (lower.find("종이") != std::string::npos || lower.find("팩") != std::string::npos ||
      lower.find("우유") != std::string::npos || lower.find("paper") != std::string::npos ||
      lower.find("pack") != std::string::npos)
    {
      nav_xyyaw_out = bin_paper_xyyaw_;
      return 32;
    }
    if (lower.find("페트") != std::string::npos || lower.find("병") != std::string::npos ||
      lower.find("pet") != std::string::npos || lower.find("bottle") != std::string::npos)
    {
      nav_xyyaw_out = bin_pet_xyyaw_;
      return 31;
    }
    nav_xyyaw_out = bin_pet_xyyaw_;  // center bin viewpoint sees all 3 North-wall bins!
    return -1;
  }

  bool get_fresh_pi_bin_tag(int desired_tag_id, double max_age_s, std::array<double, 3> & pos_base_out, int & matched_id)
  {
    std::lock_guard<std::mutex> lock(pi_mutex_);
    double best_dist = 1e9;
    bool found = false;
    for (const auto & kv : latest_bin_tags_) {
      if (desired_tag_id > 0 && kv.first != desired_tag_id) {continue;}
      if (secs_since(kv.second.rx) > max_age_s) {continue;}
      const double d = std::hypot(kv.second.pos_base[0], kv.second.pos_base[1]);
      if (d < best_dist) {
        best_dist = d;
        pos_base_out = kv.second.pos_base;
        matched_id = kv.first;
        found = true;
      }
    }
    return found;
  }

  // Step 5 (AGENTS.md mandatory): After `do_place(true)` opens jaws & retracts to `pose_look`,
  // capture a FRESH unobstructed Wrist-D435 RGB-D frame and measure 3D placement inside the bin cavity!
  // Step 5 placement check by a fresh wrist image of the bin after release + retract: GPT decides whether the
  // released item lies inside the bin. The depth count below is logged only: the bin's own walls and floor give
  // >10k points in the cavity box, so it passed with nothing released (Isaac run_1796443963: the bottle had
  // slipped out before, still "CONFIRMED 10885 pts"). Frame + raw answer saved as <time>_place.{jpg,json}.
  bool verify_bin_placement_empty_wrist(const std::string & instruction)
  {
    const auto ready_after = std::chrono::steady_clock::now() + 250ms;
    RgbdFrame::ConstSharedPtr fresh;
    try {
      fresh = wait_frame(ready_after);
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "[배치 확인 실패] 새 RGB-D 영상이 없습니다: %s", e.what());
      return false;
    }
    const cv::Mat depth = decode_depth(*fresh);
    if (depth.empty()) {return false;}
    const auto & info = fresh->camera_info;
    const double fx = info.k[0], cx = info.k[2], fy = info.k[4], cy = info.k[5];
    const auto q_arm = current_arm_q();

    int obj_pts = 0;
    double sum_x = 0.0, sum_y = 0.0, max_z = -1.0;
    for (int r = depth.rows / 6; r < (depth.rows * 5) / 6; r += 2) {
      for (int c = depth.cols / 6; c < (depth.cols * 5) / 6; c += 2) {
        const uint16_t d_mm = depth.at<uint16_t>(r, c);
        if (d_mm < 130 || d_mm > 650) {continue;}
        const double dm = d_mm / 1000.0;
        const auto pb = wrist_camera_mode_ ?
          FactrioKinematics::wristPixelDepthToBase3d(c, r, dm, fx, fy, cx, cy, q_arm) :
          std::array<double, 3>{camera_offset_m_ + dm, camera_y_m_ - (c - cx) * dm / fx,
            floor_z_base_m_ + camera_height_m_ - (r - cy) * dm / fy};
        // Bin interior cavity in `base_link` (front box when |joint1| <= 0.18, cylindrical sector when diagonal/sideways)
        const double r_j1_pt = std::hypot(pb[0] - joint1_x_m_, pb[1]);
        const double dyaw_pt = std::abs(std::remainder(std::atan2(pb[1], pb[0] - joint1_x_m_) - q_arm[0], 2.0 * M_PI));
        const bool in_bin_box = (std::abs(q_arm[0]) > 0.18) ?
          (r_j1_pt >= 0.205 && r_j1_pt <= 0.410 && dyaw_pt <= 0.48) :
          (pb[0] >= 0.165 && pb[0] <= 0.315 && std::abs(pb[1]) <= 0.115);
        if (in_bin_box &&
          pb[2] > floor_z_base_m_ + 0.008 && pb[2] < floor_z_base_m_ + 0.165)
        {
          ++obj_pts;
          sum_x += pb[0];
          sum_y += pb[1];
          max_z = std::max(max_z, pb[2]);
        }
      }
    }
    RCLCPP_DEBUG(
      get_logger(), "[배치 확인] depth (log only): %d 3D pts in the bin cavity box, centroid (%.3f, %+.3f) m, top_z %.3f m",
      obj_pts, obj_pts ? sum_x / obj_pts : 0.0, obj_pts ? sum_y / obj_pts : 0.0, max_z);

    static const std::string system =
      "You check a robot placement. The image is from a camera on the robot's wrist, looking into a white open "
      "sorting bin right after the gripper released an item over it and moved back up. Decide only whether a piece "
      "of trash (can, PET bottle or paper pack) is now lying inside the bin. The bin's own white walls, floor, "
      "lip and the AprilTag on its back wall are not trash. An item outside the bin, on the floor or still in the "
      "gripper does not count. Also give the centre of the placed item in the image (item_u, item_v, 0..1 of the "
      "image width / height), or -1 for both when no item is visible.";
    static const json place_schema = {
      {"type", "object"}, {"additionalProperties", false},
      {"required", {"in_bin", "reason", "item_u", "item_v"}},
      {"properties", {{"in_bin", {{"type", "boolean"}}},
        {"reason", {{"type", "string"}, {"description", "short, what is inside the bin"}}},
        {"item_u", {{"type", "number"}, {"description", "item centre x, 0 = left edge, 1 = right edge; -1 = none"}}},
        {"item_v", {{"type", "number"}, {"description", "item centre y, 0 = top edge, 1 = bottom edge; -1 = none"}}}}}};
    const std::string jpeg(fresh->color.data.begin(), fresh->color.data.end());
    const std::string id = std::to_string(std::time(nullptr)) + "_place";
    const auto t0 = std::chrono::steady_clock::now();
    try {
      const ChatResult r = chat(system, "Instruction was: \"" + instruction + "\". Is the item inside the bin?",
          jpeg, place_schema);
      const json out = json::parse(r.content);
      save(id, jpeg, fresh->depth.data, "place_check: " + instruction, r.content);
      const bool in_bin = out.value("in_bin", false);
      // raw output for the mission's placement error (mm, map frame vs the bin centre): the item pixel GPT gave and
      // the 3D points of the item's top around it (base_link; points above the bin floor only, not the floor)
      place_check_ = json{{"in_bin", in_bin}, {"reason", out.value("reason", "")}, {"frame", id},
        {"item_u", out.value("item_u", -1.0)}, {"item_v", out.value("item_v", -1.0)}, {"measured", false}};
      const double iu = out.value("item_u", -1.0), iv = out.value("item_v", -1.0);
      if (iu >= 0.0 && iu <= 1.0 && iv >= 0.0 && iv <= 1.0) {
        const int uc = std::clamp(static_cast<int>(iu * depth.cols), 0, depth.cols - 1);
        const int vc = std::clamp(static_cast<int>(iv * depth.rows), 0, depth.rows - 1);
        const int w = place_item_window_px_;
        int n = 0;
        double mx = 0.0, my = 0.0, mz = 0.0;
        for (int r = std::max(0, vc - w); r <= std::min(depth.rows - 1, vc + w); ++r) {
          for (int c = std::max(0, uc - w); c <= std::min(depth.cols - 1, uc + w); ++c) {
            const uint16_t d_mm = depth.at<uint16_t>(r, c);
            if (d_mm < 130 || d_mm > 900) {continue;}
            const double dm = d_mm / 1000.0;
            const auto pb = wrist_camera_mode_ ?
              FactrioKinematics::wristPixelDepthToBase3d(c, r, dm, fx, fy, cx, cy, q_arm) :
              std::array<double, 3>{camera_offset_m_ + dm, camera_y_m_ - (c - cx) * dm / fx,
                floor_z_base_m_ + camera_height_m_ - (r - cy) * dm / fy};
            if (pb[2] <= floor_z_base_m_ + 0.008) {continue;}   // bin / room floor, not the item
            ++n;
            mx += pb[0];
            my += pb[1];
            mz = std::max(mz, pb[2]);
          }
        }
        place_check_["n_pts"] = n;
        if (n >= place_item_min_pts_) {
          place_check_["measured"] = true;
          place_check_["item_base_m"] = {mx / n, my / n, mz};
          RCLCPP_DEBUG(get_logger(), "[배치 확인] 위치=(%d,%d) | 깊이 점=%d | 로봇 좌표=(%.3f,%+.3f)m | 높이=%.3fm",
            uc, vc, n, mx / n, my / n, mz);
        } else {
          RCLCPP_WARN(get_logger(), "[배치 확인 실패] 위치=(%d,%d) | 바닥 위 깊이 점이 %d개뿐입니다",
            uc, vc, n);
        }
      }
      RCLCPP_DEBUG(
        get_logger(), "[배치 확인] image: %s (%s), GPT %.2f s, frame %s",
        in_bin ? "CONFIRMED in bin" : "NOT in bin", out.value("reason", "").c_str(), secs_since(t0), id.c_str());
      return in_bin;
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "[배치 미확인] 영상 판정 실패: %s", e.what());
      place_check_ = json{{"in_bin", false}, {"measured", false}, {"error", e.what()}};
      return false;
    }
  }

  // Full 4-Stage Unobstructed Front Pi-Camera + Nav2 + AprilTag Precision Bin-Place Pipeline
  std::string run_bin_place_with_pi_cam(const std::string & run_id, const std::string & instruction)
  {
    std::vector<double> bin_xyyaw;
    const int desired_tag = target_bin_tag_for_instruction(instruction, bin_xyyaw);
    RCLCPP_DEBUG(
      get_logger(),
      "[수거함 카메라] Starting unobstructed Front Pi-Camera bin pipeline (target_tag=%d, nav=[%.3f, %.3f, %.2f])",
      desired_tag,
      bin_xyyaw.size() > 0 ? bin_xyyaw[0] : 0.0,
      bin_xyyaw.size() > 1 ? bin_xyyaw[1] : 0.0,
      bin_xyyaw.size() > 2 ? bin_xyyaw[2] : 0.0);

    // Stage 0: Lift arm into high LiDAR- & Pi-Cam-clear carry posture (`[0.0, -0.90, 0.25, 0.35]`) while keeping gripper closed!
    // Keeps all links and held item >= 115 mm above the 142 mm 2D LiDAR plane AND +76 deg above the Front Pi Camera FoV.
    if (enable_arm_ && !dry_run_) {
      constexpr std::array<double, 4> kPoseCarryRad{0.0, -0.90, 0.25, 0.35};
      smooth_align_arm_to(kPoseCarryRad, 1.80, "high lifted carry (LiDAR & Pi-Cam clear)");
      std::this_thread::sleep_for(200ms);
    }

    // Stage A: Coarse Nav2 navigation to the pre-configured map viewpoint in front of the target bin (if Nav2 is active)
    if (use_nav2_for_bins_ && enable_base_ && !dry_run_ && bin_xyyaw.size() >= 3 &&
      nav_client_->wait_for_action_server(600ms))
    {
      NavigateToPose::Goal nav_goal;
      nav_goal.pose.header.stamp = now();
      nav_goal.pose.header.frame_id = "map";
      nav_goal.pose.pose.position.x = bin_xyyaw[0];
      nav_goal.pose.pose.position.y = bin_xyyaw[1];
      nav_goal.pose.pose.orientation.z = std::sin(0.5 * bin_xyyaw[2]);
      nav_goal.pose.pose.orientation.w = std::cos(0.5 * bin_xyyaw[2]);
      RCLCPP_DEBUG(
        get_logger(), "[수거함 이동] Navigating to pre-configured bin viewpoint (%.3f, %.3f, yaw=%.2f rad)...",
        bin_xyyaw[0], bin_xyyaw[1], bin_xyyaw[2]);
      auto gh_fut = nav_client_->async_send_goal(nav_goal);
      if (gh_fut.wait_for(3s) == std::future_status::ready && gh_fut.get()) {
        auto gh = gh_fut.get();
        auto res_fut = nav_client_->async_get_result(gh);
        const auto t_nav0 = std::chrono::steady_clock::now();
        const auto nav_timer = ros_timer();
        while (res_fut.wait_for(100ms) != std::future_status::ready) {
          if (cancel_ || nav_timer.expired(45.0)) {
            nav_client_->async_cancel_goal(gh);
            if (cancel_) {return "cancelled";}
            break;
          }
        }
        RCLCPP_DEBUG(get_logger(), "[수거함 이동] Arrived near bin viewpoint in %.2f s", secs_since(t_nav0));
        std::this_thread::sleep_for(250ms);
      }
    }

    const bool side_place_req = place_base_xy_.has_value() &&
      std::abs(std::atan2((*place_base_xy_)[1], (*place_base_xy_)[0] - joint1_x_m_)) > 0.22;
    if (!bin_tag_parking_ || side_place_req) {
      // parked by the caller from the map tag pose (including diagonal / sideways multi-angle bin place): place directly
      RCLCPP_DEBUG(get_logger(), "[BIN] %s: no front Pi-Cam tag search / parking here, placing from this pose",
        side_place_req ? "multi-angle / side-arm bin place" : "bin_tag_parking=false");
      has_target_ = false;
    } else {
      // Stage B: Front Raspberry Pi Camera V2 AprilTag (`30/31/32`) visual search + precision parking (`0.330 m`)!
      std::array<double, 3> tag_base{0.0, 0.0, 0.0};
      int locked_tag = -1;
      bool tag_locked = get_fresh_pi_bin_tag(desired_tag, 0.9, tag_base, locked_tag);

      if (run_straight_trim_only_) {
        // Inside a one-sided bin pocket: ALL base rotations (sweep, VLM bearing turn, ApproachPoint turn, yaw trim) are
        // strictly forbidden so the footprint never sweeps outside the LiDAR-verified turn point; arm joint1 handles by!
        for (int w = 0; w < 15 && !tag_locked && !cancel_; ++w) {
          std::this_thread::sleep_for(100ms);
          tag_locked = get_fresh_pi_bin_tag(desired_tag, 0.9, tag_base, locked_tag);
        }
        if (!tag_locked) {
          RCLCPP_WARN(
            get_logger(),
            "[수거함 카메라] STRAIGHT_TRIM_ONLY: AprilTag %d not seen without rotation -> aborting pocket place safely",
            desired_tag);
          return "tag_not_seen_in_pocket";
        }
        if (std::abs(tag_base[1]) > 0.072) {
          RCLCPP_WARN(
            get_logger(),
            "[수거함 카메라] STRAIGHT_TRIM_ONLY: AprilTag %d lateral offset y=%+.1f mm exceeds safe arm compensation -> aborting",
            locked_tag, tag_base[1] * 1000.0);
          return "pocket_tag_lateral_offset";
        }
        RCLCPP_DEBUG(
          get_logger(),
          "[수거함 카메라] STRAIGHT_TRIM_ONLY LOCKED AprilTag id=%d: (x=%.3f, y=%+.3f, z=%.3f) m -> straight longitudinal trim only",
          locked_tag, tag_base[0], tag_base[1], tag_base[2]);
        if (enable_base_ && !dry_run_) {
          double ox = 0.0, oy = 0.0, oyaw = 0.0;
          double cum_fwd = 0.0;
          if (odom_fresh(ox, oy, oyaw)) {
            target_x_ = ox + std::cos(oyaw) * tag_base[0] - std::sin(oyaw) * tag_base[1];
            target_y_ = oy + std::sin(oyaw) * tag_base[0] + std::cos(oyaw) * tag_base[1];
            has_target_ = true;
            for (int pass = 0; pass < 2 && !cancel_; ++pass) {
              std::array<double, 3> cur_t{};
              int tid_now = -1;
              if (!get_fresh_pi_bin_tag(locked_tag, 0.9, cur_t, tid_now)) {break;}
              if (std::abs(cur_t[1]) > 0.075) {break;}
              const double x_err_m = cur_t[0] - bin_tag_standoff_m_;
              const double step_m = std::clamp(x_err_m, -0.05, std::max(0.0, 0.125 - cum_fwd));
              if (std::abs(step_m) > 0.009) {
                drive(step_m);
                cum_fwd += step_m;
                std::this_thread::sleep_for(200ms);
              }
              if (get_fresh_pi_bin_tag(locked_tag, 0.9, cur_t, tid_now) && odom_fresh(ox, oy, oyaw)) {
                target_x_ = ox + std::cos(oyaw) * cur_t[0] - std::sin(oyaw) * cur_t[1];
                target_y_ = oy + std::sin(oyaw) * cur_t[0] + std::cos(oyaw) * cur_t[1];
                has_target_ = true;
                RCLCPP_DEBUG(
                  get_logger(),
                  "[BIN/PARK] Straight-trim pass %d: tag=(%.3f, %+.3f) m (x_err=%+.1f mm, y_err=%+.1f mm, cum_fwd=%+.1f mm)",
                  pass + 1, cur_t[0], cur_t[1], (cur_t[0] - bin_tag_standoff_m_) * 1000.0, cur_t[1] * 1000.0,
                  cum_fwd * 1000.0);
                if (std::abs(cur_t[0] - bin_tag_standoff_m_) <= 0.012) {break;}
              }
            }
            stop_base();
          }
        }
      } else {
      // Search with Front Pi Camera (using GPT visual guidance on `/pi_cam/compressed` if tag is outside 62.2-deg FoV, or gentle sweep)
      const std::array<double, 4> sweep_deg{26.0, -52.0, 52.0, -26.0};
      for (size_t s = 0; s < sweep_deg.size() && !tag_locked && !cancel_; ++s) {
        double turn_deg = sweep_deg[s];
        std::string pi_jpg;
        {
          std::lock_guard<std::mutex> lock(pi_mutex_);
          if (latest_pi_rx_.time_since_epoch().count() > 0 && secs_since(latest_pi_rx_) < 1.5) {
            pi_jpg = latest_pi_jpeg_;
          }
        }
        if (!pi_jpg.empty() && s == 0) {
          try {
            const std::string prompt =
              "Instruction: " + instruction + "\n"
              "Front Raspberry Pi Camera view (gripper lifted out of view). Locate the target white sorting bin "
              "(Can=tag 30, PET=tag 31, Paper=tag 32). Use goto_target on the bin center if visible, or search with angle_deg.";
            const ChatResult r_vlm = chat(system_prompt(), prompt, pi_jpg, schema());
            const json j = json::parse(r_vlm.content);
            const std::string act = j.value("action", "search");
            const double tu = j.value("target_u", -1.0);
            if ((act == "goto_target" || act == "bin_place" || act == "place" || act == "arrived") && tu >= 0.0 && tu <= 1.0) {
              // Convert horizontal pixel `tu` in 62.2-deg Front Pi Camera to bearing turn!
              turn_deg = (0.5 - tu) * 62.2;
              RCLCPP_DEBUG(
                get_logger(), "[수거함 카메라] GPT spotted bin at u=%.2f -> turning %+.1f deg to lock inner AprilTag",
                tu, turn_deg);
            } else if (act == "hold") {
              RCLCPP_WARN(get_logger(), "[수거함 동작 보류] 모델이 보류를 요청했습니다");
              return "hold_blocked";
            } else {
              turn_deg = (j.value("angle_deg", 25.0) < 0.0 ? -1.0 : 1.0) * 28.0;
            }
          } catch (const std::exception & e) {
            RCLCPP_WARN(get_logger(), "[수거함 탐색] 모델 힌트 생략 | 기하 탐색 사용: %s", e.what());
          }
        }
        if (enable_base_ && !dry_run_ && std::abs(turn_deg) >= 1.5) {
          execute_base(turn_deg, 0.0);
          std::this_thread::sleep_for(350ms);
        }
        tag_locked = get_fresh_pi_bin_tag(desired_tag, 0.9, tag_base, locked_tag);
        if (dry_run_) {break;}
      }

      if (tag_locked) {
        RCLCPP_DEBUG(
          get_logger(),
          "[수거함 카메라] LOCKED AprilTag id=%d in base_link: (x=%.3f, y=%+.3f, z=%.3f) m -> precision parking to %.3f m!",
          locked_tag, tag_base[0], tag_base[1], tag_base[2], bin_tag_standoff_m_);

        if (enable_base_ && !dry_run_) {
          double ox = 0.0, oy = 0.0, oyaw = 0.0;
          if (odom_fresh(ox, oy, oyaw)) {
            const double goal_ox = ox + std::cos(oyaw) * tag_base[0] - std::sin(oyaw) * tag_base[1];
            const double goal_oy = oy + std::sin(oyaw) * tag_base[0] + std::cos(oyaw) * tag_base[1];
            target_x_ = goal_ox;
            target_y_ = goal_oy;
            has_target_ = true;

            const double dist_now = std::hypot(tag_base[0], tag_base[1]);
            if (dist_now > bin_tag_standoff_m_ + 0.025 && approach_client_->wait_for_action_server(1500ms)) {
              ApproachPoint::Goal ap_goal;
              ap_goal.target.header.frame_id = "odom";
              ap_goal.target.header.stamp = now();
              ap_goal.target.point.x = goal_ox;
              ap_goal.target.point.y = goal_oy;
              ap_goal.standoff_m = bin_tag_standoff_m_;
              ap_goal.camera_offset_m = 0.0;
              auto gh_f = approach_client_->async_send_goal(ap_goal);
              if (gh_f.wait_for(2s) == std::future_status::ready && gh_f.get()) {
                auto rf = approach_client_->async_get_result(gh_f.get());
                const auto ap_timer = ros_timer();
                while (rf.wait_for(100ms) != std::future_status::ready && !cancel_ && !ap_timer.expired(20.0)) {}
              }
              stop_base();
              std::this_thread::sleep_for(250ms);
            }

            // 2-pass closed-loop precision parking trim on live `/pi_cam/bin_tag_pose` (`+/-8 mm`, `+/-1.5 deg`)!
            for (int pass = 0; pass < 2 && !cancel_; ++pass) {
              std::array<double, 3> cur_t{};
              int tid_now = -1;
              if (!get_fresh_pi_bin_tag(locked_tag, 0.8, cur_t, tid_now)) {break;}
              const double yaw_err_deg = deg(std::atan2(cur_t[1], std::max(0.15, cur_t[0])));
              if (std::abs(yaw_err_deg) > 1.5) {
                rotate(rad(yaw_err_deg));
                std::this_thread::sleep_for(200ms);
              }
              if (!get_fresh_pi_bin_tag(locked_tag, 0.8, cur_t, tid_now)) {break;}
              const double x_err_m = cur_t[0] - bin_tag_standoff_m_;
              if (std::abs(x_err_m) > 0.009) {
                drive(std::clamp(x_err_m, -0.12, 0.25));
                std::this_thread::sleep_for(200ms);
              }
              if (get_fresh_pi_bin_tag(locked_tag, 0.8, cur_t, tid_now) && odom_fresh(ox, oy, oyaw)) {
                target_x_ = ox + std::cos(oyaw) * cur_t[0] - std::sin(oyaw) * cur_t[1];
                target_y_ = oy + std::sin(oyaw) * cur_t[0] + std::cos(oyaw) * cur_t[1];
                has_target_ = true;
                RCLCPP_DEBUG(
                  get_logger(),
                  "[BIN/PARK] Pass %d precision trim: tag=(%.3f, %+.3f) m (x_err=%+.1f mm, y_err=%+.1f mm)",
                  pass + 1, cur_t[0], cur_t[1], (cur_t[0] - bin_tag_standoff_m_) * 1000.0, cur_t[1] * 1000.0);
                if (std::abs(cur_t[0] - bin_tag_standoff_m_) <= 0.010 && std::abs(cur_t[1]) <= 0.012) {
                  break;
                }
              }
            }
          }
        }
      } else {
        RCLCPP_WARN(
          get_logger(),
          "[수거함 카메라] AprilTag %d not seen in Front Pi Camera -> executing nominal bin place at x=0.232 m",
          desired_tag);
        has_target_ = false;
      }
      }
    }

    if (cancel_) {return "cancelled";}
    if (dry_run_) {
      RCLCPP_DEBUG(get_logger(), "[수거함 카메라] dry_run -> precision park & over-lip bin_place planned");
      return "place_planned";
    }

    // Stage C: Execute 20Hz Sport `do_place(true)` directly from `kPoseStandbyRad` over the 25 mm bin lip!
    const std::string pl_res = do_place(true);
    if (pl_res != "placed_in_bin") {
      return pl_res;
    }

    // Stage D: Mandatory Step 5 verification with empty unobstructed Wrist-D435 at `pose_look`!
    const bool verified = verify_bin_placement_empty_wrist(instruction);
    (void)run_id;
    return verified ? "placed_in_bin_verified" : "placed_in_bin_unverified";
  }

  static bool is_direct_actuator_cmd(const std::string & inst)
  {
    std::string lower = inst;
    for (char & c : lower) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (const char * kw : {"그리퍼", "열어", "닫아", "gripper", "open", "close",
                            "팔 ", "홈으로", "대기", "standby", "home"})
    {
      if (lower.find(kw) != std::string::npos) {
        return true;
      }
    }
    return false;
  }

  // Smooth joint3-leading quintic S-curve alignment to `q_goal` bounded by `v_cap_rad_s`.
  double smooth_align_arm_to(
    const std::array<double, 4> & q_goal, double v_cap_rad_s, const char * tag)
  {
    const auto q_now = current_arm_q();
    double max_jump = 0.0;
    for (size_t j = 0; j < 4; ++j) {
      max_jump = std::max(max_jump, std::abs(q_goal[j] - q_now[j]));
    }
    if (max_jump <= 0.06) {
      return 0.0;
    }
    constexpr double dt_s = 0.05;
    const double align_dur = std::clamp(2.05 * (max_jump / v_cap_rad_s) + 0.14, 0.45, 2.20);
    const size_t n_align = std::max<size_t>(8, static_cast<size_t>(std::ceil(align_dur / dt_s)));
    std::vector<std::array<double, 4>> align_wps(n_align);
    // joint3 (elbow) leads (`s^0.72`), shoulder (`s^1.10`), wrist (`s^1.30`) -> safe high clearance!
    constexpr std::array<double, 4> kExp{1.00, 1.10, 0.72, 1.30};
    for (size_t i = 0; i < n_align; ++i) {
      const double u = static_cast<double>(i + 1) / static_cast<double>(n_align);
      const double w = 10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u;
      for (size_t j = 0; j < 4; ++j) {
        const double sj = std::pow(std::clamp(w, 0.0, 1.0), kExp[j]);
        align_wps[i][j] = q_now[j] + sj * (q_goal[j] - q_now[j]);
      }
    }
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] %s: joint3-leading S-curve (max_dq=%.2f rad, %.2f s @ <=%.2f rad/s)...",
      tag, max_jump, align_dur, v_cap_rad_s);
    arm_pub_->publish(build_arm_trajectory(align_wps, dt_s));
    sleep_ros(align_dur + 0.10);
    return align_dur;
  }

  trajectory_msgs::msg::JointTrajectory build_arm_trajectory(
    const std::vector<std::array<double, 4>> & waypoints, double dt_s) const
  {
    trajectory_msgs::msg::JointTrajectory jt;
    jt.joint_names = arm_joint_names_;
    const size_t n = waypoints.size();
    for (size_t i = 0; i < n; ++i) {
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions.assign(waypoints[i].begin(), waypoints[i].end());
      pt.velocities.assign(4, 0.0);
      if (i > 0 && i + 1 < n) {
        for (size_t j = 0; j < 4; ++j) {
          pt.velocities[j] = (waypoints[i + 1][j] - waypoints[i - 1][j]) / (2.0 * dt_s);
        }
      }
      pt.time_from_start = rclcpp::Duration::from_seconds(static_cast<double>(i + 1) * dt_s);
      jt.points.push_back(pt);
    }
    return jt;
  }

  // Detects if a vertical maze wall (`z > floor + 115 mm`) sits within `45..95 mm` behind, left, or right of `(ax, ay)`.
  std::string detect_nearby_wall_side(
    double ax, double ay, const std::array<double, 4> & q_arm)
  {
    if (!wrist_camera_mode_) {return "";}
    RgbdFrame::ConstSharedPtr fr;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      fr = latest_frame_;
    }
    if (!fr || fr->depth.data.empty()) {return "";}
    const cv::Mat depth = decode_depth(*fr);
    if (depth.empty()) {return "";}
    const auto & info = fr->camera_info;
    const double fx = info.k[0], fy = info.k[4], cx = info.k[2], cy = info.k[5];
    const double yaw_r = std::atan2(ay, ax - joint1_x_m_);
    const double urx = std::cos(yaw_r), ury = std::sin(yaw_r);
    const double utx = -ury, uty = urx;

    int cnt_back = 0, cnt_left = 0, cnt_right = 0;
    for (int r = 16; r < depth.rows - 16; r += 6) {
      for (int c = 16; c < depth.cols - 16; c += 6) {
        const uint16_t d_mm = depth.at<uint16_t>(r, c);
        if (d_mm < 150 || d_mm > 650) {continue;}
        const auto pb = FactrioKinematics::wristPixelDepthToBase3d(
          c, r, d_mm * 0.001, fx, fy, cx, cy, q_arm);
        if (pb[2] < floor_z_base_m_ + 0.115 || pb[2] > floor_z_base_m_ + 0.260) {continue;}
        const double dr = (pb[0] - ax) * urx + (pb[1] - ay) * ury;
        const double dt = (pb[0] - ax) * utx + (pb[1] - ay) * uty;
        if (dr >= 0.042 && dr <= 0.095 && std::abs(dt) <= 0.085) {++cnt_back;}
        if (dt >= 0.042 && dt <= 0.095 && std::abs(dr) <= 0.085) {++cnt_left;}
        if (dt <= -0.042 && dt >= -0.095 && std::abs(dr) <= 0.085) {++cnt_right;}
      }
    }
    const int best = std::max({cnt_back, cnt_left, cnt_right});
    if (best < 10) {return "";}
    if (cnt_back == best) {return "back";}
    return (cnt_left >= cnt_right) ? "left" : "right";
  }

  // Wall-height depth points (floor + 115..260 mm) within 0.20 m of (ax, ay) fitted to a line (wall_grasp.hpp)
  WallLine fit_wall_near(double ax, double ay, const std::array<double, 4> & q_arm, double radius_m = 0.20)
  {
    if (!wrist_camera_mode_) {return WallLine{};}
    RgbdFrame::ConstSharedPtr fr;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      fr = latest_frame_;
    }
    if (!fr || fr->depth.data.empty()) {return WallLine{};}
    const cv::Mat depth = decode_depth(*fr);
    if (depth.empty()) {return WallLine{};}
    const auto & info = fr->camera_info;
    const double fx = info.k[0], fy = info.k[4], cx = info.k[2], cy = info.k[5];
    std::vector<std::array<double, 2>> pts;
    for (int r = 8; r < depth.rows - 8; r += 4) {
      for (int c = 8; c < depth.cols - 8; c += 4) {
        const uint16_t d_mm = depth.at<uint16_t>(r, c);
        if (d_mm < 150 || d_mm > 700) {continue;}
        const auto pb = FactrioKinematics::wristPixelDepthToBase3d(c, r, d_mm * 0.001, fx, fy, cx, cy, q_arm);
        if (pb[2] < floor_z_base_m_ + 0.115 || pb[2] > floor_z_base_m_ + 0.260) {continue;}
        if (std::hypot(pb[0] - ax, pb[1] - ay) > radius_m) {continue;}
        pts.push_back({pb[0], pb[1]});
      }
    }
    return fit_wall_line(pts, joint1_x_m_, 0.0);   // the normal points toward the robot (the target may sit on the wall)
  }

  struct ResolvedPickGrasp
  {
    double bx{0.0};
    double by{0.0};
    double ax{0.0};
    double ay{0.0};
    double gz{0.0};
    double top{0.075};
    double obj_h{0.065};
    bool is_upright{false};
    bool is_upright_carton{false};
    bool use_gpt_lying_geom{false};
  };

  bool is_upright_carton_target(bool is_upright) const
  {
    return is_upright && (gpt_width_class_ == "carton" ||
      (gpt_width_class_ != "can" && gpt_width_class_ != "pet_body" && gpt_width_class_ != "pet_neck" &&
      (run_target_name_.find("종이") != std::string::npos || run_target_name_.find("팩") != std::string::npos)));
  }

  // Single deterministic grasp-point resolver shared identically by [4/5 CHECK] pre-IK and do_pick().
  ResolvedPickGrasp resolve_pick_grasp_base(double ox, double oy, double oyaw, bool log_info)
  {
    ResolvedPickGrasp g;
    const double dx = target_x_ - ox, dy = target_y_ - oy;
    g.bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
    g.by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
    g.top = obj_top_base_ > 0 ? obj_top_base_ : 0.075;
    g.obj_h = g.top - floor_z_base_m_;
    const double cam_x0 = wrist_camera_mode_ ? joint1_x_m_ : camera_offset_m_;
    const double cam_y0 = wrist_camera_mode_ ? 0.0 : camera_y_m_;
    const double rx = g.bx - cam_x0, ry = g.by - cam_y0, rn = std::max(1e-4, std::hypot(rx, ry));
    g.is_upright = effective_is_upright(g.obj_h);
    g.is_upright_carton = is_upright_carton_target(g.is_upright);
    const double rad_shift = g.is_upright ?
      (wrist_camera_mode_ ? std::max(0.034, 1.15 * obj_radius_ + 0.006) : (obj_radius_ + 0.008)) :
      (wrist_camera_mode_ ? 0.0 : obj_radius_);
    g.ax = g.bx + rad_shift * rx / rn;
    g.ay = g.by + rad_shift * ry / rn;
    g.use_gpt_lying_geom = !g.is_upright && (is_transparent_like() || gpt_used_ray_plane_);
    if (g.use_gpt_lying_geom && gpt_center_odom_ok_) {
      const double cdx = gpt_center_odom_x_ - ox, cdy = gpt_center_odom_y_ - oy;
      const double cx_b = std::cos(oyaw) * cdx + std::sin(oyaw) * cdy;
      const double cy_b = -std::sin(oyaw) * cdx + std::cos(oyaw) * cdy;
      const double r_ctr = std::hypot(cx_b - joint1_x_m_, cy_b);
      if (r_ctr >= 0.208 && r_ctr <= 0.352) {
        g.ax = cx_b;
        g.ay = cy_b;
      }
    } else if (obj_top_ok_) {
      const double tdx = obj_top_odom_x_ - ox, tdy = obj_top_odom_y_ - oy;
      const double tx_b = std::cos(oyaw) * tdx + std::sin(oyaw) * tdy;
      const double ty_b = -std::sin(oyaw) * tdx + std::cos(oyaw) * tdy;
      const double r_top = std::hypot(tx_b - joint1_x_m_, ty_b);
      if (g.is_upright || (r_top >= 0.208 && r_top <= 0.352)) {
        if (log_info) {
          RCLCPP_DEBUG(get_logger(), "[집기] %s: axis from the top face (%.3f, %+.3f) m (clicked/shift point was "
            "(%.3f, %+.3f) m)", g.is_upright ? "standing" : "lying", tx_b, ty_b, g.ax, g.ay);
        }
        g.ax = tx_b;
        g.ay = ty_b;
      }
    }
    g.gz = g.is_upright ?
      std::clamp(floor_z_base_m_ + 0.48 * g.obj_h, 0.050, 0.076) :
      std::clamp(floor_z_base_m_ + 0.52 * g.obj_h, 0.004, 0.045);

    if (g.is_upright_carton && obj_top_pts_odom_.size() >= 25) {
      std::vector<std::array<double, 2>> top_xy_b;
      top_xy_b.reserve(obj_top_pts_odom_.size());
      for (const auto & q : obj_top_pts_odom_) {
        const double qx = q[0] - ox, qy = q[1] - oy;
        top_xy_b.push_back({std::cos(oyaw) * qx + std::sin(oyaw) * qy, -std::sin(oyaw) * qx + std::cos(oyaw) * qy});
      }
      const auto fp_top = upright_rect_footprint(top_xy_b, 20);
      if (fp_top.ok && fp_top.length_m <= 0.110 && fp_top.length_m >= 0.044 && fp_top.width_m >= 0.034) {
        const double r_top = std::hypot(fp_top.cx - joint1_x_m_, fp_top.cy);
        if (r_top >= 0.208 && r_top <= 0.352) {
          g.ax = fp_top.cx;
          g.ay = fp_top.cy;
        }
      }
    } else if (!g.is_upright && lying_grasp_footprint_mid_) {
      std::vector<std::array<double, 2>> xy_b;
      xy_b.reserve(obj_pts_odom_.size());
      for (const auto & q : obj_pts_odom_) {
        const double qx = q[0] - ox, qy = q[1] - oy;
        xy_b.push_back({std::cos(oyaw) * qx + std::sin(oyaw) * qy, -std::sin(oyaw) * qx + std::cos(oyaw) * qy});
      }
      const auto fp = footprint_pca(xy_b);
      const bool depth_blob_truncated = !fp.ok || fp.length_m < 0.110;
      if (!(gpt_axis_odom_ok_ && (g.use_gpt_lying_geom || depth_blob_truncated)) && fp.ok) {
        const double ca = std::cos(fp.axis_yaw), sa = std::sin(fp.axis_yaw);
        std::vector<double> along, across;
        for (const auto & q : xy_b) {
          along.push_back(q[0] * ca + q[1] * sa);
          across.push_back(-q[0] * sa + q[1] * ca);
        }
        const double ma = 0.5 * (grasp_orientation_detail::percentile(along, 0.03) +
          grasp_orientation_detail::percentile(along, 0.97));
        const double mc = 0.5 * (grasp_orientation_detail::percentile(across, 0.03) +
          grasp_orientation_detail::percentile(across, 0.97));
        const double mx = ma * ca - mc * sa, my = ma * sa + mc * ca;
        const double r_mid = std::hypot(mx - joint1_x_m_, my);
        if (r_mid >= 0.208 && r_mid <= 0.352) {
          if (log_info) {
            RCLCPP_DEBUG(get_logger(), "[집기] lying: grasp the footprint middle (%.3f, %+.3f) m (was (%.3f, %+.3f) m, "
              "%.0f mm off)", mx, my, g.ax, g.ay, 1000.0 * std::hypot(mx - g.ax, my - g.ay));
          }
          g.ax = mx;
          g.ay = my;
        }
        // near a wall: an item pointing at it is grasped at its free end, clear of the wrist camera (wall_grasp.hpp)
        if (near_wall_free_end_) {
          const auto wall = fit_wall_near(g.ax, g.ay, current_arm_q());
          const auto fe = free_end_grasp(wall, g.ax, g.ay, fp.axis_yaw, fp.length_m, wall_free_end_min_dist_m_);
          if (wall.ok && log_info) {
            RCLCPP_DEBUG(get_logger(), "[PICK/WALL] wall %.0f mm from the middle, axis %.0f deg off its normal, "
              "%.0f mm long -> %s%s", 1000.0 * fe.d_mid, fe.alpha_deg, 1000.0 * fp.length_m, fe.why.c_str(),
              fe.applied ? (" (" + std::to_string(std::lround(1000.0 * fe.d_grasp)) + " mm off the wall)").c_str() : "");
          }
          if (fe.applied && std::hypot(fe.ax - joint1_x_m_, fe.ay) >= 0.208 && std::hypot(fe.ax - joint1_x_m_, fe.ay) <= 0.352) {
            g.ax = fe.ax;
            g.ay = fe.ay;
          }
        }
      }
    }
    return g;
  }

  // Single RAG arc planner shared identically by [4/5 CHECK] pre-IK and do_pick(), preserving wall & pitch constraints.
  SmoothArcPlanResult plan_pick_rag_arc(
    double ax, double ay, double gz, bool is_upright,
    const std::array<double, 4> & q_start, const std::string & wall_side,
    bool log_details, json * margin_swap_out)
  {
    const double sag_k = is_upright ? 1.0 : lying_sag_scale_;
    const double min_pitch = is_upright ? 0.0 : lying_min_grasp_pitch_deg_;
    const double fallback_pitch = !wall_side.empty() ? std::max(min_pitch, 45.0) :
      (min_pitch > 0.0 ? std::min(min_pitch, 25.0) : 0.0);
    double used_min_pitch = !wall_side.empty() ? std::max(min_pitch, 45.0) : min_pitch;
    // lying item with a re-approach left: no shallower fallback; the plan fails -> pick_out_of_reach -> the mission
    // moves the base (a flat jaw grazed the item top; the last visit still takes the fallback)
    const bool low_pitch_ok = !(lying_reapproach_before_low_pitch_ && run_reposition_ok_ && min_pitch > 0.0);

    auto plan = rag_db_->planSmoothArcFromRag(
      {ax, ay, gz}, use_hw_sag_comp_, "", q_start, wall_side, used_min_pitch, sag_k, holding_threshold_m_);
    if (!plan.success && wall_side.empty() && fallback_pitch < used_min_pitch && !low_pitch_ok && log_details) {
      RCLCPP_WARN(get_logger(), "[집기 경로 없음] 기울기 %.0f도 이상 실패 (%s) | 다시 접근 (%.0f도 완화 경로는 사용 안 함) "
        "while a re-approach is left)", used_min_pitch, plan.reject_reason.c_str(), fallback_pitch);
    }
    if (!plan.success && wall_side.empty() && fallback_pitch < used_min_pitch && low_pitch_ok) {
      if (log_details) {
        RCLCPP_WARN(get_logger(), "[집기 경로 조정] 기울기 %.0f도 이상 실패 (%s) | %.0f도 이상으로 다시 탐색",
          used_min_pitch, plan.reject_reason.c_str(), fallback_pitch);
      }
      used_min_pitch = fallback_pitch;
      plan = rag_db_->planSmoothArcFromRag(
        {ax, ay, gz}, use_hw_sag_comp_, "", q_start, wall_side, used_min_pitch, sag_k, holding_threshold_m_);
    }
    const double min_margin = pick_min_joint_margin_deg_ * M_PI / 180.0;
    if (plan.success && CuRoboRagDb::planJointMarginRad(plan) < min_margin) {
      const std::string near_id = plan.selected_record_id;
      const double near_m = CuRoboRagDb::planJointMarginRad(plan);
      plan = rag_db_->planWithJointMargin(
        {ax, ay, gz}, use_hw_sag_comp_, q_start, used_min_pitch, sag_k, min_margin, 20, wall_side,
        holding_threshold_m_);
      if (!plan.success && wall_side.empty() && fallback_pitch < used_min_pitch && low_pitch_ok) {
        plan = rag_db_->planWithJointMargin(
          {ax, ay, gz}, use_hw_sag_comp_, q_start, fallback_pitch, sag_k, min_margin, 20, wall_side,
          holding_threshold_m_);
      }
      if (log_details) {
        RCLCPP_WARN(get_logger(), "[집기 경로 거부] 관절 한계 여유 부족 | 경로=%s, 여유=%.1f도, 기준=%.0f도 | %s", near_id.c_str(),
          near_m * 180.0 / M_PI, pick_min_joint_margin_deg_,
          plan.success ? ("next record " + plan.selected_record_id).c_str() : "no record with the margin");
      }
      if (margin_swap_out) {
        *margin_swap_out = {{"nearest", near_id}, {"nearest_margin_deg", near_m * 180.0 / M_PI},
          {"used", plan.success ? plan.selected_record_id : "none"}};
      }
      if (!plan.success) {
        char why[160];
        std::snprintf(why, sizeof(why), "joint_margin: %s runs %.1f deg from a joint limit (< %.0f), no other record",
          near_id.c_str(), near_m * 180.0 / M_PI, pick_min_joint_margin_deg_);
        plan.reject_reason = why;
      }
    }
    return plan;
  }

  // Execute pick either directly via C++ 20Hz cuRobo Smooth-Arc RAG DB or via MoveIt pick_node.
  std::string do_pick()
  {
    if (!has_target_) {
      RCLCPP_ERROR(get_logger(), "[집기 거부] 이번 회차에서 측정한 대상 위치가 없습니다");
      return "pick_no_target";
    }
    double ox = 0.0, oy = 0.0, oyaw = 0.0;
    if (!odom_fresh(ox, oy, oyaw) && !dry_run_) {
      pick_reject_reason_ = "odometry stale before do_pick";
      RCLCPP_ERROR(get_logger(), "[집기 거부] 위치 측정 실패: %s", pick_reject_reason_.c_str());
      return "pick_unmeasured";
    }
    const auto gp = resolve_pick_grasp_base(ox, oy, oyaw, true);
    double ax = gp.ax, ay = gp.ay;
    const double gz = gp.gz, top = gp.top, obj_h = gp.obj_h;
    const bool is_upright = gp.is_upright;
    const bool use_gpt_lying_geom = gp.use_gpt_lying_geom;
    const bool execute = enable_arm_ && !dry_run_;
    pick_object_ = json{{"frame", "base_link"}, {"x_m", ax}, {"y_m", ay}, {"z_m", gz}, {"height_m", obj_h},
      {"upright", is_upright}, {"gpt_posture", gpt_posture_}, {"width_class", gpt_width_class_},
      {"transparent", gpt_transparent_}, {"ray_plane_3d", gpt_used_ray_plane_},
      {"holding_threshold_m", holding_threshold_m_}};
    const bool want_cut_off_check = obj_top_cut_ && !is_upright && run_cut_off_ok_ && cut_off_reapproach_;
    const double cut_off_min_len_m = is_transparent_like() ? 0.142 : class_visible_len_75pct_m(gpt_width_class_);
    if (want_cut_off_check && obj_major_len_m_ < cut_off_min_len_m) {
      // the mission re-approaches this pose (22 cm standoff, item mid-view) and asks again; no grasp from here
      pick_object_["cut_off"] = true;
      pick_object_["cut_off_major_len_m"] = obj_major_len_m_;
      pick_object_["cut_off_min_len_75pct_m"] = cut_off_min_len_m;
      if (gpt_axis_odom_ok_) {pick_object_["axis_yaw_rad"] = fold_axis(gpt_axis_yaw_odom_ - oyaw);}
      pick_reject_reason_ = "lying item runs off the top of the wrist image (far end unseen) -> re-approach to see it whole";
      RCLCPP_WARN(
        get_logger(), "[집기] %s: object (%.3f, %+.3f) m base_link (visible major_len %.0f mm < %.0f mm)",
        pick_reject_reason_.c_str(), ax, ay, obj_major_len_m_ * 1000.0, cut_off_min_len_m * 1000.0);
      return "pick_cut_off";
    }
    const bool is_upright_carton = gp.is_upright_carton;
    if (is_upright_carton) {
      // Standing rectangular carton (~54..58 x 42..46 mm): diagonal approach (theta ~ 45 deg) projects up to ~73.5 mm
      // across the parallel jaws (> 63 mm max opening), grazing/wedging a corner (real run 20261209-203137).
      const auto & src_odom = obj_top_pts_odom_.size() >= 25 ? obj_top_pts_odom_ : obj_pts_odom_;
      std::vector<std::array<double, 2>> top_xy_b;
      top_xy_b.reserve(src_odom.size());
      for (const auto & q : src_odom) {
        const double qx = q[0] - ox, qy = q[1] - oy;
        top_xy_b.push_back({std::cos(oyaw) * qx + std::sin(oyaw) * qy, -std::sin(oyaw) * qx + std::cos(oyaw) * qy});
      }
      auto fp_top = upright_rect_footprint(top_xy_b, 20);
      if (!fp_top.ok || fp_top.length_m > 0.110) {
        if (upright_carton_orient_gate_) {
          pick_reject_reason_ = "upright carton cross-section orientation not measurable -> re-observe";
          RCLCPP_WARN(get_logger(), "[물체 방향 확인] %s | 점=%zu | 길이=%.0fmm",
            pick_reject_reason_.c_str(), top_xy_b.size(), fp_top.ok ? fp_top.length_m * 1000.0 : -1.0);
          return "pick_unmeasured";
        }
        RCLCPP_WARN(get_logger(), "[방향 확인] 세워진 종이팩 방향 측정 불가 (점=%zu) | 파지는 계속 "
          "(orient gate off)", top_xy_b.size());
      }
      if (fp_top.ok && fp_top.length_m <= 0.110) {
      const double raw_cx = fp_top.cx, raw_cy = fp_top.cy;
      const double raw_len = fp_top.length_m, raw_wid = fp_top.width_m;
      pick_object_["footprint_x_m"] = raw_cx;
      pick_object_["footprint_y_m"] = raw_cy;
      pick_object_["measured_length_m"] = raw_len;
      pick_object_["measured_width_m"] = raw_wid;
      fp_top.length_m = std::max(fp_top.length_m, 0.054);
      fp_top.width_m = std::max(fp_top.width_m, 0.042);
      if (fp_top.width_m > fp_top.length_m) {std::swap(fp_top.length_m, fp_top.width_m);}
      Footprint eval_fp = fp_top;
      eval_fp.cx = ax;
      eval_fp.cy = ay;
      const auto jc = check_upright_rect_jaw(eval_fp, joint1_x_m_, grip_max_width());
      pick_object_["axis_yaw_rad"] = fp_top.axis_yaw;
      pick_object_["length_m"] = raw_len;
      pick_object_["width_m"] = raw_wid;
      pick_object_["jaw_eval_length_m"] = fp_top.length_m;
      pick_object_["jaw_eval_width_m"] = fp_top.width_m;
      pick_object_["jaw_eval_size_source"] =
        (raw_len < 0.054 || raw_wid < 0.042) ? "clamped_min_carton_floor" : "measured_minrect";
      pick_object_["jaw_span_m"] = jc.jaw_span_m;
      pick_object_["misalign_deg"] = jc.misalign_rad * 180.0 / M_PI;
      pick_object_["axis_source"] = obj_top_pts_odom_.size() >= 25 ? "upright_top_minrect" : "upright_body_minrect";
      RCLCPP_DEBUG(
        get_logger(),
        "[물체 방향] upright carton %.0fx%.0f mm (meas %.0fx%.0f), axis %+.0f deg, arm dir %+.0f deg (off %.0f deg) -> "
        "jaw span %.0f mm (max %.0f) %s",
        fp_top.length_m * 1000.0, fp_top.width_m * 1000.0, raw_len * 1000.0, raw_wid * 1000.0,
        fp_top.axis_yaw * 180.0 / M_PI, jc.radial_yaw * 180.0 / M_PI, jc.misalign_rad * 180.0 / M_PI,
        jc.jaw_span_m * 1000.0, grip_max_width() * 1000.0,
        jc.ok ? "OK" : (jc.fixable ? "-> re-approach along the axis" : "-> too wide"));
      if (!jc.ok) {
        char why[160];
        std::snprintf(why, sizeof(why),
          "upright carton jaw span %.0f mm > grip max %.0f mm (axis %.0f deg off the arm)",
          jc.jaw_span_m * 1000.0, grip_max_width() * 1000.0, jc.misalign_rad * 180.0 / M_PI);
        if (upright_carton_orient_gate_) {
          pick_reject_reason_ = why;
          return jc.fixable ? "pick_bad_orientation" : "pick_too_wide";
        }
        RCLCPP_WARN(get_logger(), "[방향 확인] %s | 방향 제한을 끄고 파지를 계속합니다", why);
      }
      }
    } else if (!is_upright) {
      std::vector<std::array<double, 2>> xy_b;
      xy_b.reserve(obj_pts_odom_.size());
      for (const auto & q : obj_pts_odom_) {
        const double qx = q[0] - ox, qy = q[1] - oy;
        xy_b.push_back({std::cos(oyaw) * qx + std::sin(oyaw) * qy, -std::sin(oyaw) * qx + std::cos(oyaw) * qy});
      }
      auto fp = footprint_pca(xy_b);
      const bool depth_blob_truncated = !fp.ok || fp.length_m < 0.110;
      auto gpt_jaw_span_m = [&](double w_cross, double misalign_rad) {
          const bool cylindrical = (gpt_width_class_ == "can" || gpt_width_class_ == "can_body" ||
            gpt_width_class_ == "pet_body" || gpt_width_class_ == "pet_neck" ||
            gpt_width_class_ == "bottle_neck");
          const double pad_len_m = cylindrical ? 0.006 : 0.022;
          const double cos_m = std::max(0.25, std::cos(misalign_rad));
          return std::min(0.165, (w_cross + pad_len_m * std::sin(misalign_rad)) / cos_m);
        };
      if (gpt_axis_odom_ok_ && (use_gpt_lying_geom || depth_blob_truncated)) {
        const double gpt_axis_b = fold_axis(gpt_axis_yaw_odom_ - oyaw);
        const double radial_yaw = std::atan2(ay, ax - joint1_x_m_);
        const double misalign_rad = std::abs(fold_axis(gpt_axis_b - radial_yaw));
        const double w_cross = width_class_prior_m(gpt_width_class_)[0];
        const double jaw_span_m = gpt_jaw_span_m(w_cross, misalign_rad);
        const bool ok = jaw_span_m <= grip_max_width();
        const bool fixable = !ok && w_cross <= grip_max_width();
        pick_object_["footprint_x_m"] = ax;
        pick_object_["footprint_y_m"] = ay;
        pick_object_["axis_yaw_rad"] = gpt_axis_b;
        pick_object_["length_m"] = fp.ok ? json(fp.length_m) : json(nullptr);
        pick_object_["length_assumed_m"] = fp.ok ? std::max(fp.length_m, 0.165) : 0.175;
        pick_object_["length_source"] = !fp.ok ? "prior" :
          (fp.length_m >= 0.165 ? "depth_pca" : "depth_pca_clamped_prior");
        pick_object_["width_m"] = fp.ok ? json(fp.width_m) : json(nullptr);
        pick_object_["width_assumed_m"] = w_cross;
        pick_object_["width_source"] = "prior";
        pick_object_["jaw_span_m"] = jaw_span_m;
        pick_object_["misalign_deg"] = misalign_rad * 180.0 / M_PI;
        pick_object_["axis_source"] = "gpt_rgb_ray_plane";
        RCLCPP_DEBUG(
          get_logger(),
          "[물체 방향] GPT-3D axis %+.0f deg (%s, width %.0f mm), arm dir %+.0f deg (off %.0f deg) -> "
          "jaw span %.0f mm (max %.0f) %s",
          gpt_axis_b * 180.0 / M_PI, gpt_width_class_.c_str(), w_cross * 1000.0,
          radial_yaw * 180.0 / M_PI, misalign_rad * 180.0 / M_PI, jaw_span_m * 1000.0,
          grip_max_width() * 1000.0, ok ? "OK" : (fixable ? "-> re-approach along the axis" : "-> too wide"));
        if (!ok) {
          char why[160];
          std::snprintf(why, sizeof(why), "jaw span %.0f mm > grip max %.0f mm (GPT-3D axis %.0f deg off the arm)",
            jaw_span_m * 1000.0, grip_max_width() * 1000.0, misalign_rad * 180.0 / M_PI);
          pick_reject_reason_ = why;
          return fixable ? "pick_bad_orientation" : "pick_too_wide";
        }
      } else if (fp.ok) {
        fp.cx = ax;
        fp.cy = ay;
        auto jc = check_jaw(fp, xy_b, joint1_x_m_, grip_max_width());
        const double depth_axis_yaw = fp.axis_yaw;
        const double depth_jaw_span_m = jc.jaw_span_m;
        const double depth_misalign_deg = jc.misalign_rad * 180.0 / M_PI;
        bool gpt_axis_override = false;
        // Cross-check edge-scatter false positives against GPT's 3D axis if available, recording both audit trails!
        if (!jc.ok && gpt_axis_odom_ok_) {
          const double gpt_axis_b = fold_axis(gpt_axis_yaw_odom_ - oyaw);
          const double mis_gpt = std::abs(fold_axis(gpt_axis_b - jc.radial_yaw));
          const double w_cross = width_class_prior_m(gpt_width_class_)[0];
          const double span_gpt = gpt_jaw_span_m(w_cross, mis_gpt);
          if (span_gpt <= grip_max_width() - 0.001) {
            gpt_axis_override = true;
            pick_object_["depth_pca_axis_yaw_rad"] = depth_axis_yaw;
            pick_object_["depth_pca_jaw_span_m"] = depth_jaw_span_m;
            pick_object_["depth_pca_misalign_deg"] = depth_misalign_deg;
            pick_object_["depth_pca_ok"] = false;
            jc.ok = true;
            jc.jaw_span_m = span_gpt;
            jc.misalign_rad = mis_gpt;
            fp.axis_yaw = gpt_axis_b;
          }
        }
        pick_object_["footprint_x_m"] = fp.cx;
        pick_object_["footprint_y_m"] = fp.cy;
        // Keep axis_yaw_rad strictly matched to the decision's jaw_span_m / misalign_deg / axis_source for bag recalc;
        // expose GPT's alternate re-approach hint under dedicated fields when !jc.ok.
        pick_object_["axis_yaw_rad"] = fp.axis_yaw;
        if (gpt_axis_odom_ok_ && !jc.ok) {
          pick_object_["reapproach_axis_yaw_rad"] = fold_axis(gpt_axis_yaw_odom_ - oyaw);
          pick_object_["reapproach_axis_source"] = "gpt_rgb_ray_plane";
        }
        pick_object_["length_m"] = fp.length_m;
        pick_object_["width_m"] = fp.width_m;
        pick_object_["jaw_span_m"] = jc.jaw_span_m;
        pick_object_["misalign_deg"] = jc.misalign_rad * 180.0 / M_PI;
        pick_object_["axis_source"] = gpt_axis_override ? "gpt_rgb_ray_plane_override" : "depth_pca";
        RCLCPP_DEBUG(
          get_logger(), "[물체 방향] footprint %.0fx%.0f mm, axis %+.0f deg, arm dir %+.0f deg (off %.0f deg) -> "
          "jaw span %.0f mm (max %.0f) %s", fp.length_m * 1000, fp.width_m * 1000, fp.axis_yaw * 180.0 / M_PI,
          jc.radial_yaw * 180.0 / M_PI, jc.misalign_rad * 180.0 / M_PI, jc.jaw_span_m * 1000,
          grip_max_width() * 1000, jc.ok ? "OK" : (jc.fixable ? "-> re-approach along the axis" : "-> too wide"));
        if (!jc.ok) {
          char why[160];
          std::snprintf(why, sizeof(why), "jaw span %.0f mm > grip max %.0f mm (axis %.0f deg off the arm)",
            jc.jaw_span_m * 1000, grip_max_width() * 1000, jc.misalign_rad * 180.0 / M_PI);
          pick_reject_reason_ = why;
          return jc.fixable ? "pick_bad_orientation" : "pick_too_wide";
        }
      } else {
        pick_reject_reason_ = "lying object orientation not measurable from depth PCA or GPT 3D axis -> re-observe";
        RCLCPP_WARN(get_logger(), "[물체 방향 확인] %s | 점=%zu", pick_reject_reason_.c_str(), xy_b.size());
        return "pick_unmeasured";
      }
    }
    RCLCPP_DEBUG(
      get_logger(), "[집기] mode=%s | axis (%.3f, %+.3f) base_link, grasp z %.3f, radius %.3f, top %.3f -> %s",
      pick_mode_.c_str(), ax, ay, gz, obj_radius_, top,
      execute ? "EXECUTE" : "plan only (dry_run:=false enable_arm:=true to move)");

    if (pick_mode_ == "curobo_rag_arc" && rag_db_) {
      pick_tm_.attempted = true;
      const auto t_pick0 = std::chrono::steady_clock::now();
      const auto t_plan0 = std::chrono::steady_clock::now();
      const auto q_pick_start = current_arm_q();
      const std::string wall_side = detect_nearby_wall_side(ax, ay, q_pick_start);
      if (!wall_side.empty()) {
        pick_object_["wall_side"] = wall_side;
        RCLCPP_DEBUG(
          get_logger(), "[PICK/WALL] Detected adjacent maze wall on '%s' side within 85 mm -> using steep wall-safe arc!",
          wall_side.c_str());
      }
      json margin_swap = json(nullptr);
      const auto plan = plan_pick_rag_arc(ax, ay, gz, is_upright, q_pick_start, wall_side, true, &margin_swap);
      if (!margin_swap.is_null()) {
        pick_object_["joint_margin_swap"] = margin_swap;
      }
      pick_tm_.rag_plan_s = secs_since(t_plan0);
      if (!plan.success) {
        pick_tm_.total_s = secs_since(t_pick0);
        RCLCPP_ERROR(get_logger(), "[집기 경로 거부] 안전 검사 실패: %s", plan.reject_reason.c_str());
        pick_reject_reason_ = plan.reject_reason;
        return "pick_out_of_reach";   // no arc from this base pose: the mission moves the base and retries
      }
      // Apply `arm_speed_scale_` ONLY to unloaded pick approach, while re-validating the retimed trajectory through
      // `CuRoboRagDb::validateTrajectoryAtDt` (`<= 3.20 rad/s` unloaded). Loaded lift stays >= `plan.dt_s` (`<= 2.40 rad/s`).
      double max_app_step_rad = 0.0;
      for (size_t i = 1; i < plan.approach_waypoints_rad.size(); ++i) {
        for (size_t k = 0; k < 4; ++k) {
          max_app_step_rad = std::max(
            max_app_step_rad, std::abs(plan.approach_waypoints_rad[i][k] - plan.approach_waypoints_rad[i - 1][k]));
        }
      }
      constexpr double kUnloadedMaxVelRadS = 3.20;
      constexpr double kLoadedLiftMaxVelRadS = 2.40;
      const double max_step_cfg = rag_db_->adapter().config().max_step_delta_rad;
      const double exec_app_dt_s = std::max({
        plan.dt_s / arm_speed_scale_,
        max_app_step_rad / (kUnloadedMaxVelRadS * 0.995),
        plan.dt_s * (max_app_step_rad / (max_step_cfg * 0.995))});
      double max_lift_step_rad = 0.0;
      for (size_t i = 1; i < plan.lift_waypoints_rad.size(); ++i) {
        for (size_t k = 0; k < 4; ++k) {
          max_lift_step_rad = std::max(
            max_lift_step_rad, std::abs(plan.lift_waypoints_rad[i][k] - plan.lift_waypoints_rad[i - 1][k]));
        }
      }
      const double exec_lift_dt_s = std::max(plan.dt_s, max_lift_step_rad / (kLoadedLiftMaxVelRadS * 0.995));
      if (!plan.approach_waypoints_rad.empty()) {
        const auto app_chk = rag_db_->validateTrajectoryAtDt(
          plan.approach_waypoints_rad.front(), plan.approach_waypoints_rad,
          plan.gripper_open_m, exec_app_dt_s, kUnloadedMaxVelRadS);
        if (!app_chk.accepted) {
          pick_tm_.total_s = secs_since(t_pick0);
          pick_reject_reason_ = "retimed_pick_app_" + app_chk.reject_reason;
          return "error: " + pick_reject_reason_;
        }
      }
      if (!plan.lift_waypoints_rad.empty()) {
        const auto lift_chk = rag_db_->validateTrajectoryAtDt(
          plan.q_grasp_rad, plan.lift_waypoints_rad,
          plan.gripper_closed_m, exec_lift_dt_s, kLoadedLiftMaxVelRadS);
        if (!lift_chk.accepted) {
          pick_tm_.total_s = secs_since(t_pick0);
          pick_reject_reason_ = "retimed_pick_lift_" + lift_chk.reject_reason;
          return "error: " + pick_reject_reason_;
        }
      }
      const double eff_app_scale = plan.dt_s / exec_app_dt_s;
      const double app_dur = static_cast<double>(plan.approach_waypoints_rad.size()) * exec_app_dt_s;
      const double lift_dur = static_cast<double>(plan.lift_waypoints_rad.size()) * exec_lift_dt_s;
      RCLCPP_DEBUG(
        get_logger(),
        "[집기 경로] ACCEPTED record=%s (plan %.2f ms) | pitch %.1f deg | hw_sag_lift +%.1f mm | fk_err %.3f mm | "
        "grasp [%.3f %.3f %.3f %.3f] | approach %zu pts (%.2f s @ %.2fx) | lift %zu pts (%.2f s @ %.2fx)",
        plan.selected_record_id.c_str(), pick_tm_.rag_plan_s * 1000.0,
        plan.pitch_deg, plan.hw_sag_lift_z_mm, plan.fk_error_mm,
        plan.q_grasp_rad[0], plan.q_grasp_rad[1], plan.q_grasp_rad[2], plan.q_grasp_rad[3],
        plan.approach_waypoints_rad.size(), app_dur, eff_app_scale,
        plan.lift_waypoints_rad.size(), lift_dur, plan.dt_s / exec_lift_dt_s);

      if (want_cut_off_check) {
        pick_object_["cut_off_top_row"] = true;
        pick_object_["cut_off_bypassed"] = true;
        pick_object_["cut_off_major_len_m"] = obj_major_len_m_;
        pick_object_["cut_off_min_len_75pct_m"] = cut_off_min_len_m;
        RCLCPP_DEBUG(
          get_logger(),
          "[집기] top row touched, but visible major_len %.0f mm >= %.0f mm (75%% class length) and jaw+IK valid -> grasping immediately",
          obj_major_len_m_ * 1000.0, cut_off_min_len_m * 1000.0);
      }

      if (!execute) {
        pick_tm_.total_s = secs_since(t_pick0);
        return "pick_planned";
      }

      // Smooth Sport <= 2.40 rad/s joint3-leading S-curve pre-align if arm is not at pose_look
      smooth_align_arm_to(plan.approach_waypoints_rad.front(), 2.40, "pre-pick pose_look");

      // Open gripper concurrently at start of high-z joint3-leading dome arc (saves 0.70 s idle wait!)
      if (enable_gripper_) {
        const auto t_go = std::chrono::steady_clock::now();
        double g_cur = gripper_open_;
        bool g_known = false;
        {
          std::lock_guard<std::mutex> lock(js_mutex_);
          g_known = gripper_seen_;
          g_cur = gripper_pos_m_;
        }
        trajectory_msgs::msg::JointTrajectory g_traj;
        g_traj.joint_names = {gripper_joint_};
        trajectory_msgs::msg::JointTrajectoryPoint gpt;
        gpt.positions = {gripper_open_};
        gpt.time_from_start = rclcpp::Duration::from_seconds(gripper_move_time_s_);
        g_traj.points.push_back(gpt);
        gripper_pub_->publish(g_traj);
        if (!g_known || g_cur < gripper_open_ - 0.004) {
          RCLCPP_DEBUG(get_logger(), "[동작 실행] opening gripper concurrently with dome-arc swing (%.2f s)...", gripper_move_time_s_);
        }
        pick_tm_.gripper_open_s = secs_since(t_go);
      }
      const auto t_app = std::chrono::steady_clock::now();
      arm_pub_->publish(build_arm_trajectory(plan.approach_waypoints_rad, exec_app_dt_s));
      RCLCPP_DEBUG(get_logger(), "[동작 실행] publishing Sport 20Hz joint3-leading dome-arc approach (%.2f s)...", app_dur);
      const double wait_app_s = std::max(app_dur + 0.14, enable_gripper_ ? (gripper_move_time_s_ + 0.05) : 0.0);
      sleep_ros(wait_app_s);
      if (!plan.approach_waypoints_rad.empty()) {wait_arm_at(plan.approach_waypoints_rad.back(), 3.0 * app_dur + 1.0, "grasp pose");}
      pick_tm_.arm_approach_s = secs_since(t_app);
      if (cancel_) {
        pick_tm_.total_s = secs_since(t_pick0);
        return "cancelled";
      }

      struct LiftWatchGuard
      {
        GeminiActionNode * self;
        ~LiftWatchGuard() {std::lock_guard<std::mutex> lk(self->js_mutex_); self->lift_watch_active_ = false;}
      } lift_guard{this};
      {
        std::lock_guard<std::mutex> lock(js_mutex_);
        lift_watch_active_ = false;
        lift_watch_dropped_ = false;
        lift_watch_opened_ = false;
      }

      const double open_thresh_m = gripper_open_ - 0.0015;
      bool holding = dry_run_;
      double g_pos = gripper_close_;
      uint64_t lift_start_seq = 0;
      if (enable_gripper_) {
        const auto t_gc = std::chrono::steady_clock::now();
        const auto gc = close_gripper_for_pick();
        pick_tm_.gripper_close_s = secs_since(t_gc);
        g_pos = gc.pos_m;
        lift_start_seq = gc.settled_seq;
        if (gc.status == GripCloseStatus::CANCELLED || cancel_) {
          pick_tm_.total_s = secs_since(t_pick0);
          return "cancelled";
        }
        if (gc.status != GripCloseStatus::CONTACT_CANDIDATE) {
          pick_tm_.total_s = secs_since(t_pick0);
          const char * why_tag =
            gc.status == GripCloseStatus::STILL_OPEN ? "gripper stayed open (no close response)" :
            gc.status == GripCloseStatus::FEEDBACK_STALE ? "gripper /joint_states feedback stale" :
            gc.status == GripCloseStatus::FULLY_CLOSED ? "fingers closed on empty air before lift" :
            "gripper did not settle in contact band";
          RCLCPP_WARN(
            get_logger(), "[5/5 GRIP] lift blocked: %s (gripper %.4f m, valid [%.4f, %.4f] m, retries=%d)",
            why_tag, g_pos, holding_threshold_m_, open_thresh_m, gc.retries);
          pick_reject_reason_ = why_tag;
          return gc.status == GripCloseStatus::FEEDBACK_STALE ? "error: gripper feedback stale" : "pick_missed";
        }
        holding = true;
      } else if (!dry_run_) {
        pick_tm_.total_s = secs_since(t_pick0);
        pick_reject_reason_ = "enable_gripper is false";
        return "error: gripper disabled";
      }
      if (plan.lift_waypoints_rad.empty()) {
        pick_tm_.total_s = secs_since(t_pick0);
        pick_reject_reason_ = "empty lift waypoints";
        return "error: empty lift plan";
      }
      const auto t_lf = std::chrono::steady_clock::now();
      arm_pub_->publish(build_arm_trajectory(plan.lift_waypoints_rad, exec_lift_dt_s));
      std::array<uint64_t, 4> lift_arm_seq0{0, 0, 0, 0};
      std::array<int64_t, 4> lift_arm_stamp0{0, 0, 0, 0};
      {
        std::lock_guard<std::mutex> lock(js_mutex_);
        lift_arm_seq0 = arm_seq_;
        lift_arm_stamp0 = arm_stamp_ns_;
      }
      RCLCPP_DEBUG(
        get_logger(), "[동작 실행] publishing Sport 20Hz smooth lift arc (%.2f s) | gripper %.4f m (holding=YES)",
        lift_dur, g_pos);
      // Watch EVERY buffered /joint_states sample through the lift + arm arrival + one fresh post-arrival sample
      // so transient dips between 20 ms polls or packets arriving right after `lift_dur` are always caught.
      const auto lift_timer = ros_timer();
      double g_min = g_pos;
      double drop_s = -1.0;
      bool opened_during_lift = false;
      uint64_t scan_seq = lift_start_seq;
      struct LiftGripSnap
      {
        double pos_m{0.0};
        uint64_t seq{0};
        int64_t grip_stamp_ns{0};
        int64_t max_joint_stamp_ns{0};
        std::chrono::steady_clock::time_point rx{};
      };
      auto drain_lift_hist = [&]() -> LiftGripSnap {
          std::lock_guard<std::mutex> lock(js_mutex_);
          g_min = std::min(g_min, lift_watch_min_m_);
          if (holding && drop_s < 0.0 && lift_watch_dropped_) {
            drop_s = lift_timer.elapsed();
          }
          if (holding && lift_watch_opened_) {
            opened_during_lift = true;
          }
          for (const auto & s : gripper_hist_) {
            if (s.seq <= scan_seq) {continue;}
            scan_seq = s.seq;
            g_min = std::min(g_min, s.pos_m);
            if (holding && drop_s < 0.0 && s.pos_m <= holding_threshold_m_) {
              drop_s = lift_timer.elapsed();
            }
            if (holding && s.pos_m >= open_thresh_m) {
              opened_during_lift = true;
            }
          }
          scan_seq = std::max(scan_seq, gripper_seq_);
          int64_t max_ns = gripper_stamp_ns_;
          for (size_t j = 0; j < 4; ++j) {
            max_ns = std::max(max_ns, arm_stamp_ns_[j]);
          }
          return {gripper_pos_m_, scan_seq, gripper_stamp_ns_, max_ns, gripper_rx_steady_};
        };
      while (!lift_timer.expired(lift_dur + 0.14) && !cancel_) {
        std::this_thread::sleep_for(20ms);
        drain_lift_hist();
      }
      if (cancel_) {
        pick_tm_.arm_lift_s = secs_since(t_lf);
        pick_tm_.total_s = secs_since(t_pick0);
        return "cancelled";
      }
      bool lift_arrived = true;
      if (drop_s < 0.0) {
        lift_arrived = wait_arm_at(
          plan.lift_waypoints_rad.back(), 2.0 * lift_dur + 1.0, "lift pose",
          &lift_arm_seq0, &lift_arm_stamp0, 0.065);
        drain_lift_hist();
      }
      if (cancel_) {
        pick_tm_.arm_lift_s = secs_since(t_lf);
        pick_tm_.total_s = secs_since(t_pick0);
        return "cancelled";
      }
      LiftGripSnap arrival_snap = drain_lift_hist();
      double g_after = arrival_snap.pos_m;
      bool got_post_lift_sample = dry_run_;
      if (!dry_run_ && enable_gripper_ && lift_arrived && drop_s < 0.0) {
        const uint64_t arrival_seq = arrival_snap.seq;
        const int64_t arrival_floor_stamp_ns = arrival_snap.max_joint_stamp_ns;
        const auto post_timer = ros_timer();
        const auto post_t0 = std::chrono::steady_clock::now();
        while (!post_timer.expired(0.35) && secs_since(post_t0) < (0.35 * sim_wall_cap_factor_ + 1.0) && !cancel_) {
          const LiftGripSnap snap = drain_lift_hist();
          g_after = snap.pos_m;
          if (drop_s >= 0.0) {break;}
          if (snap.seq > arrival_seq &&
            arrival_floor_stamp_ns > 0 &&
            snap.grip_stamp_ns > arrival_floor_stamp_ns &&
            snap.rx >= post_t0)
          {
            got_post_lift_sample = true;
            break;
          }
          std::this_thread::sleep_for(20ms);
        }
      }
      if (cancel_) {
        pick_tm_.arm_lift_s = secs_since(t_lf);
        pick_tm_.total_s = secs_since(t_pick0);
        return "cancelled";
      }
      pick_tm_.arm_lift_s = secs_since(t_lf);
      pick_tm_.total_s = secs_since(t_pick0);
      RCLCPP_DEBUG(
        get_logger(), "[5/5 LIFT] gripper at close %.4f m, post-lift %.4f m, min during lift %.4f m%s",
        g_pos, g_after, g_min,
        drop_s >= 0.0 ? (" -> DROPPED " + std::to_string(drop_s).substr(0, 4) + " s into the lift").c_str() : "");
      if (holding && (drop_s >= 0.0 || (!dry_run_ && enable_gripper_ && g_after <= holding_threshold_m_))) {
        pick_reject_reason_ = "dropped during lift";
        return "pick_dropped";
      }
      if (!lift_arrived) {
        pick_reject_reason_ = "arm did not reach lift pose";
        return "error: lift pose unverified";
      }
      if (!got_post_lift_sample) {
        pick_reject_reason_ = "no fresh /joint_states after lift arrival";
        return "error: lift grip unverified";
      }
      if (!dry_run_ && enable_gripper_ && (opened_during_lift || g_after >= open_thresh_m)) {
        pick_reject_reason_ = "gripper opened above holding band after lift";
        return "pick_missed";
      }
      if (holding) {start_grasp_check(g_after);}
      if (cancel_) {return "cancelled";}
      return holding ? "picked" : "pick_missed";
    }

    if (!pick_client_->wait_for_action_server(3s)) {
      RCLCPP_ERROR(get_logger(), "[집기 오류] 동작 서버를 찾지 못했습니다: %s", pick_action_.c_str());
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
      RCLCPP_ERROR(get_logger(), "[집기 오류] 동작 요청이 거부됐습니다");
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
    RCLCPP_DEBUG(
      get_logger(), "[집기] %s: %s | pitch %.0f deg | holding %s (gripper %.4f m) | %.1f s",
      r->success ? "OK" : "FAILED", r->message.c_str(), r->pitch_deg, r->holding ? "YES" : "no",
      r->gripper_position_m, r->elapsed_s);
    if (!r->success) {return r->message.rfind("missed", 0) == 0 ? "pick_missed" : "pick_failed";}
    if (!execute) {return "pick_planned";}
    return r->holding ? "picked" : "pick_missed";
  }

  // Execute Sport 20Hz graceful place (`over_bin_lip=true` clears 25mm bin front lip -> soft vertical touchdown ->
  // stationary gentle open -> vertical-first liftoff back to `pose_look` for visual verification!).
  std::string do_place(bool over_bin_lip)
  {
    if (!rag_db_) {
      RCLCPP_ERROR(get_logger(), "[배치 오류] 경로 데이터베이스가 준비되지 않았습니다");
      return "place_unavailable";
    }
    const auto q_now = current_arm_q();
    const double yaw_init = std::clamp(q_now[0], -2.96, 2.96);
    double px = over_bin_lip ? 0.232 : (joint1_x_m_ + 0.285 * std::cos(yaw_init));
    double py = over_bin_lip ? 0.0 : (0.285 * std::sin(yaw_init));
    if (has_target_) {
      double ox = 0.0, oy = 0.0, oyaw = 0.0;
      if (odom_fresh(ox, oy, oyaw)) {
        const double dx = target_x_ - ox, dy = target_y_ - oy;
        const double bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
        const double by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
        const double rx_j1 = bx - joint1_x_m_, ry_j1 = by;
        const double r_j1 = std::max(1e-4, std::hypot(rx_j1, ry_j1));
        const double yaw_t = std::clamp(std::atan2(ry_j1, rx_j1), -2.98, 2.98);
        if (over_bin_lip && std::abs(yaw_t) <= 0.65) {
          // Front sorting bin's inner back wall / AprilTag (`bx ~ 0.33 m`) -> step 95 mm toward bin center!
          const double adj_x = (bx > 0.275) ? (bx - 0.095) : bx;
          px = std::clamp(adj_x, 0.205, 0.258);
          py = std::clamp(by, -0.075, 0.075);
        } else {
          // Omnidirectional 360-deg cylindrical place target (`r_j1 in [0.225, 0.335] m`)
          const double r_adj = (over_bin_lip && r_j1 > 0.355) ? (r_j1 - 0.095) : r_j1;
          const double r_clamped = std::clamp(r_adj, over_bin_lip ? 0.255 : 0.225, 0.335);
          px = joint1_x_m_ + r_clamped * std::cos(yaw_t);
          py = r_clamped * std::sin(yaw_t);
        }
      }
    }
    if (over_bin_lip && place_base_xy_) {
      // Arm-only lateral/radial compensation in base_link (supports square, diagonal +-20..65 deg, and 90-deg side-arm bin drops)
      const double rx_j1 = (*place_base_xy_)[0] - joint1_x_m_, ry_j1 = (*place_base_xy_)[1];
      const double yaw_t = std::clamp(std::atan2(ry_j1, rx_j1), -2.98, 2.98);
      if (std::abs(yaw_t) > 0.08) {
        const double r_clamped = std::clamp(std::hypot(rx_j1, ry_j1), 0.255, 0.340);
        px = joint1_x_m_ + r_clamped * std::cos(yaw_t);
        py = r_clamped * std::sin(yaw_t);
      } else {
        px = std::clamp((*place_base_xy_)[0], 0.205, 0.258);
        py = std::clamp((*place_base_xy_)[1], -0.075, 0.075);
      }
      RCLCPP_DEBUG(get_logger(), "[PLACE] bin spot requested (%.3f, %+.3f) m base -> (%.3f, %+.3f) m (joint1 %+.0f deg)",
        (*place_base_xy_)[0], (*place_base_xy_)[1], px, py, yaw_t * 180.0 / M_PI);
    } else if (!over_bin_lip && place_base_xy_) {
      // requested floor spot (base_link) on the same reach cylinder around joint1
      const double rx_j1 = (*place_base_xy_)[0] - joint1_x_m_, ry_j1 = (*place_base_xy_)[1];
      const double yaw_t = std::clamp(std::atan2(ry_j1, rx_j1), -2.98, 2.98);
      const double r_clamped = std::clamp(std::hypot(rx_j1, ry_j1), 0.225, 0.335);
      px = joint1_x_m_ + r_clamped * std::cos(yaw_t);
      py = r_clamped * std::sin(yaw_t);
      RCLCPP_DEBUG(get_logger(), "[PLACE] floor spot requested (%.3f, %+.3f) m base -> (%.3f, %+.3f) m",
        (*place_base_xy_)[0], (*place_base_xy_)[1], px, py);
    }
    const bool diagonal_bin_drop = over_bin_lip && std::abs(std::atan2(py, px - joint1_x_m_)) > 0.08;
    // Diagonal / side-arm pocket drops cross the bin's 160 mm tall side wall (`z_base = +0.150 m` with floor at `-0.010 m`):
    // `pz = 0.130 m` (`140 mm` above floor = 20 mm inside rim) keeps `wrist_j4` (`>= 195 mm` above floor at pitch >= 26 deg)
    // and the D435 bracket completely ABOVE the 160 mm side wall! Head-on drops across the 25 mm front lip use `pz = 0.080 m`.
    const double pz = over_bin_lip ? (diagonal_bin_drop ? 0.130 : 0.080) : 0.024;
    const bool execute = enable_arm_ && !dry_run_;

    pick_tm_.attempted = true;
    const auto t_pl0 = std::chrono::steady_clock::now();
    const auto plan = rag_db_->planSmoothPlaceFromRag(
      q_now, {px, py, pz}, over_bin_lip, use_hw_sag_comp_, holding_threshold_m_);
    pick_tm_.rag_plan_s = secs_since(t_pl0);
    if (!plan.success) {
      pick_tm_.total_s = secs_since(t_pl0);
      RCLCPP_ERROR(get_logger(), "[배치 경로 거부] 안전 검사 실패: %s", plan.reject_reason.c_str());
      return "place_failed";
    }

    // Loaded placement descent is velocity-guarded (`<= 1.80 rad/s`, including `q_now -> wp[0]`) and re-validated via
    // `ActionAdapter` so the carried item never sways; empty-handed retract scales up to `arm_speed_scale_` (`<= 3.20 rad/s`).
    double max_desc_step_rad = 0.0;
    {
      std::array<double, 4> prev = q_now;
      for (const auto & wp : plan.approach_waypoints_rad) {
        for (size_t k = 0; k < 4; ++k) {
          max_desc_step_rad = std::max(max_desc_step_rad, std::abs(wp[k] - prev[k]));
        }
        prev = wp;
      }
    }
    double max_ret_step_rad = 0.0;
    {
      std::array<double, 4> prev = plan.q_grasp_rad;
      for (const auto & wp : plan.lift_waypoints_rad) {
        for (size_t k = 0; k < 4; ++k) {
          max_ret_step_rad = std::max(max_ret_step_rad, std::abs(wp[k] - prev[k]));
        }
        prev = wp;
      }
    }
    constexpr double kLoadedPlaceMaxVelRadS = 1.80;
    constexpr double kUnloadedRetMaxVelRadS = 3.20;
    const double max_step_cfg = rag_db_->adapter().config().max_step_delta_rad;
    const double exec_desc_dt_s = std::max({
      plan.dt_s,
      max_desc_step_rad / (kLoadedPlaceMaxVelRadS * 0.995),
      plan.dt_s * (max_desc_step_rad / (max_step_cfg * 0.995))});
    const double exec_ret_dt_s = std::max({
      plan.dt_s / arm_speed_scale_,
      max_ret_step_rad / (kUnloadedRetMaxVelRadS * 0.995),
      plan.dt_s * (max_ret_step_rad / (max_step_cfg * 0.995))});
    const auto desc_chk = rag_db_->validateTrajectoryAtDt(
      q_now, plan.approach_waypoints_rad, plan.gripper_closed_m, exec_desc_dt_s, kLoadedPlaceMaxVelRadS);
    if (!desc_chk.accepted) {
      pick_tm_.total_s = secs_since(t_pl0);
      RCLCPP_ERROR(get_logger(), "[배치 경로 거부] 하강 경로 안전 검사 실패: %s", desc_chk.reject_reason.c_str());
      return "place_failed";
    }
    const auto ret_chk = rag_db_->validateTrajectoryAtDt(
      plan.q_grasp_rad, plan.lift_waypoints_rad, plan.gripper_open_m, exec_ret_dt_s, kUnloadedRetMaxVelRadS);
    if (!ret_chk.accepted) {
      pick_tm_.total_s = secs_since(t_pl0);
      RCLCPP_ERROR(get_logger(), "[배치 경로 거부] 후퇴 경로 안전 검사 실패: %s", ret_chk.reject_reason.c_str());
      return "place_failed";
    }
    const double desc_dur = static_cast<double>(plan.approach_waypoints_rad.size()) * exec_desc_dt_s;
    const double ret_dur = static_cast<double>(plan.lift_waypoints_rad.size()) * exec_ret_dt_s;
    RCLCPP_DEBUG(
      get_logger(),
      "[PLACE/RAG] ACCEPTED (%s) record=%s (%.2f ms) | target (%.3f, %+.3f, %.3f) m | pitch %.1f deg | fk_err %.3f mm | "
      "descent %zu pts (%.2f s @ %.2fx) -> gentle open (%.2f s) -> vertical retract %zu pts (%.2f s @ %.2fx)",
      over_bin_lip ? (diagonal_bin_drop ? "BIN_OVER_SIDE_WALL" : "BIN_OVER_LIP") : "GENTLE_FLOOR",
      plan.selected_record_id.c_str(), pick_tm_.rag_plan_s * 1000.0,
      px, py, pz, plan.pitch_deg, plan.fk_error_mm,
      plan.approach_waypoints_rad.size(), desc_dur, plan.dt_s / exec_desc_dt_s, gripper_move_time_s_,
      plan.lift_waypoints_rad.size(), ret_dur, plan.dt_s / exec_ret_dt_s);

    if (!execute) {
      pick_tm_.total_s = secs_since(t_pl0);
      return "place_planned";
    }

    const auto t_desc = std::chrono::steady_clock::now();
    arm_pub_->publish(build_arm_trajectory(plan.approach_waypoints_rad, exec_desc_dt_s));
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] Sport 20Hz %s descent (%.2f s)...",
      over_bin_lip ? (diagonal_bin_drop ? "over-side-wall bin" : "over-lip bin") : "gentle floor", desc_dur);
    sleep_ros(desc_dur + 0.14);
    if (!plan.approach_waypoints_rad.empty()) {
      wait_arm_at(plan.approach_waypoints_rad.back(), 3.0 * desc_dur + 1.0, "release pose", nullptr, nullptr, 0.075);
    }
    pick_tm_.arm_approach_s = secs_since(t_desc);
    if (cancel_) {
      pick_tm_.total_s = secs_since(t_pl0);
      return "cancelled";
    }
    const std::string place_id = std::to_string(std::time(nullptr));
    save_frame(place_id + "_place_pre");   // diagnosis: item still in the fingers above the release point

    if (enable_gripper_) {
      const auto t_go = std::chrono::steady_clock::now();
      execute_gripper(true);
      std::this_thread::sleep_for(120ms);
      pick_tm_.gripper_open_s = secs_since(t_go);
    }
    sleep_ros(0.3);
    save_frame(place_id + "_place_open");   // diagnosis: where the released item went

    const auto t_ret = std::chrono::steady_clock::now();
    arm_pub_->publish(build_arm_trajectory(plan.lift_waypoints_rad, exec_ret_dt_s));
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] Sport 20Hz vertical-first retract to pose_look (%.2f s)...", ret_dur);
    sleep_ros(ret_dur + 0.14);
    // the verify frame must be taken from pose_look, not while still retracting (depth showed 0 points in the bin)
    if (!plan.lift_waypoints_rad.empty()) {wait_arm_at(plan.lift_waypoints_rad.back(), 3.0 * ret_dur + 1.0, "pose_look");}
    pick_tm_.arm_lift_s = secs_since(t_ret);
    pick_tm_.total_s = secs_since(t_pl0);
    return over_bin_lip ? "placed_in_bin" : "placed";
  }

  // Predicted ground-plane distance to stored target from odometry.
  double expected_distance()
  {
    double ox, oy, oyaw;
    odom_fresh(ox, oy, oyaw);
    const double dx = target_x_ - ox, dy = target_y_ - oy;
    const double bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
    const double by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
    if (wrist_camera_mode_) {
      return std::hypot(bx, by);
    }
    return std::hypot(bx - camera_offset_m_, by - camera_y_m_);
  }

  // Project the stored target into the current image and measure depth there.
  TargetMeasure project_target(const sensor_msgs::msg::CameraInfo & info, const cv::Mat & depth)
  {
    double ox, oy, oyaw;
    odom_fresh(ox, oy, oyaw);
    const double dx = target_x_ - ox, dy = target_y_ - oy;
    const double bx = std::cos(oyaw) * dx + std::sin(oyaw) * dy;
    const double by = -std::sin(oyaw) * dx + std::cos(oyaw) * dy;
    if (wrist_camera_mode_) {
      TargetMeasure m;
      m.range_m = std::hypot(bx, by);
      const auto uvd = FactrioKinematics::base3dToWristNormalizedUvd(
        {bx, by, target_z_base_}, depth.cols, depth.rows,
        info.k[0], info.k[4], info.k[2], info.k[5], current_arm_q());
      if (uvd[2] <= 0.025 || uvd[0] < 0.0 || uvd[0] > 1.0 || uvd[1] < 0.0 || uvd[1] > 1.0) {
        return m;
      }
      m = measure(uvd[0], uvd[1], info, depth);
      if (!m.depth_valid) {
        m.range_m = std::hypot(bx, by);
      }
      return m;
    }
    const double z = bx - camera_offset_m_, y = by - camera_y_m_;
    TargetMeasure m;
    m.range_m = std::hypot(z, y);
    if (z <= 0.01) {
      return m;
    }
    const double u = info.k[2] + info.k[0] * (-y) / z;
    const double v = info.k[5] + info.k[4] * target_y_cam_ / z;
    m = measure(u / depth.cols, std::clamp(v / depth.rows, 0.0, 1.0), info, depth);
    if (!m.depth_valid) {
      m.range_m = std::hypot(z, y);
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
    if (wrist_camera_mode_) {
      const auto pb = FactrioKinematics::wristPixelDepthToBase3d(
        m.u_px, m.v_px, m.z_m, info.k[0], info.k[4], info.k[2], info.k[5], current_arm_q());
      m.base_x_m = pb[0];
      m.base_y_m = pb[1];
      m.base_z_m = pb[2];
      m.range_m = std::hypot(pb[0], pb[1]);
      m.bearing_deg = deg(std::atan2(pb[1], pb[0]));
    } else {
      const double x_m = (m.u_px - cx) * m.z_m / fx;
      m.base_x_m = camera_offset_m_ + m.z_m;
      m.base_y_m = camera_y_m_ - x_m;
      m.base_z_m = floor_z_base_m_ + camera_height_m_ - (m.v_px - info.k[5]) * m.z_m / info.k[4];
      m.range_m = std::hypot(x_m, m.z_m);
    }
    m.depth_valid = true;
    return m;
  }

  // True if the depth pixel is something standing up from the floor (not the floor itself),
  // returning its horizontal distance in base_link when `range_out_m` is non-null.
  bool is_obstacle(
    int u, int v, uint16_t d_mm, const sensor_msgs::msg::CameraInfo & info,
    const std::array<double, 4> & q_arm, double * range_out_m = nullptr) const
  {
    if (d_mm < 100) {return false;}
    const double z = d_mm / 1000.0;
    if (wrist_camera_mode_) {
      // Mask robot's own gripper jaws / held object in lower Wrist-D435 FoV (`z_opt < 0.185 m`)
      if (z < 0.185 && v >= static_cast<int>(info.height * 0.45)) {return false;}
      const auto pb = FactrioKinematics::wristPixelDepthToBase3d(
        u, v, z, info.k[0], info.k[4], info.k[2], info.k[5], q_arm);
      // Mask Waffle Pi front chassis/bumper (`x < 0.150 m`) and gripper TCP neighborhood (`< 0.095 m`)
      if (pb[0] < 0.150 && std::abs(pb[1]) < 0.165) {return false;}
      const auto ee = FactrioKinematics::armForwardKinematics(q_arm);
      if (std::hypot(std::hypot(pb[0] - ee[0], pb[1] - ee[1]), pb[2] - ee[2]) < 0.095) {return false;}
      // Require true vertical obstacle clearance above floor (`floor_margin_m_ + 0.015` = 40mm cancels wrist sag)
      if ((pb[2] - floor_z_base_m_) <= floor_margin_m_ + 0.015) {return false;}
      if (range_out_m) {*range_out_m = std::hypot(pb[0], pb[1]);}
      return true;
    }
    const double below_camera = (v - info.k[5]) * z / info.k[4];  // +down, meters
    if (range_out_m) {*range_out_m = z;}
    return below_camera < camera_height_m_ - floor_margin_m_;
  }

  // Min obstacle horizontal distance per grid cell (floor removed), as text for the prompt and the log.
  std::string depth_grid_text(const cv::Mat & depth, const sensor_msgs::msg::CameraInfo & info) const
  {
    const auto q_arm = current_arm_q();
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    for (int r = 0; r < grid_rows_; ++r) {
      for (int c = 0; c < grid_cols_; ++c) {
        const int x0 = c * depth.cols / grid_cols_, x1 = (c + 1) * depth.cols / grid_cols_;
        const int y0 = r * depth.rows / grid_rows_, y1 = (r + 1) * depth.rows / grid_rows_;
        double best_m = 0.0;
        for (int y = y0; y < y1; y += 2) {
          for (int x = x0; x < x1; x += 2) {
            const uint16_t d = depth.at<uint16_t>(y, x);
            double rm = 0.0;
            if (is_obstacle(x, y, d, info, q_arm, &rm) && (best_m == 0.0 || rm < best_m)) {
              best_m = rm;
            }
          }
        }
        ss << (c ? " " : "  ") << std::setw(5) << best_m;
      }
      ss << "\n";
    }
    return ss.str();
  }

  // Nearest obstacle (floor removed) in the central corridor the robot drives into. 0 = free.
  double center_clearance(
    const cv::Mat & depth, const sensor_msgs::msg::CameraInfo & info, int * count_out = nullptr) const
  {
    const auto q_arm = current_arm_q();
    const int x0 = static_cast<int>(depth.cols * (0.5 - corridor_fraction_ / 2));
    const int x1 = static_cast<int>(depth.cols * (0.5 + corridor_fraction_ / 2));
    std::vector<double> vals;
    for (int y = 0; y < depth.rows; y += 2) {
      for (int x = x0; x < x1; x += 2) {
        const uint16_t d = depth.at<uint16_t>(y, x);
        double rm = 0.0;
        if (is_obstacle(x, y, d, info, q_arm, &rm)) {vals.push_back(rm);}
      }
    }
    if (count_out) {*count_out = static_cast<int>(vals.size());}
    if (static_cast<int>(vals.size()) < obstacle_min_px_) {
      return 0.0;
    }
    std::nth_element(vals.begin(), vals.begin() + (obstacle_min_px_ - 1), vals.end());
    return vals[obstacle_min_px_ - 1];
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
          {"action", {{"type", "string"}, {"enum", {"goto_target", "pick", "place", "bin_place", "arrived",
                "search", "not_found", "hold", "move", "arm", "gripper", "stop"}}}},
          {"target_name", {{"type", "string"}, {"description", "object to approach, empty if none"}}},
          {"target_u", {{"type", "number"},
            {"description", "target grasp cross-section center x in the image, 0=left 1=right, -1 if not visible"}}},
          {"target_v", {{"type", "number"},
            {"description", "target grasp cross-section center y in the image, 0=top 1=bottom, -1 if not visible"}}},
          {"posture", {{"type", "string"}, {"enum", {"upright", "lying", "none"}},
            {"description", "upright if standing vertically on its base, lying if horizontal/tilted on the floor, none if no item"}}},
          {"axis_u1", {{"type", "number"},
            {"description", "for lying items: point 1 x (0..1) on the visible long body centerline; -1 if upright or none"}}},
          {"axis_v1", {{"type", "number"},
            {"description", "for lying items: point 1 y (0..1) on the visible long body centerline; -1 if upright or none"}}},
          {"axis_u2", {{"type", "number"},
            {"description", "for lying items: point 2 x (0..1) spaced apart along the visible long body centerline; -1 if upright or none"}}},
          {"axis_v2", {{"type", "number"},
            {"description", "for lying items: point 2 y (0..1) spaced apart along the visible long body centerline; -1 if upright or none"}}},
          {"width_class", {{"type", "string"},
            {"enum", {"can", "pet_body", "pet_neck", "carton", "unknown", "none"}},
            {"description", "cross-section type at (target_u, target_v); none if not picking an item"}}},
          {"transparent", {{"type", "boolean"},
            {"description", "true if the item is a clear/translucent plastic bottle where stereo depth may see through to the floor"}}},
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
          "posture", "axis_u1", "axis_v1", "axis_u2", "axis_v2", "width_class", "transparent",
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
       << "- pick: the instruction asks to pick up / grab the object (including lying-down or crushed/dented "
       << "cans, PET bottles, and paper packs, e.g. '캔 집어', '찌그러진 페트병 집어'). Whenever a pick/grab "
       << "instruction is given and the target object is visible anywhere in the image (even off-center during a "
       << "sideways arm view), ALWAYS choose action='pick' directly rather than 'goto_target' (the 360-deg arm IK "
       << "planner decides reach automatically). Set target_u/target_v "
       << "to the middle of the graspable main body (for a PET bottle, pick the cylindrical body waist, NOT the cap tip!). "
       << "Also fill posture ('upright' vs 'lying'), width_class ('can', 'pet_body', 'pet_neck', 'carton', 'unknown'), "
       << "and transparent (true for clear/translucent PET bottles). Whenever posture='lying', set (axis_u1, axis_v1) "
       << "and (axis_u2, axis_v2) to two well-separated points (at least 0.15 apart in normalized image coords) "
       << "lying along the VISIBLE long centerline of the body (they do NOT need to be the physical ends if an end is "
       << "clipped by the image edge); set all four to -1 if posture='upright' or not picking.\n"
       << "- place: the instruction asks to neatly/gently set the held object down on the floor or a spot "
       << "(e.g. '내려놔', '이쁘게 내려놔', '바닥에 놓아'). Do NOT use raw gripper open! Use action='place' "
       << "(set target_u/target_v=-1 to place neatly right in front, or point to the requested spot).\n"
       << "- bin_place: the instruction asks to put/place the held object into a recycling/sorting bin "
       << "(e.g. '적재함에 내려놔', '페트병 수거함에 넣어'). If the bin (White PLA box / AprilTag) is visible, "
       << "set target_u/target_v to the bin's inner back wall/tag or center; if not visible yet, use search.\n"
       << "- hold: MANDATORY (AGENTS.md) if >=2 candidate objects match an ambiguous instruction, "
       << "if objects are entangled, or if the requested object is clearly absent when picking without search.\n"
       << "- search: the object is not visible; the robot turns in place (angle_deg sign: + left, "
       << "- right) and looks again.\n"
       << "- not_found: you searched all around (see previous steps) and it is not there.\n"
       << "If several objects match and the instruction does not say which, use hold.\n"
       << "Other instructions:\n"
       << "- move: turn angle_deg then drive distance_m (|distance_m| <= " << max_distance_m_
       << ", |angle_deg| <= " << max_angle_deg_ << ").\n"
       << "- arm: go to arm_pose. gripper: open or close.\n"
       << "- stop: unclear, unsafe, or ambiguous.\n"
       << "Use -1 for target_u/target_v and axis_u1..axis_v2 when unused, false for transparent, "
       << "0 or \"none\" for other unused fields. Answer in the given JSON schema only.";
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
      RCLCPP_DEBUG(
        get_logger(), "[동작 실행] dry_run -> would turn %+.1f deg, drive %.3f m", turn_deg,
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
    const auto timer = ros_timer();
    const double t_open = std::abs(angle) / angular_speed_;
    double turned = 0.0;
    while (rclcpp::ok() && !cancel_ && !timer.expired(motion_timeout_s_)) {
      if (use_odom) {
        double yaw;
        odom_fresh(x, y, yaw);
        turned = std::abs(wrap_angle(yaw - yaw0));
        if (turned >= std::abs(angle) - rad(1.0)) {break;}
      } else if (timer.elapsed() >= t_open) {
        break;
      }
      const double remaining = std::abs(angle) - turned;
      const double speed = use_odom ? std::clamp(remaining * 1.5, 0.15, angular_speed_) : angular_speed_;
      publish_twist(0.0, dir * speed);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] %s turn %+.1f deg -> %s %.1f deg in %.2f s", cmd_vel_topic_.c_str(),
      deg(angle), use_odom ? "odom" : "timed", use_odom ? dir * deg(turned) : deg(angle), secs_since(t0));
  }

  void drive(double distance)
  {
    if (distance < 0.0 && !allow_reverse_) {
      RCLCPP_WARN(
        get_logger(), "[동작 실행] reverse %.3f m blocked (allow_reverse=false: nothing senses behind the robot)",
        distance);
      return;
    }
    double x0, y0, yaw;
    const bool use_odom = odom_fresh(x0, y0, yaw);
    const double dir = distance > 0 ? 1.0 : -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto timer = ros_timer();
    const double t_open = std::abs(distance) / linear_speed_;
    double moved = 0.0;
    while (rclcpp::ok() && !cancel_ && !timer.expired(motion_timeout_s_)) {
      if (use_odom) {
        double x, y;
        odom_fresh(x, y, yaw);
        moved = std::hypot(x - x0, y - y0);
        if (moved >= std::abs(distance) - 0.005) {break;}
      } else if (timer.elapsed() >= t_open) {
        break;
      }
      publish_twist(dir * linear_speed_, 0.0);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] %s drive %.3f m -> %s %.3f m in %.2f s", cmd_vel_topic_.c_str(),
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
      RCLCPP_DEBUG(get_logger(), "[시험 모드] 팔을 %s 자세로 이동할 예정입니다", pose.c_str());
      return;
    }
    arm_pub_->publish(traj);
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] %s pose=%s in %.1f s", arm_topic_.c_str(), pose.c_str(),
      arm_move_time_s_);
    sleep_ros(arm_move_time_s_);
  }

  void publish_gripper_target(double pos_m, double move_s)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = {gripper_joint_};
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {pos_m};
    point.time_from_start = rclcpp::Duration::from_seconds(move_s);
    traj.points.push_back(point);
    gripper_pub_->publish(traj);
  }

  void execute_gripper(bool open, double move_s = -1.0)
  {
    if (move_s <= 0.0) {move_s = gripper_move_time_s_;}
    const double target_pos = open ? gripper_open_ : gripper_close_;
    if (dry_run_) {
      RCLCPP_DEBUG(get_logger(), "[시험 모드] 그리퍼 %s 예정", open ? "open" : "close");
      return;
    }
    publish_gripper_target(target_pos, move_s);
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] %s %s=%.3f m (%s)", gripper_topic_.c_str(),
      gripper_joint_.c_str(), target_pos, open ? "open" : "close");
    sleep_ros(move_s);
    // Guard open commands (e.g. bin place release) against single-packet Wi-Fi loss when feedback is live
    if (open) {
      for (int retry = 1; retry <= 2 && !cancel_; ++retry) {
        bool need_retry = false;
        double cur_pos = gripper_open_;
        {
          std::lock_guard<std::mutex> lock(js_mutex_);
          const auto age_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - gripper_rx_steady_).count();
          if (gripper_seen_ && age_s < 0.40 && gripper_pos_m_ < gripper_open_ - 0.0035) {
            need_retry = true;
            cur_pos = gripper_pos_m_;
          }
        }
        if (!need_retry) {break;}
        RCLCPP_WARN(
          get_logger(), "[5/5 GRIP] open retry #%d/2 (gripper still at %.4f m < %.4f m)",
          retry, cur_pos, gripper_open_ - 0.0035);
        publish_gripper_target(target_pos, std::min(move_s, 0.45));
        sleep_ros(std::min(move_s, 0.45));
      }
    }
  }

  // ------------------------------------------------------------------ logging
  void log_timing(const ChatTiming & tm)
  {
    if (tm.transport == "websocket") {
      RCLCPP_DEBUG(
        get_logger(),
        "[3/5 GPT RESPONSE] websocket %s | handshake %.3f | first event %.3f | completed %.3f s",
        tm.reused_connection ? "reused" : "NEW", tm.connect_s, tm.ttfb_s, tm.total_s);
    } else {
      RCLCPP_DEBUG(
        get_logger(), "[3/5 GPT RESPONSE] inference(server) %.3f s | network+queue %.3f s",
        tm.server_s, tm.network_s);
      RCLCPP_DEBUG(
        get_logger(),
        "[3/5 GPT RESPONSE]   build %.3f | dns %.3f | connect %.3f | tls %.3f | ttfb %.3f | total %.3f s",
        tm.build_s, tm.dns_s, tm.connect_s, tm.tls_s, tm.ttfb_s, tm.total_s);
    }
    RCLCPP_DEBUG(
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
      "bearing_deg,standoff_m,cmd_turn_deg,cmd_forward_m,frame_wait_s,image_age_s,vision_prep_s,"
      "rag_query_s,request_s,inference_server_s,network_s,ttfb_s,build_s,measure_3d_s,"
      "upload_bytes,prompt_tokens,completion_tokens,execute_s,step_s,note,request_id";
    std::filesystem::create_directories(std::filesystem::path(timing_log_).parent_path());
    if (std::filesystem::exists(timing_log_)) {
      std::string first;
      std::getline(std::ifstream(timing_log_), first);
      if (first != header) {  // columns changed: keep the old file, start a new one
        const std::string old = timing_log_ + "." + std::to_string(std::time(nullptr)) + ".old";
        std::filesystem::rename(timing_log_, old);
        RCLCPP_WARN(get_logger(), "기록 항목 변경 | 이전 CSV를 이동했습니다: %s", old.c_str());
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
      << run_standoff_ << ',' << r.cmd_turn_deg << ',' << r.cmd_forward_m << ','
      << r.frame_wait_s << ',' << r.image_age_s << ',' << r.vision_prep_s << ','
      << r.rag_query_s << ',' << r.request_s << ',' << r.tm.server_s << ',' << r.tm.network_s << ','
      << r.tm.ttfb_s << ',' << r.tm.build_s << ',' << r.measure_3d_s << ','
      << r.tm.upload_bytes << ',' << r.tm.prompt_tokens << ',' << r.tm.completion_tokens << ','
      << r.execute_s << ',' << r.step_s << ',' << csv_escape(r.note) << ',' << r.tm.request_id
      << '\n';
  }

  enum class GripCloseStatus
  {
    CONTACT_CANDIDATE,
    FULLY_CLOSED,
    STILL_OPEN,
    FEEDBACK_STALE,
    TIMED_OUT,
    CANCELLED
  };

  struct GripCloseResult
  {
    GripCloseStatus status{GripCloseStatus::TIMED_OUT};
    double pos_m{0.0};
    int retries{0};
    double elapsed_s{0.0};
    uint64_t settled_seq{0};
  };

  // Unified pick close + bounded Wi-Fi retry + packet-gap-safe multi-sample settle:
  // 1) Never counts a /joint_states Wi-Fi gap (> 0.12 s in sensor OR receive time) as "fingers stopped"
  //    (real 20261209-203137 carton: 0.20 s packet gap at 14.4 mm triggered lift while fingers were still closing).
  // 2) Requires actual closing displacement (>= 0.8 mm from pre-close reading), so a lost close command when already
  //    partially closed never passes as CONTACT_CANDIDATE.
  // 3) Re-publishes close up to 2x if fresh /joint_states keeps arriving near open without closing progress.
  // 4) Returns CONTACT_CANDIDATE ONLY from the verified multi-sample settle window (never on timeout fallback).
  GripCloseResult close_gripper_for_pick()
  {
    const double open_thresh_m = gripper_open_ - 0.0015;
    if (dry_run_) {
      RCLCPP_DEBUG(get_logger(), "[시험 모드] 그리퍼 닫기 예정");
      return {GripCloseStatus::CONTACT_CANDIDATE, 0.5 * (gripper_open_ + holding_threshold_m_), 0, 0.0};
    }
    const double move_s = gripper_close_time_s_ > 0.0 ? gripper_close_time_s_ : gripper_move_time_s_;
    std::chrono::steady_clock::time_point t0{};
    uint64_t start_seq = 0;
    double start_pos = gripper_open_;
    bool seen0 = false;
    double start_age_s = 1e9;
    bool pre_ok = false;
    {
      std::lock_guard<std::mutex> lock(js_mutex_);
      t0 = std::chrono::steady_clock::now();
      start_seq = gripper_seq_;
      start_pos = gripper_pos_m_;
      seen0 = gripper_seen_;
      if (seen0) {
        start_age_s = std::chrono::duration<double>(t0 - gripper_rx_steady_).count();
      }
      if (seen0 && std::isfinite(start_pos) && start_age_s <= 0.75) {
        publish_gripper_target(gripper_close_, move_s);
        pre_ok = true;
      }
    }
    if (!pre_ok) {
      RCLCPP_WARN(
        get_logger(), "[5/5 GRIP] pre-close /joint_states missing or stale (seen=%d, age=%.2f s)",
        seen0 ? 1 : 0, start_age_s);
      return {GripCloseStatus::FEEDBACK_STALE, start_pos, 0, 0.0};
    }
    RCLCPP_DEBUG(
      get_logger(), "[동작 실행] %s %s=%.3f m (close)",
      gripper_topic_.c_str(), gripper_joint_.c_str(), gripper_close_);

    const auto total_timer = ros_timer();
    auto cmd_timer = ros_timer();
    uint64_t cmd_seq = start_seq;
    uint64_t proc_seq = start_seq;
    const double tol_m = std::max(gripper_settle_tol_m_, 0.0004);
    constexpr double kMaxSampleGapS = 0.12;
    constexpr int kMaxCloseRetries = 2;
    int retries = 0;
    bool closing_travel = false;
    bool hit_closed_limit = false;
    std::deque<GripSample> win;

    auto max_gap_s = [](const GripSample & a, const GripSample & b) {
        const double rx_dt = std::chrono::duration<double>(b.rx - a.rx).count();
        if (a.stamp_s > 0.0 && b.stamp_s > 0.0 && b.stamp_s >= a.stamp_s) {
          return std::max(b.stamp_s - a.stamp_s, rx_dt);
        }
        return rx_dt;
      };
    auto span_s = [](const GripSample & a, const GripSample & b) {
        if (a.stamp_s > 0.0 && b.stamp_s > 0.0 && b.stamp_s >= a.stamp_s) {
          return b.stamp_s - a.stamp_s;
        }
        return std::chrono::duration<double>(b.rx - a.rx).count();
      };

    while (!total_timer.expired(gripper_settle_timeout_s_) &&
      secs_since(t0) < (gripper_settle_timeout_s_ * sim_wall_cap_factor_ + 3.0))
    {
      if (cancel_) {
        return {GripCloseStatus::CANCELLED, start_pos, retries, secs_since(t0)};
      }
      std::vector<GripSample> fresh;
      bool seen = false;
      double latest_pos = start_pos;
      uint64_t latest_seq = start_seq;
      std::chrono::steady_clock::time_point latest_rx{};
      {
        std::lock_guard<std::mutex> lock(js_mutex_);
        seen = gripper_seen_;
        latest_pos = gripper_pos_m_;
        latest_seq = gripper_seq_;
        latest_rx = gripper_rx_steady_;
        for (const auto & s : gripper_hist_) {
          if (s.seq > proc_seq) {fresh.push_back(s);}
        }
      }
      if (!fresh.empty() && fresh.front().seq > proc_seq + 1) {
        win.clear();   // ring buffer wrapped (>120 samples): never bridge across evicted intermediate samples
      }
      for (const auto & s : fresh) {
        proc_seq = s.seq;
        // CONTACT_CANDIDATE strictly requires >= 0.8 mm closing displacement from pre-close reading
        if ((start_pos - s.pos_m) >= 0.0008) {
          closing_travel = true;
        }
        if (s.pos_m <= holding_threshold_m_) {
          hit_closed_limit = true;
        }
        if (!win.empty() && max_gap_s(win.back(), s) > kMaxSampleGapS) {
          win.clear();   // sensor OR Wi-Fi burst gap: never bridge across missing/bursty feedback
        }
        win.push_back(s);
        auto minmax_ok = [&]() {
            double lo = win.front().pos_m, hi = win.front().pos_m;
            for (const auto & w : win) {
              lo = std::min(lo, w.pos_m);
              hi = std::max(hi, w.pos_m);
            }
            return (hi - lo) <= tol_m;
          };
        while (win.size() > 1 && !minmax_ok()) {
          win.pop_front();
        }
      }

      const auto now_steady = std::chrono::steady_clock::now();
      const double rx_age_s = seen ? std::chrono::duration<double>(now_steady - latest_rx).count() : 1e9;

      // Bounded close retry when fresh feedback proves no closing travel occurred
      const double retry_wait_s = std::max(0.28, 0.85 * move_s);
      if (!closing_travel && !hit_closed_limit && seen && latest_seq > cmd_seq && rx_age_s < 0.35 &&
        cmd_timer.elapsed() >= retry_wait_s)
      {
        bool newer_arrived = false;
        bool still_fresh = false;
        bool sent_retry = false;
        {
          std::lock_guard<std::mutex> lock(js_mutex_);
          const double locked_age_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - gripper_rx_steady_).count();
          if (gripper_seq_ != latest_seq) {
            newer_arrived = true;
          } else if (locked_age_s < 0.35) {
            still_fresh = true;
            if (retries < kMaxCloseRetries) {
              publish_gripper_target(gripper_close_, move_s);
              sent_retry = true;
            }
          }
        }
        if (newer_arrived) {
          continue;   // ingest newly arrived feedback into closing_travel / win before retrying
        }
        if (sent_retry) {
          ++retries;
          RCLCPP_WARN(
            get_logger(), "[5/5 GRIP] no closing motion after %.2f s (pos %.4f m, start %.4f m) -> close retry #%d/%d",
            cmd_timer.elapsed(), latest_pos, start_pos, retries, kMaxCloseRetries);
          cmd_seq = latest_seq;
          cmd_timer = ros_timer();
          win.clear();
        } else if (still_fresh && cmd_timer.elapsed() >= retry_wait_s + 0.15) {
          const auto fail_st = latest_pos >= open_thresh_m ? GripCloseStatus::STILL_OPEN : GripCloseStatus::TIMED_OUT;
          RCLCPP_WARN(
            get_logger(), "[5/5 GRIP] no closing travel (%.4f m) after %d retries (%.2f s)",
            latest_pos, retries, secs_since(t0));
          return {fail_st, latest_pos, retries, secs_since(t0)};
        }
      }

      // Settle requires: lead-in since last command + >= 4 distinct fresh samples spanning >= gripper_settle_window_s
      // without any >120 ms gap, and uniform band membership across the window. CONTACT_CANDIDATE additionally requires
      // `closing_travel` (>= 0.8 mm actual closing travel), never merely dipping to `holding_threshold_m_`.
      if ((closing_travel || hit_closed_limit) && cmd_timer.elapsed() >= std::min(0.18, 0.5 * move_s) &&
        win.size() >= 4 && rx_age_s <= kMaxSampleGapS &&
        span_s(win.front(), win.back()) >= gripper_settle_window_s_)
      {
        bool all_in_contact = closing_travel, all_closed = true, all_open = closing_travel;
        for (const auto & w : win) {
          if (!(w.pos_m > holding_threshold_m_ && w.pos_m < open_thresh_m)) {all_in_contact = false;}
          if (!(w.pos_m <= holding_threshold_m_)) {all_closed = false;}
          if (!(w.pos_m >= open_thresh_m)) {all_open = false;}
        }
        if (all_in_contact || all_closed || all_open) {
          const double pos = win.back().pos_m;
          const uint64_t settled_seq = win.back().seq;
          const auto st = all_closed ? GripCloseStatus::FULLY_CLOSED :
            all_open ? GripCloseStatus::STILL_OPEN :
            GripCloseStatus::CONTACT_CANDIDATE;
          // Only finalize settle when `settled_seq` is STILL the latest sample under `js_mutex_`.
          // If even 1 newer sample arrived while unlocked, loop immediately (no sleep) so `win` ingests it;
          // when `st == CONTACT_CANDIDATE`, arm `lift_watch_*` atomically inside this same lock.
          bool newer_arrived = false;
          bool became_stale = false;
          {
            std::lock_guard<std::mutex> lock(js_mutex_);
            const double locked_age_s =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - gripper_rx_steady_).count();
            if (gripper_seq_ != settled_seq) {
              newer_arrived = true;
            } else if (locked_age_s > kMaxSampleGapS) {
              became_stale = true;
            } else if (st == GripCloseStatus::CONTACT_CANDIDATE) {
              lift_watch_min_m_ = pos;
              lift_watch_max_m_ = pos;
              lift_watch_dropped_ = false;
              lift_watch_opened_ = false;
              lift_watch_active_ = true;
            }
          }
          if (newer_arrived) {
            continue;
          }
          if (became_stale) {
            win.clear();
            std::this_thread::sleep_for(15ms);
            continue;
          }
          RCLCPP_DEBUG(
            get_logger(), "[5/5 GRIP] fingers settled at %.4f m after %.2f s (%zu samples, retries=%d)",
            pos, secs_since(t0), win.size(), retries);
          return {st, pos, retries, secs_since(t0), settled_seq};
        }
      }
      std::this_thread::sleep_for(15ms);
    }

    // Timeout classification: NEVER return CONTACT_CANDIDATE without settling
    bool seen = false;
    double latest_pos = start_pos;
    uint64_t latest_seq = start_seq;
    double rx_age_s = 1e9;
    {
      std::lock_guard<std::mutex> lock(js_mutex_);
      seen = gripper_seen_;
      latest_pos = gripper_pos_m_;
      latest_seq = gripper_seq_;
      if (seen) {
        rx_age_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - gripper_rx_steady_).count();
      }
    }
    if (!seen || latest_seq == start_seq || rx_age_s > 0.50) {
      RCLCPP_WARN(
        get_logger(), "[5/5 GRIP] /joint_states feedback stale during close (seen=%d, new_samples=%llu, age=%.2f s)",
        seen ? 1 : 0, static_cast<unsigned long long>(latest_seq - start_seq), rx_age_s);
      return {GripCloseStatus::FEEDBACK_STALE, latest_pos, retries, secs_since(t0)};
    }
    if (latest_pos >= open_thresh_m) {
      RCLCPP_WARN(get_logger(), "[그리퍼 시간 초과] 열린 상태 %.1fmm | %.1f초 대기", latest_pos, gripper_settle_timeout_s_);
      return {GripCloseStatus::STILL_OPEN, latest_pos, retries, secs_since(t0)};
    }
    if (latest_pos <= holding_threshold_m_) {
      RCLCPP_WARN(get_logger(), "[그리퍼 시간 초과] 닫힌 상태 %.1fmm | %.1f초 대기", latest_pos, gripper_settle_timeout_s_);
      return {GripCloseStatus::FULLY_CLOSED, latest_pos, retries, secs_since(t0)};
    }
    RCLCPP_WARN(
      get_logger(), "[5/5 GRIP] fingers did not settle (%.4f m, travel=%d) within %.1f s -> TIMED_OUT",
      latest_pos, closing_travel ? 1 : 0, gripper_settle_timeout_s_);
    return {GripCloseStatus::TIMED_OUT, latest_pos, retries, secs_since(t0)};
  }

  // Wait until the arm's joints are within `tol_rad` (default 0.035 rad unloaded, 0.065 rad loaded) of `q`, at most `timeout_s`.
  // When `after_seq` is non-null, requires every arm joint to have received at least one fresh sample since `*after_seq`.
  bool wait_arm_at(
    const std::array<double, 4> & q, double timeout_s, const char * what,
    const std::array<uint64_t, 4> * after_seq = nullptr,
    const std::array<int64_t, 4> * after_stamp_ns = nullptr,
    double tol_rad = 0.035)
  {
    if (dry_run_) {return true;}
    const auto t0 = std::chrono::steady_clock::now();
    const auto timer = ros_timer();
    double err = 1e9;
    while (!timer.expired(timeout_s) && secs_since(t0) < (timeout_s * sim_wall_cap_factor_ + 5.0) && !cancel_) {
      unsigned seen_mask = 0;
      std::array<double, 4> now_q{};
      std::array<uint64_t, 4> cur_seq{};
      std::array<int64_t, 4> cur_stamp_ns{};
      std::array<std::chrono::steady_clock::time_point, 4> cur_rx{};
      std::chrono::steady_clock::time_point now_st{};
      {
        std::lock_guard<std::mutex> lock(js_mutex_);
        now_st = std::chrono::steady_clock::now();
        seen_mask = arm_seen_mask_;
        now_q = arm_q_;
        cur_seq = arm_seq_;
        cur_stamp_ns = arm_stamp_ns_;
        cur_rx = arm_rx_steady_;
      }
      bool fresh_all = ((seen_mask & 0x0Fu) == 0x0Fu);
      if (fresh_all && after_seq) {
        for (size_t j = 0; j < 4; ++j) {
          const double age_s = std::chrono::duration<double>(now_st - cur_rx[j]).count();
          const bool stamp_advanced = !after_stamp_ns ||
            (cur_stamp_ns[j] > 0 && cur_stamp_ns[j] > (*after_stamp_ns)[j]);
          if (cur_seq[j] <= (*after_seq)[j] || !stamp_advanced || cur_rx[j] < t0 || age_s > 0.50) {
            fresh_all = false;
            break;
          }
        }
      }
      if (fresh_all) {
        err = 0.0;
        bool finite_ok = true;
        for (size_t j = 0; j < 4; ++j) {
          const double d = std::abs(now_q[j] - q[j]);
          if (!std::isfinite(d)) {finite_ok = false; break;}
          err = std::max(err, d);
        }
        if (finite_ok && err < tol_rad) {
          RCLCPP_DEBUG(get_logger(), "[팔 도착] 자세=%s | 추가 대기=%.2f초", what, secs_since(t0));
          return true;
        }
      }
      std::this_thread::sleep_for(20ms);
    }
    RCLCPP_WARN(get_logger(), "[팔 이동 시간 초과] 목표=%s | %.1f초 | 최대 관절 오차=%.3frad", what, timeout_s, err);
    return false;
  }

  // save the latest wrist frame as <id>.jpg (+ gripper position in <id>.json), for place diagnosis
  void save_frame(const std::string & id)
  {
    RgbdFrame::ConstSharedPtr f;
    try {
      f = wait_frame(std::chrono::steady_clock::now());
    } catch (const std::exception &) {
      return;
    }
    double g = 0.0;
    {
      std::lock_guard<std::mutex> lock(js_mutex_);
      g = gripper_pos_m_;
    }
    const std::string jpeg(f->color.data.begin(), f->color.data.end());
    save(id, jpeg, f->depth.data, "frame", json({{"gripper_m", g}}).dump());
      RCLCPP_DEBUG(get_logger(), "[영상 저장] %s | 그리퍼 간격=%.4fm", id.c_str(), g);
  }

  // one GPT request at a time: the WebSocket transport carries a single request (pick steps, bin VLM, grasp check)
  ChatResult chat(
    const std::string & system, const std::string & user, const std::string & jpeg, const json & schema_json) const
  {
    std::lock_guard<std::mutex> lock(chat_mutex_);
    return client_->chat_with_image(system, user, jpeg, schema_json);
  }

  // Fresh wrist frame now (after wait_arm_at("lift pose") + post-lift gripper sample), GPT on a separate thread.
  // Publishes {"stamp_s", "capture_stamp_s", "status": "held"|"empty"|"unclear", "holding": true/false/null,
  // "transparent", "target_name", "reason", "request_s", "gripper_m", "id"} on /gpt_action/grasp_check.
  // 3-way `status` separates unobstructed empty jaws ("empty", e.g. 1796816272_grasp.jpg) from close-up transparent
  // or glare-occluded grasps ("unclear", e.g. 1796816282_grasp.jpg) so mission_node does not drop a held PET bottle.
  void start_grasp_check(double gripper_m)
  {
    if (!grasp_check_enabled_) {return;}
    const int64_t req_id = run_req_id_.load();
    const bool transparent = is_transparent_like();
    const std::string target_name = run_target_name_;
    RgbdFrame::ConstSharedPtr frame;
    try {
      frame = wait_frame(std::chrono::steady_clock::now());
    } catch (const std::exception & e) {
      publish_grasp(req_id, json(nullptr), "unclear", std::string("no frame: ") + e.what(), 0.0, gripper_m, "",
        0.0, transparent, target_name);
      return;
    }
    // Snapshot gripper position RIGHT AT frame capture (before joining any previous thread)
    double g_at_frame = gripper_m;
    {
      std::lock_guard<std::mutex> lock(js_mutex_);
      if (gripper_seen_) {g_at_frame = gripper_pos_m_;}
    }
    const double cap_stamp_s = static_cast<double>(frame->header.stamp.sec) +
      static_cast<double>(frame->header.stamp.nanosec) * 1e-9;
    const std::string jpeg(frame->color.data.begin(), frame->color.data.end());
    const uint64_t seq_id = ++grasp_check_seq_;
    const std::string id = std::to_string(std::time(nullptr)) + "_r" +
      std::to_string(req_id >= 0 ? req_id : 0) + "_grasp_" + std::to_string(seq_id);
    if (grasp_thread_.joinable()) {grasp_thread_.join();}
    grasp_thread_ = std::thread(
      [this, req_id, jpeg, id, g_at_frame, cap_stamp_s, transparent, target_name, depth = frame->depth.data]() {
        static const std::string system =
          "You check a robot grasp from a wrist camera mounted right above a two-finger parallel gripper just after "
          "lifting floor trash (can, clear/labeled PET bottle, or paper carton). The black left finger is near the "
          "bottom-center and the right finger is toward the bottom-right. First inspect the contact region between "
          "the fingers and classify `status` into:\n"
          "- \"held\": an object is pinched or pressed against the finger(s). IMPORTANT: a clear PET bottle held "
          "close to the wrist lens often fills the right side right next to the black finger as a large vertical "
          "glossy/specular plastic wall, dent, or faint refractive edge rather than a distant bottle outline.\n"
          "- \"empty\": ONLY when you clearly see unobstructed empty floor/carpet directly in the gap between the "
          "inner gripping pads (or the fingers are closed on nothing / the target is clearly lying untouched on the "
          "floor beyond the fingertips).\n"
          "- \"unclear\": close-up transparent plastic, specular glare, blur, or occlusion hides the inner pad gap "
          "so you cannot verify unobstructed empty floor between the fingers.";
        static const json grasp_schema = {
          {"type", "object"}, {"additionalProperties", false},
          {"required", {"status", "reason"}},
          {"properties", {
            {"status", {{"type", "string"}, {"enum", {"held", "empty", "unclear"}}}},
            {"reason", {{"type", "string"}, {"description", "short evidence from the contact region between fingers"}}}
          }}};
        const auto t0 = std::chrono::steady_clock::now();
        std::string raw_content;
        try {
          const std::string user_q = "Check the contact gap between the gripper fingers (expected target: '" +
            (target_name.empty() ? std::string("trash") : target_name) +
            (transparent ? "', transparent plastic): is it held, clearly empty, or unclear?" :
              "'): is it held, clearly empty, or unclear?");
          const ChatResult r = chat(system, user_q, jpeg, grasp_schema);
          raw_content = r.content;
          const double dt = secs_since(t0);
          // Save raw input frame + raw response BEFORE parsing so malformed responses still preserve evidence
          save(id, jpeg, depth, "grasp_check", raw_content);
          const json out = json::parse(raw_content);
          if (!out.is_object()) {throw std::runtime_error("grasp_check JSON is not an object");}
          const std::string st = out.contains("status") && out["status"].is_string() ?
            out["status"].get<std::string>() : std::string("unclear");
          const std::string rsn = out.contains("reason") && out["reason"].is_string() ?
            out["reason"].get<std::string>() : std::string("");
          const json holding_val = (st == "held") ? json(true) : (st == "empty") ? json(false) : json(nullptr);
          publish_grasp(req_id, holding_val, st, rsn, dt, g_at_frame, id,
            cap_stamp_s, transparent, target_name);
        } catch (const std::exception & e) {
          if (raw_content.empty()) {
            save(id, jpeg, depth, "grasp_check", json({{"error", e.what()}}).dump());
          }
          publish_grasp(req_id, json(nullptr), "unclear", std::string("GPT error: ") + e.what(), secs_since(t0),
            g_at_frame, id, cap_stamp_s, transparent, target_name);
        }
      });
  }

  // Rear check before mission_node backs up: is anything on the floor behind the robot, and how far behind the
  // bumper (cm, read off the drawn floor lines)? mission_node drives back to just before it, or the full
  // distance when clear. Check thinking level (minimal).
  void start_rear_check(sensor_msgs::msg::CompressedImage::ConstSharedPtr msg)
  {
    const std::string id = msg->header.frame_id;
    const std::string jpeg(msg->data.begin(), msg->data.end());
    if (rear_thread_.joinable()) {rear_thread_.join();}
    rear_thread_ = std::thread([this, id, jpeg]() {
        static const std::string system =
          "You check the floor BEHIND a small mobile robot before it drives backward. The image is from a wrist "
          "camera on the robot arm turned to look backward and down. Drawn on the floor: a RED line = the robot's "
          "rear bumper (0 cm), YELLOW lines every 5 cm behind it labelled 5..30 (cm), and two YELLOW side lines = "
          "the width the robot sweeps while reversing. IGNORE the robot's own parts: the black gripper fingers / arm "
          "near the image bottom, the robot body, and cables. Floor texture, tape, shadows and reflections are not "
          "obstacles. Anything else between the side lines that the robot could touch (trash, can, bottle, box, "
          "wall, bin, furniture, foot) is an obstacle.\n"
          "- \"clear\": no obstacle between the side lines up to the 30 cm line.\n"
          "- \"obstacle\": give `nearest_obstacle_cm` = distance from the red bumper line to the closest point of "
          "the nearest obstacle on the floor, read from the 5 cm lines (round DOWN; 0 if touching the bumper).\n"
          "- \"unclear\": the floor behind is not visible enough (dark, blur, mostly occluded).";
        static const json schema = {
          {"type", "object"}, {"additionalProperties", false},
          {"required", {"status", "nearest_obstacle_cm", "reason"}},
          {"properties", {
            {"status", {{"type", "string"}, {"enum", {"clear", "obstacle", "unclear"}}}},
            {"nearest_obstacle_cm", {{"type", "number"},
              {"description", "cm from the red bumper line to the nearest obstacle; -1 when clear or unclear"}}},
            {"reason", {{"type", "string"}, {"description", "short: what is behind and where"}}}
          }}};
        const std::string user_q = "Is there an obstacle behind the robot between the side lines, and how many cm "
          "behind the red bumper line is the nearest one?";
        const auto t0 = std::chrono::steady_clock::now();
        json msg_out = {{"id", id}, {"status", "unclear"}, {"nearest_obstacle_cm", -1}, {"reason", ""}};
        std::string raw_content;
        try {
          const ChatResult r = chat(system, user_q, jpeg, schema);
          raw_content = r.content;
          save(id, jpeg, {}, "rear_check", raw_content, user_q);
          const json out = json::parse(raw_content);
          if (!out.is_object()) {throw std::runtime_error("rear_check JSON is not an object");}
          if (out.contains("status") && out["status"].is_string()) {msg_out["status"] = out["status"];}
          if (out.contains("nearest_obstacle_cm") && out["nearest_obstacle_cm"].is_number()) {
            msg_out["nearest_obstacle_cm"] = out["nearest_obstacle_cm"];
          }
          if (out.contains("reason") && out["reason"].is_string()) {msg_out["reason"] = out["reason"];}
        } catch (const std::exception & e) {
          if (raw_content.empty()) {save(id, jpeg, {}, "rear_check", json({{"error", e.what()}}).dump(), user_q);}
          msg_out["status"] = "unclear";
          msg_out["reason"] = std::string("Gemini error: ") + e.what();
        }
        msg_out["request_s"] = secs_since(t0);
        msg_out["raw"] = raw_content;
        std_msgs::msg::String m;
        m.data = msg_out.dump();
        rear_check_pub_->publish(m);
        RCLCPP_DEBUG(get_logger(), "[REAR] %s", m.data.c_str());
      });
  }

  void publish_grasp(
    int64_t req_id, const json & holding, const std::string & status, const std::string & reason,
    double request_s, double gripper_m, const std::string & id, double capture_stamp_s, bool transparent,
    const std::string & target_name)
  {
    const json msg = {
      {"req_id", req_id},
      {"stamp_s", now().seconds()},
      {"capture_stamp_s", capture_stamp_s},
      {"status", status},
      {"holding", holding},
      {"transparent", transparent},
      {"target_name", target_name},
      {"reason", reason},
      {"request_s", request_s},
      {"gripper_m", gripper_m},
      {"holding_threshold_m", holding_threshold_m_},
      {"id", id}
    };
    RCLCPP_DEBUG(get_logger(), "[GRASP CHECK] %s", msg.dump().c_str());
    std_msgs::msg::String m;
    m.data = msg.dump();
    grasp_pub_->publish(m);
  }

  void enqueue_candidate_frame(sensor_msgs::msg::CompressedImage::ConstSharedPtr msg)
  {
    if (!candidate_check_enabled_ || !msg) {return;}
    {
      std::lock_guard<std::mutex> lk(cand_mutex_);
      if (cand_stop_) {return;}
      if (cand_queue_.size() >= 16) {cand_queue_.pop_front();}
      cand_queue_.push_back({std::move(msg), std::chrono::steady_clock::now()});
    }
    cand_cv_.notify_one();
  }

  void candidate_check_worker()
  {
    while (true) {
      QueuedCandFrame item;
      {
        std::unique_lock<std::mutex> lk(cand_mutex_);
        cand_cv_.wait(lk, [this]() {return cand_stop_ || !cand_queue_.empty();});
        if (cand_stop_) {return;}
        item = std::move(cand_queue_.front());
        cand_queue_.pop_front();
      }
      // Yield priority to active pick/place/grasp instructions so scan-time candidate checks never delay manipulation
      const auto yield_deadline = std::chrono::steady_clock::now() + 2500ms;
      while (!cand_stop_ && busy_.load() && std::chrono::steady_clock::now() < yield_deadline) {
        std::this_thread::sleep_for(40ms);
      }
      if (cand_stop_) {return;}
      if (item.msg) {
        const double age_s = secs_since(item.enqueued);
        try {
          process_candidate_frame(*item.msg, age_s > 8.0);
        } catch (const std::exception & e) {
          RCLCPP_WARN(get_logger(), "[후보 영상 오류] 처리되지 않은 예외: %s", e.what());
        } catch (...) {
          RCLCPP_WARN(get_logger(), "[후보 영상 오류] 알 수 없는 예외");
        }
      }
    }
  }

  void process_candidate_frame(const sensor_msgs::msg::CompressedImage & cm, bool expired)
  {
    uint64_t seq = 0;
    std::string run_id, label;
    int depth_w = 0, depth_h = 0;
    std::vector<int> valid_ids;
    json req_items = json::array();
    try {
      const auto meta = json::parse(cm.header.frame_id);
      if (!meta.is_object()) {return;}
      if (meta.contains("seq") && meta["seq"].is_number_unsigned()) {seq = meta["seq"].get<uint64_t>();}
      else if (meta.contains("seq") && meta["seq"].is_number_integer()) {seq = static_cast<uint64_t>(std::max<int64_t>(0, meta["seq"].get<int64_t>()));}
      if (meta.contains("run_id") && meta["run_id"].is_string()) {run_id = meta["run_id"].get<std::string>();}
      if (meta.contains("label") && meta["label"].is_string()) {label = meta["label"].get<std::string>();} else {label = "scan";}
      if (meta.contains("depth_w") && meta["depth_w"].is_number_integer()) {depth_w = meta["depth_w"].get<int>();}
      if (meta.contains("depth_h") && meta["depth_h"].is_number_integer()) {depth_h = meta["depth_h"].get<int>();}
      if (meta.contains("items") && meta["items"].is_array()) {
        for (const auto & it : meta["items"]) {
          if (it.is_object() && it.contains("id") && it["id"].is_number_integer() && it["id"].get<int>() >= 0) {
            valid_ids.push_back(it["id"].get<int>());
            req_items.push_back(it);
          }
        }
      }
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "[후보 영상 오류] 메타데이터 형식 오류: %s", e.what());
      return;
    }
    if (valid_ids.empty()) {return;}

    auto publish_fallback = [&](const std::string & why, const std::string & frame_tag = "") {
        json out_items = json::array();
        for (int id : valid_ids) {
          out_items.push_back({
            {"id", id},
            {"status", "unclear"},
            {"category", "none"},
            {"reason", why}
          });
        }
        const json out_msg = {
          {"seq", seq},
          {"run_id", run_id},
          {"label", label},
          {"frame", frame_tag},
          {"request_s", 0.0},
          {"fallback", true},
          {"raw_output", ""},
          {"items", out_items}
        };
        std_msgs::msg::String m;
        m.data = out_msg.dump();
        cand_check_pub_->publish(m);
      };

    const std::string frame_id = std::to_string(std::time(nullptr)) + "_cand_" + label + "_s" + std::to_string(seq);
    if (expired || dry_run_ || cm.data.empty()) {
      publish_fallback(expired ? "expired_in_queue" : (dry_run_ ? "dry_run" : "empty_jpeg"), frame_id);
      return;
    }

    cv::Mat raw_buf(1, static_cast<int>(cm.data.size()), CV_8UC1, const_cast<uint8_t *>(cm.data.data()));
    cv::Mat bgr = cv::imdecode(raw_buf, cv::IMREAD_COLOR);
    if (bgr.empty()) {
      publish_fallback("jpeg_decode_failed", frame_id);
      return;
    }

    const double sx = (depth_w > 0) ? (static_cast<double>(bgr.cols) / static_cast<double>(depth_w)) : 1.0;
    const double sy = (depth_h > 0) ? (static_cast<double>(bgr.rows) / static_cast<double>(depth_h)) : 1.0;
    cv::Mat vis = bgr.clone();
    std::ostringstream user_q;
    user_q << "Capture label: " << label << ". Check each numbered cyan box (#ID) below:\n";
    constexpr int kPadPx = 18;
    int drawn_boxes = 0;
    for (const auto & it : req_items) {
      const int id = it["id"].get<int>();
      if (!it.contains("bbox") || !it["bbox"].is_array() || it["bbox"].size() < 4) {continue;}
      const auto & bb = it["bbox"];
      if (!bb[0].is_number() || !bb[1].is_number() || !bb[2].is_number() || !bb[3].is_number()) {continue;}
      const int u0 = std::clamp(static_cast<int>(std::round(bb[0].get<double>() * sx)) - kPadPx, 0, vis.cols - 1);
      const int v0 = std::clamp(static_cast<int>(std::round(bb[1].get<double>() * sy)) - kPadPx, 0, vis.rows - 1);
      const int u1 = std::clamp(static_cast<int>(std::round(bb[2].get<double>() * sx)) + kPadPx, 0, vis.cols - 1);
      const int v1 = std::clamp(static_cast<int>(std::round(bb[3].get<double>() * sy)) + kPadPx, 0, vis.rows - 1);
      cv::rectangle(vis, cv::Point(u0, v0), cv::Point(u1, v1), cv::Scalar(255, 240, 0), 2);
      const std::string tag = "#" + std::to_string(id);
      const int ty = (v0 >= 16) ? (v0 - 5) : std::min(vis.rows - 4, v1 + 15);
      cv::putText(vis, tag, cv::Point(u0, ty), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
      cv::putText(vis, tag, cv::Point(u0, ty), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(255, 240, 0), 1, cv::LINE_AA);

      const int xmin_k = std::clamp(static_cast<int>(std::lround(1000.0 * u0 / std::max(1, vis.cols))), 0, 1000);
      const int ymin_k = std::clamp(static_cast<int>(std::lround(1000.0 * v0 / std::max(1, vis.rows))), 0, 1000);
      const int xmax_k = std::clamp(static_cast<int>(std::lround(1000.0 * u1 / std::max(1, vis.cols))), 0, 1000);
      const int ymax_k = std::clamp(static_cast<int>(std::lround(1000.0 * v1 / std::max(1, vis.rows))), 0, 1000);
      user_q << "- #" << id << ": box_1000=[ymin=" << ymin_k << ", xmin=" << xmin_k
             << ", ymax=" << ymax_k << ", xmax=" << xmax_k << "]";
      if (it.contains("range_mm") && it["range_mm"].is_number_integer()) {
        user_q << ", range=" << it["range_mm"].get<int>() << " mm";
      }
      user_q << "\n";
      ++drawn_boxes;
    }
    if (drawn_boxes == 0) {
      publish_fallback("no_valid_bbox", frame_id);
      return;
    }

    std::vector<uint8_t> enc_buf;
    if (!cv::imencode(".jpg", vis, enc_buf, {cv::IMWRITE_JPEG_QUALITY, 90}) || enc_buf.empty()) {
      publish_fallback("jpeg_encode_failed", frame_id);
      return;
    }
    const std::string vis_jpeg(reinterpret_cast<const char *>(enc_buf.data()), enc_buf.size());

    static const std::string cand_system =
      "You verify 3D depth candidate boxes from a recycling robot's wrist RGB-D camera scanning a grey-carpet arena.\n"
      "Each numbered cyan box (#ID) highlights a 3D depth blob detected above the floor (padded outward by ~18 px so "
      "the object sits inside the box). Return one entry per requested ID and classify `status` into:\n"
      "- \"trash\": the boxed region contains (even partially, far away, or transparent/blurry) a recyclable item "
      "lying or standing on the open floor OUTSIDE the white sorting bins — specifically a beverage/metal can, a "
      "clear or labeled PET/plastic bottle, or a paper/milk/juice carton/pack.\n"
      "- \"not_trash\": ONLY when you clearly see the boxed region is NOT floor trash — e.g. empty grey carpet/floor "
      "texture, a blue/plastic 3D-printed wall corner bracket, an arena wall/divider panel or post foot, a white "
      "open-top sorting bin wall/lip/AprilTag, an item ALREADY placed inside a white sorting bin, or robot/gripper hardware.\n"
      "- \"unclear\": too cut off, occluded, or ambiguous to be certain it is non-trash (never mark distant or "
      "transparent potential recyclables as not_trash).";

    static const json cand_schema = {
      {"type", "object"}, {"additionalProperties", false},
      {"required", {"items"}},
      {"properties", {
        {"items", {
          {"type", "array"},
          {"items", {
            {"type", "object"}, {"additionalProperties", false},
            {"required", {"id", "status", "category", "reason"}},
            {"properties", {
              {"id", {{"type", "integer"}}},
              {"status", {{"type", "string"}, {"enum", {"trash", "not_trash", "unclear"}}}},
              {"category", {{"type", "string"}, {"enum", {"can", "pet", "carton", "none"}}}},
              {"reason", {{"type", "string"}, {"description", "short visual evidence inside the cyan box"}}}
            }}
          }}
        }}
      }}
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::string raw_content;
    try {
      const ChatResult r = chat(cand_system, user_q.str(), vis_jpeg, cand_schema);
      raw_content = r.content;
      const double dt = secs_since(t0);
      save(frame_id, vis_jpeg, {}, "candidate_check: " + label, raw_content, user_q.str());
      const json parsed = json::parse(raw_content);
      std::map<int, json> by_id;
      if (parsed.is_object() && parsed.contains("items") && parsed["items"].is_array()) {
        for (const auto & el : parsed["items"]) {
          if (el.is_object() && el.contains("id") && el["id"].is_number_integer()) {
            const int eid = el["id"].get<int>();
            if (by_id.find(eid) == by_id.end()) {by_id[eid] = el;}
          }
        }
      }
      json out_items = json::array();
      for (int id : valid_ids) {
        const auto fit = by_id.find(id);
        if (fit != by_id.end()) {
          const std::string st = (fit->second.contains("status") && fit->second["status"].is_string()) ?
            fit->second["status"].get<std::string>() : std::string("unclear");
          const std::string cat = (fit->second.contains("category") && fit->second["category"].is_string()) ?
            fit->second["category"].get<std::string>() : std::string("none");
          const std::string rsn = (fit->second.contains("reason") && fit->second["reason"].is_string()) ?
            fit->second["reason"].get<std::string>() : std::string("");
          out_items.push_back({{"id", id}, {"status", st}, {"category", cat}, {"reason", rsn}});
        } else {
          out_items.push_back({{"id", id}, {"status", "unclear"}, {"category", "none"}, {"reason", "id omitted in model output"}});
        }
      }
      const json out_msg = {
        {"seq", seq},
        {"run_id", run_id},
        {"label", label},
        {"frame", frame_id},
        {"request_s", dt},
        {"fallback", false},
        {"raw_output", raw_content},
        {"items", out_items}
      };
      RCLCPP_DEBUG(get_logger(), "[CAND CHECK] %s", out_msg.dump().c_str());
      std_msgs::msg::String m;
      m.data = out_msg.dump();
      cand_check_pub_->publish(m);
    } catch (const std::exception & e) {
      if (raw_content.empty()) {
        save(frame_id, vis_jpeg, {}, "candidate_check: " + label, json({{"error", e.what()}}).dump(), user_q.str());
      }
      RCLCPP_WARN(get_logger(), "[후보 영상 오류] %s 처리 실패: %s", label.c_str(), e.what());
      publish_fallback(std::string("VLM error: ") + e.what(), frame_id);
    }
  }

  void save(
    const std::string & id, const std::string & jpeg, const std::vector<uint8_t> & depth_png,
    const std::string & instruction, const std::string & content,
    const std::string & prompt = "") const
  {
    if (save_dir_.empty()) {return;}
    std::filesystem::create_directories(save_dir_);
    std::ofstream(save_dir_ + "/" + id + ".jpg", std::ios::binary) << jpeg;
    if (!depth_png.empty()) {
      std::ofstream(save_dir_ + "/" + id + "_depth.png", std::ios::binary).write(
        reinterpret_cast<const char *>(depth_png.data()), static_cast<std::streamsize>(depth_png.size()));
    }
    json parsed;
    try {
      parsed = json::parse(content);
    } catch (const std::exception &) {
      parsed = json{{"raw_unparsed", content}};
    }
    json rec = {{"instruction", instruction}, {"model", client_->model()}, {"response", parsed}};
    // Exact user text sent with the image (system prompt is fixed in system_prompt()), for tools/mission_view.py
    if (!prompt.empty()) {rec["prompt"] = prompt;}
    std::ofstream(save_dir_ + "/" + id + ".json") << rec.dump(2);
  }

  // ------------------------------------------------------------------ members
  std::string frame_topic_, pi_cam_topic_, pi_bin_tag_topic_;
  std::string joint_states_topic_, instruction_topic_, cancel_topic_, cmd_vel_topic_, odom_topic_;
  std::string arm_topic_, gripper_topic_, gripper_joint_;
  bool cmd_vel_stamped_, dry_run_, enable_base_, enable_arm_, enable_gripper_;
  bool use_pi_cam_for_bins_{true}, use_nav2_for_bins_{true}, bin_tag_parking_{true};
  double bin_tag_standoff_m_{0.330};
  std::vector<double> bin_can_xyyaw_, bin_pet_xyyaw_, bin_paper_xyyaw_;
  bool wrist_camera_mode_{true}, use_rag_db_{true}, use_hw_sag_comp_{true};
  std::string rag_db_path_, pick_mode_{"curobo_rag_arc"};
  int rag_top_k_{3};
  double pick_min_joint_margin_deg_{10.0};
  double holding_threshold_m_{-0.0063};
  bool upright_carton_orient_gate_{false};
  double max_distance_m_, max_angle_deg_, linear_speed_, angular_speed_, max_image_age_s_;
  double motion_timeout_s_;
  int max_steps_;
  double standoff_m_, arrive_tolerance_m_, pick_arrive_tolerance_m_, arrive_angle_deg_, turn_only_above_deg_;
  double standoff_min_m_, standoff_max_m_;
  double run_standoff_{0.22};
  bool standoff_from_instruction_{false};
  double max_step_distance_m_, search_angle_deg_, min_clearance_m_;
  int depth_window_px_, grid_cols_, grid_rows_;
  double settle_s_, camera_height_m_, floor_margin_m_, corridor_fraction_;
  double camera_offset_m_, camera_y_m_, obstacle_margin_m_;
  int obstacle_min_px_, obstacle_frames_;
  bool confirm_with_gpt_;
  std::string approach_action_;
  bool has_target_{false};
  std::string pick_action_;
  double grasp_x_m_, grasp_x_upright_m_{0.184}, grasp_below_top_m_, default_radius_m_, floor_z_base_m_;
  bool pick_requested_{false};
  bool place_requested_{false};
  bool bin_place_requested_{false};
  double obj_radius_{0.028}, obj_top_base_{-1.0};
  double target_x_{0.0}, target_y_{0.0}, target_y_cam_{0.0}, target_z_base_{0.0};
  double obj_x_cam_{0.0}, obj_x_base_{-1.0}, obj_y_base_{0.0};
  std::vector<std::string> arm_joint_names_, arm_pose_names_;
  std::vector<double> arm_pose_values_;
  double arm_move_time_s_, gripper_open_, gripper_close_, gripper_move_time_s_;
  std::string save_dir_, timing_log_;

  std::unique_ptr<GeminiClient> client_;
  std::unique_ptr<CuRoboRagDb> rag_db_;
  PickTiming pick_tm_;
  std::vector<std::string> history_;

  struct GripSample
  {
    uint64_t seq{0};
    double stamp_s{0.0};
    std::chrono::steady_clock::time_point rx{};
    double pos_m{0.0};
  };

  mutable std::mutex js_mutex_;
  std::array<double, 4> arm_q_{FactrioKinematics::kPoseLookRad};
  std::array<uint64_t, 4> arm_seq_{0, 0, 0, 0};
  std::array<int64_t, 4> arm_stamp_ns_{0, 0, 0, 0};
  std::array<std::chrono::steady_clock::time_point, 4> arm_rx_steady_{};
  unsigned arm_seen_mask_{0};
  double gripper_pos_m_{0.0192};
  bool gripper_seen_{false};
  uint64_t gripper_seq_{0};
  int64_t gripper_stamp_ns_{0};
  double gripper_stamp_s_{0.0};
  std::chrono::steady_clock::time_point gripper_rx_steady_{};
  std::deque<GripSample> gripper_hist_;
  bool lift_watch_active_{false};
  double lift_watch_min_m_{0.0};
  double lift_watch_max_m_{0.0};
  bool lift_watch_dropped_{false};
  bool lift_watch_opened_{false};
  std::atomic<uint64_t> grasp_check_seq_{0};

  std::mutex frame_mutex_;
  mutable std::mutex chat_mutex_;
  std::thread grasp_thread_;
  std::thread rear_thread_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr rear_check_pub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr rear_frame_sub_;
  std::thread keepalive_;   // websocket keep-warm (ws_keepalive_idle_s)
  std::mutex keepalive_mutex_;
  std::condition_variable keepalive_cv_;
  bool keepalive_stop_{false};
  struct QueuedCandFrame
  {
    sensor_msgs::msg::CompressedImage::ConstSharedPtr msg;
    std::chrono::steady_clock::time_point enqueued{};
  };
  bool grasp_check_enabled_{true};
  bool candidate_check_enabled_{true};
  std::thread cand_thread_;
  std::mutex cand_mutex_;
  std::condition_variable cand_cv_;
  std::deque<QueuedCandFrame> cand_queue_;
  bool cand_stop_{false};
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr cand_frame_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr cand_check_pub_;
  double gripper_close_time_s_{0.35};
  double gripper_settle_tol_m_{0.0003}, gripper_settle_window_s_{0.15}, gripper_settle_timeout_s_{2.5};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr grasp_pub_;
  RgbdFrame::ConstSharedPtr latest_frame_;
  std::chrono::steady_clock::time_point latest_frame_rx_{};

  struct PiBinTagObs
  {
    std::array<double, 3> pos_base{0.0, 0.0, 0.0};
    std::chrono::steady_clock::time_point rx{};
  };
  std::mutex pi_mutex_;
  std::string latest_pi_jpeg_;
  std::chrono::steady_clock::time_point latest_pi_rx_{};
  std::map<int, PiBinTagObs> latest_bin_tags_;

  std::mutex odom_mutex_;
  double odom_x_{0.0}, odom_y_{0.0}, odom_yaw_{0.0};
  std::chrono::steady_clock::time_point odom_rx_{};

  std::atomic<bool> busy_{false};
  std::atomic<bool> hold_for_go_{false}, go_{false};   // held request ({"hold": true}) and its release
  std::atomic<int64_t> run_req_id_{-1};
  double hold_timeout_s_{20.0};
  std::atomic<bool> cancel_{false};
  double sim_wall_cap_factor_{10.0};
  std::thread worker_;

  rclcpp::Subscription<RgbdFrame>::SharedPtr frame_sub_;
  bool sensors_on_demand_{true};
  bool allow_reverse_{false};
  bool run_straight_trim_only_{false};
  std::mutex sensor_sub_mutex_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr pi_cam_sub_;
  rclcpp::Subscription<ObjectPose>::SharedPtr pi_tag_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr instruction_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr raw_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_pub_;   // {"instruction", "result", "target_name"}
  std::string run_target_name_;   // last non-empty GPT target_name in the current run
  double arm_speed_scale_{1.15};
  double grip_gap_zero_m_{0.0306};
  double grip_clear_m_{0.006};
  bool ik_first_{true};
  double joint1_x_m_{-0.080};
  double lying_min_grasp_pitch_deg_{35.0};
  double lying_sag_scale_{0.4};
  bool lying_grasp_footprint_mid_{true};
  bool near_wall_free_end_{false};
  bool wall_face_exclude_{true};
  double wall_free_end_min_dist_m_{0.065};
  bool cut_off_reapproach_{true};
  bool lying_reapproach_before_low_pitch_{true};
  bool obj_top_cut_{false};             // last measured object reaches the top image row
  double obj_major_len_m_{0.0};         // last measured depth PCA major-axis span [m]
  bool run_reposition_ok_{false};       // request: the mission can still re-approach this item
  bool run_cut_off_ok_{false};          // request: separate 1-time cut-off backoff quota (does not spend orientation quota)
  bool run_mission_pick_{false};        // request: mission_node pick (no costmap-blind goto_target/search base motion!)
  bool pick_intent_{false};             // instruction-level pick intent (active from Step 1 before GPT outputs "pick")
  bool place_intent_{false};            // instruction-level place intent (active from Step 1)
  std::optional<std::array<double, 2>> place_base_xy_;   // per request: floor place spot in base_link
  // widest object the open jaws take (m): 0.0306 + 2 * 0.0192 - 0.006 = 0.063
  double grip_max_width() const {return grip_gap_zero_m_ + 2.0 * gripper_open_ - grip_clear_m_;}
  std::vector<std::array<double, 2>> obj_pts_odom_;   // last measured object footprint (odom, m)
  std::vector<std::array<double, 2>> obj_top_pts_odom_;   // top-face points in odom (standing carton minAreaRect)
  bool obj_top_ok_{false};   // top-face centre of the last measured object (standing item: its axis)
  double obj_top_x_base_{0.0}, obj_top_y_base_{0.0}, obj_top_odom_x_{0.0}, obj_top_odom_y_{0.0};
  // GPT visual geometry hints (hybrid RGB shape/axis + 3D Wrist-TF depth/ray-plane reconstruction)
  std::string gpt_posture_{"none"};
  std::string gpt_width_class_{"none"};
  bool gpt_transparent_{false};
  std::array<double, 4> gpt_axis_uv_{-1.0, -1.0, -1.0, -1.0};
  bool gpt_used_ray_plane_{false};
  bool gpt_axis_odom_ok_{false};
  double gpt_axis_yaw_odom_{0.0};
  bool gpt_center_odom_ok_{false};
  double gpt_center_odom_x_{0.0}, gpt_center_odom_y_{0.0};
  json pick_object_ = json::object();   // object pose at do_pick (base_link) for /gpt_action/result
  json place_check_ = json::object();   // raw place check (GPT in_bin + item pixel + 3D) for /gpt_action/result
  int place_item_window_px_{6};
  int place_item_min_pts_{8};
  std::string pick_reject_reason_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_stamped_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;
  rclcpp_action::Client<ApproachPoint>::SharedPtr approach_client_;
  rclcpp_action::Client<PickObject>::SharedPtr pick_client_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr nav_client_;
};

}  // namespace factrio_policy

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<factrio_policy::GeminiActionNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("gemini_action_node"), "%s", e.what());
  }
  rclcpp::shutdown();
  return 0;
}
