// Autonomous 3-Trash Recycling Mission Orchestrator (VLA + Retry + 3 AprilTag Bins + Return-to-Start).
//
// Guarantees ZERO deadlocks / freezes:
//   1. In full missions, continues until can, PET bottle, and paper pack are all verified in their bins.
//   2. Automatic VLA retry up to `max_retries` (default 2 -> up to 3 total attempts/item):
//      on missed grasp (`gripper_left_joint <= holding_threshold_m`) or timeout, opens gripper,
//      lifts arm to `ready` (backs up `retreat_distance_m` only when set > 0; default 0: nothing senses behind),
//      and re-runs VLA.
//   3. At the recycling bin zone, reads AprilTag 36h11 (`can=21, pet_bottle=22, paper_pack=23`) +
//      aligned 16UC1 depth, publishes `ObjectPose` (camera & base_link 3D coordinates in meters),
//      aligns to the matching bin, drops the item, and verifies with a fresh RGB-D frame.
//   4. Whenever 0 trash remains (`HOLD` / all waypoints clear / 5 items done / retries exhausted),
//      ALWAYS stows the arm to `home` and navigates back to `start_xyyaw` (`RETURN_HOME`).

#include "factrio_mission/recovery_geometry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <set>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/msg/float64_values.hpp>
#include <control_msgs/msg/joint_tolerance.hpp>
#include <nlohmann/json.hpp>

#include <opencv2/aruco.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav2_msgs/action/compute_path_to_pose.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav2_msgs/action/spin.hpp>
#include <nav2_msgs/srv/clear_entire_costmap.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <tf2/exceptions.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "factrio_interfaces/action/approach_point.hpp"
#include "factrio_interfaces/msg/action_candidate.hpp"
#include "factrio_interfaces/msg/object_pose.hpp"
#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_interfaces/msg/run_event.hpp"
#include "factrio_interfaces/msg/trash_targets.hpp"
#include "factrio_interfaces/msg/vlm_decision.hpp"
#include "factrio_interfaces/srv/mark_target.hpp"
#include "factrio_interfaces/srv/next_viewpoint.hpp"
#include "factrio_interfaces/srv/search_capture.hpp"

using namespace std::chrono_literals;
using FollowJointTrajectory = control_msgs::action::FollowJointTrajectory;
using NavigateToPose = nav2_msgs::action::NavigateToPose;
using Spin = nav2_msgs::action::Spin;
using ComputePathToPose = nav2_msgs::action::ComputePathToPose;
using ApproachPoint = factrio_interfaces::action::ApproachPoint;
using factrio_interfaces::srv::MarkTarget;
using factrio_interfaces::srv::NextViewpoint;
using factrio_interfaces::srv::SearchCapture;

namespace factrio_mission
{

class MissionNode : public rclcpp::Node
{
public:
  MissionNode()
  : Node("mission_node")
  {
    run_mode_ = declare_parameter<std::string>("run_mode", "practice");  // practice | unit_eval | full_eval
    mission_version_ = declare_parameter<std::string>("mission_version", "v1.0");
    skip_nav_ = declare_parameter<bool>("skip_nav", false);
    dry_run_ = declare_parameter<bool>("dry_run", false);

    target_trash_count_ = declare_parameter<int>("target_trash_count", 3);
    require_all_trash_types_ = declare_parameter<bool>("require_all_trash_types", true);
    max_retries_ = declare_parameter<int>("max_retries", 2);
    return_to_start_always_ = declare_parameter<bool>("return_to_start_always", true);

    // taped start mark on the saved map = search viewpoint V1 (Isaac spawns here too: mission_props.json
    // robot_start_map_xyyaw_deg)
    start_pose_ = declare_parameter<std::vector<double>>("start_xyyaw", {0.004, -0.030, -0.0349});
    workstation_pose_ = declare_parameter<std::vector<double>>("workstation_xyyaw", {0.250, -0.640, 0.0});
    // Optional flattened [x1, y1, yaw1, x2, y2, yaw2, ...] search waypoints
    extra_waypoints_flat_ = declare_parameter<std::vector<double>>(
      "extra_search_xyyaw_flat", std::vector<double>{0.120, -0.040, 1.5708, -0.440, 0.160, 2.20});
    enable_drop_leg_ = declare_parameter<bool>("enable_drop_leg", true);

    holding_threshold_m_ = declare_parameter<double>("holding_threshold_m", -0.0063);
    gripper_open_m_ = declare_parameter<double>("gripper_open_m", 0.0192);
    // carry squeeze target (gpt_action `gripper_close`): fingers stop on the item and keep pushing
    gripper_close_m_ = declare_parameter<double>("gripper_close_m", -0.0084);
    retreat_distance_m_ = declare_parameter<double>("retreat_distance_m", 0.0);   // no reversing: nothing senses behind
    retreat_speed_mps_ = declare_parameter<double>("retreat_speed_mps", 0.06);

    // Wrist-D435 camera pose in base_link when arm is in calibrated `pose_look` [0.0169, -0.9173, 0.5952, 0.9403]
    cam_x_m_ = declare_parameter<double>("camera_offset_m", 0.0262);
    cam_y_m_ = declare_parameter<double>("camera_y_m", 0.0193);
    cam_z_m_ = declare_parameter<double>("camera_height_m", 0.3277);
    cam_pitch_deg_ = declare_parameter<double>("camera_pitch_deg", 65.42);

    tag_can_ = declare_parameter<int>("tag_id_can", 30);
    tag_pet_ = declare_parameter<int>("tag_id_pet_bottle", 31);
    tag_paper_ = declare_parameter<int>("tag_id_paper_pack", 32);
    tag_standoff_m_ = declare_parameter<double>("tag_standoff_m", 0.33);

    vla_act_timeout_s_ = declare_parameter<double>("vla_act_timeout_s", 20.0);
    nav_timeout_s_ = declare_parameter<double>("nav_timeout_s", 60.0);
    precise_goal_checker_ = declare_parameter<std::string>("precise_goal_checker", "precise_bin_goal_checker");
    general_goal_checker_ = declare_parameter<std::string>("general_goal_checker", "general_goal_checker");
    precise_xy_tol_m_ = declare_parameter<double>("precise_xy_tol_m", 0.05);
    precise_yaw_tol_rad_ = declare_parameter<double>("precise_yaw_tol_rad", 0.12);
    yaw_spin_xy_max_m_ = declare_parameter<double>("yaw_spin_xy_max_m", 0.06);
    depart_align_min_deg_ = declare_parameter<double>("depart_align_min_deg", 45.0);   // <= 0: off
    depart_align_lookahead_m_ = declare_parameter<double>("depart_align_lookahead_m", 0.25);
    // On open floor (>= depart_open_clearance_m from any lethal cell), let MPPI curve out smoothly unless the plan
    // points >= depart_open_min_deg behind; near walls / bins / trash keep the 45 deg pre-turn.
    depart_open_clearance_m_ = declare_parameter<double>("depart_open_clearance_m", 0.38);
    depart_open_min_deg_ = declare_parameter<double>("depart_open_min_deg", 115.0);
    // depart turn needed but the turning circle is blocked: back out along the driven trail up to this far, then
    // re-check the circle (legs sent unturned from such spots timed out after 60 s)
    depart_free_m_ = declare_parameter<double>("depart_free_m", 0.20);
    // Nav2 leg cancelled when the base moved < nav_stall_xy_m and turned < nav_stall_yaw_rad for nav_stall_s
    // (run 24: 9 legs sat still until the 60 s timeout); <= 0: off
    nav_stall_s_ = declare_parameter<double>("nav_stall_s", 8.0);
    nav_stall_xy_m_ = declare_parameter<double>("nav_stall_xy_m", 0.02);
    nav_stall_yaw_rad_ = declare_parameter<double>("nav_stall_yaw_rad", 0.08);
    // the fixed search viewpoints after V1 are skipped once V1 alone found target_trash_count candidates; gone or
    // failed ones later send the robot exploring (runs 23/24: V1 saw all 3, V2 drive + 7 frames ~1 min)
    skip_viewpoints_when_found_ = declare_parameter<bool>("skip_viewpoints_when_found", true);
    // bin unreachable with the item: back out this far along the trail before setting it down near a bin
    set_down_clear_m_ = declare_parameter<double>("set_down_clear_m", 0.30);
    // staging poses for setting an undeliverable item down: map grid {x_min, x_max, y_min, y_max} (open arena floor),
    // kept set_down_keep_clear_m from the start pose / search viewpoints / bin look poses, up to set_down_stage_max legs
    set_down_grid_flat_ = declare_parameter<std::vector<double>>("set_down_grid_xxyy", {-0.40, 1.00, -0.40, 1.00});
    if (set_down_grid_flat_.size() < 4) {set_down_grid_flat_ = {-0.40, 1.00, -0.40, 1.00};}
    set_down_keep_clear_m_ = declare_parameter<double>("set_down_keep_clear_m", 0.40);
    set_down_stage_max_ = std::max(1, static_cast<int>(declare_parameter<int>("set_down_stage_max", 4)));
    // Nav2 stops within its 12 cm goal tolerance; the robot's approach controller then closes the last
    // few cm on odometry (turn -> straight / back up -> turn to the start heading) at the start pose.
    home_fine_align_ = declare_parameter<bool>("home_fine_align", true);
    home_reverse_max_m_ = declare_parameter<double>("home_reverse_max_m", 0.0);   // turn round instead of backing up
    approach_timeout_s_ = declare_parameter<double>("approach_timeout_s", 30.0);
    verify_min_depth_pts_ = declare_parameter<int>("verify_min_depth_pts", 40);
    verify_max_depth_mm_ = declare_parameter<int>("verify_max_depth_mm", 850);

    // ---- floor search (factrio_perception/trash_search_node): scan the floor from fixed viewpoints with
    // the wrist camera, then pick the nearest depth candidate first. false = old waypoint loop.
    search_enabled_ = declare_parameter<bool>("search_enabled", true);
    // map x, y, yaw per viewpoint, from sim/config/search_scan_plan.json (drawing -> map: R(-2 deg)(d - (0.500,
    // 0.562))). V1 = start pose (drawing 505, 532, 0 deg; scanned in place), V2 = drawing 1350, 825, +15 deg.
    search_viewpoints_flat_ = declare_parameter<std::vector<double>>(
      "search_viewpoints_xyyaw", {0.004, -0.030, -0.0349, 0.859, 0.233, 0.2269});
    search_nav_first_ = declare_parameter<bool>("search_nav_to_first_viewpoint", false);
    // joint1..4 per frame (plan rings: p45 = [-0.17, -1.4, 1.81], p80 = [-0.17, -0.8, 1.85])
    search_postures_v1_ = declare_parameter<std::vector<double>>("search_v1_postures", {
      -0.7854, -0.17, -1.4, 1.81, -0.2618, -0.17, -1.4, 1.81, 0.2618, -0.17, -1.4, 1.81,
      0.7854, -0.17, -1.4, 1.81, 1.3090, -0.17, -1.4, 1.81, 1.8326, -0.17, -1.4, 1.81,
      0.0, -0.17, -0.8, 1.85, 0.7854, -0.17, -0.8, 1.85, 1.5708, -0.17, -0.8, 1.85});
    search_postures_v2_ = declare_parameter<std::vector<double>>("search_v2_postures", {
      -1.3090, -0.17, -1.4, 1.81, -0.7854, -0.17, -1.4, 1.81, -0.2618, -0.17, -1.4, 1.81,
      0.2618, -0.17, -1.4, 1.81, 0.7854, -0.17, -1.4, 1.81, 1.3090, -0.17, -1.4, 1.81,
      -0.2618, -0.17, -0.8, 1.85});
    search_settle_s_ = declare_parameter<double>("search_settle_s", 0.12);
    search_capture_timeout_s_ = declare_parameter<double>("search_capture_timeout_s", 5.0);
    // false = search only: scan all viewpoints, log the targets, fold the arm and stop (no pick, no drive home)
    pick_enabled_ = declare_parameter<bool>("pick_enabled", true);
    // default false so stall recovery never calls ClearEntireCostmap and wipes dynamic LiDAR partitions
    // currently hidden inside the rear 56 deg (144..200 deg) arm-tower blind zone.
    clear_costmaps_before_nav_ = declare_parameter<bool>("clear_costmaps_before_nav", false);
    clear_costmaps_always_ = declare_parameter<bool>("clear_costmaps_always", false);
    // After the approach: re-check the target with depth before the VLA. Postures are tried in order until
    // the spot is visible (the gripper can hide it in `look`): look, then joint1 swung to either side.
    // Found -> the VLA starts from that posture. Spot seen as bare floor -> `gone` (removed from the costmaps).
    verify_enabled_ = declare_parameter<bool>("verify_enabled", true);
    verify_postures_ = declare_parameter<std::vector<double>>("verify_postures", {
      0.0169, -0.9173, 0.5952, 0.9403,
      0.3169, -0.9173, 0.5952, 0.9403, -0.2831, -0.9173, 0.5952, 0.9403,
      0.5669, -0.9173, 0.5952, 0.9403, -0.5331, -0.9173, 0.5952, 0.9403});
    verify_seen_ratio_ = declare_parameter<double>("verify_seen_ratio", 0.6);
    verify_radius_m_ = declare_parameter<double>("verify_radius_m", 0.08);
    if (verify_postures_.size() < 4 || verify_postures_.size() % 4 != 0) {
      throw std::invalid_argument("verify_postures must hold 4 joint values per posture");
    }
    pick_min_obs_ = declare_parameter<int>("pick_min_obs", 1);
    // Scan while driving: on every Nav2 leg with empty hands the arm folds high into drive_scan_q234
    // (URDF: every arm part stays >= 23 mm inside the Nav2 footprint for any joint1 and above the LiDAR; the wrist
    // camera sees floor 0.13-1.1 m out), joint1 sweeps +-drive_scan_j1_max and the search captures every
    // drive_scan_period_s (labels mv<n>). A target seen only by these captures is visited after drive_scan_min_obs.
    drive_scan_enabled_ = declare_parameter<bool>("drive_scan_enabled", false);
    drive_scan_q234_ = declare_parameter<std::vector<double>>("drive_scan_q234", {-0.7, -0.7, 1.7});
    drive_scan_j1_max_ = std::clamp(declare_parameter<double>("drive_scan_j1_max", 2.8), 0.1, 3.0);
    drive_scan_speed_ = std::clamp(declare_parameter<double>("drive_scan_speed", 0.7), 0.1, 1.5);
    drive_scan_period_s_ = std::max(0.2, declare_parameter<double>("drive_scan_period_s", 0.6));
    drive_scan_min_obs_ = declare_parameter<int>("drive_scan_min_obs", 2);
    // Active Wrist-D435 target gaze tracking during approach_target (v6 style): continuously locks joint1 + wrist pitch
    // onto the target's 3D map position during depart turns, Nav2 driving, and final ApproachPoint glide.
    target_gaze_enabled_ = declare_parameter<bool>("target_gaze_enabled", true);
    target_gaze_j1_speed_ = std::clamp(declare_parameter<double>("target_gaze_j1_speed", 1.75), 0.4, 2.15);
    // step-and-hold (real arm shook while streaming a new goal every 75 ms from the jittery map pose):
    // the arm holds still (servos keep their last goal) until the gaze target is more than hold_j1 / hold_pitch away,
    // then one smooth move to the gaze pose of that moment, and hold again. With turn_hold > 0 no new move starts
    // while the base turns faster than that. The camera FoV (69 x 42 deg) keeps the target in view.
    target_gaze_hold_j1_rad_ = std::max(0.0, declare_parameter<double>("target_gaze_hold_j1_rad", 0.12));
    target_gaze_hold_pitch_rad_ = std::max(0.0, declare_parameter<double>("target_gaze_hold_pitch_rad", 0.08));
    // off by default: frozen during every turn the target left the image
    target_gaze_turn_hold_rad_s_ = declare_parameter<double>("target_gaze_turn_hold_rad_s", 0.0);   // <= 0: off
    target_gaze_xy_tau_s_ = std::max(0.0, declare_parameter<double>("target_gaze_xy_tau_s", 0.30));
    // URDF arm_positions.xacro real-tested PA34/tb3jje hardware range unlocks joint1 to [-pi, +pi] (j2 [-2.0985, +1.5064],
    // j3 [-1.5324, +1.5064], j4 [-1.30, +1.97]); keep 5 deg (3.05 rad = +-175 deg) anti-wrap margin at the +-pi seam.
    target_gaze_j1_max_rad_ = std::clamp(declare_parameter<double>("target_gaze_j1_max_rad", 3.05), 0.3, M_PI);
    // before a target leg: turn in place to face the target when it is > face_target_min_deg off (swept footprint
    // checked), so the gaze starts in front instead of swinging joint1 to the rear and back. <= 0: off
    // off by default: it added a turn before depart_align's turn toward the plan (side-reach
    // goals end at another heading anyway); the gaze already points the camera at the next target from the start
    face_target_min_deg_ = declare_parameter<double>("face_target_min_deg", 0.0);
    // arm yaw axis in base_footprint and gpt_action's cuRobo RAG grasp rings around it (r from the joint1 axis, any
    // joint1 within +-172 deg): a target already inside is picked from where the robot stands, joint1 turned to it
    arm_joint1_x_m_ = declare_parameter<double>("arm_joint1_x_m", -0.080);
    reach_upright_r_ = declare_parameter<std::vector<double>>("reach_upright_r_m", {0.235, 0.292});
    reach_lying_r_ = declare_parameter<std::vector<double>>("reach_lying_r_m", {0.208, 0.352});
    reach_margin_m_ = declare_parameter<double>("reach_margin_m", 0.010);
    reach_axis_max_rad_ = declare_parameter<double>("reach_axis_max_deg", 35.0) * M_PI / 180.0;
    given_up_radius_m_ = declare_parameter<double>("given_up_radius_m", 0.15);
    if (drive_scan_q234_.size() != 3) {throw std::invalid_argument("drive_scan_q234 must hold joint2..joint4");}
    pick_nav_standoff_m_ = declare_parameter<double>("pick_nav_standoff_m", 0.45);   // Nav2 goal: base -> target
    pick_standoff_m_ = declare_parameter<double>("pick_standoff_m", 0.22);   // approach end: base_link -> target
    // Ninja-Turtle style flying handoff on forward pick approaches: cancel Nav2 once inside the aligned funnel behind
    // the pre-stop with a verified obstacle-free swept corridor, wait for Nav2 cancel confirmation (no /cmd_vel clash),
    // and glide straight into approach_point inheriting live /odom velocity.
    pick_handoff_enabled_ = declare_parameter<bool>("pick_handoff_enabled", true);
    pick_handoff_m_ = declare_parameter<double>("pick_handoff_m", 0.22);
    pick_handoff_lat_m_ = declare_parameter<double>("pick_handoff_lat_m", 0.06);
    pick_handoff_yaw_deg_ = declare_parameter<double>("pick_handoff_yaw_deg", 10.0);
    pick_nav_angles_deg_ = declare_parameter<std::vector<double>>(
      "pick_nav_angles_deg", {0.0, 45.0, -45.0, 90.0, -90.0});
    // next target = shortest Nav2 global plan (ComputePathToPose) to its approach goal, not the straight line:
    // a divider between robot and target makes the straight line much shorter than the drive. false / no
    // planner_server = straight line. Targets without a plan go after those with one (then the approach fails
    // and blocked_until handles them as before).
    select_by_path_ = declare_parameter<bool>("select_by_path", true);
    select_plan_timeout_s_ = declare_parameter<double>("select_plan_timeout_s", 2.0);   // per plan request
    // ---- grasp orientation (no wrist roll: the jaws close across the arm direction). A lying, elongated target
    // is approached along its long axis (either end, Nav2 picks the reachable / shorter one). When gpt_action
    // still answers pick_bad_orientation (axis measured up close) or pick_out_of_reach (no RAG arc from this
    // base pose), the base re-approaches with the measured pose, up to pick_reposition_max times per target.
    axis_approach_max_h_m_ = declare_parameter<double>("axis_approach_max_h_m", 0.085);   // taller = standing
    axis_approach_min_len_m_ = declare_parameter<double>("axis_approach_min_len_m", 0.085);   // shorter = round
    axis_approach_offsets_deg_ = declare_parameter<std::vector<double>>(
      "axis_approach_offsets_deg", {0.0, 15.0, -15.0});   // around each axis end
    // 15 -> 1: the per-target budget bounds re-approaches too; one was enough in the Isaac runs
    pick_reposition_max_ = declare_parameter<int>("pick_reposition_max", 1);
    // ---- exploration after the fixed scans (factrio_mission/viewpoint_planner_node): while fewer open targets
    // than still needed are known, drive to the next viewpoint over unseen floor and scan the frames it returns.
    explore_enabled_ = declare_parameter<bool>("explore_enabled", true);
    explore_max_viewpoints_ = explore_max_viewpoints_param_ = declare_parameter<int>("explore_max_viewpoints", 12);
    // per run, all explore legs (drop re-search and retry passes raise both for that run only)
    explore_budget_s_ = explore_budget_s_param_ = declare_parameter<double>("explore_budget_s", 480.0);
    // blocked_until: a viewpoint / target Nav2 could not reach (box carried into the path, ...) is skipped for
    // blocked_retry_s, other work goes on, then it is tried again.
    blocked_retry_s_ = declare_parameter<double>("blocked_retry_s", 20.0);
    blocked_radius_m_ = declare_parameter<double>("blocked_radius_m", 0.20);   // viewpoints near it are skipped too
    blocked_max_waits_ = declare_parameter<int>("blocked_max_waits", 2);   // idle waits when only blocked work is left
    // 2 -> 1: the second visit repeated every approach angle and escape of the first (one target took 440 s,
    // ~40 Nav2 goals and was skipped anyway)
    target_block_max_ = declare_parameter<int>("target_block_max", 3);   // one Nav2 failure must not discard an item
    // failed viewpoints stay excluded within this radius for the rest of the explore() call (blocked_until alone
    // expired during the failed leg itself: x1..x6 all within 10 cm in the run above)
    explore_fail_radius_m_ = declare_parameter<double>("explore_fail_radius_m", 0.25);
    // ---- per-target budget: shared by every nested retry of one pick-loop visit (approach angles x Nav2 goals x
    // escape moves x re-approaches). Defaults from the run above: the targets that were reached needed at most
    // 4 Nav2 goals, 2 approach angles and 2 escapes; the unreachable one used 6 angles and ~20 goals.
    target_budget_s_ = declare_parameter<double>("target_budget_s", 300.0);   // ROS time, approach + pick
    target_nav_goals_max_ = declare_parameter<int>("target_nav_goals_max", 5);
    target_escapes_max_ = declare_parameter<int>("target_escapes_max", 2);
    target_angles_max_ = declare_parameter<int>("target_angles_max", 3);
    // ---- stuck detector: stuck_fail_max failed Nav2 goals in a row, each sent from within stuck_radius_m of the
    // first one -> a recovery rung (see stuck_levels_max); all rungs used -> STUCK (no more goals, run ends). In the run
    // above every goal after 1061 s failed (target, 6 viewpoints, home) from a few cm around the same spot.
    stuck_fail_max_ = declare_parameter<int>("stuck_fail_max", 3);
    stuck_radius_m_ = declare_parameter<double>("stuck_radius_m", 0.15);
    // recovery ladder before STUCK ("never stop half-way"): stuck_levels_max rungs per episode, each =
    // wait stuck_wait_s (dynamic obstacle leaves) + escape move / Nav2 Spin 90 deg; any arrived goal resets it
    stuck_levels_max_ = std::max(1, static_cast<int>(declare_parameter<int>("stuck_levels_max", 3)));
    // ---- retry pass: see start_retry_pass()
    retry_passes_ = std::max(0, static_cast<int>(declare_parameter<int>("retry_passes", 3)));
    pocket_exit_tries_ = std::max(1, static_cast<int>(declare_parameter<int>("pocket_exit_tries", 3)));
    retry_explore_viewpoints_ = declare_parameter<int>("retry_explore_viewpoints", 6);
    retry_explore_budget_s_ = declare_parameter<double>("retry_explore_budget_s", 240.0);
    retry_min_left_s_ = declare_parameter<double>("retry_min_left_s", 180.0);   // run budget left to start one
    stuck_wait_s_ = declare_parameter<double>("stuck_wait_s", 8.0);
    // ---- duplicate suspects: an open candidate whose footprint overlaps a target just picked (centres closer than
    // max(dup_min_m, half the longer footprint), <= dup_max_m; the registry merge gate) may be the same item split in
    // two (#0 43 mm from the picked PET #2, 440 s of failed legs). Never dropped unseen: it
    // goes last, with dup_nav_goals_max Nav2 goals / 1 approach angle, and the look re-check decides gone / there.
    dup_min_m_ = declare_parameter<double>("dup_min_m", 0.11);
    dup_max_m_ = declare_parameter<double>("dup_max_m", 0.16);
    dup_nav_goals_max_ = declare_parameter<int>("dup_nav_goals_max", 2);
    // ---- goal check vs known floor trash: Nav2 goals (viewpoints, approach points, bins, home) whose body would
    // sit on or rotate into another trash disc (TrashMarkLayer) cannot be reached without reversing. Such a goal
    // is moved to the nearest pose (same yaw, or facing the target) whose in-place rotation circle clears every
    // disc, not closer to map walls than the original. Disc radius = same rule as TrashMarkLayer.
    goal_trash_check_ = declare_parameter<bool>("goal_trash_check", true);
    goal_trash_margin_m_ = declare_parameter<double>("goal_trash_margin_m", 0.03);
    goal_shift_max_m_ = declare_parameter<double>("goal_shift_max_m", 0.30);
    goal_wall_margin_m_ = declare_parameter<double>("goal_wall_margin_m", 0.02);   // footprint vs /map walls
    goal_trash_padding_m_ = declare_parameter<double>("goal_trash_padding_m", 0.01);   // trash_layer.padding_m
    goal_trash_min_radius_m_ = declare_parameter<double>("goal_trash_min_radius_m", 0.03);   // trash_layer.min_radius_m
    // base_footprint rectangle {x_min, x_max, y_min, y_max}, m: nav2_params.yaml footprint
    footprint_ = declare_parameter<std::vector<double>>("footprint_xxyy", {-0.200, 0.085, -0.155, 0.155});
    if (footprint_.size() != 4) {throw std::invalid_argument("footprint_xxyy must hold 4 values");}
    // ---- limited reverse recovery: Nav2 stays forward-only (vx_min 0, no BackUp). When a leg fails
    // (rear corner caught while turning next to trash / a divider), back straight up at most nav_reverse_m, only
    // if the band swept behind the footprint (+ margin) is free on /map, holds no known trash disc and no current
    // /scan point; the band is re-checked on /scan every cycle while moving. Then the same goal is sent again.
    nav_reverse_recovery_ = declare_parameter<bool>("nav_reverse_recovery", true);
    nav_reverse_m_ = std::clamp(declare_parameter<double>("nav_reverse_m", 0.08), 0.0, 0.10);   // hard cap 10 cm
    nav_reverse_speed_mps_ = std::clamp(declare_parameter<double>("nav_reverse_speed_mps", 0.08), 0.01, 0.10);   // 0.05 -> 0.08
    nav_reverse_margin_m_ = declare_parameter<double>("nav_reverse_margin_m", 0.03);
    nav_reverse_max_per_leg_ = declare_parameter<int>("nav_reverse_max_per_leg", 1);
    // back out along the approach line after each look / pick (0 = off); same rear checks as the recovery
    approach_retrace_max_m_ = std::clamp(declare_parameter<double>("approach_retrace_max_m", 0.25), 0.0, 0.30);
    // stuck escape: when a Nav2 leg fails, back out along the floor the robot itself just drove (odom trail,
    // every trail_step_m, last trail_keep_m) up to trail_escape_m, then retry. The trail was free when driven, so
    // only /scan is checked behind; with no trail the straight nav_reverse_m backup is used.
    trail_escape_m_ = std::clamp(declare_parameter<double>("trail_escape_m", 0.30), 0.0, 0.50);
    bin_exit_retrace_m_ = std::clamp(declare_parameter<double>("bin_exit_retrace_m", 0.60), 0.0, 1.0);
    bin_exit_min_m_ = std::clamp(declare_parameter<double>("bin_exit_min_m", 0.16), 0.0, 1.0);
    depart_creep_max_m_ = std::clamp(declare_parameter<double>("depart_creep_max_m", 0.40), 0.0, 1.0);
    // Pre-reverse Wrist-D435 rear clearance check (closes the 56 deg 144..200 deg 2D LiDAR arm-tower blind sector):
    // empty-handed reverses >= rear_cam_min_dist_m rotate the tucked wrist camera backward (q_rear={+-3.00,-1.05,0.05,1.45}),
    // verify 3D depth clearance behind rear_x=-0.200 m, cap or refuse reverse if an obstacle lies in the way, and fold back after.
    rear_cam_check_enabled_ = declare_parameter<bool>("rear_cam_check_enabled", true);
    rear_cam_min_dist_m_ = std::clamp(declare_parameter<double>("rear_cam_min_dist_m", 0.03), 0.01, 0.50);
    rear_cam_stop_margin_m_ = std::clamp(declare_parameter<double>("rear_cam_stop_margin_m", 0.060), 0.02, 0.25);
    rear_cam_min_pts_ = std::max(3, static_cast<int>(declare_parameter<int>("rear_cam_min_pts", 14)));
    rear_cam_min_z_m_ = declare_parameter<double>("rear_cam_min_z_m", 0.024);
    rear_cam_max_z_m_ = declare_parameter<double>("rear_cam_max_z_m", 0.360);
    // Gemini (gemini_action_node) decides the rear check from the image with floor distance lines: clear -> full
    // reverse, obstacle -> stop rear_vlm_stop_margin_m before it (Gemini already rounds down to the 5 cm lines);
    // unclear / no answer -> the depth check decides
    rear_vlm_check_ = declare_parameter<bool>("rear_vlm_check", true);
    rear_vlm_timeout_s_ = declare_parameter<double>("rear_vlm_timeout_s", 8.0);
    rear_vlm_stop_margin_m_ = std::clamp(declare_parameter<double>("rear_vlm_stop_margin_m", 0.03), 0.02, 0.20);
    // bin leg failed while holding: extra Nav2 tries, then set the item down here (back in the registry) and go
    // on with the next one; after bin_fail_max_items such items the run returns home (a single failed
    // bin leg used to end the run and the return home opened the gripper mid-floor)
    bin_nav_retries_ = std::clamp(static_cast<int>(declare_parameter<int>("bin_nav_retries", 1)), 0, 3);
    // bin box 196 (deep) x 246 (along the wall) mm, centre 96.5 mm in front of the tag (inner back wall)
    bin_center_from_tag_m_ = declare_parameter<double>("bin_center_from_tag_m", 0.0965);
    // place_backend vla: base_link this far from the bin centre before the SmolVLA place leg -- the synthetic
    // bin_approach_and_place episodes dock at 0.228..0.242 m (learning/synth/generate_curobo_dataset.py). Placed
    // from the Nav2 stop (0.35 m from the centre), the model lowered the item 0.23 m ahead =
    // in front of the bin lip and 22 commands were blocked (joint2 step) -> TIMEOUT. 0 = no dock move
    vla_bin_dock_m_ = declare_parameter<double>("vla_bin_dock_m", 0.235);
    bin_box_length_m_ = declare_parameter<double>("bin_box_length_m", 0.246);
    bin_box_depth_m_ = declare_parameter<double>("bin_box_depth_m", 0.196);
    // placement check: the item's 3D point from gpt_action's fresh wrist frame, in the map, must lie in the
    // desired bin's box (+ place_inside_margin_m for the few-cm tag pose error); error_mm = item -> bin centre. No 3D point = unverified even when the image check says "in the bin".
    place_inside_margin_m_ = declare_parameter<double>("place_inside_margin_m", 0.02);
    // 2 -> 4: each failure now also forgets that bin's pose (read again next time)
    bin_reread_skip_near_m_ = declare_parameter<double>("bin_reread_skip_near_m", 0.60);
    trust_gripper_on_transparent_ = declare_parameter<bool>("trust_gripper_on_transparent", true);
    transparent_hold_min_m_ = declare_parameter<double>("transparent_hold_min_m", 0.0010);
    transparent_hold_max_m_ = declare_parameter<double>("transparent_hold_max_m", 0.0170);
    bin_fail_max_items_ = std::clamp(static_cast<int>(declare_parameter<int>("bin_fail_max_items", 4)), 1, 10);
    // carried item lost and not found near the drop point: this much floor around it becomes unseen again and
    // exploration gets this many extra viewpoints / seconds
    drop_forget_radius_m_ = declare_parameter<double>("drop_forget_radius_m", 1.5);
    drop_explore_viewpoints_ = declare_parameter<int>("drop_explore_viewpoints", 3);
    drop_explore_budget_s_ = declare_parameter<double>("drop_explore_budget_s", 90.0);
    trail_step_m_ = declare_parameter<double>("trail_step_m", 0.02);
    trail_keep_m_ = declare_parameter<double>("trail_keep_m", 1.5);
    // gpt_action's image grasp check (/gpt_action/grasp_check) after a pick: read after backing out, waiting at most
    // this long from the pick result; no answer -> the gripper position alone decides
    grasp_check_wait_s_ = declare_parameter<double>("grasp_check_wait_s", 5.0);
    // gripper Present Current (real OpenCR, /joint_states effort, A) that a squeezed item keeps; below it a gripper
    // inside the holding band counts as empty. 0 = only logged (threshold not measured yet)
    // (measured with tools/gripper_current_test.py): empty close <= 0.011 A; paper -3.6 mm, can 2.8 mm, PET 6.6 mm
    // all 0.213-0.215 A (goal current 80 x
    // 2.69 mA saturates whenever an item stops the fingers short of the close target)
    grasp_current_min_a_ = declare_parameter<double>("grasp_current_min_a", 0.10);
    grasp_current_window_s_ = declare_parameter<double>("grasp_current_window_s", 0.3);
    // with a grasp current: held = current >= grasp_current_min_a and the jaws this far short of gripper_close_m
    grasp_current_close_margin_m_ = declare_parameter<double>("grasp_current_close_margin_m", 0.0005);
    // Isaac-only wrist depth grasp check (see depth_grasp_check): used when there is no gripper current and no
    // gpt_action image check
    depth_grasp_check_ = declare_parameter<bool>("depth_grasp_check", true);
    depth_grasp_window_s_ = declare_parameter<double>("depth_grasp_window_s", 2.5);
    depth_grasp_body_mm_ = declare_parameter<double>("depth_grasp_body_mm", 55.0);   // nearer = gripper body
    depth_grasp_near_mm_ = declare_parameter<double>("depth_grasp_near_mm", 200.0);
    depth_grasp_held_min_ = declare_parameter<double>("depth_grasp_held_min", 0.20);
    depth_grasp_empty_max_ = declare_parameter<double>("depth_grasp_empty_max", 0.10);
    depth_grasp_min_frames_ = static_cast<int>(declare_parameter<int>("depth_grasp_min_frames", 4));
    axis_end_clearance_tie_m_ = declare_parameter<double>("axis_end_clearance_tie_m", 0.03);
    axis_end_detour_max_m_ = declare_parameter<double>("axis_end_detour_max_m", 0.6);
    scan_max_age_s_ = declare_parameter<double>("scan_max_age_s", 0.5);
    // motion waits / timeouts run on ROS time (Isaac /clock with use_sim_time): a sim slower than real time
    // stretches them instead of turning normal motion into timeouts. A stopped /clock is cut off after
    // sim_wall_cap_factor x the wait + 5 s of wall time.
    sim_wall_cap_factor_ = std::max(1.0, declare_parameter<double>("sim_wall_cap_factor", 10.0));
    // /clock rate (ROS / wall time) measured at the start: below min_clock_rate the run is refused (0 = off). Isaac
    // on battery ran at 0.12x; the measured rate goes into the START event.
    min_clock_rate_ = declare_parameter<double>("min_clock_rate", 0.5);
    clock_wait_s_ = declare_parameter<double>("clock_wait_s", 30.0);   // re-measure that long before refusing
    nav_server_wait_s_ = declare_parameter<double>("nav_server_wait_s", 60.0);
    // OpenCR battery (/battery_broadcaster/values = [voltage, percentage]). Below ~11.6 V the arm servos can drop out
    // under load. START is refused below battery_min_start_v (11.7 V); during a run the 4 s
    // median under battery_stop_v (11.6 V) stops the run (0 = off).
    battery_min_start_v_ = declare_parameter<double>("battery_min_start_v", 11.7);
    battery_warn_v_ = declare_parameter<double>("battery_warn_v", 11.7);
    battery_stop_v_ = declare_parameter<double>("battery_stop_v", 11.6);
    // the same item lost after the lift / on the way / set down this often -> `failed` (no endless re-picks)
    target_pick_max_ = std::max(1, static_cast<int>(declare_parameter<int>("target_pick_max", 3)));
    // pick loop stops (-> home) after this much ROS time from the start (0 = off)
    run_budget_s_ = declare_parameter<double>("run_budget_s", 1800.0);
    circ_radius_m_ = std::hypot(std::max(-footprint_[0], footprint_[1]), std::max(-footprint_[2], footprint_[3]));
    // ---- pick / place executor. "vla": /vla/instruction -> /vla/done (vla_infer_worker + vla_policy_node).
    // "gpt_action": factrio_policy/gpt_action_node (GPT target pixel + cuRobo RAG smooth arcs),
    // /gpt_action/instruction -> /gpt_action/result. place_backend "mission" = align_and_drop_into_bin().
    pick_backend_ = declare_parameter<std::string>("pick_backend", "vla");
    place_backend_ = declare_parameter<std::string>("place_backend", "mission");
    gpt_pick_instruction_ = declare_parameter<std::string>("gpt_pick_instruction", "바로 앞 바닥에 있는 쓰레기 하나를 집어");
    gpt_pick_timeout_s_ = declare_parameter<double>("gpt_pick_timeout_s", 120.0);
    // send the gpt_action pick ({"hold": true}) when the first look re-check posture is reached, so GPT answers while
    // the depth re-check runs; {"go"} releases it once that posture found the target, otherwise it is cancelled
    // (re-check 1.6 s + 2.2 s arm re-send + 0.6 s sensor start, then GPT 4.2 s, in series)
    gpt_prefetch_pick_ = declare_parameter<bool>("gpt_prefetch_pick", true);
    // return_to_start_safely ends facing the way it came in (see there); false = the start yaw as before
    home_free_yaw_ = declare_parameter<bool>("home_free_yaw", true);
    gpt_place_timeout_s_ = declare_parameter<double>("gpt_place_timeout_s", 150.0);
    // ---- bins at unknown positions: every front Pi-camera AprilTag (30/31/32) is put on the map (TF at the
    // frame stamp) and averaged. Delivery drives to bin_nav_standoff_m in front of the tag (along its normal);
    // an unseen bin is looked for by turning in place, then at the search viewpoints and the start pose.
    // 0.45: the goal in front of the south slot stays clear of the divider at x ~0.97 m
    // 0.45 -> 0.40: Nav2 stop 400 mm from the tag
    bin_nav_standoff_m_ = declare_parameter<double>("bin_nav_standoff_m", 0.40);
    // where to read the tags first: the bins normally stand in the 3 east-wall slots (trash_search.yaml
    // exclude_circles, which tag in which slot drawn per run, a few cm off). South slot seen obliquely
    // (the divider blocks a square view), then the middle and north slot head-on.
    // one per bin slot, 0.45 m in front of the slot's tag facing it (= the delivery stop): from (1.15, 0.10, -31 deg)
    // the south bin's own side wall hid its inner back-wall tag (tag 30 never read there)
    // x 1.15: the 253 mm turning circle stays clear of the bin discs (bin_layer, front ~1.46 m) so the robot can
    // turn there to face the tags; at 1.22-1.27 it arrived facing north and could not turn. The can
    // bin is read from north of its pocket (1.20, 0.10, -31 deg, tag 0.57 m): inside the pocket the rear sat on the
    // divider stub, and at (1.09-1.15, 0.0) the turning circle reached the stub, so forward-only plans looped 3 m
    // no look pose for the south slot: from (1.20, 0.10, -31 deg) its bin's north side wall hides the
    // tag's north edge (tag 30 never read there, only head-on at the delivery stop). The south
    // bin is the slot left over by the other two (bin_slots_xyyaw) and confirmed by its tag at the delivery stop.
    // + the south slot read from just north of its bay (0.56 m, 20 deg off the tag normal)
    bin_look_flat_ = declare_parameter<std::vector<double>>("bin_look_xyyaw", {
      1.15, 0.32, 0.0, 1.15, 0.81, 0.0, 1.15, 0.02, -0.35});
    const auto look_slots = declare_parameter<std::vector<int64_t>>("bin_look_slots", {1, 2, 0});   // slot per look
    // bin tags read with the wrist D435: 33 cm high, 30 deg down in the home pose, depth gives the range.
    // The front Pi camera at 7 cm saw the inner tags past the bins' 16 cm side walls only head-on and blew out the
    // white bins. "pi" = the old front-camera reading.
    bin_tag_camera_ = declare_parameter<std::string>("bin_tag_camera", "wrist");
    bin_view_q_ = declare_parameter<std::vector<double>>("bin_view_q", {0.0, -1.05, 1.05, 0.0});
    bin_tag_size_m_ = declare_parameter<double>("bin_tag_size_m", 0.048);   // black square of the 60 mm tag
    // the bins are read once (before the first pick); the place parks from that map pose, no tag reading at the bin
    bin_confirm_inferred_ = declare_parameter<bool>("bin_confirm_inferred", false);
    bin_place_dist_m_ = declare_parameter<double>("bin_place_dist_m", 0.33);   // base -> tag when placing
    // wrist reads have the depth range: their positions count up to here (the 0.65 m limit is the front Pi camera's)
    bin_wrist_max_range_m_ = declare_parameter<double>("bin_wrist_max_range_m", 1.0);
    // bin survey stop before the first pick (= search viewpoint V2, facing the bin row): 0.83 / 0.91 / 1.0 m from the
    // middle / south / north tag; joint1 turns the wrist camera to each slot, the base does not turn
    bin_survey_xyyaw_ = declare_parameter<std::vector<double>>("bin_survey_xyyaw", {0.859, 0.233, 0.0});
    // not read from there: this far straight in front of the slot's tag (open floor, the base can turn)
    bin_survey_front_m_ = declare_parameter<double>("bin_survey_front_m", 0.80);
    bin_look_slots_.assign(look_slots.begin(), look_slots.end());
    // a look leg Nav2 ended within this of the look pose still reads the tags there (stalled 61 mm
    // off bin_look_1 under the 50 mm precise checker); a wrong heading is fixed by one checked Spin first
    bin_look_accept_m_ = declare_parameter<double>("bin_look_accept_m", 0.09);
    // tags read from > 0.65 m landed 15+ cm off (0.68-1.8 m) and skewed the averaged bin pose
    bin_max_tag_range_m_ = declare_parameter<double>("bin_max_tag_range_m", 0.65);
    pi_cam_yaw_bias_rad_ = declare_parameter<double>("pi_cam_yaw_bias_deg", 0.0) * M_PI / 180.0;
    bin_tag_max_wall_res_m_ = declare_parameter<double>("bin_tag_max_wall_residual_m", 0.020);
    // far reads only pick a slot (ray within bin_far_slot_dy_m 0.15 m of it), so the 20 mm close-read gate is too strict:
    // at bin_far_look the Pi camera saw tag 31 in 14 of 18 frames (1.40 m, +20 deg -> slot 1,
    // 23 mm off) but the LiDAR-to-map residual was 21-28 mm (north wall) -> every read dropped, all 3 bins unseen
    bin_far_max_wall_res_m_ = declare_parameter<double>("bin_far_max_wall_residual_m", 0.05);
    bin_skip_radius_m_ = declare_parameter<double>("bin_skip_radius_m", 0.25);   // depth candidate = the bin itself
    bin_skip_margin_m_ = declare_parameter<double>("bin_skip_margin_m", 0.055);   // around a read bin's box (bin_at)
    // the 3 slots' tag poses (map x, y, inward yaw), same order as bin_look_xyyaw (= exclude_circles centres moved
    // 0.0965 m to the back wall). Two tags read in two slots fix the third bin in the remaining slot: no look leg
    // for it, and a look pose whose slot already holds a read bin is skipped. A tag read there always wins.
    bin_slots_flat_ = declare_parameter<std::vector<double>>("bin_slots_xyyaw", {
      1.675, -0.174, 0.0, 1.692, 0.312, 0.0, 1.709, 0.799, 0.0});
    bin_slots_nominal_flat_ = bin_slots_flat_;
    // which slot a read tag stands in: the bins move a few cm per run (tag 30 115 mm off its
    // slot); below half the 0.487 m slot spacing
    bin_slot_match_m_ = declare_parameter<double>("bin_slot_match_m", 0.18);
    // far tag reads (> bin_max_tag_range_m) only say which slot a tag stands in: the ray from the robot through the
    // tag hits the slot's tag plane within bin_far_slot_dy_m (PnP 13-17 cm off at 1.0-1.9 m,
    // ray y within 4.7 cm). From bin_far_look_xyyaw (0.30, 0.10, +4 deg) tags 30 and 31 were read together, 32
    // (north, seen obliquely) from nowhere west -> it is the slot left over. Placing still needs the tag read near.
    // ---- bin pocket: a slot whose bay is open on one side only (the south slot: divider to the west, wall to the
    // south). Nav2 refuses to turn in it (costmap discretisation + padding eat the margin), the robot fits (measured:
    // divider face -> bin lip 52.5 cm, three 90 deg turns, centre drift < 0.3 mm; the footprint sweeps
    // 0.253 m behind + 0.177 m ahead = 0.43 m). The mission drives in itself: Nav2 to an entry pose outside the bay
    // facing in, gap measured by LiDAR, straight in to the turn point + turn to the tag (approach_point), place, back
    // to the turn point, turn out.
    const auto pocket = declare_parameter<std::vector<int64_t>>("bin_pocket_slots", {0});
    bin_pocket_slots_.assign(pocket.begin(), pocket.end());
    pocket_turn_dist_m_ = declare_parameter<double>("bin_pocket_turn_dist_m", 0.42);   // base -> tag on the normal
    pocket_exit_max_head_err_rad_ = declare_parameter<double>("pocket_exit_max_head_err_rad", 0.79);   // 45 deg
    pocket_entry_m_ = declare_parameter<double>("bin_pocket_entry_m", 0.55);   // entry pose: this far out of the bay
    pocket_entry_back_m_ = declare_parameter<double>("bin_pocket_entry_back_m", 0.10);   // ... and back from the tag line
    pocket_exit_drive_m_ = declare_parameter<double>("bin_pocket_exit_drive_m", 0.45);   // straight out after the turn
    // Nav2 missed the entry: drive straight in from where it stopped when within this of the turn point (line checked)
    pocket_direct_max_m_ = declare_parameter<double>("bin_pocket_direct_max_m", 1.0);
    // Nav2 goal this far (+ up to 25 cm more) before the pocket entry on its axis; the rest straight with the
    // approach controller. <= 0: Nav2 to the entry itself (old way)
    pocket_stage_m_ = declare_parameter<double>("bin_pocket_stage_m", 0.20);
    pocket_candidate_planning_ = declare_parameter<bool>("bin_pocket_candidate_planning", false);
    // south bay (slot 0) fixed stops instead of the tag-derived diagonal mouth dock: Nav2 to the stage facing south on
    // open floor, straight south down the bay to the dock beside the bin (no turn), arm joint1 ~ +90 deg to the bin the
    // LiDAR U-box measures there. The tag-derived dock moved ~10 cm between runs with the same bin
    // and left r_j1 345..394 mm. Map walls + 246 x 196 bin, bin +-3 cm: 35 mm clear at x 1.28;
    // x 1.26 (2 cm west, more room to the bin front, r_j1 ~0.34 m to the observed bin centre)
    pocket_fixed_ = declare_parameter<bool>("bin_pocket_fixed_dock", true);
    pocket_fixed_stage_ = declare_parameter<std::vector<double>>("bin_pocket_fixed_stage_xyyaw", {1.26, 0.05, -90.0});
    pocket_fixed_dock_ = declare_parameter<std::vector<double>>("bin_pocket_fixed_dock_xyyaw", {1.26, -0.27, -90.0});
    pocket_fixed_clear_m_ = declare_parameter<double>("bin_pocket_fixed_clear_m", 0.018);
    // legs shorter than this go straight with the approach controller instead of Nav2 (<= 0: always Nav2)
    short_leg_direct_m_ = declare_parameter<double>("short_leg_direct_m", 0.25);  // near-object precision only; general legs use Nav2 curves
    // after the search: ask target_pose_gpt for every candidate's posture / long axis, wait at most this long
    // (<= 0: do not ask; the stops are planned from the depth footprint). Off by default: the search-time
    // GPT axis picked side-reach stops the robot then stalled on (target_0 side yaw +36 deg,
    // Nav2 stalled twice next to the start) and the look re-measured anyway; the look's gpt_action measurement stays.
    target_pose_wait_s_ = declare_parameter<double>("target_pose_wait_s", 0.0);
    // side reach (joint1 +-90 / +-66 deg beside the item) costs this much more than nose-on [m-equivalent]: nose-on
    // stops in the open 22 cm in front of the item; side reach stops 27 cm beside it, often between the item and a
    // wall (standing paper pack, side reach timed out, nose-on picked it)
    side_reach_penalty_m_ = declare_parameter<double>("side_reach_penalty_m", 1.0);
    // stop rank: + stop_room_weight * (stop_room_max_m - free room around the body at the Nav2 stop)
    // 0.25 (was 0.20): at 0.20 the NW-corner stops 90 / 96 / 105 deg all hit the cap and tied; the turn terms took 96 deg
    // next to 90 deg, which stalls 12 cm short (loopback drive bank), while 105 deg (230 mm room) arrives in 2.5 s
    stop_room_max_m_ = declare_parameter<double>("stop_room_max_m", 0.25);
    stop_room_weight_ = declare_parameter<double>("stop_room_weight", 4.0);
    bin_route_radius_m_ = declare_parameter<double>("bin_route_radius_m", 0.30);   // only trash right in the bin docking apron
    bin_direct_max_m_ = declare_parameter<double>("bin_direct_max_m", 1.0);   // approach controller straight to a bin stop
    // bin-route trash goes first only when its plan is at most this much longer than the shortest one
    // (0.60 m / 0.45 m skipped #0 542 mm ahead for #1 1022 mm away, leaving #0 in the central corridor)
    bin_route_detour_max_m_ = declare_parameter<double>("bin_route_detour_max_m", 0.12);
    // empty-handed survey of unread bins right after the search (false: the bin is read when an item goes there)
    bin_survey_at_start_ = declare_parameter<bool>("bin_survey_at_start", false);
    // empty-handed lookup before a pick: false = only the bin_look_xyyaw poses (an unread bin is then read with the
    // Pi camera at the slot/delivery stops while carrying); true = also drive up to every unread slot's stop first
    prepick_bin_slot_stops_ = declare_parameter<bool>("prepick_bin_slot_stops", false);
    // carrying and the way to the bin is shut by other trash: set the item aside, clear the blocker first
    bin_block_line_m_ = declare_parameter<double>("bin_block_line_m", 0.45);
    bin_block_swap_max_ = std::clamp(static_cast<int>(declare_parameter<int>("bin_block_swap_max", 2)), 0, 10);
    // footprint padding for the swept-turn checks (the footprint rectangle is already 5 mm outside the URDF body)
    sweep_pad_m_ = declare_parameter<double>("sweep_pad_m", 0.01);
    pocket_open_side_ = declare_parameter<int>("bin_pocket_open_side", 1);   // +1: bay opens to the left of the tag view
    // side-arm mouth dock: turn onto the dock yaw past this error; VLA bin place accepts this much off the dock yaw
    side_align_min_rad_ = declare_parameter<double>("bin_side_align_min_deg", 8.0) * M_PI / 180.0;
    // side-arm mouth dock: LiDAR body clearance wanted there, and how far back along the dock yaw it may retreat
    side_dock_clear_m_ = declare_parameter<double>("bin_side_dock_clear_m", 0.025);
    // joint1 -> drop distance the shallow pocket mouth dock is placed at. Not below 0.312: at 0.292 the dock footprint
    // touches the bin's own 246 x 196 box from the same tag pose (0 mm, 12 mm at 0.312) and the costmap refused the
    // final segment. The 337..365 mm reach seen at the dock comes from the tag pose error.
    pocket_mouth_rj1_m_ = declare_parameter<double>("pocket_mouth_rj1_m", 0.312);
    // pocket side-arm drop: target beyond 0.338 m by up to this much is released at 0.338 m on the same bearing
    pocket_reach_tol_m_ = declare_parameter<double>("pocket_reach_tol_m", 0.025);
    // re-docks (exit, re-enter on the refreshed LiDAR bin pose) when the measured drop target is out of reach
    pocket_redock_max_ = static_cast<int>(declare_parameter<int>("pocket_redock_max", 2));
    // Pi-camera tag reads wait up to this long for /pi_cam/bin_tag_pose to have a publisher before reading
    pi_tag_connect_s_ = declare_parameter<double>("pi_tag_connect_s", 12.0);
    // depth re-check "bare floor" is not trusted for VLM-confirmed items flatter than this (pick model decides)
    verify_flat_max_h_m_ = declare_parameter<double>("verify_flat_max_h_m", 0.035);
    // every mission in-place turn: refused when >= 2 LiDAR points lie in the footprint swept with this pad
    turn_scan_pad_m_ = declare_parameter<double>("turn_scan_pad_m", 0.01);
    side_dock_retreat_max_m_ = declare_parameter<double>("bin_side_dock_retreat_max_m", 0.05);
    side_dock_away_max_m_ = declare_parameter<double>("bin_side_dock_away_max_m", 0.04);
    side_dock_min_clear_m_ = declare_parameter<double>("bin_side_dock_min_clear_m", 0.010);
    // VLA place check (depth inside the bin box, base_footprint z): wall trim, z band, minimum points (every 2nd px)
    bin_check_wall_m_ = declare_parameter<double>("bin_check_wall_m", 0.012);
    bin_check_min_z_m_ = declare_parameter<double>("bin_check_min_z_m", 0.012);
    bin_check_max_z_m_ = declare_parameter<double>("bin_check_max_z_m", 0.150);
    bin_check_min_pts_ = declare_parameter<int>("bin_check_min_pts", 40);
    place_does_tag_parking_ = declare_parameter<bool>("place_does_tag_parking", false);
    vla_side_yaw_tol_rad_ = declare_parameter<double>("bin_vla_side_yaw_tol_deg", 40.0) * M_PI / 180.0;
    pocket_min_gap_m_ = declare_parameter<double>("bin_pocket_min_gap_m", 0.46);   // 430 mm swept width (253+177) + >=15 mm/side
    // turn point vs the middle of the measured gap (+ toward the bin): (0.253 - 0.177) / 2 = equal room both sides
    pocket_turn_bias_m_ = declare_parameter<double>("bin_pocket_turn_bias_m", 0.038);
    scan_rx_timeout_s_ = declare_parameter<double>("scan_rx_timeout_s", 0.45);
    scan_future_tol_s_ = declare_parameter<double>("scan_future_tol_s", 0.20);
    // Configurable safe-corridor hubs [W_west_x, W_west_y, W_center_x, W_center_y, W_east_x, W_east_y, W_ne_x, W_ne_y]
    // keeping cross-arena routes centered in wide aisles away from the unmapped North/South central partitions.
    corridor_waypoints_enabled_ = declare_parameter<bool>("corridor_waypoints_enabled", true);
    corridor_wp_handoff_m_ = std::clamp(declare_parameter<double>("corridor_wp_handoff_m", 0.16), 0.08, 0.45);
    corridor_hubs_xy_ = declare_parameter<std::vector<double>>(
      "corridor_hubs_xy", {-0.08, 0.30, 0.55, 0.28, 1.05, 0.30, 0.98, 0.78});
    // other slots: Nav2 straight to the stop; when it stalls within bin_finish_m (9 bin legs, 0
    // arrived, several stopped 4-22 cm short: trajectory validator resets, Controller patience exceeded) the robot's
    // approach controller finishes straight in + turns to the tag. bin_stage_m > 0: Nav2 only to that distance first
    // (0.75 / 0.60 m stages reached 1/12 / 5/12, worse than the direct leg -> off)
    bin_stage_m_ = declare_parameter<double>("bin_stage_m", 0.0);
    bin_finish_m_ = declare_parameter<double>("bin_finish_m", 0.35);
    bin_far_max_range_m_ = declare_parameter<double>("bin_far_max_range_m", 2.0);
    bin_far_max_bearing_rad_ = declare_parameter<double>("bin_far_max_bearing_deg", 27.0) * M_PI / 180.0;
    bin_far_slot_dy_m_ = declare_parameter<double>("bin_far_slot_dy_m", 0.15);
    bin_far_min_frames_ = declare_parameter<int>("bin_far_min_frames", 3);
    // straight 0.40 m ahead of the start mark: the old (0.30, 0.10) leg was a short sideways S-curve MPPI could not
    // finish on the real robot; the middle slot's tag is read only from x >= 0.30
    bin_far_look_ = declare_parameter<std::vector<double>>("bin_far_look_xyyaw", {0.40, -0.04, 0.07});
    bin_far_look_skip_m_ = declare_parameter<double>("bin_far_look_skip_m", 0.12);
    bin_far_look_near_m_ = declare_parameter<double>("bin_far_look_near_m", 0.30);
    bin_search_spin_steps_ = declare_parameter<int>("bin_search_spin_steps", 8);
    // bins not seen at the start (no near or far read) are read on the way: during a Nav2 leg the free camera (wrist D435
    // empty-handed, front Pi camera while carrying) is on only while an unclaimed slot's tag is within
    // transit_tag_range_m, inside +-transit_tag_fov_deg of the heading and seen from within transit_tag_view_deg of
    // its normal (off elsewhere: camera frames over Wi-Fi starved /odom and /scan)
    transit_tag_read_ = declare_parameter<bool>("transit_tag_read", false);
    transit_tag_range_m_ = declare_parameter<double>("transit_tag_range_m", 1.0);
    transit_tag_fov_rad_ = declare_parameter<double>("transit_tag_fov_deg", 35.0) * M_PI / 180.0;
    transit_tag_view_rad_ = declare_parameter<double>("transit_tag_view_deg", 40.0) * M_PI / 180.0;
    // reads taken while turning faster than this are dropped (blur, frame-stamp error)
    transit_max_turn_rate_ = declare_parameter<double>("transit_max_turn_rate", 0.30);
    for (auto * v : {&search_postures_v1_, &search_postures_v2_}) {
      if (v->size() % 4 != 0) {
        throw std::invalid_argument("search_v*_postures must hold 4 joint values per frame");
      }
    }

    aruco_dict_ = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    aruco_params_ = cv::aruco::DetectorParameters::create();

    event_pub_ = create_publisher<factrio_interfaces::msg::RunEvent>("/mission/events", 20);
    pose_pub_ = create_publisher<factrio_interfaces::msg::ObjectPose>("/perception/object_pose", 10);
    vla_inst_pub_ = create_publisher<std_msgs::msg::String>("/vla/instruction", 10);
    vla_stop_pub_ = create_publisher<std_msgs::msg::String>("/vla/stop", 10);
    // diff_drive_controller (robot bringup) and Nav2 use TwistStamped; a plain Twist would be ignored
    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/cmd_vel", 10);
    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/arm_controller/joint_trajectory", 10);
    arm_fjt_client_ = rclcpp_action::create_client<FollowJointTrajectory>(
      this, "/arm_controller/follow_joint_trajectory");
    gripper_fjt_client_ = rclcpp_action::create_client<FollowJointTrajectory>(
      this, "/gripper_controller/follow_joint_trajectory");
    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/gripper_controller/joint_trajectory", 10);
    nav_client_ = rclcpp_action::create_client<NavigateToPose>(this, "/navigate_to_pose");
    spin_client_ = rclcpp_action::create_client<Spin>(this, "/spin");
    // bin look / staging goals use a precise goal checker (BT GoalCheckerSelector): with the general 0.12 m one a
    // robot that drifted 8 cm toward the bins while turning still "arrived"
    goal_checker_pub_ = create_publisher<std_msgs::msg::String>(
      "/goal_checker_selector", rclcpp::QoS(1).transient_local().reliable());
    approach_client_ = rclcpp_action::create_client<ApproachPoint>(this, "/approach_point");
    path_client_ = rclcpp_action::create_client<ComputePathToPose>(this, "/compute_path_to_pose");
    capture_client_ = create_client<SearchCapture>("/trash_search_node/capture");
    clear_global_client_ = create_client<nav2_msgs::srv::ClearEntireCostmap>(
      "/global_costmap/clear_entirely_global_costmap");
    clear_local_client_ = create_client<nav2_msgs::srv::ClearEntireCostmap>(
      "/local_costmap/clear_entirely_local_costmap");
    mark_client_ = create_client<MarkTarget>("/trash_search_node/mark");
    reset_client_ = create_client<std_srvs::srv::Trigger>("/trash_search_node/reset");
    viewpoint_client_ = create_client<NextViewpoint>("/viewpoint_planner_node/next_viewpoint");
    targets_sub_ = create_subscription<factrio_interfaces::msg::TrashTargets>(
      "/trash_search_node/targets", rclcpp::QoS(1).transient_local().reliable(),
      [this](factrio_interfaces::msg::TrashTargets::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(targets_mutex_);
        latest_targets_ = msg;
      });
    // /scan_cm (scan_range_filter_node, up with Nav2): /scan without returns < 0.12 m and inside the body box. The
    // raw /scan hits the robot's own body 55 mm behind the LiDAR in 88% of frames, which
    // zeroed every footprint clearance check (pocket reach trim refused on all 4 docks)
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      declare_parameter<std::string>("scan_topic", "/scan_cm"), rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::LaserScan::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(scan_mutex_);
        scan_ = msg;
        scan_rx_ = std::chrono::steady_clock::now();
      });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      declare_parameter<std::string>("odom_topic", "/odom"), rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(odom_twist_mutex_);
        const bool vx_ok = std::isfinite(msg->twist.twist.linear.x);
        const bool wz_ok = std::isfinite(msg->twist.twist.angular.z);
        odom_twist_valid_ = vx_ok && wz_ok;
        odom_vx_ = vx_ok ? msg->twist.twist.linear.x : 0.0;
        odom_wz_ = wz_ok ? msg->twist.twist.angular.z : 0.0;
        const auto now_tp = std::chrono::steady_clock::now();
        if (odom_twist_valid_) {
          odom_twist_rx_ = now_tp;
        }
        if (!odom_twist_valid_ || std::abs(odom_vx_) > 0.012 || std::abs(odom_wz_) > 0.05) {
          last_base_motion_tp_ = now_tp;
        }
      });
    costmap_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/global_costmap/costmap", rclcpp::QoS(1).transient_local().reliable(),
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        costmap_ = msg;
        ++costmap_rx_;
      });
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/map", rclcpp::QoS(1).transient_local().reliable(),
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        map_ = msg;
      });
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    start_sub_ = create_subscription<std_msgs::msg::String>(
      "/mission/start", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {on_start(msg->data);});

    abort_sub_ = create_subscription<std_msgs::msg::Empty>(
      "/mission/abort", 10,
      [this](std_msgs::msg::Empty::ConstSharedPtr) {
        abort_ = true;
        {
          std::lock_guard<std::mutex> lk(cand_check_mutex_);
          active_cand_run_id_.clear();
          pending_cand_keys_.clear();
          cand_check_inbox_.clear();
        }
        cand_check_cv_.notify_all();
        publish_hold();
        stop_vla();
        stop_base();
        RCLCPP_ERROR(get_logger(), "[안전 정지] 수동 중단 요청을 받았습니다.");
      });

    battery_sub_ = create_subscription<control_msgs::msg::Float64Values>(
      "/battery_broadcaster/values", rclcpp::SensorDataQoS(),
      [this](control_msgs::msg::Float64Values::ConstSharedPtr msg) {on_battery(msg);});

    vla_done_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/done", 10,
      [this](std_msgs::msg::String::ConstSharedPtr) {vla_done_ = true;});

    vla_rear_busy_sub_ = create_subscription<std_msgs::msg::Bool>(
      "/vla/rear_guard_busy", rclcpp::QoS(1).transient_local().reliable(),
      [this](std_msgs::msg::Bool::ConstSharedPtr msg) {vla_rear_guard_busy_ = msg->data;});

    vlm_sub_ = create_subscription<factrio_interfaces::msg::VlmDecision>(
      "/perception/vlm_decision", 10,
      [this](factrio_interfaces::msg::VlmDecision::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!msg->hold && !msg->target_class.empty()) {
          latest_detected_class_ = msg->target_class;
          class_votes_[msg->target_class]++;
        }
      });

    candidate_sub_ = create_subscription<factrio_interfaces::msg::ActionCandidate>(
      "/vla/action_candidate", 10,
      [this](factrio_interfaces::msg::ActionCandidate::ConstSharedPtr msg) {
        if (!msg->accepted && msg->reject_reason.find("vla_hold_gate") != std::string::npos) {
          vla_hold_ = true;
        }
      });

    cand_frame_meta_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      "/trash_search_node/candidate_frame", 10,
      [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
        on_candidate_frame_meta(*msg);
      });

    cand_check_sub_ = create_subscription<std_msgs::msg::String>(
      "/gpt_action/candidate_check", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        on_candidate_check_msg(msg->data);
      });

    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
        const auto rx_now = std::chrono::steady_clock::now();
        const int64_t hdr_ns = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
          static_cast<int64_t>(msg->header.stamp.nanosec);
        std::lock_guard<std::mutex> lock(state_mutex_);
        unsigned arm_present_mask = 0;
        unsigned arm_updated_mask = 0;
        for (size_t i = 0; i < msg->name.size(); ++i) {
          const bool has_finite_pos = (i < msg->position.size()) && std::isfinite(msg->position[i]);
          const double pos = has_finite_pos ? msg->position[i] : 0.0;
          if (msg->name[i] == "gripper_left_joint" && has_finite_pos) {
            if (hdr_ns > gripper_stamp_ns_ || hdr_ns + 1000000000LL < gripper_stamp_ns_) {
              gripper_stamp_ns_ = hdr_ns;
              gripper_pos_m_ = pos;
              gripper_seen_ = true;
              gripper_current_ok_ = i < msg->effort.size() && std::isfinite(msg->effort[i]);
              if (gripper_current_ok_) {
                gripper_current_hist_.emplace_back(rx_now, std::abs(msg->effort[i]));
                while (gripper_current_hist_.size() > 64) {gripper_current_hist_.pop_front();}
              }
              ++gripper_seq_;
              gripper_rx_steady_ = rx_now;
              if (fold_watch_active_) {
                if (fold_watch_samples_ == 0) {
                  fold_watch_min_m_ = pos;
                  fold_watch_max_m_ = pos;
                } else {
                  fold_watch_min_m_ = std::min(fold_watch_min_m_, pos);
                  fold_watch_max_m_ = std::max(fold_watch_max_m_, pos);
                }
                ++fold_watch_samples_;
              }
            }
          }
          for (size_t k = 0; k < 4; ++k) {
            if (msg->name[i] == "joint" + std::to_string(k + 1)) {
              arm_present_mask |= (1u << k);
              if (has_finite_pos && (hdr_ns > arm_stamp_ns_[k] || hdr_ns + 1000000000LL < arm_stamp_ns_[k])) {
                arm_stamp_ns_[k] = hdr_ns;
                arm_q_[k] = pos;
                ++arm_seq_[k];
                arm_rx_steady_[k] = rx_now;
                arm_updated_mask |= (1u << k);
              }
            }
          }
        }
        if (arm_updated_mask == 0x0Fu && hdr_ns > 0) {
          arm_pose_hist_.push_back({hdr_ns, rx_now, arm_q_});
          while (arm_pose_hist_.size() > 160) {
            arm_pose_hist_.pop_front();
          }
        }
        if (release_watch_active_ && arm_present_mask != 0) {
          const bool post_causal_valid = (arm_updated_mask == 0x0Fu) &&
            (hdr_ns > release_watch_causal_floor_ns_) &&
            (hdr_ns > release_watch_post_floor_ns_) &&
            (rx_now >= release_watch_post_t0_);
          if (!post_causal_valid) {
            if (release_watch_hits_ > 0) {
              release_watch_hits_ = 0;
              release_watch_verified_ = false;
            }
          } else if (max_abs_diff(arm_q_, release_watch_target_q_) > 0.14) {
            release_watch_hits_ = 0;
            release_watch_verified_ = false;
          } else if (release_watch_hits_ == 0) {
            release_watch_hits_ = 1;
            release_watch_verified_ = false;
            release_watch_min_q_ = arm_q_;
            release_watch_max_q_ = arm_q_;
            release_watch_anchor_stamp_ns_ = hdr_ns;
            release_watch_anchor_rx_ = rx_now;
            release_watch_prev_stamp_ns_ = hdr_ns;
            release_watch_prev_rx_ = rx_now;
          } else {
            const double rx_gap_s = std::chrono::duration<double>(rx_now - release_watch_prev_rx_).count();
            const bool gap_too_wide = (hdr_ns - release_watch_prev_stamp_ns_ > 150000000LL) || (rx_gap_s > 0.15);
            std::array<double, 4> next_min = release_watch_min_q_;
            std::array<double, 4> next_max = release_watch_max_q_;
            double p2p = 0.0;
            for (size_t k = 0; k < 4; ++k) {
              next_min[k] = std::min(next_min[k], arm_q_[k]);
              next_max[k] = std::max(next_max[k], arm_q_[k]);
              p2p = std::max(p2p, next_max[k] - next_min[k]);
            }
            if (gap_too_wide || p2p > 0.04) {
              release_watch_hits_ = 1;
              release_watch_verified_ = false;
              release_watch_min_q_ = arm_q_;
              release_watch_max_q_ = arm_q_;
              release_watch_anchor_stamp_ns_ = hdr_ns;
              release_watch_anchor_rx_ = rx_now;
              release_watch_prev_stamp_ns_ = hdr_ns;
              release_watch_prev_rx_ = rx_now;
            } else {
              release_watch_min_q_ = next_min;
              release_watch_max_q_ = next_max;
              release_watch_prev_stamp_ns_ = hdr_ns;
              release_watch_prev_rx_ = rx_now;
              ++release_watch_hits_;
              const double rx_span_s = std::chrono::duration<double>(rx_now - release_watch_anchor_rx_).count();
              if (release_watch_hits_ >= 3 &&
                hdr_ns >= release_watch_anchor_stamp_ns_ + 80000000LL &&
                rx_span_s >= 0.06)
              {
                release_watch_verified_ = true;
              }
            }
          }
        }
      });

    // /rgbd/frame: subscribed only in the mission's own bin path (set_rgbd): every PC subscriber is one more
    // copy over Wi-Fi, and trash_search_node / gpt_action already need it.

    // /mission/hold heartbeat for cmd_vel_hold_node (navigation.launch.xml): true after /mission/abort until the
    // next /mission/start; when this node dies the gate times out and zeroes Nav2 commands
    hold_pub_ = create_publisher<std_msgs::msg::Bool>("/mission/hold", 10);
    hold_timer_ = create_wall_timer(std::chrono::seconds(1), [this]() {publish_hold();});
    trail_timer_ = create_wall_timer(100ms, [this]() {record_trail(); check_carry();});
    // registered bins -> costmaps (bin_layer, a second TrashMarkLayer): the LiDAR sees only their 16 cm side
    // walls, not the 25 mm front lip, so plans ran between the side walls into the bin row
    bin_marks_pub_ = create_publisher<factrio_interfaces::msg::TrashTargets>(
      "/mission/bin_marks", rclcpp::QoS(1).transient_local().reliable());
    bin_marks_timer_ = create_wall_timer(1s, [this]() {publish_bin_marks();});
    forget_pub_ = create_publisher<geometry_msgs::msg::PointStamped>("/trash_search_node/forget_area", 10);

    gpt_inst_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/instruction", 10);
    gpt_cancel_pub_ = create_publisher<std_msgs::msg::Empty>("/gpt_action/cancel", 10);
    rear_vlm_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>("/gpt_action/rear_check_frame", 10);
    rear_vlm_sub_ = create_subscription<std_msgs::msg::String>(
      "/gpt_action/rear_check", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        try {
          const auto j = nlohmann::json::parse(msg->data);
          if (j.is_object() && j.contains("id") && j["id"].is_string()) {
            std::lock_guard<std::mutex> lock(gpt_mutex_);
            rear_vlm_by_id_[j["id"].get<std::string>()] = msg->data;
            while (rear_vlm_by_id_.size() > 16) {rear_vlm_by_id_.erase(rear_vlm_by_id_.begin());}
          }
        } catch (const std::exception &) {}
      });
    grasp_check_sub_ = create_subscription<std_msgs::msg::String>(
      "/gpt_action/grasp_check", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        int64_t req_id = -1;
        try {
          const auto j = nlohmann::json::parse(msg->data);
          if (j.is_object() && j.contains("req_id") && j["req_id"].is_number_integer()) {
            req_id = j["req_id"].get<int64_t>();
          }
        } catch (const std::exception &) {}
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        if (req_id >= 0) {
          grasp_check_by_id_[req_id] = msg->data;
          while (grasp_check_by_id_.size() > 16) {
            grasp_check_by_id_.erase(grasp_check_by_id_.begin());
          }
        } else {
          grasp_check_raw_ = msg->data;
          grasp_check_rx_ = std::chrono::steady_clock::now();
        }
      });
    // results carry the request id the mission sent: a late result of a cancelled / timed-out request (same
    // instruction text, e.g. every pick) must not answer the next one
    pose_req_pub_ = create_publisher<std_msgs::msg::String>("/target_pose/request", 10);
    pose_res_sub_ = create_subscription<std_msgs::msg::String>(
      "/target_pose/result", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(pose_mutex_);
        pose_results_.push_back(msg->data);
      });
    gpt_result_sub_ = create_subscription<std_msgs::msg::String>(
      "/gpt_action/result", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        int64_t id = -1;
        try {
          id = nlohmann::json::parse(msg->data).value("id", int64_t{-1});
        } catch (const std::exception &) {}
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        if (id >= 0 && id == gpt_expect_id_) {
          gpt_result_ = msg->data;
          gpt_result_rx_ = std::chrono::steady_clock::now();
        } else {
          gpt_other_result_ = true;   // an older request finished: gpt_action is free again
          RCLCPP_WARN(get_logger(), "[GPT 결과 무시] 요청 번호 불일치 | 수신=%ld, 대기=%ld | 내용=%.80s",
            static_cast<long>(id), static_cast<long>(gpt_expect_id_), msg->data.c_str());
        }
      });

    RCLCPP_INFO(
      get_logger(), "[준비 완료] 미션 노드 | 모드=%s | 처리 목표=%d종 | 재시도=%d회 | 시작 위치 복귀=%s",
      (run_mode_ == "practice" ? "연습" : run_mode_ == "full_eval" ? "전체 평가" : run_mode_.c_str()),
      target_trash_count_, max_retries_, return_to_start_always_ ? "예" : "아니오");
  }

  ~MissionNode() override
  {
    abort_ = true;
    target_gaze_run_ = false;
    if (target_gaze_thread_.joinable()) {target_gaze_thread_.join();}
    drive_scan_run_ = false;
    if (drive_scan_thread_.joinable()) {drive_scan_thread_.join();}
    if (worker_.joinable()) {worker_.join();}
  }

private:
  void publish_hold()
  {
    std_msgs::msg::Bool m;
    m.data = abort_.load() || uncertain_low_release_latched_.load();
    hold_pub_->publish(m);
  }

  void on_battery(const control_msgs::msg::Float64Values::ConstSharedPtr & msg)
  {
    if (msg->values.empty() || !std::isfinite(msg->values[0]) || msg->values[0] < 5.0) {return;}   // 0 = not read yet
    const double t = now().seconds();
    double median = 0.0;
    {
      std::lock_guard<std::mutex> lk(battery_mutex_);
      battery_v_.emplace_back(t, msg->values[0]);
      while (!battery_v_.empty() && battery_v_.front().first < t - 4.0) {battery_v_.pop_front();}
      std::vector<double> v;
      for (const auto & e : battery_v_) {v.push_back(e.second);}
      std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
      median = v[v.size() / 2];
      battery_median_v_ = median;
      battery_t_ = t;
    }
    if (!busy_.load() || !battery_armed_.load() || abort_.load()) {return;}
    if (battery_warn_v_ > 0.0 && median < battery_warn_v_ && !battery_warned_) {
      battery_warned_ = true;
      emit_event("WARN", "battery low: " + fmt_v(median) + " (warn " + fmt_v(battery_warn_v_) + ", stop " +
        fmt_v(battery_stop_v_) + ")");
    }
    if (battery_stop_v_ > 0.0 && median < battery_stop_v_ && battery_v_.size() >= 4) {
      abort_ = true;
      publish_hold();
      stop_vla();
      stop_base();
      emit_event("HOLD_STOP", "battery " + fmt_v(median) + " < " + fmt_v(battery_stop_v_) +
        " (4 s median): run stopped before the arm servos drop out" + (carrying_ ? " (item still held)" : ""));
    }
  }

  static std::string fmt_v(double v)
  {
    char b[16];
    std::snprintf(b, sizeof(b), "%.2f V", v);
    return b;
  }

  // latest 4 s median battery voltage, < 0 when none within 5 s
  double battery_voltage() const
  {
    std::lock_guard<std::mutex> lk(battery_mutex_);
    return (battery_median_v_ > 0.0 && now().seconds() - battery_t_ < 5.0) ? battery_median_v_ : -1.0;
  }

  void emit_event(const std::string & state, const std::string & detail, double error_mm = -1.0)
  {
    factrio_interfaces::msg::RunEvent ev;
    ev.header.stamp = now();
    ev.header.frame_id = "map";
    ev.run_id = current_run_id_;
    ev.run_mode = run_mode_;
    ev.mission_version = mission_version_;
    ev.state = state;
    ev.detail = detail;
    ev.error_mm = error_mm;
    event_pub_->publish(ev);

    // mission.log keeps the raw "[Run id | mode] STATE: detail" line (tools/run_recalc.py, sim/launch/scenario_suite.sh
    // parse it); the per-item Korean brief and summary.md come from tools/mission_digest.py over this log.
    const char * col = event_colour(state, detail);
    RCLCPP_INFO(
      get_logger(), "[Run %s | %s] %s%s: %s%s", current_run_id_.c_str(), run_mode_.c_str(), col, state.c_str(),
      detail.c_str(), *col ? "\033[0m" : "");
  }

  static const char * event_colour(const std::string & state, const std::string & detail)
  {
    static constexpr const char * kRed = "\033[1;91m", * kBlue = "\033[1;96m", * kGreen = "\033[1;92m";
    auto has = [&detail](const char * w) {return detail.find(w) != std::string::npos;};
    if (state == "FAIL") {return kRed;}
    if (state == "SUCCESS" || has("grasp_confirmed") || has("camera_confirmed") || has("-> picked") ||
      has("-> placed") || has("arrived at") || has("approach ok") || has("in the bay (ok") || has("completed_items") ||
      has("parked at"))
    {
      return kBlue;
    }
    if (has("found") || has("first seen") || has("still there") || has("targets after") || has("bin survey complete") ||
      has(" confirmed at slot") || has("read head-on"))
    {
      return kGreen;
    }
    return "";
  }

  void stop_vla()
  {
    std_msgs::msg::String s;
    s.data = "stop";
    vla_stop_pub_->publish(s);
  }

  void stop_base()
  {
    if (dry_run_) {return;}
    geometry_msgs::msg::TwistStamped z;
    z.header.stamp = now();
    z.header.frame_id = "base_link";
    cmd_vel_pub_->publish(z);
  }

  void move_arm_and_gripper(
    const std::array<double, 4> & q, double grip_m, double duration_s)
  {
    if (dry_run_) {return;}
    if (uncertain_low_release_latched_.load() ||
      (arm_motion_inhibited_until_fjt_clear_.load() && !ensure_no_unresolved_arm_fjt(1.0)))
    {
      RCLCPP_WARN(get_logger(), "팔·그리퍼 동작 차단 | 놓기 상태 또는 이전 동작 미확인");
      return;
    }
    // Wait for any in-flight JTC spline to settle first: sending a new rest-to-rest quintic spline while the arm is
    // mid-swing (e.g. -378 deg/s near the goal) forces the polynomial to overshoot by 85 deg at >600 deg/s
    // (back-to-back stow_arm_home whipped joint1 -720 deg/s, joint4 -624 deg/s).
    wait_arm_still(1.8, 0.12, 0.004);
    const double arm_diff = max_abs_diff(arm_q(), q);
    // "already there" uses move_arm_wait's reach tolerance: on the real arm gravity sag keeps the measured joints
    // 0.025-0.045 rad off the command, so a 0.025 test re-sent the same pose as a 1.8 s trajectory before every
    // pick (2.2 s between the look re-check and the gpt_action request)
    const double at_tol = get_parameter("use_sim_time").as_bool() ? 0.025 : 0.045;
    bool grip_already = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      grip_already = gripper_seen_ && grip_m > gripper_close_m_ + 0.003 &&
        std::abs(gripper_pos_m_ - grip_m) < 0.002;
    }
    if (arm_diff < at_tol && grip_already) {
      return;
    }
    // Scale duration by actual angular travel: empty-handed moves run briskly (~1.75 rad/s avg), while loaded carry
    // moves (`holding_cmd`) keep gentle ~0.85 rad/s avg (< 92 deg/s quintic peak) so held items never drop!
    const bool holding_cmd = (grip_m <= gripper_close_m_ + 0.002) && (carrying_ || is_physically_holding());
    const double min_move_dur = holding_cmd ? (arm_diff / 0.85 + 0.55) : (arm_diff / 1.75 + 0.26);
    const double eff_dur_s = arm_diff < at_tol ? std::max(0.45, duration_s * 0.5) :
      std::clamp(std::max(duration_s, min_move_dur), holding_cmd ? 0.65 : 0.45, 4.5);
    const auto dur = rclcpp::Duration::from_seconds(eff_dur_s);

    if (arm_diff >= at_tol) {
      trajectory_msgs::msg::JointTrajectory arm_t;
      arm_t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions = {q[0], q[1], q[2], q[3]};
      // zero end velocity/acceleration -> JTC quintic rest-to-rest spline (safe now that initial velocity is ~0)
      pt.velocities = {0.0, 0.0, 0.0, 0.0};
      pt.accelerations = {0.0, 0.0, 0.0, 0.0};
      pt.time_from_start = dur;
      arm_t.points.push_back(pt);
      std::lock_guard<std::mutex> fjt_lk(arm_fjt_owner_mutex_);
      if (uncertain_low_release_latched_.load() || active_arm_fjt_ != nullptr ||
        arm_motion_inhibited_until_fjt_clear_.load())
      {
        RCLCPP_WARN(get_logger(), "팔 동작 전송 차단 | 이전 동작이 진행 중이거나 미완료");
        return;
      }
      arm_pub_->publish(arm_t);
    }

    if (!grip_already) {
      trajectory_msgs::msg::JointTrajectory grip_t;
      grip_t.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gpt;
      gpt.positions = {grip_m};
      // CRITICAL: when commanding close (`grip_m <= gripper_close_m_ + 0.002`) while already holding an item, NEVER
      // use `dur` (e.g. 2.4 s): JTC interpolates a new spline starting from current measured contact width (`+7.6 mm`),
      // dropping PD squeeze torque to ZERO right as joint1 swings 90 deg and flinging the item out!
      const double grip_dur_s = (grip_m <= gripper_close_m_ + 0.002 && is_physically_holding()) ? 0.08 :
        std::min(eff_dur_s, 0.85);
      gpt.time_from_start = rclcpp::Duration::from_seconds(grip_dur_s);
      grip_t.points.push_back(gpt);
      gripper_pub_->publish(grip_t);
    }

    if (arm_diff >= at_tol) {
      sleep_ros(eff_dur_s + 0.15);
      wait_arm_still(1.2, 0.10, 0.004);
    } else {
      wait_gripper_reached(grip_m, eff_dur_s + 0.15);   // gripper only: done when the fingers get there
    }
  }

  void drive_base_open_loop(double vx_mps, double wz_rps, double duration_s)
  {
    if (dry_run_ || duration_s <= 0.0) {return;}
    const auto timer = ros_timer();
    while (!timer.expired(duration_s) && !abort_) {
      geometry_msgs::msg::TwistStamped tw;
      tw.header.stamp = now();
      tw.header.frame_id = "base_link";
      tw.twist.linear.x = vx_mps;
      tw.twist.angular.z = wz_rps;
      cmd_vel_pub_->publish(tw);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
  }

  // High lifted carry posture ("들기 자세"): TCP=(+56 mm, z=377 mm), j3 z=266 mm, j4 z=340 mm, pitch=-17 deg.
  // Keeps all links and even a 170 mm vertical bottle >= 115 mm ABOVE the z=132 mm (142 mm footprint) 2D LiDAR plane
  // (0 deg LiDAR shadow!) AND +76 deg above the Front Pi Camera FoV (0% camera occlusion!).
  static constexpr std::array<double, 4> kCarryPose{0.0, -0.90, 0.25, 0.35};
  // VLA start postures from the v6 synth data (learning/synth/generate_curobo_dataset.py place start poses): bin place
  // starts tucked over the chassis (j2 -1.96..-1.68, j3 1.26..1.48, j4 0.42..0.68, middle here), floor set-down from
  // the post-lift look-carry template. From kCarryPose the model jumped joint2 by 0.6-1.9 rad per step and the
  // adapter refused every step.
  static constexpr std::array<double, 4> kVlaBinPlaceStart{0.0, -1.82, 1.37, 0.55};
  static constexpr std::array<double, 4> kVlaFloorPlaceStart{0.0, -0.76, 0.60, 0.72};

  void stow_arm_home(bool keep_gripper_closed = false)
  {
    double grip = gripper_open_m_;
    const auto q_now = arm_q();
    auto fast_dur = [](const std::array<double, 4> & a, const std::array<double, 4> & b, double min_s) {
        return std::clamp(max_abs_diff(a, b) / 2.0 + 0.22, min_s, 1.25);
      };
    if (keep_gripper_closed) {
      // keep commanding the close target: when lifting from a large side turret angle (|joint1| > 26 deg), tuck the arm
      // inward near the shoulder axis first (r=56 mm) BEFORE rotating joint1 -> 0 so centrifugal force is minimal!
      grip = gripper_close_m_;
      std::array<double, 4> q_cur = q_now;
      if (std::abs(q_now[0]) > 0.45) {
        const std::array<double, 4> q_tuck{q_now[0], kCarryPose[1], kCarryPose[2], kCarryPose[3]};
        move_arm_and_gripper(q_tuck, grip, fast_dur(q_cur, q_tuck, 0.50));
        q_cur = q_tuck;
      }
      move_arm_and_gripper(kCarryPose, grip, fast_dur(q_cur, kCarryPose, 0.55));
      return;
    }
    const std::array<double, 4> q_home{0.0, -1.0, 0.3, 0.7};
    move_arm_and_gripper(q_home, grip, fast_dur(q_now, q_home, 0.45));
  }

  bool recover_for_retry(
    int retry_idx,
    const std::array<double, 4> & look_q = {0.0169, -0.9173, 0.5952, 0.9403})
  {
    const bool nose_on = std::abs(look_q[0]) < 0.40;
    const auto gs = read_grip_snapshot();
    if (!dry_run_ && (!gs.seen || !gs.fresh)) {
      emit_event(
        "VLA_ACT",
        "retry_recovery #" + std::to_string(retry_idx) +
        " blocked: gripper /joint_states missing or stale (" + format_grip_position(gs) +
        ") -> keeping grip, 0 open commands sent");
      return false;
    }
    const double empty_floor_m = std::min(holding_threshold_m_, gripper_close_m_ + 0.0015);
    const bool mid_band_closed = !dry_run_ &&
      gs.pos_m > empty_floor_m && gs.pos_m < (gripper_open_m_ - 0.0015);
    emit_event(
      "VLA_ACT",
      "retry_recovery #" + std::to_string(retry_idx) +
      (mid_band_closed ? ": gentle low release first, then look pose" : ": opening gripper, look pose") +
      (nose_on && retreat_distance_m_ > 0.005 ? ", backing up " + std::to_string(retreat_distance_m_) + " m" : ""));
    if (mid_band_closed) {
      const bool released = gentle_release_and_stow(look_q[0]);
      if (!released || abort_) {
        emit_event(
          "VLA_ACT",
          "retry_recovery #" + std::to_string(retry_idx) +
          " blocked: low release descent unverified -> keeping grip, 0 open commands sent");
        return false;
      }
    }
    // 1. Open gripper & lift arm to calibrated look posture at the target's turret angle `look_q[0]`
    move_arm_and_gripper(
      {look_q[0], -0.9173, 0.5952, 0.9403}, gripper_open_m_, 1.8);
    // 2. Reverse slightly only on nose-on approaches so sideways targets stay centered in the turret FoV
    if (nose_on && retreat_distance_m_ > 0.005 && retreat_speed_mps_ > 0.01) {
      drive_base_open_loop(-std::abs(retreat_speed_mps_), 0.0, retreat_distance_m_ / retreat_speed_mps_);
    }
    return !abort_;
  }

  struct GripSnapshot
  {
    bool seen{false};
    bool fresh{false};
    double age_s{1e9};
    double pos_m{0.0};
    double effective_threshold_m{-0.0063};
    bool in_holding_band{false};
    bool has_current{false};   // gripper Present Current from /joint_states effort within active window
    int current_window_samples{0};
    double current_a{0.0};
    bool current_low{false};   // has_current and |current| < grasp_current_min_a (> 0): no squeeze on an item
  };

  bool has_fresh_current_unlocked(double * min_current_out = nullptr, int * count_out = nullptr) const
  {
    if (!gripper_current_ok_ || gripper_current_hist_.empty()) {return false;}
    const auto since = std::chrono::steady_clock::now() -
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(grasp_current_window_s_));
    double lo = 1e9;
    int cnt = 0;
    for (const auto & [t, a] : gripper_current_hist_) {
      if (t >= since) {
        lo = std::min(lo, a);
        ++cnt;
      }
    }
    if (cnt <= 0) {return false;}
    if (min_current_out) {*min_current_out = lo;}
    if (count_out) {*count_out = cnt;}
    return true;
  }

  GripSnapshot read_grip_snapshot()
  {
    GripSnapshot s;
    s.effective_threshold_m = holding_threshold_m_;
    const double upper_m = gripper_open_m_ - 0.0015;
    if (dry_run_) {
      s.seen = true;
      s.fresh = true;
      s.age_s = 0.0;
      s.pos_m = 0.5 * (holding_threshold_m_ + upper_m);
      s.in_holding_band = true;
      return s;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    s.seen = gripper_seen_;
    s.pos_m = gripper_pos_m_;
    // Only trust current samples strictly inside the active grasp_current_window_s_ (never stale historical current).
    s.has_current = has_fresh_current_unlocked(&s.current_a, &s.current_window_samples);
    s.current_low = s.has_current && grasp_current_min_a_ > 0.0 && s.current_a < grasp_current_min_a_;
    if (s.seen) {
      s.age_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - gripper_rx_steady_).count();
      s.fresh = (s.age_s <= 1.2);
      if (s.has_current && grasp_current_min_a_ > 0.0) {
        // the current tells empty from held (empty close: <= 0.011 A at -6.9..-8.6 mm); the position only has to
        // stop short of the close target. +1.5 mm dropped a flattened item held at -7.3 mm / 0.213 A (judged
        // empty, the retry opened the jaws)
        s.effective_threshold_m = gripper_close_m_ + grasp_current_close_margin_m_;
        s.in_holding_band = s.fresh && !s.current_low && s.pos_m > s.effective_threshold_m && s.pos_m < upper_m;
      } else {
        s.effective_threshold_m = holding_threshold_m_;
        s.in_holding_band = s.fresh && (s.pos_m > s.effective_threshold_m && s.pos_m < upper_m);
      }
    }
    return s;
  }

  std::string format_grip_snapshot(const GripSnapshot & s) const
  {
    std::string cur;
    if (s.has_current) {
      char cbuf[112];
      std::snprintf(cbuf, sizeof(cbuf), ", current %.3f A (min over %.1f s, n=%d)%s",
        s.current_a, grasp_current_window_s_, s.current_window_samples,
        s.current_low ? " LOW" : (grasp_current_min_a_ > 0.0 ? " ok" : ""));
      cur = cbuf;
    }
    return format_grip_position(s) + cur;
  }

  std::string format_grip_position(const GripSnapshot & s) const
  {
    char buf[144];
    if (!s.seen) {
      std::snprintf(buf, sizeof(buf), "gripper unknown (no /joint_states)");
    } else if (!s.fresh) {
      std::snprintf(buf, sizeof(buf), "gripper %.1f mm STALE (age %.2f s, holding %.1f..%.1f mm)",
        s.pos_m * 1000.0, s.age_s, s.effective_threshold_m * 1000.0, (gripper_open_m_ - 0.0015) * 1000.0);
    } else {
      std::snprintf(buf, sizeof(buf), "gripper %.1f mm (age %.2f s, holding %.1f..%.1f mm)",
        s.pos_m * 1000.0, s.age_s, s.effective_threshold_m * 1000.0, (gripper_open_m_ - 0.0015) * 1000.0);
    }
    return buf;
  }

  // "gripper 9.2 mm (age 0.02 s, holding -6.3..17.7 mm)" from the last /joint_states gripper_left_joint
  std::string gripper_text()
  {
    return format_grip_snapshot(read_grip_snapshot());
  }

  // gripper position at or below which the fingers met nothing. Real gripper with fresh current feedback in the active
  // window: only fully closed; else the position threshold. Caller holds state_mutex_.
  double empty_below_m_unlocked() const
  {
    return has_fresh_current_unlocked() && grasp_current_min_a_ > 0.0 ?
      (gripper_close_m_ + 0.0015) : holding_threshold_m_;
  }

  bool is_physically_holding()
  {
    return read_grip_snapshot().in_holding_band;
  }

  struct ActiveArmFjtOwner
  {
    std::mutex mu;
    std::condition_variable cv;
    bool in_flight{false};
    bool cancel_on_accept{false};
    bool terminal_seen{false};
    rclcpp_action::ResultCode result_code{rclcpp_action::ResultCode::UNKNOWN};
    int32_t error_code{-999};
    rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr gh;
    int64_t max_fb_stamp_ns{0};
    std::array<double, 4> last_actual{};
    unsigned seen_mask{0};
    uint64_t fb_count{0};
  };

  struct ArmPoseSample
  {
    int64_t stamp_ns{0};
    std::chrono::steady_clock::time_point rx_steady{};
    std::array<double, 4> q{};
  };

  bool verify_fresh_arm_pose(
    const std::array<double, 4> & q_target,
    double pos_tol_rad,
    std::chrono::steady_clock::time_point min_rx_steady,
    double max_age_s = 0.35,
    int64_t min_stamp_ns = 0)
  {
    if (dry_run_) {return true;}
    const bool sim_clock = get_parameter("use_sim_time").as_bool();
    const auto now_st = std::chrono::steady_clock::now();
    const int64_t now_ros_ns = now().nanoseconds();
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (size_t k = 0; k < 4; ++k) {
      if (arm_seq_[k] == 0 || !std::isfinite(arm_q_[k])) {return false;}
      if (arm_rx_steady_[k] < min_rx_steady) {return false;}
      if (std::chrono::duration<double>(now_st - arm_rx_steady_[k]).count() > max_age_s) {return false;}
      if (arm_stamp_ns_[k] <= 0) {return false;}
      if (sim_clock) {
        if (arm_stamp_ns_[k] <= min_stamp_ns) {return false;}
        const double src_age_s = (now_ros_ns - arm_stamp_ns_[k]) * 1e-9;
        if (src_age_s < -0.05 || src_age_s > max_age_s + 0.05) {return false;}
      }
      if (std::abs(arm_q_[k] - q_target[k]) > pos_tol_rad) {return false;}
    }
    return true;
  }

  bool wait_arm_pose_sample_at_or_after(int64_t target_stamp_ns, double max_wait_s = 0.090)
  {
    if (dry_run_) {return true;}
    const auto t0 = std::chrono::steady_clock::now();
    while (!abort_) {
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!arm_pose_hist_.empty() && arm_pose_hist_.back().stamp_ns >= target_stamp_ns) {
          return true;
        }
      }
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_wait_s) {
        return false;
      }
      std::this_thread::sleep_for(10ms);
    }
    return false;
  }

  bool verify_arm_pose_at_stamp(
    const std::array<double, 4> & q_target,
    double pos_tol_rad,
    int64_t exposure_stamp_ns,
    double max_bracket_s = 0.22)
  {
    if (dry_run_) {return true;}
    if (exposure_stamp_ns <= 0) {return false;}
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (arm_pose_hist_.empty()) {return false;}
    const ArmPoseSample * exact = nullptr;
    const ArmPoseSample * before = nullptr;
    const ArmPoseSample * after = nullptr;
    for (const auto & s : arm_pose_hist_) {
      if (s.stamp_ns == exposure_stamp_ns) {
        exact = &s;
      }
      if (s.stamp_ns < exposure_stamp_ns) {
        before = &s;
      }
      if (s.stamp_ns > exposure_stamp_ns && after == nullptr) {
        after = &s;
      }
    }
    if (exact != nullptr) {
      return max_abs_diff(exact->q, q_target) <= pos_tol_rad;
    }
    if (before == nullptr || after == nullptr) {
      return false;
    }
    const double dt_before_s = (exposure_stamp_ns - before->stamp_ns) * 1e-9;
    const double dt_after_s = (after->stamp_ns - exposure_stamp_ns) * 1e-9;
    const double span_s = (after->stamp_ns - before->stamp_ns) * 1e-9;
    if (dt_before_s < 0.0 || dt_after_s < 0.0 ||
      dt_before_s > max_bracket_s || dt_after_s > max_bracket_s || span_s > max_bracket_s)
    {
      return false;
    }
    return (max_abs_diff(before->q, q_target) <= pos_tol_rad) &&
           (max_abs_diff(after->q, q_target) <= pos_tol_rad);
  }

  bool wait_fresh_arm_still(double timeout_s, double still_s, double p2p_tol_rad, int64_t min_stamp_ns = 0)
  {
    if (dry_run_) {return true;}
    const bool sim_clock = get_parameter("use_sim_time").as_bool();
    const auto min_rx0 = std::chrono::steady_clock::now();
    const int64_t floor_ns = std::max<int64_t>(min_stamp_ns, now().nanoseconds() - 10000000LL);
    std::array<uint64_t, 4> seq_anchor{0, 0, 0, 0};
    std::array<int64_t, 4> stamp_anchor{0, 0, 0, 0};
    std::array<double, 4> q_min{}, q_max{};
    bool anchored = false;
    double anchor_elapsed = 0.0;
    const auto timer = ros_timer();
    while (!abort_ && !timer.expired(timeout_s)) {
      std::this_thread::sleep_for(25ms);
      const auto now_st = std::chrono::steady_clock::now();
      const int64_t now_ros_ns = now().nanoseconds();
      std::lock_guard<std::mutex> lock(state_mutex_);
      bool all_fresh = true;
      for (size_t k = 0; k < 4; ++k) {
        const double src_age_s = (now_ros_ns - arm_stamp_ns_[k]) * 1e-9;
        const bool cross_clock_bad = sim_clock &&
          (arm_stamp_ns_[k] <= floor_ns || src_age_s < -0.05 || src_age_s > 0.40);
        if (arm_seq_[k] == 0 || !std::isfinite(arm_q_[k]) || arm_rx_steady_[k] < min_rx0 ||
          arm_stamp_ns_[k] <= 0 || cross_clock_bad ||
          std::chrono::duration<double>(now_st - arm_rx_steady_[k]).count() > 0.35)
        {
          all_fresh = false;
          break;
        }
      }
      if (!all_fresh) {
        anchored = false;
        continue;
      }
      if (!anchored) {
        q_min = arm_q_;
        q_max = arm_q_;
        seq_anchor = arm_seq_;
        stamp_anchor = arm_stamp_ns_;
        anchor_elapsed = timer.elapsed();
        anchored = true;
        continue;
      }
      double p2p = 0.0;
      bool all_advanced = true;
      for (size_t k = 0; k < 4; ++k) {
        q_min[k] = std::min(q_min[k], arm_q_[k]);
        q_max[k] = std::max(q_max[k], arm_q_[k]);
        p2p = std::max(p2p, q_max[k] - q_min[k]);
        if (arm_seq_[k] <= seq_anchor[k] || arm_stamp_ns_[k] <= stamp_anchor[k]) {all_advanced = false;}
      }
      if (p2p > p2p_tol_rad) {
        q_min = arm_q_;
        q_max = arm_q_;
        seq_anchor = arm_seq_;
        stamp_anchor = arm_stamp_ns_;
        anchor_elapsed = timer.elapsed();
        continue;
      }
      if (all_advanced && (timer.elapsed() - anchor_elapsed) >= still_s) {
        return true;
      }
    }
    return false;
  }

  bool wait_fresh_arm_pose_and_still(
    const std::array<double, 4> & q_target,
    double pos_tol_rad,
    std::chrono::steady_clock::time_point min_rx_steady,
    double timeout_s,
    double still_s = 0.12,
    int64_t min_stamp_ns = 0)
  {
    if (dry_run_) {return true;}
    const auto timer = ros_timer();
    while (!abort_ && !timer.expired(timeout_s)) {
      if (verify_fresh_arm_pose(q_target, pos_tol_rad, min_rx_steady, 0.35, min_stamp_ns)) {
        const double rem_s = std::max(still_s + 0.25, timeout_s - timer.elapsed());
        if (wait_fresh_arm_still(rem_s, still_s, 0.010, min_stamp_ns) &&
          verify_fresh_arm_pose(q_target, pos_tol_rad, min_rx_steady, 0.35, min_stamp_ns))
        {
          return true;
        }
      }
      std::this_thread::sleep_for(25ms);
    }
    return false;
  }

  void set_arm_fjt_inhibited_for_owner(const std::shared_ptr<ActiveArmFjtOwner> & owner)
  {
    std::lock_guard<std::mutex> lk(arm_fjt_owner_mutex_);
    if (active_arm_fjt_ == owner && owner != nullptr) {
      arm_motion_inhibited_until_fjt_clear_.store(true);
    }
  }

  void retire_arm_fjt_owner(const std::shared_ptr<ActiveArmFjtOwner> & owner)
  {
    std::lock_guard<std::mutex> lk(arm_fjt_owner_mutex_);
    if (active_arm_fjt_ == owner && owner != nullptr) {
      active_arm_fjt_.reset();
      arm_motion_inhibited_until_fjt_clear_.store(false);
    }
  }

  bool ensure_no_unresolved_arm_fjt(double wait_s = 2.0)
  {
    std::shared_ptr<ActiveArmFjtOwner> owner;
    {
      std::lock_guard<std::mutex> lk(arm_fjt_owner_mutex_);
      owner = active_arm_fjt_;
      if (!owner) {
        // Never clear `arm_motion_inhibited_until_fjt_clear_` without retiring a matching owner!
        return !arm_motion_inhibited_until_fjt_clear_.load();
      }
    }
    rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr gh_to_cancel;
    bool already_terminal = false;
    {
      std::lock_guard<std::mutex> lk(owner->mu);
      owner->cancel_on_accept = true;
      already_terminal = owner->terminal_seen;
      gh_to_cancel = owner->gh;
    }
    if (!already_terminal && gh_to_cancel) {
      arm_fjt_client_->async_cancel_goal(gh_to_cancel);
    }
    if (!already_terminal && wait_s > 0.0) {
      std::unique_lock<std::mutex> lk(owner->mu);
      owner->cv.wait_for(lk, std::chrono::duration<double>(wait_s), [&owner]() {return owner->terminal_seen;});
      already_terminal = owner->terminal_seen;
    }
    if (!already_terminal) {
      set_arm_fjt_inhibited_for_owner(owner);
      return false;
    }
    if (!wait_fresh_arm_still(1.2, 0.12, 0.010)) {
      set_arm_fjt_inhibited_for_owner(owner);
      return false;
    }
    {
      std::lock_guard<std::mutex> lk(arm_fjt_owner_mutex_);
      if (active_arm_fjt_ == owner) {
        active_arm_fjt_.reset();
        arm_motion_inhibited_until_fjt_clear_.store(false);
        return true;
      }
      // Owner changed concurrently: leave flag untouched and succeed only if no owner/inhibition remains active.
      return (active_arm_fjt_ == nullptr) && !arm_motion_inhibited_until_fjt_clear_.load();
    }
  }

  // Executes an arm trajectory via `/arm_controller/follow_joint_trajectory` with persistent goal ownership,
  // automatic late-acceptance handle cancellation, terminal result confirmation, and 3-sample causal post-arrival
  // `/joint_states` verification.
  bool execute_verified_arm_fjt(
    const std::string & ctx,
    const std::array<double, 4> & target_q,
    double min_dur_s,
    double pos_tol_rad,
    int64_t & causal_sensor_floor_ns_out,
    bool allow_while_low_release_latched = false)
  {
    causal_sensor_floor_ns_out = 0;
    if (dry_run_) {return true;}
    if (abort_ || (uncertain_low_release_latched_.load() && !allow_while_low_release_latched)) {return false;}
    if (!ensure_no_unresolved_arm_fjt(2.5)) {
      emit_event("WARN", ctx + ": unresolved prior FollowJointTrajectory goal still active -> arm motion inhibited");
      return false;
    }
    if (!arm_fjt_client_->wait_for_action_server(2s)) {
      emit_event("WARN", ctx + ": /arm_controller/follow_joint_trajectory unavailable");
      return false;
    }
    if (abort_) {return false;}

    const double est_diff = max_abs_diff(arm_q(), target_q);
    const double eff_dur_s = std::clamp(std::max(min_dur_s, est_diff / 0.85 + 0.55), min_dur_s, 4.5);

    FollowJointTrajectory::Goal fjt_goal;
    fjt_goal.trajectory.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {target_q[0], target_q[1], target_q[2], target_q[3]};
    pt.velocities = {0.0, 0.0, 0.0, 0.0};
    pt.accelerations = {0.0, 0.0, 0.0, 0.0};
    pt.time_from_start = rclcpp::Duration::from_seconds(eff_dur_s);
    fjt_goal.trajectory.points.push_back(pt);
    fjt_goal.goal_time_tolerance = rclcpp::Duration::from_seconds(1.5);
    for (size_t k = 0; k < 4; ++k) {
      control_msgs::msg::JointTolerance tol;
      tol.name = "joint" + std::to_string(k + 1);
      tol.position = pos_tol_rad;
      tol.velocity = 0.25;
      fjt_goal.goal_tolerance.push_back(tol);
    }

    auto owner = std::make_shared<ActiveArmFjtOwner>();
    owner->in_flight = true;
    {
      std::lock_guard<std::mutex> lk(arm_fjt_owner_mutex_);
      if (active_arm_fjt_ != nullptr || arm_motion_inhibited_until_fjt_clear_.load()) {
        emit_event("WARN", ctx + ": concurrent FollowJointTrajectory owner active -> arm motion inhibited");
        return false;
      }
      active_arm_fjt_ = owner;
      arm_motion_inhibited_until_fjt_clear_.store(true);
    }

    rclcpp_action::Client<FollowJointTrajectory>::SendGoalOptions send_opts;
    send_opts.goal_response_callback =
      [this, owner](rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr gh)
      {
        bool should_cancel_now = false;
        {
          std::lock_guard<std::mutex> lk(owner->mu);
          if (!gh) {
            owner->in_flight = false;
            owner->terminal_seen = true;
          } else {
            owner->gh = gh;
            should_cancel_now = owner->cancel_on_accept;
          }
        }
        owner->cv.notify_all();
        if (should_cancel_now && gh) {
          arm_fjt_client_->async_cancel_goal(gh);
        }
      };
    send_opts.feedback_callback =
      [owner](
      rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr,
      const std::shared_ptr<const FollowJointTrajectory::Feedback> fb)
      {
        if (!fb) {return;}
        const int64_t fb_ns = static_cast<int64_t>(fb->header.stamp.sec) * 1000000000LL +
          static_cast<int64_t>(fb->header.stamp.nanosec);
        std::array<double, 4> q_fb{};
        unsigned mask = 0;
        for (size_t i = 0; i < fb->joint_names.size() && i < fb->actual.positions.size(); ++i) {
          const double p = fb->actual.positions[i];
          if (!std::isfinite(p)) {continue;}
          for (size_t k = 0; k < 4; ++k) {
            if (fb->joint_names[i] == "joint" + std::to_string(k + 1)) {
              q_fb[k] = p;
              mask |= (1u << k);
            }
          }
        }
        std::lock_guard<std::mutex> lk(owner->mu);
        if (fb_ns > owner->max_fb_stamp_ns) {owner->max_fb_stamp_ns = fb_ns;}
        if ((mask & 0x0Fu) == 0x0Fu) {
          owner->last_actual = q_fb;
          owner->seen_mask = mask;
        }
        ++owner->fb_count;
      };
    send_opts.result_callback =
      [owner](const rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::WrappedResult & res)
      {
        {
          std::lock_guard<std::mutex> lk(owner->mu);
          owner->result_code = res.code;
          owner->error_code = res.result ? res.result->error_code : -999;
          owner->in_flight = false;
          owner->terminal_seen = true;
        }
        owner->cv.notify_all();
      };

    const auto post_send_t0 = std::chrono::steady_clock::now();
    const int64_t post_send_ros_ns = now().nanoseconds();
    (void)arm_fjt_client_->async_send_goal(fjt_goal, send_opts);

    auto cancel_and_finalize = [&](const std::string & reason_prefix) -> bool {
        rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr gh_now;
        bool term_ok = false;
        {
          std::lock_guard<std::mutex> lk(owner->mu);
          owner->cancel_on_accept = true;
          gh_now = owner->gh;
          term_ok = owner->terminal_seen;
        }
        if (!term_ok && gh_now) {
          arm_fjt_client_->async_cancel_goal(gh_now);
        }
        if (!term_ok) {
          std::unique_lock<std::mutex> lk(owner->mu);
          owner->cv.wait_for(lk, 2500ms, [&owner]() {return owner->terminal_seen;});
          term_ok = owner->terminal_seen;
        }
        const bool still_ok = term_ok && wait_fresh_arm_still(1.2, 0.12, 0.010, post_send_ros_ns);
        if (term_ok && still_ok) {
          retire_arm_fjt_owner(owner);
          if (!abort_) {
            emit_event("WARN", ctx + ": " + reason_prefix + " (cancelled; terminal result and stillness confirmed)");
          }
        } else {
          set_arm_fjt_inhibited_for_owner(owner);
          emit_event(
            "WARN",
            ctx + ": " + reason_prefix +
            " (cancellation UNRESOLVED: terminal=" + std::string(term_ok ? "true" : "false") +
            ", still=" + std::string(still_ok ? "true" : "false") + " -> subsequent arm motion inhibited)");
        }
        return false;
      };

    {
      std::unique_lock<std::mutex> lk(owner->mu);
      owner->cv.wait_for(lk, 3000ms, [&owner, this]() {
          return owner->gh != nullptr || owner->terminal_seen || abort_.load();
        });
      if (abort_ || (!owner->gh && !owner->terminal_seen)) {
        lk.unlock();
        return cancel_and_finalize("FollowJointTrajectory goal acceptance timeout/abort");
      }
      if (!owner->gh && owner->terminal_seen) {
        lk.unlock();
        retire_arm_fjt_owner(owner);
        emit_event("WARN", ctx + ": FollowJointTrajectory goal rejected by controller");
        return false;
      }
    }

    const double fjt_budget_s = eff_dur_s + 3.0;
    const auto fjt_timer = ros_timer();
    const auto fjt_wall_t0 = std::chrono::steady_clock::now();
    bool fjt_done = false;
    while (!fjt_timer.expired(fjt_budget_s) &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - fjt_wall_t0).count() <
      (fjt_budget_s * sim_wall_cap_factor_ + 2.0) &&
      !abort_)
    {
      std::unique_lock<std::mutex> lk(owner->mu);
      if (owner->cv.wait_for(lk, 25ms, [&owner]() {return owner->terminal_seen;})) {
        fjt_done = true;
        break;
      }
    }
    if (!fjt_done || abort_) {
      return cancel_and_finalize("FollowJointTrajectory execution timeout/abort");
    }

    rclcpp_action::ResultCode rcode = rclcpp_action::ResultCode::UNKNOWN;
    int32_t ecode = -999;
    int64_t causal_floor_ns = 0;
    bool fb_pose_ok = false;
    {
      std::lock_guard<std::mutex> lk(owner->mu);
      rcode = owner->result_code;
      ecode = owner->error_code;
      causal_floor_ns = owner->max_fb_stamp_ns;
      fb_pose_ok = ((owner->seen_mask & 0x0Fu) == 0x0Fu) &&
        (max_abs_diff(owner->last_actual, target_q) <= pos_tol_rad);
    }
    const int64_t req_stamp_floor = std::max<int64_t>(post_send_ros_ns, causal_floor_ns - 1);
    const bool still_ok = wait_fresh_arm_pose_and_still(
      target_q, pos_tol_rad, post_send_t0, 1.2, 0.10, req_stamp_floor);
    if (!still_ok) {
      set_arm_fjt_inhibited_for_owner(owner);
      emit_event("WARN", ctx + ": terminal result received without fresh stationary 4-joint arrival -> arm motion inhibited");
      return false;
    }
    retire_arm_fjt_owner(owner);
    if (rcode != rclcpp_action::ResultCode::SUCCEEDED || ecode != FollowJointTrajectory::Result::SUCCESSFUL) {
      emit_event("WARN", ctx + ": FollowJointTrajectory did not succeed");
      return false;
    }
    if (causal_floor_ns <= 0 || !fb_pose_ok) {
      emit_event("WARN", ctx + ": missing causal action feedback at target pose");
      return false;
    }
    causal_sensor_floor_ns_out = causal_floor_ns;
    return true;
  }

  // Gripper-only open via `/gripper_controller/follow_joint_trajectory` (unique 128-bit GoalUUID round-trip to
  // ros2_control gripper_controller), establishing controller acknowledgment AND a causal controller-clock timestamp
  // floor before checking `/joint_states` open arrival within 2 mm.
  bool execute_verified_gripper_open(const std::string & ctx, double open_dur_s = 0.60)
  {
    if (dry_run_) {return true;}
    if (abort_) {return false;}
    if (!gripper_fjt_client_->wait_for_action_server(2s)) {
      emit_event("WARN", ctx + ": /gripper_controller/follow_joint_trajectory unavailable -> open unconfirmed");
      return false;
    }
    int64_t pre_send_grip_stamp_ns = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      pre_send_grip_stamp_ns = gripper_stamp_ns_;
    }
    const auto pre_send_steady = std::chrono::steady_clock::now();

    FollowJointTrajectory::Goal g_goal;
    g_goal.trajectory.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint gpt;
    gpt.positions = {gripper_open_m_};
    gpt.velocities = {0.0};
    gpt.accelerations = {0.0};
    gpt.time_from_start = rclcpp::Duration::from_seconds(open_dur_s);
    g_goal.trajectory.points.push_back(gpt);
    g_goal.goal_time_tolerance = rclcpp::Duration::from_seconds(1.2);
    control_msgs::msg::JointTolerance gtol;
    gtol.name = "gripper_left_joint";
    gtol.position = 0.0022;
    gtol.velocity = 0.15;
    g_goal.goal_tolerance.push_back(gtol);

    struct GripFjtState
    {
      std::mutex mu;
      std::condition_variable cv;
      bool cancel_on_accept{false};
      bool terminal_seen{false};
      rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr gh;
      rclcpp_action::ResultCode result_code{rclcpp_action::ResultCode::UNKNOWN};
      int32_t error_code{-999};
      int64_t max_fb_stamp_ns{0};
      double last_pos_m{-1.0};
      bool pos_seen{false};
    };
    auto g_state = std::make_shared<GripFjtState>();
    rclcpp_action::Client<FollowJointTrajectory>::SendGoalOptions g_opts;
    g_opts.goal_response_callback =
      [this, g_state](rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr gh)
      {
        bool cancel_now = false;
        {
          std::lock_guard<std::mutex> lk(g_state->mu);
          if (!gh) {
            g_state->terminal_seen = true;
          } else {
            g_state->gh = gh;
            cancel_now = g_state->cancel_on_accept;
          }
        }
        g_state->cv.notify_all();
        if (cancel_now && gh) {
          gripper_fjt_client_->async_cancel_goal(gh);
        }
      };
    g_opts.feedback_callback =
      [g_state](
      rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::SharedPtr,
      const std::shared_ptr<const FollowJointTrajectory::Feedback> fb)
      {
        if (!fb) {return;}
        const int64_t fb_ns = static_cast<int64_t>(fb->header.stamp.sec) * 1000000000LL +
          static_cast<int64_t>(fb->header.stamp.nanosec);
        for (size_t i = 0; i < fb->joint_names.size() && i < fb->actual.positions.size(); ++i) {
          if (fb->joint_names[i] == "gripper_left_joint" && std::isfinite(fb->actual.positions[i])) {
            std::lock_guard<std::mutex> lk(g_state->mu);
            if (fb_ns >= g_state->max_fb_stamp_ns) {
              g_state->max_fb_stamp_ns = fb_ns;
              g_state->last_pos_m = fb->actual.positions[i];
              g_state->pos_seen = true;
            }
          }
        }
      };
    g_opts.result_callback =
      [g_state](const rclcpp_action::ClientGoalHandle<FollowJointTrajectory>::WrappedResult & res)
      {
        {
          std::lock_guard<std::mutex> lk(g_state->mu);
          g_state->result_code = res.code;
          g_state->error_code = res.result ? res.result->error_code : -999;
          g_state->terminal_seen = true;
        }
        g_state->cv.notify_all();
      };

    (void)gripper_fjt_client_->async_send_goal(g_goal, g_opts);
    {
      std::unique_lock<std::mutex> lk(g_state->mu);
      g_state->cv.wait_for(lk, 2500ms, [&g_state, this]() {
          return g_state->gh != nullptr || g_state->terminal_seen || abort_.load();
        });
      if (abort_ || !g_state->gh) {
        g_state->cancel_on_accept = true;
        auto gh_c = g_state->gh;
        lk.unlock();
        if (gh_c) {gripper_fjt_client_->async_cancel_goal(gh_c);}
        return false;
      }
    }
    const auto g_timer = ros_timer();
    while (!g_timer.expired(open_dur_s + 2.0) && !abort_) {
      std::unique_lock<std::mutex> lk(g_state->mu);
      if (g_state->cv.wait_for(lk, 25ms, [&g_state]() {return g_state->terminal_seen;})) {
        break;
      }
    }
    int64_t causal_grip_floor_ns = 0;
    double fb_actual_pos_m = -1.0;
    std::string goal_uuid_hex;
    bool grip_ctrl_ok = false;
    {
      std::lock_guard<std::mutex> lk(g_state->mu);
      if (!g_state->terminal_seen) {
        g_state->cancel_on_accept = true;
        if (g_state->gh) {gripper_fjt_client_->async_cancel_goal(g_state->gh);}
        return false;
      }
      if (g_state->gh) {
        char hx[33];
        const auto & gid = g_state->gh->get_goal_id();
        for (size_t bi = 0; bi < gid.size() && bi < 16; ++bi) {
          std::snprintf(hx + 2 * bi, 3, "%02x", static_cast<unsigned int>(gid[bi]));
        }
        hx[32] = '\0';
        goal_uuid_hex = hx;
      }
      causal_grip_floor_ns = g_state->max_fb_stamp_ns;
      fb_actual_pos_m = g_state->last_pos_m;
      const bool sim_clock = get_parameter("use_sim_time").as_bool();
      const bool fb_ok = !sim_clock ||
        (g_state->pos_seen && (causal_grip_floor_ns > 0) &&
        (std::abs(g_state->last_pos_m - gripper_open_m_) < 0.0032));
      grip_ctrl_ok = (g_state->result_code == rclcpp_action::ResultCode::SUCCEEDED) &&
        (g_state->error_code == FollowJointTrajectory::Result::SUCCESSFUL) &&
        fb_ok;
    }
    if (!grip_ctrl_ok) {
      return false;
    }
    const bool sim_clock_js = get_parameter("use_sim_time").as_bool();
    const int64_t min_grip_stamp_ns = sim_clock_js ?
      std::max(pre_send_grip_stamp_ns, causal_grip_floor_ns) : pre_send_grip_stamp_ns;
    const auto js_timer = ros_timer();
    while (!abort_ && !js_timer.expired(1.0)) {
      int64_t confirm_js_stamp_ns = 0;
      double confirm_js_pos_m = 0.0;
      bool confirmed = false;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto now_st = std::chrono::steady_clock::now();
        if (gripper_seen_ &&
          gripper_stamp_ns_ >= min_grip_stamp_ns &&
          gripper_stamp_ns_ > pre_send_grip_stamp_ns &&
          gripper_rx_steady_ >= pre_send_steady &&
          std::chrono::duration<double>(now_st - gripper_rx_steady_).count() <= 0.35 &&
          std::abs(gripper_pos_m_ - gripper_open_m_) < 0.0028)
        {
          confirm_js_stamp_ns = gripper_stamp_ns_;
          confirm_js_pos_m = gripper_pos_m_;
          confirmed = true;
        }
      }
      if (confirmed) {
        nlohmann::json audit = {
          {"goal_uuid", goal_uuid_hex},
          {"goal_grip_m", gripper_open_m_},
          {"pre_send_js_stamp_ns", pre_send_grip_stamp_ns},
          {"feedback_stamp_ns", causal_grip_floor_ns},
          {"feedback_actual_pos_m", fb_actual_pos_m},
          {"confirm_js_stamp_ns", confirm_js_stamp_ns},
          {"confirm_js_pos_m", confirm_js_pos_m}
        };
        emit_event("VERIFY", ctx + ": gripper_open_verified | grip_open_audit=" + audit.dump());
        return true;
      }
      std::this_thread::sleep_for(20ms);
    }
    return false;
  }

  // Lower arm close to the floor AND verify fresh post-command arrival on all 4 joints before opening when physical
  // jaws stopped mid-band but visual verification rejected the grasp, so an item is never dropped from z=377 mm.
  bool gentle_release_and_stow(double turret_j1_rad = 0.0)
  {
    if (dry_run_) {return true;}
    if (abort_ || uncertain_low_release_latched_.load()) {return false;}
    const double j1 = std::clamp(turret_j1_rad, -1.60, 1.60);
    const std::array<double, 4> low_q{j1, 0.88, -0.22, -0.35};
    constexpr double kLowerDurS = 1.30;

    if (!ensure_no_unresolved_arm_fjt(2.0)) {
      emit_event("WARN", "gentle_release_and_stow: unresolved prior FollowJointTrajectory -> keeping gripper closed");
      return false;
    }
    wait_arm_still(1.8, 0.12, 0.004);
    if (abort_) {return false;}

    // Keep squeeze torque commanded while descending via FollowJointTrajectory action
    {
      trajectory_msgs::msg::JointTrajectory grip_t;
      grip_t.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gpt;
      gpt.positions = {gripper_close_m_};
      gpt.time_from_start = rclcpp::Duration::from_seconds(is_physically_holding() ? 0.08 : 0.65);
      grip_t.points.push_back(gpt);
      gripper_pub_->publish(grip_t);
    }

    int64_t causal_sensor_floor_ns = 0;
    if (!execute_verified_arm_fjt("gentle_release_and_stow", low_q, kLowerDurS, 0.14, causal_sensor_floor_ns)) {
      return false;
    }

    // Require >= 3 truly consecutive post-goal 4-joint samples with strictly monotonic timestamps > causal_sensor_floor_ns
    const auto post_t0 = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      int64_t max_after_ns = 0;
      for (size_t k = 0; k < 4; ++k) {max_after_ns = std::max(max_after_ns, arm_stamp_ns_[k]);}
      release_watch_causal_floor_ns_ = causal_sensor_floor_ns;
      release_watch_post_floor_ns_ = max_after_ns;
      release_watch_post_t0_ = post_t0;
      release_watch_target_q_ = low_q;
      release_watch_hits_ = 0;
      release_watch_verified_ = false;
      release_watch_active_ = true;
    }
    struct ReleaseWatchGuard
    {
      MissionNode * self;
      ~ReleaseWatchGuard()
      {
        std::lock_guard<std::mutex> lk(self->state_mutex_);
        self->release_watch_active_ = false;
      }
    } release_guard{this};

    bool low_pose_verified = false;
    const auto verify_timer = ros_timer();
    while (!verify_timer.expired(0.80) &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - post_t0).count() < (0.80 * sim_wall_cap_factor_ + 1.0) &&
      !abort_)
    {
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto now_st = std::chrono::steady_clock::now();
        if (!abort_ && release_watch_verified_) {
          bool still_fresh = (max_abs_diff(arm_q_, low_q) <= 0.14);
          for (size_t k = 0; k < 4 && still_fresh; ++k) {
            if (std::chrono::duration<double>(now_st - arm_rx_steady_[k]).count() > 0.25) {
              still_fresh = false;
            }
          }
          if (still_fresh) {
            low_pose_verified = true;
            release_watch_active_ = false;
            break;
          }
        }
      }
      std::this_thread::sleep_for(10ms);
    }
    if (!low_pose_verified) {
      if (!abort_) {
        emit_event("WARN", "gentle_release_and_stow: arm did not freshly confirm low release pose -> keeping gripper closed");
      }
      return false;
    }
    if (!execute_verified_gripper_open("gentle_release_and_stow", 0.55)) {
      uncertain_low_release_latched_.store(true);
      stop_base();
      if (!abort_) {
        emit_event("WARN", "gentle_release_and_stow: controller-acknowledged gripper-open unconfirmed -> latching low hold");
      }
      return false;
    }
    if (abort_) {return false;}
    stow_arm_home(false);
    return true;
  }

  static std::string ascii_lower(const std::string & s)
  {
    std::string out = s;
    for (char & ch : out) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
  }

  static bool has_ascii_word(const std::string & lower, std::string_view word)
  {
    size_t pos = 0;
    while ((pos = lower.find(word, pos)) != std::string::npos) {
      const bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(lower[pos - 1]));
      const size_t end = pos + word.size();
      const bool right_ok = (end >= lower.size()) || !std::isalnum(static_cast<unsigned char>(lower[end]));
      if (left_ok && right_ok) {return true;}
      pos = end;
    }
    return false;
  }

  int target_tag_for_class(const std::string & cls_or_inst, const std::string & width_class = "") const
  {
    // 1st priority: structured `/gpt_action/result` `object.width_class` (`carton` / `can` / `pet_*`)
    const std::string wc = ascii_lower(width_class);
    if (wc == "carton") {return tag_paper_;}
    if (wc == "can" || wc == "can_body") {return tag_can_;}
    if (wc == "pet_body" || wc == "pet_neck" || wc == "bottle_neck") {return tag_pet_;}

    // 2nd priority: case-insensitive `target_name` / `target_class` / prompt keywords
    const std::string s = ascii_lower(cls_or_inst);
    if (s.find("carton") != std::string::npos || s.find("paper") != std::string::npos ||
      s.find("pack") != std::string::npos || has_ascii_word(s, "pak") ||
      s.find("tetra") != std::string::npos || s.find("cardboard") != std::string::npos ||
      has_ascii_word(s, "box") || s.find("종이") != std::string::npos || s.find("팩") != std::string::npos)
    {
      return tag_paper_;
    }
    if (has_ascii_word(s, "pet") || s.find("plastic") != std::string::npos ||
      s.find("bottle") != std::string::npos || s.find("페트") != std::string::npos ||
      s.find("플라스틱") != std::string::npos || s.find("병") != std::string::npos)
    {
      return tag_pet_;
    }
    if (has_ascii_word(s, "can") || has_ascii_word(s, "cans") || has_ascii_word(s, "canned") ||
      s.find("cola") != std::string::npos || s.find("coke") != std::string::npos ||
      s.find("soda") != std::string::npos || s.find("pepsi") != std::string::npos ||
      s.find("sprite") != std::string::npos || s.find("캔") != std::string::npos)
    {
      return tag_can_;
    }
    // Secondary beverage hints when no explicit container noun (`can`/`bottle`/`carton`) was present
    if (s.find("milk") != std::string::npos || s.find("juice") != std::string::npos ||
      s.find("우유") != std::string::npos)
    {
      return tag_paper_;
    }
    return tag_pet_;  // default pet_bottle
  }

  std::optional<std::array<double, 3>> detect_apriltag_in_base(int desired_tag_id)
  {
    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr frame;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      frame = latest_frame_;
    }
    if (!frame || frame->color.data.empty()) {
      return std::nullopt;
    }

    cv::Mat c_buf(
      1, static_cast<int>(frame->color.data.size()), CV_8UC1,
      const_cast<unsigned char *>(frame->color.data.data()));
    cv::Mat bgr = cv::imdecode(c_buf, cv::IMREAD_COLOR);
    if (bgr.empty()) {return std::nullopt;}

    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
    cv::aruco::detectMarkers(bgr, aruco_dict_, corners, ids, aruco_params_);
    if (ids.empty()) {return std::nullopt;}

    int match_i = -1;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == desired_tag_id) {
        match_i = static_cast<int>(i);
        break;
      }
    }
    if (match_i < 0) {return std::nullopt;}

    cv::Point2f center(0.f, 0.f);
    for (const auto & pt : corners[match_i]) {center += pt;}
    center *= 0.25f;
    const int u = std::clamp(static_cast<int>(std::round(center.x)), 0, bgr.cols - 1);
    const int v = std::clamp(static_cast<int>(std::round(center.y)), 0, bgr.rows - 1);

    double z_opt_m = 0.32;  // safe fallback if depth pixel missing
    if (!frame->depth.data.empty()) {
      cv::Mat d_buf(
        1, static_cast<int>(frame->depth.data.size()), CV_8UC1,
        const_cast<unsigned char *>(frame->depth.data.data()));
      cv::Mat depth = cv::imdecode(d_buf, cv::IMREAD_UNCHANGED);
      if (!depth.empty() && depth.type() == CV_16UC1) {
        std::vector<uint16_t> patch;
        for (int dy = -3; dy <= 3; ++dy) {
          for (int dx = -3; dx <= 3; ++dx) {
            int yy = std::clamp(v + dy, 0, depth.rows - 1);
            int xx = std::clamp(u + dx, 0, depth.cols - 1);
            uint16_t d_mm = depth.at<uint16_t>(yy, xx);
            if (d_mm >= 100 && d_mm <= 2000) {patch.push_back(d_mm);}
          }
        }
        if (!patch.empty()) {
          std::sort(patch.begin(), patch.end());
          z_opt_m = patch[patch.size() / 2] * 0.001;
        }
      }
    }

    const double fx = (frame->camera_info.k[0] > 1.0) ? frame->camera_info.k[0] : 457.6;
    const double fy = (frame->camera_info.k[4] > 1.0) ? frame->camera_info.k[4] : 457.6;
    const double cx = (frame->camera_info.k[2] > 1.0) ? frame->camera_info.k[2] : bgr.cols * 0.5;
    const double cy = (frame->camera_info.k[5] > 1.0) ? frame->camera_info.k[5] : bgr.rows * 0.5;

    const double x_opt = (u - cx) * z_opt_m / fx;
    const double y_opt = (v - cy) * z_opt_m / fy;

    // Optical (+Z fwd, +X right, +Y down) -> camera_link (+X fwd, +Y left, +Z up) -> base_link (pitch)
    const double pitch_rad = cam_pitch_deg_ * M_PI / 180.0;
    const double x_cam = z_opt_m;
    const double y_cam = -x_opt;
    const double z_cam = -y_opt;

    const double x_base = cam_x_m_ + std::cos(pitch_rad) * x_cam + std::sin(pitch_rad) * z_cam;
    const double y_base = cam_y_m_ + y_cam;
    const double z_base = cam_z_m_ - std::sin(pitch_rad) * x_cam + std::cos(pitch_rad) * z_cam;

    // Publish mandatory 3D Vision record (`ObjectPose`: camera frame + base_link frame + unit="m")
    factrio_interfaces::msg::ObjectPose op;
    op.header.stamp = now();
    op.header.frame_id = "base_link";
    op.run_id = current_run_id_;
    op.class_name = "apriltag_" + std::to_string(desired_tag_id);
    op.unit = "m";
    op.camera_point.header = op.header;
    op.camera_point.header.frame_id = "camera_color_optical_frame";
    op.camera_point.point.x = x_opt;
    op.camera_point.point.y = y_opt;
    op.camera_point.point.z = z_opt_m;
    op.pose.header = op.header;
    op.pose.pose.position.x = x_base;
    op.pose.pose.position.y = y_base;
    op.pose.pose.position.z = z_base;
    op.pose.pose.orientation.w = 1.0;
    op.measured_height_m = z_base + 0.010;
    pose_pub_->publish(op);

    emit_event(
      "LOC3D",
      "detected AprilTag id=" + std::to_string(desired_tag_id) + " base=(" +
      std::to_string(x_base) + "," + std::to_string(y_base) + "," + std::to_string(z_base) + ") m");
    return std::array<double, 3>{x_base, y_base, z_base};
  }

  std::optional<std::array<double, 3>> detect_pi_bin_tag_in_base(int desired_tag_id)
  {
    std::lock_guard<std::mutex> lock(pi_tag_mutex_);
    auto it = latest_pi_tags_.find(desired_tag_id);
    if (it == latest_pi_tags_.end()) {return std::nullopt;}
    const double age = std::chrono::duration<double>(std::chrono::steady_clock::now() - it->second.rx).count();
    if (age > 0.9) {return std::nullopt;}
    emit_event(
      "LOC3D",
      "Pi-Camera AprilTag id=" + std::to_string(desired_tag_id) + " base=(" +
      std::to_string(it->second.pos_base[0]) + "," + std::to_string(it->second.pos_base[1]) + "," +
      std::to_string(it->second.pos_base[2]) + ") m");
    return it->second.pos_base;
  }

  // ------------------------------------------------------------------ bins on the map (front Pi camera tags)

  void correct_pi_cam_base_xy(double & xb, double & yb) const
  {
    if (std::abs(pi_cam_yaw_bias_rad_) <= 1e-6) {return;}
    // Rotate around Front Pi-Camera optical center in base_link (0.0764, 0.0) m by -pi_cam_yaw_bias_rad_
    constexpr double kPiCamXBaseM = 0.0764;
    const double dx = xb - kPiCamXBaseM;
    const double dy = yb;
    const double cb = std::cos(-pi_cam_yaw_bias_rad_), sb = std::sin(-pi_cam_yaw_bias_rad_);
    xb = kPiCamXBaseM + cb * dx - sb * dy;
    yb = sb * dx + cb * dy;
  }

  bool is_base_settled(double min_still_s = 0.45)
  {
    if (transit_active_) {return false;}
    if (dry_run_) {return true;}
    std::lock_guard<std::mutex> lk(odom_twist_mutex_);
    const auto now_tp = std::chrono::steady_clock::now();
    if (!odom_twist_valid_ || odom_twist_rx_.time_since_epoch().count() == 0 ||
      std::chrono::duration<double>(now_tp - odom_twist_rx_).count() > 0.60)
    {
      return false;
    }
    if (std::abs(odom_vx_) > 0.012 || std::abs(odom_wz_) > 0.05) {return false;}
    if (last_base_motion_tp_.time_since_epoch().count() == 0) {return true;}
    return std::chrono::duration<double>(now_tp - last_base_motion_tp_).count() >= min_still_s;
  }

  // Max of global median & worst directional wall-sector median distance (m) from live `/scan` arena-wall points
  // (excluding the dynamic East bin apron) to static `/map`. Returns -1.0 when `/scan` or `/map` is unavailable so
  // missing wall evidence never masquerades as 0 mm perfect alignment; sector medians catch single-axis carpet slip
  // (e.g. 57 mm South-wall error even when East/West rays are 11 mm aligned).
  double scan_map_wall_residual_m()
  {
    if (dry_run_) {return 0.0;}
    const auto pts = scan_points_map();
    if (pts.size() < 24) {return -1.0;}
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!map_) {return -1.0;}
    const auto & info = map_->info;
    const double res = info.resolution;
    if (res <= 1e-4) {return -1.0;}
    const double mox = info.origin.position.x, moy = info.origin.position.y;
    const double myaw = yaw_of(info.origin.orientation), cm = std::cos(myaw), sm = std::sin(myaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const int r_cells = std::max(1, static_cast<int>(std::ceil(0.20 / res)));
    std::vector<double> dists;
    std::array<std::vector<double>, 4> sector_dists;   // 0=West, 1=East, 2=South, 3=North
    dists.reserve(pts.size() / 2);
    const size_t stride = std::max<size_t>(1, pts.size() / 140);
    for (size_t idx = 0; idx < pts.size(); idx += stride) {
      const double wx = pts[idx][0], wy = pts[idx][1];
      // Exclude protruding white bins along the East apron (bins are not in static `/map`)
      if (wx >= 1.42 && wx <= 1.70 && wy >= -0.46 && wy <= 1.06) {continue;}
      const double gx = cm * (wx - mox) + sm * (wy - moy);
      const double gy = -sm * (wx - mox) + cm * (wy - moy);
      const int ci0 = static_cast<int>(std::floor(gx / res)), cj0 = static_cast<int>(std::floor(gy / res));
      double best_d2 = 1e9;
      for (int dj = -r_cells; dj <= r_cells; ++dj) {
        const int cj = cj0 + dj;
        if (cj < 0 || cj >= h) {continue;}
        for (int di = -r_cells; di <= r_cells; ++di) {
          const int ci = ci0 + di;
          if (ci < 0 || ci >= w) {continue;}
          if (map_->data[static_cast<size_t>(cj) * w + ci] >= 65) {
            const double cx = (ci + 0.5) * res, cy = (cj + 0.5) * res;
            const double d2 = (gx - cx) * (gx - cx) + (gy - cy) * (gy - cy);
            if (d2 < best_d2) {best_d2 = d2;}
          }
        }
      }
      if (best_d2 <= 0.20 * 0.20) {
        const double d = std::sqrt(best_d2);
        dists.push_back(d);
        if (wx < -0.20) {sector_dists[0].push_back(d);}
        else if (wx > 1.55) {sector_dists[1].push_back(d);}
        if (wy < -0.42) {sector_dists[2].push_back(d);}
        else if (wy > 1.08) {sector_dists[3].push_back(d);}
      }
    }
    if (dists.size() < 12) {return -1.0;}
    auto med_of = [](std::vector<double> & v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
      };
    double res_m = med_of(dists);
    for (auto & sv : sector_dists) {
      if (sv.size() >= 6) {
        // Scale sector median by 0.72 so a single 35+ mm shifted wall trips the 20 mm threshold (> 28 mm sector median)
        res_m = std::max(res_m, 0.72 * med_of(sv));
      }
    }
    return res_m;
  }

  struct BinSample
  {
    double mx{0.0}, my{0.0}, myaw{0.0}, range{0.5};
    bool settled{false};
    std::chrono::steady_clock::time_point rx{};
  };
  struct BinSum
  {
    int n{0};
    uint64_t total_accepts{0};
    double sx{0}, sy{0}, sc{0}, ss{0};   // map position sums, inward heading as unit-vector sums
    std::deque<BinSample> samples;
  };
  struct DockUBoxEntry
  {
    double x{0.0}, y{0.0}, yaw{0.0};
  };

  static void recompute_bin_sum_unlocked(BinSum & b)
  {
    if (b.samples.empty()) {
      b.n = 0;
      b.sx = b.sy = b.sc = b.ss = 0.0;
      return;
    }
    double wx = 0.0, wy = 0.0, wc = 0.0, ws = 0.0, wsum = 0.0;
    for (const auto & smp : b.samples) {
      const double w = (smp.settled ? 3.5 : 0.5) / std::max(0.08, smp.range * smp.range);
      wx += w * smp.mx;
      wy += w * smp.my;
      wc += w * std::cos(smp.myaw);
      ws += w * std::sin(smp.myaw);
      wsum += w;
    }
    b.n = static_cast<int>(b.samples.size());
    const double inv = (wsum > 1e-9) ? (static_cast<double>(b.n) / wsum) : 0.0;
    b.sx = wx * inv;
    b.sy = wy * inv;
    b.sc = wc * inv;
    b.ss = ws * inv;
  }

  // Stores dock-verified physical U-box geometry separately from visual tag accumulator `bins_` so U-box geometry
  // updates `known_bin` (costmap marks, nav goal, post-drop box verification) without EVER fabricating a visual
  // `CLOSE_READ`, clearing `bin_needs_close_read_`, or serving as its own tag evidence in `visually_read_bin`.
  void set_bin_dock_ubox_pose(int tid, double back_mx, double back_my, double myaw)
  {
    std::lock_guard<std::mutex> lock(bin_mutex_);
    bin_ubox_poses_[tid] = {back_mx, back_my, myaw};
  }

  // Spin thread: tag pose (base_link, Pi frame stamp) -> map. The RPi clock can run ahead of the PC (TF
  // "extrapolation into the future"), then the latest TF is used: tags are read while the base stands still.
  void register_bin_tag(
    int tid, const factrio_interfaces::msg::ObjectPose & msg, double max_range = -1.0, uint64_t expected_gen = 0)
  {
    const bool from_pi = (msg.camera_point.header.frame_id == "pi_camera_optical_frame");
    double px = msg.pose.pose.position.x;
    double py = msg.pose.pose.position.y;
    double tag_yaw_base = yaw_of(msg.pose.pose.orientation);
    if (from_pi) {
      correct_pi_cam_base_xy(px, py);
      tag_yaw_base = std::remainder(tag_yaw_base - pi_cam_yaw_bias_rad_, 2.0 * M_PI);
    }
    const double range = std::hypot(px, py);
    const bool far = range > (max_range > 0.0 ? max_range : bin_max_tag_range_m_);
    if (far && (range > bin_far_max_range_m_ || std::abs(std::atan2(py, px)) > bin_far_max_bearing_rad_)) {return;}
    geometry_msgs::msg::TransformStamped t;
    try {
      t = tf_buffer_->lookupTransform("map", "base_link", msg.header.stamp);
    } catch (const tf2::TransformException &) {
      // Only substitute latest TF if the base has been genuinely stationary across the observation!
      if (!is_base_settled(0.35)) {return;}
      try {
        t = tf_buffer_->lookupTransform("map", "base_link", tf2::TimePointZero);
      } catch (const tf2::TransformException &) {
        return;
      }
    }
    if (transit_active_ && transit_turning_) {return;}
    const double wall_res = scan_map_wall_residual_m();
    const bool wall_aligned = (wall_res >= 0.0 && wall_res <= bin_tag_max_wall_res_m_);
    const bool settled = is_base_settled(0.45) && wall_aligned;
    const double ryaw = yaw_of(t.transform.rotation), c = std::cos(ryaw), s = std::sin(ryaw);
    if (far) {
      // Reject far-read ray accumulation when wall alignment is unavailable or misaligned
      if (wall_res < 0.0 || wall_res > bin_far_max_wall_res_m_) {return;}
      std::vector<double> slots_snap;
      {
        std::lock_guard<std::mutex> slk(slot_mutex_);
        slots_snap = bin_slots_flat_;
      }
      // Extrapolate from actual camera optical origin along camera->tag ray in map frame
      const double cam_xb = from_pi ? 0.0764 : 0.0;
      const double rx = t.transform.translation.x + c * cam_xb;
      const double ry = t.transform.translation.y + s * cam_xb;
      const double ang = ryaw + std::atan2(py, px - cam_xb);
      int best = -1;
      double best_dy = bin_far_slot_dy_m_, best_hy = 0.0;
      for (size_t i = 0; i + 2 < slots_snap.size() && std::cos(ang) > 0.2; i += 3) {
        const double hy = ry + (slots_snap[i] - rx) * std::tan(ang);
        const double dy = std::abs(hy - slots_snap[i + 1]);
        if (dy < best_dy) {best_dy = dy; best = static_cast<int>(i / 3); best_hy = hy;}
      }
      if (best < 0) {return;}
      std::lock_guard<std::mutex> lock(bin_mutex_);
      if (locked_bin_tags_.count(tid)) {return;}
      if (expected_gen != 0 && expected_gen != bin_forget_gen_[tid]) {return;}
      auto & v = far_votes_[tid];
      if (v.empty()) {v.assign(slots_snap.size() / 3, 0);}
      auto & ys = far_y_[tid];
      if (ys.empty()) {ys.assign(slots_snap.size() / 3, {0.0, 0});}
      ys[best].first += best_hy;
      ys[best].second += 1;
      if (++v[best] >= bin_far_min_frames_) {
        locked_bin_tags_.insert(tid);
        RCLCPP_INFO(get_logger(), "\033[1;32m수거함 태그 %d 원거리 확인 | 위치=%d | 거리=%.0fmm | 위치 오차=%.0fmm\033[0m", tid, best,
          range * 1000, best_dy * 1000);
      }
      return;
    }
    const double mx = t.transform.translation.x + c * px - s * py;
    const double my = t.transform.translation.y + s * px + c * py;
    const double myaw = ryaw + tag_yaw_base;   // inward bin heading (robot faces the tag)
    // on the move: only tags seen near head-on (obliquely the side wall cuts the tag, PnP yaw drifts)
    if (transit_active_ && std::abs(std::remainder(ryaw + std::atan2(py, px) - myaw, 2.0 * M_PI)) >
      transit_tag_view_rad_)
    {
      return;
    }
    const auto rx_tp = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(bin_mutex_);
    if (locked_bin_tags_.count(tid)) {return;}
    if (expected_gen != 0 && expected_gen != bin_forget_gen_[tid]) {return;}
    auto & b = bins_[tid];
    bool has_settled = false;
    for (const auto & smp : b.samples) {
      if (smp.settled) {has_settled = true; break;}
    }
    if (!wall_aligned || (!settled && has_settled)) {
      return;
    }
    if (b.n == 0) {
      RCLCPP_INFO(get_logger(), "\033[1;32m수거함 태그 %d 최초 확인 | 지도=(%.0f, %.0f)mm | 거리=%.0fmm | 정착=%s | 벽 보정=%.0fmm\033[0m",
        tid, mx * 1000, my * 1000, range * 1000, settled ? "yes" : "no", wall_res * 1000);
    }
    if (settled) {
      b.samples.erase(
        std::remove_if(b.samples.begin(), b.samples.end(), [&](const BinSample & old_s) {
            if (!old_s.settled) {return true;}
            const double age_s = std::chrono::duration<double>(rx_tp - old_s.rx).count();
            return (range <= 0.58 && age_s > 3.0) || (old_s.range > range + 0.12 && age_s > 1.5);
          }),
        b.samples.end());
    }
    b.samples.push_back({mx, my, myaw, range, settled, rx_tp});
    while (b.samples.size() > 10) {b.samples.pop_front();}
    ++b.total_accepts;
    recompute_bin_sum_unlocked(b);
    bin_needs_close_read_.erase(tid);
    if (settled && b.total_accepts >= 3) {locked_bin_tags_.insert(tid);}
  }

  enum class BinSource {CLOSE_READ, FAR_VOTE, INFERRED};
  struct BinPose {double x, y, yaw; int n; BinSource src{BinSource::INFERRED};};

  // bin footprint centre = tag (inner back wall) moved bin_center_from_tag_m toward the opening
  void publish_bin_marks()
  {
    factrio_interfaces::msg::TrashTargets m;
    m.header.stamp = now();
    m.header.frame_id = "map";
    m.label = "bins";
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const auto b = known_bin(tid);
      if (!b) {continue;}
      factrio_interfaces::msg::TrashTarget t;
      t.id = tid;
      t.status = "candidate";
      t.position.x = b->x - bin_center_from_tag_m_ * std::cos(b->yaw);
      t.position.y = b->y - bin_center_from_tag_m_ * std::sin(b->yaw);
      // bin_layer draws boxes: long side 246 mm along the wall (across the tag normal), 196 mm deep
      t.length_m = bin_box_length_m_;
      t.width_m = bin_box_depth_m_;
      t.height_m = 0.16;
      t.yaw_rad = std::remainder(b->yaw + M_PI / 2.0, M_PI);
      t.n_obs = b->n;   // >= 2: settled close reads replace the 0.22 m slot circle in trash_search_node
      m.targets.push_back(t);
    }
    if (m.targets.size() == last_bin_marks_ && !m.targets.empty()) {
      bool same = last_bin_n_.size() == m.targets.size();
      for (size_t i = 0; same && i < m.targets.size(); ++i) {
        same = std::hypot(m.targets[i].position.x - last_bin_xy_[i][0],
          m.targets[i].position.y - last_bin_xy_[i][1]) < 0.01 &&
          (m.targets[i].n_obs >= 2) == (last_bin_n_[i] >= 2);
      }
      if (same) {return;}
    }
    if (m.targets.empty() && last_bin_marks_ == 0) {return;}
    last_bin_marks_ = m.targets.size();
    last_bin_xy_.clear();
    last_bin_n_.clear();
    for (const auto & t : m.targets) {
      last_bin_xy_.push_back({t.position.x, t.position.y});
      last_bin_n_.push_back(t.n_obs);
    }
    bin_marks_pub_->publish(m);
  }

  // Tags are read once per mission. Keep the initial tag pose after delivery trouble; later local dock geometry may
  // refine the delivery, but must not trigger a second AprilTag survey.
  void forget_bin(int tid, const std::string & why)
  {
    if (tid < 0) {return;}
    const auto before = known_bin(tid);
    {
      std::lock_guard<std::mutex> lock(bin_mutex_);
      bin_ubox_poses_.erase(tid);   // discard only local dock geometry; preserve the one-time visual tag pose
    }
    emit_event("LOC3D", "bin tag " + std::to_string(tid) + " retained after " + why +
      " (one-read-per-mission; cached pose " + (before ? "available" : "unavailable") + ")");
  }

  // Direct visual bin pose (close read, else multi-frame far AprilTag read on the slot plane), excluding leftover-slot inference.
  std::optional<BinPose> visually_read_bin(int tid)
  {
    if (auto b = read_bin(tid)) {return b;}
    const int k = far_slot(tid);
    if (k >= 0) {
      double sx = 0.0, sy = 0.0, syaw = 0.0;
      bool lidar_refined = false;
      {
        std::lock_guard<std::mutex> slk(slot_mutex_);
        if (static_cast<size_t>(3 * k + 2) >= bin_slots_flat_.size()) {return std::nullopt;}
        sx = bin_slots_flat_[3 * k];
        sy = bin_slots_flat_[3 * k + 1];
        syaw = bin_slots_flat_[3 * k + 2];
        lidar_refined = static_cast<size_t>(k) < slot_lidar_refined_.size() && slot_lidar_refined_[k];
      }
      double y = sy;
      if (!lidar_refined) {
        // Allow up to +-140 mm real tag shift along the wall (was +-30 mm, which clamped real 87 mm South bin shifts!)
        std::lock_guard<std::mutex> lock(bin_mutex_);
        const auto it = far_y_.find(tid);
        if (it != far_y_.end() && static_cast<size_t>(k) < it->second.size() && it->second[k].second > 0) {
          y = std::clamp(it->second[k].first / it->second[k].second, sy - 0.140, sy + 0.140);
        }
      }
      return BinPose{sx, y, syaw, 0, BinSource::FAR_VOTE};
    }
    return std::nullopt;
  }

  // known_bin() for find_bin(): a forgotten bin counts once its tag is directly seen again (close read or fresh
  // multi-frame far read after forget_bin wiped prior votes), blocking only blind inferred_bin leftover guesses.
  std::optional<BinPose> usable_bin(int tid)
  {
    return known_bin(tid);
  }

  // read bin, else its far-read slot, else the slot left over by the other two (both n = 0);
  // refines (x, y, yaw) with dock-verified U-box geometry in the SAME slot while keeping visual `n` and `src` pure.
  std::optional<BinPose> known_bin(int tid)
  {
    std::optional<BinPose> base = visually_read_bin(tid);
    if (!base) {base = inferred_bin(tid);}
    if (!base) {return std::nullopt;}
    DockUBoxEntry ub;
    bool have_ub = false;
    {
      std::lock_guard<std::mutex> lock(bin_mutex_);
      const auto it = bin_ubox_poses_.find(tid);
      if (it != bin_ubox_poses_.end()) {
        ub = it->second;
        have_ub = true;
      }
    }
    if (have_ub) {
      const int k_base = slot_of(base->x, base->y);
      const int k_ub = slot_of(ub.x, ub.y);
      if (k_base < 0 || k_ub == k_base) {
        base->x = ub.x;
        base->y = ub.y;
        base->yaw = ub.yaw;
      }
    }
    return base;
  }

  // slot voted by >= bin_far_min_frames far reads, clearly ahead of other slots and not claimed by another tag
  // (close read of another tag in that slot always overrides far votes).
  int far_slot(int tid)
  {
    std::lock_guard<std::mutex> lock(bin_mutex_);
    auto pick = [this](const std::vector<int> & v) {
        int best = -1, second = 0;
        for (size_t k = 0; k < v.size(); ++k) {
          if (best < 0 || v[k] > v[best]) {
            if (best >= 0) {second = std::max(second, v[best]);}
            best = static_cast<int>(k);
          } else {
            second = std::max(second, v[k]);
          }
        }
        return best >= 0 && v[best] >= bin_far_min_frames_ && v[best] >= 2 * second ? best : -1;
      };
    const auto it = far_votes_.find(tid);
    if (it == far_votes_.end()) {return -1;}
    const int k = pick(it->second);
    if (k < 0) {return -1;}
    for (const auto & [other, b] : bins_) {
      if (other != tid && b.n > 0 && slot_of(b.sx / b.n, b.sy / b.n) == k) {
        return -1;   // another tag was already close-read in slot k: close read takes priority
      }
    }
    for (const auto & [other, v] : far_votes_) {
      if (other != tid && pick(v) == k) {return -1;}   // two tags far-voted into one slot: trust neither
    }
    return k;
  }

  // slot of a tag's read bin or far read, -1 if neither
  int slot_known(int tid)
  {
    if (const auto b = read_bin(tid)) {return slot_of(b->x, b->y);}
    return far_slot(tid);
  }

  // One wrist RGB-D frame: AprilTags 30/31/32 -> pose (PnP orientation, range from the aligned depth) -> base_footprint
  // with the frame's own base -> camera TF -> register_bin_tag (map at the frame stamp). Returns tags registered.
  int wrist_frame_tags(const factrio_interfaces::msg::RgbdFrame & f)
  {
    cv::Mat buf(1, static_cast<int>(f.color.data.size()), CV_8UC1, const_cast<unsigned char *>(f.color.data.data()));
    cv::Mat bgr = cv::imdecode(buf, cv::IMREAD_COLOR);
    if (bgr.empty() || f.camera_info.k[0] < 1.0) {return 0;}
    // no base -> camera TF packed in the frame (relay lookup failed): the identity in its place put the arm's camera at
    // the base origin looking up, and that read set bin 31 91 mm off its slot (v1_00: gripper hit the bin)
    if (f.base_to_camera.child_frame_id.empty()) {return 0;}
    cv::Mat depth;
    if (!f.depth.data.empty()) {
      cv::Mat db(1, static_cast<int>(f.depth.data.size()), CV_8UC1, const_cast<unsigned char *>(f.depth.data.data()));
      depth = cv::imdecode(db, cv::IMREAD_UNCHANGED);
    }
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
    cv::aruco::detectMarkers(bgr, aruco_dict_, corners, ids, aruco_params_);
    const cv::Mat K = (cv::Mat_<double>(3, 3) << f.camera_info.k[0], 0, f.camera_info.k[2], 0, f.camera_info.k[4],
      f.camera_info.k[5], 0, 0, 1);
    const float h = static_cast<float>(0.5 * bin_tag_size_m_);
    const std::vector<cv::Point3f> obj{{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
    // base_footprint <- camera (quaternion rotation + translation)
    const auto & q = f.base_to_camera.transform.rotation;
    const auto & tr = f.base_to_camera.transform.translation;
    auto rot = [&q](double x, double y, double z) {
        const double ww = q.w, xx = q.x, yy = q.y, zz = q.z;
        return std::array<double, 3>{
          (1 - 2 * (yy * yy + zz * zz)) * x + 2 * (xx * yy - zz * ww) * y + 2 * (xx * zz + yy * ww) * z,
          2 * (xx * yy + zz * ww) * x + (1 - 2 * (xx * xx + zz * zz)) * y + 2 * (yy * zz - xx * ww) * z,
          2 * (xx * zz - yy * ww) * x + 2 * (yy * zz + xx * ww) * y + (1 - 2 * (xx * xx + yy * yy)) * z};
      };
    int n = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
      const int tid = ids[i];
      if (tid != tag_can_ && tid != tag_pet_ && tid != tag_paper_) {continue;}
      cv::Vec3d rvec, tvec;
      if (!cv::solvePnP(obj, corners[i], K, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE)) {continue;}
      cv::Point2f c(0, 0);
      for (const auto & pt : corners[i]) {c += pt * 0.25f;}
      std::vector<uint16_t> patch;   // range along the optical axis from the aligned depth (mm), 5x5 around the centre
      for (int dy = -2; dy <= 2 && !depth.empty() && depth.type() == CV_16UC1; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
          const int u = std::clamp(static_cast<int>(c.x) + dx, 0, depth.cols - 1);
          const int v = std::clamp(static_cast<int>(c.y) + dy, 0, depth.rows - 1);
          const uint16_t d = depth.at<uint16_t>(v, u);
          if (d >= 100 && d <= 3000) {patch.push_back(d);}
        }
      }
      if (patch.size() >= 5 && tvec[2] > 0.05) {
        std::nth_element(patch.begin(), patch.begin() + patch.size() / 2, patch.end());
        tvec *= (patch[patch.size() / 2] * 0.001) / tvec[2];
      }
      cv::Matx33d R;
      cv::Rodrigues(rvec, R);
      const auto pb = rot(tvec[0], tvec[1], tvec[2]);
      const auto nb = rot(-R(0, 2), -R(1, 2), -R(2, 2));   // marker z points to the camera: inward = -z
      factrio_interfaces::msg::ObjectPose op;
      op.header.stamp = f.header.stamp;
      op.header.frame_id = "base_link";
      op.run_id = current_run_id_;
      op.class_name = "bin_tag_" + std::to_string(tid);
      op.unit = "m";
      op.pose.header = op.header;
      op.pose.pose.position.x = pb[0] + tr.x;
      op.pose.pose.position.y = pb[1] + tr.y;
      op.pose.pose.position.z = pb[2] + tr.z;
      const double yaw = std::atan2(nb[1], nb[0]);
      op.pose.pose.orientation.z = std::sin(0.5 * yaw);
      op.pose.pose.orientation.w = std::cos(0.5 * yaw);
      pose_pub_->publish(op);   // 3D record: tag in base_link, m
      register_bin_tag(tid, op, bin_wrist_max_range_m_);
      ++n;
    }
    return n;
  }

  // Read the bin tags for `s` seconds where the robot stands: wrist D435 in bin_view_q (gripper kept as it is: closed
  // while carrying, then back to the high carry), or the front Pi camera when bin_tag_camera = "pi"
  // pan: joint1 for the wrist camera (rad, base frame left +); NAN = bin_view_q's own joint1
  void read_bin_tags(double s, double pan = std::nan(""))
  {
    stop_base();
    // holding an item: never the wrist D435 (the item fills its view: 3 reads x 0 sightings
    // while carrying the PET) -> the front Pi camera with the arm tucked high, like the transit reads
    // carrying_ (picked .. place / set-down), not is_physically_holding(): an open gripper also reads as "holding"
    if (carrying_) {
      move_arm_and_gripper(kCarryPose, gripper_close_m_, 1.5);
      pi_tag_read(s, "holding an item (no wrist)");
      return;
    }
    if (bin_tag_camera_ != "wrist") {
      // Pi first; nothing new registered (tag too small / blurred at the low front camera)
      // -> the wrist D435 reads it here as in the wrist mode (empty-handed only, see carrying_ above)
      const std::string before = bins_text();
      pi_tag_read(s, "bin tag read");
      if (abort_ || bins_text() != before) {return;}
      emit_event("LOC3D", "bin tag read: Pi camera registered nothing -> wrist D435 read");
    }
    if (bin_view_q_.size() == 4) {
      const double j1 = std::isnan(pan) ? bin_view_q_[0] : std::clamp(pan, -1.75, 1.75);
      move_arm_and_gripper({j1, bin_view_q_[1], bin_view_q_[2], bin_view_q_[3]},
        carrying_ ? gripper_close_m_ : gripper_open_m_, 1.5);
      wait_arm_still(3.0, 0.3, 0.0017);
    }
    set_rgbd(true);
    const auto timer = ros_timer();
    int frames = 0, tags = 0;
    while (!abort_ && !timer.expired(s)) {
      if (!new_wrist_frame_tags(frames, tags)) {std::this_thread::sleep_for(50ms);}
    }
    set_rgbd(false);
    if (carrying_) {move_arm_and_gripper(kCarryPose, gripper_close_m_, 1.5);}   // high carry again
    char buf[200];
    std::snprintf(buf, sizeof(buf), "wrist tag read %.1f s: %d frames, %d tag sightings | bins: ", s, frames, tags);
    emit_event("LOC3D", buf + bins_text());
  }

  // the newest /rgbd/frame not looked at yet -> wrist_frame_tags; false when there is none
  bool new_wrist_frame_tags(int & frames, int & tags)
  {
    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr f;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      if (latest_frame_seq_ != wrist_tag_seq_) {
        wrist_tag_seq_ = latest_frame_seq_;
        f = latest_frame_;
      }
    }
    if (!f) {return false;}
    ++frames;
    tags += wrist_frame_tags(*f);
    return true;
  }

  // ---- reading bin tags on the way (Nav2 legs): called every ~0.1 s by send_nav_goal
  int near_reads(int tid)
  {
    std::lock_guard<std::mutex> lock(bin_mutex_);
    const auto it = bins_.find(tid);
    return it == bins_.end() ? 0 : it->second.n;
  }

  // slot worth looking at from (x, y, yaw): no tag seen in it yet (near or far read; a far read is placed from as it
  // is), tag within range / fov, seen from its front
  int transit_slot_in_view(double x, double y, double yaw)
  {
    std::vector<bool> claimed(bin_slots_flat_.size() / 3, false);
    bool unread = false;
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const int k = slot_known(tid);   // near read -> its slot, else the far-read slot
      if (k < 0) {unread = true; continue;}
      if (k < static_cast<int>(claimed.size())) {claimed[k] = true;}
    }
    if (!unread) {return -1;}
    int best = -1;
    double best_d = transit_tag_range_m_;
    for (size_t k = 0; k < claimed.size(); ++k) {
      if (claimed[k]) {continue;}
      const double sx = bin_slots_flat_[3 * k], sy = bin_slots_flat_[3 * k + 1], syaw = bin_slots_flat_[3 * k + 2];
      const double d = std::hypot(sx - x, sy - y);
      if (d > best_d) {continue;}
      const double cam_yaw = carrying_ ? yaw : (yaw + arm_q()[0]);
      if (std::abs(std::remainder(std::atan2(sy - y, sx - x) - cam_yaw, 2.0 * M_PI)) > transit_tag_fov_rad_) {continue;}
      if (std::abs(std::remainder(std::atan2(y - sy, x - sx) - (syaw + M_PI), 2.0 * M_PI)) > transit_tag_view_rad_) {
        continue;
      }
      best = static_cast<int>(k);
      best_d = d;
    }
    return best;
  }

  void transit_tags_off(const std::string & label)
  {
    if (!transit_cam_) {return;}
    transit_active_ = false;
    if (transit_owned_) {
      if (transit_cam_ == 'w') {set_rgbd(false);} else {set_pi_tags(false);}
    }
    std::string got;
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const int dn = near_reads(tid) - transit_n0_[tid];
      if (dn > 0) {got += (got.empty() ? "" : ", ") + std::string("tag ") + std::to_string(tid) + " +" + std::to_string(dn);}
    }
    char buf[200];
    if (transit_cam_ == 'p') {   // Pi frames are not counted here: tag messages from pi_camera_relay_node are
      std::snprintf(buf, sizeof(buf), "transit tag read off (pi, slot %d, %s): frames n/a, %d tag messages, ",
        transit_slot_, label.c_str(), pi_tag_msgs_.load() - transit_pi_msgs0_);
    } else {
      std::snprintf(buf, sizeof(buf), "transit tag read off (wrist, slot %d, %s): %d frames, %d sightings, ",
        transit_slot_, label.c_str(), transit_frames_, transit_sightings_);
    }
    emit_event("LOC3D", std::string(buf) + (got.empty() ? "no new reads" : "new reads " + got) + " | bins: " +
      bins_text());
    transit_cam_ = 0;
    transit_slot_ = -1;
  }

  void transit_tags_tick(const std::string & label)
  {
    if (!transit_tag_read_ || dry_run_ || bin_slots_flat_.size() < 3) {return;}
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw)) {return;}
    const double t = now().seconds();
    if (transit_prev_t_ > 0.0 && t > transit_prev_t_ + 0.02) {
      transit_turning_ = std::abs(std::remainder(yaw - transit_prev_yaw_, 2.0 * M_PI)) / (t - transit_prev_t_) >
        transit_max_turn_rate_;
    }
    if (t > transit_prev_t_ + 0.02 || t < transit_prev_t_) {transit_prev_t_ = t; transit_prev_yaw_ = yaw;}
    const int slot = transit_slot_in_view(x, y, yaw);
    const char cam = carrying_ ? 'p' : 'w';   // carrying: the item hides the wrist view, the arm is tucked high
    if (transit_cam_ && (slot < 0 || cam != transit_cam_)) {transit_tags_off(label);}
    if (slot >= 0 && !transit_cam_) {
      {
        std::lock_guard<std::mutex> lock(pi_sub_mutex_);
        transit_owned_ = cam == 'w' ? !frame_sub_ : !pi_tag_sub_;
      }
      if (cam == 'w') {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        wrist_tag_seq_ = latest_frame_seq_;   // no frame from before the leg
      }
      if (cam == 'w') {set_rgbd(true);} else {set_pi_tags(true);}
      transit_cam_ = cam;
      transit_slot_ = slot;
      transit_frames_ = transit_sightings_ = 0;
      transit_pi_msgs0_ = pi_tag_msgs_.load();
      for (int tid : {tag_can_, tag_pet_, tag_paper_}) {transit_n0_[tid] = near_reads(tid);}
      transit_active_ = true;
      char buf[200];
      std::snprintf(buf, sizeof(buf), "transit tag read on (%s) during %s: slot %d unread, %.0f mm ahead",
        cam == 'w' ? "wrist" : "pi", label.c_str(), slot,
        std::hypot(bin_slots_flat_[3 * slot] - x, bin_slots_flat_[3 * slot + 1] - y) * 1000);
      emit_event("LOC3D", buf);
    }
    if (transit_cam_ == 'w' && !transit_turning_) {new_wrist_frame_tags(transit_frames_, transit_sightings_);}
  }

  std::optional<BinPose> read_bin(int tid)
  {
    std::lock_guard<std::mutex> lock(bin_mutex_);
    const auto it = bins_.find(tid);
    if (it == bins_.end() || it->second.n == 0) {return std::nullopt;}
    const auto & b = it->second;
    return BinPose{b.sx / b.n, b.sy / b.n, std::atan2(b.ss, b.sc), b.n, BinSource::CLOSE_READ};
  }

  // slot index whose tag pose is within bin_slot_match_m of (x, y), or -1
  int slot_of(double x, double y)
  {
    std::lock_guard<std::mutex> slk(slot_mutex_);
    for (size_t i = 0; i + 2 < bin_slots_flat_.size(); i += 3) {
      if (std::hypot(x - bin_slots_flat_[i], y - bin_slots_flat_[i + 1]) < bin_slot_match_m_) {
        return static_cast<int>(i / 3);
      }
    }
    return -1;
  }

  std::optional<BinPose> inferred_bin(int tid)
  {
    std::vector<double> slots_snap;
    {
      std::lock_guard<std::mutex> slk(slot_mutex_);
      slots_snap = bin_slots_flat_;
    }
    const int nslots = static_cast<int>(slots_snap.size() / 3);
    if (nslots != 3) {return std::nullopt;}
    std::vector<bool> used(nslots, false);
    for (int other : {tag_can_, tag_pet_, tag_paper_}) {
      if (other == tid) {continue;}
      const int k = slot_known(other);
      if (k < 0 || used[k]) {return std::nullopt;}   // unread, off the slots, or two tags in one slot
      used[k] = true;
    }
    for (int k = 0; k < nslots; ++k) {
      if (!used[k]) {
        return BinPose{slots_snap[3 * k], slots_snap[3 * k + 1], slots_snap[3 * k + 2], 0,
          BinSource::INFERRED};
      }
    }
    return std::nullopt;
  }

  std::string bins_text()
  {
    std::string s;
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const auto b = known_bin(tid);
      char buf[96];
      if (b) {
        std::snprintf(buf, sizeof(buf), "%stag %d (%.0f, %.0f) mm %.0f deg %s%d", s.empty() ? "" : "; ", tid,
          b->x * 1000, b->y * 1000, b->yaw * 180.0 / M_PI, b->n > 0 ? "n=" : far_slot(tid) >= 0 ? "far slot " : "inferred slot ",
          b->n > 0 ? b->n : slot_of(b->x, b->y));
      } else {
        std::snprintf(buf, sizeof(buf), "%stag %d unseen", s.empty() ? "" : "; ", tid);
      }
      s += buf;
    }
    return s;
  }

  // depth search candidate on a known bin (the bin is 16 cm tall: inside the trash height band)
  // a depth candidate that is the bin itself: inside a bin whose tag was read up close (its 246 x 196 mm box +
  // bin_skip_margin_m, so trash just in front of it stays a candidate), else within bin_skip_radius_m of
  // a far-read / inferred bin (pose too rough for a box)
  int bin_at(double x, double y)
  {
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const auto b = known_bin(tid);
      if (!b) {continue;}
      const double c = std::cos(b->yaw), s = std::sin(b->yaw);
      const double cx = b->x - bin_center_from_tag_m_ * c, cy = b->y - bin_center_from_tag_m_ * s;
      if (b->n <= 0) {
        if (std::hypot(x - cx, y - cy) < bin_skip_radius_m_) {return tid;}
        continue;
      }
      const double along = (x - cx) * c + (y - cy) * s, across = -(x - cx) * s + (y - cy) * c;
      if (std::abs(along) <= 0.5 * bin_box_depth_m_ + bin_skip_margin_m_ &&
        std::abs(across) <= 0.5 * bin_box_length_m_ + bin_skip_margin_m_)
      {
        return tid;
      }
    }
    return -1;
  }

  int bin_at(double x, double y, double radius)
  {
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const auto b = known_bin(tid);
      // the tag is on the inner back wall: the bin centre is ~0.10 m back toward the opening
      if (b && std::hypot(x - (b->x - 0.10 * std::cos(b->yaw)), y - (b->y - 0.10 * std::sin(b->yaw))) <
        radius)
      {
        return tid;
      }
    }
    return -1;
  }

  // Look for the bin with `tid`: the slot look poses (nearest first), then turning in place at the search
  // viewpoints and the start pose. The Pi camera tags are read only while standing there (off while driving).
  // a failed look leg that ended within bin_look_accept_m: turn to the look heading (checked) and read there
  bool near_look(const std::vector<double> & look, const std::string & label)
  {
    double x = 0, y = 0, yaw = 0;
    if (abort_ || dropped_ || !map_pose(x, y, yaw)) {return false;}
    const double d = std::hypot(look[0] - x, look[1] - y);
    if (d > bin_look_accept_m_) {return false;}
    const double dyaw = std::remainder(look[2] - yaw, 2.0 * M_PI);
    bool turned = std::abs(dyaw) <= precise_yaw_tol_rad_;
    if (!turned && !rotation_lethal_hit(x, y)) {turned = spin_by(dyaw);}
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: Nav2 failed %.0f mm from the look pose, yaw off %.0f deg -> %s", label.c_str(),
      d * 1000, dyaw * 180.0 / M_PI, turned ? "read the tags here" : "cannot face the slot");
    emit_event("NAV", buf);
    return turned;
  }

  // Wrist-camera bin survey before the first pick: visit the bin look poses (nearest first) and read there until every
  // tag is known (read, or the slot left over by two read ones). Nothing is carried: the arm is free to look.
  void survey_bins()
  {
    // 1) the survey stop (V2): joint1 points the wrist camera at each slot's tag in turn
    if (bin_survey_xyyaw_.size() >= 3) {
      const std::vector<double> stop{bin_survey_xyyaw_[0], bin_survey_xyyaw_[1], bin_survey_xyyaw_[2]};
      bool here = run_nav_leg(stop, "survey_v2");
      double x = 0, y = 0, yaw = 0;
      if (!here && map_pose(x, y, yaw) && std::hypot(stop[0] - x, stop[1] - y) < 0.40) {
        emit_event("NAV", "survey_v2: not reached, reading from where it stopped");
        here = true;
      }
      if (here && map_pose(x, y, yaw)) {
        for (size_t i = 0; i + 2 < bin_slots_flat_.size() && !abort_; i += 3) {
          const auto mine = [&]() {   // already read up close in this slot
              for (int t : {tag_can_, tag_pet_, tag_paper_}) {
                const auto b = read_bin(t);
                if (b && slot_of(b->x, b->y) == static_cast<int>(i / 3)) {return true;}
              }
              return false;
            }();
          if (mine) {continue;}
          const double pan = std::remainder(std::atan2(bin_slots_flat_[i + 1] - y, bin_slots_flat_[i] - x) - yaw,
              2.0 * M_PI);
          char buf[120];
          std::snprintf(buf, sizeof(buf), "bin_survey: wrist camera to slot %zu (joint1 %+.0f deg)", i / 3,
            pan * 180.0 / M_PI);
          emit_event("SEARCH", buf);
          read_bin_tags(2.0, pan);
        }
      }
    }
    // 2) slots still not read up close: bin_survey_front_m straight in front of the tag (not the pocket slots: their
    // front is behind the divider; two read bins fix the third)
    for (size_t i = 0; i + 2 < bin_slots_flat_.size() && !abort_; i += 3) {
      const int k = static_cast<int>(i / 3);
      if (is_pocket_slot(k)) {continue;}
      int read_n = 0;
      bool mine = false;
      for (int t : {tag_can_, tag_pet_, tag_paper_}) {
        const auto b = read_bin(t);
        if (b) {++read_n; mine = mine || slot_of(b->x, b->y) == k;}
      }
      if (mine || read_n >= 3) {continue;}
      const double tx = bin_slots_flat_[i], ty = bin_slots_flat_[i + 1], tyaw = bin_slots_flat_[i + 2];
      const std::vector<double> front{tx - bin_survey_front_m_ * std::cos(tyaw), ty - bin_survey_front_m_ * std::sin(tyaw),
        tyaw};
      const std::string label = "bin_front_" + std::to_string(k);
      if (!run_nav_leg(front, label) && !near_look(front, label)) {continue;}
      read_bin_tags(2.5);
    }
    stow_arm_home(false);
    emit_event("LOC3D", "bin survey: " + bins_text());
  }

  // slot_stops: also drive to each unread slot's delivery stop (bin_nav_standoff_m in front of it) to read the tag
  // head-on; looks: the bin_look_xyyaw poses first (false when they were already tried in this lookup)
  std::optional<BinPose> find_bin(int tid, bool slot_stops = true, bool looks_first = true)
  {
    const auto cached = usable_bin(tid);
    const auto action = factrio_mission::bin_lookup_action(cached.has_value(), carrying_, !prepick_bin_slot_stops_);
    if (action == factrio_mission::BinLookupAction::USE_CACHED) {return cached;}
    if (action == factrio_mission::BinLookupAction::SEARCH_CARRIED) {
      // the empty-handed pre-pick lookup read only from the look poses: read the rest with the front Pi camera from
      // the slot stops, which are the delivery stops anyway (no extra trip in front of the bins with empty hands)
      emit_event("LOC3D", "bin tag " + std::to_string(tid) +
        " unread while carrying -> Pi-camera read at the slot stops (delivery stops) | bins: " + bins_text());
      looks_first = false;
      slot_stops = true;
    }
    if (action == factrio_mission::BinLookupAction::HOLD_CARRIED) {
      // A missing destination is a failed precondition, not permission to place on the floor.
      stop_base();
      abort_ = true;
      publish_hold();
      emit_event("HOLD_STOP", "bin tag " + std::to_string(tid) +
        " has no usable pose while carrying -> holding item; no floor release | bins: " + bins_text());
      return std::nullopt;
    }
    emit_event("LOC3D", "bin tag " + std::to_string(tid) +
      " has no usable pose -> search while empty-handed (a previous/deferred survey does not block lookup)");
    struct PiOff {MissionNode * n; ~PiOff() {n->set_pi_tags(false);}} pi_off{this};
    // relay start on the first subscriber: discovery + sensor + first frames at 3 Hz
    auto read_tags = [this](double s) {read_bin_tags(s);};
    std::vector<std::vector<double>> looks;
    for (size_t i = 0; i + 2 < bin_look_flat_.size(); i += 3) {
      looks.push_back({bin_look_flat_[i], bin_look_flat_[i + 1], bin_look_flat_[i + 2]});
    }
    double rx = 0, ry = 0, ryaw = 0;
    map_pose(rx, ry, ryaw);
    // looks[k] is in front of slot k: skip slots another read bin already stands in
    std::vector<int> order;
    for (size_t j = 0; j < looks.size(); ++j) {order.push_back(static_cast<int>(j));}
    std::sort(order.begin(), order.end(), [&looks, rx, ry](int a, int b) {
        return std::hypot(looks[a][0] - rx, looks[a][1] - ry) < std::hypot(looks[b][0] - rx, looks[b][1] - ry);
      });
    for (size_t j = 0; looks_first && j < order.size() && !abort_; ++j) {
      const int k = static_cast<size_t>(order[j]) < bin_look_slots_.size() ?
        static_cast<int>(bin_look_slots_[order[j]]) : order[j];
      const auto & look = looks[order[j]];
      bool taken = false;
      for (int other : {tag_can_, tag_pet_, tag_paper_}) {
        taken = taken || (other != tid && slot_known(other) == k);
      }
      if (taken) {continue;}
      set_pi_tags(false);
      const std::string look_label = "bin_look_" + std::to_string(k);
      if (!run_nav_leg(look, look_label) && !near_look(look, look_label)) {continue;}
      read_tags(2.5);
      if (auto b = usable_bin(tid)) {
        emit_event("LOC3D", "bin tag " + std::to_string(tid) + (b->n > 0 ? " found" : " = the slot left over") +
          " | bins: " + bins_text());
        return b;
      }
    }
    if (!slot_stops) {
      // the look poses missed tags 30/32 and the robot drove 5 mm up to the paper bin and
      // backed out 48 cm (111 s before the first pick) only to infer the can bin by elimination
      emit_event("LOC3D", "bin tag " + std::to_string(tid) + " not read from the look poses; slot stops skipped "
        "(prepick_bin_slot_stops false) | bins: " + bins_text());
      return std::nullopt;
    }
    // the look poses did not show it: read head-on from the delivery stop (bin_nav_standoff_m in front of the slot's
    // tag, facing it) of each slot no read tag claims, nearest first, before driving away to turn-in-place sites. Seen
    // obliquely a bin's side wall hides its inner tag (the PET bin was never read from the look
    // pose; the south slot has no look pose at all). The slot positions only locate the bays: the bins move a few
    // cm between runs, the delivery itself uses the tag read here.
    map_pose(rx, ry, ryaw);
    std::vector<std::vector<double>> stops;
    for (size_t i = 0; i + 2 < bin_slots_flat_.size(); i += 3) {
      const double syaw = bin_slots_flat_[i + 2];
      stops.push_back({bin_slots_flat_[i] - bin_nav_standoff_m_ * std::cos(syaw),
        bin_slots_flat_[i + 1] - bin_nav_standoff_m_ * std::sin(syaw), syaw});
    }
    std::vector<int> stop_order;
    for (size_t k = 0; k < stops.size(); ++k) {stop_order.push_back(static_cast<int>(k));}
    // Try non-pocket stops first: reading the other two slots settles the pocket slot by elimination without entering
    // the narrow pocket merely to look; only enter the pocket when it is the last unread candidate.
    std::sort(stop_order.begin(), stop_order.end(), [this, &stops, rx, ry](int a, int b) {
        const bool pa = is_pocket_slot(a), pb = is_pocket_slot(b);
        if (pa != pb) {return !pa;}
        return std::hypot(stops[a][0] - rx, stops[a][1] - ry) < std::hypot(stops[b][0] - rx, stops[b][1] - ry);
      });
    for (int k : stop_order) {
      if (abort_) {break;}
      // two other bins read on the way: this one is the slot left over, no need to enter its bay just to look
      if (auto b = usable_bin(tid)) {
        emit_event("LOC3D", "bin tag " + std::to_string(tid) + (b->n > 0 ? " found" : " = the slot left over") +
          " | bins: " + bins_text());
        return b;
      }
      bool taken = false;
      for (int other : {tag_can_, tag_pet_, tag_paper_}) {
        taken = taken || (other != tid && slot_known(other) == k);
      }
      if (taken) {continue;}
      set_pi_tags(false);
      const std::string stop_label = "bin_slot_" + std::to_string(k);
      const bool pocket = is_pocket_slot(k);
      const double sx = bin_slots_flat_[3 * k], sy = bin_slots_flat_[3 * k + 1], syaw = bin_slots_flat_[3 * k + 2];
      auto leave = [&]() {
          if (pocket) {
            pocket_exit(sx, sy, syaw, stop_label);
          } else {
            trail_retrace(stop_label, bin_exit_retrace_m_, "bin slot exit");
          }
        };
      if (pocket) {
        if (!pocket_enter(sx, sy, syaw, stop_label, k)) {continue;}
      } else if (!bin_stop_approach(sx, sy, syaw, stop_label)) {
        continue;
      }
      if (pocket && pocket_ctx_.side_place && !carrying_) {
        read_bin_tags(2.5, (pocket_open_side_ >= 0 ? 1.0 : -1.0) * (M_PI / 2.0));
      } else {
        read_tags(2.5);
      }
      set_pi_tags(false);
      if (auto b = usable_bin(tid)) {
        // delivered from here next if it is this slot (deliver_item reuses pocket_ctx_ when pocket); another slot: leave first
        if (slot_of(b->x, b->y) != k) {leave();}
        emit_event("LOC3D", "bin tag " + std::to_string(tid) + " found from slot " + std::to_string(k) + "'s stop" +
          " | bins: " + bins_text());
        return b;
      }
      // another bin stands here (or none read): leave the bay the way the robot came in
      leave();
    }
    emit_event("SEARCH", "bin tag " + std::to_string(tid) + " not at the slots | bins: " + bins_text());
    std::vector<std::vector<double>> sites{{}};   // {} = where the robot stands now
    for (size_t i = 0; i + 2 < search_viewpoints_flat_.size(); i += 3) {
      sites.push_back({search_viewpoints_flat_[i], search_viewpoints_flat_[i + 1], search_viewpoints_flat_[i + 2]});
    }
    sites.push_back(start_pose_);
    const double step = 2.0 * M_PI / std::max(1, bin_search_spin_steps_);
    for (size_t k = 0; k < sites.size() && !abort_; ++k) {
      const std::string label = "bin_search_" + std::to_string(k);
      set_pi_tags(false);
      if (!sites[k].empty() && !run_nav_leg(sites[k], label)) {continue;}
      emit_event("SEARCH", label + ": turning in place for bin tag " + std::to_string(tid));
      read_tags(1.5);
      for (int i = 0; i < bin_search_spin_steps_ && !abort_; ++i) {
        if (bin_tag_camera_ == "wrist") {read_bin_tags(1.0);} else {sleep_abortable(1.0);}   // tags while standing
        if (auto b = usable_bin(tid)) {
          emit_event("LOC3D", "bin tag " + std::to_string(tid) + " found | bins: " + bins_text());
          return b;
        }
        // Nav2 Spin (costmap-checked) after the turning circle is checked: the open-loop turn used before had no
        // collision check, and "where the robot stands now" can be next to a bin after a failed bin leg
        double x = 0, y = 0, yaw = 0;
        if (!map_pose(x, y, yaw) || rotation_lethal_hit(x, y) || !spin_by(step)) {
          emit_event("NAV", label + ": cannot turn here (turning circle / Spin) -> next site");
          break;
        }
      }
    }
    return usable_bin(tid);
  }

  // ------------------------------------------------------------------ gpt_action_node (cuRobo RAG arcs)

  // Send one instruction and wait for its /gpt_action/result. Returns the result string ("picked",
  // "placed_in_bin_verified", "hold_blocked", ..., "timeout", "unavailable", "aborted").
  std::string run_gpt_action(
    const std::string & instruction, double timeout_s, std::string & target_name,
    bool straight_trim_only = false)
  {
    target_name.clear();
    gpt_object_ = nlohmann::json::object();
    gpt_place_check_ = nlohmann::json::object();
    gpt_reject_reason_.clear();
    if (!gpt_action_running()) {
      emit_event("FAIL", "gpt_action_node not running (no /gpt_action/result publisher)");
      return "unavailable";
    }
    int64_t prefetch_id = -1;
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      prefetch_id = gpt_prefetch_id_;
    }
    const bool use_prefetch = prefetch_id >= 0 && instruction == gpt_pick_instruction_ && !straight_trim_only &&
      !gpt_place_xy_;
    if (prefetch_id >= 0 && !use_prefetch) {gpt_prefetch_drop("another gpt_action request: '" + instruction + "'");}
    std::string raw;
    bool cancelled = false;
    // a second send only when gpt_action answered "busy" (still finishing an older, cancelled request)
    for (int send = 0; send < (use_prefetch ? 3 : 2) && raw.empty(); ++send) {
      int64_t id = 0;
      if (send == 0 && use_prefetch) {
        // the held request already has GPT's answer (or is about to): release it; an early result (error /
        // hold timeout) is already in gpt_result_ under the same id
        {
          std::lock_guard<std::mutex> lock(gpt_mutex_);
          gpt_prefetch_id_ = -1;
          id = gpt_expect_id_ = prefetch_id;
        }
        std_msgs::msg::String go;
        go.data = nlohmann::json{{"go", id}}.dump();
        gpt_inst_pub_->publish(go);
        emit_event("VLA_ACT", "gpt_action go -> request " + std::to_string(id) + " (held during the re-check)");
        const auto timer = ros_timer();
        while (raw.empty()) {
          if ((abort_ || timer.expired(timeout_s)) && !cancelled) {
            gpt_cancel_pub_->publish(std_msgs::msg::Empty());
            cancelled = true;
          }
          if (cancelled && timer.expired(timeout_s + 10.0)) {break;}
          if (abort_ && cancelled && timer.wall() > 5.0) {break;}
          std::this_thread::sleep_for(100ms);
          std::lock_guard<std::mutex> lock(gpt_mutex_);
          raw = gpt_result_;
        }
        if (raw.empty() || cancelled || abort_) {break;}
        std::string r;
        try {
          r = nlohmann::json::parse(raw).value("result", "");
        } catch (const std::exception &) {}
        if (r != "busy" && r != "cancelled") {break;}
        // busy (an older request was still running) or released by its hold timeout: send it the normal way
        emit_event("VLA_ACT", "held request " + std::to_string(id) + " answered '" + r + "' -> sending it again");
        raw.clear();
        continue;
      }
      {
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        gpt_result_.clear();
        gpt_other_result_ = false;
        id = gpt_expect_id_ = ++gpt_next_id_;
      }
      std_msgs::msg::String m;
      nlohmann::json req{{"id", id}, {"text", instruction}};
      if (instruction == gpt_pick_instruction_) {
        req["mission_pick"] = true;
        req["cut_off_ok"] = gpt_cut_off_ok_;
      }
      if (straight_trim_only) {req["straight_trim_only"] = true;}
      if (gpt_reposition_ok_ && instruction == gpt_pick_instruction_) {req["reposition_ok"] = true;}
      if (gpt_place_xy_) {req["place_base_xy"] = {(*gpt_place_xy_)[0], (*gpt_place_xy_)[1]};}
      m.data = req.dump();
      gpt_inst_pub_->publish(m);
      emit_event("VLA_ACT", "gpt_action <- '" + instruction + "'" +
        (straight_trim_only ? " [straight_trim_only]" : "") + " (request " + std::to_string(id) + ")");
      // ROS time: the request includes arm / base motion that runs at the sim speed
      const auto timer = ros_timer();
      while (raw.empty()) {
        if ((abort_ || timer.expired(timeout_s)) && !cancelled) {
          gpt_cancel_pub_->publish(std_msgs::msg::Empty());
          cancelled = true;
        }
        if (cancelled && timer.expired(timeout_s + 10.0)) {break;}   // it never answered
        if (abort_ && cancelled && timer.wall() > 5.0) {break;}
        std::this_thread::sleep_for(100ms);
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        raw = gpt_result_;
      }
      if (raw.empty() || cancelled || abort_) {break;}
      std::string r;
      try {
        r = nlohmann::json::parse(raw).value("result", "");
      } catch (const std::exception &) {}
      if (r != "busy") {break;}
      raw.clear();
      emit_event("VLA_ACT", "gpt_action busy with an older request: cancel it, wait for its result, send again");
      gpt_cancel_pub_->publish(std_msgs::msg::Empty());
      const auto wait = ros_timer();
      while (!abort_ && !wait.expired(30.0)) {
        {
          std::lock_guard<std::mutex> lock(gpt_mutex_);
          if (gpt_other_result_) {break;}
        }
        std::this_thread::sleep_for(100ms);
      }
    }
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      gpt_last_completed_id_ = gpt_expect_id_;
      gpt_expect_id_ = -1;   // anything arriving now is late
    }
    if (raw.empty()) {
      emit_event("FAIL", "gpt_action gave no result for '" + instruction + "'");
      return abort_ ? "aborted" : "timeout";
    }
    std::string result = "bad_result";
    try {
      const auto j = nlohmann::json::parse(raw);
      result = j.value("result", "bad_result");
      target_name = j.value("target_name", "");
      gpt_object_ = j.value("object", nlohmann::json::object());
      gpt_reject_reason_ = j.value("reject_reason", "");
      gpt_place_check_ = j.value("place_check", nlohmann::json::object());
    } catch (const std::exception &) {}
    emit_event("VLA_ACT", "gpt_action -> " + result + (target_name.empty() ? "" : " (target '" + target_name + "')"));
    if (abort_) {return "aborted";}
    return cancelled ? "timeout" : result;
  }

  // Held gpt_action pick at the first look re-check posture q (gpt_prefetch_pick): GPT answers while the depth
  // re-check runs; run_gpt_action releases it, gpt_prefetch_drop cancels it. Nothing moves until the release.
  void gpt_prefetch_pick(const std::array<double, 4> & q)
  {
    if (!gpt_prefetch_pick_ || pick_backend_ != "gpt_action" || !gpt_action_running()) {return;}
    int64_t id = 0;
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      if (gpt_prefetch_id_ >= 0) {return;}
      gpt_result_.clear();
      gpt_other_result_ = false;
      id = gpt_expect_id_ = gpt_prefetch_id_ = ++gpt_next_id_;
    }
    gpt_prefetch_q_ = q;
    std_msgs::msg::String m;
    nlohmann::json req{{"id", id}, {"text", gpt_pick_instruction_}, {"hold", true}, {"mission_pick", true},
      {"cut_off_ok", gpt_cut_off_ok_}};
    if (gpt_reposition_ok_) {req["reposition_ok"] = true;}
    m.data = req.dump();
    gpt_inst_pub_->publish(m);
    emit_event("VLA_ACT", "gpt_action <- '" + gpt_pick_instruction_ + "' [held until the depth re-check] (request " +
      std::to_string(id) + ")");
  }

  // Cancel a held pick request that will not be used; waits (<= 10 s) for its result so gpt_action is free again.
  void gpt_prefetch_drop(const std::string & why)
  {
    int64_t id = -1;
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      id = gpt_prefetch_id_;
      gpt_prefetch_id_ = -1;
    }
    if (id < 0) {return;}
    gpt_cancel_pub_->publish(std_msgs::msg::Empty());
    std::string raw;
    const auto timer = ros_timer();
    while (raw.empty() && !timer.expired(10.0) && timer.wall() < 10.0) {
      std::this_thread::sleep_for(50ms);
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      raw = gpt_result_;
    }
    std::string r = "no result within 10 s";
    try {
      if (!raw.empty()) {r = nlohmann::json::parse(raw).value("result", "?");}
    } catch (const std::exception &) {}
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      gpt_expect_id_ = -1;
    }
    emit_event("VLA_ACT", "held gpt_action request " + std::to_string(id) + " cancelled (" + why + "): " + r);
  }

  // gripper position within 2 mm of grip_m; when require_fresh=true, requires a post-command /joint_states sample
  bool wait_gripper_reached(
    double grip_m, double timeout_s, bool require_fresh = false, uint64_t min_seq_exclusive = 0)
  {
    if (dry_run_) {return true;}
    uint64_t seq_floor = min_seq_exclusive;
    if (require_fresh && seq_floor == 0) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      seq_floor = gripper_seq_;
    }
    const auto timer = ros_timer();
    while (!abort_ && !timer.expired(timeout_s)) {
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!require_fresh && !gripper_seen_) {return true;}
        if (gripper_seen_ && (!require_fresh || gripper_seq_ > seq_floor) &&
          std::abs(gripper_pos_m_ - grip_m) < 0.002)
        {
          return true;
        }
      }
      std::this_thread::sleep_for(20ms);
    }
    return false;
  }

  // gpt_action pick mapped onto run_vla_phase's outcomes (DONE / HOLD / ABORT / anything else = retry)
  std::string run_gpt_pick()
  {
    std::string target_name;
    const std::string r = run_gpt_action(gpt_pick_instruction_, gpt_pick_timeout_s_, target_name);
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!target_name.empty()) {
        latest_detected_class_ = target_name;
      }
      if (r == "picked" && gpt_object_.is_object()) {
        latest_gpt_width_class_ = gpt_object_.value("width_class", "");
      }
    }
    if (r == "aborted") {return "ABORT";}
    if (r == "picked") {return "DONE";}
    if (r == "hold_blocked" || r == "not_found") {return "HOLD";}
    return r;
  }

  static std::string class_word_for_tag(int tid, int can, int paper)
  {
    return tid == can ? "캔" : tid == paper ? "종이팩" : "페트병";
  }

  // On-demand front Pi-camera tag subscription: the relay runs the sensor + AprilTag detection only while
  // someone subscribes (0 CPU / 0 Wi-Fi during search and pick). On while the robot looks at bins.
  void set_rgbd(bool on)
  {
    if (on && carrying_) {   // never look through the wrist D435 with an item in the gripper (it fills the view)
      emit_event("LOC3D", "wrist camera not turned on: carrying an item");
      return;
    }
    std::lock_guard<std::mutex> lock(pi_sub_mutex_);
    if (!on) {
      frame_sub_.reset();
      return;
    }
    if (frame_sub_) {return;}
    frame_sub_ = create_subscription<factrio_interfaces::msg::RgbdFrame>(
      "/rgbd/frame", rclcpp::QoS(1).best_effort(),
      [this](factrio_interfaces::msg::RgbdFrame::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_frame_ = msg;
        latest_frame_seq_++;
      });
  }

  // Pi-camera tag read for s seconds that first waits (<= pi_tag_connect_s) until /pi_cam/bin_tag_pose has a matched
  // publisher: the relay streams only once our subscription reaches it, and right after a robot bringup that took
  // longer than the whole 3 s read (no tag read, the lookup drove to bin_look_0 by the divider
  // and hit it). Returns the tag messages received.
  int pi_tag_read(double s, const std::string & where)
  {
    set_pi_tags(true);
    const auto t_conn = ros_timer();
    size_t pubs = 0;
    while (!abort_ && !t_conn.expired(pi_tag_connect_s_)) {
      {
        std::lock_guard<std::mutex> lock(pi_sub_mutex_);
        pubs = pi_tag_sub_ ? pi_tag_sub_->get_publisher_count() : 0;
      }
      if (pubs > 0) {break;}
      std::this_thread::sleep_for(100ms);
    }
    const double waited = t_conn.elapsed();
    const int m0 = pi_tag_msgs_.load();
    if (pubs > 0) {sleep_abortable(s);}
    set_pi_tags(false);
    const int msgs = pi_tag_msgs_.load() - m0;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: Pi-camera tag read %s (waited %.1f s for the publisher), %.1f s, %d tag messages",
      where.c_str(), pubs > 0 ? "connected" : "NOT connected", waited, pubs > 0 ? s : 0.0, msgs);
    emit_event("LOC3D", std::string(buf) + " | bins: " + bins_text());
    return msgs;
  }

  void set_pi_tags(bool on)
  {
    std::lock_guard<std::mutex> lock(pi_sub_mutex_);
    if (!on) {
      pi_tag_sub_.reset();
      return;
    }
    if (pi_tag_sub_) {return;}
    pi_tag_sub_ = create_subscription<factrio_interfaces::msg::ObjectPose>(
      "/pi_cam/bin_tag_pose", rclcpp::QoS(5).best_effort(),
      [this](factrio_interfaces::msg::ObjectPose::ConstSharedPtr msg) {
        ++pi_tag_msgs_;
        int tid = -1;
        if (msg->class_name.find("can") != std::string::npos || msg->run_id.find("30") != std::string::npos) {
          tid = tag_can_;
        } else if (msg->class_name.find("pet") != std::string::npos || msg->run_id.find("31") != std::string::npos) {
          tid = tag_pet_;
        } else if (msg->class_name.find("paper") != std::string::npos || msg->run_id.find("32") != std::string::npos) {
          tid = tag_paper_;
        }
        if (tid > 0) {
          uint64_t cur_gen = 0;
          {
            std::lock_guard<std::mutex> lock(bin_mutex_);
            cur_gen = ++bin_forget_gen_[tid] - 1;
            --bin_forget_gen_[tid];
            if (cur_gen == 0) {
              bin_forget_gen_[tid] = 1;
              cur_gen = 1;
            }
          }
          double xb = msg->pose.pose.position.x;
          double yb = msg->pose.pose.position.y;
          if (msg->camera_point.header.frame_id == "pi_camera_optical_frame") {
            correct_pi_cam_base_xy(xb, yb);
          }
          bool have_od = false;
          std::array<double, 2> pos_od{0.0, 0.0};
          try {
            const auto t_ob = tf_buffer_->lookupTransform("odom", "base_link", msg->header.stamp);
            const double oyaw = yaw_of(t_ob.transform.rotation);
            pos_od[0] = t_ob.transform.translation.x + std::cos(oyaw) * xb - std::sin(oyaw) * yb;
            pos_od[1] = t_ob.transform.translation.y + std::sin(oyaw) * xb + std::cos(oyaw) * yb;
            have_od = true;
          } catch (const tf2::TransformException &) {
            double ox = 0.0, oy = 0.0, oyaw = 0.0;
            if (is_base_settled(0.25) && odom_pose(ox, oy, oyaw)) {
              pos_od[0] = ox + std::cos(oyaw) * xb - std::sin(oyaw) * yb;
              pos_od[1] = oy + std::sin(oyaw) * xb + std::cos(oyaw) * yb;
              have_od = true;
            }
          }
          {
            std::lock_guard<std::mutex> lock(pi_tag_mutex_);
            latest_pi_tags_[tid] = {
              {xb, yb, msg->pose.pose.position.z},
              pos_od,
              have_od,
              cur_gen,
              std::chrono::steady_clock::now()};
          }
          register_bin_tag(tid, *msg, -1.0, cur_gen);
        }
      });
  }

  bool align_and_drop_into_bin(
    int desired_tag_id,
    const std::optional<std::array<double, 2>> & bin_place_xy,
    rclcpp::Time & release_done_stamp_out)
  {
    set_pi_tags(true);
    // the relay opens the sensor on this subscription: discovery + device start + first frame at 3 Hz
    sleep_ros(1.2);

    auto query_tag = [this, desired_tag_id]() -> std::optional<std::array<double, 3>> {
        auto pi_obs = detect_pi_bin_tag_in_base(desired_tag_id);
        if (pi_obs.has_value()) {return pi_obs;}
        return detect_apriltag_in_base(desired_tag_id);
      };

    std::optional<std::array<double, 3>> tag_pos = query_tag();
    // If tag not immediately visible and dock arrival wasn't already confirmed, scan gently only outside narrow pockets
    if (!tag_pos.has_value() && pocket_ctx_.state == PocketState::OUTSIDE) {
      const std::array<double, 3> scan_wz{0.35, -0.35, 0.35};
      const std::array<double, 3> scan_dur{1.1, 2.2, 1.1};
      for (size_t s = 0; s < scan_wz.size() && !tag_pos.has_value() && !abort_; ++s) {
        drive_base_open_loop(0.0, scan_wz[s], scan_dur[s]);
        sleep_ros(0.25);
        tag_pos = query_tag();
      }
    }

    if (tag_pos.has_value() && pocket_ctx_.state == PocketState::OUTSIDE) {
      for (int pass = 0; pass < 2 && tag_pos.has_value() && !abort_; ++pass) {
        const double yaw_err = std::atan2(tag_pos.value()[1], std::max(0.15, tag_pos.value()[0]));
        if (std::abs(yaw_err) > 0.03) {
          const double w = std::copysign(0.32, yaw_err);
          drive_base_open_loop(0.0, w, std::min(2.2, std::abs(yaw_err) / 0.32));
          sleep_ros(0.2);
        }
        tag_pos = query_tag();
        if (!tag_pos.has_value()) {break;}
        // `tag_standoff_m_` = 0.33 m from inner back-wall tag places the 196mm-deep bin center at x ~ 0.235 m!
        const double dist_err = tag_pos.value()[0] - tag_standoff_m_;
        if (std::abs(dist_err) > 0.012) {
          const double v = std::copysign(0.06, dist_err);
          drive_base_open_loop(v, 0.0, std::min(3.0, std::abs(dist_err) / 0.06));
          sleep_ros(0.2);
        }
        tag_pos = query_tag();
      }
    }

    // Require measured dock arrival + joint-1 radial reachability `[0.17, 0.345] m` before releasing item!
    double drop_j1 = 0.0;
    bool dock_reachable = false;
    if (tag_pos.has_value() && tag_pos->at(0) >= 0.22 && tag_pos->at(0) <= 0.44 && std::abs(tag_pos->at(1)) <= 0.12) {
      const double bx_c = tag_pos->at(0) - bin_center_from_tag_m_;
      const double by_c = tag_pos->at(1);
      const double rx_j1 = bx_c - arm_joint1_x_m_;
      const double r_j1 = std::hypot(rx_j1, by_c);
      const double y_j1 = std::atan2(by_c, rx_j1);
      if (r_j1 >= 0.17 && r_j1 <= 0.345 && std::abs(y_j1) <= 1.85) {
        drop_j1 = y_j1;
        dock_reachable = true;
      }
    } else if (deliver_reached_bin_slot_) {
      if (bin_place_xy.has_value()) {
        const double rx_j1 = (*bin_place_xy)[0] - arm_joint1_x_m_;
        const double ry_j1 = (*bin_place_xy)[1];
        const double r_j1 = std::hypot(rx_j1, ry_j1);
        const double y_j1 = std::atan2(ry_j1, rx_j1);
        if (r_j1 >= 0.17 && r_j1 <= 0.345 && std::abs(y_j1) <= 1.85) {
          drop_j1 = y_j1;
          dock_reachable = true;
        }
      } else if (const auto b = known_bin(desired_tag_id)) {
        double rx = 0.0, ry = 0.0, ryaw = 0.0;
        if (map_pose(rx, ry, ryaw)) {
          const double cx = b->x - bin_center_from_tag_m_ * std::cos(b->yaw);
          const double cy = b->y - bin_center_from_tag_m_ * std::sin(b->yaw);
          const double dx = cx - rx, dy = cy - ry;
          const double bx_c = std::cos(ryaw) * dx + std::sin(ryaw) * dy;
          const double by_c = -std::sin(ryaw) * dx + std::cos(ryaw) * dy;
          const double r_j1 = std::hypot(bx_c - arm_joint1_x_m_, by_c);
          const double y_j1 = std::atan2(by_c, bx_c - arm_joint1_x_m_);
          if (r_j1 >= 0.17 && r_j1 <= 0.345 && std::abs(y_j1) <= 1.85) {
            drop_j1 = y_j1;
            dock_reachable = true;
          }
        }
      }
    }

    if (!dock_reachable && !dry_run_) {
      set_pi_tags(false);
      emit_event(
        "FAIL",
        "mission bin place tag=" + std::to_string(desired_tag_id) +
        " refused: dock arrival / arm reachability unconfirmed -> keeping item held");
      return false;
    }

    // Graceful over-lip bin placement -> verified FJT arrival at low release pose -> gripper-only FJT open -> settle!
    emit_event("PICK", "graceful over-lip place into bin (tag=" + std::to_string(desired_tag_id) + ")");
    if (!dry_run_) {
      // Keep squeeze torque commanded during dome & low-well approach
      trajectory_msgs::msg::JointTrajectory grip_t;
      grip_t.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gpt;
      gpt.positions = {gripper_close_m_};
      gpt.time_from_start = rclcpp::Duration::from_seconds(0.08);
      grip_t.points.push_back(gpt);
      gripper_pub_->publish(grip_t);

      int64_t dome_floor_ns = 0;
      const std::array<double, 4> q_dome{drop_j1, -0.18, 0.42, 0.56};
      if (!execute_verified_arm_fjt("mission_bin_high_dome", q_dome, 0.85, 0.14, dome_floor_ns)) {
        set_pi_tags(false);
        emit_event(
          "FAIL",
          "mission bin place tag=" + std::to_string(desired_tag_id) +
          " refused: high-dome over-lip arrival unconfirmed -> keeping item held");
        return false;
      }
      int64_t well_floor_ns = 0;
      const std::array<double, 4> q_well{drop_j1, 0.24, 0.14, 0.52};
      if (!execute_verified_arm_fjt("mission_bin_low_well", q_well, 0.80, 0.12, well_floor_ns)) {
        set_pi_tags(false);
        int64_t rec_dome_ns = 0;
        int64_t rec_carry_ns = 0;
        const bool safe_retract =
          !arm_motion_inhibited_until_fjt_clear_.load() &&
          execute_verified_arm_fjt("mission_bin_abort_retract_dome", q_dome, 0.85, 0.14, rec_dome_ns) &&
          execute_verified_arm_fjt("mission_bin_abort_retract_carry", kCarryPose, 0.95, 0.14, rec_carry_ns);
        if (!safe_retract) {
          uncertain_low_release_latched_.store(true);
          abort_ = true;
          publish_hold();
          stop_base();
          emit_event(
            "HOLD_STOP",
            "mission bin place tag=" + std::to_string(desired_tag_id) +
            " low-well descent failed without confirmed retreat-safe carry pose -> holding arm and base");
          return false;
        }
        emit_event(
          "FAIL",
          "mission bin place tag=" + std::to_string(desired_tag_id) +
          " refused: low-well release pose arrival unconfirmed (retracted safely to carry, keeping item held)");
        return false;
      }
      if (!execute_verified_gripper_open("mission_bin_release", 0.60)) {
        set_pi_tags(false);
        uncertain_low_release_latched_.store(true);
        abort_ = true;
        publish_hold();
        stop_base();
        emit_event(
          "HOLD_STOP",
          "mission bin place tag=" + std::to_string(desired_tag_id) +
          " uncertain release: controller-acknowledged gripper-open unconfirmed at low well -> holding arm and base");
        return false;
      }
    }
    carrying_ = false;
    sleep_ros(0.30);   // let released item settle on bin floor before stamping release completion!
    release_done_stamp_out = now();
    set_rgbd(true);
    move_arm_and_gripper({drop_j1, -0.18, 0.42, 0.56}, gripper_open_m_, 0.75); // vertical liftoff out of bin well
    move_arm_and_gripper({0.0169, -0.9173, 0.5952, 0.9403}, gripper_open_m_, 0.90);  // unobstructed `pose_look`!
    set_pi_tags(false);
    return true;
  }

  // Requires verified retreat-safe vertical extraction out of the bin well + verified stationary arrival at
  // `kCarryPose` before `uncertain_low_release_latched_` can EVER be cleared on a subsequent `/mission/start`.
  // Keeping `/mission/hold == true` throughout prevents any base reverse or Nav2 motion while the arm is in/near the bin.
  bool recover_from_uncertain_low_release_hold()
  {
    if (dry_run_) {
      uncertain_low_release_latched_.store(false);
      publish_hold();
      return true;
    }
    stop_base();
    publish_hold();
    if (!ensure_no_unresolved_arm_fjt(2.5)) {
      emit_event(
        "HOLD_STOP",
        "mission restart blocked: prior FollowJointTrajectory goal still unresolved -> keeping low-well hold latched");
      return false;
    }
    const auto check_t0 = std::chrono::steady_clock::now();
    const int64_t check_floor_ns = now().nanoseconds() - 50000000LL;
    if (!wait_fresh_arm_still(0.90, 0.12, 0.010, check_floor_ns)) {
      emit_event(
        "HOLD_STOP",
        "mission restart blocked: fresh stationary 4-joint reading unavailable -> keeping low-well hold latched");
      return false;
    }
    const auto q_cur = arm_q();
    const std::array<double, 4> kLookPose{0.0169, -0.9173, 0.5952, 0.9403};
    const bool already_retreat_safe =
      (q_cur[1] <= -0.55) &&
      ((max_abs_diff(q_cur, kCarryPose) <= 0.14 &&
      verify_fresh_arm_pose(kCarryPose, 0.14, check_t0, 0.35, check_floor_ns)) ||
      (max_abs_diff(q_cur, kLookPose) <= 0.14 &&
      verify_fresh_arm_pose(kLookPose, 0.14, check_t0, 0.35, check_floor_ns)));
    if (!already_retreat_safe) {
      const double safe_j1 = std::clamp(q_cur[0], -1.85, 1.85);
      const std::array<double, 4> q_dome{safe_j1, -0.18, 0.42, 0.56};
      int64_t dome_ns = 0;
      int64_t carry_ns = 0;
      const bool extracted_ok =
        execute_verified_arm_fjt("mission_low_well_restart_recover_dome", q_dome, 0.85, 0.14, dome_ns, true) &&
        execute_verified_arm_fjt("mission_low_well_restart_recover_carry", kCarryPose, 0.95, 0.14, carry_ns, true);
      if (!extracted_ok) {
        stop_base();
        publish_hold();
        emit_event(
          "HOLD_STOP",
          "mission restart blocked: retreat-safe carry extraction from low-well hold failed -> keeping arm and base held");
        return false;
      }
    }
    uncertain_low_release_latched_.store(false);
    publish_hold();
    emit_event("VERIFY", "mission restart: retreat-safe carry pose confirmed -> low-well hold released");
    return true;
  }

  void on_start(const std::string & instruction)
  {
    if (busy_.exchange(true)) {
      RCLCPP_WARN(get_logger(), "미션 실행 중 | 중복 시작 요청을 무시합니다.");
      return;
    }
    if (worker_.joinable()) {worker_.join();}
    abort_ = false;
    // Never clear `uncertain_low_release_latched_` here; if latched, keep `/mission/hold == true` until the worker
    // completes verified retreat-safe extraction to `kCarryPose` via `recover_from_uncertain_low_release_hold()`!
    publish_hold();
    vla_hold_ = false;
    vla_done_ = false;

    worker_ = std::thread([this, instruction]() {
        if (uncertain_low_release_latched_.load() && !recover_from_uncertain_low_release_hold()) {
          abort_ = true;
          publish_hold();
          stop_base();
          busy_ = false;
          return;
        }
        publish_hold();
        run_mission_loop(instruction);
        busy_ = false;
      });
  }

  // ------------------------------------------------------------------ Nav2 goal check vs floor trash

  struct TrashDisc {int id; double x, y, r;};

  // discs TrashMarkLayer draws (not picked / approaching / gone), minus `exclude_id` and bin-matched candidates
  // (the bin itself: tall, LiDAR sees it; bin goals are placed against it on purpose)
  std::vector<TrashDisc> trash_discs(int exclude_id)
  {
    std::vector<TrashDisc> out;
    for (const auto & t : registry()) {
      if (t.id == exclude_id || t.status == "picked" || t.status == "approaching" || t.status == "gone") {continue;}
      if (bin_at(t.position.x, t.position.y) >= 0) {continue;}
      const double half = 0.5 * std::max(t.length_m, t.width_m);
      const double r = std::max(std::isfinite(half) ? half : 0.0, goal_trash_min_radius_m_) + goal_trash_padding_m_;
      out.push_back({t.id, t.position.x, t.position.y, r});
    }
    return out;
  }

  // first disc the in-place rotation circle (circumscribed radius) at (x, y) would touch, or nullptr
  const TrashDisc * rotation_hit(const std::vector<TrashDisc> & discs, double x, double y) const
  {
    for (const auto & d : discs) {
      if (std::hypot(d.x - x, d.y - y) < d.r + circ_radius_m_ + goal_trash_margin_m_) {return &d;}
    }
    return nullptr;
  }

  // first disc the footprint rectangle at (x, y, yaw) would touch, or nullptr
  const TrashDisc * footprint_hit(const std::vector<TrashDisc> & discs, double x, double y, double yaw) const
  {
    const double c = std::cos(yaw), s = std::sin(yaw);
    for (const auto & d : discs) {
      const double lx = c * (d.x - x) + s * (d.y - y), ly = -s * (d.x - x) + c * (d.y - y);
      const double dx = lx - std::clamp(lx, footprint_[0], footprint_[1]);
      const double dy = ly - std::clamp(ly, footprint_[2], footprint_[3]);
      if (std::hypot(dx, dy) < d.r + goal_trash_margin_m_) {return &d;}
    }
    return nullptr;
  }

  // distance from (x, y) to the nearest occupied / unknown /map cell, capped at `limit`; `limit` without a map
  double wall_clearance(double x, double y, double limit)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!map_) {return limit;}
    const auto & info = map_->info;
    const double res = info.resolution;
    const double ox = info.origin.position.x, oy = info.origin.position.y;
    const double myaw = yaw_of(info.origin.orientation);
    const double cm = std::cos(myaw), sm = std::sin(myaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const double gx = cm * (x - ox) + sm * (y - oy), gy = -sm * (x - ox) + cm * (y - oy);
    const int ci = static_cast<int>(std::floor(gx / res)), cj = static_cast<int>(std::floor(gy / res));
    const int n = static_cast<int>(std::ceil(limit / res));
    double best = limit;
    for (int j = cj - n; j <= cj + n; ++j) {
      for (int i = ci - n; i <= ci + n; ++i) {
        const double d = std::hypot((i + 0.5) * res - gx, (j + 0.5) * res - gy);
        if (d >= best) {continue;}
        const bool outside = i < 0 || j < 0 || i >= w || j >= h;
        const int8_t v = outside ? -1 : map_->data[static_cast<size_t>(j) * w + i];
        if (v < 0 || v >= 65) {best = d;}
      }
    }
    return best;
  }

  // true when the footprint rectangle at (x, y, yaw), grown by goal_wall_margin_m, covers a lethal cell of the
  // global costmap (walls + LiDAR obstacles + trash discs; /map walls when no costmap has arrived). Nav2's
  // ValidatePath checks the full footprint at every path pose (max_cost 254): a goal whose side touches a lethal
  // cell makes every plan invalid at its last pose -> replanned every second, MPPI soft resets
  // (V2 moved next to a LiDAR obstacle that /map does not have).
  bool footprint_wall_hit(double x, double y, double yaw)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    const bool use_cm = static_cast<bool>(costmap_);
    const auto & grid = use_cm ? costmap_ : map_;
    if (!grid) {return false;}
    const auto & info = grid->info;
    const double res = info.resolution, step = 0.5 * res, m = goal_wall_margin_m_;
    const double ox = info.origin.position.x, oy = info.origin.position.y;
    const double myaw = yaw_of(info.origin.orientation), cm = std::cos(myaw), sm = std::sin(myaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const double c = std::cos(yaw), s = std::sin(yaw);
    for (double lx = footprint_[0] - m; lx <= footprint_[1] + m + 1e-9; lx += step) {
      for (double ly = footprint_[2] - m; ly <= footprint_[3] + m + 1e-9; ly += step) {
        const double wx = x + c * lx - s * ly, wy = y + s * lx + c * ly;
        const int i = static_cast<int>(std::floor((cm * (wx - ox) + sm * (wy - oy)) / res));
        const int j = static_cast<int>(std::floor((-sm * (wx - ox) + cm * (wy - oy)) / res));
        const int8_t v = (i < 0 || j < 0 || i >= w || j >= h) ? -1 : grid->data[static_cast<size_t>(j) * w + i];
        if (use_cm ? v >= 100 : (v < 0 || v >= 65)) {return true;}   // costmap 100 = LETHAL 254; unknown ignored
      }
    }
    return false;
  }

  // Same as footprint_wall_hit, but ignores lethal cells belonging to the target's own TrashMarkLayer disc `(ig_x, ig_y, ig_r)`
  // (used for the final glide / park pose `(px, py)` where `t` has already transitioned to `"approaching"`).
  bool footprint_wall_hit_except(double x, double y, double yaw, double ig_x, double ig_y, double ig_r)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    const bool use_cm = static_cast<bool>(costmap_);
    const auto & grid = use_cm ? costmap_ : map_;
    if (!grid) {return false;}
    const auto & info = grid->info;
    const double res = info.resolution, step = 0.5 * res, m = goal_wall_margin_m_;
    const double ox = info.origin.position.x, oy = info.origin.position.y;
    const double myaw = yaw_of(info.origin.orientation), cm = std::cos(myaw), sm = std::sin(myaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const double c = std::cos(yaw), s = std::sin(yaw);
    for (double lx = footprint_[0] - m; lx <= footprint_[1] + m + 1e-9; lx += step) {
      for (double ly = footprint_[2] - m; ly <= footprint_[3] + m + 1e-9; ly += step) {
        const double wx = x + c * lx - s * ly, wy = y + s * lx + c * ly;
        if (use_cm && std::hypot(wx - ig_x, wy - ig_y) <= ig_r) {continue;}
        const int i = static_cast<int>(std::floor((cm * (wx - ox) + sm * (wy - oy)) / res));
        const int j = static_cast<int>(std::floor((-sm * (wx - ox) + cm * (wy - oy)) / res));
        const int8_t v = (i < 0 || j < 0 || i >= w || j >= h) ? -1 : grid->data[static_cast<size_t>(j) * w + i];
        if (use_cm ? v >= 100 : (v < 0 || v >= 65)) {return true;}
      }
    }
    return false;
  }

  // true when the in-place rotation circle (circumscribed radius + goal_wall_margin_m) at (x, y) covers a lethal
  // global-costmap cell (wall / LiDAR obstacle). A forward-only robot that stops where it cannot turn has no way
  // out (target_1 approach point next to a LiDAR obstacle -> "no valid path" from there).
  // distance from (x, y) to the nearest lethal global-costmap cell (walls, LiDAR obstacles, trash), capped at
  // `limit`; `limit` without a costmap
  double lethal_clearance(double x, double y, double limit)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!costmap_) {return limit;}
    const auto & info = costmap_->info;
    const double res = info.resolution, ox = info.origin.position.x, oy = info.origin.position.y;
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const int ci = static_cast<int>(std::floor((x - ox) / res)), cj = static_cast<int>(std::floor((y - oy) / res));
    const int n = static_cast<int>(std::ceil(limit / res));
    double best = limit;
    for (int j = cj - n; j <= cj + n; ++j) {
      for (int i = ci - n; i <= ci + n; ++i) {
        const double d = std::hypot((i + 0.5) * res + ox - x, (j + 0.5) * res + oy - y);
        if (d >= best) {continue;}
        const bool outside = i < 0 || j < 0 || i >= w || j >= h;
        if (outside || costmap_->data[static_cast<size_t>(j) * w + i] >= 100) {best = d;}
      }
    }
    return best;
  }

  // footprint rectangle (+ pad) at (x, y, yaw) over a lethal global-costmap cell (walls, LiDAR obstacles, trash and
  // bin marks); sampled at half the costmap resolution
  bool footprint_lethal_hit(double x, double y, double yaw, double pad)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!costmap_) {return false;}
    const auto & info = costmap_->info;
    const double res = info.resolution, st = 0.5 * res;
    const double ox = info.origin.position.x, oy = info.origin.position.y, c = std::cos(yaw), s = std::sin(yaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    for (double u = footprint_[0] - pad; u <= footprint_[1] + pad + 1e-9; u += st) {
      for (double v = footprint_[2] - pad; v <= footprint_[3] + pad + 1e-9; v += st) {
        const int i = static_cast<int>(std::floor((x + c * u - s * v - ox) / res));
        const int j = static_cast<int>(std::floor((y + s * u + c * v - oy) / res));
        if (i < 0 || j < 0 || i >= w || j >= h) {continue;}
        if (costmap_->data[static_cast<size_t>(j) * w + i] >= 100) {return true;}
      }
    }
    return false;
  }

  // straight drive from (x0, y0) to (x1, y1) along its own heading: footprint clear of lethal cells every 3 cm
  bool straight_path_clear(double x0, double y0, double x1, double y1, double pad)
  {
    const double d = std::hypot(x1 - x0, y1 - y0), yaw = std::atan2(y1 - y0, x1 - x0);
    for (double t = 0.0; t <= d + 1e-9; t += 0.03) {
      if (footprint_lethal_hit(x0 + t / std::max(d, 1e-6) * (x1 - x0), y0 + t / std::max(d, 1e-6) * (y1 - y0), yaw, pad)) {
        return false;
      }
    }
    return true;
  }

  // the footprint itself swept from yaw0 through yaw0 + dyaw (every 3 deg) stays off lethal cells. The circle check
  // (rotation_lethal_hit) is the whole 360 deg sweep of the farthest corner; the real turns are <= 180 deg and the
  // robot turned in places that circle called blocked (south bay)
  bool sweep_clear(double x, double y, double yaw0, double dyaw, double pad)
  {
    const int n = std::max(1, static_cast<int>(std::ceil(std::abs(dyaw) / (3.0 * M_PI / 180.0))));
    for (int k = 0; k <= n; ++k) {
      if (footprint_lethal_hit(x, y, yaw0 + dyaw * k / n, pad)) {return false;}
    }
    return true;
  }

  // turn by dyaw where the swept footprint is clear: the mission's own odometry turn (Nav2 Spin's collision look-ahead
  // refused turns the robot makes); false when the sweep is blocked or the turn did not finish
  // short leg by the approach controller: it turns in place at the start (onto the point) and at the end (onto the
  // goal yaw); both sweeps must be clear, otherwise Nav2 plans the leg
  bool short_leg_turns_clear(double x, double y, double yaw, const std::vector<double> & goal)
  {
    const double d = std::hypot(goal[0] - x, goal[1] - y);
    const double head = d > 0.03 ? std::atan2(goal[1] - y, goal[0] - x) : yaw;
    return sweep_clear(x, y, yaw, std::remainder(head - yaw, 2.0 * M_PI), sweep_pad_m_) &&
           sweep_clear(goal[0], goal[1], head, std::remainder(goal[2] - head, 2.0 * M_PI), sweep_pad_m_);
  }

  bool checked_turn(double dyaw)
  {
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw) || !sweep_clear(x, y, yaw, dyaw, sweep_pad_m_)) {return false;}
    return turn_in_place(dyaw);
  }

  bool rotation_lethal_hit(double x, double y)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!costmap_) {return false;}
    const auto & info = costmap_->info;
    const double res = info.resolution, R = circ_radius_m_ + goal_wall_margin_m_;
    const double ox = info.origin.position.x, oy = info.origin.position.y;
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const int ci = static_cast<int>(std::floor((x - ox) / res)), cj = static_cast<int>(std::floor((y - oy) / res));
    const int n = static_cast<int>(std::ceil(R / res));
    for (int j = cj - n; j <= cj + n; ++j) {
      for (int i = ci - n; i <= ci + n; ++i) {
        if (i < 0 || j < 0 || i >= w || j >= h) {continue;}
        if (std::hypot((i + 0.5) * res + ox - x, (j + 0.5) * res + oy - y) > R) {continue;}
        if (costmap_->data[static_cast<size_t>(j) * w + i] >= 100) {return true;}
      }
    }
    return false;
  }

  // Goal as sent to Nav2, or nullopt when its body sits on trash / a wall and no clear pose is near.
  // A goal is clear when its rotation circle misses every trash disc and its footprint (at the goal yaw) misses
  // the /map walls. Otherwise the nearest clear pose within goal_shift_max_m is used: first one whose rotation
  // circle also clears the walls (can turn in place there), then one whose footprint only does.
  // `exclude_id`: the target being approached (its disc is off the costmap while approaching); `face`: re-aim a
  // moved goal at this point. Bin delivery goals (`bin_tag_*`) are fixed parking poses inside the walled bin bays: there
  // the in-place-turn requirement is skipped (it moved the can-bin stop 175 mm out of its bay),
  // only the footprint and trash checks apply.
  std::optional<std::vector<double>> clear_goal(
    const std::vector<double> & xyyaw, const std::string & label, int exclude_id,
    const geometry_msgs::msg::Point * face)
  {
    last_goal_shifted_ = false;
    if (!goal_trash_check_ || xyyaw.size() < 3) {return xyyaw;}
    const auto discs = trash_discs(exclude_id);
    const double x0 = xyyaw[0], y0 = xyyaw[1], yaw0 = xyyaw[2];
    const TrashDisc * hit = rotation_hit(discs, x0, y0);
    const bool wall0 = footprint_wall_hit(x0, y0, yaw0);
    // bin_look_* must turn to face the tags; delivery stops (bin_tag_*) and the same head-on stops used to read a slot
    // (bin_slot_*) sit inside the bays where nothing can turn: moved out of the bay the tag is hidden again
    const bool need_turn = label.rfind("bin_tag_", 0) != 0 && label.rfind("bin_slot_", 0) != 0 &&
      label.find("(side ") == std::string::npos;
    const bool turn0 = need_turn && rotation_lethal_hit(x0, y0);
    if (!hit && !wall0 && !turn0) {return xyyaw;}

    char why[160];
    if (hit) {
      std::snprintf(why, sizeof(why), "rotation circle %.0f mm touches trash #%d (%.0f, %.0f) r %.0f mm%s",
        circ_radius_m_ * 1000, hit->id, hit->x * 1000, hit->y * 1000, hit->r * 1000, wall0 ? ", footprint on lethal" : "");
    } else if (wall0) {
      std::snprintf(why, sizeof(why), "footprint (+%.0f mm) on a lethal costmap cell", goal_wall_margin_m_ * 1000);
    } else {
      std::snprintf(why, sizeof(why), "rotation circle %.0f mm on a lethal costmap cell (cannot turn there)",
        (circ_radius_m_ + goal_wall_margin_m_) * 1000);
    }
    const double rot_wall = circ_radius_m_ + goal_wall_margin_m_;
    const double min_face = pick_nav_standoff_m_ - 0.10;
    // Tag-reading poses keep their view of the tag: moved back along their heading up to goal_shift_max_m, forward up
    // to 8 cm, sideways at most 6 cm (169 mm sideways hid the PET bin's inner tag behind its side wall;
    // back-only found no pose next to trash). The pocket entry moves only along
    // its axis (sideways it would leave the straight line into the bay). Other goals: any direction.
    const bool view_goal = label.rfind("bin_look_", 0) == 0 || label.rfind("bin_slot_", 0) == 0 ||
      label.rfind("bin_stage_", 0) == 0 || label.rfind("bin_front_", 0) == 0 ||
      label == "bin_far_look";
    const bool pocket_goal = label.rfind("pocket_entry_", 0) == 0;
    // a pick goal on a lying item's axis: moved sideways the straight approach leaves the axis and the jaws no longer
    // span the item (re-approach goal moved 75 mm sideways -> arrived 16 deg off, rejected again).
    // Only back along the approach line, sideways at most 3 cm.
    const bool pick_axis_goal = axis_approach_now_ && face != nullptr;
    const bool axis_goal = pocket_goal || pick_axis_goal;
    const double dv_max = pick_axis_goal ? 0.031 : 0.061;
    std::vector<std::array<double, 3>> cands;   // x, y, shift
    if (view_goal || axis_goal) {
      const double c0 = std::cos(yaw0), s0 = std::sin(yaw0);
      for (double du = -goal_shift_max_m_; du <= 0.08 + 1e-6; du += 0.025) {
        // For pocket_entry_* (facing -90 deg south), small -dv/+dv (<= 5 cm west/east) clears the middle bin's 273 mm
        // turning circle (1.497 - 1.255 = 0.242 m -> at x=1.205 m, 0.292 m > 0.273 m!) while staying inside the bay mouth.
        for (double dv : {0.0, 0.03, -0.03, 0.06, -0.06, 0.09, -0.09}) {
          if ((axis_goal && std::abs(dv) > dv_max) || (std::abs(du) < 1e-6 && dv == 0.0)) {continue;}
          if (axis_goal && du > 1e-6) {continue;}   // never shift pocket_entry deeper into the bay!
          cands.push_back({x0 + du * c0 - dv * s0, y0 + du * s0 + dv * c0, std::hypot(du, 2.0 * dv)});
        }
      }
      std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) {return a[2] < b[2];});
    } else {
      for (double sh = 0.025; sh <= goal_shift_max_m_ + 1e-6; sh += 0.025) {
        for (int k = 0; k < 24; ++k) {
          const double a = k * M_PI / 12.0;
          cands.push_back({x0 + sh * std::cos(a), y0 + sh * std::sin(a), sh});
        }
      }
    }
    for (int pass = need_turn ? 0 : 1; pass < 2; ++pass) {   // 0: can also turn in place clear of walls, 1: footprint clear only
      for (const auto & cnd : cands) {
        const double x = cnd[0], y = cnd[1];
        if (rotation_hit(discs, x, y)) {continue;}
        if (face && std::hypot(face->x - x, face->y - y) < min_face) {continue;}
        const double yaw = face ? std::atan2(face->y - y, face->x - x) : yaw0;
        if (footprint_wall_hit(x, y, yaw)) {continue;}
        if (pass == 0 && (wall_clearance(x, y, rot_wall) < rot_wall - 1e-6 || rotation_lethal_hit(x, y))) {continue;}
        const double moved = std::hypot(x - x0, y - y0);
        char buf[320];
        std::snprintf(buf, sizeof(buf), "goal %s (%.0f, %.0f) mm: %s -> moved %.0f mm to (%.0f, %.0f) mm %.0f deg%s%s",
          label.c_str(), x0 * 1000, y0 * 1000, why, moved * 1000, x * 1000, y * 1000, yaw * 180.0 / M_PI,
          pass == 0 ? "" : " (no in-place turn clear of walls / obstacles there)",
          view_goal ? " (kept facing the tag)" : axis_goal ? " (along its axis)" : "");
        emit_event("NAV", buf, moved * 1000.0);
        last_goal_shifted_ = true;
        return std::vector<double>{x, y, yaw};
      }
    }
    char buf[320];
    const TrashDisc * fp = footprint_hit(discs, x0, y0, yaw0);
    if (fp || wall0) {
      std::snprintf(buf, sizeof(buf), "goal %s (%.0f, %.0f) mm: %s, footprint blocked, no clear pose within %.0f mm",
        label.c_str(), x0 * 1000, y0 * 1000, why, goal_shift_max_m_ * 1000);
      emit_event("FAIL", buf);
      return std::nullopt;
    }
    std::snprintf(buf, sizeof(buf), "goal %s (%.0f, %.0f) mm: %s, no clear pose within %.0f mm; sent as is",
      label.c_str(), x0 * 1000, y0 * 1000, why, goal_shift_max_m_ * 1000);
    emit_event("NAV", buf);
    return xyyaw;
  }

  // ------------------------------------------------------------------ limited reverse recovery

  // Band behind the footprint swept by backing up `dist`, base_footprint frame: x in [x0, x1], y in [y0, y1]
  struct Band {double x0, x1, y0, y1;};
  Band rear_band(double dist) const
  {
    return {footprint_[0] - dist - nav_reverse_margin_m_, footprint_[0],
      footprint_[2] - nav_reverse_margin_m_, footprint_[3] + nav_reverse_margin_m_};
  }

  // Band in front of the footprint swept by driving forward `dist`
  Band front_band(double dist) const
  {
    return {footprint_[1], footprint_[1] + dist + nav_reverse_margin_m_,
      footprint_[2] - nav_reverse_margin_m_, footprint_[3] + nav_reverse_margin_m_};
  }

  bool scan_fresh_unlocked(const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan,
    const std::chrono::steady_clock::time_point & rx, double max_age_s = -1.0)
  {
    if (!scan) {return false;}
    const double lim = max_age_s > 0.0 ? max_age_s : scan_max_age_s_;
    const bool sim = get_clock()->get_clock_type() == RCL_ROS_TIME && get_parameter("use_sim_time").as_bool();
    const double rx_age = std::chrono::duration<double>(std::chrono::steady_clock::now() - rx).count();
    if (!sim && (rx.time_since_epoch().count() == 0 || rx_age > scan_rx_timeout_s_)) {return false;}
    const double stamp_age = (now() - rclcpp::Time(scan->header.stamp)).seconds();
    return stamp_age >= -scan_future_tol_s_ && stamp_age <= lim;
  }

  // current /scan points inside the band; -1 when the scan is missing / stale / has no TF
  int scan_points_in(const Band & b)
  {
    sensor_msgs::msg::LaserScan::ConstSharedPtr scan;
    std::chrono::steady_clock::time_point rx;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      scan = scan_;
      rx = scan_rx_;
    }
    if (!scan_fresh_unlocked(scan, rx)) {return -1;}
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform("base_footprint", scan->header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return -1;
    }
    const double tx = tf.transform.translation.x, ty = tf.transform.translation.y;
    const double tyaw = yaw_of(tf.transform.rotation);
    int n = 0;
    for (size_t k = 0; k < scan->ranges.size(); ++k) {
      const double r = scan->ranges[k];
      if (!std::isfinite(r) || r < scan->range_min || r > scan->range_max) {continue;}
      const double a = tyaw + scan->angle_min + k * scan->angle_increment;
      const double x = tx + r * std::cos(a), y = ty + r * std::sin(a);
      if (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) {++n;}
    }
    return n;
  }

  // why backing up `dist` from map pose (x, y, yaw) is not allowed; empty = clear
  std::string rear_blocked(double x, double y, double yaw, double dist)
  {
    return band_blocked(x, y, yaw, rear_band(dist), "behind");
  }

  // why the swept band `b` (base_footprint frame) at map pose (x, y, yaw) is not free; empty = clear
  std::string band_blocked(
    double x, double y, double yaw, const Band & b, const std::string & where, int exclude_id = -1)
  {
    const double c = std::cos(yaw), s = std::sin(yaw);
    // known trash, including the one being approached unless explicitly excluded (handoff band stops before it)
    for (const auto & t : registry()) {
      if (t.id == exclude_id || t.status == "picked" || t.status == "gone") {continue;}
      const double lx = c * (t.position.x - x) + s * (t.position.y - y);
      const double ly = -s * (t.position.x - x) + c * (t.position.y - y);
      const double half = 0.5 * std::max(t.length_m, t.width_m);
      const double r = std::max(std::isfinite(half) ? half : 0.0, goal_trash_min_radius_m_) + goal_trash_padding_m_;
      if (std::hypot(lx - std::clamp(lx, b.x0, b.x1), ly - std::clamp(ly, b.y0, b.y1)) < r) {
        return "trash #" + std::to_string(t.id) + " " + where;
      }
    }
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (!map_) {return "no /map";}
      const auto & info = map_->info;
      const double res = info.resolution, step = 0.5 * res;
      const double ox = info.origin.position.x, oy = info.origin.position.y;
      const double myaw = yaw_of(info.origin.orientation), cm = std::cos(myaw), sm = std::sin(myaw);
      const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
      for (double lx = b.x0; lx <= b.x1 + 1e-9; lx += step) {
        for (double ly = b.y0; ly <= b.y1 + 1e-9; ly += step) {
          const double wx = x + c * lx - s * ly, wy = y + s * lx + c * ly;
          const int i = static_cast<int>(std::floor((cm * (wx - ox) + sm * (wy - oy)) / res));
          const int j = static_cast<int>(std::floor((-sm * (wx - ox) + cm * (wy - oy)) / res));
          const int8_t v = (i < 0 || j < 0 || i >= w || j >= h) ? -1 : map_->data[static_cast<size_t>(j) * w + i];
          if (v < 0 || v >= 65) {return "map wall / unknown " + where;}
        }
      }
    }
    const int n = scan_points_in(b);
    if (n < 0) {return "no fresh /scan";}
    if (n > 0) {return std::to_string(n) + " /scan points " + where;}
    return "";
  }

  // check global-costmap lethal cells (incl. registered bin boxes & LiDAR marks) inside `b`, ignoring cells belonging
  // to the target disc at (ex_x, ex_y) of radius ex_r
  bool costmap_band_hit_excluding(
    double x, double y, double yaw, const Band & b, double ex_x, double ex_y, double ex_r)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!costmap_) {return false;}
    const auto & info = costmap_->info;
    const double res = info.resolution, step = 0.5 * res;
    const double ox = info.origin.position.x, oy = info.origin.position.y, c = std::cos(yaw), s = std::sin(yaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    for (double lx = b.x0; lx <= b.x1 + 1e-9; lx += step) {
      for (double ly = b.y0; ly <= b.y1 + 1e-9; ly += step) {
        const double wx = x + c * lx - s * ly, wy = y + s * lx + c * ly;
        if (std::hypot(wx - ex_x, wy - ex_y) <= ex_r) {continue;}
        const int i = static_cast<int>(std::floor((wx - ox) / res));
        const int j = static_cast<int>(std::floor((wy - oy) / res));
        if (i < 0 || j < 0 || i >= w || j >= h) {continue;}
        if (costmap_->data[static_cast<size_t>(j) * w + i] >= 100) {return true;}
      }
    }
    return false;
  }

  bool odom_pose(double & x, double & y, double & yaw)
  {
    try {
      const auto t = tf_buffer_->lookupTransform("odom", "base_footprint", tf2::TimePointZero);
      x = t.transform.translation.x;
      y = t.transform.translation.y;
      yaw = yaw_of(t.transform.rotation);
      return true;
    } catch (const tf2::TransformException &) {
      return false;
    }
  }

  // 10 Hz while carrying a picked item to the bin: the gripper closing fully means the item slipped out on the
  // way (bottle held after the retrace, gone at the bin). Remember where it happened.
  void check_carry()
  {
    if (!carrying_ || dropped_) {return;}
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!gripper_seen_ || gripper_pos_m_ > empty_below_m_unlocked()) {return;}
    }
    double x = 0, y = 0, yaw = 0;
    map_pose(x, y, yaw);
    drop_x_ = x;
    drop_y_ = y;
    dropped_ = true;
    carrying_ = false;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "carried item dropped at robot (%.0f, %.0f) mm, %s", x * 1000, y * 1000,
      gripper_text().c_str());
    emit_event("PICK", buf);
  }

  // a candidate in the registry within r of (x, y)
  bool candidate_near(double x, double y, double r)
  {
    for (const auto & t : registry()) {
      if (t.status == "candidate" && std::hypot(t.position.x - x, t.position.y - y) <= r) {return true;}
    }
    return false;
  }

  // Densest cluster of current /scan points within r of (cx, cy) that is not a /map wall, a known bin or a
  // registered trash item: a tall item that fell over there (a standing PET bottle reaches the 142 mm scan plane).
  std::optional<std::array<double, 2>> unmapped_scan_cluster(double cx, double cy, double r)
  {
    sensor_msgs::msg::LaserScan::ConstSharedPtr scan;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      scan = scan_;
    }
    if (!scan) {return std::nullopt;}
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform("map", scan->header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    }
    const double tx = tf.transform.translation.x, ty = tf.transform.translation.y;
    const double tyaw = yaw_of(tf.transform.rotation);
    const auto known = registry();
    std::vector<std::array<double, 2>> pts;
    for (size_t k = 0; k < scan->ranges.size(); ++k) {
      const double rr = scan->ranges[k];
      if (!std::isfinite(rr) || rr < 0.15 || rr > scan->range_max) {continue;}   // < 15 cm: own arm / item
      const double a = tyaw + scan->angle_min + k * scan->angle_increment;
      const double x = tx + rr * std::cos(a), y = ty + rr * std::sin(a);
      if (std::hypot(x - cx, y - cy) > r || bin_at(x, y) >= 0 || wall_clearance(x, y, 0.10) < 0.10) {continue;}
      bool is_known = false;
      for (const auto & t : known) {
        if (t.status != "gone" && std::hypot(t.position.x - x, t.position.y - y) < 0.12) {is_known = true; break;}
      }
      if (!is_known) {pts.push_back({x, y});}
    }
    std::optional<std::array<double, 2>> best;
    size_t best_n = 2;   // at least 3 returns
    for (const auto & p : pts) {
      double sx = 0, sy = 0;
      size_t n = 0;
      for (const auto & q : pts) {
        if (std::hypot(q[0] - p[0], q[1] - p[1]) < 0.06) {sx += q[0]; sy += q[1]; ++n;}
      }
      if (n > best_n) {best_n = n; best = std::array<double, 2>{sx / n, sy / n};}
    }
    return best;
  }

  // Item lost while carrying: find it again and put it back into the registry (costmap disc + pick candidate),
  // then the pick loop continues; not counted as collected. 1) V2 scan postures here (front +-75 deg); 2) else a
  // new LiDAR cluster near the drop point (a tall item standing up) -> drive 0.45 m in front of it, look capture;
  // 3) else turn 180 deg and scan again (a low item behind the robot).
  // Bin unreachable while holding: put the item down gently right in front (gpt_action floor place, never a
  // raw gripper open mid-drive), then the drop re-search registers it again where it now lies.
  void set_item_down(const std::string & label, const factrio_interfaces::msg::TrashTarget & t,
    std::optional<double> side_yaw = std::nullopt)
  {
    if (side_yaw) {
      // beside the robot with the arm only (joint1 at side_yaw, 0.285 m out), the base does not turn
      const double bx = kJoint1X + kAsideReach * std::cos(*side_yaw), by = kAsideReach * std::sin(*side_yaw);
      carrying_ = false;
      gpt_place_xy_ = std::array<double, 2>{bx, by};
      std::string unused;
      const std::string r = run_gpt_action("옆 바닥에 조심히 내려놔", gpt_place_timeout_s_, unused);
      gpt_place_xy_.reset();
      double x = 0, y = 0, yaw = 0;
      map_pose(x, y, yaw);
      drop_x_ = x + std::cos(yaw) * bx - std::sin(yaw) * by;
      drop_y_ = y + std::sin(yaw) * bx + std::cos(yaw) * by;
      char buf[220];
      std::snprintf(buf, sizeof(buf), "%s: item set aside with the arm at joint1 %+.0f deg, ~(%.0f, %.0f) mm: %s, %s",
        label.c_str(), *side_yaw * 180.0 / M_PI, drop_x_ * 1000, drop_y_ * 1000, r.c_str(), gripper_text().c_str());
      emit_event("PICK", buf);
      if (r.rfind("placed", 0) == 0 && !abort_) {
        // look straight at the spot (look pose swung to it): registered again without the drop search
        const double d = std::hypot(drop_x_ - t.position.x, drop_y_ - t.position.y);
        mark_target(t.id, d < 0.30 ? "candidate" : "gone");
        run_search_scan("aside_look", {*side_yaw, kLookPose[1], kLookPose[2], kLookPose[3]});
        if (candidate_near(drop_x_, drop_y_, 0.15)) {
          stow_arm_home(false);
          emit_event("SEARCH", label + ": set-aside item seen at its spot | targets: " + registry_text());
          return;
        }
      }
      stow_arm_home(false);
      handle_drop(label, t, "set aside");
      return;
    }
    // P2: front floor place puts the item at ~+0.205..0.230 m in base_footprint (120 mm ahead of the +0.085 m front
    // bumper), and TrashMarkLayer marks a ~130 mm lethal disc around a 179 mm lying bottle. Therefore we MUST ensure
    // BOTH the front placement spot (+0.23 m) AND the post-place step-back band (-0.20 m behind) are clear BEFORE
    // placing (placing with a bin 22 cm behind blocked step-back -> "Start occupied").
    auto other_trash_clear = [this, &t](double px, double py, double min_d) {
        for (const auto & o : registry()) {
          if (o.id == t.id || o.status == "picked" || o.status == "gone") {continue;}
          if (std::hypot(o.position.x - px, o.position.y - py) < min_d ||
            reserves_pick_access(o, px, py, 0.5 * std::max<double>(t.length_m, t.width_m) + 0.035)) {return false;}
        }
        return true;
      };
    auto map_spot_clear = [this, &other_trash_clear](double x, double y, double yaw) {
        const double c = std::cos(yaw), s = std::sin(yaw);
        const double px = x + 0.23 * c, py = y + 0.23 * s;
        const double bx = x - 0.20 * c, by = y - 0.20 * s;
        if (bin_at(px, py, bin_skip_radius_m_ + 0.12) >= 0 || blocks_bin_route(px, py) ||
          lethal_clearance(px, py, 0.24) < 0.16 || !other_trash_clear(px, py, 0.28))
        {
          return false;
        }
        if (footprint_wall_hit(x, y, yaw) || footprint_wall_hit(bx, by, yaw) ||
          lethal_clearance(bx, by, 0.26) < 0.20 || !other_trash_clear(bx, by, 0.28))
        {
          return false;
        }
        return true;
      };
    auto live_spot_ready = [this, &map_spot_clear](double & hx, double & hy, double & hyaw) {
        if (!map_pose(hx, hy, hyaw)) {return false;}
        return map_spot_clear(hx, hy, hyaw) && rear_blocked(hx, hy, hyaw, 0.20).empty();
      };

    double hx = 0, hy = 0, hyaw = 0;
    if (!live_spot_ready(hx, hy, hyaw)) {
      trail_retrace(label, std::max(set_down_clear_m_, 0.45), "set-down clear");
    }
    if (!live_spot_ready(hx, hy, hyaw) && !rotation_lethal_hit(hx, hy)) {
      // Try spinning in place at the current position to a heading with clear front spot + clear rear step-back
      for (int k = 1; k < 12; ++k) {
        const double dy = ((k % 2 == 1) ? ((k + 1) / 2) : -(k / 2)) * (M_PI / 6.0);
        const double cyaw = std::remainder(hyaw + dy, 2.0 * M_PI);
        if (map_spot_clear(hx, hy, cyaw)) {
          spin_by(dy);
          if (live_spot_ready(hx, hy, hyaw)) {break;}
        }
      }
    }
    if (!live_spot_ready(hx, hy, hyaw) && !abort_) {
      // Standing on the crowded bin apron: drive to an open-floor staging pose BEFORE setting the item down
      // (while still holding it, no TrashMarkLayer disc exists yet so Nav2 plans freely!). Candidates: the open arena
      // floor on a 0.20 m grid, not within set_down_keep_clear_m of the start pose, the search viewpoints or the bin
      // look poses (an item parked there blocks the way home / the next scan), nearest first, up to
      // set_down_stage_max legs (was a fixed 2-leg grid that included the start area and V2).
      struct StageCand {double x, y, yaw, dist;};
      std::vector<std::array<double, 2>> keep_clear{{start_pose_.size() >= 2 ? start_pose_[0] : 0.0,
        start_pose_.size() >= 2 ? start_pose_[1] : 0.0}};
      for (size_t i = 0; i + 2 < search_viewpoints_flat_.size(); i += 3) {
        keep_clear.push_back({search_viewpoints_flat_[i], search_viewpoints_flat_[i + 1]});
      }
      for (size_t i = 0; i + 2 < bin_look_flat_.size(); i += 3) {
        keep_clear.push_back({bin_look_flat_[i], bin_look_flat_[i + 1]});
      }
      std::vector<StageCand> cands;
      for (double gx = set_down_grid_flat_[0]; gx <= set_down_grid_flat_[1] + 1e-6; gx += 0.20) {
        for (double gy = set_down_grid_flat_[2]; gy <= set_down_grid_flat_[3] + 1e-6; gy += 0.20) {
          if (rotation_lethal_hit(gx, gy)) {continue;}
          bool near_kept = false;
          for (const auto & k : keep_clear) {
            // the item lands 0.23 m ahead of the staging pose: keep the robot pose and that spot clear of them
            near_kept = near_kept || std::hypot(gx - k[0], gy - k[1]) < set_down_keep_clear_m_;
          }
          if (near_kept) {continue;}
          for (double gyaw : {M_PI, M_PI / 2.0, -M_PI / 2.0, 0.0}) {
            const double px = gx + 0.23 * std::cos(gyaw), py = gy + 0.23 * std::sin(gyaw);
            bool spot_kept = false;
            for (const auto & k : keep_clear) {spot_kept = spot_kept || std::hypot(px - k[0], py - k[1]) < set_down_keep_clear_m_;}
            if (!spot_kept && map_spot_clear(gx, gy, gyaw)) {
              cands.push_back({gx, gy, gyaw, std::hypot(gx - hx, gy - hy)});
              break;
            }
          }
        }
      }
      std::sort(cands.begin(), cands.end(), [](const StageCand & a, const StageCand & b) {return a.dist < b.dist;});
      emit_event("NAV", label + ": no clear set-down spot here -> " + std::to_string(cands.size()) +
        " open-floor staging candidates, trying up to " + std::to_string(set_down_stage_max_));
      carrying_ = true;
      stow_arm_home(true);
      for (size_t i = 0; i < std::min<size_t>(static_cast<size_t>(set_down_stage_max_), cands.size()) && !abort_ &&
        !dropped_ && !stuck_; ++i)
      {
        if (run_nav_leg({cands[i].x, cands[i].y, cands[i].yaw}, "set_down_stage_" + std::to_string(i + 1)) &&
          live_spot_ready(hx, hy, hyaw))
        {
          break;
        }
      }
      carrying_ = false;
      if (dropped_ || !is_physically_holding()) {
        handle_drop(label, t, "lost during set-down stage");
        return;
      }
    }
    if (!live_spot_ready(hx, hy, hyaw) && !abort_) {
      // still no clear spot ahead: beside the robot with the arm only, when that item's disc stays clear of the
      // footprint (no "Start occupied" from our own item) and of walls / bins / other trash
      const double r = std::max(0.5 * std::max(t.length_m, t.width_m), goal_trash_min_radius_m_) + goal_trash_padding_m_ +
        0.02;
      // gpt_action only: the VLA's set-down data places ahead, it takes no joint1 target
      for (double deg : {90.0, -90.0, 75.0, -75.0}) {
        if (place_backend_ == "vla") {break;}
        const double j1 = deg * M_PI / 180.0;
        const double bx = kJoint1X + kAsideReach * std::cos(j1), by = kAsideReach * std::sin(j1);
        // distance from the spot to the footprint rectangle (base_link)
        const double ddx = std::max({footprint_[0] - bx, 0.0, bx - footprint_[1]});
        const double ddy = std::max({footprint_[2] - by, 0.0, by - footprint_[3]});
        const double sx = hx + std::cos(hyaw) * bx - std::sin(hyaw) * by;
        const double sy = hy + std::sin(hyaw) * bx + std::cos(hyaw) * by;
        if (std::hypot(ddx, ddy) < r || bin_at(sx, sy, bin_skip_radius_m_ + 0.08) >= 0 || blocks_bin_route(sx, sy) ||
          lethal_clearance(sx, sy, 0.20) < r || !other_trash_clear(sx, sy, 0.28))
        {
          continue;
        }
        char abuf[200];
        std::snprintf(abuf, sizeof(abuf), "%s: no clear spot ahead -> set aside with the arm at joint1 %+.0f deg "
          "(disc r %.0f mm clear of the footprint)", label.c_str(), deg, r * 1000);
        emit_event("NAV", abuf);
        set_item_down(label, t, j1);
        return;
      }
      emit_event("NAV", label + ": LAST RESORT: no clear set-down spot found (staging and beside) -> placing ahead "
        "anyway, stepping back after");
    }
    carrying_ = false;
    std::string unused;
    const std::string r = place_backend_ == "vla" ? vla_set_down(label) :
      run_gpt_action("바로 앞 바닥에 조심히 내려놔", gpt_place_timeout_s_, unused);
    double x = 0, y = 0, yaw = 0;
    map_pose(x, y, yaw);
    drop_x_ = x + 0.21 * std::cos(yaw);   // GENTLE_FLOOR places at ~+0.205 m ahead of base_footprint
    drop_y_ = y + 0.21 * std::sin(yaw);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: bin unreachable -> set the item down at ~(%.0f, %.0f) mm: %s, %s",
      label.c_str(), drop_x_ * 1000, drop_y_ * 1000, r.c_str(), gripper_text().c_str());
    emit_event("PICK", buf);
    stow_arm_home(false);
    // Step back 20 cm before re-scanning so the robot base is >= 0.40 m clear of the new trash disc (> 0.155 + 0.130 m)!
    if (!reverse_straight(label, 0.20, "set-down step-back", -1)) {
      trail_retrace(label, 0.20, "set-down step-back");
    }
    handle_drop(label, t, "set down");
  }

  void handle_drop(
    const std::string & label, const factrio_interfaces::msg::TrashTarget & t, const char * how = "lost")
  {
    stop_base();
    dropped_ = false;   // the nav legs below must run (dropped_ cancels them)
    const double dx = drop_x_, dy = drop_y_;
    // near its old spot the re-scan merges into this entry: make it a candidate again; far away it is a new one
    const double d = std::hypot(dx - t.position.x, dy - t.position.y);
    mark_target(t.id, d < 0.30 ? "candidate" : "gone");
    char buf[240];
    std::snprintf(buf, sizeof(buf), "%s: carried item %s near (%.0f, %.0f) mm, %.0f mm from its pick spot -> "
      "look for it", label.c_str(), how, dx * 1000, dy * 1000, d * 1000);
    emit_event("SEARCH", buf);
    const int k = ++drop_scans_;
    const double near_r = 0.75;
    // Snapshot pre-existing candidate observation counts so an unrelated item 60 cm away (#0) is NOT mistaken for the
    // newly dropped item when drop_front gets 0 detections!
    std::map<int, int> obs_before;
    for (const auto & o : registry()) {
      if (o.id != t.id) {obs_before[o.id] = o.n_obs;}
    }
    auto saw_dropped_item = [&](double cx, double cy, double rad) {
        for (const auto & o : registry()) {
          if ((o.status != "candidate" && o.status != "blocked") || bin_at(o.position.x, o.position.y) >= 0) {continue;}
          if (std::hypot(o.position.x - cx, o.position.y - cy) > rad) {continue;}
          const auto it = obs_before.find(o.id);
          if (it == obs_before.end() || o.n_obs > it->second) {return true;}
        }
        return false;
      };
    // Close-floor (`p80 = [-0.17, -0.8, 1.85]`) full omnidirectional sweep (-115..+115 deg) FIRST so items dropped
    // right beside/under the arm are spotted immediately, followed by mid-range (`p45`) for cans that rolled away!
    static const std::vector<double> kDropSearchPostures{
      -2.0071, -0.17, -0.8, 1.85,  -1.1345, -0.17, -0.8, 1.85,  -0.3491, -0.17, -0.8, 1.85,
       0.3491, -0.17, -0.8, 1.85,   1.1345, -0.17, -0.8, 1.85,   2.0071, -0.17, -0.8, 1.85,
      -1.5708, -0.17, -1.4, 1.81,  -0.7854, -0.17, -1.4, 1.81,   0.0000, -0.17, -1.4, 1.81,
       0.7854, -0.17, -1.4, 1.81,   1.5708, -0.17, -1.4, 1.81};
    run_search_scan("drop" + std::to_string(k) + "_front", kDropSearchPostures);
    bool found = saw_dropped_item(dx, dy, near_r);
    if (!found && !abort_) {
      if (const auto c = unmapped_scan_cluster(dx, dy, near_r)) {
        double rx = 0, ry = 0, ryaw = 0;
        map_pose(rx, ry, ryaw);
        const double a = std::atan2((*c)[1] - ry, (*c)[0] - rx);
        std::snprintf(buf, sizeof(buf), "drop search: unmapped LiDAR cluster at (%.0f, %.0f) mm -> look at it",
          (*c)[0] * 1000, (*c)[1] * 1000);
        emit_event("SEARCH", buf);
        geometry_msgs::msg::Point cp;
        cp.x = (*c)[0];
        cp.y = (*c)[1];
        if (run_nav_leg({cp.x - pick_nav_standoff_m_ * std::cos(a), cp.y - pick_nav_standoff_m_ * std::sin(a), a},
          "drop" + std::to_string(k) + "_view", -1, &cp))
        {
          run_search_scan("drop" + std::to_string(k) + "_look", {kLookPose[0], kLookPose[1], kLookPose[2], kLookPose[3]});
          found = saw_dropped_item(cp.x, cp.y, 0.20) || candidate_near(cp.x, cp.y, 0.15);
        }
      }
    }
    if (!found && !abort_) {
      double rx = 0, ry = 0, ryaw = 0;
      if (map_pose(rx, ry, ryaw) && run_nav_leg({rx, ry, ryaw + M_PI}, "drop" + std::to_string(k) + "_turn")) {
        run_search_scan("drop" + std::to_string(k) + "_back", kDropSearchPostures);
        found = saw_dropped_item(dx, dy, near_r);
      }
    }
    if (!found && !abort_) {
      // not around the drop point: mark that floor unseen again and explore (viewpoint planner), with extra
      // viewpoints / time in case the run's exploration budget is already spent
      geometry_msgs::msg::PointStamped f;
      f.header.frame_id = "map";
      f.header.stamp = now();
      f.point.x = dx;
      f.point.y = dy;
      f.point.z = drop_forget_radius_m_;
      forget_pub_->publish(f);
      std::this_thread::sleep_for(300ms);
      explore_exhausted_ = false;
      explore_max_viewpoints_ = explore_count_ + drop_explore_viewpoints_;
      explore_budget_s_ = explore_spent_s_ + drop_explore_budget_s_;
      std::snprintf(buf, sizeof(buf), "drop search: not within %.1f m -> floor within %.1f m unseen again, explore "
        "(%d viewpoints, %.0f s)", near_r, drop_forget_radius_m_, drop_explore_viewpoints_, drop_explore_budget_s_);
      emit_event("SEARCH", buf);
      explore(open_targets() + 1, "carried item lost");
      found = candidate_near(dx, dy, drop_forget_radius_m_ + 0.5);
    }
    stow_arm_home(false);
    emit_event("SEARCH", std::string("drop search ") + (found ? "found it" : "did not find it") +
      " | targets: " + registry_text());
  }

  // 10 Hz: odom position every trail_step_m while the robot moves, the last trail_keep_m kept
  void record_trail()
  {
    if (trail_paused_) {return;}
    double x, y, yaw;
    if (!odom_pose(x, y, yaw)) {return;}
    std::lock_guard<std::mutex> lock(trail_mutex_);
    if (!trail_.empty() && std::hypot(x - trail_.back()[0], y - trail_.back()[1]) < trail_step_m_) {return;}
    trail_.push_back({x, y});
    trail_pose_meta_.push_back({x, y, yaw, std::chrono::steady_clock::now()});
    while (trail_.size() > 2 && trail_.size() * trail_step_m_ > trail_keep_m_) {trail_.pop_front();}
    while (trail_pose_meta_.size() > trail_.size()) {trail_pose_meta_.pop_front();}
  }

  // after backing up: trail points now in front of the robot (it backed over them) are no longer behind it
  void drop_trail_ahead()
  {
    double x, y, yaw;
    if (!odom_pose(x, y, yaw)) {return;}
    std::lock_guard<std::mutex> lock(trail_mutex_);
    while (!trail_.empty() &&
      (trail_.back()[0] - x) * std::cos(yaw) + (trail_.back()[1] - y) * std::sin(yaw) > trail_step_m_)
    {
      trail_.pop_back();
      if (!trail_pose_meta_.empty()) {trail_pose_meta_.pop_back();}
    }
  }

  // Pre-reverse Wrist-D435 3D clearance check right before backing up (closes the 56 deg 144..200 deg 2D LiDAR arm-tower
  // blind spot!). When empty-handed and reversing >= rear_cam_min_dist_m_:
  //   1) Tucks the wrist inside the +-155 mm chassis footprint and rotates joint1 to +-3.00 rad (~172 deg, rear-facing,
  //      q_rear = {+-3.00, -1.05, 0.05, 1.45} -> x_tip = -165 mm inside -200 mm rear bumper, z_tip = 300 mm above LiDAR,
  //      downward pitch = 55.8 deg viewing +7 mm .. +500 mm behind the rear bumper!).
  //   2) Captures 1 fresh stationary /rgbd/frame, transforms valid 16UC1 depth pixels into base_footprint, and checks
  //      the rear corridor (x < rear_x - 15 mm, |y| <= half_y + 20 mm, z in [24, 360] mm).
  //   3) Caps `allowed_dist_m` to `d_obs - rear_cam_stop_margin_m_` or refuses the reverse (< 25 mm) if blocked!
  //   4) RearLookGuard folds the arm back cleanly inside the footprint as soon as the reverse stops.
  struct RearLookGuard
  {
    MissionNode * self{nullptr};
    bool active{false};
    bool paused_gaze{false};
    ~RearLookGuard()
    {
      if (!self) {return;}
      if (active && !self->abort_ && !self->dry_run_ && !self->carrying_ && !self->is_physically_holding()) {
        self->move_arm_wait({0.0, -1.0, 0.3, 0.7});
      }
      if (paused_gaze) {
        std::lock_guard<std::mutex> glk(self->gaze_arm_pub_mutex_);
        self->target_gaze_paused_ = false;
      }
    }
  };

  // Draws the rear bumper (red, 0 cm), floor lines every 5 cm to 30 cm and the swept width onto the rear wrist
  // image, sends it to gemini_action_node and waits for its answer. false = no usable answer (status "unclear").
  bool rear_vlm_ask(
    const factrio_interfaces::msg::RgbdFrame & f, const double (&R)[3][3], const geometry_msgs::msg::Vector3 & tr,
    double rear_x, double half_y, const std::string & label, std::string & status, double & gap_m, std::string & raw)
  {
    status = "unclear";
    gap_m = -1.0;
    raw.clear();
    cv::Mat cb(1, static_cast<int>(f.color.data.size()), CV_8UC1, const_cast<unsigned char *>(f.color.data.data()));
    cv::Mat img = cv::imdecode(cb, cv::IMREAD_COLOR);
    if (img.empty()) {
      raw = "color decode failed";
      return false;
    }
    const auto & K = f.camera_info.k;
    const double sx = f.camera_info.width > 0 ? static_cast<double>(img.cols) / f.camera_info.width : 1.0;
    const double sy = f.camera_info.height > 0 ? static_cast<double>(img.rows) / f.camera_info.height : 1.0;
    auto project = [&](double bx, double by, cv::Point & px) -> bool {
        const double dx = bx - tr.x, dy = by - tr.y, dz = 0.0 - tr.z;
        const double Xc = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz;
        const double Yc = R[0][1] * dx + R[1][1] * dy + R[2][1] * dz;
        const double Zc = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz;
        if (Zc < 0.05) {return false;}
        px = cv::Point(static_cast<int>(std::lround((K[0] * Xc / Zc + K[2]) * sx)),
          static_cast<int>(std::lround((K[4] * Yc / Zc + K[5]) * sy)));
        return true;
      };
    const cv::Scalar yellow(0, 230, 255), red(0, 0, 255);
    for (int cm = 0; cm <= 30; cm += 5) {
      cv::Point a, b;
      const double bx = rear_x - cm * 0.01;
      if (!project(bx, half_y, a) || !project(bx, -half_y, b)) {continue;}
      cv::line(img, a, b, cm == 0 ? red : yellow, cm == 0 ? 2 : 1, cv::LINE_AA);
      if (cm > 0) {
        for (const auto & p : {a, b}) {
          cv::putText(img, std::to_string(cm), p + cv::Point(3, -3), cv::FONT_HERSHEY_SIMPLEX, 0.4, yellow, 1,
            cv::LINE_AA);
        }
      }
    }
    for (const double y : {half_y, -half_y}) {
      cv::Point a, b;
      if (project(rear_x, y, a) && project(rear_x - 0.30, y, b)) {cv::line(img, a, b, yellow, 1, cv::LINE_AA);}
    }
    sensor_msgs::msg::CompressedImage out;
    out.header.stamp = f.header.stamp;
    out.header.frame_id = "rear_" + label + "_" + std::to_string(now().nanoseconds()) + "_" +
      std::to_string(++rear_vlm_seq_);
    out.format = "jpeg";
    std::vector<uchar> enc;
    cv::imencode(".jpg", img, enc, {cv::IMWRITE_JPEG_QUALITY, 88});
    out.data.assign(enc.begin(), enc.end());
    const std::string id = out.header.frame_id;
    rear_vlm_pub_->publish(out);
    const auto t0 = std::chrono::steady_clock::now();
    while (!abort_ && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < rear_vlm_timeout_s_)
    {
      {
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        const auto it = rear_vlm_by_id_.find(id);
        if (it != rear_vlm_by_id_.end()) {
          raw = it->second;
          break;
        }
      }
      std::this_thread::sleep_for(30ms);
    }
    if (raw.empty()) {
      raw = "no answer in " + std::to_string(static_cast<int>(rear_vlm_timeout_s_)) + " s";
      return false;
    }
    try {
      const auto j = nlohmann::json::parse(raw);
      if (j.contains("status") && j["status"].is_string()) {status = j["status"].get<std::string>();}
      if (j.contains("nearest_obstacle_cm") && j["nearest_obstacle_cm"].is_number()) {
        gap_m = j["nearest_obstacle_cm"].get<double>() * 0.01;
      }
    } catch (const std::exception &) {
      status = "unclear";
    }
    if (status == "obstacle" && gap_m < 0.0) {status = "unclear";}
    return status == "clear" || status == "obstacle";
  }

  bool check_rear_depth_clearance(
    const std::string & label, const std::string & what, double want_dist_m,
    double & allowed_dist_m, RearLookGuard & guard)
  {
    allowed_dist_m = want_dist_m;
    guard.self = this;
    if (!rear_cam_check_enabled_ || dry_run_ || want_dist_m < rear_cam_min_dist_m_) {
      return true;
    }
    if (carrying_ || is_physically_holding()) {
      emit_event("VERIFY", what + " at " + label +
        ": rear camera check skipped (holding item; map + /scan rear check active)");
      return true;
    }
    // Fail-safe default until a poll positively verifies CLEAR or CAPPED:
    allowed_dist_m = 0.0;
    if (target_gaze_run_) {
      std::lock_guard<std::mutex> glk(gaze_arm_pub_mutex_);
      target_gaze_paused_ = true;
      guard.paused_gaze = true;
    }
    bool was_on = false;
    {
      std::lock_guard<std::mutex> lock(pi_sub_mutex_);
      was_on = static_cast<bool>(frame_sub_);
    }
    set_rgbd(true);
    auto restore_rgbd = [&]() {
        if (!was_on) {set_rgbd(false);}
      };

    const auto q_now = arm_q();
    // Single URDF raycast-verified rear camera posture inside real XM430 joint1 limits [-3.0732, +3.0686] rad:
    // q_rear = {+3.04, -0.82, 0.52, 1.03} cancels D435's +15 mm lateral optical offset on link5 and views +5..+285 mm
    // behind the rear bumper continuously across ALL 3 bands (left wheel track, center, right wheel track).
    const std::array<double, 4> q_rear{3.04, -0.82, 0.52, 1.03};
    // Tuck inside the +-155 mm chassis footprint first before swinging toward +3.04 rad
    if (std::abs(q_now[0] - q_rear[0]) > 0.45) {
      const auto tuck_cmd_t0 = std::chrono::steady_clock::now();
      const int64_t tuck_cmd_ns = now().nanoseconds();
      const std::array<double, 4> q_tuck{std::clamp(q_now[0], -3.04, 3.04), -1.05, 0.05, 1.45};
      if (!move_arm_wait(q_tuck) || !verify_fresh_arm_pose(q_tuck, 0.12, tuck_cmd_t0, 0.35, tuck_cmd_ns)) {
        stop_base();
        restore_rgbd();
        emit_event("FAIL", "rear camera check before " + what + " at " + label +
          ": pre-swing tuck pose fresh arrival unconfirmed -> reverse refused");
        return false;
      }
    }
    if (abort_) {
      restore_rgbd();
      return false;
    }
    guard.active = true;
    // Require fresh post-boundary 4-joint measurement stamps & stationary settling at `q_rear` on BOTH paths!
    {
      const auto rear_check_t0 = std::chrono::steady_clock::now();
      const int64_t rear_check_ns = now().nanoseconds();
      bool rear_pose_ready = false;
      if (wait_fresh_arm_pose_and_still(q_rear, 0.08, rear_check_t0, 0.45, 0.12, rear_check_ns))
      {
        rear_pose_ready = true;
      } else {
        const auto rear_move_t0 = std::chrono::steady_clock::now();
        const int64_t rear_move_ns = now().nanoseconds();
        rear_pose_ready = move_arm_wait(q_rear) &&
          wait_fresh_arm_pose_and_still(q_rear, 0.08, rear_move_t0, 1.6, 0.12, rear_move_ns);
      }
      if (!rear_pose_ready) {
        stop_base();
        restore_rgbd();
        emit_event("FAIL", "rear camera check before " + what + " at " + label +
          ": rear camera pose fresh 4-joint arrival unconfirmed -> reverse refused");
        return false;
      }
    }
    if (abort_) {
      restore_rgbd();
      return false;
    }

    const rclcpp::Time rear_settled_stamp = now();
    int64_t last_used_frame_stamp_ns = rear_settled_stamp.nanoseconds();

    const int max_polls = 12;   // 1 Hz re-check up to 12 s while rear path is blocked or unknown
    for (int poll = 0; poll < max_polls && !abort_; ++poll) {
      const auto poll_t0 = std::chrono::steady_clock::now();
      allowed_dist_m = 0.0;   // reset per poll so no stale value can leak across polls!
      auto sleep_paced_1hz = [&]() {
          const double spent_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - poll_t0).count();
          sleep_abortable(std::max(0.05, 1.0 - spent_s));
        };
      auto handle_unknown = [&](const std::string & why) -> bool {
          stop_base();
          char ubuf[300];
          if (poll + 1 < max_polls) {
            std::snprintf(
              ubuf, sizeof(ubuf),
              "rear camera check before %s at %s: UNKNOWN (%s) -> holding 0 m/s & retrying at 1.0 Hz (%d/%d)",
              what.c_str(), label.c_str(), why.c_str(), poll + 1, max_polls);
            emit_event("WARN", ubuf);
            sleep_paced_1hz();
            return true;   // continue polling
          }
          restore_rgbd();
          std::snprintf(
            ubuf, sizeof(ubuf),
            "rear camera check before %s at %s: UNKNOWN after %d x 1Hz polls (%s) -> reverse refused",
            what.c_str(), label.c_str(), max_polls, why.c_str());
          emit_event("FAIL", ubuf);
          return false;
        };

      uint64_t seq0 = 0;
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        seq0 = latest_frame_seq_;
      }
      factrio_interfaces::msg::RgbdFrame::ConstSharedPtr f;
      const auto timer = ros_timer();
      const double frame_wait_s = 0.85;   // bounded <= 0.85 s on every poll so 1.0 Hz retry pacing is preserved!
      while (!timer.expired(frame_wait_s) && !abort_) {
        {
          std::lock_guard<std::mutex> lock(frame_mutex_);
          if (latest_frame_seq_ > seq0 && latest_frame_) {
            const int64_t f_ns = rclcpp::Time(latest_frame_->header.stamp).nanoseconds();
            if (f_ns > rear_settled_stamp.nanoseconds() && f_ns > last_used_frame_stamp_ns) {
              f = latest_frame_;
              last_used_frame_stamp_ns = f_ns;
              break;
            }
          }
        }
        sleep_ros(0.03);
      }
      if (abort_) {
        restore_rgbd();
        return false;
      }
      if (!f || f->depth.data.empty() || f->camera_info.k[0] < 1.0) {
        if (handle_unknown("no post-arrival /rgbd/frame")) {continue;}
        return false;
      }
      const int64_t f_stamp_ns = rclcpp::Time(f->header.stamp).nanoseconds();
      (void)wait_arm_pose_sample_at_or_after(f_stamp_ns, 0.090);
      if (!verify_arm_pose_at_stamp(q_rear, 0.10, f_stamp_ns, 0.22) ||
        !verify_fresh_arm_pose(q_rear, 0.10, std::chrono::steady_clock::now() - 350ms, 0.35, rear_settled_stamp.nanoseconds() - 1))
      {
        if (handle_unknown("rear arm pose not verified at exposure timestamp")) {continue;}
        return false;
      }

      geometry_msgs::msg::Transform tf_bc = f->base_to_camera.transform;
      if (f->base_to_camera.child_frame_id.empty()) {
        try {
          const rclcpp::Time f_stamp(f->header.stamp);
          if (f_stamp.nanoseconds() <= rear_settled_stamp.nanoseconds()) {
            if (handle_unknown("frame header timestamp not after settled rear arrival")) {continue;}
            return false;
          }
          const auto tf_pt = tf2::TimePoint(std::chrono::nanoseconds(f_stamp.nanoseconds()));
          tf_bc = tf_buffer_->lookupTransform("base_footprint", f->header.frame_id, tf_pt, 150ms).transform;
        } catch (const tf2::TransformException &) {
          if (handle_unknown("base->camera TF unavailable at frame timestamp")) {continue;}
          return false;
        }
      }

      cv::Mat db(1, static_cast<int>(f->depth.data.size()), CV_8UC1, const_cast<unsigned char *>(f->depth.data.data()));
      const cv::Mat depth = cv::imdecode(db, cv::IMREAD_UNCHANGED);
      if (depth.empty() || depth.type() != CV_16UC1) {
        if (handle_unknown("depth decode failed")) {continue;}
        return false;
      }

      const double fx = f->camera_info.k[0], fy = f->camera_info.k[4];
      const double ppx = f->camera_info.k[2], ppy = f->camera_info.k[5];
      const auto & qr = tf_bc.rotation;
      const auto & tr = tf_bc.translation;
      const double ww = qr.w, xx = qr.x, yy = qr.y, zz = qr.z;
      const double R[3][3] = {
        {1 - 2 * (yy * yy + zz * zz), 2 * (xx * yy - zz * ww), 2 * (xx * zz + yy * ww)},
        {2 * (xx * yy + zz * ww), 1 - 2 * (xx * xx + zz * zz), 2 * (yy * zz - xx * ww)},
        {2 * (xx * zz - yy * ww), 2 * (yy * zz + xx * ww), 1 - 2 * (xx * xx + yy * yy)}};

      const double rear_x = footprint_.size() >= 4 ? footprint_[0] : -0.200;
      const double half_y = std::max(
        0.194,
        (footprint_.size() >= 4 ? std::max(std::abs(footprint_[2]), std::abs(footprint_[3])) : 0.174) + 0.020);
      // TurtleBot3 Waffle wheel centers sit at y = +-144 mm (tire track +-105..+-183 mm, padded outer +-194 mm):
      // left_track = [+track_inner_y, +half_y], center = (-track_inner_y, +track_inner_y), right_track = [-half_y, -track_inner_y]
      const double track_inner_y = std::clamp(half_y - 0.089, 0.085, 0.105);
      const double look_back_m = std::max(0.28, want_dist_m + rear_cam_stop_margin_m_ + 0.08);

      // Gemini decides first (rear image + floor distance lines): clear -> the full reverse, obstacle -> up to
      // rear_vlm_stop_margin_m before it; unclear / no answer -> the depth check below.
      if (rear_vlm_check_ && rear_vlm_pub_->get_subscription_count() > 0) {
        std::string vst, vraw;
        double vgap_m = -1.0;
        const bool vok = rear_vlm_ask(*f, R, tr, rear_x, half_y, label, vst, vgap_m, vraw);
        if (abort_) {
          restore_rgbd();
          return false;
        }
        char vbuf[400];
        if (vok && vst == "clear") {
          allowed_dist_m = want_dist_m;
          restore_rgbd();
          std::snprintf(vbuf, sizeof(vbuf), "rear camera check before %s at %s: Gemini CLEAR -> granted %.0f mm | %s",
            what.c_str(), label.c_str(), allowed_dist_m * 1000.0, vraw.c_str());
          emit_event("VERIFY", vbuf);
          return true;
        }
        if (vok && vst == "obstacle") {
          const double cap_m = vgap_m - rear_vlm_stop_margin_m_;
          if (cap_m >= 0.025) {
            allowed_dist_m = std::min(want_dist_m, cap_m);
            restore_rgbd();
            std::snprintf(vbuf, sizeof(vbuf),
              "rear camera check before %s at %s: Gemini obstacle %.0f mm behind -> granted %.0f / want %.0f mm | %s",
              what.c_str(), label.c_str(), vgap_m * 1000.0, allowed_dist_m * 1000.0, want_dist_m * 1000.0,
              vraw.c_str());
            emit_event("VERIFY", vbuf);
            return true;
          }
          stop_base();
          std::snprintf(vbuf, sizeof(vbuf),
            "rear camera check before %s at %s: Gemini BLOCKED (obstacle %.0f mm behind, stop margin %.0f mm) (%d/%d) | %s",
            what.c_str(), label.c_str(), vgap_m * 1000.0, rear_vlm_stop_margin_m_ * 1000.0, poll + 1, max_polls,
            vraw.c_str());
          emit_event("VERIFY", vbuf);
          if (poll + 1 < max_polls) {
            sleep_paced_1hz();
            continue;
          }
          restore_rgbd();
          emit_event("FAIL", "rear camera check before " + what + " at " + label +
            ": Gemini BLOCKED after " + std::to_string(max_polls) + " polls -> reverse refused");
          return false;
        }
        std::snprintf(vbuf, sizeof(vbuf), "rear camera check before %s at %s: Gemini %s -> depth check decides | %s",
          what.c_str(), label.c_str(), vst.c_str(), vraw.c_str());
        emit_event("WARN", vbuf);
      }

      // Consecutive 40 mm longitudinal slabs `[0.005, 0.045], [0.045, 0.085], ...` (merging trailing <8 mm remainder):
      // supported travel stops at the FIRST slab where ANY of left wheel track, center, or right wheel track lacks floor returns!
      constexpr double kSlabStartM = 0.005;
      constexpr double kSlabStepM = 0.040;
      std::vector<std::pair<double, double>> slabs;
      for (double s0 = kSlabStartM; s0 < look_back_m - 1e-6; ) {
        double s1 = std::min(look_back_m, s0 + kSlabStepM);
        if (look_back_m - s1 < 0.008) {s1 = look_back_m;}
        slabs.emplace_back(s0, s1);
        s0 = s1;
      }
      std::vector<int> slab_left(slabs.size(), 0), slab_center(slabs.size(), 0), slab_right(slabs.size(), 0);
      std::vector<int> slab_obs(slabs.size(), 0);

      std::vector<double> obs_dists;
      obs_dists.reserve(256);
      int scene_pts = 0;
      int left_band_pts = 0, center_band_pts = 0, right_band_pts = 0;
      for (int r = 0; r < depth.rows; r += 2) {
        const auto * row = depth.ptr<uint16_t>(r);
        for (int c = 0; c < depth.cols; c += 2) {
          const double d = row[c] * 0.001;
          if (d < 0.12 || d > 0.95) {continue;}
          const double X = (c - ppx) / fx * d, Y = (r - ppy) / fy * d, Z = d;
          const double px = R[0][0] * X + R[0][1] * Y + R[0][2] * Z + tr.x;
          const double py = R[1][0] * X + R[1][1] * Y + R[1][2] * Z + tr.y;
          const double pz = R[2][0] * X + R[2][1] * Y + R[2][2] * Z + tr.z;
          if (px > rear_x - 0.005) {continue;}   // ignore own chassis inside rear bumper
          const double behind_m = rear_x - px;
          // Ignore elevated open gripper jaws at q_rear while keeping floor obstacles (z <= 82 mm).
          // Band follows the camera y: the right jaw showed at y -95..-115 mm (camera y -20 mm,
          // z 87..103 mm, 17..26 mm behind) just outside a fixed |y| < 95 mm and refused every pocket exit.
          if (behind_m < 0.145 && pz > 0.082 && std::abs(py - tr.y) < 0.115) {continue;}
          ++scene_pts;
          if (behind_m >= kSlabStartM && behind_m <= look_back_m && std::abs(py) <= half_y) {
            size_t si = slabs.size();
            for (size_t k = 0; k < slabs.size(); ++k) {
              if (behind_m >= slabs[k].first && behind_m <= slabs[k].second) {
                si = k;
                break;
              }
            }
            if (pz <= rear_cam_min_z_m_ + 0.008) {
              if (py >= track_inner_y) {
                ++left_band_pts;
                if (si < slabs.size()) {++slab_left[si];}
              } else if (py <= -track_inner_y) {
                ++right_band_pts;
                if (si < slabs.size()) {++slab_right[si];}
              } else {
                ++center_band_pts;
                if (si < slabs.size()) {++slab_center[si];}
              }
            }
            if (pz >= rear_cam_min_z_m_ && pz <= rear_cam_max_z_m_) {
              obs_dists.push_back(behind_m);
              if (si < slabs.size()) {++slab_obs[si];}
            }
          }
        }
      }

      // Multi-evidence near-bumper stereo-margin bridge for `slab 0` (`behind <= 60 mm` only, real D435 424x240):
      // Real D435 aligned-depth-to-color (424x240 at Z~0.33 m) has a 50 mm IR stereo baseline invalid left margin
      // (`u_px < fx*0.050/Z + 64`), which at `q_rear` projects onto the rear-right bumper corner (`5..50 mm`).
      // An unobserved outer track in `slab 0` is bridged ONLY if ALL 4 independent evidences hold simultaneously:
      //   (a) All 4 corners of the missing outer-track `slab 0` patch project inside the real D435 frame height and
      //       within D435's left stereo-disparity invalid band,
      //   (b) Timestamped odom swept-footprint check confirms the full outer wheel track covered `slabs[0].second`
      //       along the inbound forward leg with tight lateral (<= 30 mm) and heading (<= 15 deg) alignment,
      //   (c) `slab 0` has `obs == 0` & center observed (`>= 4`), AND adjacent `slab 1 [45..85 mm]` has `>= 12` floor pts
      //       in that same outer track with `obs == 0`,
      //   (d) Fresh 2D `/scan` covers the rear sector (>= 6 valid rear rays) and has 0 hits across full `[-half_y, +half_y]`.
      const bool real_d435_profile = (depth.cols == 424 && depth.rows == 240);
      auto patch_in_d435_stereo_blind_margin = [&](double b0, double b1, double y0, double y1) -> bool {
          if (!real_d435_profile) {return false;}
          const std::array<std::pair<double, double>, 4> corners{{{b0, y0}, {b0, y1}, {b1, y0}, {b1, y1}}};
          for (const auto & [bm, yr] : corners) {
            const double dx = (rear_x - bm) - tr.x;
            const double dy = yr - tr.y;
            const double dz = 0.0 - tr.z;
            const double Xc = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz;
            const double Yc = R[0][1] * dx + R[1][1] * dy + R[2][1] * dz;
            const double Zc = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz;
            if (Zc <= 0.15) {return false;}
            const double u_px = fx * (Xc / Zc) + ppx;
            const double v_px = fy * (Yc / Zc) + ppy;
            // Below row 170 on 424x240 at `q_rear`, the open right gripper jaw (<10 cm min-Z) + left IR baseline
            // blanks cols 0..175 (`u_px = 45..132` on right slab 0), while center (`u_px ~ 228`) & slab 1 (`v_px <= 166`)
            // remain directly observed.
            const double stereo_invalid_u = (v_px >= 170.0) ? 165.0 : ((fx * 0.050 / Zc) + 76.0);
            if (u_px < -12.0 || u_px >= stereo_invalid_u || v_px < 0.0 || v_px > static_cast<double>(depth.rows) + 12.0) {
              return false;
            }
          }
          return true;
        };
      const double slab0_end = slabs.empty() ? 0.045 : slabs[0].second;
      bool rear_strip_swept = false;
      {
        double cur_ox = 0.0, cur_oy = 0.0, cur_oyaw = 0.0;
        if (odom_pose(cur_ox, cur_oy, cur_oyaw)) {
          const double co = std::cos(cur_oyaw), so = std::sin(cur_oyaw);
          if (pocket_ctx_.state != PocketState::OUTSIDE) {
            const double dx_e = cur_ox - pocket_ctx_.entry_ox;
            const double dy_e = cur_oy - pocket_ctx_.entry_oy;
            const double cin = std::cos(pocket_ctx_.yaw_in_odom), sin_v = std::sin(pocket_ctx_.yaw_in_odom);
            const double fwd_along_in = dx_e * cin + dy_e * sin_v;
            const double lat_off_in = std::abs(-dx_e * sin_v + dy_e * cin);
            const double yaw_diff = std::abs(std::remainder(cur_oyaw - pocket_ctx_.yaw_in_odom, 2.0 * M_PI));
            if (fwd_along_in >= slab0_end + 0.040 && lat_off_in <= 0.035 && yaw_diff <= 0.26) {
              rear_strip_swept = true;
            }
          }
          if (!rear_strip_swept) {
            const auto now_tp = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> tlk(trail_mutex_);
            for (auto it = trail_pose_meta_.rbegin(); it != trail_pose_meta_.rend(); ++it) {
              if (std::chrono::duration<double>(now_tp - it->rx).count() > 30.0) {break;}
              const double dxo = it->x - cur_ox, dyo = it->y - cur_oy;
              const double lon = dxo * co + dyo * so;
              const double lat = -dxo * so + dyo * co;
              const double dyaw = std::abs(std::remainder(it->yaw - cur_oyaw, 2.0 * M_PI));
              if (lon <= -(slab0_end + 0.015) && lon >= -(slab0_end + 0.24) &&
                std::abs(lat) <= 0.030 && dyaw <= 0.22)
              {
                rear_strip_swept = true;
                break;
              }
            }
          }
        }
      }
      const Band near_bumper_scan{rear_x - 0.085, rear_x - 0.005, -half_y, half_y};
      const Band far_rear_coverage{rear_x - 2.50, rear_x - 0.05, -0.45, 0.45};
      const bool scan_near_rear_clear =
        (scan_points_in(near_bumper_scan) == 0) && (scan_points_in(far_rear_coverage) >= 6);

      double cont_3band_m = 0.0;
      bool stereo_near_bridged = false;
      int direct_3band_slabs = 0;
      for (size_t k = 0; k < slabs.size(); ++k) {
        if (slab_obs[k] != 0) {break;}
        bool l_ok = (slab_left[k] >= 3);
        const bool c_ok = (slab_center[k] >= 4);
        bool r_ok = (slab_right[k] >= 3);
        if (k == 0 && slabs[0].second <= 0.060 && c_ok && (!l_ok || !r_ok) && (l_ok || r_ok) &&
          slabs.size() >= 2 && slab_obs[1] == 0 && rear_strip_swept && scan_near_rear_clear)
        {
          if (!l_ok && slab_left[1] >= 12 &&
            patch_in_d435_stereo_blind_margin(slabs[0].first, slabs[0].second, track_inner_y, half_y))
          {
            l_ok = true;
            stereo_near_bridged = true;
          }
          if (!r_ok && slab_right[1] >= 12 &&
            patch_in_d435_stereo_blind_margin(slabs[0].first, slabs[0].second, -half_y, -track_inner_y))
          {
            r_ok = true;
            stereo_near_bridged = true;
          }
        }
        if (l_ok && c_ok && r_ok) {
          cont_3band_m = slabs[k].second;
          if (k > 0 || !stereo_near_bridged) {++direct_3band_slabs;}
        } else {
          break;
        }
      }
      if (stereo_near_bridged && direct_3band_slabs < 2) {
        // Never allow stereo-bridged slab 0 alone without >= 2 directly observed downstream 3-band slabs!
        cont_3band_m = 0.0;
      }
      const double supported_3band_travel_m = std::max(0.0, cont_3band_m - 0.020);

      char buf[320];
      // Nearest supported 3D obstacle cluster (never a global percentile that lets 1,000 far points mask 16 close points!)
      double d_obs = -1.0;
      size_t cluster_support = 0;
      if (static_cast<int>(obs_dists.size()) >= rear_cam_min_pts_) {
        std::sort(obs_dists.begin(), obs_dists.end());
        const int req_pts = std::max(4, rear_cam_min_pts_);
        for (size_t i = 0; i + static_cast<size_t>(req_pts) <= obs_dists.size(); ++i) {
          size_t j = i;
          while (j < obs_dists.size() && obs_dists[j] - obs_dists[i] <= 0.050) {++j;}
          if (static_cast<int>(j - i) >= req_pts) {
            const size_t k_edge = std::min(j - 1, i + 2);
            d_obs = obs_dists[k_edge];
            cluster_support = j - i;
            break;
          }
        }
      }

      if (d_obs >= 0.0) {
        const double obs_cap_m = std::max(0.0, d_obs - rear_cam_stop_margin_m_);
        if (obs_cap_m < 0.025) {
          stop_base();
          if (poll + 1 < max_polls) {
            std::snprintf(
              buf, sizeof(buf),
              "rear camera check before %s at %s: BLOCKED (nearest 3D cluster %.0f mm behind bumper, %zu cluster pts / %zu total, want %.0f mm) -> holding 0 m/s & re-checking at 1.0 Hz (%d/%d)",
              what.c_str(), label.c_str(), d_obs * 1000.0, cluster_support, obs_dists.size(), want_dist_m * 1000.0, poll + 1, max_polls);
            emit_event("VERIFY", buf);
            sleep_paced_1hz();
            continue;
          }
          restore_rgbd();
          std::snprintf(
            buf, sizeof(buf),
            "rear camera check before %s at %s: BLOCKED after %d x 1Hz polls (obstacle %.0f mm behind bumper) -> reverse refused",
            what.c_str(), label.c_str(), max_polls, d_obs * 1000.0);
          emit_event("VERIFY", buf);
          return false;
        }
        // Preserve obstacle cap AND require continuous 3-band floor support across the granted travel (never fall through!)
        const double granted_m = std::min({want_dist_m, obs_cap_m, supported_3band_travel_m});
        if (scene_pts < 40 || granted_m < 0.025) {
          if (handle_unknown("insufficient continuous 3-band floor coverage ahead of obstacle")) {continue;}
          return false;
        }
        allowed_dist_m = granted_m;
        restore_rgbd();
        std::snprintf(
          buf, sizeof(buf),
          "rear camera check before %s at %s: %s (3D obstacle %.0f mm, %zu cluster pts, 3band_clear=%.0f mm -> granted %.0f / want %.0f mm)",
          what.c_str(), label.c_str(), (allowed_dist_m < want_dist_m - 1e-4) ? "CAPPED" : "CLEAR_AHEAD_OF_OBS",
          d_obs * 1000.0, cluster_support, cont_3band_m * 1000.0, allowed_dist_m * 1000.0, want_dist_m * 1000.0);
        emit_event("VERIFY", buf);
        return true;
      }

      // Require continuous 3-band rear corridor floor coverage across swept travel + 20 mm stopping margin!
      const double req_3band_m = std::min(0.24, want_dist_m + 0.020);
      if (scene_pts < 60 || cont_3band_m < req_3band_m || supported_3band_travel_m < 0.025) {
        char why_buf[180];
        std::snprintf(
          why_buf, sizeof(why_buf),
          "insufficient continuous 3-band rear floor coverage (scene=%d, L/C/R=%d/%d/%d, cont_3band=%.0fmm < %.0fmm)",
          scene_pts, left_band_pts, center_band_pts, right_band_pts, cont_3band_m * 1000.0, req_3band_m * 1000.0);
        if (handle_unknown(why_buf)) {continue;}
        return false;
      }

      allowed_dist_m = std::min(want_dist_m, supported_3band_travel_m);
      restore_rgbd();
      std::snprintf(
        buf, sizeof(buf),
        "rear camera check before %s at %s: CLEAR (granted %.0f / want %.0f mm, cont_3band=%.0f mm%s, L/C/R=%d/%d/%d floor pts)",
        what.c_str(), label.c_str(), allowed_dist_m * 1000.0, want_dist_m * 1000.0,
        cont_3band_m * 1000.0, stereo_near_bridged ? " [slab0_stereo_swept]" : "",
        left_band_pts, center_band_pts, right_band_pts);
      emit_event("VERIFY", buf);
      return true;
    }
    allowed_dist_m = 0.0;
    restore_rgbd();
    return false;
  }

  // Back out along the recorded trail (reverse pure pursuit, lookahead 8 cm) up to trail_escape_m: the robot
  // drove in there, so it can drive out the same way. Stops on /scan points right behind. 1 = moved >= 2 cm,
  // 0 = refused / did not move, -1 = no usable trail.
  int trail_retrace(const std::string & label) {return trail_retrace(label, trail_escape_m_, "trail escape");}

  // until_turnable: stop once at least bin_exit_min_m is backed and the turning circle is clear of lethal cells
  // (bin exit: always 0.43-0.49 m back before; in a slot between two bins it still goes on
  // until the bay mouth)
  int trail_retrace(const std::string & label, double max_m, const std::string & what, bool until_turnable = false)
  {
    if (abort_ || uncertain_low_release_latched_.load() ||
      (arm_motion_inhibited_until_fjt_clear_.load() && !ensure_no_unresolved_arm_fjt(0.5)))
    {
      stop_base();
      return 0;
    }
    if (max_m < 0.01) {return -1;}
    std::vector<std::array<double, 2>> pts;   // newest first, back along the trail
    double avail_m = 0.0;
    {
      std::lock_guard<std::mutex> lock(trail_mutex_);
      for (auto it = trail_.rbegin(); it != trail_.rend(); ++it) {
        if (!pts.empty()) {avail_m += std::hypot((*it)[0] - pts.back()[0], (*it)[1] - pts.back()[1]);}
        pts.push_back(*it);
        if (avail_m >= max_m) {break;}
      }
    }
    if (pts.size() < 3) {return -1;}
    trail_paused_ = true;
    struct Resume {MissionNode * n; ~Resume() {n->trail_paused_ = false;}} resume{this};
    double sx, sy, syaw;
    if (!odom_pose(sx, sy, syaw)) {return -1;}
    RearLookGuard rear_guard;
    double allowed_m = std::min(max_m, std::max(0.03, avail_m));
    if (!check_rear_depth_clearance(label, what, allowed_m, allowed_m, rear_guard)) {
      return 0;
    }
    size_t i = 0;
    double moved = 0.0;
    std::string stop = "done";
    const auto timer = ros_timer();
    const double limit_s = 4.0 * max_m / nav_reverse_speed_mps_ + 4.0;
    while (!dry_run_ && !abort_) {
      double x, y, yaw;
      if (!odom_pose(x, y, yaw)) {stop = "odom TF lost"; break;}
      moved = std::hypot(x - sx, y - sy);
      if (moved >= allowed_m) {
        if (allowed_m < max_m - 0.01) {stop = "rear camera clearance cap";}
        break;
      }
      while (i + 1 < pts.size() && std::hypot(pts[i][0] - x, pts[i][1] - y) < 0.08) {++i;}
      const double d_end = std::hypot(pts.back()[0] - x, pts.back()[1] - y);
      if (i + 1 >= pts.size() && d_end < 0.03) {break;}
      if (timer.expired(limit_s)) {stop = "timeout"; break;}
      if (until_turnable && moved >= bin_exit_min_m_) {
        double mx = 0, my = 0, myaw = 0;
        if (map_pose(mx, my, myaw) && !rotation_lethal_hit(mx, my) &&
          sweep_clear(mx, my, myaw, 2.0 * M_PI, sweep_pad_m_ + 0.01))
        {
          stop = "turning circle clear";
          break;
        }
      }
      const int n = scan_points_in(rear_band(0.06));
      if (n != 0) {stop = n < 0 ? "/scan stale" : "/scan point right behind"; break;}
      // heading error of the rear (yaw + pi) toward the lookahead point
      const double e = std::remainder(std::atan2(pts[i][1] - y, pts[i][0] - x) - (yaw + M_PI), 2.0 * M_PI);
      geometry_msgs::msg::TwistStamped tw;
      tw.header.stamp = now();
      tw.header.frame_id = "base_link";
      tw.twist.linear.x = -nav_reverse_speed_mps_ * std::max(0.0, std::cos(e));
      tw.twist.angular.z = std::clamp(1.5 * e, -0.5, 0.5);
      cmd_vel_pub_->publish(tw);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    if (abort_) {stop = "manual_safety_stop";}
    {
      std::lock_guard<std::mutex> lock(trail_mutex_);   // the part backed over is no longer ahead of the robot
      for (size_t k = 0; k < i && !trail_.empty(); ++k) {trail_.pop_back();}
    }
    char buf[220];
    std::snprintf(buf, sizeof(buf), "%s at %s: backed out %.0f mm along the driven path (%zu pts, %.0f mm "
      "available, %s)%s", what.c_str(), label.c_str(), moved * 1000, pts.size(), (pts.size() - 1) * trail_step_m_ * 1000,
      stop.c_str(), dry_run_ ? " [dry_run: no motion]" : "");
    emit_event("NAV", buf, moved * 1000.0);
    if (abort_) {return 0;}
    return moved >= 0.02 ? 1 : 0;
  }

  // Back straight up `nav_reverse_m_` (odom-measured), re-checking the remaining band on /scan each cycle.
  bool reverse_recover(const std::string & label) {return reverse_straight(label, nav_reverse_m_, "reverse recovery");}

  // After the approach controller drove in from the Nav2 stop, back out along the same line (the floor it just
  // crossed) by the distance it moved, capped at approach_retrace_max_m. It ends 22 cm from the target otherwise:
  // inside the 26 cm turning circle, and a forward-only robot cannot leave if the target stays (failed / skipped)
  // (13 "no valid path" plans in a row after a failed pick).
  // minimal (after a successful pick: the item is in the gripper, its disc is off the costmap): only as far back as the
  // turning circle needs to be clear of lethal cells, 0 when it is clear here (222 / 184 mm backed
  // after both picks, ~5 s each; reviewed with GPT). Failed / skipped targets stay on the floor: the full retrace.
  void retrace_approach(const std::string & label, bool minimal = false)
  {
    if (!approach_start_valid_ || approach_retrace_max_m_ < 0.005) {return;}
    approach_start_valid_ = false;
    double x, y;
    if (!odom_xy(x, y)) {return;}
    double d = std::min(std::hypot(x - approach_start_x_, y - approach_start_y_), approach_retrace_max_m_);
    if (d < 0.02) {return;}
    double mx = 0, my = 0, myaw = 0;
    if (minimal && map_pose(mx, my, myaw)) {
      const double cm = std::cos(myaw), sm = std::sin(myaw);
      // After a successful pick, the item is already lifted in the gripper! If the forward corridor is open (not nosing
      // into a dead-end wall/bin within 16 cm), NEVER reverse back over open floor we are about to drive forward through!
      const bool front_open = !footprint_wall_hit(mx + 0.16 * cm, my + 0.16 * sm, myaw) &&
        !footprint_lethal_hit(mx + 0.14 * cm, my + 0.14 * sm, myaw, 0.01);
      if (front_open) {
        emit_event("NAV", label + ": approach retrace skipped (item picked, forward path clear)");
        return;
      }
      double need = -1.0;
      for (double b = 0.0; b <= d + 1e-6; b += 0.02) {
        if (!rotation_lethal_hit(mx - b * cm, my - b * sm)) {need = b; break;}
      }
      if (need <= 0.0) {
        // need == 0: turning circle already clear; need < 0: backing parallel to a side wall does not increase wall clearance!
        emit_event("NAV", label + ": approach retrace skipped (no wall clearance gained by reversing)");
        return;
      }
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s: approach retrace %.0f of %.0f mm (nosed near wall, backing to turning room)",
        label.c_str(), need * 1000, d * 1000);
      emit_event("NAV", buf);
      d = std::max(need, 0.02);
    }
    reverse_straight(label, d, "approach retrace");
  }

  bool odom_xy(double & ox, double & oy)
  {
    try {
      const auto t = tf_buffer_->lookupTransform("odom", "base_footprint", tf2::TimePointZero);
      ox = t.transform.translation.x;
      oy = t.transform.translation.y;
      return true;
    } catch (const tf2::TransformException &) {
      return false;
    }
  }

  // dir -1: back straight up (rear band checked), +1: drive straight forward (front band checked)
  bool reverse_straight(const std::string & label, double dist_m, const std::string & what, int dir = -1)
  {
    trail_paused_ = true;   // backing up must not extend the trail; points left in front are dropped below
    struct Resume {MissionNode * n; ~Resume() {n->trail_paused_ = false; n->drop_trail_ahead();}} resume{this};
    double x, y, yaw;
    if (!map_pose(x, y, yaw)) {
      emit_event("NAV", what + " at " + label + ": no map pose, not backing up");
      return false;
    }
    const std::string why = dir < 0 ? rear_blocked(x, y, yaw, dist_m) :
      band_blocked(x, y, yaw, front_band(dist_m), "ahead");
    if (!why.empty()) {
      emit_event("NAV", what + " at " + label + " refused: " + why);
      return false;
    }
    double sx, sy;
    if (!odom_xy(sx, sy)) {
      emit_event("NAV", what + " at " + label + ": no odom TF, not backing up");
      return false;
    }
    RearLookGuard rear_guard;
    double allowed_dist_m = dist_m;
    if (dir < 0 && !check_rear_depth_clearance(label, what, dist_m, allowed_dist_m, rear_guard)) {
      return false;
    }
    double moved = 0.0;
    std::string stop = "done";
    if (!dry_run_) {
      const auto timer = ros_timer();
      const double limit_s = 4.0 * allowed_dist_m / nav_reverse_speed_mps_ + 2.0;   // ramp-up: 35 mm in 3.5 s seen
      while (!abort_) {
        double ox, oy;
        if (!odom_xy(ox, oy)) {stop = "odom TF lost"; break;}
        moved = std::hypot(ox - sx, oy - sy);
        if (moved >= allowed_dist_m) {
          if (allowed_dist_m < dist_m - 0.005) {stop = "rear camera clearance cap";}
          break;
        }
        if (timer.expired(limit_s)) {stop = "timeout"; break;}
        const int n = scan_points_in(dir < 0 ? rear_band(allowed_dist_m - moved) : front_band(allowed_dist_m - moved));
        if (n != 0) {stop = n < 0 ? "/scan stale" : "/scan point appeared in the way"; break;}
        geometry_msgs::msg::TwistStamped tw;
        tw.header.stamp = now();
        tw.header.frame_id = "base_link";
        tw.twist.linear.x = dir * nav_reverse_speed_mps_;
        cmd_vel_pub_->publish(tw);
        std::this_thread::sleep_for(50ms);
      }
      stop_base();
      if (abort_) {stop = "manual_safety_stop";}
    }
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s at %s: moved %.0f / %.0f mm (%s)%s", what.c_str(), label.c_str(),
      moved * 1000, dist_m * 1000, stop.c_str(), dry_run_ ? " [dry_run: no motion]" : "");
    emit_event("NAV", buf, moved * 1000.0);
    return !abort_;
  }

  // forward in 5 cm steps (front band checked by reverse_straight) until ok() holds, at most max_m; true when it holds
  bool creep_forward_until(const std::string & label, double max_m, const std::string & what,
    const std::function<bool()> & ok)
  {
    double total = 0.0;
    while (!abort_ && !dry_run_ && total < max_m - 1e-3) {
      if (ok()) {return true;}
      double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
      if (!odom_xy(x0, y0)) {break;}
      reverse_straight(label, 0.05, what, +1);
      if (!odom_xy(x1, y1) || std::hypot(x1 - x0, y1 - y0) < 0.01) {break;}   // refused / blocked ahead
      total += std::hypot(x1 - x0, y1 - y0);
    }
    return ok();
  }

  // Escape when the robot's footprint slightly overlaps a lethal costmap cell (error 205: "Start occupied"), e.g.
  // parallel to a bin or wall where pure fore/aft nudges stay on the lethal edge: turn <= 90 deg toward the nearest
  // costmap-free pose and step 14-22 cm into it while checking live /scan.
  bool escape_start_occupied(const std::string & label)
  {
    if (dry_run_) {return false;}
    double rx = 0, ry = 0, ryaw = 0;
    if (!map_pose(rx, ry, ryaw)) {return false;}
    struct Cand {double move_off_deg; double turn_deg; int dir;};
    const std::array<Cand, 10> cands{{
      {0.0, 0.0, +1}, {180.0, 0.0, -1},
      {35.0, 35.0, +1}, {-35.0, -35.0, +1},
      {60.0, 60.0, +1}, {-60.0, -60.0, +1},
      {145.0, -35.0, -1}, {-145.0, 35.0, -1},
      {90.0, 90.0, +1}, {-90.0, -90.0, +1}
    }};
    for (double d : {0.15, 0.23}) {
      for (const auto & c : cands) {
        const double move_yaw = ryaw + c.move_off_deg * M_PI / 180.0;
        const double turn_rad = c.turn_deg * M_PI / 180.0;
        const double end_yaw = ryaw + turn_rad;
        const double gx = rx + d * std::cos(move_yaw), gy = ry + d * std::sin(move_yaw);
        if (footprint_lethal_hit(gx, gy, end_yaw, 0.03)) {continue;}
        if (std::abs(turn_rad) > 0.05) {
          // Verify /scan side clearance in the direction of the turn before rotating away from the wall/bin
          const Band side_b{footprint_[0] - 0.03, footprint_[1] + 0.03,
            turn_rad > 0 ? footprint_[2] : footprint_[2] - 0.08,
            turn_rad > 0 ? footprint_[3] + 0.08 : footprint_[3]};
          if (scan_points_in(side_b) != 0) {continue;}
        }
        if (std::abs(turn_rad) > 0.05 && turn_scan_hits(turn_rad, turn_scan_pad_m_) >= 2) {continue;}   // corner sweep
        if (std::abs(turn_rad) > 0.05 && !turn_in_place(turn_rad)) {return false;}
        const int n_way = scan_points_in(c.dir < 0 ? rear_band(d) : front_band(d));
        if (n_way != 0) {
          if (std::abs(turn_rad) > 0.05) {turn_in_place(-turn_rad);}
          continue;
        }
        char buf[200];
        std::snprintf(buf, sizeof(buf), "start-occupied escape (%+.0f deg, %s %.0f mm)",
          c.turn_deg, c.dir > 0 ? "fwd" : "rev", d * 1000);
        return reverse_straight(label, d, buf, c.dir);
      }
    }
    return false;
  }

  std::optional<std::array<double, 2>> find_clear_corridor_wp(double wx, double wy, double yaw_hint)
  {
    if (!rotation_lethal_hit(wx, wy) && !footprint_lethal_hit(wx, wy, yaw_hint, 0.015)) {
      return std::array<double, 2>{wx, wy};
    }
    for (double r : {0.08, 0.16, 0.24, 0.32}) {
      for (int k = 0; k < 12; ++k) {
        const double a = (2.0 * M_PI * k) / 12.0;
        const double cx = wx + r * std::cos(a), cy = wy + r * std::sin(a);
        if (!rotation_lethal_hit(cx, cy) && !footprint_lethal_hit(cx, cy, yaw_hint, 0.015)) {
          return std::array<double, 2>{cx, cy};
        }
      }
    }
    return std::nullopt;
  }

  std::vector<std::array<double, 2>> corridor_waypoints_for(double rx, double ry, double gx, double gy)
  {
    std::vector<std::array<double, 2>> out;
    if (!corridor_waypoints_enabled_ || corridor_hubs_xy_.size() < 8 || std::hypot(gx - rx, gy - ry) < 0.35) {
      return out;
    }
    const std::array<double, 2> w_west{corridor_hubs_xy_[0], corridor_hubs_xy_[1]};
    const std::array<double, 2> w_center{corridor_hubs_xy_[2], corridor_hubs_xy_[3]};
    const std::array<double, 2> w_east{corridor_hubs_xy_[4], corridor_hubs_xy_[5]};
    const std::array<double, 2> w_ne{corridor_hubs_xy_[6], corridor_hubs_xy_[7]};

    // Real arena interior partitions:
    //   - North central partition: x ~ 0.10..0.25, y >= 0.80 (separates NW bay from east arena)
    //   - South central partition: x ~ 0.93, y <= -0.16 (extends ~4 cm further north than static PGM)
    const auto in_nw = [](double x, double y) {return x < 0.28 && y > 0.48;};
    const auto in_east = [](double x, double /*y*/) {return x > 0.32;};
    const auto in_ne_bin = [](double x, double y) {return x > 0.88 && y > 0.58;};

    std::vector<std::array<double, 2>> raw;
    if (in_nw(rx, ry) && in_east(gx, gy)) {
      raw.push_back(w_west);
      raw.push_back(w_center);
      if (in_ne_bin(gx, gy)) {
        raw.push_back(w_ne);
      } else if (gx > 0.88) {
        raw.push_back(w_east);
      }
    } else if (in_east(rx, ry) && in_nw(gx, gy)) {
      if (in_ne_bin(rx, ry)) {
        raw.push_back(w_ne);
      } else if (rx > 0.88 && ry < 0.26) {
        raw.push_back(w_east);
      }
      raw.push_back(w_center);
      raw.push_back(w_west);
    }
    // No hubs for crossings near the South central partition (removed): "min(y) < 0.26" sent every pick
    // stop south of y 0.26 north to W_center and back down (S route,
    // stalls at both hubs). The lattice keeps the partition tip with the full footprint (leg bank: 512/512 legs ok).

    double prev_x = rx, prev_y = ry;
    for (size_t i = 0; i < raw.size(); ++i) {
      const double wx = raw[i][0], wy = raw[i][1];
      if (std::hypot(wx - prev_x, wy - prev_y) < 0.16 || std::hypot(gx - wx, gy - wy) < 0.15) {continue;}
      const double next_x = (i + 1 < raw.size()) ? raw[i + 1][0] : gx;
      const double next_y = (i + 1 < raw.size()) ? raw[i + 1][1] : gy;
      const double yaw_hint = std::atan2(next_y - wy, next_x - wx);
      if (const auto clear_wp = find_clear_corridor_wp(wx, wy, yaw_hint)) {
        out.push_back(*clear_wp);
        prev_x = (*clear_wp)[0];
        prev_y = (*clear_wp)[1];
      }
    }
    return out;
  }

  // accept: after a failed goal, checked before any escape move; true = good enough where it stopped (the leg succeeds)
  // handoff: checked while Nav2 is driving; true = cancel Nav2, confirm silence, and hand off seamlessly
  bool run_nav_leg(
    const std::vector<double> & xyyaw_in, const std::string & label, int exclude_id = -1,
    const geometry_msgs::msg::Point * face = nullptr, const std::function<bool()> & accept = {},
    const std::function<bool()> & handoff = {}, bool allow_corridor = true)
  {
    if (skip_nav_) {
      emit_event("NAV", "skip_nav=true (" + label + ")");
      return true;
    }
    const auto checked = clear_goal(xyyaw_in, label, exclude_id, face);
    if (!checked) {return false;}

    double rx0 = 0.0, ry0 = 0.0, ryaw0 = 0.0;
    if (allow_corridor && map_pose(rx0, ry0, ryaw0)) {
      const auto wps = corridor_waypoints_for(rx0, ry0, (*checked)[0], (*checked)[1]);
      if (!wps.empty()) {
        std::string wp_desc;
        for (size_t i = 0; i < wps.size(); ++i) {
          char wbuf[64];
          std::snprintf(wbuf, sizeof(wbuf), "%s(%.0f, %.0f)", i == 0 ? "" : " -> ",
            wps[i][0] * 1000.0, wps[i][1] * 1000.0);
          wp_desc += wbuf;
        }
        emit_event("NAV", label + ": routing via safe corridor waypoints " + wp_desc + " mm");
        for (size_t i = 0; i < wps.size() && !abort_ && !stuck_; ++i) {
          const double next_x = (i + 1 < wps.size()) ? wps[i + 1][0] : (*checked)[0];
          const double next_y = (i + 1 < wps.size()) ? wps[i + 1][1] : (*checked)[1];
          const double wp_yaw = std::atan2(next_y - wps[i][1], next_x - wps[i][0]);
          const std::vector<double> wp_pose{wps[i][0], wps[i][1], wp_yaw};
          const double wx = wps[i][0], wy = wps[i][1];
          const int saved_goals = tb_.goals;
          auto wp_handoff = [this, wx, wy]() {
              double cx = 0.0, cy = 0.0, cyaw = 0.0;
              return !abort_ && !dropped_ && map_pose(cx, cy, cyaw) &&
                     std::hypot(wx - cx, wy - cy) <= corridor_wp_handoff_m_;
            };
          const bool wp_ok = run_nav_leg(
            wp_pose, label + "_wp" + std::to_string(i + 1), exclude_id, nullptr, {}, wp_handoff, false);
          if (wp_ok) {
            tb_.goals = saved_goals;   // fly-by corridor hub does not consume final target approach goal budget
          } else {
            emit_event("NAV", label + ": corridor wp" + std::to_string(i + 1) +
              " not reached -> continuing to final goal");
            break;
          }
        }
        if (abort_ || stuck_) {return false;}
      }
    }

    // short leg: no Nav2. MPPI could not turn in place onto a goal 12 cm ahead and stalled
    // (target_0 side reach from the start pose); the approach controller turns to the point, drives straight and turns
    // to the goal yaw. clear_goal already checked the goal pose; the drive is short.
    if (!handoff && short_leg_direct_m_ > 0.0 && map_pose(rx0, ry0, ryaw0) &&
      std::hypot((*checked)[0] - rx0, (*checked)[1] - ry0) <= short_leg_direct_m_ &&
      straight_path_clear(rx0, ry0, (*checked)[0], (*checked)[1], 0.0) &&
      short_leg_turns_clear(rx0, ry0, ryaw0, *checked))
    {
      approach_straight_map(*checked, label + "_short");
      double x1 = 0, y1 = 0, yaw1 = 0;
      if (map_pose(x1, y1, yaw1) && std::hypot((*checked)[0] - x1, (*checked)[1] - y1) <= 0.06 &&
        std::abs(std::remainder((*checked)[2] - yaw1, 2.0 * M_PI)) <= 0.20)
      {
        emit_event("NAV", "arrived at " + label + " (short leg, approach controller)");
        return true;
      }
      emit_event("NAV", label + ": short leg by the approach controller did not arrive -> Nav2");
    }

    depart_align(*checked, label);
    for (int tries = 0;; ++tries) {
      if (send_nav_goal(*checked, label, handoff)) {return true;}
      if (!abort_ && accept && accept()) {return true;}
      if (abort_ || stuck_ || !nav_reverse_recovery_ || nav_reverse_m_ < 0.005 || tries >= nav_reverse_max_per_leg_) {
        return false;
      }
      if (!budget_left("escape") || !budget_left("goal")) {return false;}
      if (tb_.active) {++tb_.escapes;}
      bool freed = false;
      if (last_nav_error_code_ == nav2_msgs::action::ComputePathToPose::Result::START_OCCUPIED) {
        freed = escape_start_occupied(label);
      }
      // back out along the driven trail; no trail -> straight backup; neither possible (something right behind,
      // e.g. a bin; or only turned in place) -> nudge forward when the front is free (it got stuck with a
      // bin 24 cm behind and nothing within 50 cm in front, every escape refused)
      if (!freed && !abort_) {
        const int esc = trail_retrace(label);   // 1 moved, 0 refused / no motion, -1 no trail
        freed = esc > 0 || (esc < 0 && reverse_recover(label));
      }
      if (!freed && !abort_) {freed = reverse_straight(label, nav_reverse_m_, "forward nudge", +1);}
      if (!freed) {return false;}
      emit_event("NAV", "retrying " + label + " after the escape move");
    }
  }

  // ---- per-target budget (tb_): one pick-loop visit of a target, shared by all its nested retries

  void budget_start(int id)
  {
    tb_ = TargetBudget{};
    tb_.active = true;
    tb_.id = id;
    tb_.t0 = ros_s();
    const bool dup = dup_of_.count(id) > 0;
    tb_.goals_max = dup ? std::min(dup_nav_goals_max_, target_nav_goals_max_) : target_nav_goals_max_;
    tb_.angles_max = dup ? 1 : target_angles_max_;
  }

  void budget_stop() {tb_.active = false;}

  // false (and tb_.spent set, once logged) when the visit has used up its time / Nav2 goals / angles: the visit
  // ends. Escapes are not sticky: none left = the leg fails without one, other angles still go.
  bool budget_left(const char * what)
  {
    if (!tb_.active) {return true;}
    if (tb_.spent.empty() && std::string(what) == "escape" && tb_.escapes >= target_escapes_max_) {
      emit_event("NAV", "target #" + std::to_string(tb_.id) + ": no escape move left (" +
        std::to_string(tb_.escapes) + " / " + std::to_string(target_escapes_max_) + ")");
      return false;
    }
    if (tb_.spent.empty()) {
      const double el = ros_s() - tb_.t0;
      char buf[64];
      if (target_budget_s_ > 0.0 && el >= target_budget_s_) {
        std::snprintf(buf, sizeof(buf), "time %.0f / %.0f s", el, target_budget_s_);
      } else if (std::string(what) == "goal" && tb_.goals >= tb_.goals_max) {
        std::snprintf(buf, sizeof(buf), "Nav2 goals %d / %d", tb_.goals, tb_.goals_max);
      } else if (std::string(what) == "angle" && tb_.angles >= tb_.angles_max) {
        std::snprintf(buf, sizeof(buf), "approach angles %d / %d", tb_.angles, tb_.angles_max);
      } else {
        return true;
      }
      tb_.spent = buf;
      char ev[200];
      std::snprintf(ev, sizeof(ev), "target #%d: budget spent (%s; %.0f s, %d goals, %d escapes, %d angles)", tb_.id,
        buf, el, tb_.goals, tb_.escapes, tb_.angles);
      emit_event("FAIL", ev);
    }
    return false;
  }

  // ---- scan while driving (drive_scan_*): arm folded inside the footprint, joint1 sweeping, search captures

  std::array<double, 4> drive_scan_q(double j1) const
  {
    return {j1, drive_scan_q234_[0], drive_scan_q234_[1], drive_scan_q234_[2]};
  }

  void send_arm_rest(const std::array<double, 4> & q, double duration_s)
  {
    if (uncertain_low_release_latched_.load() ||
      (arm_motion_inhibited_until_fjt_clear_.load() && !ensure_no_unresolved_arm_fjt(0.5)))
    {
      RCLCPP_WARN(get_logger(), "팔 대기 자세 전송 차단 | 놓기 상태 또는 이전 동작 미확인");
      return;
    }
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {q[0], q[1], q[2], q[3]};
    pt.velocities = {0.0, 0.0, 0.0, 0.0};   // quintic rest-to-rest: slow at both sweep ends, no jerk
    pt.accelerations = {0.0, 0.0, 0.0, 0.0};
    pt.time_from_start = rclcpp::Duration::from_seconds(duration_s);
    t.points.push_back(pt);
    std::lock_guard<std::mutex> fjt_lk(arm_fjt_owner_mutex_);
    if (uncertain_low_release_latched_.load() || active_arm_fjt_ != nullptr ||
      arm_motion_inhibited_until_fjt_clear_.load())
    {
      RCLCPP_WARN(get_logger(), "팔 대기 자세 전송 차단 | 이전 동작이 진행 중이거나 미완료");
      return;
    }
    arm_pub_->publish(t);
  }

  // standing still before the Nav2 leg: fold into the scan pose (joint1 0), then sweep + capture in a thread.
  // Not while carrying (the item hides the view and the arm stays in the carry pose) or inside a bin bay.
  void drive_scan_start(const std::string & label)
  {
    if (!drive_scan_enabled_ || dry_run_ || skip_nav_ || carrying_ || drive_scan_run_ || target_gaze_run_ ||
      pocket_ctx_.state != PocketState::OUTSIDE || label == "start_home" || open_targets() >= target_trash_count_)
    {
      return;
    }
    const auto q0 = drive_scan_q(0.0);
    move_arm_and_gripper(q0, gripper_open_m_, 1.5);   // masks were traced with the gripper open
    const auto timer = ros_timer();
    while (!abort_ && !timer.expired(5.0) && max_abs_diff(arm_q(), q0) > 0.05) {std::this_thread::sleep_for(50ms);}
    if (abort_ || max_abs_diff(arm_q(), q0) > 0.05) {
      emit_event("SEARCH", "drive scan off for " + label + ": arm did not reach the scan pose");
      return;
    }
    drive_scan_run_ = true;
    drive_scan_thread_ = std::thread([this, label]() {
        int n = 0, found = 0;
        double dir = 1.0, target = drive_scan_j1_max_;
        send_arm_rest(drive_scan_q(target), std::abs(target - arm_q()[0]) / drive_scan_speed_ + 0.3);
        auto next_cap = std::chrono::steady_clock::now();
        while (drive_scan_run_ && !abort_) {
          if (std::abs(arm_q()[0] - target) < 0.06) {
            dir = -dir;
            target = dir * drive_scan_j1_max_;
            send_arm_rest(drive_scan_q(target), 2.0 * drive_scan_j1_max_ / drive_scan_speed_);
          }
          if (std::chrono::steady_clock::now() >= next_cap) {
            next_cap = std::chrono::steady_clock::now() +
              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(drive_scan_period_s_));
            const auto res = search_capture("mv" + std::to_string(drive_scan_seq_++), nullptr, true);
            ++n;
            if (res && res->message.find(" 0 detections") == std::string::npos) {++found;}
          }
          std::this_thread::sleep_for(50ms);
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "drive scan during %s: %d captures, %d with detections", label.c_str(), n,
          found);
        emit_event("SEARCH", buf);
      });
  }

  // stop the sweep and bring joint1 back to 0 inside the footprint (then any arm move starts from there)
  void drive_scan_stop()
  {
    if (!drive_scan_run_.exchange(false)) {return;}
    if (drive_scan_thread_.joinable()) {drive_scan_thread_.join();}
    if (!abort_) {move_arm_wait(drive_scan_q(0.0));}
  }

  struct DriveScanScope
  {
    MissionNode * m;
    DriveScanScope(MissionNode * node, const std::string & label) : m(node) {m->drive_scan_start(label);}
    ~DriveScanScope() {m->drive_scan_stop();}
  };

  // ---- active Wrist-D435 target gaze tracking (v6 style): keeps target centered in camera across 2.2 m -> 0.27 m
  static double smoothstep01(double x)
  {
    const double u = std::clamp(x, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
  }

  std::array<double, 4> compute_target_gaze_from_base(
    double bx, double by, double tz, double prev_j1) const
  {
    const double dx_j1 = bx - arm_joint1_x_m_;
    const double r_tgt = std::max(0.16, std::hypot(dx_j1, by));
    double j1_axis = std::atan2(by, dx_j1);

    // Prevent +/-180 deg turret whip if target briefly crosses the rear branch-cut directly behind the robot
    if (dx_j1 < -0.04 && std::abs(j1_axis) > 2.55 && std::abs(prev_j1) > 2.15 && (j1_axis * prev_j1) < 0.0) {
      j1_axis = std::copysign(2.85, prev_j1);
    }

    // C1 smoothstep blend (0.46 m -> 0.29 m) avoids abrupt derivative corners during the final approach glide
    const double w_close = smoothstep01((0.46 - r_tgt) / (0.46 - 0.29));
    // Compensate +32.5 mm lateral offset of D435 color lens on link5 at mid/far range, blending into exact obs_q[0] near stop
    const double j1_opt = j1_axis - std::asin(std::clamp(0.0325 / std::max(0.20, r_tgt), -0.20, 0.20));
    const double j1_arrival = std::abs(j1_axis) > 0.15 ? j1_axis : kLookPose[0];
    double des_j1 = (1.0 - w_close) * j1_opt + w_close * j1_arrival;
    if (std::abs(des_j1) > target_gaze_j1_max_rad_) {
      // further round than allowed: stay on the side already turned to (no swing across the rear)
      des_j1 = std::copysign(target_gaze_j1_max_rad_, std::abs(prev_j1) > 0.3 ? prev_j1 : des_j1);
    }

    // v6 shoulder/elbow gaze curve (r_ee <= 151 mm inside +-155 mm side & +80 mm front footprint, z_ee >= 231 mm above LiDAR),
    // with C1 smoothstep rear-bumper tuck (q2=-1.05, q3=+0.05 -> x_rear = -174 mm inside -200 mm rear bumper while staying
    // >1.58 rad clear of real URDF j3 lower limit -1.5324 rad) when |des_j1| > 117 deg (2.05 rad).
    const double alpha_near = smoothstep01((0.72 - r_tgt) / (0.72 - 0.29));
    double q2 = (1.0 - alpha_near) * (-0.88) + alpha_near * kLookPose[1];
    double q3 = (1.0 - alpha_near) * (0.46) + alpha_near * kLookPose[2];
    const double w_rear = smoothstep01((std::abs(des_j1) - 2.05) / 0.45);
    q2 = (1.0 - w_rear) * q2 + w_rear * (-1.05);
    q3 = (1.0 - w_rear) * q3 + w_rear * (0.05);

    // Exact Wrist-D435 optical vertical ray solve for joint4 (centers target vertically across 0.35 m .. 2.2 m,
    // then settles seamlessly onto kLookPose[3] over 0.46 m -> 0.29 m):
    const double q23 = q2 + q3;
    const double r3 = 0.024 * std::cos(q2) + 0.128 * std::sin(q2);
    const double z3 = 0.1675 - 0.024 * std::sin(q2) + 0.128 * std::cos(q2);
    const double r4 = r3 + 0.124 * std::cos(q23);
    const double z4 = z3 - 0.124 * std::sin(q23);
    double q4_est = (1.0 - alpha_near) * 0.44 + alpha_near * kLookPose[3];
    for (int it = 0; it < 2; ++it) {
      const double q234 = q23 + q4_est;
      const double r_cam = r4 + 0.047974 * std::cos(q234) + 0.063623 * std::sin(q234);
      const double z_cam = z4 - 0.047974 * std::sin(q234) + 0.063623 * std::cos(q234);
      const double pitch_want = std::clamp(std::atan2(z_cam - tz, std::max(0.12, r_tgt - r_cam)), 0.14, 1.22);
      q4_est = std::clamp(pitch_want - (M_PI / 6.0) - q23, -1.10, 1.85);
    }
    const double des_q4 = std::clamp((1.0 - w_close) * q4_est + w_close * kLookPose[3], -1.10, 1.85);
    return {des_j1, q2, q3, des_q4};
  }

  void target_gaze_start(const factrio_interfaces::msg::TrashTarget & t, const std::string & /*label*/)
  {
    if (!target_gaze_enabled_ || dry_run_ || skip_nav_ || carrying_ || target_gaze_run_) {
      return;
    }
    drive_scan_stop();
    // Open gripper once at start so fingers stay clear of the Wrist-D435 FoV and ready for verify/pick
    {
      trajectory_msgs::msg::JointTrajectory g;
      g.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gp;
      gp.positions = {gripper_open_m_};
      gp.time_from_start = rclcpp::Duration::from_seconds(0.6);
      g.points.push_back(gp);
      gripper_pub_->publish(g);
    }
    const double tx = t.position.x;
    const double ty = t.position.y;
    const double tz = 0.45 * std::clamp(static_cast<double>(t.height_m), 0.04, 0.16);
    const bool sim_clock = get_parameter("use_sim_time").as_bool();
    target_gaze_paused_ = false;
    target_gaze_run_ = true;
    target_gaze_thread_ = std::thread([this, tx, ty, tz, sim_clock]() {
        // Hybrid Velocity-Feedforward + Deadband Hold Gaze Tracker:
        //   1) Filters robot translation `(rx, ry)` in the FIXED `map` frame (`tau_map = 0.06 s`) instead of filtering
        //      `(bx, by)` in the rotating `base_footprint` frame (which added 300 ms yaw phase lag during turns!).
        //   2) Reads live gyro-fused `/odom` `wz` (`angular.z`) and `vx` (`linear.x`). While the chassis is turning
        //      (`|wz| >= 0.08 rad/s`), streams a 2-point C1 cubic Hermite spline (accelerations omitted -> zero quintic
        //      Runge overshoot!) at 10 Hz with exact counter-rotation velocity `dq1/dt = -wz` at `t1 = 0.16 s` and a
        //      smooth safety coast-to-rest point at `t2 = 0.34 s`.
        //   3) When the chassis is not turning (`|wz| < 0.06 rad/s`), settles cleanly and holds silent inside the
        //      deadband (`0.2 mrad` servo hold, zero shake). Also yields cleanly whenever `target_gaze_paused_` is set
        //      by `RearLookGuard` during a pre-reverse rear-camera check.
        const int sleep_ms = sim_clock ? 60 : 90;
        const double tau_map = std::clamp(target_gaze_xy_tau_s_ * 0.20, 0.02, 0.08);
        const double j1_vmax = sim_clock ? std::min(target_gaze_j1_speed_, 1.65) : std::min(target_gaze_j1_speed_, 1.65);
        const double arm_vmax = sim_clock ? 1.05 : 0.85;
        const double min_move_s = 0.42;

        std::array<double, 4> goal_q = arm_q();
        bool have_goal = false;
        bool tracking_turn = false;
        rclcpp::Time move_end = now();
        bool map_init = false;
        double rx_filt = 0.0, ry_filt = 0.0;
        double prev_yaw = 0.0, diff_wz = 0.0;
        bool yaw_init = false;
        auto prev_wall = std::chrono::steady_clock::now();
        bool first_tick = true;

        auto publish_turn_hermite = [&](const std::array<double, 4> & q1, double v_j1) -> bool {
            std::lock_guard<std::mutex> glk(gaze_arm_pub_mutex_);
            if (target_gaze_paused_.load() || !target_gaze_run_.load() || abort_.load()) {
              return false;
            }
            trajectory_msgs::msg::JointTrajectory jt;
            jt.joint_names = {"joint1", "joint2", "joint3", "joint4"};
            trajectory_msgs::msg::JointTrajectoryPoint p1;
            p1.positions = {q1[0], q1[1], q1[2], q1[3]};
            p1.velocities = {v_j1, 0.0, 0.0, 0.0};
            p1.time_from_start = rclcpp::Duration::from_seconds(0.16);
            jt.points.push_back(p1);
            trajectory_msgs::msg::JointTrajectoryPoint p2;
            const double q2_j1 = std::clamp(
              q1[0] + 0.09 * v_j1, -target_gaze_j1_max_rad_, target_gaze_j1_max_rad_);
            p2.positions = {q2_j1, q1[1], q1[2], q1[3]};
            p2.velocities = {0.0, 0.0, 0.0, 0.0};
            p2.time_from_start = rclcpp::Duration::from_seconds(0.34);
            jt.points.push_back(p2);
            arm_pub_->publish(jt);
            return true;
          };

        auto publish_gaze_rest = [&](const std::array<double, 4> & q_rest, double dur_s) -> bool {
            std::lock_guard<std::mutex> glk(gaze_arm_pub_mutex_);
            if (target_gaze_paused_.load() || !target_gaze_run_.load() || abort_.load()) {
              return false;
            }
            send_arm_rest(q_rest, dur_s);
            return true;
          };

        while (target_gaze_run_ && !abort_) {
          if (target_gaze_paused_.load()) {
            have_goal = false;
            tracking_turn = false;
            map_init = false;
            yaw_init = false;
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
            prev_wall = std::chrono::steady_clock::now();
            continue;
          }
          const auto now_wall = std::chrono::steady_clock::now();
          const double dt = first_tick ? 0.0 :
            std::clamp(std::chrono::duration<double>(now_wall - prev_wall).count(), 0.02, 0.20);
          prev_wall = now_wall;
          first_tick = false;

          double rx = 0.0, ry = 0.0, ryaw = 0.0;
          if (map_pose(rx, ry, ryaw)) {
            if (!map_init) {
              rx_filt = rx;
              ry_filt = ry;
              map_init = true;
            } else {
              const double alpha = dt / (tau_map + dt);
              rx_filt += alpha * (rx - rx_filt);
              ry_filt += alpha * (ry - ry_filt);
            }
            if (yaw_init && dt > 0.0) {
              const double w = std::remainder(ryaw - prev_yaw, 2.0 * M_PI) / dt;
              diff_wz += (dt / (0.08 + dt)) * (w - diff_wz);
            }
            prev_yaw = ryaw;
            yaw_init = true;

            double live_vx = 0.0, live_wz = diff_wz;
            {
              std::lock_guard<std::mutex> lk(odom_twist_mutex_);
              if (odom_twist_rx_.time_since_epoch().count() > 0 &&
                std::chrono::duration<double>(now_wall - odom_twist_rx_).count() < 0.35)
              {
                live_vx = odom_vx_;
                live_wz = odom_wz_;
              }
            }

            const double c_now = std::cos(ryaw), s_now = std::sin(ryaw);
            const double bx_now = c_now * (tx - rx_filt) + s_now * (ty - ry_filt);
            const double by_now = -s_now * (tx - rx_filt) + c_now * (ty - ry_filt);
            const auto act_q = arm_q();
            const double ref_j1 = have_goal ? goal_q[0] : act_q[0];
            const auto des_now = compute_target_gaze_from_base(bx_now, by_now, tz, ref_j1);

            const bool turning_hold_block =
              target_gaze_turn_hold_rad_s_ > 0.0 && std::abs(live_wz) > target_gaze_turn_hold_rad_s_;
            const bool active_chassis_turn = !turning_hold_block && std::abs(live_wz) >= 0.08;
            const rclcpp::Time t_now = now();
            const bool rest_moving = have_goal && !tracking_turn && t_now < move_end;

            if (active_chassis_turn && (!rest_moving || std::abs(des_now[0] - act_q[0]) < 0.55)) {
              // Predict pose at t1 = 0.16 s ahead so JTC cubic Hermite tracks chassis rotation with zero lag!
              constexpr double kLeadS = 0.16;
              const double ryaw_lead = ryaw + kLeadS * live_wz;
              const double rx_lead = rx_filt + kLeadS * live_vx * c_now;
              const double ry_lead = ry_filt + kLeadS * live_vx * s_now;
              const double cl = std::cos(ryaw_lead), sl = std::sin(ryaw_lead);
              const double bx_lead = cl * (tx - rx_lead) + sl * (ty - ry_lead);
              const double by_lead = -sl * (tx - rx_lead) + cl * (ty - ry_lead);
              auto q_lead = compute_target_gaze_from_base(bx_lead, by_lead, tz, act_q[0]);
              // Rate-clamp each joint step to kLeadS * vmax (0.16 s horizon) so cubic Hermite never exceeds vmax,
              // and align feedforward velocity with the slew direction while catching up to a large step (e.g. after RearLookGuard)!
              const double raw_q1 = q_lead[0];
              const double max_dj1 = j1_vmax * kLeadS;
              const double max_darm = arm_vmax * kLeadS;
              q_lead[0] = std::clamp(q_lead[0], act_q[0] - max_dj1, act_q[0] + max_dj1);
              q_lead[0] = std::clamp(q_lead[0], -target_gaze_j1_max_rad_, target_gaze_j1_max_rad_);
              for (size_t j = 1; j < 4; ++j) {
                q_lead[j] = std::clamp(q_lead[j], act_q[j] - max_darm, act_q[j] + max_darm);
              }
              const bool slewing = std::abs(raw_q1 - act_q[0]) > max_dj1 + 1e-4;
              double v_j1 = slewing ?
                std::copysign(j1_vmax, q_lead[0] - act_q[0]) :
                std::clamp(-live_wz, -j1_vmax, j1_vmax);
              // Taper feedforward velocity smoothly to 0 near +-target_gaze_j1_max_rad_
              const double dist_to_lim = (v_j1 >= 0.0) ?
                (target_gaze_j1_max_rad_ - q_lead[0]) : (q_lead[0] + target_gaze_j1_max_rad_);
              if (dist_to_lim < 0.20) {
                v_j1 *= std::clamp(dist_to_lim / 0.20, 0.0, 1.0);
              }
              if (publish_turn_hermite(q_lead, v_j1)) {
                goal_q = q_lead;
                have_goal = true;
                tracking_turn = true;
                move_end = t_now + rclcpp::Duration::from_seconds(0.18);
              }
            } else if (tracking_turn && std::abs(live_wz) < 0.06) {
              // Chassis finished turning: settle smoothly onto exact stationary gaze pose and switch back to quiet hold
              double dur = 0.30;
              for (size_t j = 0; j < 4; ++j) {
                const double vmax = j == 0 ? j1_vmax : arm_vmax;
                dur = std::max(dur, 1.875 * std::abs(des_now[j] - act_q[j]) / vmax);
              }
              if (publish_gaze_rest(des_now, dur)) {
                goal_q = des_now;
                tracking_turn = false;
                have_goal = true;
                move_end = t_now + rclcpp::Duration::from_seconds(dur);
              }
            } else {
              double d_j1 = std::abs(des_now[0] - goal_q[0]), d_pitch = 0.0;
              for (size_t j = 1; j < 4; ++j) {d_pitch = std::max(d_pitch, std::abs(des_now[j] - goal_q[j]));}
              bool send = false;
              if (!have_goal) {
                send = true;
              } else if (!rest_moving) {
                send = !turning_hold_block &&
                  (d_j1 > target_gaze_hold_j1_rad_ || d_pitch > target_gaze_hold_pitch_rad_);
              }
              if (send) {
                double dur = min_move_s;
                for (size_t j = 0; j < 4; ++j) {
                  const double vmax = j == 0 ? j1_vmax : arm_vmax;
                  dur = std::max(dur, 1.875 * std::abs(des_now[j] - act_q[j]) / vmax);
                }
                if (publish_gaze_rest(des_now, dur)) {
                  goal_q = des_now;
                  have_goal = true;
                  tracking_turn = false;
                  move_end = t_now + rclcpp::Duration::from_seconds(dur);
                }
              }
            }
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        }
        // scope exit: a running move just finishes (both Hermite p2 and send_arm_rest end at v=0)
      });
  }

  void target_gaze_stop()
  {
    target_gaze_paused_ = false;
    if (!target_gaze_run_.exchange(false)) {return;}
    if (target_gaze_thread_.joinable()) {target_gaze_thread_.join();}
  }

  struct TargetGazeScope
  {
    MissionNode * m;
    TargetGazeScope(MissionNode * node, const factrio_interfaces::msg::TrashTarget & t, const std::string & label)
    : m(node)
    {
      m->target_gaze_start(t, label);
    }
    ~TargetGazeScope() {m->target_gaze_stop();}
  };

  // target (map) seen from the joint1 axis at the current pose: radius (m) and joint1 angle (rad); false: no pose
  bool target_from_joint1(const geometry_msgs::msg::Point & p, double & r, double & j1)
  {
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw)) {return false;}
    const double c = std::cos(yaw), s = std::sin(yaw);
    const double bx = c * (p.x - x) + s * (p.y - y), by = -s * (p.x - x) + c * (p.y - y);
    r = std::hypot(bx - arm_joint1_x_m_, by);
    j1 = std::atan2(by, bx - arm_joint1_x_m_);
    return true;
  }

  // inside gpt_action's grasp ring from here (upright / lying by the search height, gpt_action's 68 mm split)
  bool in_arm_reach(const factrio_interfaces::msg::TrashTarget & t, double & r, double & j1)
  {
    if (!target_from_joint1(t.position, r, j1)) {return false;}
    const bool upright = t.height_m >= 0.068;
    if (pick_backend_ == "vla") {
      const auto it_lost = target_pick_lost_.find(t.id);
      if (it_lost != target_pick_lost_.end() && it_lost->second > 0) {return false;}
    }
    const auto & ring = upright ? reach_upright_r_ : reach_lying_r_;
    if (ring.size() != 2 || std::abs(j1) > 172.0 * M_PI / 180.0 || r < ring[0] + reach_margin_m_ ||
      r > ring[1] - reach_margin_m_)
    {
      return false;
    }
    // a long lying item: the jaws close across the joint1 -> item line, so its long axis must lie along that line
    // (PET 62 deg off at joint1 +125 deg -> jaw span 133 mm > 63 mm, pick_bad_orientation)
    if (!upright && t.length_m > 1.5 * std::max(t.width_m, 1e-3) && std::isfinite(t.yaw_rad)) {
      double x = 0, y = 0, yaw = 0;
      if (!map_pose(x, y, yaw)) {return false;}
      const double off = std::abs(std::remainder(t.yaw_rad - (yaw + j1), M_PI));
      if (off > reach_axis_max_rad_) {return false;}
    }
    return true;
  }

  // a target seen only by drive-scan captures (moving camera) waits for drive_scan_min_obs sightings
  bool scan_confirmed(const factrio_interfaces::msg::TrashTarget & t) const
  {
    if (t.n_obs >= drive_scan_min_obs_) {return true;}
    for (const auto & l : t.seen_in) {
      if (l.rfind("mv", 0) != 0) {return true;}
    }
    return false;
  }

  // ---- stuck detector: every Nav2 goal goes through here

  bool send_nav_goal(
    const std::vector<double> & xyyaw, const std::string & label, const std::function<bool()> & handoff = {})
  {
    if (stuck_) {
      emit_event("FAIL", "STUCK: no Nav2 goal sent for " + label);
      return false;
    }
    if (!budget_left("goal")) {return false;}
    if (tb_.active) {++tb_.goals;}
    double x0 = 0, y0 = 0, yaw0 = 0;
    const bool have_pose = map_pose(x0, y0, yaw0);
    last_nav_error_code_ = 0;
    bool ok = false;
    {
      DriveScanScope scan(this, label);
      ok = send_nav_goal_once(xyyaw, label, handoff);
    }
    if (ok) {
      stuck_fails_ = 0;
      stuck_level_ = 0;   // the episode is over: a later one starts the ladder again
      return true;
    }
    if (abort_ || dropped_ || !have_pose || stuck_fail_max_ <= 0) {return false;}
    // the goal itself is bad (planner: goal outside the map / occupied): says nothing about the robot's own spot
    if (last_nav_error_code_ == nav2_msgs::action::ComputePathToPose::Result::GOAL_OUTSIDE_MAP ||
      last_nav_error_code_ == nav2_msgs::action::ComputePathToPose::Result::GOAL_OCCUPIED)
    {
      return false;
    }
    if (stuck_fails_ == 0 || std::hypot(x0 - stuck_x_, y0 - stuck_y_) > stuck_radius_m_) {
      stuck_fails_ = 1;   // a new spot: the streak starts here
      stuck_x_ = x0;
      stuck_y_ = y0;
      return false;
    }
    if (++stuck_fails_ < stuck_fail_max_) {return false;}
    char buf[300];
    if (stuck_level_ < stuck_levels_max_) {
      // recovery ladder, one rung per stuck episode: wait (a person / moving box may leave; the next goal clears the
      // costmaps), then a checked move: level 0 escape along the trail / straight back / forward nudge, later levels
      // a Nav2 Spin (its own collision check) of +-90 deg, else the escape move again
      const int level = stuck_level_++;
      std::snprintf(buf, sizeof(buf), "stuck suspected: %d Nav2 goals failed from within %.0f mm of (%.0f, %.0f) mm "
        "(last %s) -> recovery %d/%d: wait %.0f s, then %s", stuck_fails_, stuck_radius_m_ * 1000, stuck_x_ * 1000,
        stuck_y_ * 1000, label.c_str(), level + 1, stuck_levels_max_, stuck_wait_s_, level == 0 ? "escape move" :
        "spin 90 deg");
      emit_event("NAV", buf);
      stop_base();
      sleep_abortable(stuck_wait_s_);
      costmap_clear_pending_ = true;
      bool moved = false;
      if (level > 0 && !abort_) {
        double x = 0, y = 0, yaw = 0;
        if (map_pose(x, y, yaw) && !rotation_lethal_hit(x, y)) {
          moved = spin_by(level % 2 ? M_PI / 2 : -M_PI / 2);
        }
        emit_event("NAV", std::string("stuck: spin ") + (moved ? "done" : "not possible here -> escape move"));
      }
      if (!moved && !abort_) {
        if (last_nav_error_code_ == nav2_msgs::action::ComputePathToPose::Result::START_OCCUPIED &&
          escape_start_occupied(label + " (stuck)"))
        {
          moved = true;
        }
      }
      if (!moved && !abort_) {
        const int esc = trail_retrace(label + " (stuck)");
        if (esc <= 0 && !abort_) {
          const bool freed = (esc < 0 && reverse_recover(label + " (stuck)")) ||
            reverse_straight(label + " (stuck)", nav_reverse_m_, "forward nudge", +1);
          if (!freed) {emit_event("NAV", "stuck: no escape move possible here (waited only)");}
        }
      }
      double x1 = 0, y1 = 0, yaw1 = 0;
      if (map_pose(x1, y1, yaw1)) {
        stuck_x_ = x1;
        stuck_y_ = y1;
      }
      stuck_fails_ = 0;
      return false;
    }
    // every rung tried and goals still fail from the same spot: physically trapped -> stop sending goals (moving on
    // blind is the unsafe option); the run ends with its result event
    stuck_ = true;
    stop_base();
    std::snprintf(buf, sizeof(buf), "STUCK: Nav2 goals still fail from within %.0f mm of (%.0f, %.0f) mm after %d "
      "recoveries (last %s) -> no more Nav2 goals this run", stuck_radius_m_ * 1000, stuck_x_ * 1000,
      stuck_y_ * 1000, stuck_levels_max_, label.c_str());
    emit_event("HOLD_STOP", buf);
    return false;
  }

  bool send_nav_goal_once(
    const std::vector<double> & xyyaw, const std::string & label, const std::function<bool()> & handoff = {})
  {
    if (!nav_client_->wait_for_action_server(5s)) {
      emit_event("FAIL", "NavigateToPose action server unavailable at " + label);
      return false;
    }

    if (clear_costmaps_before_nav_ && (clear_costmaps_always_ || costmap_clear_pending_)) {
      costmap_clear_pending_ = false;
      int cleared = 0;
      for (auto * c : {&clear_global_client_, &clear_local_client_}) {
        cleared += call_service(*c, std::make_shared<nav2_msgs::srv::ClearEntireCostmap::Request>(), 2.0) ? 1 : 0;
      }
      if (cleared < 2) {emit_event("NAV", "costmap clear before " + label + ": only " + std::to_string(cleared) + "/2 done");}
      std::this_thread::sleep_for(300ms);   // let the next scans re-mark what is really there
    }

    NavigateToPose::Goal goal;
    goal.pose.header.stamp = now();
    goal.pose.header.frame_id = "map";
    goal.pose.pose.position.x = xyyaw.size() > 0 ? xyyaw[0] : 0.0;
    goal.pose.pose.position.y = xyyaw.size() > 1 ? xyyaw[1] : 0.0;
    const double yaw = xyyaw.size() > 2 ? xyyaw[2] : 0.0;
    goal.pose.pose.orientation.z = std::sin(0.5 * yaw);
    goal.pose.pose.orientation.w = std::cos(0.5 * yaw);

    // bin look / delivery / far-look stops; not bin_search_* or open-floor pocket_entry_* (where Nav2 arrives along
    // its natural travel heading and ApproachPoint turns once cleanly into the bay without 60 s of MPPI hook-loop resets!)
    const bool precise = (label.rfind("bin_", 0) == 0 && label.rfind("bin_search_", 0) != 0) &&
      !precise_goal_checker_.empty();
    {
      std_msgs::msg::String sel;
      sel.data = precise ? precise_goal_checker_ : general_goal_checker_;
      const bool changed = sel.data != last_goal_checker_;
      goal_checker_pub_->publish(sel);
      last_goal_checker_ = sel.data;
      if (changed) {
        std::this_thread::sleep_for(100ms);   // the BT selector latches a changed checker before the goal starts
      }
    }
    emit_event("NAV", "sending goal -> " + label);
    auto gh_future = nav_client_->async_send_goal(goal);
    if (gh_future.wait_for(5s) != std::future_status::ready) {
      emit_event("FAIL", "Nav2 goal acceptance timeout at " + label);
      return false;
    }
    auto gh = gh_future.get();
    if (!gh) {
      emit_event("FAIL", "Nav2 goal rejected at " + label);
      return false;
    }

    auto res_future = nav_client_->async_get_result(gh);
    const auto timer = ros_timer();   // leg timeout and stall watchdog on ROS time (sim speed)
    struct TransitOff {
      MissionNode * m;
      const std::string & label;
      ~TransitOff() {m->transit_tags_off(label);}
    } transit_off{this, label};
    transit_prev_t_ = -1.0;
    transit_turning_ = true;   // until two poses give the turn rate
    // stall watchdog: reference pose re-armed whenever the base moved / turned enough
    double sx = 0, sy = 0, syaw = 0;
    bool have_ref = map_pose(sx, sy, syaw);
    double ref_t = 0.0, next_check = 0.0;
    auto cancel_and_wait = [&]() {
        auto cf = nav_client_->async_cancel_goal(gh);
        cf.wait_for(3s);
        res_future.wait_for(3s);   // the leg is really over before any recovery motion
        stop_base();
      };
    while (!timer.expired(nav_timeout_s_)) {
      transit_tags_tick(label);
      const double tnow = timer.elapsed();
      if (nav_stall_s_ > 0.0 && tnow >= next_check) {
        next_check = tnow + 0.25;
        double cx = 0, cy = 0, cyaw = 0;
        if (map_pose(cx, cy, cyaw)) {
          if (!have_ref || std::hypot(cx - sx, cy - sy) >= nav_stall_xy_m_ ||
            std::abs(std::remainder(cyaw - syaw, 2.0 * M_PI)) >= nav_stall_yaw_rad_)
          {
            sx = cx; sy = cy; syaw = cyaw; have_ref = true;
            ref_t = tnow;
          } else if (tnow - ref_t > nav_stall_s_) {
            costmap_clear_pending_ = true;
            cancel_and_wait();
            char buf[200];
            std::snprintf(buf, sizeof(buf), "Nav2 stalled at %s: < %.0f mm / %.0f deg in %.0f s at (%.0f, %.0f) mm",
              label.c_str(), nav_stall_xy_m_ * 1000, nav_stall_yaw_rad_ * 180.0 / M_PI, nav_stall_s_, cx * 1000,
              cy * 1000);
            emit_event("FAIL", buf);
            return precise && yaw_only_spin(xyyaw, label);
          }
        }
      }
      if (abort_) {
        nav_client_->async_cancel_goal(gh);
        emit_event("FAIL", "manual_safety_stop during " + label);
        return false;
      }
      if (dropped_) {   // carried item lost: stop here and look for it (handle_drop)
        nav_client_->async_cancel_goal(gh);
        emit_event("NAV", label + " cancelled: carried item dropped");
        return false;
      }
      if (handoff && handoff()) {
        auto cf = nav_client_->async_cancel_goal(gh);
        cf.wait_for(1500ms);
        const bool settled = res_future.wait_for(1500ms) == std::future_status::ready;
        if (!settled) {
          cancel_and_wait();
        }
        if (abort_ || dropped_) {return false;}
        emit_event("NAV", std::string("handoff at ") + label +
          (settled ? " -> approach_point (no stop)" : " -> approach_point (settled)"));
        return true;
      }
      if (res_future.wait_for(100ms) == std::future_status::ready) {
        const auto wrapped = res_future.get();
        if (wrapped.code == rclcpp_action::ResultCode::SUCCEEDED) {
          emit_event("NAV", "arrived at " + label);
          return true;
        }
        costmap_clear_pending_ = true;
        last_nav_error_code_ = wrapped.result ? wrapped.result->error_code : 0;
        const std::string emsg = wrapped.result ? wrapped.result->error_msg : std::string();
        emit_event("FAIL", "Nav2 aborted/canceled at " + label + " (error " + std::to_string(last_nav_error_code_) +
          (emsg.empty() ? "" : ": " + emsg) + ")");
        if (factrio_mission::localization_error(last_nav_error_code_)) {
          stop_base();
          abort_ = true;
          publish_hold();
          emit_event("HOLD_STOP", label + ": localization/TF failure -> hold; no escape, release or target blocking");
          return false;
        }
        return precise && yaw_only_spin(xyyaw, label);
      }
    }

    costmap_clear_pending_ = true;
    cancel_and_wait();
    emit_event("FAIL", "Nav2 timeout at " + label);
    return precise && yaw_only_spin(xyyaw, label);
  }

  // Nav2 Spin by dyaw (its own costmap collision check); true = rotated
  bool spin_by(double dyaw)
  {
    if (dry_run_ || !spin_client_->wait_for_action_server(2s)) {return false;}
    Spin::Goal g;
    g.target_yaw = dyaw;
    g.time_allowance = rclcpp::Duration::from_seconds(10.0);
    auto gf = spin_client_->async_send_goal(g);
    if (gf.wait_for(3s) != std::future_status::ready) {return false;}
    auto gh = gf.get();
    if (!gh) {return false;}
    auto rf = spin_client_->async_get_result(gh);
    const auto timer = ros_timer();
    while (rf.wait_for(50ms) != std::future_status::ready) {
      if (timer.expired(15.0)) {
        spin_client_->async_cancel_goal(gh);
        return false;
      }
    }
    return rf.get().code == rclcpp_action::ResultCode::SUCCEEDED;
  }

  // Before a target leg (gaze not started yet): turn in place toward the target when it is > face_target_min_deg off,
  // so the wrist camera starts on it from the front (after a bin drop the next target was often behind
  // and the gaze swung joint1 to the rear, then back during the depart turn). Swept footprint checked, else skipped.
  void face_target(const geometry_msgs::msg::Point & p, const std::string & label)
  {
    if (face_target_min_deg_ <= 0.0 || dry_run_ || skip_nav_ || carrying_) {return;}
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw)) {return;}
    const double err = std::remainder(std::atan2(p.y - y, p.x - x) - yaw, 2.0 * M_PI);
    if (std::abs(err) < face_target_min_deg_ * M_PI / 180.0) {return;}
    const double turn = err;   // the short way only; blocked -> depart_align handles the leg start
    if (!sweep_clear(x, y, yaw, turn, sweep_pad_m_)) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s: target %+.0f deg off, turning sweep blocked -> no face turn",
        label.c_str(), err * 180.0 / M_PI);
      emit_event("NAV", buf);
      return;
    }
    const bool ok = turn_in_place(turn);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s: face turn %+.0f deg toward the target (%s)", label.c_str(),
      turn * 180.0 / M_PI, ok ? "done" : "failed");
    emit_event("NAV", buf);
  }

  // Before a Nav2 leg: face the start of the global plan when it points > depart_align_min_deg away. MPPI blends
  // a needed turn into a forward arc; next to the bins that arc ran into them and wedged the robot
  // (probes: 2/4 legs then stuck without, 11/11 with this turn + bins drawn as boxes).
  void depart_align(const std::vector<double> & xyyaw, const std::string & label)
  {
    if (depart_align_min_deg_ <= 0.0 || xyyaw.size() < 3) {return;}
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw)) {return;}
    const bool open_floor = depart_open_clearance_m_ > 0.0 &&
      lethal_clearance(x, y, depart_open_clearance_m_) >= depart_open_clearance_m_;
    const double min_deg = open_floor ? std::max(depart_align_min_deg_, depart_open_min_deg_) : depart_align_min_deg_;
    // On open floor where the goal bearing itself is within min_deg, skip the extra /compute_path_to_pose round-trip
    if (open_floor && std::hypot(xyyaw[0] - x, xyyaw[1] - y) > depart_align_lookahead_m_ &&
      std::abs(std::remainder(std::atan2(xyyaw[1] - y, xyyaw[0] - x) - yaw, 2.0 * M_PI)) < min_deg * M_PI / 180.0)
    {
      return;
    }
    const auto poses = plan_poses(xyyaw[0], xyyaw[1], xyyaw[2]);
    if (!poses) {return;}
    const geometry_msgs::msg::Point * ahead = nullptr;
    const geometry_msgs::msg::PoseStamped * ahead_pose = nullptr;
    for (const auto & p : *poses) {
      if (std::hypot(p.pose.position.x - x, p.pose.position.y - y) > depart_align_lookahead_m_) {
        ahead = &p.pose.position;
        ahead_pose = &p;
        break;
      }
    }
    if (!ahead) {return;}
    // With MPPI vx_min=0.0 (no blind reverse in Nav2), a reverse-starting lattice plan must be converted into a
    // safe turn-in-place toward `travel` (or a trail_retrace along driven_trail_ until sweep_clear opens up).
    const double travel = std::atan2(ahead->y - y, ahead->x - x);
    const auto & q = ahead_pose->pose.orientation;
    const double heading = q.z == 0.0 && q.w == 0.0 ? travel : yaw_of(q);   // no orientation: assume forward
    const bool reverse_start = std::abs(std::remainder(travel - heading, 2.0 * M_PI)) > M_PI / 2.0;
    double err = std::remainder((reverse_start ? travel : heading) - yaw, 2.0 * M_PI);
    char buf[240];
    if (std::abs(err) < min_deg * M_PI / 180.0) {
      return;
    }
    if (!sweep_clear(x, y, yaw, err, sweep_pad_m_)) {
      // the other way round can be free (rear corner swings to the other side): try it before backing up
      const double alt = err - std::copysign(2.0 * M_PI, err);
      if (sweep_clear(x, y, yaw, alt, sweep_pad_m_)) {
        const bool ok = checked_turn(alt);
        std::snprintf(buf, sizeof(buf), "%s: depart turn %+.0f deg blocked, turned the other way %+.0f deg (%s)",
          label.c_str(), err * 180.0 / M_PI, alt * 180.0 / M_PI, ok ? "done" : "refused / failed");
        emit_event("NAV", buf);
        if (ok) {return;}
        map_pose(x, y, yaw);
        err = std::remainder((reverse_start ? travel : heading) - yaw, 2.0 * M_PI);
        if (std::abs(err) < min_deg * M_PI / 180.0) {return;}
      }
      const int esc = trail_retrace(label, depart_free_m_, "depart free");
      double x2 = x, y2 = y, yaw2 = yaw;
      map_pose(x2, y2, yaw2);
      const bool still = esc <= 0 || !sweep_clear(x2, y2, yaw2, err, sweep_pad_m_);
      std::snprintf(buf, sizeof(buf), "%s: plan heading %+.0f deg off, turning circle touches a lethal cell -> "
        "backed out %.0f mm, circle %s", label.c_str(), err * 180.0 / M_PI, std::hypot(x2 - x, y2 - y) * 1000,
        still ? "still blocked -> no depart turn" : "clear");
      emit_event("NAV", buf);
      if (still) {
        // nothing behind to back into (e.g. just driven out of a bin bay): look for turning room ahead
        // (509 mm aisle in front of a bin, 506 mm turning circle, Nav2 stalled 2x)
        const double alt2 = err - std::copysign(2.0 * M_PI, err);
        const bool room = creep_forward_until(label, depart_creep_max_m_, "depart creep", [&]() {
            double cx = 0, cy = 0, cyaw = 0;
            return map_pose(cx, cy, cyaw) && (sweep_clear(cx, cy, cyaw, err, sweep_pad_m_) ||
              sweep_clear(cx, cy, cyaw, alt2, sweep_pad_m_));
          });
        if (!room) {
          emit_event("NAV", label + ": no turning room within " + std::to_string(std::lround(depart_creep_max_m_ * 1000)) +
            " mm ahead either -> no depart turn");
          return;
        }
        map_pose(x2, y2, yaw2);
      }
      const auto poses2 = plan_poses(xyyaw[0], xyyaw[1], xyyaw[2]);   // re-plan from the freed spot
      if (!poses2) {return;}
      for (const auto & p : *poses2) {
        if (std::hypot(p.pose.position.x - x2, p.pose.position.y - y2) > depart_align_lookahead_m_) {
          const double travel2 = std::atan2(p.pose.position.y - y2, p.pose.position.x - x2);
          const auto & q2 = p.pose.orientation;
          const double h2 = (q2.z == 0.0 && q2.w == 0.0) ? travel2 : yaw_of(q2);
          const bool rev2 = std::abs(std::remainder(travel2 - h2, 2.0 * M_PI)) > M_PI / 2.0;
          err = std::remainder((rev2 ? travel2 : h2) - yaw2, 2.0 * M_PI);
          break;
        }
      }
      if (std::abs(err) < depart_align_min_deg_ * M_PI / 180.0) {return;}
    }
    const bool ok = checked_turn(err);
    std::snprintf(buf, sizeof(buf), "%s: depart turn %+.0f deg toward the plan (%s)", label.c_str(),
      err * 180.0 / M_PI, ok ? "done" : "refused / failed");
    emit_event("NAV", buf);
  }

  // Nav2 ended a precise (bin) goal at the right spot facing the wrong way: one Nav2 Spin (its own costmap
  // collision check) after the rotation circle is checked against the costmap, then position and yaw are
  // re-checked. Blocked or drifted -> failure (the caller's recovery / another staging pose), never a retry here.
  bool yaw_only_spin(const std::vector<double> & xyyaw, const std::string & label)
  {
    std::this_thread::sleep_for(300ms);   // cancel settles
    stop_base();
    double x = 0, y = 0, yaw = 0;
    if (abort_ || xyyaw.size() < 3 || !map_pose(x, y, yaw)) {return false;}
    const double dxy = std::hypot(xyyaw[0] - x, xyyaw[1] - y);
    const double dyaw = std::remainder(xyyaw[2] - yaw, 2.0 * M_PI);
    char buf[240];
    if (dxy > yaw_spin_xy_max_m_ || std::abs(dyaw) <= precise_yaw_tol_rad_) {return false;}
    if (rotation_lethal_hit(x, y)) {
      std::snprintf(buf, sizeof(buf), "%s: %.0f mm from the goal, yaw off %.0f deg, but the turning circle touches a "
        "lethal cell -> no spin", label.c_str(), dxy * 1000, dyaw * 180.0 / M_PI);
      emit_event("NAV", buf);
      return false;
    }
    const bool ok = spin_by(dyaw);
    double x2 = x, y2 = y, yaw2 = yaw;
    map_pose(x2, y2, yaw2);
    const double dxy2 = std::hypot(xyyaw[0] - x2, xyyaw[1] - y2);
    const double dyaw2 = std::remainder(xyyaw[2] - yaw2, 2.0 * M_PI);
    // the pose decides, not the Spin result: a Spin that stopped early ("Collision Ahead") can still leave the robot
    // within tolerance (44 mm / -4 deg at bin_slot_1 thrown away as "not arrived")
    const bool done = dxy2 <= precise_xy_tol_m_ + 0.01 && std::abs(dyaw2) <= precise_yaw_tol_rad_;
    std::snprintf(buf, sizeof(buf), "%s: yaw-only spin %+.0f deg (%s): now %.0f mm / %.0f deg off -> %s", label.c_str(),
      dyaw * 180.0 / M_PI, ok ? "spin ok" : "spin failed", dxy2 * 1000, dyaw2 * 180.0 / M_PI,
      done ? "arrived" : "not arrived");
    emit_event("NAV", buf);
    return done;
  }

  // place_backend vla: bin leg failed while holding -> the trained floor set-down prompt (gpt_action is not running
  // in a VLA run: the gpt request ended "unavailable" and the item stayed in the gripper).
  // Same "placed ..." prefix as gpt_action's result so the callers read it alike.
  std::string vla_set_down(const std::string & label)
  {
    move_arm_and_gripper(kVlaFloorPlaceStart, gripper_close_m_, 1.5);
    const std::string r = run_vla_phase("set the held item neatly on the floor", "set_down_" + label);
    stop_base();
    return r == "DONE" ? "placed (vla)" : "vla " + r;
  }

  std::string run_vla_phase(const std::string & instruction, const std::string & phase_label)
  {
    vla_hold_ = false;
    vla_done_ = false;
    emit_event("VLA_ACT", "starting " + phase_label + " | instruction: " + instruction);

    std_msgs::msg::String inst_msg;
    inst_msg.data = instruction;
    vla_inst_pub_->publish(inst_msg);

    const auto timer = ros_timer();
    double extra_rear_wait_s = 0.0;
    while (!timer.expired(vla_act_timeout_s_ + std::min(45.0, extra_rear_wait_s))) {
      if (abort_) {
        stop_vla();
        stop_base();
        return "ABORT";
      }
      if (vla_hold_) {
        stop_vla();
        stop_base();
        return "HOLD";
      }
      if (vla_done_) {
        stop_vla();
        stop_base();
        return "DONE";
      }
      if (vla_rear_guard_busy_.load()) {
        extra_rear_wait_s += 0.05;
      }
      std::this_thread::sleep_for(50ms);
    }

    stop_vla();
    stop_base();
    return "TIMEOUT";
  }

  void return_to_start_safely(const std::string & reason)
  {
    if (abort_ || uncertain_low_release_latched_.load() ||
      (arm_motion_inhibited_until_fjt_clear_.load() && !ensure_no_unresolved_arm_fjt(0.5)))
    {
      stop_base();
      return;
    }
    if (!return_to_start_always_ && run_mode_ == "unit_eval") {
      return;
    }
    emit_event("NAV", "returning to start_xyyaw (" + reason + ") — never freezing in place");
    stow_arm_home(false);
    // home_free_yaw: arrive facing the way the robot comes in (straight line from here), not the start yaw. The run
    // is over (the next one starts from a reset with a new run id), and turning ~180 deg onto the start yaw with the
    // west wall right behind the start stalled MPPI 10-25 cm short
    std::vector<double> home = start_pose_;
    double rx = 0.0, ry = 0.0, ryaw = 0.0;
    if (home_free_yaw_ && map_pose(rx, ry, ryaw) && std::hypot(home[0] - rx, home[1] - ry) > 0.10) {
      home[2] = std::atan2(home[1] - ry, home[0] - rx);
      char buf[160];
      std::snprintf(buf, sizeof(buf), "start_home: free final yaw %.0f deg (start yaw %.0f deg kept only for the xy)",
        home[2] * 180.0 / M_PI, start_pose_[2] * 180.0 / M_PI);
      emit_event("NAV", buf);
    }
    if (run_nav_leg(home, "start_home")) {
      if (last_goal_shifted_) {
        emit_event("NAV", "start_home moved off trash: no fine align onto the start pose");
      } else {
        fine_align(home, "start_home");
      }
    }
  }

  template<typename Q>
  static double yaw_of(const Q & q)
  {
    return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  }

  // map-frame base_footprint pose from AMCL's TF
  bool map_pose(double & x, double & y, double & yaw)
  {
    try {
      const auto t = tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero, 1s);
      x = t.transform.translation.x;
      y = t.transform.translation.y;
      yaw = yaw_of(t.transform.rotation);
      return true;
    } catch (const tf2::TransformException &) {
      return false;
    }
  }

  // Close the residual Nav2 error at `xyyaw` (map) with the robot's approach controller (odom loop),
  // then record the measured map-frame error. Never fails the mission: Nav2 already arrived.
  bool fine_align(const std::vector<double> & xyyaw, const std::string & label)
  {
    if (!home_fine_align_ || skip_nav_ || xyyaw.size() < 3) {
      return true;
    }
    if (!approach_client_->wait_for_action_server(3s)) {
      emit_event("NAV", "fine align skipped at " + label + ": /approach_point unavailable");
      return false;
    }
    geometry_msgs::msg::TransformStamped m2o;
    try {
      m2o = tf_buffer_->lookupTransform("odom", "map", tf2::TimePointZero, 1s);
    } catch (const tf2::TransformException & e) {
      emit_event("NAV", "fine align skipped at " + label + ": no map->odom TF (" + e.what() + ")");
      return false;
    }
    const double r = yaw_of(m2o.transform.rotation), c = std::cos(r), s = std::sin(r);
    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = m2o.transform.translation.x + c * xyyaw[0] - s * xyyaw[1];
    goal.target.point.y = m2o.transform.translation.y + s * xyyaw[0] + c * xyyaw[1];
    goal.standoff_m = 0.0;
    goal.camera_offset_m = 0.0;
    goal.reverse_max_m = home_reverse_max_m_;
    goal.align_final_yaw = true;
    goal.final_yaw = xyyaw[2] + r;

    auto gh_future = approach_client_->async_send_goal(goal);
    if (gh_future.wait_for(5s) != std::future_status::ready || !gh_future.get()) {
      emit_event("NAV", "fine align goal rejected at " + label);
      return false;
    }
    auto gh = gh_future.get();
    auto res_future = approach_client_->async_get_result(gh);
    const auto timer = ros_timer();
    std::string outcome = "timeout";
    while (!timer.expired(approach_timeout_s_ + 2.0)) {
      if (abort_) {
        approach_client_->async_cancel_goal(gh);
        emit_event("FAIL", "manual_safety_stop during fine align at " + label);
        return false;
      }
      if (res_future.wait_for(100ms) == std::future_status::ready) {
        const auto wrapped = res_future.get();
        outcome = wrapped.result ? wrapped.result->message : "no result";
        break;
      }
    }
    if (outcome == "timeout") {
      approach_client_->async_cancel_goal(gh);
    }

    double x, y, yaw;
    if (!map_pose(x, y, yaw)) {
      emit_event("NAV", "fine align at " + label + " (" + outcome + "), map pose unavailable");
      return false;
    }
    const double ex = x - xyyaw[0], ey = y - xyyaw[1];
    const double eyaw = std::atan2(std::sin(yaw - xyyaw[2]), std::cos(yaw - xyyaw[2]));
    const double err_mm = std::hypot(ex, ey) * 1000.0;
    char buf[200];
    std::snprintf(
      buf, sizeof(buf), "fine align at %s (%s): error %.0f mm (x %+.0f, y %+.0f mm), yaw %+.1f deg",
      label.c_str(), outcome.c_str(), err_mm, ex * 1000.0, ey * 1000.0, eyaw * 180.0 / M_PI);
    emit_event("NAV", buf, err_mm);
    return true;
  }

  // Straight drive with the robot's approach controller (odom loop, no Nav2) to the map pose `xyyaw`, turning to its
  // yaw at the end; never reverses. The caller checks the straight line first.
  bool approach_straight_map(const std::vector<double> & xyyaw, const std::string & label)
  {
    if (xyyaw.size() < 3 || !approach_client_->wait_for_action_server(3s)) {return false;}
    geometry_msgs::msg::TransformStamped m2o;
    try {
      m2o = tf_buffer_->lookupTransform("odom", "map", tf2::TimePointZero, 1s);
    } catch (const tf2::TransformException &) {
      return false;
    }
    const double r = yaw_of(m2o.transform.rotation), c = std::cos(r), s = std::sin(r);
    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = m2o.transform.translation.x + c * xyyaw[0] - s * xyyaw[1];
    goal.target.point.y = m2o.transform.translation.y + s * xyyaw[0] + c * xyyaw[1];
    goal.standoff_m = 0.0;
    goal.camera_offset_m = 0.0;
    goal.reverse_max_m = 0.0;
    goal.align_final_yaw = true;
    goal.final_yaw = xyyaw[2] + r;
    std::string outcome;
    const bool ok = call_approach(goal, label, outcome);
    double x = 0, y = 0, yaw = 0;
    char buf[200];
    if (map_pose(x, y, yaw)) {
      std::snprintf(buf, sizeof(buf), "%s: straight drive (%s): %.0f mm from the pose, yaw %+.0f deg off", label.c_str(),
        outcome.c_str(), std::hypot(x - xyyaw[0], y - xyyaw[1]) * 1000, std::remainder(yaw - xyyaw[2], 2 * M_PI) * 180 / M_PI);
      emit_event("NAV", buf);
    }
    return ok;
  }

  std::vector<std::vector<double>> build_search_waypoints() const
  {
    std::vector<std::vector<double>> wps;
    wps.push_back(workstation_pose_);
    for (size_t i = 0; i + 2 < extra_waypoints_flat_.size(); i += 3) {
      wps.push_back({
        extra_waypoints_flat_[i], extra_waypoints_flat_[i + 1], extra_waypoints_flat_[i + 2]});
    }
    return wps;
  }

  // REPOSITION: gpt_action could not grasp from this base pose (pick_bad_orientation / pick_out_of_reach);
  // gpt_object_ holds the measured object pose for the re-approach
  enum class PickOutcome {PICKED, HOLD, FAILED, ABORT, REPOSITION};

  // look pose -> VLA with automatic retries -> gripper feedback. `where` labels the events.
  static constexpr std::array<double, 4> kLookPose{0.0169, -0.9173, 0.5952, 0.9403};
  static constexpr double kJoint1X = -0.080;     // arm yaw axis in base_link
  static constexpr double kAsideReach = 0.285;   // set-aside floor spot from joint1 (gpt_action floor place radius)

  PickOutcome attempt_pick(
    const std::string & vla_prompt, int item_no, const std::string & where, std::string & latched_class,
    const std::array<double, 4> & obs_q_in = kLookPose, bool allow_reposition = false,
    const std::function<bool(std::array<double, 4> &)> & before_retry = nullptr)
  {
    // before_retry: called after the retry recovery (gripper open, look pose); may move the base and set the look
    // posture, false = stop retrying from here
    std::array<double, 4> obs_q = obs_q_in;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      latest_detected_class_.clear();
      latest_gpt_width_class_.clear();
      class_votes_.clear();
    }
    // Move arm to the observation posture (calibrated `pose_look`, or the re-check posture that saw the
    // target) + open gripper before starting the VLA
    const double obs_dur = std::clamp(max_abs_diff(arm_q(), obs_q) / 2.0 + 0.25, 0.45, 1.35);
    move_arm_and_gripper(obs_q, gripper_open_m_, obs_dur);

    // Automatic VLA Retry Loop (`attempt = 0 .. max_retries_`)
    for (int attempt = 0; attempt <= max_retries_ && !abort_; ++attempt) {
      const std::string phase_tag =
        "pick_item_" + std::to_string(item_no) + "_try_" + std::to_string(attempt + 1);
      const std::string backend = pick_backend_ == "gpt_action" ? "gpt_action" : "vla";
      const std::string vla_res = backend == "gpt_action" ? run_gpt_pick() : run_vla_phase(vla_prompt, phase_tag);
      emit_event("VLA_ACT", phase_tag + ": backend " + backend + " -> " + vla_res);

      if (vla_res == "ABORT") {
        emit_event("FAIL", "manual_safety_stop during " + phase_tag);
        return PickOutcome::ABORT;
      }
      last_pick_res_ = vla_res;
      if (vla_res == "pick_bad_orientation" || vla_res == "pick_out_of_reach" || vla_res == "pick_too_wide" ||
        vla_res == "pick_cut_off")
      {
        // a retry from the same base pose gives the same answer: move the base (or give up) instead
        emit_event("VLA_ACT", vla_res + " at " + phase_tag + ": " + gpt_reject_reason_);
        return allow_reposition && vla_res != "pick_too_wide" ? PickOutcome::REPOSITION : PickOutcome::FAILED;
      }
      if (vla_res == "HOLD") {
        // 0 trash in this view (or ungraspable overlap): block arm strike and move on / go home!
        emit_event("HOLD_STOP", "0 trash or hold gate at " + where);
        return PickOutcome::HOLD;
      }

      if (backend == "vla" && vla_res == "DONE") {
        // Allow in-flight gripper close trajectory to settle physically before reading gripper_left_joint
        sleep_ros(0.45, true);
      }
      // Check physical gripper holding feedback (`holding_threshold_m < gripper_left_joint < gripper_open_m - 1.5 mm`)
      const bool holding = vla_res == "DONE" && is_physically_holding();
      const std::string grip_txt = gripper_text();
      if (holding) {
        std::string latched_wc;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          int best_votes = 0;
          for (const auto & kv : class_votes_) {
            if (kv.second > best_votes) {
              best_votes = kv.second;
              latched_class = kv.first;
            }
          }
          if (latched_class.empty()) {
            latched_class = latest_detected_class_;
          }
          latched_wc = latest_gpt_width_class_;
        }
        emit_event(
          "PICK",
          "grasp_confirmed class='" + (latched_class.empty() ? "unknown" : latched_class) +
          (latched_wc.empty() ? "" : "' width_class='" + latched_wc) +
          "' on try " + std::to_string(attempt + 1) + "/" + std::to_string(max_retries_ + 1) + " by " + backend + ", " +
          grip_txt);
        return PickOutcome::PICKED;
      }

      emit_event(
        "VLA_ACT",
        "grasp_failed (" + vla_res + ") on try " + std::to_string(attempt + 1) + "/" +
        std::to_string(max_retries_ + 1) + ", " + grip_txt);
      if (attempt < max_retries_) {
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          class_votes_.clear();
        }
        if (!recover_for_retry(attempt + 1, obs_q)) {
          if (!abort_) {
            abort_ = true;
            publish_hold();
            emit_event(
              "HOLD_STOP",
              "retry recovery blocked: grip state or low descent unverified -> run stopped, gripper kept closed");
          }
          return PickOutcome::ABORT;
        }
        if (before_retry && !before_retry(obs_q)) {
          return abort_ ? PickOutcome::ABORT : PickOutcome::FAILED;
        }
      }
    }
    return abort_ ? PickOutcome::ABORT : PickOutcome::FAILED;
  }

  // Transport to Bin Zone -> Read AprilTag -> Match Bin -> Drop -> Verify. false: bin leg failed
  // (the caller returns home).
  // ------------------------------------------------------------------ bin stop: Nav2 to the stage, straight in

  // At bin_nav_standoff_m in front of the tag (tx, ty, tyaw), facing it. Nav2 to the stop (or to the stage point first
  // when bin_stage_m > 0); a leg that ends within bin_finish_m of the stop is finished by the robot's approach
  // controller (straight in, turn to the tag), after checking the turning circle when it has to turn first.
  bool bin_stop_approach(double tx, double ty, double tyaw, const std::string & label)
  {
    const double c = std::cos(tyaw), s = std::sin(tyaw);
    double sx = tx - bin_nav_standoff_m_ * c, sy = ty - bin_nav_standoff_m_ * s, syaw = tyaw;
    bool multi_angle_chosen = false;
    double chosen_j1_deg = 0.0;

    // not for vla: the diagonal dock (37 deg, 345 mm from the bin centre) is sized for the
    // cuRobo place reach; SmolVLA lowered the paper pack ~0.25 m ahead = outside the front wall. vla docks head-on
    // (vla_bin_dock_m) in deliver_item instead
    if (carrying_ && place_backend_ == "gpt_action") {
      // Multi-angle bin docking (square 0 deg, diagonal +-20..35 deg, steep/parallel +-68..90 deg, or incoming travel angle):
      // places joint1 within [0.304, 0.322] m of the bin centre while keeping the chassis >= 32 mm clear of all 3 bin boxes!
      double rx = 0.0, ry = 0.0, ryaw = 0.0;
      if (map_pose(rx, ry, ryaw)) {
        const double cx_bin = tx - bin_center_from_tag_m_ * c;
        const double cy_bin = ty - bin_center_from_tag_m_ * s;
        const auto discs = trash_discs(-1);
        auto hits_any_bin_box = [&](double px, double py, double pyaw, double pad_m) {
            const double cp = std::cos(pyaw), sp = std::sin(pyaw);
            const size_t n_slots = bin_slots_flat_.size() / 3;
            for (size_t k = 0; k < n_slots; ++k) {
              double btx = bin_slots_flat_[3 * k], bty = bin_slots_flat_[3 * k + 1], btyaw = bin_slots_flat_[3 * k + 2];
              for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
                if (const auto kb = known_bin(tid); kb && slot_of(kb->x, kb->y) == static_cast<int>(k)) {
                  btx = kb->x; bty = kb->y; btyaw = kb->yaw;
                  break;
                }
              }
              const double cb = std::cos(btyaw), sb = std::sin(btyaw);
              const double bcx = btx - bin_center_from_tag_m_ * cb;
              const double bcy = bty - bin_center_from_tag_m_ * sb;
              const double hu = 0.5 * bin_box_depth_m_ + pad_m;
              const double hv = 0.5 * bin_box_length_m_ + pad_m;
              for (double xb : {-0.205, -0.062, 0.080}) {
                for (double yb : {-0.153, 0.0, 0.153}) {
                  const double wx = px + cp * xb - sp * yb;
                  const double wy = py + sp * xb + cp * yb;
                  const double u = (wx - bcx) * cb + (wy - bcy) * sb;
                  const double v = -(wx - bcx) * sb + (wy - bcy) * cb;
                  if (std::abs(u) <= hu && std::abs(v) <= hv) {return true;}
                }
              }
              for (double du : {-0.5 * bin_box_depth_m_, 0.5 * bin_box_depth_m_}) {
                for (double dv : {-0.5 * bin_box_length_m_, 0.5 * bin_box_length_m_}) {
                  const double wx = bcx + cb * du - sb * dv;
                  const double wy = bcy + sb * du + cb * dv;
                  const double xb = cp * (wx - px) + sp * (wy - py);
                  const double yb = -sp * (wx - px) + cp * (wy - py);
                  if (xb >= -0.205 - pad_m && xb <= 0.080 + pad_m && std::abs(yb) <= 0.153 + pad_m) {return true;}
                }
              }
            }
            return false;
          };

        struct BinDockCand {
          double px, py, yaw, j1, turn_cost;
        };
        std::vector<BinDockCand> cands;
        auto try_add_dock = [&](double ray_in, double yaw_in, double r_j1) {
            const double ray = std::remainder(ray_in, 2.0 * M_PI);
            const double yaw = std::remainder(yaw_in, 2.0 * M_PI);
            const double j1 = std::remainder(ray - yaw, 2.0 * M_PI);
            if (std::abs(j1) > 1.85) {return;}
            const double cy = std::cos(yaw), sy_u = std::sin(yaw);
            const double jx = cx_bin - r_j1 * std::cos(ray);
            const double jy = cy_bin - r_j1 * std::sin(ray);
            const double px = jx - arm_joint1_x_m_ * cy;
            const double py = jy - arm_joint1_x_m_ * sy_u;
            if (footprint_wall_hit(px, py, yaw) || footprint_lethal_hit(px, py, yaw, 0.005)) {return;}
            if (hits_any_bin_box(px, py, yaw, 0.032)) {return;}
            if (footprint_hit(discs, px, py, yaw) != nullptr) {return;}
            for (const auto & u : cands) {
              if (std::hypot(px - u.px, py - u.py) < 0.045 &&
                std::abs(std::remainder(yaw - u.yaw, 2.0 * M_PI)) < 0.18)
              {
                return;
              }
            }
            const double tdir = (std::hypot(px - rx, py - ry) > 0.12) ? std::atan2(py - ry, px - rx) : ryaw;
            // Prefer natural incoming heading (front 0 deg or gentle diagonal +-15..42 deg); only use steep +-75..90 deg
            // sideways docking at open bins when front/diagonal requires a much longer detour or chassis hook turn!
            const double steep_pen = (std::abs(j1) > 0.95) ? (0.35 * (std::abs(j1) - 0.95)) : 0.0;
            const double tc =
              0.38 * std::abs(std::remainder(yaw - tdir, 2.0 * M_PI)) +
              0.20 * std::abs(std::remainder(yaw - ryaw, 2.0 * M_PI)) +
              0.14 * std::abs(j1) + steep_pen;
            cands.push_back({px, py, yaw, j1, tc});
          };

        // Use `bin_nav_standoff_m_` (~0.45 m from tag -> r_nav_j1 ~ 0.433 m from bin centre) for the Nav2 goal so the
        // rotated chassis stays >= 14 cm clear of bin_layer costmap inflation ("Start occupied" impossible); deliver_item()
        // then glides straight forward ~12 cm along that exact heading into r_j1 = 0.295 m without spinning!
        const double r_nav_j1 = std::max(0.415, bin_nav_standoff_m_ - bin_center_from_tag_m_ - arm_joint1_x_m_);
        // 1) Square head-on (`yaw = tyaw, joint1 = 0 deg`) & gentle front-diagonals (`+-15, +-28, +-40 deg`)
        try_add_dock(tyaw, tyaw, r_nav_j1);
        for (double r_off : {0.0, 0.18, -0.18, 0.32, -0.32}) {
          for (double y_deg : {15.0, -15.0, 28.0, -28.0, 40.0, -40.0}) {
            try_add_dock(tyaw + r_off, tyaw + y_deg * M_PI / 180.0, r_nav_j1);
          }
        }
        // 2) Incoming-heading natural dock (`yaw = direct_bear` or `ryaw` so the robot docks straight along its travel line!)
        const double direct_bear = std::atan2(cy_bin - ry, cx_bin - rx);
        for (double h : {direct_bear, ryaw}) {
          for (double r_off : {0.0, 0.18, -0.18, 0.30, -0.30}) {
            try_add_dock(tyaw + r_off, h, r_nav_j1);
          }
        }
        // 3) Steep-diagonal / parallel fallback (`+-68, +-82 deg`) only if front/diagonal is blocked or big detour
        for (double r_off : {0.0, 0.16, -0.16}) {
          for (double y_deg : {68.0, -68.0, 82.0, -82.0}) {
            try_add_dock(tyaw + r_off, tyaw + y_deg * M_PI / 180.0, 0.395);
          }
        }

        std::stable_sort(cands.begin(), cands.end(), [&](const BinDockCand & a, const BinDockCand & b) {
            return (std::hypot(a.px - rx, a.py - ry) + a.turn_cost) <
                   (std::hypot(b.px - rx, b.py - ry) + b.turn_cost);
          });

        const bool have_planner = select_by_path_ && path_client_->action_server_is_ready();
        std::optional<BinDockCand> best_d;
        double best_cost = 1e9;
        size_t checked = 0;
        for (const auto & dc : cands) {
          if (abort_) {break;}
          if (checked >= 6 && best_d.has_value()) {break;}
          ++checked;
          if (have_planner) {
            if (const auto plen = plan_length_m(dc.px, dc.py, dc.yaw)) {
              const double tot = *plen + dc.turn_cost;
              if (tot < best_cost) {
                best_cost = tot;
                best_d = dc;
              }
            }
          } else {
            const double tot = std::hypot(dc.px - rx, dc.py - ry) + dc.turn_cost;
            if (tot < best_cost) {
              best_cost = tot;
              best_d = dc;
            }
          }
        }
        if (best_d) {
          sx = best_d->px;
          sy = best_d->py;
          syaw = best_d->yaw;
          multi_angle_chosen = true;
          chosen_j1_deg = best_d->j1 * 180.0 / M_PI;
          char dbuf[220];
          std::snprintf(dbuf, sizeof(dbuf),
            "%s: multi-angle bin dock selected -> pose (%.0f, %.0f) mm, chassis yaw %+.0f deg (joint1 %+.0f deg to bin, cost %.2f m)",
            label.c_str(), sx * 1000, sy * 1000, syaw * 180.0 / M_PI, chosen_j1_deg, best_cost);
          emit_event("NAV", dbuf);
        }
      }
    }

    if (!multi_angle_chosen) {
      if (const auto safe_stop = clear_goal({sx, sy, tyaw}, label, -1, nullptr)) {
        sx = (*safe_stop)[0];
        sy = (*safe_stop)[1];
        syaw = (*safe_stop)[2];
      }
    }
    // the approach controller can take it from here: within bin_direct_max_m, the turn toward the stop, the straight
    // line and the final turn to the tag all clear by the swept footprint (the robot turns where the 360 deg circle
    // check said no; Nav2 stalled between the middle and north bins trying to arrive facing east)
    auto straight_ok = [&](const char * when) {
        double x = 0, y = 0, yaw = 0;
        if (abort_ || dropped_ || !map_pose(x, y, yaw)) {return false;}
        const double d = std::hypot(sx - x, sy - y);
        const double line = d > 0.03 ? std::atan2(sy - y, sx - x) : yaw;
        const double turn0 = std::remainder(line - yaw, 2.0 * M_PI), turn1 = std::remainder(syaw - line, 2.0 * M_PI);
        const char * why = d > bin_direct_max_m_ ? "too far" :
          (std::abs(turn0) > 0.44 && !sweep_clear(x, y, yaw, turn0, sweep_pad_m_)) ? "first turn blocked" :
          !straight_path_clear(x, y, sx, sy, sweep_pad_m_) ? "line blocked" :
          !sweep_clear(sx, sy, line, turn1, sweep_pad_m_) ? "final turn blocked" : "";
        char buf[220];
        std::snprintf(buf, sizeof(buf), "%s: %s %.0f mm from the stop -> straight in with the approach controller: %s",
          label.c_str(), when, d * 1000, *why ? why : "yes");
        emit_event("NAV", buf);
        return !*why;
      };
    bool direct = straight_ok("start");
    if (!direct) {
      if (bin_stage_m_ > bin_nav_standoff_m_) {
        const std::vector<double> stage{tx - bin_stage_m_ * c, ty - bin_stage_m_ * s, tyaw};
        if (!run_nav_leg(stage, "bin_stage_" + label) && !near_look(stage, "bin_stage_" + label)) {return false;}
      } else if (run_nav_leg({sx, sy, syaw}, label)) {
        return true;
      }
      if (!abort_ && !dropped_ && carrying_ && place_backend_ == "gpt_action") {
        // If Nav2 stopped close to the bin at a diagonal posture (e.g. +28..37 deg off tag), accept that diagonal pose
        // right where it stands whenever joint1 is already in reach (<= 0.332 m) or a short straight-ahead glide reaches it!
        double rx_s = 0.0, ry_s = 0.0, ryaw_s = 0.0;
        if (map_pose(rx_s, ry_s, ryaw_s)) {
          const double cx_b = tx - bin_center_from_tag_m_ * c - rx_s;
          const double cy_b = ty - bin_center_from_tag_m_ * s - ry_s;
          const double bx_b = std::cos(ryaw_s) * cx_b + std::sin(ryaw_s) * cy_b;
          const double by_b = -std::sin(ryaw_s) * cx_b + std::cos(ryaw_s) * cy_b;
          const double r_j1_b = std::hypot(bx_b - arm_joint1_x_m_, by_b);
          const double yaw_j1_b = std::atan2(by_b, bx_b - arm_joint1_x_m_);
          if ((r_j1_b >= 0.245 && r_j1_b <= 0.332 && std::abs(yaw_j1_b) <= 1.80) ||
            (bx_b > 0.18 && r_j1_b > 0.332 && r_j1_b <= 0.455 && std::abs(by_b) <= 0.20))
          {
            char abuf[220];
            std::snprintf(abuf, sizeof(abuf),
              "%s: Nav2 stopped at diagonal pose (chassis %+.0f deg, joint1 %+.0f deg, r_j1=%.0f mm) -> accepting as-is for multi-angle drop",
              label.c_str(), ryaw_s * 180.0 / M_PI, yaw_j1_b * 180.0 / M_PI, r_j1_b * 1000);
            emit_event("NAV", abuf);
            return true;
          }
        }
      }
      if (abort_ || dropped_ || !straight_ok("Nav2 stopped")) {return false;}
    }
    double x = 0, y = 0, yaw = 0;
    map_pose(x, y, yaw);
    const double d = std::hypot(sx - x, sy - y);
    double ox, oy, yaw_off;
    if (!map_to_odom(sx, sy, ox, oy, yaw_off)) {return false;}
    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = ox;
    goal.target.point.y = oy;
    goal.standoff_m = 0.0;
    goal.camera_offset_m = 0.0;
    goal.reverse_max_m = 0.0;
    goal.align_final_yaw = true;
    goal.final_yaw = syaw + yaw_off;
    std::string outcome;
    const bool pre_pi = carrying_ && last_deliver_tag_ > 0;
    struct PiGuard {MissionNode * m; bool on; ~PiGuard() {if (on) {m->set_pi_tags(false);}}} pg{this, pre_pi};
    if (pre_pi) {set_pi_tags(true);}
    const bool ok = call_approach(goal, label + "_finish", outcome);
    map_pose(x, y, yaw);
    char buf[260];
    std::snprintf(buf, sizeof(buf), "%s: Nav2 ended %.0f mm from the stop -> approach controller finish (%s, %s): now %.0f mm, "
      "heading %+.0f deg off the tag", label.c_str(), d * 1000, ok ? "ok" : "not ok", outcome.c_str(),
      std::hypot(x - sx, y - sy) * 1000, std::remainder(yaw - syaw, 2.0 * M_PI) * 180.0 / M_PI);
    emit_event("NAV", buf);
    return ok && !abort_;
  }

  // ------------------------------------------------------------------ bin pocket (bay open on one side)

  bool is_pocket_slot(int k) const
  {
    return k >= 0 && std::find(bin_pocket_slots_.begin(), bin_pocket_slots_.end(), k) != bin_pocket_slots_.end();
  }

  // current /scan points in the map frame (empty when stale / no TF)
  std::vector<std::array<double, 2>> scan_points_map()
  {
    std::vector<std::array<double, 2>> pts;
    sensor_msgs::msg::LaserScan::ConstSharedPtr scan;
    std::chrono::steady_clock::time_point rx;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      scan = scan_;
      rx = scan_rx_;
    }
    if (!scan_fresh_unlocked(scan, rx)) {return pts;}
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform("map", scan->header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return pts;
    }
    const double tx = tf.transform.translation.x, ty = tf.transform.translation.y, tyaw = yaw_of(tf.transform.rotation);
    for (size_t k = 0; k < scan->ranges.size(); ++k) {
      const double r = scan->ranges[k];
      if (!std::isfinite(r) || r < scan->range_min || r > scan->range_max) {continue;}
      const double a = tyaw + scan->angle_min + k * scan->angle_increment;
      pts.push_back({tx + r * std::cos(a), ty + r * std::sin(a)});
    }
    return pts;
  }

  // current /scan points in base_link (empty when stale / no TF)
  std::vector<std::array<double, 2>> scan_points_base()
  {
    std::vector<std::array<double, 2>> pts;
    sensor_msgs::msg::LaserScan::ConstSharedPtr scan;
    std::chrono::steady_clock::time_point rx;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      scan = scan_;
      rx = scan_rx_;
    }
    if (!scan_fresh_unlocked(scan, rx)) {return pts;}
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform("base_link", scan->header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException &) {
      return pts;
    }
    const double tx = tf.transform.translation.x, ty = tf.transform.translation.y, tyaw = yaw_of(tf.transform.rotation);
    pts.reserve(scan->ranges.size());
    for (size_t k = 0; k < scan->ranges.size(); ++k) {
      const double r = scan->ranges[k];
      if (!std::isfinite(r) || r < scan->range_min || r > scan->range_max) {continue;}
      const double a = tyaw + scan->angle_min + k * scan->angle_increment;
      pts.push_back({tx + r * std::cos(a), ty + r * std::sin(a)});
    }
    return pts;
  }

  bool is_static_arena_wall_map(double wx, double wy)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!map_) {return false;}
    const auto & info = map_->info;
    const double res = info.resolution;
    const double mox = info.origin.position.x, moy = info.origin.position.y;
    const double myaw = yaw_of(info.origin.orientation), cm = std::cos(myaw), sm = std::sin(myaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const double gx = cm * (wx - mox) + sm * (wy - moy);
    const double gy = -sm * (wx - mox) + cm * (wy - moy);
    const int ci0 = static_cast<int>(std::floor(gx / res)), cj0 = static_cast<int>(std::floor(gy / res));
    const int r_cells = std::max(1, static_cast<int>(std::ceil(0.055 / res)));
    for (int dj = -r_cells; dj <= r_cells; ++dj) {
      for (int di = -r_cells; di <= r_cells; ++di) {
        const int ci = ci0 + di, cj = cj0 + dj;
        if (ci >= 0 && cj >= 0 && ci < w && cj < h &&
          std::hypot(di * res, dj * res) <= 0.055 &&
          map_->data[static_cast<size_t>(cj) * w + ci] >= 65)
        {
          return true;
        }
      }
    }
    return false;
  }

  struct ProtrudingWallSeg
  {
    double v_med{0.0};
    double v_min{0.0}, v_max{0.0};
    double u_min{0.0}, u_max{0.0};
    int n{0};
  };

  static std::vector<ProtrudingWallSeg> extract_protruding_wall_segments(
    const std::vector<std::pair<double, double>> & vu_pts)
  {
    std::vector<ProtrudingWallSeg> segs;
    if (vu_pts.size() < 4) {return segs;}
    auto sorted = vu_pts;
    std::sort(sorted.begin(), sorted.end());
    size_t i = 0;
    while (i < sorted.size()) {
      size_t j = i + 1;
      while (j < sorted.size() && sorted[j].first - sorted[j - 1].first <= 0.032) {
        ++j;
      }
      const int cnt = static_cast<int>(j - i);
      if (cnt >= 4) {
        double u_lo = 1e9, u_hi = -1e9;
        std::vector<double> vs;
        vs.reserve(j - i);
        for (size_t k = i; k < j; ++k) {
          vs.push_back(sorted[k].first);
          u_lo = std::min(u_lo, sorted[k].second);
          u_hi = std::max(u_hi, sorted[k].second);
        }
        const double v_lo = vs.front(), v_hi = vs.back();
        const double v_med = vs[vs.size() / 2];
        // A physical bin side wall is thin laterally (<= 55 mm spread) and protrudes >= 45 mm along u
        if ((v_hi - v_lo) <= 0.055 && (u_hi - u_lo) >= 0.045) {
          segs.push_back({v_med, v_lo, v_hi, u_lo, u_hi, cnt});
        }
      }
      i = j;
    }
    return segs;
  }

  // Structural anti-gap check on adjacent wall pair (segs[i], segs[i+1]):
  //   - End slot 0 (South): no protruding bin side wall may exist 140..340 mm South of segs[i] (only the static South
  //     arena wall lies South of slot 0; an outer bin wall there proves (i, i+1) is the inter-bin gap 0-1!).
  //   - End slot 2 (North): no protruding bin side wall may exist 140..340 mm North of segs[i+1].
  //   - Middle slot 1: when all 6 protruding walls of the 3 bins are visible, only the middle pair (i == 2) can be
  //     slot 1 (0=bin0, 1=gap01, 2=bin1, 3=gap12, 4=bin2); when fewer than 6 walls are visible, do NOT reject by
  //     adjacent interval width (which would falsely reject the real middle bin when gaps are ~245 mm!), and instead
  //     require independent AprilTag-inside-U containment (`localize_bin_ubox_in_base`).
  static bool passes_outer_wall_antigap_gate(
    const std::vector<ProtrudingWallSeg> & segs, size_t i, int slot_idx, bool require_tagless_certainty = false)
  {
    if (i + 1 >= segs.size()) {return false;}
    const double v_lo = segs[i].v_med;
    const double v_hi = segs[i + 1].v_med;
    if (slot_idx == 0) {
      for (size_t k = 0; k < i; ++k) {
        const double dv = v_lo - segs[k].v_med;
        if (dv >= 0.140 && dv <= 0.340) {return false;}
      }
      return true;
    }
    if (slot_idx == 2) {
      for (size_t k = i + 2; k < segs.size(); ++k) {
        const double dv = segs[k].v_med - v_hi;
        if (dv >= 0.140 && dv <= 0.340) {return false;}
      }
      return true;
    }
    if (slot_idx == 1) {
      if (segs.size() == 6) {return i == 2;}
      return !require_tagless_certainty;
    }
    return !require_tagless_certainty;
  }

  struct DockUBoxFix
  {
    bool valid{false};
    double bx_center{0.0}, by_center{0.0};
    double u_hat_x{1.0}, u_hat_y{0.0};
    double back_mx{0.0}, back_my{0.0}, myaw{0.0};
    double width_m{0.0};
    int n_lo{0}, n_hi{0};
    double tag_margin_mm{0.0};
    std::string tag_src;
    nlohmann::json raw;
  };

  // Fail-closed dock/entry-local bin U-box localization directly in `base_link` from live `/scan`, gated by AprilTag
  // containment (`v_lo + 22 mm <= v_tag <= v_hi - 22 mm`, no competing tag ID inside) AND structural outer-wall
  // anti-gap checks so an inter-bin gap (even 245 mm wide!) can NEVER be mistaken for a bin.
  DockUBoxFix localize_bin_ubox_in_base(
    int desired_tag, int slot_idx, double seed_tx, double seed_ty, double seed_tyaw)
  {
    DockUBoxFix out;
    out.raw = {{"desired_tag", desired_tag}, {"slot", slot_idx}, {"status", "unavailable_scan_or_tf"}};
    const auto pts_b = scan_points_base();
    double rx = 0.0, ry = 0.0, ryaw = 0.0;
    if (pts_b.size() < 20 || !map_pose(rx, ry, ryaw)) {return out;}

    double cur_ox = 0.0, cur_oy = 0.0, cur_oyaw = 0.0;
    const bool have_cur_odom = odom_pose(cur_ox, cur_oy, cur_oyaw);
    uint64_t cur_gen_desired = 0;
    {
      std::lock_guard<std::mutex> lk(bin_mutex_);
      const auto git = bin_forget_gen_.find(desired_tag);
      cur_gen_desired = (git != bin_forget_gen_.end()) ? git->second : 0;
    }

    const double cr = std::cos(ryaw), sr = std::sin(ryaw);
    const double tyaw_b = std::remainder(seed_tyaw - ryaw, 2.0 * M_PI);
    const double ux = std::cos(tyaw_b), uy = std::sin(tyaw_b);   // inward into bin (base_link)
    const double vx = -uy, vy = ux;                               // along East wall, South -> North (base_link)

    const double dmx_s = seed_tx - rx, dmy_s = seed_ty - ry;
    const double seed_bx = cr * dmx_s + sr * dmy_s;
    const double seed_by = -sr * dmx_s + cr * dmy_s;
    const double u_seed = seed_bx * ux + seed_by * uy;
    const double v_seed = seed_bx * vx + seed_by * vy;

    std::vector<double> wall_us;
    wall_us.reserve(64);
    for (const auto & p : pts_b) {
      const double u = p[0] * ux + p[1] * uy;
      const double v = p[0] * vx + p[1] * vy;
      if (std::abs(v - v_seed) <= 0.65 && std::abs(u - u_seed) <= 0.11) {
        wall_us.push_back(u);
      }
    }
    double u_wall = u_seed;
    if (wall_us.size() >= 6) {
      std::sort(wall_us.begin(), wall_us.end());
      u_wall = wall_us[(wall_us.size() * 3) / 4];
    }

    std::vector<std::pair<double, double>> vu_side;
    std::vector<std::pair<double, double>> vu_back;
    for (const auto & p : pts_b) {
      const double u = p[0] * ux + p[1] * uy;
      const double v = p[0] * vx + p[1] * vy;
      if (std::abs(v - v_seed) > 0.78 || u < u_wall - 0.25 || u > u_wall + 0.09) {continue;}
      const double pmx = rx + cr * p[0] - sr * p[1];
      const double pmy = ry + sr * p[0] + cr * p[1];
      if (u >= u_wall - 0.240 && u <= u_wall - 0.045 && !is_static_arena_wall_map(pmx, pmy)) {
        vu_side.emplace_back(v, u);
      }
      if (u >= u_wall - 0.065 && u <= u_wall + 0.075) {
        vu_back.emplace_back(v, u);
      }
    }
    const auto segs = extract_protruding_wall_segments(vu_side);

    // Resolve pure visual tag lateral coordinate `v_tag` in CURRENT base_link:
    //   1) Recent Pi-camera observation transformed via `odom` from capture pose to current `base_link` (compensates
    //      any intervening turn or forward trim!),
    //   2) Else pure visual `visually_read_bin(tid)` (NEVER `bin_ubox_poses_`, so U-box never validates itself!).
    auto resolve_tag_v = [&](int tid, double & v_out, std::string & src_out) -> bool {
        uint64_t want_gen = 0;
        {
          std::lock_guard<std::mutex> blk(bin_mutex_);
          const auto git = bin_forget_gen_.find(tid);
          want_gen = (git != bin_forget_gen_.end()) ? git->second : 0;
        }
        {
          std::lock_guard<std::mutex> lk(pi_tag_mutex_);
          const auto it = latest_pi_tags_.find(tid);
          if (it != latest_pi_tags_.end() && (want_gen == 0 || it->second.gen == want_gen)) {
            const double age = std::chrono::duration<double>(std::chrono::steady_clock::now() - it->second.rx).count();
            if (age <= 1.2) {
              double tbx = it->second.pos_base[0];
              double tby = it->second.pos_base[1];
              if (it->second.have_odom && have_cur_odom) {
                const double dxo = it->second.pos_odom[0] - cur_ox;
                const double dyo = it->second.pos_odom[1] - cur_oy;
                tbx = std::cos(cur_oyaw) * dxo + std::sin(cur_oyaw) * dyo;
                tby = -std::sin(cur_oyaw) * dxo + std::cos(cur_oyaw) * dyo;
              } else if (!is_base_settled(age + 0.10)) {
                tbx = 1e9;   // robot moved since capture without odom transform -> do not reuse stale base coords!
              }
              if (std::hypot(tbx, tby) <= 0.90) {
                v_out = tbx * vx + tby * vy;
                src_out = "live_pi_odom_comp";
                return true;
              }
            }
          }
        }
        if (const auto kb = visually_read_bin(tid)) {
          const double dxm = kb->x - rx, dym = kb->y - ry;
          const double kbx = cr * dxm + sr * dym;
          const double kby = -sr * dxm + cr * dym;
          v_out = kbx * vx + kby * vy;
          src_out = (kb->src == BinSource::CLOSE_READ) ? "settled_close_tag" : "far_ray_tag";
          return true;
        }
        return false;
      };
    (void)cur_gen_desired;

    double v_tag = 0.0;
    std::string tag_src;
    const bool have_desired_tag = resolve_tag_v(desired_tag, v_tag, tag_src);

    nlohmann::json seg_json = nlohmann::json::array();
    for (const auto & sg : segs) {
      seg_json.push_back({
        {"v_mm", std::round(sg.v_med * 1000.0)},
        {"u_min_mm", std::round(sg.u_min * 1000.0)},
        {"u_max_mm", std::round(sg.u_max * 1000.0)},
        {"u_span_mm", std::round((sg.u_max - sg.u_min) * 1000.0)},
        {"n", sg.n}});
    }
    nlohmann::json cand_json = nlohmann::json::array();
    std::vector<size_t> winners;
    bool saw_competing_tag_on_target_u = false;
    for (size_t i = 0; i + 1 < segs.size(); ++i) {
      const double v_lo = segs[i].v_med;
      const double v_hi = segs[i + 1].v_med;
      const double width = v_hi - v_lo;
      const double u_ov = std::min(segs[i].u_max, segs[i + 1].u_max) - std::max(segs[i].u_min, segs[i + 1].u_min);
      const bool width_ok = (width >= 0.220 && width <= 0.264);
      const bool ov_ok = (u_ov >= 0.040);
      const bool outer_ok = passes_outer_wall_antigap_gate(segs, i, slot_idx, false);
      const bool tag_in = have_desired_tag && (v_tag >= v_lo + 0.022) && (v_tag <= v_hi - 0.022);
      bool other_tag_in = false;
      int competing_tid = -1;
      for (int other : {tag_can_, tag_pet_, tag_paper_}) {
        if (other == desired_tag) {continue;}
        double vo = 0.0;
        std::string osrc;
        if (resolve_tag_v(other, vo, osrc) && vo >= v_lo && vo <= v_hi) {
          other_tag_in = true;
          competing_tid = other;
          break;
        }
      }
      if (width_ok && ov_ok && outer_ok && std::abs(0.5 * (v_lo + v_hi) - v_seed) <= 0.14 && other_tag_in && !tag_in) {
        saw_competing_tag_on_target_u = true;
      }
      const bool pass = width_ok && ov_ok && outer_ok && tag_in && !other_tag_in;
      cand_json.push_back({
        {"v_lo_mm", std::round(v_lo * 1000.0)},
        {"v_hi_mm", std::round(v_hi * 1000.0)},
        {"w_mm", std::round(width * 1000.0)},
        {"u_ov_mm", std::round(u_ov * 1000.0)},
        {"ov_ok", ov_ok},
        {"outer_ok", outer_ok},
        {"tag_in", tag_in},
        {"other_in", other_tag_in},
        {"competing_tag", competing_tid},
        {"pass", pass}});
      if (pass) {winners.push_back(i);}
    }

    out.raw = {
      {"desired_tag", desired_tag},
      {"slot", slot_idx},
      {"have_tag", have_desired_tag},
      {"tag_src", tag_src},
      {"tag_v_mm", have_desired_tag ? std::round(v_tag * 1000.0) : 0.0},
      {"segments", seg_json},
      {"candidates", cand_json}};

    if (winners.size() != 1) {
      out.raw["status"] = !winners.empty() ? "ambiguous_multiple_ubox" :
        (saw_competing_tag_on_target_u ? "contradicted_other_tag" : "no_passing_ubox");
      return out;
    }

    const size_t wi = winners[0];
    const double v_lo = segs[wi].v_med;
    const double v_hi = segs[wi + 1].v_med;
    const double v_mid = 0.5 * (v_lo + v_hi);
    std::vector<double> inner_back_u;
    for (const auto & [vb, ub] : vu_back) {
      if (vb >= v_lo + 0.035 && vb <= v_hi - 0.035) {
        inner_back_u.push_back(ub);
      }
    }
    double u_back = std::clamp(std::max(segs[wi].u_max, segs[wi + 1].u_max) + 0.014, u_wall - 0.045, u_wall + 0.035);
    if (inner_back_u.size() >= 3) {
      std::sort(inner_back_u.begin(), inner_back_u.end());
      u_back = inner_back_u[inner_back_u.size() / 2];
    }
    const double u_center = u_back - bin_center_from_tag_m_;
    const double back_bx = u_back * ux + v_mid * vx;
    const double back_by = u_back * uy + v_mid * vy;

    out.valid = true;
    out.bx_center = u_center * ux + v_mid * vx;
    out.by_center = u_center * uy + v_mid * vy;
    out.u_hat_x = ux;
    out.u_hat_y = uy;
    out.back_mx = rx + cr * back_bx - sr * back_by;
    out.back_my = ry + sr * back_bx + cr * back_by;
    out.myaw = seed_tyaw;
    out.width_m = v_hi - v_lo;
    out.n_lo = segs[wi].n;
    out.n_hi = segs[wi + 1].n;
    out.tag_margin_mm = std::min(v_tag - v_lo, v_hi - v_tag) * 1000.0;
    out.tag_src = tag_src;
    out.raw["status"] = "accepted";
    out.raw["chosen_v_mid_mm"] = std::round(v_mid * 1000.0);
    out.raw["tag_minus_ubox_mm"] = std::round((v_tag - v_mid) * 1000.0);
    out.raw["center_base_mm"] = {std::round(out.bx_center * 1000.0), std::round(out.by_center * 1000.0)};
    return out;
  }

  // Refine nominal east-zone bin slot centres from live 142 mm LiDAR U-box side-wall pairs when clearly visible.
  // Uses proper protruding wall-segment clustering (`220..264 mm` width) + outer-wall anti-gap gating so adjacent
  // inter-bin gaps (`271 mm` or sandwiched `245 mm` gaps) are NEVER mistaken for a bin slot.
  void refine_bin_slots_from_scan()
  {
    const auto pts = scan_points_map();
    if (pts.size() < 20 || bin_slots_nominal_flat_.size() < 9) {return;}
    for (size_t k = 0; k < 3; ++k) {
      const double nx = bin_slots_nominal_flat_[3 * k];
      const double ny = bin_slots_nominal_flat_[3 * k + 1];
      const double nyaw = bin_slots_nominal_flat_[3 * k + 2];
      const double c = std::cos(nyaw), s = std::sin(nyaw);
      std::vector<std::pair<double, double>> vu_side;
      std::vector<std::pair<double, double>> vu_back;
      for (const auto & p : pts) {
        const double u = (p[0] - nx) * c + (p[1] - ny) * s;
        const double v = -(p[0] - nx) * s + (p[1] - ny) * c;
        if (u >= -0.26 && u <= 0.10 && std::abs(v) <= 0.72) {
          if (u >= -0.25 && u <= -0.050 && !is_static_arena_wall_map(p[0], p[1])) {
            vu_side.emplace_back(v, u);
          }
          if (u >= -0.08 && u <= 0.10) {
            vu_back.emplace_back(v, u);
          }
        }
      }
      const auto segs = extract_protruding_wall_segments(vu_side);
      int best_i = -1;
      double best_abs_v = 1e9;
      for (size_t i = 0; i + 1 < segs.size(); ++i) {
        const double width = segs[i + 1].v_med - segs[i].v_med;
        const double u_ov = std::min(segs[i].u_max, segs[i + 1].u_max) - std::max(segs[i].u_min, segs[i + 1].u_min);
        if (width < 0.220 || width > 0.264 || u_ov < 0.040) {continue;}
        if (!passes_outer_wall_antigap_gate(segs, i, static_cast<int>(k), true)) {continue;}
        const double dv_mid = 0.5 * (segs[i].v_med + segs[i + 1].v_med);
        if (std::abs(dv_mid) <= 0.20 && std::abs(dv_mid) < best_abs_v) {
          best_abs_v = std::abs(dv_mid);
          best_i = static_cast<int>(i);
        }
      }
      if (best_i < 0) {continue;}
      const auto & s_lo = segs[static_cast<size_t>(best_i)];
      const auto & s_hi = segs[static_cast<size_t>(best_i + 1)];
      const double width = s_hi.v_med - s_lo.v_med;
      const double dv_mid = 0.5 * (s_lo.v_med + s_hi.v_med);
      std::vector<double> inner_back;
      for (const auto & [vb, ub] : vu_back) {
        if (vb >= s_lo.v_med + 0.035 && vb <= s_hi.v_med - 0.035) {inner_back.push_back(ub);}
      }
      double du_back = std::clamp(std::max(s_lo.u_max, s_hi.u_max) + 0.015, -0.05, 0.06);
      if (inner_back.size() >= 3) {
        std::sort(inner_back.begin(), inner_back.end());
        du_back = inner_back[inner_back.size() / 2];
      }
      if (std::hypot(du_back, dv_mid) > 0.22) {continue;}
      const double rx = nx + du_back * c - dv_mid * s;
      const double ry = ny + du_back * s + dv_mid * c;
      double prev_x = 0.0, prev_y = 0.0;
      bool changed = false;
      {
        std::lock_guard<std::mutex> slk(slot_mutex_);
        if (slot_lidar_refined_.size() < 3) {slot_lidar_refined_.assign(3, false);}
        prev_x = bin_slots_flat_[3 * k];
        prev_y = bin_slots_flat_[3 * k + 1];
        changed = std::hypot(rx - prev_x, ry - prev_y) > 0.012;
        bin_slots_flat_[3 * k] = rx;
        bin_slots_flat_[3 * k + 1] = ry;
        slot_lidar_refined_[k] = true;
      }
      if (changed) {
        char buf[220];
        std::snprintf(buf, sizeof(buf),
          "slot %zu refined by LiDAR U-box (width %.0f mm, %d/%d wall pts): (%.0f, %.0f) -> (%.0f, %.0f) mm",
          k, width * 1000, s_lo.n, s_hi.n, prev_x * 1000, prev_y * 1000, rx * 1000, ry * 1000);
        emit_event("LOC3D", buf);
      }
    }
  }

  // robot `dist` in front of the tag (tx, ty, tyaw), facing it (within 6 cm / 10 deg)
  bool at_tag_pose(double tx, double ty, double tyaw, double dist)
  {
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw)) {return false;}
    const double c = std::cos(tyaw), s = std::sin(tyaw);
    const double u = (x - tx) * c + (y - ty) * s, v = -(x - tx) * s + (y - ty) * c;
    return std::abs(u + dist) < 0.06 && std::abs(v) < 0.06 && std::abs(std::remainder(yaw - tyaw, 2.0 * M_PI)) < 0.17;
  }

  bool at_pocket_turn(double tx, double ty, double tyaw) {return at_tag_pose(tx, ty, tyaw, pocket_turn_dist_m_);}

  // Into the bay of the tag (tx, ty, tyaw) and turned to face it at bin_pocket_turn_dist_m. Coordinates along the tag
  // normal: u (toward the tag), v (to the open side). Stores verified odom turn pose in pocket_ctx_ so exit always
  // returns to the exact LiDAR-verified turn point rather than recomputing from updated PnP tag coordinates.
  // Re-publish the bin marks now and wait for two fresh global costmaps (<= 3.5 s): a bin pose just refined by the
  // LiDAR U-box is otherwise checked against the box still drawn at the tag pose (the bin moved
  // 45 / 35 mm, "final pocket segment ... blocked on costmap", item set down on the floor)
  void wait_costmap_refresh(const std::string & why)
  {
    publish_bin_marks();
    const uint64_t c0 = costmap_rx_.load();
    const auto timer = ros_timer();
    while (!abort_ && costmap_rx_.load() < c0 + 2 && !timer.expired(3.5)) {std::this_thread::sleep_for(50ms);}
    emit_event("NAV", why + ": waited for the costmap to redraw the bin (" +
      std::to_string(costmap_rx_.load() - c0) + " new costmaps)");
  }

  // Distance from a point to the footprint swept straight ahead by fwd (>= 0) with a lateral shift lat, in the frame of
  // the start pose; 0 inside.
  double swept_footprint_dist(double px, double py, double fwd, double lat) const
  {
    const double x0 = footprint_[0], x1 = footprint_[1] + std::max(0.0, fwd);
    const double y0 = footprint_[2] + std::min(0.0, lat), y1 = footprint_[3] + std::max(0.0, lat);
    return std::hypot(std::max({x0 - px, 0.0, px - x1}), std::max({y0 - py, 0.0, py - y1}));
  }

  // Static /map walls only (no costmap layers): clearance of the footprint swept from (x, y, yaw) by fwd / lat
  double map_swept_clearance(double x, double y, double yaw, double fwd, double lat, double limit = 0.10)
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!map_) {return -1.0;}
    const auto & info = map_->info;
    const double res = info.resolution, c = std::cos(yaw), s = std::sin(yaw);
    const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
    const double reach = std::max(std::abs(footprint_[0]), footprint_[1] + std::abs(fwd)) +
      std::max(std::abs(footprint_[2]), std::abs(footprint_[3])) + std::abs(lat) + limit;
    const int i0 = static_cast<int>((x - reach - info.origin.position.x) / res);
    const int i1 = static_cast<int>((x + reach - info.origin.position.x) / res);
    const int j0 = static_cast<int>((y - reach - info.origin.position.y) / res);
    const int j1 = static_cast<int>((y + reach - info.origin.position.y) / res);
    double best = limit;
    for (int j = std::max(0, j0); j <= std::min(h - 1, j1); ++j) {
      for (int i = std::max(0, i0); i <= std::min(w - 1, i1); ++i) {
        if (map_->data[static_cast<size_t>(j) * w + i] < 65) {continue;}
        const double mx = info.origin.position.x + (i + 0.5) * res - x;
        const double my = info.origin.position.y + (j + 0.5) * res - y;
        const double d = swept_footprint_dist(c * mx + s * my, -s * mx + c * my, fwd, lat) - 0.5 * res;
        best = std::min(best, std::max(0.0, d));
      }
    }
    return best;
  }

  // South bay with fixed stops (bin_pocket_fixed_dock): Nav2 only to the stage on open floor north of the bay, facing
  // south; then straight south down the bay to the dock beside the bin with the approach controller, no turn in the
  // bay. The arm reaches sideways (joint1 ~ +90 deg) to the bin the LiDAR U-box measures at the dock. No costmap
  // inside the bay: bin_layer draws the bin at the tag pose, 4..6 cm off, and refused the final segment.
  // The drive is checked against the live LiDAR (/scan_cm), the static map walls and the
  // registered trash (below the LiDAR) instead. Exit: pocket_exit backs straight out to the stage.
  bool pocket_enter_fixed(const std::string & label, int slot_idx)
  {
    const auto & st = pocket_fixed_stage_;
    const auto & dk = pocket_fixed_dock_;
    const double st_yaw = st[2] * M_PI / 180.0, dk_yaw = dk[2] * M_PI / 180.0;
    char buf[300];
    std::snprintf(buf, sizeof(buf), "%s: fixed south dock: Nav2 to the stage (%.0f, %.0f) mm %.0f deg, then straight "
      "to the dock (%.0f, %.0f) mm, no turn in the bay", label.c_str(), st[0] * 1000, st[1] * 1000, st[2],
      dk[0] * 1000, dk[1] * 1000);
    emit_event("NAV", buf);
    const std::string stage_label = "pocket_fixed_stage_" + label;
    double rx = 0, ry = 0, ryaw = 0;
    auto near_stage = [&]() {
        return map_pose(rx, ry, ryaw) && std::hypot(rx - st[0], ry - st[1]) <= 0.08;
      };
    if (!near_stage() && !run_nav_leg({st[0], st[1], st_yaw}, stage_label) && !near_stage()) {
      emit_event("FAIL", label + ": fixed south dock: Nav2 did not reach the stage");
      return false;
    }
    if (abort_ || dropped_ || !map_pose(rx, ry, ryaw)) {return false;}
    // the bay is entered straight: off the stage line sideways -> straight to the stage first (open floor)
    const double c0 = std::cos(dk_yaw), s0 = std::sin(dk_yaw);
    double lat_off = -s0 * (rx - dk[0]) + c0 * (ry - dk[1]);
    if (std::abs(lat_off) > 0.03) {
      approach_straight_map({st[0], st[1], st_yaw}, stage_label + "_fix");
      if (abort_ || dropped_ || !map_pose(rx, ry, ryaw)) {return false;}
      lat_off = -s0 * (rx - dk[0]) + c0 * (ry - dk[1]);
    }
    const double turn = std::remainder(dk_yaw - ryaw, 2.0 * M_PI);
    if (std::abs(turn) > 0.05) {
      if (!checked_turn(turn)) {
        emit_event("FAIL", label + ": fixed south dock: turn onto the bay heading at the stage blocked");
        return false;
      }
      if (!map_pose(rx, ry, ryaw)) {return false;}
      lat_off = -s0 * (rx - dk[0]) + c0 * (ry - dk[1]);
    }
    // the drive in the current base frame: forward distance and lateral shift to the dock
    const double c = std::cos(ryaw), s = std::sin(ryaw);
    const double fwd = c * (dk[0] - rx) + s * (dk[1] - ry);
    const double lat = -s * (dk[0] - rx) + c * (dk[1] - ry);
    if (fwd < 0.0 || fwd > 0.60 || std::abs(lat) > 0.05) {
      std::snprintf(buf, sizeof(buf), "%s: fixed south dock: start pose off the bay line (fwd %.0f mm, lateral %+.0f mm) "
        "-> not entering", label.c_str(), fwd * 1000, lat * 1000);
      emit_event("FAIL", buf);
      return false;
    }
    sleep_ros(0.3);   // a fresh scan from the stopped pose
    const auto pts = scan_points_base();
    double scan_cl = 1e9;
    for (const auto & q : pts) {
      if (q[0] >= footprint_[0] && q[0] <= footprint_[1] && q[1] >= footprint_[2] && q[1] <= footprint_[3]) {continue;}
      scan_cl = std::min(scan_cl, swept_footprint_dist(q[0], q[1], fwd, lat));
    }
    const double wall_cl = map_swept_clearance(rx, ry, ryaw, fwd, lat);
    double trash_cl = 1e9;
    int trash_id = -1;
    for (const auto & o : registry()) {
      if (o.status == "picked" || o.status == "gone") {continue;}
      const double mx = o.position.x - rx, my = o.position.y - ry;
      const double d = swept_footprint_dist(c * mx + s * my, -s * mx + c * my, fwd, lat) -
        0.5 * std::max<double>(o.length_m, o.width_m);
      if (d < trash_cl) {trash_cl = d; trash_id = o.id;}
    }
    const bool scan_ok = pts.size() >= 20 && scan_cl >= pocket_fixed_clear_m_;
    const bool wall_ok = wall_cl >= pocket_fixed_clear_m_;
    const bool trash_ok = trash_cl >= 0.02;
    std::snprintf(buf, sizeof(buf), "%s: fixed south dock drive %.0f mm (lateral %+.0f): LiDAR clearance %.0f mm (%zu pts), "
      "map walls %.0f mm, trash %.0f mm%s (>= %.0f / %.0f / 20 mm) -> %s", label.c_str(), fwd * 1000, lat * 1000,
      std::min(scan_cl, 9.999) * 1000, pts.size(), wall_cl * 1000, std::min(trash_cl, 9.999) * 1000,
      trash_id >= 0 ? (" #" + std::to_string(trash_id)).c_str() : "", pocket_fixed_clear_m_ * 1000,
      pocket_fixed_clear_m_ * 1000, scan_ok && wall_ok && trash_ok ? "entering" : "not entering");
    emit_event("NAV", buf);
    if (!scan_ok || !wall_ok || !trash_ok) {
      pocket_geometry_refused_ = true;
      return false;
    }
    double ox, oy, yaw_off, entry_ox, entry_oy, entry_oyaw;
    if (!map_to_odom(dk[0], dk[1], ox, oy, yaw_off) || !odom_pose(entry_ox, entry_oy, entry_oyaw)) {return false;}
    // ENTERING before the motion: a partial entry backs out along the same line
    pocket_ctx_ = PocketContext{};
    pocket_ctx_.state = PocketState::ENTERING;
    pocket_ctx_.slot = slot_idx;
    pocket_ctx_.side_place = true;
    pocket_ctx_.fixed = true;
    pocket_ctx_.entry_ox = entry_ox;
    pocket_ctx_.entry_oy = entry_oy;
    pocket_ctx_.turn_ox = ox;
    pocket_ctx_.turn_oy = oy;
    pocket_ctx_.yaw_in_odom = entry_oyaw;
    pocket_ctx_.yaw_place_odom = dk_yaw + yaw_off;
    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = ox;
    goal.target.point.y = oy;
    goal.standoff_m = 0.0;
    goal.camera_offset_m = 0.0;
    goal.reverse_max_m = 0.0;
    goal.align_final_yaw = false;   // no turn in the bay
    goal.final_yaw = dk_yaw + yaw_off;
    std::string outcome;
    const bool ok = call_approach(goal, label + "_fixed_in", outcome);
    stop_base();
    double cur_ox = 0, cur_oy = 0, cur_oyaw = 0;
    const bool have_odom = odom_pose(cur_ox, cur_oy, cur_oyaw);
    const double pos_err = have_odom ? std::hypot(cur_ox - ox, cur_oy - oy) : 1e9;
    const double yaw_err = have_odom ? std::remainder(cur_oyaw - (dk_yaw + yaw_off), 2.0 * M_PI) : 1e9;
    std::snprintf(buf, sizeof(buf), "%s: fixed south dock reached (%s, %s): %.0f mm from the dock, heading %+.0f deg off",
      label.c_str(), ok ? "ok" : "not ok", outcome.c_str(), pos_err * 1000, yaw_err * 180.0 / M_PI);
    emit_event("NAV", buf);
    if (!ok || abort_ || pos_err > 0.04 || std::abs(yaw_err) > 0.15) {
      pocket_exit(0.0, 0.0, 0.0, label + "_fixed_abort_recover");
      return false;
    }
    pocket_ctx_.turn_ox = cur_ox;
    pocket_ctx_.turn_oy = cur_oy;
    pocket_ctx_.yaw_place_odom = cur_oyaw;
    pocket_ctx_.state = PocketState::AT_TURN;
    return true;
  }

  bool pocket_enter(double tx, double ty, double tyaw, const std::string & label, int slot_idx = 0)
  {
    if (pocket_ctx_.state != PocketState::OUTSIDE) {
      emit_event("NAV", label + ": already inside pocket (state=" +
        std::to_string(static_cast<int>(pocket_ctx_.state)) + "), skipping re-entry");
      return pocket_ctx_.state == PocketState::AT_TURN;
    }
    // the VLA too: its bin-place data has no bay and 35% diagonal starts (25-58 deg off head-on, joint1 0.25-0.34 m
    // from the drop), which is this dock (50 deg, 0.312 m); the head-on bay turn timed out twice
    // (503 mm gap for a 506 mm turn circle)
    const bool side_place = (place_backend_ == "gpt_action" || place_backend_ == "vla") &&
      (!carrying_ || !bin_confirm_inferred_);
    if (side_place && pocket_fixed_ && slot_idx == 0 && pocket_fixed_stage_.size() >= 3 &&
      pocket_fixed_dock_.size() >= 3)
    {
      return pocket_enter_fixed(label, slot_idx);
    }
    const double side = pocket_open_side_ >= 0 ? 1.0 : -1.0;
    double c = std::cos(tyaw), s = std::sin(tyaw);
    double lx = -s * side, ly = c * side;   // unit vector toward the open side
    double cx_bin = tx - bin_center_from_tag_m_ * c;
    double cy_bin = ty - bin_center_from_tag_m_ * s;
    // Shallow diagonal mouth dock (-50 deg SE at the pocket mouth, y ~ -30 mm, 26 cm OUTSIDE the deep bay!):
    // reaches diagonally (joint1 ~ +15 deg, r_j1 ~ 0.312 m) over the open NW corner of the pocket bin without ever
    // driving deep between the divider and the bin!
    // The experimental candidate search changes these offsets together and keeps them across tag updates.
    double dock_angle = 0.88;
    double ray_angle = 0.62;
    double yaw_in_map = side_place ?
      std::remainder(tyaw - side * dock_angle, 2.0 * M_PI) :
      std::remainder(tyaw - side * (M_PI / 2.0), 2.0 * M_PI);
    double ux = 0.0, uy = 0.0, ex = 0.0, ey = 0.0;
    auto recompute_pocket_dock = [&](bool update_entry) {
        c = std::cos(tyaw);
        s = std::sin(tyaw);
        lx = -s * side;
        ly = c * side;
        cx_bin = tx - bin_center_from_tag_m_ * c;
        cy_bin = ty - bin_center_from_tag_m_ * s;
        yaw_in_map = side_place ?
          std::remainder(tyaw - side * dock_angle, 2.0 * M_PI) :
          std::remainder(tyaw - side * (M_PI / 2.0), 2.0 * M_PI);
        ux = tx - pocket_turn_dist_m_ * c;
        uy = ty - pocket_turn_dist_m_ * s;
        if (side_place) {
          const double drop_x = cx_bin - 0.022 * c + 0.024 * lx;
          const double drop_y = cy_bin - 0.022 * s + 0.024 * ly;
          const double ray_mouth = tyaw - side * ray_angle;
          const double jx_m = drop_x - pocket_mouth_rj1_m_ * std::cos(ray_mouth);
          const double jy_m = drop_y - pocket_mouth_rj1_m_ * std::sin(ray_mouth);
          ux = jx_m - arm_joint1_x_m_ * std::cos(yaw_in_map);
          uy = jy_m - arm_joint1_x_m_ * std::sin(yaw_in_map);
          if (update_entry) {
            ex = ux - 0.24 * std::cos(yaw_in_map);
            ey = uy - 0.24 * std::sin(yaw_in_map);
          }
        } else if (update_entry) {
          ex = ux + pocket_entry_m_ * lx - pocket_entry_back_m_ * c;
          ey = uy + pocket_entry_m_ * ly - pocket_entry_back_m_ * s;
        }
      };
    recompute_pocket_dock(true);
    if (side_place && pocket_candidate_planning_) {
      // Costmap checks alone cannot establish arm / bin-wall clearance. This opt-in mode is for offline/simulation
      // evaluation; the actual placement still has to pass the normal local U-box and reach checks.
      bool have_costmap = false;
      {
        std::lock_guard<std::mutex> lock(map_mutex_);
        have_costmap = static_cast<bool>(costmap_);
      }
      if (!have_costmap || dry_run_) {
        emit_event("FAIL", label + ": candidate planning requires a live costmap and Nav2 planner");
        return false;
      }
      bool found = false;
      double best_len = std::numeric_limits<double>::infinity();
      double best_angle = dock_angle;
      for (const double angle : {0.68, 0.88, 1.08}) {
        dock_angle = angle;
        ray_angle = angle - 0.26;
        recompute_pocket_dock(true);
        const double stage = std::max(0.0, pocket_stage_m_);
        const double px = ex - stage * std::cos(yaw_in_map);
        const double py = ey - stage * std::sin(yaw_in_map);
        const bool clear = !footprint_lethal_hit(px, py, yaw_in_map, 0.02) &&
          !footprint_lethal_hit(ux, uy, yaw_in_map, 0.02) &&
          straight_path_clear(px, py, ex, ey, 0.02) && straight_path_clear(ex, ey, ux, uy, 0.01);
        const auto length = clear ? plan_length_m(px, py, yaw_in_map) : std::nullopt;
        char cbuf[240];
        std::snprintf(cbuf, sizeof(cbuf),
          "%s: experimental dock candidate angle %.0f deg at (%.0f, %.0f) mm: %s",
          label.c_str(), angle * 180.0 / M_PI, ux * 1000, uy * 1000,
          !clear ? "footprint/approach blocked" : !length ? "no Nav2 plan" : "plan found (arm clearance unverified)");
        emit_event("NAV", cbuf);
        if (length && *length < best_len) {found = true; best_len = *length; best_angle = angle;}
      }
      if (!found) {
        emit_event("FAIL", label + ": no experimental dock candidate passed the costmap and Nav2 checks");
        return false;
      }
      dock_angle = best_angle;
      ray_angle = best_angle - 0.26;
      recompute_pocket_dock(true);
      emit_event("NAV", label + ": experimental dock candidate selected; arm/bin-wall clearance remains unverified");
    }
    // Keep Front Pi Camera AprilTag reader active throughout pocket entry (even if `read_bin` already has earlier
    // transit reads!) so fresh stationary close-range sightings replace any pre-convergence samples.
    const bool pre_pi = carrying_ && last_deliver_tag_ > 0;
    struct PiGuard {MissionNode * m; bool on; ~PiGuard() {if (on) {m->set_pi_tags(false);}}} pg{this, pre_pi};
    if (pre_pi) {set_pi_tags(true);}
    double rx_start = ex - 0.5, ry_start = ey, ryaw_start = 0.0;
    const bool have_start = map_pose(rx_start, ry_start, ryaw_start);
    // Arrive at the open-floor pocket entry along the NATURAL straight travel heading (zero 90-deg MPPI hook loop or
    // reverse wiggling in front of the neighbouring bin!); ApproachPoint then glides 24 cm diagonally to the mouth.
    const double entry_yaw = (have_start && std::hypot(ex - rx_start, ey - ry_start) > 0.18) ?
      std::atan2(ey - ry_start, ex - rx_start) : std::atan2(uy - ey, ux - ex);
    const std::vector<double> entry{ex, ey, entry_yaw};
    const std::string entry_label = "pocket_entry_" + label;   // not bin_slot_*: outside the bay it must turn
    // Forward-arcing MPPI turning 90 deg around the divider often finishes 10-35 cm past `entry`, already aligned on
    // the straight corridor toward `(ux, uy)` (stopped at (1216, -61) mm facing -90 deg, 113 mm above
    // the turn point, unable to reverse 312 mm back north). Accept any stationary pose on that entry corridor!
    auto on_entry_corridor = [&]() {
        double rx = 0, ry = 0, ryaw = 0;
        if (abort_ || dropped_ || !map_pose(rx, ry, ryaw)) {return false;}
        // on the line entry -> turn point: distance from that line and progress along it
        const double lxd = ux - ex, lyd = uy - ey, len = std::max(1e-3, std::hypot(lxd, lyd));
        const double u_off = ((rx - ex) * lyd - (ry - ey) * lxd) / len;
        const double v_along = len - ((rx - ex) * lxd + (ry - ey) * lyd) / len;   // remaining distance to the turn point
        const double dyaw = std::remainder(std::atan2(uy - ry, ux - rx) - ryaw, 2.0 * M_PI);
        if (v_along < 0.03 || v_along > len + 0.14 || std::abs(u_off) > 0.095) {return false;}
        bool aligned = std::abs(dyaw) <= 0.44;   // within 25 deg: ApproachPoint steers smoothly onto (ux, uy)
        if (!aligned && !rotation_lethal_hit(rx, ry)) {aligned = spin_by(dyaw);}
        if (aligned) {
          char cbuf[220];
          std::snprintf(cbuf, sizeof(cbuf),
            "%s: Nav2 ended on the pocket entry corridor (v=+%.0f mm from turn point, u_off=%+.0f mm, yaw_err=%+.0f deg) -> proceeding in",
            entry_label.c_str(), v_along * 1000, u_off * 1000, dyaw * 180.0 / M_PI);
          emit_event("NAV", cbuf);
        }
        return aligned;
      };
    // Nav2 did not arrive at the entry facing in (aborted twice from the pick spot): go in from where
    // it stopped when that is close, the turn toward the turn point is clear and the straight line is footprint-clear
    auto direct_in = [&]() {
        double rx = 0, ry = 0, ryaw = 0;
        if (abort_ || dropped_ || !map_pose(rx, ry, ryaw)) {return false;}
        const double d = std::hypot(ux - rx, uy - ry);
        const double bearing = std::remainder(std::atan2(uy - ry, ux - rx) - ryaw, 2.0 * M_PI);
        char dbuf[240];
        const bool turn_ok = std::abs(bearing) <= 0.44 || sweep_clear(rx, ry, ryaw, bearing, sweep_pad_m_);
        const bool line_ok = d <= pocket_direct_max_m_ && turn_ok && straight_path_clear(rx, ry, ux, uy, 0.01);
        std::snprintf(dbuf, sizeof(dbuf), "%s: Nav2 stopped %.0f mm from the turn point, bearing %+.0f deg -> straight in "
          "from here: %s", entry_label.c_str(), d * 1000, bearing * 180.0 / M_PI,
          line_ok ? "yes" : d > pocket_direct_max_m_ ? "no (too far)" : !turn_ok ? "no (turn blocked)" : "no (line blocked)");
        emit_event("NAV", dbuf);
        return line_ok;
      };
    // the corridor check runs before run_nav_leg's escape back-out: the robot stalled on the corridor at
    // (1244, 477) mm, backed 222 mm out and drove back in
    const auto on_entry = [&]() {return near_look(entry, entry_label) || on_entry_corridor();};
    // Nav2 only to open floor on the entry axis behind the entry, then straight in with the approach controller: the
    // bay mouth leaves ~8 cm a side, RPP stopped there on "collision ahead" (2x
    // Controller patience, item set down) and MPPI arced into the divider. The same straight finish worked as
    // the fallback.
    bool at_entry = false;
    if (pocket_stage_m_ > 0.0) {
      const double ax = ux - ex, ay = uy - ey, al = std::max(1e-3, std::hypot(ax, ay));
      const double dyaw = std::atan2(ay, ax);
      for (double k = pocket_stage_m_; k <= pocket_stage_m_ + 0.25 + 1e-6 && !at_entry && !abort_; k += 0.05) {
        const double px = ex - k * ax / al, py = ey - k * ay / al;
        // the stage is a Nav2 goal facing the bay already (the lattice plans the turn where the body fits): only the
        // body there and the straight line in must be clear. The 360 deg rotation circle refused every stage beside
        // the bins (no stage, old Nav2-to-entry way, failed)
        if (footprint_lethal_hit(px, py, dyaw, 0.02) || !straight_path_clear(px, py, ex, ey, 0.02)) {continue;}
        char sbuf[200];
        std::snprintf(sbuf, sizeof(sbuf), "%s: Nav2 to the entry stage (%.0f, %.0f) mm %.0f deg, %.0f mm before the "
          "entry, then straight in", entry_label.c_str(), px * 1000, py * 1000, dyaw * 180 / M_PI, k * 1000);
        emit_event("NAV", sbuf);
        if (!run_nav_leg({px, py, dyaw}, entry_label + "_stage", -1, nullptr, {}, {}, true)) {break;}
        double rx = 0, ry = 0, ryaw = 0;
        if (!map_pose(rx, ry, ryaw)) {break;}
        const double turn = std::remainder(dyaw - ryaw, 2.0 * M_PI);
        if (std::abs(turn) > 0.12 && !checked_turn(turn)) {break;}
        approach_straight_map({ex, ey, dyaw}, entry_label + "_straight");
        // corridor first: `entry` faces the way the robot came from the pick spot, not into the bay, and near_look
        // spun 104 deg off the corridor and back again
        at_entry = on_entry_corridor() || near_look({ex, ey, dyaw}, entry_label);
        break;
      }
    }
    if (!at_entry && !run_nav_leg(entry, entry_label, -1, nullptr, on_entry) && !on_entry() && !direct_in()) {
      return false;
    }
    // Direction A: Primary bin pose comes from Camera AprilTag `(tx, ty, tyaw)`, and the central divider is a fixed
    // wall already in `/map`. Refresh live Pi-camera AprilTag + LiDAR U-box right here at the pocket entry (~55 cm from
    // the bin, unobstructed view past the central divider) so a moved South bin updates `(ux, uy)` before gliding in!
    sleep_ros(0.5);
    refine_bin_slots_from_scan();
    if (carrying_ && last_deliver_tag_ > 0) {
      const auto entry_fix = localize_bin_ubox_in_base(last_deliver_tag_, slot_idx, tx, ty, tyaw);
      if (!entry_fix.valid) {
        // why the dock is still computed from the tag pose (the in-bay check then finds the bin 2..6 cm off)
        emit_event("LOC3D", label + ": entry U-box not usable (" + entry_fix.raw.value("status", std::string("?")) +
          ") -> mouth dock from the tag pose | dock_fix=" + entry_fix.raw.dump());
      }
      if (entry_fix.valid) {
        const double old_tx = tx, old_ty = ty;
        set_bin_dock_ubox_pose(last_deliver_tag_, entry_fix.back_mx, entry_fix.back_my, entry_fix.myaw);
        tx = entry_fix.back_mx;
        ty = entry_fix.back_my;
        tyaw = entry_fix.myaw;
        recompute_pocket_dock(false);
        std::ostringstream oss;
        oss << label << ": pocket bin " << last_deliver_tag_ << " tag-gated U-box at entry ("
            << std::lround(old_tx * 1000) << ", " << std::lround(old_ty * 1000) << ") -> ("
            << std::lround(tx * 1000) << ", " << std::lround(ty * 1000) << ") mm (w="
            << std::lround(entry_fix.width_m * 1000) << " mm, pts=" << entry_fix.n_lo << "/" << entry_fix.n_hi
            << ") -> mouth dock (" << std::lround(ux * 1000) << ", " << std::lround(uy * 1000)
            << ") mm | dock_fix=" << entry_fix.raw.dump();
        emit_event("LOC3D", oss.str());
        wait_costmap_refresh(label + ": entry U-box");
      } else if (const auto fresh_bin = known_bin(last_deliver_tag_);
        fresh_bin && (slot_idx < 0 || slot_of(fresh_bin->x, fresh_bin->y) == slot_idx) &&
        (std::hypot(fresh_bin->x - tx, fresh_bin->y - ty) > 0.012 ||
         std::abs(std::remainder(fresh_bin->yaw - tyaw, 2.0 * M_PI)) > 0.05))
      {
        const double old_tx = tx, old_ty = ty;
        tx = fresh_bin->x;
        ty = fresh_bin->y;
        tyaw = fresh_bin->yaw;
        recompute_pocket_dock(false);
        char rbuf[240];
        std::snprintf(
          rbuf, sizeof(rbuf),
          "%s: pocket bin %d pose updated at entry (%.0f, %.0f) -> (%.0f, %.0f) mm (n=%d) -> mouth dock (%.0f, %.0f) mm",
          label.c_str(), last_deliver_tag_, old_tx * 1000, old_ty * 1000, tx * 1000, ty * 1000, fresh_bin->n,
          ux * 1000, uy * 1000);
        emit_event("LOC3D", rbuf);
      }
    }
    double div_map = -0.255;   // fallback static divider offset from nominal turn point
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (map_) {
        const auto & info = map_->info;
        const double res = info.resolution;
        const double mox = info.origin.position.x, moy = info.origin.position.y;
        const double myaw = yaw_of(info.origin.orientation), cm = std::cos(myaw), sm = std::sin(myaw);
        const int w = static_cast<int>(info.width), h = static_cast<int>(info.height);
        double best_u = -1e9;
        bool found_map_div = false;
        for (double vv = -0.24; vv <= 0.06; vv += 0.025) {
          for (double uu = -0.42; uu <= -0.10; uu += 0.015) {
            const double px = ux + uu * c - vv * s * side;
            const double py = uy + uu * s + vv * c * side;
            const double gx = cm * (px - mox) + sm * (py - moy);
            const double gy = -sm * (px - mox) + cm * (py - moy);
            const int ci = static_cast<int>(std::floor(gx / res)), cj = static_cast<int>(std::floor(gy / res));
            if (ci >= 0 && cj >= 0 && ci < w && cj < h && map_->data[static_cast<size_t>(cj) * w + ci] >= 65) {
              best_u = std::max(best_u, uu);
              found_map_div = true;
            }
          }
        }
        if (found_map_div) {div_map = best_u;}
      }
    }
    // Side-arm mouth dock: LiDAR clearance of the body at the dock, for the planned yaw and for the heading the straight
    // drive in will actually end with (bearing from here). The dock is computed from the tag, and a far tag read 30 mm
    // off put the front-left corner on the bin's corner: stuck 8 mm short, approach timeout, place cancelled
    // (dock (1354, -38) vs (1354, -8)). Offline on that scan: 0 mm at the
    // dock, 21 mm after 40 mm back alone, >= 25 mm with ~30 mm back + ~30 mm away from the bin. So search back (along
    // -dock yaw) x away (to the open side) in 5 mm steps for the smallest shift with bin_side_dock_clear_m.
    const auto scan_pts = scan_points_map();
    double rx_entry = ex, ry_entry = ey, ryaw_entry = 0.0;
    const bool have_entry_map = map_pose(rx_entry, ry_entry, ryaw_entry);
    if (!dry_run_ && (!have_entry_map || scan_pts.empty())) {
      emit_event("FAIL", label + ": missing live map pose or /scan at pocket entry -> refusing blind entry");
      return false;
    }
    if (side_place && !scan_pts.empty()) {
      const double rx = rx_entry, ry = ry_entry;
      auto clearance = [&](double px, double py, double yaw) {
          const double cyw = std::cos(yaw), syw = std::sin(yaw);
          double best = 1e9;
          for (const auto & q : scan_pts) {
            const double xb = cyw * (q[0] - px) + syw * (q[1] - py), yb = -syw * (q[0] - px) + cyw * (q[1] - py);
            const double ddx = std::max({footprint_[0] - xb, 0.0, xb - footprint_[1]});
            const double ddy = std::max({footprint_[2] - yb, 0.0, yb - footprint_[3]});
            best = std::min(best, std::hypot(ddx, ddy));
          }
          return best;
        };
      auto dock_clear = [&](double px, double py) {
          const double drive_yaw = std::hypot(px - rx, py - ry) > 0.05 ? std::atan2(py - ry, px - rx) : yaw_in_map;
          return std::min(clearance(px, py, yaw_in_map), clearance(px, py, drive_yaw));
        };
      const double cyd = std::cos(yaw_in_map), syd = std::sin(yaw_in_map);
      const double awx = -syd * side, awy = cyd * side;   // away from the bin (the dock yaw turns toward it by 0.88 rad)
      const double c0 = dock_clear(ux, uy);
      double best_cl = c0, best_back = 0.0, best_away = 0.0, best_shift = 0.0;
      bool found = c0 >= side_dock_clear_m_;
      for (double back = 0.0; !found || back <= best_shift; back += 0.005) {
        if (back > side_dock_retreat_max_m_ + 1e-9) {break;}
        for (double away = -0.02; away <= side_dock_away_max_m_ + 1e-9; away += 0.005) {
          const double shift = std::hypot(back, away);
          if (found && shift >= best_shift) {continue;}
          const double cl = dock_clear(ux - back * cyd + away * awx, uy - back * syd + away * awy);
          if (cl >= side_dock_clear_m_) {
            found = true; best_cl = cl; best_back = back; best_away = away; best_shift = shift;
          } else if (!found && cl > best_cl) {
            best_cl = cl; best_back = back; best_away = away; best_shift = 1e9;
          }
        }
      }
      char cbuf[240];
      std::snprintf(cbuf, sizeof(cbuf), "%s: mouth dock LiDAR clearance %.0f mm -> %s: back %.0f mm, away %+.0f mm "
        "(clearance %.0f mm, want %.0f, refuse < %.0f)", label.c_str(), c0 * 1000, found ? "ok" : "best", best_back * 1000,
        best_away * 1000, best_cl * 1000, side_dock_clear_m_ * 1000, side_dock_min_clear_m_ * 1000);
      emit_event("NAV", cbuf);
      if (best_cl < side_dock_min_clear_m_) {
        pocket_geometry_refused_ = true;
        emit_event("FAIL", label + ": mouth dock too close to the bin / divider on LiDAR, not entering");
        return false;
      }
      ux += -best_back * cyd + best_away * awx;
      uy += -best_back * syd + best_away * awy;
    }
    double div = -1e9;
    int nd = 0;
    int corridor_obs = 0;
    std::vector<double> bin_side_u;
    const double cy_in = std::cos(yaw_in_map), sy_in = std::sin(yaw_in_map);
    for (const auto & p : scan_pts) {
      const double u = (p[0] - ux) * c + (p[1] - uy) * s;
      const double v = (p[0] - ux) * (-s) * side + (p[1] - uy) * c * side;
      if (v >= -0.28 && v <= 0.15 && u > -0.42 && u < -0.12) {
        div = std::max(div, u);
        ++nd;
      }
      if (v >= 0.05 && v <= 0.25 && u > 0.06 && u < 0.38) {
        bin_side_u.push_back(u);
      }
      if (side_place) {
        // Check actual -50 deg rotated chassis footprint at the shallow mouth dock (not axis-aligned u/v which overlaps the bin corner!)
        const double xb = cy_in * (p[0] - ux) + sy_in * (p[1] - uy);
        const double yb = -sy_in * (p[0] - ux) + cy_in * (p[1] - uy);
        if (xb >= -0.205 && xb <= 0.095 && std::abs(yb) <= 0.160) {
          ++corridor_obs;
        }
      } else if (v >= -0.15 && v <= 0.22 && std::abs(u) < 0.18) {
        ++corridor_obs;
      }
    }
    std::sort(bin_side_u.begin(), bin_side_u.end());
    int nb = 0;
    double bin = 1e9;
    if (!bin_side_u.empty()) {
      bin = bin_side_u.front();
      for (double u_val : bin_side_u) {
        if (u_val - bin <= 0.055) {++nb;}
      }
    }
    if (corridor_obs >= 3) {
      pocket_geometry_refused_ = true;
      emit_event("FAIL", label + ": LiDAR obstacle inside pocket turn corridor (" + std::to_string(corridor_obs) +
        " pts), not entering");
      return false;
    }
    const double div_ref = (nd >= 3) ? div : div_map;
    const char * div_src = (nd >= 3) ? "LiDAR" : "map";
    char buf[280];
    if (side_place) {
      // Shallow diagonal mouth dock stays 26 cm outside the narrow bay (y ~ -30 mm, >= 90 mm from divider and >= 60 mm
      // from both bin boxes): no deep bay shift needed, ux/uy is already positioned at r_j1 = 0.312 m from the bin cavity!
      std::snprintf(buf, sizeof(buf),
        "%s: shallow diagonal mouth dock ready (pose (%.0f, %.0f) mm, yaw %+.0f deg, outside deep bay; divider %+.0f mm [%s])",
        label.c_str(), ux * 1000, uy * 1000, yaw_in_map * 180.0 / M_PI, div_ref * 1000, div_src);
      emit_event("NAV", buf);
    } else if (nb >= 3 && bin <= 0.30) {
      const double gap = bin - div_ref;
      const double shift = std::clamp(0.5 * (div_ref + bin) + pocket_turn_bias_m_, -0.055, 0.055);
      std::snprintf(buf, sizeof(buf), "%s: bay checked (divider %+.0f mm [%s, %d scan pts], bin front %+.0f mm "
        "[%d side-wall pts]) -> gap %.0f mm (min %.0f), turn point moved %+.0f mm", label.c_str(), div_ref * 1000,
        div_src, nd, bin * 1000, nb, gap * 1000, pocket_min_gap_m_ * 1000, shift * 1000);
      emit_event("NAV", buf);
      if (gap < pocket_min_gap_m_) {
        pocket_geometry_refused_ = true;
        emit_event("FAIL", label + ": bay too narrow to turn in, not entering");
        return false;
      }
      ux += shift * c;
      uy += shift * s;
    } else {
      std::snprintf(buf, sizeof(buf),
        "%s: entering on AprilTag pose (divider %+.0f mm [%s, %d pts], bin side %d pts, corridor clear)",
        label.c_str(), div_ref * 1000, div_src, nd, nb);
      emit_event("NAV", buf);
    }
    if (!dry_run_ && have_entry_map) {
      const double seg_d = std::hypot(ux - rx_entry, uy - ry_entry);
      const double seg_bear = seg_d > 0.03 ?
        std::remainder(std::atan2(uy - ry_entry, ux - rx_entry) - ryaw_entry, 2.0 * M_PI) : 0.0;
      const bool seg_turn_ok = std::abs(seg_bear) <= 0.44 ||
        sweep_clear(rx_entry, ry_entry, ryaw_entry, seg_bear, sweep_pad_m_);
      bool seg_ok = seg_turn_ok && straight_path_clear(rx_entry, ry_entry, ux, uy, 0.01);
      if (!seg_ok && !abort_) {
        // the bin box may still be drawn at the old pose (marks 1 Hz -> costmap update 1 Hz -> publish 1 Hz)
        wait_costmap_refresh(label + ": final segment recheck");
        seg_ok = (std::abs(seg_bear) <= 0.44 || sweep_clear(rx_entry, ry_entry, ryaw_entry, seg_bear, sweep_pad_m_)) &&
          straight_path_clear(rx_entry, ry_entry, ux, uy, 0.01);
      }
      if (!seg_ok) {
        pocket_geometry_refused_ = true;
        emit_event("FAIL", label + ": final pocket segment to updated dock blocked on costmap/turn sweep -> not entering");
        return false;
      }
    }
    double ox, oy, yaw_off;
    if (!map_to_odom(ux, uy, ox, oy, yaw_off)) {return false;}
    double entry_ox = 0.0, entry_oy = 0.0, entry_oyaw = 0.0;
    if (!odom_pose(entry_ox, entry_oy, entry_oyaw)) {return false;}
    const double target_yaw_map = side_place ? yaw_in_map : tyaw;
    const double inbound_oyaw = (std::hypot(ox - entry_ox, oy - entry_oy) > 0.04) ?
      std::atan2(oy - entry_oy, ox - entry_ox) : (side_place ? (yaw_in_map + yaw_off) : entry_oyaw);

    // Transition to ENTERING *before* commanding forward motion so partial entry on timeout/cancel still backs out safely
    // along the ACTUAL verified odom inbound line (`entry_ox, entry_oy -> ox, oy`).
    pocket_ctx_.state = PocketState::ENTERING;
    pocket_ctx_.slot = slot_idx;
    pocket_ctx_.side_place = side_place;
    pocket_ctx_.entry_ox = entry_ox;
    pocket_ctx_.entry_oy = entry_oy;
    pocket_ctx_.turn_ox = ox;
    pocket_ctx_.turn_oy = oy;
    pocket_ctx_.yaw_in_odom = inbound_oyaw;
    pocket_ctx_.yaw_place_odom = target_yaw_map + yaw_off;

    ApproachPoint::Goal goal;   // straight in (0-turn along bay when side_place; otherwise turn in place to face tag)
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = ox;
    goal.target.point.y = oy;
    goal.standoff_m = 0.0;
    goal.camera_offset_m = 0.0;
    goal.reverse_max_m = 0.0;
    // side-arm bay: drive straight in and stop, no turn inside the bay (the arm reaches sideways from where the
    // chassis stands; gpt_action plans the place from the measured pose). The in-bay turn timed out 22 deg short and
    // the item was set down on the floor
    goal.align_final_yaw = !side_place;
    goal.final_yaw = target_yaw_map + yaw_off;
    std::string outcome;
    const bool ok = call_approach(goal, label + "_in", outcome);
    stop_base();
    double x = 0, y = 0, yaw = 0;
    bool have_map_end = map_pose(x, y, yaw);
    double cur_ox = 0, cur_oy = 0, cur_oyaw = 0;
    bool have_odom = odom_pose(cur_ox, cur_oy, cur_oyaw);
    double turn_err_m = have_odom ? std::hypot(cur_ox - ox, cur_oy - oy) :
      (have_map_end ? std::hypot(x - ux, y - uy) : 1e9);
    double yaw_err_rad = have_odom ?
      std::remainder(cur_oyaw - (target_yaw_map + yaw_off), 2.0 * M_PI) :
      (have_map_end ? std::remainder(yaw - target_yaw_map, 2.0 * M_PI) : 1e9);
    std::snprintf(buf, sizeof(buf), "%s: in the bay%s (%s, %s): %.0f mm from stop, heading %+.0f deg off target yaw",
      label.c_str(), side_place ? " [0-turn side-arm]" : "", ok ? "ok" : "not ok", outcome.c_str(),
      turn_err_m * 1000, yaw_err_rad * 180.0 / M_PI);
    emit_event("NAV", buf);
    // side-arm: the straight drive in keeps whatever heading Nav2 left at the entry (-27 deg
    // off, placement refused). The mouth dock is outside the deep bay: turn onto the dock yaw when the swept
    // footprint is clear, otherwise keep the heading and let the tolerance below decide.
    if (side_place && ok && !abort_ && (have_odom || have_map_end) && std::abs(yaw_err_rad) > side_align_min_rad_) {
      const bool turned = checked_turn(-yaw_err_rad);
      stop_base();
      have_map_end = map_pose(x, y, yaw);
      have_odom = odom_pose(cur_ox, cur_oy, cur_oyaw);
      turn_err_m = have_odom ? std::hypot(cur_ox - ox, cur_oy - oy) :
        (have_map_end ? std::hypot(x - ux, y - uy) : 1e9);
      yaw_err_rad = have_odom ?
        std::remainder(cur_oyaw - (target_yaw_map + yaw_off), 2.0 * M_PI) :
        (have_map_end ? std::remainder(yaw - target_yaw_map, 2.0 * M_PI) : 1e9);
      std::snprintf(buf, sizeof(buf), "%s: dock heading align %s -> %+.0f deg off target yaw (pos err %.0f mm)", label.c_str(),
        turned ? "done" : "skipped (turn sweep not clear)", yaw_err_rad * 180.0 / M_PI, turn_err_m * 1000);
      emit_event("NAV", buf);
    }
    // side-arm: up to 25 deg off is placed from there (gpt_action: arm target in base_link). The VLA's bin-place data
    // starts 25-58 deg (diagonal) and 78-102 deg (bay-parallel) off head-on, so it takes bin_vla_side_yaw_tol_deg.
    const double side_yaw_tol = place_backend_ == "vla" ? vla_side_yaw_tol_rad_ : 0.44;
    if (!ok || abort_ || turn_err_m > (side_place ? 0.055 : 0.045) ||
      std::abs(yaw_err_rad) > (side_place ? side_yaw_tol : 0.18))
    {
      pocket_exit(tx, ty, tyaw, label + "_abort_recover");
      return false;
    }
    if (have_odom) {
      pocket_ctx_.turn_ox = cur_ox;
      pocket_ctx_.turn_oy = cur_oy;
      pocket_ctx_.yaw_place_odom = cur_oyaw;
    }
    pocket_ctx_.state = PocketState::AT_TURN;
    return true;
  }

  // Facing the tag inside its bay (or partially entered): return to the exact odom turn point verified on entry,
  // confirm longitudinal/lateral/heading bounds and fresh /scan every cycle, then turn toward the open bay mouth.
  // pocket_exit() up to pocket_exit_tries times, waiting stuck_wait_s between (a /scan point behind it, e.g. a person,
  // stops the back-out): still inside after all = the caller holds Nav2 (driving out blind is the unsafe option)
  bool pocket_exit_retry(double tx, double ty, double tyaw, const std::string & label)
  {
    for (int k = 1; ; ++k) {
      if (pocket_exit(tx, ty, tyaw, label)) {return true;}
      if (abort_ || k >= pocket_exit_tries_) {return false;}
      emit_event("NAV", label + ": pocket exit not verified, try " + std::to_string(k + 1) + "/" +
        std::to_string(pocket_exit_tries_) + " after " + std::to_string(std::lround(stuck_wait_s_)) + " s");
      sleep_abortable(stuck_wait_s_);
    }
  }

  bool pocket_exit(double tx, double ty, double tyaw, const std::string & label)
  {
    stop_base();
    std::this_thread::sleep_for(150ms);
    if (pocket_ctx_.state == PocketState::OUTSIDE) {return true;}

    double ox = 0, oy = 0, oyaw = 0;
    if (!odom_pose(ox, oy, oyaw)) {
      emit_event("FAIL", label + ": pocket_exit lost odom TF -> holding inside pocket (Nav2 blocked)");
      return false;
    }

    if (pocket_ctx_.side_place) {
      // Zero-turn side-arm pocket exit: the robot stayed facing into the bay (no 90-deg turn inside the narrow gap),
      // so simply back straight out parallel to the bay walls for the first 22 cm, then steer the rear smoothly back
      // to the open-arena entry pose (entry_ox, entry_oy) until the 360-deg turning circle is clear!
      pocket_ctx_.state = PocketState::EXITING;
      trail_paused_ = true;
      struct Resume {MissionNode * n; ~Resume() {n->trail_paused_ = false;}} resume{this};
      const double out_dist = std::max(0.10, std::hypot(pocket_ctx_.entry_ox - ox, pocket_ctx_.entry_oy - oy));
      // depth into the bay along the inbound line (entry -> dock), m: <= pocket_out_depth_m = back past the bay mouth.
      // The stage turning circle was lethal, so the back-out ran on to its +0.25 m cap and ended
      // 272 mm BEHIND the entry; "rem to entry" > 0.12 then failed it, and each retry backed further away (rem 817 mm)
      // until a wall stopped it -> HOLD_STOP with the can already verified in the bin.
      const double in_c = std::cos(pocket_ctx_.yaw_in_odom), in_s = std::sin(pocket_ctx_.yaw_in_odom);
      auto bay_depth = [&](double px, double py) {
          return in_c * (px - pocket_ctx_.entry_ox) + in_s * (py - pocket_ctx_.entry_oy);
        };
      constexpr double pocket_out_depth_m = 0.03;
      const bool already_out = bay_depth(ox, oy) <= pocket_out_depth_m;
      double cur_ox = ox, cur_oy = oy, cur_oyaw = oyaw;
      double moved = 0.0;
      std::string rev_stop = already_out ? "already past the bay mouth" : "done";
      if (!already_out) {
        RearLookGuard pocket_rear_guard;
        double allowed_out_m = 0.0;
        if (!check_rear_depth_clearance(label, "pocket exit", out_dist, allowed_out_m, pocket_rear_guard)) {
          emit_event("FAIL", label + ": 0-turn side-arm pocket exit blocked by rear 3D obstacle -> holding for retry");
          return false;
        }
        bool extended_checked = false;
        if (!dry_run_) {
          const auto timer = ros_timer();
          const double max_s = 4.5 * (out_dist + 0.25) / nav_reverse_speed_mps_ + 3.5;
          while (!abort_ && !timer.expired(max_s)) {
            if (!odom_pose(cur_ox, cur_oy, cur_oyaw)) {rev_stop = "odom_lost"; break;}
            moved = std::hypot(cur_ox - ox, cur_oy - oy);
            const double rem_to_entry = std::hypot(pocket_ctx_.entry_ox - cur_ox, pocket_ctx_.entry_oy - cur_oy);
            if (rem_to_entry <= 0.025 || moved >= out_dist + 0.06) {
              double mx = 0, my = 0, myaw = 0;
              const bool full_sweep_clear = map_pose(mx, my, myaw) &&
                !rotation_lethal_hit(mx, my) &&
                sweep_clear(mx, my, myaw, 2.0 * M_PI, sweep_pad_m_ + 0.02);
              if (!map_pose(mx, my, myaw) || full_sweep_clear || moved >= out_dist + 0.25) {
                break;
              }
            }
            // Enforce camera-approved travel bound unconditionally on EVERY iteration; re-observe once before extending!
            if (moved >= allowed_out_m) {
              stop_base();
              const double max_total_m = out_dist + 0.25;
              if (!extended_checked && moved + 0.04 < max_total_m) {
                extended_checked = true;
                double extra_allowed_m = 0.0;
                if (check_rear_depth_clearance(
                    label, "pocket exit extension", max_total_m - moved, extra_allowed_m, pocket_rear_guard) &&
                  extra_allowed_m >= 0.025)
                {
                  allowed_out_m = std::min(max_total_m, moved + extra_allowed_m);
                } else {
                  rev_stop = "rear camera clearance cap";
                  break;
                }
              } else {
                rev_stop = "rear camera clearance cap";
                break;
              }
            }
            // Inside the parallel pocket bay walls (already LiDAR-verified on entry), check the true rear bumper width
            // (without +30 mm lateral inflation onto the adjacent bin's front corner) so backing straight out never false-trips.
            const Band bay_rear{footprint_[0] - 0.08, footprint_[0] - 0.005, footprint_[2] + 0.005, footprint_[3] - 0.005};
            const int n_rear = scan_points_in(rem_to_entry > 0.24 ? bay_rear : rear_band(0.08));
            if (n_rear != 0) {
              rev_stop = n_rear < 0 ? "/scan stale" : "/scan point behind";
              break;
            }
            double wz = 0.0;
            if (moved < std::min(0.18, 0.65 * out_dist) || rem_to_entry > 0.42) {
              // Retrace the initial inbound line straight back before steering toward the open-arena entry point
              const double yaw_err = std::remainder(pocket_ctx_.yaw_in_odom - cur_oyaw, 2.0 * M_PI);
              wz = std::clamp(0.9 * yaw_err, -0.10, 0.10);
            } else if (rem_to_entry > 0.08) {
              // Cleared the bay mouth: guide the rear smoothly back to the open-arena entry pose away from bin_30
              const double e = std::remainder(
                std::atan2(pocket_ctx_.entry_oy - cur_oy, pocket_ctx_.entry_ox - cur_ox) - (cur_oyaw + M_PI),
                2.0 * M_PI);
              wz = std::clamp(1.2 * e, -0.22, 0.22);
            }
            geometry_msgs::msg::TwistStamped tw;
            tw.header.stamp = now();
            tw.header.frame_id = "base_link";
            tw.twist.linear.x = -nav_reverse_speed_mps_;
            tw.twist.angular.z = wz;
            cmd_vel_pub_->publish(tw);
            std::this_thread::sleep_for(50ms);
          }
          stop_base();
          if (abort_) {rev_stop = "manual_safety_stop";}
        }
      }
      odom_pose(cur_ox, cur_oy, cur_oyaw);
      const double rem_end = std::hypot(pocket_ctx_.entry_ox - cur_ox, pocket_ctx_.entry_oy - cur_oy);
      double mx = 0, my = 0, myaw = 0;
      const bool turn_clear = dry_run_ || (map_pose(mx, my, myaw) && !rotation_lethal_hit(mx, my));
      const bool past_mouth = bay_depth(cur_ox, cur_oy) <= pocket_out_depth_m;
      if (!abort_ && (turn_clear || rem_end <= 0.12 || past_mouth)) {
        {
          std::lock_guard<std::mutex> lock(trail_mutex_);
          trail_.clear();
        }
        pocket_ctx_ = PocketContext{};
        // Immediately turn away from the pocket bay toward the open central corridor so the next target leg never starts
        // facing -50 deg into the pocket wall or creeps forward back into the bay mouth!
        bool faced_arena = false;
        if (!dry_run_ && map_pose(mx, my, myaw)) {
          const double hub_x = corridor_hubs_xy_.size() >= 4 ? corridor_hubs_xy_[2] : 0.55;
          const double hub_y = corridor_hubs_xy_.size() >= 4 ? corridor_hubs_xy_[3] : 0.24;
          const double arena_yaw = std::atan2(hub_y - my, hub_x - mx);
          const double dyaw = std::remainder(arena_yaw - myaw, 2.0 * M_PI);
          if (std::abs(dyaw) > 35.0 * M_PI / 180.0) {
            const double alt = dyaw - std::copysign(2.0 * M_PI, dyaw);
            if (sweep_clear(mx, my, myaw, dyaw, sweep_pad_m_)) {
              faced_arena = checked_turn(dyaw);
            } else if (sweep_clear(mx, my, myaw, alt, sweep_pad_m_)) {
              faced_arena = checked_turn(alt);
            }
          }
        }
        char sbuf[300];
        std::snprintf(sbuf, sizeof(sbuf),
          "%s: 0-turn side-arm pocket exit: backed straight out %.0f mm (rem %.0f mm, %s, turning circle %s%s)",
          label.c_str(), moved * 1000, rem_end * 1000, rev_stop.c_str(),
          turn_clear ? "clear" : (rem_end <= 0.12 ? "near entry" : "blocked, past the bay mouth"),
          faced_arena ? ", turned to open arena" : "");
        emit_event("NAV", sbuf, moved * 1000.0);
        return true;
      }
      char ebuf[220];
      std::snprintf(ebuf, sizeof(ebuf),
        "%s: 0-turn side-arm pocket exit incomplete (backed %.0f mm, rem %.0f mm, stop=%s) -> holding for retry",
        label.c_str(), moved * 1000, rem_end * 1000, rev_stop.c_str());
      emit_event("FAIL", ebuf);
      return false;
    }

    // If abort/failure happened during ENTERING before turning toward the tag, back straight out toward entry_ox/oy!
    const double yaw_to_in = std::abs(std::remainder(oyaw - pocket_ctx_.yaw_in_odom, 2.0 * M_PI));
    const double yaw_to_place = std::abs(std::remainder(oyaw - pocket_ctx_.yaw_place_odom, 2.0 * M_PI));
    if (pocket_ctx_.state == PocketState::ENTERING && yaw_to_in < yaw_to_place) {
      const double in_dx = ox - pocket_ctx_.entry_ox, in_dy = oy - pocket_ctx_.entry_oy;
      const double back_entry = std::max(0.0, in_dx * std::cos(pocket_ctx_.yaw_in_odom) +
        in_dy * std::sin(pocket_ctx_.yaw_in_odom));
      if (back_entry > 0.015 && !dry_run_) {
        const auto timer = ros_timer();
        double moved = 0.0;
        while (!abort_ && moved < back_entry && !timer.expired(4.0 * back_entry / nav_reverse_speed_mps_ + 2.5)) {
          const Band b{footprint_[0] - (back_entry - moved) - 0.02, footprint_[0], footprint_[2], footprint_[3]};
          if (scan_points_in(b) != 0) {break;}
          geometry_msgs::msg::TwistStamped tw;
          tw.header.stamp = now();
          tw.header.frame_id = "base_link";
          tw.twist.linear.x = -nav_reverse_speed_mps_;
          cmd_vel_pub_->publish(tw);
          std::this_thread::sleep_for(50ms);
          double nx, ny;
          if (odom_xy(nx, ny)) {moved = std::hypot(nx - ox, ny - oy);}
        }
        stop_base();
      }
      pocket_ctx_ = PocketContext{};
      emit_event("NAV", label + ": backed straight out along entry axis before turn");
      return true;
    }

    pocket_ctx_.state = PocketState::RETURNING;
    (void)tx; (void)ty; (void)tyaw;
    const double side = pocket_open_side_ >= 0 ? 1.0 : -1.0;
    const double yaw_parallel = std::remainder(pocket_ctx_.yaw_place_odom + side * (M_PI / 2.0), 2.0 * M_PI);
    const double ex = std::cos(pocket_ctx_.yaw_place_odom), ey = std::sin(pocket_ctx_.yaw_place_odom);
    auto calc_ab = [&](double px, double py, double & a_out, double & b_out) {
        a_out = (px - pocket_ctx_.turn_ox) * ex + (py - pocket_ctx_.turn_oy) * ey;
        b_out = -(px - pocket_ctx_.turn_ox) * ey + (py - pocket_ctx_.turn_oy) * ex;
      };
    double a = 0.0, b = 0.0;
    calc_ab(ox, oy, a, b);
    const double initial_a = a;
    // If a previous exit attempt already turned the robot toward the bay opening at the turn point, skip backing along
    // yaw_place_odom and finish turning/driving out directly!
    const bool already_facing_out = std::abs(a) <= 0.040 && std::abs(b) <= 0.045 &&
      std::abs(std::remainder(oyaw - yaw_parallel, 2.0 * M_PI)) < 0.45;
    std::string rev_stop = already_facing_out ? "already_turned" : "at_turn";
    if (!already_facing_out && a > 0.008 && !dry_run_) {
      RearLookGuard headon_rear_guard;
      double allowed_a_m = a;
      if (!check_rear_depth_clearance(label, "pocket head-on return", a, allowed_a_m, headon_rear_guard)) {
        emit_event("FAIL", label + ": pocket return blocked by rear 3D obstacle -> holding in place");
        return false;
      }
      const double min_target_a = std::max(0.006, initial_a - allowed_a_m);
      rev_stop = "done";
      const auto timer = ros_timer();
      const double max_s = 4.0 * std::max(0.05, a) / nav_reverse_speed_mps_ + 3.0;
      while (!abort_ && !timer.expired(max_s)) {
        if (!odom_pose(ox, oy, oyaw)) {rev_stop = "odom_lost"; break;}
        calc_ab(ox, oy, a, b);
        if (a <= min_target_a) {
          if (min_target_a > 0.010) {rev_stop = "rear camera clearance cap";}
          break;
        }
        if (std::abs(b) > 0.045) {rev_stop = "lateral_drift"; break;}
        // Strict != 0 check: stops on obstacle (> 0) AND on missing/stale scan (< 0)!
        const Band rear_b{footprint_[0] - std::max(0.02, a), footprint_[0], footprint_[2], footprint_[3]};
        const int n_rear = scan_points_in(rear_b);
        if (n_rear != 0) {
          rev_stop = n_rear < 0 ? "scan_stale" : "rear_obstacle";
          break;
        }
        const double yaw_err = std::remainder(pocket_ctx_.yaw_place_odom - oyaw, 2.0 * M_PI);
        geometry_msgs::msg::TwistStamped tw;
        tw.header.stamp = now();
        tw.header.frame_id = "base_link";
        tw.twist.linear.x = -nav_reverse_speed_mps_;
        // yaw_err = target - current: +k steers toward the target (was -k: 3 deg at the stop grew to 17 deg over the
        // 9 cm back-out, bin 31, and the heading check then held the robot in the bay)
        tw.twist.angular.z = std::clamp(0.8 * yaw_err, -0.08, 0.08);
        cmd_vel_pub_->publish(tw);
        std::this_thread::sleep_for(50ms);
      }
      stop_base();
    }

    odom_pose(ox, oy, oyaw);
    calc_ab(ox, oy, a, b);
    const double head_err = std::abs(std::remainder(oyaw - pocket_ctx_.yaw_place_odom, 2.0 * M_PI));
    const double out_head_err = std::abs(std::remainder(oyaw - yaw_parallel, 2.0 * M_PI));
    // the turn below sweeps the same circle from any heading, so the position decides whether it is safe; the heading
    // limit only catches a broken odometry (also accept out_head_err < 0.45 when retrying after a partial exit turn)
    if (std::abs(a) > (already_facing_out ? 0.040 : 0.025) || std::abs(b) > 0.045 ||
      (head_err > pocket_exit_max_head_err_rad_ && out_head_err > 0.45))
    {
      char ebuf[240];
      std::snprintf(ebuf, sizeof(ebuf),
        "%s: pocket return out of safe turn envelope (a=%+.0f mm, b=%+.0f mm, yaw_err=%.0f deg, stop=%s) -> holding in place",
        label.c_str(), a * 1000, b * 1000, head_err * 180.0 / M_PI, rev_stop.c_str());
      emit_event("FAIL", ebuf);
      return false;
    }

    pocket_ctx_.state = PocketState::EXITING;
    // Inside the pocket, turn strictly to yaw_parallel (+90 deg, parallel to the bin wall): turning past +96 deg in
    // place swings the -200 mm rear corner into the bin's front corner (jammed at +97 deg).
    // Once 26 cm clear of the pocket mouth, the drive-out below steers +13 deg West away from the neighbouring bins!
    const double yaw_out = yaw_parallel;
    const double dyaw_out = std::remainder(yaw_out - oyaw, 2.0 * M_PI);
    const bool turned = turn_in_place(dyaw_out, 0.10);
    char buf[240];
    std::snprintf(buf, sizeof(buf), "%s: out of pocket: backed %.0f mm to verified odom turn point (a=%+.0f, b=%+.0f mm), "
      "turned %+.0f deg %s", label.c_str(), std::max(0.0, initial_a - a) * 1000, a * 1000, b * 1000,
      dyaw_out * 180.0 / M_PI, turned ? "to bay opening" : "FAILED");
    emit_event("NAV", buf);
    if (turned) {
      pocket_ctx_ = PocketContext{};
      // Two-stage closed-loop drive-out:
      //   1) 0..26 cm: hold yaw_parallel (+90 deg) until the -200 mm rear chassis clears the pocket bin & divider.
      //   2) 26..58 cm: steer +13 deg outward (West, away from middle/north bins) into the open arena so the robot
      //      never drifts onto bin 30/32 costmap cells ("Start occupied").
      if (pocket_exit_drive_m_ > 0.01) {
        const double out_dist = std::max(pocket_exit_drive_m_, 0.58);
        const double yaw_clear = std::remainder(yaw_parallel + side * 0.23, 2.0 * M_PI);
        double sx = 0, sy = 0;
        double moved = 0.0;
        std::string out_stop = "done";
        if (!dry_run_ && odom_xy(sx, sy)) {
          const auto timer = ros_timer();
          const double limit_s = 4.0 * out_dist / nav_reverse_speed_mps_ + 3.0;
          while (!abort_) {
            double cur_ox = 0, cur_oy = 0, cur_oyaw = 0;
            if (!odom_pose(cur_ox, cur_oy, cur_oyaw)) {out_stop = "odom TF lost"; break;}
            moved = std::hypot(cur_ox - sx, cur_oy - sy);
            if (moved >= out_dist) {break;}
            if (timer.expired(limit_s)) {out_stop = "timeout"; break;}
            const int n = scan_points_in(front_band(std::min(0.22, out_dist - moved)));
            if (n != 0) {out_stop = n < 0 ? "/scan stale" : "/scan point appeared in the way"; break;}
            const double target_yaw = (moved < 0.26) ? yaw_parallel : yaw_clear;
            const double herr = std::remainder(target_yaw - cur_oyaw, 2.0 * M_PI);
            geometry_msgs::msg::TwistStamped tw;
            tw.header.stamp = now();
            tw.header.frame_id = "base_link";
            tw.twist.linear.x = nav_reverse_speed_mps_;
            tw.twist.angular.z = std::clamp(1.2 * herr, -0.22, 0.22);
            cmd_vel_pub_->publish(tw);
            std::this_thread::sleep_for(50ms);
          }
          stop_base();
          if (abort_) {out_stop = "manual_safety_stop";}
        }
        char obuf[200];
        std::snprintf(obuf, sizeof(obuf), "pocket drive-out at %s: moved %.0f / %.0f mm (%s)",
          label.c_str(), moved * 1000, out_dist * 1000, out_stop.c_str());
        emit_event("NAV", obuf, moved * 1000.0);
        // Only creep further if turning circle is still blocked AND the next 5 cm step stays off lethal costmap cells
        creep_forward_until(label, depart_creep_max_m_, "pocket drive-out to turning room", [this]() {
            double cx = 0, cy = 0, cyaw = 0;
            if (!map_pose(cx, cy, cyaw)) {return true;}
            if (!rotation_lethal_hit(cx, cy)) {return true;}
            return footprint_lethal_hit(cx + 0.05 * std::cos(cyaw), cy + 0.05 * std::sin(cyaw), cyaw, 0.025);
          });
      }
      // the trail runs back into the bay: a later "depart free" / trail escape retraced it 335 mm back in and every
      // Nav2 goal failed from there
      {
        std::lock_guard<std::mutex> lock(trail_mutex_);
        trail_.clear();
      }
      return true;
    }
    return false;
  }

  // closed-loop turn on odometry (slow, no costmap check: only used where the turn was measured to fit)
  // LiDAR points (/scan_cm, body removed) the footprint + pad would sweep through on an in-place turn by dyaw. The
  // costmap sweep alone missed it when the robot already stood on lethal cells: the start-occupied
  // escape turned +35 deg with the divider 15 mm off the rear-right corner and the corner hit it (scan min 0 mm).
  int turn_scan_hits(double dyaw, double pad)
  {
    const auto pts = scan_points_base();
    const double x0 = footprint_[0] - pad, x1 = footprint_[1] + pad, y0 = footprint_[2] - pad, y1 = footprint_[3] + pad;
    const int n = std::max(1, static_cast<int>(std::ceil(std::abs(dyaw) / (2.0 * M_PI / 180.0))));
    int hits = 0;
    for (const auto & q : pts) {
      // already inside the standing footprint: noise / own body, not something the turn moves into
      if (q[0] >= footprint_[0] && q[0] <= footprint_[1] && q[1] >= footprint_[2] && q[1] <= footprint_[3]) {continue;}
      for (int k = 1; k <= n; ++k) {
        const double a = -dyaw * k / n, c = std::cos(a), s = std::sin(a);   // point in the turned body frame
        const double xb = c * q[0] - s * q[1], yb = s * q[0] + c * q[1];
        if (xb >= x0 && xb <= x1 && yb >= y0 && yb <= y1) {++hits; break;}
      }
    }
    return hits;
  }

  bool turn_in_place(double dyaw, double tol_rad = 0.05)
  {
    if (dry_run_) {return true;}
    if (const int hits = turn_scan_hits(dyaw, turn_scan_pad_m_); hits >= 2) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "turn %+.0f deg refused: %d LiDAR points inside the swept footprint (+%.0f mm)",
        dyaw * 180.0 / M_PI, hits, turn_scan_pad_m_ * 1000);
      emit_event("NAV", buf);
      return false;
    }
    double x, y, yaw0;
    if (!odom_pose(x, y, yaw0)) {return false;}
    const auto timer = ros_timer();
    double turned = 0.0, yaw_prev = yaw0;
    while (!abort_ && !timer.expired(std::abs(dyaw) / 0.25 + 3.5)) {
      double yaw;
      if (!odom_pose(x, y, yaw)) {break;}
      // accumulated, not wrapped: a turn past 180 deg (the "other way round" of a blocked turn) wrapped to the
      // opposite sign and spun on until the timeout (+189 deg asked, 436 deg turned in 20 s)
      turned += std::remainder(yaw - yaw_prev, 2.0 * M_PI);
      yaw_prev = yaw;
      const double rem = dyaw - turned;
      if (std::abs(rem) < 0.02) {break;}
      geometry_msgs::msg::TwistStamped tw;
      tw.header.stamp = now();
      tw.header.frame_id = "base_link";
      // PC->Wi-Fi turn_in_place stays <= 0.45 rad/s (<= 13 deg coast on a 0.5 s Wi-Fi hiccup near bin walls; fast
      // 0.95 rad/s turns execute locally on the RPi inside approach_controller_node).
      const double w_mag = std::clamp(
        std::min(std::abs(rem) * 1.6, std::sqrt(2.0 * 0.72 * std::abs(rem))), 0.14, 0.45);
      tw.twist.angular.z = std::copysign(w_mag, rem);
      cmd_vel_pub_->publish(tw);
      std::this_thread::sleep_for(50ms);
    }
    stop_base();
    return std::abs(dyaw - turned) < tol_rad;
  }

  // The way to the bin's stop (pocket: its entry) is shut by other trash: no straight line and no Nav2 plan, and an
  // open candidate lies within bin_block_line_m of the straight robot->stop line. Returns that trash (nearest to the
  // line), -1 = a way exists or nothing to clear (then the usual Nav2 legs / retries run).
  int way_to_bin_shut(const BinPose & bin, bool pocket)
  {
    if (skip_nav_ || bin_block_swaps_ >= bin_block_swap_max_ || pocket_ctx_.state != PocketState::OUTSIDE) {return -1;}
    double rx = 0, ry = 0, ryaw = 0;
    if (!map_pose(rx, ry, ryaw)) {return -1;}
    const double c = std::cos(bin.yaw), sn = std::sin(bin.yaw);
    double gx = bin.x - bin_nav_standoff_m_ * c, gy = bin.y - bin_nav_standoff_m_ * sn, gyaw = bin.yaw;
    if (pocket) {
      const double side = pocket_open_side_ >= 0 ? 1.0 : -1.0, ux = bin.x - pocket_turn_dist_m_ * c,
        uy = bin.y - pocket_turn_dist_m_ * sn;
      gx = ux - sn * side * pocket_entry_m_ - pocket_entry_back_m_ * c;
      gy = uy + c * side * pocket_entry_m_ - pocket_entry_back_m_ * sn;
      gyaw = std::atan2(uy - gy, ux - gx);
    }
    if (straight_path_clear(rx, ry, gx, gy, sweep_pad_m_)) {return -1;}
    if (!path_client_->action_server_is_ready()) {return -1;}
    for (int k = 0; k < 2 && !abort_; ++k) {   // one retry: a planner timeout is not a shut way
      if (plan_length_m(gx, gy, gyaw)) {return -1;}
    }
    const double lx = gx - rx, ly = gy - ry, l2 = std::max(1e-6, lx * lx + ly * ly);
    int best = -1;
    double best_d = bin_block_line_m_;
    for (const auto & t : registry()) {
      if (!target_due(t)) {continue;}
      const double u = std::clamp(((t.position.x - rx) * lx + (t.position.y - ry) * ly) / l2, 0.0, 1.0);
      const double d = std::hypot(t.position.x - (rx + u * lx), t.position.y - (ry + u * ly));
      if (d < best_d) {best_d = d; best = t.id;}
    }
    char buf[220];
    std::snprintf(buf, sizeof(buf), "way to bin stop (%.0f, %.0f) mm shut: no straight line, no Nav2 plan -> %s",
      gx * 1000, gy * 1000, best >= 0 ? ("trash #" + std::to_string(best) + " in the way (" +
      std::to_string(std::lround(best_d * 1000)) + " mm off the line), set the item aside and clear it first").c_str() :
      "no trash near the line, usual legs");
    emit_event(best >= 0 ? "NAV" : "FAIL", buf);
    return best;
  }

  // Put the carried item down beside the robot with the arm only (no base turn): joint1 side angles, the spot
  // 0.285 m from joint1 that is clear of walls, bins and other trash and farthest from the blocker (the robot goes
  // there next); set_item_down re-registers it as a candidate.
  void set_item_aside(const std::string & label, const factrio_interfaces::msg::TrashTarget & t, int blocker)
  {
    double rx = 0, ry = 0, ryaw = 0;
    std::optional<double> best_yaw;
    double best_score = -1.0;
    std::optional<std::array<double, 2>> bp;
    for (const auto & o : registry()) {
      if (o.id == blocker) {bp = std::array<double, 2>{o.position.x, o.position.y};}
    }
    if (map_pose(rx, ry, ryaw)) {
      for (double deg : {90.0, -90.0, 120.0, -120.0, 60.0, -60.0}) {
        const double j1 = deg * M_PI / 180.0;
        const double bx = kJoint1X + kAsideReach * std::cos(j1), by = kAsideReach * std::sin(j1);
        const double sx = rx + std::cos(ryaw) * bx - std::sin(ryaw) * by;
        const double sy = ry + std::sin(ryaw) * bx + std::cos(ryaw) * by;
        if (bin_at(sx, sy, bin_skip_radius_m_ + 0.08) >= 0 || lethal_clearance(sx, sy, 0.20) < 0.10) {continue;}
        double near_trash = 1.0;
        for (const auto & o : registry()) {
          if (o.id == t.id || o.status == "picked" || o.status == "gone") {continue;}
          near_trash = std::min(near_trash, std::hypot(o.position.x - sx, o.position.y - sy));
        }
        if (near_trash < 0.25) {continue;}
        bool reserved = false;
        for (const auto & o : registry()) {
          if (o.id != t.id && o.status != "picked" && o.status != "gone" &&
            reserves_pick_access(o, sx, sy, 0.5 * std::max<double>(t.length_m, t.width_m) + 0.035)) {
            reserved = true; break;
          }
        }
        if (reserved) {continue;}
        const double score = bp ? std::hypot((*bp)[0] - sx, (*bp)[1] - sy) : 0.5;
        if (score > best_score + 1e-3) {best_score = score; best_yaw = j1;}
      }
    }
    if (!best_yaw) {
      emit_event("NAV", label + ": no free floor beside the robot -> set down in front");
      set_item_down(label, t);
      return;
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s: set aside at joint1 %+.0f deg, %.0f mm from trash #%d (base not turned)",
      label.c_str(), *best_yaw * 180.0 / M_PI, best_score * 1000, blocker);
    emit_event("NAV", buf);
    set_item_down(label, t, best_yaw);
  }

  // After a place, arm free: fewer than two bins placed (read up close or far read) -> read the unread non-pocket
  // slots head-on from bin_survey_front_m with the wrist camera until two are placed (the third is the slot left
  // over). From the delivery stop (0.33 m) a neighbour's inner tag is ~75 deg off its normal, hidden by the bin's side
  // wall; empty-handed at the start the floor was still shut by trash.
  struct BinBaseline
  {
    bool valid{false};
    uint16_t observed_cell_mask{0};
    int observed_cell_count{0};
    std::vector<std::array<double, 3>> surface_map_pts;
    std::vector<std::array<double, 3>> map_pts;
  };

  static int bin_interior_cell_index(double along, double across, double ha, double hc)
  {
    const double ua = std::clamp((along + ha) / std::max(1e-6, 2.0 * ha), 0.0, 0.999999);
    const double uc = std::clamp((across + hc) / std::max(1e-6, 2.0 * hc), 0.0, 0.999999);
    return static_cast<int>(ua * 3.0) * 3 + static_cast<int>(uc * 3.0);
  }

  bool lookup_map_pose_at(const builtin_interfaces::msg::Time & stamp_msg, double & rx, double & ry, double & ryaw)
  {
    if (dry_run_) {return map_pose(rx, ry, ryaw);}
    try {
      const rclcpp::Time st(stamp_msg);
      const auto tf_pt = (st.nanoseconds() > 0) ?
        tf2::TimePoint(std::chrono::nanoseconds(st.nanoseconds())) : tf2::TimePointZero;
      const auto tf_mb = tf_buffer_->lookupTransform("map", "base_footprint", tf_pt, 200ms).transform;
      rx = tf_mb.translation.x;
      ry = tf_mb.translation.y;
      const auto & qm = tf_mb.rotation;
      ryaw = std::atan2(2.0 * (qm.w * qm.z + qm.x * qm.y), 1.0 - 2.0 * (qm.y * qm.y + qm.z * qm.z));
      return true;
    } catch (const tf2::TransformException &) {
      return false;
    }
  }

  // Captures a FRESH pre-drop 3D map-frame baseline of `desired_tag`'s bin interior immediately BEFORE each release
  // (never bypassing via stale cached occupancy!), tracking which 3x3 spatial cells inside the bin were genuinely
  // observed before release (`observed_cell_mask`, >=4 surface returns per observed cell and >=5 observed cells).
  BinBaseline capture_bin_pre_release_baseline(int desired_tag)
  {
    bin_interior_baselines_.erase(desired_tag);
    BinBaseline bl{};
    const auto bin = known_bin(desired_tag);
    double rx0 = 0, ry0 = 0, ryaw0 = 0;
    if (!bin || !map_pose(rx0, ry0, ryaw0) || dry_run_) {return bl;}

    // Temporarily subscribe to /rgbd/frame for 1 elevated pre-release glimpse over the held item (`d >= 0.22 m`)
    bool had_sub = false;
    {
      std::lock_guard<std::mutex> lock(pi_sub_mutex_);
      had_sub = static_cast<bool>(frame_sub_);
      if (!frame_sub_) {
        frame_sub_ = create_subscription<factrio_interfaces::msg::RgbdFrame>(
          "/rgbd/frame", rclcpp::QoS(1).best_effort(),
          [this](factrio_interfaces::msg::RgbdFrame::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> flk(frame_mutex_);
            latest_frame_ = msg;
            latest_frame_seq_++;
          });
      }
    }
    auto restore_sub = [&]() {
        if (!had_sub) {
          std::lock_guard<std::mutex> lock(pi_sub_mutex_);
          frame_sub_.reset();
        }
      };

    const double cx = bin->x - bin_center_from_tag_m_ * std::cos(bin->yaw);
    const double cy = bin->y - bin_center_from_tag_m_ * std::sin(bin->yaw);
    const double dx0 = cx - rx0, dy0 = cy - ry0;
    const double bx0 = std::cos(ryaw0) * dx0 + std::sin(ryaw0) * dy0;
    const double by0 = -std::sin(ryaw0) * dx0 + std::cos(ryaw0) * dy0;
    const double j1 = std::clamp(std::atan2(by0, bx0 - kJoint1X), -1.5, 1.5);
    const std::array<double, 4> q_pre_gaze{j1, -1.02, 0.42, 1.15};
    const auto pre_gaze_t0 = std::chrono::steady_clock::now();
    // High-wrist gaze keeping held item in bottom rows while viewing bin interior at d >= 0.23 m:
    move_arm_and_gripper(q_pre_gaze, gripper_close_m_, 1.1);
    if (!wait_fresh_arm_pose_and_still(q_pre_gaze, 0.12, pre_gaze_t0, 2.0, 0.12)) {
      restore_sub();
      return bl;
    }
    const rclcpp::Time snap_after = now();
    uint64_t seq0 = 0;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      seq0 = latest_frame_seq_;
    }
    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr f;
    const auto timer = ros_timer();
    while (!timer.expired(2.5) && !abort_) {
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (latest_frame_seq_ > seq0 && latest_frame_ && rclcpp::Time(latest_frame_->header.stamp) > snap_after) {
          f = latest_frame_;
          break;
        }
      }
      sleep_ros(0.04);
    }
    restore_sub();
    if (!f || f->depth.data.empty() || f->camera_info.k[0] < 1.0 || f->base_to_camera.child_frame_id.empty()) {
      return bl;
    }
    double rx = 0, ry = 0, ryaw = 0;
    if (!lookup_map_pose_at(f->header.stamp, rx, ry, ryaw)) {return bl;}
    cv::Mat db(1, static_cast<int>(f->depth.data.size()), CV_8UC1, const_cast<unsigned char *>(f->depth.data.data()));
    const cv::Mat depth = cv::imdecode(db, cv::IMREAD_UNCHANGED);
    if (depth.empty() || depth.type() != CV_16UC1) {return bl;}

    const double fx = f->camera_info.k[0], fy = f->camera_info.k[4], ppx = f->camera_info.k[2], ppy = f->camera_info.k[5];
    const auto & q = f->base_to_camera.transform.rotation;
    const auto & t = f->base_to_camera.transform.translation;
    const double ww = q.w, xx = q.x, yy = q.y, zz = q.z;
    const double R[3][3] = {
      {1 - 2 * (yy * yy + zz * zz), 2 * (xx * yy - zz * ww), 2 * (xx * zz + yy * ww)},
      {2 * (xx * yy + zz * ww), 1 - 2 * (xx * xx + zz * zz), 2 * (yy * zz - xx * ww)},
      {2 * (xx * zz - yy * ww), 2 * (yy * zz + xx * ww), 1 - 2 * (xx * xx + yy * yy)}};
    const double dx = cx - rx, dy = cy - ry;
    const double bx = std::cos(ryaw) * dx + std::sin(ryaw) * dy, by = -std::sin(ryaw) * dx + std::cos(ryaw) * dy;
    const double byaw = bin->yaw - ryaw, ca = std::cos(byaw), sa = std::sin(byaw);
    const double ha = 0.5 * bin_box_depth_m_ - bin_check_wall_m_, hc = 0.5 * bin_box_length_m_ - bin_check_wall_m_;
    const double cr = std::cos(ryaw), sr = std::sin(ryaw);
    int visible_bin_surface_pts = 0;
    std::array<int, 9> cell_surface_pts{};
    for (int r = 0; r < depth.rows; r += 2) {
      const auto * row = depth.ptr<uint16_t>(r);
      for (int c = 0; c < depth.cols; c += 2) {
        const double d = row[c] * 0.001;
        // Ignore held item / jaws close to wrist camera (`d < 0.22 m`)
        if (d < 0.22 || d > 0.90) {continue;}
        const double X = (c - ppx) / fx * d, Y = (r - ppy) / fy * d, Z = d;
        const double px = R[0][0] * X + R[0][1] * Y + R[0][2] * Z + t.x;
        const double py = R[1][0] * X + R[1][1] * Y + R[1][2] * Z + t.y;
        const double pz = R[2][0] * X + R[2][1] * Y + R[2][2] * Z + t.z;
        const double ex = px - bx, ey = py - by;
        const double along = ca * ex + sa * ey;
        const double across = -sa * ex + ca * ey;
        if (std::abs(along) > ha || std::abs(across) > hc) {continue;}
        const int cell = bin_interior_cell_index(along, across, ha, hc);
        const double mx = rx + cr * px - sr * py;
        const double my = ry + sr * px + cr * py;
        if (pz >= -0.02 && pz <= bin_check_max_z_m_) {
          ++visible_bin_surface_pts;
          ++cell_surface_pts[cell];
          bl.surface_map_pts.push_back({mx, my, pz});
        }
        if (pz >= bin_check_min_z_m_ && pz <= bin_check_max_z_m_) {
          bl.map_pts.push_back({mx, my, pz});
        }
      }
    }
    uint16_t cell_mask = 0;
    int cell_cnt = 0;
    for (int ci = 0; ci < 9; ++ci) {
      if (cell_surface_pts[ci] >= 4) {
        cell_mask |= static_cast<uint16_t>(1u << ci);
        ++cell_cnt;
      }
    }
    bl.observed_cell_mask = cell_mask;
    bl.observed_cell_count = cell_cnt;
    if (visible_bin_surface_pts >= 36 && cell_cnt >= 5) {
      bl.valid = true;
    }
    return bl;
  }

  // VLA / mission bin place check without an image model: swing the look pose toward the bin, verify fresh 4-joint
  // arrival & stillness, require a capture timestamp strictly after release+settle (`min_capture_stamp`), lookup
  // `map->base_footprint` TF at that capture timestamp, and credit ONLY newly added 3D points falling inside spatial
  // bin cells that were genuinely observed before release (`pre_baseline->observed_cell_mask`).
  nlohmann::json measure_item_in_bin(
    int desired_tag,
    const rclcpp::Time & min_capture_stamp,
    const BinBaseline * pre_baseline)
  {
    bin_interior_baselines_.erase(desired_tag);
    nlohmann::json pc{{"in_bin", false}, {"measured", false}, {"source", "depth_bin_box"}, {"n_pts", 0}, {"new_pts", 0}};
    const auto bin = known_bin(desired_tag);
    double rx0 = 0, ry0 = 0, ryaw0 = 0;
    if (!bin || !map_pose(rx0, ry0, ryaw0)) {pc["error"] = "bin or robot pose unknown"; return pc;}
    const double cx = bin->x - bin_center_from_tag_m_ * std::cos(bin->yaw);
    const double cy = bin->y - bin_center_from_tag_m_ * std::sin(bin->yaw);
    const double dx0 = cx - rx0, dy0 = cy - ry0;
    const double bx0 = std::cos(ryaw0) * dx0 + std::sin(ryaw0) * dy0;
    const double by0 = -std::sin(ryaw0) * dx0 + std::cos(ryaw0) * dy0;
    const double j1 = std::clamp(std::atan2(by0, bx0 - kJoint1X), -1.5, 1.5);
    pc["look_joint1"] = j1;
    set_rgbd(true);
    const std::array<double, 4> q_post_look{j1, kLookPose[1], kLookPose[2], kLookPose[3]};
    const auto post_look_t0 = std::chrono::steady_clock::now();
    move_arm_and_gripper(q_post_look, gripper_open_m_, 1.5);
    if (!wait_fresh_arm_pose_and_still(q_post_look, 0.12, post_look_t0, 3.0, 0.15)) {
      pc["error"] = "post-release look pose fresh 4-joint arrival unconfirmed";
      return pc;
    }
    const rclcpp::Time arm_settled_stamp = now();
    const rclcpp::Time required_stamp = (min_capture_stamp.nanoseconds() > arm_settled_stamp.nanoseconds()) ?
      min_capture_stamp : arm_settled_stamp;
    uint64_t seq0 = 0;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      seq0 = latest_frame_seq_;
    }
    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr f;
    const auto timer = ros_timer();
    while (!timer.expired(5.0) && !abort_) {
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (latest_frame_seq_ > seq0 + 1 && latest_frame_ &&
          rclcpp::Time(latest_frame_->header.stamp) > required_stamp)
        {
          f = latest_frame_;
          break;
        }
      }
      sleep_ros(0.05);
    }
    if (!f || f->depth.data.empty() || f->camera_info.k[0] < 1.0 || f->base_to_camera.child_frame_id.empty()) {
      pc["error"] = "no post-release settled wrist frame with intrinsics and base->camera";
      return pc;
    }
    double rx = 0, ry = 0, ryaw = 0;
    if (!lookup_map_pose_at(f->header.stamp, rx, ry, ryaw)) {
      pc["error"] = "map->base_footprint TF unavailable at capture timestamp";
      return pc;
    }
    pc["robot_map_xyyaw"] = {rx, ry, ryaw};
    pc["frame"] = std::to_string(f->header.stamp.sec) + "." + std::to_string(f->header.stamp.nanosec) + "_vla_place";
    cv::Mat db(1, static_cast<int>(f->depth.data.size()), CV_8UC1, const_cast<unsigned char *>(f->depth.data.data()));
    const cv::Mat depth = cv::imdecode(db, cv::IMREAD_UNCHANGED);
    if (depth.empty() || depth.type() != CV_16UC1) {pc["error"] = "depth decode failed"; return pc;}
    const double fx = f->camera_info.k[0], fy = f->camera_info.k[4], ppx = f->camera_info.k[2], ppy = f->camera_info.k[5];
    const auto & q = f->base_to_camera.transform.rotation;
    const auto & t = f->base_to_camera.transform.translation;
    const double ww = q.w, xx = q.x, yy = q.y, zz = q.z;
    const double R[3][3] = {
      {1 - 2 * (yy * yy + zz * zz), 2 * (xx * yy - zz * ww), 2 * (xx * zz + yy * ww)},
      {2 * (xx * yy + zz * ww), 1 - 2 * (xx * xx + zz * zz), 2 * (yy * zz - xx * ww)},
      {2 * (xx * zz - yy * ww), 2 * (yy * zz + xx * ww), 1 - 2 * (xx * xx + yy * yy)}};
    const double dx = cx - rx, dy = cy - ry;
    const double bx = std::cos(ryaw) * dx + std::sin(ryaw) * dy, by = -std::sin(ryaw) * dx + std::cos(ryaw) * dy;
    // bin axes in base_footprint at capture timestamp
    const double byaw = bin->yaw - ryaw, ca = std::cos(byaw), sa = std::sin(byaw);
    const double ha = 0.5 * bin_box_depth_m_ - bin_check_wall_m_, hc = 0.5 * bin_box_length_m_ - bin_check_wall_m_;
    const double cr = std::cos(ryaw), sr = std::sin(ryaw);
    double sx_new = 0, sy_new = 0, zmax_new = -1.0;
    int n_total = 0, n_new = 0, n_unobserved_region = 0;
    const bool has_bl = (pre_baseline != nullptr && pre_baseline->valid && pre_baseline->observed_cell_count >= 5);
    for (int r = 0; r < depth.rows; r += 2) {
      const auto * row = depth.ptr<uint16_t>(r);
      for (int c = 0; c < depth.cols; c += 2) {
        const double d = row[c] * 0.001;
        if (d < 0.13 || d > 0.90) {continue;}
        const double X = (c - ppx) / fx * d, Y = (r - ppy) / fy * d, Z = d;
        const double px = R[0][0] * X + R[0][1] * Y + R[0][2] * Z + t.x;
        const double py = R[1][0] * X + R[1][1] * Y + R[1][2] * Z + t.y;
        const double pz = R[2][0] * X + R[2][1] * Y + R[2][2] * Z + t.z;
        if (pz < bin_check_min_z_m_ || pz > bin_check_max_z_m_) {continue;}
        const double ex = px - bx, ey = py - by;
        const double along = ca * ex + sa * ey;
        const double across = -sa * ex + ca * ey;
        if (std::abs(along) > ha || std::abs(across) > hc) {continue;}
        ++n_total;
        if (has_bl) {
          const int cell = bin_interior_cell_index(along, across, ha, hc);
          if ((pre_baseline->observed_cell_mask & static_cast<uint16_t>(1u << cell)) == 0) {
            ++n_unobserved_region;
            continue;
          }
          const double mx = rx + cr * px - sr * py;
          const double my = ry + sr * px + cr * py;
          bool matched_prior = false;
          for (const auto & bp : pre_baseline->map_pts) {
            const double ddx = mx - bp[0], ddy = my - bp[1], ddz = pz - bp[2];
            if (ddx * ddx + ddy * ddy + ddz * ddz <= 0.026 * 0.026) {
              matched_prior = true;
              break;
            }
          }
          if (!matched_prior) {
            // Anti-occlusion filter: after verifying the post-release point's 3x3 cell was pre-observed above,
            // require a pre-release surface return in `pre_baseline->surface_map_pts` (which spans all pre-observed
            // bin surface returns, including across cell boundaries) within 24 mm XY and >= 14 mm lower.
            bool local_spot_pre_visible = false;
            for (const auto & sp : pre_baseline->surface_map_pts) {
              const double sdx = mx - sp[0], sdy = my - sp[1];
              if (sdx * sdx + sdy * sdy <= 0.024 * 0.024 && pz >= sp[2] + 0.014) {
                local_spot_pre_visible = true;
                break;
              }
            }
            if (!local_spot_pre_visible) {
              ++n_unobserved_region;
              continue;
            }
            sx_new += px;
            sy_new += py;
            zmax_new = std::max(zmax_new, pz);
            ++n_new;
          }
        }
      }
    }
    pc["n_pts"] = n_total;
    pc["new_pts"] = n_new;
    pc["unobserved_region_pts"] = n_unobserved_region;
    pc["pre_observed_cells"] = has_bl ? pre_baseline->observed_cell_count : 0;
    pc["bin_center_base_m"] = {bx, by};
    if (!has_bl) {
      pc["error"] = "pre_drop_baseline_unavailable_unverified";
      return pc;
    }
    if (n_new >= bin_check_min_pts_) {
      pc["in_bin"] = true;
      pc["measured"] = true;
      pc["item_base_m"] = {sx_new / n_new, sy_new / n_new, zmax_new};
    } else {
      pc["error"] = "no_newly_added_item_points_in_pre_observed_bin_cells";
    }
    return pc;
  }

  // Placement decision from the raw place check (gpt_action: image in_bin + the item's 3D point in base_link) and the
  // registered bins. Logs every input in the VERIFY / UNVERIFIED detail as place_check={...} so a teammate can
  // recompute it from the bag (tools/run_recalc.py) without TF. true = verified.
  bool judge_place(int desired_tag, bool gpt_in_bin)
  {
    return judge_place(desired_tag, gpt_in_bin, gpt_place_check_, "gpt_action");
  }

  // `pc` = the raw place check: gpt_action's /gpt_action/result place_check, or measure_item_in_bin() for the VLA
  // (pure depth, no image model: its in-bin flag goes in as depth_in_bin, not gpt_in_bin)
  bool judge_place(int desired_tag, bool in_bin, const nlohmann::json & pc, const std::string & source)
  {
    const bool depth_src = source != "gpt_action";
    nlohmann::json in{{"desired_tag", desired_tag}, {depth_src ? "depth_in_bin" : "gpt_in_bin", in_bin},
      {"check_source", source},
      {"half_len_m", 0.5 * bin_box_length_m_}, {"half_depth_m", 0.5 * bin_box_depth_m_},
      {"margin_m", place_inside_margin_m_}, {"center_from_tag_m", bin_center_from_tag_m_}};
    nlohmann::json bins = nlohmann::json::object();
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      if (const auto b = known_bin(tid)) {bins[std::to_string(tid)] = {b->x, b->y, b->yaw, b->n};}
    }
    in["bins_tag_xyyaw_n"] = bins;
    double rx = 0, ry = 0, ryaw = 0;
    bool have_pose = false;
    if (pc.contains("robot_map_xyyaw") && pc["robot_map_xyyaw"].is_array() && pc["robot_map_xyyaw"].size() >= 3) {
      rx = pc["robot_map_xyyaw"][0];
      ry = pc["robot_map_xyyaw"][1];
      ryaw = pc["robot_map_xyyaw"][2];
      have_pose = true;
    } else {
      have_pose = map_pose(rx, ry, ryaw);
    }
    const bool measured = have_pose && pc.value("measured", false) && pc.contains("item_base_m") &&
      pc["item_base_m"].is_array() && pc["item_base_m"].size() >= 2;
    in["robot_map_xyyaw"] = {rx, ry, ryaw};
    in["item_base_m"] = measured ? pc["item_base_m"] : nlohmann::json(nullptr);
    in[depth_src ? "depth_frame" : "gpt_frame"] = pc.value("frame", "");
    if (depth_src) {in["depth_n_pts"] = pc.value("n_pts", 0);}
    const auto out = place_decision(in);
    const std::string detail = "bin tag " + std::to_string(desired_tag) + ": " + out.value("why", "") +
      " | place_check=" + nlohmann::json{{"in", in}, {"out", out}}.dump();
    if (out.value("verified", false)) {
      emit_event("VERIFY", "camera_confirmed in " + detail, out.value("error_mm", -1.0));
      return true;
    }
    emit_event("UNVERIFIED", "placed, not confirmed in " + detail, out.value("error_mm", -1.0));
    return false;
  }

  // Placed but the image says "not in the bin": look where the place check saw the item (still standing at the bin)
  // and register it again as a pick candidate, so the pick loop picks it up instead of exploring elsewhere
  // (PET standing 7 cm in front of bin 31; the explore viewpoints never looked there).
  void recheck_floor_after_place(const std::string & tag_label)
  {
    const auto & pc = gpt_place_check_;
    if (!pc.contains("item_base_m") || !pc["item_base_m"].is_array() || pc["item_base_m"].size() < 2 ||
      !pc.contains("robot_map_xyyaw") || !pc["robot_map_xyyaw"].is_array() || pc["robot_map_xyyaw"].size() < 3)
    {
      emit_event("SEARCH", tag_label + ": item not in the bin, but no 3D item point -> not re-registered");
      return;
    }
    const double bx = pc["item_base_m"][0], by = pc["item_base_m"][1];
    const double rx = pc["robot_map_xyyaw"][0], ry = pc["robot_map_xyyaw"][1], ryaw = pc["robot_map_xyyaw"][2];
    factrio_interfaces::msg::TrashTarget q;
    q.id = -1;
    q.position.x = rx + std::cos(ryaw) * bx - std::sin(ryaw) * by;
    q.position.y = ry + std::sin(ryaw) * bx + std::cos(ryaw) * by;
    char buf[220];
    if (bin_at(q.position.x, q.position.y) >= 0) {
      std::snprintf(buf, sizeof(buf), "%s: item seen at (%.0f, %.0f) mm, on the bin box -> not re-registered",
        tag_label.c_str(), q.position.x * 1000, q.position.y * 1000);
      emit_event("SEARCH", buf);
      return;
    }
    double r_t = 0.0, j1_t = 0.0;
    if (!target_from_joint1(q.position, r_t, j1_t)) {j1_t = 0.0;}
    std::array<double, 4> obs = kLookPose;
    obs[0] = std::clamp(j1_t, -2.9, 2.9);
    if (!dry_run_) {
      trajectory_msgs::msg::JointTrajectory g;
      g.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gp;
      gp.positions = {gripper_open_m_};
      gp.time_from_start = rclcpp::Duration::from_seconds(0.8);
      g.points.push_back(gp);
      gripper_pub_->publish(g);
    }
    if (!move_arm_wait(obs)) {
      emit_event("SEARCH", tag_label + ": floor re-check look pose not confirmed; capturing anyway");
    }
    wait_arm_still(2.0, 0.14, 0.0020);
    sleep_ros(search_settle_s_);
    const auto res = search_capture(tag_label + "_floor_recheck", &q);
    if (res && res->query_target_id >= 0) {
      mark_target(res->query_target_id, "candidate");
      std::snprintf(buf, sizeof(buf), "%s: item not in the bin, found on the floor at (%.0f, %.0f) mm -> target #%d "
        "candidate again", tag_label.c_str(), q.position.x * 1000, q.position.y * 1000, res->query_target_id);
    } else {
      std::snprintf(buf, sizeof(buf), "%s: item not in the bin, nothing detected at (%.0f, %.0f) mm -> not "
        "re-registered", tag_label.c_str(), q.position.x * 1000, q.position.y * 1000);
    }
    emit_event("SEARCH", buf);
  }

  // pure decision (no ROS): same inputs -> same output; tools/run_recalc.py mirrors it
  static nlohmann::json place_decision(const nlohmann::json & in)
  {
    nlohmann::json out{{"verified", false}, {"error_mm", -1.0}};
    const int desired = in.value("desired_tag", -1);
    const auto & bins = in["bins_tag_xyyaw_n"];
    const std::string key = std::to_string(desired);
    if (in.contains("depth_in_bin")) {
      if (!in.value("depth_in_bin", false)) {out["why"] = "depth check: no item points inside the bin box"; return out;}
    } else if (!in.value("gpt_in_bin", false)) {
      out["why"] = "image check: not in the bin";
      return out;
    }
    if (!bins.contains(key)) {out["why"] = "desired bin not registered"; return out;}
    if (!in.contains("item_base_m") || !in["item_base_m"].is_array()) {
      out["why"] = "no 3D point of the item (image check alone)";
      return out;
    }
    const auto & r = in["robot_map_xyyaw"];
    const double rx = r[0], ry = r[1], ryaw = r[2];
    const double bx = in["item_base_m"][0], by = in["item_base_m"][1];
    const double ix = rx + std::cos(ryaw) * bx - std::sin(ryaw) * by;
    const double iy = ry + std::sin(ryaw) * bx + std::cos(ryaw) * by;
    out["item_map_m"] = {ix, iy};
    const double cft = in.value("center_from_tag_m", 0.0965);
    int nearest = -1;
    double nearest_d = 1e9;
    double along = 0, across = 0, err = 0;
    for (const auto & [tid, b] : bins.items()) {
      const double yaw = b[2];
      const double cx = static_cast<double>(b[0]) - cft * std::cos(yaw), cy = static_cast<double>(b[1]) - cft * std::sin(yaw);
      const double d = std::hypot(ix - cx, iy - cy);
      if (d < nearest_d) {nearest_d = d; nearest = std::stoi(tid);}
      if (tid == key) {
        along = (ix - cx) * std::cos(yaw) + (iy - cy) * std::sin(yaw);
        across = -(ix - cx) * std::sin(yaw) + (iy - cy) * std::cos(yaw);
        err = d;
        out["bin_center_map_m"] = {cx, cy};
      }
    }
    out["error_mm"] = err * 1000.0;
    out["along_mm"] = along * 1000.0;
    out["across_mm"] = across * 1000.0;
    out["nearest_tag"] = nearest;
    const double m = in.value("margin_m", 0.02);
    const bool inside = std::abs(along) <= in.value("half_depth_m", 0.098) + m &&
      std::abs(across) <= in.value("half_len_m", 0.123) + m;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "item %.0f mm from the bin centre (along %+.0f, across %+.0f mm), %s",
      err * 1000, along * 1000, across * 1000, inside ? "inside the box" : "OUTSIDE the box");
    out["why"] = buf;
    out["verified"] = inside;   // nearest_tag: log only (inside the target box already means nearest, bins ~0.49 m apart)
    return out;
  }

  bool deliver_item(const std::string & latched_class, const std::string & vla_prompt, int dock_retry = 0)
  {
    pocket_geometry_refused_ = false;
    deliver_reached_bin_slot_ = false;
    if (!enable_drop_leg_) {return true;}
    // high carry: the front Pi camera sees the bins. The pick loop already folded it (during the image grasp check);
    // under the item's weight the joints sit > 0.025 rad off the command, so stow_arm_home would send the same pose
    // again (2.2 s)
    if (max_abs_diff(arm_q(), kCarryPose) > 0.06) {stow_arm_home(true);}
    refine_bin_slots_from_scan();
    std::string gpt_wc;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      gpt_wc = latest_gpt_width_class_;
    }
    const std::string cls_hint = latched_class.empty() ? vla_prompt : latched_class;
    const int desired_tag = target_tag_for_class(cls_hint, gpt_wc);
    last_deliver_tag_ = desired_tag;
    // Single exit guarantee: if anything leaves the robot inside a pocket on return, back out to verified p_turn_odom
    // (or halt & abort Nav2 if exit fails) so home/next-leg Nav2 is NEVER invoked inside the pocket!
    struct PocketScopeExit
    {
      MissionNode * self;
      int desired;
      ~PocketScopeExit()
      {
        if (self->pocket_ctx_.state != PocketState::OUTSIDE) {
          self->stop_base();
          if (self->abort_) {
            self->publish_hold();
            return;
          }
          self->stow_arm_home(self->carrying_);
          if (!self->pocket_exit_retry(0.0, 0.0, 0.0, "bin_pocket_" + std::to_string(desired))) {
            self->abort_ = true;
            self->publish_hold();
            self->emit_event("HOLD_STOP", "pocket exit not verified -> blocking Nav2 for safety");
          }
        }
      }
    } pocket_guard{this, desired_tag};

    // bins stand at unknown places: drive in front of the tag the Pi camera put on the map
    const auto bin = find_bin(desired_tag);
    if (abort_ || dropped_) {return false;}
    if (!bin) {
      emit_event("FAIL", "bin tag " + std::to_string(desired_tag) + " for '" + cls_hint + "' not found | bins: " +
        bins_text());
      return false;
    }
    const std::vector<double> nav_pose{bin->x - bin_nav_standoff_m_ * std::cos(bin->yaw),
      bin->y - bin_nav_standoff_m_ * std::sin(bin->yaw), bin->yaw};
    char buf[200];
    std::snprintf(buf, sizeof(buf), "bin tag %d at (%.0f, %.0f) mm (n=%d) -> goal (%.0f, %.0f) mm %.0f deg",
      desired_tag, bin->x * 1000, bin->y * 1000, bin->n, nav_pose[0] * 1000, nav_pose[1] * 1000,
      bin->yaw * 180.0 / M_PI);
    emit_event("NAV", buf);
    const int target_slot = slot_of(bin->x, bin->y);
    const bool pocket = is_pocket_slot(target_slot);
    deliver_blocker_id_ = -1;
    if (const int blocker = way_to_bin_shut(*bin, pocket); blocker >= 0) {
      deliver_blocker_id_ = blocker;
      return false;
    }
    // If find_bin left us inside a DIFFERENT pocket slot (shouldn't happen, defensive), exit it first.
    if (pocket_ctx_.state != PocketState::OUTSIDE && pocket_ctx_.slot != target_slot) {
      if (!pocket_exit(0.0, 0.0, 0.0, "bin_pocket_switch")) {return false;}
    }
    const std::string tag_label = "bin_tag_" + std::to_string(desired_tag);
    bool at_bin = false;
    if (pocket) {
      // Reuse the active PocketContext from find_bin() without re-calling Nav2 inside the pocket!
      if (pocket_ctx_.state == PocketState::AT_TURN && pocket_ctx_.slot == target_slot) {
        at_bin = true;
      } else {
        at_bin = pocket_enter(bin->x, bin->y, bin->yaw, "bin_pocket_" + std::to_string(desired_tag), target_slot);
      }
    } else {
      // already there after reading this slot head-on (find_bin): no second approach
      at_bin = at_tag_pose(bin->x, bin->y, bin->yaw, bin_nav_standoff_m_) ||
        bin_stop_approach(bin->x, bin->y, bin->yaw, tag_label);
    }
    for (int r = 1; !pocket && !at_bin && r <= bin_nav_retries_ && !abort_ && !dropped_; ++r) {
      emit_event("NAV", "bin_tag_" + std::to_string(desired_tag) + ": retry " + std::to_string(r) + "/" +
        std::to_string(bin_nav_retries_) + " (still holding the item)");
      at_bin = bin_stop_approach(bin->x, bin->y, bin->yaw, tag_label + "_r" + std::to_string(r));
    }
    const bool stop_arrived = at_bin;
    if (!at_bin || dropped_) {
      return false;
    }
    // Only mark slot arrival once physically stopped at the bin dock.
    deliver_reached_bin_slot_ = stop_arrived;
    // A one-time survey may infer the final slot from the other two tags. Never confirm it with a second tag read.
    std::optional<std::array<double, 2>> bin_place_xy;
    // whichever camera read the tag: with bin_tag_camera "pi" this whole check (LiDAR U-box, reach, trim) was skipped and
    // the can was released from a far-read pose 65 mm off, outside the bin
    if (place_backend_ == "gpt_action") {
      // Use local LiDAR geometry at the dock, but do not read the AprilTag again after the one-time survey.
      stop_base();
      refine_bin_slots_from_scan();
      emit_event("LOC3D", tag_label + ": local LiDAR dock check (AprilTag pose remains from the one-time survey)");
      BinPose park = *bin;
      if (const auto near = read_bin(desired_tag)) {
        char nbuf[200];
        std::snprintf(nbuf, sizeof(nbuf), "%s: close read -> bin (%.0f, %.0f) mm, %.0f mm from initial slot pose",
          tag_label.c_str(), near->x * 1000, near->y * 1000, std::hypot(near->x - bin->x, near->y - bin->y) * 1000);
        emit_event("LOC3D", nbuf);
        park = *near;
      } else if (const auto kb = known_bin(desired_tag)) {
        if (std::hypot(kb->x - bin->x, kb->y - bin->y) > 0.010) {
          char ubuf[200];
          std::snprintf(ubuf, sizeof(ubuf), "%s: refined bin pose -> (%.0f, %.0f) mm (%.0f mm from pre-approach pose)",
            tag_label.c_str(), kb->x * 1000, kb->y * 1000, std::hypot(kb->x - bin->x, kb->y - bin->y) * 1000);
          emit_event("LOC3D", ubuf);
        }
        park = *kb;
      }
      DockUBoxFix dock_fix = localize_bin_ubox_in_base(desired_tag, target_slot, park.x, park.y, park.yaw);
      if (dock_fix.valid) {
        set_bin_dock_ubox_pose(desired_tag, dock_fix.back_mx, dock_fix.back_my, dock_fix.myaw);
        park.x = dock_fix.back_mx;
        park.y = dock_fix.back_my;
        park.yaw = dock_fix.myaw;
        std::ostringstream dss;
        dss << tag_label << ": dock local U-box locked in base_link ("
            << std::lround(dock_fix.bx_center * 1000) << ", " << std::showpos << std::lround(dock_fix.by_center * 1000)
            << std::noshowpos << ") mm (w=" << std::lround(dock_fix.width_m * 1000) << " mm, pts="
            << dock_fix.n_lo << "/" << dock_fix.n_hi << ", tag=" << dock_fix.tag_src
            << ") | dock_fix=" << dock_fix.raw.dump();
        emit_event("LOC3D", dss.str());
      } else {
        const std::string df_status = dock_fix.raw.value("status", "unavailable");
        emit_event("LOC3D", tag_label + ": dock U-box gate held (" + df_status + ") | dock_fix=" + dock_fix.raw.dump());
        if (df_status == "contradicted_other_tag" || df_status == "ambiguous_multiple_ubox") {
          forget_bin(desired_tag, "dock_ubox_" + df_status);
          deliver_reached_bin_slot_ = false;
          emit_event("FAIL", tag_label + ": dock U-box rejected (" + df_status + ") -> blocking unsafe drop");
          return false;
        }
      }
      // Inside a pocket bay (0-turn side-arm or already in RAG reach) OR at ANY non-pocket bin dock where joint1 is
      // already within [0.240, 0.332] m of the bin centre (any front / diagonal / side angle within +-105 deg), place
      // directly with joint1 turret compensation — NEVER trigger a lateral crabbing spin right in front of the bin!
      const double c = std::cos(park.yaw), s = std::sin(park.yaw);
      bool skip_deep_park = (pocket && pocket_ctx_.side_place);
      bool straight_fwd_trim_only = false;
      double straight_fwd_min_m = 0.0;
      double straight_fwd_m = 0.0;
      double rx0 = 0.0, ry0 = 0.0, ryaw0 = 0.0;
      bool base_moved_after_fix = false;
      // If shallow pocket mouth dock landed slightly short of the newly localized U-box centre (e.g. r_j1 = 340..415 mm),
      // creep strictly straight forward <= 85 mm along current dock heading when LiDAR footprint clearance stays >= 18 mm.
      // (not on the fixed south dock: it faces along the bay, a forward creep does not shorten the sideways reach)
      if (pocket && pocket_ctx_.side_place && !pocket_ctx_.fixed && dock_fix.valid && map_pose(rx0, ry0, ryaw0)) {
        const double bx_try = dock_fix.bx_center - 0.018 * dock_fix.u_hat_x;
        const double by_try = dock_fix.by_center - 0.018 * dock_fix.u_hat_y;
        const double r_j1_try = std::hypot(bx_try - arm_joint1_x_m_, by_try);
        if (r_j1_try > 0.334 && r_j1_try <= 0.425 && bx_try > 0.16 && std::abs(by_try) < 0.28) {
          const double disc = 0.330 * 0.330 - by_try * by_try;
          if (disc > 0.01) {
            const double trim_m = std::clamp((bx_try - arm_joint1_x_m_) - std::sqrt(disc), 0.015, 0.085);
            const auto pts_trim = scan_points_base();
            double min_cl = 1e9;
            for (const auto & q : pts_trim) {
              // raw /scan hits the robot's own body ~55 mm behind the LiDAR (base_link (-0.09, 0)): a point inside the
              // standing footprint is not an obstacle (it would already be touching). Counting it made the clearance
              // exactly 0 on all 4 docks, while the bin lip ahead left 24..35 mm for the trim
              if (q[0] >= footprint_[0] && q[0] <= footprint_[1] && q[1] >= footprint_[2] && q[1] <= footprint_[3]) {
                continue;
              }
              // Distance to the entire translated footprint sweep, including the departure pose.
              const double ddx = std::max({footprint_[0] - q[0], 0.0, q[0] - (footprint_[1] + trim_m)});
              const double ddy = std::max({footprint_[2] - q[1], 0.0, q[1] - footprint_[3]});
              min_cl = std::min(min_cl, std::hypot(ddx, ddy));
            }
            // the bin's own box from the LiDAR U-box just locked (its 25 mm front lip is below the LiDAR), not the
            // costmap: bin_layer still draws the box at the tag pose 4..6 cm off, which refused the trim with 28 mm of
            // real LiDAR clearance. Swept footprint vs the 196 x U-box-width box, base_link.
            const double bux = dock_fix.u_hat_x, buy = dock_fix.u_hat_y;
            const double bhd = 0.5 * bin_box_depth_m_, bhw = 0.5 * std::max(0.20, dock_fix.width_m);
            auto box_dist = [&](double qx, double qy) {
                const double du = (qx - dock_fix.bx_center) * bux + (qy - dock_fix.by_center) * buy;
                const double dv = -(qx - dock_fix.bx_center) * buy + (qy - dock_fix.by_center) * bux;
                return std::hypot(std::max(std::abs(du) - bhd, 0.0), std::max(std::abs(dv) - bhw, 0.0));
              };
            double box_cl = 1e9;
            const double sx0 = footprint_[0], sx1 = footprint_[1] + trim_m, sy0 = footprint_[2], sy1 = footprint_[3];
            for (int i = 0; i <= 40; ++i) {
              const double f = i / 40.0, xs = sx0 + f * (sx1 - sx0), ys = sy0 + f * (sy1 - sy0);
              box_cl = std::min({box_cl, box_dist(xs, sy0), box_dist(xs, sy1), box_dist(sx0, ys), box_dist(sx1, ys)});
            }
            for (double cu : {-bhd, bhd}) {   // a box corner inside the swept footprint
              for (double cv : {-bhw, bhw}) {
                const double kx = dock_fix.bx_center + cu * bux - cv * buy, ky = dock_fix.by_center + cu * buy + cv * bux;
                if (kx >= sx0 && kx <= sx1 && ky >= sy0 && ky <= sy1) {box_cl = 0.0;}
              }
            }
            min_cl = std::min(min_cl, box_cl);
            double tox = 0.0, toy = 0.0, tyoff = 0.0;
            if (!pts_trim.empty() && min_cl >= 0.018 &&
              map_to_odom(rx0 + trim_m * std::cos(ryaw0), ry0 + trim_m * std::sin(ryaw0), tox, toy, tyoff))
            {
              // Invalidate pre-motion base_link fix BEFORE moving, and preserve `pocket_ctx_.turn_ox/turn_oy` untouched!
              dock_fix = DockUBoxFix{};
              base_moved_after_fix = true;
              ApproachPoint::Goal tgoal;
              tgoal.target.header.frame_id = "odom";
              tgoal.target.header.stamp = now();
              tgoal.target.point.x = tox;
              tgoal.target.point.y = toy;
              tgoal.standoff_m = 0.0;
              tgoal.camera_offset_m = 0.0;
              tgoal.reverse_max_m = 0.0;
              tgoal.align_final_yaw = false;
              tgoal.final_yaw = ryaw0 + tyoff;
              std::string tout;
              const bool tok = call_approach(tgoal, tag_label + "_mouth_trim", tout);
              stop_base();
              char tbuf[220];
              std::snprintf(tbuf, sizeof(tbuf),
                "%s: pocket mouth straight trim +%.0f mm for U-box reach (r_j1 was %.0f mm, clearance %.0f mm, %s)",
                tag_label.c_str(), trim_m * 1000, r_j1_try * 1000, min_cl * 1000, tok ? "ok" : tout.c_str());
              emit_event("NAV", tbuf);
              if (abort_ || dropped_) {return false;}
            } else {
              char rbuf2[220];
              std::snprintf(rbuf2, sizeof(rbuf2), "%s: pocket reach trim +%.0f mm refused (scan points=%zu, swept "
                "clearance %.0f mm incl. U-box bin box %.0f mm; >= 18 mm and TF required)", tag_label.c_str(),
                trim_m * 1000, pts_trim.size(), min_cl * 1000, box_cl * 1000);
              emit_event("NAV", rbuf2);
            }
          }
        }
      }
      if (!skip_deep_park && map_pose(rx0, ry0, ryaw0)) {
        const double bx0 = dock_fix.valid ? dock_fix.bx_center :
          (std::cos(ryaw0) * (park.x - bin_center_from_tag_m_ * c - rx0) +
           std::sin(ryaw0) * (park.y - bin_center_from_tag_m_ * s - ry0));
        const double by0 = dock_fix.valid ? dock_fix.by_center :
          (-std::sin(ryaw0) * (park.x - bin_center_from_tag_m_ * c - rx0) +
            std::cos(ryaw0) * (park.y - bin_center_from_tag_m_ * s - ry0));
        const double r_j1_0 = std::hypot(bx0 - arm_joint1_x_m_, by0);
        const double yaw_j1_0 = std::atan2(by0, bx0 - arm_joint1_x_m_);
        if (pocket && bx0 >= 0.195 && bx0 <= 0.268 && std::abs(by0) <= 0.085) {
          skip_deep_park = true;
          char sbuf[180];
          std::snprintf(sbuf, sizeof(sbuf),
            "%s: bin centre already in arm reach at turn point (bx=%.0f, by=%+.0f mm) -> no deep park needed",
            tag_label.c_str(), bx0 * 1000, by0 * 1000);
          emit_event("LOC3D", sbuf);
        } else if (!pocket && r_j1_0 >= 0.240 && r_j1_0 <= 0.332 && std::abs(yaw_j1_0) <= 1.85) {
          skip_deep_park = true;
          char sbuf[220];
          std::snprintf(sbuf, sizeof(sbuf),
            "%s: bin centre already in 360-deg RAG reach (chassis %+.0f deg, joint1 %+.0f deg, r_j1=%.0f mm) -> direct place",
            tag_label.c_str(), ryaw0 * 180.0 / M_PI, yaw_j1_0 * 180.0 / M_PI, r_j1_0 * 1000);
          emit_event("LOC3D", sbuf);
        } else if (!pocket && bx0 > 0.20 && r_j1_0 > 0.332 && r_j1_0 <= 0.620 && std::abs(by0) <= 0.26) {
          // 0.470 / 0.20 / 0.16 -> 0.620 / 0.26 / 0.30: just outside the old window
          // the full park below turned ~55 deg in place, drove 22 cm diagonally and turned back right in front of the
          // can bin, and a wheel hit it. Straight creep keeps the heading; joint1 takes the lateral offset.
          // Slightly short of reach (~34-46 cm from joint1) with a lateral offset (e.g. close-read shifted bin y by 6-9 cm):
          // creep STRICTLY straight forward along current heading `ryaw0` (0 deg chassis spin!) and let `joint1` aim at `by0`!
          const double disc = 0.295 * 0.295 - by0 * by0;
          if (disc > 0.01) {
            straight_fwd_m = std::clamp((bx0 - arm_joint1_x_m_) - std::sqrt(disc), 0.02, 0.30);
            // shortest creep that still leaves the bin centre inside the place clamp (r_j1 <= 0.338 m): tried when
            // the full creep's drive line touches the bin (skipped, PET dropped 3 cm short)
            const double disc_far = 0.335 * 0.335 - by0 * by0;
            straight_fwd_min_m = disc_far > 0.0 ?
              std::clamp((bx0 - arm_joint1_x_m_) - std::sqrt(disc_far), 0.02, straight_fwd_m) : straight_fwd_m;
            straight_fwd_trim_only = true;
          }
        }
      }
      if (straight_fwd_trim_only && !skip_deep_park && !pocket && straight_fwd_min_m < straight_fwd_m) {
        double rxs, rys, ryaws;
        if (map_pose(rxs, rys, ryaws)) {
          for (double fwd = straight_fwd_m; fwd >= straight_fwd_min_m - 1e-6; fwd -= 0.01) {
            if (straight_path_clear(rxs, rys, rxs + fwd * std::cos(ryaws), rys + fwd * std::sin(ryaws), sweep_pad_m_)) {
              if (fwd < straight_fwd_m - 1e-6) {
                char cbuf[200];
                std::snprintf(cbuf, sizeof(cbuf), "%s: straight creep shortened %.0f -> %.0f mm (drive line clear, bin "
                  "centre still in place reach)", tag_label.c_str(), straight_fwd_m * 1000, fwd * 1000);
                emit_event("NAV", cbuf);
              }
              straight_fwd_m = fwd;
              break;
            }
          }
        }
      }
      double ox, oy, yaw_off;
      const double target_dist = pocket ? std::max(bin_place_dist_m_, bin_center_from_tag_m_ + 0.248) : bin_place_dist_m_;
      const double goal_mx = straight_fwd_trim_only ? (rx0 + straight_fwd_m * std::cos(ryaw0)) : (park.x - target_dist * c);
      const double goal_my = straight_fwd_trim_only ? (ry0 + straight_fwd_m * std::sin(ryaw0)) : (park.y - target_dist * s);
      const double goal_myaw = straight_fwd_trim_only ? ryaw0 : park.yaw;
      // the approach controller turns in place onto the park point and onto the final yaw without a costmap check:
      // in front of a bin both sweeps and the drive line (including straight_fwd_trim_only!) must be clear, else stay
      // and place from here
      if (!skip_deep_park && !pocket) {
        const bool have_p0 = map_pose(rx0, ry0, ryaw0);
        const bool line_ok = have_p0 && straight_path_clear(rx0, ry0, goal_mx, goal_my, sweep_pad_m_);
        const bool turns_ok = straight_fwd_trim_only ||
          (have_p0 && short_leg_turns_clear(rx0, ry0, ryaw0, {goal_mx, goal_my, goal_myaw}));
        if (!line_ok || !turns_ok) {
          skip_deep_park = true;
          emit_event("NAV", tag_label + ": park move skipped (turn sweep / drive line next to the bin not clear) -> "
            "placing from here");
        }
      }
      if (!skip_deep_park && map_to_odom(goal_mx, goal_my, ox, oy, yaw_off)) {
        double final_oyaw = goal_myaw + yaw_off;
        if (pocket && pocket_ctx_.state != PocketState::OUTSIDE) {
          // Inside a one-sided pocket bay, keep the base strictly along the verified entry turn axis (|b| <= 15 mm,
          // well within pocket_exit's 45 mm envelope, and zero base yaw twist against the divider); any remaining
          // lateral tag offset is compensated below with the arm's joint1 via place_base_xy.
          const double ex = std::cos(pocket_ctx_.yaw_place_odom), ey = std::sin(pocket_ctx_.yaw_place_odom);
          const double a_park = std::clamp(
            (ox - pocket_ctx_.turn_ox) * ex + (oy - pocket_ctx_.turn_oy) * ey, 0.0, 0.12);
          const double b_park = std::clamp(
            -(ox - pocket_ctx_.turn_ox) * ey + (oy - pocket_ctx_.turn_oy) * ex, -0.015, 0.015);
          ox = pocket_ctx_.turn_ox + a_park * ex - b_park * ey;
          oy = pocket_ctx_.turn_oy + a_park * ey + b_park * ex;
          final_oyaw = pocket_ctx_.yaw_place_odom;
        }
        ApproachPoint::Goal goal;
        goal.target.header.frame_id = "odom";
        goal.target.header.stamp = now();
        goal.target.point.x = ox;
        goal.target.point.y = oy;
        goal.standoff_m = 0.0;
        goal.camera_offset_m = 0.0;
        goal.reverse_max_m = 0.0;
        goal.align_final_yaw = true;
        goal.final_yaw = final_oyaw;
        dock_fix = DockUBoxFix{};
        base_moved_after_fix = true;
        std::string outcome;
        const bool ok = call_approach(goal, tag_label + "_park", outcome);
        stop_base();
        emit_event("NAV", tag_label + ": parked at " + std::to_string(target_dist).substr(0, 4) +
          " m from the map tag pose (" + (ok ? "ok" : "not ok") + ", " + outcome + ")");
        if (abort_ || dropped_) {return false;}
      }
      if (base_moved_after_fix) {
        // Wait briefly after stopping so `/scan` and Pi-camera frames reflect the post-motion stationary pose!
        sleep_ros(0.22);
        const DockUBoxFix post_park_fix = localize_bin_ubox_in_base(desired_tag, target_slot, park.x, park.y, park.yaw);
        if (post_park_fix.valid) {
          dock_fix = post_park_fix;
          set_bin_dock_ubox_pose(desired_tag, dock_fix.back_mx, dock_fix.back_my, dock_fix.myaw);
          park.x = dock_fix.back_mx;
          park.y = dock_fix.back_my;
          park.yaw = dock_fix.myaw;
        } else {
          const std::string pf_status = post_park_fix.raw.value("status", "unavailable");
          if (pf_status == "contradicted_other_tag" || pf_status == "ambiguous_multiple_ubox") {
            forget_bin(desired_tag, "post_park_ubox_" + pf_status);
            deliver_reached_bin_slot_ = false;
            emit_event("FAIL", tag_label + ": post-park U-box rejected (" + pf_status + ") -> blocking unsafe drop");
            return false;
          }
        }
      }
      double rx = 0.0, ry = 0.0, ryaw = 0.0;
      const bool have_final_map = map_pose(rx, ry, ryaw);
      if (dock_fix.valid || have_final_map) {
        double bx_center = 0.0, by_center = 0.0;
        if (dock_fix.valid) {
          // Direct base_link U-box midpoint: zero lateral wall bias (dead-centre between the two 160 mm side walls!),
          // and 18 mm toward the front opening for diagonal pocket-mouth drops.
          const double open_shift = (pocket && pocket_ctx_.side_place) ? 0.018 : 0.0;
          bx_center = dock_fix.bx_center - open_shift * dock_fix.u_hat_x;
          by_center = dock_fix.by_center - open_shift * dock_fix.u_hat_y;
        } else {
          const double side_p = pocket_open_side_ >= 0 ? 1.0 : -1.0;
          const double lxp = -s * side_p, lyp = c * side_p;
          const double cx_map = (pocket && pocket_ctx_.side_place) ?
            (park.x - (bin_center_from_tag_m_ + 0.022) * c + 0.004 * lxp) :
            (park.x - bin_center_from_tag_m_ * c);
          const double cy_map = (pocket && pocket_ctx_.side_place) ?
            (park.y - (bin_center_from_tag_m_ + 0.022) * s + 0.004 * lyp) :
            (park.y - bin_center_from_tag_m_ * s);
          const double dmx = cx_map - rx, dmy = cy_map - ry;
          const double cr = std::cos(ryaw), sr = std::sin(ryaw);
          bx_center = cr * dmx + sr * dmy;
          by_center = -sr * dmx + cr * dmy;
        }
        const double rx_j1 = bx_center - arm_joint1_x_m_, ry_j1 = by_center;
        const double r_j1 = std::hypot(rx_j1, ry_j1);
        const double yaw_j1 = std::atan2(ry_j1, rx_j1);
        // A pocket drop must reach the observed target itself. Silently clamping the radius can move the
        // release point onto the bin wall (388 -> 338 mm). Keep holding so the
        // delivery failure path can safely recover instead of opening at an unverified point.
        // up to pocket_reach_tol_m past 0.338 the release is clamped to 0.338 on the same bearing: <= 25 mm short of the
        // U-box centre keeps a 66 mm can inside the 196 x 246 mm box (357 mm refused; the 388 ->
        // 338 mm wall hit was 50 mm short)
        if (pocket && pocket_ctx_.side_place &&
          (r_j1 < 0.260 || r_j1 > 0.338 + pocket_reach_tol_m_ || std::abs(yaw_j1) > 2.10))
        {
          char rbuf[240];
          std::snprintf(rbuf, sizeof(rbuf),
            "%s: observed pocket place target outside arm range (r_j1=%.0f mm, yaw=%+.0f deg) -> "
            "no release; reposition or recover", tag_label.c_str(), r_j1 * 1000.0, yaw_j1 * 180.0 / M_PI);
          emit_event("FAIL", rbuf);
          // the bin pose itself was measured (U-box) and stays: only the reach failed, do not forget the bin
          pocket_geometry_refused_ = true;
          // the fixed south dock re-enters to the same stop: no re-dock there
          if (!pocket_ctx_.fixed && dock_retry < pocket_redock_max_ && dock_fix.valid && !abort_ && !dropped_) {
            emit_event("NAV", tag_label + ": measured target out of reach -> re-dock " + std::to_string(dock_retry + 1) +
              "/" + std::to_string(pocket_redock_max_) + " using refreshed bin pose; keep holding");
            stow_arm_home(true);
            if (pocket_exit_retry(0.0, 0.0, 0.0, tag_label + "_reach_retry")) {
              return deliver_item(latched_class, vla_prompt, dock_retry + 1);
            }
            abort_ = true;
            publish_hold();
            emit_event("HOLD_STOP", tag_label + ": re-dock exit failed -> hold carried item");
          }
          return false;
        }
        if ((pocket && pocket_ctx_.side_place) || std::abs(yaw_j1) > 0.08) {
          if (r_j1 >= 0.22 && r_j1 <= 0.42 && std::abs(yaw_j1) <= 2.10) {
            const double r_clamped = std::clamp(r_j1, 0.260, 0.338);
            bin_place_xy = std::array<double, 2>{
              arm_joint1_x_m_ + r_clamped * std::cos(yaw_j1),
              r_clamped * std::sin(yaw_j1)};
            char pbuf[240];
            std::snprintf(pbuf, sizeof(pbuf),
              "%s: multi-angle arm place target in base_link (%.0f, %+.0f) mm [src=%s] (joint1 %+.0f deg, r_j1=%.0f mm) -> clamped (%.0f, %+.0f) mm",
              tag_label.c_str(), bx_center * 1000, by_center * 1000, dock_fix.valid ? "local_ubox" : "map_tag",
              yaw_j1 * 180.0 / M_PI, r_j1 * 1000, (*bin_place_xy)[0] * 1000, (*bin_place_xy)[1] * 1000);
            emit_event("LOC3D", pbuf);
          }
        } else if ((pocket || park.n > 0 || dock_fix.valid) && bx_center > 0.14 && bx_center < 0.36 && std::abs(by_center) < 0.14 &&
          (pocket || dock_fix.valid || std::abs(by_center) > 0.012 || std::abs(bx_center - 0.232) > 0.015))
        {
          bin_place_xy = std::array<double, 2>{
            std::clamp(bx_center, 0.205, 0.258), std::clamp(by_center, -0.075, 0.075)};
          char pbuf[220];
          std::snprintf(pbuf, sizeof(pbuf),
            "%s: arm place target in base_link (%.0f, %+.0f) mm [src=%s] -> clamped (%.0f, %+.0f) mm",
            tag_label.c_str(), bx_center * 1000, by_center * 1000, dock_fix.valid ? "local_ubox" : "map_tag",
            (*bin_place_xy)[0] * 1000, (*bin_place_xy)[1] * 1000);
          emit_event("LOC3D", pbuf);
        }
        // no place target and the bin's near wall is past gpt_action's default spot (232 mm): the item would land on
        // the floor in front of the bin (bin centre 361 mm ahead) -> refuse instead of dropping
        if (!bin_place_xy && bx_center - 0.098 > 0.245) {
          char rbuf[200];
          std::snprintf(rbuf, sizeof(rbuf), "%s: bin centre (%.0f, %+.0f) mm is out of arm reach and the park move was "
            "skipped -> not dropping in front of the bin", tag_label.c_str(), bx_center * 1000, by_center * 1000);
          emit_event("FAIL", rbuf);
          return false;
        }
      }
    }
    if (place_backend_ == "gpt_action") {
      carrying_ = false;   // gpt_action opens the gripper on purpose
      // gpt_action: Pi-camera tag parking (0.33 m; straight_trim_only inside pocket!) -> RAG over-lip place -> verify.
      if (pocket) {pocket_ctx_.state = PocketState::AT_PLACE;}
      struct ResetPlaceXy { std::optional<std::array<double, 2>> & dst; ~ResetPlaceXy() {dst.reset();} } guard_xy{gpt_place_xy_};
      gpt_place_xy_ = bin_place_xy;
      std::string unused;
      const std::string r = run_gpt_action(
        class_word_for_tag(desired_tag, tag_can_, tag_paper_) + " 수거함에 넣어", gpt_place_timeout_s_, unused, pocket);
      stop_base();
      bool reobserve_after_exit = false;
      if (r == "placed_in_bin_verified" || r == "placed_in_bin_unverified") {
        place_verified_ = judge_place(desired_tag, r == "placed_in_bin_verified");
        if (!place_verified_ && r == "placed_in_bin_unverified") {
          const auto & pc = gpt_place_check_;
          reobserve_after_exit = !pc.contains("item_base_m") || !pc["item_base_m"].is_array() ||
            pc["item_base_m"].size() < 2 || !pc.contains("robot_map_xyyaw") ||
            !pc["robot_map_xyyaw"].is_array() || pc["robot_map_xyyaw"].size() < 3;
          recheck_floor_after_place(tag_label);
        }
      } else {
        place_verified_ = false;
        emit_event("FAIL", "bin place " + std::to_string(desired_tag) + ": " + r);
        if (!pocket) {
          trail_retrace(tag_label, bin_exit_retrace_m_, "bin exit", true);
        }
        return false;
      }
      stow_arm_home(false);
      if (pocket) {
        if (!pocket_exit_retry(bin->x, bin->y, bin->yaw, "bin_pocket_" + std::to_string(desired_tag))) {
          abort_ = true;
          publish_hold();
          emit_event("HOLD_STOP", "pocket exit failed after placement -> blocking Nav2 for safety");
          return false;
        }
        if (reobserve_after_exit && !abort_) {
          emit_event("SEARCH", tag_label + ": unverified item has no 3D point -> fresh observation after pocket exit");
          search_capture(tag_label + "_unlocated_after_exit");
        }
        return true;
      }
      // back out the way it came in: a bin slot between the divider and the next bin (~0.48 m) has no room to
      // turn in place, and Nav2 could not back out of it on its own
      trail_retrace(tag_label, bin_exit_retrace_m_, "bin exit", true);
      if (reobserve_after_exit && !abort_ && !stuck_) {
        emit_event("SEARCH", tag_label + ": unverified item has no 3D point -> fresh observation after bin exit");
        search_capture(tag_label + "_unlocated_after_exit");
      }
      return true;
    }
    if (place_backend_ == "vla") {
      // Trained SmolVLA `bin_approach_and_place` leg (uses Front Pi Camera V2 dynamically inside `vla_infer_worker.py`)
      if (pocket) {pocket_ctx_.state = PocketState::AT_PLACE;}
      const std::string place_prompt =
        desired_tag == tag_can_ ? "place the can into the can recycling bin" :
        desired_tag == tag_paper_ ? "place the paper pack into the paper recycling bin" :
        "place the pet bottle into the pet recycling bin";
      const double c_b = std::cos(bin->yaw), s_b = std::sin(bin->yaw);
      const double cx = bin->x - bin_center_from_tag_m_ * c_b, cy = bin->y - bin_center_from_tag_m_ * s_b;
      double mx = 0, my = 0, myaw = 0;
      const bool have_pose = map_pose(mx, my, myaw);
      const double off_deg = have_pose ? std::abs(std::remainder(myaw - bin->yaw, 2.0 * M_PI)) * 180.0 / M_PI : 0.0;
      const double before = have_pose ? std::hypot(cx - mx, cy - my) : -1.0;
      // straight-on stop still farther than the trained dock: glide in along the tag normal. A diagonal multi-angle
      // dock (> 10 deg off the tag) is left as it is: no turn next to the bins
      if (!pocket && vla_bin_dock_m_ > 0.0 && have_pose && off_deg <= 10.0 && before > vla_bin_dock_m_ + 0.03) {
        const std::vector<double> dock{cx - vla_bin_dock_m_ * c_b, cy - vla_bin_dock_m_ * s_b, bin->yaw};
        const bool ok = approach_straight_map(dock, tag_label + "_vla_dock");
        const double after = map_pose(mx, my, myaw) ? std::hypot(cx - mx, cy - my) : -1.0;
        char dbuf[220];
        std::snprintf(dbuf, sizeof(dbuf), "%s: VLA place dock %s: %.0f -> %.0f mm from the bin centre (want %.0f, "
          "heading %+.0f deg off the tag)", tag_label.c_str(), ok ? "ok" : "not reached", before * 1000, after * 1000,
          vla_bin_dock_m_ * 1000, std::remainder(myaw - bin->yaw, 2.0 * M_PI) * 180.0 / M_PI);
        emit_event("NAV", dbuf);
      } else if (!pocket && have_pose) {
        char dbuf[200];
        std::snprintf(dbuf, sizeof(dbuf), "%s: VLA place from the dock as it stands: %.0f mm from the bin centre, "
          "%.0f deg off the tag", tag_label.c_str(), before * 1000, off_deg);
        emit_event("NAV", dbuf);
      }
      // south pocket (the bin beside the fixed dock): SmolVLA only places straight ahead -> straight along the bay until
      // the bin centre is abeam, a 90 deg turn in place to face it, glide straight in to vla_bin_dock_m; after the
      // release the same glide back and the turn back onto the inbound heading, then the usual straight pocket exit.
      // Only these two turns in the bay (LiDAR-swept check in turn_in_place). A can was lowered
      // 0.19 m straight ahead on the floor. 90 deg (not the bearing to the bin, +112..114 deg from the dock): the turn
      // stays square to the bay walls
      double pocket_turn = 0.0, pocket_glide = 0.0;
      if (pocket && have_pose && vla_bin_dock_m_ > 0.0) {
        const double c0 = std::cos(myaw), s0 = std::sin(myaw);
        const double along = c0 * (cx - mx) + s0 * (cy - my), side = -s0 * (cx - mx) + c0 * (cy - my);
        double shift = 0.0;
        if (std::abs(along) > 0.01) {
          double sx = 0, sy = 0, syaw = 0;
          reverse_straight(tag_label, std::abs(along), "VLA pocket: bin centre abeam", along < 0.0 ? -1 : 1);
          if (map_pose(sx, sy, syaw)) {shift = std::hypot(sx - mx, sy - my);}
        }
        const double dyaw = side >= 0.0 ? M_PI / 2.0 : -M_PI / 2.0;
        double tx = 0, ty = 0, tyaw = 0;
        map_pose(tx, ty, tyaw);
        const bool turned = turn_in_place(dyaw);
        double ax = 0, ay = 0, ayaw = 0;
        map_pose(ax, ay, ayaw);
        pocket_turn = turned ? dyaw : std::remainder(ayaw - tyaw, 2.0 * M_PI);
        // straight ahead on the turned heading to vla_bin_dock_m short of the bin centre (no re-aim at the centre)
        const double ca = std::cos(ayaw), sa = std::sin(ayaw);
        const double d_al = ca * (cx - ax) + sa * (cy - ay), d_lat = -sa * (cx - ax) + ca * (cy - ay);
        bool glided = false;
        if (turned && d_al > vla_bin_dock_m_ + 0.03) {
          const double g = d_al - vla_bin_dock_m_;
          glided = approach_straight_map({ax + g * ca, ay + g * sa, ayaw}, tag_label + "_vla_pocket_dock");
        }
        double bx = 0, by = 0, byaw = 0;
        map_pose(bx, by, byaw);
        pocket_glide = std::hypot(bx - ax, by - ay);
        char dbuf[300];
        std::snprintf(dbuf, sizeof(dbuf), "%s: VLA pocket place: %s %.0f mm to the bin centre abeam, turn %+.0f deg %s, "
          "glide %.0f mm (%s): %.0f -> %.0f mm from the bin centre, %+.0f mm sideways", tag_label.c_str(),
          along < 0.0 ? "back" : "ahead", shift * 1000, dyaw * 180.0 / M_PI, turned ? "ok" : "REFUSED",
          pocket_glide * 1000, glided ? "ok" : "none", before * 1000, std::hypot(cx - bx, cy - by) * 1000, d_lat * 1000);
        emit_event("NAV", dbuf);
      }
      // undo the pocket turn + glide before the straight pocket exit (it backs out along the inbound heading)
      auto pocket_unturn = [&]() {
          if (!pocket || (std::abs(pocket_turn) < 0.02 && pocket_glide < 0.01)) {return true;}
          if (pocket_glide >= 0.01) {reverse_straight(tag_label, pocket_glide, "VLA pocket glide back");}
          double ox = 0, oy = 0, oyaw = 0;
          const double back = odom_pose(ox, oy, oyaw) ?
            std::remainder(pocket_ctx_.yaw_in_odom - oyaw, 2.0 * M_PI) : -pocket_turn;
          const bool ok = std::abs(back) < 0.03 || turn_in_place(back);
          emit_event("NAV", tag_label + ": VLA pocket place: turn back onto the bay heading " +
            std::string(ok ? "ok" : "REFUSED"));
          return ok;
        };
      const auto pre_bl = capture_bin_pre_release_baseline(desired_tag);
      carrying_ = false;
      set_rgbd(true);
      move_arm_and_gripper(kVlaBinPlaceStart, gripper_close_m_, 2.0);
      const std::string vla_res = run_vla_phase(place_prompt, "place_bin_" + std::to_string(desired_tag));
      stop_base();
      if (vla_res != "DONE") {
        set_rgbd(false);
        emit_event("FAIL", "vla bin place " + std::to_string(desired_tag) + ": " + vla_res);
        pocket_unturn();
        if (!pocket) {
          trail_retrace(tag_label, bin_exit_retrace_m_, "bin exit", true);
        }
        return false;
      }
      sleep_ros(0.30);
      const rclcpp::Time vla_release_stamp = now();
      {
        const auto pc = measure_item_in_bin(desired_tag, vla_release_stamp, &pre_bl);
        place_verified_ = judge_place(desired_tag, pc.value("in_bin", false), pc, "vla_depth_bin_box");
      }
      set_rgbd(false);
      stow_arm_home(false);
      if (pocket) {
        pocket_unturn();
        if (!pocket_exit_retry(bin->x, bin->y, bin->yaw, "bin_pocket_" + std::to_string(desired_tag))) {
          abort_ = true;
          publish_hold();
          emit_event("HOLD_STOP", "pocket exit failed after VLA placement -> blocking Nav2 for safety");
          return false;
        }
        return true;
      }
      trail_retrace(tag_label, bin_exit_retrace_m_, "bin exit", true);
      return true;
    }
    const auto pre_bl = capture_bin_pre_release_baseline(desired_tag);
    rclcpp::Time mission_release_stamp = now();
    if (!align_and_drop_into_bin(desired_tag, bin_place_xy, mission_release_stamp)) {
      place_verified_ = false;
      if (abort_ || uncertain_low_release_latched_.load()) {
        stop_base();
        return false;
      }
      if (!pocket) {
        trail_retrace(tag_label, bin_exit_retrace_m_, "bin exit", true);
      }
      return false;
    }
    {
      const auto pc = measure_item_in_bin(desired_tag, mission_release_stamp, &pre_bl);
      place_verified_ = judge_place(desired_tag, pc.value("in_bin", false), pc, "mission_depth_bin_box");
    }
    set_rgbd(false);
    stow_arm_home(false);
    if (pocket) {
      if (!pocket_exit_retry(bin->x, bin->y, bin->yaw, "bin_pocket_" + std::to_string(desired_tag))) {
        abort_ = true;
        publish_hold();
        emit_event("HOLD_STOP", "pocket exit failed after mission placement -> blocking Nav2 for safety");
        return false;
      }
      return true;
    }
    trail_retrace(tag_label, bin_exit_retrace_m_, "bin exit", true);
    return true;
  }

  // ------------------------------------------------------------------ floor search (trash_search_node)

  std::array<double, 4> arm_q()
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return arm_q_;
  }

  void send_arm(const std::array<double, 4> & q, double duration_s)
  {
    if (uncertain_low_release_latched_.load() ||
      (arm_motion_inhibited_until_fjt_clear_.load() && !ensure_no_unresolved_arm_fjt(0.5)))
    {
      RCLCPP_WARN(get_logger(), "팔 동작 전송 차단 | 놓기 상태 또는 이전 동작 미확인");
      return;
    }
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {q[0], q[1], q[2], q[3]};
    pt.time_from_start = rclcpp::Duration::from_seconds(duration_s);
    t.points.push_back(pt);
    std::lock_guard<std::mutex> fjt_lk(arm_fjt_owner_mutex_);
    if (uncertain_low_release_latched_.load() || active_arm_fjt_ != nullptr ||
      arm_motion_inhibited_until_fjt_clear_.load())
    {
      RCLCPP_WARN(get_logger(), "팔 동작 전송 차단 | 이전 동작이 진행 중이거나 미완료");
      return;
    }
    arm_pub_->publish(t);
  }

  static double max_abs_diff(const std::array<double, 4> & a, const std::array<double, 4> & b)
  {
    double m = 0.0;
    for (size_t i = 0; i < 4; ++i) {m = std::max(m, std::abs(a[i] - b[i]));}
    return m;
  }

  // Fast rest-to-rest quintic search/look arm timing requiring FRESH post-command 4-joint feedback within `reach_tol`!
  bool move_arm_wait(const std::array<double, 4> & q)
  {
    if (dry_run_) {return true;}
    if (uncertain_low_release_latched_.load() ||
      (arm_motion_inhibited_until_fjt_clear_.load() && !ensure_no_unresolved_arm_fjt(1.0)))
    {
      RCLCPP_WARN(get_logger(), "팔 이동 대기 차단 | 놓기 상태 또는 이전 동작 미확인");
      return false;
    }
    const bool sim_clock = get_parameter("use_sim_time").as_bool();
    const double speed = sim_clock ? 1.85 : 1.75;
    const double ramp = sim_clock ? 0.22 : 0.25;
    const double reach_tol = sim_clock ? 0.032 : 0.048;
    for (int attempt = 0; attempt < 2 && !abort_; ++attempt) {
      wait_arm_still(0.8, 0.08, 0.004);
      const double dur = std::clamp(max_abs_diff(arm_q(), q) / speed + ramp, 0.30, 2.4);
      const auto cmd_t0 = std::chrono::steady_clock::now();
      const int64_t cmd_ros_ns = now().nanoseconds();
      send_arm_rest(q, dur);
      const auto timer = ros_timer();
      while (!abort_ && !timer.expired(dur + (sim_clock ? 1.5 : 0.75))) {
        std::this_thread::sleep_for(30ms);
        if (timer.elapsed() >= dur && verify_fresh_arm_pose(q, reach_tol, cmd_t0, 0.35, cmd_ros_ns))
        {
          return true;
        }
      }
    }
    return false;
  }

  // no joint moved more than `tol` rad for `still_s` (the arm can still swing inside the target band)
  bool wait_arm_still(double timeout_s, double still_s, double tol)
  {
    if (dry_run_) {return true;}
    auto last = arm_q();
    const auto timer = ros_timer();
    double still_since = 0.0;
    while (!abort_ && !timer.expired(timeout_s)) {
      std::this_thread::sleep_for(50ms);
      const auto cur = arm_q();
      if (max_abs_diff(cur, last) > tol) {still_since = timer.elapsed();}
      last = cur;
      if (timer.elapsed() - still_since >= still_s) {
        return true;
      }
    }
    return false;
  }

  template<typename ClientT, typename ReqT>
  typename ClientT::element_type::SharedResponse call_service(
    ClientT & client, std::shared_ptr<ReqT> req, double timeout_s)
  {
    if (!client->wait_for_service(2s)) {return nullptr;}
    auto fut = client->async_send_request(req);
    if (fut.wait_for(std::chrono::duration<double>(timeout_s)) != std::future_status::ready) {
      client->remove_pending_request(fut);
      return nullptr;
    }
    return fut.get();
  }

  SearchCapture::Response::SharedPtr search_capture(
    const std::string & label, const factrio_interfaces::msg::TrashTarget * query = nullptr, bool moving = false)
  {
    auto req = std::make_shared<SearchCapture::Request>();
    req->label = label;
    req->run_id = current_run_id_;
    req->skip_frames = moving ? 0 : 1;   // the first frame after the stop may have been exposed while moving
    req->timeout_s = search_capture_timeout_s_;
    if (query) {
      req->has_query = true;
      req->query_x = query->position.x;
      req->query_y = query->position.y;
      req->query_radius_m = verify_radius_m_;
    }
    const auto res = call_service(capture_client_, req, search_capture_timeout_s_ + 3.0);
    if (!res) {
      emit_event("SEARCH", "capture " + label + " failed: /trash_search_node/capture unavailable or timed out");
      return nullptr;
    }
    // drive-scan captures (every drive_scan_period_s): logged only when they found something or failed
    if (!moving || !res->success || res->message.find(" 0 detections") == std::string::npos) {
      emit_event(query ? "VERIFY" : "SEARCH", (res->success ? "capture " : "capture FAILED ") + res->message);
    }
    if (!query) {drain_candidate_checks(0.0);}
    return res->success ? res : nullptr;
  }

  enum class SpotCheck {FOUND, GONE, UNSEEN};

  // Depth re-check of the target after the approach (fresh observation, same detector as the search).
  SpotCheck verify_target(const factrio_interfaces::msg::TrashTarget & t, std::array<double, 4> & obs_q)
  {
    last_verified_target_id_ = -1;
    // the re-check postures turned to the target's joint1 angle (beside / behind after an in-reach stop); turned in
    // the folded scan pose first (inside the footprint), then lowered, so the arm does not sweep over the item
    double r_t = 0, j1_t = 0;
    if (!target_from_joint1(t.position, r_t, j1_t)) {j1_t = 0.0;}
    j1_t = std::clamp(j1_t, -2.9, 2.9);
    const double j1_off = std::abs(j1_t) > 0.15 ? j1_t - kLookPose[0] : 0.0;
    obs_q = kLookPose;
    obs_q[0] += j1_off;
    if (!verify_enabled_) {return SpotCheck::UNSEEN;}
    if (std::abs(arm_q()[0] - obs_q[0]) > 0.45 && !dry_run_) {move_arm_wait(drive_scan_q(j1_t));}
    if (!dry_run_) {
      trajectory_msgs::msg::JointTrajectory g;   // masks were traced with the gripper open
      g.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gp;
      gp.positions = {gripper_open_m_};
      gp.time_from_start = rclcpp::Duration::from_seconds(0.8);
      g.points.push_back(gp);
      gripper_pub_->publish(g);
    }
    bool saw_floor = false;
    for (size_t k = 0; 4 * k < verify_postures_.size() && !abort_; ++k) {
      const std::array<double, 4> q{std::clamp(verify_postures_[4 * k] + j1_off, -3.0, 3.0), verify_postures_[4 * k + 1],
        verify_postures_[4 * k + 2], verify_postures_[4 * k + 3]};
      if (max_abs_diff(arm_q(), q) > 0.035) {
        move_arm_wait(q);
        wait_arm_still(5.0, 0.3, 0.0017);
        sleep_ros(search_settle_s_);
      } else {
        wait_arm_still(1.5, 0.14, 0.0020);
      }
      if (k == 0 && !dry_run_) {
        wait_gripper_reached(gripper_open_m_, 1.0);   // the GPT image shows the open fingers, like the pick view
        // Only pre-fire VLM pick before the 0.3 s depth spot-check when the target was already confirmed by >= 2 sightings
        // and >= 120 pts (never on single-frame carpet noise or duplicate suspects, avoiding bare-floor VLM calls & 4.5 s cancel waits!)
        if (t.n_obs >= 2 && t.n_pts >= 120 && dup_of_.count(t.id) == 0) {
          gpt_prefetch_pick(q);
        }
      }
      const auto res = search_capture("verify_" + std::to_string(t.id) + "_" + std::to_string(k), &t);
      if (!res) {continue;}
      if (res->query_target_id >= 0) {
        last_verified_target_id_ = res->query_target_id;
        obs_q = q;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "target #%d still there (posture %zu, %.0f mm from the search position)",
          t.id, k, res->query_distance_m * 1000);
        emit_event("VERIFY", buf, res->query_distance_m * 1000);
        return SpotCheck::FOUND;
      }
      if (res->query_seen_ratio >= verify_seen_ratio_) {
        saw_floor = true;
        break;   // the spot was in view and nothing stands there
      }
    }
    if (saw_floor && t.height_m < verify_flat_max_h_m_ && target_type_tags_.count(t.id)) {
      // a flat item the VLM already confirmed as trash sits at the depth threshold (min_height 24 mm): a floor fit a few
      // mm high hides it (30 mm carton, verify floor offset +8 mm, "gone" 3x, never picked) ->
      // let the pick model judge from the image instead of dropping the target
      char fbuf[200];
      std::snprintf(fbuf, sizeof(fbuf), "target #%d: depth re-check sees bare floor but the item is flat (h %.0f mm < %.0f) "
        "and VLM-confirmed -> pick from the look view anyway", t.id, t.height_m * 1000, verify_flat_max_h_m_ * 1000);
      emit_event("VERIFY", fbuf);
      return SpotCheck::UNSEEN;
    }
    if (saw_floor) {
      emit_event("VERIFY", "target #" + std::to_string(t.id) + " gone: bare floor at its position");
      return SpotCheck::GONE;
    }
    emit_event("VERIFY", "target #" + std::to_string(t.id) + " not visible in any re-check posture; VLA from look");
    return SpotCheck::UNSEEN;
  }

  // VLA only: after the depth re-check, put the base where SmolVLA reaches (vla_want_standoff ahead, or the side
  // ring for a turret pick). Before the first try and again before every retry (the try may have pushed the item).
  // force (retries): trim even inside the wide grasp ring -- the policy only reaches its trained spot
  void vla_trim_before_pick(const factrio_interfaces::msg::TrashTarget & cur, SpotCheck seen,
    std::array<double, 4> & obs_q, const std::string & label, bool force = false)
  {
    // Identical to Gemini/gpt_action: once VERIFY (`seen == SpotCheck::FOUND`) confirms the target inside the
    // `[0.218, 0.335] m` grasp ring from `obs_q`, go straight into `attempt_pick(..., obs_q)` without extra base moves!
    if (pick_backend_ == "vla" && !skip_nav_) {
      double rx = 0, ry = 0, ryaw = 0;
      double r_cur = 0.0, j1_cur = 0.0;
      const bool verified_in_ring = !force && (seen == SpotCheck::FOUND) &&
        map_pose(rx, ry, ryaw) && target_from_joint1(cur.position, r_cur, j1_cur) &&
        r_cur >= 0.218 && r_cur <= 0.335 &&
        std::abs(std::remainder(j1_cur - obs_q[0], 2.0 * M_PI)) <= 0.24;
      if (!verified_in_ring && map_pose(rx, ry, ryaw) && target_from_joint1(cur.position, r_cur, j1_cur)) {
        const bool is_turret_approach =
          (std::abs(obs_q[0] - kLookPose[0]) > 0.10) || (std::abs(j1_cur) > 0.14);
        if (is_turret_approach) {
          // Side-reach / turret pick (`|joint1| > ~8 deg`): NEVER turn the chassis perpendicular or reset joint1 to 0!
          // Slide purely forward/back along `ryaw` only if `joint1` needs >= 18 mm along-track shift to match
          // `cur`'s close-range axis, then re-aim `obs_q[0] = j1_fresh` directly at `cur.position`.
          double desired_ray = ryaw + j1_cur;
          if (const auto ax = target_axis(cur)) {
            const double r_a = *ax, r_b = std::remainder(*ax + M_PI, 2.0 * M_PI);
            desired_ray = (std::abs(std::remainder(r_a - desired_ray, 2.0 * M_PI)) <=
              std::abs(std::remainder(r_b - desired_ray, 2.0 * M_PI))) ? r_a : r_b;
          }
          const double jx_want = cur.position.x - r_cur * std::cos(desired_ray);
          const double jy_want = cur.position.y - r_cur * std::sin(desired_ray);
          const double px_want = jx_want - arm_joint1_x_m_ * std::cos(ryaw);
          const double py_want = jy_want - arm_joint1_x_m_ * std::sin(ryaw);
          const double along = std::cos(ryaw) * (px_want - rx) + std::sin(ryaw) * (py_want - ry);
          if (std::abs(along) > 0.018 && std::abs(along) <= 0.10) {
            const double sx = rx + along * std::cos(ryaw), sy = ry + along * std::sin(ryaw);
            double ox = 0, oy = 0, yoff = 0;
            if (!footprint_wall_hit(sx, sy, ryaw) && map_to_odom(sx, sy, ox, oy, yoff)) {
              ApproachPoint::Goal trim;
              trim.target.header.frame_id = "odom";
              trim.target.header.stamp = now();
              trim.target.point.x = ox;
              trim.target.point.y = oy;
              trim.standoff_m = 0.0;
              trim.camera_offset_m = 0.0;
              trim.reverse_max_m = (along < 0.0 && rear_blocked(rx, ry, ryaw, 0.12).empty()) ? 0.12 : 0.0;
              trim.align_final_yaw = true;
              trim.final_yaw = ryaw + yoff;
              std::string trim_out;
              call_approach(trim, label + "_vla_side_trim", trim_out);
            }
          }
          double r_f = r_cur, j1_f = j1_cur;
          if (target_from_joint1(cur.position, r_f, j1_f)) {
            obs_q = {std::clamp(j1_f, -2.95, 2.95), kLookPose[1], kLookPose[2], kLookPose[3]};
            if (!dry_run_) {
              move_arm_wait(obs_q);
              wait_arm_still(3.0, 0.2, 0.002);
            }
          }
        } else {
          const double want_s = vla_want_standoff(cur);
          const double dist = std::hypot(cur.position.x - rx, cur.position.y - ry);
          const double bearing = std::remainder(std::atan2(cur.position.y - ry, cur.position.x - rx) - ryaw, 2.0 * M_PI);
          if (std::abs(bearing) > 2.0 * M_PI / 180.0 || std::abs(dist - want_s) > 0.012) {
            double ox = 0, oy = 0, yoff = 0;
            if (map_to_odom(cur.position.x, cur.position.y, ox, oy, yoff)) {
              ApproachPoint::Goal trim;
              trim.target.header.frame_id = "odom";
              trim.target.header.stamp = now();
              trim.target.point.x = ox;
              trim.target.point.y = oy;
              trim.standoff_m = want_s;
              trim.camera_offset_m = 0.0;
              trim.reverse_max_m = rear_blocked(rx, ry, ryaw, 0.08).empty() ? 0.08 : 0.0;
              trim.align_final_yaw = false;
              std::string trim_out;
              call_approach(trim, label + "_vla_trim", trim_out);
              if (!dry_run_) {
                move_arm_wait(kLookPose);
                wait_arm_still(3.0, 0.2, 0.002);
              }
              obs_q = kLookPose;
            }
          }
        }
      }
    }
  }

  // the target as the last verify_target capture measured it (close range)
  void refresh_verified_target(factrio_interfaces::msg::TrashTarget & cur)
  {
    const int match_id = (last_verified_target_id_ >= 0) ? last_verified_target_id_ : cur.id;
    for (const auto & rt : registry()) {
      if (rt.id == match_id) {
        cur.position = rt.position;
        cur.height_m = rt.height_m;
        cur.length_m = rt.length_m;
        cur.width_m = rt.width_m;
        cur.yaw_rad = rt.yaw_rad;
        cur.n_obs = rt.n_obs;
        cur.n_pts = rt.n_pts;
        break;
      }
    }
  }

  struct GraspCheckVerdict
  {
    enum Status { HELD, EMPTY, UNCLEAR, NO_ANSWER } status{NO_ANSWER};
    bool transparent{false};
    double frame_gripper_m{0.0};
    std::string frame_id;
    std::string reason;
  };

  // gpt_action's 3-way image grasp check for the last pick: HELD / EMPTY / UNCLEAR / NO_ANSWER.
  // Matches by request id `gpt_last_completed_id_` (handles both early arrival before /gpt_action/result and late
  // responses from previous picks), falling back to timestamped legacy messages only when req_id is absent.
  GraspCheckVerdict grasp_check()
  {
    GraspCheckVerdict v;
    if (pick_backend_ != "gpt_action" || !gpt_action_running()) {
      // VLA pick: gpt_action/gemini_action was not the pick executor, so no /gpt_action/grasp_check will arrive for this pick.
      // No gripper current either (Isaac): the local wrist depth check stands in for it.
      if (depth_grasp_check_ && !dry_run_ && !read_grip_snapshot().has_current) {return depth_grasp_check();}
      emit_event("VERIFY", "image grasp check: skipped for VLA pick; " + gripper_text() + " decides");
      return v;
    }
    std::chrono::steady_clock::time_point result_rx;
    int64_t want_id = -1;
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      result_rx = gpt_result_rx_;
      want_id = gpt_last_completed_id_;
    }
    const auto deadline = (result_rx.time_since_epoch().count() > 0 ? result_rx : std::chrono::steady_clock::now()) +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(grasp_check_wait_s_));
    std::string raw;
    while (!abort_) {
      {
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        if (want_id >= 0) {
          const auto it = grasp_check_by_id_.find(want_id);
          if (it != grasp_check_by_id_.end()) {
            raw = it->second;
            grasp_check_by_id_.erase(it);
          }
        }
        if (raw.empty() && grasp_check_rx_ >= result_rx && !grasp_check_raw_.empty()) {
          raw = grasp_check_raw_;
          grasp_check_raw_.clear();
        }
      }
      if (!raw.empty() || std::chrono::steady_clock::now() >= deadline) {break;}
      std::this_thread::sleep_for(50ms);
    }
    if (abort_) {return v;}
    if (raw.empty()) {
      emit_event("VERIFY", "image grasp check: no answer within " + std::to_string(grasp_check_wait_s_).substr(0, 3) +
        " s of the pick; " + gripper_text() + " decides");
      return v;
    }
    double req_s = 0.0;
    try {
      const nlohmann::json j = nlohmann::json::parse(raw);
      if (!j.is_object()) {throw std::runtime_error("not a JSON object");}
      if (j.contains("transparent") && j["transparent"].is_boolean()) {v.transparent = j["transparent"].get<bool>();}
      if (j.contains("gripper_m") && j["gripper_m"].is_number()) {v.frame_gripper_m = j["gripper_m"].get<double>();}
      if (j.contains("id") && j["id"].is_string()) {v.frame_id = j["id"].get<std::string>();}
      if (j.contains("reason") && j["reason"].is_string()) {v.reason = j["reason"].get<std::string>();}
      if (j.contains("request_s") && j["request_s"].is_number()) {req_s = j["request_s"].get<double>();}
      const std::string st = (j.contains("status") && j["status"].is_string()) ? j["status"].get<std::string>() : "";
      const auto h = j.contains("holding") ? j["holding"] : nlohmann::json(nullptr);
      if (st == "held" || (st.empty() && h.is_boolean() && h.get<bool>())) {
        v.status = GraspCheckVerdict::HELD;
      } else if (st == "empty" || (st.empty() && h.is_boolean() && !h.get<bool>())) {
        v.status = GraspCheckVerdict::EMPTY;
      } else if (st == "unclear") {
        v.status = GraspCheckVerdict::UNCLEAR;
      } else {
        v.status = GraspCheckVerdict::NO_ANSWER;
      }
    } catch (const std::exception &) {
      emit_event("VERIFY", "image grasp check: unreadable answer; " + gripper_text() + " decides");
      return v;
    }
    const char * label_txt =
      v.status == GraspCheckVerdict::HELD ? "holding" :
      v.status == GraspCheckVerdict::EMPTY ? "NOT holding (empty)" :
      v.status == GraspCheckVerdict::UNCLEAR ? "UNCLEAR" : "no verdict";
    char buf[360];
    std::snprintf(buf, sizeof(buf), "image grasp check: %s (%s), GPT %.2f s, %s, frame %s",
      label_txt, v.reason.c_str(), req_s, gripper_text().c_str(), v.frame_id.c_str());
    emit_event("VERIFY", buf);
    return v;
  }

  // Isaac-only image grasp check (no gripper current, no gpt_action): the wrist camera moves with the gripper, so a
  // held item always shows up in the right / upper part of the wrist image 55-200 mm away (the gripper body itself is
  // nearer, ~30-55 mm), while an empty gripper at the carry pose sees far background there. The ROI covers the side
  // too: a paper pack gripped lying sideways sat right of the gripper, below the first (upper-middle only) ROI, and was
  // dropped as "empty" (truth z 0.34 m). Isaac bags: held >= 0.37 of the ROI
  // (1466 frames incl. that pack), empty at carry / look 0.03, frozen frame <= 0.08; empty at the low pick pose with
  // the missed item on the floor in view 0.21 -> checked at the carry pose only. Isaac sometimes re-sends an old
  // frozen wrist image (byte-identical, gripper empty) while an item is held, so: HELD as soon as one frame shows the
  // item; EMPTY only when >= depth_grasp_min_frames distinct frames all show none. Real D435 reads nothing that close
  // (held item = no depth), so the real robot uses the current instead.
  GraspCheckVerdict depth_grasp_check()
  {
    GraspCheckVerdict v;
    if (max_abs_diff(arm_q(), kCarryPose) > 0.06) {stow_arm_home(true);}   // floor out of the near band
    bool was_on = false;
    {
      std::lock_guard<std::mutex> lock(pi_sub_mutex_);
      was_on = static_cast<bool>(frame_sub_);
    }
    set_rgbd(true);
    uint64_t seq = 0;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      seq = latest_frame_seq_;
    }
    std::set<size_t> seen;
    double best = 0.0;
    int n_frames = 0;
    std::string scores;
    const auto timer = ros_timer();
    while (!timer.expired(depth_grasp_window_s_) && !abort_) {
      factrio_interfaces::msg::RgbdFrame::ConstSharedPtr f;
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (latest_frame_seq_ > seq && latest_frame_) {
          f = latest_frame_;
          seq = latest_frame_seq_;
        }
      }
      if (!f || f->depth.data.empty()) {
        sleep_ros(0.05);
        continue;
      }
      const size_t h = std::hash<std::string_view>{}(std::string_view(
          reinterpret_cast<const char *>(f->depth.data.data()), f->depth.data.size()));
      if (!seen.insert(h).second) {continue;}   // a repeated (frozen) image counts once
      cv::Mat db(1, static_cast<int>(f->depth.data.size()), CV_8UC1, const_cast<unsigned char *>(f->depth.data.data()));
      const cv::Mat depth = cv::imdecode(db, cv::IMREAD_UNCHANGED);
      if (depth.empty() || depth.type() != CV_16UC1) {continue;}
      const cv::Rect roi(
        static_cast<int>(0.45 * depth.cols), static_cast<int>(0.05 * depth.rows),
        static_cast<int>(0.55 * depth.cols), static_cast<int>(0.75 * depth.rows));
      const cv::Mat r = depth(roi);
      const cv::Mat near = (r > static_cast<uint16_t>(depth_grasp_body_mm_)) &
        (r <= static_cast<uint16_t>(depth_grasp_near_mm_));
      const double frac = static_cast<double>(cv::countNonZero(near)) / std::max(1, r.rows * r.cols);
      ++n_frames;
      best = std::max(best, frac);
      char sb[16];
      std::snprintf(sb, sizeof(sb), "%s%.2f", scores.empty() ? "" : " ", frac);
      scores += sb;
      if (frac >= depth_grasp_held_min_) {break;}
    }
    if (!was_on) {set_rgbd(false);}
    char buf[320];
    if (best >= depth_grasp_held_min_) {
      v.status = GraspCheckVerdict::HELD;
    } else if (n_frames >= depth_grasp_min_frames_ && best <= depth_grasp_empty_max_) {
      v.status = GraspCheckVerdict::EMPTY;
    } else {
      v.status = GraspCheckVerdict::UNCLEAR;
    }
    v.reason = "wrist depth ROI " + std::to_string(std::lround(depth_grasp_body_mm_)) + "-" +
      std::to_string(std::lround(depth_grasp_near_mm_)) + " mm";
    std::snprintf(buf, sizeof(buf),
      "image grasp check (wrist depth, sim): %s | ROI near fraction max %.2f over %d distinct frames [%s] "
      "(held >= %.2f, empty <= %.2f with >= %d frames), %s",
      v.status == GraspCheckVerdict::HELD ? "holding" :
      v.status == GraspCheckVerdict::EMPTY ? "NOT holding (empty)" : "UNCLEAR",
      best, n_frames, scores.c_str(), depth_grasp_held_min_, depth_grasp_empty_max_, depth_grasp_min_frames_,
      gripper_text().c_str());
    emit_event("VERIFY", buf);
    return v;
  }

  // gpt_action_node is up: it publishes /gpt_action/result. Not the /gpt_action/instruction subscriber count: a bag
  // recorder subscribes too (BAG=1 VLA run waited 5 s per pick for a gpt check never coming)
  bool gpt_action_running()
  {
    return count_publishers("/gpt_action/result") > 0;
  }

  bool mark_target(int id, const std::string & status)
  {
    if (dry_run_) {return true;}
    auto req = std::make_shared<MarkTarget::Request>();
    req->id = id;
    req->status = status;
    const auto res = call_service(mark_client_, req, 3.0);
    emit_event("SEARCH", res ? res->message : "mark #" + std::to_string(id) + " " + status + " failed: no service");
    return res != nullptr && res->success;
  }

  // Scan postures at the current base pose (stop-and-shoot); false only on abort.
  bool run_search_scan(
    const std::string & vp_label, const std::vector<double> & postures_flat,
    bool stop_on_confirmed_due = false, bool stop_on_requirements = false)
  {
    const size_t n = postures_flat.size() / 4;
    emit_event("SEARCH", vp_label + ": scanning " + std::to_string(n) + " frames");
    struct PiOff {MissionNode * m; ~PiOff() {m->set_pi_tags(false);}} pi_off{this};
    // the gripper masks in trash_search.yaml were traced with the gripper open
    if (!dry_run_) {
      trajectory_msgs::msg::JointTrajectory g;
      g.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint gp;
      gp.positions = {gripper_open_m_};
      gp.time_from_start = rclcpp::Duration::from_seconds(0.8);
      g.points.push_back(gp);
      gripper_pub_->publish(g);
    }
    int ok = 0;
    const bool has_vlm_cand_check = count_publishers("/gpt_action/candidate_check") > 0;
    for (size_t k = 0; k < n; ++k) {
      if (abort_) {return false;}
      const std::array<double, 4> q{postures_flat[4 * k], postures_flat[4 * k + 1],
        postures_flat[4 * k + 2], postures_flat[4 * k + 3]};
      // Bin tags are surveyed in one dedicated pass after object search; do not opportunistically re-read them here.
      set_pi_tags(false);
      char label[32];
      std::snprintf(label, sizeof(label), "%s_%02zu", vp_label.c_str(), k);
      if (!move_arm_wait(q)) {
        emit_event("SEARCH", std::string(label) + ": arm did not reach the scan posture; capturing anyway");
      }
      if (!wait_arm_still(3.5, 0.14, 0.0020)) {
        emit_event("SEARCH", std::string(label) + ": arm still moving after 3.5 s");
      }
      sleep_ros(search_settle_s_);
      ok += search_capture(label) ? 1 : 0;
      if (stop_on_requirements && k + 1 < n && initial_search_ready(has_vlm_cand_check)) {
        emit_event("SEARCH", vp_label + ": confirmed requirements ready at " + label +
          " -> remaining scan frames deferred to recovery");
        break;
      }
      if (stop_on_confirmed_due && k + 1 < n) {
        drain_candidate_checks(0.0);
        if (confirmed_due_targets(has_vlm_cand_check) >= 1) {
          emit_event("SEARCH", vp_label + ": confirmed candidate ready after " + std::string(label) +
            " -> returning to pick loop immediately");
          break;
        }
      }
    }
    set_pi_tags(false);
    emit_event("SEARCH", vp_label + ": " + std::to_string(ok) + "/" + std::to_string(n) + " captures processed");
    return !abort_;
  }

  std::vector<factrio_interfaces::msg::TrashTarget> registry()
  {
    std::lock_guard<std::mutex> lock(targets_mutex_);
    return latest_targets_ ? latest_targets_->targets : std::vector<factrio_interfaces::msg::TrashTarget>{};
  }

  std::string registry_text()
  {
    std::string s;
    for (const auto & t : registry()) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "%s#%d %s (%.0f, %.0f) mm h%.0f %.0fx%.0f mm seen %d", s.empty() ? "" : "; ",
        t.id, t.status.c_str(), t.position.x * 1000, t.position.y * 1000, t.height_m * 1000,
        t.length_m * 1000, t.width_m * 1000, t.n_obs);
      s += buf;
    }
    return s.empty() ? "none" : s;
  }

  // `blocked` target whose blocked_until has passed: may be tried again
  bool target_due(const factrio_interfaces::msg::TrashTarget & t) const
  {
    if (!scan_confirmed(t)) {return false;}
    if (t.status == "candidate") {return true;}
    if (t.status != "blocked") {return false;}
    const auto it = target_blocked_until_.find(t.id);
    return it == target_blocked_until_.end() || ros_s() >= it->second;
  }

  // a newer target next to one given up on (skipped / failed): the drive scan keeps seeing the item left on the floor
  // and its blob drifts into a new id (skipped carton #4 came back as #7 and #9, PET #1 as #5 and
  // #10, each visited again). Same item -> not due.
  bool near_given_up(const factrio_interfaces::msg::TrashTarget & t,
    const std::vector<factrio_interfaces::msg::TrashTarget> & reg) const
  {
    for (const auto & o : reg) {
      if (o.id >= t.id || o.status != "failed") {continue;}
      const double gate = std::max(given_up_radius_m_, 0.5 * std::max(o.length_m, t.length_m) + 0.05);
      if (std::hypot(o.position.x - t.position.x, o.position.y - t.position.y) < gate) {return true;}
    }
    return false;
  }

  bool skip_if_bin(const factrio_interfaces::msg::TrashTarget & t)
  {
    const int tid = bin_at(t.position.x, t.position.y);
    if (tid < 0) {return false;}
    mark_target(t.id, "skipped");
    emit_event("SEARCH", "target #" + std::to_string(t.id) + " is bin tag " + std::to_string(tid) + ": skipped");
    return true;
  }

  // next candidate: shortest Nav2 plan to its approach goal (select_by_path), else / without one the
  // straight line from the robot (map). Every candidate's plan and straight-line distance go to the events.
  // trash within bin_route_radius_m of a known bin's stop (or the pocket entry): it narrows the way to the bins, where
  // Nav2 got stuck behind it (0-1/9 legs past trash at (0.80, 0.37) into the bin row)
  bool blocks_bin_route(double x, double y)
  {
    for (int tid : {tag_can_, tag_pet_, tag_paper_}) {
      const auto b = known_bin(tid);
      if (!b) {continue;}
      const double c = std::cos(b->yaw), s = std::sin(b->yaw);
      std::vector<std::array<double, 2>> spots{{b->x - bin_nav_standoff_m_ * c, b->y - bin_nav_standoff_m_ * s}};
      if (is_pocket_slot(slot_of(b->x, b->y))) {
        const double side = pocket_open_side_ >= 0 ? 1.0 : -1.0, ux = b->x - pocket_turn_dist_m_ * c,
          uy = b->y - pocket_turn_dist_m_ * s;
        spots.push_back({ux - s * side * pocket_entry_m_ - pocket_entry_back_m_ * c,
          uy + c * side * pocket_entry_m_ - pocket_entry_back_m_ * s});
      }
      for (const auto & p : spots) {
        if (std::hypot(p[0] - x, p[1] - y) < bin_route_radius_m_) {return true;}
      }
    }
    return false;
  }

  // open candidates overlapping the picked target -> duplicate suspects (see dup_min_m)
  void flag_duplicates(const factrio_interfaces::msg::TrashTarget & picked)
  {
    for (const auto & s : registry()) {
      if (s.id == picked.id || (s.status != "candidate" && s.status != "blocked")) {continue;}
      const double d = std::hypot(s.position.x - picked.position.x, s.position.y - picked.position.y);
      const double gate = std::min(dup_max_m_, std::max(dup_min_m_, 0.5 * std::max(s.length_m, picked.length_m)));
      if (d >= gate) {continue;}
      dup_of_[s.id] = picked.id;
      char buf[240];
      std::snprintf(buf, sizeof(buf), "target #%d: duplicate suspect of picked #%d (%.0f mm apart < %.0f mm, footprints "
        "%.0f / %.0f mm): kept, goes last with %d Nav2 goals / 1 angle; the look re-check decides", s.id, picked.id,
        d * 1000, gate * 1000, s.length_m * 1000, picked.length_m * 1000, std::min(dup_nav_goals_max_, target_nav_goals_max_));
      emit_event("SEARCH", buf);
    }
  }

  void on_candidate_frame_meta(const sensor_msgs::msg::CompressedImage & msg)
  {
    if (count_publishers("/gpt_action/candidate_check") == 0) {return;}
    try {
      const auto meta = nlohmann::json::parse(msg.header.frame_id);
      if (!meta.is_object() || !meta.contains("items") || !meta["items"].is_array()) {return;}
      const std::string msg_run = meta.value("run_id", "");
      uint64_t seq = 0;
      if (meta.contains("seq") && meta["seq"].is_number_unsigned()) {seq = meta["seq"].get<uint64_t>();}
      else if (meta.contains("seq") && meta["seq"].is_number_integer()) {seq = static_cast<uint64_t>(std::max<int64_t>(0, meta["seq"].get<int64_t>()));}
      const auto rx_now = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lk(cand_check_mutex_);
      if (active_cand_run_id_.empty() || msg_run != active_cand_run_id_) {return;}
      for (const auto & it : meta["items"]) {
        if (!it.is_object() || !it.contains("id") || !it["id"].is_number_integer()) {continue;}
        const int id = it["id"].get<int>();
        if (id < 0) {continue;}
        const auto key = std::make_pair(seq, id);
        if (completed_cand_keys_.count(key) > 0) {continue;}   // result arrived before frame metadata
        double xm = 0.0, ym = 0.0;
        bool has_xy = false;
        if (it.contains("xy_mm") && it["xy_mm"].is_array() && it["xy_mm"].size() >= 2 &&
          it["xy_mm"][0].is_number() && it["xy_mm"][1].is_number())
        {
          xm = it["xy_mm"][0].get<double>() * 0.001;
          ym = it["xy_mm"][1].get<double>() * 0.001;
          has_xy = true;
        }
        pending_cand_keys_[key] = {rx_now, xm, ym, has_xy, meta.value("label", "")};
        cand_capture_xy_[id] = {xm, ym, has_xy};
      }
    } catch (const std::exception &) {}
  }

  void on_candidate_check_msg(const std::string & data)
  {
    try {
      auto j = nlohmann::json::parse(data);
      if (!j.is_object() || !j.contains("items") || !j["items"].is_array()) {return;}
      const std::string msg_run = j.value("run_id", "");
      uint64_t seq = 0;
      if (j.contains("seq") && j["seq"].is_number_unsigned()) {seq = j["seq"].get<uint64_t>();}
      else if (j.contains("seq") && j["seq"].is_number_integer()) {seq = static_cast<uint64_t>(std::max<int64_t>(0, j["seq"].get<int64_t>()));}
      {
        std::lock_guard<std::mutex> lk(cand_check_mutex_);
        if (active_cand_run_id_.empty() || msg_run != active_cand_run_id_) {return;}
        for (const auto & it : j["items"]) {
          if (it.is_object() && it.contains("id") && it["id"].is_number_integer()) {
            const auto key = std::make_pair(seq, it["id"].get<int>());
            pending_cand_keys_.erase(key);
            completed_cand_keys_.insert(key);
          }
        }
        cand_check_inbox_.push_back(std::move(j));
      }
      cand_check_cv_.notify_all();
    } catch (const std::exception &) {}
  }

  // Pure decision (mirrored in tools/run_recalc.py): raw VLM candidate status + prior registry state + service outcome -> applied transition.
  static nlohmann::json candidate_check_decision(const nlohmann::json & in)
  {
    const std::string st = in.value("status", "unclear");
    if (st != "not_trash") {
      return nlohmann::json{{"keep", true}, {"action", "keep_candidate"}};
    }
    if (in.value("confirmed_prior", false)) {
      return nlohmann::json{{"keep", true}, {"action", "keep_confirmed_prior"}};
    }
    const std::string prior = in.value("prior_status", "candidate");
    if (prior.empty() || prior == "picked" || prior == "gone") {
      return nlohmann::json{{"keep", false}, {"action", std::string("no_op_") + (prior.empty() ? "missing" : prior)}};
    }
    if (!in.value("service_ok", true)) {
      return nlohmann::json{{"keep", true}, {"action", "mark_gone_failed"}};
    }
    return nlohmann::json{{"keep", false}, {"action", "mark_gone"}};
  }

  // Called ONLY on mission_worker_ (never on the rclcpp::spin callback thread): waits briefly for any in-flight
  // minimal VLM candidate checks on open candidates, logs raw verdicts, and marks non-trash structures/noise "gone".
  void drain_candidate_checks(double wait_s)
  {
    if (wait_s > 0.0 && !abort_ && count_publishers("/gpt_action/candidate_check") > 0) {
      std::set<int> open_ids;
      for (const auto & t : registry()) {
        if (t.status == "candidate") {open_ids.insert(t.id);}
      }
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(wait_s);
      std::unique_lock<std::mutex> lk(cand_check_mutex_);
      while (!abort_ && std::chrono::steady_clock::now() < deadline) {
        const auto now_tp = std::chrono::steady_clock::now();
        bool any_inflight = false;
        for (auto it = pending_cand_keys_.begin(); it != pending_cand_keys_.end(); ) {
          const double age = std::chrono::duration<double>(now_tp - it->second.sent).count();
          if (age > 6.5) {
            it = pending_cand_keys_.erase(it);
          } else {
            if (open_ids.count(it->first.second) > 0) {any_inflight = true;}
            ++it;
          }
        }
        if (!any_inflight) {break;}
        cand_check_cv_.wait_for(lk, 60ms);
      }
    }

    std::vector<nlohmann::json> batch;
    std::string expected_run;
    std::map<int, CandCapSpot> cap_xy_snap;
    {
      std::lock_guard<std::mutex> lk(cand_check_mutex_);
      expected_run = active_cand_run_id_;
      batch.swap(cand_check_inbox_);
      cap_xy_snap = cand_capture_xy_;
    }
    if (batch.empty() || expected_run.empty()) {return;}

    std::map<int, std::string> working_status_by_id;
    std::map<int, std::array<double, 2>> pos_by_id;
    for (const auto & rt : registry()) {
      working_status_by_id[rt.id] = rt.status;
      pos_by_id[rt.id] = {rt.position.x, rt.position.y};
    }
    bool marked_any = false;
    for (const auto & msg : batch) {
      const std::string msg_run = msg.value("run_id", "");
      if (msg_run != expected_run) {continue;}
      uint64_t seq = 0;
      if (msg.contains("seq") && msg["seq"].is_number_unsigned()) {seq = msg["seq"].get<uint64_t>();}
      else if (msg.contains("seq") && msg["seq"].is_number_integer()) {seq = static_cast<uint64_t>(std::max<int64_t>(0, msg["seq"].get<int64_t>()));}
      const std::string label = msg.value("label", "");
      const std::string frame = msg.value("frame", "");
      const double req_s = msg.value("request_s", 0.0);
      for (const auto & it : msg["items"]) {
        if (!it.is_object() || !it.contains("id") || !it["id"].is_number_integer()) {continue;}
        const int id = it["id"].get<int>();
        if (id < 0) {continue;}
        const std::string st = (it.contains("status") && it["status"].is_string()) ? it["status"].get<std::string>() : "unclear";
        const std::string cat = (it.contains("category") && it["category"].is_string()) ? it["category"].get<std::string>() : "none";
        const std::string reason = (it.contains("reason") && it["reason"].is_string()) ? it["reason"].get<std::string>() : "";

        double tx = 0.0, ty = 0.0;
        bool has_pos = false;
        std::string cur_status;
        if (const auto sit = working_status_by_id.find(id); sit != working_status_by_id.end()) {
          cur_status = sit->second;
        }
        if (const auto pit = pos_by_id.find(id); pit != pos_by_id.end()) {
          tx = pit->second[0];
          ty = pit->second[1];
          has_pos = true;
        }
        if (const auto cit = cap_xy_snap.find(id); cit != cap_xy_snap.end() && cit->second.valid) {
          tx = cit->second.x;
          ty = cit->second.y;
          has_pos = true;
        }
        const bool confirmed_prior = (vlm_confirmed_ids_.count(id) > 0);
        const bool would_attempt_mark =
          (st == "not_trash") && !confirmed_prior &&
          !(cur_status.empty() || cur_status == "picked" || cur_status == "gone");
        bool svc_ok = true;
        if (would_attempt_mark) {
          svc_ok = mark_target(id, "gone");
          if (svc_ok) {
            working_status_by_id[id] = "gone";
            marked_any = true;
            if (has_pos) {
              vlm_rejected_spots_.push_back({tx, ty});
            }
          }
        } else if (st == "trash") {
          vlm_confirmed_ids_.insert(id);
          const int type_tag = known_trash_type_tag(cat);
          if (type_tag >= 0) {target_type_tags_[id] = type_tag;}
        }

        const nlohmann::json in = {
          {"run_id", msg_run},
          {"seq", seq},
          {"id", id},
          {"label", label},
          {"frame", frame},
          {"status", st},
          {"category", cat},
          {"reason", reason},
          {"prior_status", cur_status},
          {"confirmed_prior", confirmed_prior},
          {"service_ok", svc_ok}
        };
        const auto out = candidate_check_decision(in);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "candidate #" << id << " (" << label << ", " << req_s << " s): status=" << st
            << " category=" << cat << " prior=" << (cur_status.empty() ? "missing" : cur_status)
            << " -> " << out.value("action", "")
            << " (" << reason << ") | cand_check="
            << nlohmann::json{{"in", in}, {"out", out}}.dump();
        emit_event("VLM_SELECT", oss.str());
      }
    }
    if (marked_any) {
      std::this_thread::sleep_for(120ms);   // let updated /trash_search_node/targets arrive
    }
  }

  bool has_pending_candidate_check(int id)
  {
    std::lock_guard<std::mutex> lk(cand_check_mutex_);
    for (const auto & kv : pending_cand_keys_) {
      if (kv.first.second == id) {return true;}
    }
    return false;
  }

  bool near_vlm_rejected_spot(const factrio_interfaces::msg::TrashTarget & t)
  {
    if (vlm_confirmed_ids_.count(t.id) > 0 || has_pending_candidate_check(t.id)) {return false;}
    for (const auto & sp : vlm_rejected_spots_) {
      if (std::hypot(t.position.x - sp[0], t.position.y - sp[1]) <= 0.075) {return true;}
    }
    return false;
  }

  std::optional<factrio_interfaces::msg::TrashTarget> next_target()
  {
    drain_candidate_checks(4.5);
    double rx = 0, ry = 0, ryaw = 0;
    map_pose(rx, ry, ryaw);
    std::vector<factrio_interfaces::msg::TrashTarget> due;
    const auto reg = registry();
    for (const auto & t : reg) {
      if (target_due(t) && t.n_obs >= pick_min_obs_ && !near_given_up(t, reg)) {
        if (skip_if_bin(t)) {continue;}
        if (near_vlm_rejected_spot(t)) {
          mark_target(t.id, "gone");
          emit_event("VLM_SELECT", "target #" + std::to_string(t.id) +
            ": within 75 mm of a VLM-rejected non-trash structure -> gone");
          continue;
        }
        auto t_adj = t;
        if (const auto it_xy = target_gpt_xy_.find(t_adj.id);
          it_xy != target_gpt_xy_.end() &&
          std::hypot(it_xy->second[0] - t_adj.position.x, it_xy->second[1] - t_adj.position.y) <= 0.08)
        {
          t_adj.position.x = it_xy->second[0];
          t_adj.position.y = it_xy->second[1];
        }
        due.push_back(t_adj);
      }
    }
    if (due.empty()) {return std::nullopt;}
    auto straight = [&](const factrio_interfaces::msg::TrashTarget & t) {
        return std::hypot(t.position.x - rx, t.position.y - ry);
      };
    const bool by_path = select_by_path_ && !skip_nav_ && due.size() > 1;
    if (by_path && !path_client_->wait_for_action_server(2s)) {
      emit_event("SEARCH", "ComputePathToPose unavailable: next target by straight line");
    }
    const bool planner = by_path && path_client_->action_server_is_ready();
    // rank key: (not on the bin route, no plan, metres) -> trash on the way to the bins first, then plans by plan
    // length, then the rest by straight line
    // the trash that shut the way to a bin (deliver_item set the carried item aside for it) comes first
    if (priority_target_id_ >= 0) {
      for (const auto & t : due) {
        if (t.id == priority_target_id_) {
          emit_event("SEARCH", "next target #" + std::to_string(t.id) + ": " + priority_reason_);
          return t;
        }
      }
      priority_target_id_ = -1;   // picked / gone / failed meanwhile
    }
    std::optional<factrio_interfaces::msg::TrashTarget> best;
    std::tuple<bool, bool, bool, bool, double> best_key{true, true, true, true, 1e9};
    std::string log;
    struct Entry {const factrio_interfaces::msg::TrashTarget * t; double d; std::optional<std::pair<double, double>> plan;
      bool route;};
    std::vector<Entry> entries;
    double shortest = 1e9;
    double min_straight = 1e9;
    for (const auto & t : due) {
      if (abort_) {return std::nullopt;}
      const double d_now = straight(t);
      const auto plan = planner ? approach_plan_m(t, rx, ry) : std::nullopt;
      if (deferred_fails_at(t.position.x, t.position.y) == 0) {
        min_straight = std::min(min_straight, d_now);
        if (plan) {shortest = std::min(shortest, plan->second);}
      }
      if (plan) {
        planned_dir_[t.id] = std::atan2(t.position.y - ry, t.position.x - rx) + plan->first * M_PI / 180.0;
      } else {
        planned_cand_.erase(t.id);
      }
      entries.push_back({&t, d_now, plan, blocks_bin_route(t.position.x, t.position.y)});
    }
    for (const auto & e : entries) {
      const auto & t = *e.t;
      const double d = e.d;
      const auto & plan = e.plan;
      // P1: set-down failed-delivery items wait until all other open items have been tried first (overrides BIN ROUTE!)
      const bool deferred = deferred_fails_at(t.position.x, t.position.y) > 0;
      // Never jump past a nearby target (< 0.65 m straight ahead) for a distant bin-apron item
      const bool skips_nearby = (min_straight < 0.65 && d > min_straight + 0.15);
      const bool route = !deferred && !skips_nearby && e.route &&
        (!planner || (plan && plan->second <= shortest + bin_route_detour_max_m_));
      const bool dup = dup_of_.count(t.id) > 0;   // duplicate suspects after every other target
      const std::tuple<bool, bool, bool, bool, double> key{deferred, dup, !route, !plan, plan ? plan->second : d};
      char buf[128];
      if (plan) {
        std::snprintf(buf, sizeof(buf), "%s#%d %s%s%splan %.0f mm (dir %+.0f deg) straight %.0f mm", log.empty() ? "" : "; ",
          t.id, deferred ? "DEFERRED " : "", dup ? "DUP? " : "",
          route ? "BIN ROUTE " : (e.route && !deferred ? "bin route (detour) " : ""), plan->second * 1000,
          plan->first, d * 1000);
      } else {
        std::snprintf(buf, sizeof(buf), "%s#%d %s%s%s%sstraight %.0f mm", log.empty() ? "" : "; ", t.id,
          deferred ? "DEFERRED " : "", dup ? "DUP? " : "", route ? "BIN ROUTE " : "", planner ? "no plan, " : "", d * 1000);
      }
      log += buf;
      if (key < best_key) {
        best_key = key;
        best = t;
      }
    }
    // A deferred delivery item must not outrank a confirmed pickup blockage. Inspect the
    // reserved approach only when the selected target has no executable approach plan.
    if (planner && best) {
      const auto entry = std::find_if(entries.begin(), entries.end(),
        [&](const Entry & e) {return e.t->id == best->id;});
      if (entry != entries.end() && !entry->plan) {
        queue_pick_blocker(*best);
        for (const auto & t : due) {
          if (t.id == priority_target_id_) {return t;}
        }
      }
    }
    if (due.size() > 1) {
      emit_event("SEARCH", "next target #" + std::to_string(best->id) + " (" +
        (planner ? "shortest plan" : "straight line") + "): " + log);
    }
    return best;
  }

  // long axis (map) of a lying, elongated target: measured at look, else the search footprint; nullopt =
  // standing / round (any direction works)
  std::optional<double> target_axis(const factrio_interfaces::msg::TrashTarget & t) const
  {
    const auto it = target_axis_.find(t.id);
    if (it != target_axis_.end()) {return it->second;}
    if (target_upright_.count(t.id)) {return std::nullopt;}
    // Rectangular upright cartons / flat bottles (e.g. 58x49 mm matcha carton) in VLA mode align along `yaw_rad`
    // (`expert_8d_planner.py:152-156`) so the 62 mm jaws span `minor_width_m` instead of clipping the wide face!
    if (pick_backend_ == "vla" && t.height_m > axis_approach_max_h_m_ &&
      t.length_m >= 0.056 && (t.length_m - t.width_m) >= 0.007)
    {
      return t.yaw_rad;
    }
    if (t.height_m > axis_approach_max_h_m_ || t.length_m < axis_approach_min_len_m_) {return std::nullopt;}
    return t.yaw_rad;
  }

  // approach directions as offsets from the robot->target bearing, in the order approach_target() tries
  // them: lying elongated target -> along its axis (the end facing the robot first), else
  // pick_nav_angles_deg; within that, goals that already clear the other trash first
  std::vector<double> approach_angles(const factrio_interfaces::msg::TrashTarget & t, double rx, double ry)
  {
    const double tx = t.position.x, ty = t.position.y;
    const double base = std::atan2(ty - ry, tx - rx);
    std::vector<double> offs;
    if (const auto axis = target_axis(t)) {
      double near_end = *axis, far_end = *axis + M_PI;   // the end the robot already faces first
      if (std::abs(std::remainder(far_end - base, 2.0 * M_PI)) < std::abs(std::remainder(near_end - base, 2.0 * M_PI))) {
        std::swap(near_end, far_end);
      }
      // Both ends can be grasped: park on the side farther from walls / obstacles (more room to turn and back
      // out), unless that side is a long way round: its Nav2 plan longer than the near side's by more than
      // axis_end_detour_max_m (or no plan) keeps the near side. Within axis_end_clearance_tie_m the end the
      // robot already faces stays first.
      const double reach = circ_radius_m_ + 0.35;
      const double nx = tx - pick_nav_standoff_m_ * std::cos(near_end), ny = ty - pick_nav_standoff_m_ * std::sin(near_end);
      const double fx = tx - pick_nav_standoff_m_ * std::cos(far_end), fy = ty - pick_nav_standoff_m_ * std::sin(far_end);
      const double c_near = lethal_clearance(nx, ny, reach), c_far = lethal_clearance(fx, fy, reach);
      if (c_far > c_near + axis_end_clearance_tie_m_) {
        const auto l_near = plan_length_m(nx, ny, near_end), l_far = plan_length_m(fx, fy, far_end);
        // a long way round = the far end's plan is detour_max longer, or only the near end has a plan; no plan to
        // either end (planner busy / timed out) says nothing about the detour -> the roomier end
        const bool detour = l_near && (!l_far || *l_far > *l_near + axis_end_detour_max_m_);
        char buf[260];
        std::snprintf(buf, sizeof(buf), "target #%d: axis end with more room %.0f vs %.0f mm to the nearest wall / "
          "obstacle, plan %.2f vs %.2f m -> %s", t.id, c_far * 1000, c_near * 1000, l_far ? *l_far : -1.0,
          l_near ? *l_near : -1.0, detour ? "too far round, near end first" : "roomier end first");
        emit_event("NAV", buf);
        if (!detour) {std::swap(near_end, far_end);}
      }
      for (double end : {near_end, far_end}) {
        for (double d : axis_approach_offsets_deg_) {
          offs.push_back(std::remainder(end + d * M_PI / 180.0 - base, 2.0 * M_PI) * 180.0 / M_PI);
        }
      }
    } else {
      offs = pick_nav_angles_deg_;
    }
    const auto discs = trash_discs(t.id);
    std::vector<double> angles, later;
    for (double off_deg : offs) {
      const double a = base + off_deg * M_PI / 180.0;
      const bool hit = rotation_hit(discs, tx - pick_nav_standoff_m_ * std::cos(a),
          ty - pick_nav_standoff_m_ * std::sin(a)) != nullptr;
      (hit ? later : angles).push_back(off_deg);
    }
    angles.insert(angles.end(), later.begin(), later.end());
    return angles;
  }

  // gpt_action's measured object (base_link, robot standing still) -> target position / long axis in the map
  void update_target_from_gpt(factrio_interfaces::msg::TrashTarget & t)
  {
    double rx, ry, ryaw;
    if (gpt_object_.empty() || !map_pose(rx, ry, ryaw)) {return;}
    const double bx = gpt_object_.value("footprint_x_m", gpt_object_.value("x_m", 0.0));
    const double by = gpt_object_.value("footprint_y_m", gpt_object_.value("y_m", 0.0));
    t.position.x = rx + std::cos(ryaw) * bx - std::sin(ryaw) * by;
    t.position.y = ry + std::sin(ryaw) * bx + std::cos(ryaw) * by;
    if (gpt_object_.contains("height_m") && gpt_object_["height_m"].is_number() &&
      gpt_object_["height_m"].get<double>() > 0.02)
    {
      t.height_m = static_cast<float>(gpt_object_["height_m"].get<double>());
    }
    const char * ax_key = gpt_object_.contains("reapproach_axis_yaw_rad") ?
      "reapproach_axis_yaw_rad" : "axis_yaw_rad";
    const bool has_ax = gpt_object_.contains(ax_key) && gpt_object_.at(ax_key).is_number();
    if (has_ax) {
      double a = std::remainder(gpt_object_.at(ax_key).get<double>() + ryaw, M_PI);
      target_axis_[t.id] = a <= -M_PI / 2.0 ? a + M_PI : a;
    }
    if (gpt_object_.contains("upright") && gpt_object_["upright"].is_boolean() && gpt_object_["upright"].get<bool>()) {
      target_upright_.insert(t.id);
      target_lying_.erase(t.id);
      if (!has_ax) {target_axis_.erase(t.id);}
    } else if (gpt_object_.value("gpt_posture", "") == "lying") {
      target_lying_.insert(t.id);
      target_upright_.erase(t.id);
    }
    target_gpt_xy_[t.id] = {t.position.x, t.position.y};
    // Invalidate pre-planned search stop so re-approach / retry pass replans along the newly measured 3D axis & center!
    stop_plan_.erase(t.id);
    planned_cand_.erase(t.id);
    planned_dir_.erase(t.id);
  }

  struct ApproachCand
  {
    double nav_x{0.0};
    double nav_y{0.0};
    double park_x{0.0};
    double park_y{0.0};
    double yaw{0.0};        // Robot chassis heading in map [rad]
    double arm_ray{0.0};    // World direction from joint1 -> target [rad]
    double j1{0.0};         // Expected turret joint1 angle = wrap(arm_ray - yaw) [rad]
    double r_j1{0.282};     // Target distance from joint1 axis [m]
    double turn_cost{0.0};  // Chassis rotation penalty [m-equivalent]
    double axis_penalty{0.0}; // Soft penalty when falling back off unverified far-depth axis [m]
    bool side_reach{false}; // true = drive-by turret reach (`|j1| > 20 deg`), false = nose-on (`j1 ~ 0`)
  };

  // Builds both Drive-By Side-Reach (`joint1 = +-90 / +-66 deg`, keeping the chassis aligned with its straight
  // travel direction while only the arm turret rotates toward the item!) and Nose-On (`joint1 = 0 deg`) candidates,
  // ranked by total travel + chassis-rotation cost so the robot does not spin perpendicular unnecessarily.
  std::vector<ApproachCand> build_approach_cands(
    const factrio_interfaces::msg::TrashTarget & t, double rx, double ry, double ryaw)
  {
    const double tx = t.position.x, ty = t.position.y;
    // a target reached through the corridor hubs (NW bay from the east) is entered from the last hub: bearing, turns and
    // distance from there. From the robot (bin 30 dock) the bearing pointed +153 deg and the
    // candidates parked diagonally at the North partition corner (Nav2 stalled 260 s); straight in from the hub is
    // what the leg bank plans (NW items: stop due south, yaw +90 deg, all legs ok).
    if (const auto wps = corridor_waypoints_for(rx, ry, tx, ty); !wps.empty()) {
      const double px = wps.size() > 1 ? wps[wps.size() - 2][0] : rx;
      const double py = wps.size() > 1 ? wps[wps.size() - 2][1] : ry;
      rx = wps.back()[0];
      ry = wps.back()[1];
      ryaw = std::atan2(ry - py, rx - px);
    }
    const double base = std::atan2(ty - ry, tx - rx);
    const double dist_to_target = std::hypot(tx - rx, ty - ry);
    const auto discs = trash_discs(t.id);
    const bool upright = target_upright_.count(t.id) > 0 ||
      (t.height_m >= 0.085 && target_lying_.count(t.id) == 0);
    const double want_front = vla_want_standoff(t);
    const bool gpt_omni = (pick_backend_ == "gpt_action");
    const bool vla_omni = (pick_backend_ == "vla");
    const bool omni_turret = (gpt_omni || vla_omni);
    const double max_omni_j1_rad = 2.55;
    // Radius of `t`'s own circular TrashMarkLayer disc (unmarked to "approaching" before the final ApproachPoint glide)
    const double self_disc_r = std::max(0.045, 0.5 * std::max<double>(t.length_m, t.width_m)) + 0.035;
    // Unified omni-turret docking radius for both gpt_action/gemini_action and V7 VLA (`0.258 m` upright / `0.274 m` lying)
    const double r_j1_side = upright ? 0.258 : (omni_turret ? 0.274 : 0.302);
    const auto it_lost = target_pick_lost_.find(t.id);
    const bool allow_passby_side = (it_lost == target_pick_lost_.end() || it_lost->second == 0) &&
      (omni_turret || dist_to_target <= 0.72);

    std::vector<ApproachCand> raw;
    auto target_hits_chassis = [&](double bx, double by) {
        return (bx >= -0.220 && bx <= 0.095 && std::abs(by) <= 0.165) ||
               (std::abs(bx) <= 0.058 && std::abs(by) <= 0.192);
      };

    auto try_add_side = [&](double arm_ray_in, double j1_rel, bool require_straight_passby, double penalty = 0.0) {
        const double arm_ray = std::remainder(arm_ray_in, 2.0 * M_PI);
        const double yaw = std::remainder(arm_ray - j1_rel, 2.0 * M_PI);
        if (require_straight_passby && std::abs(std::remainder(yaw - ryaw, 2.0 * M_PI)) > 0.44) {
          return;
        }
        const double c = std::cos(yaw), s = std::sin(yaw);
        const double jx = tx - r_j1_side * std::cos(arm_ray);
        const double jy = ty - r_j1_side * std::sin(arm_ray);
        const double px = jx - arm_joint1_x_m_ * c;
        const double py = jy - arm_joint1_x_m_ * s;
        // At `(px, py)` `t` is already unmarked ("approaching"): ignore `t`'s own circular disc, check all real walls/LiDAR,
        // PLUS require >= 55 mm extra front-bumper wall clearance so side-reach never parks nose-first < 4 cm from a wall
        // where `bumper_guard` blocks the final glide (target_2 facing North wall at +97 deg, 3.3 cm)!
        if (footprint_wall_hit_except(px, py, yaw, tx, ty, self_disc_r)) {return;}
        if (footprint_wall_hit_except(px + 0.055 * c, py + 0.055 * s, yaw, tx, ty, self_disc_r)) {return;}
        if (footprint_hit(discs, px, py, yaw) != nullptr) {return;}
        if (bin_at(px, py, bin_skip_radius_m_ + 0.12) >= 0) {return;}
        const double bx_t = c * (tx - px) + s * (ty - py);
        const double by_t = -s * (tx - px) + c * (ty - py);
        if (target_hits_chassis(bx_t, by_t)) {return;}

        double chosen_nx = px, chosen_ny = py;
        bool found_pre = false;
        // Do NOT cut off `hypot(tx - nx, ty - ny) < 0.33`: `footprint_lethal_hit` checks the exact oriented footprint
        // against the live costmap (including `t`'s active TrashMarkLayer disc + dynamic dividers), preserving +-90 deg side reach!
        for (double back_m : {0.22, 0.16, 0.28, 0.12, 0.34}) {
          const double nx = px - back_m * c;
          const double ny = py - back_m * s;
          if (footprint_wall_hit(nx, ny, yaw) || footprint_lethal_hit(nx, ny, yaw, 0.01)) {continue;}
          if (footprint_hit(discs, nx, ny, yaw) != nullptr) {continue;}
          bool glide_ok = true;
          for (double u = 0.04; u <= back_m + 1e-6; u += 0.04) {
            const double gx = px - u * c, gy = py - u * s;
            if (footprint_wall_hit_except(gx, gy, yaw, tx, ty, self_disc_r) ||
              footprint_hit(discs, gx, gy, yaw) != nullptr)
            {
              glide_ok = false;
              break;
            }
            const double bx_u = c * (tx - gx) + s * (ty - gy);
            if (target_hits_chassis(bx_u, by_t)) {
              glide_ok = false;
              break;
            }
          }
          if (glide_ok) {
            chosen_nx = nx;
            chosen_ny = ny;
            found_pre = true;
            break;
          }
        }
        if (!found_pre) {return;}
        ApproachCand cand;
        cand.nav_x = chosen_nx;
        cand.nav_y = chosen_ny;
        cand.park_x = px;
        cand.park_y = py;
        cand.yaw = yaw;
        cand.arm_ray = arm_ray;
        cand.j1 = j1_rel;
        cand.r_j1 = r_j1_side;
        cand.axis_penalty = penalty;
        cand.side_reach = true;
        raw.push_back(cand);
      };

    auto try_add_front = [&](double a_in, double penalty = 0.0) {
        const double a = std::remainder(a_in, 2.0 * M_PI);
        const double c = std::cos(a), s = std::sin(a);
        const double px = tx - want_front * c;
        const double py = ty - want_front * s;
        if (footprint_wall_hit_except(px, py, a, tx, ty, self_disc_r)) {return;}
        if (footprint_hit(discs, px, py, a) != nullptr) {return;}
        if (bin_at(px, py, bin_skip_radius_m_ + 0.12) >= 0) {return;}
        // Symmetric pre-stop collision check at `(nx, ny)` against live costmap (rejects divider-corner traps before Nav2!)
        double chosen_nx = 0.0, chosen_ny = 0.0;
        bool found_pre = false;
        for (double nav_s : {pick_nav_standoff_m_, 0.40, 0.34}) {
          if (nav_s <= want_front + 0.05) {continue;}
          const double nx = tx - nav_s * c;
          const double ny = ty - nav_s * s;
          if (footprint_wall_hit(nx, ny, a) || footprint_lethal_hit(nx, ny, a, 0.01)) {continue;}
          if (footprint_hit(discs, nx, ny, a) != nullptr) {continue;}
          bool glide_ok = true;
          const double span = nav_s - want_front;
          for (double u = 0.04; u <= span + 1e-6; u += 0.04) {
            const double gx = px - u * c, gy = py - u * s;
            if (footprint_wall_hit_except(gx, gy, a, tx, ty, self_disc_r) ||
              footprint_hit(discs, gx, gy, a) != nullptr)
            {
              glide_ok = false;
              break;
            }
          }
          if (glide_ok) {
            chosen_nx = nx;
            chosen_ny = ny;
            found_pre = true;
            break;
          }
        }
        if (!found_pre) {return;}
        ApproachCand cand;
        cand.nav_x = chosen_nx;
        cand.nav_y = chosen_ny;
        cand.park_x = px;
        cand.park_y = py;
        cand.yaw = a;
        cand.arm_ray = a;
        cand.j1 = 0.0;
        cand.r_j1 = want_front - arm_joint1_x_m_;
        cand.axis_penalty = penalty;
        cand.side_reach = false;
        raw.push_back(cand);
      };

    // 1) Full 360-deg continuous turret sampling (`0, +-18, +-36, +-54, +-72, +-90, +-108, +-126, +-144 deg`)
    //    around the valid grasp ray(s), so the planner naturally picks whatever angle (front, gentle diagonal,
    //    steep diagonal, sideways, or rear-diagonal) requires the LEAST chassis rotation!
    const auto axis_opt = target_axis(t);
    const bool axis_from_gpt = (target_axis_.find(t.id) != target_axis_.end());
    if (axis_opt) {
      for (double off_deg : approach_angles(t, rx, ry)) {
        try_add_front(base + off_deg * M_PI / 180.0);
      }
      if (omni_turret && allow_passby_side) {
        static constexpr double kOmniJ1Deg[] = {
          18.0, -18.0, 36.0, -36.0, 54.0, -54.0, 72.0, -72.0,
          90.0, -90.0, 108.0, -108.0, 126.0, -126.0, 144.0, -144.0};
        for (double end_base : {*axis_opt, *axis_opt + M_PI}) {
          for (double ray_off : {0.0, 0.24, -0.24}) {
            const double ray_pen = (ray_off == 0.0) ? 0.0 : (axis_from_gpt ? 0.45 : 0.14);
            const double end = end_base + ray_off;
            for (double j1_deg : kOmniJ1Deg) {
              const double j1_rad = j1_deg * M_PI / 180.0;
              if (std::abs(j1_rad) > max_omni_j1_rad + 1e-6) {continue;}
              try_add_side(end, j1_rad, false, ray_pen);
            }
            for (double h : {ryaw, base}) {
              const double j1_exact = std::remainder(end - h, 2.0 * M_PI);
              if (std::abs(j1_exact) >= 0.22 && std::abs(j1_exact) <= max_omni_j1_rad) {
                try_add_side(end, j1_exact, false, ray_pen);
              }
            }
          }
        }
      } else {
        const double min_front_turn = std::min(
          std::abs(std::remainder(*axis_opt - ryaw, 2.0 * M_PI)),
          std::abs(std::remainder(*axis_opt + M_PI - ryaw, 2.0 * M_PI)));
        if (allow_passby_side && min_front_turn >= 0.96) {
          for (double end : {*axis_opt, *axis_opt + M_PI}) {
            for (double j1_rel : {M_PI / 2.0, -M_PI / 2.0}) {
              try_add_side(end, j1_rel, true);
            }
          }
        }
      }
    }
    // 2) Upright / compact items OR open-angle fallback when far-range depth `yaw_deg` is unverified by GPT (e.g. transparent
    //    PET stereo scatter): fallback candidates carry `+0.85 m` soft penalty so axis-aligned candidates always go first!
    //    For upright items (h >= 85 mm, e.g. standing carton/can), grasp is omni-directional in azimuth while diagonal side-reach
    //    (|joint1| ~ 30..50 deg at z=50 mm) intersects the Waffle Pi front wheel keepout: prefer straight-in front poses (`joint1 ~ 0`)
    //    sampled every 15..25 deg around 360 deg so the robot stops straight along its arrival direction without spinning!
    const bool add_open_fallback = !axis_opt.has_value() || upright || raw.empty() || (omni_turret && !axis_from_gpt);
    if (add_open_fallback) {
      const double fb_pen = (axis_opt.has_value() && !upright && !raw.empty()) ? 0.85 : 0.0;
      for (double off_deg : {0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 65.0, -65.0,
                             90.0, -90.0, 115.0, -115.0, 140.0, -140.0, 160.0, -160.0, 180.0})
      {
        try_add_front(base + off_deg * M_PI / 180.0, fb_pen);
      }
      // Also allow exact current-heading straight-in front arrival if obstacle-free
      try_add_front(ryaw, fb_pen);
      if ((!upright && omni_turret) || raw.empty()) {
        for (double h_off_deg : {0.0, 20.0, -20.0, 45.0, -45.0}) {
          const double h = base + h_off_deg * M_PI / 180.0;
          for (double j1_deg : {25.0, -25.0, 45.0, -45.0, 68.0, -68.0, 90.0, -90.0}) {
            const double j1_rel = j1_deg * M_PI / 180.0;
            try_add_side(h + j1_rel, j1_rel, false, fb_pen);
          }
        }
        for (double h : {ryaw, 0.0, -0.35, 0.35, M_PI / 2.0, -M_PI / 2.0}) {
          for (double j1_deg : {30.0, -30.0, 60.0, -60.0, 90.0, -90.0}) {
            const double j1_rel = j1_deg * M_PI / 180.0;
            try_add_side(h + j1_rel, j1_rel, false, fb_pen);
          }
        }
      }
    }

    // Deduplicate nearby `(park_x, park_y, yaw)` poses and rank by TOTAL chassis rotation (depart + arrival hook +
    // post-pick bin direction) so the robot glides straight in at whatever front/diagonal/side angle turns the base least!
    std::vector<ApproachCand> uniq;
    const double j1_weight = omni_turret ? 0.05 : 0.22;
    for (auto & c : raw) {
      bool dup = false;
      for (const auto & u : uniq) {
        if (c.side_reach == u.side_reach &&
          std::hypot(c.park_x - u.park_x, c.park_y - u.park_y) < 0.045 &&
          std::abs(std::remainder(c.yaw - u.yaw, 2.0 * M_PI)) < 0.16)
        {
          dup = true;
          break;
        }
      }
      if (dup) {continue;}
      const double travel_dir = (std::hypot(c.park_x - rx, c.park_y - ry) > 0.10) ?
        std::atan2(c.park_y - ry, c.park_x - rx) : ryaw;
      const double depart_turn = std::abs(std::remainder(travel_dir - ryaw, 2.0 * M_PI));
      const double hook_turn = std::abs(std::remainder(c.yaw - travel_dir, 2.0 * M_PI));
      const double to_bins_dir = std::atan2(0.32 - c.park_y, 1.45 - c.park_x);
      const double post_turn = omni_turret ? std::abs(std::remainder(to_bins_dir - c.yaw, 2.0 * M_PI)) : 0.0;
      // room around the body at the Nav2 stop, the leg bank's stop rule (tools/leg_bank: the approach direction with
      // the most wall room; 512/512 legs ok). Without it the turn terms parked target #2 (-143, 1045) mm at +123 deg,
      // 9 cm off the North partition corner (Nav2 stalled 260 s); +90 deg has 22 cm.
      // a stop the approach controller reaches straight (short leg, no Nav2) needs no room for Nav2: with the term the
      // start pose's +18 deg side reach 0.2 m away lost to a +36 deg one behind a depart turn
      // (Nav2 stalled twice beside the start)
      const bool short_leg = short_leg_direct_m_ > 0.0 &&
        std::hypot(c.nav_x - rx, c.nav_y - ry) <= short_leg_direct_m_;
      const double room = short_leg ? stop_room_max_m_ : stop_room(c.nav_x, c.nav_y, c.yaw);
      c.turn_cost =
        0.46 * hook_turn +
        0.26 * depart_turn +
        0.15 * post_turn +
        j1_weight * std::abs(c.j1) +
        stop_room_weight_ * (stop_room_max_m_ - room) +
        c.axis_penalty;
      uniq.push_back(c);
    }

    auto score_of = [&](const ApproachCand & c) {
        const bool hit = rotation_hit(discs, c.nav_x, c.nav_y) != nullptr ||
          (c.side_reach && rotation_hit(discs, c.park_x, c.park_y) != nullptr);
        const double d = std::hypot(c.nav_x - rx, c.nav_y - ry) +
          std::hypot(c.park_x - c.nav_x, c.park_y - c.nav_y) + c.turn_cost + (hit ? 5.0 : 0.0);
        return d;
      };
    std::stable_sort(uniq.begin(), uniq.end(), [&](const ApproachCand & a, const ApproachCand & b) {
        return score_of(a) < score_of(b);
      });
    return uniq;
  }

  // free room [m] around the body at (x, y, yaw): largest pad in 0..stop_room_max_m (2 cm steps) with no lethal cell
  double stop_room(double x, double y, double yaw)
  {
    double best = 0.0;
    for (double pad = 0.02; pad <= stop_room_max_m_ + 1e-6; pad += 0.02) {
      if (footprint_lethal_hit(x, y, yaw, pad)) {break;}
      best = pad;
    }
    return best;
  }

  // free room [m] around the body along the straight glide nav -> park at the candidate's heading (lethal cells, this
  // target drawn): largest pad in 0..10 cm that stays clear; -1 = the body itself hits at some point
  double approach_clearance(const ApproachCand & c)
  {
    auto clear = [&](double pad) {
        const double d = std::hypot(c.park_x - c.nav_x, c.park_y - c.nav_y);
        for (double s = 0.0; s <= d + 1e-9; s += 0.03) {
          const double f = d > 1e-6 ? s / d : 0.0;
          if (footprint_lethal_hit(c.nav_x + f * (c.park_x - c.nav_x), c.nav_y + f * (c.park_y - c.nav_y), c.yaw, pad)) {
            return false;
          }
        }
        return !footprint_lethal_hit(c.park_x, c.park_y, c.yaw, pad);
      };
    if (!clear(0.0)) {return -1.0;}
    double best = 0.0;
    for (double pad = 0.02; pad <= 0.1001; pad += 0.02) {
      if (!clear(pad)) {break;}
      best = pad;
    }
    return best;
  }

  // Nav2 global plan from the robot to the best approach candidate of `t` (comparing up to top 5 candidates
  // by actual Nav2 path + glide + chassis turn cost so straight pass-by side-reach beats 90-deg perpendicular turns):
  // {direction offset [deg], effective plan length [m]}; nullopt = no direction planned
  std::optional<std::pair<double, double>> approach_plan_m(
    const factrio_interfaces::msg::TrashTarget & t, double rx, double ry)
  {
    double px = rx, py = ry, pyaw = 0.0;
    if (!map_pose(px, py, pyaw)) {pyaw = std::atan2(t.position.y - ry, t.position.x - rx);}
    const double base = std::atan2(t.position.y - ry, t.position.x - rx);
    const auto cands = build_approach_cands(t, rx, ry, pyaw);
    std::optional<ApproachCand> best_c;
    double best_cost = 1e9;
    double best_raw_len = 0.0;
    size_t checked = 0;
    for (const auto & c : cands) {
      if (abort_) {return std::nullopt;}
      if (checked >= 8 && best_c.has_value()) {break;}
      ++checked;
      if (const auto len = plan_length_m(c.nav_x, c.nav_y, c.yaw)) {
        const double glide = std::hypot(c.park_x - c.nav_x, c.park_y - c.nav_y);
        const double total = *len + glide + c.turn_cost;
        if (total < best_cost) {
          best_cost = total;
          best_raw_len = *len + glide;
          best_c = c;
        }
      }
    }
    if (best_c) {
      planned_cand_[t.id] = *best_c;
      const double off_deg = std::remainder(best_c->yaw - base, 2.0 * M_PI) * 180.0 / M_PI;
      return std::make_pair(off_deg, best_raw_len);
    }
    return std::nullopt;
  }

  // the stop decided after the search when the target has not moved (> 6 cm), else a new one (kept as the plan)
  std::optional<std::pair<double, double>> planned_or_new(const factrio_interfaces::msg::TrashTarget & t, double rx,
    double ry)
  {
    if (const auto it = stop_plan_.find(t.id); it != stop_plan_.end() &&
      std::hypot(it->second.tx - t.position.x, it->second.ty - t.position.y) <= 0.06)
    {
      const auto & c = it->second.c;
      const auto len = approach_clearance(c) >= 0.0 ? plan_length_m(c.nav_x, c.nav_y, c.yaw) : std::nullopt;
      if (!len) {
        emit_event("SEARCH", "STOP PLAN #" + std::to_string(t.id) + ": planned stop no longer passes (body or path) "
          "-> choosing again");
      } else {
        planned_cand_[t.id] = c;
        const double base = std::atan2(t.position.y - ry, t.position.x - rx);
        return std::make_pair(std::remainder(c.yaw - base, 2.0 * M_PI) * 180.0 / M_PI,
          *len + std::hypot(c.park_x - c.nav_x, c.park_y - c.nav_y));
      }
    }
    const auto plan = approach_plan_m(t, rx, ry);
    if (plan) {
      if (const auto pc = planned_cand_.find(t.id); pc != planned_cand_.end()) {
        stop_plan_[t.id] = {pc->second, t.position.x, t.position.y};
      }
    }
    return plan;
  }

  // Right after the search: decide every open target's stop now (nose-on first, side reach only when cheaper by
  // more than side_reach_penalty_m) and log it, so the run follows one plan made from the full picture
  void plan_all_stops()
  {
    double rx = 0, ry = 0, ryaw = 0;
    if (!map_pose(rx, ry, ryaw) || !path_client_->action_server_is_ready()) {return;}
    for (const auto & t : registry()) {
      if (abort_) {return;}
      if (t.status != "candidate" || bin_at(t.position.x, t.position.y) >= 0) {continue;}
      stop_plan_.erase(t.id);
      const auto plan = planned_or_new(t, rx, ry);
      char buf[240];
      if (const auto it = stop_plan_.find(t.id); plan && it != stop_plan_.end()) {
        const auto & c = it->second.c;
        std::snprintf(buf, sizeof(buf), "STOP PLAN #%d (%.0f, %.0f) mm: %s, Nav2 goal (%.0f, %.0f) mm %.0f deg, park "
          "(%.0f, %.0f) mm, joint1 %+.0f deg, plan %.0f mm", t.id, t.position.x * 1000, t.position.y * 1000,
          c.side_reach ? "side reach" : "nose-on", c.nav_x * 1000, c.nav_y * 1000, c.yaw * 180 / M_PI,
          c.park_x * 1000, c.park_y * 1000, c.j1 * 180 / M_PI, plan->second * 1000);
        emit_event("SEARCH", buf);
        std::snprintf(buf, sizeof(buf), "STOP PLAN #%d candidates:", t.id);
        emit_event("SEARCH", std::string(buf) + " " + last_cand_table_);
        continue;
      } else {
        std::snprintf(buf, sizeof(buf), "STOP PLAN #%d (%.0f, %.0f) mm: no reachable stop from here",
          t.id, t.position.x * 1000, t.position.y * 1000);
      }
      emit_event("SEARCH", buf);
    }
  }

  // Right after the search: GPT posture per candidate (tools/target_pose/target_pose_gpt.py). Lying with an axis ->
  // target_axis_ (the same slot the look's gpt_action measurement fills later); standing -> any heading. The look
  // still re-measures before the grasp.
  void ask_target_poses()
  {
    if (target_pose_wait_s_ <= 0.0 || !pose_req_pub_) {return;}
    std::vector<int> ids;
    for (const auto & t : registry()) {
      if (t.status == "candidate" && bin_at(t.position.x, t.position.y) < 0) {ids.push_back(t.id);}
    }
    if (ids.empty()) {return;}
    {
      std::lock_guard<std::mutex> lock(pose_mutex_);
      pose_results_.clear();
    }
    std_msgs::msg::String req;
    req.data = nlohmann::json({{"ids", ids}}).dump();
    pose_req_pub_->publish(req);
    const auto timer = ros_timer();
    std::set<int> got;
    while (!abort_ && got.size() < ids.size() && !timer.expired(target_pose_wait_s_)) {
      std::vector<std::string> batch;
      {
        std::lock_guard<std::mutex> lock(pose_mutex_);
        batch.swap(pose_results_);
      }
      for (const auto & raw : batch) {
        try {
          const auto j = nlohmann::json::parse(raw);
          const int id = j.value("id", -1);
          if (id < 0 || got.count(id)) {continue;}
          // a failed query (e.g. no frame showed it yet) is asked again by the node with newer frames: keep waiting
          if (j.contains("error") && !timer.expired(0.7 * target_pose_wait_s_)) {continue;}
          got.insert(id);
          const std::string posture = j.value("posture", std::string("unknown"));
          char buf[260];
          if (posture == "lying" && j.contains("axis_yaw_map") && j["axis_yaw_map"].is_number()) {
            target_axis_[id] = j["axis_yaw_map"].get<double>();
            target_lying_.insert(id);
            target_upright_.erase(id);
          } else if (posture == "standing") {
            target_upright_.insert(id);
            target_lying_.erase(id);
            target_axis_.erase(id);
          }
          std::snprintf(buf, sizeof(buf), "POSE_GPT #%d: %s %s, axis %s, depth yaw %.0f deg, range %.2f m, crop %s%s",
            id, j.value("class", std::string("?")).c_str(), posture.c_str(),
            (j.contains("axis_yaw_map") && j["axis_yaw_map"].is_number()) ?
            (std::to_string(std::lround(j["axis_yaw_map"].get<double>() * 180 / M_PI)) + " deg").c_str() : "-",
            j.value("depth_yaw_map", 0.0) * 180 / M_PI, j.value("range_m", 0.0),
            j.value("crop", std::string("-")).c_str(),
            j.contains("error") ? (" error " + j["error"].get<std::string>()).c_str() : "");
          emit_event("SEARCH", buf);
        } catch (const std::exception &) {}
      }
      std::this_thread::sleep_for(100ms);
    }
    if (got.size() < ids.size()) {
      emit_event("SEARCH", "POSE_GPT: " + std::to_string(got.size()) + "/" + std::to_string(ids.size()) +
        " answered in " + std::to_string(std::lround(target_pose_wait_s_)) + " s; the rest use the depth footprint");
    }
  }

  // Nav2 global plan length [m] from the robot's current pose to (x, y, yaw); nullopt = no plan
  std::optional<double> plan_length_m(double x, double y, double yaw)
  {
    const auto poses = plan_poses(x, y, yaw);
    if (!poses) {return std::nullopt;}
    double len = 0.0;
    for (size_t i = 1; i < poses->size(); ++i) {
      len += std::hypot((*poses)[i].pose.position.x - (*poses)[i - 1].pose.position.x,
        (*poses)[i].pose.position.y - (*poses)[i - 1].pose.position.y);
    }
    return len;
  }

  // Nav2 global plan (map frame) from the robot's current pose to (x, y, yaw); nullopt = no plan
  std::optional<std::vector<geometry_msgs::msg::PoseStamped>> plan_poses(double x, double y, double yaw)
  {
    ComputePathToPose::Goal goal;
    goal.goal.header.stamp = now();
    goal.goal.header.frame_id = "map";
    goal.goal.pose.position.x = x;
    goal.goal.pose.position.y = y;
    goal.goal.pose.orientation.z = std::sin(0.5 * yaw);
    goal.goal.pose.orientation.w = std::cos(0.5 * yaw);
    goal.use_start = false;   // from the robot's current pose
    auto gh_future = path_client_->async_send_goal(goal);
    if (gh_future.wait_for(std::chrono::duration<double>(select_plan_timeout_s_)) != std::future_status::ready) {
      return std::nullopt;
    }
    auto gh = gh_future.get();
    if (!gh) {return std::nullopt;}
    auto res_future = path_client_->async_get_result(gh);
    if (res_future.wait_for(std::chrono::duration<double>(select_plan_timeout_s_)) != std::future_status::ready) {
      path_client_->async_cancel_goal(gh);
      return std::nullopt;
    }
    const auto wrapped = res_future.get();
    if (wrapped.code != rclcpp_action::ResultCode::SUCCEEDED || !wrapped.result) {return std::nullopt;}
    if (wrapped.result->path.poses.empty()) {return std::nullopt;}
    return wrapped.result->path.poses;
  }

  // ------------------------------------------------------------------ exploration + blocked_until

  // Elapsed ROS time since construction (= Isaac /clock with use_sim_time, wall time on the robot). Motion waits
  // and motion timeouts use it; expired() also gives up after the wall cap so a stopped /clock cannot hang.
  struct RosTimer
  {
    rclcpp::Clock::SharedPtr clk;
    rclcpp::Time t0;
    std::chrono::steady_clock::time_point w0;
    double cap;
    double elapsed() const {return (clk->now() - t0).seconds();}
    double wall() const {return std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();}
    bool expired(double s) const {return elapsed() >= s || wall() >= cap * std::max(0.0, s) + 5.0;}
  };

  RosTimer ros_timer()
  {
    return RosTimer{get_clock(), get_clock()->now(), std::chrono::steady_clock::now(), sim_wall_cap_factor_};
  }

  // `seconds` of ROS time; abortable = return early on /mission/abort
  void sleep_ros(double seconds, bool abortable = false)
  {
    const auto t = ros_timer();
    while (!t.expired(seconds) && !(abortable && abort_)) {std::this_thread::sleep_for(10ms);}
  }

  void sleep_abortable(double seconds) {sleep_ros(seconds, true);}

  // ROS seconds per wall second over `window_s` of wall time (1 on the robot; Isaac: real-time factor)
  double measure_clock_rate(double window_s)
  {
    const auto r0 = get_clock()->now();
    const auto w0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::duration<double>(window_s));
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    return wall > 0.0 ? (get_clock()->now() - r0).seconds() / wall : 0.0;
  }

  // blocked_until bookkeeping in ROS time (sleep_abortable waits ROS time too)
  double ros_s() const {return now().seconds();}
  double ros_seconds_until(double until) const {return std::max(0.0, until - ros_s());}

  // targets still worth going for (found, not finished): candidate / blocked / approaching
  int open_targets()
  {
    int n = 0;
    const auto reg = registry();
    for (const auto & t : reg) {
      if (t.n_obs >= pick_min_obs_ && scan_confirmed(t) && !near_given_up(t, reg) &&
        (t.status == "candidate" || t.status == "blocked" || t.status == "approaching") &&
        bin_at(t.position.x, t.position.y) < 0)
      {
        ++n;
      }
    }
    return n;
  }

  // The three full-mission requirements are bin classes, not a raw count of depth blobs.
  int known_trash_type_tag(const std::string & label) const
  {
    const std::string s = ascii_lower(label);
    if (s == "can" || s == "can_body" || s.find("캔") != std::string::npos) {return tag_can_;}
    if (s == "pet" || s == "pet_bottle" || s == "pet_body" || s.find("페트") != std::string::npos) {
      return tag_pet_;
    }
    if (s == "carton" || s == "paper" || s == "paper_pack" || s.find("종이") != std::string::npos ||
      s.find("팩") != std::string::npos)
    {
      return tag_paper_;
    }
    // Rich close-range labels use the same vocabulary as target_tag_for_class().
    if (s.find("can") != std::string::npos || s.find("coke") != std::string::npos ||
      s.find("cola") != std::string::npos || s.find("soda") != std::string::npos)
    {
      return tag_can_;
    }
    if (s.find("pet") != std::string::npos || s.find("bottle") != std::string::npos ||
      s.find("plastic") != std::string::npos)
    {
      return tag_pet_;
    }
    if (s.find("carton") != std::string::npos || s.find("paper") != std::string::npos ||
      s.find("pack") != std::string::npos || s.find("tetra") != std::string::npos ||
      s.find("cardboard") != std::string::npos)
    {
      return tag_paper_;
    }
    return -1;
  }

  std::set<int> known_candidate_types()
  {
    std::set<int> types;
    const auto reg = registry();
    for (const auto & t : reg) {
      if (t.status != "candidate" && t.status != "blocked" && t.status != "approaching") {continue;}
      const auto it = target_type_tags_.find(t.id);
      if (it != target_type_tags_.end() && !near_given_up(t, reg) && bin_at(t.position.x, t.position.y) < 0) {
        types.insert(it->second);
      }
    }
    return types;
  }

  bool requires_all_trash_types() const
  {
    return require_all_trash_types_ && run_mode_ != "unit_eval";
  }

  int items_still_needed(int collected) const
  {
    if (!requires_all_trash_types()) {return std::max(0, target_trash_count_ - collected);}
    return std::max(0, 3 - static_cast<int>(delivered_type_tags_.size()));
  }

  bool mission_complete(int collected) const
  {
    if (!requires_all_trash_types()) {return collected >= target_trash_count_;}
    return delivered_type_tags_.count(tag_can_) && delivered_type_tags_.count(tag_pet_) &&
           delivered_type_tags_.count(tag_paper_);
  }

  int due_targets()
  {
    int n = 0;
    const auto reg = registry();
    for (const auto & t : reg) {
      if (t.n_obs >= pick_min_obs_ && target_due(t) && !near_given_up(t, reg) &&
        bin_at(t.position.x, t.position.y) < 0)
      {
        ++n;
      }
    }
    return n;
  }

  bool initial_search_ready(bool require_vlm_confirm)
  {
    drain_candidate_checks(0.0);
    std::set<int> types;
    int count = 0;
    const auto reg = registry();
    for (const auto & t : reg) {
      if (t.n_obs < pick_min_obs_ || !target_due(t) || near_given_up(t, reg) ||
        bin_at(t.position.x, t.position.y) >= 0 ||
        (require_vlm_confirm && !vlm_confirmed_ids_.count(t.id))) {continue;}
      ++count;
      if (const auto it = target_type_tags_.find(t.id); it != target_type_tags_.end()) {types.insert(it->second);}
    }
    return requires_all_trash_types() ?
      types.count(tag_can_) && types.count(tag_pet_) && types.count(tag_paper_) : count >= target_trash_count_;
  }

  int confirmed_due_targets(bool require_vlm_confirm)
  {
    int n = 0;
    const auto reg = registry();
    for (const auto & t : reg) {
      if (t.n_obs >= pick_min_obs_ && target_due(t) && !near_given_up(t, reg) &&
        bin_at(t.position.x, t.position.y) < 0 &&
        (!require_vlm_confirm || vlm_confirmed_ids_.count(t.id) > 0))
      {
        ++n;
      }
    }
    return n;
  }

  int orientation_retryable_targets()
  {
    int n = 0;
    for (const auto & t : registry()) {
      if (t.status == "skipped" &&
        orientation_skipped_ids_.count(t.id) > 0 &&
        orientation_retried_ids_.count(t.id) == 0 &&
        bin_at(t.position.x, t.position.y) < 0 &&
        t.n_obs >= pick_min_obs_ &&
        deferred_fails_at(t.position.x, t.position.y) < 2)
      {
        ++n;
      }
    }
    return n;
  }

  // Re-open `pick_bad_orientation`-skipped real targets at most once after all other candidates have been handled,
  // using the latest 3D axis (`target_axis_`) and footprint center (`target_gpt_xy_`) measured before the skip.
  bool reopen_orientation_skipped_targets(int need)
  {
    if (need <= 0 || stuck_ || abort_) {return false;}
    std::string reopened;
    for (const auto & t : registry()) {
      if (t.status != "skipped" ||
        orientation_skipped_ids_.count(t.id) == 0 ||
        orientation_retried_ids_.count(t.id) > 0 ||
        bin_at(t.position.x, t.position.y) >= 0 ||
        t.n_obs < pick_min_obs_ ||
        deferred_fails_at(t.position.x, t.position.y) >= 2)
      {
        continue;
      }
      orientation_skipped_ids_.erase(t.id);
      orientation_retried_ids_.insert(t.id);
      target_blocks_.erase(t.id);
      target_blocked_until_.erase(t.id);
      stop_plan_.erase(t.id);
      planned_cand_.erase(t.id);
      planned_dir_.erase(t.id);
      mark_target(t.id, "candidate");
      const auto ax = target_axis(t);
      const std::string ax_txt = ax ? (std::to_string(std::lround(*ax * 180.0 / M_PI)) + " deg") : "none";
      reopened += (reopened.empty() ? "#" : ", #") + std::to_string(t.id) + " (axis " + ax_txt + ")";
    }
    if (reopened.empty()) {return false;}
    emit_event("SEARCH", "orientation retry pass (1/1): " + std::to_string(need) +
      " item(s) still needed; re-opened skipped pick_bad_orientation target(s) " + reopened +
      " with latest 3D axis");
    std::this_thread::sleep_for(300ms);
    return true;
  }

  bool explore_left() const
  {
    return explore_enabled_ && !explore_exhausted_ && explore_count_ < explore_max_viewpoints_ &&
           explore_spent_s_ < explore_budget_s_;
  }

  // Approach to a target failed (Nav2 could not reach it): `blocked` for blocked_retry_s (it stays an obstacle
  // in the costmaps), `skipped` after target_block_max failures.
  // Conservative reserved floor envelope for the two axial pickup approaches. This is a routing
  // reservation, never evidence that an actual arm/base path is executable.
  bool reserves_pick_access(const factrio_interfaces::msg::TrashTarget & t, double x, double y, double radius) const
  {
    return factrio_mission::in_pick_access(x - t.position.x, y - t.position.y, target_axis(t), radius);
  }

  void queue_pick_blocker(const factrio_interfaces::msg::TrashTarget & t)
  {
    double rx, ry, yaw;
    if (abort_ || carrying_ || !map_pose(rx, ry, yaw)) {return;}
    double best = 1e9;
    int blocker = -1;
    for (const auto & o : registry()) {
      const int fails = deferred_fails_at(o.position.x, o.position.y);
      if (o.id == t.id || !target_due(o) || o.n_obs < pick_min_obs_ || fails <= 0 || fails >= 2 ||
        bin_at(o.position.x, o.position.y) >= 0 ||
        (count_publishers("/gpt_action/candidate_check") > 0 && !vlm_confirmed_ids_.count(o.id))) {continue;}
      const double radius = 0.5 * std::max<double>(o.length_m, o.width_m) + 0.035;
      if (!reserves_pick_access(t, o.position.x, o.position.y, radius)) {continue;}
      const double d = std::hypot(o.position.x - rx, o.position.y - ry);
      if (d < best) {best = d; blocker = o.id;}
    }
    if (blocker >= 0) {
      priority_target_id_ = blocker;
      priority_reason_ = "set-down item occupies pickup access of #" + std::to_string(t.id) +
        "; clear suspected blocker before retry (full motion checks still required)";
      emit_event("SEARCH", "priority #" + std::to_string(blocker) + ": " + priority_reason_);
    }
  }

  void block_target(const factrio_interfaces::msg::TrashTarget & t)
  {
    queue_pick_blocker(t);
    const int n = ++target_blocks_[t.id];
    if (n >= target_block_max_) {
      target_blocks_[t.id] = 0;
      target_blocked_until_[t.id] = ros_s() + std::max(blocked_retry_s_, 30.0);
      mark_target(t.id, "blocked");
      emit_event("SEARCH", "target #" + std::to_string(t.id) + " unreachable " + std::to_string(n) +
        "x: deferred for a longer retry; target remains required");
      return;
    }
    target_blocked_until_[t.id] = ros_s() + blocked_retry_s_;
    mark_target(t.id, "blocked");
    char buf[160];
    std::snprintf(buf, sizeof(buf), "target #%d unreachable (%d/%d): blocked_until +%.0f s, other work first",
      t.id, n, target_block_max_, blocked_retry_s_);
    emit_event("SEARCH", buf);
  }

  // Nothing due right now but some target is blocked: wait for the earliest blocked_until (bounded per run).
  bool wait_for_blocked_target()
  {
    std::optional<double> earliest;
    for (const auto & t : registry()) {
      const auto it = target_blocked_until_.find(t.id);
      if (t.status == "blocked" && it != target_blocked_until_.end() && (!earliest || it->second < *earliest)) {
        earliest = it->second;
      }
    }
    if (!earliest || target_waits_ >= blocked_max_waits_) {return false;}
    ++target_waits_;
    char buf[120];
    std::snprintf(buf, sizeof(buf), "only blocked targets left: waiting %.0f s (%d/%d)",
      ros_seconds_until(*earliest), target_waits_, blocked_max_waits_);
    emit_event("SEARCH", buf);
    stow_arm_home(false);
    sleep_abortable(ros_seconds_until(*earliest));
    return !abort_;
  }

  // Retry pass ("finish the mission, bounded"): nothing left to try and still short of `need` items ->
  // up to retry_passes times, re-open every failed / skipped / blocked target that is not a bin (a picked, gone or
  // duplicate-gone one stays closed), with fresh blocked / budget counters, and give exploration retry_explore_viewpoints
  // / retry_explore_budget_s more (blocked viewpoints forgotten: a moved obstacle may have freed them). false = no pass
  // left or nothing to retry.
  bool start_retry_pass(int need)
  {
    if (need <= 0 || stuck_ || abort_ || retry_pass_ >= retry_passes_) {return false;}
    const double run_s = (now() - run_t0_).seconds();
    if (run_budget_s_ > 0.0 && run_s > run_budget_s_ - retry_min_left_s_) {
      emit_event("SEARCH", "no retry pass: run budget almost spent (" + std::to_string(std::lround(run_s)) + " s)");
      return false;
    }
    ++retry_pass_;
    std::string reopened;
    for (const auto & t : registry()) {
      if ((t.status != "failed" && t.status != "skipped" && t.status != "blocked") ||
        bin_at(t.position.x, t.position.y) >= 0 || t.n_obs < pick_min_obs_)
      {
        continue;
      }
      // orientation-skipped targets already given their 1-time 3D-axis retry stay closed
      if (orientation_retried_ids_.count(t.id) > 0) {continue;}
      // its delivery failed twice at this spot already: the per-item cap counts across passes
      if (deferred_fails_at(t.position.x, t.position.y) >= 2) {continue;}
      if (orientation_skipped_ids_.erase(t.id) > 0) {
        orientation_retried_ids_.insert(t.id);
      }
      target_blocks_.erase(t.id);
      target_blocked_until_.erase(t.id);
      stop_plan_.erase(t.id);
      planned_cand_.erase(t.id);
      planned_dir_.erase(t.id);
      mark_target(t.id, "candidate");
      reopened += (reopened.empty() ? "#" : ", #") + std::to_string(t.id) + " (was " + t.status + ")";
    }
    target_waits_ = 0;
    blocked_viewpoints_.clear();
    explore_exhausted_ = false;
    explore_max_viewpoints_ = explore_count_ + retry_explore_viewpoints_;
    explore_budget_s_ = explore_spent_s_ + retry_explore_budget_s_;
    emit_event("SEARCH", "retry pass " + std::to_string(retry_pass_) + "/" + std::to_string(retry_passes_) + ": " +
      std::to_string(need) + " item(s) still needed; re-opened " + (reopened.empty() ? "none" : reopened) +
      "; exploration +" + std::to_string(retry_explore_viewpoints_) + " viewpoints");
    std::this_thread::sleep_for(300ms);   // registry update
    return true;
  }

  // Drive to next-best viewpoints (viewpoint_planner_node) and scan until `need` open targets are known, the
  // planner sees nothing worth scanning, or the per-run budget is spent. A viewpoint Nav2 cannot reach is
  // excluded until its blocked_until passes. false only on abort.
  bool explore(int need, const std::string & why, bool exit_on_first_due = false)
  {
    if (!explore_left()) {return !abort_;}
    emit_event("SEARCH", "explore (" + why + "): " + std::to_string(open_targets()) + " open targets, need " +
      std::to_string(need) + (exit_on_first_due ? " (return on first ready candidate)" : ""));
    int waits = 0;
    bool scanned_any = false;
    std::vector<std::array<double, 2>> failed_here;   // viewpoints Nav2 did not reach in this call
    while (!abort_ && !stuck_ && open_targets() < need && !(exit_on_first_due && due_targets() >= 1)) {
      if (!explore_left()) {
        char buf[120];
        std::snprintf(buf, sizeof(buf), "explore budget spent: %d/%d viewpoints, %.0f/%.0f s",
          explore_count_, explore_max_viewpoints_, explore_spent_s_, explore_budget_s_);
        emit_event("SEARCH", buf);
        break;
      }
      const double t0 = ros_s();
      const auto leg_timer = ros_timer();   // explore budget in ROS time
      auto req = std::make_shared<NextViewpoint::Request>();
      std::optional<double> earliest;
      for (const auto & b : blocked_viewpoints_) {
        if (b.until <= t0) {continue;}
        geometry_msgs::msg::Point p;
        p.x = b.x;
        p.y = b.y;
        p.z = blocked_radius_m_;
        req->exclude.push_back(p);
        if (!earliest || b.until < *earliest) {earliest = b.until;}
      }
      for (const auto & f : failed_here) {   // no expiry: the planner offers the same spot again otherwise
        geometry_msgs::msg::Point p;
        p.x = f[0];
        p.y = f[1];
        p.z = explore_fail_radius_m_;
        req->exclude.push_back(p);
      }
      const auto res = call_service(viewpoint_client_, req, 20.0);
      if (!res) {
        emit_event("FAIL", "explore: /viewpoint_planner_node/next_viewpoint unavailable or timed out");
        explore_exhausted_ = true;
        break;
      }
      if (!res->found) {
        if (earliest && waits < blocked_max_waits_) {   // only blocked viewpoints are left
          ++waits;
          char buf[200];
          std::snprintf(buf, sizeof(buf), "explore: %s with %zu blocked viewpoint(s) excluded; waiting %.0f s (%d/%d)",
            res->message.c_str(), req->exclude.size(), ros_seconds_until(*earliest), waits, blocked_max_waits_);
          emit_event("SEARCH", buf);
          stow_arm_home(false);
          sleep_abortable(ros_seconds_until(*earliest));
          explore_spent_s_ += leg_timer.elapsed();
          continue;
        }
        char buf[200];
        std::snprintf(buf, sizeof(buf), "explore done: %s (unseen %.2f m^2)", res->message.c_str(), res->unseen_m2);
        emit_event("SEARCH", buf);
        if (req->exclude.empty()) {explore_exhausted_ = true;}
        break;
      }

      ++explore_count_;
      const std::string label = "x" + std::to_string(explore_count_);
      const double x = res->pose.pose.position.x, y = res->pose.pose.position.y;
      const double yaw = yaw_of(res->pose.pose.orientation);
      char buf[260];
      std::snprintf(buf, sizeof(buf),
        "explore %s -> (%.0f, %.0f) mm %.0f deg: %zu frames see %.2f of %.2f m^2 unseen, path %.2f m, est %.0f s",
        label.c_str(), x * 1000, y * 1000, yaw * 180.0 / M_PI, res->frame_pitch_deg.size(), res->gain_m2,
        res->unseen_m2, res->path_m, res->est_time_s);
      emit_event("SEARCH", buf);

      stow_arm_home(false);
      if (!run_nav_leg({x, y, yaw}, "explore_" + label)) {
        if (abort_) {return false;}
        // blocked_until counts from now, after the failed leg (it took longer than blocked_retry_s before)
        blocked_viewpoints_.push_back({x, y, ros_s() + blocked_retry_s_, label});
        failed_here.push_back({x, y});
        std::snprintf(buf, sizeof(buf), "explore %s unreachable: excluded for this explore (r %.2f m), "
          "blocked_until +%.0f s, next viewpoint", label.c_str(), explore_fail_radius_m_, blocked_retry_s_);
        emit_event("SEARCH", buf);
        explore_spent_s_ += leg_timer.elapsed();
        continue;
      }
      const bool scanned = run_search_scan(label, res->frame_q, exit_on_first_due);
      explore_spent_s_ += leg_timer.elapsed();
      scanned_any = true;
      if (!scanned) {return false;}
      std::this_thread::sleep_for(300ms);   // last registry message
      drain_candidate_checks(5.0);
      emit_event("SEARCH", "targets after " + label + ": " + registry_text());
    }
    if (scanned_any) {stow_arm_home(false);}
    return !abort_;
  }

  // Send an ApproachPoint goal and wait; outcome = result message / "timeout" / "rejected".
  bool call_approach(const ApproachPoint::Goal & goal, const std::string & label, std::string & outcome)
  {
    outcome = "rejected";
    if (!approach_client_->wait_for_action_server(3s)) {
      outcome = "/approach_point unavailable";
      return false;
    }
    auto gh_future = approach_client_->async_send_goal(goal);
    if (gh_future.wait_for(5s) != std::future_status::ready) {
      // the goal can still reach the controller late over Wi-Fi and drive on its own; the next goal is then
      // rejected as busy (pocket_entry straight drive answered after 5 s, ran 5 s while the
      // mission had moved on, the bay entry was rejected and the can went to the floor) -> cancel it
      approach_client_->async_cancel_all_goals();
      if (gh_future.wait_for(5s) == std::future_status::ready) {
        if (auto late = gh_future.get()) {
          auto res = approach_client_->async_get_result(late);
          approach_client_->async_cancel_goal(late);
          res.wait_for(3s);
        }
      }
      approach_client_->async_cancel_all_goals();
      stop_base();
      outcome = "no goal response in 5 s (cancelled)";
      emit_event("NAV", label + ": approach goal not acknowledged in 5 s -> cancelled (no late goal left running)");
      return false;
    }
    auto gh = gh_future.get();
    if (!gh) {
      // rejected = the controller is still busy with an earlier goal: cancel it and send once more
      emit_event("NAV", label + ": approach goal rejected (controller busy) -> cancel the running goal, resend once");
      approach_client_->async_cancel_all_goals();
      sleep_abortable(0.6);
      if (abort_) {outcome = "aborted"; return false;}
      gh_future = approach_client_->async_send_goal(goal);
      if (gh_future.wait_for(5s) != std::future_status::ready) {
        approach_client_->async_cancel_all_goals();
        stop_base();
        outcome = "no goal response in 5 s (cancelled)";
        return false;
      }
      gh = gh_future.get();
      if (!gh) {return false;}
    }
    auto res_future = approach_client_->async_get_result(gh);
    const auto timer = ros_timer();
    outcome = "timeout";
    while (!timer.expired(approach_timeout_s_ + 2.0)) {
      if (abort_) {
        approach_client_->async_cancel_goal(gh);
        emit_event("FAIL", "manual_safety_stop during approach at " + label);
        outcome = "aborted";
        return false;
      }
      if (res_future.wait_for(100ms) == std::future_status::ready) {
        const auto wrapped = res_future.get();
        outcome = wrapped.result ? wrapped.result->message : "no result";
        return wrapped.result && wrapped.result->success;
      }
    }
    approach_client_->async_cancel_goal(gh);
    return false;
  }

  bool map_to_odom(double mx, double my, double & ox, double & oy, double & yaw_offset)
  {
    try {
      const auto m2o = tf_buffer_->lookupTransform("odom", "map", tf2::TimePointZero, 1s);
      yaw_offset = yaw_of(m2o.transform.rotation);
      const double c = std::cos(yaw_offset), s = std::sin(yaw_offset);
      ox = m2o.transform.translation.x + c * mx - s * my;
      oy = m2o.transform.translation.y + s * mx + c * my;
      return true;
    } catch (const tf2::TransformException &) {
      return false;
    }
  }

  // Nav2 to `pick_nav_standoff_m` in front of the target (trying a few approach directions), then the
  // robot's approach controller closes in until base_link is `pick_standoff_m` from it (look pose view).
  // keep_marked: the target stays in the costmaps during the Nav2 leg (the path goes round it instead of over
  // it) and is unmarked only for the final approach_point
  // in_reach_ok: false on a re-approach (the pick asked for another direction: the jaws could not span the item
  // from here) -> always drive
  bool approach_target(const factrio_interfaces::msg::TrashTarget & t, const std::string & label,
    bool keep_marked = false, bool in_reach_ok = true)
  {
    const double tx = t.position.x, ty = t.position.y;
    factrio_interfaces::msg::ObjectPose op;
    op.header.stamp = now();
    op.header.frame_id = "map";
    op.run_id = current_run_id_;
    op.class_name = "unknown (depth search candidate #" + std::to_string(t.id) + ")";
    op.unit = "m";
    op.pose.header = op.header;
    op.pose.pose.position = t.position;
    op.pose.pose.orientation.w = 1.0;
    op.measured_height_m = t.height_m;
    pose_pub_->publish(op);

    if (skip_nav_) {
      emit_event("NAV", "skip_nav=true (" + label + ")");
      return true;
    }
    if (double r = 0, j1 = 0; in_reach_ok && in_arm_reach(t, r, j1)) {
      char rbuf[200];
      std::snprintf(rbuf, sizeof(rbuf), "%s: target in arm reach from here (%.0f mm from the joint1 axis, joint1 %+.0f "
        "deg): no drive", label.c_str(), r * 1000, j1 * 180.0 / M_PI);
      emit_event("NAV", rbuf);
      if (keep_marked) {mark_target(t.id, "approaching");}
      approach_start_valid_ = false;
      return true;
    }
    face_target(t.position, label);
    // Continuously track target in Wrist-D435 camera across candidate planning, depart turn, Nav2 leg, and final glide
    TargetGazeScope gaze(this, t, label);
    // drawn in the costmaps for the Nav2 leg (a re-approach finds it "approaching" from the last try)
    if (keep_marked) {mark_target(t.id, "candidate");}
    double rx = 0, ry = 0, ryaw = 0;
    if (!map_pose(rx, ry, ryaw)) {
      emit_event("FAIL", "no map pose before " + label);
      return false;
    }
    const double base = std::atan2(ty - ry, tx - rx);
    std::vector<ApproachCand> cands = build_approach_cands(t, rx, ry, ryaw);
    int planned_first = 0;
    if (const auto itc = planned_cand_.find(t.id); itc != planned_cand_.end()) {
      const ApproachCand pc = itc->second;
      cands.erase(std::remove_if(cands.begin(), cands.end(), [&](const ApproachCand & c) {
          return c.side_reach == pc.side_reach &&
                 std::hypot(c.park_x - pc.park_x, c.park_y - pc.park_y) < 0.06 &&
                 std::abs(std::remainder(c.yaw - pc.yaw, 2.0 * M_PI)) < 0.20;
        }), cands.end());
      cands.insert(cands.begin(), pc);
      planned_first = 1;
      planned_cand_.erase(itc);
      planned_dir_.erase(t.id);
    } else if (const auto it = planned_dir_.find(t.id); it != planned_dir_.end()) {
      planned_dir_.erase(it);
    }
    bool arrived = false;
    ApproachCand chosen{};
    for (size_t i = 0; i < cands.size(); ++i) {
      const auto & c = cands[i];
      if (abort_) {return false;}
      const std::vector<double> goal{c.nav_x, c.nav_y, c.yaw};
      char lab[128];
      if (c.side_reach) {
        std::snprintf(
          lab, sizeof(lab), "%s (side yaw %+.0f deg, joint1 %+.0f deg)",
          label.c_str(), c.yaw * 180.0 / M_PI, c.j1 * 180.0 / M_PI);
      } else {
        const double off_deg = std::remainder(c.yaw - base, 2.0 * M_PI) * 180.0 / M_PI;
        std::snprintf(lab, sizeof(lab), "%s (approach dir %+.0f deg)", label.c_str(), off_deg);
      }
      if (static_cast<int>(i) >= planned_first && select_by_path_ && path_client_->action_server_is_ready() &&
        !plan_length_m(goal[0], goal[1], goal[2]))
      {
        emit_event("NAV", std::string(lab) + ": no Nav2 plan -> skipped");
        continue;
      }
      if (!budget_left("angle")) {break;}
      if (tb_.active) {++tb_.angles;}
      struct AxisFlag
      {
        bool & f;
        AxisFlag(bool & flag, bool on) : f(flag) {f = on;}
        ~AxisFlag() {f = false;}
      } axis_flag(axis_approach_now_, !c.side_reach && target_axis(t).has_value());
      std::function<bool()> handoff_fn;
      if (!c.side_reach && pick_handoff_enabled_ && pick_handoff_m_ > 0.0) {
        const double want_so = vla_want_standoff(t);
        const double t_half = 0.5 * std::max(t.length_m, t.width_m);
        const double t_excl_r = std::max(std::isfinite(t_half) ? t_half : 0.0, goal_trash_min_radius_m_) + 0.06;
        const double gyaw = goal[2];
        const double fx = tx - want_so * std::cos(gyaw), fy = ty - want_so * std::sin(gyaw);
        const double max_ahead = std::max(0.05, pick_nav_standoff_m_ - want_so) + pick_handoff_m_;
        handoff_fn = [this, tid = t.id, tx, ty, fx, fy, gyaw, want_so, max_ahead, t_excl_r]() {
          double cx = 0.0, cy = 0.0, cyaw = 0.0;
          if (abort_ || dropped_ || !map_pose(cx, cy, cyaw)) {return false;}
          const double dx = fx - cx, dy = fy - cy;
          const double ahead = dx * std::cos(gyaw) + dy * std::sin(gyaw);
          const double lat = -dx * std::sin(gyaw) + dy * std::cos(gyaw);
          if (ahead < 0.03 || ahead > max_ahead || std::abs(lat) > pick_handoff_lat_m_) {return false;}
          const double dist = std::hypot(tx - cx, ty - cy);
          const double drive_dist = dist - want_so;
          if (drive_dist < 0.03 || drive_dist > max_ahead + 0.05) {return false;}
          const double bearing = std::remainder(std::atan2(ty - cy, tx - cx) - cyaw, 2.0 * M_PI);
          if (std::abs(bearing) > pick_handoff_yaw_deg_ * M_PI / 180.0) {return false;}
          if (std::abs(std::remainder(gyaw - cyaw, 2.0 * M_PI)) > 15.0 * M_PI / 180.0) {return false;}
          // Front band starts at nose (footprint_[1]) so raw /scan self-body returns inside the chassis are excluded
          const Band fwd{footprint_[1], footprint_[1] + drive_dist + 0.02,
            footprint_[2] - 0.03, footprint_[3] + 0.03};
          if (!band_blocked(cx, cy, cyaw, fwd, "handoff", tid).empty()) {return false;}
          const Band full_body{footprint_[0] - 0.01, footprint_[1] + drive_dist + 0.02,
            footprint_[2] - 0.03, footprint_[3] + 0.03};
          if (costmap_band_hit_excluding(cx, cy, cyaw, full_body, tx, ty, t_excl_r)) {return false;}
          return true;
        };
      }
      if (run_nav_leg(goal, lab, t.id, c.side_reach ? nullptr : &t.position, {}, handoff_fn)) {
        arrived = true;
        chosen = c;
        break;
      }
      if (stuck_ || !budget_left("goal")) {break;}
    }
    if (!arrived) {return false;}
    if (keep_marked) {mark_target(t.id, "approaching");}

    if (chosen.side_reach) {
      double ox = 0.0, oy = 0.0, yaw_off = 0.0;
      if (!map_to_odom(chosen.park_x, chosen.park_y, ox, oy, yaw_off)) {
        emit_event("NAV", label + ": no map->odom TF, staying at the side pre-stop");
        return true;
      }
      auto build_side_goal = [&](double gx, double gy, double yoff) {
          double rx_now = 0.0, ry_now = 0.0, ryaw_now = 0.0;
          const bool have_now = map_pose(rx_now, ry_now, ryaw_now);
          ApproachPoint::Goal g;
          g.target.header.frame_id = "odom";
          g.target.header.stamp = now();
          g.target.point.x = gx;
          g.target.point.y = gy;
          g.standoff_m = 0.0;
          g.camera_offset_m = 0.0;
          g.reverse_max_m = (have_now && rear_blocked(rx_now, ry_now, ryaw_now, 0.14).empty()) ? 0.14 : 0.0;
          g.align_final_yaw = true;
          g.final_yaw = chosen.yaw + yoff;
          return g;
        };
      std::string outcome;
      approach_start_valid_ = odom_xy(approach_start_x_, approach_start_y_);
      bool ok = call_approach(build_side_goal(ox, oy, yaw_off), label + "_side_glide", outcome);
      if (!ok && !abort_ && outcome.find("canceled") == std::string::npos &&
        outcome.find("bumper_guard") == std::string::npos)
      {
        emit_event("NAV", label + ": side-reach glide failed (" + outcome + ") -> waiting 0.5 s and retrying once");
        sleep_abortable(0.5);
        if (!abort_ && map_to_odom(chosen.park_x, chosen.park_y, ox, oy, yaw_off)) {
          ok = call_approach(build_side_goal(ox, oy, yaw_off), label + "_side_glide_retry", outcome);
        }
      }
      double r_now = 0.0, j1_now = 0.0, x = 0.0, y = 0.0, yaw = 0.0;
      const bool have_r = map_pose(x, y, yaw) && target_from_joint1(t.position, r_now, j1_now);
      if (have_r) {
        char buf[240];
        std::snprintf(
          buf, sizeof(buf),
          "%s: side-reach approach %s (%s); target (%.0f, %.0f) mm is r_j1=%.0f mm (want %.0f), joint1 %+.1f deg, chassis yaw %+.1f deg",
          label.c_str(), ok ? "ok" : "not ok", outcome.c_str(), tx * 1000, ty * 1000,
          r_now * 1000, chosen.r_j1 * 1000, j1_now * 180.0 / M_PI, yaw * 180.0 / M_PI);
        emit_event("LOC3D", buf, std::abs(r_now - chosen.r_j1) * 1000.0);
      }
      if (!ok && have_r && r_now > 0.375) {
        emit_event("FAIL", label + ": side-reach approach aborted out of arm reach (r_j1=" +
          std::to_string(std::lround(r_now * 1000)) + " mm > 375 mm) -> deferring instead of false HOLD");
        return false;
      }
      return true;
    }

    double ox, oy, yaw_off;
    if (!map_to_odom(tx, ty, ox, oy, yaw_off)) {
      emit_event("NAV", label + ": no map->odom TF, staying at the Nav2 stop");
      return true;
    }
    const double want_standoff = vla_want_standoff(t);
    auto build_front_goal = [&](double gx, double gy) {
        ApproachPoint::Goal g;
        g.target.header.frame_id = "odom";
        g.target.header.stamp = now();
        g.target.point.x = gx;
        g.target.point.y = gy;
        g.standoff_m = want_standoff;
        g.camera_offset_m = 0.0;   // standoff measured from base_link
        g.reverse_max_m = 0.0;
        g.align_final_yaw = false;
        return g;
      };
    std::string outcome;
    approach_start_valid_ = odom_xy(approach_start_x_, approach_start_y_);
    bool ok = call_approach(build_front_goal(ox, oy), label, outcome);
    if (!ok && !abort_ && outcome.find("canceled") == std::string::npos &&
      outcome.find("bumper_guard") == std::string::npos)
    {
      emit_event("NAV", label + ": approach failed (" + outcome + ") -> waiting 0.5 s and retrying once");
      sleep_abortable(0.5);
      if (!abort_ && map_to_odom(tx, ty, ox, oy, yaw_off)) {
        ok = call_approach(build_front_goal(ox, oy), label + "_retry", outcome);
      }
    }
    double x, y, yaw;
    const bool have_pose = map_pose(x, y, yaw);
    double dist = 0.0;
    if (have_pose) {
      dist = std::hypot(tx - x, ty - y);
      const double bearing = std::atan2(std::sin(std::atan2(ty - y, tx - x) - yaw),
          std::cos(std::atan2(ty - y, tx - x) - yaw));
      char buf[220];
      std::snprintf(buf, sizeof(buf),
        "%s: approach %s (%s); target (%.0f, %.0f) mm is %.0f mm ahead (want %.0f), bearing %+.1f deg",
        label.c_str(), ok ? "ok" : "not ok", outcome.c_str(), tx * 1000, ty * 1000, dist * 1000,
        want_standoff * 1000, bearing * 180.0 / M_PI);
      emit_event("LOC3D", buf, std::abs(dist - want_standoff) * 1000.0);
    }
    if (!ok && have_pose && dist > want_standoff + 0.13) {
      emit_event("FAIL", label + ": approach aborted out of arm reach (" +
        std::to_string(std::lround(dist * 1000)) + " mm ahead) -> deferring instead of false HOLD");
      return false;
    }
    return true;   // the look-pose VLA decides (HOLD when nothing is there)
  }

  // the item of target `id` got away again (missed grasp, after the lift, on the way, set down). It is never given
  // up (a lost item is found again and picked again): true = back to `candidate` now; false = it got away
  // target_pick_max times or more in a row, so it waits `blocked` for blocked_retry_s and the other items go first.
  // A re-found item far from its pick spot gets a new id (handle_drop); the run budget bounds the whole loop.
  bool lost_item_retry(int id, const std::string & label)
  {
    const int n = ++target_pick_lost_[id];
    if (n < target_pick_max_) {return true;}
    target_blocked_until_[id] = ros_s() + blocked_retry_s_;
    mark_target(id, "blocked");
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: item lost %dx (target_pick_max %d) -> blocked_until +%.0f s, other items "
      "first, then picked again", label.c_str(), n, target_pick_max_, blocked_retry_s_);
    emit_event("PICK", buf);
    return false;
  }

  void run_search_mission(const std::string & vla_prompt)
  {
    {
      std::lock_guard<std::mutex> lock(targets_mutex_);
      latest_targets_.reset();
    }
    blocked_viewpoints_.clear();
    target_blocked_until_.clear();
    target_blocks_.clear();
    explore_count_ = 0;
    explore_spent_s_ = 0.0;
    explore_exhausted_ = false;
    explore_max_viewpoints_ = explore_max_viewpoints_param_;
    explore_budget_s_ = explore_budget_s_param_;
    target_waits_ = 0;
    target_axis_.clear();
    target_gpt_xy_.clear();
    target_type_tags_.clear();
    delivered_type_tags_.clear();
    planned_dir_.clear();
    planned_cand_.clear();
    stop_plan_.clear();
    target_pick_lost_.clear();
    vla_hold_retried_ids_.clear();
    orientation_skipped_ids_.clear();
    orientation_retried_ids_.clear();
    bin_interior_baselines_.clear();
    dup_of_.clear();
    deferred_spots_.clear();
    run_transport_drops_ = 0;
    pocket_ctx_ = PocketContext{};
    {
      std::lock_guard<std::mutex> slk(slot_mutex_);
      bin_slots_flat_ = bin_slots_nominal_flat_;
      slot_lidar_refined_.assign(3, false);
    }
    vlm_rejected_spots_.clear();
    vlm_confirmed_ids_.clear();
    {
      std::lock_guard<std::mutex> lk(cand_check_mutex_);
      active_cand_run_id_ = current_run_id_;
      pending_cand_keys_.clear();
      completed_cand_keys_.clear();
      cand_capture_xy_.clear();
      cand_check_inbox_.clear();
    }
    struct CandRunScope
    {
      MissionNode * m;
      ~CandRunScope()
      {
        std::lock_guard<std::mutex> lk(m->cand_check_mutex_);
        m->active_cand_run_id_.clear();
        m->pending_cand_keys_.clear();
        m->cand_check_inbox_.clear();
      }
    } cand_run_scope{this};
    {
      std::lock_guard<std::mutex> lk(pi_tag_mutex_);
      latest_pi_tags_.clear();
    }
    {
      std::lock_guard<std::mutex> tlk(trail_mutex_);
      trail_.clear();
      trail_pose_meta_.clear();
    }
    {
      std::lock_guard<std::mutex> lock(bin_mutex_);
      bins_.clear();   // bins may have been moved since the last run
      locked_bin_tags_.clear();
      bin_ubox_poses_.clear();
      bin_forget_gen_.clear();
      far_votes_.clear();
      far_y_.clear();
      bin_needs_read_.clear();
      bin_needs_close_read_.clear();
    }
    const auto reset = call_service(reset_client_, std::make_shared<std_srvs::srv::Trigger::Request>(), 3.0);
    if (!reset) {
      emit_event("FAIL", "trash_search_node not available (/trash_search_node/reset); search impossible");
      return_to_start_safely("search_node_unavailable");
      return;
    }

    // ---- 1. search: scan at every viewpoint (the first one in place unless search_nav_to_first_viewpoint)
    const size_t n_vp = search_viewpoints_flat_.size() / 3;
    for (size_t v = 0; v < n_vp && !abort_; ++v) {
      const std::string vp_label = "v" + std::to_string(v + 1);
      const std::vector<double> & postures = v == 0 ? search_postures_v1_ : search_postures_v2_;
      if (v > 0 && skip_viewpoints_when_found_ && pick_enabled_) {
        std::this_thread::sleep_for(300ms);   // last registry message
        drain_candidate_checks(4.5);
        const int n_open = open_targets();
        const auto seen_types = known_candidate_types();
        if (initial_search_ready(count_publishers("/gpt_action/candidate_check") > 0)) {
          emit_event("SEARCH", vp_label + " skipped: requirement already represented (" +
            std::to_string(n_open) + " open candidates, " + std::to_string(seen_types.size()) +
            "/3 known classes)");
          continue;
        }
      }
      if (v > 0 || search_nav_first_) {
        const std::vector<double> pose{search_viewpoints_flat_[3 * v], search_viewpoints_flat_[3 * v + 1],
          search_viewpoints_flat_[3 * v + 2]};
        stow_arm_home(false);
        if (!run_nav_leg(pose, "search_" + vp_label)) {
          if (abort_ || stuck_) {break;}
          // blocked_until (from now, after the failed leg): exploration does not send the robot straight back
          blocked_viewpoints_.push_back({pose[0], pose[1], ros_s() + blocked_retry_s_, vp_label});
          char buf[160];
          std::snprintf(buf, sizeof(buf), "%s not reached: scanning skipped, blocked_until +%.0f s (r %.2f m)",
            vp_label.c_str(), blocked_retry_s_, blocked_radius_m_);
          emit_event("SEARCH", buf);
          continue;
        }
      }
      if (postures.size() < 4) {continue;}
      if (!run_search_scan(vp_label, postures, false, skip_viewpoints_when_found_ && pick_enabled_)) {break;}
    }
    if (abort_) {return;}
    std::this_thread::sleep_for(300ms);   // last registry message
    drain_candidate_checks(4.5);
    refine_bin_slots_from_scan();
    emit_event("SEARCH", "targets after search: " + registry_text());
    if (pick_enabled_ && !abort_) {ask_target_poses();}
    if (bin_tag_camera_ == "wrist" && pick_enabled_ && enable_drop_leg_) {
      // read the bins once, now, with the arm free -- unless the far reads (search frames) already placed two bins:
      // ray y on the slot plane, the third is the slot left over
      int placed = 0;
      for (int t : {tag_can_, tag_pet_, tag_paper_}) {placed += (read_bin(t) || far_slot(t) >= 0) ? 1 : 0;}
      if (placed >= 2) {
        emit_event("LOC3D", "bins placed by the far reads, no survey | bins: " + bins_text());
      } else if (!bin_survey_at_start_) {
        // trash can still shut the floor to the bins (60 s of failed survey legs, nothing read):
        // an unread bin is read when an item goes there
        emit_event("LOC3D", "no bin survey now: unread bins are read on the way to place | bins: " + bins_text());
      } else {
        survey_bins();
      }
    } else if (bin_far_look_.size() >= 3 && pick_enabled_ && enable_drop_leg_) {
      // read the bin slots from afar once, before the first pick: no bin look legs later
      bool all = true;
      for (int tid : {tag_can_, tag_pet_, tag_paper_}) {all = all && known_bin(tid).has_value();}
      // already within bin_far_look_skip_m: no Nav2 leg, only a checked turn to its heading. A failed leg that ended
      // within bin_far_look_near_m reads there (two stalled legs, the tags were never read)
      auto near_far_look = [this](double radius) {
          double x = 0, y = 0, yaw = 0;
          if (!map_pose(x, y, yaw) || std::hypot(bin_far_look_[0] - x, bin_far_look_[1] - y) > radius) {
            return false;
          }
          const double dyaw = std::remainder(bin_far_look_[2] - yaw, 2.0 * M_PI);
          const bool turned = std::abs(dyaw) <= precise_yaw_tol_rad_ || (!rotation_lethal_hit(x, y) && spin_by(dyaw));
          char buf[200];
          std::snprintf(buf, sizeof(buf), "bin_far_look: %.0f mm from it -> read the tags here (%s)",
            std::hypot(bin_far_look_[0] - x, bin_far_look_[1] - y) * 1000, turned ? "facing its heading" :
            "turn blocked, current heading");
          emit_event("NAV", buf);
          return true;
        };
      // the leg failed or its goal was blocked (trash next to it): read from where the robot
      // stands, turned toward the middle slot when that turn is clear; tags up to bin_far_max_range_m count
      auto read_here = [this]() {
          double x = 0, y = 0, yaw = 0;
          if (!map_pose(x, y, yaw) || bin_slots_flat_.size() < 6) {return false;}
          const double mx = bin_slots_flat_[3], my = bin_slots_flat_[4];
          if (std::hypot(mx - x, my - y) > bin_far_max_range_m_) {return false;}
          const double dyaw = std::remainder(std::atan2(my - y, mx - x) - yaw, 2.0 * M_PI);
          const bool turned = std::abs(dyaw) <= precise_yaw_tol_rad_ || (!rotation_lethal_hit(x, y) && spin_by(dyaw));
          char buf[200];
          std::snprintf(buf, sizeof(buf), "bin_far_look not reached -> read the tags from (%.0f, %.0f) mm (%s)", x * 1000,
            y * 1000, turned ? "facing the middle slot" : "turn blocked, current heading");
          emit_event("NAV", buf);
          return true;
        };
      if (!all && (near_far_look(bin_far_look_skip_m_) || run_nav_leg(bin_far_look_, "bin_far_look") ||
        near_far_look(bin_far_look_near_m_) || read_here()))
      {
        // the low stow hides the front Pi camera: tuck high (gripper open) while reading
        move_arm_and_gripper(kCarryPose, gripper_open_m_, 1.5);
        pi_tag_read(3.0, "bin_far_look");
        stow_arm_home(false);
      }
    }
    emit_event("LOC3D", "bins after search: " + bins_text());
    // ---- 1b. not enough found by the fixed scans: explore unseen floor
    if (!explore(target_trash_count_, "after the fixed scans")) {return;}
    if (!pick_enabled_ || !target_gaze_enabled_ || open_targets() == 0) {
      stow_arm_home(false);
    }
    if (!pick_enabled_) {
      emit_event("HOLD_STOP", "search only (pick_enabled=false): stopped after the search");
      return;
    }

    // ---- 2. pick loop: nearest candidate first (shortest Nav2 plan, select_by_path)
    int collected = 0, unverified = 0, bin_fail_items = 0;
    bin_block_swaps_ = 0;
    priority_target_id_ = -1;
    deliver_blocker_id_ = -1;
    int item_no = 0;
    while (!abort_ && !stuck_ && !mission_complete(collected)) {
      const double run_s = (now() - run_t0_).seconds();
      if (run_budget_s_ > 0.0 && run_s > run_budget_s_) {
        char buf[120];
        std::snprintf(buf, sizeof(buf), "run budget spent: %.0f / %.0f s (ROS time) -> home", run_s, run_budget_s_);
        emit_event("SEARCH", buf);
        break;
      }
      auto t = next_target();
      const int still_needed = items_still_needed(collected);
      if (!t && (open_targets() + orientation_retryable_targets()) < still_needed && explore_left()) {
        // fewer known+recoverable than still needed: scan until at least 1 ready candidate is found, then pick immediately
        if (!explore(1, "pick loop: no candidate left", true)) {return;}
        t = next_target();
      }
      if (!t) {
        if (wait_for_blocked_target()) {continue;}
        if (abort_) {return;}
        if (reopen_orientation_skipped_targets(still_needed)) {continue;}
        if (start_retry_pass(still_needed)) {continue;}
        emit_event("SEARCH", "no candidate targets left");
        break;
      }
      if (skip_if_bin(*t)) {continue;}
      // Destination acquisition must precede grasp: the wrist camera cannot read tags while
      // holding trash. Deferred surveying means targeted lookup here, never lookup suppression.
      if (enable_drop_leg_) {
        std::vector<int> required_bins;
        const auto type = target_type_tags_.find(t->id);
        if (type != target_type_tags_.end()) {required_bins.push_back(type->second);}
        else {required_bins = {tag_can_, tag_pet_, tag_paper_};}
        bool looked = false;   // the look poses once per pre-pick lookup, not once per unread bin
        for (int tid : required_bins) {
          if (usable_bin(tid)) {continue;}
          emit_event("LOC3D", "before picking #" + std::to_string(t->id) +
            ": acquire destination tag " + std::to_string(tid) + " with empty gripper");
          stow_arm_home(false);
          const auto destination = (looked && !prepick_bin_slot_stops_) ? std::optional<BinPose>{} :
            find_bin(tid, prepick_bin_slot_stops_, !looked);
          looked = true;
          if (pocket_ctx_.state != PocketState::OUTSIDE && !abort_) {
            if (!pocket_exit_retry(0.0, 0.0, 0.0, "pre_pick_bin_lookup")) {abort_ = true;}
          }
          if (!destination && !abort_ && !stuck_ && !prepick_bin_slot_stops_) {
            emit_event("LOC3D", "before picking #" + std::to_string(t->id) + ": tag " + std::to_string(tid) +
              " unread from the look poses -> pick anyway, read it with the Pi camera at the slot stops while carrying");
            continue;
          }
          if (!destination || abort_ || stuck_) {
            stop_base();
            abort_ = true;
            publish_hold();
            emit_event("HOLD_STOP", "destination tag " + std::to_string(tid) +
              " not acquired before pick -> no grasp, no floor fallback; target remains required");
            return;
          }
        }
      }
      ++item_no;
      const std::string label = "target_" + std::to_string(t->id);
      // it stays in the costmaps during the Nav2 leg (approach_target keep_marked) and becomes "approaching"
      // (off the costmaps) only for the final approach_point: unmarked from the start, Nav2 planned straight
      // over it from the far side and pushed the item 0.6 m away (paper pack). The outcome below
      // replaces the status.
      // approach -> look re-check -> pick. pick_bad_orientation / pick_out_of_reach: re-approach with the pose
      // gpt_action measured (lying object: along its long axis), up to pick_reposition_max times
      auto cur = *t;
      PickOutcome res = PickOutcome::FAILED;
      std::string latched_class;
      bool next_target_now = false;
      budget_start(t->id);   // approach + pick of this visit; the bin delivery is outside it
      struct BudgetScope
      {
        MissionNode * m;
        ~BudgetScope() {m->budget_stop();}
      } budget_scope{this};
      bool inline_slid = false;
      // gpt_action answers pick_cut_off (lying item off the image top) only while a re-approach is left; on the last
      // visit it grasps what it sees
      struct RepositionScope
      {
        MissionNode * m;
        ~RepositionScope()
        {
          m->gpt_reposition_ok_ = false;
          m->gpt_cut_off_ok_ = false;
        }
      } reposition_scope{this};
      int cut_off_repos = 0;
      constexpr int kCutOffRepositionMax = 1;
      for (int repos = 0;;) {
        gpt_reposition_ok_ = repos < pick_reposition_max_;
        gpt_cut_off_ok_ = cut_off_repos < kCutOffRepositionMax;
        const bool first_approach = (repos == 0 && cut_off_repos == 0);
        if (!inline_slid && !approach_target(cur, label, true, first_approach)) {
          if (abort_) {return;}
          if (last_nav_error_code_ == nav2_msgs::action::ComputePathToPose::Result::START_OCCUPIED &&
            escape_start_occupied(label + "_start_occ"))
          {
            stuck_ = false;
            emit_event("NAV", label + ": cleared Start-occupied footprint -> preserving target #" + std::to_string(cur.id));
            mark_target(cur.id, "candidate");
            next_target_now = true;
            break;
          }
          if (stuck_) {break;}
          block_target(cur);   // blocked_until: other targets / exploration first, then try it again
          next_target_now = true;
          break;
        }
        if (skip_if_bin(cur)) {   // a bin read meanwhile (bin search / delivery) may cover it
          retrace_approach(label);
          next_target_now = true;
          break;
        }
        std::array<double, 4> obs_q;
        const SpotCheck seen = verify_target(cur, obs_q);
        if (abort_) {
          gpt_prefetch_drop("abort");
          return;
        }
        if (seen != SpotCheck::FOUND || max_abs_diff(obs_q, gpt_prefetch_q_) > 1e-6) {
          gpt_prefetch_drop(seen == SpotCheck::GONE ? "target gone" : seen == SpotCheck::UNSEEN ?
            "target not seen in the re-check" : "target seen from another re-check posture");
        }
        if (const auto it = dup_of_.find(cur.id); it != dup_of_.end() && seen != SpotCheck::UNSEEN) {
          emit_event("SEARCH", "target #" + std::to_string(cur.id) + (seen == SpotCheck::GONE ?
            ": duplicate of picked #" + std::to_string(it->second) + " confirmed (bare floor at the look re-check)" :
            ": not a duplicate of #" + std::to_string(it->second) + " (something still stands there)"));
        }
        if (seen == SpotCheck::GONE) {
          // The old coordinate is empty; the item may have been pushed or rolled away. Keep it unresolved and
          // sweep the nearby floor from this safe stopped pose before allowing the mission to move on.
          mark_target(cur.id, "blocked");
          target_blocked_until_[cur.id] = ros_s() + blocked_retry_s_;
          emit_event("SEARCH", label + ": old spot is bare; keeping target unresolved and running a local reacquisition sweep");
          run_search_scan(label + "_reacquire", search_postures_v1_);
          drain_candidate_checks(4.5);
          stow_arm_home(false);
          retrace_approach(label);
          next_target_now = true;
          break;
        }
        if (seen != SpotCheck::FOUND && vla_hold_retried_ids_.count(cur.id) > 0) {
          // After a prior VLA HOLD, require a fresh unambiguous SpotCheck::FOUND confirmation before attempting another pick!
          emit_event("PICK", label + ": VLA HOLD re-observation did not confirm target #" +
            std::to_string(cur.id) + " -> defer and retry after the next search pass");
          mark_target(cur.id, "blocked");
          target_blocked_until_[cur.id] = ros_s() + blocked_retry_s_;
          stow_arm_home(false);
          retrace_approach(label);
          next_target_now = true;
          break;
        }
        // Refresh close-range target coordinates measured during verify_target (both gpt_action and VLA!), and re-check
        // `skip_if_bin` so an item already inside a recycling bin or a bin-rim depth blob (#5) is
        // never picked out of the bin!
        if (seen == SpotCheck::FOUND) {
          refresh_verified_target(cur);
          if (skip_if_bin(cur)) {
            gpt_prefetch_drop("verified target lies inside a recycling bin");
            stow_arm_home(false);
            retrace_approach(label);
            next_target_now = true;
            break;
          }
        }
        vla_trim_before_pick(cur, seen, obs_q, label);
        // VLA retries: depth re-check first, the failed try may have pushed the item (retries
        // from the same stop closed empty 3x, then HOLD on the same target). Off the reach spot by > 20 mm -> trim the
        // base again; bare floor -> stop retrying here
        std::function<bool(std::array<double, 4> &)> before_retry;
        if (pick_backend_ == "vla") {
          before_retry = [this, &cur, &label](std::array<double, 4> & q) {
              const auto prev = cur.position;
              std::array<double, 4> vq = q;
              const SpotCheck s = verify_target(cur, vq);
              if (abort_) {return false;}
              if (s == SpotCheck::GONE) {
                emit_event("PICK", label + ": retry re-check: bare floor at target #" + std::to_string(cur.id) +
                  " -> no more tries from here");
                return false;
              }
              if (s != SpotCheck::FOUND) {return true;}   // not in view: retry from the look pose as before
              refresh_verified_target(cur);
              q = vq;
              const double moved = std::hypot(cur.position.x - prev.x, cur.position.y - prev.y);
              double rx = 0, ry = 0, ryaw = 0, r_j = 0, j1 = 0, off = moved;
              if (map_pose(rx, ry, ryaw) && target_from_joint1(cur.position, r_j, j1) && std::abs(j1) <= 0.14) {
                // nose-on: distance from the spot the policy reaches (vla_want_standoff straight ahead)
                const double want = vla_want_standoff(cur);
                off = std::hypot(cur.position.x - (rx + want * std::cos(ryaw)), cur.position.y - (ry + want * std::sin(ryaw)));
              }
              char buf[200];
              std::snprintf(buf, sizeof(buf), "%s: retry re-check: target #%d moved %.0f mm, %.0f mm off the reach spot%s",
                label.c_str(), cur.id, moved * 1000, off * 1000, off > 0.020 ? " -> base trim" : "");
              emit_event("PICK", buf, off * 1000);
              if (off > 0.020) {vla_trim_before_pick(cur, s, q, label + "_retry", true);}
              return !abort_;
            };
        }
        latched_class.clear();
        res = attempt_pick(vla_prompt, item_no, label, latched_class, obs_q, true, before_retry);
        inline_slid = false;
        if (res != PickOutcome::REPOSITION) {break;}
        update_target_from_gpt(cur);
        if (skip_if_bin(cur)) {
          // VLM localized an item already placed inside a recycling bin (target #5 -> (1660, 297) mm inside bin 30)
          stow_arm_home(false);
          retrace_approach(label);
          next_target_now = true;
          break;
        }
        auto axis = target_axis(cur);
        if (!axis && gpt_reject_reason_.find("joint_margin") != std::string::npos) {
          double x, y, yaw;
          if (map_pose(x, y, yaw)) {
            axis = std::atan2(cur.position.y - y - arm_joint1_x_m_ * std::sin(yaw),
              cur.position.x - x - arm_joint1_x_m_ * std::cos(yaw));
          }
        }
        // Fast inline straight-slide realignment: if a <= 160 mm forward/back glide along the current chassis heading puts
        // `joint1` straight onto `*axis` within `[225, 330] mm` reach without hitting walls/chassis/other trash, glide
        // in place via `approach_controller` instead of backing out 250 mm and running a full Nav2 loop!
        // cut off: the slide keeps the item where the look view clips it -> full re-approach (item mid-view)
        if (repos < pick_reposition_max_ && !skip_nav_ && pick_backend_ == "gpt_action" && axis.has_value() &&
          last_pick_res_ != "pick_cut_off")
        {
          double rx = 0.0, ry = 0.0, ryaw0 = 0.0;
          if (map_pose(rx, ry, ryaw0)) {
            const double self_disc_r = std::max(0.045, 0.5 * std::max<double>(cur.length_m, cur.width_m)) + 0.035;
            const auto discs = trash_discs(cur.id);
            auto hits_chassis = [](double bx, double by) {
                return (bx >= -0.220 && bx <= 0.095 && std::abs(by) <= 0.165) ||
                       (std::abs(bx) <= 0.058 && std::abs(by) <= 0.192);
              };
            // small turn in place (dh) + straight slide along the new heading, so joint1 lands on the item's axis within
            // reach. dh = 0 is the old slide; with the item straight ahead (nose-on) only a turn changes the arm's view
            // angle, so the old slide never fired and the robot backed out 250 mm and ran Nav2 again.
            // Cost: |slide| + 0.25 m/rad * |dh|
            double best_cost = 1e9, best_slide = 1e9, best_r = 0.0, best_j1 = 0.0, best_dh = 0.0;
            for (double dh : {0.0, 0.10, -0.10, 0.20, -0.20, 0.30, -0.30, 0.40, -0.40, 0.52, -0.52, 0.61, -0.61}) {
              const double ryaw = ryaw0 + dh;
              if (std::abs(dh) > 1e-6 && !sweep_clear(rx, ry, ryaw0, dh, 0.01)) {continue;}
              const double c = std::cos(ryaw), s = std::sin(ryaw);
              const double dx = cur.position.x - (rx + arm_joint1_x_m_ * c);
              const double dy = cur.position.y - (ry + arm_joint1_x_m_ * s);
              for (double a_end : {*axis, *axis + M_PI}) {
                const double j1_new = std::remainder(a_end - ryaw, 2.0 * M_PI);
                const double det = std::sin(j1_new);
                const bool margin_trim = gpt_reject_reason_.find("joint_margin") != std::string::npos &&
                  std::abs(dh) < 1e-6 && std::abs(j1_new) < 0.25;
                if (std::abs(j1_new) > 2.50 || (std::abs(det) < 0.25 && !margin_trim)) {continue;}
                const double ca = std::cos(a_end), sa = std::sin(a_end);
                const double forward = c * dx + s * dy, lateral = -s * dx + c * dy;
                const auto trim = factrio_mission::joint_margin_trim(forward, lateral);
                if (margin_trim && !trim) {continue;}
                const double slide = margin_trim ? *trim : (dx * sa - dy * ca) / det;
                const double r_new = margin_trim ? std::hypot(forward - slide, lateral) : (c * dy - s * dx) / det;
                if (std::abs(slide) > 0.16 || r_new < 0.225 || r_new > 0.330) {continue;}
                if (std::abs(dh) < 1e-6 && std::abs(slide) < 0.015) {continue;}   // nothing to do: same pose failed
                if (slide < 0.0 && !rear_blocked(rx, ry, ryaw, -slide + 0.02).empty()) {continue;}
                if (slide > 0.0 && !band_blocked(rx, ry, ryaw, front_band(slide + 0.02), "ahead", cur.id).empty()) {continue;}
                bool path_ok = true;
                const int n_steps = std::max(1, static_cast<int>(std::ceil(std::abs(slide) / 0.03)));
                for (int k = 0; k <= n_steps; ++k) {
                  const double u = slide * (static_cast<double>(k) / static_cast<double>(n_steps));
                  const double gx = rx + u * c, gy = ry + u * s;
                  if (footprint_wall_hit_except(gx, gy, ryaw, cur.position.x, cur.position.y, self_disc_r) ||
                    footprint_hit(discs, gx, gy, ryaw) != nullptr)
                  {
                    path_ok = false;
                    break;
                  }
                  const double bx_u = c * (cur.position.x - gx) + s * (cur.position.y - gy);
                  const double by_u = -s * (cur.position.x - gx) + c * (cur.position.y - gy);
                  if (hits_chassis(bx_u, by_u)) {
                    path_ok = false;
                    break;
                  }
                }
                const double cost = std::abs(slide) + 0.25 * std::abs(dh);
                if (path_ok && cost < best_cost) {
                  best_cost = cost;
                  best_slide = slide;
                  best_r = r_new;
                  best_j1 = j1_new;
                  best_dh = dh;
                }
              }
            }
            if (best_cost < 1e8) {
              const double ryaw = ryaw0 + best_dh;
              const double c = std::cos(ryaw), s = std::sin(ryaw);
              const bool turned = std::abs(best_dh) < 1e-6 || checked_turn(best_dh);
              const double sx = rx + best_slide * c, sy = ry + best_slide * s;
              double ox = 0.0, oy = 0.0, yoff = 0.0;
              if (turned && map_to_odom(sx, sy, ox, oy, yoff)) {
                TargetGazeScope slide_gaze(this, cur, label + "_axis_slide");
                bool slid = std::abs(best_slide) < 0.015;
                std::string slide_out = "no slide";
                if (!slid) {
                  ApproachPoint::Goal g;
                  g.target.header.frame_id = "odom";
                  g.target.header.stamp = now();
                  g.target.point.x = ox;
                  g.target.point.y = oy;
                  g.standoff_m = 0.0;
                  g.camera_offset_m = 0.0;
                  g.reverse_max_m = best_slide < 0.0 ? std::min(0.18, -best_slide + 0.03) : 0.0;
                  g.align_final_yaw = true;
                  g.final_yaw = ryaw + yoff;
                  slid = call_approach(g, label + "_axis_slide", slide_out);
                }
                if (slid) {
                  char sbuf[240];
                  std::snprintf(
                    sbuf, sizeof(sbuf),
                    "%s: inline axis realign: turn %+.0f deg + slide %+.0f mm (no 250 mm reverse / Nav2) -> r_j1=%.0f mm, "
                    "joint1 %+.1f deg, axis %+.0f deg", label.c_str(), best_dh * 180.0 / M_PI, best_slide * 1000.0,
                    best_r * 1000.0, best_j1 * 180.0 / M_PI, *axis * 180.0 / M_PI);
                  emit_event("NAV", sbuf);
                  inline_slid = true;
                  ++repos;
                  continue;
                }
              }
            }
          }
        }
        if (!target_gaze_enabled_) {stow_arm_home(false);}
        retrace_approach(label);
        if (last_pick_res_ == "pick_cut_off") {
          if (cut_off_repos >= kCutOffRepositionMax || !budget_left("goal")) {
            emit_event("SEARCH", label + ": not graspable after cut-off re-approach (" + gpt_reject_reason_ + ")" +
              (tb_.spent.empty() ? "" : ", budget: " + tb_.spent));
            block_target(cur);
            next_target_now = true;
            break;
          }
          ++cut_off_repos;
          if (tb_.active) {
            tb_.goals_max += 1;
            tb_.angles_max += 1;
          }
          char cbuf[220];
          std::snprintf(cbuf, sizeof(cbuf),
            "%s: cut-off re-approach %d/%d (orientation quota %d/%d preserved), target (%.0f, %.0f) mm, axis %s deg",
            label.c_str(), cut_off_repos, kCutOffRepositionMax, repos, pick_reposition_max_,
            cur.position.x * 1000, cur.position.y * 1000,
            axis ? std::to_string(std::lround(*axis * 180.0 / M_PI)).c_str() : "none");
          emit_event("SEARCH", cbuf);
          mark_target(cur.id, "candidate");
          continue;
        }
        if (repos >= pick_reposition_max_ || !budget_left("goal")) {
          emit_event("SEARCH", label + ": not graspable after " + std::to_string(repos) +
            " re-approaches (" + gpt_reject_reason_ + ")" + (tb_.spent.empty() ? "" : ", budget: " + tb_.spent));
          if (last_pick_res_ == "pick_bad_orientation" && orientation_retried_ids_.count(cur.id) == 0) {
            orientation_skipped_ids_.insert(cur.id);
          }
          block_target(cur);
          next_target_now = true;
          break;
        }
        ++repos;
        char buf[200];
        std::snprintf(buf, sizeof(buf), "%s: re-approach %d/%d, target (%.0f, %.0f) mm, axis %s deg",
          label.c_str(), repos, pick_reposition_max_, cur.position.x * 1000, cur.position.y * 1000,
          axis ? std::to_string(std::lround(*axis * 180.0 / M_PI)).c_str() : "none");
        emit_event("SEARCH", buf);
        mark_target(cur.id, "candidate");   // in the costmaps again: the Nav2 leg goes round it, not over it
      }
      if (res == PickOutcome::ABORT || abort_) {return;}
      budget_stop();
      if (stuck_) {break;}
      if (next_target_now) {continue;}
      if (res != PickOutcome::PICKED) {
        stow_arm_home(false);
        retrace_approach(label);   // off the item first: it is drawn again once it is a candidate
        if (res == PickOutcome::HOLD || (res == PickOutcome::FAILED && last_pick_res_ == "pick_too_wide")) {
          if (res == PickOutcome::HOLD && pick_backend_ == "vla" && vla_hold_retried_ids_.insert(t->id).second) {
            emit_event("PICK", label + ": VLA hold after approach -> 1-time re-observation queued for target #" +
              std::to_string(t->id));
            mark_target(t->id, "candidate");
          } else {
            mark_target(t->id, "blocked");
            target_blocked_until_[t->id] = ros_s() + blocked_retry_s_;
          }
        } else if (lost_item_retry(t->id, label)) {
          emit_event("PICK", label + ": pick missed -> target #" + std::to_string(t->id) + " candidate again");
          mark_target(t->id, "candidate");
        }
        continue;
      }
      const bool approach_start_saved = approach_start_valid_;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        fold_watch_samples_ = 0;
        fold_watch_min_m_ = gripper_pos_m_;
        fold_watch_max_m_ = gripper_pos_m_;
        fold_watch_active_ = true;
      }
      retrace_approach(label, true);   // gpt_action's image grasp check runs meanwhile
      // the carry fold deliver_item starts with, done now so it also overlaps the image check (its frame was taken
      // before the pick result): waited 1.3 s for the check, then folded 4.4 s
      if (enable_drop_leg_) {stow_arm_home(true);}
      const auto gverdict = grasp_check();
      uint64_t fold_samples = 0;
      double fold_min_m = 0.0, fold_max_m = 0.0;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        fold_watch_active_ = false;
        fold_samples = fold_watch_samples_;
        fold_min_m = fold_watch_min_m_;
        fold_max_m = fold_watch_max_m_;
      }
      if (abort_) {return;}
      const auto gs = read_grip_snapshot();
      const std::string gs_txt = format_grip_snapshot(gs);
      const double upper_band_m = gripper_open_m_ - 0.0015;
      double empty_below_m = holding_threshold_m_;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        empty_below_m = empty_below_m_unlocked();
      }
      const bool fold_dipped = (!dry_run_ && fold_samples > 0 &&
        (fold_min_m <= empty_below_m || fold_max_m >= upper_band_m));
      if (!dry_run_ && !gs.fresh) {
        // Unknown / stale gripper feedback: neither start delivery blindly nor snap open in mid-air
        emit_event("WARN", label + ": gripper feedback stale after fold (" + gs_txt + ") -> holding closed, gentle release");
        if (!gentle_release_and_stow(arm_q()[0])) {
          if (!abort_) {
            abort_ = true;
            publish_hold();
            emit_event("HOLD_STOP", label + ": low release unverified on stale grip -> run stopped, gripper kept closed");
          }
          return;
        }
        approach_start_valid_ = approach_start_saved;
        retrace_approach(label);
        if (lost_item_retry(t->id, label)) {mark_target(t->id, "candidate");}
        continue;
      }
      if (!gs.in_holding_band || fold_dipped) {
        emit_event("PICK", label + ": dropped after the lift (" + gs_txt +
          (fold_samples > 0 ? ", fold_min=" + std::to_string(std::lround(fold_min_m * 1000)) + " mm" : "") + ")");
        stow_arm_home(false);
        if (!lost_item_retry(t->id, label)) {continue;}
        mark_target(t->id, "candidate");
        continue;
      }
      const bool gpt_obj_tr = gpt_object_.is_object() && gpt_object_.contains("transparent") &&
        gpt_object_["transparent"].is_boolean() && gpt_object_["transparent"].get<bool>();
      const bool is_transparent_target = gverdict.transparent || gpt_obj_tr ||
        latched_class.find("투명") != std::string::npos ||
        latched_class.find("페트") != std::string::npos ||
        latched_class.find("pet") != std::string::npos ||
        latched_class.find("PET") != std::string::npos;
      const bool fold_steady = dry_run_ || (fold_samples >= 3 && (fold_max_m - fold_min_m) <= 0.0025);
      if (gverdict.status == GraspCheckVerdict::UNCLEAR) {
        emit_event(
          "PICK", label + ": image grasp check unclear (" + gverdict.reason + "), physical " +
          gs_txt + " steady across fold -> keep holding");
      } else if (gverdict.status == GraspCheckVerdict::EMPTY) {
        const double tr_hi = std::min(transparent_hold_max_m_, gripper_open_m_ - 0.0020);
        if (trust_gripper_on_transparent_ && is_transparent_target && gs.fresh && fold_steady &&
          gs.pos_m >= transparent_hold_min_m_ && gs.pos_m <= tr_hi)
        {
          // Clear PET plastic lets the wrist camera see carpet right through the bottle body
          // (PET held at 6.5 mm for 9 s, GPT said empty, mid-air open dropped it). Keep jaws closed when settled and
          // steady across the carry fold in [1.0, 17.0] mm; bin placement check still verifies 3D delivery.
          const nlohmann::json gdec = {
            {"frame", gverdict.frame_id}, {"img_status", "empty"}, {"transparent", is_transparent_target},
            {"grip_m", gs.pos_m}, {"fold_min_m", fold_min_m}, {"fold_max_m", fold_max_m},
            {"fold_samples", fold_samples}, {"band_m", {transparent_hold_min_m_, tr_hi}}, {"action", "keep_holding"}
          };
          char tbuf[320];
          std::snprintf(tbuf, sizeof(tbuf),
            "%s: image grasp check reported empty on transparent target, but gripper held %.1f mm steady in "
            "[%.1f, %.1f] mm across fold -> keep holding | grasp_decision=",
            label.c_str(), gs.pos_m * 1000.0, transparent_hold_min_m_ * 1000.0, tr_hi * 1000.0);
          emit_event("PICK", std::string(tbuf) + gdec.dump());
        } else {
          emit_event("PICK", label + ": image grasp check says nothing between the fingers -> lower gently, back off, pick again");
          if (!gentle_release_and_stow(arm_q()[0])) {
            if (!abort_) {
              abort_ = true;
              publish_hold();
              emit_event("HOLD_STOP", label + ": low release unverified on empty check -> run stopped, gripper kept closed");
            }
            return;
          }
          // the minimal retrace kept the robot beside the item (forward path clear): back out along the approach now,
          // before the item is drawn again (left `failed` beside it -> Start occupied, 18
          // approach directions of the next target refused)
          approach_start_valid_ = approach_start_saved;
          retrace_approach(label);
          if (lost_item_retry(t->id, label)) {mark_target(t->id, "candidate");}
          continue;
        }
      }
      if (abort_) {return;}
      update_target_from_gpt(cur);
      mark_target(t->id, "picked");
      if (last_verified_target_id_ >= 0 && last_verified_target_id_ != t->id) {
        const int vid = last_verified_target_id_;
        for (const auto & rt : registry()) {
          if (rt.id == vid && rt.status != "picked" && rt.status != "gone") {
            const double d_orig = std::hypot(rt.position.x - t->position.x, rt.position.y - t->position.y);
            const double d_cur = std::hypot(rt.position.x - cur.position.x, rt.position.y - cur.position.y);
            if (std::min(d_orig, d_cur) <= dup_max_m_) {
              mark_target(vid, "picked");
            }
            break;
          }
        }
      }
      last_verified_target_id_ = -1;
      flag_duplicates(*t);
      if (cur.id != t->id || std::hypot(cur.position.x - t->position.x, cur.position.y - t->position.y) > 0.01) {
        flag_duplicates(cur);
      }
      dropped_ = false;
      carrying_ = true;   // watched at 10 Hz until the place: a gripper that closes fully = item lost on the way
      const bool delivered = deliver_item(latched_class, vla_prompt);
      carrying_ = false;
      if (dropped_) {
        ++run_transport_drops_;
        handle_drop(label, *t);
        if (abort_) {return;}
        lost_item_retry(t->id, label);
        if (run_transport_drops_ >= 4) {
          emit_event("PICK", label + ": run transport-drop budget (4) reached -> deferring drop spot");
          record_delivery_fail_spot(drop_x_, drop_y_, deferred_fails_at(t->position.x, t->position.y));
        }
        continue;   // the re-scan put the item back in the registry: the pick loop goes for it again
      }
      if (!delivered && deliver_blocker_id_ >= 0 && !abort_ && is_physically_holding()) {
        // the way to the bin is shut by other trash: set this item aside, the blocker is picked next, then this one
        ++bin_block_swaps_;
        priority_target_id_ = deliver_blocker_id_;
        priority_reason_ = "it blocked the way to a bin";
        deliver_blocker_id_ = -1;
        emit_event("PICK", label + ": bin way shut -> item aside, trash #" + std::to_string(priority_target_id_) +
          " next (swap " + std::to_string(bin_block_swaps_) + "/" + std::to_string(bin_block_swap_max_) + ")");
        set_item_aside(label, *t, priority_target_id_);
        if (abort_) {return;}
        lost_item_retry(t->id, label);
        continue;
      }
      if (!delivered) {
        if (abort_) {return;}
        ++bin_fail_items;
        const int prev_dfails = deferred_fails_at(t->position.x, t->position.y);
        // the bin may not stand where it was registered (moved, far read on the slot plane, wrong guess): the next
        // delivery to it reads its tag again instead of driving to the same pose — ONLY when the robot actually
        // arrived at the bin slot (`deliver_reached_bin_slot_`) and tag confirmation / placement failed there (never
        // when Nav2 merely stalled in the corridor before reaching the bin, or pocket_enter refused bay clearance).
        if (deliver_reached_bin_slot_ && !pocket_geometry_refused_ && !dropped_) {
          forget_bin(last_deliver_tag_, "delivery failed");
        }
        if (is_physically_holding()) {
          set_item_down(label, *t);
          if (abort_) {return;}
          lost_item_retry(t->id, label);
          const int dfails = record_delivery_fail_spot(drop_x_, drop_y_, prev_dfails);
          if (dfails >= 2) {
            // the same item only when it is the one candidate at the set-down spot (several
            // near it = cannot tell which, skip none and leave them deferred)
            std::vector<int> near;
            for (const auto & cand : registry()) {
              if ((cand.status == "candidate" || cand.status == "blocked") &&
                std::hypot(cand.position.x - drop_x_, cand.position.y - drop_y_) <= 0.18)
              {
                near.push_back(cand.id);
              }
            }
            if (near.size() == 1) {
              mark_target(near[0], "blocked");
              target_blocked_until_[near[0]] = ros_s() + std::max(blocked_retry_s_, 30.0);
              emit_event("PICK", label + ": delivery failed " + std::to_string(dfails) +
                "x at set-down spot -> target #" + std::to_string(near[0]) + " deferred; target remains required");
            } else {
              emit_event("PICK", label + ": delivery failed " + std::to_string(dfails) + "x at set-down spot, " +
                std::to_string(near.size()) + " candidates there -> none skipped, they stay deferred");
            }
          } else {
            emit_event("PICK", label + ": set-down spot deferred (" + std::to_string(dfails) +
              "/2) -> trying other open items first");
          }
        }
        if (bin_fail_items >= bin_fail_max_items_) {
          if (!stuck_) {return_to_start_safely("bin_nav_failed_recovering_home");}
          emit_run_result("bin delivery failed for " + std::to_string(bin_fail_items) + " items", collected, unverified);
          return;
        }
        // the gripper is empty now: read that bin's tag with the wrist camera before the next pick (while carrying only
        // the Pi camera may look, and it may not see the tag / not exist in the sim)
        // ... unless trash lies right beside the robot: driving off to the bin look first left the robot boxed in by
        // those marks (set down beside #0/#2, then no Nav2 plan out of there, stuck). Pick the
        // nearest one first; the bin's tag is read again on the way to the next delivery.
        bool needs_close_read = false;
        if (last_deliver_tag_ >= 0) {
          std::lock_guard<std::mutex> lock(bin_mutex_);
          needs_close_read = bin_needs_close_read_.count(last_deliver_tag_) > 0;
        }
        if (!abort_ && !stuck_ && !carrying_ && last_deliver_tag_ >= 0 && !usable_bin(last_deliver_tag_) &&
          !needs_close_read && bin_reread_skip_near_m_ > 0.0)
        {
          double rx = 0, ry = 0, ryaw = 0;
          int near_id = -1;
          double near_d = bin_reread_skip_near_m_;
          if (map_pose(rx, ry, ryaw)) {
            for (const auto & o : registry()) {
              if (!target_due(o) || deferred_fails_at(o.position.x, o.position.y) > 0) {continue;}
              const double d = std::hypot(o.position.x - rx, o.position.y - ry);
              if (d < near_d) {near_d = d; near_id = o.id;}
            }
          }
          if (near_id >= 0) {
            priority_target_id_ = near_id;
            priority_reason_ = "right beside the robot after the set-down (bin re-read later)";
            emit_event("LOC3D", "bin tag " + std::to_string(last_deliver_tag_) + " unknown after the failed delivery, "
              "but trash #" + std::to_string(near_id) + " is " + std::to_string(std::lround(near_d * 1000)) +
              " mm away -> pick it first, read the bin on the way to place");
            continue;
          }
        }
        if (!abort_ && !stuck_ && !carrying_ && last_deliver_tag_ >= 0 && !usable_bin(last_deliver_tag_)) {
          emit_event("LOC3D", "bin tag " + std::to_string(last_deliver_tag_) + " unknown after the failed delivery: "
            "reading it now with the arm free");
          stow_arm_home(false);
          find_bin(last_deliver_tag_);
          {
            std::lock_guard<std::mutex> lock(bin_mutex_);
            bin_needs_close_read_.erase(last_deliver_tag_);
          }
          if (pocket_ctx_.state != PocketState::OUTSIDE && !pocket_exit_retry(0.0, 0.0, 0.0, "bin_reread_exit")) {
            abort_ = true;
            publish_hold();
            emit_event("HOLD_STOP", "pocket exit failed after the bin re-read -> blocking Nav2 for safety");
            return;
          }
          stow_arm_home(false);
        }
        continue;   // next item (the set-down one is a candidate again)
      }
      // only a placement the image check confirmed counts; unverified stays out of the numerator
      if (place_verified_) {
        ++collected;
        int type_tag = known_trash_type_tag(latched_class);
        if (type_tag < 0) {
          const auto type_it = target_type_tags_.find(cur.id);
          if (type_it != target_type_tags_.end()) {type_tag = type_it->second;}
        }
        if (type_tag >= 0) {
          delivered_type_tags_.insert(type_tag);
          emit_event("PICK", "verified delivery class=" + std::to_string(type_tag) + " | completed types=" +
            std::to_string(delivered_type_tags_.size()) + "/3");
        } else if (requires_all_trash_types()) {
          emit_event("WARN", "placement verified but trash class is unknown; full mission remains incomplete");
        }
      } else {
        ++unverified;
      }
      run_collected_ = collected;
      run_unverified_ = unverified;
      emit_event("PICK", "completed_items=" + std::to_string(collected) + "/" + std::to_string(target_trash_count_) +
        (unverified ? ", unverified " + std::to_string(unverified) : std::string()));
      if (run_mode_ == "unit_eval") {break;}
      // Bin tags were surveyed once before picking. Keep their cached poses for the rest of this mission.
    }
    if (abort_) {return;}
    if (!stuck_) {
      return_to_start_safely("search_mission_finished");   // skipped in unit_eval unless return_to_start_always
    }
    emit_run_result("search mission finished", collected, unverified);
  }

  // Run result: SUCCESS only when every item the run was set up for (1 in unit_eval) was placed and confirmed by
  // the fresh observation; anything less is FAIL with the counts (partial / unverified / stuck stay out of the
  // numerator of the autonomous success rate). Whether returning home is part of success is the mission spec's
  // call: the detail says only whether the run ended stuck.
  void emit_run_result(const std::string & what, int collected, int unverified)
  {
    result_emitted_ = true;
    const int need = run_mode_ == "unit_eval" ? 1 : target_trash_count_;
    const bool classes_complete = !requires_all_trash_types() ||
      (delivered_type_tags_.count(tag_can_) && delivered_type_tags_.count(tag_pet_) &&
      delivered_type_tags_.count(tag_paper_));
    const std::string counts = "collected=" + std::to_string(collected) + "/" + std::to_string(need) +
      ", unverified=" + std::to_string(unverified) + (stuck_ ? ", STUCK" : "");
    std::string targets;
    if (search_enabled_) {targets = " | targets: " + registry_text();}
    if (collected >= need && classes_complete && !stuck_) {
      emit_event("SUCCESS", what + ", " + counts + targets);
    } else if (collected > 0) {
      emit_event("FAIL", what + ", partial: " + counts + targets);
    } else {
      emit_event("HOLD_STOP", what + ", 0 items confirmed: " + counts + targets);
    }
  }

  void run_mission_loop(const std::string & user_instruction)
  {
    current_run_id_ = "run_" + std::to_string(std::time(nullptr));
    const std::string vla_prompt =
      (user_instruction.empty() || user_instruction.find("시작") != std::string::npos) ?
      "pick nearest trash" : user_instruction;
    // ROS time / wall time: 1 on the robot, the real-time factor under Isaac (use_sim_time). Isaac can be slow for a
    // few seconds right after the stack comes up (0.33 at the start): measure again
    // every 2 s for up to clock_wait_s before refusing
    double rate = measure_clock_rate(1.0);
    for (double waited = 0.0; min_clock_rate_ > 0.0 && rate < min_clock_rate_ && waited < clock_wait_s_ && !abort_;
      waited += 3.0)
    {
      RCLCPP_WARN(get_logger(), "시뮬레이션 시계 속도 %.2f < 기준 %.2f | 재측정 중 (%.0f/%.0f초)", rate,
        min_clock_rate_, waited, clock_wait_s_);
      std::this_thread::sleep_for(2s);
      rate = measure_clock_rate(1.0);
    }
    run_t0_ = now();
    stuck_ = false;
    stuck_fails_ = 0;
    stuck_level_ = 0;
    retry_pass_ = 0;
    tb_ = TargetBudget{};
    char rate_txt[64];
    std::snprintf(rate_txt, sizeof(rate_txt), " clock_rate=%.2f", rate);
    battery_warned_ = false;
    battery_armed_ = false;   // the in-run monitor starts after the START gate below

    // Wait for both Nav2 (/navigate_to_pose) AND RPi hardware DDS endpoints (/arm_controller/joint_trajectory,
    // /gripper_controller/joint_trajectory, /joint_states) BEFORE emitting START or moving v1_00: over Wi-Fi FastDDS a
    // freshly spawned mission_node needs 10-30 s of UDP EDP matching (v1_00..04 ran before
    // arm_pub_ matched RPi, so the arm never moved and battery logged n/a).
    if (!dry_run_) {
      if (!skip_nav_) {
        bool nav_ok = false;
        for (double waited = 0.0; !nav_ok && waited < nav_server_wait_s_ && !abort_; waited += 5.0) {
          nav_ok = nav_client_->wait_for_action_server(5s);
          if (!nav_ok) {
            RCLCPP_WARN(get_logger(), "Nav2 이동 서버 검색 중 (%.0f/%.0f초)", waited + 5.0,
              nav_server_wait_s_);
          }
        }
        if (!nav_ok && abort_) {return;}
        if (!nav_ok) {
          emit_event("HOLD_STOP", "NavigateToPose action server not discovered within " +
            std::to_string(static_cast<int>(nav_server_wait_s_)) + " s (DDS discovery); nothing moved");
          return;
        }
      }
      const double hw_wait_max_s = std::max(20.0, nav_server_wait_s_);
      bool hw_ok = false;
      for (double waited = 0.0; !abort_ && waited < hw_wait_max_s; waited += 0.25) {
        bool js_seen = false;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          js_seen = gripper_seen_;
        }
        if (js_seen && arm_pub_->get_subscription_count() > 0 && gripper_pub_->get_subscription_count() > 0) {
          hw_ok = true;
          break;
        }
        if (std::fmod(waited + 0.25, 4.0) < 0.26) {
          RCLCPP_WARN(
            get_logger(),
            "로봇 연결 대기 | 관절=%d, 팔 구독=%zu, 그리퍼 구독=%zu, %.0f/%.0f초",
            js_seen ? 1 : 0, arm_pub_->get_subscription_count(), gripper_pub_->get_subscription_count(),
            waited + 0.25, hw_wait_max_s);
        }
        std::this_thread::sleep_for(250ms);
      }
      if (!hw_ok && abort_) {return;}
      if (!hw_ok) {
        emit_event("HOLD_STOP", "Robot arm/joint_states DDS endpoints not matched within " +
          std::to_string(static_cast<int>(hw_wait_max_s)) + " s; nothing moved");
        return;
      }
    }

    const double batt_v = battery_voltage();   // < 0: no /battery_broadcaster/values (sim, or old robot bringup)
    char batt_txt[48];
    std::snprintf(batt_txt, sizeof(batt_txt), batt_v > 0.0 ? " battery=%.2fV" : " battery=n/a", batt_v);

    emit_event(
      "START",
      "instruction='" + user_instruction + "' target_count=" +
      std::to_string(target_trash_count_) + " max_retries=" + std::to_string(max_retries_) +
      (search_enabled_ ? " search=trash_search_node" : " search=waypoints") + rate_txt + batt_txt);
    if (!dry_run_ && batt_v > 0.0 && battery_min_start_v_ > 0.0 && batt_v < battery_min_start_v_) {
      emit_event("HOLD_STOP", std::string("battery too low:") + batt_txt + " < battery_min_start_v " +
        fmt_v(battery_min_start_v_) + " (arm servos drop out near 11.6 V); charge it; nothing moved");
      return;
    }
    battery_armed_ = true;
    if (min_clock_rate_ > 0.0 && rate < min_clock_rate_) {
      emit_event("HOLD_STOP", std::string("clock too slow:") + rate_txt + " < min_clock_rate " +
        std::to_string(min_clock_rate_).substr(0, 4) + " (Isaac on battery / overloaded?); nothing moved");
      return;
    }

    if (search_enabled_) {
      result_emitted_ = false;
      run_collected_ = run_unverified_ = 0;
      run_search_mission(vla_prompt);
      // every way out of the run leaves one result event (an abort / safety hold returns early without one)
      if (!result_emitted_) {
        emit_run_result(std::string("run ended early") + (abort_ ? " (abort / safety hold)" : ""), run_collected_,
          run_unverified_);
      }
      return;
    }

    const auto waypoints = build_search_waypoints();
    int collected_count = 0;
    size_t wp_idx = 0;
    int consecutive_empty_wps = 0;

    while (!abort_ && collected_count < target_trash_count_) {
      const auto & wp = waypoints[wp_idx % waypoints.size()];
      const std::string wp_label = "search_wp_" + std::to_string(wp_idx % waypoints.size());
      if (!run_nav_leg(wp, wp_label)) {
        break;
      }

      std::string latched_item_class;
      const PickOutcome res = attempt_pick(vla_prompt, collected_count + 1, wp_label, latched_item_class);
      if (res == PickOutcome::ABORT) {
        return;
      }

      if (res == PickOutcome::HOLD) {
        consecutive_empty_wps++;
        wp_idx++;
        if (consecutive_empty_wps >= static_cast<int>(waypoints.size())) {
          // All search zones have 0 graspable trash -> return to start immediately!
          return_to_start_safely("0_trash_remaining_in_all_zones");
          emit_run_result("no graspable trash left in any zone", collected_count, 0);
          return;
        }
        continue;
      }

      if (res == PickOutcome::FAILED) {
        // Exhausted `max_retries_` on this item -> do NOT freeze! Stow arm and advance/return home.
        emit_event("FAIL", "max_retries_exhausted_at_" + wp_label + "_moving_on");
        wp_idx++;
        consecutive_empty_wps++;
        if (consecutive_empty_wps >= static_cast<int>(waypoints.size())) {
          return_to_start_safely("retries_exhausted_returning_home");
          return;
        }
        continue;
      }

      consecutive_empty_wps = 0;
      if (!deliver_item(latched_item_class, vla_prompt)) {
        if (abort_ || uncertain_low_release_latched_.load()) {
          stop_base();
          return;
        }
        return_to_start_safely("bin_nav_failed_recovering_home");
        return;
      }

      collected_count++;
      emit_event(
        "PICK",
        "completed_items=" + std::to_string(collected_count) + "/" +
        std::to_string(target_trash_count_));

      // In single-item unit_eval mode, stop after 1 item
      if (run_mode_ == "unit_eval") {
        break;
      }
    }

    if (!abort_) {
      return_to_start_safely("mission_loop_finished");
      emit_run_result("mission loop finished", collected_count, 0);
    }
  }

  std::string run_mode_;
  std::string mission_version_;
  std::string current_run_id_;
  bool skip_nav_{false};
  bool dry_run_{false};
  bool enable_drop_leg_{true};
  bool return_to_start_always_{true};

  int target_trash_count_{3};
  bool require_all_trash_types_{true};
  std::map<int, int> target_type_tags_;
  std::set<int> delivered_type_tags_;
  int max_retries_{2};
  double holding_threshold_m_{-0.0063};
  double gripper_open_m_{0.019};
  double gripper_close_m_{-0.0084};
  double retreat_distance_m_{0.0};
  double retreat_speed_mps_{0.06};

  double cam_x_m_{0.117};
  double cam_y_m_{0.0325};
  double cam_z_m_{0.087};
  double cam_pitch_deg_{0.0};
  int tag_can_{30};
  int tag_pet_{31};
  int tag_paper_{32};
  double tag_standoff_m_{0.34};

  std::vector<double> start_pose_;
  std::vector<double> workstation_pose_;
  std::vector<double> extra_waypoints_flat_;
  double vla_act_timeout_s_{20.0};
  double nav_timeout_s_{60.0};
  int verify_min_depth_pts_{40};
  int verify_max_depth_mm_{850};

  cv::Ptr<cv::aruco::Dictionary> aruco_dict_;
  cv::Ptr<cv::aruco::DetectorParameters> aruco_params_;

  std::atomic<bool> busy_{false};
  std::atomic<bool> abort_{false};
  rclcpp::Subscription<control_msgs::msg::Float64Values>::SharedPtr battery_sub_;
  mutable std::mutex battery_mutex_;
  std::deque<std::pair<double, double>> battery_v_;
  double battery_median_v_{-1.0}, battery_t_{0.0};
  double battery_min_start_v_{11.7}, battery_warn_v_{11.7}, battery_stop_v_{11.6};
  bool battery_warned_{false};
  std::atomic<bool> battery_armed_{false};
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr hold_pub_;
  rclcpp::TimerBase::SharedPtr hold_timer_;
  std::atomic<bool> vla_hold_{false};
  std::atomic<bool> vla_done_{false};
  std::atomic<bool> vla_rear_guard_busy_{false};
  std::thread worker_;

  std::mutex state_mutex_;
  double gripper_pos_m_{0.0};
  bool gripper_current_ok_{false};
  std::deque<std::pair<std::chrono::steady_clock::time_point, double>> gripper_current_hist_;   // |A|
  double grasp_current_min_a_{0.10};
  double grasp_current_window_s_{0.3};
  double grasp_current_close_margin_m_{0.0005};
  bool depth_grasp_check_{true};
  double depth_grasp_window_s_{2.5};
  double depth_grasp_body_mm_{55.0};
  double depth_grasp_near_mm_{200.0};
  double depth_grasp_held_min_{0.20};
  double depth_grasp_empty_max_{0.10};
  int depth_grasp_min_frames_{4};
  bool gripper_seen_{false};
  uint64_t gripper_seq_{0};
  std::chrono::steady_clock::time_point gripper_rx_steady_{};
  bool fold_watch_active_{false};
  uint64_t fold_watch_samples_{0};
  double fold_watch_min_m_{0.0}, fold_watch_max_m_{0.0};
  bool release_watch_active_{false};
  bool release_watch_verified_{false};
  int release_watch_hits_{0};
  int64_t release_watch_causal_floor_ns_{0};
  int64_t release_watch_post_floor_ns_{0};
  std::chrono::steady_clock::time_point release_watch_post_t0_{};
  std::array<double, 4> release_watch_target_q_{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> release_watch_min_q_{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> release_watch_max_q_{0.0, 0.0, 0.0, 0.0};
  int64_t release_watch_anchor_stamp_ns_{0};
  std::chrono::steady_clock::time_point release_watch_anchor_rx_{};
  int64_t release_watch_prev_stamp_ns_{0};
  std::chrono::steady_clock::time_point release_watch_prev_rx_{};
  std::string latest_detected_class_;
  std::string latest_gpt_width_class_;
  std::map<std::string, int> class_votes_;

  std::mutex frame_mutex_;
  factrio_interfaces::msg::RgbdFrame::ConstSharedPtr latest_frame_;
  uint64_t latest_frame_seq_{0};

  rclcpp::Publisher<factrio_interfaces::msg::RunEvent>::SharedPtr event_pub_;
  rclcpp::Publisher<factrio_interfaces::msg::ObjectPose>::SharedPtr pose_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr vla_inst_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr vla_stop_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp_action::Client<FollowJointTrajectory>::SharedPtr arm_fjt_client_;
  rclcpp_action::Client<FollowJointTrajectory>::SharedPtr gripper_fjt_client_;
  std::shared_ptr<ActiveArmFjtOwner> active_arm_fjt_;
  std::mutex arm_fjt_owner_mutex_;
  std::atomic<bool> arm_motion_inhibited_until_fjt_clear_{false};
  std::atomic<bool> uncertain_low_release_latched_{false};
  std::deque<ArmPoseSample> arm_pose_hist_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr nav_client_;
  rclcpp_action::Client<Spin>::SharedPtr spin_client_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr goal_checker_pub_;
  std::string precise_goal_checker_{"precise_bin_goal_checker"};
  std::string general_goal_checker_{"general_goal_checker"};
  std::string last_goal_checker_;
  double precise_xy_tol_m_{0.05}, precise_yaw_tol_rad_{0.12}, yaw_spin_xy_max_m_{0.06};
  double depart_align_min_deg_{45.0}, depart_align_lookahead_m_{0.25};
  double depart_open_clearance_m_{0.38}, depart_open_min_deg_{115.0};
  rclcpp_action::Client<ApproachPoint>::SharedPtr approach_client_;
  rclcpp_action::Client<ComputePathToPose>::SharedPtr path_client_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  bool home_fine_align_{true};
  double home_reverse_max_m_{0.30};
  double approach_timeout_s_{30.0};

  bool search_enabled_{true};
  std::vector<double> search_viewpoints_flat_;
  bool search_nav_first_{false};
  std::vector<double> search_postures_v1_, search_postures_v2_;
  double search_settle_s_{0.3};
  double search_capture_timeout_s_{5.0};
  bool pick_enabled_{true};
  bool clear_costmaps_before_nav_{false};
  bool clear_costmaps_always_{false};
  bool costmap_clear_pending_{false};
  bool verify_enabled_{true};
  std::vector<double> verify_postures_;
  double verify_seen_ratio_{0.6};
  double verify_radius_m_{0.08};
  rclcpp::Client<nav2_msgs::srv::ClearEntireCostmap>::SharedPtr clear_global_client_, clear_local_client_;
  int pick_min_obs_{1};
  bool drive_scan_enabled_{false};
  std::vector<double> drive_scan_q234_;
  double drive_scan_j1_max_{2.8}, drive_scan_speed_{0.7}, drive_scan_period_s_{0.6};
  int drive_scan_min_obs_{2};
  std::atomic<bool> drive_scan_run_{false};
  std::thread drive_scan_thread_;
  int drive_scan_seq_{0};
  bool target_gaze_enabled_{true};
  double target_gaze_j1_speed_{1.75};
  double target_gaze_hold_j1_rad_{0.12}, target_gaze_hold_pitch_rad_{0.08};
  double target_gaze_turn_hold_rad_s_{0.0}, target_gaze_xy_tau_s_{0.30}, target_gaze_j1_max_rad_{3.05};
  double face_target_min_deg_{0.0};
  std::atomic<bool> target_gaze_run_{false};
  std::atomic<bool> target_gaze_paused_{false};
  std::thread target_gaze_thread_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  std::mutex odom_twist_mutex_;
  bool odom_twist_valid_{false};
  double odom_vx_{0.0}, odom_wz_{0.0};
  std::chrono::steady_clock::time_point odom_twist_rx_{};
  std::chrono::steady_clock::time_point last_base_motion_tp_{};
  double pi_cam_yaw_bias_rad_{0.0};
  double bin_tag_max_wall_res_m_{0.032};
  double bin_far_max_wall_res_m_{0.05};
  bool rear_cam_check_enabled_{true};
  double rear_cam_min_dist_m_{0.03}, rear_cam_stop_margin_m_{0.060};
  int rear_cam_min_pts_{14};
  double rear_cam_min_z_m_{0.024}, rear_cam_max_z_m_{0.360};
  double arm_joint1_x_m_{-0.080}, reach_margin_m_{0.010}, reach_axis_max_rad_{0.61};
  double given_up_radius_m_{0.15};
  double bin_exit_min_m_{0.16}, depart_creep_max_m_{0.40};
  bool axis_approach_now_{false};   // approach_target() is driving to a lying item's axis end (clear_goal keeps the line)
  std::vector<double> reach_upright_r_{0.235, 0.292}, reach_lying_r_{0.208, 0.352};
  double pick_nav_standoff_m_{0.45};
  double pick_standoff_m_{0.22};
  bool pick_handoff_enabled_{true};
  double pick_handoff_m_{0.22}, pick_handoff_lat_m_{0.06}, pick_handoff_yaw_deg_{10.0};
  std::vector<double> pick_nav_angles_deg_;
  bool select_by_path_{true};
  double select_plan_timeout_s_{2.0};
  double axis_approach_max_h_m_{0.085};
  double axis_approach_min_len_m_{0.085};
  std::vector<double> axis_approach_offsets_deg_;
  int pick_reposition_max_{1};
  bool gpt_reposition_ok_{false};   // next gpt_action pick request still has orientation / reach re-approach left
  bool gpt_cut_off_ok_{false};      // next gpt_action pick request still has 1-time cut-off backoff left
  std::string last_pick_res_;       // last attempt_pick backend result
  std::map<int, double> target_axis_;   // long axis (map, rad) measured at look; overrides the search footprint
  // search-time posture from tools/target_pose/target_pose_gpt.py (GPT crop -> axis ends -> floor plane)
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pose_req_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr pose_res_sub_;
  std::mutex pose_mutex_;
  std::vector<std::string> pose_results_;
  std::set<int> target_upright_;   // GPT: standing (any heading grasps)
  std::set<int> target_lying_;     // GPT: lying (only along its axis)
  double target_pose_wait_s_{0.0};
  nlohmann::json gpt_object_;           // "object" of the last /gpt_action/result (base_link)
  std::string gpt_reject_reason_;
  std::array<double, 4> arm_q_{0.0, 0.0, 0.0, 0.0};
  std::array<uint64_t, 4> arm_seq_{0, 0, 0, 0};
  std::array<int64_t, 4> arm_stamp_ns_{0, 0, 0, 0};
  std::array<std::chrono::steady_clock::time_point, 4> arm_rx_steady_{};
  int64_t gripper_stamp_ns_{0};
  rclcpp::Client<SearchCapture>::SharedPtr capture_client_;
  rclcpp::Client<MarkTarget>::SharedPtr mark_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr reset_client_;
  rclcpp::Client<NextViewpoint>::SharedPtr viewpoint_client_;
  bool explore_enabled_{true};
  int explore_max_viewpoints_{6};
  double explore_budget_s_{240.0};
  double blocked_retry_s_{20.0};
  double blocked_radius_m_{0.20};
  int blocked_max_waits_{2};
  int target_block_max_{1};
  double explore_fail_radius_m_{0.25};
  double target_budget_s_{300.0};
  int target_nav_goals_max_{5}, target_escapes_max_{2}, target_angles_max_{2};
  int stuck_fail_max_{3};
  double dup_min_m_{0.06}, dup_max_m_{0.15};
  int dup_nav_goals_max_{2};
  std::map<int, int> dup_of_;   // suspect id -> picked target id (per run)
  double stuck_radius_m_{0.15};
  // per run (worker thread only). blocked_until times are ROS seconds (sim speed under Isaac)
  struct BlockedSpot
  {
    double x, y;
    double until;
    std::string label;
  };
  std::vector<BlockedSpot> blocked_viewpoints_;
  std::map<int, double> target_blocked_until_;
  // one pick-loop visit of a target (active only around its approach / pick, not the bin delivery)
  struct TargetBudget
  {
    bool active{false};
    int id{-1};
    double t0{0.0};
    int goals{0}, escapes{0}, angles{0};
    int goals_max{0}, angles_max{0};
    std::string spent;   // why it ran out ("" = not yet)
  };
  TargetBudget tb_;
  // stuck detector: failed Nav2 goals in a row sent from near (stuck_x_, stuck_y_)
  int stuck_fails_{0};
  double stuck_x_{0.0}, stuck_y_{0.0};
  int explore_max_viewpoints_param_{6};
  double explore_budget_s_param_{240.0};
  int retry_pass_{0}, retry_passes_{1}, retry_explore_viewpoints_{3};
  double retry_explore_budget_s_{120.0}, retry_min_left_s_{180.0};
  int stuck_level_{0};   // recovery rungs used in the current stuck episode
  int stuck_levels_max_{3};
  double stuck_wait_s_{8.0};
  uint16_t last_nav_error_code_{0};   // NavigateToPose result error_code of the last failed goal (0 = none)
  std::atomic<bool> stuck_{false};
  std::map<int, int> target_blocks_;
  int explore_count_{0};
  double explore_spent_s_{0.0};
  bool explore_exhausted_{false};
  int target_waits_{0};
  rclcpp::Subscription<factrio_interfaces::msg::TrashTargets>::SharedPtr targets_sub_;
  std::string pick_backend_{"vla"};
  std::string place_backend_{"mission"};
  std::string gpt_pick_instruction_;
  double gpt_pick_timeout_s_{120.0};
  double gpt_place_timeout_s_{150.0};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr gpt_inst_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr gpt_cancel_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr gpt_result_sub_;
  std::mutex gpt_mutex_;
  std::string gpt_result_;
  double bin_nav_standoff_m_{0.40};
  std::vector<double> bin_look_flat_;
  std::vector<double> bin_slots_flat_;
  std::vector<double> bin_slots_nominal_flat_;
  double bin_far_max_range_m_{2.0}, bin_far_max_bearing_rad_{0.47}, bin_far_slot_dy_m_{0.15};
  double bin_far_look_skip_m_{0.12}, bin_far_look_near_m_{0.30};
  std::string bin_tag_camera_{"wrist"};
  std::vector<double> bin_view_q_;
  double bin_tag_size_m_{0.048}, bin_place_dist_m_{0.33};
  bool bin_confirm_inferred_{false};
  uint64_t wrist_tag_seq_{0};
  double bin_wrist_max_range_m_{1.0}, bin_survey_front_m_{0.80};
  std::vector<double> bin_survey_xyyaw_;
  std::vector<int> bin_pocket_slots_;
  double pocket_entry_back_m_{0.10}, pocket_exit_drive_m_{0.45}, pocket_direct_max_m_{1.0}, sweep_pad_m_{0.01};
  bool corridor_waypoints_enabled_{true};
  double corridor_wp_handoff_m_{0.20};
  double pocket_stage_m_{0.20};
  bool pocket_candidate_planning_{false};
  bool pocket_fixed_{true};
  std::vector<double> pocket_fixed_stage_{1.26, 0.05, -90.0}, pocket_fixed_dock_{1.26, -0.27, -90.0};
  double pocket_fixed_clear_m_{0.018};
  double short_leg_direct_m_{0.25};
  std::vector<double> corridor_hubs_xy_{-0.08, 0.30, 0.55, 0.28, 1.05, 0.30, 0.98, 0.78};
  double bin_route_radius_m_{0.60}, bin_direct_max_m_{1.0};
  double bin_route_detour_max_m_{0.40}, bin_block_line_m_{0.45};
  bool bin_survey_at_start_{false};
  bool prepick_bin_slot_stops_{false};
  double pocket_mouth_rj1_m_{0.312};
  double pocket_reach_tol_m_{0.025};
  int pocket_redock_max_{2};
  double turn_scan_pad_m_{0.01};
  double pi_tag_connect_s_{12.0};
  double verify_flat_max_h_m_{0.035};
  int bin_block_swap_max_{2}, bin_block_swaps_{0};
  int priority_target_id_{-1};
  std::string priority_reason_;   // event text for the priority pick
  double bin_reread_skip_near_m_{0.60};
  bool trust_gripper_on_transparent_{true};
  double transparent_hold_min_m_{0.0010};
  double transparent_hold_max_m_{0.0170};
  std::optional<std::array<double, 2>> gpt_place_xy_;   // next gpt_action floor place: this spot (base_link)   // trash that shut the way to a bin: picked next
  int deliver_blocker_id_{-1};   // set by deliver_item: no way to the bin, this trash is in it
  std::map<int, double> planned_dir_;   // target id -> approach direction (map, rad) the selection planned
  std::map<int, ApproachCand> planned_cand_;
  // stop decided right after the search, per target id: the candidate and the target position it was planned for
  struct StopPlan {ApproachCand c; double tx, ty;};
  std::map<int, StopPlan> stop_plan_;
  double side_reach_penalty_m_{1.0};
  double stop_room_max_m_{0.25};
  double stop_room_weight_{4.0};
  std::string last_cand_table_;   // candidates of the last approach_plan_m (log)   // target id -> best approach candidate (side-reach or nose-on)
  double pocket_exit_max_head_err_rad_{0.79};
  double side_align_min_rad_{0.14}, vla_side_yaw_tol_rad_{0.70};
  double side_dock_clear_m_{0.025}, side_dock_retreat_max_m_{0.05}, side_dock_away_max_m_{0.04};
  double side_dock_min_clear_m_{0.010};
  double bin_check_wall_m_{0.012}, bin_check_min_z_m_{0.012}, bin_check_max_z_m_{0.150};
  int bin_check_min_pts_{40};
  double pocket_turn_dist_m_{0.42}, pocket_entry_m_{0.55}, pocket_min_gap_m_{0.46}, pocket_turn_bias_m_{0.038};
  bool pocket_geometry_refused_{false};
  bool deliver_reached_bin_slot_{false};
  int pocket_open_side_{1};
  enum class PocketState {OUTSIDE, ENTERING, AT_TURN, AT_PLACE, RETURNING, EXITING};
  struct PocketContext
  {
    PocketState state{PocketState::OUTSIDE};
    int slot{-1};
    bool side_place{false};
    bool fixed{false};   // entered by pocket_enter_fixed (fixed stage -> dock, facing along the bay)
    double entry_ox{0.0}, entry_oy{0.0};
    double turn_ox{0.0}, turn_oy{0.0};
    double yaw_in_odom{0.0}, yaw_place_odom{0.0};
  };
  PocketContext pocket_ctx_;
  double scan_rx_timeout_s_{0.45}, scan_future_tol_s_{0.20};
  std::chrono::steady_clock::time_point scan_rx_{};
  double bin_stage_m_{0.0}, bin_finish_m_{0.35};
  int bin_far_min_frames_{3};
  std::vector<double> bin_far_look_;
  std::map<int, std::vector<int>> far_votes_;   // tag -> far-read votes per slot
  std::map<int, std::vector<std::pair<double, int>>> far_y_;   // tag -> per slot: sum of ray y on the tag plane, n
  std::vector<int64_t> bin_look_slots_;
  double bin_look_accept_m_{0.09};
  double depart_free_m_{0.20};
  double nav_stall_s_{8.0}, nav_stall_xy_m_{0.02}, nav_stall_yaw_rad_{0.08};
  bool skip_viewpoints_when_found_{true};
  double set_down_clear_m_{0.30};
  std::vector<double> set_down_grid_flat_{-0.40, 1.00, -0.40, 1.00};
  double set_down_keep_clear_m_{0.40};
  int set_down_stage_max_{4};
  double bin_slot_match_m_{0.12};
  double bin_max_tag_range_m_{2.0};
  double bin_skip_radius_m_{0.25};
  int bin_search_spin_steps_{8};
  bool transit_tag_read_{true};
  double transit_tag_range_m_{1.0}, transit_tag_fov_rad_{0.61}, transit_tag_view_rad_{0.70}, transit_max_turn_rate_{0.30};
  char transit_cam_{0};               // 0 off, 'w' wrist D435, 'p' front Pi camera (on only while a leg runs)
  bool transit_owned_{false};         // turned on by the transit reader (another reader's camera is left on)
  int transit_slot_{-1}, transit_frames_{0}, transit_sightings_{0};
  double transit_prev_t_{-1.0}, transit_prev_yaw_{0.0};
  std::map<int, int> transit_n0_;     // tag -> near reads when the camera went on
  std::atomic<bool> transit_active_{false}, transit_turning_{false};
  std::mutex bin_mutex_;
  std::map<int, BinSum> bins_;
  std::set<int> locked_bin_tags_;
  std::map<int, DockUBoxEntry> bin_ubox_poses_;
  std::map<int, uint64_t> bin_forget_gen_;
  std::mutex targets_mutex_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  std::mutex map_mutex_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr map_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_sub_;
  std::atomic<uint64_t> costmap_rx_{0};
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr costmap_;
  bool goal_trash_check_{true};
  double goal_trash_margin_m_{0.03};
  double goal_shift_max_m_{0.30};
  double goal_wall_margin_m_{0.02};
  double goal_trash_padding_m_{0.01};
  double goal_trash_min_radius_m_{0.03};
  std::vector<double> footprint_;
  double circ_radius_m_{0.26};
  std::atomic<bool> last_goal_shifted_{false};
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  std::mutex scan_mutex_;
  sensor_msgs::msg::LaserScan::ConstSharedPtr scan_;
  bool nav_reverse_recovery_{true};
  double nav_reverse_m_{0.08};
  double nav_reverse_speed_mps_{0.05};
  double nav_reverse_margin_m_{0.03};
  int nav_reverse_max_per_leg_{1};
  double approach_retrace_max_m_{0.25};
  std::atomic<bool> carrying_{false}, dropped_{false};
  double drop_x_{0.0}, drop_y_{0.0};
  int drop_scans_{0};
  int bin_nav_retries_{1};
  double vla_bin_dock_m_{0.235};
  double bin_center_from_tag_m_{0.0965};
  double bin_box_length_m_{0.246}, bin_box_depth_m_{0.196};
  size_t last_bin_marks_{0};
  std::vector<std::array<double, 2>> last_bin_xy_;
  rclcpp::Publisher<factrio_interfaces::msg::TrashTargets>::SharedPtr bin_marks_pub_;
  rclcpp::TimerBase::SharedPtr bin_marks_timer_;
  int bin_fail_max_items_{4};
  double drop_forget_radius_m_{1.5}, drop_explore_budget_s_{90.0};
  int drop_explore_viewpoints_{3};
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr forget_pub_;
  double place_inside_margin_m_{0.02};
  int last_deliver_tag_{-1};
  std::atomic<int> pi_tag_msgs_{0};   // /pi_cam/bin_tag_pose messages received (any range), for the transit log
  int transit_pi_msgs0_{0};
  double bin_skip_margin_m_{0.055};
  std::vector<int> last_bin_n_;
  std::set<int> bin_needs_read_;   // bins forgotten after a failed delivery: read their tag again (per run)
  std::set<int> bin_needs_close_read_;   // uncontradicted FAR_VOTE missed close confirm while carrying: 1-shot wrist read when empty
  double clock_wait_s_{30.0};
  double nav_server_wait_s_{60.0};
  int run_collected_{0}, run_unverified_{0};
  bool result_emitted_{false};
  int pocket_exit_tries_{3};
  nlohmann::json gpt_place_check_;   // "place_check" of the last /gpt_action/result (raw output)
  bool place_verified_{true};   // last gpt_action bin place: image check confirmed the item inside the bin
  double trail_escape_m_{0.30}, trail_step_m_{0.02}, trail_keep_m_{1.5}, bin_exit_retrace_m_{0.60};
  rclcpp::TimerBase::SharedPtr trail_timer_;
  struct TrailPoseMeta
  {
    double x{0.0}, y{0.0}, yaw{0.0};
    std::chrono::steady_clock::time_point rx{};
  };
  std::mutex trail_mutex_;
  std::deque<std::array<double, 2>> trail_;   // odom xy, oldest first
  std::deque<TrailPoseMeta> trail_pose_meta_;
  std::atomic<bool> trail_paused_{false};
  double grasp_check_wait_s_{5.0};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr grasp_check_sub_;
  bool rear_vlm_check_{true};
  double rear_vlm_timeout_s_{8.0}, rear_vlm_stop_margin_m_{0.03};
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr rear_vlm_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr rear_vlm_sub_;
  std::map<std::string, std::string> rear_vlm_by_id_;   // gpt_mutex_
  uint64_t rear_vlm_seq_{0};
  std::string grasp_check_raw_;
  std::map<int64_t, std::string> grasp_check_by_id_;
  std::chrono::steady_clock::time_point grasp_check_rx_{}, gpt_result_rx_{};
  int64_t gpt_next_id_{0}, gpt_expect_id_{-1}, gpt_last_completed_id_{-1};   // /gpt_action request ids (gpt_mutex_)
  bool gpt_other_result_{false};                 // a result for another request arrived (gpt_mutex_)
  int64_t gpt_prefetch_id_{-1};                  // held pick request sent at the re-check (gpt_mutex_)
  std::array<double, 4> gpt_prefetch_q_{{9.0, 9.0, 9.0, 9.0}};   // re-check posture it was sent from
  bool gpt_prefetch_pick_{true};
  bool home_free_yaw_{true};
  double axis_end_clearance_tie_m_{0.03};
  double axis_end_detour_max_m_{0.6};
  bool approach_start_valid_{false};
  double approach_start_x_{0.0}, approach_start_y_{0.0};
  double scan_max_age_s_{0.5};
  double sim_wall_cap_factor_{10.0}, min_clock_rate_{0.5}, run_budget_s_{1800.0};
  int target_pick_max_{3};
  std::map<int, int> target_pick_lost_;   // id -> times the item was lost after the lift / set down
  struct DeferredSpot
  {
    double x{0.0};
    double y{0.0};
    int fails{0};
  };
  double vla_want_standoff(const factrio_interfaces::msg::TrashTarget & t) const
  {
    if (pick_backend_ != "vla") {return pick_standoff_m_;}
    if (t.height_m >= 0.085) {return 0.184;}
    if (t.length_m >= 0.160) {return 0.200;}
    return 0.186;
  }

  int last_verified_target_id_{-1};
  std::vector<DeferredSpot> deferred_spots_;
  int run_transport_drops_{0};

  int deferred_fails_at(double x, double y) const
  {
    int best = 0;
    for (const auto & s : deferred_spots_) {
      if (std::hypot(x - s.x, y - s.y) <= 0.22) {best = std::max(best, s.fails);}
    }
    return best;
  }

  int record_delivery_fail_spot(double x, double y, int prev_fails = 0)
  {
    for (auto & s : deferred_spots_) {
      if (std::hypot(x - s.x, y - s.y) <= 0.25) {
        s.x = x;
        s.y = y;
        s.fails = std::max(s.fails, prev_fails) + 1;
        return s.fails;
      }
    }
    const int f = prev_fails + 1;
    deferred_spots_.push_back({x, y, f});
    return f;
  }

  rclcpp::Time run_t0_{0, 0, RCL_ROS_TIME};
  factrio_interfaces::msg::TrashTargets::ConstSharedPtr latest_targets_;

  struct PiTagObs
  {
    std::array<double, 3> pos_base{0.0, 0.0, 0.0};
    std::array<double, 2> pos_odom{0.0, 0.0};
    bool have_odom{false};
    uint64_t gen{0};
    std::chrono::steady_clock::time_point rx{};
  };
  std::mutex pi_tag_mutex_;
  std::map<int, PiTagObs> latest_pi_tags_;

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr start_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr abort_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr vla_done_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr vla_rear_busy_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::VlmDecision>::SharedPtr vlm_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::ActionCandidate>::SharedPtr candidate_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr cand_frame_meta_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr cand_check_sub_;
  struct PendingCandMeta
  {
    std::chrono::steady_clock::time_point sent{};
    double x{0.0};
    double y{0.0};
    bool has_xy{false};
    std::string label;
  };
  struct CandCapSpot
  {
    double x{0.0};
    double y{0.0};
    bool valid{false};
  };
  std::mutex cand_check_mutex_;
  std::condition_variable cand_check_cv_;
  std::string active_cand_run_id_;
  std::map<std::pair<uint64_t, int>, PendingCandMeta> pending_cand_keys_;
  std::set<std::pair<uint64_t, int>> completed_cand_keys_;
  std::map<int, CandCapSpot> cand_capture_xy_;
  std::vector<nlohmann::json> cand_check_inbox_;
  std::vector<std::array<double, 2>> vlm_rejected_spots_;
  std::set<int> vlm_confirmed_ids_;
  std::set<int> vla_hold_retried_ids_;
  std::map<int, std::array<double, 2>> target_gpt_xy_;
  std::set<int> orientation_skipped_ids_;
  std::set<int> orientation_retried_ids_;
  std::map<int, BinBaseline> bin_interior_baselines_;
  bool place_does_tag_parking_{false};
  std::mutex gaze_arm_pub_mutex_;
  std::mutex slot_mutex_;
  std::vector<bool> slot_lidar_refined_{false, false, false};
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::RgbdFrame>::SharedPtr frame_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::ObjectPose>::SharedPtr pi_tag_sub_;
  std::mutex pi_sub_mutex_;
};

}  // namespace factrio_mission

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_mission::MissionNode>());
  rclcpp::shutdown();
  return 0;
}
