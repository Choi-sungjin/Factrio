// Autonomous 3-Trash Recycling Mission Orchestrator (VLA + Retry + 3 AprilTag Bins + Return-to-Start).
//
// Guarantees ZERO deadlocks / freezes:
//   1. Loops up to `target_trash_count` (default 3; classes may repeat arbitrarily, e.g. 2 PET + 1 can).
//   2. Automatic VLA retry up to `max_retries` (default 2 -> up to 3 total attempts/item):
//      on missed grasp (`gripper_left_joint <= holding_threshold_m`) or timeout, opens gripper,
//      lifts arm to `ready` (backs up `retreat_distance_m` only when set > 0; default 0: nothing senses behind),
//      and re-runs VLA.
//   3. At the recycling bin zone, reads AprilTag 36h11 (`can=21, pet_bottle=22, paper_pack=23`) +
//      aligned 16UC1 depth, publishes `ObjectPose` (camera & base_link 3D coordinates in meters),
//      aligns to the matching bin, drops the item, and verifies with a fresh RGB-D frame.
//   4. Whenever 0 trash remains (`HOLD` / all waypoints clear / 5 items done / retries exhausted),
//      ALWAYS stows the arm to `home` and navigates back to `start_xyyaw` (`RETURN_HOME`).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include <opencv2/aruco.hpp>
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

    holding_threshold_m_ = declare_parameter<double>("holding_threshold_m", -0.0034);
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
    // depart turn needed but the turning circle is blocked: back out along the driven trail up to this far, then
    // re-check the circle (Isaac run 24: legs sent unturned from such spots timed out after 60 s)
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
    search_settle_s_ = declare_parameter<double>("search_settle_s", 0.3);
    search_capture_timeout_s_ = declare_parameter<double>("search_capture_timeout_s", 5.0);
    // false = search only: scan all viewpoints, log the targets, fold the arm and stop (no pick, no drive home)
    pick_enabled_ = declare_parameter<bool>("pick_enabled", true);
    // Clear the LiDAR marks in both costmaps before every Nav2 goal: a box / a person that stood still for a
    // while stays marked when no beam passes through it later. Static map and camera trash (TrashMarkLayer,
    // redrawn every cycle) survive the reset; obstacles that are really there are re-marked by the next scan.
    clear_costmaps_before_nav_ = declare_parameter<bool>("clear_costmaps_before_nav", true);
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
    pick_nav_standoff_m_ = declare_parameter<double>("pick_nav_standoff_m", 0.45);   // Nav2 goal: base -> target
    pick_standoff_m_ = declare_parameter<double>("pick_standoff_m", 0.22);   // approach end: base_link -> target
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
    pick_reposition_max_ = declare_parameter<int>("pick_reposition_max", 15);
    // ---- exploration after the fixed scans (factrio_mission/viewpoint_planner_node): while fewer open targets
    // than still needed are known, drive to the next viewpoint over unseen floor and scan the frames it returns.
    explore_enabled_ = declare_parameter<bool>("explore_enabled", true);
    explore_max_viewpoints_ = declare_parameter<int>("explore_max_viewpoints", 6);
    explore_budget_s_ = declare_parameter<double>("explore_budget_s", 240.0);   // per run, all explore legs
    // blocked_until: a viewpoint / target Nav2 could not reach (box carried into the path, ...) is skipped for
    // blocked_retry_s, other work goes on, then it is tried again.
    blocked_retry_s_ = declare_parameter<double>("blocked_retry_s", 20.0);
    blocked_radius_m_ = declare_parameter<double>("blocked_radius_m", 0.20);   // viewpoints near it are skipped too
    blocked_max_waits_ = declare_parameter<int>("blocked_max_waits", 2);   // idle waits when only blocked work is left
    target_block_max_ = declare_parameter<int>("target_block_max", 2);   // blocked approaches before `skipped`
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
    // ---- limited reverse recovery (2026-12-04): Nav2 stays forward-only (vx_min 0, no BackUp). When a leg fails
    // (rear corner caught while turning next to trash / a divider), back straight up at most nav_reverse_m, only
    // if the band swept behind the footprint (+ margin) is free on /map, holds no known trash disc and no current
    // /scan point; the band is re-checked on /scan every cycle while moving. Then the same goal is sent again.
    nav_reverse_recovery_ = declare_parameter<bool>("nav_reverse_recovery", true);
    nav_reverse_m_ = std::clamp(declare_parameter<double>("nav_reverse_m", 0.08), 0.0, 0.10);   // hard cap 10 cm
    nav_reverse_speed_mps_ = std::clamp(declare_parameter<double>("nav_reverse_speed_mps", 0.04), 0.01, 0.08);
    nav_reverse_margin_m_ = declare_parameter<double>("nav_reverse_margin_m", 0.03);
    nav_reverse_max_per_leg_ = declare_parameter<int>("nav_reverse_max_per_leg", 1);
    // back out along the approach line after each look / pick (0 = off); same rear checks as the recovery
    approach_retrace_max_m_ = std::clamp(declare_parameter<double>("approach_retrace_max_m", 0.25), 0.0, 0.30);
    // stuck escape: when a Nav2 leg fails, back out along the floor the robot itself just drove (odom trail,
    // every trail_step_m, last trail_keep_m) up to trail_escape_m, then retry. The trail was free when driven, so
    // only /scan is checked behind; with no trail the straight nav_reverse_m backup is used.
    trail_escape_m_ = std::clamp(declare_parameter<double>("trail_escape_m", 0.30), 0.0, 0.50);
    bin_exit_retrace_m_ = std::clamp(declare_parameter<double>("bin_exit_retrace_m", 0.60), 0.0, 1.0);
    // bin leg failed while holding: extra Nav2 tries, then set the item down here (back in the registry) and go
    // on with the next one; after bin_fail_max_items such items the run returns home (Isaac run 22: one failed
    // bin leg ended the run and the return home opened the gripper mid-floor)
    bin_nav_retries_ = std::clamp(static_cast<int>(declare_parameter<int>("bin_nav_retries", 1)), 0, 3);
    // bin box 196 (deep) x 246 (along the wall) mm, centre 96.5 mm in front of the tag (inner back wall)
    bin_center_from_tag_m_ = declare_parameter<double>("bin_center_from_tag_m", 0.0965);
    bin_box_length_m_ = declare_parameter<double>("bin_box_length_m", 0.246);
    bin_box_depth_m_ = declare_parameter<double>("bin_box_depth_m", 0.196);
    bin_fail_max_items_ = std::clamp(static_cast<int>(declare_parameter<int>("bin_fail_max_items", 2)), 1, 10);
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
    axis_end_clearance_tie_m_ = declare_parameter<double>("axis_end_clearance_tie_m", 0.03);
    axis_end_detour_max_m_ = declare_parameter<double>("axis_end_detour_max_m", 0.6);
    scan_max_age_s_ = declare_parameter<double>("scan_max_age_s", 0.5);
    // motion waits / timeouts run on ROS time (Isaac /clock with use_sim_time): a sim slower than real time
    // stretches them instead of turning normal motion into timeouts. A stopped /clock is cut off after
    // sim_wall_cap_factor x the wait + 5 s of wall time.
    sim_wall_cap_factor_ = std::max(1.0, declare_parameter<double>("sim_wall_cap_factor", 10.0));
    // /clock rate (ROS / wall time) measured at the start: below min_clock_rate the run is refused (0 = off). Isaac
    // on battery ran at 0.12x (run_1796399664 discarded); the measured rate goes into the START event.
    min_clock_rate_ = declare_parameter<double>("min_clock_rate", 0.5);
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
    gpt_place_timeout_s_ = declare_parameter<double>("gpt_place_timeout_s", 150.0);
    // ---- bins at unknown positions: every front Pi-camera AprilTag (30/31/32) is put on the map (TF at the
    // frame stamp) and averaged. Delivery drives to bin_nav_standoff_m in front of the tag (along its normal);
    // an unseen bin is looked for by turning in place, then at the search viewpoints and the start pose.
    // 0.45: the goal in front of the south slot stays clear of the divider at x ~0.97 m
    bin_nav_standoff_m_ = declare_parameter<double>("bin_nav_standoff_m", 0.45);
    // where to read the tags first: the bins normally stand in the 3 east-wall slots (trash_search.yaml
    // exclude_circles, which tag in which slot drawn per run, a few cm off). South slot seen obliquely
    // (the divider blocks a square view), then the middle and north slot head-on.
    // one per bin slot, 0.45 m in front of the slot's tag facing it (= the delivery stop): from (1.15, 0.10, -31 deg)
    // the south bin's own side wall hid its inner back-wall tag (Isaac runs 17/18: tag 30 never read there)
    // x 1.15: the 253 mm turning circle stays clear of the bin discs (bin_layer, front ~1.46 m) so the robot can
    // turn there to face the tags; at 1.22-1.27 it arrived facing north and could not turn (Isaac run 23). The can
    // bin is read from north of its pocket (1.20, 0.10, -31 deg, tag 0.57 m): inside the pocket the rear sat on the
    // divider stub, and at (1.09-1.15, 0.0) the turning circle reached the stub, so forward-only plans looped 3 m
    // (2026-12-07) no look pose for the south slot: from (1.20, 0.10, -31 deg) its bin's north side wall hides the
    // tag's north edge (Isaac runs 23/26: tag 30 never read there, only head-on at the delivery stop). The south
    // bin is the slot left over by the other two (bin_slots_xyyaw) and confirmed by its tag at the delivery stop.
    bin_look_flat_ = declare_parameter<std::vector<double>>("bin_look_xyyaw", {
      1.15, 0.32, 0.0, 1.15, 0.81, 0.0});
    const auto look_slots = declare_parameter<std::vector<int64_t>>("bin_look_slots", {1, 2});   // slot per look
    bin_look_slots_.assign(look_slots.begin(), look_slots.end());
    // a look leg Nav2 ended within this of the look pose still reads the tags there (Isaac run 26: stalled 61 mm
    // off bin_look_1 under the 50 mm precise checker); a wrong heading is fixed by one checked Spin first
    bin_look_accept_m_ = declare_parameter<double>("bin_look_accept_m", 0.09);
    // tags read from > 0.65 m landed 15+ cm off (Isaac runs 10-23: 0.68-1.8 m) and skewed the averaged bin pose
    bin_max_tag_range_m_ = declare_parameter<double>("bin_max_tag_range_m", 0.65);
    bin_skip_radius_m_ = declare_parameter<double>("bin_skip_radius_m", 0.25);   // depth candidate = the bin itself
    // the 3 slots' tag poses (map x, y, inward yaw), same order as bin_look_xyyaw (= exclude_circles centres moved
    // 0.0965 m to the back wall). Two tags read in two slots fix the third bin in the remaining slot: no look leg
    // for it, and a look pose whose slot already holds a read bin is skipped. A tag read there always wins.
    bin_slots_flat_ = declare_parameter<std::vector<double>>("bin_slots_xyyaw", {
      1.675, -0.174, 0.0, 1.692, 0.312, 0.0, 1.709, 0.799, 0.0});
    // which slot a read tag stands in: the bins move a few cm per run (real run_1796611327: tag 30 115 mm off its
    // slot); below half the 0.487 m slot spacing
    bin_slot_match_m_ = declare_parameter<double>("bin_slot_match_m", 0.18);
    // far tag reads (> bin_max_tag_range_m) only say which slot a tag stands in: the ray from the robot through the
    // tag hits the slot's tag plane within bin_far_slot_dy_m (Isaac probe 2026-12-07: PnP 13-17 cm off at 1.0-1.9 m,
    // ray y within 4.7 cm). From bin_far_look_xyyaw (0.30, 0.10, +4 deg) tags 30 and 31 were read together, 32
    // (north, seen obliquely) from nowhere west -> it is the slot left over. Placing still needs the tag read near.
    bin_far_max_range_m_ = declare_parameter<double>("bin_far_max_range_m", 2.0);
    bin_far_max_bearing_rad_ = declare_parameter<double>("bin_far_max_bearing_deg", 27.0) * M_PI / 180.0;
    bin_far_slot_dy_m_ = declare_parameter<double>("bin_far_slot_dy_m", 0.15);
    bin_far_min_frames_ = declare_parameter<int>("bin_far_min_frames", 3);
    // straight 0.40 m ahead of the start mark: the old (0.30, 0.10) leg was a short sideways S-curve MPPI could not
    // finish on the real robot (run_1796611327); the middle slot's tag is read only from x >= 0.30 (Isaac tag probe)
    bin_far_look_ = declare_parameter<std::vector<double>>("bin_far_look_xyyaw", {0.40, -0.04, 0.07});
    bin_far_look_skip_m_ = declare_parameter<double>("bin_far_look_skip_m", 0.12);
    bin_far_look_near_m_ = declare_parameter<double>("bin_far_look_near_m", 0.30);
    bin_search_spin_steps_ = declare_parameter<int>("bin_search_spin_steps", 8);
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
    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/gripper_controller/joint_trajectory", 10);
    nav_client_ = rclcpp_action::create_client<NavigateToPose>(this, "/navigate_to_pose");
    spin_client_ = rclcpp_action::create_client<Spin>(this, "/spin");
    // bin look / staging goals use a precise goal checker (BT GoalCheckerSelector): with the general 0.12 m one a
    // robot that drifted 8 cm toward the bins while turning still "arrived" (Isaac probe 2026-12-06)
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
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      declare_parameter<std::string>("scan_topic", "/scan"), rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::LaserScan::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(scan_mutex_);
        scan_ = msg;
      });
    costmap_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/global_costmap/costmap", rclcpp::QoS(1).transient_local().reliable(),
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        costmap_ = msg;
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
        publish_hold();
        stop_vla();
        stop_base();
        RCLCPP_ERROR(get_logger(), "[SAFETY STOP] Manual abort requested!");
      });

    vla_done_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/done", 10,
      [this](std_msgs::msg::String::ConstSharedPtr) {vla_done_ = true;});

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

    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
          if (msg->name[i] == "gripper_left_joint") {
            gripper_pos_m_ = msg->position[i];
            gripper_seen_ = true;
          }
          for (size_t k = 0; k < 4; ++k) {
            if (msg->name[i] == "joint" + std::to_string(k + 1)) {arm_q_[k] = msg->position[i];}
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
    // walls, not the 25 mm front lip, so plans ran between the side walls into the bin row (Isaac run 23)
    bin_marks_pub_ = create_publisher<factrio_interfaces::msg::TrashTargets>(
      "/mission/bin_marks", rclcpp::QoS(1).transient_local().reliable());
    bin_marks_timer_ = create_wall_timer(1s, [this]() {publish_bin_marks();});
    forget_pub_ = create_publisher<geometry_msgs::msg::PointStamped>("/trash_search_node/forget_area", 10);

    gpt_inst_pub_ = create_publisher<std_msgs::msg::String>("/gpt_action/instruction", 10);
    gpt_cancel_pub_ = create_publisher<std_msgs::msg::Empty>("/gpt_action/cancel", 10);
    grasp_check_sub_ = create_subscription<std_msgs::msg::String>(
      "/gpt_action/grasp_check", 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        grasp_check_raw_ = msg->data;
        grasp_check_rx_ = std::chrono::steady_clock::now();
      });
    // results carry the request id the mission sent: a late result of a cancelled / timed-out request (same
    // instruction text, e.g. every pick) must not answer the next one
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
          RCLCPP_WARN(get_logger(), "ignored /gpt_action/result for request %ld (waiting for %ld): %.120s",
            static_cast<long>(id), static_cast<long>(gpt_expect_id_), msg->data.c_str());
        }
      });

    RCLCPP_INFO(
      get_logger(),
      "mission_node ready (mode=%s, target_trash=%d, max_retries=%d, return_to_start_always=%s)",
      run_mode_.c_str(), target_trash_count_, max_retries_,
      return_to_start_always_ ? "true" : "false");
  }

  ~MissionNode() override
  {
    abort_ = true;
    if (worker_.joinable()) {worker_.join();}
  }

private:
  void publish_hold()
  {
    std_msgs::msg::Bool m;
    m.data = abort_;
    hold_pub_->publish(m);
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

    RCLCPP_INFO(
      get_logger(), "[Run %s | %s] %s: %s",
      current_run_id_.c_str(), run_mode_.c_str(), state.c_str(), detail.c_str());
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
    const auto dur = rclcpp::Duration::from_seconds(duration_s);

    trajectory_msgs::msg::JointTrajectory arm_t;
    arm_t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {q[0], q[1], q[2], q[3]};
    // zero end velocity/acceleration -> JTC quintic rest-to-rest spline. A position-only point is interpolated
    // linearly: the velocity jumps at the start and a held item slips out (Isaac A/B: paper pack fell 2/2 with
    // the linear 1.5 s tuck, stayed held with the quintic 1.5 s one)
    pt.velocities = {0.0, 0.0, 0.0, 0.0};
    pt.accelerations = {0.0, 0.0, 0.0, 0.0};
    pt.time_from_start = dur;
    arm_t.points.push_back(pt);
    arm_pub_->publish(arm_t);

    trajectory_msgs::msg::JointTrajectory grip_t;
    grip_t.joint_names = {"gripper_left_joint"};
    trajectory_msgs::msg::JointTrajectoryPoint gpt;
    gpt.positions = {grip_m};
    gpt.time_from_start = dur;
    grip_t.points.push_back(gpt);
    gripper_pub_->publish(grip_t);

    sleep_ros(duration_s + 0.15);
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

  void stow_arm_home(bool keep_gripper_closed = false)
  {
    double grip = gripper_open_m_;
    if (keep_gripper_closed) {
      // keep commanding the close target: a goal at the measured contact width holds position with ~no squeeze
      // force (Isaac run 20: the paper pack fell out the moment the arm tucked), and a fallen item would not let
      // the fingers close, so check_carry() could not see the drop
      grip = gripper_close_m_;
      // Tuck high into `standby` (`[0.0, -1.95, 1.45, 0.55]`) so Front Raspberry Pi Camera V2 is 100% unobstructed!
      move_arm_and_gripper({0.0, -1.95, 1.45, 0.55}, grip, 1.5);
      return;
    }
    move_arm_and_gripper({0.0, -1.0, 0.3, 0.7}, grip, 1.6);
  }

  void recover_for_retry(int retry_idx)
  {
    emit_event(
      "VLA_ACT",
      "retry_recovery #" + std::to_string(retry_idx) + ": opening gripper, look pose" +
      (retreat_distance_m_ > 0.005 ? ", backing up " + std::to_string(retreat_distance_m_) + " m" : ""));
    // 1. Open gripper & lift arm to calibrated `pose_look`
    move_arm_and_gripper({0.0169, -0.9173, 0.5952, 0.9403}, gripper_open_m_, 1.8);
    // 2. Reverse slightly so nudged/rolled trash re-enters camera FOV cleanly
    if (retreat_distance_m_ > 0.005 && retreat_speed_mps_ > 0.01) {
      drive_base_open_loop(-std::abs(retreat_speed_mps_), 0.0, retreat_distance_m_ / retreat_speed_mps_);
    }
  }

  // "gripper 9.2 mm (holding > -3.4 mm)" from the last /joint_states gripper_left_joint, for grasp events
  std::string gripper_text()
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    char buf[96];
    if (!gripper_seen_) {
      std::snprintf(buf, sizeof(buf), "gripper unknown (no /joint_states)");
    } else {
      std::snprintf(buf, sizeof(buf), "gripper %.1f mm (holding > %.1f mm)", gripper_pos_m_ * 1000.0,
        holding_threshold_m_ * 1000.0);
    }
    return buf;
  }

  bool is_physically_holding()
  {
    if (dry_run_) {return true;}
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!gripper_seen_) {
      // If running in pure mock/bag test without /joint_states, allow progress
      return skip_nav_;
    }
    return gripper_pos_m_ > holding_threshold_m_;
  }

  int target_tag_for_class(const std::string & cls_or_inst) const
  {
    if (cls_or_inst.find("can") != std::string::npos || cls_or_inst.find("캔") != std::string::npos) {
      return tag_can_;
    }
    if (cls_or_inst.find("paper") != std::string::npos || cls_or_inst.find("pack") != std::string::npos ||
      cls_or_inst.find("종이") != std::string::npos)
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

  // Spin thread: tag pose (base_link, Pi frame stamp) -> map. The RPi clock can run ahead of the PC (TF
  // "extrapolation into the future"), then the latest TF is used: tags are read while the base stands still.
  void register_bin_tag(int tid, const factrio_interfaces::msg::ObjectPose & msg)
  {
    const auto & p = msg.pose.pose.position;
    const double range = std::hypot(p.x, p.y);
    const bool far = range > bin_max_tag_range_m_;
    if (far && (range > bin_far_max_range_m_ || std::abs(std::atan2(p.y, p.x)) > bin_far_max_bearing_rad_)) {return;}
    geometry_msgs::msg::TransformStamped t;
    try {
      t = tf_buffer_->lookupTransform("map", "base_link", msg.header.stamp);
    } catch (const tf2::TransformException &) {
      try {
        t = tf_buffer_->lookupTransform("map", "base_link", tf2::TimePointZero);
      } catch (const tf2::TransformException &) {
        return;
      }
    }
    const double ryaw = yaw_of(t.transform.rotation), c = std::cos(ryaw), s = std::sin(ryaw);
    if (far) {
      // slot whose tag plane the ray through the tag hits closest (in y)
      const double ang = ryaw + std::atan2(p.y, p.x), rx = t.transform.translation.x, ry = t.transform.translation.y;
      int best = -1;
      double best_dy = bin_far_slot_dy_m_;
      for (size_t i = 0; i + 2 < bin_slots_flat_.size() && std::cos(ang) > 0.2; i += 3) {
        const double hy = ry + (bin_slots_flat_[i] - rx) * std::tan(ang);
        const double dy = std::abs(hy - bin_slots_flat_[i + 1]);
        if (dy < best_dy) {best_dy = dy; best = static_cast<int>(i / 3);}
      }
      if (best < 0) {return;}
      std::lock_guard<std::mutex> lock(bin_mutex_);
      auto & v = far_votes_[tid];
      if (v.empty()) {v.assign(bin_slots_flat_.size() / 3, 0);}
      if (++v[best] == bin_far_min_frames_) {
        RCLCPP_INFO(get_logger(), "bin tag %d far read: slot %d (%.0f mm away, ray %.0f mm off the slot)", tid, best,
          range * 1000, best_dy * 1000);
      }
      return;
    }
    const double mx = t.transform.translation.x + c * p.x - s * p.y;
    const double my = t.transform.translation.y + s * p.x + c * p.y;
    const double myaw = ryaw + yaw_of(msg.pose.pose.orientation);   // inward bin heading (robot faces the tag)
    std::lock_guard<std::mutex> lock(bin_mutex_);
    auto & b = bins_[tid];
    if (b.n == 0) {
      RCLCPP_INFO(get_logger(), "bin tag %d first seen at map (%.0f, %.0f) mm, %.0f mm away", tid, mx * 1000,
        my * 1000, std::hypot(p.x, p.y) * 1000);
    }
    ++b.n;
    b.sx += mx;
    b.sy += my;
    b.sc += std::cos(myaw);
    b.ss += std::sin(myaw);
  }

  struct BinPose {double x, y, yaw; int n;};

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
      m.targets.push_back(t);
    }
    if (m.targets.size() == last_bin_marks_ && !m.targets.empty()) {
      bool same = true;
      for (size_t i = 0; i < m.targets.size(); ++i) {
        same = same && std::hypot(m.targets[i].position.x - last_bin_xy_[i][0],
          m.targets[i].position.y - last_bin_xy_[i][1]) < 0.01;
      }
      if (same) {return;}
    }
    if (m.targets.empty() && last_bin_marks_ == 0) {return;}
    last_bin_marks_ = m.targets.size();
    last_bin_xy_.clear();
    for (const auto & t : m.targets) {last_bin_xy_.push_back({t.position.x, t.position.y});}
    bin_marks_pub_->publish(m);
  }

  // read bin, else its far-read slot, else the slot left over by the other two (both n = 0)
  std::optional<BinPose> known_bin(int tid)
  {
    if (auto b = read_bin(tid)) {return b;}
    const int k = far_slot(tid);
    if (k >= 0) {return BinPose{bin_slots_flat_[3 * k], bin_slots_flat_[3 * k + 1], bin_slots_flat_[3 * k + 2], 0};}
    return inferred_bin(tid);
  }

  // slot voted by >= bin_far_min_frames far reads, clearly ahead of other slots and not claimed by another tag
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
    for (const auto & [other, v] : far_votes_) {
      if (other != tid && k >= 0 && pick(v) == k) {return -1;}   // two tags in one slot: trust neither
    }
    return k;
  }

  // slot of a tag's read bin or far read, -1 if neither
  int slot_known(int tid)
  {
    if (const auto b = read_bin(tid)) {return slot_of(b->x, b->y);}
    return far_slot(tid);
  }

  // Pi-camera tags on for `s` seconds while standing: true when `tid` got a new (in-range) reading
  bool tag_read_now(int tid, double s)
  {
    auto count = [this, tid]() {
        std::lock_guard<std::mutex> lock(bin_mutex_);
        const auto it = bins_.find(tid);
        return it == bins_.end() ? 0 : it->second.n;
      };
    const int n0 = count();
    stop_base();
    set_pi_tags(true);
    sleep_abortable(s);
    set_pi_tags(false);
    return count() > n0;
  }

  std::optional<BinPose> read_bin(int tid)
  {
    std::lock_guard<std::mutex> lock(bin_mutex_);
    const auto it = bins_.find(tid);
    if (it == bins_.end() || it->second.n == 0) {return std::nullopt;}
    const auto & b = it->second;
    return BinPose{b.sx / b.n, b.sy / b.n, std::atan2(b.ss, b.sc), b.n};
  }

  // slot index whose tag pose is within bin_slot_match_m of (x, y), or -1
  int slot_of(double x, double y)
  {
    for (size_t i = 0; i + 2 < bin_slots_flat_.size(); i += 3) {
      if (std::hypot(x - bin_slots_flat_[i], y - bin_slots_flat_[i + 1]) < bin_slot_match_m_) {
        return static_cast<int>(i / 3);
      }
    }
    return -1;
  }

  std::optional<BinPose> inferred_bin(int tid)
  {
    const int nslots = static_cast<int>(bin_slots_flat_.size() / 3);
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
        return BinPose{bin_slots_flat_[3 * k], bin_slots_flat_[3 * k + 1], bin_slots_flat_[3 * k + 2], 0};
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
  int bin_at(double x, double y) {return bin_at(x, y, bin_skip_radius_m_);}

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

  std::optional<BinPose> find_bin(int tid)
  {
    if (auto b = known_bin(tid)) {return b;}
    struct PiOff {MissionNode * n; ~PiOff() {n->set_pi_tags(false);}} pi_off{this};
    // relay start on the first subscriber: discovery + sensor + first frames at 3 Hz
    auto read_tags = [this](double s) {set_pi_tags(true); sleep_abortable(s);};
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
    for (size_t j = 0; j < order.size() && !abort_; ++j) {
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
      if (auto b = known_bin(tid)) {
        emit_event("LOC3D", "bin tag " + std::to_string(tid) + (b->n > 0 ? " found" : " = the slot left over") +
          " | bins: " + bins_text());
        return b;
      }
    }
    // the look poses did not show it: read head-on from the delivery stop (bin_nav_standoff_m in front of the slot's
    // tag, facing it) of each slot no read tag claims, nearest first, before driving away to turn-in-place sites. Seen
    // obliquely a bin's side wall hides its inner tag (real run_1796611327: the PET bin was never read from the look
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
    std::sort(stop_order.begin(), stop_order.end(), [&stops, rx, ry](int a, int b) {
        return std::hypot(stops[a][0] - rx, stops[a][1] - ry) < std::hypot(stops[b][0] - rx, stops[b][1] - ry);
      });
    for (int k : stop_order) {
      if (abort_) {break;}
      bool taken = false;
      for (int other : {tag_can_, tag_pet_, tag_paper_}) {
        taken = taken || (other != tid && slot_known(other) == k);
      }
      if (taken) {continue;}
      set_pi_tags(false);
      const std::string stop_label = "bin_slot_" + std::to_string(k);
      if (!run_nav_leg(stops[k], stop_label) && !near_look(stops[k], stop_label)) {continue;}
      read_tags(2.5);
      set_pi_tags(false);
      if (auto b = known_bin(tid)) {
        // delivered from here next if it is this slot; another slot: leave the bay backwards first
        if (slot_of(b->x, b->y) != k) {trail_retrace(stop_label, bin_exit_retrace_m_, "bin slot exit");}
        emit_event("LOC3D", "bin tag " + std::to_string(tid) + " found from slot " + std::to_string(k) + "'s stop" +
          " | bins: " + bins_text());
        return b;
      }
      // another bin stands here (or none read): the bay has no room to turn, back out the way the robot came in
      trail_retrace(stop_label, bin_exit_retrace_m_, "bin slot exit");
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
        sleep_abortable(1.0);   // tags + TF while standing
        if (auto b = known_bin(tid)) {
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
    return known_bin(tid);
  }

  // ------------------------------------------------------------------ gpt_action_node (cuRobo RAG arcs)

  // Send one instruction and wait for its /gpt_action/result. Returns the result string ("picked",
  // "placed_in_bin_verified", "hold_blocked", ..., "timeout", "unavailable", "aborted").
  std::string run_gpt_action(const std::string & instruction, double timeout_s, std::string & target_name)
  {
    target_name.clear();
    gpt_object_ = nlohmann::json::object();
    gpt_reject_reason_.clear();
    if (gpt_inst_pub_->get_subscription_count() == 0) {
      emit_event("FAIL", "gpt_action_node not running (no /gpt_action/instruction subscriber)");
      return "unavailable";
    }
    std::string raw;
    bool cancelled = false;
    // a second send only when gpt_action answered "busy" (still finishing an older, cancelled request)
    for (int send = 0; send < 2 && raw.empty(); ++send) {
      int64_t id = 0;
      {
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        gpt_result_.clear();
        gpt_other_result_ = false;
        id = gpt_expect_id_ = ++gpt_next_id_;
      }
      std_msgs::msg::String m;
      m.data = nlohmann::json{{"id", id}, {"text", instruction}}.dump();
      gpt_inst_pub_->publish(m);
      emit_event("VLA_ACT", "gpt_action <- '" + instruction + "' (request " + std::to_string(id) + ")");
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
    } catch (const std::exception &) {}
    emit_event("VLA_ACT", "gpt_action -> " + result + (target_name.empty() ? "" : " (target '" + target_name + "')"));
    if (abort_) {return "aborted";}
    return cancelled ? "timeout" : result;
  }

  // gpt_action pick mapped onto run_vla_phase's outcomes (DONE / HOLD / ABORT / anything else = retry)
  std::string run_gpt_pick()
  {
    std::string target_name;
    const std::string r = run_gpt_action(gpt_pick_instruction_, gpt_pick_timeout_s_, target_name);
    if (!target_name.empty()) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      latest_detected_class_ = target_name;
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
        int tid = -1;
        if (msg->class_name.find("can") != std::string::npos || msg->run_id.find("30") != std::string::npos) {
          tid = tag_can_;
        } else if (msg->class_name.find("pet") != std::string::npos || msg->run_id.find("31") != std::string::npos) {
          tid = tag_pet_;
        } else if (msg->class_name.find("paper") != std::string::npos || msg->run_id.find("32") != std::string::npos) {
          tid = tag_paper_;
        }
        if (tid > 0) {
          {
            std::lock_guard<std::mutex> lock(pi_tag_mutex_);
            latest_pi_tags_[tid] = {
              {msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z},
              std::chrono::steady_clock::now()};
          }
          register_bin_tag(tid, *msg);
        }
      });
  }

  void align_and_drop_into_bin(int desired_tag_id)
  {
    set_pi_tags(true);
    set_rgbd(true);   // wrist tag fallback (detect_apriltag_in_base) + verify_with_fresh_observation
    // the relay opens the sensor on this subscription: discovery + device start + first frame at 3 Hz
    sleep_ros(1.5);

    auto query_tag = [this, desired_tag_id]() -> std::optional<std::array<double, 3>> {
        auto pi_obs = detect_pi_bin_tag_in_base(desired_tag_id);
        if (pi_obs.has_value()) {return pi_obs;}
        return detect_apriltag_in_base(desired_tag_id);
      };

    std::optional<std::array<double, 3>> tag_pos = query_tag();
    // If tag not immediately visible, scan left/right gently with unobstructed Front Pi Camera
    const std::array<double, 3> scan_wz{0.35, -0.35, 0.35};
    const std::array<double, 3> scan_dur{1.1, 2.2, 1.1};
    for (size_t s = 0; s < scan_wz.size() && !tag_pos.has_value() && !abort_; ++s) {
      drive_base_open_loop(0.0, scan_wz[s], scan_dur[s]);
      sleep_ros(0.25);
      tag_pos = query_tag();
    }

    if (tag_pos.has_value()) {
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
    } else {
      emit_event(
        "LOC3D",
        "AprilTag id=" + std::to_string(desired_tag_id) + " not in view; using nominal bin drop pose");
    }

    // Graceful over-lip bin placement -> gentle stationary release -> retract to `pose_look` for unobstructed verify!
    emit_event("PICK", "graceful over-lip place into bin (tag=" + std::to_string(desired_tag_id) + ")");
    const double held_grip = gripper_close_m_;   // keep squeezing (a contact-width goal lets the item slip)
    move_arm_and_gripper({0.0, -0.18, 0.42, 0.56}, held_grip, 0.85);   // high dome clearing 25 mm front lip
    move_arm_and_gripper({0.0, 0.24, 0.14, 0.52}, held_grip, 0.80);    // soft vertical descent inside bin well
    move_arm_and_gripper({0.0, 0.24, 0.14, 0.52}, gripper_open_m_, 0.70);  // stationary gentle release
    move_arm_and_gripper({0.0, -0.18, 0.42, 0.56}, gripper_open_m_, 0.75); // vertical liftoff out of bin well
    move_arm_and_gripper({0.0169, -0.9173, 0.5952, 0.9403}, gripper_open_m_, 0.90);  // unobstructed `pose_look`!
    set_pi_tags(false);
  }

  void on_start(const std::string & instruction)
  {
    if (busy_.exchange(true)) {
      RCLCPP_WARN(get_logger(), "Mission already running; ignoring /mission/start.");
      return;
    }
    if (worker_.joinable()) {worker_.join();}
    abort_ = false;
    publish_hold();
    vla_hold_ = false;
    vla_done_ = false;

    worker_ = std::thread([this, instruction]() {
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
  // cell makes every plan invalid at its last pose -> replanned every second, MPPI soft resets (Isaac
  // run_1796388466: V2 moved next to a LiDAR obstacle that /map does not have).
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

  // true when the in-place rotation circle (circumscribed radius + goal_wall_margin_m) at (x, y) covers a lethal
  // global-costmap cell (wall / LiDAR obstacle). A forward-only robot that stops where it cannot turn has no way
  // out (Isaac run_1796390720: target_1 approach point next to a LiDAR obstacle -> "no valid path" from there).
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
  // the in-place-turn requirement is skipped (Isaac run 19: it moved the can-bin stop 175 mm out of its bay),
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
    const bool need_turn = label.rfind("bin_tag_", 0) != 0 && label.rfind("bin_slot_", 0) != 0;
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
    // tag-reading poses move only straight back along their heading: shifted sideways the bin's own side wall hides
    // its inner back-wall tag (real run_1796611327: bin_look_1 moved 169 mm north, the PET bin was never read)
    const bool view_goal = label.rfind("bin_look_", 0) == 0 || label.rfind("bin_slot_", 0) == 0 ||
      label == "bin_far_look";
    for (int pass = need_turn ? 0 : 1; pass < 2; ++pass) {   // 0: can also turn in place clear of walls, 1: footprint clear only
      for (double s = 0.025; s <= goal_shift_max_m_ + 1e-6; s += 0.025) {
        for (int k = 0; k < (view_goal ? 1 : 24); ++k) {
          const double a = view_goal ? yaw0 + M_PI : k * M_PI / 12.0;
          const double x = x0 + s * std::cos(a), y = y0 + s * std::sin(a);
          if (rotation_hit(discs, x, y)) {continue;}
          if (face && std::hypot(face->x - x, face->y - y) < min_face) {continue;}
          const double yaw = face ? std::atan2(face->y - y, face->x - x) : yaw0;
          if (footprint_wall_hit(x, y, yaw)) {continue;}
          if (pass == 0 && (wall_clearance(x, y, rot_wall) < rot_wall - 1e-6 || rotation_lethal_hit(x, y))) {continue;}
          char buf[320];
          std::snprintf(buf, sizeof(buf), "goal %s (%.0f, %.0f) mm: %s -> moved %.0f mm to (%.0f, %.0f) mm %.0f deg%s",
            label.c_str(), x0 * 1000, y0 * 1000, why, s * 1000, x * 1000, y * 1000, yaw * 180.0 / M_PI,
            pass == 0 ? "" : " (no in-place turn clear of walls / obstacles there)");
          if (view_goal) {std::strncat(buf, " (backed off along the view axis)", sizeof(buf) - std::strlen(buf) - 1);}
          emit_event("NAV", buf, s * 1000.0);
          last_goal_shifted_ = true;
          return std::vector<double>{x, y, yaw};
        }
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

  // current /scan points inside the band; -1 when the scan is missing / stale / has no TF
  int scan_points_in(const Band & b)
  {
    sensor_msgs::msg::LaserScan::ConstSharedPtr scan;
    {
      std::lock_guard<std::mutex> lock(scan_mutex_);
      scan = scan_;
    }
    if (!scan || (now() - rclcpp::Time(scan->header.stamp)).seconds() > scan_max_age_s_) {return -1;}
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
  std::string band_blocked(double x, double y, double yaw, const Band & b, const std::string & where)
  {
    const double c = std::cos(yaw), s = std::sin(yaw);
    // known trash, including the one being approached (it is physically there)
    for (const auto & t : registry()) {
      if (t.status == "picked" || t.status == "gone") {continue;}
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
  // way (Isaac run_1796535726: bottle held after the retrace, gone at the bin). Remember where it happened.
  void check_carry()
  {
    if (!carrying_ || dropped_) {return;}
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!gripper_seen_ || gripper_pos_m_ > holding_threshold_m_) {return;}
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
  void set_item_down(const std::string & label, const factrio_interfaces::msg::TrashTarget & t)
  {
    // the spot 0.23 m ahead must not lie at a bin: the search drops depth blobs there (exclude_circles 0.22 m,
    // bin_skip_radius) and the item is never found again (Isaac run 25: can set down 0.15 m in front of its bin)
    auto ahead_at_bin = [this](double & hx, double & hy, double & hyaw) {
        if (!map_pose(hx, hy, hyaw)) {return -1;}
        return bin_at(hx + 0.23 * std::cos(hyaw), hy + 0.23 * std::sin(hyaw), bin_skip_radius_m_ + 0.08);
      };
    double hx = 0, hy = 0, hyaw = 0;
    int b = ahead_at_bin(hx, hy, hyaw);
    if (b >= 0) {
      trail_retrace(label, set_down_clear_m_, "set-down clear");
      b = ahead_at_bin(hx, hy, hyaw);
    }
    if (b >= 0) {
      const auto bin = known_bin(b);
      const double away = std::atan2(hy - bin->y, hx - bin->x);   // face away from the bin
      const bool ok = !rotation_lethal_hit(hx, hy) && spin_by(std::remainder(away - hyaw, 2.0 * M_PI));
      emit_event("NAV", label + ": set-down spot at bin " + std::to_string(b) + " -> turn away " +
        (ok ? "done" : "blocked"));
    }
    carrying_ = false;
    std::string unused;
    const std::string r = run_gpt_action("바로 앞 바닥에 조심히 내려놔", gpt_place_timeout_s_, unused);
    double x = 0, y = 0, yaw = 0;
    map_pose(x, y, yaw);
    drop_x_ = x + 0.23 * std::cos(yaw);   // floor place target ~0.23 m ahead of base_link
    drop_y_ = y + 0.23 * std::sin(yaw);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: bin unreachable -> set the item down at ~(%.0f, %.0f) mm: %s, %s",
      label.c_str(), drop_x_ * 1000, drop_y_ * 1000, r.c_str(), gripper_text().c_str());
    emit_event("PICK", buf);
    stow_arm_home(false);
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
    const double near_r = 0.8;
    run_search_scan("drop" + std::to_string(k) + "_front", search_postures_v2_);
    bool found = candidate_near(dx, dy, near_r);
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
          found = candidate_near(cp.x, cp.y, 0.15);
        }
      }
    }
    if (!found && !abort_) {
      double rx = 0, ry = 0, ryaw = 0;
      if (map_pose(rx, ry, ryaw) && run_nav_leg({rx, ry, ryaw + M_PI}, "drop" + std::to_string(k) + "_turn")) {
        run_search_scan("drop" + std::to_string(k) + "_back", search_postures_v2_);
        found = candidate_near(dx, dy, near_r);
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
    while (trail_.size() > 2 && trail_.size() * trail_step_m_ > trail_keep_m_) {trail_.pop_front();}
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
    }
  }

  // Back out along the recorded trail (reverse pure pursuit, lookahead 8 cm) up to trail_escape_m: the robot
  // drove in there, so it can drive out the same way. Stops on /scan points right behind. 1 = moved >= 2 cm,
  // 0 = refused / did not move, -1 = no usable trail.
  int trail_retrace(const std::string & label) {return trail_retrace(label, trail_escape_m_, "trail escape");}

  int trail_retrace(const std::string & label, double max_m, const std::string & what)
  {
    if (max_m < 0.01) {return -1;}
    std::vector<std::array<double, 2>> pts;   // newest first, back along the trail
    {
      std::lock_guard<std::mutex> lock(trail_mutex_);
      double len = 0.0;
      for (auto it = trail_.rbegin(); it != trail_.rend(); ++it) {
        if (!pts.empty()) {len += std::hypot((*it)[0] - pts.back()[0], (*it)[1] - pts.back()[1]);}
        pts.push_back(*it);
        if (len >= max_m) {break;}
      }
    }
    if (pts.size() < 3) {return -1;}
    trail_paused_ = true;
    struct Resume {MissionNode * n; ~Resume() {n->trail_paused_ = false;}} resume{this};
    double sx, sy, syaw;
    if (!odom_pose(sx, sy, syaw)) {return -1;}
    size_t i = 0;
    double moved = 0.0;
    std::string stop = "done";
    const auto timer = ros_timer();
    const double limit_s = 4.0 * max_m / nav_reverse_speed_mps_ + 4.0;
    while (!dry_run_ && !abort_) {
      double x, y, yaw;
      if (!odom_pose(x, y, yaw)) {stop = "odom TF lost"; break;}
      moved = std::hypot(x - sx, y - sy);
      while (i + 1 < pts.size() && std::hypot(pts[i][0] - x, pts[i][1] - y) < 0.08) {++i;}
      const double d_end = std::hypot(pts.back()[0] - x, pts.back()[1] - y);
      if (i + 1 >= pts.size() && d_end < 0.03) {break;}
      if (timer.expired(limit_s)) {stop = "timeout"; break;}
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
  // (Isaac run_1796390720: 13 "no valid path" plans in a row after a failed pick).
  void retrace_approach(const std::string & label)
  {
    if (!approach_start_valid_ || approach_retrace_max_m_ < 0.005) {return;}
    approach_start_valid_ = false;
    double x, y;
    if (!odom_xy(x, y)) {return;}
    const double d = std::min(std::hypot(x - approach_start_x_, y - approach_start_y_), approach_retrace_max_m_);
    if (d < 0.02) {return;}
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
    double moved = 0.0;
    std::string stop = "done";
    if (!dry_run_) {
      const auto timer = ros_timer();
      const double limit_s = 4.0 * dist_m / nav_reverse_speed_mps_ + 2.0;   // ramp-up: 35 mm in 3.5 s seen
      while (!abort_) {
        double ox, oy;
        if (!odom_xy(ox, oy)) {stop = "odom TF lost"; break;}
        moved = std::hypot(ox - sx, oy - sy);
        if (moved >= dist_m) {break;}
        if (timer.expired(limit_s)) {stop = "timeout"; break;}
        const int n = scan_points_in(dir < 0 ? rear_band(dist_m - moved) : front_band(dist_m - moved));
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

  bool run_nav_leg(
    const std::vector<double> & xyyaw_in, const std::string & label, int exclude_id = -1,
    const geometry_msgs::msg::Point * face = nullptr)
  {
    if (skip_nav_) {
      emit_event("NAV", "skip_nav=true (" + label + ")");
      return true;
    }
    const auto checked = clear_goal(xyyaw_in, label, exclude_id, face);
    if (!checked) {return false;}
    depart_align(*checked, label);
    for (int tries = 0;; ++tries) {
      if (send_nav_goal(*checked, label)) {return true;}
      if (abort_ || !nav_reverse_recovery_ || nav_reverse_m_ < 0.005 || tries >= nav_reverse_max_per_leg_) {
        return false;
      }
      // back out along the driven trail; no trail -> straight backup; neither possible (something right behind,
      // e.g. a bin; or only turned in place) -> nudge forward when the front is free (Isaac run 18: stuck with a
      // bin 24 cm behind and nothing within 50 cm in front, every escape refused)
      const int esc = trail_retrace(label);   // 1 moved, 0 refused / no motion, -1 no trail
      bool freed = esc > 0 || (esc < 0 && reverse_recover(label));
      if (!freed && !abort_) {freed = reverse_straight(label, nav_reverse_m_, "forward nudge", +1);}
      if (!freed) {return false;}
      emit_event("NAV", "retrying " + label + " after the escape move");
    }
  }

  bool send_nav_goal(const std::vector<double> & xyyaw, const std::string & label)
  {
    if (!nav_client_->wait_for_action_server(5s)) {
      emit_event("FAIL", "NavigateToPose action server unavailable at " + label);
      return false;
    }

    if (clear_costmaps_before_nav_) {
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

    // bin look / delivery / far-look stops; not bin_search_* (turn-in-place sites at the viewpoints / start)
    const bool precise = label.rfind("bin_", 0) == 0 && label.rfind("bin_search_", 0) != 0 &&
      !precise_goal_checker_.empty();
    {
      std_msgs::msg::String sel;
      sel.data = precise ? precise_goal_checker_ : general_goal_checker_;
      goal_checker_pub_->publish(sel);
      std::this_thread::sleep_for(100ms);   // the BT selector latches it before the goal starts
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
      if (res_future.wait_for(100ms) == std::future_status::ready) {
        const auto wrapped = res_future.get();
        if (wrapped.code == rclcpp_action::ResultCode::SUCCEEDED) {
          emit_event("NAV", "arrived at " + label);
          return true;
        }
        emit_event("FAIL", "Nav2 aborted/canceled at " + label);
        return precise && yaw_only_spin(xyyaw, label);
      }
    }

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

  // Before a Nav2 leg: face the start of the global plan when it points > depart_align_min_deg away. MPPI blends
  // a needed turn into a forward arc; next to the bins that arc ran into them and wedged the robot (Isaac
  // probes 2026-12-07: 2/4 legs then stuck without, 11/11 with this turn + bins drawn as boxes).
  void depart_align(const std::vector<double> & xyyaw, const std::string & label)
  {
    if (depart_align_min_deg_ <= 0.0 || xyyaw.size() < 3) {return;}
    double x = 0, y = 0, yaw = 0;
    if (!map_pose(x, y, yaw)) {return;}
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
    // the planner's pose yaw is the body heading there: a reverse start (yaw ~ ours, travel behind) needs no turn
    const double travel = std::atan2(ahead->y - y, ahead->x - x);
    const auto & q = ahead_pose->pose.orientation;
    const double heading = q.z == 0.0 && q.w == 0.0 ? travel : yaw_of(q);   // no orientation: assume forward
    const bool reverse_start = std::abs(std::remainder(travel - heading, 2.0 * M_PI)) > M_PI / 2.0;
    double err = std::remainder(heading - yaw, 2.0 * M_PI);
    char buf[240];
    if (std::abs(err) < depart_align_min_deg_ * M_PI / 180.0) {
      if (reverse_start) {
        std::snprintf(buf, sizeof(buf), "%s: plan starts in reverse (travel %+.0f deg off, heading %+.0f deg) -> no "
          "depart turn", label.c_str(), std::remainder(travel - yaw, 2.0 * M_PI) * 180.0 / M_PI, err * 180.0 / M_PI);
        emit_event("NAV", buf);
      }
      return;
    }
    if (rotation_lethal_hit(x, y)) {
      const int esc = trail_retrace(label, depart_free_m_, "depart free");
      double x2 = x, y2 = y, yaw2 = yaw;
      map_pose(x2, y2, yaw2);
      const bool still = esc <= 0 || rotation_lethal_hit(x2, y2);
      std::snprintf(buf, sizeof(buf), "%s: plan heading %+.0f deg off, turning circle touches a lethal cell -> "
        "backed out %.0f mm, circle %s", label.c_str(), err * 180.0 / M_PI, std::hypot(x2 - x, y2 - y) * 1000,
        still ? "still blocked -> no depart turn" : "clear");
      emit_event("NAV", buf);
      if (still) {return;}
      const auto poses2 = plan_poses(xyyaw[0], xyyaw[1], xyyaw[2]);   // re-plan from the freed spot
      if (!poses2) {return;}
      for (const auto & p : *poses2) {
        if (std::hypot(p.pose.position.x - x2, p.pose.position.y - y2) > depart_align_lookahead_m_) {
          err = std::remainder(yaw_of(p.pose.orientation) - yaw2, 2.0 * M_PI);
          break;
        }
      }
      if (std::abs(err) < depart_align_min_deg_ * M_PI / 180.0) {return;}
    }
    const bool ok = spin_by(err);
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
    const bool done = ok && dxy2 <= precise_xy_tol_m_ + 0.01 && std::abs(dyaw2) <= precise_yaw_tol_rad_;
    std::snprintf(buf, sizeof(buf), "%s: yaw-only spin %+.0f deg (%s): now %.0f mm / %.0f deg off -> %s", label.c_str(),
      dyaw * 180.0 / M_PI, ok ? "spin ok" : "spin failed", dxy2 * 1000, dyaw2 * 180.0 / M_PI,
      done ? "arrived" : "not arrived");
    emit_event("NAV", buf);
    return done;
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
    while (!timer.expired(vla_act_timeout_s_)) {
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
      std::this_thread::sleep_for(50ms);
    }

    stop_vla();
    stop_base();
    return "TIMEOUT";
  }

  bool verify_with_fresh_observation()
  {
    uint64_t seq_before = 0;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      seq_before = latest_frame_seq_;
    }
    emit_event("VERIFY", "waiting for fresh post-action RGB-D observation");

    const auto deadline = std::chrono::steady_clock::now() + 5s;
    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr fresh;
    while (std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (latest_frame_seq_ > seq_before && latest_frame_) {
          fresh = latest_frame_;
          break;
        }
      }
      std::this_thread::sleep_for(50ms);
    }

    if (!fresh || fresh->depth.data.empty()) {
      emit_event("UNVERIFIED", "no fresh depth frame received after placement");
      return false;
    }

    cv::Mat raw_buf(
      1, static_cast<int>(fresh->depth.data.size()), CV_8UC1,
      const_cast<unsigned char *>(fresh->depth.data.data()));
    cv::Mat depth = cv::imdecode(raw_buf, cv::IMREAD_UNCHANGED);
    if (depth.empty() || depth.type() != CV_16UC1) {
      emit_event("UNVERIFIED", "failed to decode 16UC1 depth PNG");
      return false;
    }

    const int r0 = depth.rows / 3, r1 = (depth.rows * 2) / 3;
    const int c0 = depth.cols / 3, c1 = (depth.cols * 2) / 3;
    int valid_pts = 0;
    for (int r = r0; r < r1; ++r) {
      const auto * row = depth.ptr<uint16_t>(r);
      for (int c = c0; c < c1; ++c) {
        if (row[c] > 120 && row[c] <= verify_max_depth_mm_) {
          ++valid_pts;
        }
      }
    }

    if (valid_pts >= verify_min_depth_pts_) {
      emit_event("VERIFY", "camera_confirmed valid_depth_pts=" + std::to_string(valid_pts), 0.0);
      return true;
    }

    emit_event("UNVERIFIED", "insufficient post-place depth points=" + std::to_string(valid_pts));
    return false;
  }

  void return_to_start_safely(const std::string & reason)
  {
    if (!return_to_start_always_ && run_mode_ == "unit_eval") {
      return;
    }
    emit_event("NAV", "returning to start_xyyaw (" + reason + ") — never freezing in place");
    stow_arm_home(false);
    if (run_nav_leg(start_pose_, "start_home")) {
      if (last_goal_shifted_) {
        emit_event("NAV", "start_home moved off trash: no fine align onto the start pose");
      } else {
        fine_align(start_pose_, "start_home");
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

  PickOutcome attempt_pick(
    const std::string & vla_prompt, int item_no, const std::string & where, std::string & latched_class,
    const std::array<double, 4> & obs_q = kLookPose, bool allow_reposition = false)
  {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      latest_detected_class_.clear();
      class_votes_.clear();
    }
    // Move arm to the observation posture (calibrated `pose_look`, or the re-check posture that saw the
    // target) + open gripper before starting the VLA
    move_arm_and_gripper(obs_q, gripper_open_m_, 1.8);

    // Automatic VLA Retry Loop (`attempt = 0 .. max_retries_`)
    for (int attempt = 0; attempt <= max_retries_ && !abort_; ++attempt) {
      const std::string phase_tag =
        "pick_item_" + std::to_string(item_no) + "_try_" + std::to_string(attempt + 1);
      const std::string vla_res = pick_backend_ == "gpt_action" ? run_gpt_pick() : run_vla_phase(vla_prompt, phase_tag);

      if (vla_res == "ABORT") {
        emit_event("FAIL", "manual_safety_stop during " + phase_tag);
        return PickOutcome::ABORT;
      }
      if (vla_res == "pick_bad_orientation" || vla_res == "pick_out_of_reach" || vla_res == "pick_too_wide") {
        // a retry from the same base pose gives the same answer: move the base (or give up) instead
        emit_event("VLA_ACT", vla_res + " at " + phase_tag + ": " + gpt_reject_reason_);
        return allow_reposition && vla_res != "pick_too_wide" ? PickOutcome::REPOSITION : PickOutcome::FAILED;
      }
      if (vla_res == "HOLD") {
        // 0 trash in this view (or ungraspable overlap): block arm strike and move on / go home!
        emit_event("HOLD_STOP", "0 trash or hold gate at " + where);
        return PickOutcome::HOLD;
      }

      // Check physical gripper holding feedback (`gripper_left_joint > holding_threshold_m`)
      const bool holding = vla_res == "DONE" && is_physically_holding();
      const std::string grip_txt = gripper_text();
      if (holding) {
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
        }
        emit_event(
          "PICK",
          "grasp_confirmed class='" + (latched_class.empty() ? "unknown" : latched_class) +
          "' on try " + std::to_string(attempt + 1) + "/" + std::to_string(max_retries_ + 1) + ", " + grip_txt);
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
        recover_for_retry(attempt + 1);
      }
    }
    return abort_ ? PickOutcome::ABORT : PickOutcome::FAILED;
  }

  // Transport to Bin Zone -> Read AprilTag -> Match Bin -> Drop -> Verify. false: bin leg failed
  // (the caller returns home).
  bool deliver_item(const std::string & latched_class, const std::string & vla_prompt)
  {
    if (!enable_drop_leg_) {return true;}
    stow_arm_home(true);   // high carry: the front Pi camera sees the bins
    const std::string cls_hint = latched_class.empty() ? vla_prompt : latched_class;
    const int desired_tag = target_tag_for_class(cls_hint);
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
    bool at_bin = run_nav_leg(nav_pose, "bin_tag_" + std::to_string(desired_tag));
    for (int r = 1; !at_bin && r <= bin_nav_retries_ && !abort_ && !dropped_; ++r) {
      emit_event("NAV", "bin_tag_" + std::to_string(desired_tag) + ": retry " + std::to_string(r) + "/" +
        std::to_string(bin_nav_retries_) + " (still holding the item)");
      at_bin = run_nav_leg(nav_pose, "bin_tag_" + std::to_string(desired_tag) + "_r" + std::to_string(r));
    }
    if (!at_bin && !dropped_ && !abort_) {
      // Nav2 gave up close to the bin (Isaac run 25: 0.37 m from the can tag in its pocket, precise checker /
      // controller patience failed): if the tag itself is read from here (<= bin_max_tag_range_m), gpt_action's own
      // Pi-camera tag parking takes over instead of setting the item down
      at_bin = tag_read_now(desired_tag, 2.0);
      if (at_bin) {
        emit_event("NAV", "bin_tag_" + std::to_string(desired_tag) + ": Nav2 failed but the tag is read from here "
          "-> tag parking by the place action | bins: " + bins_text());
      }
    }
    if (!at_bin || dropped_) {
      return false;
    }
    if (bin->n == 0) {
      // inferred slot: read the tag here (0.45 m, head-on) before placing; another tag in this slot = wrong guess
      set_pi_tags(true);
      sleep_abortable(2.0);
      set_pi_tags(false);
      // the guess only picks where to go: place only after the expected tag itself was read in that slot
      const int k = slot_of(bin->x, bin->y);
      const auto mine = read_bin(desired_tag);
      if (!mine || slot_of(mine->x, mine->y) != k) {
        emit_event("FAIL", "inferred bin slot " + std::to_string(k) + ": tag " + std::to_string(desired_tag) +
          (mine ? " read in another place" : " not read there") + " -> no place | bins: " + bins_text());
        return false;
      }
      emit_event("LOC3D", "inferred bin tag " + std::to_string(desired_tag) + " confirmed at slot " +
        std::to_string(k) + " | bins: " + bins_text());
    }
    carrying_ = false;   // the place opens the gripper on purpose
    if (place_backend_ == "gpt_action") {
      // gpt_action: Pi-camera tag parking (0.33 m) -> RAG over-lip place -> empty-gripper wrist check.
      // Its own Nav2 leg goes to fixed bin poses: run it with use_nav2_for_bins:=false.
      std::string unused;
      const std::string r = run_gpt_action(
        class_word_for_tag(desired_tag, tag_can_, tag_paper_) + " 수거함에 넣어", gpt_place_timeout_s_, unused);
      place_verified_ = r == "placed_in_bin_verified";
      if (r == "placed_in_bin_verified") {
        emit_event("VERIFY", "camera_confirmed in bin tag " + std::to_string(desired_tag), 0.0);
      } else if (r == "placed_in_bin_unverified") {
        emit_event("UNVERIFIED", "placed in bin tag " + std::to_string(desired_tag) + ", wrist check failed");
      } else {
        emit_event("FAIL", "bin place " + std::to_string(desired_tag) + ": " + r);
        trail_retrace("bin_tag_" + std::to_string(desired_tag), bin_exit_retrace_m_, "bin exit");
        return false;
      }
      stow_arm_home(false);
      // back out the way it came in: a bin slot between the divider and the next bin (~0.48 m) has no room to
      // turn in place, and Nav2 could not back out of it on its own (Isaac pocket trials 2026-12-06)
      trail_retrace("bin_tag_" + std::to_string(desired_tag), bin_exit_retrace_m_, "bin exit");
      return true;
    }
    align_and_drop_into_bin(desired_tag);
    verify_with_fresh_observation();
    set_rgbd(false);
    stow_arm_home(false);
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
    trajectory_msgs::msg::JointTrajectory t;
    t.joint_names = {"joint1", "joint2", "joint3", "joint4"};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {q[0], q[1], q[2], q[3]};
    pt.time_from_start = rclcpp::Duration::from_seconds(duration_s);
    t.points.push_back(pt);
    arm_pub_->publish(t);
  }

  static double max_abs_diff(const std::array<double, 4> & a, const std::array<double, 4> & b)
  {
    double m = 0.0;
    for (size_t i = 0; i < 4; ++i) {m = std::max(m, std::abs(a[i] - b[i]));}
    return m;
  }

  // jog.yaml preset timing (0.9 rad/s + 0.45 s ramp); resend once if something preempted the goal
  bool move_arm_wait(const std::array<double, 4> & q)
  {
    if (dry_run_) {return true;}
    for (int attempt = 0; attempt < 2 && !abort_; ++attempt) {
      const double dur = std::clamp(max_abs_diff(arm_q(), q) / 0.9 + 0.45, 0.5, 4.5);
      send_arm(q, dur);
      const auto timer = ros_timer();
      while (!abort_ && !timer.expired(dur + 2.0)) {
        std::this_thread::sleep_for(50ms);
        if (timer.elapsed() >= dur && max_abs_diff(arm_q(), q) < 0.03)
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
    const std::string & label, const factrio_interfaces::msg::TrashTarget * query = nullptr)
  {
    auto req = std::make_shared<SearchCapture::Request>();
    req->label = label;
    req->run_id = current_run_id_;
    req->skip_frames = 1;   // the first frame after the stop may have been exposed while moving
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
    emit_event(query ? "VERIFY" : "SEARCH", (res->success ? "capture " : "capture FAILED ") + res->message);
    return res->success ? res : nullptr;
  }

  enum class SpotCheck {FOUND, GONE, UNSEEN};

  // Depth re-check of the target after the approach (fresh observation, same detector as the search).
  SpotCheck verify_target(const factrio_interfaces::msg::TrashTarget & t, std::array<double, 4> & obs_q)
  {
    obs_q = kLookPose;
    if (!verify_enabled_) {return SpotCheck::UNSEEN;}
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
      const std::array<double, 4> q{verify_postures_[4 * k], verify_postures_[4 * k + 1],
        verify_postures_[4 * k + 2], verify_postures_[4 * k + 3]};
      move_arm_wait(q);
      wait_arm_still(5.0, 0.3, 0.0017);
      sleep_ros(search_settle_s_);
      const auto res = search_capture("verify_" + std::to_string(t.id) + "_" + std::to_string(k), &t);
      if (!res) {continue;}
      if (res->query_target_id >= 0) {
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
    if (saw_floor) {
      emit_event("VERIFY", "target #" + std::to_string(t.id) + " gone: bare floor at its position");
      return SpotCheck::GONE;
    }
    emit_event("VERIFY", "target #" + std::to_string(t.id) + " not visible in any re-check posture; VLA from look");
    return SpotCheck::UNSEEN;
  }

  // gpt_action's image grasp check for the last pick: 1 holding, 0 not holding, -1 no answer (gripper position
  // alone decides). Waits until grasp_check_wait_s after the pick result arrived.
  int grasp_check()
  {
    std::chrono::steady_clock::time_point result_rx;
    {
      std::lock_guard<std::mutex> lock(gpt_mutex_);
      result_rx = gpt_result_rx_;
    }
    const auto deadline = result_rx + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(grasp_check_wait_s_));
    std::string raw;
    while (!abort_) {
      {
        std::lock_guard<std::mutex> lock(gpt_mutex_);
        if (grasp_check_rx_ >= result_rx && !grasp_check_raw_.empty()) {raw = grasp_check_raw_;}
      }
      if (!raw.empty() || std::chrono::steady_clock::now() >= deadline) {break;}
      std::this_thread::sleep_for(50ms);
    }
    if (raw.empty()) {
      emit_event("VERIFY", "image grasp check: no answer within " + std::to_string(grasp_check_wait_s_).substr(0, 3) +
        " s of the pick; " + gripper_text() + " decides");
      return -1;
    }
    nlohmann::json j;
    try {
      j = nlohmann::json::parse(raw);
    } catch (const std::exception &) {
      emit_event("VERIFY", "image grasp check: unreadable answer; " + gripper_text() + " decides");
      return -1;
    }
    const auto h = j.value("holding", nlohmann::json(nullptr));
    char buf[320];
    std::snprintf(buf, sizeof(buf), "image grasp check: %s (%s), GPT %.2f s, %s, frame %s",
      h.is_boolean() ? (h.get<bool>() ? "holding" : "NOT holding") : "no verdict",
      j.value("reason", "").c_str(), j.value("request_s", 0.0), gripper_text().c_str(), j.value("id", "").c_str());
    emit_event("VERIFY", buf);
    return h.is_boolean() ? (h.get<bool>() ? 1 : 0) : -1;
  }

  void mark_target(int id, const std::string & status)
  {
    auto req = std::make_shared<MarkTarget::Request>();
    req->id = id;
    req->status = status;
    const auto res = call_service(mark_client_, req, 3.0);
    emit_event("SEARCH", res ? res->message : "mark #" + std::to_string(id) + " " + status + " failed: no service");
  }

  // Scan postures at the current base pose (stop-and-shoot); false only on abort.
  bool run_search_scan(const std::string & vp_label, const std::vector<double> & postures_flat)
  {
    const size_t n = postures_flat.size() / 4;
    emit_event("SEARCH", vp_label + ": scanning " + std::to_string(n) + " frames");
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
    for (size_t k = 0; k < n; ++k) {
      if (abort_) {return false;}
      const std::array<double, 4> q{postures_flat[4 * k], postures_flat[4 * k + 1],
        postures_flat[4 * k + 2], postures_flat[4 * k + 3]};
      char label[32];
      std::snprintf(label, sizeof(label), "%s_%02zu", vp_label.c_str(), k);
      if (!move_arm_wait(q)) {
        emit_event("SEARCH", std::string(label) + ": arm did not reach the scan posture; capturing anyway");
      }
      if (!wait_arm_still(5.0, 0.3, 0.0017)) {
        emit_event("SEARCH", std::string(label) + ": arm still moving after 5 s");
      }
      sleep_ros(search_settle_s_);
      ok += search_capture(label) ? 1 : 0;
    }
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
    if (t.status == "candidate") {return true;}
    if (t.status != "blocked") {return false;}
    const auto it = target_blocked_until_.find(t.id);
    return it == target_blocked_until_.end() || std::chrono::steady_clock::now() >= it->second;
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
  std::optional<factrio_interfaces::msg::TrashTarget> next_target()
  {
    double rx = 0, ry = 0, ryaw = 0;
    map_pose(rx, ry, ryaw);
    std::vector<factrio_interfaces::msg::TrashTarget> due;
    for (const auto & t : registry()) {
      if (target_due(t) && t.n_obs >= pick_min_obs_) {due.push_back(t);}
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
    // rank key: (no plan, metres) -> plans first by plan length, then the rest by straight line
    std::optional<factrio_interfaces::msg::TrashTarget> best;
    std::pair<bool, double> best_key{true, 1e9};
    std::string log;
    for (const auto & t : due) {
      if (abort_) {return std::nullopt;}
      const double d = straight(t);
      const auto plan = planner ? approach_plan_m(t, rx, ry) : std::nullopt;
      const std::pair<bool, double> key{!plan, plan ? plan->second : d};
      char buf[96];
      if (plan) {
        std::snprintf(buf, sizeof(buf), "%s#%d plan %.0f mm (dir %+.0f deg) straight %.0f mm", log.empty() ? "" : "; ",
          t.id, plan->second * 1000, plan->first, d * 1000);
      } else {
        std::snprintf(buf, sizeof(buf), "%s#%d %sstraight %.0f mm", log.empty() ? "" : "; ", t.id,
          planner ? "no plan, " : "", d * 1000);
      }
      log += buf;
      if (key < best_key) {
        best_key = key;
        best = t;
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
    if (gpt_object_.contains("axis_yaw_rad")) {
      double a = std::remainder(gpt_object_.at("axis_yaw_rad").get<double>() + ryaw, M_PI);
      target_axis_[t.id] = a <= -M_PI / 2.0 ? a + M_PI : a;
    }
  }

  // Nav2 global plan from the robot to the first approach goal of `t` that has one:
  // {direction offset [deg], plan length [m]}; nullopt = no direction planned
  std::optional<std::pair<double, double>> approach_plan_m(
    const factrio_interfaces::msg::TrashTarget & t, double rx, double ry)
  {
    const double base = std::atan2(t.position.y - ry, t.position.x - rx);
    for (double off_deg : approach_angles(t, rx, ry)) {
      if (abort_) {return std::nullopt;}
      const double a = base + off_deg * M_PI / 180.0;
      if (const auto len = plan_length_m(t.position.x - pick_nav_standoff_m_ * std::cos(a),
          t.position.y - pick_nav_standoff_m_ * std::sin(a), a))
      {
        return std::make_pair(off_deg, *len);
      }
    }
    return std::nullopt;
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

  static double seconds_until(std::chrono::steady_clock::time_point t)
  {
    return std::max(0.0, std::chrono::duration<double>(t - std::chrono::steady_clock::now()).count());
  }

  // targets still worth going for (found, not finished): candidate / blocked / approaching
  int open_targets()
  {
    int n = 0;
    for (const auto & t : registry()) {
      if (t.n_obs >= pick_min_obs_ &&
        (t.status == "candidate" || t.status == "blocked" || t.status == "approaching") &&
        bin_at(t.position.x, t.position.y) < 0)
      {
        ++n;
      }
    }
    return n;
  }

  bool explore_left() const
  {
    return explore_enabled_ && !explore_exhausted_ && explore_count_ < explore_max_viewpoints_ &&
           explore_spent_s_ < explore_budget_s_;
  }

  // Approach to a target failed (Nav2 could not reach it): `blocked` for blocked_retry_s (it stays an obstacle
  // in the costmaps), `skipped` after target_block_max failures.
  void block_target(const factrio_interfaces::msg::TrashTarget & t)
  {
    const int n = ++target_blocks_[t.id];
    if (n >= target_block_max_) {
      mark_target(t.id, "skipped");
      emit_event("SEARCH", "target #" + std::to_string(t.id) + " unreachable " + std::to_string(n) + "x: skipped");
      return;
    }
    target_blocked_until_[t.id] = std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(blocked_retry_s_));
    mark_target(t.id, "blocked");
    char buf[160];
    std::snprintf(buf, sizeof(buf), "target #%d unreachable (%d/%d): blocked_until +%.0f s, other work first",
      t.id, n, target_block_max_, blocked_retry_s_);
    emit_event("SEARCH", buf);
  }

  // Nothing due right now but some target is blocked: wait for the earliest blocked_until (bounded per run).
  bool wait_for_blocked_target()
  {
    std::optional<std::chrono::steady_clock::time_point> earliest;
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
      seconds_until(*earliest), target_waits_, blocked_max_waits_);
    emit_event("SEARCH", buf);
    stow_arm_home(false);
    sleep_abortable(seconds_until(*earliest));
    return !abort_;
  }

  // Drive to next-best viewpoints (viewpoint_planner_node) and scan until `need` open targets are known, the
  // planner sees nothing worth scanning, or the per-run budget is spent. A viewpoint Nav2 cannot reach is
  // excluded until its blocked_until passes. false only on abort.
  bool explore(int need, const std::string & why)
  {
    if (!explore_left()) {return !abort_;}
    emit_event("SEARCH", "explore (" + why + "): " + std::to_string(open_targets()) + " open targets, need " +
      std::to_string(need));
    int waits = 0;
    while (!abort_ && open_targets() < need) {
      if (!explore_left()) {
        char buf[120];
        std::snprintf(buf, sizeof(buf), "explore budget spent: %d/%d viewpoints, %.0f/%.0f s",
          explore_count_, explore_max_viewpoints_, explore_spent_s_, explore_budget_s_);
        emit_event("SEARCH", buf);
        break;
      }
      const auto t0 = std::chrono::steady_clock::now();
      const auto leg_timer = ros_timer();   // explore budget in ROS time
      auto req = std::make_shared<NextViewpoint::Request>();
      std::optional<std::chrono::steady_clock::time_point> earliest;
      for (const auto & b : blocked_viewpoints_) {
        if (b.until <= t0) {continue;}
        geometry_msgs::msg::Point p;
        p.x = b.x;
        p.y = b.y;
        p.z = blocked_radius_m_;
        req->exclude.push_back(p);
        if (!earliest || b.until < *earliest) {earliest = b.until;}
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
            res->message.c_str(), req->exclude.size(), seconds_until(*earliest), waits, blocked_max_waits_);
          emit_event("SEARCH", buf);
          stow_arm_home(false);
          sleep_abortable(seconds_until(*earliest));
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
        blocked_viewpoints_.push_back({x, y, t0 +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(blocked_retry_s_)),
          label});
        std::snprintf(buf, sizeof(buf), "explore %s unreachable: blocked_until +%.0f s (r %.2f m), next viewpoint",
          label.c_str(), blocked_retry_s_, blocked_radius_m_);
        emit_event("SEARCH", buf);
        explore_spent_s_ += leg_timer.elapsed();
        continue;
      }
      const bool scanned = run_search_scan(label, res->frame_q);
      explore_spent_s_ += leg_timer.elapsed();
      if (!scanned) {return false;}
      std::this_thread::sleep_for(300ms);   // last registry message
      emit_event("SEARCH", "targets after " + label + ": " + registry_text());
    }
    stow_arm_home(false);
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
    if (gh_future.wait_for(5s) != std::future_status::ready) {return false;}
    auto gh = gh_future.get();
    if (!gh) {return false;}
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
  bool approach_target(const factrio_interfaces::msg::TrashTarget & t, const std::string & label,
    bool keep_marked = false)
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
    // drawn in the costmaps for the Nav2 leg (a re-approach finds it "approaching" from the last try)
    if (keep_marked) {mark_target(t.id, "candidate");}
    double rx = 0, ry = 0, ryaw = 0;
    if (!map_pose(rx, ry, ryaw)) {
      emit_event("FAIL", "no map pose before " + label);
      return false;
    }
    const double base = std::atan2(ty - ry, tx - rx);
    // directions whose goal already clears the other trash first, then those clear_goal() has to move
    const std::vector<double> angles = approach_angles(t, rx, ry);
    bool arrived = false;
    for (double off_deg : angles) {
      if (abort_) {return false;}
      const double a = base + off_deg * M_PI / 180.0;
      const std::vector<double> goal{tx - pick_nav_standoff_m_ * std::cos(a),
        ty - pick_nav_standoff_m_ * std::sin(a), a};
      char lab[96];
      std::snprintf(lab, sizeof(lab), "%s (approach dir %+.0f deg)", label.c_str(), off_deg);
      if (run_nav_leg(goal, lab, t.id, &t.position)) {
        arrived = true;
        break;
      }
    }
    if (!arrived) {return false;}
    if (keep_marked) {mark_target(t.id, "approaching");}

    double ox, oy, yaw_off;
    if (!map_to_odom(tx, ty, ox, oy, yaw_off)) {
      emit_event("NAV", label + ": no map->odom TF, staying at the Nav2 stop");
      return true;
    }
    ApproachPoint::Goal goal;
    goal.target.header.frame_id = "odom";
    goal.target.header.stamp = now();
    goal.target.point.x = ox;
    goal.target.point.y = oy;
    goal.standoff_m = pick_standoff_m_;
    goal.camera_offset_m = 0.0;   // standoff measured from base_link
    goal.reverse_max_m = 0.0;
    goal.align_final_yaw = false;
    std::string outcome;
    approach_start_valid_ = odom_xy(approach_start_x_, approach_start_y_);
    const bool ok = call_approach(goal, label, outcome);
    double x, y, yaw;
    if (map_pose(x, y, yaw)) {
      const double dist = std::hypot(tx - x, ty - y);
      const double bearing = std::atan2(std::sin(std::atan2(ty - y, tx - x) - yaw),
          std::cos(std::atan2(ty - y, tx - x) - yaw));
      char buf[220];
      std::snprintf(buf, sizeof(buf),
        "%s: approach %s (%s); target (%.0f, %.0f) mm is %.0f mm ahead (want %.0f), bearing %+.1f deg",
        label.c_str(), ok ? "ok" : "not ok", outcome.c_str(), tx * 1000, ty * 1000, dist * 1000,
        pick_standoff_m_ * 1000, bearing * 180.0 / M_PI);
      emit_event("LOC3D", buf, std::abs(dist - pick_standoff_m_) * 1000.0);
    }
    return true;   // the look-pose VLA decides (HOLD when nothing is there)
  }

  // the item of target `id` got away again (after the lift, on the way, set down): false + `failed` once this
  // happened target_pick_max times. A re-found item far from its pick spot gets a new id (handle_drop): the run
  // budget bounds that case.
  bool lost_item_retry(int id, const std::string & label)
  {
    const int n = ++target_pick_lost_[id];
    if (n < target_pick_max_) {return true;}
    mark_target(id, "failed");
    emit_event("PICK", label + ": item lost " + std::to_string(n) + "x (target_pick_max " +
      std::to_string(target_pick_max_) + ") -> failed");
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
    target_waits_ = 0;
    target_axis_.clear();
    target_pick_lost_.clear();
    {
      std::lock_guard<std::mutex> lock(bin_mutex_);
      bins_.clear();   // bins may have been moved since the last run
      far_votes_.clear();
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
        const int n_open = open_targets();
        if (n_open >= target_trash_count_) {
          emit_event("SEARCH", vp_label + " skipped: " + std::to_string(n_open) + " candidates already (need " +
            std::to_string(target_trash_count_) + ")");
          continue;
        }
      }
      if (v > 0 || search_nav_first_) {
        const std::vector<double> pose{search_viewpoints_flat_[3 * v], search_viewpoints_flat_[3 * v + 1],
          search_viewpoints_flat_[3 * v + 2]};
        stow_arm_home(false);
        const auto t0 = std::chrono::steady_clock::now();
        if (!run_nav_leg(pose, "search_" + vp_label)) {
          if (abort_) {break;}
          // blocked_until: exploration does not send the robot straight back into the same spot
          blocked_viewpoints_.push_back({pose[0], pose[1], t0 +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(blocked_retry_s_)),
            vp_label});
          char buf[160];
          std::snprintf(buf, sizeof(buf), "%s not reached: scanning skipped, blocked_until +%.0f s (r %.2f m)",
            vp_label.c_str(), blocked_retry_s_, blocked_radius_m_);
          emit_event("SEARCH", buf);
          continue;
        }
      }
      if (postures.size() < 4) {continue;}
      if (!run_search_scan(vp_label, postures)) {break;}
    }
    if (abort_) {return;}
    std::this_thread::sleep_for(300ms);   // last registry message
    emit_event("SEARCH", "targets after search: " + registry_text());
    if (bin_far_look_.size() >= 3 && pick_enabled_ && enable_drop_leg_) {
      // read the bin slots from afar once, before the first pick: no bin look legs later
      bool all = true;
      for (int tid : {tag_can_, tag_pet_, tag_paper_}) {all = all && known_bin(tid).has_value();}
      // already within bin_far_look_skip_m: no Nav2 leg, only a checked turn to its heading. A failed leg that ended
      // within bin_far_look_near_m reads there (real run_1796611327: two stalled legs, the tags were never read)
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
      if (!all && (near_far_look(bin_far_look_skip_m_) || run_nav_leg(bin_far_look_, "bin_far_look") ||
        near_far_look(bin_far_look_near_m_)))
      {
        // the low stow hides the front Pi camera: tuck high (gripper open) while reading
        move_arm_and_gripper({0.0, -1.95, 1.45, 0.55}, gripper_open_m_, 1.5);
        set_pi_tags(true);
        sleep_abortable(3.0);
        set_pi_tags(false);
        stow_arm_home(false);
      }
    }
    emit_event("LOC3D", "bins after search: " + bins_text());
    // ---- 1b. not enough found by the fixed scans: explore unseen floor
    if (!explore(target_trash_count_, "after the fixed scans")) {return;}
    stow_arm_home(false);
    if (!pick_enabled_) {
      emit_event("HOLD_STOP", "search only (pick_enabled=false): stopped after the search");
      return;
    }

    // ---- 2. pick loop: nearest candidate first (shortest Nav2 plan, select_by_path)
    int collected = 0, unverified = 0, bin_fail_items = 0;
    int item_no = 0;
    while (!abort_ && collected < target_trash_count_) {
      const double run_s = (now() - run_t0_).seconds();
      if (run_budget_s_ > 0.0 && run_s > run_budget_s_) {
        char buf[120];
        std::snprintf(buf, sizeof(buf), "run budget spent: %.0f / %.0f s (ROS time) -> home", run_s, run_budget_s_);
        emit_event("SEARCH", buf);
        break;
      }
      auto t = next_target();
      if (!t && open_targets() < target_trash_count_ - collected && explore_left()) {
        // fewer known than still needed (gone / failed / skipped ones): look at more floor
        if (!explore(target_trash_count_ - collected, "pick loop: no candidate left")) {return;}
        t = next_target();
      }
      if (!t) {
        if (wait_for_blocked_target()) {continue;}
        if (abort_) {return;}
        emit_event("SEARCH", "no candidate targets left");
        break;
      }
      if (skip_if_bin(*t)) {continue;}
      ++item_no;
      const std::string label = "target_" + std::to_string(t->id);
      // it stays in the costmaps during the Nav2 leg (approach_target keep_marked) and becomes "approaching"
      // (off the costmaps) only for the final approach_point: unmarked from the start, Nav2 planned straight
      // over it from the far side and pushed the item 0.6 m away (Isaac run 23, paper pack). The outcome below
      // replaces the status.
      // approach -> look re-check -> pick. pick_bad_orientation / pick_out_of_reach: re-approach with the pose
      // gpt_action measured (lying object: along its long axis), up to pick_reposition_max times
      auto cur = *t;
      PickOutcome res = PickOutcome::FAILED;
      std::string latched_class;
      bool next_target_now = false;
      for (int repos = 0;; ++repos) {
        if (!approach_target(cur, label, true)) {
          if (abort_) {return;}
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
        if (abort_) {return;}
        if (seen == SpotCheck::GONE) {
          mark_target(cur.id, "gone");
          stow_arm_home(false);
          retrace_approach(label);
          next_target_now = true;
          break;
        }
        latched_class.clear();
        res = attempt_pick(vla_prompt, item_no, label, latched_class, obs_q, true);
        if (res != PickOutcome::REPOSITION) {break;}
        update_target_from_gpt(cur);
        stow_arm_home(false);
        retrace_approach(label);
        if (repos >= pick_reposition_max_) {
          emit_event("SEARCH", label + ": not graspable after " + std::to_string(pick_reposition_max_) +
            " re-approaches (" + gpt_reject_reason_ + ")");
          block_target(cur);
          next_target_now = true;
          break;
        }
        const auto axis = target_axis(cur);
        char buf[200];
        std::snprintf(buf, sizeof(buf), "%s: re-approach %d/%d, target (%.0f, %.0f) mm, axis %s deg",
          label.c_str(), repos + 1, pick_reposition_max_, cur.position.x * 1000, cur.position.y * 1000,
          axis ? std::to_string(std::lround(*axis * 180.0 / M_PI)).c_str() : "none");
        emit_event("SEARCH", buf);
        mark_target(cur.id, "candidate");   // in the costmaps again: the Nav2 leg goes round it, not over it
      }
      if (next_target_now) {continue;}
      if (res == PickOutcome::ABORT) {return;}
      if (res != PickOutcome::PICKED) {
        mark_target(t->id, res == PickOutcome::HOLD ? "skipped" : "failed");
        stow_arm_home(false);
        retrace_approach(label);
        continue;
      }
      retrace_approach(label);   // gpt_action's image grasp check runs meanwhile
      if (grasp_check() == 0) {
        emit_event("PICK", label + ": image grasp check says nothing between the fingers -> failed");
        stow_arm_home(false);   // opens the gripper
        mark_target(t->id, "failed");
        continue;
      }
      // the image is taken right after the lift; the item can still slip out while backing out (Isaac
      // run_1796443963: bottle held in the image, gripper fully closed after the 25 cm retrace)
      if (!is_physically_holding()) {
        emit_event("PICK", label + ": dropped after the lift (" + gripper_text() + ")");
        stow_arm_home(false);
        // the re-approach's depth re-check finds it again (or reports gone), up to target_pick_max losses
        if (!lost_item_retry(t->id, label)) {continue;}
        mark_target(t->id, "candidate");
        continue;
      }
      mark_target(t->id, "picked");
      dropped_ = false;
      carrying_ = true;   // watched at 10 Hz until the place: a gripper that closes fully = item lost on the way
      const bool delivered = deliver_item(latched_class, vla_prompt);
      carrying_ = false;
      if (dropped_) {
        handle_drop(label, *t);
        if (abort_) {return;}
        lost_item_retry(t->id, label);
        continue;   // the re-scan put the item back in the registry: the pick loop goes for it again
      }
      if (!delivered) {
        if (abort_) {return;}
        ++bin_fail_items;
        if (is_physically_holding()) {
          set_item_down(label, *t);
          if (abort_) {return;}
          lost_item_retry(t->id, label);
        }
        if (bin_fail_items >= bin_fail_max_items_) {
          return_to_start_safely("bin_nav_failed_recovering_home");
          return;
        }
        continue;   // next item (the set-down one is a candidate again)
      }
      // only a placement the image check confirmed counts; unverified stays out of the numerator
      if (place_verified_) {
        ++collected;
      } else {
        ++unverified;
      }
      emit_event("PICK", "completed_items=" + std::to_string(collected) + "/" + std::to_string(target_trash_count_) +
        (unverified ? ", unverified " + std::to_string(unverified) : std::string()));
      if (run_mode_ == "unit_eval") {break;}
    }
    if (abort_) {return;}
    return_to_start_safely("search_mission_finished");   // skipped in unit_eval unless return_to_start_always
    if (collected > 0) {
      emit_event("SUCCESS", "search mission finished, collected=" + std::to_string(collected) + "/" +
        std::to_string(target_trash_count_) + ", unverified=" + std::to_string(unverified) + " | targets: " +
        registry_text());
    } else {
      emit_event("HOLD_STOP", "search mission finished, 0 items collected, unverified=" + std::to_string(unverified) +
        " | targets: " + registry_text());
    }
  }

  void run_mission_loop(const std::string & user_instruction)
  {
    current_run_id_ = "run_" + std::to_string(std::time(nullptr));
    const std::string vla_prompt =
      (user_instruction.empty() || user_instruction.find("시작") != std::string::npos) ?
      "pick nearest trash" : user_instruction;
    // ROS time / wall time: 1 on the robot, the real-time factor under Isaac (use_sim_time)
    const double rate = measure_clock_rate(1.0);
    run_t0_ = now();
    char rate_txt[64];
    std::snprintf(rate_txt, sizeof(rate_txt), " clock_rate=%.2f", rate);

    emit_event(
      "START",
      "instruction='" + user_instruction + "' target_count=" +
      std::to_string(target_trash_count_) + " max_retries=" + std::to_string(max_retries_) +
      (search_enabled_ ? " search=trash_search_node" : " search=waypoints") + rate_txt);
    if (min_clock_rate_ > 0.0 && rate < min_clock_rate_) {
      emit_event("HOLD_STOP", std::string("clock too slow:") + rate_txt + " < min_clock_rate " +
        std::to_string(min_clock_rate_).substr(0, 4) + " (Isaac on battery / overloaded?); nothing moved");
      return;
    }

    if (search_enabled_) {
      run_search_mission(vla_prompt);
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
          if (collected_count > 0) {
            emit_event(
              "SUCCESS",
              "returned_to_start after collecting " + std::to_string(collected_count) + " items");
          } else {
            emit_event("HOLD_STOP", "0_trash_found_returned_to_start");
          }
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
      emit_event(
        "SUCCESS",
        "mission_complete_at_start collected=" + std::to_string(collected_count) + "/" +
        std::to_string(target_trash_count_));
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
  int max_retries_{2};
  double holding_threshold_m_{-0.007};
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
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr hold_pub_;
  rclcpp::TimerBase::SharedPtr hold_timer_;
  std::atomic<bool> vla_hold_{false};
  std::atomic<bool> vla_done_{false};
  std::thread worker_;

  std::mutex state_mutex_;
  double gripper_pos_m_{0.0};
  bool gripper_seen_{false};
  std::string latest_detected_class_;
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
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr nav_client_;
  rclcpp_action::Client<Spin>::SharedPtr spin_client_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr goal_checker_pub_;
  std::string precise_goal_checker_{"precise_bin_goal_checker"};
  std::string general_goal_checker_{"general_goal_checker"};
  double precise_xy_tol_m_{0.05}, precise_yaw_tol_rad_{0.12}, yaw_spin_xy_max_m_{0.06};
  double depart_align_min_deg_{45.0}, depart_align_lookahead_m_{0.25};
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
  bool clear_costmaps_before_nav_{true};
  bool verify_enabled_{true};
  std::vector<double> verify_postures_;
  double verify_seen_ratio_{0.6};
  double verify_radius_m_{0.08};
  rclcpp::Client<nav2_msgs::srv::ClearEntireCostmap>::SharedPtr clear_global_client_, clear_local_client_;
  int pick_min_obs_{1};
  double pick_nav_standoff_m_{0.45};
  double pick_standoff_m_{0.22};
  std::vector<double> pick_nav_angles_deg_;
  bool select_by_path_{true};
  double select_plan_timeout_s_{2.0};
  double axis_approach_max_h_m_{0.085};
  double axis_approach_min_len_m_{0.085};
  std::vector<double> axis_approach_offsets_deg_;
  int pick_reposition_max_{15};
  std::map<int, double> target_axis_;   // long axis (map, rad) measured at look; overrides the search footprint
  nlohmann::json gpt_object_;           // "object" of the last /gpt_action/result (base_link)
  std::string gpt_reject_reason_;
  std::array<double, 4> arm_q_{0.0, 0.0, 0.0, 0.0};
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
  int target_block_max_{2};
  // per run (worker thread only)
  struct BlockedSpot
  {
    double x, y;
    std::chrono::steady_clock::time_point until;
    std::string label;
  };
  std::vector<BlockedSpot> blocked_viewpoints_;
  std::map<int, std::chrono::steady_clock::time_point> target_blocked_until_;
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
  double bin_nav_standoff_m_{0.45};
  std::vector<double> bin_look_flat_;
  std::vector<double> bin_slots_flat_;
  double bin_far_max_range_m_{2.0}, bin_far_max_bearing_rad_{0.47}, bin_far_slot_dy_m_{0.15};
  double bin_far_look_skip_m_{0.12}, bin_far_look_near_m_{0.30};
  int bin_far_min_frames_{3};
  std::vector<double> bin_far_look_;
  std::map<int, std::vector<int>> far_votes_;   // tag -> far-read votes per slot
  std::vector<int64_t> bin_look_slots_;
  double bin_look_accept_m_{0.09};
  double depart_free_m_{0.20};
  double nav_stall_s_{8.0}, nav_stall_xy_m_{0.02}, nav_stall_yaw_rad_{0.08};
  bool skip_viewpoints_when_found_{true};
  double set_down_clear_m_{0.30};
  double bin_slot_match_m_{0.12};
  double bin_max_tag_range_m_{2.0};
  double bin_skip_radius_m_{0.25};
  int bin_search_spin_steps_{8};
  struct BinSum
  {
    int n{0};
    double sx{0}, sy{0}, sc{0}, ss{0};   // map position sums, inward heading as unit-vector sums
  };
  std::mutex bin_mutex_;
  std::map<int, BinSum> bins_;
  std::mutex targets_mutex_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  std::mutex map_mutex_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr map_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_sub_;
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
  double nav_reverse_speed_mps_{0.04};
  double nav_reverse_margin_m_{0.03};
  int nav_reverse_max_per_leg_{1};
  double approach_retrace_max_m_{0.25};
  std::atomic<bool> carrying_{false}, dropped_{false};
  double drop_x_{0.0}, drop_y_{0.0};
  int drop_scans_{0};
  int bin_nav_retries_{1};
  double bin_center_from_tag_m_{0.0965};
  double bin_box_length_m_{0.246}, bin_box_depth_m_{0.196};
  size_t last_bin_marks_{0};
  std::vector<std::array<double, 2>> last_bin_xy_;
  rclcpp::Publisher<factrio_interfaces::msg::TrashTargets>::SharedPtr bin_marks_pub_;
  rclcpp::TimerBase::SharedPtr bin_marks_timer_;
  int bin_fail_max_items_{2};
  double drop_forget_radius_m_{1.5}, drop_explore_budget_s_{90.0};
  int drop_explore_viewpoints_{3};
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr forget_pub_;
  bool place_verified_{true};   // last gpt_action bin place: image check confirmed the item inside the bin
  double trail_escape_m_{0.30}, trail_step_m_{0.02}, trail_keep_m_{1.5}, bin_exit_retrace_m_{0.60};
  rclcpp::TimerBase::SharedPtr trail_timer_;
  std::mutex trail_mutex_;
  std::deque<std::array<double, 2>> trail_;   // odom xy, oldest first
  std::atomic<bool> trail_paused_{false};
  double grasp_check_wait_s_{5.0};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr grasp_check_sub_;
  std::string grasp_check_raw_;
  std::chrono::steady_clock::time_point grasp_check_rx_{}, gpt_result_rx_{};
  int64_t gpt_next_id_{0}, gpt_expect_id_{-1};   // /gpt_action request ids (gpt_mutex_)
  bool gpt_other_result_{false};                 // a result for another request arrived (gpt_mutex_)
  double axis_end_clearance_tie_m_{0.03};
  double axis_end_detour_max_m_{0.6};
  bool approach_start_valid_{false};
  double approach_start_x_{0.0}, approach_start_y_{0.0};
  double scan_max_age_s_{0.5};
  double sim_wall_cap_factor_{10.0}, min_clock_rate_{0.5}, run_budget_s_{1800.0};
  int target_pick_max_{3};
  std::map<int, int> target_pick_lost_;   // id -> times the item was lost after the lift / set down
  rclcpp::Time run_t0_{0, 0, RCL_ROS_TIME};
  factrio_interfaces::msg::TrashTargets::ConstSharedPtr latest_targets_;

  struct PiTagObs
  {
    std::array<double, 3> pos_base{0.0, 0.0, 0.0};
    std::chrono::steady_clock::time_point rx{};
  };
  std::mutex pi_tag_mutex_;
  std::map<int, PiTagObs> latest_pi_tags_;

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr start_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr abort_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr vla_done_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::VlmDecision>::SharedPtr vlm_sub_;
  rclcpp::Subscription<factrio_interfaces::msg::ActionCandidate>::SharedPtr candidate_sub_;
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
