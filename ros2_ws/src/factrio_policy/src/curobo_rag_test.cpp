// 100% C++ cuRobo Smooth-Arc RAG Test & Real-Robot Verification CLI (`curobo_rag_test`).
//
// Modes:
//   1. `--self-test`   : Offline C++ verification of SQLite RAG DB, Wrist-D435 3D TF, 20Hz arc
//                        interpolation, HOLD gates, and ActionAdapter out-of-range rejection.
//   2. `--live-openai` : Live C++ OpenAiClient + SQLite RAG call (uses OPENAI_API_KEY from env,
//                        optional `--image file.jpg`, `--xyz x y z`, `--candidates N`).
//   3. `--ros-once`    : Live ROS 2 single-shot test on the real robot or simulator:
//                        subscribes `/rgbd/frame` + `/joint_states` -> GPT pixel/HOLD check ->
//                        exact Wrist-D435 3D measurement -> C++ cuRobo 20Hz smooth-arc plan.
//                        Dry-run by default; pass `--execute-arm` to move the real arm & gripper!
//                        [EXPERIMENTAL] `--geom [--grip-max-mm 70]`: blob-geometry grasp target (grasp_geometry.hpp).

#include <chrono>
#include <ctime>
#include <filesystem>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "factrio_interfaces/msg/rgbd_frame.hpp"
#include "factrio_policy/curobo_rag_db.hpp"
#include "factrio_policy/grasp_geometry.hpp"
#include "factrio_policy/openai_client.hpp"

using namespace std::chrono_literals;
using factrio_policy::CuRoboRagDb;
using factrio_policy::FactrioKinematics;
using factrio_policy::OpenAiClient;

namespace
{

std::string makeSyntheticTestJpeg(int candidate_count)
{
  cv::Mat img(240, 320, CV_8UC3, cv::Scalar(185, 188, 192));
  if (candidate_count >= 1) {
    cv::circle(img, cv::Point(175, 130), 22, cv::Scalar(40, 70, 215), -1);
    cv::putText(img, "CAN", cv::Point(155, 135), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
  }
  if (candidate_count >= 2) {
    cv::circle(img, cv::Point(125, 138), 22, cv::Scalar(40, 70, 215), -1);
    cv::putText(img, "CAN2", cv::Point(102, 143), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
  }
  std::vector<uint8_t> buf;
  cv::imencode(".jpg", img, buf, {cv::IMWRITE_JPEG_QUALITY, 85});
  return std::string(buf.begin(), buf.end());
}

std::string readBinaryFile(const std::string & path)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Cannot open image file: " + path);
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

trajectory_msgs::msg::JointTrajectory toRosJointTrajectory(
  const std::vector<std::array<double, 4>> & wps, double dt_s)
{
  trajectory_msgs::msg::JointTrajectory jt;
  jt.joint_names = {"joint1", "joint2", "joint3", "joint4"};
  const size_t n = wps.size();
  for (size_t i = 0; i < n; ++i) {
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.assign(wps[i].begin(), wps[i].end());
    pt.velocities.assign(4, 0.0);
    if (i > 0 && i + 1 < n) {
      for (size_t j = 0; j < 4; ++j) {
        pt.velocities[j] = (wps[i + 1][j] - wps[i - 1][j]) / (2.0 * dt_s);
      }
    }
    pt.time_from_start = rclcpp::Duration::from_seconds(static_cast<double>(i + 1) * dt_s);
    jt.points.push_back(pt);
  }
  return jt;
}

int runSelfTest(const CuRoboRagDb & db)
{
  std::cout << "==================== C++ CuRoboRagDb Self-Test ====================\n";
  std::cout << " DB path   : " << db.dbPath() << "\n";
  std::cout << " Records   : " << db.totalRecords() << " (URDF HEAD=" << db.urdfGitHead() << ")\n";

  auto check = [](bool cond, const std::string & msg) {
      if (!cond) {
        throw std::runtime_error("SELF-TEST FAILED: " + msg);
      }
    };

  // [1] Wrist D435 3D <-> optical pixel round-trip at calibrated `pose_look`
  const std::array<double, 3> p_true{0.218, -0.031, 0.026};
  const auto uvd = FactrioKinematics::base3dToWristNormalizedUvd(
    p_true, 640.0, 480.0, 457.6, 457.6, 320.0, 240.0, FactrioKinematics::kPoseLookRad);
  check(uvd[2] > 0.15 && uvd[0] > 0.0 && uvd[0] < 1.0 && uvd[1] > 0.0 && uvd[1] < 1.0, "pose_look FoV");
  const auto p_rec = FactrioKinematics::wristPixelDepthToBase3d(
    uvd[0] * 640.0, uvd[1] * 480.0, uvd[2], 457.6, 457.6, 320.0, 240.0, FactrioKinematics::kPoseLookRad);
  const double tf_err_mm = std::hypot(
    std::hypot(p_rec[0] - p_true[0], p_rec[1] - p_true[1]), p_rec[2] - p_true[2]) * 1000.0;
  check(tf_err_mm < 1e-4, "Wrist-D435 3D projection round-trip error");
  std::cout << " [PASS 1] Wrist-D435 URDF 3D <-> UVD round-trip: u=" << std::fixed << std::setprecision(4)
            << uvd[0] << ", v=" << uvd[1] << ", d=" << uvd[2] << " m (err " << tf_err_mm << " mm)\n";

  // [2] Sub-millisecond SQLite 3D retrieval + 20Hz smooth-arc sub-grid morphing + ActionAdapter check
  const auto t0 = std::chrono::steady_clock::now();
  const auto recs = db.retrieveByXyz(p_true, "can", 1, 3, true);
  const auto plan = db.planSmoothArcFromRag(p_true, true);
  const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  check(!recs.empty() && plan.success, "planSmoothArcFromRag must succeed at (0.218,-0.031,0.026)");
  check(plan.fk_error_mm < 0.05, "Interpolated FK error must be < 0.05 mm");
  std::cout << " [PASS 2] 20Hz Smooth-Arc Plan: record=" << plan.selected_record_id
            << " | latency=" << std::setprecision(2) << dt_ms << " ms"
            << " | sag_lift=+" << plan.hw_sag_lift_z_mm << " mm"
            << " | fk_err=" << std::setprecision(4) << plan.fk_error_mm << " mm"
            << " | app=" << plan.approach_waypoints_rad.size() << " pts, lift="
            << plan.lift_waypoints_rad.size() << " pts\n";

  // [3] Wrist UVD query
  const auto uvd_recs = db.retrieveByWristUvd(uvd[0], uvd[1], uvd[2], 1, 2);
  check(!uvd_recs.empty() && uvd_recs[0].decision_action == "EXECUTE_ARC", "Wrist UVD query");
  std::cout << " [PASS 3] Wrist UVD SQLite Query: top=" << uvd_recs[0].record_id << "\n";

  // [4] Ambiguous (>=2) & Absent (0) -> HOLD + motion_blocked
  const nlohmann::json raw_hold = {
    {"observation", "two cans visible"},
    {"reasoning", "ambiguous -> HOLD"},
    {"decision", "HOLD"},
    {"hold_reason", "ambiguous_multiple_candidates"},
    {"candidate_count", 2},
    {"target_class", "can"},
    {"selected_record_id", "none"},
    {"target_base_xyz_m", {0.0, 0.0, 0.0}},
    {"q_grasp_cmd_rad", {0.0169, -0.9173, 0.5952, 0.9403}},
    {"base_turn_deg", 0.0},
    {"base_forward_m", 0.0},
    {"gripper_action", "none"},
    {"status_gate", -1.0}
  };
  const auto ev_hold = db.evaluateRawOpenAiJson(raw_hold.dump(), true);
  check(ev_hold.accepted && ev_hold.hold_requested && ev_hold.motion_blocked, "Ambiguous HOLD gate");
  const auto abs_recs = db.retrieveByXyz({0.0, 0.0, 0.0}, "paper_pack", 0, 2, false);
  check(!abs_recs.empty() && abs_recs[0].decision_action == "HOLD", "Absent HOLD gate");
  std::cout << " [PASS 4] Ambiguous/Absent Safety Gate: HOLD + motion_blocked=true\n";

  // [5] Far target -> APPROACH_BASE
  const auto far_recs = db.retrieveByXyz({0.360, -0.080, 0.050}, "pet_bottle", 1, 2, false);
  check(!far_recs.empty() && far_recs[0].decision_action == "APPROACH_BASE", "Far APPROACH_BASE");
  std::cout << " [PASS 5] Out-of-reach Target (0.36m, -0.08m): decision=" << far_recs[0].decision_action
            << " (turn=" << far_recs[0].base_turn_deg << " deg, fwd=" << far_recs[0].base_forward_m << " m)\n";

  // [6] Hallucinated out-of-limits OpenAI raw JSON -> deterministically REJECTED
  const nlohmann::json raw_bad = {
    {"observation", "one can"},
    {"reasoning", "hallucinated joint2"},
    {"decision", "EXECUTE_ARC"},
    {"hold_reason", "none"},
    {"candidate_count", 1},
    {"target_class", "can"},
    {"selected_record_id", plan.selected_record_id},
    {"target_base_xyz_m", {0.220, 0.0, 0.025}},
    {"q_grasp_cmd_rad", {0.0, -2.45, 1.85, 0.5}},
    {"base_turn_deg", 0.0},
    {"base_forward_m", 0.0},
    {"gripper_action", "grasp_close_then_lift"},
    {"status_gate", 0.0}
  };
  const auto ev_bad = db.evaluateRawOpenAiJson(raw_bad.dump(), true);
  check(!ev_bad.accepted && ev_bad.motion_blocked, "Out-of-limits raw JSON must be rejected");
  std::cout << " [PASS 6] Out-of-limits Raw Output Rejected: \"" << ev_bad.reject_reason << "\"\n";

  // [7] Crushed-flat low item (`z=0.005 m` = 15mm above floor) Sport 20Hz pick
  const auto crushed_plan = db.planSmoothArcFromRag({0.215, 0.020, 0.005}, true);
  check(crushed_plan.success && crushed_plan.fk_error_mm < 1.0, "Crushed-flat low pick plan");
  std::cout << " [PASS 7] Crushed-Flat Low Pick (z=5mm): record=" << crushed_plan.selected_record_id
            << " | fk_err=" << crushed_plan.fk_error_mm << " mm | app="
            << crushed_plan.approach_waypoints_rad.size() << " pts\n";

  // [8] Graceful Over-Lip Sorting-Bin Place (from Pi-Cam unobstructed `standby_q`) & Floor Place (`q_carry`)
  const std::array<double, 4> q_standby{0.0, -1.95, 1.45, 0.55};
  const std::array<double, 4> q_carry{0.0, -0.42, 0.56, 0.36};
  const auto bin_pl = db.planSmoothPlaceFromRag(q_standby, {0.235, -0.020, 0.036}, true, true);
  const auto flr_pl = db.planSmoothPlaceFromRag(q_carry, {0.220, +0.030, 0.024}, false, true);
  check(bin_pl.success && bin_pl.fk_error_mm < 1.0, "Over-lip sorting-bin place plan from standby_q");
  check(flr_pl.success && flr_pl.fk_error_mm < 1.0, "Gentle floor place plan");
  std::cout << " [PASS 8] Sport 20Hz Graceful Place (standby->bin): bin_rec=" << bin_pl.selected_record_id
            << " (desc=" << bin_pl.approach_waypoints_rad.size() << " pts, ret="
            << bin_pl.lift_waypoints_rad.size() << " pts, fk_err=" << bin_pl.fk_error_mm << " mm)"
            << " | floor_rec=" << flr_pl.selected_record_id << "\n";

  // [9] Upright Standing PET Bottle Close-Dock Shallow Horizontal Deep-Wrap (`x=0.190 m, z=0.068 m`, pitch <= 34 deg!)
  const auto up_pet = db.planSmoothArcFromRag({0.190, 0.010, 0.068}, true);
  check(up_pet.success && up_pet.fk_error_mm < 1.0 && up_pet.pitch_deg <= 34.0, "Upright PET shallow horizontal wrap");
  std::cout << " [PASS 9] Upright PET Close Deep-Wrap (x=190mm, z=68mm): record=" << up_pet.selected_record_id
            << " | shallow_pitch=" << std::setprecision(1) << up_pet.pitch_deg << " deg"
            << " | fk_err=" << std::setprecision(4) << up_pet.fk_error_mm << " mm\n";

  // [10] Omnidirectional 360-deg Side (+94 deg) & Rear (+158 deg) Pick/Place + Waffle Pi Chassis Keep-Out Guard!
  const std::array<double, 4> q_side_scan{1.64, -0.917, 0.595, 0.940};
  const auto side_pick = db.planSmoothArcFromRag({-0.100, 0.260, 0.020}, true, "", q_side_scan);
  check(side_pick.success && side_pick.fk_error_mm < 1.0 && side_pick.q_grasp_rad[0] > 1.40,
    "Side +94 deg pick: " + side_pick.reject_reason + " fk_err=" + std::to_string(side_pick.fk_error_mm));
  const auto rear_pick = db.planSmoothArcFromRag({-0.320, 0.100, 0.020}, true);
  check(rear_pick.success && rear_pick.fk_error_mm < 1.0 && rear_pick.q_grasp_rad[0] > 2.55,
    "Rear +158 deg pick: " + rear_pick.reject_reason + " fk_err=" + std::to_string(rear_pick.fk_error_mm));
  const auto side_place = db.planSmoothPlaceFromRag(side_pick.lift_waypoints_rad.back(), {-0.095, -0.265, 0.024}, false, true);
  check(side_place.success && side_place.fk_error_mm < 1.0 && side_place.q_grasp_rad[0] < -1.40,
    "Side -93 deg place: " + side_place.reject_reason + " fk_err=" + std::to_string(side_place.fk_error_mm));
  const auto chassis_hit = db.planSmoothArcFromRag({-0.060, 0.040, 0.040}, true);
  check(!chassis_hit.success, "Waffle Pi chassis keep-out failed to reject interior point");
  std::cout << " [PASS 10] 360-deg Omnidirectional Pick/Place + Chassis Keep-Out: side_q1="
            << std::setprecision(2) << (side_pick.q_grasp_rad[0] * 180.0 / 3.14159265) << " deg"
            << " | rear_q1=" << (rear_pick.q_grasp_rad[0] * 180.0 / 3.14159265) << " deg"
            << " | place_q1=" << (side_place.q_grasp_rad[0] * 180.0 / 3.14159265) << " deg\n";

  // [11] Wall-Constrained Steep Top-Down 20Hz Pick (`wall_back` & `wall_left` clearing 68 mm maze wall!)
  const auto wall_back = db.planSmoothArcFromRag({0.195, 0.000, 0.020}, true, "", std::nullopt, "back");
  check(wall_back.success && wall_back.fk_error_mm < 1.0 && wall_back.pitch_deg >= 50.0,
    "Wall-back steep pick failed: " + wall_back.reject_reason);
  const auto wall_left = db.planSmoothArcFromRag({-0.035, 0.245, 0.020}, true, "", q_side_scan, "left");
  check(wall_left.success && wall_left.fk_error_mm < 1.0,
    "Wall-left side pick failed: " + wall_left.reject_reason);
  std::cout << " [PASS 11] Wall-Constrained 20Hz Steep Pick: back_rec=" << wall_back.selected_record_id
            << " (pitch=" << std::setprecision(1) << wall_back.pitch_deg << " deg)"
            << " | side_left_rec=" << wall_left.selected_record_id << "\n";

  // [12] Beyond-reach lying can (`{0.249, -0.158, 0.019}`, `r_j1 = 0.365 m`, real run 20261210-084716 any-pitch fallback
  // `grid_arc_0198` with `fk_err = 47.1 mm`) must be rejected so `ik_first_` drives the base closer!
  const auto far_can = db.planSmoothArcFromRag({0.249, -0.158, 0.019}, true, "", std::nullopt, "", 0.0, 0.45);
  check(!far_can.success && far_can.fk_error_mm > 12.0,
    "Unreachable r_j1=0.365 m pick must be rejected on fk_error_mm > 12 mm (got " + far_can.reject_reason + ")");
  std::cout << " [PASS 12] Out-of-IK-reach RAG fallback rejected: \"" << far_can.reject_reason << "\"\n";

  // [13] South-bin (`bin_pocket_31`) diagonal over-side-wall drop (`{0.236, +0.052, 0.130}`, `r_j1 = 0.320 m`, `pz = 0.130 m`):
  // must solve exact IK (`fk_err < 1.0 mm`) with `wrist_j4` well above the 160 mm North side wall (`z_floor = -0.010 m`).
  const std::array<double, 4> q_high_carry{0.0, -0.90, 0.25, 0.35};
  const auto diag_bin = db.planSmoothPlaceFromRag(q_high_carry, {0.236, 0.052, 0.130}, true, true, -0.0063);
  check(diag_bin.success && diag_bin.fk_error_mm < 1.0,
    "Diagonal over-wall South bin place failed: " + diag_bin.reject_reason);
  const double phys_wrist_above_floor_mm =
    (0.130 + 0.126 * std::sin(diag_bin.pitch_deg * M_PI / 180.0) - (-0.010)) * 1000.0;
  check(phys_wrist_above_floor_mm >= 195.0,
    "Diagonal bin wrist_j4 height above floor too low (" + std::to_string(phys_wrist_above_floor_mm) + " mm < 195 mm)");
  // Verify intermediate descent waypoints while crossing the 160 mm North side wall (`r_j1 in [0.19, 0.29] m`)
  double min_wall_cross_ee_mm = 1e9;
  for (const auto & wp : diag_bin.approach_waypoints_rad) {
    const auto fk = FactrioKinematics::armForwardKinematics(wp);
    const double r_j1 = std::hypot(fk[0] - (-0.080), fk[1]);
    if (r_j1 >= 0.19 && r_j1 <= 0.285) {
      min_wall_cross_ee_mm = std::min(min_wall_cross_ee_mm, (fk[2] - (-0.010)) * 1000.0);
    }
  }
  check(min_wall_cross_ee_mm >= 165.0,
    "Diagonal bin descent TCP dipped below 165 mm while crossing side wall (" + std::to_string(min_wall_cross_ee_mm) + " mm)");
  // Verify loaded descent velocity <= 1.80 rad/s at 20 Hz (`dt_s = 0.05 s`) and ActionAdapter acceptance from `kCarryPose`
  const auto diag_vel_chk = db.validateTrajectoryAtDt(
    q_high_carry, diag_bin.approach_waypoints_rad, diag_bin.gripper_closed_m, diag_bin.dt_s, 1.80);
  check(diag_vel_chk.accepted,
    "Diagonal bin loaded descent exceeded 1.80 rad/s or ActionAdapter limit: " + diag_vel_chk.reject_reason);
  const auto headon_bin = db.planSmoothPlaceFromRag(q_high_carry, {0.235, 0.000, 0.080}, true, true, -0.0063);
  check(headon_bin.success && headon_bin.fk_error_mm < 1.0,
    "Head-on elevated bin place failed: " + headon_bin.reject_reason);
  std::cout << " [PASS 13] Over-Wall South Bin Place: rec=" << diag_bin.selected_record_id
            << " (pitch=" << std::setprecision(1) << diag_bin.pitch_deg << " deg, fk_err="
            << std::setprecision(3) << diag_bin.fk_error_mm << " mm, wrist_above_floor="
            << std::setprecision(1) << phys_wrist_above_floor_mm << " mm > 160 mm wall)\n";
  std::cout << "==================== ALL 13 C++ SELF-TESTS PASSED =================\n";
  return 0;
}

int runLiveOpenAiTest(
  const CuRoboRagDb & db,
  const std::string & instruction,
  const std::array<double, 3> & xyz,
  int candidates,
  const std::string & target_class,
  const std::string & image_path)
{
  const char * key = std::getenv("OPENAI_API_KEY");
  const char * model_env = std::getenv("OPENAI_VLM_MODEL");
  const std::string model = (model_env && *model_env) ? model_env : "gpt-4.1-mini";
  if (!key || std::string(key).empty()) {
    throw std::runtime_error("OPENAI_API_KEY not set in environment. Run via `scripts/rag_test.sh --live-openai ...`");
  }

  OpenAiClient client(key, model, 30);
  const auto rag_recs = db.retrieveByXyz(xyz, target_class, candidates, 3, true);
  const std::optional<std::array<double, 3>> opt_xyz =
    (candidates == 1) ? std::optional<std::array<double, 3>>(xyz) : std::nullopt;
  const std::string user_prompt = CuRoboRagDb::buildOpenAiUserPrompt(
    instruction, rag_recs, opt_xyz, candidates, target_class, true);
  const std::string jpeg = image_path.empty() ? makeSyntheticTestJpeg(candidates) : readBinaryFile(image_path);

  std::cout << "==================== C++ Live OpenAI + RAG Test ====================\n";
  std::cout << " Model       : " << model << "\n";
  std::cout << " Instruction : " << instruction << " (candidates=" << candidates << ")\n";
  std::cout << "\n--- Injected User Prompt ---\n" << user_prompt << "\n";

  const auto res = client.chat_with_image(
    db.buildOpenAiSystemPrompt(), user_prompt, jpeg, CuRoboRagDb::openAiStructuredSchema());
  std::cout << "--- Raw OpenAI Response (" << std::fixed << std::setprecision(3) << res.timing.total_s << " s) ---\n";
  std::cout << nlohmann::json::parse(res.content).dump(2) << "\n";

  const auto ev = db.evaluateRawOpenAiJson(res.content, true);
  std::cout << "\n--- C++ ActionAdapter + RAG Evaluation ---\n";
  std::cout << " accepted       : " << (ev.accepted ? "true" : "false") << "\n";
  std::cout << " motion_blocked : " << (ev.motion_blocked ? "true" : "false") << "\n";
  std::cout << " decision       : " << ev.decision << "\n";
  if (ev.hold_requested) {
    std::cout << " hold_reason    : " << ev.hold_reason << "\n";
  } else if (!ev.accepted) {
    std::cout << " reject_reason  : " << ev.reject_reason << "\n";
  } else if (ev.decision == "EXECUTE_ARC") {
    std::cout << " record_id      : " << ev.selected_record_id << "\n";
    std::cout << " hw_sag_lift    : +" << std::setprecision(2) << ev.arc_plan.hw_sag_lift_z_mm << " mm\n";
    std::cout << " fk_error       : " << std::setprecision(4) << ev.arc_plan.fk_error_mm << " mm\n";
    std::cout << " 20Hz waypoints : approach=" << ev.arc_plan.approach_waypoints_rad.size()
              << ", lift=" << ev.arc_plan.lift_waypoints_rad.size() << "\n";
  } else if (ev.decision == "APPROACH_BASE") {
    std::cout << " base_cmd       : turn=" << ev.base_turn_deg << " deg, forward=" << ev.base_forward_m << " m\n";
  }
  return ev.accepted ? 0 : 1;
}

int runRosOnceTest(
  int argc, char ** argv,
  const CuRoboRagDb & db,
  const std::string & instruction,
  const std::optional<std::array<double, 3>> & manual_xyz,
  bool execute_arm,
  bool use_geom,
  double grip_max_mm)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("curobo_rag_test_node");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);

  std::mutex mtx;
  factrio_interfaces::msg::RgbdFrame::ConstSharedPtr frame_msg;
  std::array<double, 4> arm_q = FactrioKinematics::kPoseLookRad;
  unsigned arm_mask = 0;
  double gripper_pos = 0.0192;

  const std::array<std::string, 4> jnames{"joint1", "joint2", "joint3", "joint4"};
  auto js_sub = node->create_subscription<sensor_msgs::msg::JointState>(
    "/joint_states", rclcpp::SensorDataQoS(),
    [&](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lk(mtx);
      for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
        for (size_t j = 0; j < 4; ++j) {
          if (msg->name[i] == jnames[j]) {
            arm_q[j] = msg->position[i];
            arm_mask |= (1u << j);
          }
        }
        if (msg->name[i] == "gripper_left_joint") {
          gripper_pos = msg->position[i];
        }
      }
    });

  auto rgbd_sub = node->create_subscription<factrio_interfaces::msg::RgbdFrame>(
    "/rgbd/frame", rclcpp::QoS(1).best_effort(),
    [&](factrio_interfaces::msg::RgbdFrame::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lk(mtx);
      frame_msg = msg;
    });

  auto arm_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>(
    "/arm_controller/joint_trajectory", 10);
  auto grip_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>(
    "/gripper_controller/joint_trajectory", 10);

  std::array<double, 3> target_xyz{};
  if (manual_xyz) {
    // Wait up to 1.5s for /joint_states if robot is live
    const auto deadline = std::chrono::steady_clock::now() + 1500ms;
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      exec.spin_some();
      {
        std::lock_guard<std::mutex> lk(mtx);
        if (arm_mask == 0xF) {break;}
      }
      std::this_thread::sleep_for(20ms);
    }
    target_xyz = *manual_xyz;
  } else {
    RCLCPP_INFO(node->get_logger(), "Waiting up to 10 s for /rgbd/frame + /joint_states...");
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      exec.spin_some();
      {
        std::lock_guard<std::mutex> lk(mtx);
        if (frame_msg) {break;}
      }
      std::this_thread::sleep_for(25ms);
    }
    factrio_interfaces::msg::RgbdFrame::ConstSharedPtr f;
    std::array<double, 4> q_snap{};
    {
      std::lock_guard<std::mutex> lk(mtx);
      f = frame_msg;
      q_snap = arm_q;
    }
    if (!f) {
      rclcpp::shutdown();
      throw std::runtime_error(
        "No /rgbd/frame received within 10 s. rgbd_relay_node runs ON THE ROBOT inside the bringup (`sbr` / factrio_bringup robot.launch.py rgbd_relay:=true); do not run it on the PC "
        "(raw images over Wi-Fi starve DDS discovery). Check ROS_DOMAIN_ID matches the bringup, or pass --xyz x y z");
    }

    const char * key = std::getenv("OPENAI_API_KEY");
    const char * model_env = std::getenv("OPENAI_VLM_MODEL");
    const std::string model = (model_env && *model_env) ? model_env : "gpt-4.1-mini";
    if (!key || std::string(key).empty()) {
      rclcpp::shutdown();
      throw std::runtime_error("OPENAI_API_KEY not set for live /rgbd/frame VLM localization.");
    }

    // Step A: Ask OpenAI for pixel `(target_u, target_v)` or HOLD (ambiguous/absent)
    const nlohmann::json loc_schema = {
      {"type", "object"},
      {"properties", {
        {"observation", {{"type", "string"}}},
        {"candidate_count", {{"type", "integer"}}},
        {"decision", {{"type", "string"}, {"enum", {"LOCATED", "HOLD"}}}},
        {"target_u", {{"type", "number"}}},
        {"target_v", {{"type", "number"}}}
      }},
      {"required", {"observation", "candidate_count", "decision", "target_u", "target_v"}},
      {"additionalProperties", false}
    };
    OpenAiClient client(key, model, 30);
    const std::string jpeg(f->color.data.begin(), f->color.data.end());
    const auto loc_res = client.chat_with_image(
      "Locate the single object matching the instruction in normalized [0..1] image coordinates. "
      "If 0 matching items or >=2 ambiguous/entangled items exist, return decision=\"HOLD\" and target_u=-1, target_v=-1.",
      "Instruction: " + instruction, jpeg, loc_schema);
    const auto loc = nlohmann::json::parse(loc_res.content);
    RCLCPP_INFO(node->get_logger(), "[VLM LOCATE] %s", loc.dump().c_str());
    if (loc.at("decision") == "HOLD" || loc.at("candidate_count").get<int>() != 1) {
      RCLCPP_WARN(node->get_logger(), "[HOLD] Ambiguous or absent target -> blocking motion.");
      rclcpp::shutdown();
      return 0;
    }

    cv::Mat depth = cv::imdecode(
      cv::Mat(1, static_cast<int>(f->depth.data.size()), CV_8UC1,
      const_cast<uint8_t *>(f->depth.data.data())), cv::IMREAD_UNCHANGED);
    if (use_geom) {
      // [EXPERIMENTAL --geom] shape-agnostic blob geometry instead of the single-pixel upright-can guess.
      factrio_policy::GraspGeomParams gp;
      gp.grip_max_width_m = grip_max_mm / 1000.0;
      const auto g = factrio_policy::estimateGraspGeometry(
        depth, loc.at("target_u").get<double>(), loc.at("target_v").get<double>(),
        f->camera_info.k[0], f->camera_info.k[4], f->camera_info.k[2], f->camera_info.k[5], q_snap, gp);
      RCLCPP_INFO(node->get_logger(), "[GEOM] seed_px=(%d,%d) | %s", g.seed_u, g.seed_v, g.summary().c_str());
      try {
        // Debug overlay: blob mask (green), VLM pixel (red), seed (blue).
        cv::Mat img = cv::imdecode(
          cv::Mat(1, static_cast<int>(f->color.data.size()), CV_8UC1,
          const_cast<uint8_t *>(f->color.data.data())), cv::IMREAD_COLOR);
        if (!img.empty() && img.size() == g.mask.size()) {
          img.setTo(cv::Scalar(0, 255, 0), g.mask);
          cv::circle(img, cv::Point(
              static_cast<int>(loc.at("target_u").get<double>() * img.cols),
              static_cast<int>(loc.at("target_v").get<double>() * img.rows)), 4, cv::Scalar(0, 0, 255), -1);
          if (g.seed_u >= 0) {cv::circle(img, cv::Point(g.seed_u, g.seed_v), 3, cv::Scalar(255, 0, 0), -1);}
          std::filesystem::create_directories("logs/geom");
          char stamp[32];
          const std::time_t t = std::time(nullptr);
          std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&t));
          const std::string path = std::string("logs/geom/geom_") + stamp + ".jpg";
          cv::imwrite(path, img);
          RCLCPP_INFO(node->get_logger(), "[GEOM] debug image: %s", path.c_str());
        }
      } catch (const std::exception & e) {
        RCLCPP_WARN(node->get_logger(), "[GEOM] debug image skipped: %s", e.what());
      }
      if (!g.ok) {
        RCLCPP_WARN(node->get_logger(), "[GEOM HOLD] %s -> blocking motion.", g.hold_reason.c_str());
        rclcpp::shutdown();
        return 0;
      }
      target_xyz = g.target_xyz_m;
    } else {
    const int u_px = std::clamp(static_cast<int>(loc.at("target_u").get<double>() * depth.cols), 0, depth.cols - 1);
    const int v_px = std::clamp(static_cast<int>(loc.at("target_v").get<double>() * depth.rows), 0, depth.rows - 1);
    std::vector<uint16_t> dvals;
    for (int y = std::max(0, v_px - 5); y <= std::min(depth.rows - 1, v_px + 5); ++y) {
      for (int x = std::max(0, u_px - 5); x <= std::min(depth.cols - 1, u_px + 5); ++x) {
        const uint16_t d = depth.at<uint16_t>(y, x);
        if (d > 0) {dvals.push_back(d);}
      }
    }
    if (dvals.size() < 5) {
      rclcpp::shutdown();
      throw std::runtime_error("No valid depth at VLM pixel (" + std::to_string(u_px) + "," + std::to_string(v_px) + ")");
    }
    std::nth_element(dvals.begin(), dvals.begin() + dvals.size() / 2, dvals.end());
    const double d_m = dvals[dvals.size() / 2] / 1000.0;
    const auto p_surf = FactrioKinematics::wristPixelDepthToBase3d(
      u_px, v_px, d_m, f->camera_info.k[0], f->camera_info.k[4], f->camera_info.k[2], f->camera_info.k[5], q_snap);
    const double r_xy = std::max(1e-4, std::hypot(p_surf[0], p_surf[1]));
    target_xyz = {
      p_surf[0] + 0.024 * (p_surf[0] / r_xy),
      p_surf[1] + 0.024 * (p_surf[1] / r_xy),
      std::clamp(p_surf[2], 0.012, 0.075)};
    }
  }

  const auto plan = db.planSmoothArcFromRag(target_xyz, true);
  if (!plan.success) {
    RCLCPP_ERROR(node->get_logger(), "[RAG PLAN REJECTED] %s", plan.reject_reason.c_str());
    rclcpp::shutdown();
    return 1;
  }

  const double app_dur = static_cast<double>(plan.approach_waypoints_rad.size()) * plan.dt_s;
  const double lift_dur = static_cast<double>(plan.lift_waypoints_rad.size()) * plan.dt_s;
  RCLCPP_INFO(
    node->get_logger(),
    "[RAG PLAN ACCEPTED] record=%s | target=(%.3f, %+.3f, %.3f) m | pitch=%.1f deg | "
    "hw_sag_lift=+%.1f mm | fk_err=%.3f mm | approach=%zu pts (%.2f s) | lift=%zu pts (%.2f s)",
    plan.selected_record_id.c_str(), target_xyz[0], target_xyz[1], target_xyz[2],
    plan.pitch_deg, plan.hw_sag_lift_z_mm, plan.fk_error_mm,
    plan.approach_waypoints_rad.size(), app_dur, plan.lift_waypoints_rad.size(), lift_dur);

  if (!execute_arm) {
    RCLCPP_INFO(node->get_logger(), "[DRY-RUN] Skipping motor execution (pass --execute-arm to move the arm).");
    rclcpp::shutdown();
    return 0;
  }

  // Wait briefly for controller subscribers to connect
  std::this_thread::sleep_for(400ms);
  auto publish_gripper = [&](double pos_m, double dur_s) {
      trajectory_msgs::msg::JointTrajectory gt;
      gt.joint_names = {"gripper_left_joint"};
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions = {pos_m};
      pt.time_from_start = rclcpp::Duration::from_seconds(dur_s);
      gt.points.push_back(pt);
      grip_pub->publish(gt);
      std::this_thread::sleep_for(std::chrono::duration<double>(dur_s + 0.25));
    };

  RCLCPP_INFO(node->get_logger(), "[EXECUTE 1/4] Opening gripper (%.4f m)...", plan.gripper_open_m);
  publish_gripper(plan.gripper_open_m, 1.5);

  RCLCPP_INFO(node->get_logger(), "[EXECUTE 2/4] Publishing 20Hz joint3-leading dome-arc approach (%.2f s)...", app_dur);
  arm_pub->publish(toRosJointTrajectory(plan.approach_waypoints_rad, plan.dt_s));
  const auto t_app_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(app_dur + 0.40);
  while (rclcpp::ok() && std::chrono::steady_clock::now() < t_app_end) {
    exec.spin_some();
    std::this_thread::sleep_for(25ms);
  }

  RCLCPP_INFO(node->get_logger(), "[EXECUTE 3/4] Closing gripper (%.4f m)...", plan.gripper_closed_m);
  publish_gripper(plan.gripper_closed_m, 1.8);
  exec.spin_some();

  RCLCPP_INFO(node->get_logger(), "[EXECUTE 4/4] Publishing 20Hz smooth lift arc (%.2f s)...", lift_dur);
  arm_pub->publish(toRosJointTrajectory(plan.lift_waypoints_rad, plan.dt_s));
  const auto t_lift_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(lift_dur + 0.30);
  while (rclcpp::ok() && std::chrono::steady_clock::now() < t_lift_end) {
    exec.spin_some();
    std::this_thread::sleep_for(25ms);
  }

  double final_grip = 0.0;
  {
    std::lock_guard<std::mutex> lk(mtx);
    final_grip = gripper_pos;
  }
  RCLCPP_INFO(
    node->get_logger(), "[DONE] Final gripper_left_joint=%.4f m (holding=%s)",
    final_grip, (final_grip > plan.holding_threshold_m) ? "YES" : "no");
  rclcpp::shutdown();
  return 0;
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string db_path;
  std::string instruction = "캔 집어";
  std::string target_class = "can";
  std::string image_path;
  int candidates = 1;
  bool self_test = false;
  bool live_openai = false;
  bool ros_once = false;
  bool execute_arm = false;
  bool use_geom = false;
  double grip_max_mm = 70.0;
  std::optional<std::array<double, 3>> manual_xyz;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--self-test") {
      self_test = true;
    } else if (a == "--live-openai") {
      live_openai = true;
    } else if (a == "--ros-once") {
      ros_once = true;
    } else if (a == "--execute-arm") {
      execute_arm = true;
    } else if (a == "--geom") {
      use_geom = true;
    } else if (a == "--grip-max-mm" && i + 1 < argc) {
      grip_max_mm = std::stod(argv[++i]);
    } else if (a == "--db" && i + 1 < argc) {
      db_path = argv[++i];
    } else if (a == "--instruction" && i + 1 < argc) {
      instruction = argv[++i];
    } else if (a == "--target-class" && i + 1 < argc) {
      target_class = argv[++i];
    } else if (a == "--image" && i + 1 < argc) {
      image_path = argv[++i];
    } else if (a == "--candidates" && i + 1 < argc) {
      candidates = std::stoi(argv[++i]);
    } else if (a == "--xyz" && i + 3 < argc) {
      manual_xyz = std::array<double, 3>{
        std::stod(argv[i + 1]), std::stod(argv[i + 2]), std::stod(argv[i + 3])};
      i += 3;
    }
  }

  try {
    CuRoboRagDb db(db_path);
    if (ros_once) {
      return runRosOnceTest(argc, argv, db, instruction, manual_xyz, execute_arm, use_geom, grip_max_mm);
    }
    if (live_openai) {
      const std::array<double, 3> xyz = manual_xyz.value_or(std::array<double, 3>{0.220, -0.025, 0.028});
      return runLiveOpenAiTest(db, instruction, xyz, candidates, target_class, image_path);
    }
    if (self_test || !manual_xyz) {
      return runSelfTest(db);
    }
    // Offline manual `--xyz` query preview
    const auto plan = db.planSmoothArcFromRag(*manual_xyz, true);
    if (!plan.success) {
      std::cerr << "[REJECTED] " << plan.reject_reason << "\n";
      return 1;
    }
    std::cout << "[ACCEPTED] record=" << plan.selected_record_id
              << " | pitch=" << plan.pitch_deg << " deg"
              << " | sag_lift=+" << plan.hw_sag_lift_z_mm << " mm"
              << " | fk_err=" << plan.fk_error_mm << " mm"
              << " | q_grasp=[" << plan.q_grasp_rad[0] << ", " << plan.q_grasp_rad[1]
              << ", " << plan.q_grasp_rad[2] << ", " << plan.q_grasp_rad[3] << "]"
              << " | approach=" << plan.approach_waypoints_rad.size() << " pts @ 20Hz\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "[ERROR] " << e.what() << "\n";
    return 1;
  }
}
