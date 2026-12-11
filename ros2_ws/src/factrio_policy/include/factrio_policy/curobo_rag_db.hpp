#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "factrio_policy/action_adapter.hpp"

struct sqlite3;

namespace factrio_policy
{

struct WristCameraPose
{
  double x_m{0.0};
  double y_m{0.0};
  double z_m{0.0};
  double q1_rad{0.0};
  double pitch_rad{0.0};  // Downward pitch from horizontal (+ = looking down)
};

// Exact analytical kinematics for the latest Factrio URDF (`1d92075` / `612865b`):
//   - 4-DOF OpenMANIPULATOR-X on Waffle Pi (`base_link` frame)
//   - Eye-in-Hand RealSense D435 `camera_color_optical_frame` on `link5 -> wrist_bracket` (+30 deg)
//   - 2026-12-03 calibrated servo (`k_sag`) + structural (`0.0222 m/Nm`) Z sag lift
class FactrioKinematics
{
public:
  static constexpr std::array<double, 4> kPoseLookRad{0.0169, -0.9173, 0.5952, 0.9403};
  static constexpr std::array<double, 4> kPoseStandbyRad{0.0, -1.95, 1.45, 0.55};
  static constexpr std::array<double, 4> kKSagRadPerNm{0.0, 0.0280, 0.0478, 0.0330};
  static constexpr double kStructuralSagZPerNm = 0.0222;
  static constexpr double kFloorZBaseM = -0.010;

  static std::array<double, 3> armForwardKinematics(
    const std::array<double, 4> & q, double * pitch_rad_out = nullptr);

  static std::optional<std::array<double, 4>> armInverseKinematics(
    const std::array<double, 3> & target_base_m,
    double pitch_rad,
    double min_margin_rad = 0.03);

  static double jointMarginRad(const std::array<double, 4> & q);

  static double computeHardwareSagLiftM(
    const std::array<double, 4> & q_nominal,
    double structural_sag_z_per_nm = kStructuralSagZPerNm);

  // `camera_color_optical_frame` pose in `base_link` for live arm joints `q`
  static WristCameraPose wristColorOpticalPose(const std::array<double, 4> & q);

  // Transforms an aligned-depth pixel `(u_px, v_px, depth_m)` from `camera_color_optical_frame`
  // into `base_link` `[x_m, y_m, z_m]`.
  static std::array<double, 3> wristPixelDepthToBase3d(
    double u_px, double v_px, double depth_m,
    double fx, double fy, double cx, double cy,
    const std::array<double, 4> & q_arm);

  // Projects a `base_link` 3D point `[x_m, y_m, z_m]` into `camera_color_optical_frame`
  // returning `{u_norm, v_norm, depth_m}` (`depth_m <= 0` if behind camera).
  static std::array<double, 3> base3dToWristNormalizedUvd(
    const std::array<double, 3> & p_base_m,
    double width, double height,
    double fx, double fy, double cx, double cy,
    const std::array<double, 4> & q_arm);
};

struct RagRecordSummary
{
  std::string record_id;
  std::string source;
  std::string scenario_type;
  std::string decision_action;  // "EXECUTE_ARC" | "APPROACH_BASE" | "HOLD"
  double status_gate{0.0};
  int candidate_count{1};
  std::string target_class;
  std::string orientation;
  std::array<double, 3> target_base_xyz_m{0.0, 0.0, 0.0};
  double pitch_deg{0.0};
  double hw_sag_lift_z_mm{0.0};
  double base_turn_deg{0.0};
  double base_forward_m{0.0};
  std::array<double, 4> q_grasp_rad{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> q_grasp_sag_comp_rad{0.0, 0.0, 0.0, 0.0};
  double rag_score{0.0};
  std::string match_type;
  std::string summary_ko;
  nlohmann::json full_json;
};

struct SmoothArcPlanResult
{
  bool success{false};
  std::string reject_reason;
  std::string selected_record_id;
  double pitch_deg{0.0};
  double hw_sag_lift_z_mm{0.0};
  double dt_s{0.05};
  double gripper_open_m{0.0192};
  double gripper_closed_m{-0.0084};
  double holding_threshold_m{-0.0063};
  std::array<double, 3> target_base_xyz_m{0.0, 0.0, 0.0};
  std::array<double, 3> planned_ee_fk_m{0.0, 0.0, 0.0};
  double fk_error_mm{0.0};
  std::array<double, 4> q_grasp_rad{0.0, 0.0, 0.0, 0.0};
  std::vector<std::array<double, 4>> approach_waypoints_rad;
  std::vector<std::array<double, 4>> lift_waypoints_rad;
};

struct RagEvaluationResult
{
  bool accepted{false};
  bool motion_blocked{true};
  bool hold_requested{false};
  std::string decision;       // "EXECUTE_ARC" | "APPROACH_BASE" | "HOLD" | "REJECTED"
  std::string hold_reason;
  std::string reject_reason;
  std::string selected_record_id;
  double base_turn_deg{0.0};
  double base_forward_m{0.0};
  SmoothArcPlanResult arc_plan;
};

class CuRoboRagDb
{
public:
  explicit CuRoboRagDb(const std::string & sqlite_path = "");
  ~CuRoboRagDb();

  CuRoboRagDb(const CuRoboRagDb &) = delete;
  CuRoboRagDb & operator=(const CuRoboRagDb &) = delete;

  static std::string resolveDefaultDbPath(const std::string & explicit_path = "");

  const std::string & dbPath() const {return db_path_;}
  std::string urdfGitHead() const {return urdf_git_head_;}
  int totalRecords() const {return total_records_;}
  const ActionAdapter & adapter() const {return adapter_;}

  // Re-validates a retimed trajectory (`exec_dt_s`) through `ActionAdapter` + explicit joint-velocity limit (`max_vel_rad_s`).
  AdapterResult validateTrajectoryAtDt(
    const std::array<double, 4> & start_q,
    const std::vector<std::array<double, 4>> & waypoints,
    double gripper_m,
    double exec_dt_s,
    double max_vel_rad_s) const;

  std::optional<RagRecordSummary> getRecord(const std::string & record_id) const;

  std::vector<RagRecordSummary> retrieveByXyz(
    const std::array<double, 3> & target_base_xyz_m,
    const std::string & target_class = "any",
    int candidate_count = 1,
    int top_k = 3,
    bool include_safety_rule = true) const;

  std::vector<RagRecordSummary> retrieveByWristUvd(
    double u_norm, double v_norm, double depth_m,
    int candidate_count = 1,
    int top_k = 3) const;

  std::vector<RagRecordSummary> retrieveHoldRules(int candidate_count, int top_k = 2) const;

  static std::string formatPromptContext(
    const std::vector<RagRecordSummary> & records,
    bool use_hw_sag_comp = true);

  // Plans & ActionAdapter-verifies a 20 Hz smooth `joint3`-leading 360-deg dome-arc pick for `target_base_xyz_m`
  // (`wall_side` = "" for open floor, or "back" / "left" / "right" for steep wall-clearing vertical entry!)
  SmoothArcPlanResult planSmoothArcFromRag(
    const std::array<double, 3> & target_base_xyz_m,
    bool use_hw_sag_comp = true,
    const std::string & preferred_record_id = "",
    const std::optional<std::array<double, 4>> & current_q_opt = std::nullopt,
    const std::string & wall_side = "",
    double min_grasp_pitch_deg = 0.0,   // > 0: lying items need a steep tool (pads straddle the body)
    double sag_scale = 1.0,             // x modelled hardware sag lift (lying items: the model overstates it)
    double active_holding_threshold_m = -0.0063) const;

  // smallest joint-limit distance (rad) over a plan's approach, grasp and lift
  static double planJointMarginRad(const SmoothArcPlanResult & plan);

  // nearest grid record (the same pitch & wall constraints as planSmoothArcFromRag) whose adapted run stays at least
  // min_margin_rad inside every joint limit; success=false when none of the top_k does
  SmoothArcPlanResult planWithJointMargin(
    const std::array<double, 3> & target_base_xyz_m,
    bool use_hw_sag_comp,
    const std::optional<std::array<double, 4>> & current_q_opt,
    double min_grasp_pitch_deg,
    double sag_scale,
    double min_margin_rad,
    int top_k = 20,
    const std::string & wall_side = "",
    double active_holding_threshold_m = -0.0063) const;

  // Plans & ActionAdapter-verifies a 20 Hz graceful place / sorting-bin over-lip place arc
  SmoothArcPlanResult planSmoothPlaceFromRag(
    const std::array<double, 4> & current_q,
    const std::array<double, 3> & target_place_xyz_m,
    bool over_bin_lip = false,
    bool use_hw_sag_comp = true,
    double active_holding_threshold_m = -0.0063) const;

  // Deterministic offline/bag-replay evaluator of raw OpenAI Structured Output JSON
  RagEvaluationResult evaluateRawOpenAiJson(
    const std::string & raw_json,
    bool use_hw_sag_comp = true) const;

  static nlohmann::json openAiStructuredSchema();
  std::string buildOpenAiSystemPrompt() const;
  static std::string buildOpenAiUserPrompt(
    const std::string & instruction,
    const std::vector<RagRecordSummary> & rag_records,
    const std::optional<std::array<double, 3>> & target_base_xyz_m = std::nullopt,
    int candidate_count = 1,
    const std::string & target_class_hint = "any",
    bool use_hw_sag_comp = true);

private:
  static RagRecordSummary parseRecordJson(
    const std::string & json_str, double score, const std::string & match_type);

  std::string db_path_;
  sqlite3 * db_{nullptr};
  ActionAdapter adapter_;
  std::string urdf_git_head_;
  int total_records_{0};
};

}  // namespace factrio_policy
