#include "factrio_policy/curobo_rag_db.hpp"

#include <sqlite3.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace factrio_policy
{

namespace
{
constexpr double kJoint1X = -0.080;
constexpr double kJoint1Y = 0.000;
constexpr double kShoulderZ = 0.1675;
constexpr double kUpperFwd = 0.024;
constexpr double kUpperUp = 0.128;
constexpr double kForearm = 0.124;
constexpr double kTool = 0.126;

// measured limits intersected with the URDF ones (same as ActionAdapterConfig::joint_limits)
constexpr std::array<std::array<double, 2>, 4> kCalibratedLimits{{
  {-3.1032, 3.0986},
  {-2.0985, 1.5000},
  {-1.5000, 1.5064},
  {-1.1965, 1.9313}
}};

double quinticMinJerk(double s)
{
  const double u = std::clamp(s, 0.0, 1.0);
  return 10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u;
}

std::array<double, 4> computeGravityTorquesNm(
  const std::array<double, 4> & q, double payload_kg = 0.0)
{
  constexpr double kG = 9.81;
  constexpr double kM3 = 0.13851;
  constexpr double kM4 = 0.13275;
  constexpr double kM5 = 0.271386;

  const double q2 = q[1];
  const double q23 = q[1] + q[2];
  const double q234 = q[1] + q[2] + q[3];

  const double r_j3 = 0.024 * std::cos(q2) + 0.128 * std::sin(q2);
  const double r_j4 = r_j3 + 0.124 * std::cos(q23);
  const double r_ee = r_j4 + 0.126 * std::cos(q234);

  const double r_c3 = 0.01031 * std::cos(q2) + 0.10170 * std::sin(q2);
  const double r_c4 = r_j3 + 0.09091 * std::cos(q23) + 0.00022 * std::sin(q23);
  const double r_c5 = r_j4 + 0.050279 * std::cos(q234) + 0.025440 * std::sin(q234);

  const double tau2 = kG * (kM3 * r_c3 + kM4 * r_c4 + kM5 * r_c5 + payload_kg * r_ee);
  const double tau3 = kG * (kM4 * (r_c4 - r_j3) + kM5 * (r_c5 - r_j3) + payload_kg * (r_ee - r_j3));
  const double tau4 = kG * (kM5 * (r_c5 - r_j4) + payload_kg * (r_ee - r_j4));
  return {0.0, tau2, tau3, tau4};
}
}  // namespace

// --------------------------------------------------------------------------- FactrioKinematics

std::array<double, 3> FactrioKinematics::armForwardKinematics(
  const std::array<double, 4> & q, double * pitch_rad_out)
{
  const double l1 = std::hypot(kUpperFwd, kUpperUp);
  const double upper_elev = std::atan2(kUpperUp, kUpperFwd);
  const double ex = l1 * std::cos(upper_elev - q[1]);
  const double ez = l1 * std::sin(upper_elev - q[1]);
  const double wx = ex + kForearm * std::cos(q[1] + q[2]);
  const double wz = ez - kForearm * std::sin(q[1] + q[2]);
  const double pitch = q[1] + q[2] + q[3];
  const double r = wx + kTool * std::cos(pitch);
  const double h = wz - kTool * std::sin(pitch);
  if (pitch_rad_out) {
    *pitch_rad_out = pitch;
  }
  return {kJoint1X + r * std::cos(q[0]), kJoint1Y + r * std::sin(q[0]), kShoulderZ + h};
}

double FactrioKinematics::jointMarginRad(const std::array<double, 4> & q)
{
  double m = 1e9;
  for (size_t j = 0; j < 4; ++j) {
    m = std::min(m, q[j] - kCalibratedLimits[j][0]);
    m = std::min(m, kCalibratedLimits[j][1] - q[j]);
  }
  return m;
}

std::optional<std::array<double, 4>> FactrioKinematics::armInverseKinematics(
  const std::array<double, 3> & p, double pitch_rad, double min_margin_rad)
{
  const double dx = p[0] - kJoint1X;
  const double dy = p[1] - kJoint1Y;
  const double r = std::hypot(dx, dy);
  const double q1 = std::atan2(dy, dx);

  const double wx = r - kTool * std::cos(pitch_rad);
  const double wz = (p[2] - kShoulderZ) + kTool * std::sin(pitch_rad);

  const double l1 = std::hypot(kUpperFwd, kUpperUp);
  const double l2 = kForearm;
  const double d2 = wx * wx + wz * wz;
  const double c = (d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2);
  if (c < -1.0 || c > 1.0) {
    return std::nullopt;
  }

  const double elbow = std::acos(std::clamp(c, -1.0, 1.0));
  const double beta = std::atan2(wz, wx);
  const double psi = std::atan2(l2 * std::sin(elbow), l1 + l2 * c);
  const double upper_elev = std::atan2(kUpperUp, kUpperFwd);

  for (double sign : {1.0, -1.0}) {
    const double upper_angle = beta + sign * psi;
    const double q2 = upper_elev - upper_angle;
    const double q23_exact = std::atan2(l1 * std::sin(upper_angle) - wz, wx - l1 * std::cos(upper_angle));
    const double q3 = q23_exact - q2;
    const double q4 = pitch_rad - q23_exact;
    const std::array<double, 4> q{q1, q2, q3, q4};
    if (jointMarginRad(q) >= min_margin_rad) {
      return q;
    }
  }
  return std::nullopt;
}

double FactrioKinematics::computeHardwareSagLiftM(
  const std::array<double, 4> & q_nominal, double structural_sag_z_per_nm)
{
  const auto tau = computeGravityTorquesNm(q_nominal, 0.0);
  std::array<double, 4> q_droop = q_nominal;
  for (size_t j = 1; j < 4; ++j) {
    q_droop[j] += kKSagRadPerNm[j] * tau[j];
  }
  const auto ee_nom = armForwardKinematics(q_nominal);
  const auto ee_droop = armForwardKinematics(q_droop);
  const double servo_dz = std::max(0.0, ee_nom[2] - ee_droop[2]);
  const double struct_dz = structural_sag_z_per_nm * std::max(0.0, tau[1]);
  return std::clamp(servo_dz + struct_dz, 0.0, 0.055);
}

WristCameraPose FactrioKinematics::wristColorOpticalPose(const std::array<double, 4> & q)
{
  // From latest `project3_cameras.xacro` + `d435.urdf.xacro`:
  //   screw in link5 : (0.03254423, 0.0, 0.05809733), pitch = +pi/6
  //   camera_link    : screw + R_y(30deg) * (0.0106, 0.0175, 0.0125)
  //   color_optical  : camera_link + (0.0, 0.0150, 0.0) -> y_link5 = 0.0325 m!
  constexpr double kCamTiltRad = M_PI / 6.0;
  constexpr double kColorX5 = 0.03254423 + 0.0106 * 0.86602540378 + 0.0125 * 0.5;   // 0.047974 m
  constexpr double kColorY5 = 0.0175 + 0.0150;                                       // 0.032500 m
  constexpr double kColorZ5 = 0.05809733 - 0.0106 * 0.5 + 0.0125 * 0.86602540378;   // 0.063623 m

  const double q1 = q[0];
  const double q2 = q[1];
  const double q23 = q[1] + q[2];
  const double q234 = q[1] + q[2] + q[3];

  const double r3 = kUpperFwd * std::cos(q2) + kUpperUp * std::sin(q2);
  const double z3 = kShoulderZ - kUpperFwd * std::sin(q2) + kUpperUp * std::cos(q2);
  const double r4 = r3 + kForearm * std::cos(q23);
  const double z4 = z3 - kForearm * std::sin(q23);

  const double r_cam = r4 + kColorX5 * std::cos(q234) + kColorZ5 * std::sin(q234);
  const double z_cam = z4 - kColorX5 * std::sin(q234) + kColorZ5 * std::cos(q234);

  WristCameraPose out;
  out.x_m = kJoint1X + r_cam * std::cos(q1) - kColorY5 * std::sin(q1);
  out.y_m = kJoint1Y + r_cam * std::sin(q1) + kColorY5 * std::cos(q1);
  out.z_m = z_cam;
  out.q1_rad = q1;
  out.pitch_rad = q234 + kCamTiltRad;
  return out;
}

std::array<double, 3> FactrioKinematics::wristPixelDepthToBase3d(
  double u_px, double v_px, double depth_m,
  double fx, double fy, double cx, double cy,
  const std::array<double, 4> & q_arm)
{
  const WristCameraPose cam = wristColorOpticalPose(q_arm);
  const double x_opt = (u_px - cx) * depth_m / fx;  // +right
  const double y_opt = (v_px - cy) * depth_m / fy;  // +down
  const double z_opt = depth_m;                     // +forward along optical axis

  const double cp = std::cos(cam.pitch_rad);
  const double sp = std::sin(cam.pitch_rad);
  const double c1 = std::cos(cam.q1_rad);
  const double s1 = std::sin(cam.q1_rad);

  // In radial arm plane (before q1 yaw):
  //   forward_radial = +z_opt * cos(pitch) - y_opt * sin(pitch)
  //   left_lateral   = -x_opt
  //   up_z           = -z_opt * sin(pitch) - y_opt * cos(pitch)
  const double d_rad = z_opt * cp - y_opt * sp;
  const double d_lat = -x_opt;
  const double d_z = -z_opt * sp - y_opt * cp;

  return {
    cam.x_m + d_rad * c1 - d_lat * s1,
    cam.y_m + d_rad * s1 + d_lat * c1,
    cam.z_m + d_z
  };
}

std::array<double, 3> FactrioKinematics::base3dToWristNormalizedUvd(
  const std::array<double, 3> & p_base_m,
  double width, double height,
  double fx, double fy, double cx, double cy,
  const std::array<double, 4> & q_arm)
{
  const WristCameraPose cam = wristColorOpticalPose(q_arm);
  const double dx = p_base_m[0] - cam.x_m;
  const double dy = p_base_m[1] - cam.y_m;
  const double dz = p_base_m[2] - cam.z_m;

  const double c1 = std::cos(cam.q1_rad);
  const double s1 = std::sin(cam.q1_rad);
  const double cp = std::cos(cam.pitch_rad);
  const double sp = std::sin(cam.pitch_rad);

  const double d_rad = dx * c1 + dy * s1;
  const double d_lat = -dx * s1 + dy * c1;

  const double x_opt = -d_lat;
  const double y_opt = -d_rad * sp - dz * cp;
  const double z_opt = d_rad * cp - dz * sp;
  if (z_opt <= 0.025) {
    return {-1.0, -1.0, 0.0};
  }
  const double u_norm = (cx + fx * x_opt / z_opt) / width;
  const double v_norm = (cy + fy * y_opt / z_opt) / height;
  return {u_norm, v_norm, z_opt};
}

// --------------------------------------------------------------------------- CuRoboRagDb

std::string CuRoboRagDb::resolveDefaultDbPath(const std::string & explicit_path)
{
  namespace fs = std::filesystem;
  if (!explicit_path.empty() && fs::exists(explicit_path)) {
    return fs::canonical(explicit_path).string();
  }
  if (const char * env_p = std::getenv("FACTRIO_RAG_DB_PATH")) {
    if (*env_p && fs::exists(env_p)) {
      return fs::canonical(env_p).string();
    }
  }

  // Walk upward from current working directory or standard workspace paths
  std::vector<fs::path> probes;
  fs::path cur = fs::current_path();
  for (int i = 0; i < 5; ++i) {
    probes.push_back(cur / "learning/rag_db/store/curobo_smooth_arc_rag.sqlite");
    if (cur.has_parent_path()) {
      cur = cur.parent_path();
    }
  }
  if (const char * ament = std::getenv("AMENT_PREFIX_PATH")) {
    std::stringstream ss(ament);
    std::string item;
    while (std::getline(ss, item, ':')) {
      if (!item.empty()) {
        fs::path p(item);
        probes.push_back(p / "share/factrio_policy/rag_db/curobo_smooth_arc_rag.sqlite");
        probes.push_back(p.parent_path().parent_path().parent_path() / "learning/rag_db/store/curobo_smooth_arc_rag.sqlite");
      }
    }
  }
  for (const auto & p : probes) {
    std::error_code ec;
    if (fs::exists(p, ec)) {
      return fs::canonical(p).string();
    }
  }
  return explicit_path.empty() ? "learning/rag_db/store/curobo_smooth_arc_rag.sqlite" : explicit_path;
}

CuRoboRagDb::CuRoboRagDb(const std::string & sqlite_path)
: db_path_(resolveDefaultDbPath(sqlite_path))
{
  AdapterConfig cfg;
  cfg.expected_dim = 8;
  cfg.raw_is_normalized = false;
  cfg.max_linear_vel_mps = 0.220;
  cfg.max_angular_vel_rps = 1.10;
  cfg.joint_margin_rad = 0.03;
  cfg.max_step_delta_rad = 0.35;
  cfg.ws_x_min_m = -0.460;
  cfg.ws_x_max_m = 0.380;
  cfg.ws_y_abs_max_m = 0.385;
  cfg.ws_z_min_m = -0.008;
  cfg.ws_z_max_m = 0.420;
  adapter_ = ActionAdapter(cfg);

  const int rc = sqlite3_open_v2(db_path_.c_str(), &db_, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX, nullptr);
  if (rc != SQLITE_OK || !db_) {
    const std::string err = db_ ? sqlite3_errmsg(db_) : "sqlite3_open_v2 failed";
    if (db_) {
      sqlite3_close(db_);
      db_ = nullptr;
    }
    throw std::runtime_error("CuRoboRagDb: cannot open '" + db_path_ + "': " + err);
  }

  sqlite3_stmt * st = nullptr;
  if (sqlite3_prepare_v2(db_, "SELECT value_json FROM rag_meta WHERE key='urdf_git_head'", -1, &st, nullptr) == SQLITE_OK) {
    if (sqlite3_step(st) == SQLITE_ROW) {
      const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
      if (txt) {
        urdf_git_head_ = nlohmann::json::parse(txt).get<std::string>();
      }
    }
    sqlite3_finalize(st);
  }
  if (sqlite3_prepare_v2(db_, "SELECT COUNT(*) FROM rag_records", -1, &st, nullptr) == SQLITE_OK) {
    if (sqlite3_step(st) == SQLITE_ROW) {
      total_records_ = sqlite3_column_int(st, 0);
    }
    sqlite3_finalize(st);
  }
}

CuRoboRagDb::~CuRoboRagDb()
{
  if (db_) {
    sqlite3_close(db_);
    db_ = nullptr;
  }
}

RagRecordSummary CuRoboRagDb::parseRecordJson(
  const std::string & json_str, double score, const std::string & match_type)
{
  const auto j = nlohmann::json::parse(json_str);
  RagRecordSummary s;
  s.record_id = j.value("record_id", "");
  s.source = j.value("source", "");
  s.scenario_type = j.value("scenario_type", "");
  s.decision_action = j.value("decision_action", "HOLD");
  s.status_gate = j.value("status_gate", 0.0);
  s.candidate_count = j.value("candidate_count", 1);
  s.target_class = j.value("target_class", "any");
  s.orientation = j.value("orientation", "any");
  if (j.contains("target_base_xyz_m") && j["target_base_xyz_m"].size() >= 3) {
    for (size_t i = 0; i < 3; ++i) {
      s.target_base_xyz_m[i] = j["target_base_xyz_m"][i].get<double>();
    }
  }
  s.pitch_deg = j.value("pitch_deg", 0.0);
  s.hw_sag_lift_z_mm = j.value("hw_sag_lift_z_mm", 0.0);
  if (j.contains("base_motion_cmd")) {
    s.base_turn_deg = j["base_motion_cmd"].value("turn_deg", 0.0);
    s.base_forward_m = j["base_motion_cmd"].value("forward_m", 0.0);
  }
  if (j.contains("q_grasp_rad") && j["q_grasp_rad"].size() == 4) {
    for (size_t i = 0; i < 4; ++i) {
      s.q_grasp_rad[i] = j["q_grasp_rad"][i].get<double>();
    }
  }
  if (j.contains("q_grasp_sag_comp_rad") && j["q_grasp_sag_comp_rad"].size() == 4) {
    for (size_t i = 0; i < 4; ++i) {
      s.q_grasp_sag_comp_rad[i] = j["q_grasp_sag_comp_rad"][i].get<double>();
    }
  }
  s.rag_score = score;
  s.match_type = match_type;
  s.summary_ko = j.value("summary_ko", "");
  s.full_json = j;
  return s;
}

std::optional<RagRecordSummary> CuRoboRagDb::getRecord(const std::string & record_id) const
{
  sqlite3_stmt * st = nullptr;
  const char * sql = "SELECT record_json FROM rag_records WHERE record_id = ? LIMIT 1";
  if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) != SQLITE_OK) {
    return std::nullopt;
  }
  sqlite3_bind_text(st, 1, record_id.c_str(), -1, SQLITE_TRANSIENT);
  std::optional<RagRecordSummary> out;
  if (sqlite3_step(st) == SQLITE_ROW) {
    const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
    if (txt) {
      out = parseRecordJson(txt, 1.0, "exact_id");
    }
  }
  sqlite3_finalize(st);
  return out;
}

std::vector<RagRecordSummary> CuRoboRagDb::retrieveHoldRules(int candidate_count, int top_k) const
{
  std::vector<RagRecordSummary> out;
  const std::string scen = (candidate_count == 0) ? "absent_hold" : "ambiguous_hold";
  sqlite3_stmt * st = nullptr;
  const char * sql = "SELECT record_json FROM rag_records WHERE scenario_type = ? LIMIT ?";
  if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) != SQLITE_OK) {
    return out;
  }
  sqlite3_bind_text(st, 1, scen.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int(st, 2, std::max(1, top_k));
  while (sqlite3_step(st) == SQLITE_ROW) {
    const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
    if (txt) {
      out.push_back(parseRecordJson(txt, 1.0, scen + "_gate"));
    }
  }
  sqlite3_finalize(st);
  return out;
}

std::vector<RagRecordSummary> CuRoboRagDb::retrieveByXyz(
  const std::array<double, 3> & target_base_xyz_m,
  const std::string & target_class,
  int candidate_count,
  int top_k,
  bool include_safety_rule) const
{
  if (candidate_count != 1) {
    return retrieveHoldRules(candidate_count, top_k);
  }

  std::vector<RagRecordSummary> out;
  const double tx = target_base_xyz_m[0];
  const double ty = target_base_xyz_m[1];
  const double tz = target_base_xyz_m[2];

  // Query nearest 20Hz cuRobo grid cells
  sqlite3_stmt * st = nullptr;
  const char * sql_grid =
    "SELECT record_json, "
    "((x_m - ?1)*(x_m - ?1) + (y_m - ?2)*(y_m - ?2) + 1.5*(z_m - ?3)*(z_m - ?3)) AS dist2 "
    "FROM rag_records WHERE source = 'curobo_grid_20hz' ORDER BY dist2 ASC LIMIT ?4";
  std::vector<std::pair<std::string, double>> grid_hits;
  if (sqlite3_prepare_v2(db_, sql_grid, -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_double(st, 1, tx);
    sqlite3_bind_double(st, 2, ty);
    sqlite3_bind_double(st, 3, tz);
    sqlite3_bind_int(st, 4, std::max(3, top_k));
    while (sqlite3_step(st) == SQLITE_ROW) {
      const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
      const double d2 = sqlite3_column_double(st, 1);
      if (txt) {
        grid_hits.emplace_back(txt, std::sqrt(std::max(0.0, d2)));
      }
    }
    sqlite3_finalize(st);
  }

  const double nearest_m = grid_hits.empty() ? 999.0 : grid_hits.front().second;
  const double r_j1 = std::hypot(tx - (-0.080), ty);
  const bool in_chassis_footprint =
    (tx >= -0.212 && tx <= 0.088 && std::abs(ty) <= 0.156) ||
    (tx >= -0.050 && tx <= 0.050 && std::abs(ty) <= 0.184);
  if (nearest_m > 0.068 || r_j1 > 0.365 || r_j1 < 0.195 || in_chassis_footprint) {
    // Outside safe direct arm reach -> prepend APPROACH_BASE rules
    const char * sql_base =
      "SELECT record_json, ((x_m - ?1)*(x_m - ?1) + (y_m - ?2)*(y_m - ?2)) AS dist2 "
      "FROM rag_records WHERE decision_action = 'APPROACH_BASE' ORDER BY dist2 ASC LIMIT 2";
    if (sqlite3_prepare_v2(db_, sql_base, -1, &st, nullptr) == SQLITE_OK) {
      sqlite3_bind_double(st, 1, tx);
      sqlite3_bind_double(st, 2, ty);
      while (sqlite3_step(st) == SQLITE_ROW) {
        const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
        if (txt) {
          out.push_back(parseRecordJson(txt, 0.98, "out_of_reach_base_align"));
        }
      }
      sqlite3_finalize(st);
    }
  }

  for (const auto & [json_str, d_m] : grid_hits) {
    std::ostringstream mt;
    mt << "spatial_3d_knn(" << std::fixed << std::setprecision(1) << (d_m * 1000.0) << "mm)";
    out.push_back(parseRecordJson(json_str, std::max(0.05, 1.0 - d_m * 8.0), mt.str()));
  }

  if (target_class == "can" || target_class == "pet_bottle" || target_class == "paper_pack") {
    const char * sql_ep =
      "SELECT record_json FROM rag_records "
      "WHERE source = 'curobo_episode_500hz' AND decision_action = 'EXECUTE_ARC' AND target_class = ?1 "
      "ORDER BY ((x_m - ?2)*(x_m - ?2) + (y_m - ?3)*(y_m - ?3)) ASC LIMIT 1";
    if (sqlite3_prepare_v2(db_, sql_ep, -1, &st, nullptr) == SQLITE_OK) {
      sqlite3_bind_text(st, 1, target_class.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_double(st, 2, tx);
      sqlite3_bind_double(st, 3, ty);
      if (sqlite3_step(st) == SQLITE_ROW) {
        const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
        if (txt) {
          out.push_back(parseRecordJson(txt, 0.85, "verified_500hz_episode"));
        }
      }
      sqlite3_finalize(st);
    }
  }

  if (include_safety_rule) {
    if (auto hold_ref = getRecord("rule_hold_ambiguous_same_class")) {
      hold_ref->rag_score = 0.50;
      hold_ref->match_type = "safety_gate_reference";
      out.push_back(*hold_ref);
    }
  }

  if (static_cast<int>(out.size()) > top_k) {
    out.resize(static_cast<size_t>(top_k));
  }
  return out;
}

std::vector<RagRecordSummary> CuRoboRagDb::retrieveByWristUvd(
  double u_norm, double v_norm, double depth_m, int candidate_count, int top_k) const
{
  if (candidate_count != 1) {
    return retrieveHoldRules(candidate_count, top_k);
  }
  std::vector<RagRecordSummary> out;
  sqlite3_stmt * st = nullptr;
  const char * sql =
    "SELECT record_json, "
    "((u_norm - ?1)*(u_norm - ?1) + (v_norm - ?2)*(v_norm - ?2) + 2.0*(depth_m - ?3)*(depth_m - ?3)) AS d2 "
    "FROM rag_records WHERE in_fov = 1 AND source = 'curobo_grid_20hz' ORDER BY d2 ASC LIMIT ?4";
  if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_double(st, 1, u_norm);
    sqlite3_bind_double(st, 2, v_norm);
    sqlite3_bind_double(st, 3, depth_m);
    sqlite3_bind_int(st, 4, std::max(1, top_k));
    while (sqlite3_step(st) == SQLITE_ROW) {
      const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
      const double d2 = sqlite3_column_double(st, 1);
      if (txt) {
        out.push_back(parseRecordJson(txt, std::max(0.1, 1.0 - std::sqrt(std::max(0.0, d2))), "wrist_uvd_knn"));
      }
    }
    sqlite3_finalize(st);
  }
  return out;
}

std::string CuRoboRagDb::formatPromptContext(
  const std::vector<RagRecordSummary> & records, bool use_hw_sag_comp)
{
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(4);
  ss << "=== CUROBO SMOOTH-ARC RAG REFERENCES (LATEST URDF + HW CALIBRATED) ===\n";
  for (size_t i = 0; i < records.size(); ++i) {
    const auto & r = records[i];
    const auto & q = use_hw_sag_comp ? r.q_grasp_sag_comp_rad : r.q_grasp_rad;
    ss << "[" << (i + 1) << "] record_id=" << r.record_id
       << " | decision=" << r.decision_action
       << " | match=" << r.match_type << "\n";
    ss << "    summary: " << r.summary_ko << "\n";
    if (r.decision_action == "EXECUTE_ARC") {
      ss << "    target_base_xyz_m=[" << r.target_base_xyz_m[0] << ", "
         << r.target_base_xyz_m[1] << ", " << r.target_base_xyz_m[2]
         << "] | pitch_deg=" << std::setprecision(1) << r.pitch_deg
         << " | hw_sag_lift_mm=+" << r.hw_sag_lift_z_mm << std::setprecision(4) << "\n";
      ss << "    q_grasp_cmd_rad=[" << q[0] << ", " << q[1] << ", " << q[2] << ", " << q[3] << "]\n";
    } else if (r.decision_action == "APPROACH_BASE") {
      ss << "    base_motion_cmd={turn_deg: " << std::setprecision(2) << r.base_turn_deg
         << ", forward_m: " << std::setprecision(3) << r.base_forward_m << "}" << std::setprecision(4) << "\n";
    } else {
      ss << "    status_gate=-1.0 (HOLD: block all arm and base commands immediately)\n";
    }
  }
  return ss.str();
}

double CuRoboRagDb::planJointMarginRad(const SmoothArcPlanResult & plan)
{
  double m = FactrioKinematics::jointMarginRad(plan.q_grasp_rad);
  for (const auto & q : plan.approach_waypoints_rad) {m = std::min(m, FactrioKinematics::jointMarginRad(q));}
  for (const auto & q : plan.lift_waypoints_rad) {m = std::min(m, FactrioKinematics::jointMarginRad(q));}
  return m;
}

SmoothArcPlanResult CuRoboRagDb::planWithJointMargin(
  const std::array<double, 3> & target_base_xyz_m,
  bool use_hw_sag_comp,
  const std::optional<std::array<double, 4>> & current_q_opt,
  double min_grasp_pitch_deg,
  double sag_scale,
  double min_margin_rad,
  int top_k,
  const std::string & wall_side,
  double active_holding_threshold_m) const
{
  const std::string app_key = use_hw_sag_comp ? "approach_arc_sag_20hz_rad" : "approach_arc_20hz_rad";
  const bool has_wall = (wall_side == "back" || wall_side == "left" || wall_side == "right");
  const double eff_min_pitch = has_wall ? std::max(min_grasp_pitch_deg, 45.0) : min_grasp_pitch_deg;
  SmoothArcPlanResult res;
  res.reject_reason = "no_grid_record_with_joint_margin";
  if (has_wall) {
    auto pw = planSmoothArcFromRag(
      target_base_xyz_m, use_hw_sag_comp, "", current_q_opt, wall_side, eff_min_pitch, sag_scale,
      active_holding_threshold_m);
    if (pw.success && planJointMarginRad(pw) >= min_margin_rad) {return pw;}
  }
  for (const auto & h : retrieveByXyz(target_base_xyz_m, "any", 1, top_k, false)) {
    if (h.source != "curobo_grid_20hz" || !h.full_json.contains(app_key) || h.full_json.at(app_key).empty()) {
      continue;
    }
    const auto & e = h.full_json.at(app_key).back();
    const double end_pitch = (e[1].get<double>() + e[2].get<double>() + e[3].get<double>()) * 180.0 / M_PI;
    if (eff_min_pitch > 0.0 && end_pitch < eff_min_pitch - 1.0) {continue;}
    auto p = planSmoothArcFromRag(
      target_base_xyz_m, use_hw_sag_comp, h.record_id, current_q_opt, wall_side, eff_min_pitch, sag_scale,
      active_holding_threshold_m);
    if (p.success && planJointMarginRad(p) >= min_margin_rad) {return p;}
  }
  return res;
}

SmoothArcPlanResult CuRoboRagDb::planSmoothArcFromRag(
  const std::array<double, 3> & target_base_xyz_m,
  bool use_hw_sag_comp,
  const std::string & preferred_record_id,
  const std::optional<std::array<double, 4>> & current_q_opt,
  const std::string & wall_side,
  double min_grasp_pitch_deg,
  double sag_scale,
  double active_holding_threshold_m) const
{
  SmoothArcPlanResult res;
  res.target_base_xyz_m = target_base_xyz_m;
  const std::string app_key = use_hw_sag_comp ? "approach_arc_sag_20hz_rad" : "approach_arc_20hz_rad";
  // pitch (deg, down +) at the end of a record's approach arc
  auto arc_end_pitch_deg = [&app_key](const RagRecordSummary & r) {
    if (!r.full_json.contains(app_key) || r.full_json.at(app_key).empty()) {return -1e9;}
    const auto & e = r.full_json.at(app_key).back();
    return (e[1].get<double>() + e[2].get<double>() + e[3].get<double>()) * 180.0 / M_PI;
  };

  std::optional<RagRecordSummary> ref_opt;
  if (!preferred_record_id.empty() && preferred_record_id != "none") {
    auto cand = getRecord(preferred_record_id);
    if (cand && (cand->source == "curobo_grid_20hz" || cand->source == "curobo_wall_20hz")) {
      ref_opt = cand;
    }
  }
  if (!ref_opt && (wall_side == "back" || wall_side == "left" || wall_side == "right")) {
    const std::string wall_scen = "wall_" + wall_side + "_pick";
    sqlite3_stmt * st_w = nullptr;
    const char * sql_w =
      "SELECT record_json, "
      "((x_m - ?1)*(x_m - ?1) + (y_m - ?2)*(y_m - ?2) + 1.5*(z_m - ?3)*(z_m - ?3)) AS d2 "
      "FROM rag_records WHERE source = 'curobo_wall_20hz' AND scenario_type = ?4 "
      "ORDER BY d2 ASC LIMIT 1";
    if (sqlite3_prepare_v2(db_, sql_w, -1, &st_w, nullptr) == SQLITE_OK) {
      sqlite3_bind_double(st_w, 1, target_base_xyz_m[0]);
      sqlite3_bind_double(st_w, 2, target_base_xyz_m[1]);
      sqlite3_bind_double(st_w, 3, target_base_xyz_m[2]);
      sqlite3_bind_text(st_w, 4, wall_scen.c_str(), -1, SQLITE_TRANSIENT);
      if (sqlite3_step(st_w) == SQLITE_ROW) {
        const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st_w, 0));
        const double d2 = sqlite3_column_double(st_w, 1);
        if (txt && std::sqrt(std::max(0.0, d2)) <= 0.088) {
          ref_opt = parseRecordJson(txt, 1.0 - std::sqrt(std::max(0.0, d2)), wall_scen);
        }
      }
      sqlite3_finalize(st_w);
    }
  }
  const bool has_wall = (wall_side == "back" || wall_side == "left" || wall_side == "right");
  const double eff_min_pitch = has_wall ? std::max(min_grasp_pitch_deg, 45.0) : min_grasp_pitch_deg;
  if (!ref_opt) {
    // Real run 20261208-221304: a lying PET got grid_arc_0108 (sag arc ends at 12 deg pitch): the level jaws only
    // grazed the bottle top and closed on air 3 times. Lying items and wall-adjacent fallbacks skip shallow records.
    auto hits = retrieveByXyz(target_base_xyz_m, "any", 1, eff_min_pitch > 0.0 ? 30 : 3, false);
    for (const auto & h : hits) {
      if (h.source == "curobo_grid_20hz" &&
        (eff_min_pitch <= 0.0 || arc_end_pitch_deg(h) >= eff_min_pitch - 1.0))
      {
        ref_opt = h;
        break;
      }
    }
  }
  if (!ref_opt) {
    res.reject_reason = "no_reachable_curobo_grid_record";
    return res;
  }

  const auto & ref = *ref_opt;
  const double dist_to_cell = std::hypot(
    std::hypot(target_base_xyz_m[0] - ref.target_base_xyz_m[0], target_base_xyz_m[1] - ref.target_base_xyz_m[1]),
    target_base_xyz_m[2] - ref.target_base_xyz_m[2]);
  const double r_j1 = std::hypot(target_base_xyz_m[0] - (-0.080), target_base_xyz_m[1]);
  const bool in_chassis_fp =
    (target_base_xyz_m[0] >= -0.212 && target_base_xyz_m[0] <= 0.088 && std::abs(target_base_xyz_m[1]) <= 0.156) ||
    (target_base_xyz_m[0] >= -0.050 && target_base_xyz_m[0] <= 0.050 && std::abs(target_base_xyz_m[1]) <= 0.184);
  const double max_cell_dist = (ref.source == "curobo_wall_20hz") ? 0.088 : 0.075;
  if (dist_to_cell > max_cell_dist || r_j1 > 0.368 || r_j1 < 0.192 || in_chassis_fp)
  {
    std::ostringstream oss;
    oss << "target_outside_360_arm_reach: base_link=(" << std::fixed << std::setprecision(3)
        << target_base_xyz_m[0] << ", " << target_base_xyz_m[1] << ", " << target_base_xyz_m[2]
        << ") m, r_j1=" << r_j1 << " m (nearest grid cell " << (dist_to_cell * 1000.0) << " mm away)";
    res.reject_reason = oss.str();
    return res;
  }

  const auto & j = ref.full_json;
  const std::string lift_key = use_hw_sag_comp ? "lift_arc_sag_20hz_rad" : "lift_arc_20hz_rad";

  std::vector<std::array<double, 4>> base_app;
  for (const auto & row : j.at(app_key)) {
    base_app.push_back({row[0].get<double>(), row[1].get<double>(), row[2].get<double>(), row[3].get<double>()});
  }
  std::vector<std::array<double, 4>> base_lift;
  for (const auto & row : j.at(lift_key)) {
    base_lift.push_back({row[0].get<double>(), row[1].get<double>(), row[2].get<double>(), row[3].get<double>()});
  }
  if (base_app.empty() || base_lift.empty()) {
    res.reject_reason = "empty_20hz_arc_in_record";
    return res;
  }

  double sag_lift_m = 0.0;
  if (use_hw_sag_comp) {
    // Recompute exact hardware sag lift at nominal grasp or use stored `hw_sag_lift_z_mm`
    sag_lift_m = std::clamp(sag_scale, 0.0, 1.0) * FactrioKinematics::computeHardwareSagLiftM(ref.q_grasp_rad);
  }
  const std::array<double, 3> tcp_goal{
    target_base_xyz_m[0], target_base_xyz_m[1], target_base_xyz_m[2] + sag_lift_m};

  std::optional<std::array<double, 4>> q_exact;
  double best_max_dq = 1e9;
  const double end_pitch_deg =
    (base_app.back()[1] + base_app.back()[2] + base_app.back()[3]) * 180.0 / M_PI;
  double chosen_pitch_deg = end_pitch_deg;
  for (int p_int = std::max(12, static_cast<int>(std::ceil(eff_min_pitch))); p_int <= 84; ++p_int) {
    const double p_deg = static_cast<double>(p_int);
    if (std::abs(p_deg - end_pitch_deg) > 32.0 && std::abs(p_deg - ref.pitch_deg) > 32.0) {
      continue;
    }
    auto cand = FactrioKinematics::armInverseKinematics(tcp_goal, p_deg * M_PI / 180.0, 0.032);
    if (!cand) {
      continue;
    }
    double mdq = 0.0;
    for (size_t k = 0; k < 4; ++k) {
      mdq = std::max(mdq, std::abs((*cand)[k] - base_app.back()[k]));
    }
    if (mdq < best_max_dq) {
      best_max_dq = mdq;
      q_exact = cand;
      chosen_pitch_deg = p_deg;
    }
  }

  std::array<double, 4> q_rec_start = FactrioKinematics::kPoseLookRad;
  if (j.contains("q_start_look_rad") && j["q_start_look_rad"].size() == 4) {
    for (size_t k = 0; k < 4; ++k) {
      q_rec_start[k] = j["q_start_look_rad"][k].get<double>();
    }
  }
  const std::array<double, 4> q_start_live = current_q_opt.value_or(q_rec_start);
  std::array<double, 4> dq_start{};
  double max_start_dq = 0.0;
  for (size_t k = 0; k < 4; ++k) {
    dq_start[k] = q_start_live[k] - q_rec_start[k];
    max_start_dq = std::max(max_start_dq, std::abs(dq_start[k]));
  }

  std::array<double, 4> dq_end{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> q_grasp = use_hw_sag_comp ? ref.q_grasp_sag_comp_rad : ref.q_grasp_rad;
  if (q_exact && best_max_dq <= 0.55) {
    for (size_t k = 0; k < 4; ++k) {
      dq_end[k] = (*q_exact)[k] - base_app.back()[k];
    }
    q_grasp = *q_exact;
  }

  std::vector<std::array<double, 4>> final_app;
  if (std::abs(dq_start[0]) > 0.32) {
    // Phase 1: High-clearance turret slew (`z >= 236 mm`, 89 mm above LiDAR & Waffle deck!) to `q_rec_start`
    const size_t n_slew = std::max<size_t>(5, static_cast<size_t>(std::ceil(max_start_dq / 0.11)));
    final_app.reserve(n_slew + base_app.size());
    for (size_t i = 0; i < n_slew; ++i) {
      const double s = static_cast<double>(i + 1) / static_cast<double>(n_slew);
      const double s_elev = quinticMinJerk(std::min(1.0, s * 1.8));
      const double s_yaw = quinticMinJerk(s);
      final_app.push_back({
        (1.0 - s_yaw) * q_start_live[0] + s_yaw * q_rec_start[0],
        (1.0 - s_elev) * q_start_live[1] + s_elev * q_rec_start[1],
        (1.0 - s_elev) * q_start_live[2] + s_elev * q_rec_start[2],
        (1.0 - s_elev) * q_start_live[3] + s_elev * q_rec_start[3]});
    }
    dq_start = {0.0, 0.0, 0.0, 0.0};
    max_start_dq = 0.0;
  }

  const size_t n_desc_arc = std::max(
    base_app.size(),
    static_cast<size_t>(std::ceil(base_app.size() + max_start_dq / 0.10)));
  for (size_t i = 0; i < n_desc_arc; ++i) {
    const double s = static_cast<double>(i + 1) / static_cast<double>(n_desc_arc);
    const double idx_f = s * static_cast<double>(base_app.size() - 1);
    const size_t i0 = std::min(base_app.size() - 1, static_cast<size_t>(std::floor(idx_f)));
    const size_t i1 = std::min(base_app.size() - 1, i0 + 1);
    const double frac = idx_f - static_cast<double>(i0);
    const double w = quinticMinJerk(s);
    std::array<double, 4> wp{};
    for (size_t k = 0; k < 4; ++k) {
      const double b_val = (1.0 - frac) * base_app[i0][k] + frac * base_app[i1][k];
      wp[k] = b_val + (1.0 - w) * dq_start[k] + w * dq_end[k];
    }
    final_app.push_back(wp);
  }
  final_app.back() = q_grasp;

  std::vector<std::array<double, 4>> final_lift(base_lift.size());
  for (size_t i = 0; i < base_lift.size(); ++i) {
    const double s = (base_lift.size() <= 1) ? 0.0 :
      1.0 - static_cast<double>(i) / static_cast<double>(base_lift.size() - 1);
    const double w = s * s * (3.0 - 2.0 * s);
    for (size_t k = 0; k < 4; ++k) {
      final_lift[i][k] = base_lift[i][k] + w * dq_end[k];
    }
  }

  const double grip_open = j.value("gripper_open_m", 0.0192);
  const double grip_closed = j.value("gripper_closed_m", -0.0084);

  // Strict ActionAdapter verification across every single 20 Hz waypoint!
  std::array<double, 4> prev_q = q_start_live;
  for (size_t i = 0; i < final_app.size(); ++i) {
    const auto & wp = final_app[i];
    const auto chk = adapter_.validate({0.0, 0.0, wp[0], wp[1], wp[2], wp[3], grip_open, 0.0}, prev_q);
    if (!chk.accepted) {
      res.reject_reason = "approach_wp_" + std::to_string(i) + ": " + chk.reject_reason;
      return res;
    }
    prev_q = wp;
  }
  for (size_t i = 0; i < final_lift.size(); ++i) {
    const auto & wp = final_lift[i];
    const auto chk = adapter_.validate({0.0, 0.0, wp[0], wp[1], wp[2], wp[3], grip_closed, 0.0}, prev_q);
    if (!chk.accepted) {
      res.reject_reason = "lift_wp_" + std::to_string(i) + ": " + chk.reject_reason;
      return res;
    }
    prev_q = wp;
  }

  const double actual_pitch_deg = (q_grasp[1] + q_grasp[2] + q_grasp[3]) * 180.0 / M_PI;
  if (eff_min_pitch > 0.0 && actual_pitch_deg < eff_min_pitch - 1.5) {
    std::ostringstream oss;
    oss << "grasp_pitch_" << std::fixed << std::setprecision(1) << actual_pitch_deg
        << "deg_below_min_" << eff_min_pitch << "deg";
    res.reject_reason = oss.str();
    return res;
  }
  res.planned_ee_fk_m = FactrioKinematics::armForwardKinematics(q_grasp);
  res.fk_error_mm = std::hypot(
    std::hypot(res.planned_ee_fk_m[0] - tcp_goal[0], res.planned_ee_fk_m[1] - tcp_goal[1]),
    res.planned_ee_fk_m[2] - tcp_goal[2]) * 1000.0;
  // Never report success when exact IK failed and fell back to an unmorphed distant grid cell (e.g. 47.1 mm short
  // at r_j1 = 0.365 m in real run 20261210-084716 -> closed on empty air instead of moving the base closer).
  constexpr double kMaxPickFkErrMm = 12.0;
  if (res.fk_error_mm > kMaxPickFkErrMm) {
    std::ostringstream oss;
    oss << "ik_unreachable_fk_err_" << std::fixed << std::setprecision(1) << res.fk_error_mm
        << "mm_exceeds_" << kMaxPickFkErrMm << "mm";
    res.reject_reason = oss.str();
    return res;
  }

  res.success = true;
  res.selected_record_id = ref.record_id;
  res.pitch_deg = actual_pitch_deg;
  res.hw_sag_lift_z_mm = sag_lift_m * 1000.0;
  res.dt_s = j.value("dt_s", 0.05);
  res.gripper_open_m = grip_open;
  res.gripper_closed_m = grip_closed;
  res.holding_threshold_m = active_holding_threshold_m;
  res.q_grasp_rad = q_grasp;
  res.approach_waypoints_rad = std::move(final_app);
  res.lift_waypoints_rad = std::move(final_lift);
  return res;
}

SmoothArcPlanResult CuRoboRagDb::planSmoothPlaceFromRag(
  const std::array<double, 4> & current_q,
  const std::array<double, 3> & target_place_xyz_m,
  bool over_bin_lip,
  bool use_hw_sag_comp,
  double active_holding_threshold_m) const
{
  SmoothArcPlanResult res;
  res.target_base_xyz_m = target_place_xyz_m;

  const std::string scen = over_bin_lip ? "bin_place" : "gentle_place";
  sqlite3_stmt * st = nullptr;
  const char * sql =
    "SELECT record_json, "
    "((x_m - ?1)*(x_m - ?1) + (y_m - ?2)*(y_m - ?2) + 1.5*(z_m - ?3)*(z_m - ?3)) AS dist2 "
    "FROM rag_records WHERE source = 'curobo_place_20hz' AND scenario_type = ?4 "
    "ORDER BY dist2 ASC LIMIT 1";
  std::optional<RagRecordSummary> ref_opt;
  if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_double(st, 1, target_place_xyz_m[0]);
    sqlite3_bind_double(st, 2, target_place_xyz_m[1]);
    sqlite3_bind_double(st, 3, target_place_xyz_m[2]);
    sqlite3_bind_text(st, 4, scen.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(st) == SQLITE_ROW) {
      const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
      const double d2 = sqlite3_column_double(st, 1);
      if (txt) {
        ref_opt = parseRecordJson(txt, 1.0 - std::sqrt(std::max(0.0, d2)), scen);
      }
    }
    sqlite3_finalize(st);
  }
  if (!ref_opt) {
    res.reject_reason = "no_curobo_place_20hz_record_in_db";
    return res;
  }

  const auto & ref = *ref_opt;
  const double r_place_j1 = std::hypot(target_place_xyz_m[0] - (-0.080), target_place_xyz_m[1]);
  const bool in_chassis_place =
    (target_place_xyz_m[0] >= -0.212 && target_place_xyz_m[0] <= 0.088 && std::abs(target_place_xyz_m[1]) <= 0.156) ||
    (target_place_xyz_m[0] >= -0.050 && target_place_xyz_m[0] <= 0.050 && std::abs(target_place_xyz_m[1]) <= 0.184);
  if (r_place_j1 > 0.365 || r_place_j1 < 0.195 || in_chassis_place) {
    res.reject_reason = "place_target_outside_360_arm_reach";
    return res;
  }

  const auto & j = ref.full_json;
  const std::string desc_key = use_hw_sag_comp ? "approach_arc_sag_20hz_rad" : "approach_arc_20hz_rad";
  const std::string ret_key = use_hw_sag_comp ? "lift_arc_sag_20hz_rad" : "lift_arc_20hz_rad";

  std::vector<std::array<double, 4>> base_desc;
  for (const auto & row : j.at(desc_key)) {
    base_desc.push_back({row[0].get<double>(), row[1].get<double>(), row[2].get<double>(), row[3].get<double>()});
  }
  std::vector<std::array<double, 4>> base_ret;
  for (const auto & row : j.at(ret_key)) {
    base_ret.push_back({row[0].get<double>(), row[1].get<double>(), row[2].get<double>(), row[3].get<double>()});
  }
  if (base_desc.empty() || base_ret.empty()) {
    res.reject_reason = "empty_20hz_place_arc_in_record";
    return res;
  }

  std::array<double, 4> q_rec_start{0.0, -0.42, 0.56, 0.36};
  if (j.contains("q_start_look_rad") && j["q_start_look_rad"].size() == 4) {
    for (size_t k = 0; k < 4; ++k) {
      q_rec_start[k] = j["q_start_look_rad"][k].get<double>();
    }
  }

  const double sag_lift_m = use_hw_sag_comp ? FactrioKinematics::computeHardwareSagLiftM(ref.q_grasp_rad) : 0.0;
  const std::array<double, 3> tcp_goal{
    target_place_xyz_m[0], target_place_xyz_m[1], target_place_xyz_m[2] + sag_lift_m};

  std::optional<std::array<double, 4>> q_exact;
  double best_max_dq = 1e9;
  const double end_pitch_deg =
    (base_desc.back()[1] + base_desc.back()[2] + base_desc.back()[3]) * 180.0 / M_PI;
  const bool elevated_bin_drop = over_bin_lip && target_place_xyz_m[2] >= 0.075;
  const bool high_side_wall_drop = over_bin_lip && target_place_xyz_m[2] >= 0.10;
  double chosen_pitch_deg = end_pitch_deg;
  for (int pass = 0; pass < (high_side_wall_drop ? 2 : 1) && !q_exact; ++pass) {
    for (int p_int = 14; p_int <= 82; ++p_int) {
      const double p_deg = static_cast<double>(p_int);
      // On diagonal/side-arm drops across a 160 mm tall bin side wall (`pz >= 0.10 m`), pass 0 enforces downward pitch
      // in `[26, 54]` deg so `wrist_j4` (`z_ee + 0.126 * sin(pitch)`) stays >= 195 mm above floor (>= +35 mm above the
      // 160 mm side wall) while still keeping the jaw pointing cleanly downward into the bin.
      if (high_side_wall_drop && pass == 0 && (p_deg < 26.0 || p_deg > 54.0)) {
        continue;
      }
      if (!elevated_bin_drop && std::abs(p_deg - end_pitch_deg) > 32.0 && std::abs(p_deg - ref.pitch_deg) > 32.0) {
        continue;
      }
      auto cand = FactrioKinematics::armInverseKinematics(tcp_goal, p_deg * M_PI / 180.0, 0.032);
      if (!cand) {
        continue;
      }
      double mdq = 0.0;
      for (size_t k = 0; k < 4; ++k) {
        mdq = std::max(mdq, std::abs((*cand)[k] - base_desc.back()[k]));
      }
      if (mdq < best_max_dq) {
        best_max_dq = mdq;
        q_exact = cand;
        chosen_pitch_deg = p_deg;
      }
    }
  }

  std::array<double, 4> dq_start{};
  for (size_t k = 0; k < 4; ++k) {
    dq_start[k] = current_q[k] - q_rec_start[k];
  }
  std::array<double, 4> dq_end{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> q_place = use_hw_sag_comp ? ref.q_grasp_sag_comp_rad : ref.q_grasp_rad;
  const double max_dq_gate = elevated_bin_drop ? 1.05 : 0.45;
  if (q_exact && best_max_dq <= max_dq_gate) {
    for (size_t k = 0; k < 4; ++k) {
      dq_end[k] = (*q_exact)[k] - base_desc.back()[k];
    }
    q_place = *q_exact;
  }
  (void)chosen_pitch_deg;

  // Morph descent from live `current_q` -> exact `q_place` (with high-clearance turret slew if `|dq_start[0]| > 0.32`)
  double max_start_off = 0.0;
  for (double v : dq_start) {max_start_off = std::max(max_start_off, std::abs(v));}
  double max_end_off = 0.0;
  for (double v : dq_end) {max_end_off = std::max(max_end_off, std::abs(v));}

  std::vector<std::array<double, 4>> final_desc;
  if (std::abs(dq_start[0]) > 0.32 || high_side_wall_drop) {
    // High-clearance approach pose (`z_ee ~ 0.27 m` = 120 mm above the 160 mm side wall, `r_j1 ~ 0.18 m` inside robot
    // perimeter) before extending outward over the 160 mm bin side wall so even a hanging held item clears the rim!
    // Account for `s * 1.8` elevation compression AND quintic 1.875 peak slope so every loaded step stays <= 0.08 rad (<= 1.6 rad/s).
    const std::array<double, 4> q_high_slew{q_place[0], -1.25, 0.90, 0.65};
    double max_elev = 0.0;
    const double d_yaw = std::abs(current_q[0] - q_high_slew[0]);
    for (size_t k = 1; k < 4; ++k) {
      max_elev = std::max(max_elev, std::abs(current_q[k] - q_high_slew[k]));
    }
    const size_t n_slew = std::max<size_t>(
      5, static_cast<size_t>(std::ceil(std::max(1.8 * 1.875 * max_elev, 1.875 * d_yaw) / 0.08)));
    for (size_t i = 0; i < n_slew; ++i) {
      const double s = static_cast<double>(i + 1) / static_cast<double>(n_slew);
      const double s_elev = quinticMinJerk(std::min(1.0, s * 1.8));
      const double s_yaw = quinticMinJerk(s);
      final_desc.push_back({
        (1.0 - s_yaw) * current_q[0] + s_yaw * q_high_slew[0],
        (1.0 - s_elev) * current_q[1] + s_elev * q_high_slew[1],
        (1.0 - s_elev) * current_q[2] + s_elev * q_high_slew[2],
        (1.0 - s_elev) * current_q[3] + s_elev * q_high_slew[3]});
    }
    max_start_off = 0.0;
    for (size_t k = 0; k < 4; ++k) {
      dq_start[k] = q_high_slew[k] - q_rec_start[k];
      max_start_off = std::max(max_start_off, std::abs(dq_start[k]));
    }
  }

  double max_morph = 0.0;
  for (size_t k = 0; k < 4; ++k) {
    max_morph = std::max(max_morph, std::abs(dq_end[k] - dq_start[k]));
  }
  const size_t n_desc = std::max(
    base_desc.size(),
    static_cast<size_t>(std::ceil(base_desc.size() + 1.875 * max_morph / 0.08)));

  for (size_t i = 0; i < n_desc; ++i) {
    const double s = static_cast<double>(i + 1) / static_cast<double>(n_desc);
    const double idx_f = s * static_cast<double>(base_desc.size() - 1);
    const size_t i0 = std::min(base_desc.size() - 1, static_cast<size_t>(std::floor(idx_f)));
    const size_t i1 = std::min(base_desc.size() - 1, i0 + 1);
    const double frac = idx_f - static_cast<double>(i0);
    const double w = quinticMinJerk(s);
    std::array<double, 4> wp{};
    for (size_t k = 0; k < 4; ++k) {
      if (k == 0 && high_side_wall_drop) {
        wp[0] = q_place[0];
        continue;
      }
      const double b_val = (1.0 - frac) * base_desc[i0][k] + frac * base_desc[i1][k];
      wp[k] = b_val + (1.0 - w) * dq_start[k] + w * dq_end[k];
    }
    final_desc.push_back(wp);
  }
  final_desc.back() = q_place;

  const size_t n_ret = std::max(
    base_ret.size(),
    static_cast<size_t>(std::ceil(base_ret.size() + 1.5 * max_end_off / 0.08)));
  std::vector<std::array<double, 4>> final_ret(n_ret);
  const bool keep_side_turret = std::abs(q_place[0]) > 0.18;
  for (size_t i = 0; i < n_ret; ++i) {
    const double u_ret = (n_ret <= 1) ? 0.0 : static_cast<double>(i) / static_cast<double>(n_ret - 1);
    const double idx_f = u_ret * static_cast<double>(base_ret.size() - 1);
    const size_t i0 = std::min(base_ret.size() - 1, static_cast<size_t>(std::floor(idx_f)));
    const size_t i1 = std::min(base_ret.size() - 1, i0 + 1);
    const double frac = idx_f - static_cast<double>(i0);
    const double s = 1.0 - u_ret;
    const double w = s * s * (3.0 - 2.0 * s);
    for (size_t k = 0; k < 4; ++k) {
      const double b_val = (1.0 - frac) * base_ret[i0][k] + frac * base_ret[i1][k];
      const double wk = (k == 0 && keep_side_turret) ? 1.0 : w;
      final_ret[i][k] = b_val + wk * dq_end[k];
    }
  }

  const double grip_open = j.value("gripper_open_m", 0.0192);
  const double grip_closed = j.value("gripper_closed_m", -0.0084);
  std::array<double, 4> prev_q = current_q;
  for (size_t i = 0; i < final_desc.size(); ++i) {
    const auto & wp = final_desc[i];
    const auto chk = adapter_.validate({0.0, 0.0, wp[0], wp[1], wp[2], wp[3], grip_closed, 0.0}, prev_q);
    if (!chk.accepted) {
      res.reject_reason = "place_desc_wp_" + std::to_string(i) + ": " + chk.reject_reason;
      return res;
    }
    prev_q = wp;
  }
  for (size_t i = 0; i < final_ret.size(); ++i) {
    const auto & wp = final_ret[i];
    const auto chk = adapter_.validate({0.0, 0.0, wp[0], wp[1], wp[2], wp[3], grip_open, 0.0}, prev_q);
    if (!chk.accepted) {
      res.reject_reason = "place_ret_wp_" + std::to_string(i) + ": " + chk.reject_reason;
      return res;
    }
    prev_q = wp;
  }

  res.planned_ee_fk_m = FactrioKinematics::armForwardKinematics(q_place);
  res.fk_error_mm = std::hypot(
    std::hypot(res.planned_ee_fk_m[0] - tcp_goal[0], res.planned_ee_fk_m[1] - tcp_goal[1]),
    res.planned_ee_fk_m[2] - tcp_goal[2]) * 1000.0;
  constexpr double kMaxPlaceFkErrMm = 22.0;
  if (res.fk_error_mm > kMaxPlaceFkErrMm) {
    std::ostringstream oss;
    oss << "place_ik_unreachable_fk_err_" << std::fixed << std::setprecision(1) << res.fk_error_mm
        << "mm_exceeds_" << kMaxPlaceFkErrMm << "mm";
    res.reject_reason = oss.str();
    return res;
  }

  const double actual_place_pitch_deg = (q_place[1] + q_place[2] + q_place[3]) * 180.0 / M_PI;
  res.success = true;
  res.selected_record_id = ref.record_id;
  res.pitch_deg = actual_place_pitch_deg;
  res.hw_sag_lift_z_mm = sag_lift_m * 1000.0;
  res.dt_s = j.value("dt_s", 0.05);
  res.gripper_open_m = grip_open;
  res.gripper_closed_m = grip_closed;
  res.holding_threshold_m = active_holding_threshold_m;
  res.q_grasp_rad = q_place;
  res.approach_waypoints_rad = std::move(final_desc);
  res.lift_waypoints_rad = std::move(final_ret);
  return res;
}

AdapterResult CuRoboRagDb::validateTrajectoryAtDt(
  const std::array<double, 4> & start_q,
  const std::vector<std::array<double, 4>> & waypoints,
  double gripper_m,
  double exec_dt_s,
  double max_vel_rad_s) const
{
  AdapterResult ok;
  ok.accepted = true;
  if (exec_dt_s <= 1e-4) {
    ok.accepted = false;
    ok.reject_reason = "invalid_exec_dt_s";
    return ok;
  }
  const double max_step = std::min(adapter_.config().max_step_delta_rad, max_vel_rad_s * exec_dt_s);
  std::array<double, 4> prev = start_q;
  for (size_t i = 0; i < waypoints.size(); ++i) {
    const auto & wp = waypoints[i];
    const auto chk = adapter_.validate({0.0, 0.0, wp[0], wp[1], wp[2], wp[3], gripper_m, 0.0}, prev);
    if (!chk.accepted) {
      ok.accepted = false;
      ok.reject_reason = "wp_" + std::to_string(i) + ": " + chk.reject_reason;
      return ok;
    }
    for (size_t k = 0; k < 4; ++k) {
      const double dq = std::abs(wp[k] - prev[k]);
      if (dq > max_step + 1e-6) {
        ok.accepted = false;
        ok.reject_reason = "wp_" + std::to_string(i) + "_vel_exceeded_joint" + std::to_string(k + 1);
        return ok;
      }
    }
    prev = wp;
  }
  return ok;
}

RagEvaluationResult CuRoboRagDb::evaluateRawOpenAiJson(
  const std::string & raw_json, bool use_hw_sag_comp) const
{
  RagEvaluationResult ev;
  nlohmann::json out;
  try {
    out = nlohmann::json::parse(raw_json);
  } catch (const std::exception & e) {
    ev.decision = "REJECTED";
    ev.reject_reason = std::string("invalid_json: ") + e.what();
    return ev;
  }

  ev.decision = out.value("decision", "HOLD");
  ev.hold_reason = out.value("hold_reason", "none");
  ev.selected_record_id = out.value("selected_record_id", "none");
  const double status_gate = out.value("status_gate", -1.0);
  const int cand_cnt = out.value("candidate_count", 0);

  if (ev.decision == "HOLD" || status_gate < -0.5 || cand_cnt != 1) {
    ev.accepted = true;
    ev.motion_blocked = true;
    ev.hold_requested = true;
    ev.decision = "HOLD";
    if (ev.hold_reason == "none") {
      ev.hold_reason = (cand_cnt == 0) ? "absent_target" : "ambiguous_multiple_candidates";
    }
    return ev;
  }

  if (ev.decision == "APPROACH_BASE") {
    const double turn_deg = out.value("base_turn_deg", 0.0);
    const double fwd_m = out.value("base_forward_m", 0.0);
    if (std::abs(turn_deg) > 90.0 || fwd_m < -0.15 || fwd_m > 0.60) {
      ev.accepted = false;
      ev.motion_blocked = true;
      ev.reject_reason = "base_motion_out_of_bounds";
      return ev;
    }
    ev.accepted = true;
    ev.motion_blocked = false;
    ev.base_turn_deg = turn_deg;
    ev.base_forward_m = fwd_m;
    return ev;
  }

  if (ev.decision != "EXECUTE_ARC") {
    ev.accepted = false;
    ev.motion_blocked = true;
    ev.reject_reason = "unknown_decision: " + ev.decision;
    return ev;
  }

  if (!out.contains("q_grasp_cmd_rad") || out["q_grasp_cmd_rad"].size() != 4 ||
    !out.contains("target_base_xyz_m") || out["target_base_xyz_m"].size() != 3)
  {
    ev.accepted = false;
    ev.motion_blocked = true;
    ev.reject_reason = "missing_or_malformed_q_grasp_or_xyz";
    return ev;
  }

  std::array<double, 4> q_raw{};
  for (size_t i = 0; i < 4; ++i) {
    q_raw[i] = out["q_grasp_cmd_rad"][i].get<double>();
  }
  const auto raw_chk = adapter_.validate({0.0, 0.0, q_raw[0], q_raw[1], q_raw[2], q_raw[3], -0.0084, 0.0});
  if (!raw_chk.accepted) {
    ev.accepted = false;
    ev.motion_blocked = true;
    ev.reject_reason = raw_chk.reject_reason;
    return ev;
  }

  const std::array<double, 3> xyz{
    out["target_base_xyz_m"][0].get<double>(),
    out["target_base_xyz_m"][1].get<double>(),
    out["target_base_xyz_m"][2].get<double>()};
  ev.arc_plan = planSmoothArcFromRag(xyz, use_hw_sag_comp, ev.selected_record_id);
  if (!ev.arc_plan.success) {
    ev.accepted = false;
    ev.motion_blocked = true;
    ev.reject_reason = ev.arc_plan.reject_reason;
    return ev;
  }

  ev.accepted = true;
  ev.motion_blocked = false;
  ev.selected_record_id = ev.arc_plan.selected_record_id;
  return ev;
}

nlohmann::json CuRoboRagDb::openAiStructuredSchema()
{
  return {
    {"type", "object"},
    {"properties", {
      {"observation", {{"type", "string"}}},
      {"reasoning", {{"type", "string"}}},
      {"decision", {{"type", "string"}, {"enum", {"EXECUTE_ARC", "APPROACH_BASE", "HOLD"}}}},
      {"hold_reason", {{"type", "string"}, {"enum", {
        "none", "absent_target", "ambiguous_multiple_candidates", "entangled_unsafe", "unmeasurable_depth"}}}},
      {"candidate_count", {{"type", "integer"}}},
      {"target_class", {{"type", "string"}, {"enum", {"can", "pet_bottle", "paper_pack", "none"}}}},
      {"selected_record_id", {{"type", "string"}}},
      {"target_base_xyz_m", {{"type", "array"}, {"items", {{"type", "number"}}}}},
      {"q_grasp_cmd_rad", {{"type", "array"}, {"items", {{"type", "number"}}}}},
      {"base_turn_deg", {{"type", "number"}}},
      {"base_forward_m", {{"type", "number"}}},
      {"gripper_action", {{"type", "string"}, {"enum", {"grasp_close_then_lift", "keep_open", "none"}}}},
      {"status_gate", {{"type", "number"}}}
    }},
    {"required", {
      "observation", "reasoning", "decision", "hold_reason", "candidate_count",
      "target_class", "selected_record_id", "target_base_xyz_m", "q_grasp_cmd_rad",
      "base_turn_deg", "base_forward_m", "gripper_action", "status_gate"}},
    {"additionalProperties", false}
  };
}

std::string CuRoboRagDb::buildOpenAiSystemPrompt() const
{
  std::ostringstream ss;
  ss << "You are the VLM + manipulation planner for Factrio (TurtleBot3 Waffle Pi + 4-DOF OpenMANIPULATOR-X "
     << "+ Eye-in-Hand Wrist RealSense D435, URDF " << urdf_git_head_ << ").\n"
     << "RULES (AGENTS.md):\n"
     << "1. AMBIGUOUS (>=2 matching/entangled items) OR ABSENT (0 matching items) -> decision=\"HOLD\", "
     << "status_gate=-1.0, selected_record_id=\"none\", q_grasp_cmd_rad=[0.0169,-0.9173,0.5952,0.9403].\n"
     << "2. REACHABLE IN ARM SWEET SPOT (x in [0.15, 0.275] m, |y| <= 0.14 m) -> decision=\"EXECUTE_ARC\", "
     << "copy selected_record_id and q_grasp_cmd_rad from the top matching cuRobo RAG record.\n"
     << "3. FARTHER THAN ARM REACH (x > 0.28 m or |y| > 0.145 m) -> decision=\"APPROACH_BASE\", "
     << "give base_turn_deg and base_forward_m so the item lands near (0.215, 0.0) m.\n"
     << "Never invent joint angles outside the retrieved RAG records. Respond in strict JSON.";
  return ss.str();
}

std::string CuRoboRagDb::buildOpenAiUserPrompt(
  const std::string & instruction,
  const std::vector<RagRecordSummary> & rag_records,
  const std::optional<std::array<double, 3>> & target_base_xyz_m,
  int candidate_count,
  const std::string & target_class_hint,
  bool use_hw_sag_comp)
{
  std::ostringstream ss;
  ss << "Instruction: " << instruction << "\n"
     << "Candidate count hint: " << candidate_count << " (class_hint=" << target_class_hint << ")\n";
  if (target_base_xyz_m) {
    const auto & p = *target_base_xyz_m;
    ss << std::fixed << std::setprecision(4)
       << "Measured 3D target in base_link: [" << p[0] << ", " << p[1] << ", " << p[2] << "] m ("
       << std::setprecision(1) << (p[0] * 1000.0) << ", " << (p[1] * 1000.0) << ", " << (p[2] * 1000.0)
       << " mm)\n";
  }
  ss << "\n" << formatPromptContext(rag_records, use_hw_sag_comp);
  return ss.str();
}

}  // namespace factrio_policy
