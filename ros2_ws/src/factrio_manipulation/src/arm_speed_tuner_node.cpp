#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <builtin_interfaces/msg/duration.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "factrio_manipulation/arm_fk.hpp"

using namespace std::chrono_literals;

namespace factrio_manipulation
{

namespace
{

struct ArmSample
{
  double t_global_s{0.0};
  int leg_idx{0};
  std::string direction;
  double cmd_duration_s{0.0};
  double t_leg_s{0.0};
  std::string phase;
  std::array<double, 4> cmd_q{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> meas_q{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> js_vel{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> fd_vel{0.0, 0.0, 0.0, 0.0};
  EndEffectorPose ee_cmd{};
  EndEffectorPose ee_meas{};
  double imu_pitch_deg{0.0};
  double imu_wy_dps{0.0};
};

struct LegSummary
{
  int leg_idx{0};
  std::string from_name;
  std::string to_name;
  double duration_s{0.0};
  double max_delta_rad{0.0};
  double nom_vel_rps{0.0};
  double peak_vel_rps{0.0};
  std::string peak_joint;
  double total_settled_s{0.0};
  double settling_lag_s{0.0};
  double overshoot_deg{0.0};
  double peak_pitch_deg{0.0};
  double peak_wy_dps{0.0};
  std::array<double, 4> cmd_q{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> steady_q{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> sag_rad{0.0, 0.0, 0.0, 0.0};
  EndEffectorPose ee_cmd{};
  EndEffectorPose ee_steady{};
  bool passed{true};
  std::string status{"PASS"};
};

builtin_interfaces::msg::Duration toDurationMsg(double seconds)
{
  builtin_interfaces::msg::Duration d;
  const double clamped = std::max(0.05, seconds);
  const auto whole = static_cast<int32_t>(std::floor(clamped));
  d.sec = whole;
  d.nanosec = static_cast<uint32_t>(std::round((clamped - whole) * 1e9));
  return d;
}

double quatToPitch(double x, double y, double z, double w)
{
  const double sinp = std::clamp(2.0 * (w * y - z * x), -1.0, 1.0);
  return std::asin(sinp);
}

std::string makeTimestampTag()
{
  const std::time_t now_c = std::time(nullptr);
  std::tm tm_buf{};
  localtime_r(&now_c, &tm_buf);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
  return std::string(buf);
}

std::string resolveJogYamlPath(const std::string & param_path)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!param_path.empty() && fs::exists(fs::path(param_path), ec)) {
    fs::path resolved = fs::weakly_canonical(fs::path(param_path), ec);
    return ec ? param_path : resolved.string();
  }

  const char * ament_prefixes = std::getenv("AMENT_PREFIX_PATH");
  if (ament_prefixes != nullptr) {
    std::istringstream iss(ament_prefixes);
    std::string prefix;
    while (std::getline(iss, prefix, ':')) {
      if (prefix.empty()) {
        continue;
      }
      fs::path candidate =
        fs::path(prefix) / "share" / "factrio_manipulation" / "config" / "jog.yaml";
      if (fs::exists(candidate, ec)) {
        fs::path resolved = fs::weakly_canonical(candidate, ec);
        return ec ? candidate.string() : resolved.string();
      }
    }
  }
  return param_path;
}

bool parseBracketDoubles(const std::string & line, std::vector<double> & out)
{
  const size_t lb = line.find('[');
  const size_t rb = line.find(']', lb == std::string::npos ? 0 : lb);
  if (lb == std::string::npos || rb == std::string::npos || rb <= lb) {
    return false;
  }
  std::string body = line.substr(lb + 1, rb - lb - 1);
  for (char & c : body) {
    if (c == ',') {
      c = ' ';
    }
  }
  std::istringstream iss(body);
  std::vector<double> vals;
  double v = 0.0;
  while (iss >> v) {
    vals.push_back(v);
  }
  if (vals.size() != 4) {
    return false;
  }
  out = vals;
  return true;
}

void loadPresetsFromJogYaml(
  const std::string & yaml_path, std::map<std::string, std::vector<double>> & presets)
{
  if (yaml_path.empty()) {
    return;
  }
  std::ifstream in(yaml_path);
  if (!in.is_open()) {
    return;
  }
  std::string line;
  while (std::getline(in, line)) {
    const size_t first = line.find_first_not_of(" \t");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    const std::string trimmed = line.substr(first);
    for (const char * name : {"home", "standby", "drive", "forward", "flat", "look"}) {
      const std::string key = std::string("pose_") + name + ":";
      if (trimmed.rfind(key, 0) == 0) {
        std::vector<double> vals;
        if (parseBracketDoubles(trimmed, vals)) {
          presets[name] = vals;
        }
      }
    }
  }
}

bool updateScalarKeyInYaml(
  const std::string & yaml_path, const std::string & key, const std::string & val_str)
{
  if (yaml_path.empty()) {
    return false;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path resolved = fs::weakly_canonical(fs::path(yaml_path), ec);
  const fs::path target = ec ? fs::path(yaml_path) : resolved;

  std::ifstream in(target);
  if (!in.is_open()) {
    return false;
  }

  std::vector<std::string> lines;
  std::string line;
  bool replaced = false;
  size_t insert_idx = 0;

  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const size_t first = line.find_first_not_of(" \t");
    if (first != std::string::npos) {
      const std::string trimmed = line.substr(first);
      if (trimmed.rfind("jog_duration_s:", 0) == 0 ||
        trimmed.rfind("preset_duration_s:", 0) == 0)
      {
        insert_idx = lines.size() + 1;
      }
      if (trimmed.rfind(key + ":", 0) == 0) {
        const std::string indent = line.substr(0, first);
        std::string comment;
        const size_t hash_pos = line.find('#', first);
        if (hash_pos != std::string::npos) {
          comment = "  " + line.substr(hash_pos);
        }
        line = indent + key + ": " + val_str + comment;
        replaced = true;
      }
    }
    lines.push_back(line);
  }
  in.close();

  if (!replaced) {
    const std::string added = "    " + key + ": " + val_str;
    if (insert_idx > 0 && insert_idx <= lines.size()) {
      lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insert_idx), added);
    } else {
      lines.push_back(added);
    }
  }

  std::ofstream out(target, std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  for (const auto & l : lines) {
    out << l << "\n";
  }
  out.flush();
  return out.good();
}

}  // namespace

class ArmSpeedTunerNode : public rclcpp::Node
{
public:
  ArmSpeedTunerNode()
  : Node("arm_speed_tuner_node")
  {
    const auto arm_topic = declare_parameter<std::string>(
      "arm_controller_topic", "/arm_controller/joint_trajectory");
    const auto js_topic = declare_parameter<std::string>("joint_states_topic", "/joint_states");
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/imu");

    arm_joints_ = declare_parameter<std::vector<std::string>>(
      "arm_joints", {"joint1", "joint2", "joint3", "joint4"});
    lower_limits_ = declare_parameter<std::vector<double>>(
      "lower_limits_rad", {-3.1416, -2.15, -0.94, -1.30});
    upper_limits_ = declare_parameter<std::vector<double>>(
      "upper_limits_rad", {3.1416, 1.50, 1.65, 1.97});
    safety_margin_ = declareNumber("safety_margin_rad", 0.03);

    start_pose_name_ = declare_parameter<std::string>("start_pose", "standby");
    target_pose_name_ = declare_parameter<std::string>("target_pose", "look");
    durations_s_ = declare_parameter<std::vector<double>>(
      "durations_s", {3.0, 2.0, 1.5, 1.0, 0.7});

    rate_hz_ = std::max(20.0, declareNumber("rate_hz", 50.0));
    initial_move_s_ = std::max(1.0, declareNumber("initial_move_s", 3.0));
    settle_wait_s_ = std::max(0.6, declareNumber("settle_wait_s", 1.5));
    steady_window_s_ = std::clamp(
      declareNumber("steady_window_s", 0.30), 0.10, settle_wait_s_ * 0.8);
    return_to_start_ = declare_parameter<bool>("return_to_start", true);

    settle_band_rad_ = std::max(0.003, declareNumber("settle_band_rad", 0.010));
    max_settling_lag_s_ = std::max(0.05, declareNumber("max_settling_lag_s", 0.25));
    max_overshoot_deg_ = std::max(0.2, declareNumber("max_overshoot_deg", 1.5));
    max_imu_wy_dps_ = std::max(2.0, declareNumber("max_imu_wy_dps", 18.0));
    max_pitch_abort_deg_ = std::max(2.0, declareNumber("max_pitch_abort_deg", 8.0));
    max_test_vel_rad_s_ = std::max(0.5, declareNumber("max_test_vel_rad_s", 2.30));

    log_dir_ = declare_parameter<std::string>("log_dir", "logs");
    csv_path_ = declare_parameter<std::string>("csv_path", "logs/arm_tune_latest.csv");
    summary_yaml_path_ = declare_parameter<std::string>(
      "summary_yaml_path", "logs/arm_tune_summary_latest.yaml");
    apply_to_jog_ = declare_parameter<bool>("apply_to_jog", false);
    const std::string raw_jog_yaml = declare_parameter<std::string>("jog_yaml_path", "");
    jog_yaml_path_ = resolveJogYamlPath(raw_jog_yaml);

    presets_["home"] = {0.0, -1.05, 1.05, 0.0};
    presets_["standby"] = {0.0, -1.95, 1.45, 0.55};
    presets_["drive"] = {0.0, -0.25, 0.25, 0.20};
    presets_["forward"] = {0.0, 0.15, 0.00, 0.00};
    presets_["flat"] = {0.0, 1.1500, -0.8800, -0.2700};
    presets_["look"] = {0.0, -0.60, 0.85, 0.95};
    loadPresetsFromJogYaml(jog_yaml_path_, presets_);

    // Allow optional direct CLI overrides of pose_* on arm_speed_tuner_node
    for (const char * name : {"home", "standby", "drive", "forward", "flat", "look"}) {
      const std::string pkey = std::string("pose_") + name;
      const auto override_vals = declare_parameter<std::vector<double>>(pkey, presets_[name]);
      if (override_vals.size() == 4) {
        presets_[name] = override_vals;
      }
    }

    if (arm_joints_.size() != 4 || lower_limits_.size() != 4 || upper_limits_.size() != 4) {
      throw std::runtime_error("arm_speed_tuner_node expects 4 arm joints.");
    }

    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(arm_topic, 10);
    js_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      js_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {onJointState(msg);});
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {onImu(msg);});
  }

  int run(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    auto start_it = presets_.find(start_pose_name_);
    auto target_it = presets_.find(target_pose_name_);
    if (start_it == presets_.end() || target_it == presets_.end()) {
      RCLCPP_ERROR(
        get_logger(),
        "Unknown pose '%s' or '%s'. Available: home, standby, forward, look",
        start_pose_name_.c_str(), target_pose_name_.c_str());
      return 2;
    }
    if (start_pose_name_ == target_pose_name_) {
      RCLCPP_ERROR(get_logger(), "start_pose and target_pose must be different.");
      return 2;
    }

    if (!waitForJointStates(exec, 5.0)) {
      RCLCPP_ERROR(
        get_logger(),
        "Timed out waiting for /joint_states. Run hardware bringup (`br`) first.");
      return 1;
    }
    waitForArmSubscriber(exec, 3.0);

    std::array<double, 4> q_start{};
    std::array<double, 4> q_target{};
    double span_max_rad = 0.0;
    for (size_t j = 0; j < 4; ++j) {
      q_start[j] = clampArm(j, start_it->second[j]);
      q_target[j] = clampArm(j, target_it->second[j]);
      span_max_rad = std::max(span_max_rad, std::abs(q_target[j] - q_start[j]));
    }

    // Filter out unsafe overly short durations on huge arcs (e.g. standby <-> flat is 3.34 rad = 191 deg!)
    std::vector<double> safe_durations;
    for (double dur : durations_s_) {
      const double clamped_dur = std::max(0.25, dur);
      const double nom_v = span_max_rad / clamped_dur;
      if (nom_v <= max_test_vel_rad_s_) {
        safe_durations.push_back(clamped_dur);
      } else {
        RCLCPP_WARN(
          get_logger(),
          "Skipping duration %.2f s (nom_vel %.2f rad/s > max_test_vel_rad_s %.2f rad/s on %.1f deg arc)",
          clamped_dur, nom_v, max_test_vel_rad_s_, span_max_rad * 180.0 / M_PI);
      }
    }
    if (safe_durations.size() < 2) {
      const double min_d = std::ceil((span_max_rad / max_test_vel_rad_s_) * 10.0) / 10.0;
      safe_durations = {min_d + 1.5, min_d + 0.8, min_d + 0.3, min_d};
    }

    const double safe_init_s = std::max(initial_move_s_, span_max_rad / 1.20 + 0.4);
    RCLCPP_INFO(
      get_logger(),
      "Preparing arm speed & sag calibration: '%s' <-> '%s' (arc=%.1f deg, %zu safe durations, rate=%.0f Hz)",
      start_pose_name_.c_str(), target_pose_name_.c_str(), span_max_rad * 180.0 / M_PI,
      safe_durations.size(), rate_hz_);

    // Move safely to start_pose first and calibrate resting IMU pitch
    sendArmCommand(q_start, safe_init_s);
    spinForDuration(exec, safe_init_s + settle_wait_s_);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pitch0_rad_ = imu_pitch_rad_;
    }

    t_run_start_ = std::chrono::steady_clock::now();
    bool aborted = false;
    int leg_counter = 0;

    for (double clamped_dur : safe_durations) {

      ++leg_counter;
      if (!runSingleLeg(
          exec, leg_counter, start_pose_name_, target_pose_name_, q_target, clamped_dur))
      {
        aborted = true;
        break;
      }

      ++leg_counter;
      if (!runSingleLeg(
          exec, leg_counter, target_pose_name_, start_pose_name_, q_start, clamped_dur))
      {
        aborted = true;
        break;
      }
    }

    if (aborted || return_to_start_) {
      sendArmCommand(q_start, safe_init_s);
      spinForDuration(exec, safe_init_s + 0.5);
    }

    exportAndPrintReport(aborted);
    return aborted ? 3 : 0;
  }

private:
  double declareNumber(const std::string & name, double default_val)
  {
    rcl_interfaces::msg::ParameterDescriptor desc;
    desc.dynamic_typing = true;
    const rclcpp::ParameterValue val = declare_parameter(
      name, rclcpp::ParameterValue(default_val), desc);
    if (val.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) {
      return static_cast<double>(val.get<int64_t>());
    }
    return val.get<double>();
  }

  double clampArm(size_t idx, double val) const
  {
    const double lo = lower_limits_[idx] + safety_margin_;
    const double hi = upper_limits_[idx] - safety_margin_;
    return std::clamp(val, lo, hi);
  }

  void onJointState(const sensor_msgs::msg::JointState::ConstSharedPtr & msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      latest_pos_[msg->name[i]] = msg->position[i];
      if (i < msg->velocity.size()) {
        latest_vel_[msg->name[i]] = msg->velocity[i];
      }
    }
    bool all_found = true;
    for (size_t j = 0; j < 4; ++j) {
      auto it = latest_pos_.find(arm_joints_[j]);
      if (it == latest_pos_.end()) {
        all_found = false;
        break;
      }
      meas_q_[j] = it->second;
      auto vit = latest_vel_.find(arm_joints_[j]);
      meas_vel_[j] = (vit != latest_vel_.end()) ? vit->second : 0.0;
    }
    if (all_found) {
      has_js_ = true;
    }
  }

  void onImu(const sensor_msgs::msg::Imu::ConstSharedPtr & msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto & q = msg->orientation;
    imu_pitch_rad_ = quatToPitch(q.x, q.y, q.z, q.w);
    imu_wy_rps_ = msg->angular_velocity.y;
    has_imu_ = true;
  }

  bool waitForJointStates(rclcpp::executors::SingleThreadedExecutor & exec, double timeout_s)
  {
    const auto t0 = std::chrono::steady_clock::now();
    while (rclcpp::ok()) {
      exec.spin_some();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (has_js_) {
          return true;
        }
      }
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >
        timeout_s)
      {
        return false;
      }
      std::this_thread::sleep_for(20ms);
    }
    return false;
  }

  void waitForArmSubscriber(rclcpp::executors::SingleThreadedExecutor & exec, double timeout_s)
  {
    const auto t0 = std::chrono::steady_clock::now();
    while (rclcpp::ok() && arm_pub_->get_subscription_count() == 0 &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < timeout_s)
    {
      exec.spin_some();
      std::this_thread::sleep_for(40ms);
    }
  }

  void spinForDuration(rclcpp::executors::SingleThreadedExecutor & exec, double duration_s)
  {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(duration_s);
    while (rclcpp::ok() && std::chrono::steady_clock::now() < end) {
      exec.spin_some();
      std::this_thread::sleep_for(20ms);
    }
  }

  void sendArmCommand(const std::array<double, 4> & q_cmd, double duration_s)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = arm_joints_;
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.assign(q_cmd.begin(), q_cmd.end());
    pt.time_from_start = toDurationMsg(duration_s);
    traj.points.push_back(pt);
    arm_pub_->publish(traj);
  }

  bool runSingleLeg(
    rclcpp::executors::SingleThreadedExecutor & exec,
    int leg_idx,
    const std::string & from_name,
    const std::string & to_name,
    const std::array<double, 4> & q_cmd,
    double duration_s)
  {
    std::array<double, 4> q_start_meas{};
    {
      std::lock_guard<std::mutex> lock(mutex_);
      q_start_meas = meas_q_;
    }

    const std::string direction = from_name + "->" + to_name;
    RCLCPP_INFO(
      get_logger(), "[Leg %d] %s | cmd_duration=%.2f s (+ settle %.2f s)",
      leg_idx, direction.c_str(), duration_s, settle_wait_s_);

    const size_t first_sample_idx = samples_.size();
    const auto t_leg0 = std::chrono::steady_clock::now();
    const double total_leg_s = duration_s + settle_wait_s_;
    const double dt = 1.0 / rate_hz_;
    const EndEffectorPose ee_cmd = computeEndEffectorFk(q_cmd);

    sendArmCommand(q_cmd, duration_s);

    while (rclcpp::ok()) {
      exec.spin_some();
      const auto now_tp = std::chrono::steady_clock::now();
      const double t_leg = std::chrono::duration<double>(now_tp - t_leg0).count();
      const double t_global = std::chrono::duration<double>(now_tp - t_run_start_).count();
      if (t_leg > total_leg_s) {
        break;
      }

      std::array<double, 4> mq{};
      std::array<double, 4> mv{};
      double pitch_deg = 0.0;
      double wy_dps = 0.0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        mq = meas_q_;
        mv = meas_vel_;
        if (has_imu_) {
          pitch_deg = (imu_pitch_rad_ - pitch0_rad_) * 180.0 / M_PI;
          wy_dps = imu_wy_rps_ * 180.0 / M_PI;
        }
      }

      if (has_imu_ && std::abs(pitch_deg) > max_pitch_abort_deg_) {
        RCLCPP_ERROR(
          get_logger(),
          "Safety abort! Chassis pitch %.2f deg exceeded max_pitch_abort_deg=%.2f deg.",
          pitch_deg, max_pitch_abort_deg_);
        return false;
      }

      ArmSample s;
      s.t_global_s = t_global;
      s.leg_idx = leg_idx;
      s.direction = direction;
      s.cmd_duration_s = duration_s;
      s.t_leg_s = t_leg;
      s.phase = (t_leg <= duration_s) ? "motion" : "settle";
      s.cmd_q = q_cmd;
      s.meas_q = mq;
      s.js_vel = mv;
      s.ee_cmd = ee_cmd;
      s.ee_meas = computeEndEffectorFk(mq);
      s.imu_pitch_deg = pitch_deg;
      s.imu_wy_dps = wy_dps;

      // 5-step (~0.10 s at 50 Hz) finite-difference velocity from encoder position.
      // Note: ROBOTIS turtlebot3_manipulation_hardware omits the 0.229 rpm/tick factor on
      // /joint_states.velocity (inflating js_vel by 4.367x), so position derivative is ground truth.
      const size_t n_leg = samples_.size() - first_sample_idx;
      const size_t win = std::min<size_t>(5, n_leg);
      if (win >= 2) {
        const auto & prev_w = samples_[samples_.size() - win];
        const double d_t = std::max(1e-3, s.t_leg_s - prev_w.t_leg_s);
        for (size_t j = 0; j < 4; ++j) {
          s.fd_vel[j] = (s.meas_q[j] - prev_w.meas_q[j]) / d_t;
        }
      }
      samples_.push_back(s);

      std::this_thread::sleep_for(std::chrono::duration<double>(dt));
    }

    if (!rclcpp::ok()) {
      return false;
    }

    analyzeLeg(
      leg_idx, from_name, to_name, q_start_meas, q_cmd, duration_s,
      first_sample_idx, samples_.size());
    return true;
  }

  void analyzeLeg(
    int leg_idx,
    const std::string & from_name,
    const std::string & to_name,
    const std::array<double, 4> & q_start_meas,
    const std::array<double, 4> & q_cmd,
    double duration_s,
    size_t idx_begin,
    size_t idx_end)
  {
    if (idx_end <= idx_begin + 3) {
      return;
    }

    LegSummary sum;
    sum.leg_idx = leg_idx;
    sum.from_name = from_name;
    sum.to_name = to_name;
    sum.duration_s = duration_s;
    sum.cmd_q = q_cmd;
    sum.ee_cmd = computeEndEffectorFk(q_cmd);

    // Steady-state pose = average over final steady_window_s_
    const double t_end = samples_[idx_end - 1].t_leg_s;
    std::array<double, 4> q_acc{0.0, 0.0, 0.0, 0.0};
    size_t steady_cnt = 0;
    for (size_t i = idx_begin; i < idx_end; ++i) {
      if (samples_[i].t_leg_s >= t_end - steady_window_s_) {
        for (size_t j = 0; j < 4; ++j) {
          q_acc[j] += samples_[i].meas_q[j];
        }
        ++steady_cnt;
      }
    }
    if (steady_cnt == 0) {
      sum.steady_q = samples_[idx_end - 1].meas_q;
    } else {
      for (size_t j = 0; j < 4; ++j) {
        sum.steady_q[j] = q_acc[j] / static_cast<double>(steady_cnt);
      }
    }
    sum.ee_steady = computeEndEffectorFk(sum.steady_q);

    std::array<double, 4> delta_vec{};
    for (size_t j = 0; j < 4; ++j) {
      sum.sag_rad[j] = sum.steady_q[j] - q_cmd[j];
      delta_vec[j] = sum.steady_q[j] - q_start_meas[j];
      sum.max_delta_rad = std::max(sum.max_delta_rad, std::abs(q_cmd[j] - q_start_meas[j]));
    }
    sum.nom_vel_rps = sum.max_delta_rad / std::max(0.05, duration_s);

    // Peak joint velocity, overshoot, IMU shake, and backward-search settling time
    size_t peak_j = 0;
    double last_unsettled_t = 0.0;
    for (size_t i = idx_begin; i < idx_end; ++i) {
      const auto & s = samples_[i];
      sum.peak_pitch_deg = std::max(sum.peak_pitch_deg, std::abs(s.imu_pitch_deg));
      sum.peak_wy_dps = std::max(sum.peak_wy_dps, std::abs(s.imu_wy_dps));

      double max_err_to_steady = 0.0;
      for (size_t j = 0; j < 4; ++j) {
        const double v_mag = std::abs(s.fd_vel[j]);
        if (v_mag > sum.peak_vel_rps) {
          sum.peak_vel_rps = v_mag;
          peak_j = j;
        }

        max_err_to_steady = std::max(max_err_to_steady, std::abs(s.meas_q[j] - sum.steady_q[j]));

        if (std::abs(delta_vec[j]) >= 0.03) {
          const double dir = (delta_vec[j] >= 0.0) ? 1.0 : -1.0;
          const double over_rad = (s.meas_q[j] - sum.steady_q[j]) * dir;
          if (over_rad > 0.0) {
            sum.overshoot_deg = std::max(sum.overshoot_deg, over_rad * 180.0 / M_PI);
          }
        }
      }

      if (max_err_to_steady > settle_band_rad_) {
        last_unsettled_t = s.t_leg_s;
      }
    }

    sum.peak_joint = arm_joints_[peak_j];
    sum.total_settled_s = last_unsettled_t;
    sum.settling_lag_s = std::max(0.0, sum.total_settled_s - duration_s);

    std::vector<std::string> flags;
    if (sum.settling_lag_s > max_settling_lag_s_) {
      flags.push_back("LAG");
    }
    if (sum.overshoot_deg > max_overshoot_deg_) {
      flags.push_back("OVERSHOOT");
    }
    if (has_imu_ && sum.peak_wy_dps > max_imu_wy_dps_) {
      flags.push_back("IMU_SHAKE");
    }

    if (!flags.empty()) {
      sum.passed = false;
      sum.status.clear();
      for (size_t k = 0; k < flags.size(); ++k) {
        if (k > 0) {
          sum.status += "+";
        }
        sum.status += flags[k];
      }
    }

    leg_summaries_.push_back(sum);
  }

  void writeCsvFile(const std::filesystem::path & path) const
  {
    if (path.has_parent_path()) {
      std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream ofs(path);
    ofs << "t_s,leg_idx,direction,cmd_duration_s,t_leg_s,phase,"
           "cmd_j1,cmd_j2,cmd_j3,cmd_j4,meas_j1,meas_j2,meas_j3,meas_j4,"
           "js_vel_j1_rps,js_vel_j2_rps,js_vel_j3_rps,js_vel_j4_rps,"
           "fd_vel_j1_rps,fd_vel_j2_rps,fd_vel_j3_rps,fd_vel_j4_rps,"
           "ee_cmd_x_mm,ee_cmd_y_mm,ee_cmd_z_mm,"
           "ee_meas_x_mm,ee_meas_y_mm,ee_meas_z_mm,"
           "imu_pitch_deg,imu_pitch_rate_dps\n";
    ofs << std::fixed << std::setprecision(5);
    for (const auto & s : samples_) {
      ofs << s.t_global_s << "," << s.leg_idx << "," << s.direction << ","
          << s.cmd_duration_s << "," << s.t_leg_s << "," << s.phase << ","
          << s.cmd_q[0] << "," << s.cmd_q[1] << "," << s.cmd_q[2] << "," << s.cmd_q[3] << ","
          << s.meas_q[0] << "," << s.meas_q[1] << "," << s.meas_q[2] << "," << s.meas_q[3] << ","
          << s.js_vel[0] << "," << s.js_vel[1] << "," << s.js_vel[2] << "," << s.js_vel[3] << ","
          << s.fd_vel[0] << "," << s.fd_vel[1] << "," << s.fd_vel[2] << "," << s.fd_vel[3] << ","
          << (s.ee_cmd.x_m * 1000.0) << "," << (s.ee_cmd.y_m * 1000.0) << ","
          << (s.ee_cmd.z_m * 1000.0) << ","
          << (s.ee_meas.x_m * 1000.0) << "," << (s.ee_meas.y_m * 1000.0) << ","
          << (s.ee_meas.z_m * 1000.0) << ","
          << s.imu_pitch_deg << "," << s.imu_wy_dps << "\n";
    }
  }

  struct PoseSagReport
  {
    std::string pose_name;
    size_t count{0};
    std::array<double, 4> cmd_q{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> mean_steady_q{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> sag_rad{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> tau_nm{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> k_sag_rad_per_nm{0.0, 0.0, 0.0, 0.0};
    EndEffectorPose ee_cmd{};
    EndEffectorPose ee_meas{};
  };

  PoseSagReport computePoseSag(const std::string & pose_name) const
  {
    PoseSagReport rep;
    rep.pose_name = pose_name;
    for (const auto & leg : leg_summaries_) {
      if (leg.to_name == pose_name) {
        rep.cmd_q = leg.cmd_q;
        for (size_t j = 0; j < 4; ++j) {
          rep.mean_steady_q[j] += leg.steady_q[j];
        }
        ++rep.count;
      }
    }
    if (rep.count > 0) {
      for (size_t j = 0; j < 4; ++j) {
        rep.mean_steady_q[j] /= static_cast<double>(rep.count);
        rep.sag_rad[j] = rep.mean_steady_q[j] - rep.cmd_q[j];
      }
      rep.tau_nm = computeGravityTorquesNm(rep.mean_steady_q);
      for (size_t j = 1; j < 4; ++j) {
        if (std::abs(rep.tau_nm[j]) >= 0.04) {
          rep.k_sag_rad_per_nm[j] = rep.sag_rad[j] / rep.tau_nm[j];
        }
      }
      rep.ee_cmd = computeEndEffectorFk(rep.cmd_q);
      rep.ee_meas = computeEndEffectorFk(rep.mean_steady_q);
    }
    return rep;
  }

  void exportAndPrintReport(bool aborted) const
  {
    if (leg_summaries_.empty()) {
      return;
    }

    // Find fastest duration where BOTH outbound & inbound legs passed
    double best_pass_dur = -1.0;
    double best_nom_rps = 0.0;
    double best_max_delta = 0.0;
    double global_peak_rps = 0.0;

    for (const auto & l : leg_summaries_) {
      global_peak_rps = std::max(global_peak_rps, l.peak_vel_rps);
    }

    for (size_t i = 0; i + 1 < leg_summaries_.size(); i += 2) {
      const auto & out_leg = leg_summaries_[i];
      const auto & back_leg = leg_summaries_[i + 1];
      if (out_leg.passed && back_leg.passed) {
        if (best_pass_dur < 0.0 || out_leg.duration_s < best_pass_dur) {
          best_pass_dur = out_leg.duration_s;
          best_nom_rps = std::max(out_leg.nom_vel_rps, back_leg.nom_vel_rps);
          best_max_delta = std::max(out_leg.max_delta_rad, back_leg.max_delta_rad);
        }
      }
    }

    // Derive recommended free-space speed (80% of fastest clean cruise rate) & approach speed (40%)
    double rec_free_rps = 1.00;
    if (best_pass_dur > 0.0) {
      const double eff_cruise =
        best_max_delta / std::max(0.25, best_pass_dur - 0.35);
      rec_free_rps = std::clamp(0.80 * std::max(best_nom_rps, eff_cruise), 0.40, 2.20);
    } else {
      rec_free_rps = std::clamp(0.75 * leg_summaries_.front().nom_vel_rps, 0.35, 1.20);
    }
    const double rec_approach_rps = std::clamp(0.40 * rec_free_rps, 0.25, 0.90);

    const PoseSagReport sag_target = computePoseSag(target_pose_name_);
    const PoseSagReport sag_start = computePoseSag(start_pose_name_);

    const std::string ts = makeTimestampTag();
    namespace fs = std::filesystem;
    const fs::path log_folder(log_dir_);
    const fs::path ts_csv = log_folder / ("arm_tune_" + ts + ".csv");
    const fs::path ts_yaml = log_folder / ("arm_tune_summary_" + ts + ".yaml");

    try {
      writeCsvFile(fs::path(csv_path_));
      writeCsvFile(ts_csv);
    } catch (const std::exception & e) {
      std::cerr << "CSV write error: " << e.what() << "\n";
    }

    auto writeSummaryYaml = [&](const fs::path & ypath) {
        if (ypath.has_parent_path()) {
          fs::create_directories(ypath.parent_path());
        }
        std::ofstream y(ypath);
        y << std::fixed << std::setprecision(4);
        y << "timestamp: \"" << ts << "\"\n";
        y << "aborted: " << (aborted ? "true" : "false") << "\n";
        y << "imu_online: " << (has_imu_ ? "true" : "false") << "\n";
        y << "start_pose: \"" << start_pose_name_ << "\"\n";
        y << "target_pose: \"" << target_pose_name_ << "\"\n";
        y << "recommendations:\n";
        y << "  fastest_clean_duration_s: " << best_pass_dur << "\n";
        y << "  observed_peak_vel_rad_s: " << global_peak_rps << "\n";
        y << "  observed_peak_vel_deg_s: " << (global_peak_rps * 180.0 / M_PI) << "\n";
        y << "  preset_max_vel_rad_s: " << rec_free_rps << "\n";
        y << "  preset_max_vel_deg_s: " << (rec_free_rps * 180.0 / M_PI) << "\n";
        y << "  approach_vel_rad_s: " << rec_approach_rps << "\n";
        y << "  approach_vel_deg_s: " << (rec_approach_rps * 180.0 / M_PI) << "\n";

        auto writeSagBlock = [&](const PoseSagReport & r) {
            if (r.count == 0) {
              return;
            }
            const double dx_mm = (r.ee_meas.x_m - r.ee_cmd.x_m) * 1000.0;
            const double dy_mm = (r.ee_meas.y_m - r.ee_cmd.y_m) * 1000.0;
            const double dz_mm = (r.ee_meas.z_m - r.ee_cmd.z_m) * 1000.0;
            y << "  " << r.pose_name << ":\n";
            y << "    samples: " << r.count << "\n";
            y << "    cmd_rad: [" << r.cmd_q[0] << ", " << r.cmd_q[1] << ", "
              << r.cmd_q[2] << ", " << r.cmd_q[3] << "]\n";
            y << "    steady_meas_rad: [" << r.mean_steady_q[0] << ", " << r.mean_steady_q[1]
              << ", " << r.mean_steady_q[2] << ", " << r.mean_steady_q[3] << "]\n";
            y << "    sag_meas_minus_cmd_rad: [" << r.sag_rad[0] << ", " << r.sag_rad[1] << ", "
              << r.sag_rad[2] << ", " << r.sag_rad[3] << "]\n";
            y << "    gravity_torque_nm: [" << r.tau_nm[0] << ", " << r.tau_nm[1] << ", "
              << r.tau_nm[2] << ", " << r.tau_nm[3] << "]\n";
            y << "    k_sag_rad_per_nm: [" << r.k_sag_rad_per_nm[0] << ", "
              << r.k_sag_rad_per_nm[1] << ", " << r.k_sag_rad_per_nm[2] << ", "
              << r.k_sag_rad_per_nm[3] << "]\n";
            y << std::setprecision(2);
            y << "    ee_cmd_mm: [" << (r.ee_cmd.x_m * 1000.0) << ", "
              << (r.ee_cmd.y_m * 1000.0) << ", " << (r.ee_cmd.z_m * 1000.0) << "]\n";
            y << "    ee_meas_mm: [" << (r.ee_meas.x_m * 1000.0) << ", "
              << (r.ee_meas.y_m * 1000.0) << ", " << (r.ee_meas.z_m * 1000.0) << "]\n";
            y << "    ee_sag_mm: [" << dx_mm << ", " << dy_mm << ", " << dz_mm << "]\n";
            y << "    recommended_pick_xyz_offset_mm: [" << (-dx_mm) << ", " << (-dy_mm) << ", "
              << (-dz_mm) << "]\n";
            y << std::setprecision(4);
          };

        y << "gravity_sag:\n";
        writeSagBlock(sag_target);
        writeSagBlock(sag_start);

        y << "legs:\n";
        for (const auto & l : leg_summaries_) {
          y << "  - leg: " << l.leg_idx << "\n";
          y << "    route: \"" << l.from_name << "->" << l.to_name << "\"\n";
          y << "    duration_s: " << l.duration_s << "\n";
          y << "    max_delta_rad: " << l.max_delta_rad << "\n";
          y << "    nom_vel_rad_s: " << l.nom_vel_rps << "\n";
          y << "    peak_vel_rad_s: " << l.peak_vel_rps << "\n";
          y << "    peak_joint: \"" << l.peak_joint << "\"\n";
          y << "    settling_lag_s: " << l.settling_lag_s << "\n";
          y << "    overshoot_deg: " << l.overshoot_deg << "\n";
          y << "    imu_peak_pitch_deg: " << l.peak_pitch_deg << "\n";
          y << "    imu_peak_wy_dps: " << l.peak_wy_dps << "\n";
          y << "    status: \"" << l.status << "\"\n";
        }
      };

    try {
      writeSummaryYaml(fs::path(summary_yaml_path_));
      writeSummaryYaml(ts_yaml);
    } catch (const std::exception & e) {
      std::cerr << "Summary YAML write error: " << e.what() << "\n";
    }

    // Console summary table
    std::cout << "\n=========================================================================================\n"
              << " Factrio OpenMANIPULATOR-X 속도 · 정착 지연 · 중력 처짐 측정 리포트\n"
              << "=========================================================================================\n"
              << " [1] 속도 스윕 결과 (" << start_pose_name_ << " <-> " << target_pose_name_
              << ", IMU=" << (has_imu_ ? "online" : "not_detected") << ")\n"
              << "-----------------------------------------------------------------------------------------\n"
              << " Leg | 구간            | 시간(s) | 명령속도       | 실측피크속도        | 정착지연 | 오버슈트 | 차체흔들림 | 판정\n"
              << "-----------------------------------------------------------------------------------------\n";

    for (const auto & l : leg_summaries_) {
      const std::string route = l.from_name + "->" + l.to_name;
      std::cout << " " << std::setw(3) << l.leg_idx << " | "
                << std::left << std::setw(15) << route << std::right << " | "
                << std::fixed << std::setprecision(2) << std::setw(6) << l.duration_s << "  | "
                << std::setw(5) << l.nom_vel_rps << "r ("
                << std::setw(4) << std::setprecision(0) << (l.nom_vel_rps * 180.0 / M_PI) << "d) | "
                << std::setprecision(2) << std::setw(5) << l.peak_vel_rps << "r ("
                << std::setw(4) << std::setprecision(0) << (l.peak_vel_rps * 180.0 / M_PI) << "d,"
                << l.peak_joint << ") | "
                << std::setprecision(2) << std::setw(6) << l.settling_lag_s << "s  | "
                << std::setw(6) << l.overshoot_deg << "d  | "
                << std::setw(7) << l.peak_wy_dps << "d/s | "
                << l.status << "\n";
    }

    auto printSagConsole = [](const PoseSagReport & r) {
        if (r.count == 0) {
          return;
        }
        const double dx_mm = (r.ee_meas.x_m - r.ee_cmd.x_m) * 1000.0;
        const double dy_mm = (r.ee_meas.y_m - r.ee_cmd.y_m) * 1000.0;
        const double dz_mm = (r.ee_meas.z_m - r.ee_cmd.z_m) * 1000.0;
        std::cout << "  * 자세 '" << r.pose_name << "' (평균 " << r.count << "회 정지 구간):\n";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "    - 관절 명령 cmd  [rad]: [" << r.cmd_q[0] << ", " << r.cmd_q[1] << ", "
                  << r.cmd_q[2] << ", " << r.cmd_q[3] << "]\n";
        std::cout << "    - 관절 실측 meas [rad]: [" << r.mean_steady_q[0] << ", "
                  << r.mean_steady_q[1] << ", " << r.mean_steady_q[2] << ", "
                  << r.mean_steady_q[3] << "]\n";
        std::cout << std::setprecision(2);
        std::cout << "    - 관절 처짐 (meas-cmd): ["
                  << (r.sag_rad[0] * 180.0 / M_PI) << ", "
                  << (r.sag_rad[1] * 180.0 / M_PI) << ", "
                  << (r.sag_rad[2] * 180.0 / M_PI) << ", "
                  << (r.sag_rad[3] * 180.0 / M_PI) << "] deg\n";
        std::cout << "    - 손끝(base_link) cmd : [" << (r.ee_cmd.x_m * 1000.0) << ", "
                  << (r.ee_cmd.y_m * 1000.0) << ", " << (r.ee_cmd.z_m * 1000.0) << "] mm\n";
        std::cout << "    - 손끝(base_link) meas: [" << (r.ee_meas.x_m * 1000.0) << ", "
                  << (r.ee_meas.y_m * 1000.0) << ", " << (r.ee_meas.z_m * 1000.0) << "] mm\n";
        std::cout << "    - 손끝 처짐 오차(dxyz): [" << dx_mm << ", " << dy_mm << ", "
                  << dz_mm << "] mm  --> IK 목표 보정 추천: ["
                  << (-dx_mm) << ", " << (-dy_mm) << ", " << (-dz_mm) << "] mm\n";
        std::cout << std::setprecision(4);
        std::cout << "    - 중력 토크 [N·m]     : [J2=" << r.tau_nm[1] << ", J3="
                  << r.tau_nm[2] << ", J4=" << r.tau_nm[3]
                  << "]  -> 토크 비례 처짐 계수 k_sag [rad/N·m]: [0.0, "
                  << r.k_sag_rad_per_nm[1] << ", " << r.k_sag_rad_per_nm[2] << ", "
                  << r.k_sag_rad_per_nm[3] << "]\n";
      };

    std::cout << "-----------------------------------------------------------------------------------------\n"
              << " [2] 정지 중력 처짐 (P 제어 정상상태 오차 & base_link 손끝 mm 오차)\n";
    printSagConsole(sag_target);
    printSagConsole(sag_start);

    std::cout << "-----------------------------------------------------------------------------------------\n"
              << " [3] 추천 속도 보정값\n"
              << std::fixed << std::setprecision(2)
              << "  - 실측 관측 최고 각속도        : " << global_peak_rps << " rad/s ("
              << (global_peak_rps * 180.0 / M_PI) << " deg/s)\n"
              << "  - 추천 빈 공간 속도 (jog.yaml) : preset_max_vel_rad_s: " << rec_free_rps
              << "  (" << (rec_free_rps * 180.0 / M_PI) << " deg/s)\n"
              << "  - 추천 파지 접근 속도 (pick)   : approach_vel_rad_s  : " << rec_approach_rps
              << "  (" << (rec_approach_rps * 180.0 / M_PI) << " deg/s)\n";

    if (apply_to_jog_ && !jog_yaml_path_.empty()) {
      std::ostringstream v_oss;
      v_oss << std::fixed << std::setprecision(2) << rec_free_rps;
      if (updateScalarKeyInYaml(jog_yaml_path_, "preset_max_vel_rad_s", v_oss.str())) {
        std::cout << "  -> [자동 반영 완료] " << jog_yaml_path_
                  << " 의 preset_max_vel_rad_s = " << v_oss.str() << "\n";
      } else {
        std::cout << "  -> [경고] jog.yaml 자동 반영 실패: " << jog_yaml_path_ << "\n";
      }
    } else {
      std::cout << "  - jog.yaml에 바로 반영하려면   : atest apply_to_jog:=true\n";
    }

    std::cout << "-----------------------------------------------------------------------------------------\n"
              << " [4] 저장된 로그 파일\n"
              << "  - 시계열 CSV (최신) : " << csv_path_ << "\n"
              << "  - 시계열 CSV (보관) : " << ts_csv.string() << "\n"
              << "  - 요약 YAML  (최신) : " << summary_yaml_path_ << "\n"
              << "  - 요약 YAML  (보관) : " << ts_yaml.string() << "\n"
              << "=========================================================================================\n";
  }

  std::vector<std::string> arm_joints_;
  std::vector<double> lower_limits_;
  std::vector<double> upper_limits_;
  double safety_margin_{0.03};

  std::string start_pose_name_;
  std::string target_pose_name_;
  std::vector<double> durations_s_;

  double rate_hz_{50.0};
  double initial_move_s_{3.0};
  double settle_wait_s_{1.5};
  double steady_window_s_{0.30};
  bool return_to_start_{true};

  double settle_band_rad_{0.010};
  double max_settling_lag_s_{0.25};
  double max_overshoot_deg_{1.5};
  double max_imu_wy_dps_{18.0};
  double max_pitch_abort_deg_{8.0};
  double max_test_vel_rad_s_{2.30};

  std::string log_dir_;
  std::string csv_path_;
  std::string summary_yaml_path_;
  bool apply_to_jog_{false};
  std::string jog_yaml_path_;
  std::map<std::string, std::vector<double>> presets_;

  std::mutex mutex_;
  std::map<std::string, double> latest_pos_;
  std::map<std::string, double> latest_vel_;
  std::array<double, 4> meas_q_{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> meas_vel_{0.0, 0.0, 0.0, 0.0};
  double imu_pitch_rad_{0.0};
  double imu_wy_rps_{0.0};
  double pitch0_rad_{0.0};
  bool has_js_{false};
  bool has_imu_{false};

  std::chrono::steady_clock::time_point t_run_start_;
  std::vector<ArmSample> samples_;
  std::vector<LegSummary> leg_summaries_;

  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr js_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
};

}  // namespace factrio_manipulation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    auto node = std::make_shared<factrio_manipulation::ArmSpeedTunerNode>();
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    code = node->run(exec);
  } catch (const std::exception & e) {
    std::cerr << "arm_speed_tuner_node error: " << e.what() << "\n";
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
