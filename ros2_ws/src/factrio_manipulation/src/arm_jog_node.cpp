#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <sys/select.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "factrio_manipulation/arm_fk.hpp"

using namespace std::chrono_literals;

namespace factrio_manipulation
{

namespace
{

class RawTerminalGuard
{
public:
  RawTerminalGuard()
  {
    if (isatty(STDIN_FILENO) != 1) {
      return;
    }
    if (tcgetattr(STDIN_FILENO, &orig_) == 0) {
      termios raw = orig_;
      raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
      raw.c_cc[VMIN] = 0;
      raw.c_cc[VTIME] = 0;
      if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
        active_ = true;
      }
    }
  }

  ~RawTerminalGuard()
  {
    restore();
  }

  void restore()
  {
    if (active_) {
      tcsetattr(STDIN_FILENO, TCSANOW, &orig_);
      active_ = false;
    }
  }

  bool active() const {return active_;}

private:
  termios orig_{};
  bool active_{false};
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

std::string detectDefaultYamlPath(int argc, char ** argv)
{
  namespace fs = std::filesystem;
  std::error_code ec;

  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--params-file") {
      fs::path candidate(argv[i + 1]);
      if (fs::exists(candidate, ec)) {
        fs::path resolved = fs::weakly_canonical(candidate, ec);
        return ec ? candidate.string() : resolved.string();
      }
    }
  }

  const char * ament_prefixes = std::getenv("AMENT_PREFIX_PATH");
  if (ament_prefixes != nullptr) {
    std::istringstream iss(ament_prefixes);
    std::string prefix;
    while (std::getline(iss, prefix, ':')) {
      if (prefix.empty()) {
        continue;
      }
      fs::path candidate = fs::path(prefix) / "share" / "factrio_manipulation" / "config" / "jog.yaml";
      if (fs::exists(candidate, ec)) {
        fs::path resolved = fs::weakly_canonical(candidate, ec);
        return ec ? candidate.string() : resolved.string();
      }
    }
  }
  return "";
}

}  // namespace

class ArmJogNode : public rclcpp::Node
{
public:
  explicit ArmJogNode(const std::string & cli_yaml_path = "")
  : Node("arm_jog_node")
  {
    const auto arm_topic = declare_parameter<std::string>(
      "arm_controller_topic", "/arm_controller/joint_trajectory");
    const auto gripper_topic = declare_parameter<std::string>(
      "gripper_controller_topic", "/gripper_controller/joint_trajectory");
    const auto js_topic = declare_parameter<std::string>(
      "joint_states_topic", "/joint_states");

    arm_joints_ = declare_parameter<std::vector<std::string>>(
      "arm_joints", {"joint1", "joint2", "joint3", "joint4"});
    gripper_joint_ = declare_parameter<std::string>("gripper_joint", "gripper_left_joint");

    lower_limits_ = declare_parameter<std::vector<double>>(
      "lower_limits_rad", {-3.1416, -2.15, -0.94, -1.30});
    upper_limits_ = declare_parameter<std::vector<double>>(
      "upper_limits_rad", {3.1416, 1.50, 1.65, 1.97});
    safety_margin_ = declare_parameter<double>("safety_margin_rad", 0.03);

    gripper_limits_ = declare_parameter<std::vector<double>>(
      "gripper_limits_m", {-0.015, 0.020});
    gripper_open_m_ = declare_parameter<double>("gripper_open_m", 0.019);
    gripper_closed_m_ = declare_parameter<double>("gripper_closed_m", -0.010);

    step_presets_ = declare_parameter<std::vector<double>>(
      "step_presets_rad", {0.005, 0.01, 0.02, 0.05, 0.10});
    if (step_presets_.empty()) {
      step_presets_ = {0.02};
    }
    const auto default_idx = declare_parameter<int64_t>("default_step_index", 2);
    step_idx_ = static_cast<size_t>(
      std::clamp<int64_t>(default_idx, 0, static_cast<int64_t>(step_presets_.size()) - 1));
    gripper_step_m_ = declare_parameter<double>("gripper_step_m", 0.002);

    jog_duration_s_ = declare_parameter<double>("jog_duration_s", 0.25);
    preset_max_vel_rad_s_ = std::max(0.10, declare_parameter<double>("preset_max_vel_rad_s", 1.20));
    preset_accel_margin_s_ = std::max(0.0, declare_parameter<double>("preset_accel_margin_s", 0.35));
    preset_min_duration_s_ = std::max(0.15, declare_parameter<double>("preset_min_duration_s", 0.50));
    preset_max_duration_s_ = std::max(
      preset_min_duration_s_, declare_parameter<double>("preset_max_duration_s", 4.00));
    preset_duration_s_ = declare_parameter<double>("preset_duration_s", 0.0);
    gripper_duration_s_ = declare_parameter<double>("gripper_duration_s", 0.8);

    presets_["home"] = declare_parameter<std::vector<double>>(
      "pose_home", {0.0, -1.05, 1.05, 0.0});
    presets_["standby"] = declare_parameter<std::vector<double>>(
      "pose_standby", {0.0, -1.95, 1.45, 0.55});
    presets_["forward"] = declare_parameter<std::vector<double>>(
      "pose_forward", {0.0, 0.15, 0.00, 0.00});
    presets_["flat"] = declare_parameter<std::vector<double>>(
      "pose_flat", {0.0, 1.3854, -1.3854, 0.0000});
    presets_["look"] = declare_parameter<std::vector<double>>(
      "pose_look", {0.0, -0.60, 0.85, 0.95});

    for (const auto & kv : presets_) {
      preset_grippers_[kv.first] = declare_parameter<double>(
        "pose_" + kv.first + "_gripper", -999.0);
    }

    preset_mode_ = declare_parameter<std::string>("preset", "");
    save_yaml_path_ = declare_parameter<std::string>("save_yaml_path", cli_yaml_path);
    key_fifo_path_ = declare_parameter<std::string>("key_fifo_path", "");

    if (arm_joints_.size() != 4 || lower_limits_.size() != 4 || upper_limits_.size() != 4 ||
      gripper_limits_.size() != 2)
    {
      throw std::runtime_error("Invalid joint configuration in jog.yaml (expected 4 arm joints).");
    }

    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(arm_topic, 10);
    gripper_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(gripper_topic, 10);
    js_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      js_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {onJointState(msg);});
  }

  int run(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    if (!waitForJointStates(exec, 5.0)) {
      RCLCPP_ERROR(
        get_logger(),
        "Timed out waiting for /joint_states. Run hardware bringup (`br`) first.");
      return 1;
    }

    if (!preset_mode_.empty()) {
      return executeOneShotPreset(exec, preset_mode_);
    }

    return runInteractiveLoop(exec);
  }

private:
  void onJointState(const sensor_msgs::msg::JointState::ConstSharedPtr & msg)
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      latest_positions_[msg->name[i]] = msg->position[i];
    }

    bool all_found = true;
    for (size_t j = 0; j < arm_joints_.size(); ++j) {
      auto it = latest_positions_.find(arm_joints_[j]);
      if (it == latest_positions_.end()) {
        all_found = false;
        break;
      }
      meas_arm_[j] = it->second;
    }
    auto git = latest_positions_.find(gripper_joint_);
    if (git != latest_positions_.end()) {
      meas_gripper_ = git->second;
    }

    if (all_found && !has_initial_state_) {
      for (size_t j = 0; j < 4; ++j) {
        target_arm_[j] = clampArm(j, meas_arm_[j]);
      }
      target_gripper_ = clampGripper(meas_gripper_);
      has_initial_state_ = true;
    }
  }

  bool waitForJointStates(rclcpp::executors::SingleThreadedExecutor & exec, double timeout_s)
  {
    const auto start = std::chrono::steady_clock::now();
    while (rclcpp::ok()) {
      exec.spin_some();
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (has_initial_state_) {
          return true;
        }
      }
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >
        timeout_s)
      {
        return false;
      }
      std::this_thread::sleep_for(20ms);
    }
    return false;
  }

  double clampArm(size_t idx, double val) const
  {
    const double lo = lower_limits_[idx] + safety_margin_;
    const double hi = upper_limits_[idx] - safety_margin_;
    return std::clamp(val, lo, hi);
  }

  double clampGripper(double val) const
  {
    return std::clamp(val, gripper_limits_[0], gripper_limits_[1]);
  }

  void sendArmCommand(double duration_s)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = arm_joints_;
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.assign(target_arm_.begin(), target_arm_.end());
    pt.time_from_start = toDurationMsg(duration_s);
    traj.points.push_back(pt);
    arm_pub_->publish(traj);
  }

  void sendGripperCommand(double duration_s)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = {gripper_joint_};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {target_gripper_};
    pt.time_from_start = toDurationMsg(duration_s);
    traj.points.push_back(pt);
    gripper_pub_->publish(traj);
  }

  double computePresetDuration(const std::array<double, 4> & goal, double * out_max_delta = nullptr)
  {
    std::array<double, 4> cur{};
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      cur = meas_arm_;
    }
    double max_delta = 0.0;
    for (size_t j = 0; j < 4; ++j) {
      max_delta = std::max(max_delta, std::abs(goal[j] - cur[j]));
    }
    if (out_max_delta != nullptr) {
      *out_max_delta = max_delta;
    }
    if (preset_duration_s_ > 0.0) {
      return preset_duration_s_;
    }
    const double raw_s = (max_delta / preset_max_vel_rad_s_) + preset_accel_margin_s_;
    return std::clamp(raw_s, preset_min_duration_s_, preset_max_duration_s_);
  }

  int executeOneShotPreset(
    rclcpp::executors::SingleThreadedExecutor & exec, const std::string & name)
  {
    auto it = presets_.find(name);
    if (it == presets_.end() || it->second.size() != 4) {
      RCLCPP_ERROR(
        get_logger(),
        "Unknown preset '%s'. Available: home, standby, forward, flat, look", name.c_str());
      return 2;
    }

    const auto git = preset_grippers_.find(name);
    const bool has_grip = (git != preset_grippers_.end() && git->second > -1.0);

    // Wait briefly for subscribers on arm_controller (and gripper_controller if preset sets gripper)
    const auto t0 = std::chrono::steady_clock::now();
    while (rclcpp::ok() &&
      (arm_pub_->get_subscription_count() == 0 ||
      (has_grip && gripper_pub_->get_subscription_count() == 0)) &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 3.0)
    {
      exec.spin_some();
      std::this_thread::sleep_for(50ms);
    }

    for (size_t j = 0; j < 4; ++j) {
      target_arm_[j] = clampArm(j, it->second[j]);
    }
    double max_delta = 0.0;
    const double move_s = computePresetDuration(target_arm_, &max_delta);
    if (has_grip) {
      target_gripper_ = clampGripper(git->second);
      sendGripperCommand(gripper_duration_s_);
      RCLCPP_INFO(
        get_logger(),
        "Moving to preset '%s': [%.3f, %.3f, %.3f, %.3f] rad + gripper=%.4f m (max_delta=%.1f deg, %.2f s)",
        name.c_str(), target_arm_[0], target_arm_[1], target_arm_[2], target_arm_[3],
        target_gripper_, max_delta * 180.0 / M_PI, move_s);
    } else {
      RCLCPP_INFO(
        get_logger(),
        "Moving to preset '%s': [%.3f, %.3f, %.3f, %.3f] rad (max_delta=%.1f deg, %.2f s @ %.2f rad/s)",
        name.c_str(), target_arm_[0], target_arm_[1], target_arm_[2], target_arm_[3],
        max_delta * 180.0 / M_PI, move_s, preset_max_vel_rad_s_);
    }
    sendArmCommand(move_s);

    const double total_wait = std::max(move_s, has_grip ? gripper_duration_s_ : 0.0) + 0.3;
    const auto wait_end = std::chrono::steady_clock::now() +
      std::chrono::duration<double>(total_wait);
    while (rclcpp::ok() && std::chrono::steady_clock::now() < wait_end) {
      exec.spin_some();
      std::this_thread::sleep_for(30ms);
    }
    return 0;
  }

  void syncTargetsToMeasured()
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    for (size_t j = 0; j < 4; ++j) {
      target_arm_[j] = clampArm(j, meas_arm_[j]);
    }
    target_gripper_ = clampGripper(meas_gripper_);
  }

  void printBanner() const
  {
    std::cout << "\n==============================================================\n"
              << " Factrio OpenMANIPULATOR-X Arm Jog (C++ + Wrist D435 HUD)\n"
              << "--------------------------------------------------------------\n"
              << "  1 ~ 4   : 관절 선택 (joint1 ~ joint4)\n"
              << "  5       : 그리퍼 선택 (gripper_left_joint)\n"
              << "  + / -   : 선택 축 +이동 / -이동 (방향키 ↑ / ↓ 가능)\n"
              << "  [ / ]   : 이동량(step) 감소 / 증가\n"
              << "  h/t/f/x/l : 프리셋 이동 (h:home, t:standby, f:forward, x:flat, l:look)\n"
              << "  o / c   : 그리퍼 열기(open) / 닫기(close)\n"
              << "  r       : 현재 실측 관절값(/joint_states)으로 목표 동기화\n"
              << "  s       : 현재 목표 자세(cmd)를 프리셋(h/t/f/x/l)에 저장 (jog.yaml 반영)\n"
              << "  p       : 현재 자세 및 손끝/손목카메라 3D 위치 출력 (YAML 포맷 포함)\n"
              << "  q       : 종료 (카메라 창에서도 동일 단축키 사용 가능!)\n"
              << "==============================================================\n";
  }

  void printStatusLine()
  {
    std::array<double, 4> meas{};
    double meas_g = 0.0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      meas = meas_arm_;
      meas_g = meas_gripper_;
    }

    const std::string sel_name = (selected_axis_ < 4) ? arm_joints_[selected_axis_] : gripper_joint_;
    const double step_val = step_presets_[step_idx_];
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "\r[축:" << sel_name << " | step:" << step_val << " rad ("
        << std::setprecision(1) << (step_val * 180.0 / M_PI) << " deg)] "
        << std::setprecision(3)
        << "cmd=[" << target_arm_[0] << ", " << target_arm_[1] << ", "
        << target_arm_[2] << ", " << target_arm_[3] << "] "
        << "meas=[" << meas[0] << ", " << meas[1] << ", "
        << meas[2] << ", " << meas[3] << "] "
        << "grip=" << target_gripper_ << "/" << meas_g << "m   ";
    std::cout << oss.str() << std::flush;
  }

  void printSnapshotYaml()
  {
    std::array<double, 4> meas{};
    double meas_g = 0.0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      meas = meas_arm_;
      meas_g = meas_gripper_;
    }
    const EndEffectorPose ee_cmd = computeEndEffectorFk(target_arm_);
    const EndEffectorPose ee_meas = computeEndEffectorFk(meas);
    const EndEffectorPose cam_meas = computeWristCameraFk(meas);

    std::cout << "\n\n--- 현재 자세 및 손끝/손목카메라 위치 (/joint_states, base_link 기준) ---\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  cmd [rad] : [" << target_arm_[0] << ", " << target_arm_[1] << ", "
              << target_arm_[2] << ", " << target_arm_[3] << "]\n";
    std::cout << "  meas[rad] : [" << meas[0] << ", " << meas[1] << ", "
              << meas[2] << ", " << meas[3] << "]  gripper: " << meas_g << " m\n";
    std::cout << std::setprecision(1);
    std::cout << "  meas[deg] : [" << (meas[0] * 180.0 / M_PI) << ", "
              << (meas[1] * 180.0 / M_PI) << ", "
              << (meas[2] * 180.0 / M_PI) << ", "
              << (meas[3] * 180.0 / M_PI) << "]  손끝pitch: "
              << (ee_meas.pitch_rad * 180.0 / M_PI) << " deg\n";
    std::cout << "  손끝[mm]  : cmd=[" << (ee_cmd.x_m * 1000.0) << ", "
              << (ee_cmd.y_m * 1000.0) << ", " << (ee_cmd.z_m * 1000.0) << "]  meas=["
              << (ee_meas.x_m * 1000.0) << ", " << (ee_meas.y_m * 1000.0) << ", "
              << (ee_meas.z_m * 1000.0) << "]  처짐(meas-cmd)=["
              << ((ee_meas.x_m - ee_cmd.x_m) * 1000.0) << ", "
              << ((ee_meas.y_m - ee_cmd.y_m) * 1000.0) << ", "
              << ((ee_meas.z_m - ee_cmd.z_m) * 1000.0) << "] mm\n";
    std::cout << "  D435[mm]  : meas=[" << (cam_meas.x_m * 1000.0) << ", "
              << (cam_meas.y_m * 1000.0) << ", " << (cam_meas.z_m * 1000.0)
              << "]  하향시선각: " << (cam_meas.pitch_rad * 180.0 / M_PI) << " deg\n";
    std::cout << std::setprecision(4);
    std::cout << "  YAML(cmd) : pose_custom: [" << target_arm_[0] << ", " << target_arm_[1] << ", "
              << target_arm_[2] << ", " << target_arm_[3] << "]\n\n";
  }

  void applyPresetInteractive(const std::string & name)
  {
    auto it = presets_.find(name);
    if (it == presets_.end() || it->second.size() != 4) {
      return;
    }
    for (size_t j = 0; j < 4; ++j) {
      target_arm_[j] = clampArm(j, it->second[j]);
    }
    double max_delta = 0.0;
    const double move_s = computePresetDuration(target_arm_, &max_delta);
    const auto git = preset_grippers_.find(name);
    const bool has_grip = (git != preset_grippers_.end() && git->second > -1.0);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "\n-> Preset '" << name << "' 전송 (max Δ="
        << std::setprecision(1) << (max_delta * 180.0 / M_PI) << " deg, "
        << std::setprecision(2) << move_s << "s";
    if (has_grip) {
      target_gripper_ = clampGripper(git->second);
      sendGripperCommand(gripper_duration_s_);
      oss << ", grip=" << std::setprecision(4) << target_gripper_ << "m";
    }
    oss << ")\n";
    std::cout << oss.str();
    sendArmCommand(move_s);
  }

  void promptSaveSlot()
  {
    awaiting_save_slot_ = true;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "\n[프리셋 저장] 현재 목표 cmd=["
        << target_arm_[0] << ", " << target_arm_[1] << ", "
        << target_arm_[2] << ", " << target_arm_[3]
        << "] + grip=" << target_gripper_
        << "m 를 어디에 저장할까요? (h:home / t:standby / f:forward / x:flat / l:look / 그 외:취소)\n";
    std::cout << oss.str() << std::flush;
  }

  bool savePresetToYaml(const std::string & name)
  {
    presets_[name] = {target_arm_[0], target_arm_[1], target_arm_[2], target_arm_[3]};
    preset_grippers_[name] = target_gripper_;

    std::ostringstream arr_oss, grip_oss;
    arr_oss << std::fixed << std::setprecision(4)
            << "[" << target_arm_[0] << ", " << target_arm_[1] << ", "
            << target_arm_[2] << ", " << target_arm_[3] << "]";
    grip_oss << std::fixed << std::setprecision(4) << target_gripper_;
    const std::string arr_str = arr_oss.str();
    const std::string grip_str = grip_oss.str();

    if (save_yaml_path_.empty()) {
      std::cout << "\n-> 현재 세션 메모리에 '" << name << "' 반영됨: " << arr_str
                << ", grip=" << grip_str << "m"
                << " (주의: jog.yaml 경로를 찾지 못해 파일 저장은 생략됨)\n";
      return false;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path resolved = fs::weakly_canonical(fs::path(save_yaml_path_), ec);
    const fs::path yaml_path = ec ? fs::path(save_yaml_path_) : resolved;

    std::ifstream in(yaml_path);
    if (!in.is_open()) {
      std::cout << "\n-> [오류] YAML 파일을 열 수 없음: " << yaml_path.string() << "\n";
      return false;
    }

    const std::string key = "pose_" + name;
    const std::string grip_key = "pose_" + name + "_gripper";
    std::vector<std::string> lines;
    std::string line;
    bool replaced = false;
    bool grip_replaced = false;
    size_t insert_after_idx = 0;
    size_t pose_line_idx = 0;
    bool found_params_block = false;

    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      const size_t first = line.find_first_not_of(" \t");
      if (first != std::string::npos) {
        const std::string trimmed = line.substr(first);
        if (trimmed.rfind("ros__parameters:", 0) == 0) {
          found_params_block = true;
          insert_after_idx = lines.size() + 1;
        } else if (trimmed.rfind("pose_", 0) == 0) {
          insert_after_idx = lines.size() + 1;
        }
        if (trimmed.rfind(key + ":", 0) == 0) {
          const std::string indent = line.substr(0, first);
          std::string trailing_comment;
          const size_t close_bracket = line.find(']', first);
          if (close_bracket != std::string::npos) {
            const size_t hash_pos = line.find('#', close_bracket + 1);
            if (hash_pos != std::string::npos) {
              const size_t pre_ws = line.find_last_not_of(" \t", hash_pos - 1);
              const size_t comment_start = (pre_ws != std::string::npos && pre_ws >= close_bracket) ?
                (pre_ws + 1) : hash_pos;
              trailing_comment = line.substr(comment_start);
            }
          }
          line = indent + key + ": " + arr_str + trailing_comment;
          replaced = true;
          pose_line_idx = lines.size() + 1;
        } else if (trimmed.rfind(grip_key + ":", 0) == 0) {
          const std::string indent = line.substr(0, first);
          line = indent + grip_key + ": " + grip_str;
          grip_replaced = true;
        }
      }
      lines.push_back(line);
    }
    in.close();

    if (!replaced) {
      const std::string new_line = "    " + key + ": " + arr_str;
      if (found_params_block && insert_after_idx <= lines.size()) {
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insert_after_idx), new_line);
        pose_line_idx = insert_after_idx + 1;
      } else {
        lines.push_back(new_line);
        pose_line_idx = lines.size();
      }
    }
    if (!grip_replaced) {
      const std::string new_grip_line = "    " + grip_key + ": " + grip_str;
      if (pose_line_idx > 0 && pose_line_idx <= lines.size()) {
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(pose_line_idx), new_grip_line);
      } else {
        lines.push_back(new_grip_line);
      }
    }

    std::ofstream out(yaml_path, std::ios::trunc);
    if (!out.is_open()) {
      std::cout << "\n-> [오류] YAML 파일 쓰기 실패: " << yaml_path.string() << "\n";
      return false;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
      out << lines[i] << "\n";
    }
    out.flush();
    if (!out.good()) {
      std::cout << "\n-> [오류] YAML 파일 저장 중 입출력 오류 발생: " << yaml_path.string() << "\n";
      return false;
    }

    const char key_hint = (name == "standby") ? 't' : ((name == "flat") ? 'x' : name[0]);
    std::cout << "\n-> '" << key << "' 저장 완료: " << arr_str << " + grip=" << grip_str << "m"
              << "\n   파일: " << yaml_path.string()
              << " (재실행 없이 지금 바로 '" << key_hint << "' 키에서도 적용됨)\n";
    return true;
  }

  void stepSelected(int sign)
  {
    if (selected_axis_ < 4) {
      const double step = step_presets_[step_idx_] * static_cast<double>(sign);
      const double unclamped = target_arm_[selected_axis_] + step;
      const double clamped = clampArm(selected_axis_, unclamped);
      target_arm_[selected_axis_] = clamped;
      sendArmCommand(jog_duration_s_);
    } else {
      const double step = gripper_step_m_ * static_cast<double>(sign);
      target_gripper_ = clampGripper(target_gripper_ + step);
      sendGripperCommand(jog_duration_s_);
    }
  }

  int readKeyNonBlocking()
  {
    fd_set set;
    FD_ZERO(&set);
    FD_SET(STDIN_FILENO, &set);
    int max_fd = STDIN_FILENO;
    if (key_fifo_fd_ >= 0) {
      FD_SET(key_fifo_fd_, &set);
      max_fd = std::max(max_fd, key_fifo_fd_);
    }
    timeval tv{0, 20000};  // 20 ms
    const int rv = select(max_fd + 1, &set, nullptr, nullptr, &tv);
    if (rv <= 0) {
      return -1;
    }
    if (key_fifo_fd_ >= 0 && FD_ISSET(key_fifo_fd_, &set)) {
      unsigned char fch = 0;
      if (::read(key_fifo_fd_, &fch, 1) == 1) {
        return static_cast<int>(fch);
      }
    }
    if (!FD_ISSET(STDIN_FILENO, &set)) {
      return -1;
    }
    unsigned char ch = 0;
    if (::read(STDIN_FILENO, &ch, 1) != 1) {
      return -1;
    }
    if (ch == 27) {  // Escape sequence (arrow keys)
      unsigned char seq[2] = {0, 0};
      fd_set esc_set;
      FD_ZERO(&esc_set);
      FD_SET(STDIN_FILENO, &esc_set);
      timeval esc_tv{0, 5000};
      if (select(STDIN_FILENO + 1, &esc_set, nullptr, nullptr, &esc_tv) > 0 &&
        ::read(STDIN_FILENO, &seq[0], 1) == 1 && seq[0] == '[')
      {
        if (::read(STDIN_FILENO, &seq[1], 1) == 1) {
          if (seq[1] == 'A') {
            return '+';  // Up arrow
          }
          if (seq[1] == 'B') {
            return '-';  // Down arrow
          }
        }
        return -1;
      }
      return 27;  // Bare Esc
    }
    return static_cast<int>(ch);
  }

  int runInteractiveLoop(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    RawTerminalGuard term_guard;
    if (!term_guard.active()) {
      RCLCPP_ERROR(
        get_logger(),
        "Interactive jog requires a TTY stdin. Run directly with `ros2 run` or the `jog` shortcut.");
      return 1;
    }

    if (!key_fifo_path_.empty()) {
      key_fifo_fd_ = ::open(key_fifo_path_.c_str(), O_RDWR | O_NONBLOCK);
    }

    printBanner();
    printStatusLine();

    while (rclcpp::ok()) {
      exec.spin_some();
      const int key = readKeyNonBlocking();
      if (key < 0) {
        continue;
      }

      if (awaiting_save_slot_) {
        awaiting_save_slot_ = false;
        if (key == 3) {  // Ctrl+C
          std::cout << "\n조그 종료.\n";
          break;
        } else if (key == 'h' || key == 'H') {
          savePresetToYaml("home");
        } else if (key == 't' || key == 'T') {
          savePresetToYaml("standby");
        } else if (key == 'f' || key == 'F') {
          savePresetToYaml("forward");
        } else if (key == 'x' || key == 'X') {
          savePresetToYaml("flat");
        } else if (key == 'l' || key == 'L') {
          savePresetToYaml("look");
        } else {
          std::cout << "\n-> 프리셋 저장 취소.\n";
        }
        printStatusLine();
        continue;
      }

      if (key == 'q' || key == 'Q' || key == 3) {  // q or Ctrl+C
        std::cout << "\n조그 종료.\n";
        break;
      } else if (key >= '1' && key <= '4') {
        selected_axis_ = static_cast<size_t>(key - '1');
      } else if (key == '5') {
        selected_axis_ = 4;
      } else if (key == '+' || key == '=') {
        stepSelected(+1);
      } else if (key == '-' || key == '_') {
        stepSelected(-1);
      } else if (key == '[' && step_idx_ > 0) {
        --step_idx_;
      } else if (key == ']' && step_idx_ + 1 < step_presets_.size()) {
        ++step_idx_;
      } else if (key == 'h' || key == 'H') {
        applyPresetInteractive("home");
      } else if (key == 't' || key == 'T') {
        applyPresetInteractive("standby");
      } else if (key == 'f' || key == 'F') {
        applyPresetInteractive("forward");
      } else if (key == 'x' || key == 'X') {
        applyPresetInteractive("flat");
      } else if (key == 'l' || key == 'L') {
        applyPresetInteractive("look");
      } else if (key == 'o' || key == 'O') {
        target_gripper_ = clampGripper(gripper_open_m_);
        sendGripperCommand(gripper_duration_s_);
      } else if (key == 'c' || key == 'C') {
        target_gripper_ = clampGripper(gripper_closed_m_);
        sendGripperCommand(gripper_duration_s_);
      } else if (key == 'r' || key == 'R') {
        syncTargetsToMeasured();
        std::cout << "\n-> 실측 관절값으로 목표 동기화 완료.\n";
      } else if (key == 's' || key == 'S') {
        promptSaveSlot();
        continue;
      } else if (key == 'p' || key == 'P') {
        printSnapshotYaml();
      }

      printStatusLine();
    }
    if (key_fifo_fd_ >= 0) {
      ::close(key_fifo_fd_);
      key_fifo_fd_ = -1;
    }
    return 0;
  }

  std::vector<std::string> arm_joints_;
  std::string gripper_joint_;
  std::vector<double> lower_limits_;
  std::vector<double> upper_limits_;
  double safety_margin_{0.03};
  std::vector<double> gripper_limits_;
  double gripper_open_m_{0.019};
  double gripper_closed_m_{-0.010};
  std::vector<double> step_presets_;
  size_t step_idx_{2};
  double gripper_step_m_{0.002};
  double jog_duration_s_{0.25};
  double preset_max_vel_rad_s_{1.20};
  double preset_accel_margin_s_{0.35};
  double preset_min_duration_s_{0.50};
  double preset_max_duration_s_{4.00};
  double preset_duration_s_{0.0};
  double gripper_duration_s_{0.8};
  std::map<std::string, std::vector<double>> presets_;
  std::map<std::string, double> preset_grippers_;
  std::string preset_mode_;
  std::string save_yaml_path_;
  std::string key_fifo_path_;
  int key_fifo_fd_{-1};

  std::mutex state_mutex_;
  std::map<std::string, double> latest_positions_;
  std::array<double, 4> meas_arm_{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> target_arm_{0.0, 0.0, 0.0, 0.0};
  double meas_gripper_{0.0};
  double target_gripper_{0.0};
  bool has_initial_state_{false};
  bool awaiting_save_slot_{false};
  size_t selected_axis_{0};

  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr gripper_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr js_sub_;
};

}  // namespace factrio_manipulation

int main(int argc, char ** argv)
{
  const std::string cli_yaml_path = factrio_manipulation::detectDefaultYamlPath(argc, argv);
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    auto node = std::make_shared<factrio_manipulation::ArmJogNode>(cli_yaml_path);
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    code = node->run(exec);
  } catch (const std::exception & e) {
    std::cerr << "arm_jog_node error: " << e.what() << "\n";
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
