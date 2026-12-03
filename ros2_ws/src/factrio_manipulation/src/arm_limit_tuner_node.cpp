#include <termios.h>
#include <unistd.h>
#include <sys/select.h>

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
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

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

int32_t radToDxlTick(double rad)
{
  return static_cast<int32_t>(std::lround(rad * 2048.0 / M_PI)) + 2048;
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

struct SweepSpec
{
  std::string label;
  std::string watch_note;
  size_t axis{0};
  int dir{-1};  // -1 = lower limit, +1 = upper limit
  std::array<double, 4> neutral_q{0.0, 0.0, 0.0, 0.0};
  double hard_cap_rad{0.0};
};

struct LimitResult
{
  std::string joint_name;
  int dir{0};
  bool measured{false};
  double limit_rad{0.0};
  int32_t limit_tick{2048};
  std::string reason{"SKIPPED"};
};

struct TraceRow
{
  double t_s{0.0};
  std::string stage;
  double cmd_val{0.0};
  double meas_val{0.0};
  std::string unit;
};

bool replaceBracketLineInYaml(
  const std::filesystem::path & yaml_path, const std::string & key, const std::string & arr_str)
{
  std::ifstream in(yaml_path);
  if (!in.is_open()) {
    return false;
  }
  std::vector<std::string> lines;
  std::string line;
  bool replaced = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const size_t first = line.find_first_not_of(" \t");
    if (first != std::string::npos) {
      const std::string trimmed = line.substr(first);
      if (trimmed.rfind(key + ":", 0) == 0) {
        const std::string indent = line.substr(0, first);
        line = indent + key + ": " + arr_str;
        replaced = true;
      }
    }
    lines.push_back(line);
  }
  in.close();
  if (!replaced) {
    return false;
  }
  std::ofstream out(yaml_path, std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  for (const auto & l : lines) {
    out << l << "\n";
  }
  out.flush();
  return out.good();
}

bool replaceScalarLineInYaml(
  const std::filesystem::path & yaml_path, const std::string & key, const std::string & val_str)
{
  std::ifstream in(yaml_path);
  if (!in.is_open()) {
    return false;
  }
  std::vector<std::string> lines;
  std::string line;
  bool replaced = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const size_t first = line.find_first_not_of(" \t");
    if (first != std::string::npos) {
      const std::string trimmed = line.substr(first);
      if (trimmed.rfind(key + ":", 0) == 0) {
        const std::string indent = line.substr(0, first);
        line = indent + key + ": " + val_str;
        replaced = true;
      }
    }
    lines.push_back(line);
  }
  in.close();
  if (!replaced) {
    return false;
  }
  std::ofstream out(yaml_path, std::ios::trunc);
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

class ArmLimitTunerNode : public rclcpp::Node
{
public:
  ArmLimitTunerNode()
  : Node("arm_limit_tuner_node")
  {
    const auto arm_topic = declare_parameter<std::string>(
      "arm_controller_topic", "/arm_controller/joint_trajectory");
    const auto grip_topic = declare_parameter<std::string>(
      "gripper_controller_topic", "/gripper_controller/joint_trajectory");
    const auto js_topic = declare_parameter<std::string>("joint_states_topic", "/joint_states");

    arm_joints_ = declare_parameter<std::vector<std::string>>(
      "arm_joints", {"joint1", "joint2", "joint3", "joint4"});
    gripper_joint_ = declare_parameter<std::string>("gripper_joint", "gripper_left_joint");

    step_rad_ = std::clamp(declare_parameter<double>("step_rad", 0.025), 0.005, 0.08);
    step_period_s_ = std::clamp(declare_parameter<double>("step_period_s", 0.18), 0.08, 0.60);
    stall_gap_rad_ = std::clamp(declare_parameter<double>("stall_gap_rad", 0.065), 0.040, 0.25);
    stall_move_eps_rad_ = std::clamp(
      declare_parameter<double>("stall_move_eps_rad", 0.004), 0.001, 0.02);
    start_stage_ = std::clamp<int>(
      static_cast<int>(declare_parameter<int64_t>("start_stage", 1)), 1, 9);
    end_stage_ = std::clamp<int>(
      static_cast<int>(declare_parameter<int64_t>("end_stage", 9)), start_stage_, 9);

    log_dir_ = declare_parameter<std::string>("log_dir", "logs");
    jog_yaml_path_ = declare_parameter<std::string>("jog_yaml_path", "");
    tuner_yaml_path_ = declare_parameter<std::string>("tuner_yaml_path", "");

    arm_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(arm_topic, 10);
    grip_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(grip_topic, 10);
    js_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      js_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {onJointState(msg);});
  }

  int run(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    RawTerminalGuard term_guard;
    if (!term_guard.active()) {
      RCLCPP_ERROR(get_logger(), "arm_limit_tuner_node requires an interactive TTY (`alimit`).");
      return 1;
    }

    if (!waitForJointStates(exec, 5.0)) {
      RCLCPP_ERROR(
        get_logger(), "Timed out waiting for /joint_states. Run hardware bringup (`br`) first.");
      return 1;
    }
    waitForSubscribers(exec, 3.0);

    t0_ = std::chrono::steady_clock::now();
    printBanner();

    const std::vector<SweepSpec> sweeps = {
      {"joint1 (-) 우회전 하한", "몸통 데이지체인 선 + 손목 D435 USB-C 케이블 당김 시 [Space]!",
        0, -1, {0.0, -1.05, 1.05, 0.0}, -3.1416},
      {"joint1 (+) 좌회전 상한", "몸통 데이지체인 선 + 손목 D435 USB-C 케이블 당김 시 [Space]!",
        0, +1, {0.0, -1.05, 1.05, 0.0}, +3.1416},
      {"joint2 (-) 어깨 뒤로 접기 하한", "손목 D435/브래킷 및 후방 배선 간섭 시 [Space]!",
        1, -1, {0.0, -1.20, 1.45, 0.55}, -2.22},
      {"joint2 (+) 어깨 앞으로 숙이기 상한", "라이다(LDS) 상단 간격 및 D435 선 확인 (간섭 전 [Space]!)",
        1, +1, {0.0, 0.55, -0.88, -1.05}, +1.58},
      {"joint3 (-) 팔꿈치 위로 펴기 하한", "팔꿈치 스토퍼/EEPROM 도달 시 자동 정지 후 즉시 복귀 (간섭 전 [Space]!)",
        2, -1, {0.0, -0.25, 0.05, 0.0}, -1.55},
      {"joint3 (+) 팔꿈치 아래로 접기 상한", "전완 브래킷 및 D435 USB-C 배선 간섭 시 [Space]!",
        2, +1, {0.0, -1.15, 0.45, -0.45}, +1.68},
      {"joint4 (-) 손목 위로 들기 하한 [주의: 손목 D435 브래킷!]",
        "손목 위 PLA D435 브래킷이 전완(link4)에 닿기 직전에 [Space]를 누르세요! (상한캡 -1.30r)",
        3, -1, {0.0, -0.65, 0.35, 0.0}, -1.30},
      {"joint4 (+) 손목 아래로 꺾기 상한", "그리퍼 브리지 선 + D435 USB-C 케이블 당김 시 [Space]!",
        3, +1, {0.0, -0.65, 0.35, 0.0}, +1.97}
    };

    bool quit_requested = false;
    bool overload_aborted = false;
    const size_t sweep_end = std::min(sweeps.size(), static_cast<size_t>(end_stage_));
    for (size_t idx = static_cast<size_t>(start_stage_ - 1); idx < sweep_end; ++idx) {
      if (!runJointSweep(
          exec, idx + 1, sweeps.size() + 1, sweeps[idx], quit_requested, overload_aborted))
      {
        break;
      }
      if (quit_requested || overload_aborted) {
        break;
      }
    }

    if (overload_aborted) {
      return 2;
    }

    if (!quit_requested && end_stage_ >= 9) {
      runGripperProbe(exec, sweeps.size() + 1, sweeps.size() + 1);
    }

    // Return safely to standby
    std::cout << "\n-> 측정 종료: 안전 대기 자세(standby)로 복귀 중 (2.5s)...\n";
    const std::array<double, 4> standby_q{0.0, -1.95, 1.45, 0.55};
    sendArm(standby_q, 2.5);
    spinWait(exec, 2.7);

    exportAndSummarize(exec);
    return 0;
  }

private:
  void onJointState(const sensor_msgs::msg::JointState::ConstSharedPtr & msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      pos_map_[msg->name[i]] = msg->position[i];
    }
    bool ok = true;
    for (size_t j = 0; j < 4; ++j) {
      auto it = pos_map_.find(arm_joints_[j]);
      if (it == pos_map_.end()) {
        ok = false;
        break;
      }
      meas_q_[j] = it->second;
    }
    auto git = pos_map_.find(gripper_joint_);
    if (git != pos_map_.end()) {
      meas_grip_m_ = git->second;
    }
    if (ok) {
      has_js_ = true;
      ++js_seq_;
    }
  }

  bool waitForJointStates(rclcpp::executors::SingleThreadedExecutor & exec, double timeout_s)
  {
    const auto start = std::chrono::steady_clock::now();
    while (rclcpp::ok()) {
      exec.spin_some();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (has_js_) {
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

  void waitForSubscribers(rclcpp::executors::SingleThreadedExecutor & exec, double timeout_s)
  {
    const auto start = std::chrono::steady_clock::now();
    while (rclcpp::ok() &&
      (arm_pub_->get_subscription_count() == 0 || grip_pub_->get_subscription_count() == 0) &&
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < timeout_s)
    {
      exec.spin_some();
      std::this_thread::sleep_for(40ms);
    }
  }

  void sendArm(const std::array<double, 4> & q, double duration_s)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = arm_joints_;
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.assign(q.begin(), q.end());
    pt.time_from_start = toDurationMsg(duration_s);
    traj.points.push_back(pt);
    arm_pub_->publish(traj);
  }

  void sendGripper(double m, double duration_s)
  {
    trajectory_msgs::msg::JointTrajectory traj;
    traj.joint_names = {gripper_joint_};
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = {m};
    pt.time_from_start = toDurationMsg(duration_s);
    traj.points.push_back(pt);
    grip_pub_->publish(traj);
  }

  void flushInput()
  {
    unsigned char ch = 0;
    while (true) {
      fd_set set;
      FD_ZERO(&set);
      FD_SET(STDIN_FILENO, &set);
      timeval tv{0, 0};
      if (select(STDIN_FILENO + 1, &set, nullptr, nullptr, &tv) <= 0) {
        break;
      }
      if (::read(STDIN_FILENO, &ch, 1) != 1) {
        break;
      }
    }
  }

  int pollKey(int wait_ms)
  {
    fd_set set;
    FD_ZERO(&set);
    FD_SET(STDIN_FILENO, &set);
    timeval tv{wait_ms / 1000, (wait_ms % 1000) * 1000};
    if (select(STDIN_FILENO + 1, &set, nullptr, nullptr, &tv) <= 0) {
      return -1;
    }
    unsigned char ch = 0;
    if (::read(STDIN_FILENO, &ch, 1) != 1) {
      return -1;
    }
    return static_cast<int>(ch);
  }

  int waitKeyBlocking(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    flushInput();
    while (rclcpp::ok()) {
      exec.spin_some();
      const int k = pollKey(25);
      if (k >= 0) {
        return k;
      }
    }
    return 3;
  }

  void spinWait(rclcpp::executors::SingleThreadedExecutor & exec, double seconds)
  {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (rclcpp::ok() && std::chrono::steady_clock::now() < end) {
      exec.spin_some();
      std::this_thread::sleep_for(20ms);
    }
  }

  double elapsedSec() const
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
  }

  void printBanner() const
  {
    std::cout << "\n==============================================================================\n"
              << " Factrio 실물 하드웨어 관절 · 그리퍼 한계 측정기 (`alimit`)\n"
              << "------------------------------------------------------------------------------\n"
              << "  * 동작 방식:\n"
              << "    1) 각 관절마다 충돌 없는 안전 중립 자세로 먼저 이동합니다.\n"
              << "    2) [Enter]를 누르면 약 8 deg/s 저속으로 한계 방향 탐색을 시작합니다.\n"
              << "    3) EEPROM/스토퍼 도달 시 자동 정지하며, 배선(케이블)이 당겨지거나\n"
              << "       라이다·차체에 가까워지면 [Space]를 누르는 즉시 그 자리에서 멈춰 기록합니다!\n"
              << "==============================================================================\n";
  }

  bool runJointSweep(
    rclcpp::executors::SingleThreadedExecutor & exec,
    size_t stage_num,
    size_t total_stages,
    const SweepSpec & spec,
    bool & quit_requested,
    bool & overload_aborted)
  {
    LimitResult res;
    res.joint_name = arm_joints_[spec.axis];
    res.dir = spec.dir;

    std::cout << "\n------------------------------------------------------------------------------\n"
              << " [" << stage_num << "/" << total_stages << "] " << spec.label << "\n"
              << "  주의: " << spec.watch_note << "\n"
              << "  -> 안전 준비 자세로 이동 중...\n";

    sendArm(spec.neutral_q, 2.6);
    spinWait(exec, 2.9);

    // Verify all 4 joints actually moved near neutral_q (detect Dynamixel Overload torque-off!)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t j = 0; j < 4; ++j) {
        const double err = std::abs(meas_q_[j] - spec.neutral_q[j]);
        if (err > 0.32) {
          std::cerr << "\n[긴급 중단] " << arm_joints_[j]
                    << " 모터가 준비 자세로 이동하지 못했습니다! (현재="
                    << std::fixed << std::setprecision(3) << meas_q_[j]
                    << "r, 목표=" << spec.neutral_q[j] << "r)\n"
                    << "  -> 원인: 다이나믹셀 과부하 보호(Overload Shutdown, 빨간불 깜빡임)로 토크가 풀린 상태입니다.\n"
                    << "  -> 복구: 1) 손으로 팔을 가볍게 받친 채 OpenCR 전원 스위치 OFF -> 2초 후 ON\n"
                    << "           2) OpenCR RESET 버튼 누르기 ('띠-리-링~')\n"
                    << "           3) 터미널 1에서 `sbr --restart`\n"
                    << "           4) 이어서 측정하려면 `alimit -p start_stage:=" << stage_num << "`\n";
          overload_aborted = true;
          return false;
        }
      }
    }

    std::cout << "  준비 완료! [Enter]: 저속 탐색 시작 | [s]: 건너뛰기 | [q]: 종료 > " << std::flush;
    while (rclcpp::ok()) {
      const int k = waitKeyBlocking(exec);
      if (k == 'q' || k == 'Q' || k == 3) {
        std::cout << "종료 요청\n";
        quit_requested = true;
        return true;
      }
      if (k == 's' || k == 'S') {
        std::cout << "건너뜀\n";
        results_.push_back(res);
        return true;
      }
      if (k == '\r' || k == '\n' || k == ' ') {
        std::cout << "탐색 시작! (배선/간섭 시 [Space] 즉시 정지)\n";
        break;
      }
    }

    flushInput();
    std::array<double, 4> cmd_q = spec.neutral_q;
    uint64_t last_seq = 0;
    double cur_meas = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cur_meas = meas_q_[spec.axis];
      cmd_q[spec.axis] = cur_meas;
      last_seq = js_seq_;
    }

    std::vector<double> recent_meas;
    double recorded_rad = cur_meas;
    std::string stop_reason = "HARD_CAP_REACHED";

    while (rclcpp::ok()) {
      // Only advance command if it hasn't already led measured position by > stall_gap + 0.045 rad
      // (prevents runaway command steps during transient Wi-Fi packet loss)
      if (std::abs(cmd_q[spec.axis] - cur_meas) < (stall_gap_rad_ + 0.045)) {
        const double next_val = cmd_q[spec.axis] + static_cast<double>(spec.dir) * step_rad_;
        if ((spec.dir < 0 && next_val < spec.hard_cap_rad) ||
          (spec.dir > 0 && next_val > spec.hard_cap_rad))
        {
          stop_reason = "MAX_RANGE_CAP";
          break;
        }
        cmd_q[spec.axis] = next_val;
      }
      sendArm(cmd_q, step_period_s_);

      // Poll keys cleanly during step_period_s_
      bool user_stopped = false;
      const auto step_end =
        std::chrono::steady_clock::now() + std::chrono::duration<double>(step_period_s_);
      while (rclcpp::ok() && std::chrono::steady_clock::now() < step_end) {
        exec.spin_some();
        const int k = pollKey(15);
        if (k == ' ' || k == '\r' || k == '\n') {
          user_stopped = true;
          break;
        } else if (k == 'q' || k == 'Q' || k == 3) {
          quit_requested = true;
          user_stopped = true;
          break;
        }
      }

      double m_val = 0.0;
      uint64_t cur_seq = 0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        m_val = meas_q_[spec.axis];
        cur_seq = js_seq_;
      }
      cur_meas = m_val;
      recorded_rad = m_val;

      if (user_stopped) {
        // Back off 0.04 rad inward immediately so cable tension / stall current drops to zero
        cmd_q[spec.axis] = m_val - static_cast<double>(spec.dir) * 0.04;
        sendArm(cmd_q, 0.20);
        stop_reason = quit_requested ? "ABORTED" : "USER_STOP(케이블/간섭)";
        break;
      }

      // Skip stall evaluation if no fresh /joint_states packet arrived over Wi-Fi in this step!
      if (cur_seq == last_seq) {
        continue;
      }
      last_seq = cur_seq;

      recent_meas.push_back(m_val);
      trace_rows_.push_back({elapsedSec(), spec.label, cmd_q[spec.axis], m_val, "rad"});

      const double gap = std::abs(cmd_q[spec.axis] - m_val);
      std::cout << "\r    cmd=" << std::fixed << std::setprecision(4) << std::setw(7)
                << cmd_q[spec.axis] << " rad (" << std::setprecision(1) << std::setw(6)
                << (cmd_q[spec.axis] * 180.0 / M_PI) << " deg) | meas="
                << std::setprecision(4) << std::setw(7) << m_val << " rad ("
                << std::setprecision(1) << std::setw(6) << (m_val * 180.0 / M_PI)
                << " deg, tick=" << std::setw(4) << radToDxlTick(m_val)
                << ") | 오차=" << std::setprecision(3) << gap << "r   " << std::flush;

      // Auto stall / EEPROM clamp detection (5 fresh packets ~0.9s, gentle torque, Wi-Fi-safe via js_seq_)
      if (recent_meas.size() >= 5 && gap >= stall_gap_rad_) {
        const double moved_4 = std::abs(recent_meas.back() - recent_meas[recent_meas.size() - 5]);
        if (moved_4 <= stall_move_eps_rad_) {
          recorded_rad = m_val;
          // Immediately back off 0.06 rad from mechanical/EEPROM stop so overload never trips!
          cmd_q[spec.axis] = recorded_rad - static_cast<double>(spec.dir) * 0.06;
          sendArm(cmd_q, 0.30);
          spinWait(exec, 0.35);
          stop_reason = "AUTO_STOP(EEPROM/스토퍼)";
          break;
        }
      }
    }

    if (!quit_requested) {
      res.measured = true;
      res.limit_rad = recorded_rad;
      res.limit_tick = radToDxlTick(recorded_rad);
      res.reason = stop_reason;
      std::cout << "\n  => 기록 완료: " << std::fixed << std::setprecision(4) << res.limit_rad
                << " rad (" << std::setprecision(1) << (res.limit_rad * 180.0 / M_PI)
                << " deg, tick=" << res.limit_tick << ") [" << res.reason << "]\n";
      results_.push_back(res);
    }

    // Smoothly return to neutral pose immediately to relieve any joint/cable load
    sendArm(spec.neutral_q, 1.8);
    spinWait(exec, 1.9);
    return rclcpp::ok();
  }

  void runGripperProbe(
    rclcpp::executors::SingleThreadedExecutor & exec, size_t stage_num, size_t total_stages)
  {
    std::cout << "\n------------------------------------------------------------------------------\n"
              << " [" << stage_num << "/" << total_stages << "] 그리퍼 열림 / 빈손 닫힘 / 물품 파지 측정\n";

    const std::array<double, 4> look_front{0.0, -0.55, 0.55, 0.0};
    sendArm(look_front, 2.0);
    spinWait(exec, 2.1);

    std::cout << "  그리퍼 안에 아무 물품도 없는 상태에서 [Enter]를 누르세요 ([s]: 건너뛰기) > "
              << std::flush;
    const int k0 = waitKeyBlocking(exec);
    if (k0 == 's' || k0 == 'S' || k0 == 'q' || k0 == 'Q' || k0 == 3) {
      std::cout << "건너뜀\n";
      return;
    }

    std::cout << "\n  1) 최대 열림(0.020 m 명령) 측정 중...\n";
    sendGripper(0.020, 1.5);
    spinWait(exec, 2.0);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      grip_open_meas_m_ = meas_grip_m_;
    }
    trace_rows_.push_back({elapsedSec(), "gripper_open", 0.020, grip_open_meas_m_, "m"});
    std::cout << "     -> 최대 열림 실측: " << std::fixed << std::setprecision(4)
              << grip_open_meas_m_ << " m\n";

    std::cout << "  2) 빈손 완전 닫힘(-0.015 m 명령) 측정 중...\n";
    sendGripper(-0.015, 1.5);
    spinWait(exec, 2.2);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      grip_empty_closed_m_ = meas_grip_m_;
    }
    trace_rows_.push_back({elapsedSec(), "gripper_empty_close", -0.015, grip_empty_closed_m_, "m"});
    grip_measured_ = true;
    std::cout << "     -> 빈손 닫힘 실측: " << std::fixed << std::setprecision(4)
              << grip_empty_closed_m_ << " m\n";

    // Re-open for optional object grasp width test
    sendGripper(std::min(0.019, grip_open_meas_m_), 1.2);
    spinWait(exec, 1.4);

    std::cout << "\n  3) [선택] 가장 얇은 수거 물품(캔/페트병 등)을 손가락 사이에 대고 [Enter]를 누르면\n"
              << "     파지 실측값과 holding_threshold_m 기준값을 자동 계산합니다 ([s]: 생략) > "
              << std::flush;
    const int k1 = waitKeyBlocking(exec);
    if (k1 == '\r' || k1 == '\n' || k1 == ' ') {
      std::cout << "\n     물품 파지 중...\n";
      sendGripper(-0.012, 1.5);
      spinWait(exec, 2.2);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        grip_object_closed_m_ = meas_grip_m_;
      }
      grip_object_measured_ = true;
      trace_rows_.push_back(
        {elapsedSec(), "gripper_object_close", -0.012, grip_object_closed_m_, "m"});
      std::cout << "     -> 물품 파지 실측: " << std::fixed << std::setprecision(4)
                << grip_object_closed_m_ << " m\n";
      std::cout << "     물품을 빼실 수 있도록 그리퍼를 다시 엽니다...\n";
      sendGripper(std::min(0.019, grip_open_meas_m_), 1.2);
      spinWait(exec, 1.4);
    } else {
      std::cout << "생략\n";
    }
  }

  void exportAndSummarize(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    // Preserve already-measured wrist-D435 hardware limits when running a partial stage subset
    std::array<double, 4> lo{-3.1032, -2.0985, -0.9434, -1.1965};
    std::array<double, 4> hi{+3.0986, +1.5064, +1.5447, +1.9313};

    for (const auto & r : results_) {
      if (!r.measured) {
        continue;
      }
      for (size_t j = 0; j < 4; ++j) {
        if (r.joint_name == arm_joints_[j]) {
          if (r.dir < 0) {
            lo[j] = r.limit_rad;
          } else if (r.dir > 0) {
            hi[j] = r.limit_rad;
          }
        }
      }
    }

    const double rec_open_m = grip_measured_ ?
      std::max(0.005, grip_open_meas_m_ - 0.0005) : 0.0192;
    const double rec_closed_m = grip_measured_ ?
      (grip_empty_closed_m_ - 0.0020) : -0.0084;
    const double rec_hold_thresh_m = grip_object_measured_ ?
      0.5 * (grip_empty_closed_m_ + grip_object_closed_m_) :
      (grip_measured_ ? (grip_empty_closed_m_ + 0.0030) : -0.0034);

    namespace fs = std::filesystem;
    const std::string ts = makeTimestampTag();
    const fs::path folder(log_dir_);
    fs::create_directories(folder);

    const fs::path csv_latest = folder / "arm_limits_latest.csv";
    const fs::path csv_ts = folder / ("arm_limits_" + ts + ".csv");
    const fs::path yaml_latest = folder / "arm_limits_latest.yaml";
    const fs::path yaml_ts = folder / ("arm_limits_" + ts + ".yaml");

    auto writeCsv = [&](const fs::path & p) {
        std::ofstream f(p);
        f << "t_s,stage,cmd,meas,unit\n" << std::fixed << std::setprecision(5);
        for (const auto & row : trace_rows_) {
          f << row.t_s << ",\"" << row.stage << "\"," << row.cmd_val << ","
            << row.meas_val << "," << row.unit << "\n";
        }
      };

    auto formatArr4 = [](const std::array<double, 4> & a) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "[" << a[0] << ", " << a[1] << ", " << a[2] << ", " << a[3] << "]";
        return oss.str();
      };

    auto writeYaml = [&](const fs::path & p) {
        std::ofstream y(p);
        y << std::fixed << std::setprecision(4);
        y << "timestamp: \"" << ts << "\"\n";
        y << "measured_joint_limits:\n";
        y << "  lower_limits_rad: " << formatArr4(lo) << "\n";
        y << "  upper_limits_rad: " << formatArr4(hi) << "\n";
        y << "  recommended_safety_margin_rad: 0.0300\n";
        y << "details:\n";
        for (const auto & r : results_) {
          y << "  - joint: \"" << r.joint_name << "\"\n";
          y << "    direction: \"" << (r.dir < 0 ? "lower" : "upper") << "\"\n";
          y << "    measured: " << (r.measured ? "true" : "false") << "\n";
          y << "    limit_rad: " << r.limit_rad << "\n";
          y << "    limit_deg: " << (r.limit_rad * 180.0 / M_PI) << "\n";
          y << "    limit_tick: " << r.limit_tick << "\n";
          y << "    reason: \"" << r.reason << "\"\n";
        }
        y << "gripper:\n";
        y << "  measured: " << (grip_measured_ ? "true" : "false") << "\n";
        y << "  max_open_meas_m: " << grip_open_meas_m_ << "\n";
        y << "  empty_closed_meas_m: " << grip_empty_closed_m_ << "\n";
        y << "  object_closed_meas_m: " << grip_object_closed_m_ << "\n";
        y << "  recommended_gripper_open_m: " << rec_open_m << "\n";
        y << "  recommended_gripper_closed_m: " << rec_closed_m << "\n";
        y << "  recommended_holding_threshold_m: " << rec_hold_thresh_m << "\n";
      };

    writeCsv(csv_latest);
    writeCsv(csv_ts);
    writeYaml(yaml_latest);
    writeYaml(yaml_ts);

    std::cout << "\n==============================================================================\n"
              << " 실물 관절 · 그리퍼 한계 측정 요약 리포트\n"
              << "==============================================================================\n"
              << " 관절   | 하한(lower)               | 상한(upper)               | 비고\n"
              << "------------------------------------------------------------------------------\n";
    for (size_t j = 0; j < 4; ++j) {
      std::string lo_reason = "기본값", hi_reason = "기본값";
      for (const auto & r : results_) {
        if (r.measured && r.joint_name == arm_joints_[j]) {
          if (r.dir < 0) {
            lo_reason = r.reason;
          } else {
            hi_reason = r.reason;
          }
        }
      }
      std::cout << " " << std::left << std::setw(6) << arm_joints_[j] << std::right << " | "
                << std::fixed << std::setprecision(4) << std::setw(7) << lo[j] << "r ("
                << std::setprecision(1) << std::setw(6) << (lo[j] * 180.0 / M_PI) << "d) | "
                << std::setprecision(4) << std::setw(7) << hi[j] << "r ("
                << std::setprecision(1) << std::setw(6) << (hi[j] * 180.0 / M_PI) << "d) | "
                << lo_reason << " / " << hi_reason << "\n";
    }
    std::cout << "------------------------------------------------------------------------------\n"
              << " YAML 복사용:\n"
              << "   lower_limits_rad: " << formatArr4(lo) << "\n"
              << "   upper_limits_rad: " << formatArr4(hi) << "\n";
    if (grip_measured_) {
      std::cout << std::fixed << std::setprecision(4)
                << "   gripper_open_m: " << rec_open_m
                << "   (실측 최대 열림: " << grip_open_meas_m_ << " m)\n"
                << "   gripper_closed_m: " << rec_closed_m
                << "   (실측 빈손 닫힘: " << grip_empty_closed_m_ << " m)\n"
                << "   holding_threshold_m: " << rec_hold_thresh_m
                << (grip_object_measured_ ? "   (빈손-물품 중간값)\n" : "   (빈손+3mm 추정값)\n");
    }
    std::cout << "------------------------------------------------------------------------------\n"
              << " 로그 저장 완료:\n"
              << "   - " << yaml_latest.string() << "\n"
              << "   - " << yaml_ts.string() << "\n"
              << "   - " << csv_ts.string() << "\n"
              << "==============================================================================\n";

    if (!jog_yaml_path_.empty()) {
      std::cout << "\n측정된 lower_limits_rad / upper_limits_rad"
                << (grip_measured_ ? " / 그리퍼 값" : "")
                << "을 jog.yaml 및 arm_tuner.yaml에 바로 반영할까요? (y/n) > " << std::flush;
      const int ans = waitKeyBlocking(exec);
      std::cout << static_cast<char>(ans) << "\n";
      if (ans == 'y' || ans == 'Y') {
        const fs::path jpath(jog_yaml_path_);
        replaceBracketLineInYaml(jpath, "lower_limits_rad", formatArr4(lo));
        replaceBracketLineInYaml(jpath, "upper_limits_rad", formatArr4(hi));
        if (grip_measured_) {
          std::ostringstream o_oss, c_oss;
          o_oss << std::fixed << std::setprecision(4) << rec_open_m;
          c_oss << std::fixed << std::setprecision(4) << rec_closed_m;
          replaceScalarLineInYaml(jpath, "gripper_open_m", o_oss.str());
          replaceScalarLineInYaml(jpath, "gripper_closed_m", c_oss.str());
        }
        if (!tuner_yaml_path_.empty()) {
          const fs::path tpath(tuner_yaml_path_);
          replaceBracketLineInYaml(tpath, "lower_limits_rad", formatArr4(lo));
          replaceBracketLineInYaml(tpath, "upper_limits_rad", formatArr4(hi));
        }
        std::cout << "-> jog.yaml / arm_tuner.yaml 반영 완료!\n";
      }
    }
  }

  std::vector<std::string> arm_joints_;
  std::string gripper_joint_;
  double step_rad_{0.025};
  double step_period_s_{0.18};
  double stall_gap_rad_{0.110};
  double stall_move_eps_rad_{0.004};
  int start_stage_{1};
  int end_stage_{9};
  std::string log_dir_;
  std::string jog_yaml_path_;
  std::string tuner_yaml_path_;

  std::mutex mutex_;
  std::map<std::string, double> pos_map_;
  std::array<double, 4> meas_q_{0.0, 0.0, 0.0, 0.0};
  double meas_grip_m_{0.0};
  bool has_js_{false};
  uint64_t js_seq_{0};

  std::chrono::steady_clock::time_point t0_;
  std::vector<LimitResult> results_;
  std::vector<TraceRow> trace_rows_;
  bool grip_measured_{false};
  bool grip_object_measured_{false};
  double grip_open_meas_m_{0.019};
  double grip_empty_closed_m_{-0.010};
  double grip_object_closed_m_{0.0};

  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr grip_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr js_sub_;
};

}  // namespace factrio_manipulation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    auto node = std::make_shared<factrio_manipulation::ArmLimitTunerNode>();
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    code = node->run(exec);
  } catch (const std::exception & e) {
    std::cerr << "arm_limit_tuner_node error: " << e.what() << "\n";
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
