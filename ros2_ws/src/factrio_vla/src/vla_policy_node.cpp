// PA18 operator-only policy. No motion on startup.
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/msg/float64_values.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

#include "factrio_vla/arm_safety.hpp"
#include "factrio_vla/http_client.hpp"

namespace
{

using namespace std::chrono_literals;
using factrio_vla::Joints;
using FJT = control_msgs::action::FollowJointTrajectory;
using GoalHandle = rclcpp_action::ClientGoalHandle<FJT>;
using Steady = std::chrono::steady_clock;
using json = nlohmann::json;

std::atomic<bool> g_signal{false};
void on_signal(int) {g_signal = true;}

const std::vector<std::string> kArmJoints{"joint1", "joint2", "joint3", "joint4"};

class StopRequested : public std::runtime_error
{
public:
  StopRequested() : std::runtime_error("중지 요청") {}
};

// st·jog·esc와 같은 팔 동작 잠금. 다른 팔 명령이 돌고 있으면 바로 실패한다.
class MotionLock
{
public:
  explicit MotionLock(const std::string & path)
  {
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd_ < 0) {throw std::runtime_error("팔 동작 잠금 파일을 열 수 없음: " + path);}
    if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      ::close(fd_);
      throw std::runtime_error("다른 팔 동작(st·jog 등)이 실행 중이야. 끝난 뒤 다시 시작해.");
    }
  }
  ~MotionLock() {::close(fd_);}
  MotionLock(const MotionLock &) = delete;
  MotionLock & operator=(const MotionLock &) = delete;

private:
  int fd_ = -1;
};

Joints to_joints(const std::vector<double> & v, const std::string & name)
{
  if (v.size() != 4) {throw std::invalid_argument(name + "는 관절 4개 값이어야 해");}
  return {v[0], v[1], v[2], v[3]};
}

std::string expand_home(const std::string & p)
{
  if (p.rfind("~/", 0) == 0) {
    const char * home = std::getenv("HOME");
    return std::string(home ? home : "") + p.substr(1);
  }
  return p;
}

builtin_interfaces::msg::Duration to_duration(double s)
{
  const auto ns = static_cast<int64_t>(std::llround(s * 1e9));
  builtin_interfaces::msg::Duration d;
  d.sec = static_cast<int32_t>(ns / 1000000000);
  d.nanosec = static_cast<uint32_t>(ns % 1000000000);
  return d;
}

std::string fmt(const Joints & q)
{
  char b[96];
  std::snprintf(b, sizeof(b), "[%+.3f %+.3f %+.3f %+.3f]", q[0], q[1], q[2], q[3]);
  return b;
}

}  // namespace

class VlaPolicyNode : public rclcpp::Node
{
public:
  VlaPolicyNode()
  : Node("vla_policy_node")
  {
    host_ = declare_parameter<std::string>("server_host", "127.0.0.1");
    port_ = static_cast<int>(declare_parameter<int64_t>("server_port", 8770));
    timeout_s_ = declare_parameter<double>("server_timeout_s", 5.0);
    task_ = declare_parameter<std::string>("task", "pick up the can");
    const bool autostart = declare_parameter<bool>("autostart", false);
    const auto image_topic = declare_parameter<std::string>("image_topic", "/pa18/wrist/compressed");
    const auto joint_topic = declare_parameter<std::string>("joint_topic", "/joint_states");
    const auto arm_action = declare_parameter<std::string>("arm_action", "/arm_controller/follow_joint_trajectory");
    const auto grip_action =
      declare_parameter<std::string>("gripper_action", "/gripper_controller/follow_joint_trajectory");
    step_dt_ = declare_parameter<double>("step_dt", 0.25);  // 학습 데이터 4 Hz
    max_joint_speed_ = declare_parameter<double>("max_joint_speed", 0.5);
    max_step_rad_ = declare_parameter<double>("max_step_rad", 0.6);
    joint_margin_ = declare_parameter<double>("joint_margin", 0.05);
    max_chunks_ = static_cast<int>(declare_parameter<int64_t>("max_chunks", 40));
    max_seconds_ = declare_parameter<double>("max_seconds", 90.0);
    transit_speed_ = declare_parameter<double>("transit_speed", 0.45);
    max_accel_ = declare_parameter<double>("max_accel", 1.0);
    vla_start_ = to_joints(
      declare_parameter<std::vector<double>>("vla_start_pose", {factrio_vla::kVlaStart.begin(),
        factrio_vla::kVlaStart.end()}), "vla_start_pose");
    vla_start_grip_ = declare_parameter<double>("vla_start_gripper", 0.002);
    look_ = to_joints(
      declare_parameter<std::vector<double>>("look_pose", {factrio_vla::kLook.begin(), factrio_vla::kLook.end()}),
      "look_pose");
    look_grip_ = declare_parameter<double>("look_gripper", 0.019);
    st_exit_ = to_joints(
      declare_parameter<std::vector<double>>("st_exit_pose", {factrio_vla::kStExit.begin(),
        factrio_vla::kStExit.end()}), "st_exit_pose");
    return_to_start_ = declare_parameter<bool>("return_to_start", false);
    st_command_ = declare_parameter<std::string>(
      "st_command",
      "OPENBLAS_NUM_THREADS=1 /usr/bin/python3 \"$HOME/.local/share/factrio-pa18/current/standby.py\"");
    lock_file_ = declare_parameter<std::string>("lock_file", "/tmp/pa18-policy-motion.lock");
    record_dir_ = expand_home(declare_parameter<std::string>("record_dir", "~/vla_runs"));
    jpeg_quality_ = static_cast<int>(declare_parameter<int64_t>("jpeg_quality", 90));

    for (const auto & [name, q] : {std::pair{"vla_start_pose", vla_start_}, std::pair{"look_pose", look_},
        std::pair{"st_exit_pose", st_exit_}})
    {
      if (!factrio_vla::within_limits(q, 0.0) || !factrio_vla::safe_segment(q, q)) {
        throw std::invalid_argument(std::string(name) + " 자세가 관절 한계 또는 카메라·바닥 간격을 벗어나");
      }
    }

    cb_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions so;
    so.callback_group = cb_;
    image_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      image_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr m) {
        std::lock_guard<std::mutex> g(mu_);
        image_ = m;
        image_t_ = Steady::now();
      }, so);
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      joint_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr m) {on_joints(*m);}, so);
    pulse_sub_=create_subscription<std_msgs::msg::Empty>("/astra_pa18/vla_operator",1,
      [this](std_msgs::msg::Empty::ConstSharedPtr) {pulse_ms_=clock_ms();},so);
    current_sub_=create_subscription<control_msgs::msg::Float64Values>("/gripper_feedback_broadcaster/values",rclcpp::SensorDataQoS(),
      [this](control_msgs::msg::Float64Values::ConstSharedPtr m) {
        const bool ok=!m->values.empty() && std::abs(m->values[0])<=30.;
        current_ms_=ok?clock_ms():0;
        if (!ok && running_) {stop_=true;}
      },so);
    odom_sub_=create_subscription<nav_msgs::msg::Odometry>("/odom",rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
        const auto & v=m->twist.twist;
        const bool ok=std::abs(v.linear.x)<.01 && std::abs(v.angular.z)<.03;
        stationary_ms_=ok?clock_ms():0;
        if (!ok && running_) {stop_=true;}
      },so);
    cancel_sub_=create_subscription<std_msgs::msg::Empty>("/brain_mission/cancel",10,
      [this](std_msgs::msg::Empty::ConstSharedPtr) {stop_=true;},so);
    start_sub_ = create_subscription<std_msgs::msg::String>(
      "/vla/start", 10, [this](std_msgs::msg::String::ConstSharedPtr m) {
        if (!permitted() || joints_stale() ||
            (m->data!="pick up the can" && m->data!="pick up the plastic bottle" && m->data!="pick up the paper carton")) {
          publish("error",{{"error","missing operator, feedback or supported task"}});return;
        }
        start(m->data);
      }, so);
    stop_sub_ = create_subscription<std_msgs::msg::Empty>(
      "/vla/stop", 10, [this](std_msgs::msg::Empty::ConstSharedPtr) {
        stop_ = true;
        RCLCPP_WARN(get_logger(), "중지 요청을 받았어. 팔을 그 자리에 세운다.");
      }, so);
    status_pub_ = create_publisher<std_msgs::msg::String>("/vla/status", 10);
    arm_ = rclcpp_action::create_client<FJT>(this, arm_action, cb_);
    grip_ = rclcpp_action::create_client<FJT>(this, grip_action, cb_);

    RCLCPP_INFO(
      get_logger(), "SmolVLA 노드 준비: 서버 http://%s:%d, 과제 \"%s\", 학습 시작 자세 %s, lk %s",
      host_.c_str(), port_, task_.c_str(), fmt(vla_start_).c_str(), fmt(look_).c_str());
    if (autostart || return_to_start_) {throw std::invalid_argument("manual mode only");} else {
      publish("idle", {{"note", "/vla/start에 과제 문장을 보내면 시작"}});
    }
  }

  // 진행 중인 팔 목표를 취소하고 작업 스레드를 끝낸다.
  void shutdown()
  {
    stop_ = true;
    if (worker_.joinable()) {worker_.join();}
  }

private:
  void on_joints(const sensor_msgs::msg::JointState & m)
  {
    std::optional<Joints> q = Joints{};
    std::array<bool, 4> seen{};
    double grip = NAN;
    for (size_t i = 0; i < m.name.size() && i < m.position.size(); ++i) {
      for (int j = 0; j < 4; ++j) {
        if (m.name[i] == kArmJoints[j]) {(*q)[j] = m.position[i]; seen[j] = true;}
      }
      if (m.name[i] == "gripper_left_joint") {grip = m.position[i];}
    }
    if (!std::isfinite(grip) || !factrio_vla::finite(*q) || !(seen[0] && seen[1] && seen[2] && seen[3])) {return;}
    std::lock_guard<std::mutex> g(mu_);
    q_ = *q;
    if (std::isfinite(grip)) {grip_pos_ = grip;}
    q_t_ = Steady::now();
    have_q_ = true;
  }

  void start(const std::string & task)
  {
    if (running_.exchange(true)) {
      RCLCPP_WARN(get_logger(), "이미 실행 중이야. /vla/stop 뒤에 다시 시작해.");
      return;
    }
    if (worker_.joinable()) {worker_.join();}
    stop_ = false;
    worker_ = std::thread([this, task] {
        run(task);
        running_ = false;
      });
  }

  static int64_t clock_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Steady::now().time_since_epoch()).count();
  }
  bool permitted() const {
    auto now=clock_ms();
    return pulse_ms_>0 && now-pulse_ms_<750 && current_ms_>0 && now-current_ms_<500 &&
      stationary_ms_>0 && now-stationary_ms_<500;
  }
  void check_stop() const
  {
    if (stop_ || g_signal || !permitted()) {throw StopRequested();}
  }

  void publish(const std::string & phase, json extra = json::object())
  {
    extra["phase"] = phase;
    std_msgs::msg::String m;
    m.data = extra.dump();
    status_pub_->publish(m);
  }

  // 최근 max_age 안에 받은 관절 상태. 없으면 wait 동안 기다린다.
  std::pair<Joints, double> fresh_joints(std::chrono::duration<double> max_age = 0.3s,
    std::chrono::duration<double> wait = 2s)
  {
    const auto until = Steady::now() + wait;
    for (;;) {
      {
        std::lock_guard<std::mutex> g(mu_);
        if (have_q_ && Steady::now() - q_t_ <= max_age) {return {q_, grip_pos_};}
      }
      check_stop();
      if (Steady::now() > until) {throw std::runtime_error("관절 상태(/joint_states)가 들어오지 않아");}
      std::this_thread::sleep_for(10ms);
    }
  }

  cv::Mat fresh_image()
  {
    const auto until = Steady::now() + 2s;
    for (;;) {
      sensor_msgs::msg::CompressedImage::ConstSharedPtr m;
      {
        std::lock_guard<std::mutex> g(mu_);
        if (image_ && Steady::now() - image_t_ <= 0.5s) {m = image_;}
      }
      if (m) {
        cv::Mat bgr = cv::imdecode(std::vector<uchar>(m->data.begin(),m->data.end()),cv::IMREAD_COLOR);
        cv::Mat small;
        cv::resize(bgr, small, cv::Size(384, 288), 0, 0, cv::INTER_AREA);  // 학습 영상 크기
        return small;
      }
      check_stop();
      if (Steady::now() > until) {throw std::runtime_error("손목 카메라 영상이 들어오지 않아");}
      std::this_thread::sleep_for(10ms);
    }
  }

  bool joints_stale() const
  {
    std::lock_guard<std::mutex> g(mu_);
    return !have_q_ || Steady::now() - q_t_ > 0.5s;
  }

  GoalHandle::SharedPtr send(const rclcpp_action::Client<FJT>::SharedPtr & client, const FJT::Goal & goal,
    const char * what)
  {
    auto fut = client->async_send_goal(goal);
    if (fut.wait_for(2s) != std::future_status::ready) {throw std::runtime_error(std::string(what) + " 목표 전송 시간 초과");}
    auto gh = fut.get();
    if (!gh) {throw std::runtime_error(std::string(what) + " 목표를 제어기가 거절했어");}
    return gh;
  }

  void cancel(const rclcpp_action::Client<FJT>::SharedPtr & client, const GoalHandle::SharedPtr & gh)
  {
    if (!gh) {return;}
    try {
      client->async_cancel_goal(gh).wait_for(1s);
    } catch (const std::exception &) {
      // 이미 끝난 목표는 취소할 것이 없다.
    }
  }

  // 팔 목표(필수)와 그리퍼 목표(선택)를 함께 보내고 팔 목표가 끝날 때까지 기다린다.
  void execute(const FJT::Goal & arm_goal, const std::optional<FJT::Goal> & grip_goal, double seconds)
  {
    check_stop();
    if (joints_stale()) {throw StopRequested();}
    auto arm_gh = send(arm_, arm_goal, "팔");
    GoalHandle::SharedPtr grip_gh;
    if (grip_goal) {
      try {
        grip_gh = send(grip_, *grip_goal, "그리퍼");
      } catch (const std::exception & e) {
        cancel(arm_, arm_gh); throw;
      }
    }
    auto result = arm_->async_get_result(arm_gh);
    const auto deadline = Steady::now() + std::chrono::duration<double>(seconds + 3.0);
    while (result.wait_for(20ms) != std::future_status::ready) {
      std::string why;
      if (stop_ || g_signal || !permitted()) {why = "stop";} else if (joints_stale()) {
        why = "관절 상태가 끊겨 팔을 세웠어";
      } else if (Steady::now() > deadline) {why = "팔 동작 시간 초과";}
      if (!why.empty()) {
        cancel(arm_, arm_gh);
        cancel(grip_, grip_gh);
        if (why == "stop") {throw StopRequested();}
        throw std::runtime_error(why);
      }
    }
    const auto r = result.get();
    if (r.code != rclcpp_action::ResultCode::SUCCEEDED || (r.result && r.result->error_code != 0)) {
      cancel(grip_, grip_gh);
      throw std::runtime_error(
        "팔 목표 실패: " + (r.result ? r.result->error_string + " (code " +
        std::to_string(r.result->error_code) + ")" : std::string("결과 없음")));
    }
  }

  FJT::Goal gripper_goal(const std::vector<std::pair<double, double>> & points)
  {
    FJT::Goal g;
    g.trajectory.joint_names = {"gripper_left_joint"};
    for (const auto & [pos, t] : points) {
      trajectory_msgs::msg::JointTrajectoryPoint p;
      p.positions = {std::clamp(pos, factrio_vla::kGripLo, factrio_vla::kGripHi)};
      p.time_from_start = to_duration(t);
      g.trajectory.points.push_back(p);
    }
    return g;
  }

  // 한 자세로 직선 관절 경로(5차 곡선, 양 끝 속도·가속도 0). 경로 검사를 통과해야 보낸다.
  void move_to(const Joints & from, const Joints & to, std::optional<double> grip, const char * what)
  {
    if (!factrio_vla::safe_segment(from, to)) {
      throw std::runtime_error(std::string(what) + " 경로가 카메라·바닥 간격 또는 관절 한계 검사를 통과하지 못했어");
    }
    const double travel = factrio_vla::max_abs_diff(from, to);
    const double seconds = std::max({grip ? std::abs(*grip-fresh_joints().second)/.005 : 0., 0.8, 1.875 * travel / transit_speed_,
        std::sqrt((10.0 / std::sqrt(3.0)) * travel / max_accel_)});
    FJT::Goal g;
    g.trajectory.joint_names = kArmJoints;
    for (const auto & [pose, t] : {std::pair{from, 0.0}, std::pair{to, seconds}}) {
      trajectory_msgs::msg::JointTrajectoryPoint p;
      p.positions.assign(pose.begin(), pose.end());
      p.velocities.assign(4, 0.0);
      p.accelerations.assign(4, 0.0);
      p.time_from_start = to_duration(t);
      g.trajectory.points.push_back(p);
    }
    RCLCPP_INFO(get_logger(), "%s: %s → %s (%.1f초)", what, fmt(from).c_str(), fmt(to).c_str(), seconds);
    publish("transit", {{"what", what}, {"seconds", seconds}});
    std::optional<FJT::Goal> gg;
    if (grip) {gg = gripper_goal({{*grip, std::max(0.8, seconds)}});}
    execute(g, gg, seconds);
  }

  // 학습 시작 자세까지. 돌려주는 값은 시작 자세 종류(st·lk·other).
  std::string prepare()
  {
    if (!arm_->wait_for_action_server(2s) || !grip_->wait_for_action_server(2s)) {
      throw std::runtime_error("arm_controller·gripper_controller에 연결할 수 없어(브링업 확인)");
    }
    auto [q, grip] = fresh_joints();
    if (!factrio_vla::within_limits(q, -0.003)) {throw std::runtime_error("지금 관절값이 한계 밖이야: " + fmt(q));}
    const std::string kind = factrio_vla::at_rest(q) ? "st" :
      factrio_vla::near_pose(q, look_, 0.05) ? "lk" : "other";
    RCLCPP_INFO(get_logger(), "시작 자세 %s %s, 그리퍼 %.4f m", kind.c_str(), fmt(q).c_str(), grip);
    publish("prepare", {{"start", kind}, {"q", q}});
    std::vector<std::pair<Joints, const char *>> route;
    if (kind == "st") {route.push_back({st_exit_, "st 빠져나오기"});}
    route.push_back({vla_start_, "학습 시작 자세로"});
    for (const auto & [target, what] : route) {
      q = fresh_joints().first;
      if (factrio_vla::max_abs_diff(q, target) > 0.02) {
        move_to(q, target, target == vla_start_ ? std::optional<double>(vla_start_grip_) : std::nullopt, what);
      }
    }
    return kind;
  }

  void loop(const std::string & task)
  {
    std::filesystem::path dir;
    std::ofstream log;
    if (!record_dir_.empty()) {
      char stamp[32];
      const std::time_t now = std::time(nullptr);
      std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
      dir = std::filesystem::path(record_dir_) / stamp;
      std::filesystem::create_directories(dir);
      log.open(dir / "steps.jsonl");
    }
    const auto t0 = Steady::now();
    for (int k = 0; k < max_chunks_; ++k) {
      check_stop();
      if (std::chrono::duration<double>(Steady::now() - t0).count() > max_seconds_) {break;}
      const auto [q, grip] = fresh_joints();
      const cv::Mat img = fresh_image();
      std::vector<uchar> jpg;
      cv::imencode(".jpg", img, jpg, {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_});
      const json req = {{"image_jpeg_b64", factrio_vla::base64_encode(jpg)},
        {"state", {q[0], q[1], q[2], q[3], grip}}, {"task", task}};
      const auto t_req = Steady::now();
      const auto resp = factrio_vla::http_request(host_, port_, "POST", "/v1/act", req.dump(), timeout_s_);
      const double ms_rt = std::chrono::duration<double, std::milli>(Steady::now() - t_req).count();
      if (resp.status != 200) {
        throw std::runtime_error("추론 서버 오류 " + std::to_string(resp.status) + ": " + resp.body.substr(0, 200));
      }
      const json res = json::parse(resp.body);
      const auto & actions = res.at("actions");
      if (!actions.is_array() || actions.empty()) {throw std::runtime_error("추론 서버가 행동을 주지 않았어");}
      check_stop();

      // 안전 검사: 관절 한계(여유 joint_margin)로 자르고, 한 걸음 크기와 카메라·바닥 간격을 본다.
      std::vector<Joints> pts;
      std::vector<double> grips, times;
      Joints prev = q;
      double t = 0.0;
      bool clamped = false;
      for (const auto & a : actions) {
        if (!a.is_array() || a.size() != 5) {throw std::runtime_error("행동 형식 오류(관절 4개 + 그리퍼)");}
        Joints target{a[0].get<double>(), a[1].get<double>(), a[2].get<double>(), a[3].get<double>()};
        const double g = a[4].get<double>();
        if (!factrio_vla::finite(target) || !std::isfinite(g)) {throw std::runtime_error("행동에 NaN·무한대가 있어");}
        const Joints c = factrio_vla::clamp_limits(target, joint_margin_);
        clamped = clamped || c != target;
        const double step = factrio_vla::max_abs_diff(c, prev);
        if (step > max_step_rad_) {
          throw std::runtime_error("행동 한 걸음 " + std::to_string(step) + " rad가 한도 " +
            std::to_string(max_step_rad_) + " rad를 넘어 멈췄어");
        }
        if (!factrio_vla::safe_segment(prev, c)) {
          throw std::runtime_error("행동 경로가 카메라·바닥 간격 검사를 통과하지 못해 멈췄어: " + fmt(prev) +
            " → " + fmt(c));
        }
        const double last_grip=grips.empty()?grip:grips.back();
        t += std::max({step_dt_,1.875*step/max_joint_speed_,std::sqrt(5.774*step/max_accel_),
          std::abs(g-last_grip)/.005});
        pts.push_back(c);
        grips.push_back(g);
        times.push_back(t);
        prev = c;
      }
      FJT::Goal goal;
      goal.trajectory.joint_names = kArmJoints;
      for (size_t i = 0; i < pts.size(); ++i) {
        trajectory_msgs::msg::JointTrajectoryPoint p;
        p.positions.assign(pts[i].begin(), pts[i].end());
        // Zero endpoint derivatives keep each interpolated segment on the checked line.
        p.velocities.assign(4,0.);
        p.accelerations.assign(4,0.);
        p.time_from_start = to_duration(times[i]);
        goal.trajectory.points.push_back(p);
      }
      std::vector<std::pair<double, double>> gp;
      for (size_t i = 0; i < grips.size(); ++i) {gp.push_back({grips[i], times[i]});}
      const json st = {{"chunk", k}, {"n", pts.size()}, {"seconds", t}, {"ms_roundtrip", std::lround(ms_rt)},
        {"ms_infer", res.value("ms_infer", 0.0)}, {"clamped", clamped}, {"state", req["state"]},
        {"actions", actions}};
      publish("act", st);
      RCLCPP_INFO(get_logger(), "묶음 %d: 행동 %zu개 %.2f초, 왕복 %.0f ms(추론 %.0f ms)%s", k, pts.size(), t, ms_rt,
        res.value("ms_infer", 0.0), clamped ? ", 관절 한계로 자름" : "");
      if (log.is_open()) {
        char name[32];
        std::snprintf(name, sizeof(name), "chunk_%03d.jpg", k);
        std::ofstream(dir / name, std::ios::binary).write(reinterpret_cast<const char *>(jpg.data()),
          static_cast<std::streamsize>(jpg.size()));
        log << st.dump() << '\n' << std::flush;
      }
      execute(goal, gripper_goal(gp), t);
    }
  }

  void run(const std::string & task)
  {
    std::string kind = "?";
    bool finished = false;
    RCLCPP_INFO(get_logger(), "시작: \"%s\"", task.c_str());
    try {
      MotionLock lock(lock_file_);
      check_stop();
      const auto health=factrio_vla::http_request(host_,port_,"GET","/v1/health","",timeout_s_);
      if (health.status!=200 || !json::parse(health.body).value("ok",false)) {
        throw std::runtime_error("SmolVLA server not ready");
      }
      fresh_image();
      check_stop();
      publish("gates", {{"G1","FK per segment"},{"G2",max_joint_speed_},{"G3","cancel + watchdog"},{"G4","operator"}});
      kind = prepare();
      loop(task);
      finished = true;
      if (return_to_start_) {
        const Joints q = fresh_joints().first;
        if (factrio_vla::safe_segment(q, look_)) {
          move_to(q, look_, look_grip_, "lk로 돌아가기");
        } else {
          RCLCPP_WARN(get_logger(), "lk로 가는 직선 경로가 검사를 통과하지 못해 제자리에 둔다: %s", fmt(q).c_str());
          kind = "hold";
        }
      }
    } catch (const StopRequested &) {
      RCLCPP_WARN(get_logger(), "중지: 팔을 그 자리에 세웠어. 접으려면 st를 입력해.");
      publish("stopped");
      return;
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "멈춤: %s", e.what());
      publish("error", {{"error", e.what()}});
      return;
    }
    if (finished && return_to_start_ && kind == "st" && !g_signal) {
      // 잠금을 푼 뒤 st 명령(검증된 접기 경로)으로 접는다.
      RCLCPP_INFO(get_logger(), "st로 접는다: %s", st_command_.c_str());
      publish("standby");
      const int rc = std::system(st_command_.c_str());
      if (rc != 0) {RCLCPP_ERROR(get_logger(), "st 명령 실패(종료 코드 %d). 직접 st를 입력해.", rc);}
    }
    publish("done", {{"start", kind}});
    RCLCPP_INFO(get_logger(), "끝.");
  }

  std::string host_, task_, st_command_, lock_file_, record_dir_;
  int port_ = 8770, max_chunks_ = 40, jpeg_quality_ = 90;
  double timeout_s_ = 5.0, step_dt_ = 0.25, max_joint_speed_ = 0.5, max_step_rad_ = 0.6, joint_margin_ = 0.05;
  double max_seconds_ = 90.0, transit_speed_ = 0.45, max_accel_ = 1.0, vla_start_grip_ = 0.002, look_grip_ = 0.019;
  Joints vla_start_{}, look_{}, st_exit_{};
  bool return_to_start_ = true;

  rclcpp::CallbackGroup::SharedPtr cb_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr start_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr stop_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp_action::Client<FJT>::SharedPtr arm_, grip_;

  mutable std::mutex mu_;
  sensor_msgs::msg::CompressedImage::ConstSharedPtr image_;
  Steady::time_point image_t_, q_t_;
  Joints q_{};
  double grip_pos_ = NAN;
  bool have_q_ = false;
  std::atomic<bool> stop_{false}, running_{false};
  std::atomic<int64_t> pulse_ms_{0},current_ms_{0},stationary_ms_{0};
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr pulse_sub_,cancel_sub_;
  rclcpp::Subscription<control_msgs::msg::Float64Values>::SharedPtr current_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  std::thread worker_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  int rc = 0;
  try {
    auto node = std::make_shared<VlaPolicyNode>();
    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 3);
    exec.add_node(node);
    std::thread spin([&exec] {exec.spin();});
    while (!g_signal && rclcpp::ok()) {std::this_thread::sleep_for(50ms);}
    node->shutdown();  // 팔 목표를 먼저 취소하고 끝낸다
    exec.cancel();
    spin.join();
  } catch (const std::exception & e) {
    std::fprintf(stderr, "vla_policy_node: %s\n", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
