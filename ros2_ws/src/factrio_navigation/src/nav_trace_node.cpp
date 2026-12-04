// Subscribe-only Nav2 run trace: why did the robot stop / move / stop again?
// Prints one time-stamped line per event (and appends to `log_path`):
//   GOAL      RViz /goal_pose + navigate_to_pose status changes (ACCEPTED / SUCCEEDED / ABORTED ...)
//   LOG       /rosout lines from Nav2 nodes (bt_navigator, controller_server, behavior_server, ...)
//   ctrl / smoothed / safe / final   cmd_vel_nav -> cmd_vel_smoothed -> cmd_vel_safe (collision_monitor)
//             -> cmd_vel (cmd_vel_hold) (only when the value changes)
//   COLLISION collision_monitor action changes (APPROACH / STOP / SLOWDOWN ...)
//   POSE      map -> base_footprint at `pose_hz`
//   ODOM      odom -> base_footprint at `pose_hz` (wheel/gyro odometry; compare with POSE for slip)
// Publishes nothing. Stops after `duration_s` (0 = until Ctrl+C).

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <action_msgs/msg/goal_status_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav2_msgs/msg/collision_monitor_state.hpp>
#include <rcl_interfaces/msg/log.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/exceptions.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

using namespace std::chrono_literals;

namespace factrio_navigation
{

class NavTraceNode : public rclcpp::Node
{
public:
  NavTraceNode()
  : Node("nav_trace_readonly"), t0_(std::chrono::steady_clock::now())
  {
    const double duration_s = declare_parameter<double>("duration_s", 0.0);
    const double pose_hz = declare_parameter<double>("pose_hz", 2.0);
    std::string log_path = declare_parameter<std::string>("log_path", "");
    if (log_path.empty()) {
      std::time_t now = std::time(nullptr);
      std::ostringstream name;
      name << "logs/nav_trace/" << std::put_time(std::localtime(&now), "%Y%m%d-%H%M%S") << ".log";
      log_path = name.str();
    }
    std::filesystem::create_directories(std::filesystem::path(log_path).parent_path());
    out_.open(log_path);

    const auto reliable = rclcpp::QoS(50).reliable();
    const auto latched = rclcpp::QoS(1).reliable().transient_local();

    log_sub_ = create_subscription<rcl_interfaces::msg::Log>(
      "/rosout", reliable, [this](const rcl_interfaces::msg::Log & m) {
        static const std::vector<std::string> nav = {
          "bt_navigator", "controller_server", "planner_server", "behavior_server",
          "collision_monitor", "velocity_smoother", "smoother_server", "amcl"};
        for (const auto & k : nav) {
          if (m.name.find(k) != std::string::npos) {
            emit("LOG[" + m.name + "] " + m.msg);
            return;
          }
        }
      });

    for (const auto & [topic, tag] : std::vector<std::pair<std::string, std::string>>{
        {"/cmd_vel_nav", "ctrl"}, {"/cmd_vel_smoothed", "smoothed"}, {"/cmd_vel_safe", "safe"},
        {"/cmd_vel", "final"}})
    {
      cmd_subs_.push_back(create_subscription<geometry_msgs::msg::TwistStamped>(
        topic, 10, [this, tag](const geometry_msgs::msg::TwistStamped & m) {
          const double v = std::round(m.twist.linear.x * 1000.0) / 1000.0;
          const double w = std::round(m.twist.angular.z * 1000.0) / 1000.0;
          auto & prev = last_cmd_[tag];
          if (prev.first == v && prev.second == w) {
            return;
          }
          prev = {v, w};
          std::ostringstream s;
          s << std::left << std::setw(9) << tag << std::right << std::fixed << std::setprecision(3)
            << std::showpos << " v=" << v << " w=" << w;
          emit(s.str());
        }));
    }

    collision_sub_ = create_subscription<nav2_msgs::msg::CollisionMonitorState>(
      "/collision_monitor_state", 10, [this](const nav2_msgs::msg::CollisionMonitorState & m) {
        static const char * names[] = {"DO_NOTHING", "STOP", "SLOWDOWN", "APPROACH", "LIMIT"};
        const std::string key = std::to_string(m.action_type) + m.polygon_name;
        if (key == last_collision_) {
          return;
        }
        last_collision_ = key;
        emit(std::string("COLLISION ") + (m.action_type < 5 ? names[m.action_type] : "?") +
          " polygon=" + m.polygon_name);
      });

    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/goal_pose", 10, [this](const geometry_msgs::msg::PoseStamped & m) {
        emit("GOAL target " + fmt_pose(m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation)) +
          " (" + m.header.frame_id + ")");
      });

    status_sub_ = create_subscription<action_msgs::msg::GoalStatusArray>(
      "/navigate_to_pose/_action/status", latched, [this](const action_msgs::msg::GoalStatusArray & m) {
        static const char * names[] = {"UNKNOWN", "ACCEPTED", "EXECUTING", "CANCELING", "SUCCEEDED",
          "CANCELED", "ABORTED"};
        for (const auto & s : m.status_list) {
          std::ostringstream id;
          for (int i = 0; i < 4; ++i) {
            id << std::hex << std::setw(2) << std::setfill('0') << int(s.goal_info.goal_id.uuid[i]);
          }
          auto & prev = last_status_[id.str()];
          if (prev == s.status) {
            continue;
          }
          prev = s.status;
          emit("GOAL " + id.str() + " " + (s.status < 7 ? names[s.status] : "?"));
        }
      });

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    pose_timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / std::max(pose_hz, 0.1)), [this]() {
        for (const auto & [frame, tag] : {std::pair<const char *, const char *>{"map", "POSE "},
            std::pair<const char *, const char *>{"odom", "ODOM "}})
        {
          try {
            const auto t = tf_buffer_->lookupTransform(frame, "base_footprint", tf2::TimePointZero);
            emit(tag + fmt_pose(t.transform.translation.x, t.transform.translation.y,
              yaw_of(t.transform.rotation)));
          } catch (const tf2::TransformException &) {
          }
        }
      });

    if (duration_s > 0.0) {
      stop_timer_ = create_wall_timer(
        std::chrono::duration<double>(duration_s), [this]() {
          emit("trace end");
          rclcpp::shutdown();
        });
    }
    emit("trace started (subscribe only) -> " + log_path);
  }

private:
  template<typename Q>
  static double yaw_of(const Q & q)
  {
    return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  }

  static std::string fmt_pose(double x, double y, double yaw)
  {
    std::ostringstream s;
    s << std::fixed << std::setprecision(3) << std::showpos << "x=" << x << " y=" << y
      << std::setprecision(1) << " yaw=" << yaw * 180.0 / M_PI;
    return s.str();
  }

  void emit(const std::string & line)
  {
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    std::ostringstream s;
    s << std::fixed << std::setprecision(2) << std::setw(8) << t << "  " << line;
    RCLCPP_INFO(get_logger(), "%s", s.str().c_str());
    if (out_) {
      out_ << s.str() << '\n';
      out_.flush();
    }
  }

  std::chrono::steady_clock::time_point t0_;
  std::ofstream out_;
  std::map<std::string, std::pair<double, double>> last_cmd_;
  std::map<std::string, int8_t> last_status_;
  std::string last_collision_;
  rclcpp::Subscription<rcl_interfaces::msg::Log>::SharedPtr log_sub_;
  std::vector<rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr> cmd_subs_;
  rclcpp::Subscription<nav2_msgs::msg::CollisionMonitorState>::SharedPtr collision_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr status_sub_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::TimerBase::SharedPtr pose_timer_;
  rclcpp::TimerBase::SharedPtr stop_timer_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::NavTraceNode>());
  rclcpp::shutdown();
  return 0;
}
