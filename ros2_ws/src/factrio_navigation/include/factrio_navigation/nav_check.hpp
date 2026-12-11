// factrio_nav_check: pa18 주행 스택(자기 몸 필터·코스트맵·Nav2·twist_mux·collision_monitor)을 트윈/실물에서 재는 공통 라이브러리.
// 검사 실행 파일(check_*)이 이 라이브러리를 쓴다. 시간은 노드 시계(트윈이면 /clock 시뮬 시간)로 잰다.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"

namespace factrio_navigation::check
{

struct Pt
{
  double x{0}, y{0};
};
using Polygon = std::vector<Pt>;

// nav2_params.yaml의 footprint(주행 중 팔 lk 자세: 차체 + 앞 카메라 브래킷)
Polygon footprint_lk();
// "[[x, y], [x, y], ...]" 형식
Polygon parse_polygon(const std::string & text);
bool inside(const Polygon & poly, double x, double y);
// 다각형 밖이면 가장 가까운 변까지 거리, 안이면 0
double distance_outside(const Polygon & poly, double x, double y);

// 결과 기록: 키-값을 모아 JSON 한 줄로. 값은 숫자·문자열·불·하위 객체(이미 JSON인 문자열)
class Report
{
public:
  explicit Report(std::string name);
  void set(const std::string & key, double v);
  void set(const std::string & key, int v);
  void set(const std::string & key, bool v);
  void set(const std::string & key, const std::string & v);
  void set_raw(const std::string & key, const std::string & json);
  void fail(const std::string & why);   // pass를 false로 하고 이유를 쌓는다
  bool pass() const {return pass_;}
  std::string json() const;
  // 파일에 덧붙여 쓰고(JSON Lines) 표준 출력에도 낸다
  void save(const std::string & path) const;

private:
  std::string name_;
  bool pass_{true};
  std::vector<std::pair<std::string, std::string>> kv_;
  std::vector<std::string> why_;
};
std::string json_escape(const std::string & s);

// 시험용 노드: 토픽 최신값 보관, TF, Nav2 액션, 팔 궤적, 트윈 장애물(/sim/obstacle)
class Probe : public rclcpp::Node
{
public:
  explicit Probe(const std::string & name, const rclcpp::NodeOptions & opt = rclcpp::NodeOptions());
  ~Probe() override;

  // 별도 스레드 실행기로 콜백을 돌린다(검사 본문은 이 스레드 밖에서 기다린다)
  void start();
  double now_s();
  void sleep_s(double s);                       // 노드 시계 기준(시뮬이면 /clock)
  bool wait_until(const std::function<bool()> & cond, double timeout_s, double poll_s = 0.05);

  std::optional<tf2::Transform> lookup(const std::string & target, const std::string & source, double timeout_s = 0.5);

  sensor_msgs::msg::LaserScan::SharedPtr scan(const std::string & which);   // "raw" | "filtered"
  nav_msgs::msg::OccupancyGrid::SharedPtr costmap(const std::string & which);   // "local" | "global" | "map"
  geometry_msgs::msg::TwistStamped::SharedPtr cmd(const std::string & which);   // "out"(/cmd_vel) | "mux" | "nav" | "mission"
  double cmd_time(const std::string & which);
  nav_msgs::msg::Odometry::SharedPtr odom();
  nav_msgs::msg::Odometry::SharedPtr ground_truth();   // 트윈 /sim/ground_truth(월드 좌표)
  std::map<std::string, double> joints();
  int scan_count(const std::string & which);

  // footprint(+margin) 안에 든 스캔 점 수(스캔 프레임 → base_footprint TF)
  int scan_points_in(const sensor_msgs::msg::LaserScan & s, const Polygon & fp, double margin, double * nearest = nullptr);
  // 코스트맵(OccupancyGrid, 치명=100) 칸 중 footprint 안에 든 치명 칸 수
  int lethal_in(const nav_msgs::msg::OccupancyGrid & g, const Polygon & fp, double margin = 0.0);
  // 코스트맵 프레임의 점 (x, y) 둘레 r 안 치명 칸 수
  int lethal_near(const nav_msgs::msg::OccupancyGrid & g, double x, double y, double r);

  struct NavResult
  {
    std::string outcome;   // succeeded | aborted | canceled | rejected | timeout | no_server
    int error_code{0};
    std::string error_msg;
    double secs{0};
  };
  // frame 기준 (x, y, yaw)로 NavigateToPose. on_tick은 기다리는 동안 0.05 s마다 불린다(true를 돌려주면 취소)
  NavResult navigate(double x, double y, double yaw, const std::string & frame, double timeout_s,
    const std::function<bool()> & on_tick = nullptr);

  // 팔 4관절을 secs 동안 직선 보간으로(/arm_controller/joint_trajectory)
  void arm_to(const std::vector<double> & q, double secs);
  void arm_path(const std::vector<std::vector<double>> & qs, const std::vector<double> & times);
  // 트윈 장애물 상자(205×205 mm): 월드 (x, y), yaw°. hide()는 경기장 밖으로
  void obstacle(double x, double y, double yaw_deg);
  void obstacle_hide();

  void publish_twist(const std::string & topic, double v, double w);
  void publish_string(const std::string & topic, const std::string & data);
  void clear_string(const std::string & topic);       // 요청을 보내기 전에 부른다
  std::optional<std::string> wait_string(const std::string & topic, double timeout_s);

private:
  std::shared_ptr<tf2_ros::Buffer> tf_buf_;
  std::shared_ptr<tf2_ros::TransformListener> tf_lis_;
  std::mutex mu_;
  std::map<std::string, sensor_msgs::msg::LaserScan::SharedPtr> scans_;
  std::map<std::string, int> scan_n_;
  std::map<std::string, nav_msgs::msg::OccupancyGrid::SharedPtr> grids_;
  std::map<std::string, geometry_msgs::msg::TwistStamped::SharedPtr> cmds_;
  std::map<std::string, double> cmd_t_;
  std::map<std::string, std::string> strings_;
  std::map<std::string, double> joints_;
  nav_msgs::msg::Odometry::SharedPtr odom_, gt_;
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subs_;
  std::map<std::string, rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr> twist_pubs_;
  std::map<std::string, rclcpp::Publisher<std_msgs::msg::String>::SharedPtr> str_pubs_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr obs_pub_;
  rclcpp_action::Client<nav2_msgs::action::NavigateToPose>::SharedPtr nav_;
  rclcpp::executors::MultiThreadedExecutor::SharedPtr exec_;
  std::thread spin_;
};

}  // namespace factrio_navigation::check
