// explore_supervisor_node: 자동 SLAM(explore 모드)의 끝을 맡는다.
//  - explore_lite의 explore/status가 exploration_complete가 되면
//    1) slam_toolbox/serialize_map → <map_dir>/<map_name>.posegraph·.data (localize 모드 입력)
//    2) map_saver/save_map → <map_dir>/<map_name>.yaml·.pgm (사람이 보는 지도, 코스트맵 static 층용)
//    3) <map_dir>/<map_name>_explore.json: 걸린 시간, 상태 기록, Nav2가 실패해 explore_lite가 다시 시도하지 않는 프런티어 목록
//  - 그다음 종료 코드 0으로 끝난다(감싸는 스크립트가 localize 모드로 다시 띄운다). 시간 초과면 3.
//  다시 시도하지 않는 프런티어는 explore_lite가 /rosout에 WARN으로 남기는 "black list" 줄에서 모은다
//  (third_party 사본에 WARN 승격 패치).
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "action_msgs/msg/goal_status_array.hpp"
#include "explore_lite_msgs/msg/explore_status.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/bool.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"
#include "factrio_navigation/nav_check.hpp"
#include "nav2_msgs/srv/save_map.hpp"
#include "rcl_interfaces/msg/log.hpp"
#include "rclcpp/rclcpp.hpp"
#include "slam_toolbox/msg/loop_closure_event.hpp"
#include "slam_toolbox/srv/serialize_pose_graph.hpp"

using namespace std::chrono_literals;
namespace chk = factrio_navigation::check;

class ExploreSupervisor : public rclcpp::Node
{
public:
  ExploreSupervisor()
  : Node("explore_supervisor")
  {
    const char * home = std::getenv("HOME");
    map_dir_ = declare_parameter<std::string>("map_dir", std::string(home ? home : "/tmp") + "/factrio_maps");
    map_name_ = declare_parameter<std::string>("map_name", "arena");
    timeout_s_ = declare_parameter<double>("explore_timeout_s", 900.0);
    // 가짜 완료 거르기: Nav2가 안 켜졌거나 너무 이르거나 아는 영역이 너무 작으면 explore/resume으로 다시 건다
    min_explore_s_ = declare_parameter<double>("min_explore_s", 20.0);
    min_known_m2_ = declare_parameter<double>("min_known_m2", 1.0);
    resume_limit_ = declare_parameter<int>("resume_limit", 20);
    // 탐사가 끝나면 저장 전에 출발점으로 돌아온다: 처음 본 곳을 다시 보게 해 slam_toolbox가 고리를 닫게(루프 클로저)
    return_to_start_ = declare_parameter<bool>("return_to_start", true);
    return_timeout_s_ = declare_parameter<double>("return_timeout_s", 120.0);
    settle_s_ = declare_parameter<double>("loop_closure_settle_s", 4.0);    // 돌아온 뒤 그래프 최적화를 기다리는 시간
    // slam_toolbox가 고리를 닫을 때마다 내는 이벤트
    loop_sub_ = create_subscription<slam_toolbox::msg::LoopClosureEvent>("slam_toolbox/loop_closure_event", 10,
        [this](slam_toolbox::msg::LoopClosureEvent::SharedPtr) {
          const double t = now().seconds() - t0_;
          std::lock_guard<std::mutex> l(mu_);
          loop_times_.push_back(t);
          RCLCPP_INFO(get_logger(), "loop closure #%zu at %.1f s", loop_times_.size(), t);
        });
    // explore_lite가 Nav2에 목표를 보냈는지: navigate_to_pose 액션 상태 토픽
    goal_status_sub_ = create_subscription<action_msgs::msg::GoalStatusArray>("navigate_to_pose/_action/status", 10,
        [this](action_msgs::msg::GoalStatusArray::SharedPtr m) {
          for (auto & st : m->status_list) {
            const std::string id(st.goal_info.goal_id.uuid.begin(), st.goal_info.goal_id.uuid.end());
            std::lock_guard<std::mutex> l(mu_);
            if (seen_goals_.insert(id).second) {++goals_sent_;}
          }
        });
    std::filesystem::create_directories(map_dir_);
    t0_ = now().seconds();
    status_sub_ = create_subscription<explore_lite_msgs::msg::ExploreStatus>("explore/status", rclcpp::QoS(10).reliable(),
        [this](explore_lite_msgs::msg::ExploreStatus::SharedPtr m) {on_status(m->status);});
    log_sub_ = create_subscription<rcl_interfaces::msg::Log>("/rosout", rclcpp::QoS(100),
        [this](rcl_interfaces::msg::Log::SharedPtr m) {on_log(*m);});
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>("/map", rclcpp::QoS(1).transient_local().reliable(),
        [this](nav_msgs::msg::OccupancyGrid::SharedPtr m) {
          size_t known = 0;
          for (auto v : m->data) {known += v >= 0;}
          known_m2_ = known * m->info.resolution * m->info.resolution;
        });
    tf_buf_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_buf_->setUsingDedicatedThread(true);
    tf_lis_ = std::make_shared<tf2_ros::TransformListener>(*tf_buf_, this, false);
    resume_pub_ = create_publisher<std_msgs::msg::Bool>("explore/resume", 10);
    nav_ = rclcpp_action::create_client<nav2_msgs::action::NavigateToPose>(this, "navigate_to_pose");
    serialize_ = create_client<slam_toolbox::srv::SerializePoseGraph>("slam_toolbox/serialize_map");
    save_map_ = create_client<nav2_msgs::srv::SaveMap>("map_saver/save_map");
    timer_ = create_wall_timer(1s, [this]() {on_timer();});
    RCLCPP_INFO(get_logger(), "waiting for exploration to finish (map → %s/%s, timeout %.0f s)",
      map_dir_.c_str(), map_name_.c_str(), timeout_s_);
  }

  int exit_code() const {return exit_code_;}

private:
  void on_status(const std::string & s)
  {
    const double t = now().seconds() - t0_;
    {
      std::lock_guard<std::mutex> l(mu_);
      history_.push_back("{\"t\":" + std::to_string(t) + ",\"status\":\"" + chk::json_escape(s) + "\"}");
    }
    RCLCPP_INFO(get_logger(), "explore status: %s (%.1f s)", s.c_str(), t);
    if (s == explore_lite_msgs::msg::ExploreStatus::EXPLORATION_STARTED && started_t_ < 0) {started_t_ = t;}
    if (s == explore_lite_msgs::msg::ExploreStatus::EXPLORATION_COMPLETE && !finishing_) {
      const bool nav_up = nav_->action_server_is_ready();
      const double ran = started_t_ < 0 ? 0.0 : t - started_t_;
      // 진짜 완료: Nav2가 켜져 있고, 최소 시간이 지났고, 아는 영역이 최소 넓이를 넘고,
      // 목표를 한 번이라도 보냈거나 아는 영역이 처음보다 넓어졌을 때. 아니면 다시 건다(최대 resume_limit번)
      if (first_known_m2_ < 0 && known_m2_ > 0) {first_known_m2_ = known_m2_.load();}
      const bool progressed = goals_sent_ > 0 || known_m2_ > first_known_m2_.load() + 0.25;
      if ((!nav_up || ran < min_explore_s_ || known_m2_ < min_known_m2_ || !progressed) && resumes_ < resume_limit_) {
        ++resumes_;
        RCLCPP_WARN(get_logger(), "ignoring early 'complete' (nav2 up %d, %.1f s, known %.2f m2, goals %d) - resuming",
          nav_up, ran, known_m2_.load(), goals_sent_.load());
        resume_at_ = t + 5.0;
        return;
      }
      finishing_ = true;
      finish("complete");
    }
  }

  void on_log(const rcl_interfaces::msg::Log & m)
  {
    if (m.name != "explore_node") {return;}   // 자기(explore_supervisor) 로그를 다시 줍지 않게 정확히 이 노드만
    if (m.msg.find("black list") == std::string::npos && m.msg.find("blacklisting") == std::string::npos) {return;}
    static const std::regex xy(R"(([-+0-9.]+)\s+([-+0-9.]+)\s*$)");
    std::smatch mm;
    std::string entry = "{\"t\":" + std::to_string(now().seconds() - t0_) + ",\"msg\":\"" + chk::json_escape(m.msg) + "\"";
    if (std::regex_search(m.msg, mm, xy)) {entry += ",\"x\":" + mm[1].str() + ",\"y\":" + mm[2].str();}
    entry += "}";
    std::lock_guard<std::mutex> l(mu_);
    failed_frontiers_.push_back(entry);
    RCLCPP_WARN(get_logger(), "frontier given up by explore_lite: %s", m.msg.c_str());
  }

  void on_timer()
  {
    if (!have_start_) {                              // 출발 자세(지도): 처음 map→base_footprint가 나온 때
      try {
        const auto t = tf_buf_->lookupTransform("map", "base_footprint", tf2::TimePointZero);
        const auto & r = t.transform.rotation;
        double roll, pitch, yaw;
        tf2::Matrix3x3(tf2::Quaternion(r.x, r.y, r.z, r.w)).getRPY(roll, pitch, yaw);
        start_ = {t.transform.translation.x, t.transform.translation.y, yaw};
        have_start_ = true;
        RCLCPP_INFO(get_logger(), "start pose (map) %.2f %.2f %.0f deg", start_[0], start_[1], yaw * 180 / M_PI);
      } catch (const std::exception &) {}
    }
    if (finishing_) {return;}
    if (resume_at_ > 0 && now().seconds() - t0_ > resume_at_) {
      resume_at_ = -1;
      std_msgs::msg::Bool b;
      b.data = true;
      resume_pub_->publish(b);
      RCLCPP_INFO(get_logger(), "explore/resume sent");
    }
    if (now().seconds() - t0_ > timeout_s_) {
      finishing_ = true;
      finish("timeout");
    }
  }

  // 서비스 호출: 응답이 오면 res에 담는다(성공 여부는 호출한 쪽이 응답 내용으로 판단)
  template<class Client, class Req, class Res>
  bool call(Client & c, Req req, const std::string & what, std::string & err, Res & res)
  {
    if (!c->wait_for_service(5s)) {err = what + ": service not available"; return false;}
    auto fut = c->async_send_request(req);
    if (fut.wait_for(20s) != std::future_status::ready) {err = what + ": no reply in 20 s"; return false;}
    res = fut.get();
    return true;
  }

  // 출발점으로 돌아가기(루프 클로저용). → "ok" | "skipped" | 실패 사유
  std::string return_home()
  {
    if (!return_to_start_) {return "skipped";}
    if (!have_start_) {return "no start pose";}
    if (!nav_->wait_for_action_server(5s)) {return "nav2 not available";}
    nav2_msgs::action::NavigateToPose::Goal g;
    g.pose.header.frame_id = "map";
    g.pose.pose.position.x = start_[0];
    g.pose.pose.position.y = start_[1];
    g.pose.pose.orientation.z = std::sin(start_[2] / 2);
    g.pose.pose.orientation.w = std::cos(start_[2] / 2);
    RCLCPP_INFO(get_logger(), "returning to the start (%.2f, %.2f) to close the loop", start_[0], start_[1]);
    auto gf = nav_->async_send_goal(g);
    if (gf.wait_for(10s) != std::future_status::ready || !gf.get()) {return "goal rejected";}
    auto rf = nav_->async_get_result(gf.get());
    const double t0 = now().seconds();
    while (rf.wait_for(200ms) != std::future_status::ready) {
      if (now().seconds() - t0 > return_timeout_s_) {nav_->async_cancel_goal(gf.get()); return "timeout";}
    }
    const auto r = rf.get();
    if (r.code != rclcpp_action::ResultCode::SUCCEEDED) {return std::string("failed: ") + (r.result ? r.result->error_msg : "");}
    const double ts = now().seconds();
    while (now().seconds() - ts < settle_s_) {std::this_thread::sleep_for(100ms);}
    return "ok";
  }

  void finish(const std::string & why)
  {
    // 서비스 응답을 기다려야 하니 콜백 밖 스레드에서
    worker_ = std::thread([this, why]() {
        const std::string base = map_dir_ + "/" + map_name_;
        bool ok = why == "complete";
        std::string err_s, err_m;
        const std::string home = why == "complete" ? return_home() : std::string("skipped");
        RCLCPP_INFO(get_logger(), "return to start: %s", home.c_str());
        // 저장 전 시각: 저장 뒤 파일이 이보다 새것이어야 이번 지도다(예전 실행에서 남은 파일에 속지 않게)
        const auto t_save = std::filesystem::file_time_type::clock::now() - std::chrono::seconds(1);
        auto rs = std::make_shared<slam_toolbox::srv::SerializePoseGraph::Request>();
        rs->filename = base;
        std::shared_ptr<slam_toolbox::srv::SerializePoseGraph::Response> rs_res;
        const bool ser = call(serialize_, rs, "serialize_map", err_s, rs_res) && rs_res &&
          rs_res->result == slam_toolbox::srv::SerializePoseGraph::Response::RESULT_SUCCESS;
        if (rs_res && !ser) {err_s += " serialize_map result " + std::to_string(rs_res->result);}
        auto rm = std::make_shared<nav2_msgs::srv::SaveMap::Request>();
        rm->map_topic = "/map";
        rm->map_url = base;
        rm->image_format = "pgm";
        rm->map_mode = "trinary";
        rm->free_thresh = 0.25;
        rm->occupied_thresh = 0.65;
        std::shared_ptr<nav2_msgs::srv::SaveMap::Response> rm_res;
        const bool sav = call(save_map_, rm, "save_map", err_m, rm_res) && rm_res && rm_res->result;
        if (rm_res && !sav) {err_m += " save_map result false";}
        auto fresh = [&](const std::string & f) {
            std::error_code ec;
            return std::filesystem::exists(f, ec) && std::filesystem::last_write_time(f, ec) >= t_save;
          };
        const bool files = fresh(base + ".posegraph") && fresh(base + ".yaml");
        // 탐사 끝 로봇 자세(지도): localize 모드의 시작 자세(slam_toolbox map_start_pose)로 쓴다
        std::string final_pose = "null";
        try {
          const auto t = tf_buf_->lookupTransform("map", "base_footprint", tf2::TimePointZero, std::chrono::seconds(2));
          const auto & r = t.transform.rotation;
          double roll, pitch, yaw;
          tf2::Matrix3x3(tf2::Quaternion(r.x, r.y, r.z, r.w)).getRPY(roll, pitch, yaw);
          final_pose = "[" + std::to_string(t.transform.translation.x) + "," + std::to_string(t.transform.translation.y) +
            "," + std::to_string(yaw) + "]";
        } catch (const std::exception & e) {
          err_m += std::string(" final pose: ") + e.what();
        }
        ok = ok && ser && sav && files;
        std::ofstream o(base + "_explore.json");
        o << "{\"result\":\"" << why << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"known_area_m2\":" << known_m2_.load() << ",\"goals_sent\":" << goals_sent_.load()
          << ",\"final_pose\":" << final_pose << ",\"return_to_start\":\"" << chk::json_escape(home) << "\""
          << ",\"duration_s\":" << now().seconds() - t0_
          << ",\"posegraph\":\"" << chk::json_escape(base + ".posegraph") << "\",\"map_yaml\":\""
          << chk::json_escape(base + ".yaml") << "\",\"serialize_ok\":" << (ser ? "true" : "false")
          << ",\"save_map_ok\":" << (sav ? "true" : "false") << ",\"files_exist\":" << (files ? "true" : "false")
          << ",\"errors\":[\"" << chk::json_escape(err_s) << "\",\"" << chk::json_escape(err_m) << "\"]";
        {
          std::lock_guard<std::mutex> l(mu_);
          o << ",\"loop_closures\":" << loop_times_.size() << ",\"loop_closure_t\":[";
          for (size_t i = 0; i < loop_times_.size(); ++i) {o << (i ? "," : "") << loop_times_[i];}
          o << "]";
          o << ",\"status_history\":[";
          for (size_t i = 0; i < history_.size(); ++i) {o << (i ? "," : "") << history_[i];}
          o << "],\"failed_frontiers\":[";
          for (size_t i = 0; i < failed_frontiers_.size(); ++i) {o << (i ? "," : "") << failed_frontiers_[i];}
          o << "]";
        }
        o << "}\n";
        o.close();
        RCLCPP_INFO(get_logger(), "exploration %s → %s_explore.json (ok=%d)", why.c_str(), base.c_str(), ok);
        exit_code_ = ok ? 0 : (why == "timeout" ? 3 : 2);
        rclcpp::shutdown();
      });
    worker_.detach();
  }

  bool return_to_start_{true}, have_start_{false};
  double return_timeout_s_{120.0}, settle_s_{4.0};
  std::array<double, 3> start_{0, 0, 0};
  std::vector<double> loop_times_;
  rclcpp::Subscription<slam_toolbox::msg::LoopClosureEvent>::SharedPtr loop_sub_;
  std::string map_dir_, map_name_;
  double timeout_s_{900}, t0_{0}, min_explore_s_{20}, min_known_m2_{1.0}, started_t_{-1}, resume_at_{-1};
  std::atomic<double> known_m2_{0.0};
  std::atomic<double> first_known_m2_{-1};   // on_status에서만 쓰지만 실행기가 다중 스레드라 원자형으로
  int resume_limit_{20}, resumes_{0};
  std::atomic<int> goals_sent_{0};
  std::set<std::string> seen_goals_;
  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr goal_status_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr resume_pub_;
  std::shared_ptr<tf2_ros::Buffer> tf_buf_;
  std::shared_ptr<tf2_ros::TransformListener> tf_lis_;
  rclcpp_action::Client<nav2_msgs::action::NavigateToPose>::SharedPtr nav_;
  std::atomic<bool> finishing_{false};
  std::atomic<int> exit_code_{1};
  std::mutex mu_;
  std::vector<std::string> history_, failed_frontiers_;
  std::thread worker_;
  rclcpp::Subscription<explore_lite_msgs::msg::ExploreStatus>::SharedPtr status_sub_;
  rclcpp::Subscription<rcl_interfaces::msg::Log>::SharedPtr log_sub_;
  rclcpp::Client<slam_toolbox::srv::SerializePoseGraph>::SharedPtr serialize_;
  rclcpp::Client<nav2_msgs::srv::SaveMap>::SharedPtr save_map_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto n = std::make_shared<ExploreSupervisor>();
  rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 2);
  ex.add_node(n);
  ex.spin();
  const int code = n->exit_code();
  if (rclcpp::ok()) {rclcpp::shutdown();}
  return code;
}
