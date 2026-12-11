// nav_startup_watchdog_node — retries a Nav2 bringup that aborted (simplified port of Project2 Turtle Ninja
// startup_lifecycle_watchdog).
//
// Why: a lifecycle manager gives up for good when one node fails to activate, e.g. the costmaps wait
//   60 s for base_link -> map ("Failed to activate global_costmap because transform ... did not become
//   available before timeout" -> "Aborting bringup") when the robot bringup / AMCL is late or Wi-Fi drops
//   TF. Nav2 then stays down until someone restarts it, and mission_node only sees "Nav2 server unavailable".
// Does: every `period_s` asks each manager in `managers` `<manager>/is_active`. A manager that has not
//   been active for `grace_s` (longer than the 60 s TF wait, so a startup still in progress is left alone)
//   gets RESET then STARTUP through `<manager>/manage_nodes`, at most `max_retries` times. Once active it is
//   left alone for good (a later failure is a runtime problem, not a startup one).
//   Only navigation by default: RESET of lifecycle_manager_localization would restart AMCL at its
//   initial_pose parameter, wrong once the robot has moved.
// Calls services only; publishes nothing.

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nav2_msgs/srv/manage_lifecycle_nodes.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace factrio_navigation
{

using ManageNodes = nav2_msgs::srv::ManageLifecycleNodes;
using Trigger = std_srvs::srv::Trigger;

class NavStartupWatchdogNode : public rclcpp::Node
{
public:
  NavStartupWatchdogNode()
  : Node("nav_startup_watchdog")
  {
    const auto names = declare_parameter<std::vector<std::string>>(
      "managers", std::vector<std::string>{"lifecycle_manager_navigation"});
    const double period = declare_parameter<double>("period_s", 2.0);
    grace_s_ = declare_parameter<double>("grace_s", 75.0);
    max_retries_ = static_cast<int>(declare_parameter<int>("max_retries", 3));
    reply_timeout_s_ = declare_parameter<double>("reply_timeout_s", 90.0);  // STARTUP may wait 60 s for TF
    for (const auto & n : names) {
      auto m = std::make_shared<Manager>();
      m->name = n;
      m->is_active = create_client<Trigger>("/" + n + "/is_active");
      m->manage = create_client<ManageNodes>("/" + n + "/manage_nodes");
      m->since = now();
      managers_.push_back(m);
    }
    timer_ = create_wall_timer(std::chrono::duration<double>(period), [this] {tick();});
    RCLCPP_INFO(get_logger(), "watching %zu manager(s): RESET + STARTUP after %.0f s not active, max %d",
      managers_.size(), grace_s_, max_retries_);
  }

private:
  struct Manager
  {
    std::string name;
    rclcpp::Client<Trigger>::SharedPtr is_active;
    rclcpp::Client<ManageNodes>::SharedPtr manage;
    rclcpp::Time since{0, 0, RCL_ROS_TIME};   // start of the current wait (launch or last retry)
    rclcpp::Time sent{0, 0, RCL_ROS_TIME};
    bool busy{false}, done{false};
    int retries{0};
  };

  void tick()
  {
    for (auto & m : managers_) {
      if (m->done) {continue;}
      if (m->busy) {
        // a manager answers is_active only after its running command: a lost or stuck request must not stall us
        if ((now() - m->sent).seconds() < reply_timeout_s_) {continue;}
        m->is_active->prune_pending_requests();
        m->manage->prune_pending_requests();
        m->busy = false;
        RCLCPP_WARN(get_logger(), "%s: no reply for %.0f s", m->name.c_str(), reply_timeout_s_);
      }
      if (!m->is_active->service_is_ready()) {continue;}
      m->busy = true;
      m->sent = now();
      m->is_active->async_send_request(std::make_shared<Trigger::Request>(),
        [this, m](rclcpp::Client<Trigger>::SharedFuture f) {
          m->busy = false;
          on_state(m, f.get()->success);
        });
    }
  }

  void on_state(const std::shared_ptr<Manager> & m, bool active)
  {
    if (active) {
      m->done = true;
      RCLCPP_INFO(get_logger(), "%s active (retries %d)", m->name.c_str(), m->retries);
      return;
    }
    const double waited = (now() - m->since).seconds();
    if (waited < grace_s_) {return;}
    if (m->retries >= max_retries_) {
      m->done = true;
      RCLCPP_ERROR(get_logger(), "%s still not active after %d retries: giving up (restart Nav2)",
        m->name.c_str(), m->retries);
      return;
    }
    ++m->retries;
    RCLCPP_WARN(get_logger(), "%s not active for %.0f s -> RESET + STARTUP (retry %d/%d)", m->name.c_str(), waited,
      m->retries, max_retries_);
    send(m, ManageNodes::Request::RESET, [this, m](bool) {
        send(m, ManageNodes::Request::STARTUP, [this, m](bool ok) {
            // succeeded: a fresh grace period; failed (usually after waiting out the 60 s TF timeout): retry in 10 s
            m->since = ok ? now() : now() - rclcpp::Duration::from_seconds(std::max(0.0, grace_s_ - 10.0));
            RCLCPP_INFO(get_logger(), "%s STARTUP %s", m->name.c_str(), ok ? "succeeded" : "failed");
          });
      });
  }

  void send(const std::shared_ptr<Manager> & m, uint8_t command, std::function<void(bool)> done)
  {
    auto req = std::make_shared<ManageNodes::Request>();
    req->command = command;
    m->busy = true;
    m->sent = now();
    m->manage->async_send_request(req,
      [m, done](rclcpp::Client<ManageNodes>::SharedFuture f) {
        m->busy = false;
        done(f.get()->success);
      });
  }

  double grace_s_{75.0}, reply_timeout_s_{90.0};
  int max_retries_{3};
  std::vector<std::shared_ptr<Manager>> managers_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::NavStartupWatchdogNode>());
  rclcpp::shutdown();
  return 0;
}
