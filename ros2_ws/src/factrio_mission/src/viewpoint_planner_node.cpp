// Next search viewpoint (subscribe + service only; it never commands the robot).
//
// The mission calls ~/next_viewpoint after the fixed search scans when fewer trash items than expected were
// found, drives there with Nav2, runs the returned capture frames (arm joint1..4, trash_search_node
// ~/capture after each) and asks again. A viewpoint Nav2 could not reach goes back in `exclude` (with the
// mission's own retry timer), so a box carried into the path only skips that viewpoint for a while.
//
// Inputs
//   /map                          (OccupancyGrid, transient_local)  walls / bins
//   /trash_search_node/coverage   (OccupancyGrid, transient_local)  unseen floor = unseen_value
//   /global_costmap/costmap       (OccupancyGrid, transient_local)  reachability + boxes / marked trash
//   TF map -> base_footprint
// Outputs
//   ~/next_viewpoint (factrio_interfaces/NextViewpoint)
//   ~/viewpoint      (PoseStamped, transient_local)   last answer, RViz / bag
//   ~/score          (OccupancyGrid, transient_local) best m^2/s per candidate cell, 1..100, -1 = none

#include <cmath>
#include <memory>
#include <mutex>
#include <string>

#include <ament_index_cpp/get_package_share_path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/exceptions.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "factrio_interfaces/srv/next_viewpoint.hpp"
#include "factrio_mission/viewpoint_planner.hpp"

using factrio_interfaces::srv::NextViewpoint;
using nav_msgs::msg::OccupancyGrid;

namespace factrio_mission
{

class ViewpointPlannerNode : public rclcpp::Node
{
public:
  ViewpointPlannerNode()
  : Node("viewpoint_planner_node")
  {
    std::string path = declare_parameter<std::string>("templates_path", "");
    if (path.empty()) {
      path = (ament_index_cpp::get_package_share_path("factrio_mission") / "config" / "view_templates.json").string();
    }
    planner_.load_templates(path);
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
    use_costmap_ = declare_parameter<bool>("use_costmap", true);

    p_.cand_step_m = declare_parameter("cand_step_m", p_.cand_step_m);
    p_.n_yaw = declare_parameter("n_yaw", p_.n_yaw);
    p_.unseen_value = declare_parameter("unseen_value", p_.unseen_value);
    p_.inscribed_cost = declare_parameter("inscribed_cost", p_.inscribed_cost);
    p_.robot_radius_m = declare_parameter("robot_radius_m", p_.robot_radius_m);
    p_.start_free_radius_m = declare_parameter("start_free_radius_m", p_.start_free_radius_m);
    p_.near_wall_weight = declare_parameter("near_wall_weight", p_.near_wall_weight);
    p_.wall_height_m = declare_parameter("wall_height_m", p_.wall_height_m);
    p_.obstacle_height_m = declare_parameter("obstacle_height_m", p_.obstacle_height_m);
    p_.min_frame_gain_m2 = declare_parameter("min_frame_gain_m2", p_.min_frame_gain_m2);
    p_.min_gain_m2 = declare_parameter("min_gain_m2", p_.min_gain_m2);
    p_.drive_mps = declare_parameter("drive_mps", p_.drive_mps);
    p_.drive_overhead_s = declare_parameter("drive_overhead_s", p_.drive_overhead_s);
    p_.frame_s = declare_parameter("frame_s", p_.frame_s);
    p_.ring_change_s = declare_parameter("ring_change_s", p_.ring_change_s);

    const auto latched = rclcpp::QoS(1).reliable().transient_local();
    map_sub_ = create_subscription<OccupancyGrid>(
      declare_parameter<std::string>("map_topic", "/map"), latched,
      [this](OccupancyGrid::ConstSharedPtr m) {std::lock_guard<std::mutex> lk(mutex_); map_ = to_grid(*m);});
    cov_sub_ = create_subscription<OccupancyGrid>(
      declare_parameter<std::string>("coverage_topic", "/trash_search_node/coverage"), latched,
      [this](OccupancyGrid::ConstSharedPtr m) {std::lock_guard<std::mutex> lk(mutex_); cov_ = to_grid(*m);});
    cost_sub_ = create_subscription<OccupancyGrid>(
      declare_parameter<std::string>("costmap_topic", "/global_costmap/costmap"), latched,
      [this](OccupancyGrid::ConstSharedPtr m) {std::lock_guard<std::mutex> lk(mutex_); cost_ = to_grid(*m);});

    vp_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("~/viewpoint", latched);
    score_pub_ = create_publisher<OccupancyGrid>("~/score", latched);
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    srv_ = create_service<NextViewpoint>(
      "~/next_viewpoint",
      [this](NextViewpoint::Request::ConstSharedPtr req, NextViewpoint::Response::SharedPtr res) {
        on_request(*req, *res);
      });
    RCLCPP_INFO(
      get_logger(), "%zu view templates (%s), cell %.3f m", planner_.templates().size(), path.c_str(),
      planner_.template_cell());
  }

private:
  static Grid to_grid(const OccupancyGrid & m)
  {
    Grid g;
    g.resolution = m.info.resolution;
    g.origin_x = m.info.origin.position.x;
    g.origin_y = m.info.origin.position.y;
    g.width = static_cast<int>(m.info.width);
    g.height = static_cast<int>(m.info.height);
    g.data.assign(m.data.begin(), m.data.end());
    return g;
  }

  void on_request(const NextViewpoint::Request & req, NextViewpoint::Response & res)
  {
    double rx, ry;
    try {
      const auto tf = tf_buffer_->lookupTransform(map_frame_, base_frame_, tf2::TimePointZero);
      rx = tf.transform.translation.x;
      ry = tf.transform.translation.y;
    } catch (const tf2::TransformException & e) {
      res.found = false;
      res.message = std::string("no robot pose: ") + e.what();
      RCLCPP_WARN(get_logger(), "%s", res.message.c_str());
      return;
    }
    Grid map, cov, cost;
    {
      std::lock_guard<std::mutex> lk(mutex_);
      map = map_;
      cov = cov_;
      cost = cost_;
    }
    ViewpointParams p = p_;
    if (req.min_gain_m2 > 0) {p.min_gain_m2 = req.min_gain_m2;}
    for (const auto & e : req.exclude) {p.exclude.push_back({e.x, e.y, e.z});}

    const auto t0 = now();
    const auto r = planner_.plan(map, cov, use_costmap_ && cost.valid() ? &cost : nullptr, rx, ry, p);
    const double dt = (now() - t0).seconds();

    res.found = r.found;
    res.message = r.message;
    res.gain_m2 = r.gain_m2;
    res.unseen_m2 = r.unseen_m2;
    res.path_m = r.path_m;
    res.est_time_s = r.est_time_s;
    res.pose.header.frame_id = map_frame_;
    res.pose.header.stamp = now();
    if (r.found) {
      res.pose.pose.position.x = r.x;
      res.pose.pose.position.y = r.y;
      res.pose.pose.orientation.z = std::sin(0.5 * r.yaw);
      res.pose.pose.orientation.w = std::cos(0.5 * r.yaw);
      for (size_t i = 0; i < r.frames.size(); ++i) {
        const auto & v = planner_.templates()[r.frames[i]];
        res.frame_q.insert(res.frame_q.end(), v.q.begin(), v.q.end());
        res.frame_pitch_deg.push_back(v.pitch_deg);
        res.frame_gain_m2.push_back(r.frame_gain_m2[i]);
      }
      vp_pub_->publish(res.pose);
    }
    publish_score(r);
    RCLCPP_INFO(
      get_logger(),
      "next_viewpoint from (%.2f, %.2f): %s | (%.2f, %.2f, %.0f deg) gain %.3f / unseen %.3f m^2, "
      "path %.2f m, %zu frames, est %.1f s, %.4f m^2/s | %d candidates, %d excluded, %.2f s",
      rx, ry, r.message.c_str(), r.x, r.y, r.yaw * 180.0 / M_PI, r.gain_m2, r.unseen_m2, r.path_m,
      r.frames.size(), r.est_time_s, r.score, r.n_candidates, static_cast<int>(req.exclude.size()), dt);
  }

  void publish_score(const ViewpointResult & r)
  {
    if (r.score_grid.empty()) {return;}
    float lo = INFINITY, hi = -INFINITY;
    for (float s : r.score_grid) {
      if (!std::isnan(s)) {lo = std::min(lo, s); hi = std::max(hi, s);}
    }
    OccupancyGrid g;
    g.header.frame_id = map_frame_;
    g.header.stamp = now();
    g.info.resolution = static_cast<float>(r.grid_cell);
    g.info.width = r.grid_w;
    g.info.height = r.grid_h;
    g.info.origin.position.x = r.grid_origin_x;
    g.info.origin.position.y = r.grid_origin_y;
    g.info.origin.orientation.w = 1.0;
    g.data.resize(r.score_grid.size());
    for (size_t k = 0; k < r.score_grid.size(); ++k) {
      const float s = r.score_grid[k];
      g.data[k] = std::isnan(s) ? -1 :
        static_cast<int8_t>(1 + std::lround(99.0 * (hi > lo ? (s - lo) / (hi - lo) : 1.0)));
    }
    score_pub_->publish(g);
  }

  ViewpointPlanner planner_;
  ViewpointParams p_;
  std::string map_frame_, base_frame_;
  bool use_costmap_{true};
  std::mutex mutex_;
  Grid map_, cov_, cost_;
  rclcpp::Subscription<OccupancyGrid>::SharedPtr map_sub_, cov_sub_, cost_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr vp_pub_;
  rclcpp::Publisher<OccupancyGrid>::SharedPtr score_pub_;
  rclcpp::Service<NextViewpoint>::SharedPtr srv_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
};

}  // namespace factrio_mission

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_mission::ViewpointPlannerNode>());
  rclcpp::shutdown();
  return 0;
}
