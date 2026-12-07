// scan_range_filter_node — /scan with near returns cut, for collision_monitor (navigation.launch.xml).
//
// Why: the LiDAR sees the robot's own body 0.05-0.08 m right behind it (162-186 deg), 4-6 points in most
//   scans (bags full_1807/1813). Costmaps (obstacle_min_range) and AMCL (laser_min_range) already cut at
//   0.12 m, but collision_monitor's scan source has no range cut in this Nav2 version, so those points sat
//   inside the footprint: FootprintApproach (min_points 6) stopped on them in 9% of moving scans, and
//   PolygonStop would stop almost always.
// Does: ranges below min_range -> +inf and range_min raised to min_range (consumers treat both as invalid).
// Subscribes `in` (sensor QoS), publishes `out`.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

namespace factrio_navigation
{

class ScanRangeFilterNode : public rclcpp::Node
{
public:
  ScanRangeFilterNode()
  : Node("scan_range_filter")
  {
    const auto in_topic = declare_parameter<std::string>("in", "/scan");
    const auto out_topic = declare_parameter<std::string>("out", "/scan_cm");
    min_range_ = declare_parameter<double>("min_range", 0.12);
    // LiDAR (base_scan) sits at x = -0.064 m in base_link; filter out all points inside the robot footprint box
    // (cables, wires, arm base, chassis) so self-returns never trigger costmap/collision_monitor stops.
    lidar_x_offset_ = declare_parameter<double>("lidar_x_offset", -0.064);
    box_min_x_ = declare_parameter<double>("box_min_x", -0.220);
    box_max_x_ = declare_parameter<double>("box_max_x", 0.105);
    box_half_y_ = declare_parameter<double>("box_half_y", 0.175);
    pub_ = create_publisher<sensor_msgs::msg::LaserScan>(out_topic, rclcpp::SensorDataQoS());
    sub_ = create_subscription<sensor_msgs::msg::LaserScan>(in_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::LaserScan::UniquePtr m) {
        const float cut = static_cast<float>(min_range_);
        const double a0 = m->angle_min;
        const double da = m->angle_increment;
        for (size_t i = 0; i < m->ranges.size(); ++i) {
          float & r = m->ranges[i];
          if (!std::isfinite(r)) {continue;}
          if (r < cut) {
            r = std::numeric_limits<float>::infinity();
            continue;
          }
          const double ang = a0 + static_cast<double>(i) * da;
          const double xb = lidar_x_offset_ + static_cast<double>(r) * std::cos(ang);
          const double yb = static_cast<double>(r) * std::sin(ang);
          if (xb >= box_min_x_ && xb <= box_max_x_ && std::abs(yb) <= box_half_y_) {
            r = std::numeric_limits<float>::infinity();
          }
        }
        m->range_min = std::max(m->range_min, cut);
        pub_->publish(std::move(m));
      });
    RCLCPP_INFO(
      get_logger(),
      "%s -> %s (r < %.2f m or robot box x=[%.3f, %.3f] |y|<=%.3f cut)",
      in_topic.c_str(), out_topic.c_str(), min_range_, box_min_x_, box_max_x_, box_half_y_);
  }

private:
  double min_range_{0.12};
  double lidar_x_offset_{-0.064};
  double box_min_x_{-0.220};
  double box_max_x_{0.105};
  double box_half_y_{0.175};
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr sub_;
};

}  // namespace factrio_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_navigation::ScanRangeFilterNode>());
  rclcpp::shutdown();
  return 0;
}
