// scan_range_filter_node — /scan with near returns cut, for collision_monitor (navigation.launch.xml).
//
// Why: the LiDAR sees the robot's own body 0.05-0.08 m right behind it (162-186 deg), 4-6 points in most
//   scans (bags full_1807/1813). Costmaps (obstacle_min_range) and AMCL (laser_min_range) already cut at
//   0.12 m, but collision_monitor's scan source has no range cut in this Nav2 version, so those points sat
//   inside the footprint: FootprintApproach (min_points 6) stopped on them in 9% of moving scans, and
//   PolygonStop would stop almost always.
// Does: ranges below min_range -> quiet_NaN and range_min raised to min_range (never +inf, so no consumer can
//   mistake a filtered self-body hit for a max-range clear ray). Returns that land inside the robot body box
//   (base_footprint, a few mm inside the 285 x 310 mm footprint: cables, Pi camera mast, arm base) are cut the
//   same way; an outside obstacle can never be inside the footprint, so this only removes self-hits
//   (idea from feat/astra-real-robot 1e36e6a/48c1379; their LiDAR offset -0.064 is replaced by this URDF's -0.036).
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
    lidar_x_ = declare_parameter<double>("lidar_x", -0.036);  // base_scan in base_footprint (URDF scan_joint)
    box_min_x_ = declare_parameter<double>("box_min_x", -0.195);
    box_max_x_ = declare_parameter<double>("box_max_x", 0.080);
    box_half_y_ = declare_parameter<double>("box_half_y", 0.150);
    // Publish /scan_cm with RELIABLE QoS (DDS-compatible with both RELIABLE and BEST_EFFORT subscribers) so
    // localhost SHM bursts never drop filtered scans into collision_monitor and cause false stop-and-go braking.
    pub_ = create_publisher<sensor_msgs::msg::LaserScan>(out_topic, rclcpp::QoS(10).reliable());
    sub_ = create_subscription<sensor_msgs::msg::LaserScan>(in_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::LaserScan::UniquePtr m) {
        const float cut = static_cast<float>(min_range_);
        for (size_t i = 0; i < m->ranges.size(); ++i) {
          float & r = m->ranges[i];
          if (!std::isfinite(r)) {continue;}
          if (r < cut) {
            r = std::numeric_limits<float>::quiet_NaN();
            continue;
          }
          const double a = m->angle_min + static_cast<double>(i) * m->angle_increment;
          const double x = lidar_x_ + r * std::cos(a);
          const double y = r * std::sin(a);
          if (x >= box_min_x_ && x <= box_max_x_ && std::abs(y) <= box_half_y_) {
            r = std::numeric_limits<float>::quiet_NaN();
          }
        }
        m->range_min = std::max(m->range_min, cut);
        pub_->publish(std::move(m));
      });
    RCLCPP_INFO(
      get_logger(), "%s -> %s (ranges < %.2f m or inside body box x [%.3f, %.3f] |y| <= %.3f cut)",
      in_topic.c_str(), out_topic.c_str(), min_range_, box_min_x_, box_max_x_, box_half_y_);
  }

private:
  double min_range_{0.12};
  double lidar_x_{-0.036}, box_min_x_{-0.195}, box_max_x_{0.080}, box_half_y_{0.150};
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
