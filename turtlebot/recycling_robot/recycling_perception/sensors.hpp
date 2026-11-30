#pragma once
#include "recycling_interfaces/tools.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

namespace recycling {
using Image = sensor_msgs::msg::Image;
using Scan = sensor_msgs::msg::LaserScan;
using Joints = sensor_msgs::msg::JointState;
using Odom = nav_msgs::msg::Odometry;
using Map = nav_msgs::msg::OccupancyGrid;
struct Sensors {
  rclcpp::Node &node;
  const Json &config;
  tf2_ros::Buffer tf;
  tf2_ros::TransformListener listener;
  std::mutex mutex;
  std::map<std::string, std::pair<int64_t, Clock::time_point>> arrivals;
  void received(const std::string &key, const builtin_interfaces::msg::Time &stamp) {
    auto ns = rclcpp::Time(stamp).nanoseconds();
    auto &arrival = arrivals[key];
    if (arrival.first != ns)
      arrival = {ns, Clock::now()};
  }
  Image::ConstSharedPtr rgb, depth, paired_rgb, paired_depth;
  void listen_image(bool depth_stream);
  std::pair<Image::ConstSharedPtr, Image::ConstSharedPtr> pair();
  sensor_msgs::msg::CameraInfo::ConstSharedPtr depth_info;
  void check_depth_clearance(bool stowed = false);
  Scan::ConstSharedPtr scan;
  Joints::ConstSharedPtr joints;
  Odom::ConstSharedPtr odom;
  Map::ConstSharedPtr map;
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;
  Sensors(rclcpp::Node &, const Json &);
  template <class M>
  void listen(const std::string &key, std::shared_ptr<const M> &slot, rclcpp::QoS qos) {
    auto topic = config.at("topics").at(key).get<std::string>();
    if (topic.empty())
      return;
    subscriptions.push_back(
        node.create_subscription<M>(topic, qos, [this, &slot, key](std::shared_ptr<const M> msg) {
          std::lock_guard lock(mutex);
          received(key, msg->header.stamp);
          slot = std::move(msg);
        }));
  }
  template <class M>
  std::shared_ptr<const M> latest(const std::shared_ptr<const M> &slot, const char *label,
                                  bool static_map = false) {
    std::lock_guard lock(mutex);
    if (!slot)
      throw std::runtime_error(std::string("missing ") + label);
    auto age =
        (node.now() - rclcpp::Time(slot->header.stamp, node.get_clock()->get_clock_type())).seconds();
    if (!static_map && (age < -.05 || age > .8 || Clock::now() - arrivals.at(label).second > 800ms))
      throw std::runtime_error(std::string("stale or future ") + label);
    return slot;
  }
  Json view(bool is_depth, Image::ConstSharedPtr sample = {});
  Json ranges(bool check_clearance = false);
  Json pose();
  Json alignment(const Json &args);
  Json positions();
  Json grid();
  Json observe();
  void safe();
  geometry_msgs::msg::TransformStamped transform(const std::string &target, const std::string &source);
};
} // namespace recycling
