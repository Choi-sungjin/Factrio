#include "recycling_interfaces/stdout_channel.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <chrono>
#include <cmath>
#include <thread>
#include <bit>
#include <iostream>
#include <numbers>
using Image = sensor_msgs::msg::Image;
using Scan = sensor_msgs::msg::LaserScan;
static void read_bytes(void *p, size_t n) {
  if (!std::cin.read(static_cast<char *>(p), n))
    throw std::runtime_error("truncated sensor frame");
}
int main(int argc, char **argv) {
  static_assert(std::endian::native == std::endian::little);
  recycling::StdoutChannel protocol;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("recycling_isaac_sensors");
  auto qos = rclcpp::SensorDataQoS().keep_last(1);
  auto color = node->create_publisher<Image>("recycling_sim/rgb", qos);
  auto distance = node->create_publisher<Image>("recycling_sim/depth", qos);
  auto lidar = node->create_publisher<Scan>("recycling_sim/scan", qos);
  auto calibration =
      node->create_publisher<sensor_msgs::msg::CameraInfo>("recycling_sim/depth_info", qos);
  // The virtual OpenCR uses monotonic wall time. Keep all sim ROS nodes on that same rate
  // across Windows/WSL clock corrections; the live robot continues to use its own clock.
  const auto origin = std::chrono::steady_clock::now();
  const int64_t epoch = node->now().nanoseconds();
  auto now_ns = [&] {
    return epoch + std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - origin)
                       .count();
  };
  auto clock = node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
  std::jthread ticker([&](std::stop_token stop) {
    while (!stop.stop_requested() && rclcpp::ok()) {
      rosgraph_msgs::msg::Clock m;
      m.clock = rclcpp::Time(now_ns());
      clock->publish(m);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  try {
    int64_t previous_stamp = 0;
    while (rclcpp::ok() && std::cin.peek() != EOF) {
      if (std::cin.get() != 'T')
        throw std::runtime_error("invalid timestamp request");
      int64_t now = now_ns();
      protocol.send({reinterpret_cast<const char *>(&now), sizeof(now)});
      char magic[4];
      uint32_t w, h;
      int64_t ns;
      read_bytes(magic, 4);
      read_bytes(&w, 4);
      read_bytes(&h, 4);
      read_bytes(&ns, 8);
      const auto format = std::string_view(magic, 4);
      if ((format != "RGBD" && format != "RGS2") || w < 1 || w > 1280 || h < 1 || h > 720)
        throw std::runtime_error("invalid frame header");
      uint32_t rays = 360;
      float range_min = .02f, range_max = 8.f;
      if (format == "RGS2") {
        read_bytes(&rays, sizeof(rays));
        read_bytes(&range_min, sizeof(range_min));
        read_bytes(&range_max, sizeof(range_max));
        if (rays < 60 || rays > 12000 || !std::isfinite(range_min) || !std::isfinite(range_max) ||
            range_min < 0 || range_max <= range_min)
          throw std::runtime_error("invalid scan geometry");
      }
      builtin_interfaces::msg::Time stamp = rclcpp::Time(ns);
      auto image = [&](const char *frame, const char *encoding, unsigned stride) {
        Image m;
        m.header.stamp = stamp;
        m.header.frame_id = frame;
        m.width = w;
        m.height = h;
        m.encoding = encoding;
        m.step = w * stride;
        m.data.resize(h * m.step);
        read_bytes(m.data.data(), m.data.size());
        return m;
      };
      double k[4];
      read_bytes(k, sizeof(k));
      sensor_msgs::msg::CameraInfo info;
      info.width = w;
      info.height = h;
      info.header.stamp = stamp;
      info.header.frame_id = "camera_depth_optical_frame";
      info.distortion_model = "plumb_bob";
      info.d = {0, 0, 0, 0, 0};
      info.k = {k[0], 0, k[2], 0, k[1], k[3], 0, 0, 1};
      info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      info.p = {k[0], 0, k[2], 0, 0, k[1], k[3], 0, 0, 0, 1, 0};
      auto rgb = image("camera_color_optical_frame", "rgb8", 3);
      auto depth = image("camera_depth_optical_frame", "32FC1", 4);
      Scan s;
      s.header.stamp = stamp;
      s.header.frame_id = "base_scan";
      s.range_min = range_min;
      s.range_max = range_max;
      s.angle_min = -std::numbers::pi;
      s.angle_increment = 2 * std::numbers::pi / rays;
      s.angle_max = s.angle_min + (rays - 1) * s.angle_increment;
      if (previous_stamp > 0 && ns > previous_stamp)
        s.scan_time = static_cast<float>((ns - previous_stamp) * 1e-9);
      previous_stamp = ns;
      s.ranges.resize(rays);
      read_bytes(s.ranges.data(), rays * sizeof(float));
      color->publish(rgb);
      distance->publish(depth);
      lidar->publish(s);
      calibration->publish(info);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
}
