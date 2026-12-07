#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <librealsense2/rs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <thread>

namespace {
std::array<double, 4> mat_to_quat(const double m[3][3]) {
  const double tr = m[0][0] + m[1][1] + m[2][2];
  double x, y, z, w;
  if (tr > 0.0) {
    const double s = std::sqrt(tr + 1.0) * 2.0;
    w = 0.25 * s;
    x = (m[2][1] - m[1][2]) / s;
    y = (m[0][2] - m[2][0]) / s;
    z = (m[1][0] - m[0][1]) / s;
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const double s = std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
    w = (m[2][1] - m[1][2]) / s;
    x = 0.25 * s;
    y = (m[0][1] + m[1][0]) / s;
    z = (m[0][2] + m[2][0]) / s;
  } else if (m[1][1] > m[2][2]) {
    const double s = std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
    w = (m[0][2] - m[2][0]) / s;
    x = (m[0][1] + m[1][0]) / s;
    y = 0.25 * s;
    z = (m[1][2] + m[2][1]) / s;
  } else {
    const double s = std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
    w = (m[1][0] - m[0][1]) / s;
    x = (m[0][2] + m[2][0]) / s;
    y = (m[1][2] + m[2][1]) / s;
    z = 0.25 * s;
  }
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  return {x / n, y / n, z / n, w / n};
}

bool query_depth_to_color_extrinsics(rs2_extrinsics &out) {
  try {
    rs2::context ctx;
    auto devs = ctx.query_devices();
    for (auto dev : devs) {
      rs2::stream_profile depth_p, color_p;
      for (auto sensor : dev.query_sensors()) {
        for (auto sp : sensor.get_stream_profiles()) {
          if (sp.stream_type() == RS2_STREAM_DEPTH && !depth_p)
            depth_p = sp;
          if (sp.stream_type() == RS2_STREAM_COLOR && !color_p)
            color_p = sp;
        }
      }
      if (depth_p && color_p) {
        out = depth_p.get_extrinsics_to(color_p);
        return true;
      }
    }
  } catch (...) {
  }
  return false;
}
}

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("pi_d435_bridge");
  auto sensor_qos = rclcpp::SensorDataQoS().keep_last(1);
  auto clock_qos = rclcpp::QoS(1).best_effort();
  auto static_qos = rclcpp::QoS(1).transient_local().reliable();

  auto pub_clock = node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", clock_qos);
  auto pub_tf_static = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf_static", static_qos);
  auto pub_rgb = node->create_publisher<sensor_msgs::msg::Image>("/camera/color/image_raw", sensor_qos);
  auto pub_info = node->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/depth/camera_info", sensor_qos);

  tf2_msgs::msg::TFMessage tf_msg;
  {
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = "camera_link";
    t.child_frame_id = "camera_depth_optical_frame";
    t.transform.rotation.x = -0.5;
    t.transform.rotation.y = 0.5;
    t.transform.rotation.z = -0.5;
    t.transform.rotation.w = 0.5;
    tf_msg.transforms.push_back(t);
  }
  {
    rs2_extrinsics extr{};
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = "camera_depth_optical_frame";
    t.child_frame_id = "camera_color_optical_frame";
    if (query_depth_to_color_extrinsics(extr)) {

      double r_tf[3][3];
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          r_tf[i][j] = extr.rotation[i * 3 + j];
      double t_tf[3]{0.0, 0.0, 0.0};
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          t_tf[i] -= r_tf[i][j] * extr.translation[j];
      auto q = mat_to_quat(r_tf);
      t.transform.translation.x = t_tf[0];
      t.transform.translation.y = t_tf[1];
      t.transform.translation.z = t_tf[2];
      t.transform.rotation.x = q[0];
      t.transform.rotation.y = q[1];
      t.transform.rotation.z = q[2];
      t.transform.rotation.w = q[3];
    } else {
      t.transform.translation.x = -0.0148;
      t.transform.translation.y = 0.0;
      t.transform.translation.z = 0.0;
      t.transform.rotation.w = 1.0;
    }
    tf_msg.transforms.push_back(t);
  }
  pub_tf_static->publish(tf_msg);

  rclcpp::Clock sys_clock(RCL_SYSTEM_TIME);
  uint64_t clock_ticks = 0;
  auto clock_timer = node->create_wall_timer(std::chrono::milliseconds(40), [&]() {
    rosgraph_msgs::msg::Clock msg;
    msg.clock = sys_clock.now();
    pub_clock->publish(msg);
    if ((++clock_ticks % 50) == 0)
      pub_tf_static->publish(tf_msg);
  });

  rs2::pipeline pipe;
  rs2::config cfg;
  cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 15);
  rs2::pipeline_profile profile = pipe.start(cfg);

  auto color_stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
  auto intr_color = color_stream.get_intrinsics();

  sensor_msgs::msg::CameraInfo info_template;
  info_template.header.frame_id = "camera_color_optical_frame";
  info_template.width = 160;
  info_template.height = 120;
  info_template.distortion_model = "plumb_bob";
  info_template.d.assign(std::begin(intr_color.coeffs), std::end(intr_color.coeffs));
  const double fx = intr_color.fx * 0.25, fy = intr_color.fy * 0.25, cx = intr_color.ppx * 0.25, cy = intr_color.ppy * 0.25;
  info_template.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
  info_template.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  info_template.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};

  std::atomic<bool> running{true};
  std::thread cam_thread([&]() {
    uint64_t frame_idx = 0;
    int consecutive_errors = 0;
    while (running.load() && rclcpp::ok()) {
      try {
        rs2::frameset fs = pipe.wait_for_frames(1500);
        auto color = fs.get_color_frame();
        if (!color) {
          ++consecutive_errors;
          continue;
        }
        consecutive_errors = 0;
        if ((++frame_idx % 3) != 0)
          continue;

        const auto stamp = sys_clock.now();
        sensor_msgs::msg::Image rgb_msg;
        rgb_msg.header.stamp = stamp;
        rgb_msg.header.frame_id = "camera_color_optical_frame";
        rgb_msg.width = 160;
        rgb_msg.height = 120;
        rgb_msg.encoding = "bgr8";
        rgb_msg.is_bigendian = 0;
        rgb_msg.step = 160 * 3;
        rgb_msg.data.resize(160 * 120 * 3);
        const uint8_t *c_src = static_cast<const uint8_t *>(color.get_data());
        const int c_stride = color.get_stride_in_bytes();
        for (int r = 0; r < 120; ++r) {
          const uint8_t *row = c_src + (4 * r) * c_stride;
          uint8_t *dst = rgb_msg.data.data() + r * 480;
          for (int c = 0; c < 160; ++c) {
            const int s = (4 * c) * 3;
            dst[c * 3 + 0] = row[s + 0];
            dst[c * 3 + 1] = row[s + 1];
            dst[c * 3 + 2] = row[s + 2];
          }
        }

        auto info_msg = info_template;
        info_msg.header.stamp = stamp;
        pub_rgb->publish(rgb_msg);
        pub_info->publish(info_msg);
      } catch (const std::exception &e) {
        ++consecutive_errors;
        RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000, "D435 RGB capture error (%d): %s",
                             consecutive_errors, e.what());
        if (consecutive_errors >= 2) {
          RCLCPP_WARN(node->get_logger(), "Restarting RealSense RGB pipeline after capture stall...");
          try {
            pipe.stop();
          } catch (...) {
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(350));
          try {
            profile = pipe.start(cfg);
            consecutive_errors = 0;
          } catch (const std::exception &restart_err) {
            RCLCPP_ERROR(node->get_logger(), "RealSense RGB pipeline restart failed: %s", restart_err.what());
          }
        }
      }
    }
  });

  RCLCPP_INFO(node->get_logger(), "pi_d435_bridge running (RGB-only 640x480@15 -> 160x120@5Hz + /clock + /tf_static)");
  rclcpp::spin(node);
  running = false;
  if (cam_thread.joinable())
    cam_thread.join();
  try {
    pipe.stop();
  } catch (...) {
  }
  rclcpp::shutdown();
  return 0;
}
