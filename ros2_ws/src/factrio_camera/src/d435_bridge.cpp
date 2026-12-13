#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <jpeglib.h>
#include <zlib.h>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <librealsense2/rs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

namespace {

double monotonic_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

bool encode_rgb_jpeg(const uint8_t *rgb_data, int stride, uint32_t width,
                     uint32_t height, int quality, std::vector<uint8_t> &out) {
  jpeg_compress_struct cinfo{};
  jpeg_error_mgr jerr{};
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);

  unsigned char *mem_buf = nullptr;
  unsigned long mem_size = 0;
  jpeg_mem_dest(&cinfo, &mem_buf, &mem_size);

  cinfo.image_width = width;
  cinfo.image_height = height;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  jpeg_set_quality(&cinfo, quality, TRUE);

  jpeg_start_compress(&cinfo, TRUE);
  while (cinfo.next_scanline < cinfo.image_height) {
    JSAMPROW row_ptr = const_cast<JSAMPROW>(rgb_data + cinfo.next_scanline * stride);
    jpeg_write_scanlines(&cinfo, &row_ptr, 1);
  }
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);

  if (mem_buf && mem_size > 0) {
    out.assign(mem_buf, mem_buf + mem_size);
    std::free(mem_buf);
    return true;
  }
  if (mem_buf) {
    std::free(mem_buf);
  }
  return false;
}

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

void configure_depth_sensor(const rs2::pipeline_profile &profile, const rclcpp::Logger &logger) {
  try {
    auto dev = profile.get_device();
    for (auto &sensor : dev.query_sensors()) {
      if (auto ds = sensor.as<rs2::depth_sensor>()) {
        if (ds.supports(RS2_OPTION_VISUAL_PRESET)) {
          ds.set_option(RS2_OPTION_VISUAL_PRESET, static_cast<float>(RS2_RS400_VISUAL_PRESET_DEFAULT));
        }
        if (ds.supports(RS2_OPTION_EMITTER_ENABLED)) {
          ds.set_option(RS2_OPTION_EMITTER_ENABLED, 1.0f);
        }
        if (ds.supports(RS2_OPTION_LASER_POWER)) {
          auto rng = ds.get_option_range(RS2_OPTION_LASER_POWER);
          float pwr = std::min(rng.max, std::max(rng.min, 240.0f));
          ds.set_option(RS2_OPTION_LASER_POWER, pwr);
          RCLCPP_INFO(logger, "D435 tuned: DEFAULT preset, laser_power=%.0f mW", pwr);
        }
      }
    }
  } catch (const std::exception &e) {
    RCLCPP_WARN(logger, "D435 sensor option tuning skipped: %s", e.what());
  }
}

}  // namespace

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("factrio_d435_bridge");
  auto pub_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
  auto clock_qos = rclcpp::QoS(1).best_effort();
  auto static_qos = rclcpp::QoS(1).transient_local().reliable();

  auto pub_clock = node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", clock_qos);
  auto pub_tf_static = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf_static", static_qos);

  // Direct compressed D435 publishing (zero raw-image intra-Pi DDS hop)
  auto pub_rgb = node->create_publisher<sensor_msgs::msg::CompressedImage>(
      "/camera/color/image_raw/compressed", pub_qos);
  auto pub_rgb_info = node->create_publisher<sensor_msgs::msg::CameraInfo>(
      "/camera/color/camera_info", pub_qos);
  auto pub_depth = node->create_publisher<sensor_msgs::msg::CompressedImage>(
      "/camera/aligned_depth_to_color/image_raw/compressed", pub_qos);
  auto pub_depth_info = node->create_publisher<sensor_msgs::msg::CameraInfo>(
      "/camera/aligned_depth_to_color/camera_info", pub_qos);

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
  cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_RGB8, 15);
  cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 15);
  rs2::pipeline_profile profile = pipe.start(cfg);
  configure_depth_sensor(profile, node->get_logger());
  rs2::align align_to_color(RS2_STREAM_COLOR);
  rs2::disparity_transform depth_to_disparity(true);
  rs2::disparity_transform disparity_to_depth(false);
  rs2::spatial_filter spatial_f;
  spatial_f.set_option(RS2_OPTION_FILTER_MAGNITUDE, 2.0f);
  spatial_f.set_option(RS2_OPTION_FILTER_SMOOTH_ALPHA, 0.5f);
  spatial_f.set_option(RS2_OPTION_FILTER_SMOOTH_DELTA, 20.0f);
  spatial_f.set_option(RS2_OPTION_HOLES_FILL, 0.0f);
  rs2::temporal_filter temporal_f;
  temporal_f.set_option(RS2_OPTION_FILTER_SMOOTH_ALPHA, 0.4f);
  temporal_f.set_option(RS2_OPTION_FILTER_SMOOTH_DELTA, 20.0f);
  temporal_f.set_option(RS2_OPTION_HOLES_FILL, 0.0f);

  auto color_stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
  auto intr_color = color_stream.get_intrinsics();

  sensor_msgs::msg::CameraInfo info_template;
  info_template.header.frame_id = "camera_color_optical_frame";
  info_template.width = 640;
  info_template.height = 480;
  info_template.distortion_model = "plumb_bob";
  info_template.d.assign(std::begin(intr_color.coeffs), std::end(intr_color.coeffs));
  const double fx = intr_color.fx, fy = intr_color.fy, cx = intr_color.ppx, cy = intr_color.ppy;
  info_template.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
  info_template.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  info_template.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};

  std::atomic<bool> running{true};
  std::thread cam_thread([&]() {
    uint64_t frame_idx = 0;
    int consecutive_errors = 0;
    double last_rgb_t = 0.0;
    double last_dep_t = 0.0;
    std::vector<uint8_t> depth_packed(640 * 480 * 2);

    while (running.load() && rclcpp::ok()) {
      try {
        rs2::frameset fs = pipe.wait_for_frames(1500);
        if ((++frame_idx % 2) != 0)
          continue;

        rs2::frameset aligned = align_to_color.process(fs);
        auto color = aligned.get_color_frame();
        rs2::frame depth_f = aligned.get_depth_frame();
        if (depth_f) {
          depth_f = depth_to_disparity.process(depth_f);
          depth_f = spatial_f.process(depth_f);
          depth_f = temporal_f.process(depth_f);
          depth_f = disparity_to_depth.process(depth_f);
        }
        auto depth = depth_f.as<rs2::depth_frame>();
        if (!color) {
          ++consecutive_errors;
          continue;
        }
        consecutive_errors = 0;

        const double now = monotonic_sec();
        const auto stamp = sys_clock.now();

        if (now - last_rgb_t >= 0.16) {
          last_rgb_t = now;
          sensor_msgs::msg::CompressedImage rgb_out;
          rgb_out.header.stamp = stamp;
          rgb_out.header.frame_id = "camera_color_optical_frame";
          rgb_out.format = "jpeg";
          const uint8_t *c_src = static_cast<const uint8_t *>(color.get_data());
          if (encode_rgb_jpeg(c_src, color.get_stride_in_bytes(), 640, 480, 50, rgb_out.data)) {
            pub_rgb->publish(rgb_out);
            auto info_msg = info_template;
            info_msg.header.stamp = stamp;
            pub_rgb_info->publish(info_msg);
          }
        }

        if (depth && (now - last_dep_t >= 0.25)) {
          last_dep_t = now;
          const uint8_t *d_src = static_cast<const uint8_t *>(depth.get_data());
          const int d_stride = depth.get_stride_in_bytes();
          const uint8_t *zlib_src = d_src;
          if (d_stride != 640 * 2) {
            for (int r = 0; r < 480; ++r) {
              std::memcpy(depth_packed.data() + r * 640 * 2, d_src + r * d_stride, 640 * 2);
            }
            zlib_src = depth_packed.data();
          }

          constexpr uLong src_len = 640 * 480 * 2;
          uLong dst_len = compressBound(src_len);
          sensor_msgs::msg::CompressedImage dep_out;
          dep_out.header.stamp = stamp;
          dep_out.header.frame_id = "camera_color_optical_frame";
          dep_out.format = "16UC1; zlib";
          dep_out.data.resize(dst_len);
          if (compress2(dep_out.data.data(), &dst_len, zlib_src, src_len, Z_BEST_SPEED) == Z_OK) {
            dep_out.data.resize(dst_len);
            pub_depth->publish(dep_out);
            auto info_msg = info_template;
            info_msg.header.stamp = stamp;
            pub_depth_info->publish(info_msg);
          }
        }
      } catch (const std::exception &e) {
        ++consecutive_errors;
        RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                             "D435 capture error (%d): %s", consecutive_errors, e.what());
        if (consecutive_errors >= 2) {
          RCLCPP_WARN(node->get_logger(), "Restarting RealSense pipeline after capture stall...");
          try {
            pipe.stop();
          } catch (...) {
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(350));
          try {
            profile = pipe.start(cfg);
            consecutive_errors = 0;
          } catch (const std::exception &restart_err) {
            RCLCPP_ERROR(node->get_logger(), "RealSense pipeline restart failed: %s",
                         restart_err.what());
          }
        }
      }
    }
  });

  RCLCPP_INFO(node->get_logger(),
              "factrio_d435_bridge running (direct JPEG + lossless zlib -> /camera/* + /clock + /tf_static)");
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
