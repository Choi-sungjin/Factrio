#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <jpeglib.h>
#include <zlib.h>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace {

double monotonic_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

bool encode_rgb_jpeg(const uint8_t* rgb_data, uint32_t width, uint32_t height,
                     int quality, std::vector<uint8_t>& out) {
  jpeg_compress_struct cinfo{};
  jpeg_error_mgr jerr{};
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);

  unsigned char* mem_buf = nullptr;
  unsigned long mem_size = 0;
  jpeg_mem_dest(&cinfo, &mem_buf, &mem_size);

  cinfo.image_width = width;
  cinfo.image_height = height;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  jpeg_set_quality(&cinfo, quality, TRUE);

  jpeg_start_compress(&cinfo, TRUE);
  const size_t row_stride = static_cast<size_t>(width) * 3;
  while (cinfo.next_scanline < cinfo.image_height) {
    JSAMPROW row_ptr = const_cast<JSAMPROW>(rgb_data + cinfo.next_scanline * row_stride);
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

}  // namespace

class Ros2CamCompress : public rclcpp::Node {
 public:
  Ros2CamCompress() : Node("ros2_cam_compress") {
    auto sub_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    auto pub_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();

    rgb_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(
        "/camera/color/image_raw/compressed", pub_qos);
    rgb_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "/camera/color/camera_info", pub_qos);
    dep_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(
        "/camera/aligned_depth_to_color/image_raw/compressed", pub_qos);
    dep_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "/camera/aligned_depth_to_color/camera_info", pub_qos);

    rgb_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "/astra/source/d435/rgb/image_raw", sub_qos,
        [this](const sensor_msgs::msg::Image::SharedPtr msg) { on_rgb(msg); });
    rgb_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        "/astra/source/d435/rgb/camera_info", sub_qos,
        [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) { rgb_info_pub_->publish(*msg); });
    dep_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "/astra/source/d435/depth/image_raw", sub_qos,
        [this](const sensor_msgs::msg::Image::SharedPtr msg) { on_dep(msg); });
    dep_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        "/astra/source/d435/depth/camera_info", sub_qos,
        [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) { dep_info_pub_->publish(*msg); });

    RCLCPP_INFO(get_logger(),
                "ros2_cam_compress C++ started (D435 RGB JPEG + 16UC1 lossless zlib -> /camera/*)");
  }

 private:
  void on_rgb(const sensor_msgs::msg::Image::SharedPtr& msg) {
    const double now = monotonic_sec();
    if (now - last_rgb_ < 0.16) {
      return;
    }
    const size_t expected = static_cast<size_t>(msg->width) * msg->height * 3;
    if (msg->data.size() < expected) {
      return;
    }
    const uint8_t* src = nullptr;
    if (msg->encoding == "rgb8") {
      src = msg->data.data();
    } else if (msg->encoding == "bgr8") {
      rgb_scratch_.resize(expected);
      for (size_t i = 0; i < expected; i += 3) {
        rgb_scratch_[i] = msg->data[i + 2];
        rgb_scratch_[i + 1] = msg->data[i + 1];
        rgb_scratch_[i + 2] = msg->data[i];
      }
      src = rgb_scratch_.data();
    } else {
      return;
    }

    last_rgb_ = now;
    sensor_msgs::msg::CompressedImage out;
    out.header = msg->header;
    out.format = "jpeg";
    if (encode_rgb_jpeg(src, msg->width, msg->height, 50, out.data)) {
      rgb_pub_->publish(out);
    }
  }

  void on_dep(const sensor_msgs::msg::Image::SharedPtr& msg) {
    const double now = monotonic_sec();
    if (now - last_dep_ < 0.25) {
      return;
    }
    if (msg->data.empty()) {
      return;
    }
    last_dep_ = now;

    const uLong src_len = static_cast<uLong>(msg->data.size());
    uLong dst_len = compressBound(src_len);
    sensor_msgs::msg::CompressedImage out;
    out.header = msg->header;
    out.format = "16UC1; zlib";
    out.data.resize(dst_len);
    if (compress2(out.data.data(), &dst_len, msg->data.data(), src_len, Z_BEST_SPEED) == Z_OK) {
      out.data.resize(dst_len);
      dep_pub_->publish(out);
    }
  }

  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr rgb_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr rgb_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr dep_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr dep_info_pub_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr rgb_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr dep_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr dep_info_sub_;

  std::vector<uint8_t> rgb_scratch_;
  double last_rgb_ = 0.0;
  double last_dep_ = 0.0;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<Ros2CamCompress>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
