// Runs ON THE ROBOT. Packs RealSense color + aligned depth + intrinsics into one
// compressed RgbdFrame (jpeg + 16-bit png) at a low rate so the PC can use them over Wi-Fi.

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/sync_policies/approximate_time.hpp>
#include <message_filters/synchronizer.hpp>
#include <opencv2/imgcodecs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "factrio_interfaces/msg/rgbd_frame.hpp"

using sensor_msgs::msg::Image;
using SyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

namespace factrio_perception
{

class RgbdRelayNode : public rclcpp::Node
{
public:
  RgbdRelayNode()
  : Node("rgbd_relay_node")
  {
    const auto color_topic = declare_parameter<std::string>("color_topic", "/camera/color/image_raw");
    const auto depth_topic = declare_parameter<std::string>(
      "depth_topic", "/camera/aligned_depth_to_color/image_raw");
    const auto info_topic = declare_parameter<std::string>("info_topic", "/camera/color/camera_info");
    const auto output_topic = declare_parameter<std::string>("output_topic", "/rgbd/frame");
    rate_hz_ = declare_parameter<double>("rate_hz", 5.0);
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 85);

    pub_ = create_publisher<factrio_interfaces::msg::RgbdFrame>(
      output_topic, rclcpp::QoS(1).best_effort());
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      info_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(info_mutex_);
        info_ = msg;
      });

    color_sub_.subscribe(this, color_topic, rclcpp::SensorDataQoS());
    depth_sub_.subscribe(this, depth_topic, rclcpp::SensorDataQoS());
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
      SyncPolicy(10), color_sub_, depth_sub_);
    sync_->registerCallback(
      std::bind(&RgbdRelayNode::on_pair, this, std::placeholders::_1, std::placeholders::_2));

    RCLCPP_INFO(
      get_logger(), "relaying %s + %s -> %s at %.1f Hz", color_topic.c_str(), depth_topic.c_str(),
      output_topic.c_str(), rate_hz_);
  }

private:
  void on_pair(const Image::ConstSharedPtr & color, const Image::ConstSharedPtr & depth)
  {
    const auto now = std::chrono::steady_clock::now();
    if (now - last_pub_ < std::chrono::duration<double>(1.0 / rate_hz_ - 0.005)) {
      return;
    }
    sensor_msgs::msg::CameraInfo::ConstSharedPtr info;
    {
      std::lock_guard<std::mutex> lock(info_mutex_);
      info = info_;
    }
    if (!info) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "waiting for camera_info");
      return;
    }
    last_pub_ = now;

    factrio_interfaces::msg::RgbdFrame frame;
    frame.header = color->header;
    frame.camera_info = *info;

    std::vector<uchar> buf;
    cv::imencode(
      ".jpg", cv_bridge::toCvShare(color, "bgr8")->image, buf,
      {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_});
    frame.color.header = color->header;
    frame.color.format = "jpeg";
    frame.color.data.assign(buf.begin(), buf.end());

    cv::imencode(".png", cv_bridge::toCvShare(depth)->image, buf, {cv::IMWRITE_PNG_COMPRESSION, 1});
    frame.depth.header = depth->header;
    frame.depth.format = "16UC1; png; mm";
    frame.depth.data.assign(buf.begin(), buf.end());

    pub_->publish(frame);
  }

  double rate_hz_;
  int jpeg_quality_;
  std::chrono::steady_clock::time_point last_pub_{};

  std::mutex info_mutex_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr info_;

  message_filters::Subscriber<Image> color_sub_;
  message_filters::Subscriber<Image> depth_sub_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Publisher<factrio_interfaces::msg::RgbdFrame>::SharedPtr pub_;
};

}  // namespace factrio_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<factrio_perception::RgbdRelayNode>());
  rclcpp::shutdown();
  return 0;
}
