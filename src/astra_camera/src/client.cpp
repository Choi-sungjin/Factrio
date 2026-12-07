#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/image_encodings.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace astra_camera {
namespace {

using CameraInfo = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Seconds = std::chrono::duration<double>;

constexpr int kThrottleMs = 5000;
constexpr GstClockTime kPullTimeout = 100 * GST_MSECOND;
constexpr double kMaxReconnectDelay = 10.0;

struct StreamSpec {
  const char* key;
  const char* path;
  const char* image_topic;
  const char* info_topic;
  const char* default_frame;
  bool depth;
};

constexpr StreamSpec kStreams[] = {
    {"d435_rgb", "d435/rgb", "/camera/color/image_raw",
     "/camera/color/camera_info", "camera_color_optical_frame", false},
    {"d435_depth", "d435/depth", "/camera/aligned_depth_to_color/image_raw",
     "/camera/aligned_depth_to_color/camera_info",
     "camera_color_optical_frame", true},
    {"pi_rgb", "pi/rgb", "/pi_camera/image_raw", "/pi_camera/camera_info",
     "pi_camera_factrio_optical_frame", false},
    {"pi_depth", "pi/depth", "/pi_camera/depth/image_raw",
     "/pi_camera/depth/camera_info", "pi_camera_factrio_optical_frame", true},
};

struct Settings {
  int width = 640;
  int height = 480;
  int fps = 30;
  int latency_ms = 50;
  double stall_timeout = 5.0;
  double reconnect_delay = 1.0;
  std::string h264_decoder = "avdec_h264";
  const char* protocols = "tcp";
};

class Stream {
 public:
  Stream(rclcpp::Node* node, const StreamSpec& spec, std::string url,
         std::string frame_id, const Settings& settings)
      : spec_(spec),
        url_(std::move(url)),
        default_frame_(std::move(frame_id)),
        settings_(settings),
        logger_(node->get_logger().get_child(spec.key)),
        clock_(node->get_clock()) {
    const auto reliable = rclcpp::QoS(rclcpp::KeepLast(5)).reliable();
    image_pub_ = node->create_publisher<Image>(spec_.image_topic, reliable);
    info_pub_ = node->create_publisher<CameraInfo>(spec_.info_topic, reliable);
    const std::string source =
        std::string("/astra/source/") + spec_.path + "/camera_info";
    info_sub_ = node->create_subscription<CameraInfo>(
        source, rclcpp::QoS(rclcpp::KeepLast(1)).best_effort(),
        [this](CameraInfo::ConstSharedPtr msg) { OnCameraInfo(*msg); });
  }

  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  ~Stream() { Stop(); }

  void Start() {
    running_.store(true);
    worker_ = std::thread([this] { Run(); });
  }

  void Stop() {
    {
      std::lock_guard<std::mutex> lock(wait_mutex_);
      running_.store(false);
    }
    wake_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

 private:
  bool Active() const { return running_.load() && rclcpp::ok(); }

  void Wait(double seconds) {
    std::unique_lock<std::mutex> lock(wait_mutex_);
    wake_.wait_for(lock, Seconds(seconds),
                   [this] { return !running_.load(); });
  }

  std::string PipelineDescription() const {
    std::string description = "rtspsrc location=\"" + url_ +
                              "\" protocols=" + settings_.protocols +
                              " latency=" +
                              std::to_string(settings_.latency_ms) + " ! ";
    if (spec_.depth) {
      description +=
          "rtpgstdepay ! pngdec ! video/x-raw,format=GRAY16_BE ! "
          "videoconvert ! video/x-raw,format=GRAY16_LE";
    } else {
      description += "rtph264depay ! h264parse ! " + settings_.h264_decoder +
                     " ! videoconvert ! video/x-raw,format=RGB";
    }
    description += " ! appsink name=sink sync=false max-buffers=2 drop=false";
    return description;
  }

  void Run() {
    double delay = settings_.reconnect_delay;
    while (Active()) {
      bool received = false;
      try {
        received = RunSession();
      } catch (const std::exception& error) {
        RCLCPP_ERROR(logger_, "Stream failure: %s", error.what());
      }
      if (!Active()) {
        break;
      }
      delay = received ? settings_.reconnect_delay
                       : std::min(delay * 2.0, kMaxReconnectDelay);
      RCLCPP_WARN(logger_, "Reconnecting to %s in %.1f s", url_.c_str(),
                  delay);
      Wait(delay);
    }
  }

  bool RunSession() {
    GError* error = nullptr;
    GstElement* pipeline =
        gst_parse_launch(PipelineDescription().c_str(), &error);
    if (error != nullptr) {
      RCLCPP_ERROR(logger_, "Pipeline creation failed: %s", error->message);
      g_error_free(error);
      if (pipeline != nullptr) {
        gst_object_unref(pipeline);
      }
      return false;
    }
    if (pipeline == nullptr) {
      RCLCPP_ERROR(logger_, "Pipeline creation failed");
      return false;
    }
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    if (sink == nullptr) {
      RCLCPP_ERROR(logger_, "Pipeline has no appsink");
      gst_object_unref(pipeline);
      return false;
    }
    GstBus* bus = gst_element_get_bus(pipeline);
    last_pts_ = GST_CLOCK_TIME_NONE;
    bool received = false;
    if (gst_element_set_state(pipeline, GST_STATE_PLAYING) ==
        GST_STATE_CHANGE_FAILURE) {
      RCLCPP_ERROR(logger_, "Could not start %s", url_.c_str());
    } else {
      RCLCPP_INFO(logger_, "Connecting to %s", url_.c_str());
      received = Pump(GST_APP_SINK(sink), bus);
    }
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(bus);
    gst_object_unref(sink);
    gst_object_unref(pipeline);
    return received;
  }

  bool Pump(GstAppSink* sink, GstBus* bus) {
    bool received = false;
    auto last_sample = std::chrono::steady_clock::now();
    while (Active()) {
      GstMessage* message = gst_bus_pop_filtered(
          bus, static_cast<GstMessageType>(GST_MESSAGE_ERROR |
                                           GST_MESSAGE_EOS));
      if (message != nullptr) {
        LogBusMessage(message);
        gst_message_unref(message);
        break;
      }
      GstSample* sample = gst_app_sink_try_pull_sample(sink, kPullTimeout);
      if (sample != nullptr) {
        if (!received) {
          RCLCPP_INFO(logger_, "Receiving from %s", url_.c_str());
        }
        received = true;
        last_sample = std::chrono::steady_clock::now();
        HandleSample(sample);
        gst_sample_unref(sample);
        continue;
      }
      if (gst_app_sink_is_eos(sink)) {
        RCLCPP_WARN(logger_, "End of stream from %s", url_.c_str());
        break;
      }
      if (Seconds(std::chrono::steady_clock::now() - last_sample).count() >
          settings_.stall_timeout) {
        RCLCPP_WARN(logger_, "No frames from %s for %.1f s", url_.c_str(),
                    settings_.stall_timeout);
        break;
      }
    }
    return received;
  }

  void LogBusMessage(GstMessage* message) {
    if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS) {
      RCLCPP_WARN(logger_, "End of stream from %s", url_.c_str());
      return;
    }
    GError* error = nullptr;
    gchar* debug = nullptr;
    gst_message_parse_error(message, &error, &debug);
    RCLCPP_ERROR(logger_, "GStreamer error from %s: %s (%s)",
                 GST_OBJECT_NAME(GST_MESSAGE_SRC(message)),
                 error != nullptr ? error->message : "unknown",
                 debug != nullptr ? debug : "");
    if (error != nullptr) {
      g_error_free(error);
    }
    g_free(debug);
  }

  bool Validate(const GstVideoInfo& info, GstBuffer* buffer) {
    const int width = GST_VIDEO_INFO_WIDTH(&info);
    const int height = GST_VIDEO_INFO_HEIGHT(&info);
    if (width != settings_.width || height != settings_.height) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Rejecting %dx%d frame, expected %dx%d", width,
                           height, settings_.width, settings_.height);
      return false;
    }
    const GstVideoFormat expected =
        spec_.depth ? GST_VIDEO_FORMAT_GRAY16_LE : GST_VIDEO_FORMAT_RGB;
    if (GST_VIDEO_INFO_FORMAT(&info) != expected) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Rejecting frame with format %s",
                           gst_video_format_to_string(
                               GST_VIDEO_INFO_FORMAT(&info)));
      return false;
    }
    const int fps_n = GST_VIDEO_INFO_FPS_N(&info);
    const int fps_d = GST_VIDEO_INFO_FPS_D(&info);
    if (fps_n > 0 && fps_d > 0 &&
        static_cast<int64_t>(fps_n) !=
            static_cast<int64_t>(settings_.fps) * fps_d) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Rejecting stream advertised at %d/%d fps, "
                           "expected %d",
                           fps_n, fps_d, settings_.fps);
      return false;
    }
    if (GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_GAP) ||
        GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_CORRUPTED)) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Rejecting gap or corrupted frame");
      return false;
    }
    const GstClockTime pts = GST_BUFFER_PTS(buffer);
    if (GST_CLOCK_TIME_IS_VALID(pts)) {
      if (GST_CLOCK_TIME_IS_VALID(last_pts_) && pts <= last_pts_) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                             "Rejecting duplicate or out of order frame");
        return false;
      }
      last_pts_ = pts;
    }
    return true;
  }

  void HandleSample(GstSample* sample) {
    const rclcpp::Time stamp = clock_->now();
    GstCaps* caps = gst_sample_get_caps(sample);
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    if (caps == nullptr || buffer == nullptr) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Sample without caps or buffer");
      return;
    }
    GstVideoInfo info;
    if (!gst_video_info_from_caps(&info, caps)) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Unparseable caps on sample");
      return;
    }
    if (!Validate(info, buffer)) {
      return;
    }
    GstVideoFrame frame;
    if (!gst_video_frame_map(&frame, &info, buffer, GST_MAP_READ)) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Could not map frame buffer");
      return;
    }
    const size_t width = static_cast<size_t>(settings_.width);
    const size_t height = static_cast<size_t>(settings_.height);
    const size_t row_bytes = width * (spec_.depth ? 2 : 3);
    const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0);
    const auto* source =
        static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 0));
    if (source == nullptr || stride < 0 ||
        static_cast<size_t>(stride) < row_bytes) {
      gst_video_frame_unmap(&frame);
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Invalid frame stride %d for row of %zu bytes",
                           stride, row_bytes);
      return;
    }
    auto image = std::make_unique<Image>();
    image->header.stamp = stamp;
    image->width = static_cast<uint32_t>(width);
    image->height = static_cast<uint32_t>(height);
    image->encoding = spec_.depth ? sensor_msgs::image_encodings::TYPE_16UC1
                                  : sensor_msgs::image_encodings::RGB8;
    image->is_bigendian = 0;
    image->step = static_cast<uint32_t>(row_bytes);
    image->data.resize(row_bytes * height);
    for (size_t row = 0; row < height; ++row) {
      std::memcpy(image->data.data() + row * row_bytes,
                  source + row * static_cast<size_t>(stride), row_bytes);
    }
    gst_video_frame_unmap(&frame);

    std::optional<CameraInfo> calibration;
    {
      std::lock_guard<std::mutex> lock(calibration_mutex_);
      calibration = calibration_;
    }
    std::string frame_id = default_frame_;
    if (calibration && !calibration->header.frame_id.empty()) {
      frame_id = calibration->header.frame_id;
    }
    image->header.frame_id = frame_id;
    if (!rclcpp::ok()) {
      return;
    }
    image_pub_->publish(std::move(image));
    if (calibration) {
      calibration->header.stamp = stamp;
      calibration->header.frame_id = frame_id;
      info_pub_->publish(*calibration);
    } else {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "No calibration yet from /astra/source/%s",
                           spec_.path);
    }
  }

  void OnCameraInfo(const CameraInfo& msg) {
    if (msg.width != static_cast<uint32_t>(settings_.width) ||
        msg.height != static_cast<uint32_t>(settings_.height)) {
      RCLCPP_WARN_THROTTLE(logger_, *clock_, kThrottleMs,
                           "Ignoring %ux%u calibration, expected %dx%d",
                           msg.width, msg.height, settings_.width,
                           settings_.height);
      return;
    }
    std::lock_guard<std::mutex> lock(calibration_mutex_);
    if (!calibration_) {
      RCLCPP_INFO(logger_, "Calibration received for frame %s",
                  msg.header.frame_id.c_str());
    }
    calibration_ = msg;
  }

  const StreamSpec spec_;
  const std::string url_;
  const std::string default_frame_;
  const Settings settings_;
  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Publisher<Image>::SharedPtr image_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr info_pub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr info_sub_;
  std::mutex calibration_mutex_;
  std::optional<CameraInfo> calibration_;
  std::mutex wait_mutex_;
  std::condition_variable wake_;
  std::atomic<bool> running_{false};
  std::thread worker_;
  GstClockTime last_pts_ = GST_CLOCK_TIME_NONE;
};

}

class RtspClient : public rclcpp::Node {
 public:
  RtspClient() : rclcpp::Node("rtsp_client") {
    Settings settings;
    settings.width = declare_parameter("width", settings.width);
    settings.height = declare_parameter("height", settings.height);
    settings.fps = declare_parameter("fps", settings.fps);
    settings.latency_ms = declare_parameter("latency_ms", settings.latency_ms);
    settings.stall_timeout =
        declare_parameter("stall_timeout_sec", settings.stall_timeout);
    settings.reconnect_delay =
        declare_parameter("reconnect_delay_sec", settings.reconnect_delay);
    settings.h264_decoder =
        declare_parameter("h264_decoder", settings.h264_decoder);
    const std::string transport =
        declare_parameter("transport", std::string("tcp"));
    if (transport == "tcp") {
      settings.protocols = "tcp";
    } else if (transport == "udp") {
      settings.protocols = "udp";
    } else {
      throw std::invalid_argument("transport must be tcp or udp, got '" +
                                  transport + "'");
    }
    settings.stall_timeout = std::max(settings.stall_timeout, 0.5);
    settings.reconnect_delay = std::max(settings.reconnect_delay, 0.1);
    for (const StreamSpec& spec : kStreams) {
      const std::string key = spec.key;
      const std::string url = declare_parameter(
          key + "_url", std::string("rtsp://127.0.0.1:8554/") + spec.path);
      const std::string frame_id = declare_parameter(
          key + "_frame_id", std::string(spec.default_frame));
      if (url.empty()) {
        RCLCPP_INFO(get_logger(), "%s disabled", spec.key);
        continue;
      }
      streams_.push_back(
          std::make_unique<Stream>(this, spec, url, frame_id, settings));
    }
    for (const auto& stream : streams_) {
      stream->Start();
    }
  }

  ~RtspClient() override {
    for (const auto& stream : streams_) {
      stream->Stop();
    }
  }

 private:
  std::vector<std::unique_ptr<Stream>> streams_;
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  gst_init(&argc, &argv);
  {
    auto node = std::make_shared<astra_camera::RtspClient>();
    rclcpp::spin(node);
  }
  rclcpp::shutdown();
  gst_deinit();
  return 0;
}
