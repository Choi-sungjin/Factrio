#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/rtsp-server/rtsp-server.h>
#include <gst/video/video.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace astra_camera {
namespace {

using sensor_msgs::msg::Image;

constexpr char kColorLaunch[] =
    "( appsrc name=src is-live=true format=time do-timestamp=true block=false "
    "! queue leaky=downstream max-size-buffers=2 max-size-bytes=0 "
    "max-size-time=0 "
    "! videoconvert ! video/x-raw,format=I420 "
    "! x264enc tune=zerolatency speed-preset=ultrafast key-int-max=30 "
    "! rtph264pay name=pay0 pt=96 config-interval=-1 )";

constexpr char kDepthLaunch[] =
    "( appsrc name=src is-live=true format=time do-timestamp=true block=false "
    "! queue leaky=downstream max-size-buffers=2 max-size-bytes=0 "
    "max-size-time=0 "
    "! pngenc compression-level=1 snapshot=false "
    "! rtpgstpay name=pay0 pt=96 config-interval=1 )";

constexpr std::size_t kWidth = 640;
constexpr std::size_t kHeight = 480;
constexpr gint kFpsN = 30;
constexpr gint kFpsD = 1;

constexpr char kCameras[][8] = {"d435", "pi"};
constexpr char kKinds[][8] = {"rgb", "depth"};

struct ColorFormat {
  const char* encoding;
  GstVideoFormat format;
  std::size_t bytes;
};

constexpr ColorFormat kColorFormats[] = {
    {"rgb8", GST_VIDEO_FORMAT_RGB, 3},   {"bgr8", GST_VIDEO_FORMAT_BGR, 3},
    {"rgba8", GST_VIDEO_FORMAT_RGBA, 4}, {"bgra8", GST_VIDEO_FORMAT_BGRA, 4},
    {"mono8", GST_VIDEO_FORMAT_GRAY8, 1}};

struct CapsDeleter {
  void operator()(GstCaps* caps) const { gst_caps_unref(caps); }
};

struct BufferDeleter {
  void operator()(GstBuffer* buffer) const { gst_buffer_unref(buffer); }
};

using CapsPtr = std::unique_ptr<GstCaps, CapsDeleter>;
using BufferPtr = std::unique_ptr<GstBuffer, BufferDeleter>;

struct Frame {
  CapsPtr caps;
  BufferPtr buffer;
};

bool HostIsBigEndian() { return G_BYTE_ORDER == G_BIG_ENDIAN; }

uint16_t ReadDepthMillimetres(const uint8_t* pixel, bool is_float,
                              bool big_endian) {
  if (!is_float) {
    return big_endian ? static_cast<uint16_t>((pixel[0] << 8) | pixel[1])
                      : static_cast<uint16_t>((pixel[1] << 8) | pixel[0]);
  }
  uint8_t bytes[4];
  std::memcpy(bytes, pixel, sizeof(bytes));
  if (big_endian != HostIsBigEndian()) {
    std::swap(bytes[0], bytes[3]);
    std::swap(bytes[1], bytes[2]);
  }
  float metres = 0.0f;
  std::memcpy(&metres, bytes, sizeof(metres));
  if (!std::isfinite(metres) || metres <= 0.0f) {
    return 0;
  }
  const double millimetres = std::round(static_cast<double>(metres) * 1000.0);
  return millimetres >= 65535.0 ? 65535 : static_cast<uint16_t>(millimetres);
}

bool PackFrame(const Image& msg, bool depth, Frame* frame,
               std::string* error) {
  GstVideoFormat format = GST_VIDEO_FORMAT_UNKNOWN;
  std::size_t source_bytes = 0;
  bool is_float = false;
  if (depth) {
    format = GST_VIDEO_FORMAT_GRAY16_BE;
    if (msg.encoding == "16UC1" || msg.encoding == "mono16") {
      source_bytes = 2;
    } else if (msg.encoding == "32FC1") {
      source_bytes = 4;
      is_float = true;
    }
  } else {
    for (const ColorFormat& candidate : kColorFormats) {
      if (msg.encoding == candidate.encoding) {
        format = candidate.format;
        source_bytes = candidate.bytes;
      }
    }
  }
  if (source_bytes == 0) {
    *error = "unsupported encoding '" + msg.encoding + "'";
    return false;
  }
  const std::size_t width = msg.width;
  const std::size_t height = msg.height;
  const std::size_t row = width * source_bytes;
  if (width != kWidth || height != kHeight) {
    *error = "resolution " + std::to_string(width) + "x" +
             std::to_string(height) + " is not " + std::to_string(kWidth) +
             "x" + std::to_string(kHeight);
    return false;
  }
  const std::size_t step = msg.step;
  if (step < row || msg.data.size() < step * (height - 1) + row) {
    *error = "step " + std::to_string(msg.step) + " or data size " +
             std::to_string(msg.data.size()) + " too small for " +
             std::to_string(width) + "x" + std::to_string(height) + " " +
             msg.encoding;
    return false;
  }

  GstVideoInfo info;
  gst_video_info_init(&info);
  if (!gst_video_info_set_format(&info, format, kWidth, kHeight)) {
    *error = "invalid video info";
    return false;
  }
  info.fps_n = kFpsN;
  info.fps_d = kFpsD;
  CapsPtr caps(gst_video_info_to_caps(&info));
  BufferPtr buffer(
      gst_buffer_new_allocate(nullptr, GST_VIDEO_INFO_SIZE(&info), nullptr));
  if (!caps || !buffer) {
    *error = "allocation failed";
    return false;
  }
  GstMapInfo map;
  if (!gst_buffer_map(buffer.get(), &map, GST_MAP_WRITE)) {
    *error = "buffer map failed";
    return false;
  }
  const std::size_t stride = GST_VIDEO_INFO_PLANE_STRIDE(&info, 0);
  const std::size_t out_row = depth ? width * 2 : row;
  const bool big_endian = msg.is_bigendian != 0;
  for (std::size_t y = 0; y < height; ++y) {
    const uint8_t* source = msg.data.data() + y * step;
    uint8_t* target = map.data + y * stride;
    if (depth) {
      for (std::size_t x = 0; x < width; ++x) {
        const uint16_t value =
            ReadDepthMillimetres(source + x * source_bytes, is_float,
                                 big_endian);
        target[2 * x] = static_cast<uint8_t>(value >> 8);
        target[2 * x + 1] = static_cast<uint8_t>(value & 0xff);
      }
    } else {
      std::memcpy(target, source, row);
    }
    if (stride > out_row) {
      std::memset(target + out_row, 0, stride - out_row);
    }
  }
  gst_buffer_unmap(buffer.get(), &map);
  frame->caps = std::move(caps);
  frame->buffer = std::move(buffer);
  return true;
}

class Stream {
 public:
  Stream(std::string path, bool depth, rclcpp::Logger logger,
         rclcpp::Clock::SharedPtr clock)
      : path_(std::move(path)),
        depth_(depth),
        logger_(std::move(logger)),
        clock_(std::move(clock)) {}

  ~Stream() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (Sink& sink : sinks_) {
      Release(&sink);
    }
    sinks_.clear();
  }

  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  const std::string& path() const { return path_; }

  GstRTSPMediaFactory* CreateFactory() {
    GstRTSPMediaFactory* factory = gst_rtsp_media_factory_new();
    gst_rtsp_media_factory_set_launch(factory,
                                      depth_ ? kDepthLaunch : kColorLaunch);
    gst_rtsp_media_factory_set_shared(factory, TRUE);
    gst_rtsp_media_factory_set_suspend_mode(factory,
                                            GST_RTSP_SUSPEND_MODE_NONE);
    g_signal_connect(factory, "media-configure",
                     G_CALLBACK(&Stream::OnMediaConfigure), this);
    return factory;
  }

  void OnImage(Image::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = std::move(msg);
    if (sinks_.empty()) {
      return;
    }
    Frame frame;
    if (!Pack(*latest_, &frame)) {
      return;
    }
    for (Sink& sink : sinks_) {
      PushLocked(&sink, frame);
    }
  }

 private:
  struct Sink {
    GstRTSPMedia* media = nullptr;
    GstElement* appsrc = nullptr;
    GstCaps* caps = nullptr;
    bool fed = false;
  };

  static void OnMediaConfigure(GstRTSPMediaFactory*, GstRTSPMedia* media,
                               gpointer data) {
    static_cast<Stream*>(data)->Attach(media);
  }

  static void OnMediaUnprepared(GstRTSPMedia* media, gpointer data) {
    static_cast<Stream*>(data)->Detach(media);
  }

  static void OnNeedData(GstAppSrc* appsrc, guint, gpointer data) {
    static_cast<Stream*>(data)->Prime(GST_ELEMENT(appsrc));
  }

  void Attach(GstRTSPMedia* media) {
    GstElement* bin = gst_rtsp_media_get_element(media);
    if (bin == nullptr) {
      RCLCPP_ERROR(logger_, "%s: media without element", path_.c_str());
      return;
    }
    GstElement* appsrc = gst_bin_get_by_name_recurse_up(GST_BIN(bin), "src");
    gst_object_unref(bin);
    if (appsrc == nullptr) {
      RCLCPP_ERROR(logger_, "%s: media without appsrc", path_.c_str());
      return;
    }
    GstAppSrc* app = GST_APP_SRC(appsrc);
    gst_app_src_set_stream_type(app, GST_APP_STREAM_TYPE_STREAM);
    gst_app_src_set_max_buffers(app, 2);
    gst_app_src_set_max_bytes(app, 0);
    gst_app_src_set_leaky_type(app, GST_APP_LEAKY_TYPE_DOWNSTREAM);
    gst_app_src_set_latency(app, 0, GST_CLOCK_TIME_NONE);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      Sink sink;
      sink.media = GST_RTSP_MEDIA(g_object_ref(media));
      sink.appsrc = appsrc;
      sinks_.push_back(sink);
    }
    g_signal_connect(media, "unprepared",
                     G_CALLBACK(&Stream::OnMediaUnprepared), this);
    g_signal_connect(appsrc, "need-data", G_CALLBACK(&Stream::OnNeedData),
                     this);
    RCLCPP_INFO(logger_, "%s: client media configured", path_.c_str());
  }

  void Detach(GstRTSPMedia* media) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = sinks_.begin(); it != sinks_.end();) {
      if (it->media == media) {
        Release(&*it);
        it = sinks_.erase(it);
        RCLCPP_INFO(logger_, "%s: client media released", path_.c_str());
      } else {
        ++it;
      }
    }
  }

  void Prime(GstElement* appsrc) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!latest_) {
      return;
    }
    for (Sink& sink : sinks_) {
      if (sink.appsrc != appsrc || sink.fed) {
        continue;
      }
      Frame frame;
      if (Pack(*latest_, &frame)) {
        PushLocked(&sink, frame);
      }
    }
  }

  bool Pack(const Image& msg, Frame* frame) {
    std::string error;
    if (PackFrame(msg, depth_, frame, &error)) {
      return true;
    }
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "%s: dropping frame: %s",
                         path_.c_str(), error.c_str());
    return false;
  }

  void PushLocked(Sink* sink, const Frame& frame) {
    GstAppSrc* app = GST_APP_SRC(sink->appsrc);
    if (sink->caps == nullptr ||
        !gst_caps_is_equal(sink->caps, frame.caps.get())) {
      gst_app_src_set_caps(app, frame.caps.get());
      if (sink->caps != nullptr) {
        gst_caps_unref(sink->caps);
      }
      sink->caps = gst_caps_ref(frame.caps.get());
    }
    const GstFlowReturn result =
        gst_app_src_push_buffer(app, gst_buffer_ref(frame.buffer.get()));
    if (result == GST_FLOW_OK) {
      sink->fed = true;
      return;
    }
    if (sink->caps != nullptr) {
      gst_caps_unref(sink->caps);
      sink->caps = nullptr;
    }
    sink->fed = false;
  }

  void Release(Sink* sink) {
    g_signal_handlers_disconnect_by_data(sink->appsrc, this);
    g_signal_handlers_disconnect_by_data(sink->media, this);
    if (sink->caps != nullptr) {
      gst_caps_unref(sink->caps);
    }
    gst_object_unref(sink->appsrc);
    g_object_unref(sink->media);
    *sink = Sink();
  }

  const std::string path_;
  const bool depth_;
  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  std::mutex mutex_;
  Image::ConstSharedPtr latest_;
  std::vector<Sink> sinks_;
};

gboolean CleanupSessions(gpointer data) {
  GstRTSPServer* server = static_cast<GstRTSPServer*>(data);
  GstRTSPSessionPool* pool = gst_rtsp_server_get_session_pool(server);
  gst_rtsp_session_pool_cleanup(pool);
  g_object_unref(pool);
  return G_SOURCE_CONTINUE;
}

GstRTSPFilterResult CloseClient(GstRTSPServer*, GstRTSPClient*, gpointer) {
  return GST_RTSP_FILTER_REMOVE;
}

class RtspServer : public rclcpp::Node {
 public:
  RtspServer() : rclcpp::Node("astra_rtsp_server") {
    const int64_t port = declare_parameter<int64_t>("port", 8554);
    if (port < 1 || port > 65535) {
      throw std::invalid_argument("port must be in 1..65535, got " +
                                  std::to_string(port));
    }
    const rclcpp::QoS source_qos =
        declare_parameter<bool>("source_reliable", false)
            ? rclcpp::QoS(rclcpp::KeepLast(3)).reliable()
            : rclcpp::SensorDataQoS();

    context_ = g_main_context_new();
    loop_ = g_main_loop_new(context_, FALSE);
    server_ = gst_rtsp_server_new();
    gst_rtsp_server_set_service(server_, std::to_string(port).c_str());

    GstRTSPMountPoints* mounts = gst_rtsp_server_get_mount_points(server_);
    for (const char* camera : kCameras) {
      for (const char* kind : kKinds) {
        const std::string name = std::string(camera) + "/" + kind;
        auto stream = std::make_unique<Stream>(
            "/" + name, std::string(kind) == "depth", get_logger(),
            get_clock());
        gst_rtsp_mount_points_add_factory(mounts, stream->path().c_str(),
                                          stream->CreateFactory());
        Stream* raw = stream.get();
        subscriptions_.push_back(create_subscription<Image>(
            "/astra/source/" + name + "/image_raw", source_qos,
            [raw](Image::ConstSharedPtr msg) {
              raw->OnImage(std::move(msg));
            }));
        streams_.push_back(std::move(stream));
      }
    }
    g_object_unref(mounts);

    server_source_ = gst_rtsp_server_attach(server_, context_);
    if (server_source_ == 0) {
      Teardown();
      throw std::runtime_error("cannot listen on RTSP port " +
                               std::to_string(port));
    }
    GSource* cleanup = g_timeout_source_new_seconds(2);
    g_source_set_callback(cleanup, &CleanupSessions, server_, nullptr);
    g_source_attach(cleanup, context_);
    g_source_unref(cleanup);

    thread_ = std::thread([this] {
      g_main_context_push_thread_default(context_);
      g_main_loop_run(loop_);
      g_main_context_pop_thread_default(context_);
    });

    for (const auto& stream : streams_) {
      RCLCPP_INFO(get_logger(), "serving rtsp://0.0.0.0:%ld%s",
                  static_cast<long>(port), stream->path().c_str());
    }
  }

  ~RtspServer() override { Teardown(); }

  RtspServer(const RtspServer&) = delete;
  RtspServer& operator=(const RtspServer&) = delete;

 private:
  void Teardown() {
    subscriptions_.clear();
    if (server_ != nullptr) {
      gst_rtsp_server_client_filter(server_, &CloseClient, nullptr);
    }
    if (loop_ != nullptr) {
      g_main_loop_quit(loop_);
    }
    if (thread_.joinable()) {
      thread_.join();
    }
    if (server_source_ != 0) {
      GSource* source =
          g_main_context_find_source_by_id(context_, server_source_);
      if (source != nullptr) {
        g_source_destroy(source);
      }
      server_source_ = 0;
    }
    if (server_ != nullptr) {
      g_object_unref(server_);
      server_ = nullptr;
    }
    streams_.clear();
    if (loop_ != nullptr) {
      g_main_loop_unref(loop_);
      loop_ = nullptr;
    }
    if (context_ != nullptr) {
      g_main_context_unref(context_);
      context_ = nullptr;
    }
  }

  GMainContext* context_ = nullptr;
  GMainLoop* loop_ = nullptr;
  GstRTSPServer* server_ = nullptr;
  guint server_source_ = 0;
  std::thread thread_;
  std::vector<std::unique_ptr<Stream>> streams_;
  std::vector<rclcpp::Subscription<Image>::SharedPtr> subscriptions_;
};

}
}

int main(int argc, char** argv) {
  gst_init(nullptr, nullptr);
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    rclcpp::spin(std::make_shared<astra_camera::RtspServer>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("astra_rtsp_server"), "%s", e.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
