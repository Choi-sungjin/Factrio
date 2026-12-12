// Front Raspberry Pi Camera V2 (`imx219` -> `unicam`) Relay + Onboard AprilTag 36h11 3D Pose Node.
//
// Why this node exists:
//   1. When the 4-DOF OpenMANIPULATOR-X grips a trash item, the held item occludes the Eye-in-Hand
//      Wrist D435 camera, whereas the Front Raspberry Pi Camera V2 beneath Deck 3
//      (`pi_camera_optical_frame`, `base_link` xyz = [0.0764, 0.0000, 0.0706] m, HFOV = 62.2 deg)
//      has an completely unobstructed forward view of the White PLA sorting bins!
//   2. Streams lightweight 640x480 JPEG frames on `/pi_cam/compressed` (~25 KB @ 6 Hz over Wi-Fi)
//      with zero `libcamera` / `apt` dependencies (uses Linux kernel V4L2 + v4l2-subdev directly).
//      On demand: the sensor streams only while `/pi_cam/*` has a subscriber (mission_node subscribes
//      during bin alignment only); `idle_stop_s` after the last one leaves, the device is closed again.
//   3. Detects sorting-bin AprilTags (`DICT_APRILTAG_36h11`: 30=can, 31=pet_bottle, 32=paper_pack,
//      printed 60 mm, black square 48 mm) via `cv::solvePnP` and publishes 3D `ObjectPose` (`unit="m"`, camera & base_link
//      coordinates) on `/pi_cam/bin_tag_pose` for +/-5 mm precision bin parking!

#include <fcntl.h>
#include <linux/v4l2-subdev.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/objdetect/aruco_detector.hpp>)
#include <opencv2/objdetect/aruco_detector.hpp>
#define FACTRIO_OPENCV_NEW_ARUCO 1
#else
#include <opencv2/aruco.hpp>
#define FACTRIO_OPENCV_NEW_ARUCO 0
#endif

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "factrio_interfaces/msg/object_pose.hpp"

using namespace std::chrono_literals;

namespace
{

std::string findSysfsDevice(const std::string & prefix, const std::string & needle, const std::string & fallback)
{
  namespace fs = std::filesystem;
  const fs::path base("/sys/class/video4linux");
  std::error_code ec;
  if (!fs::exists(base, ec)) {
    return fallback;
  }
  for (const auto & entry : fs::directory_iterator(base, ec)) {
    const std::string dname = entry.path().filename().string();
    if (dname.rfind(prefix, 0) != 0) {
      continue;
    }
    std::ifstream nf(entry.path() / "name");
    std::string line;
    std::getline(nf, line);
    if (line.find(needle) != std::string::npos) {
      return "/dev/" + dname;
    }
  }
  return fallback;
}

class PiCameraRelayNode : public rclcpp::Node
{
public:
  PiCameraRelayNode()
  : Node("pi_camera_relay_node")
  {
    rate_hz_ = declare_parameter<double>("rate_hz", 3.0);
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 68);
    // "highlight": expose for the brightest 2 % (the white bins) so their inner tags do not wash out; "mean": the old
    // mean-luma exposure. ae_max_gain: analog gain cap when brightening (232 = sensor max, noisy).
    ae_mode_ = declare_parameter<std::string>("ae_mode", "highlight");
    ae_highlight_target_ = declare_parameter<double>("ae_highlight_target", 200.0);
    ae_max_gain_ = static_cast<int32_t>(declare_parameter<int>("ae_max_gain", 176));
    ae_roi_top_ = declare_parameter<double>("ae_roi_top", 0.30);   // highlight statistics from this image height down
    // false: the sensor delivers upright images on this robot; true turned /pi_cam/compressed and the tag
    // detection upside down (carpet at the top in rqt), so tag y / z came out mirrored
    flip_180_ = declare_parameter<bool>("flip_180", false);
    // solvePnP uses the black square's corners: tutor assets (project3_isaac_assets tools/make_tags.py) print the
    // tag 60 mm with a 1-cell white quiet zone -> black square 48 mm (6 mm cells). 0.060 (the paper size) made
    // every tag distance 1.25x too long (bins registered 16-17 cm behind their position).
    tag_size_m_ = declare_parameter<double>("tag_size_m", 0.048);
    cam_x_base_m_ = declare_parameter<double>("cam_x_base_m", 0.0764);
    cam_y_base_m_ = declare_parameter<double>("cam_y_base_m", 0.0000);
    cam_z_base_m_ = declare_parameter<double>("cam_z_base_m", 0.0706);
    idle_stop_s_ = declare_parameter<double>("idle_stop_s", 3.0);

    const int id_can = declare_parameter<int>("tag_id_can", 30);
    const int id_pet = declare_parameter<int>("tag_id_pet_bottle", 31);
    const int id_paper = declare_parameter<int>("tag_id_paper_pack", 32);
    tag_class_map_[id_can] = "can";
    tag_class_map_[id_pet] = "pet_bottle";
    tag_class_map_[id_paper] = "paper_pack";

    subdev_path_ = declare_parameter<std::string>(
      "subdev_device", findSysfsDevice("v4l-subdev", "imx219", "/dev/v4l-subdev0"));
    video_path_ = declare_parameter<std::string>(
      "video_device", findSysfsDevice("video", "unicam", "/dev/video4"));

    img_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(
      "/pi_cam/compressed", rclcpp::QoS(1).best_effort());
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
      "/pi_cam/camera_info", rclcpp::QoS(1).best_effort());
    tag_pub_ = create_publisher<factrio_interfaces::msg::ObjectPose>(
      "/pi_cam/bin_tag_pose", 10);
    // bag copy of the 640x480 JPEG, published only while the camera already runs for a real consumer (tag reads,
    // /pi_cam/compressed viewers): its subscribers do NOT start the camera (hasSubscribers ignores it). Recording
    // /pi_cam/compressed itself kept the camera streaming all run (56 controller overruns,
    // arm missing scan postures)
    rec_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(
      "/pi_cam/record/compressed", rclcpp::QoS(1).best_effort());

#if FACTRIO_OPENCV_NEW_ARUCO
    cv::aruco::DetectorParameters params;
    params.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    aruco_detector_ = std::make_unique<cv::aruco::ArucoDetector>(
      cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11), params);
#else
    aruco_dict_ = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    aruco_params_ = cv::aruco::DetectorParameters::create();
    aruco_params_->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
#endif

    if (initUnicamHardware()) {   // probe only: captureLoop opens it again when a subscriber appears
      closeUnicamHardware();
      RCLCPP_INFO(
        get_logger(),
        "Front RPi Camera V2 found (%s -> %s, 1640x1232 full-FoV -> 640x480 @ %.1f Hz, flip_180=%s), "
        "streams on demand", subdev_path_.c_str(), video_path_.c_str(), rate_hz_, flip_180_ ? "true" : "false");
      running_ = true;
      capture_thread_ = std::thread([this]() {captureLoop();});
    } else {
      RCLCPP_WARN(
        get_logger(),
        "RPi CSI unicam (%s) unavailable -> subscribing to sim /pi_camera/image_raw fallback.",
        video_path_.c_str());
      sim_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "/pi_camera/image_raw", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {onSimImage(msg);});
    }
  }

  ~PiCameraRelayNode() override
  {
    running_ = false;
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    closeUnicamHardware();
  }

private:
  struct MmapBuf
  {
    void * ptr{nullptr};
    size_t len{0};
  };

  static void setV4l2Ctrl(int fd, uint32_t id, int32_t val)
  {
    v4l2_control ctrl{};
    ctrl.id = id;
    ctrl.value = val;
    ioctl(fd, VIDIOC_S_CTRL, &ctrl);
  }

  bool initUnicamHardware()
  {
    sfd_ = ::open(subdev_path_.c_str(), O_RDWR);
    vfd_ = ::open(video_path_.c_str(), O_RDWR | O_NONBLOCK);
    if (sfd_ < 0 || vfd_ < 0) {
      closeUnicamHardware();
      return false;
    }

    // Configure Sony IMX219 2x2 full-sensor-FoV mode (1640x1232, MEDIA_BUS_FMT_SRGGB10_1X10 = 0x300f)
    v4l2_subdev_format sf{};
    sf.which = V4L2_SUBDEV_FORMAT_ACTIVE;
    sf.pad = 0;
    sf.format.width = 1640;
    sf.format.height = 1232;
    sf.format.code = 0x300f;
    sf.format.field = V4L2_FIELD_NONE;
    if (ioctl(sfd_, VIDIOC_SUBDEV_S_FMT, &sf) < 0) {
      closeUnicamHardware();
      return false;
    }
    raw_w_ = static_cast<int>(sf.format.width);
    raw_h_ = static_cast<int>(sf.format.height);

    // Set initial indoor exposure & analog gain on IMX219 subdevice
    setV4l2Ctrl(sfd_, V4L2_CID_EXPOSURE, exposure_lines_);
    setV4l2Ctrl(sfd_, V4L2_CID_ANALOGUE_GAIN, analog_gain_);

    v4l2_format vf{};
    vf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    vf.fmt.pix.width = sf.format.width;
    vf.fmt.pix.height = sf.format.height;
    vf.fmt.pix.pixelformat = v4l2_fourcc('p', 'R', 'A', 'A');  // V4L2_PIX_FMT_SRGGB10P
    vf.fmt.pix.field = V4L2_FIELD_NONE;
    if (ioctl(vfd_, VIDIOC_S_FMT, &vf) < 0) {
      closeUnicamHardware();
      return false;
    }
    bytes_per_line_ = static_cast<int>(vf.fmt.pix.bytesperline);

    v4l2_requestbuffers req{};
    req.count = 3;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (ioctl(vfd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
      closeUnicamHardware();
      return false;
    }

    bufs_.resize(req.count);
    for (unsigned i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (ioctl(vfd_, VIDIOC_QUERYBUF, &b) < 0) {
        closeUnicamHardware();
        return false;
      }
      void * p = ::mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, vfd_, b.m.offset);
      if (p == MAP_FAILED) {
        closeUnicamHardware();
        return false;
      }
      bufs_[i] = {p, b.length};
      ioctl(vfd_, VIDIOC_QBUF, &b);
    }

    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(vfd_, VIDIOC_STREAMON, &type) < 0) {
      closeUnicamHardware();
      return false;
    }
    streaming_ = true;
    return true;
  }

  void closeUnicamHardware()
  {
    if (streaming_ && vfd_ >= 0) {
      int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      ioctl(vfd_, VIDIOC_STREAMOFF, &type);
      streaming_ = false;
    }
    for (auto & b : bufs_) {
      if (b.ptr && b.ptr != MAP_FAILED) {
        ::munmap(b.ptr, b.len);
      }
    }
    bufs_.clear();
    if (vfd_ >= 0) {::close(vfd_); vfd_ = -1;}
    if (sfd_ >= 0) {::close(sfd_); sfd_ = -1;}
  }

  // Fast 2x2 quad Bayer demosaic (`SRGGB10P` 1640x1232 -> 820x616 BGR with black-level 16 + AWB + gamma)
  cv::Mat demosaicSrggb10p(const uint8_t * raw)
  {
    const int out_w = raw_w_ / 2;
    const int out_h = raw_h_ / 2;
    cv::Mat bgr(out_h, out_w, CV_8UC3);

    double sum_r = 1.0, sum_g = 1.0, sum_b = 1.0;
    std::array<int, 256> hist{};   // raw green level (black-level corrected, 8-bit) for the highlight exposure
    // rows above ae_roi_top hold the ceiling lights / whiteboard: left out of the highlight statistics, else they set the
    // exposure and the bins come out dark
    const int roi_y0 = static_cast<int>(std::clamp(ae_roi_top_, 0.0, 0.9) * out_h);
    for (int y = 0; y < out_h; ++y) {
      const uint8_t * row0 = raw + (2 * y) * bytes_per_line_;
      const uint8_t * row1 = raw + (2 * y + 1) * bytes_per_line_;
      cv::Vec3b * dst = bgr.ptr<cv::Vec3b>(y);
      for (int x = 0; x < out_w; x += 2) {
        // Each 5-byte MIPI RAW10 group holds 4 horizontal pixels' upper 8 bits in bytes 0..3
        const int g_off = (x / 2) * 5;
        const int r0 = std::max(0, static_cast<int>(row0[g_off + 0]) - 16);
        const int g00 = std::max(0, static_cast<int>(row0[g_off + 1]) - 16);
        const int r1 = std::max(0, static_cast<int>(row0[g_off + 2]) - 16);
        const int g01 = std::max(0, static_cast<int>(row0[g_off + 3]) - 16);

        const int g10 = std::max(0, static_cast<int>(row1[g_off + 0]) - 16);
        const int b0 = std::max(0, static_cast<int>(row1[g_off + 1]) - 16);
        const int g11 = std::max(0, static_cast<int>(row1[g_off + 2]) - 16);
        const int b1 = std::max(0, static_cast<int>(row1[g_off + 3]) - 16);

        const int g_a = (g00 + g10) >> 1;
        const int g_b = (g01 + g11) >> 1;

        sum_r += r0 + r1;
        sum_g += g_a + g_b;
        sum_b += b0 + b1;
        if (y >= roi_y0) {
          ++hist[std::min(255, g_a)];
          ++hist[std::min(255, g_b)];
        }

        dst[x] = cv::Vec3b(
          static_cast<uint8_t>(std::min(255, static_cast<int>(b0 * wb_b_))),
          static_cast<uint8_t>(std::min(255, static_cast<int>(g_a * wb_g_))),
          static_cast<uint8_t>(std::min(255, static_cast<int>(r0 * wb_r_))));
        if (x + 1 < out_w) {
          dst[x + 1] = cv::Vec3b(
            static_cast<uint8_t>(std::min(255, static_cast<int>(b1 * wb_b_))),
            static_cast<uint8_t>(std::min(255, static_cast<int>(g_b * wb_g_))),
            static_cast<uint8_t>(std::min(255, static_cast<int>(r1 * wb_r_))));
        }
      }
    }

    const double n_px = static_cast<double>(out_w * out_h);
    const double mean_g = sum_g / n_px;
    if (ae_mode_ == "mean") {
      // old: target mean luma ~115. Dark carpet + walls fill most of the view, so the white bins clipped to 255 and the
      // tags inside them washed out (exposure 1200 / gain 232, both at their limits)
      if (mean_g > 4.0) {
        const double target_r = std::clamp(mean_g / (sum_r / n_px), 0.7, 2.8);
        const double target_b = std::clamp(mean_g / (sum_b / n_px), 0.7, 2.8);
        const double dig_gain = std::clamp(118.0 / std::max(28.0, mean_g), 0.85, 2.20);
        wb_r_ = 0.80 * wb_r_ + 0.20 * (target_r * dig_gain);
        wb_g_ = 0.80 * wb_g_ + 0.20 * dig_gain;
        wb_b_ = 0.80 * wb_b_ + 0.20 * (target_b * dig_gain);
      }
      if (mean_g < 65.0 || mean_g > 155.0) {
        const double ratio = std::clamp(108.0 / std::max(8.0, mean_g), 0.65, 1.55);
        exposure_lines_ = std::clamp(static_cast<int32_t>(exposure_lines_ * ratio), 80, 1200);
        if (exposure_lines_ >= 1100 && mean_g < 75.0) {
          analog_gain_ = std::clamp(static_cast<int32_t>(analog_gain_ * 1.18), 64, 232);
        } else if (mean_g > 155.0 && analog_gain_ > 64) {
          analog_gain_ = std::clamp(static_cast<int32_t>(analog_gain_ * 0.85), 64, 232);
        }
        setV4l2Ctrl(sfd_, V4L2_CID_EXPOSURE, exposure_lines_);
        setV4l2Ctrl(sfd_, V4L2_CID_ANALOGUE_GAIN, analog_gain_);
      }
      return bgr;
    }

    // highlight exposure: the brightest 2 % of the raw green (the white bins, not the floor) is held near
    // ae_highlight_target (sensor clips at ~239 after the black level), so the black tag stays separated from the
    // white bin wall. AWB from the mean colour; the digital gain maps that highlight level to ~235, never above.
    int acc = 0, p98 = 0, clipped = 0;
    const int total = 2 * static_cast<int>(out_w / 2) * (out_h - roi_y0);
    for (int v = 255; v >= 0; --v) {
      acc += hist[v];
      if (v >= 235) {clipped += hist[v];}
      if (acc >= 0.02 * total) {p98 = v; break;}
    }
    p98 = std::max(p98, 8);
    if (mean_g > 4.0) {
      const double target_r = std::clamp(mean_g / (sum_r / n_px), 0.7, 2.8);
      const double target_b = std::clamp(mean_g / (sum_b / n_px), 0.7, 2.8);
      const double dig_gain = std::clamp(235.0 / p98, 0.85, 2.20);
      wb_r_ = 0.80 * wb_r_ + 0.20 * (target_r * dig_gain);
      wb_g_ = 0.80 * wb_g_ + 0.20 * dig_gain;
      wb_b_ = 0.80 * wb_b_ + 0.20 * (target_b * dig_gain);
    }
    const double target = ae_highlight_target_;
    const bool too_bright = p98 > target + 25.0 || clipped > 0.01 * total;
    const bool too_dark = p98 < target - 30.0;
    if (too_bright || too_dark) {
      double ratio = std::clamp(target / p98, 0.6, 1.5);
      if (too_bright && clipped > 0.01 * total) {ratio = std::min(ratio, 0.75);}   // clipped: the true level is unknown
      if (ratio < 1.0) {
        // darker: analog gain down first (less noise), then exposure
        const int32_t g = std::clamp(static_cast<int32_t>(analog_gain_ * ratio), 64, 232);
        const double rest = ratio * analog_gain_ / std::max(1, g);
        analog_gain_ = g;
        exposure_lines_ = std::clamp(static_cast<int32_t>(exposure_lines_ * rest), 40, 1200);
      } else {
        // brighter: exposure up first (motion blur is small: the robot stands while reading tags), then gain
        const int32_t e = std::clamp(static_cast<int32_t>(exposure_lines_ * ratio), 40, 1200);
        const double rest = ratio * exposure_lines_ / std::max(1, e);
        exposure_lines_ = e;
        analog_gain_ = std::clamp(static_cast<int32_t>(analog_gain_ * rest), 64, ae_max_gain_);
      }
      setV4l2Ctrl(sfd_, V4L2_CID_EXPOSURE, exposure_lines_);
      setV4l2Ctrl(sfd_, V4L2_CID_ANALOGUE_GAIN, analog_gain_);
    }
    if (++ae_log_count_ % 30 == 0) {
      RCLCPP_INFO(get_logger(), "AE(highlight): p98 %d (target %.0f), clipped %.1f %%, mean %.0f -> exposure %d, gain %d",
        p98, target, 100.0 * clipped / std::max(1, total), mean_g, exposure_lines_, analog_gain_);
    }
    return bgr;
  }

  void processAndPublishFrame(
    const cv::Mat & bgr_640, const cv::Mat & bgr_tag, const rclcpp::Time & stamp,
    bool publish_img, bool detect_tag, bool publish_rec = false)
  {
    // Sony IMX219 f=3.04mm, sensor=3.6736x2.7597mm -> @ 640x480 full FoV: fx=529.62, fy=528.76
    constexpr double fx_640 = 529.62, fy_640 = 528.76, cx_640 = 320.0, cy_640 = 240.0;

    if (publish_img) {
      sensor_msgs::msg::CameraInfo ci;
      ci.header.stamp = stamp;
      ci.header.frame_id = "pi_camera_optical_frame";
      ci.width = 640;
      ci.height = 480;
      ci.distortion_model = "plumb_bob";
      ci.d = {0.0, 0.0, 0.0, 0.0, 0.0};
      ci.k = {fx_640, 0.0, cx_640, 0.0, fy_640, cy_640, 0.0, 0.0, 1.0};
      ci.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
      ci.p = {fx_640, 0.0, cx_640, 0.0, 0.0, fy_640, cy_640, 0.0, 0.0, 0.0, 1.0, 0.0};
      info_pub_->publish(ci);

      sensor_msgs::msg::CompressedImage out_img;
      out_img.header = ci.header;
      out_img.format = "jpeg";
      cv::imencode(".jpg", bgr_640, out_img.data, {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_});
      if (publish_rec) {rec_pub_->publish(out_img);}
      img_pub_->publish(out_img);
    } else if (publish_rec && !bgr_640.empty()) {
      sensor_msgs::msg::CompressedImage out_img;
      out_img.header.stamp = stamp;
      out_img.header.frame_id = "pi_camera_optical_frame";
      out_img.format = "jpeg";
      cv::imencode(".jpg", bgr_640, out_img.data, {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_});
      rec_pub_->publish(out_img);
    }

    if (!detect_tag || bgr_tag.empty()) {
      return;
    }

    // Detect 60mm AprilTag 36h11 sorting bin markers on full-res buffer (820x616 on RPi -> fx=678.6 px, +28% range!)
    const double sx = static_cast<double>(bgr_tag.cols) / 640.0;
    const double sy = static_cast<double>(bgr_tag.rows) / 480.0;
    const double fx = fx_640 * sx, fy = fy_640 * sy, cx = cx_640 * sx, cy = cy_640 * sy;
    cv::Mat gray;
    cv::cvtColor(bgr_tag, gray, cv::COLOR_BGR2GRAY);
    std::vector<int> ids;
    std::vector<std::vector<cv::Point2f>> corners;
#if FACTRIO_OPENCV_NEW_ARUCO
    aruco_detector_->detectMarkers(gray, corners, ids);
#else
    cv::aruco::detectMarkers(gray, aruco_dict_, corners, ids, aruco_params_);
#endif
    if (ids.empty()) {
      return;
    }

    const float hs = static_cast<float>(0.5 * tag_size_m_);
    const std::vector<cv::Point3f> obj_pts{
      {-hs, hs, 0.0f}, {hs, hs, 0.0f}, {hs, -hs, 0.0f}, {-hs, -hs, 0.0f}};
    const cv::Mat k_mat = (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    const cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);

    for (size_t i = 0; i < ids.size(); ++i) {
      const auto it = tag_class_map_.find(ids[i]);
      if (it == tag_class_map_.end()) {
        continue;
      }
      cv::Vec3d rvec, tvec;
      if (!cv::solvePnP(obj_pts, corners[i], k_mat, dist, rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE)) {
        continue;
      }
      const double x_opt = tvec[0];
      const double y_opt = tvec[1];
      const double z_opt = tvec[2];
      if (z_opt <= 0.05 || z_opt > 2.50) {
        continue;
      }

      // Tag normal in optical frame (`R * [0, 0, 1]`) -> wall yaw in `base_link`
      cv::Mat rmat;
      cv::Rodrigues(rvec, rmat);
      const double nz_x_base = rmat.at<double>(2, 2);   // +z_opt -> +x_base
      const double nz_y_base = -rmat.at<double>(0, 2);  // +x_opt -> -y_base
      // Tag normal points toward robot (-X_base when facing bin squarely) -> inward bin heading = atan2(-nz_y, -nz_x)
      const double bin_inward_yaw = std::atan2(-nz_y_base, -nz_x_base);

      factrio_interfaces::msg::ObjectPose op;
      op.header.stamp = stamp;
      op.header.frame_id = "base_link";
      op.run_id = "pi_cam_live";
      op.class_name = it->second;
      op.unit = "m";

      op.camera_point.header.stamp = stamp;
      op.camera_point.header.frame_id = "pi_camera_optical_frame";
      op.camera_point.point.x = x_opt;
      op.camera_point.point.y = y_opt;
      op.camera_point.point.z = z_opt;

      op.pose.header = op.header;
      op.pose.pose.position.x = cam_x_base_m_ + z_opt;
      op.pose.pose.position.y = cam_y_base_m_ - x_opt;
      op.pose.pose.position.z = cam_z_base_m_ - y_opt;
      op.pose.pose.orientation.z = std::sin(0.5 * bin_inward_yaw);
      op.pose.pose.orientation.w = std::cos(0.5 * bin_inward_yaw);
      op.measured_height_m = op.pose.pose.position.z + 0.010;
      tag_pub_->publish(op);
    }
  }

  bool hasSubscribers() const
  {
    return img_pub_->get_subscription_count() > 0 || info_pub_->get_subscription_count() > 0 ||
           tag_pub_->get_subscription_count() > 0;
  }

  // Only this thread touches the device after the constructor's probe.
  void captureLoop()
  {
    const double min_period_s = 1.0 / std::max(0.5, rate_hz_);
    auto next_pub = std::chrono::steady_clock::now();
    auto last_wanted = std::chrono::steady_clock::now();

    while (rclcpp::ok() && running_) {
      const auto now_tp = std::chrono::steady_clock::now();
      const bool subscribed = hasSubscribers();
      if (subscribed) {
        last_wanted = now_tp;
      }
      const bool wanted = subscribed ||
        (streaming_ && std::chrono::duration<double>(now_tp - last_wanted).count() < idle_stop_s_);
      if (!wanted) {
        if (streaming_) {
          closeUnicamHardware();
          RCLCPP_INFO(get_logger(), "no /pi_cam subscriber for %.1f s -> camera stopped", idle_stop_s_);
        }
        std::this_thread::sleep_for(100ms);
        continue;
      }
      if (!streaming_) {
        if (!initUnicamHardware()) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "subscriber waiting but %s failed to start",
            video_path_.c_str());
          std::this_thread::sleep_for(500ms);
          continue;
        }
        RCLCPP_INFO(get_logger(), "/pi_cam subscriber -> camera streaming");
        next_pub = now_tp;
      }

      fd_set fds;
      FD_ZERO(&fds);
      FD_SET(vfd_, &fds);
      timeval tv{0, 250000};
      const int sel = ::select(vfd_ + 1, &fds, nullptr, nullptr, &tv);
      if (sel <= 0) {
        continue;
      }

      v4l2_buffer dq{};
      dq.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      dq.memory = V4L2_MEMORY_MMAP;
      if (ioctl(vfd_, VIDIOC_DQBUF, &dq) < 0) {
        continue;
      }

      const bool need_img =
        (img_pub_->get_subscription_count() > 0) || (info_pub_->get_subscription_count() > 0);
      const bool need_tag = (tag_pub_->get_subscription_count() > 0);
      const auto frame_tp = std::chrono::steady_clock::now();
      // idle grace (streaming, no subscriber yet / any more): dequeue and requeue only
      if ((need_img || need_tag) && frame_tp >= next_pub && dq.index < bufs_.size()) {
        next_pub = frame_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(min_period_s));
        cv::Mat bgr = demosaicSrggb10p(static_cast<const uint8_t *>(bufs_[dq.index].ptr));
        if (flip_180_) {
          cv::rotate(bgr, bgr, cv::ROTATE_180);
        }
        const bool need_rec = rec_pub_->get_subscription_count() > 0;
        cv::Mat bgr_640;
        if (need_img || need_rec) {
          cv::resize(bgr, bgr_640, cv::Size(640, 480), 0.0, 0.0, cv::INTER_AREA);
        }
        processAndPublishFrame(bgr_640, bgr, this->now(), need_img, need_tag, need_rec);
      }

      ioctl(vfd_, VIDIOC_QBUF, &dq);
    }
  }

  void onSimImage(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
  {
    if (!hasSubscribers() || (msg->encoding != "rgb8" && msg->encoding != "bgr8")) {
      return;
    }
    cv::Mat raw(
      static_cast<int>(msg->height), static_cast<int>(msg->width), CV_8UC3,
      const_cast<uint8_t *>(msg->data.data()), msg->step);
    cv::Mat bgr_full;
    if (msg->encoding == "rgb8") {
      cv::cvtColor(raw, bgr_full, cv::COLOR_RGB2BGR);
    } else {
      bgr_full = raw.clone();
    }
    cv::Mat bgr_640 = bgr_full;
    if (bgr_full.cols != 640 || bgr_full.rows != 480) {
      cv::resize(bgr_full, bgr_640, cv::Size(640, 480), 0.0, 0.0, cv::INTER_AREA);
    }
    processAndPublishFrame(bgr_640, bgr_full, msg->header.stamp, true, true, rec_pub_->get_subscription_count() > 0);
  }

  double rate_hz_{3.0};
  int jpeg_quality_{68};
  bool flip_180_{false};
  double tag_size_m_{0.048};
  double cam_x_base_m_{0.0764}, cam_y_base_m_{0.0}, cam_z_base_m_{0.0706};
  double idle_stop_s_{3.0};
  std::string subdev_path_, video_path_;
  std::map<int, std::string> tag_class_map_;

  int sfd_{-1}, vfd_{-1};
  int raw_w_{1640}, raw_h_{1232}, bytes_per_line_{2080};
  int32_t exposure_lines_{550}, analog_gain_{128};
  std::string ae_mode_{"highlight"};
  double ae_highlight_target_{200.0};
  int32_t ae_max_gain_{176};
  double ae_roi_top_{0.30};
  uint64_t ae_log_count_{0};
  double wb_r_{1.55}, wb_g_{1.15}, wb_b_{1.65};
  std::vector<MmapBuf> bufs_;
  bool streaming_{false};
  std::atomic<bool> running_{false};
  std::thread capture_thread_;

#if FACTRIO_OPENCV_NEW_ARUCO
  std::unique_ptr<cv::aruco::ArucoDetector> aruco_detector_;
#else
  cv::Ptr<cv::aruco::Dictionary> aruco_dict_;
  cv::Ptr<cv::aruco::DetectorParameters> aruco_params_;
#endif

  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr img_pub_, rec_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  rclcpp::Publisher<factrio_interfaces::msg::ObjectPose>::SharedPtr tag_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sim_sub_;
};

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PiCameraRelayNode>());
  rclcpp::shutdown();
  return 0;
}
