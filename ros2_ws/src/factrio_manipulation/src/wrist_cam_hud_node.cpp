// Live Wrist RealSense D435 HUD viewer & interactive key forwarder (100% C++).
//
// - Subscribes to `/camera/color/image_raw/compressed` (low-latency JPEG over Wi-Fi),
//   `/camera/color/camera_info`, and `/joint_states`.
// - Shares exact analytical FK (`arm_fk.hpp`) with `arm_jog_node` and `arm_speed_tuner_node`.
// - Renders 2x upscaled RGB stream with center crosshair, rule-of-thirds grid, live joint angles,
//   D435 camera 3D pose & downward tilt, center/near/far floor `base_link` X/Y [mm], `< 180 mm`
//   D435 stereo blind-spot warning, and interactive Left-Click floor coordinate measurement pin.
// - When `key_fifo_path` is set (automatically by `jog`), forwards OpenCV window keystrokes
//   (`1-5`, `+/-`, Up/Down arrows, `[/]`, `h/t/f/x/l`, `o/c`, `r`, `s`, `p`, `q`) straight to
//   `arm_jog_node`.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "factrio_manipulation/arm_fk.hpp"

namespace factrio_manipulation
{

namespace
{

struct FloorHit
{
  double x_mm{0.0};
  double y_mm{0.0};
  double slant_mm{0.0};
};

std::optional<FloorHit> rayFloorIntersection(
  double u, double v, const std::array<double, 4> & intr, const std::array<double, 4> & q)
{
  const double fx = intr[0];
  const double fy = intr[1];
  const double cx = intr[2];
  const double cy = intr[3];
  if (fx <= 1.0 || fy <= 1.0) {
    return std::nullopt;
  }

  const EndEffectorPose cam = computeWristCameraFk(q);
  if (cam.z_m <= 0.005) {
    return std::nullopt;
  }

  const double q1 = q[0];
  const double xn = (u - cx) / fx;
  const double yn = (v - cy) / fy;

  const double dx_local = std::cos(cam.pitch_rad) - yn * std::sin(cam.pitch_rad);
  const double dy_local = -xn;
  const double dz = -std::sin(cam.pitch_rad) - yn * std::cos(cam.pitch_rad);
  if (dz >= -1e-3) {
    return std::nullopt;  // Above or parallel to horizon
  }

  const double dx = dx_local * std::cos(q1) - dy_local * std::sin(q1);
  const double dy = dx_local * std::sin(q1) + dy_local * std::cos(q1);

  const double t = -cam.z_m / dz;
  FloorHit hit;
  hit.x_mm = (cam.x_m + t * dx) * 1000.0;
  hit.y_mm = (cam.y_m + t * dy) * 1000.0;
  hit.slant_mm = t * std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
  return hit;
}

struct MouseState
{
  int top_bar_h{68};
  double scale_x{2.0};
  double scale_y{2.0};
  std::mutex mtx;
  std::optional<std::pair<double, double>> click_uv;
};

void onMouse(int event, int x, int y, int /*flags*/, void * userdata)
{
  auto * st = static_cast<MouseState *>(userdata);
  if (st == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(st->mtx);
  if (event == cv::EVENT_LBUTTONDOWN) {
    const int vy = y - st->top_bar_h;
    if (vy >= 0) {
      const double u = static_cast<double>(x) / std::max(1e-3, st->scale_x);
      const double v = static_cast<double>(vy) / std::max(1e-3, st->scale_y);
      st->click_uv = std::make_pair(u, v);
    }
  } else if (event == cv::EVENT_RBUTTONDOWN) {
    st->click_uv.reset();
  }
}

}  // namespace

class WristCamHudNode : public rclcpp::Node
{
public:
  WristCamHudNode()
  : Node("wrist_cam_hud_node")
  {
    const auto img_topic = declare_parameter<std::string>(
      "image_topic", "/camera/color/image_raw/compressed");
    const auto info_topic = declare_parameter<std::string>(
      "info_topic", "/camera/color/camera_info");
    const auto js_topic = declare_parameter<std::string>(
      "joint_states_topic", "/joint_states");
    key_fifo_path_ = declare_parameter<std::string>("key_fifo_path", "");
    scale_ = std::clamp<int>(static_cast<int>(declare_parameter<int64_t>("scale", 2)), 1, 4);

    if (!key_fifo_path_.empty()) {
      fifo_fd_ = ::open(key_fifo_path_.c_str(), O_RDWR | O_NONBLOCK);
    }

    img_sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
      img_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {onImage(msg);});
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      info_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {onInfo(msg);});
    js_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      js_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {onJointState(msg);});
  }

  ~WristCamHudNode() override
  {
    if (fifo_fd_ >= 0) {
      ::close(fifo_fd_);
      fifo_fd_ = -1;
    }
  }

  int run(rclcpp::executors::SingleThreadedExecutor & exec)
  {
    const std::string win_name = "Factrio Wrist D435 - Look Pose Tuner (C++)";
    cv::namedWindow(win_name, cv::WINDOW_NORMAL);

    MouseState mouse_state;
    mouse_state.scale_x = static_cast<double>(scale_);
    mouse_state.scale_y = static_cast<double>(scale_);
    cv::setMouseCallback(win_name, onMouse, &mouse_state);

    constexpr int kTopBarH = 68;
    constexpr int kBotBarH = 54;
    bool sized_once = false;

    while (rclcpp::ok()) {
      exec.spin_some();

      cv::Mat frame_copy;
      std::array<double, 4> q{};
      std::array<double, 4> intr{};
      double grip_m = 0.0;
      double fps = 0.0;
      {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!frame_bgr_.empty()) {
          frame_copy = frame_bgr_.clone();
        }
        q = q_meas_;
        intr = intr_;
        grip_m = grip_m_;
        fps = fps_;
      }

      cv::Mat vis_vid;
      int src_w = 424;
      int src_h = 240;
      if (frame_copy.empty()) {
        vis_vid = cv::Mat::zeros(240 * scale_, 424 * scale_, CV_8UC3);
        cv::putText(
          vis_vid, "Waiting for /camera/color/image_raw/compressed ...",
          cv::Point(40, vis_vid.rows / 2), cv::FONT_HERSHEY_SIMPLEX, 0.70,
          cv::Scalar(0, 215, 255), 2, cv::LINE_AA);
      } else {
        src_w = frame_copy.cols;
        src_h = frame_copy.rows;
        const int disp_w = std::max(640, src_w * scale_);
        const int disp_h = std::max(360, src_h * scale_);
        {
          std::lock_guard<std::mutex> lock(mouse_state.mtx);
          mouse_state.scale_x = static_cast<double>(disp_w) / static_cast<double>(src_w);
          mouse_state.scale_y = static_cast<double>(disp_h) / static_cast<double>(src_h);
        }
        cv::resize(frame_copy, vis_vid, cv::Size(disp_w, disp_h), 0.0, 0.0, cv::INTER_LINEAR);
      }

      const int vw = vis_vid.cols;
      const int vh = vis_vid.rows;
      const int cx_disp = vw / 2;
      const int cy_disp = vh / 2;

      // Subtle rule-of-thirds guide lines
      for (int idx = 1; idx <= 2; ++idx) {
        const int gx = (vw * idx) / 3;
        const int gy = (vh * idx) / 3;
        cv::line(vis_vid, cv::Point(gx, 0), cv::Point(gx, vh), cv::Scalar(70, 70, 70), 1);
        cv::line(vis_vid, cv::Point(0, gy), cv::Point(vw, gy), cv::Scalar(70, 70, 70), 1);
      }

      const EndEffectorPose cam_fk = computeWristCameraFk(q);
      const EndEffectorPose ee_fk = computeEndEffectorFk(q);
      const auto center_hit = rayFloorIntersection(src_w * 0.5, src_h * 0.5, intr, q);
      const auto near_hit = rayFloorIntersection(src_w * 0.5, src_h - 2.0, intr, q);
      const auto far_hit = rayFloorIntersection(src_w * 0.5, 2.0, intr, q);

      cv::Scalar cross_col(0, 255, 120);
      if (center_hit.has_value() && center_hit->slant_mm < 180.0) {
        cross_col = cv::Scalar(0, 140, 255);
      }
      cv::line(
        vis_vid, cv::Point(cx_disp - 24, cy_disp), cv::Point(cx_disp + 24, cy_disp), cross_col, 2);
      cv::line(
        vis_vid, cv::Point(cx_disp, cy_disp - 24), cv::Point(cx_disp, cy_disp + 24), cross_col, 2);
      cv::circle(vis_vid, cv::Point(cx_disp, cy_disp), 4, cross_col, -1);

      if (center_hit.has_value()) {
        char tag[160];
        std::snprintf(
          tag, sizeof(tag), "Center Floor: X=%+.0f Y=%+.0f mm (dist=%.0fmm)%s",
          center_hit->x_mm, center_hit->y_mm, center_hit->slant_mm,
          (center_hit->slant_mm < 180.0 ? " [TOO CLOSE <180mm!]" : ""));
        cv::putText(
          vis_vid, tag, cv::Point(cx_disp - 190, std::max(22, cy_disp - 14)),
          cv::FONT_HERSHEY_SIMPLEX, 0.50, cross_col, 2, cv::LINE_AA);
      }

      std::optional<std::pair<double, double>> click_uv;
      double sx = 2.0;
      double sy = 2.0;
      {
        std::lock_guard<std::mutex> lock(mouse_state.mtx);
        click_uv = mouse_state.click_uv;
        sx = mouse_state.scale_x;
        sy = mouse_state.scale_y;
      }
      if (click_uv.has_value()) {
        const int px_x = static_cast<int>(std::lround(click_uv->first * sx));
        const int px_y = static_cast<int>(std::lround(click_uv->second * sy));
        cv::drawMarker(
          vis_vid, cv::Point(px_x, px_y), cv::Scalar(0, 255, 255),
          cv::MARKER_TILTED_CROSS, 18, 2);
        const auto pin_hit = rayFloorIntersection(click_uv->first, click_uv->second, intr, q);
        char pin_txt[160];
        if (pin_hit.has_value()) {
          std::snprintf(
            pin_txt, sizeof(pin_txt), "Pin Floor: X=%+.0f, Y=%+.0f mm (d=%.0fmm)",
            pin_hit->x_mm, pin_hit->y_mm, pin_hit->slant_mm);
        } else {
          std::snprintf(pin_txt, sizeof(pin_txt), "Pin: above horizon");
        }
        cv::putText(
          vis_vid, pin_txt,
          cv::Point(std::min(vw - 330, std::max(8, px_x + 10)), std::max(20, px_y - 8)),
          cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
      }

      cv::Mat top_bar(kTopBarH, vw, CV_8UC3, cv::Scalar(26, 26, 26));
      cv::Mat bot_bar(kBotBarH, vw, CV_8UC3, cv::Scalar(26, 26, 26));

      char line1[200];
      std::snprintf(
        line1, sizeof(line1),
        "Joints [rad]: [%+.3f, %+.3f, %+.3f, %+.3f]   Grip: %+.4fm   FPS: %.1f",
        q[0], q[1], q[2], q[3], grip_m, fps);

      char fov_str[96] = "";
      if (near_hit.has_value()) {
        if (far_hit.has_value()) {
          std::snprintf(
            fov_str, sizeof(fov_str), " | Floor X FoV: [%.0f .. %.0f] mm",
            near_hit->x_mm, far_hit->x_mm);
        } else {
          std::snprintf(
            fov_str, sizeof(fov_str), " | Floor X FoV: [%.0f .. inf] mm", near_hit->x_mm);
        }
      }
      char line2[256];
      std::snprintf(
        line2, sizeof(line2),
        "D435 Cam: X=%+.0f Z=%.0fmm, Tilt=%.1fdeg down | EE: (%+.0f, %+.0f, %+.0f)mm%s",
        cam_fk.x_m * 1000.0, cam_fk.z_m * 1000.0, cam_fk.pitch_rad * 180.0 / M_PI,
        ee_fk.x_m * 1000.0, ee_fk.y_m * 1000.0, ee_fk.z_m * 1000.0, fov_str);

      cv::putText(
        top_bar, line1, cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.53,
        cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
      cv::putText(
        top_bar, line2, cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX, 0.50,
        cv::Scalar(120, 235, 255), 1, cv::LINE_AA);

      const char * help1 =
        "Keys (here OR terminal!): [1-5] Axis | [+/- or Up/Down] Move | [ / ] Step | [l] Look | [t] Standby | [o/c] Grip";
      const char * help2 =
        "Save Pose+Gripper: press [s] then [l] -> writes pose_look + pose_look_gripper! | Left-Click: Floor XY | [q]: Quit";
      cv::putText(
        bot_bar, help1, cv::Point(12, 22), cv::FONT_HERSHEY_SIMPLEX, 0.45,
        cv::Scalar(210, 255, 210), 1, cv::LINE_AA);
      cv::putText(
        bot_bar, help2, cv::Point(12, 44), cv::FONT_HERSHEY_SIMPLEX, 0.45,
        cv::Scalar(140, 220, 255), 1, cv::LINE_AA);

      cv::Mat canvas;
      cv::vconcat(std::vector<cv::Mat>{top_bar, vis_vid, bot_bar}, canvas);
      cv::imshow(win_name, canvas);
      if (!sized_once) {
        cv::resizeWindow(win_name, canvas.cols, canvas.rows);
        sized_once = true;
      }

      const int k = cv::waitKeyEx(15);
      if (cv::getWindowProperty(win_name, cv::WND_PROP_VISIBLE) < 1.0) {
        break;
      }
      if (k < 0) {
        continue;
      }

      unsigned char out_ch = 0;
      if (k == 65362 || k == 2490368) {  // Up arrow
        out_ch = '+';
      } else if (k == 65364 || k == 2621440) {  // Down arrow
        out_ch = '-';
      } else {
        const int low = k & 0xFF;
        if (low == 'q' || low == 'Q' || low == 27) {
          if (fifo_fd_ >= 0) {
            const char qch = 'q';
            const ssize_t wr = ::write(fifo_fd_, &qch, 1);
            (void)wr;
          }
          break;
        }
        if (low >= 32 && low <= 126) {
          out_ch = static_cast<unsigned char>(low);
        }
      }

      if (out_ch != 0 && fifo_fd_ >= 0) {
        const ssize_t wr = ::write(fifo_fd_, &out_ch, 1);
        (void)wr;
      }
    }

    cv::destroyAllWindows();
    return 0;
  }

private:
  void onInfo(const sensor_msgs::msg::CameraInfo::ConstSharedPtr & msg)
  {
    if (msg->k[0] > 1.0 && msg->k[4] > 1.0) {
      std::lock_guard<std::mutex> lock(mtx_);
      intr_ = {msg->k[0], msg->k[4], msg->k[2], msg->k[5]};
      if (msg->width > 0 && msg->height > 0) {
        img_w_ = static_cast<int>(msg->width);
        img_h_ = static_cast<int>(msg->height);
      }
    }
  }

  void onImage(const sensor_msgs::msg::CompressedImage::ConstSharedPtr & msg)
  {
    if (msg->data.empty()) {
      return;
    }
    cv::Mat raw(
      1, static_cast<int>(msg->data.size()), CV_8UC1,
      const_cast<unsigned char *>(msg->data.data()));
    cv::Mat img = cv::imdecode(raw, cv::IMREAD_COLOR);
    if (img.empty()) {
      return;
    }
    const auto now_tp = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mtx_);
    if (has_img_tp_) {
      const double dt = std::max(
        1e-3, std::chrono::duration<double>(now_tp - last_img_tp_).count());
      const double inst_fps = 1.0 / dt;
      fps_ = (fps_ <= 0.0) ? inst_fps : (0.85 * fps_ + 0.15 * inst_fps);
    }
    last_img_tp_ = now_tp;
    has_img_tp_ = true;
    frame_bgr_ = img;
    if ((img.cols != img_w_ || img.rows != img_h_) &&
      std::abs(intr_[2] - img.cols * 0.5) > img.cols * 0.25)
    {
      const double sx = img.cols / 424.0;
      const double sy = img.rows / 240.0;
      intr_ = {306.0 * sx, 306.0 * sy, img.cols * 0.5, img.rows * 0.5};
      img_w_ = img.cols;
      img_h_ = img.rows;
    }
  }

  void onJointState(const sensor_msgs::msg::JointState::ConstSharedPtr & msg)
  {
    std::lock_guard<std::mutex> lock(mtx_);
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      pos_map_[msg->name[i]] = msg->position[i];
    }
    const std::array<const char *, 4> names{"joint1", "joint2", "joint3", "joint4"};
    bool ok = true;
    std::array<double, 4> q_tmp{};
    for (size_t j = 0; j < 4; ++j) {
      auto it = pos_map_.find(names[j]);
      if (it == pos_map_.end()) {
        ok = false;
        break;
      }
      q_tmp[j] = it->second;
    }
    if (ok) {
      q_meas_ = q_tmp;
    }
    auto git = pos_map_.find("gripper_left_joint");
    if (git != pos_map_.end()) {
      grip_m_ = git->second;
    }
  }

  std::string key_fifo_path_;
  int fifo_fd_{-1};
  int scale_{2};

  std::mutex mtx_;
  cv::Mat frame_bgr_;
  bool has_img_tp_{false};
  std::chrono::steady_clock::time_point last_img_tp_{};
  double fps_{0.0};
  std::array<double, 4> intr_{306.0, 306.0, 212.0, 120.0};
  int img_w_{424};
  int img_h_{240};
  std::map<std::string, double> pos_map_;
  std::array<double, 4> q_meas_{0.0, -1.05, 1.05, 0.0};
  double grip_m_{0.0};

  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr img_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr js_sub_;
};

}  // namespace factrio_manipulation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    auto node = std::make_shared<factrio_manipulation::WristCamHudNode>();
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    code = node->run(exec);
  } catch (const std::exception & e) {
    std::cerr << "wrist_cam_hud_node error: " << e.what() << "\n";
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
