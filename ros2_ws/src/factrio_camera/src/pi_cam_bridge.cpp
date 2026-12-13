#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"

namespace {

constexpr uint32_t kWidth = 640;
constexpr uint32_t kHeight = 480;
constexpr int kFps = 8;

int find_marker(const std::vector<uint8_t>& buf, size_t start, uint8_t b0, uint8_t b1) {
  if (buf.size() < start + 2) {
    return -1;
  }
  for (size_t i = start; i + 1 < buf.size(); ++i) {
    if (buf[i] == b0 && buf[i + 1] == b1) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

}  // namespace

class PiCamBridge : public rclcpp::Node {
 public:
  PiCamBridge() : Node("pi_cam_bridge") {
    auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
    img_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(
        "/pi_camera/image_raw/compressed", qos);
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "/pi_camera/camera_info", qos);

    info_.header.frame_id = "pi_camera_optical_frame";
    info_.width = kWidth;
    info_.height = kHeight;
    info_.distortion_model = "plumb_bob";
    info_.d = {0.0, 0.0, 0.0, 0.0, 0.0};
    constexpr double fx = 528.7;
    constexpr double fy = 528.7;
    constexpr double cx = kWidth / 2.0;
    constexpr double cy = kHeight / 2.0;
    info_.k = {fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0};
    info_.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    info_.p = {fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0};

    start_rpicam();
    worker_ = std::thread([this]() { loop(); });
    RCLCPP_INFO(get_logger(),
                "pi_cam_bridge C++ hardware MJPEG started (%ux%u@%dHz -> /pi_camera/image_raw/compressed)",
                kWidth, kHeight, kFps);
  }

  ~PiCamBridge() override {
    running_.store(false);
    if (pipe_fd_ >= 0) {
      close(pipe_fd_);
      pipe_fd_ = -1;
    }
    if (child_pid_ > 0) {
      kill(child_pid_, SIGTERM);
      int status = 0;
      waitpid(child_pid_, &status, 0);
      child_pid_ = -1;
    }
    if (worker_.joinable()) {
      worker_.join();
    }
  }

 private:
  void start_rpicam() {
    int fds[2];
    if (pipe(fds) != 0) {
      RCLCPP_ERROR(get_logger(), "Failed to create pipe for rpicam-vid");
      return;
    }
    pid_t pid = fork();
    if (pid == 0) {
      dup2(fds[1], STDOUT_FILENO);
      close(fds[0]);
      close(fds[1]);
      int devnull = open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        dup2(devnull, STDERR_FILENO);
        close(devnull);
      }
      const char* argv[] = {
          "rpicam-vid",
          "--codec", "mjpeg",
          "--quality", "50",
          "--mode", "1640:1232:10:P",
          "--width", "640",
          "--height", "480",
          "--framerate", "8",
          "--rotation", "180",
          "--nopreview",
          "-t", "0",
          "-o", "-",
          nullptr};
      execvp("rpicam-vid", const_cast<char* const*>(argv));
      _exit(127);
    } else if (pid > 0) {
      close(fds[1]);
      pipe_fd_ = fds[0];
      child_pid_ = pid;
    } else {
      close(fds[0]);
      close(fds[1]);
      RCLCPP_ERROR(get_logger(), "Failed to fork rpicam-vid");
    }
  }

  void loop() {
    if (pipe_fd_ < 0) {
      return;
    }
    std::vector<uint8_t> buf;
    buf.reserve(65536);
    uint8_t chunk[16384];

    while (running_.load() && rclcpp::ok()) {
      const ssize_t n = read(pipe_fd_, chunk, sizeof(chunk));
      if (n <= 0) {
        break;
      }
      buf.insert(buf.end(), chunk, chunk + n);

      while (true) {
        const int soi = find_marker(buf, 0, 0xFF, 0xD8);
        if (soi < 0) {
          buf.clear();
          break;
        }
        if (soi > 0) {
          buf.erase(buf.begin(), buf.begin() + soi);
        }
        const int eoi = find_marker(buf, 2, 0xFF, 0xD9);
        if (eoi < 0) {
          break;
        }
        const size_t frame_len = static_cast<size_t>(eoi) + 2;
        const auto stamp = get_clock()->now();

        sensor_msgs::msg::CompressedImage msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = "pi_camera_optical_frame";
        msg.format = "jpeg";
        msg.data.assign(buf.begin(), buf.begin() + frame_len);
        buf.erase(buf.begin(), buf.begin() + frame_len);

        info_.header.stamp = stamp;
        img_pub_->publish(msg);
        info_pub_->publish(info_);
      }
    }
  }

  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr img_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  sensor_msgs::msg::CameraInfo info_;
  std::atomic<bool> running_{true};
  int pipe_fd_ = -1;
  pid_t child_pid_ = -1;
  std::thread worker_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<PiCamBridge>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
