#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Image = sensor_msgs::msg::Image;
using Clock = std::chrono::steady_clock;
constexpr std::uintmax_t MiB = 1024 * 1024;

cv::Mat image_to_bgr(const Image &msg) {
    int channels, conversion;
    if (msg.encoding == "bgr8") { channels = 3; conversion = -1; }
    else if (msg.encoding == "rgb8") { channels = 3; conversion = cv::COLOR_RGB2BGR; }
    else if (msg.encoding == "mono8") { channels = 1; conversion = cv::COLOR_GRAY2BGR; }
    else if (msg.encoding == "bgra8") { channels = 4; conversion = cv::COLOR_BGRA2BGR; }
    else if (msg.encoding == "rgba8") { channels = 4; conversion = cv::COLOR_RGBA2BGR; }
    else throw std::runtime_error("unsupported encoding " + msg.encoding);

    if (msg.width == 0 || msg.height == 0 || msg.width > std::numeric_limits<int>::max() ||
        msg.height > std::numeric_limits<int>::max() || uint64_t(msg.width) * channels > msg.step)
        throw std::runtime_error("invalid width, height or stride");
    if (msg.data.size() != uint64_t(msg.height) * msg.step)
        throw std::runtime_error("incorrect image data length");
    // OpenCV's Mat view API takes void*. Consumers only read the image during this callback.
    cv::Mat view(static_cast<int>(msg.height), static_cast<int>(msg.width),
                 CV_MAKETYPE(CV_8U, channels), const_cast<uint8_t *>(msg.data.data()), msg.step);
    if (conversion < 0) return view;
    cv::Mat converted;
    cv::cvtColor(view, converted, conversion);
    return converted;
}
void write_bytes(const fs::path &path, const char *bytes, size_t count) {
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(path, std::ios::binary | std::ios::trunc);
    stream.write(bytes, static_cast<std::streamsize>(count));
    stream.close();
}
class Recorder {
public:
    explicit Recorder(const fs::path &out) : out_(out), frames_(out / "frames"), ready_(out / "REC_READY") {
        fs::create_directories(frames_);
        if (fs::exists(ready_) || !fs::is_empty(frames_))
            throw std::runtime_error("recording directory already contains a previous recording");
    }
    bool stopped() const { return fs::exists(out_ / "STOP"); }
    void receive(const Image &image) {
        const auto now = Clock::now();
        if ((last_ && now - *last_ < 100ms) || stopped()) return;
        last_ = now;
        const auto epoch = std::chrono::system_clock::now().time_since_epoch();
        std::ostringstream stamp;
        stamp << std::fixed << std::setprecision(6) << std::chrono::duration<double>(epoch).count();
        std::vector<uchar> jpeg;
        if (!cv::imencode(".jpg", image_to_bgr(image), jpeg, {cv::IMWRITE_JPEG_QUALITY, 80}))
            throw std::runtime_error("JPEG encoding failed");
        if (jpeg.size() > 256 * MiB - total_bytes_ || fs::space(out_).available < 128 * MiB)
            throw std::runtime_error("recording disk limit reached");
        if (stopped()) return;
        auto target = frames_ / ("frame-" + stamp.str() + ".jpg");
        auto temporary = frames_ / ".current.tmp";
        write_bytes(temporary, reinterpret_cast<const char *>(jpeg.data()), jpeg.size());
        fs::rename(temporary, target);
        total_bytes_ += jpeg.size();
        if (++count_ == 1) {
            auto text = stamp.str() + "\n";
            write_bytes(ready_, text.data(), text.size());
            std::cout << "recording ready " << target.string() << std::endl;
        }
    }
    void summarize() const {
        std::cout << "saved " << count_ << " frames, " << total_bytes_ << " bytes" << std::endl;
    }
private:
    fs::path out_, frames_, ready_;
    std::optional<Clock::time_point> last_;
    size_t count_ = 0;
    std::uintmax_t total_bytes_ = 0;
};
void record(const fs::path &out) {
    Recorder recorder(out);
    if (recorder.stopped()) { recorder.summarize(); return; }
    const auto deadline = Clock::now() + 300s;
    cv::setNumThreads(1);
    rclcpp::init(0, nullptr);
    try {
        auto node = std::make_shared<rclcpp::Node>("pa18_shuttle_video_recorder");
        auto sub = node->create_subscription<Image>("/camera/color/image_raw", rclcpp::SensorDataQoS(),
            [&recorder](Image::ConstSharedPtr image) { recorder.receive(*image); });
        rclcpp::executors::SingleThreadedExecutor executor;
        executor.add_node(node);
        while (rclcpp::ok() && !recorder.stopped()) {
            if (Clock::now() >= deadline) throw std::runtime_error("five-minute recording limit reached");
            executor.spin_once(150ms);
        }
    } catch (...) {
        rclcpp::shutdown();
        recorder.summarize();
        throw;
    }
    rclcpp::shutdown();
    recorder.summarize();
}
}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: fr_recorder OUTDIR");
        record(argv[1]);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "camera recorder: " << e.what() << std::endl;
        return 1;
    }
}
