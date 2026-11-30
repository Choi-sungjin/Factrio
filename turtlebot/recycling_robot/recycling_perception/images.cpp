#include "recycling_perception/images.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
namespace recycling {
static std::string base64(const std::vector<uchar> &data) {
  constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(4 * ((data.size() + 2) / 3));
  for (size_t i = 0; i < data.size(); i += 3) {
    unsigned n = unsigned(data[i]) << 16;
    if (i + 1 < data.size())
      n |= unsigned(data[i + 1]) << 8;
    if (i + 2 < data.size())
      n |= data[i + 2];
    out += alphabet[n >> 18];
    out += alphabet[(n >> 12) & 63];
    out += i + 1 < data.size() ? alphabet[(n >> 6) & 63] : '=';
    out += i + 2 < data.size() ? alphabet[n & 63] : '=';
  }
  return out;
}
Json encode_view(const cv::Mat &input, bool depth, const Json &c) {
  if (input.empty())
    throw std::runtime_error("empty image");
  cv::Mat image;
  Json meta = Json::object();
  if (depth) {
    if (input.type() != CV_32FC1)
      throw std::runtime_error("depth must be float meters");
    cv::Mat valid = (input > 0) & (input <= 5.0);
    if (cv::countNonZero(valid) == 0)
      throw std::runtime_error("no valid depth");
    input.convertTo(image, CV_8U, 254.0 / 5.0, 1);
    image.setTo(0, ~valid);
    meta["legend"] = "0 invalid; 1..255 linear 0..5 meters (near dark)";
  } else {
    if (input.type() != CV_8UC3)
      throw std::runtime_error("RGB must be BGR8");
    image = input;
  }
  double scale = std::min({1., double(c.at("width").get<int>()) / image.cols,
                           double(c.at("height").get<int>()) / image.rows});
  cv::Mat small;
  cv::resize(image, small, {}, scale, scale, depth ? cv::INTER_NEAREST : cv::INTER_AREA);
  std::vector<uchar> bytes;
  if (!cv::imencode(depth ? ".png" : ".jpg", small, bytes,
                    depth ? std::vector<int>{}
                          : std::vector<int>{cv::IMWRITE_JPEG_QUALITY, c.at("jpeg_quality").get<int>()}))
    throw std::runtime_error("image encoding failed");
  meta["image_url"] =
      std::string(depth ? "data:image/png;base64," : "data:image/jpeg;base64,") + base64(bytes);
  meta["width"] = small.cols;
  meta["height"] = small.rows;
  return meta;
}
} // namespace recycling
