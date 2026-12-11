#pragma once
#include "factrio_interfaces/tools.hpp"
#include <opencv2/core.hpp>
namespace factrio {
Json encode_view(const cv::Mat &image, bool depth, const Json &config);
}
