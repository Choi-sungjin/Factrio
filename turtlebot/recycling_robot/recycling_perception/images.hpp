#pragma once
#include "recycling_interfaces/tools.hpp"
#include <opencv2/core.hpp>
namespace recycling {
Json encode_view(const cv::Mat &image, bool depth, const Json &config);
}
