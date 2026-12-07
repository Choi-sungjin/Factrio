#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/objdetect/aruco_detector.hpp>)
#include <opencv2/objdetect/aruco_detector.hpp>
#define ASTRA_HAS_ARUCO_DETECTOR 1
#elif __has_include(<opencv2/aruco.hpp>)
#include <opencv2/aruco.hpp>
#define ASTRA_HAS_ARUCO_DETECTOR 0
#else
#error "OpenCV ArUco header not found"
#endif

#include "astra_interfaces/srv/inspect.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/LinearMath/Vector3.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace astra {
namespace {

using CameraInfo = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Inspect = astra_interfaces::srv::Inspect;
using Steady = std::chrono::steady_clock;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = std::numbers::pi;
constexpr double kCanRadius = 0.0265;
constexpr double kCanHeight = 0.134;
constexpr double kPetRadius = 0.0325;
constexpr double kPaperHalfSmall = 0.020;
constexpr double kPaperHalfLarge = 0.0275;
constexpr double kTagBlackSide = 0.048;

struct Pt {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  std::array<double, 3> rgb{};
  bool color = false;
  cv::Point pixel;
};

struct DepthShot {
  Image::ConstSharedPtr depth;
  Image::ConstSharedPtr rgb;
  CameraInfo::ConstSharedPtr info;
  tf2::Transform tf_map;
  tf2::Transform tf_still;
};

struct RgbShot {
  Image::ConstSharedPtr rgb;
  CameraInfo::ConstSharedPtr info;
  tf2::Transform tf_map;
  tf2::Transform tf_still;
};

struct Lens {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  std::array<double, 8> k{};
  size_t k_count = 0;
  bool distorted = false;

  void Ray(double u, double v, double& x, double& y) const {
    const double x0 = (u - cx) / fx;
    const double y0 = (v - cy) / fy;
    x = x0;
    y = y0;
    if (!distorted) return;
    for (int i = 0; i < 10; ++i) {
      const double r2 = x * x + y * y;
      const double num = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]));
      const double den = 1.0 + r2 * (k[5] + r2 * (k[6] + r2 * k[7]));
      const double radial = num / den;
      const double dx = 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x);
      const double dy = k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y;
      x = (x0 - dx) / radial;
      y = (y0 - dy) / radial;
    }
  }
};

struct Support {
  double z = 0.0;
  double spread = 0.0;
  int count = 0;
  bool ok = false;
  std::optional<std::array<double, 3>> rgb;
};

struct ClusterStats {
  double cx = 0.0;
  double cy = 0.0;
  double phi = 0.0;
  double len_major = 0.0;
  double len_minor = 0.0;
  double aspect = 1.0;
  double h05 = 0.0;
  double h97 = 0.0;
  double max_rho = 0.0;
  double min_rho = kInf;
  int blue_points = 0;
  int white_points = 0;
};

struct DetectionResult {
  bool success = false;
  bool bottle_profile = false;
  std::string kind;
  geometry_msgs::msg::Pose pose;
  rclcpp::Time stamp;
  std::string camera_name;
  int points = 0;
  double residual = 0.0;
  std::string message;
};

struct TagDetection {
  int id = -1;
  tf2::Transform tf_map;
  double reproj_px = kInf;
  double distance = 0.0;
  rclcpp::Time stamp;
  std::string camera_name;
};

struct Config {
  std::string map_frame = "map";
  std::string still_frame = "odom";
  std::string base_frame = "base_footprint";
  std::string d435_depth_topic = "/camera/aligned_depth_to_color/image_raw";
  std::string d435_depth_info_topic = "/camera/aligned_depth_to_color/camera_info";
  std::string d435_rgb_topic = "/camera/color/image_raw";
  std::string d435_rgb_info_topic = "/camera/color/camera_info";
  std::string pi_depth_topic = "/pi_camera/depth/image_raw";
  std::string pi_depth_info_topic = "/pi_camera/depth/camera_info";
  std::string pi_rgb_topic = "/pi_camera/image_raw";
  std::string pi_rgb_info_topic = "/pi_camera/camera_info";
  bool reliable = true;
  bool use_d435 = true;
  bool use_pi = true;
  int queue = 5;
  int buffer = 12;
  int frames = 3;
  int min_frames = 2;
  int stride = 2;
  int min_cluster_points = 28;
  int inside_min_points = 22;
  double timeout = 3.5;
  double dual_grace = 0.25;
  double settle = 0.15;
  double max_stamp_skew = 0.10;
  double max_info_skew = 2.0;
  double tf_timeout = 0.20;
  double still_translation = 0.005;
  double still_rotation = 0.015;
  double min_depth = 0.08;
  double max_depth = 1.80;
  double edge_jump = 0.018;
  double floor_search_radius = 0.12;
  double floor_ring_width = 0.10;
  double floor_clearance = 0.008;
  double floor_max_spread = 0.008;
  double inside_roi_radius = 0.074;
  double inside_clearance = 0.010;
  double rgb_floor_band = 0.016;
  double rgb_floor_distance = 28.0;
  double bin_region_radius = 0.30;
  double max_tag_reproj_px = 4.5;
  double min_tag_perimeter_px = 48.0;
};

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<long>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

double Quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  const double clamped = std::clamp(q, 0.0, 1.0);
  const auto idx = static_cast<size_t>(std::lround(clamped * static_cast<double>(v.size() - 1)));
  const auto it = v.begin() + static_cast<long>(idx);
  std::nth_element(v.begin(), it, v.end());
  return *it;
}

double Spread(const std::vector<double>& v, double m) {
  if (v.empty()) return kInf;
  std::vector<double> d;
  d.reserve(v.size());
  for (double x : v) d.push_back(std::abs(x - m));
  return 1.4826 * Median(std::move(d));
}

double ColorDistance(const std::array<double, 3>& a, const std::array<double, 3>& b) {
  return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

double Angle(const tf2::Quaternion& a, const tf2::Quaternion& b) {
  const double dot = std::min(1.0, std::abs(a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w()));
  return 2.0 * std::acos(dot);
}

double CanonicalAxis(double a) {
  a = std::remainder(a, kPi);
  if (a <= -kPi / 2.0) a += kPi;
  if (a > kPi / 2.0) a -= kPi;
  return a;
}

std::optional<Lens> MakeLens(const CameraInfo& info, std::string& why) {
  Lens lens;
  lens.fx = info.k[0];
  lens.fy = info.k[4];
  lens.cx = info.k[2];
  lens.cy = info.k[5];
  if (!(lens.fx > 0.0 && lens.fy > 0.0 && std::isfinite(lens.cx) && std::isfinite(lens.cy))) {
    why = "camera info has no valid intrinsics";
    return std::nullopt;
  }
  bool nonzero = false;
  for (double d : info.d) nonzero = nonzero || std::abs(d) > 1e-9;
  if (!nonzero) return lens;
  const bool plumb = info.distortion_model == "plumb_bob" && info.d.size() >= 5;
  const bool rational = info.distortion_model == "rational_polynomial" && info.d.size() >= 8;
  if (!plumb && !rational) {
    why = "unsupported distortion model " + info.distortion_model;
    return std::nullopt;
  }
  lens.k_count = rational ? 8u : 5u;
  for (size_t i = 0; i < lens.k_count; ++i) lens.k[i] = info.d[i];
  lens.distorted = true;
  return lens;
}

template <class T>
std::vector<T> Thin(const std::vector<T>& v, size_t n) {
  if (v.size() <= n || n == 0) return v;
  std::vector<T> out;
  out.reserve(n);
  const double step = static_cast<double>(v.size()) / static_cast<double>(n);
  for (size_t i = 0; i < n; ++i) out.push_back(v[static_cast<size_t>(i * step)]);
  return out;
}

bool ImageToGray(const Image& msg, cv::Mat& gray, std::string& why) {
  if (msg.width < 8 || msg.height < 8) {
    why = "rgb image too small";
    return false;
  }
  int channels = 0;
  int code = -1;
  if (msg.encoding == "mono8") {
    channels = 1;
  } else if (msg.encoding == "rgb8") {
    channels = 3;
    code = cv::COLOR_RGB2GRAY;
  } else if (msg.encoding == "bgr8") {
    channels = 3;
    code = cv::COLOR_BGR2GRAY;
  } else if (msg.encoding == "rgba8") {
    channels = 4;
    code = cv::COLOR_RGBA2GRAY;
  } else if (msg.encoding == "bgra8") {
    channels = 4;
    code = cv::COLOR_BGRA2GRAY;
  } else {
    why = "unsupported rgb encoding " + msg.encoding;
    return false;
  }
  if (msg.step < msg.width * static_cast<uint32_t>(channels) ||
      msg.data.size() < static_cast<size_t>(msg.step) * msg.height) {
    why = "malformed rgb image";
    return false;
  }
  const int cv_type = channels == 1 ? CV_8UC1 : (channels == 3 ? CV_8UC3 : CV_8UC4);
  const cv::Mat raw(static_cast<int>(msg.height), static_cast<int>(msg.width), cv_type,
                    const_cast<uint8_t*>(msg.data.data()), msg.step);
  if (channels == 1) {
    gray = raw.clone();
  } else {
    cv::cvtColor(raw, gray, code);
  }
  return !gray.empty();
}

std::string KindForBinTag(int id) {
  if (id == 30) return "can";
  if (id == 31) return "pet";
  if (id == 32) return "paper";
  return "";
}

bool StillTransforms(const std::vector<tf2::Transform>& tfs, const Config& cfg, const std::string& label,
                     std::string& why) {
  for (size_t i = 1; i < tfs.size(); ++i) {
    const double move = (tfs[i].getOrigin() - tfs[0].getOrigin()).length();
    const double turn = Angle(tfs[i].getRotation(), tfs[0].getRotation());
    if (move > cfg.still_translation || turn > cfg.still_rotation) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "camera moved in %s: %.1f mm, %.3f rad", label.c_str(), move * 1000.0, turn);
      why = buf;
      return false;
    }
  }
  return true;
}

bool InRobotBody(const tf2::Vector3& p_base) {
  return p_base.x() >= -0.215 && p_base.x() <= 0.085 && std::abs(p_base.y()) <= 0.145 && p_base.z() >= -0.02 &&
         p_base.z() <= 0.25;
}

bool InGripperFinger(const tf2::Vector3& p_finger, double y_sign) {
  struct Box {
    double cx, cy, cz;
    double hx, hy, hz;
  };
  constexpr double kSkin = 0.003;
  static constexpr std::array<Box, 3> kLeftBoxes{{
      {0.0441, -0.0058, 0.0, 0.0208, 0.0054, 0.012},
      {0.01, -0.002, 0.0, 0.005, 0.015, 0.019},
      {0.01915, -0.0011, 0.0, 0.00415, 0.0114, 0.0173},
  }};
  for (const auto& b : kLeftBoxes) {
    if (std::abs(p_finger.x() - b.cx) <= b.hx + kSkin &&
        std::abs(p_finger.y() - y_sign * b.cy) <= b.hy + kSkin &&
        std::abs(p_finger.z() - b.cz) <= b.hz + kSkin) {
      return true;
    }
  }
  return false;
}

Support EstimateFloor(const std::vector<Pt>& pts, double rz, double z_window, int min_points, double max_spread,
                      bool prefer_low) {
  Support out;
  std::vector<double> zs;
  zs.reserve(pts.size());
  for (const auto& p : pts) {
    if (std::abs(p.z - rz) <= z_window) zs.push_back(p.z);
  }
  out.count = static_cast<int>(zs.size());
  if (out.count < min_points) return out;
  std::sort(zs.begin(), zs.end());
  const double band = 2.0 * max_spread;
  size_t best_i = 0;
  size_t best_count = 0;
  size_t low_i = 0;
  size_t low_count = 0;
  size_t j = 0;
  for (size_t i = 0; i < zs.size(); ++i) {
    while (j < zs.size() && zs[j] - zs[i] <= band) ++j;
    const size_t cnt = j - i;
    if (cnt > best_count) {
      best_count = cnt;
      best_i = i;
    }
    if (low_count == 0 && static_cast<int>(cnt) >= min_points) {
      low_count = cnt;
      low_i = i;
    }
  }
  if (static_cast<int>(best_count) < min_points) return out;
  size_t chosen_i = best_i;
  size_t chosen_count = best_count;
  if (prefer_low && low_count > 0 && low_count * 10 >= best_count * 6) {
    chosen_i = low_i;
    chosen_count = low_count;
  }
  const double center = zs[chosen_i + chosen_count / 2];
  std::vector<double> kept;
  kept.reserve(chosen_count);
  for (double z : zs) {
    if (std::abs(z - center) <= 2.0 * max_spread) kept.push_back(z);
  }
  out.count = static_cast<int>(kept.size());
  if (out.count < min_points) return out;
  out.z = Median(std::move(kept));
  std::vector<double> inliers;
  inliers.reserve(out.count);
  for (const auto& p : pts) {
    if (std::abs(p.z - out.z) <= 2.0 * max_spread) inliers.push_back(p.z);
  }
  out.spread = Spread(inliers, out.z);
  out.ok = out.spread <= max_spread;
  if (out.ok) {
    std::array<std::vector<double>, 3> ch;
    for (const auto& p : pts) {
      if (!p.color || std::abs(p.z - out.z) > std::max(2.0 * out.spread, 0.004)) continue;
      for (int k = 0; k < 3; ++k) ch[k].push_back(p.rgb[k]);
    }
    if (static_cast<int>(ch[0].size()) >= min_points) {
      out.rgb = std::array<double, 3>{Median(ch[0]), Median(ch[1]), Median(ch[2])};
    }
  }
  return out;
}

std::vector<std::vector<Pt>> ClusterXY(const std::vector<Pt>& pts, double cell_size) {
  struct CellKey {
    int ix;
    int iy;
    bool operator==(const CellKey& o) const { return ix == o.ix && iy == o.iy; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const {
      const uint64_t a = static_cast<uint32_t>(k.ix);
      const uint64_t b = static_cast<uint32_t>(k.iy);
      return std::hash<uint64_t>{}((a << 32) | b);
    }
  };
  std::unordered_map<CellKey, std::vector<size_t>, CellHash> grid;
  grid.reserve(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    const int ix = static_cast<int>(std::floor(pts[i].x / cell_size));
    const int iy = static_cast<int>(std::floor(pts[i].y / cell_size));
    grid[{ix, iy}].push_back(i);
  }
  std::vector<bool> visited(pts.size(), false);
  std::vector<std::vector<Pt>> clusters;
  std::queue<size_t> q;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (visited[i]) continue;
    visited[i] = true;
    q.push(i);
    std::vector<Pt> comp;
    while (!q.empty()) {
      const size_t idx = q.front();
      q.pop();
      comp.push_back(pts[idx]);
      const int ix = static_cast<int>(std::floor(pts[idx].x / cell_size));
      const int iy = static_cast<int>(std::floor(pts[idx].y / cell_size));
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          const auto it = grid.find({ix + dx, iy + dy});
          if (it == grid.end()) continue;
          for (size_t nb : it->second) {
            if (!visited[nb]) {
              visited[nb] = true;
              q.push(nb);
            }
          }
          grid.erase(it);
        }
      }
    }
    clusters.push_back(std::move(comp));
  }
  return clusters;
}

ClusterStats ComputeStats(const std::vector<Pt>& pts, double rx, double ry, double floor_z) {
  ClusterStats st;
  if (pts.empty()) return st;
  double mx = 0.0;
  double my = 0.0;
  std::vector<double> hs;
  hs.reserve(pts.size());
  for (const auto& p : pts) {
    mx += p.x;
    my += p.y;
    hs.push_back(p.z - floor_z);
    const double rho = std::hypot(p.x - rx, p.y - ry);
    st.max_rho = std::max(st.max_rho, rho);
    st.min_rho = std::min(st.min_rho, rho);
    if (p.color) {
      const double r = p.rgb[0];
      const double g = p.rgb[1];
      const double b = p.rgb[2];
      if (b > r + 35.0 && b > g + 15.0 && b > 80.0) ++st.blue_points;
      if (r > 195.0 && g > 195.0 && b > 190.0 && std::abs(r - b) < 25.0) ++st.white_points;
    }
  }
  const double inv_n = 1.0 / static_cast<double>(pts.size());
  mx *= inv_n;
  my *= inv_n;
  st.cx = mx;
  st.cy = my;
  st.h05 = Quantile(hs, 0.05);
  st.h97 = Quantile(hs, 0.97);
  double cxx = 0.0;
  double cxy = 0.0;
  double cyy = 0.0;
  for (const auto& p : pts) {
    const double dx = p.x - mx;
    const double dy = p.y - my;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  const double diff = cxx - cyy;
  st.phi = std::hypot(diff, 2.0 * cxy) > 1e-10 ? CanonicalAxis(0.5 * std::atan2(2.0 * cxy, diff)) : 0.0;
  const double c = std::cos(st.phi);
  const double s = std::sin(st.phi);
  std::vector<double> u_vals;
  std::vector<double> v_vals;
  u_vals.reserve(pts.size());
  v_vals.reserve(pts.size());
  for (const auto& p : pts) {
    const double dx = p.x - mx;
    const double dy = p.y - my;
    u_vals.push_back(c * dx + s * dy);
    v_vals.push_back(-s * dx + c * dy);
  }
  st.len_major = Quantile(u_vals, 0.98) - Quantile(u_vals, 0.02);
  st.len_minor = Quantile(v_vals, 0.98) - Quantile(v_vals, 0.02);
  st.aspect = st.len_major / std::max(0.010, st.len_minor);
  return st;
}

double CircleSdf(const Pt& p, double cx, double cy, double r) { return std::hypot(p.x - cx, p.y - cy) - r; }

void FitUprightCircle(const std::vector<Pt>& pts, double r, double& cx, double& cy, double& rms) {
  const auto sub = Thin(pts, 400);
  const double tau = 0.008;
  const double t2 = tau * tau;
  double best_cost = kInf;
  double bx = cx;
  double by = cy;
  for (int ix = -6; ix <= 6; ++ix) {
    for (int iy = -6; iy <= 6; ++iy) {
      const double tx = cx + ix * 0.006;
      const double ty = cy + iy * 0.006;
      double cost = 0.0;
      for (const auto& p : sub) {
        const double d = CircleSdf(p, tx, ty, r);
        cost += std::min(d * d, t2);
      }
      if (cost < best_cost) {
        best_cost = cost;
        bx = tx;
        by = ty;
      }
    }
  }
  for (int it = 0; it < 20; ++it) {
    double h00 = 1e-6;
    double h01 = 0.0;
    double h11 = 1e-6;
    double g0 = 0.0;
    double g1 = 0.0;
    int k = 0;
    for (const auto& p : sub) {
      const double dx = p.x - bx;
      const double dy = p.y - by;
      const double dist = std::hypot(dx, dy);
      if (dist < 1e-6) continue;
      const double res = dist - r;
      if (std::abs(res) > tau) continue;
      const double j0 = -dx / dist;
      const double j1 = -dy / dist;
      g0 += j0 * res;
      g1 += j1 * res;
      h00 += j0 * j0;
      h01 += j0 * j1;
      h11 += j1 * j1;
      ++k;
    }
    if (k < 5) break;
    const double det = h00 * h11 - h01 * h01;
    if (std::abs(det) < 1e-12) break;
    const double sx = (-g0 * h11 + g1 * h01) / det;
    const double sy = (-h00 * g1 + g0 * h01) / det;
    bx += std::clamp(sx, -0.01, 0.01);
    by += std::clamp(sy, -0.01, 0.01);
    if (std::hypot(sx, sy) < 1e-5) break;
  }
  double sse = 0.0;
  int k = 0;
  for (const auto& p : sub) {
    const double d = CircleSdf(p, bx, by, r);
    if (std::abs(d) <= tau) {
      sse += d * d;
      ++k;
    }
  }
  cx = bx;
  cy = by;
  rms = k > 0 ? std::sqrt(sse / k) : kInf;
}

double SquareSdf(const Pt& p, double cx, double cy, double yaw, double half_side) {
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  const double dx = p.x - cx;
  const double dy = p.y - cy;
  const double ex = std::abs(c * dx + s * dy) - half_side;
  const double ey = std::abs(-s * dx + c * dy) - half_side;
  if (ex > 0.0 || ey > 0.0) return std::hypot(std::max(ex, 0.0), std::max(ey, 0.0));
  return std::max(ex, ey);
}

void FitUprightSquare(const std::vector<Pt>& pts, double half_side, double& cx, double& cy, double& yaw, double& rms) {
  const auto sub = Thin(pts, 400);
  const double tau = 0.008;
  const double t2 = tau * tau;
  double best_cost = kInf;
  double bx = cx;
  double by = cy;
  double byaw = 0.0;
  for (int k = 0; k < 24; ++k) {
    const double tyaw = -kPi / 4.0 + (kPi / 2.0) * k / 24.0;
    for (int ix = -5; ix <= 5; ++ix) {
      for (int iy = -5; iy <= 5; ++iy) {
        const double tx = cx + ix * 0.006;
        const double ty = cy + iy * 0.006;
        double cost = 0.0;
        for (const auto& p : sub) {
          const double d = SquareSdf(p, tx, ty, tyaw, half_side);
          cost += std::min(d * d, t2);
        }
        if (cost < best_cost) {
          best_cost = cost;
          bx = tx;
          by = ty;
          byaw = tyaw;
        }
      }
    }
  }
  constexpr double kStep = 1e-5;
  for (int it = 0; it < 20; ++it) {
    std::array<double, 9> h{};
    std::array<double, 3> g{};
    int count = 0;
    for (const auto& p : sub) {
      const double res = SquareSdf(p, bx, by, byaw, half_side);
      if (std::abs(res) > tau) continue;
      const std::array<double, 3> j{
          (SquareSdf(p, bx + kStep, by, byaw, half_side) - SquareSdf(p, bx - kStep, by, byaw, half_side)) /
              (2.0 * kStep),
          (SquareSdf(p, bx, by + kStep, byaw, half_side) - SquareSdf(p, bx, by - kStep, byaw, half_side)) /
              (2.0 * kStep),
          (SquareSdf(p, bx, by, byaw + kStep, half_side) - SquareSdf(p, bx, by, byaw - kStep, half_side)) /
              (2.0 * kStep)};
      for (int a = 0; a < 3; ++a) {
        g[a] += j[a] * res;
        for (int b = 0; b < 3; ++b) h[a * 3 + b] += j[a] * j[b];
      }
      ++count;
    }
    if (count < 6) break;
    for (int a = 0; a < 3; ++a) h[a * 3 + a] += 1e-6;
    cv::Mat h_mat(3, 3, CV_64F, h.data());
    cv::Mat g_mat(3, 1, CV_64F, g.data());
    cv::Mat step_mat;
    if (!cv::solve(h_mat, -g_mat, step_mat, cv::DECOMP_SVD)) break;
    const double dx = std::clamp(step_mat.at<double>(0), -0.008, 0.008);
    const double dy = std::clamp(step_mat.at<double>(1), -0.008, 0.008);
    const double dyaw = std::clamp(step_mat.at<double>(2), -0.08, 0.08);
    bx += dx;
    by += dy;
    byaw += dyaw;
    if (std::hypot(dx, dy) < 1e-5 && std::abs(dyaw) < 1e-4) break;
  }
  double sse = 0.0;
  int count = 0;
  for (const auto& p : sub) {
    const double d = SquareSdf(p, bx, by, byaw, half_side);
    if (std::abs(d) <= tau) {
      sse += d * d;
      ++count;
    }
  }
  cx = bx;
  cy = by;
  yaw = std::remainder(byaw, kPi / 2.0);
  rms = count > 0 ? std::sqrt(sse / count) : kInf;
}

double HorizCylinderSdf(const Pt& p, double cx, double cy, double cz, double phi, double r, double half_len) {
  const double c = std::cos(phi);
  const double s = std::sin(phi);
  const double dx = p.x - cx;
  const double dy = p.y - cy;
  const double axial = c * dx + s * dy;
  const double lateral = -s * dx + c * dy;
  const double dr = std::hypot(lateral, p.z - cz) - r;
  const double da = std::abs(axial) - half_len;
  if (dr > 0.0 || da > 0.0) return std::hypot(std::max(dr, 0.0), std::max(da, 0.0));
  return std::max(dr, da);
}

bool FitHorizontalCan(const std::vector<Pt>& pts, double floor_z, double& cx, double& cy, double& phi, double& rms,
                      double& inlier_ratio) {
  const auto sub = Thin(pts, 400);
  const double r = kCanRadius;
  const double half_len = 0.5 * kCanHeight;
  const double cz = floor_z + r;
  const double tau = 0.008;
  const double t2 = tau * tau;
  double bx = cx;
  double by = cy;
  double bphi = CanonicalAxis(phi);
  double best_cost = kInf;
  for (int k = -4; k <= 4; ++k) {
    const double tphi = CanonicalAxis(phi + k * 0.08);
    const double vx = -std::sin(tphi);
    const double vy = std::cos(tphi);
    for (int l = -4; l <= 4; ++l) {
      const double tx = cx + l * 0.006 * vx;
      const double ty = cy + l * 0.006 * vy;
      double cost = 0.0;
      for (const auto& p : sub) {
        const double d = HorizCylinderSdf(p, tx, ty, cz, tphi, r, half_len);
        cost += std::min(d * d, t2);
      }
      if (cost < best_cost) {
        best_cost = cost;
        bx = tx;
        by = ty;
        bphi = tphi;
      }
    }
  }
  constexpr double kStep = 1e-5;
  for (int it = 0; it < 20; ++it) {
    const double vx = -std::sin(bphi);
    const double vy = std::cos(bphi);
    double h00 = 1e-6;
    double h01 = 0.0;
    double h11 = 1e-6;
    double g0 = 0.0;
    double g1 = 0.0;
    int count = 0;
    for (const auto& p : sub) {
      const double res = HorizCylinderSdf(p, bx, by, cz, bphi, r, half_len);
      if (std::abs(res) > tau) continue;
      const double j0 = (HorizCylinderSdf(p, bx + kStep * vx, by + kStep * vy, cz, bphi, r, half_len) -
                         HorizCylinderSdf(p, bx - kStep * vx, by - kStep * vy, cz, bphi, r, half_len)) /
                        (2.0 * kStep);
      const double j1 = (HorizCylinderSdf(p, bx, by, cz, bphi + kStep, r, half_len) -
                         HorizCylinderSdf(p, bx, by, cz, bphi - kStep, r, half_len)) /
                        (2.0 * kStep);
      g0 += j0 * res;
      g1 += j1 * res;
      h00 += j0 * j0;
      h01 += j0 * j1;
      h11 += j1 * j1;
      ++count;
    }
    if (count < 8) break;
    const double det = h00 * h11 - h01 * h01;
    if (std::abs(det) < 1e-12) break;
    const double dp = std::clamp((-g0 * h11 + g1 * h01) / det, -0.008, 0.008);
    const double da = std::clamp((-h00 * g1 + g0 * h01) / det, -0.06, 0.06);
    bx += dp * vx;
    by += dp * vy;
    bphi = CanonicalAxis(bphi + da);
    if (std::abs(dp) < 1e-5 && std::abs(da) < 1e-4) break;
  }
  const double ux = std::cos(bphi);
  const double uy = std::sin(bphi);
  std::vector<double> axials;
  axials.reserve(sub.size());
  for (const auto& p : sub) {
    if (std::abs(HorizCylinderSdf(p, bx, by, cz, bphi, r, half_len)) <= tau) {
      axials.push_back(ux * (p.x - bx) + uy * (p.y - by));
    }
  }
  if (axials.size() >= 10) {
    const double shift = 0.5 * (Quantile(axials, 0.02) + Quantile(axials, 0.98));
    bx += shift * ux;
    by += shift * uy;
  }
  double sse = 0.0;
  int inliers = 0;
  for (const auto& p : sub) {
    const double d = HorizCylinderSdf(p, bx, by, cz, bphi, r, half_len);
    if (std::abs(d) <= tau) {
      sse += d * d;
      ++inliers;
    }
  }
  inlier_ratio = sub.empty() ? 0.0 : static_cast<double>(inliers) / static_cast<double>(sub.size());
  rms = inliers > 0 ? std::sqrt(sse / inliers) : kInf;
  cx = bx;
  cy = by;
  phi = bphi;
  return inliers >= 18 && inlier_ratio >= 0.50 && rms <= 0.009;
}

class SortVision : public rclcpp::Node {
 public:
  explicit SortVision(const rclcpp::NodeOptions& options) : Node("sort_vision", options) {
    cfg_.map_frame = declare_parameter("map_frame", cfg_.map_frame);
    cfg_.still_frame = declare_parameter("still_frame", cfg_.still_frame);
    cfg_.base_frame = declare_parameter("base_frame", cfg_.base_frame);
    cfg_.d435_depth_topic = declare_parameter("d435_depth_topic", cfg_.d435_depth_topic);
    cfg_.d435_depth_info_topic = declare_parameter("d435_depth_info_topic", cfg_.d435_depth_info_topic);
    cfg_.d435_rgb_topic = declare_parameter("d435_rgb_topic", cfg_.d435_rgb_topic);
    cfg_.d435_rgb_info_topic = declare_parameter("d435_rgb_info_topic", cfg_.d435_rgb_info_topic);
    cfg_.pi_depth_topic = declare_parameter("pi_depth_topic", cfg_.pi_depth_topic);
    cfg_.pi_depth_info_topic = declare_parameter("pi_depth_info_topic", cfg_.pi_depth_info_topic);
    cfg_.pi_rgb_topic = declare_parameter("pi_rgb_topic", cfg_.pi_rgb_topic);
    cfg_.pi_rgb_info_topic = declare_parameter("pi_rgb_info_topic", cfg_.pi_rgb_info_topic);
    cfg_.reliable = declare_parameter("reliable", cfg_.reliable);
    cfg_.use_d435 = declare_parameter("use_d435", cfg_.use_d435);
    cfg_.use_pi = declare_parameter("use_pi", cfg_.use_pi);
    auto integer = [this](const std::string& name, int& v, int lo) {
      v = std::max(lo, static_cast<int>(declare_parameter(name, static_cast<int64_t>(v))));
    };
    integer("queue", cfg_.queue, 1);
    integer("buffer", cfg_.buffer, 2);
    integer("frames", cfg_.frames, 1);
    integer("min_frames", cfg_.min_frames, 1);
    integer("stride", cfg_.stride, 1);
    integer("min_cluster_points", cfg_.min_cluster_points, 10);
    integer("inside_min_points", cfg_.inside_min_points, 8);
    cfg_.min_frames = std::min(cfg_.min_frames, cfg_.frames);
    cfg_.buffer = std::max(cfg_.buffer, cfg_.frames + 2);
    auto real = [this](const std::string& name, double& v) { v = declare_parameter(name, v); };
    real("timeout", cfg_.timeout);
    real("dual_grace", cfg_.dual_grace);
    real("settle", cfg_.settle);
    real("max_stamp_skew", cfg_.max_stamp_skew);
    real("max_info_skew", cfg_.max_info_skew);
    real("tf_timeout", cfg_.tf_timeout);
    real("still_translation", cfg_.still_translation);
    real("still_rotation", cfg_.still_rotation);
    real("min_depth", cfg_.min_depth);
    real("max_depth", cfg_.max_depth);
    real("edge_jump", cfg_.edge_jump);
    real("floor_search_radius", cfg_.floor_search_radius);
    real("floor_ring_width", cfg_.floor_ring_width);
    real("floor_clearance", cfg_.floor_clearance);
    real("floor_max_spread", cfg_.floor_max_spread);
    real("inside_roi_radius", cfg_.inside_roi_radius);
    real("inside_clearance", cfg_.inside_clearance);
    real("rgb_floor_band", cfg_.rgb_floor_band);
    real("rgb_floor_distance", cfg_.rgb_floor_distance);
    real("bin_region_radius", cfg_.bin_region_radius);
    real("max_tag_reproj_px", cfg_.max_tag_reproj_px);
    real("min_tag_perimeter_px", cfg_.min_tag_perimeter_px);

    tf_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_);
    subs_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    srv_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    rclcpp::QoS qos{rclcpp::KeepLast(cfg_.queue)};
    if (cfg_.reliable) {
      qos.reliable();
    } else {
      qos.best_effort();
    }
    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = subs_group_;

    if (cfg_.use_d435) {
      d435_.name = "d435";
      SubscribeCamera(d435_, cfg_.d435_depth_topic, cfg_.d435_depth_info_topic, cfg_.d435_rgb_topic,
                      cfg_.d435_rgb_info_topic, qos, sub_opts);
    }
    if (cfg_.use_pi) {
      pi_.name = "pi";
      SubscribeCamera(pi_, cfg_.pi_depth_topic, cfg_.pi_depth_info_topic, cfg_.pi_rgb_topic, cfg_.pi_rgb_info_topic,
                      qos, sub_opts);
    }

    srv_ = create_service<Inspect>(
        "~/inspect",
        [this](Inspect::Request::ConstSharedPtr req, Inspect::Response::SharedPtr res) { OnInspect(*req, *res); },
        rclcpp::ServicesQoS(), srv_group_);
    RCLCPP_INFO(get_logger(), "sort_vision ready on ~/inspect (d435=%s, pi=%s)", cfg_.use_d435 ? "on" : "off",
                cfg_.use_pi ? "on" : "off");
  }

 private:
  struct CameraBuffer {
    std::string name;
    bool enabled = false;
    std::deque<Image::ConstSharedPtr> depths;
    std::deque<CameraInfo::ConstSharedPtr> depth_infos;
    std::deque<Image::ConstSharedPtr> rgbs;
    std::deque<CameraInfo::ConstSharedPtr> rgb_infos;
    rclcpp::Subscription<Image>::SharedPtr depth_sub;
    rclcpp::Subscription<CameraInfo>::SharedPtr depth_info_sub;
    rclcpp::Subscription<Image>::SharedPtr rgb_sub;
    rclcpp::Subscription<CameraInfo>::SharedPtr rgb_info_sub;
  };

  void SubscribeCamera(CameraBuffer& cam, const std::string& depth_topic, const std::string& depth_info_topic,
                       const std::string& rgb_topic, const std::string& rgb_info_topic, const rclcpp::QoS& qos,
                       const rclcpp::SubscriptionOptions& opts) {
    cam.enabled = true;
    if (!depth_topic.empty()) {
      cam.depth_sub = create_subscription<Image>(
          depth_topic, qos, [this, &cam](Image::ConstSharedPtr m) { Push(cam.depths, std::move(m)); }, opts);
    }
    if (!depth_info_topic.empty()) {
      cam.depth_info_sub = create_subscription<CameraInfo>(
          depth_info_topic, qos, [this, &cam](CameraInfo::ConstSharedPtr m) { Push(cam.depth_infos, std::move(m)); },
          opts);
    }
    const int rgb_limit = (&cam == &pi_) ? std::max(cfg_.buffer, 64) : 0;
    if (!rgb_topic.empty()) {
      cam.rgb_sub = create_subscription<Image>(
          rgb_topic, qos, [this, &cam, rgb_limit](Image::ConstSharedPtr m) { Push(cam.rgbs, std::move(m), rgb_limit); },
          opts);
    }
    if (!rgb_info_topic.empty()) {
      cam.rgb_info_sub = create_subscription<CameraInfo>(
          rgb_info_topic, qos,
          [this, &cam, rgb_limit](CameraInfo::ConstSharedPtr m) { Push(cam.rgb_infos, std::move(m), rgb_limit); },
          opts);
    }
  }

  template <class T>
  void Push(std::deque<T>& q, T m, int limit = 0) {
    const int max_size = limit > 0 ? limit : cfg_.buffer;
    {
      std::lock_guard lock(mutex_);
      q.push_back(std::move(m));
      while (static_cast<int>(q.size()) > max_size) q.pop_front();
    }
    cv_.notify_all();
  }

  rclcpp::Time Stamp(const builtin_interfaces::msg::Time& t) const {
    return rclcpp::Time(t, get_clock()->get_clock_type());
  }

  CameraInfo::ConstSharedPtr MatchInfo(const std::deque<CameraInfo::ConstSharedPtr>& infos, const Image& img) const {
    const auto t = Stamp(img.header.stamp);
    CameraInfo::ConstSharedPtr best_info;
    double best_dt = cfg_.max_info_skew;
    for (const auto& i : infos) {
      if (i->header.frame_id != img.header.frame_id || i->width != img.width || i->height != img.height) continue;
      const double dt = std::abs((Stamp(i->header.stamp) - t).seconds());
      if (dt <= best_dt) {
        best_dt = dt;
        best_info = i;
      }
    }
    return best_info;
  }

  std::vector<DepthShot> PickDepth(const CameraBuffer& cam, const rclcpp::Time& fresh,
                                   const rclcpp::Time& start, bool need_rgb) const {
    std::vector<DepthShot> out;
    if (!cam.enabled) return out;
    std::optional<rclcpp::Time> last;
    for (const auto& d : cam.depths) {
      if (d->header.frame_id.empty()) continue;
      const auto t = Stamp(d->header.stamp);
      if (t < fresh || (last && t <= *last)) continue;
      DepthShot s;
      s.depth = d;
      s.info = MatchInfo(cam.depth_infos, *d);
      if (!s.info) continue;
      double best = cfg_.max_stamp_skew;
      for (const auto& r : cam.rgbs) {
        if (r->header.frame_id != d->header.frame_id) continue;
        const auto rt = Stamp(r->header.stamp);
        if (rt < start) continue;
        const double dt = std::abs((rt - t).seconds());
        if (dt <= best) {
          best = dt;
          s.rgb = r;
        }
      }
      if (need_rgb && !s.rgb) continue;
      out.push_back(std::move(s));
      last = t;
      if (static_cast<int>(out.size()) >= cfg_.frames) break;
    }
    return out;
  }

  std::vector<RgbShot> PickRgb(const CameraBuffer& cam, const rclcpp::Time& fresh) const {
    std::vector<RgbShot> out;
    if (!cam.enabled) return out;
    std::optional<rclcpp::Time> last;
    for (const auto& r : cam.rgbs) {
      if (r->header.frame_id.empty()) continue;
      const auto t = Stamp(r->header.stamp);
      if (t < fresh || (last && t <= *last)) continue;
      RgbShot s;
      s.rgb = r;
      s.info = MatchInfo(cam.rgb_infos, *r);
      if (!s.info) continue;
      out.push_back(std::move(s));
      last = t;
      if (static_cast<int>(out.size()) >= cfg_.frames) break;
    }
    return out;
  }

  void CollectDepth(const rclcpp::Time& start, std::vector<DepthShot>& d435_shots, std::vector<DepthShot>& pi_shots,
                    std::string& summary, bool need_rgb = false) {
    const auto fresh = start + rclcpp::Duration::from_seconds(std::max(0.0, cfg_.settle));
    const auto hard_deadline =
        Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(cfg_.timeout));
    auto deadline = hard_deadline;
    bool grace_started = false;
    std::unique_lock lock(mutex_);
    while (rclcpp::ok()) {
      d435_shots = PickDepth(d435_, fresh, start, need_rgb);
      pi_shots = PickDepth(pi_, fresh, start, need_rgb);
      const bool d_full = !d435_.enabled || static_cast<int>(d435_shots.size()) >= cfg_.frames;
      const bool p_full = !pi_.enabled || static_cast<int>(pi_shots.size()) >= cfg_.frames;
      const bool any_full = (d435_.enabled && static_cast<int>(d435_shots.size()) >= cfg_.frames) ||
                            (pi_.enabled && static_cast<int>(pi_shots.size()) >= cfg_.frames);
      if (d_full && p_full) break;
      if (any_full && !grace_started) {
        grace_started = true;
        const auto grace =
            Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(cfg_.dual_grace));
        deadline = std::min(hard_deadline, grace);
      }
      if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
        d435_shots = PickDepth(d435_, fresh, start, need_rgb);
        pi_shots = PickDepth(pi_, fresh, start, need_rgb);
        break;
      }
    }
    summary = "d435=" + std::to_string(d435_shots.size()) + " pi=" + std::to_string(pi_shots.size());
  }

  void CollectRgb(const rclcpp::Time& start, std::vector<RgbShot>& d435_shots, std::vector<RgbShot>& pi_shots,
                  std::string& summary, bool pi_only = false) {
    const auto fresh = start + rclcpp::Duration::from_seconds(std::max(0.0, cfg_.settle));
    const auto hard_deadline =
        Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(cfg_.timeout));
    auto deadline = hard_deadline;
    bool grace_started = false;
    const bool use_d435 = d435_.enabled && !pi_only;
    std::unique_lock lock(mutex_);
    while (rclcpp::ok()) {
      d435_shots = use_d435 ? PickRgb(d435_, fresh) : std::vector<RgbShot>{};
      pi_shots = PickRgb(pi_, fresh);
      const bool d_full = !use_d435 || static_cast<int>(d435_shots.size()) >= cfg_.frames;
      const bool p_full = !pi_.enabled || static_cast<int>(pi_shots.size()) >= cfg_.frames;
      const bool any_full = (use_d435 && static_cast<int>(d435_shots.size()) >= cfg_.frames) ||
                            (pi_.enabled && static_cast<int>(pi_shots.size()) >= cfg_.frames);
      if (d_full && p_full) break;
      if (any_full && !grace_started) {
        grace_started = true;
        const auto grace =
            Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(cfg_.dual_grace));
        deadline = std::min(hard_deadline, grace);
      }
      if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
        d435_shots = use_d435 ? PickRgb(d435_, fresh) : std::vector<RgbShot>{};
        pi_shots = PickRgb(pi_, fresh);
        break;
      }
    }
    summary = "d435_rgb=" + std::to_string(d435_shots.size()) + " pi_rgb=" + std::to_string(pi_shots.size());
  }

  bool LookupFrame(const std::string& target, const std_msgs::msg::Header& header, tf2::Transform& out,
                   std::string& why) {
    try {
      const auto t = tf_->lookupTransform(target, header.frame_id, tf2_ros::fromMsg(header.stamp),
                                          tf2::durationFromSec(cfg_.tf_timeout));
      tf2::fromMsg(t.transform, out);
      return true;
    } catch (const tf2::TransformException& e) {
      why = "tf " + target + " <- " + header.frame_id + ": " + e.what();
      return false;
    }
  }

  std::optional<tf2::Transform> LookupBaseFromMap(const builtin_interfaces::msg::Time& stamp) {
    try {
      const auto t = tf_->lookupTransform(cfg_.base_frame, cfg_.map_frame, tf2_ros::fromMsg(stamp),
                                          tf2::durationFromSec(cfg_.tf_timeout));
      tf2::Transform out;
      tf2::fromMsg(t.transform, out);
      return out;
    } catch (const tf2::TransformException&) {
      return std::nullopt;
    }
  }

  bool ResolveRegion(const geometry_msgs::msg::PointStamped& region, tf2::Vector3& out, std::string& why) {
    const auto& p = region.point;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      why = "region point is not finite";
      return false;
    }
    const std::string src = region.header.frame_id.empty() ? cfg_.map_frame : region.header.frame_id;
    if (src == cfg_.map_frame) {
      out = tf2::Vector3(p.x, p.y, p.z);
      return true;
    }
    try {
      const bool zero_stamp = region.header.stamp.sec == 0 && region.header.stamp.nanosec == 0;
      const auto tf_time = zero_stamp ? tf2::TimePointZero : tf2_ros::fromMsg(region.header.stamp);
      const auto t = tf_->lookupTransform(cfg_.map_frame, src, tf_time, tf2::durationFromSec(cfg_.tf_timeout));
      tf2::Transform tr;
      tf2::fromMsg(t.transform, tr);
      out = tr * tf2::Vector3(p.x, p.y, p.z);
      return true;
    } catch (const tf2::TransformException& e) {
      why = "region tf " + cfg_.map_frame + " <- " + src + ": " + e.what();
      return false;
    }
  }

  template <class ShotT>
  bool PopulateAndCheckTf(std::vector<ShotT>& shots, const std::string& cam_name, std::string& why) {
    if (static_cast<int>(shots.size()) < cfg_.min_frames) {
      why = cam_name + ": " + std::to_string(shots.size()) + "/" + std::to_string(cfg_.min_frames) + " fresh frames";
      return false;
    }
    const bool check_still = !cfg_.still_frame.empty() && cfg_.still_frame != cfg_.map_frame;
    std::vector<tf2::Transform> map_tfs;
    std::vector<tf2::Transform> still_tfs;
    for (auto& s : shots) {
      const auto& hdr = [&]() -> const std_msgs::msg::Header& {
        if constexpr (std::is_same_v<ShotT, DepthShot>) {
          return s.depth->header;
        } else {
          return s.rgb->header;
        }
      }();
      if (!LookupFrame(cfg_.map_frame, hdr, s.tf_map, why)) return false;
      map_tfs.push_back(s.tf_map);
      if (check_still) {
        if (!LookupFrame(cfg_.still_frame, hdr, s.tf_still, why)) return false;
        still_tfs.push_back(s.tf_still);
      }
    }
    if (!StillTransforms(map_tfs, cfg_, cfg_.map_frame, why)) return false;
    if (check_still && !StillTransforms(still_tfs, cfg_, cfg_.still_frame, why)) return false;
    return true;
  }

  bool ExtractPoints(const std::vector<DepthShot>& shots, const tf2::Vector3& center, double outer_radius,
                     double z_min, double z_max, std::vector<Pt>& out, std::string& why, bool mask_gripper = false) {
    out.clear();
    const auto base_from_map = LookupBaseFromMap(shots.back().depth->header.stamp);
    for (const auto& s : shots) {
      tf2::Transform left_from_map;
      tf2::Transform right_from_map;
      if (mask_gripper) {
        auto header = s.depth->header;
        header.frame_id = cfg_.map_frame;
        if (!LookupFrame("gripper_left_link", header, left_from_map, why) ||
            !LookupFrame("gripper_right_link", header, right_from_map, why)) return false;
      }
      const auto& d = *s.depth;
      if (d.encoding != "16UC1" && d.encoding != "mono16") {
        why = "depth encoding " + d.encoding + " is not 16UC1";
        return false;
      }
      if (d.width < 2 || d.height < 2 || d.step < d.width * 2 ||
          d.data.size() < static_cast<size_t>(d.step) * d.height) {
        why = "malformed depth image";
        return false;
      }
      const auto lens = MakeLens(*s.info, why);
      if (!lens) return false;
      const Image* rgb = nullptr;
      int channels = 0;
      std::array<int, 3> order{0, 1, 2};
      if (s.rgb) {
        const auto& e = s.rgb->encoding;
        if (e == "rgb8" || e == "bgr8") channels = 3;
        if (e == "rgba8" || e == "bgra8") channels = 4;
        if (e == "bgr8" || e == "bgra8") order = {2, 1, 0};
        if (channels > 0 && s.rgb->width > 0 && s.rgb->height > 0 &&
            s.rgb->step >= s.rgb->width * static_cast<uint32_t>(channels) &&
            s.rgb->data.size() >= static_cast<size_t>(s.rgb->step) * s.rgb->height) {
          rgb = s.rgb.get();
        }
      }
      const bool big = d.is_bigendian != 0;
      auto depth_m = [&](uint32_t u, uint32_t v) {
        const uint8_t* p = &d.data[static_cast<size_t>(v) * d.step + static_cast<size_t>(u) * 2];
        const uint16_t raw = big ? static_cast<uint16_t>((p[0] << 8) | p[1]) : static_cast<uint16_t>(p[0] | (p[1] << 8));
        return raw * 0.001;
      };
      const auto step = static_cast<uint32_t>(cfg_.stride);
      for (uint32_t v = 0; v + 1 < d.height; v += step) {
        for (uint32_t u = 0; u + 1 < d.width; u += step) {
          const double z = depth_m(u, v);
          if (z < cfg_.min_depth || z > cfg_.max_depth) continue;
          const double zr = depth_m(u + 1, v);
          const double zd = depth_m(u, v + 1);
          if (zr <= 0.0 || zd <= 0.0 || std::abs(zr - z) > cfg_.edge_jump || std::abs(zd - z) > cfg_.edge_jump) {
            continue;
          }
          double x = 0.0;
          double y = 0.0;
          lens->Ray(u, v, x, y);
          const tf2::Vector3 p = s.tf_map * tf2::Vector3(x * z, y * z, z);
          const double rho = std::hypot(p.x() - center.x(), p.y() - center.y());
          if (rho > outer_radius || p.z() < z_min || p.z() > z_max) continue;
          if (base_from_map && InRobotBody((*base_from_map) * p)) continue;
          if (mask_gripper && (InGripperFinger(left_from_map * p, 1.0) ||
                               InGripperFinger(right_from_map * p, -1.0))) continue;
          Pt pt{p.x(), p.y(), p.z(), {}, false, {int(u / step), int(v / step)}};
          if (rgb) {
            const auto ur = static_cast<uint32_t>(static_cast<uint64_t>(u) * rgb->width / d.width);
            const auto vr = static_cast<uint32_t>(static_cast<uint64_t>(v) * rgb->height / d.height);
            const uint8_t* c = &rgb->data[static_cast<size_t>(vr) * rgb->step + static_cast<size_t>(ur) * channels];
            pt.rgb = {static_cast<double>(c[order[0]]), static_cast<double>(c[order[1]]),
                      static_cast<double>(c[order[2]])};
            pt.color = true;
          }
          out.push_back(pt);
        }
      }
    }
    return true;
  }

  bool ClassifyCluster(const std::vector<Pt>& cluster, double support_z, const tf2::Vector3& region, bool allow_lying,
                       bool inside_mode, std::string& kind, geometry_msgs::msg::Pose& pose, double& rms,
                       std::string& why) const {
    const ClusterStats st = ComputeStats(cluster, region.x(), region.y(), support_z);
    if (st.h97 < 0.025 || st.h97 > 0.255) {
      why = "cluster height " + std::to_string(st.h97) + " m outside supported object range";
      return false;
    }
    if (st.len_major < 0.018 || st.len_major > 0.245) {
      why = "cluster major span " + std::to_string(st.len_major) + " m outside supported object range";
      return false;
    }
    if (inside_mode && st.min_rho > 0.056 && st.len_minor < 0.016 && st.h97 > 0.125) {
      why = "cluster looks like bin wall edge";
      return false;
    }

    double cx = st.cx;
    double cy = st.cy;
    double yaw = 0.0;
    rms = 0.0;
    tf2::Quaternion q;

    const bool upright_pet = st.h97 >= 0.158 && st.h97 <= 0.245 && st.len_major <= 0.115;
    const bool upright_can = st.h97 >= 0.108 && st.h97 < 0.158 && st.len_major <= 0.095;
    const bool upright_paper = st.h97 >= 0.048 && st.h97 < 0.108 && st.len_major <= 0.100 && st.aspect < 1.65;
    const bool side_can_geom =
        st.h97 >= 0.030 && st.h97 <= 0.082 && st.len_major >= 0.095 && st.len_major <= 0.160 && st.aspect >= 1.55;
    const bool side_pet_geom =
        allow_lying && st.h97 >= 0.035 && st.h97 <= 0.095 &&
        (st.len_major >= 0.145 || (st.len_major >= 0.115 && st.blue_points >= 4));
    const bool side_paper_geom =
        allow_lying && st.h97 >= 0.026 && st.h97 <= 0.062 && st.len_major <= 0.100 && st.aspect < 1.80;

    if (upright_pet) {
      std::vector<Pt> body;
      body.reserve(cluster.size());
      for (const auto& p : cluster) {
        if (p.z - support_z <= 0.155) body.push_back(p);
      }
      FitUprightCircle(body.size() >= 15 ? body : cluster, kPetRadius, cx, cy, rms);
      if (rms > 0.014) {
        why = "upright pet fit residual too high";
        return false;
      }
      kind = "pet";
      pose.position.x = cx;
      pose.position.y = cy;
      pose.position.z = support_z;
      q.setRPY(0.0, 0.0, 0.0);
      pose.orientation = tf2::toMsg(q);
      return true;
    }

    if (upright_can) {
      FitUprightCircle(cluster, kCanRadius, cx, cy, rms);
      if (rms > 0.012) {
        why = "upright can fit residual too high";
        return false;
      }
      kind = "can";
      pose.position.x = cx;
      pose.position.y = cy;
      pose.position.z = support_z;
      q.setRPY(0.0, 0.0, 0.0);
      pose.orientation = tf2::toMsg(q);
      return true;
    }

    const double ac = std::cos(st.phi);
    const double as = std::sin(st.phi);
    std::vector<double> us;
    std::vector<double> vs;
    us.reserve(cluster.size());
    vs.reserve(cluster.size());
    for (const auto& p : cluster) {
      us.push_back(ac * (p.x - st.cx) + as * (p.y - st.cy));
      vs.push_back(-as * (p.x - st.cx) + ac * (p.y - st.cy));
    }
    const double u_lo = Quantile(us, 0.02);
    const double u_hi = Quantile(us, 0.98);
    char msg[200];

    if (side_pet_geom && !(side_can_geom && st.blue_points < 3 && st.len_major <= 0.148)) {
      if (u_hi - u_lo < 0.175 || u_hi - u_lo > 0.235) {
        std::snprintf(msg, sizeof(msg), "lying pet axial span %.1f mm: both ends not measured", (u_hi - u_lo) * 1e3);
        why = msg;
        return false;
      }
      const double cz = support_z + kPetRadius;
      const double tau = 0.008;
      double best_cost = kInf;
      double lateral = 0.0;
      for (int k = -30; k <= 30; ++k) {
        const double o = 0.001 * k;
        double cost = 0.0;
        for (size_t i = 0; i < cluster.size(); ++i) {
          const double d = std::hypot(vs[i] - o, cluster[i].z - cz) - kPetRadius;
          cost += std::min(d * d, tau * tau);
        }
        if (cost < best_cost) {
          best_cost = cost;
          lateral = o;
        }
      }
      std::vector<double> lo_h;
      std::vector<double> hi_h;
      double sse = 0.0;
      int inliers = 0;
      double blue_u = 0.0;
      int blue_n = 0;
      for (size_t i = 0; i < cluster.size(); ++i) {
        const auto& p = cluster[i];
        if (us[i] < u_lo + 0.045) lo_h.push_back(p.z - support_z);
        if (us[i] > u_hi - 0.045) hi_h.push_back(p.z - support_z);
        const double d = std::hypot(vs[i] - lateral, p.z - cz) - kPetRadius;
        if (std::abs(d) <= tau) {
          sse += d * d;
          ++inliers;
        }
        if (p.color && p.rgb[2] > p.rgb[0] + 35.0 && p.rgb[2] > p.rgb[1] + 15.0 && p.rgb[2] > 80.0) {
          blue_u += us[i];
          ++blue_n;
        }
      }
      if (inliers < static_cast<int>(cluster.size()) / 2 || lo_h.size() < 5 || hi_h.size() < 5) {
        why = "lying pet body fit failed";
        return false;
      }
      const double h_lo = Quantile(lo_h, 0.9);
      const double h_hi = Quantile(hi_h, 0.9);
      const double mid = 0.5 * (u_lo + u_hi);
      int neck_dir = 0;
      if (h_lo - h_hi >= 0.008) neck_dir = 1;
      if (h_hi - h_lo >= 0.008) neck_dir = -1;
      const double blue_mean = blue_n > 0 ? blue_u / blue_n : mid;
      if (neck_dir == 0 && blue_n >= 3 && std::abs(blue_mean - mid) > 0.04) neck_dir = blue_mean > mid ? 1 : -1;
      if (neck_dir == 0) {
        std::snprintf(msg, sizeof(msg), "lying pet bottom/neck ambiguous: end heights %.1f/%.1f mm", h_lo * 1e3,
                      h_hi * 1e3);
        why = msg;
        return false;
      }
      const double bottom_u = neck_dir > 0 ? u_lo : u_hi;
      kind = "pet";
      pose.position.x = st.cx + ac * bottom_u - as * lateral;
      pose.position.y = st.cy + as * bottom_u + ac * lateral;
      pose.position.z = cz;
      q.setRPY(0.0, kPi / 2.0, neck_dir > 0 ? st.phi : st.phi + kPi);
      pose.orientation = tf2::toMsg(q);
      rms = std::sqrt(sse / inliers);
      return true;
    }

    if (side_can_geom) {
      double phi = st.phi;
      double ratio = 0.0;
      if (FitHorizontalCan(cluster, support_z, cx, cy, phi, rms, ratio)) {
        kind = "can";
        const double ux = std::cos(phi);
        const double uy = std::sin(phi);
        pose.position.x = cx - 0.5 * kCanHeight * ux;
        pose.position.y = cy - 0.5 * kCanHeight * uy;
        pose.position.z = support_z + kCanRadius;
        q.setRPY(0.0, kPi / 2.0, phi);
        pose.orientation = tf2::toMsg(q);
        return true;
      }
      if (!upright_paper) {
        why = "elongated low cluster failed horizontal can fit";
        return false;
      }
    }

    if (upright_paper) {
      double cx_s = cx;
      double cy_s = cy;
      double yaw_s = 0.0;
      double rms_s = kInf;
      double cx_l = cx;
      double cy_l = cy;
      double yaw_l = 0.0;
      double rms_l = kInf;
      FitUprightSquare(cluster, kPaperHalfSmall, cx_s, cy_s, yaw_s, rms_s);
      FitUprightSquare(cluster, kPaperHalfLarge, cx_l, cy_l, yaw_l, rms_l);
      const bool use_large = st.h97 > 0.080 || (rms_l + 0.001 < rms_s);
      cx = use_large ? cx_l : cx_s;
      cy = use_large ? cy_l : cy_s;
      yaw = use_large ? yaw_l : yaw_s;
      rms = use_large ? rms_l : rms_s;
      if (rms > 0.012) {
        why = "paper carton fit residual too high";
        return false;
      }
      kind = "paper";
      pose.position.x = cx;
      pose.position.y = cy;
      pose.position.z = support_z;
      q.setRPY(0.0, 0.0, yaw);
      pose.orientation = tf2::toMsg(q);
      return true;
    }

    if (side_paper_geom) {
      constexpr double kSide = 2.0 * kPaperHalfSmall;
      constexpr double kLength = 0.095 * 40.0 / 55.0;
      const double v_lo = Quantile(vs, 0.02);
      const double v_hi = Quantile(vs, 0.98);
      const double length = u_hi - u_lo;
      const double width = v_hi - v_lo;
      if (std::abs(length - kLength) > 0.018 || width > kSide + 0.018 || std::abs(st.h97 - kSide) > 0.012) {
        std::snprintf(msg, sizeof(msg), "low cluster %.1f x %.1f x %.1f mm does not match a lying carton",
                      length * 1e3, width * 1e3, st.h97 * 1e3);
        why = msg;
        return false;
      }
      const double mu = 0.5 * (u_lo + u_hi) - 0.5 * kLength;
      const double mv = 0.5 * (v_lo + v_hi);
      kind = "paper";
      pose.position.x = st.cx + ac * mu - as * mv;
      pose.position.y = st.cy + as * mu + ac * mv;
      pose.position.z = support_z + 0.5 * kSide;
      q.setRPY(0.0, kPi / 2.0, st.phi);
      pose.orientation = tf2::toMsg(q);
      rms = std::abs(st.h97 - kSide);
      return true;
    }

    char buf[160];
    std::snprintf(buf, sizeof(buf), "ambiguous cluster dims h=%.1f mm major=%.1f mm minor=%.1f mm",
                  st.h97 * 1000.0, st.len_major * 1000.0, st.len_minor * 1000.0);
    why = buf;
    return false;
  }

  DetectionResult InspectFloorCamera(const std::string& cam_name, const std::vector<DepthShot>& shots,
                                     const tf2::Vector3& region) {
    DetectionResult res;
    res.camera_name = cam_name;
    res.stamp = Stamp(shots.back().depth->header.stamp);
    const double outer = cfg_.floor_search_radius + cfg_.floor_ring_width;
    std::vector<Pt> all_pts;
    std::string why;
    if (!ExtractPoints(shots, region, outer, region.z() - 0.10, region.z() + 0.30, all_pts, why, true)) {
      res.message = cam_name + ": " + why;
      return res;
    }
    std::vector<Pt> ring;
    std::vector<Pt> roi;
    for (const auto& p : all_pts) {
      const double rho = std::hypot(p.x - region.x(), p.y - region.y());
      if (rho >= cfg_.floor_search_radius) {
        ring.push_back(p);
      } else {
        roi.push_back(p);
      }
    }
    Support floor = EstimateFloor(ring, region.z(), 0.08, 30, cfg_.floor_max_spread, true);
    if (!floor.ok) {
      floor = EstimateFloor(all_pts, region.z(), 0.08, 30, cfg_.floor_max_spread, true);
    }
    const double floor_z = floor.ok ? floor.z : region.z();
    std::vector<Pt> obj_pts;
    for (const auto& p : all_pts) {
      const double rho = std::hypot(p.x - region.x(), p.y - region.y());
      if (rho > cfg_.floor_search_radius + 0.02) continue;
      const double t = p.z - floor_z;
      if (t < cfg_.floor_clearance || t > 0.27) continue;
      if (floor.rgb && p.color && t < cfg_.rgb_floor_band &&
          ColorDistance(p.rgb, *floor.rgb) < cfg_.rgb_floor_distance) {
        continue;
      }
      obj_pts.push_back(p);
    }
    const auto clusters = ClusterXY(obj_pts, 0.018);
    int best_idx = -1;
    double best_score = -1.0;
    for (size_t i = 0; i < clusters.size(); ++i) {
      if (static_cast<int>(clusters[i].size()) < cfg_.min_cluster_points) continue;
      double mx = 0.0;
      double my = 0.0;
      bool has_in = false;
      for (const auto& p : clusters[i]) {
        mx += p.x;
        my += p.y;
        if (std::hypot(p.x - region.x(), p.y - region.y()) <= cfg_.floor_search_radius) has_in = true;
      }
      mx /= static_cast<double>(clusters[i].size());
      my /= static_cast<double>(clusters[i].size());
      const double dist = std::hypot(mx - region.x(), my - region.y());
      if (!has_in || dist > cfg_.floor_search_radius + 0.01) continue;
      const double score = static_cast<double>(clusters[i].size()) - 200.0 * dist;
      if (score > best_score) {
        best_score = score;
        best_idx = static_cast<int>(i);
      }
    }
    if (best_idx < 0) {
      res.message = cam_name + ": no object cluster in " + std::to_string(static_cast<int>(cfg_.floor_search_radius * 1000)) +
                    " mm zone (" + std::to_string(obj_pts.size()) + " above-floor pts, " +
                    std::to_string(roi.size()) + " roi pts)";
      return res;
    }
    const auto& cluster = clusters[static_cast<size_t>(best_idx)];
    res.points = static_cast<int>(cluster.size());
    if (!ClassifyCluster(cluster, floor_z, region, true, false, res.kind, res.pose, res.residual, why)) {
      res.message = cam_name + ": " + why;
      return res;
    }
    res.success = true;
    char buf[220];
    std::snprintf(buf, sizeof(buf), "%s: floor %s at (%.3f, %.3f, %.3f), %d pts, rms %.1f mm, floor_z %.3f (%s)",
                  cam_name.c_str(), res.kind.c_str(), res.pose.position.x, res.pose.position.y, res.pose.position.z,
                  res.points, res.residual * 1000.0, floor_z, floor.ok ? "plane" : "region");
    res.message = buf;
    return res;
  }

  bool BottleProfile(const std::vector<cv::Vec3d>& pts, cv::Vec3d eye, const tf2::Vector3& bin,
                     double floor, geometry_msgs::msg::Pose& pose) const {
    if (pts.size() < 80) return false;
    const cv::Mat data = cv::Mat(pts).reshape(1, static_cast<int>(pts.size()));
    const cv::PCA pca(data, cv::Mat(), cv::PCA::DATA_AS_ROW);
    const cv::Vec3d center(pca.mean.ptr<double>());
    cv::Vec3d axis(pca.eigenvectors.ptr<double>(0));
    if (axis[2] < 0) axis = -axis;
    cv::Vec3d side = axis.cross(eye - center);
    if (cv::norm(side) < 0.01 || std::hypot(center[0] - bin.x(), center[1] - bin.y()) > 0.078) return false;
    side /= cv::norm(side);
    std::vector<double> along, heights;
    for (const auto& pt : pts) {
      along.push_back((pt - center).dot(axis));
      heights.push_back(pt[2] - floor);
    }
    const double low = Quantile(along, 0.01), high = Quantile(along, 0.99), length = high - low;
    RCLCPP_DEBUG(get_logger(), "bin component n=%zu length=%.3f height=%.3f", pts.size(), length, Quantile(heights, 0.01));
    if (length < 0.178 || length > 0.224 || Quantile(heights, 0.01) > 0.032) return false;
    for (int direction : {1, -1}) {
      std::array<std::vector<double>, 4> widths;
      for (size_t i = 0; i < pts.size(); ++i) {
        const double t = (direction == 1 ? along[i] - low : high - along[i]) / length;
        int band = -1;
        if (t >= 0.12 && t < 0.35) band = 0;
        if (t >= 0.35 && t < 0.65) band = 1;
        if (t >= 0.88 && t <= 1.0) band = 2;
        if (t >= 0.0 && t <= 0.12) band = 3;
        if (band >= 0) widths[band].push_back((pts[i] - center).dot(side));
      }
      std::array<double, 4> span{};
      for (size_t i = 0; i < span.size(); ++i) {
        if (widths[i].size() >= 12) span[i] = Quantile(widths[i], 0.99) - Quantile(widths[i], 0.01);
      }
      RCLCPP_DEBUG(get_logger(), "PET widths %.3f %.3f %.3f %.3f", span[0], span[1], span[2], span[3]);
      if (span[0] < 0.048 || span[0] > 0.073 || span[1] < 0.048 || span[1] > 0.073 ||
          span[2] < 0.016 || span[2] > 0.037 || span[3] < 0.045 || span[3] > 0.076) continue;
      const auto neck = center + axis * (direction == 1 ? high : low);
      const auto foot = center + axis * (direction == 1 ? low : high);
      if (std::hypot(neck[0] - bin.x(), neck[1] - bin.y()) > 0.108 ||
          std::hypot(foot[0] - bin.x(), foot[1] - bin.y()) > 0.115) continue;
      pose.position.x = foot[0];
      pose.position.y = foot[1];
      pose.position.z = foot[2];
      const tf2::Vector3 up(axis[0] * direction, axis[1] * direction, axis[2] * direction);
      pose.orientation = tf2::toMsg(tf2::shortestArcQuat(tf2::Vector3(0, 0, 1), up));
      return true;
    }
    return false;
  }

  bool BottleInBin(const DepthShot& shot, const tf2::Vector3& bin, geometry_msgs::msg::Pose& pose) {
    std::vector<Pt> cloud;
    std::string why;
    if (!ExtractPoints({shot}, bin, 0.14, -0.008, 0.235, cloud, why)) return false;
    std::vector<Pt> support;
    for (const auto& p : cloud) {
      if (std::hypot(p.x - bin.x(), p.y - bin.y()) < cfg_.inside_roi_radius) support.push_back(p);
    }
    const auto floor = EstimateFloor(support, 0.003, 0.004, 24, 0.004, false);
    if (!floor.ok) {
      RCLCPP_DEBUG(get_logger(), "%s: bin support %d samples", shot.depth->header.frame_id.c_str(), floor.count);
      return false;
    }
    const int step = cfg_.stride;
    cv::Mat mask = cv::Mat::zeros((shot.depth->height + step - 1) / step, (shot.depth->width + step - 1) / step, CV_8U);
    cv::Mat depth = cv::Mat::zeros(mask.size(), CV_32F);
    const auto camera = shot.tf_map.inverse();
    for (const auto& p : cloud) {
      depth.at<float>(p.pixel) = (camera * tf2::Vector3(p.x, p.y, p.z)).z();
      if (p.color && p.z > floor.z + 0.008 && p.rgb[0] > 60 && p.rgb[2] > p.rgb[0] + 4 &&
          p.rgb[1] >= p.rgb[0] - 4) mask.at<uint8_t>(p.pixel) = 255;
    }
    cv::Mat near, far;
    const auto cross = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
    cv::erode(depth, near, cross);
    cv::dilate(depth, far, cross);
    mask.setTo(0, (depth - near > 0.015) | (far - depth > 0.015));
    cv::Mat labels;
    const int n = cv::connectedComponents(mask, labels, 8);
    std::vector<std::vector<cv::Vec3d>> parts(n);
    for (const auto& p : cloud) {
      const int label = labels.at<int>(p.pixel);
      if (label) parts[label].emplace_back(p.x, p.y, p.z);
    }
    RCLCPP_DEBUG(get_logger(), "bin cloud n=%zu mask=%d labels=%d floor=%.3f", cloud.size(), cv::countNonZero(mask), n, floor.z);
    const auto eye = shot.tf_map.getOrigin();
    for (const auto& part : parts) {
      if (BottleProfile(part, {eye.x(), eye.y(), eye.z()}, bin, floor.z, pose)) return true;
    }
    return false;
  }

  DetectionResult InspectInsideCamera(const std::string& cam_name, const std::vector<DepthShot>& shots,
                                      const tf2::Vector3& region, const std::string& expected_kind) {
    DetectionResult res;
    res.camera_name = cam_name;
    res.stamp = Stamp(shots.back().depth->header.stamp);
    std::vector<Pt> roi_pts;
    std::string why;
    std::optional<geometry_msgs::msg::Pose> previous;
    for (const auto& shot : shots) {
      geometry_msgs::msg::Pose fit;
      if (!shot.rgb || !BottleInBin(shot, region, fit)) continue;
      if (previous && std::hypot(previous->position.x - fit.position.x, previous->position.y - fit.position.y) < 0.015 &&
          std::abs(previous->position.z - fit.position.z) < 0.012) {
        res.bottle_profile = true;
        res.kind = "pet";
        res.pose = fit;
        res.success = expected_kind.empty() || expected_kind == res.kind;
        res.message = cam_name + ": measured PET body, narrow neck and base inside bin in two depth frames";
        return res;
      }
      previous = fit;
    }
    if (!ExtractPoints(shots, region, cfg_.inside_roi_radius, -0.015, 0.28, roi_pts, why)) {
      res.message = cam_name + ": " + why;
      return res;
    }
    if (roi_pts.empty()) {
      res.message = cam_name + ": no points in bin interior ROI";
      return res;
    }
    Support bin_floor = EstimateFloor(roi_pts, 0.003, 0.009, 18, 0.004, true);
    const double floor_z = bin_floor.ok ? bin_floor.z : 0.003;
    std::vector<Pt> obj_pts;
    for (const auto& p : roi_pts) {
      const double t = p.z - floor_z;
      if (t < cfg_.inside_clearance || t > 0.26) continue;
      if (bin_floor.rgb && p.color && t < cfg_.rgb_floor_band &&
          ColorDistance(p.rgb, *bin_floor.rgb) < cfg_.rgb_floor_distance) {
        continue;
      }
      obj_pts.push_back(p);
    }
    const auto clusters = ClusterXY(obj_pts, 0.016);
    int best_idx = -1;
    size_t best_size = 0;
    for (size_t i = 0; i < clusters.size(); ++i) {
      if (static_cast<int>(clusters[i].size()) < cfg_.inside_min_points) continue;
      if (clusters[i].size() > best_size) {
        best_size = clusters[i].size();
        best_idx = static_cast<int>(i);
      }
    }
    if (best_idx < 0) {
      res.message = cam_name + ": bin interior empty (" + std::to_string(obj_pts.size()) + " interior pts, " +
                    std::to_string(roi_pts.size()) + " total ROI pts)";
      return res;
    }
    const auto& cluster = clusters[static_cast<size_t>(best_idx)];
    res.points = static_cast<int>(cluster.size());
    if (!ClassifyCluster(cluster, floor_z, region, true, true, res.kind, res.pose, res.residual, why)) {
      res.message = cam_name + ": " + why;
      return res;
    }
    if (!expected_kind.empty() && res.kind != expected_kind) {
      res.message = cam_name + ": observed " + res.kind + " inside bin, expected " + expected_kind;
      return res;
    }
    res.success = true;
    char buf[220];
    std::snprintf(buf, sizeof(buf), "%s: inside %s at (%.3f, %.3f, %.3f), %d pts, rms %.1f mm",
                  cam_name.c_str(), res.kind.c_str(), res.pose.position.x, res.pose.position.y, res.pose.position.z,
                  res.points, res.residual * 1000.0);
    res.message = buf;
    return res;
  }

  std::vector<TagDetection> DetectAprilTagsInShot(const std::string& cam_name, const RgbShot& shot, int wanted_id,
                                                  const tf2::Vector3& region, std::vector<int>& seen_ids,
                                                  std::string& why, const cv::Point2f* pixel = nullptr) {
    why.clear();
    std::vector<TagDetection> out;
    if (pixel != nullptr && (!std::isfinite(pixel->x) || !std::isfinite(pixel->y))) {
      why = "pixel is not finite";
      return out;
    }
    cv::Mat gray;
    if (!ImageToGray(*shot.rgb, gray, why)) return out;
    if (pixel != nullptr &&
        (pixel->x < 0.0f || pixel->y < 0.0f || pixel->x >= static_cast<float>(gray.cols) ||
         pixel->y >= static_cast<float>(gray.rows))) {
      why = "pixel out of image bounds";
      return out;
    }
    const auto lens = MakeLens(*shot.info, why);
    if (!lens) return out;

    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
#if ASTRA_HAS_ARUCO_DETECTOR
    const cv::aruco::Dictionary dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::aruco::DetectorParameters params;
    params.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    params.minMarkerPerimeterRate = 0.02;
    cv::aruco::ArucoDetector detector(dict, params);
    detector.detectMarkers(gray, corners, ids);
#else
    const cv::Ptr<cv::aruco::Dictionary> dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
    cv::Ptr<cv::aruco::DetectorParameters> params = cv::aruco::DetectorParameters::create();
    params->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    params->minMarkerPerimeterRate = 0.02;
    cv::aruco::detectMarkers(gray, dict, corners, ids, params);
#endif
    if (ids.empty()) return out;

    cv::Mat k_mat = (cv::Mat_<double>(3, 3) << lens->fx, 0.0, lens->cx, 0.0, lens->fy, lens->cy, 0.0, 0.0, 1.0);
    cv::Mat dist_mat = cv::Mat::zeros(lens->distorted ? static_cast<int>(lens->k_count) : 5, 1, CV_64F);
    if (lens->distorted) {
      for (size_t i = 0; i < lens->k_count; ++i) dist_mat.at<double>(static_cast<int>(i), 0) = lens->k[i];
    }
    const float h = static_cast<float>(kTagBlackSide * 0.5);
    const std::vector<cv::Point3f> obj_pts{{-h, h, 0.0f}, {h, h, 0.0f}, {h, -h, 0.0f}, {-h, -h, 0.0f}};

    for (size_t i = 0; i < ids.size(); ++i) {
      seen_ids.push_back(ids[i]);
      if (wanted_id >= 0 && ids[i] != wanted_id) continue;
      if (corners[i].size() != 4) continue;
      if (pixel != nullptr && cv::pointPolygonTest(corners[i], *pixel, false) < 0.0) continue;
      const double perim = cv::arcLength(corners[i], true);
      if (perim < cfg_.min_tag_perimeter_px) continue;

      cv::Mat rvec;
      cv::Mat tvec;
      if (!cv::solvePnP(obj_pts, corners[i], k_mat, dist_mat, rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE)) continue;
      const double tx = tvec.at<double>(0);
      const double ty = tvec.at<double>(1);
      const double tz = tvec.at<double>(2);
      if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz) || tz < 0.05 || tz > 3.0) continue;

      std::vector<cv::Point2f> proj;
      cv::projectPoints(obj_pts, rvec, tvec, k_mat, dist_mat, proj);
      double err2 = 0.0;
      for (size_t c = 0; c < 4; ++c) {
        const double dx = proj[c].x - corners[i][c].x;
        const double dy = proj[c].y - corners[i][c].y;
        err2 += dx * dx + dy * dy;
      }
      const double reproj = std::sqrt(err2 / 4.0);
      if (!std::isfinite(reproj) || reproj > cfg_.max_tag_reproj_px) continue;

      cv::Mat rmat;
      cv::Rodrigues(rvec, rmat);
      tf2::Matrix3x3 basis(rmat.at<double>(0, 0), rmat.at<double>(0, 1), rmat.at<double>(0, 2), rmat.at<double>(1, 0),
                           rmat.at<double>(1, 1), rmat.at<double>(1, 2), rmat.at<double>(2, 0), rmat.at<double>(2, 1),
                           rmat.at<double>(2, 2));
      const tf2::Transform tag_cam(basis, tf2::Vector3(tvec.at<double>(0), tvec.at<double>(1), tz));
      const tf2::Transform tag_map = shot.tf_map * tag_cam;
      const tf2::Vector3 pos = tag_map.getOrigin();
      const tf2::Quaternion q = tag_map.getRotation();
      if (!std::isfinite(pos.x()) || !std::isfinite(pos.y()) || !std::isfinite(pos.z()) || !std::isfinite(q.x()) ||
          !std::isfinite(q.y()) || !std::isfinite(q.z()) || !std::isfinite(q.w())) {
        continue;
      }
      if (pos.z() < -0.02 || pos.z() > 0.35) continue;
      double dist = 0.0;
      if (pixel == nullptr) {
        dist = std::hypot(pos.x() - region.x(), pos.y() - region.y());
        if (!std::isfinite(dist) || dist > cfg_.bin_region_radius) continue;
      }

      out.push_back({ids[i], tag_map, reproj, dist, Stamp(shot.rgb->header.stamp), cam_name});
    }
    return out;
  }

  bool FitBottle(const std::vector<std::vector<DepthShot>>& views, const tf2::Vector3& region, Inspect::Response& res) {
    std::vector<Pt> cloud, part;
    std::string why;
    for (const auto& view : views) {
      if (ExtractPoints(view, region, 0.17, -0.04, 0.24, part, why)) {
        cloud.insert(cloud.end(), part.begin(), part.end());
      }
    }
    const auto floor = EstimateFloor(cloud, region.z(), 0.015, 40, 0.004, false);
    if (!floor.ok) return false;
    std::vector<double> xs, ys;
    for (const auto& p : cloud) {
      const auto& c = p.rgb;
      if (!p.color || p.z - floor.z < 0.183 || p.z - floor.z > 0.214 ||
          std::hypot(p.x - region.x(), p.y - region.y()) > 0.057) continue;
      if (c[2] > c[0] + 28 && c[2] > c[1] + 12 && c[2] > 70) {
        xs.push_back(p.x);
        ys.push_back(p.y);
      }
    }
    if (xs.size() < 12) return false;
    const double nx = Median(std::move(xs)), ny = Median(std::move(ys));
    std::vector<Pt> body;
    for (const auto& p : cloud) {
      const double h = p.z - floor.z;
      if (h > 0.025 && h < 0.135 && std::hypot(p.x - nx, p.y - ny) < 0.053) body.push_back(p);
    }
    if (body.size() < 40) return false;
    double x = nx, y = ny, rms = kInf;
    FitUprightCircle(body, kPetRadius, x, y, rms);
    if (rms > 0.004 || std::hypot(x - nx, y - ny) > 0.019 ||
        std::hypot(x - region.x(), y - region.y()) > 0.044) return false;
    int hits = 0;
    double low = kInf, high = -kInf;
    for (const auto& p : body) {
      if (std::abs(CircleSdf(p, x, y, kPetRadius)) > 0.004) continue;
      ++hits;
      low = std::min(low, p.z);
      high = std::max(high, p.z);
    }
    if (hits < 0.65 * body.size() || high - low < 0.045) return false;
    res.pose.pose.position.x = x;
    res.pose.pose.position.y = y;
    res.pose.pose.position.z = floor.z;
    res.pose.header.stamp = now();
    res.kind = "pet";
    res.message = "observed upright PET body and raised blue cap above measured floor";
    return true;
  }

  bool FitCartonTop(const std::vector<std::vector<DepthShot>>& views, const tf2::Vector3& region,
                    Inspect::Response& res) {
    if (views.size() != 2) return false;
    constexpr double side = 2.0 * kPaperHalfSmall;
    constexpr double height = side * 95.0 / 55.0;
    std::vector<cv::Point2f> roof;
    std::vector<cv::Point2f> walls;
    std::vector<double> floors;
    for (const auto& view : views) {
      std::vector<Pt> cloud;
      std::string why;
      if (!ExtractPoints({view.back()}, region, 0.20, region.z() - 0.08, region.z() + 0.11, cloud, why)) return false;
      std::vector<Pt> ring;
      for (const Pt& p : cloud) {
        if (std::hypot(p.x - region.x(), p.y - region.y()) > 0.07) ring.push_back(p);
      }
      const Support floor = EstimateFloor(ring, region.z(), 0.04, 30, cfg_.floor_max_spread, true);
      if (floor.ok) floors.push_back(floor.z);
      const double z = floor.ok ? floor.z : region.z();
      const size_t count = roof.size();
      for (const Pt& p : cloud) {
        if (std::hypot(p.x - region.x(), p.y - region.y()) > 0.060) continue;
        const double h = p.z - z;
        if (std::abs(h - height) <= 0.0025) roof.emplace_back(p.x, p.y);
        if (h > 0.012 && h < height - 0.009) walls.emplace_back(p.x, p.y);
      }
      if (roof.size() - count < 12) return false;
    }
    if (floors.empty() || std::abs(floors.front() - floors.back()) > 0.004 || walls.size() < 10) return false;
    const auto rect = cv::minAreaRect(roof);
    if (std::abs(rect.size.width - side) > 0.004 || std::abs(rect.size.height - side) > 0.004) return false;
    std::vector<cv::Point2f> hull;
    cv::convexHull(roof, hull);
    if (cv::contourArea(hull) < 0.65 * side * side) return false;
    const double yaw = rect.angle * kPi / 180.0;
    const double c = std::cos(yaw), s = std::sin(yaw);
    const auto extent = [&](double x, double y) {
      const double dx = x - rect.center.x, dy = y - rect.center.y;
      return std::max(std::abs(c * dx + s * dy), std::abs(c * dy - s * dx));
    };
    if (extent(region.x(), region.y()) > kPaperHalfSmall + 0.004) return false;
    const auto inliers = std::count_if(walls.begin(), walls.end(), [&](const auto& p) {
      return std::abs(extent(p.x, p.y) - kPaperHalfSmall) <= 0.004;
    });
    if (inliers < 0.80 * walls.size()) return false;
    res.pose.header.frame_id = cfg_.map_frame;
    res.pose.header.stamp = Stamp(views.back().back().depth->header.stamp);
    res.pose.pose.position.x = rect.center.x;
    res.pose.pose.position.y = rect.center.y;
    res.pose.pose.position.z = Quantile(floors, 0.5);
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, yaw);
    res.pose.pose.orientation = tf2::toMsg(q);
    res.kind = "paper";
    res.tag_id = 0;
    char detail[160];
    std::snprintf(detail, sizeof(detail), "two-view carton roof %.1f x %.1f mm, %zu roof samples, %zu wall inliers",
                  rect.size.width * 1000, rect.size.height * 1000, roof.size(), static_cast<size_t>(inliers));
    res.message = detail;
    return true;
  }

  bool ClearFloor(const tf2::Vector3& region, bool search, Inspect::Response& res, const rclcpp::Time& start) {
    if (std::abs(region.z()) > 0.015) {
      res.message = "select a floor pixel at ground height";
      return false;
    }
    std::vector<DepthShot> wrist, front;
    std::string detail;
    CollectDepth(start, wrist, front, detail);
    std::vector<Pt> cloud, part;
    for (auto* view : {&wrist, &front}) {
      if (view->empty() || !PopulateAndCheckTf(*view, view == &wrist ? "d435" : "pi", detail)) continue;
      if (ExtractPoints({view->back()}, region, search ? 0.32 : 0.095, -0.055, 0.30, part, detail)) {
        cloud.insert(cloud.end(), part.begin(), part.end());
      }
    }
    if (!search) return FloorPatch(region, cloud, res);
    const auto tf = LookupBaseFromMap(start);
    if (!tf) {
      res.message = "no camera-to-base transform for floor selection";
      return false;
    }
    const auto map_from_base = tf->inverse();
    if (floor_site_ && (now() - floor_seen_).seconds() >= 0.0 && (now() - floor_seen_).seconds() <= 12.0) {
      const auto local = *tf * *floor_site_;
      if (local.x() >= 0.15 && local.x() <= 0.265 && std::abs(local.y()) <= 0.14 &&
          FloorPatch(*floor_site_, cloud, res, true)) return true;
    }
    for (double x : {0.19, 0.22, 0.17, 0.245, 0.26, 0.15, 0.28, 0.295, 0.31, 0.325, 0.34}) {
      for (double y : {0.0, 0.045, -0.045, 0.075, -0.075, 0.10, -0.10, 0.125, -0.125}) {
        const auto center = map_from_base * tf2::Vector3(x, y, 0.0);
        if (FloorPatch(center, cloud, res)) {
          floor_site_ = tf2::Vector3(center.x(), center.y(), res.pose.pose.position.z);
          floor_seen_ = now();
          return true;
        }
      }
    }
    res.message = "no visible level patch in arm reach; reobserve from a clear approach";
    return false;
  }

  bool FloorPatch(const tf2::Vector3& region, const std::vector<Pt>& cloud, Inspect::Response& res, bool recheck = false) {
    std::vector<Pt> local;
    for (const auto& p : cloud) {
      if (std::abs(p.x - region.x()) <= 0.056 && std::abs(p.y - region.y()) <= 0.056) local.push_back(p);
    }
    const auto floor = EstimateFloor(local, region.z(), 0.018, 50, 0.004, true);
    if (!floor.ok || std::abs(floor.z - region.z()) > 0.008) {
      res.message = "selected floor patch lacks a measured level support surface";
      return false;
    }
    std::array<int, 49> cells{};
    for (const Pt& p : local) {
      const int x = static_cast<int>(std::floor((p.x - region.x()) / 0.016 + 3.5));
      const int y = static_cast<int>(std::floor((p.y - region.y()) / 0.016 + 3.5));
      if (x < 0 || x >= 7 || y < 0 || y >= 7) continue;
      if (std::abs(p.z - floor.z) > 0.009) {
        res.message = "floor patch is occupied or uneven; choose another visible patch";
        return false;
      }
      if (std::abs(p.z - floor.z) <= 0.004) ++cells[7 * y + x];
    }
    const auto visible = std::count_if(cells.begin(), cells.end(), [](int count) { return count >= 3; });
    if (visible < (recheck ? 12 : 49) || (recheck && std::abs(floor.z - region.z()) > 0.003)) {
      res.message = "floor patch is partly hidden; choose a fully visible patch";
      return false;
    }
    res.pose.pose.position.x = region.x();
    res.pose.pose.position.y = region.y();
    res.pose.pose.position.z = floor.z;
    res.pose.header.stamp = now();
    res.kind = "clear_floor";
    res.message = "measured clear level floor around the selected point";
    return true;
  }

  bool HandleFloor(const tf2::Vector3& region, const std::string& hint, Inspect::Response& res, const rclcpp::Time& start) {
    std::vector<DepthShot> d435_shots;
    std::vector<DepthShot> pi_shots;
    std::string counts;
    CollectDepth(start, d435_shots, pi_shots, counts);
    std::vector<std::vector<DepthShot>> views;
    std::vector<DetectionResult> candidates;
    std::vector<std::string> errors;
    const auto prepare = [&](const std::string& name, std::vector<DepthShot>& shots) {
      if (shots.empty()) return;
      std::string why;
      if (!PopulateAndCheckTf(shots, name, why)) {
        errors.push_back(why);
        shots.clear();
      } else if (hint == "paper" || hint == "pet") {
        views.push_back({shots.back()});
      }
    };
    prepare("d435", d435_shots);
    prepare("pi", pi_shots);
    if (hint == "pet" && FitBottle(views, region, res)) return true;
    if (hint == "paper" && FitCartonTop(views, region, res)) return true;
    const auto eval = [&](const std::string& name, std::vector<DepthShot>& shots) {
      if (shots.empty()) return;
      DetectionResult r = InspectFloorCamera(name, shots, region);
      if (r.success) {
        candidates.push_back(std::move(r));
      } else {
        errors.push_back(r.message);
      }
    };
    eval("d435", d435_shots);
    eval("pi", pi_shots);
    if (candidates.empty()) {
      res.message = "floor inspect failed (" + counts + ")";
      for (const auto& e : errors) res.message += "; " + e;
      return false;
    }
    auto best = std::max_element(candidates.begin(), candidates.end(), [](const DetectionResult& a, const DetectionResult& b) {
      if (a.camera_name != b.camera_name && a.points >= 60 && b.points >= 60) return b.camera_name == "d435";
      return a.points < b.points;
    });
    res.kind = best->kind;
    res.pose.header.frame_id = cfg_.map_frame;
    res.pose.header.stamp = best->stamp;
    res.pose.pose = best->pose;
    res.tag_id = 0;
    res.message = best->message;
    return true;
  }

  bool HandleInside(const tf2::Vector3& region, const std::string& expected_kind, Inspect::Response& res,
                    const rclcpp::Time& start) {
    if (!expected_kind.empty() && expected_kind != "can" && expected_kind != "pet" && expected_kind != "paper") {
      res.message = "unsupported expected kind '" + expected_kind + "'";
      return false;
    }
    std::vector<DepthShot> d435_shots;
    std::vector<DepthShot> pi_shots;
    std::string counts;
    CollectDepth(start, d435_shots, pi_shots, counts, true);
    std::vector<DetectionResult> candidates;
    std::vector<std::string> errors;
    bool other_kind = false;
    auto eval = [&](const std::string& name, std::vector<DepthShot>& shots) {
      if (shots.empty()) return;
      std::string why;
      if (!PopulateAndCheckTf(shots, name, why)) {
        errors.push_back(why);
        return;
      }
      DetectionResult r = InspectInsideCamera(name, shots, region, expected_kind);
      if (r.bottle_profile && !r.success) other_kind = true;
      if (r.success) {
        candidates.push_back(std::move(r));
      } else {
        errors.push_back(r.message);
      }
    };
    eval("d435", d435_shots);
    eval("pi", pi_shots);
    if (other_kind || candidates.empty()) {
      res.message = "inside inspect failed (" + counts + ")";
      for (const auto& e : errors) res.message += "; " + e;
      return false;
    }
    auto best = std::max_element(candidates.begin(), candidates.end(), [](const DetectionResult& a, const DetectionResult& b) {
      if (a.camera_name != b.camera_name && a.points >= 50 && b.points >= 50) return b.camera_name == "d435";
      return a.points < b.points;
    });
    res.kind = best->kind;
    res.pose.header.frame_id = cfg_.map_frame;
    res.pose.header.stamp = best->stamp;
    res.pose.pose = best->pose;
    res.tag_id = 0;
    res.message = best->message;
    return true;
  }

  static std::string FormatSeenIds(std::vector<int>& seen_ids) {
    std::sort(seen_ids.begin(), seen_ids.end());
    seen_ids.erase(std::unique(seen_ids.begin(), seen_ids.end()), seen_ids.end());
    std::string seen_str = "[";
    for (size_t i = 0; i < seen_ids.size(); ++i) {
      if (i > 0) seen_str += ",";
      seen_str += std::to_string(seen_ids[i]);
    }
    seen_str += "]";
    return seen_str;
  }

  void FillBinResult(const TagDetection& det, size_t det_count, Inspect::Response& res) {
    res.tag_id = det.id;
    res.kind = KindForBinTag(det.id);
    res.pose.header.frame_id = cfg_.map_frame;
    res.pose.header.stamp = det.stamp;
    tf2::toMsg(det.tf_map, res.pose.pose);
    char buf[200];
    std::snprintf(buf, sizeof(buf),
                  "%s: decoded AprilTag36h11 id=%d (%zu dets) at (%.3f, %.3f, %.3f), reproj %.2f px, dist %.3f m",
                  det.camera_name.c_str(), det.id, det_count, res.pose.pose.position.x, res.pose.pose.position.y,
                  res.pose.pose.position.z, det.reproj_px, det.distance);
    res.message = buf;
  }

  bool HandleBin(const tf2::Vector3& region, int32_t wanted_id, Inspect::Response& res, const rclcpp::Time& start,
                 bool pi_only) {
    if (wanted_id < 0) {
      res.message = "bin mode requires non-negative tag_id";
      return false;
    }
    if (pi_only && !pi_.enabled) {
      res.message = "bin_pi requires the Pi camera but use_pi is off";
      return false;
    }
    std::vector<RgbShot> d435_shots;
    std::vector<RgbShot> pi_shots;
    std::string counts;
    CollectRgb(start, d435_shots, pi_shots, counts, pi_only);

    std::vector<TagDetection> dets;
    std::vector<int> seen_ids;
    std::vector<std::string> errors;
    auto eval = [&](const std::string& name, std::vector<RgbShot>& shots) {
      if (shots.empty()) return;
      std::string why;
      if (!PopulateAndCheckTf(shots, name, why)) {
        errors.push_back(why);
        return;
      }
      const auto first = pi_only ? std::prev(shots.end()) : shots.begin();
      for (auto it = first; it != shots.end(); ++it) {
        auto found = DetectAprilTagsInShot(name, *it, wanted_id, region, seen_ids, why);
        if (!why.empty()) errors.push_back(name + ": " + why);
        dets.insert(dets.end(), found.begin(), found.end());
      }
    };
    eval("d435", d435_shots);
    eval("pi", pi_shots);

    if (dets.empty()) {
      res.tag_id = -1;
      res.message = "bin tag " + std::to_string(wanted_id) + " not decoded near region (" + counts +
                    ", saw ids=" + FormatSeenIds(seen_ids) + ")";
      for (const auto& e : errors) res.message += "; " + e;
      return false;
    }

    auto best = std::min_element(dets.begin(), dets.end(), [](const TagDetection& a, const TagDetection& b) {
      return a.reproj_px < b.reproj_px;
    });
    FillBinResult(*best, dets.size(), res);
    return true;
  }

  bool HandleBinPiFrame(const Inspect::Request& req, Inspect::Response& res, const rclcpp::Time& start) {
    if (!cfg_.use_pi || !pi_.enabled) {
      res.message = "bin_pi_frame requires the Pi camera but use_pi is off";
      return false;
    }
    if (req.tag_id < 0) {
      res.message = "bin_pi_frame requires non-negative tag_id";
      return false;
    }
    const std::string expected_kind = KindForBinTag(req.tag_id);
    if (expected_kind.empty()) {
      res.message = "bin_pi_frame unknown tag_id " + std::to_string(req.tag_id);
      return false;
    }
    if (req.kind != expected_kind) {
      res.message = "bin_pi_frame kind '" + req.kind + "' does not match tag_id " + std::to_string(req.tag_id);
      return false;
    }
    if (req.region.header.frame_id.empty()) {
      res.message = "bin_pi_frame requires region.header.frame_id";
      return false;
    }
    const auto& stamp_msg = req.region.header.stamp;
    if (stamp_msg.sec < 0 || stamp_msg.nanosec >= 1000000000u || (stamp_msg.sec == 0 && stamp_msg.nanosec == 0)) {
      res.message = "bin_pi_frame requires valid region.header.stamp";
      return false;
    }
    const double age = (start - Stamp(stamp_msg)).seconds();
    if (!std::isfinite(age) || age < 0.0 || age > 1.5) {
      res.message = "bin_pi_frame frame stamp expired or invalid age";
      return false;
    }
    const auto& pt = req.region.point;
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || pt.x < 0.0 || pt.y < 0.0) {
      res.message = "bin_pi_frame pixel is invalid";
      return false;
    }
    const cv::Point2f pixel(static_cast<float>(pt.x), static_cast<float>(pt.y));
    if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y)) {
      res.message = "bin_pi_frame pixel is not finite";
      return false;
    }

    RgbShot shot;
    {
      std::lock_guard lock(mutex_);
      for (auto it = pi_.rgbs.rbegin(); it != pi_.rgbs.rend(); ++it) {
        const auto& r = *it;
        if (r->header.frame_id == req.region.header.frame_id && r->header.stamp.sec == stamp_msg.sec &&
            r->header.stamp.nanosec == stamp_msg.nanosec) {
          shot.rgb = r;
          shot.info = MatchInfo(pi_.rgb_infos, *r);
          break;
        }
      }
    }
    if (!shot.rgb) {
      res.message = "bin_pi_frame matching Pi RGB frame not found in buffer";
      return false;
    }
    if (!shot.info) {
      res.message = "bin_pi_frame matching Pi CameraInfo not found";
      return false;
    }

    std::string why;
    if (!LookupFrame(cfg_.map_frame, shot.rgb->header, shot.tf_map, why)) {
      res.message = why;
      return false;
    }

    std::vector<int> seen_ids;
    auto dets = DetectAprilTagsInShot("pi", shot, req.tag_id, tf2::Vector3(0.0, 0.0, 0.0), seen_ids, why,
                                      &pixel);
    if (dets.size() != 1) {
      res.tag_id = -1;
      if (dets.empty()) {
        res.message = "bin_pi_frame tag " + std::to_string(req.tag_id) + " not decoded at pixel (saw ids=" +
                      FormatSeenIds(seen_ids) + ")";
        if (!why.empty()) res.message += "; pi: " + why;
      } else {
        res.message = "bin_pi_frame expected 1 matching tag " + std::to_string(req.tag_id) + ", got " +
                      std::to_string(dets.size());
      }
      return false;
    }

    FillBinResult(dets.front(), dets.size(), res);
    return true;
  }

  void OnInspect(const Inspect::Request& req, Inspect::Response& res) {
    const auto start = now();
    res.success = false;
    res.kind.clear();
    res.tag_id = 0;
    res.pose.header.frame_id = cfg_.map_frame;
    res.pose.header.stamp = start;
    res.pose.pose.orientation.w = 1.0;

    if (busy_.exchange(true)) {
      res.message = "busy with another inspection";
      RCLCPP_WARN(get_logger(), "inspect: %s", res.message.c_str());
      return;
    }
    try {
      if (req.mode == "bin_pi_frame") {
        res.success = HandleBinPiFrame(req, res, start);
      } else {
        tf2::Vector3 region;
        if (!ResolveRegion(req.region, region, res.message)) {
          busy_ = false;
          RCLCPP_WARN(get_logger(), "inspect failed: %s", res.message.c_str());
          return;
        }
        if (req.mode == "floor") {
          res.success = HandleFloor(region, req.kind, res, start);
        } else if (req.mode == "clear_floor" || req.mode == "find_floor") {
          res.success = ClearFloor(region, req.mode == "find_floor", res, start);
        } else if (req.mode == "bin" || req.mode == "bin_pi") {
          res.success = HandleBin(region, req.tag_id, res, start, req.mode == "bin_pi");
        } else if (req.mode == "inside") {
          res.success = HandleInside(region, req.kind, res, start);
        } else {
          res.message =
              "unsupported mode '" + req.mode + "' (expected 'floor', 'bin', 'bin_pi', 'bin_pi_frame', or 'inside')";
        }
      }
    } catch (const std::exception& e) {
      res.success = false;
      res.message = std::string("exception: ") + e.what();
    }
    busy_ = false;
    if (res.success) {
      RCLCPP_INFO(get_logger(), "inspect [%s]: %s", req.mode.c_str(), res.message.c_str());
    } else {
      RCLCPP_WARN(get_logger(), "inspect [%s] failed: %s", req.mode.c_str(), res.message.c_str());
    }
  }

  std::optional<tf2::Vector3> floor_site_;
  rclcpp::Time floor_seen_{0, 0, RCL_ROS_TIME};
  Config cfg_;
  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  rclcpp::CallbackGroup::SharedPtr subs_group_;
  rclcpp::CallbackGroup::SharedPtr srv_group_;
  CameraBuffer d435_;
  CameraBuffer pi_;
  rclcpp::Service<Inspect>::SharedPtr srv_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::atomic<bool> busy_{false};
};

}
}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<astra::SortVision>(rclcpp::NodeOptions());
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
