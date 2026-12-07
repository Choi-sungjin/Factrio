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
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "astra_interfaces/srv/observe.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "grasp_vision_cylinder.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/LinearMath/Vector3.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace astra {

using CameraInfo = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Observe = astra_interfaces::srv::Observe;
using Steady = std::chrono::steady_clock;

struct Shot {
  Image::ConstSharedPtr depth;
  Image::ConstSharedPtr rgb;
  CameraInfo::ConstSharedPtr info;
  tf2::Transform tf;
};

struct Part {
  double a = 0.0;
  double b = 0.0;
  double r = 0.0;
  double lo = 0.0;
  double hi = 0.0;
};

struct Model {
  std::vector<Part> parts;
  bool round = false;
  double height = 0.0;
  double period = 0.0;
  double extent = 0.0;
  int top = 0;
};

struct Sample {
  double x = 0.0;
  double y = 0.0;
  int part = 0;
  bool cap = false;
  int index = 0;
};

struct Pose2 {
  double x = 0.0;
  double y = 0.0;
  double c = 1.0;
  double s = 0.0;
};

struct Lens {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  std::array<double, 8> k{};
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

double Yaw(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

double Angle(const tf2::Quaternion& a, const tf2::Quaternion& b) {
  const double dot = std::min(1.0, std::abs(a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w()));
  return 2.0 * std::acos(dot);
}

Pose2 MakePose2(const Params& p) { return {p[0], p[1], std::cos(p[2]), std::sin(p[2])}; }

double Outline(const Model& m, const Part& part, double dx, double dy, double c, double s) {
  if (m.round) return std::hypot(dx, dy) - part.r;
  const double ex = std::abs(c * dx + s * dy) - part.a;
  const double ey = std::abs(-s * dx + c * dy) - part.b;
  if (ex > 0.0 || ey > 0.0) return std::hypot(std::max(ex, 0.0), std::max(ey, 0.0));
  return std::max(ex, ey);
}

double Residual(const Model& m, const Sample& s, const Pose2& q) {
  const double d = Outline(m, m.parts[s.part], s.x - q.x, s.y - q.y, q.c, q.s);
  return s.cap ? std::max(d, 0.0) : d;
}

double Cost(const Model& m, const std::vector<Sample>& samples, const Params& p, double tau) {
  const auto q = MakePose2(p);
  const double t2 = tau * tau;
  double sum = 0.0;
  for (const auto& s : samples) {
    const double r = Residual(m, s, q);
    sum += std::min(r * r, t2);
  }
  return sum;
}

void Normal(const Model& m, const std::vector<Sample>& samples, const Params& p, double tau, Matrix& h, Params& g,
            double& sse, int& k) {
  const int n = m.round ? 2 : 3;
  constexpr double kStep = 1e-6;
  h.fill(0.0);
  g.fill(0.0);
  sse = 0.0;
  k = 0;
  const auto q = MakePose2(p);
  std::array<Pose2, 3> plus;
  std::array<Pose2, 3> minus;
  for (int j = 0; j < n; ++j) {
    Params a = p;
    Params b = p;
    a[j] += kStep;
    b[j] -= kStep;
    plus[j] = MakePose2(a);
    minus[j] = MakePose2(b);
  }
  for (const auto& s : samples) {
    const double r = Residual(m, s, q);
    if (std::abs(r) > tau) continue;
    Params jac{};
    for (int j = 0; j < n; ++j) jac[j] = (Residual(m, s, plus[j]) - Residual(m, s, minus[j])) / (2.0 * kStep);
    for (int a = 0; a < n; ++a) {
      g[a] += jac[a] * r;
      for (int b = 0; b < n; ++b) h[a * 3 + b] += jac[a] * jac[b];
    }
    sse += r * r;
    ++k;
  }
}

Params Coarse(const Model& m, const std::vector<Sample>& samples, const Params& seed, const Config& c) {
  const int n = std::max(1, static_cast<int>(std::ceil(c.translation_margin / c.grid_step)));
  const int yaws = m.round ? 1 : std::max(1, static_cast<int>(std::ceil(m.period / c.yaw_step)));
  Params best = seed;
  double best_cost = kInf;
  for (int k = 0; k < yaws; ++k) {
    const double yaw = m.round ? seed[2] : seed[2] - m.period / 2.0 + m.period * k / yaws;
    for (int i = -n; i <= n; ++i) {
      for (int j = -n; j <= n; ++j) {
        if (i * i + j * j > n * n) continue;
        const Params p{seed[0] + i * c.grid_step, seed[1] + j * c.grid_step, yaw};
        const double cost = Cost(m, samples, p, c.coarse_threshold);
        if (cost < best_cost) {
          best_cost = cost;
          best = p;
        }
      }
    }
  }
  return best;
}

Estimate Refine(const Model& m, const std::vector<Sample>& samples, Params p, double tau, const Config& c) {
  const int n = m.round ? 2 : 3;
  Matrix h{};
  Params g{};
  double sse = 0.0;
  int k = 0;
  for (int it = 0; it < 30; ++it) {
    Normal(m, samples, p, tau, h, g, sse, k);
    if (k <= n) break;
    for (int a = 0; a < n; ++a) h[a * 3 + a] += 1e-9 + 1e-6 * h[a * 3 + a];
    Params rhs{};
    for (int a = 0; a < n; ++a) rhs[a] = -g[a];
    Params step{};
    if (!Solve(h, rhs, n, step)) break;
    const double base = Cost(m, samples, p, tau);
    double scale = 1.0;
    bool moved = false;
    for (int t = 0; t < 6 && !moved; ++t, scale *= 0.5) {
      Params cand = p;
      for (int a = 0; a < n; ++a) cand[a] += scale * step[a];
      if (Cost(m, samples, cand, tau) < base) {
        p = cand;
        moved = true;
      }
    }
    if (!moved || std::hypot(step[0], step[1]) * scale < 1e-6) break;
  }
  Estimate e;
  e.p = p;
  Normal(m, samples, p, tau, h, g, sse, k);
  e.inliers = k;
  if (k <= n) return e;
  e.rms = std::sqrt(sse / k);
  const double sigma2 = std::max(sse / (k - n), c.sensor_sigma * c.sensor_sigma);
  Matrix inv{};
  if (!Invert(h, n, inv)) return e;
  e.sx = std::sqrt(std::max(0.0, sigma2 * inv[0]));
  e.sy = std::sqrt(std::max(0.0, sigma2 * inv[4]));
  e.syaw = n == 3 ? std::sqrt(std::max(0.0, sigma2 * inv[8])) : 0.0;
  return e;
}

std::vector<Sample> Assign(const Model& m, const std::vector<Pt>& pts, double bz, const Config& c,
                           const std::optional<std::array<double, 3>>& floor_rgb, int& rgb_rejected) {
  std::vector<Sample> out;
  rgb_rejected = 0;
  const double band = c.inlier_threshold;
  for (size_t i = 0; i < pts.size(); ++i) {
    const auto& p = pts[i];
    const double t = p.z - bz;
    if (t < c.ground_clearance || t > m.height + band) continue;
    if (floor_rgb && p.color && t < c.rgb_floor_band && ColorDistance(p.rgb, *floor_rgb) < c.rgb_floor_distance) {
      ++rgb_rejected;
      continue;
    }
    int best = -1;
    double best_gap = kInf;
    for (size_t j = 0; j < m.parts.size(); ++j) {
      const auto& part = m.parts[j];
      const double gap = t < part.lo ? part.lo - t : (t > part.hi ? t - part.hi : 0.0);
      if (gap > band) continue;
      if (gap < best_gap || (gap == best_gap && part.hi < m.parts[best].hi)) {
        best = static_cast<int>(j);
        best_gap = gap;
      }
    }
    if (best < 0) continue;
    const auto& part = m.parts[best];
    const double cap_tol = std::min(c.inlier_threshold, (part.hi - part.lo) / 3.0);
    out.push_back({p.x, p.y, best, t > part.hi - cap_tol, static_cast<int>(i)});
  }
  return out;
}

Support Top(const Model& m, const std::vector<Pt>& pts, const Params& p, double bz, double cam_z, const Config& c) {
  const auto& part = m.parts[m.top];
  const double expected = bz + m.height;
  const auto q = MakePose2(p);
  std::vector<double> zs;
  for (const auto& pt : pts) {
    if (std::abs(pt.z - expected) > c.top_window) continue;
    if (Outline(m, part, pt.x - q.x, pt.y - q.y, q.c, q.s) > -c.top_edge) continue;
    zs.push_back(pt.z);
  }
  Support s;
  s.count = static_cast<int>(zs.size());
  if (s.count < c.top_min_points) return s;
  const double first = Median(zs);
  std::vector<double> kept;
  for (double z : zs) {
    if (std::abs(z - first) <= 3.0 * c.top_max_spread) kept.push_back(z);
  }
  if (static_cast<int>(kept.size()) < std::max(c.top_min_points, static_cast<int>(0.6 * s.count))) return s;
  s.z = Median(kept);
  s.spread = Spread(kept, s.z);
  s.count = static_cast<int>(kept.size());
  s.ok = s.spread <= c.top_max_spread && cam_z - s.z >= c.top_view;
  return s;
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
  for (size_t i = 0; i < (rational ? 8u : 5u); ++i) lens.k[i] = info.d[i];
  lens.distorted = true;
  return lens;
}

class GraspVision : public rclcpp::Node {
 public:
  explicit GraspVision(const rclcpp::NodeOptions& options) : Node("grasp_vision", options) {
    cfg_.base_frame = declare_parameter("base_frame", std::string("base_footprint"));
    cfg_.still_frame = declare_parameter("still_frame", std::string("odom"));
    cfg_.depth_topic = declare_parameter("depth_topic", std::string("/camera/aligned_depth_to_color/image_raw"));
    cfg_.info_topic = declare_parameter("info_topic", std::string("/camera/aligned_depth_to_color/camera_info"));
    cfg_.rgb_topic = declare_parameter("rgb_topic", std::string("/camera/color/image_raw"));
    cfg_.reliable = declare_parameter("reliable", cfg_.reliable);
    cfg_.use_rgb = declare_parameter("use_rgb", cfg_.use_rgb);
    auto integer = [this](const std::string& name, int& v, int lo) {
      v = std::max(lo, static_cast<int>(declare_parameter(name, static_cast<int64_t>(v))));
    };
    integer("queue", cfg_.queue, 1);
    integer("buffer", cfg_.buffer, 2);
    integer("frames", cfg_.frames, 1);
    integer("min_frames", cfg_.min_frames, 1);
    integer("stride", cfg_.stride, 1);
    integer("max_points", cfg_.max_points, 100);
    integer("coarse_points", cfg_.coarse_points, 50);
    integer("ground_min_points", cfg_.ground_min_points, 1);
    integer("top_min_points", cfg_.top_min_points, 1);
    integer("min_points", cfg_.min_points, 3);
    integer("min_inliers", cfg_.min_inliers, 3);
    cfg_.min_frames = std::min(cfg_.min_frames, cfg_.frames);
    cfg_.buffer = std::max(cfg_.buffer, cfg_.frames + 2);
    auto real = [this](const std::string& name, double& v) { v = declare_parameter(name, v); };
    real("timeout", cfg_.timeout);
    real("settle", cfg_.settle);
    real("max_stamp_skew", cfg_.max_stamp_skew);
    real("tf_timeout", cfg_.tf_timeout);
    real("still_translation", cfg_.still_translation);
    real("still_rotation", cfg_.still_rotation);
    real("min_depth", cfg_.min_depth);
    real("max_depth", cfg_.max_depth);
    real("edge_jump", cfg_.edge_jump);
    real("translation_margin", cfg_.translation_margin);
    real("z_margin", cfg_.z_margin);
    real("inlier_threshold", cfg_.inlier_threshold);
    real("coarse_threshold", cfg_.coarse_threshold);
    real("grid_step", cfg_.grid_step);
    real("yaw_step", cfg_.yaw_step);
    real("square_tolerance", cfg_.square_tolerance);
    real("ground_ring", cfg_.ground_ring);
    real("ground_clearance", cfg_.ground_clearance);
    real("ground_max_spread", cfg_.ground_max_spread);
    real("top_window", cfg_.top_window);
    real("top_max_spread", cfg_.top_max_spread);
    real("top_edge", cfg_.top_edge);
    real("top_view", cfg_.top_view);
    real("support_tolerance", cfg_.support_tolerance);
    real("min_inlier_ratio", cfg_.min_inlier_ratio);
    real("max_residual", cfg_.max_residual);
    real("sensor_sigma", cfg_.sensor_sigma);
    real("max_center_std", cfg_.max_center_std);
    real("max_yaw_std", cfg_.max_yaw_std);
    real("rgb_floor_band", cfg_.rgb_floor_band);
    real("rgb_floor_distance", cfg_.rgb_floor_distance);
    cfg_.grid_step = std::max(cfg_.grid_step, 1e-3);
    cfg_.yaw_step = std::max(cfg_.yaw_step, 1e-3);
    cfg_.inlier_threshold = std::max(cfg_.inlier_threshold, 1e-4);
    cfg_.coarse_threshold = std::max(cfg_.coarse_threshold, cfg_.inlier_threshold);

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
    rclcpp::SubscriptionOptions options_sub;
    options_sub.callback_group = subs_group_;
    depth_sub_ = create_subscription<Image>(
        cfg_.depth_topic, qos, [this](Image::ConstSharedPtr m) { Push(depths_, m); }, options_sub);
    info_sub_ = create_subscription<CameraInfo>(
        cfg_.info_topic, qos, [this](CameraInfo::ConstSharedPtr m) { Push(infos_, m); }, options_sub);
    if (cfg_.use_rgb) {
      rgb_sub_ = create_subscription<Image>(
          cfg_.rgb_topic, qos, [this](Image::ConstSharedPtr m) { Push(rgbs_, m); }, options_sub);
    }
    srv_ = create_service<Observe>(
        "~/observe",
        [this](Observe::Request::ConstSharedPtr req, Observe::Response::SharedPtr res) { OnObserve(*req, *res); },
        rclcpp::ServicesQoS(), srv_group_);
    RCLCPP_INFO(get_logger(), "grasp_vision ready: depth %s, info %s, rgb %s, %s QoS", cfg_.depth_topic.c_str(),
                cfg_.info_topic.c_str(), cfg_.use_rgb ? cfg_.rgb_topic.c_str() : "off",
                cfg_.reliable ? "reliable" : "best effort");
  }

 private:
  template <class T>
  void Push(std::deque<T>& q, T m) {
    {
      std::lock_guard lock(mutex_);
      q.push_back(std::move(m));
      while (static_cast<int>(q.size()) > cfg_.buffer) q.pop_front();
    }
    cv_.notify_all();
  }

  rclcpp::Time Stamp(const builtin_interfaces::msg::Time& t) const {
    return rclcpp::Time(t, get_clock()->get_clock_type());
  }

  std::vector<Shot> Pick(const rclcpp::Time& fresh, const rclcpp::Time& start) const {
    std::vector<Shot> out;
    std::optional<rclcpp::Time> last;
    for (const auto& d : depths_) {
      const auto t = Stamp(d->header.stamp);
      if (t < fresh || (last && t <= *last)) continue;
      Shot s;
      s.depth = d;
      double best = kInf;
      for (const auto& i : infos_) {
        if (i->header.frame_id != d->header.frame_id || i->width != d->width || i->height != d->height) continue;
        const double dt = std::abs((Stamp(i->header.stamp) - t).seconds());
        if (dt < best) {
          best = dt;
          s.info = i;
        }
      }
      if (!s.info) continue;
      best = cfg_.max_stamp_skew;
      for (const auto& r : rgbs_) {
        if (r->header.frame_id != d->header.frame_id) continue;
        const auto rt = Stamp(r->header.stamp);
        if (rt < start) continue;
        const double dt = std::abs((rt - t).seconds());
        if (dt <= best) {
          best = dt;
          s.rgb = r;
        }
      }
      out.push_back(s);
      last = t;
      if (static_cast<int>(out.size()) >= cfg_.frames) break;
    }
    return out;
  }

  std::vector<Shot> Collect(const rclcpp::Time& start, std::string& counts) {
    const auto fresh = start + rclcpp::Duration::from_seconds(std::max(0.0, cfg_.settle));
    const auto deadline =
        Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(cfg_.timeout));
    std::unique_lock lock(mutex_);
    auto shots = Pick(fresh, start);
    while (static_cast<int>(shots.size()) < cfg_.frames && rclcpp::ok()) {
      const bool expired = cv_.wait_until(lock, deadline) == std::cv_status::timeout;
      shots = Pick(fresh, start);
      if (expired) break;
    }
    auto count = [&](const auto& q) {
      int n = 0;
      for (const auto& m : q) n += Stamp(m->header.stamp) >= start ? 1 : 0;
      return n;
    };
    counts = "depth " + std::to_string(count(depths_)) + ", info " + std::to_string(count(infos_)) + ", rgb " +
             std::to_string(count(rgbs_)) + " since request";
    return shots;
  }

  bool Lookup(const std::string& target, const Image& im, tf2::Transform& out, std::string& why) {
    try {
      const auto t = tf_->lookupTransform(target, im.header.frame_id, tf2_ros::fromMsg(im.header.stamp),
                                          tf2::durationFromSec(cfg_.tf_timeout));
      tf2::fromMsg(t.transform, out);
      return true;
    } catch (const tf2::TransformException& e) {
      why = "tf " + target + " <- " + im.header.frame_id + " at frame stamp: " + e.what();
      return false;
    }
  }

  bool Still(const std::vector<tf2::Transform>& tfs, const std::string& frame, std::string& why) const {
    for (size_t i = 1; i < tfs.size(); ++i) {
      const double move = (tfs[i].getOrigin() - tfs[0].getOrigin()).length();
      const double turn = Angle(tfs[i].getRotation(), tfs[0].getRotation());
      if (move > cfg_.still_translation || turn > cfg_.still_rotation) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "camera not stationary in %s: %.1f mm, %.3f rad between frames",
                      frame.c_str(), Mm(move), turn);
        why = buf;
        return false;
      }
    }
    return true;
  }

  bool Gather(const Shot& s, const Params& seed, double z0, double height, double roi, std::vector<Pt>& obj,
              std::vector<Pt>& ring, bool& rgb_used, std::string& why) const {
    const auto& d = *s.depth;
    if (d.encoding != "16UC1" && d.encoding != "mono16") {
      why = "depth encoding " + d.encoding + " is not 16UC1";
      return false;
    }
    if (d.width < 2 || d.height < 2 || d.step < d.width * 2 || d.data.size() < static_cast<size_t>(d.step) * d.height) {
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
    rgb_used = rgb != nullptr;
    const bool big = d.is_bigendian != 0;
    auto depth = [&](uint32_t u, uint32_t v) {
      const uint8_t* p = &d.data[static_cast<size_t>(v) * d.step + static_cast<size_t>(u) * 2];
      const uint16_t raw = big ? static_cast<uint16_t>((p[0] << 8) | p[1]) : static_cast<uint16_t>(p[0] | (p[1] << 8));
      return raw * 0.001;
    };
    const double outer = roi + cfg_.ground_ring;
    const double zlo = z0 - cfg_.z_margin - cfg_.ground_clearance;
    const double zhi = z0 + cfg_.z_margin + height + cfg_.top_window;
    const auto step = static_cast<uint32_t>(cfg_.stride);
    for (uint32_t v = 0; v + 1 < d.height; v += step) {
      for (uint32_t u = 0; u + 1 < d.width; u += step) {
        const double z = depth(u, v);
        if (z < cfg_.min_depth || z > cfg_.max_depth) continue;
        const double zr = depth(u + 1, v);
        const double zd = depth(u, v + 1);
        if (zr <= 0.0 || zd <= 0.0 || std::abs(zr - z) > cfg_.edge_jump || std::abs(zd - z) > cfg_.edge_jump) continue;
        double x = 0.0;
        double y = 0.0;
        lens->Ray(u, v, x, y);
        const tf2::Vector3 p = s.tf * tf2::Vector3(x * z, y * z, z);
        const double rho = std::hypot(p.x() - seed[0], p.y() - seed[1]);
        if (rho > outer || p.z() < zlo || p.z() > zhi) continue;
        Pt pt{p.x(), p.y(), p.z(), {}, false};
        if (rgb) {
          const auto ur = static_cast<uint32_t>(static_cast<uint64_t>(u) * rgb->width / d.width);
          const auto vr = static_cast<uint32_t>(static_cast<uint64_t>(v) * rgb->height / d.height);
          const uint8_t* c = &rgb->data[static_cast<size_t>(vr) * rgb->step + static_cast<size_t>(ur) * channels];
          pt.rgb = {static_cast<double>(c[order[0]]), static_cast<double>(c[order[1]]), static_cast<double>(c[order[2]])};
          pt.color = true;
        }
        (rho <= roi ? obj : ring).push_back(pt);
      }
    }
    return true;
  }

  static std::optional<Model> Build(const Observe::Request& req, double square_tolerance, std::string& why) {
    if (req.sizes.empty() || req.sizes.size() != req.heights.size()) {
      why = "sizes and heights must be non-empty and parallel";
      return std::nullopt;
    }
    Model m;
    m.round = req.round_object;
    bool square = true;
    for (size_t i = 0; i < req.sizes.size(); ++i) {
      const auto& s = req.sizes[i];
      const double h = req.heights[i];
      if (!(s.x > 0.0 && s.y > 0.0 && s.z > 0.0 && std::isfinite(s.x) && std::isfinite(s.y) && std::isfinite(s.z) &&
            std::isfinite(h)) ||
          h - s.z / 2.0 < -1e-3) {
        why = "invalid part " + std::to_string(i) + " size or height";
        return std::nullopt;
      }
      Part p{s.x / 2.0, s.y / 2.0, (s.x + s.y) / 4.0, h - s.z / 2.0, h + s.z / 2.0};
      if (p.hi > m.height) {
        m.height = p.hi;
        m.top = static_cast<int>(i);
      }
      m.extent = std::max(m.extent, m.round ? p.r : std::hypot(p.a, p.b));
      square = square && std::abs(s.x - s.y) <= square_tolerance;
      m.parts.push_back(p);
    }
    m.period = m.round ? 0.0 : (square ? kPi / 2.0 : kPi);
    return m;
  }

  void OnObserve(const Observe::Request& req, Observe::Response& res) {
    const auto start = now();
    res.success = false;
    res.pose = req.seed;
    res.residual = 0.0;
    res.points = 0;
    if (busy_.exchange(true)) {
      res.message = "busy with another observation";
      RCLCPP_WARN(get_logger(), "observe: %s", res.message.c_str());
      return;
    }
    try {
      res.success = Run(req, res, start);
    } catch (const std::exception& e) {
      res.success = false;
      res.pose = req.seed;
      res.message = std::string("exception: ") + e.what();
    }
    busy_ = false;
    if (res.success) {
      RCLCPP_INFO(get_logger(), "observe: %s", res.message.c_str());
    } else {
      RCLCPP_WARN(get_logger(), "observe failed: %s", res.message.c_str());
    }
  }

  bool Run(const Observe::Request& req, Observe::Response& res, const rclcpp::Time& start) {
    const std::string frame = req.seed.header.frame_id.empty() ? cfg_.base_frame : req.seed.header.frame_id;
    res.pose.header.frame_id = frame;
    auto& msg = res.message;
    const auto model = Build(req, cfg_.square_tolerance, msg);
    if (!model) return false;
    const auto& m = *model;
    const Params seed{req.seed.pose.position.x, req.seed.pose.position.y, Yaw(req.seed.pose.orientation)};
    const double z0 = req.seed.pose.position.z;
    if (!std::isfinite(seed[0]) || !std::isfinite(seed[1]) || !std::isfinite(seed[2]) || !std::isfinite(z0)) {
      msg = "seed pose is not finite";
      return false;
    }

    const bool single_cylinder =
        m.round && m.parts.size() == 1 && (m.parts[0].hi - m.parts[0].lo) > 2.0 * m.parts[0].r + 0.01;
    const double cyl_r = single_cylinder ? m.parts[0].r : 0.0;
    const double cyl_len = single_cylinder ? (m.parts[0].hi - m.parts[0].lo) : 0.0;
    double seed_floor_z = z0;
    std::optional<double> seed_axis_xy;
    if (single_cylinder) {
      tf2::Quaternion q_seed;
      tf2::fromMsg(req.seed.pose.orientation, q_seed);
      if (q_seed.length2() > 1e-12) {
        q_seed.normalize();
        const tf2::Vector3 seed_axis = tf2::quatRotate(q_seed, tf2::Vector3(0.0, 0.0, 1.0));
        if (std::abs(seed_axis.z()) < 0.5) {
          seed_floor_z = z0 - cyl_r;
          if (std::hypot(seed_axis.x(), seed_axis.y()) > 1e-6) {
            seed_axis_xy = std::atan2(seed_axis.y(), seed_axis.x());
          }
        }
      }
    }

    std::string counts;
    auto shots = Collect(start, counts);
    if (static_cast<int>(shots.size()) < cfg_.min_frames) {
      msg = std::to_string(shots.size()) + "/" + std::to_string(cfg_.min_frames) +
            " fresh depth frames with matching camera info within " + std::to_string(cfg_.timeout) + " s (" + counts +
            ")";
      return false;
    }

    std::vector<tf2::Transform> cams;
    std::vector<tf2::Transform> anchors;
    const bool anchored = !cfg_.still_frame.empty() && cfg_.still_frame != frame;
    for (auto& s : shots) {
      if (!Lookup(frame, *s.depth, s.tf, msg)) return false;
      cams.push_back(s.tf);
      if (anchored) {
        tf2::Transform a;
        if (!Lookup(cfg_.still_frame, *s.depth, a, msg)) return false;
        anchors.push_back(a);
      }
    }
    if (!Still(cams, frame, msg)) return false;
    if (anchored && !Still(anchors, cfg_.still_frame, msg)) return false;
    tf2::Vector3 cam(0.0, 0.0, 0.0);
    for (const auto& t : cams) cam += t.getOrigin();
    cam /= static_cast<double>(cams.size());
    res.camera.x = cam.x();
    res.camera.y = cam.y();
    res.camera.z = cam.z();
    res.pose.header.stamp = shots.back().depth->header.stamp;

    const double base_extent =
        single_cylinder ? std::max(m.extent, std::hypot(0.5 * cyl_len, cyl_r)) : m.extent;
    const double roi = base_extent + cfg_.translation_margin + cfg_.inlier_threshold;
    std::vector<Pt> obj;
    std::vector<Pt> ring;
    int rgb_frames = 0;
    for (const auto& s : shots) {
      bool rgb_used = false;
      if (!Gather(s, seed, seed_floor_z, m.height, roi, obj, ring, rgb_used, msg)) return false;
      rgb_frames += rgb_used ? 1 : 0;
    }
    if (!single_cylinder) obj = Thin(obj, static_cast<size_t>(cfg_.max_points));

    Support ground;
    std::optional<std::array<double, 3>> floor_rgb;
    {
      std::vector<double> zs;
      for (const auto& p : ring) {
        if (std::abs(p.z - seed_floor_z) <= cfg_.z_margin) zs.push_back(p.z);
      }
      ground.count = static_cast<int>(zs.size());
      if (ground.count >= cfg_.ground_min_points) {
        ground.z = Median(zs);
        ground.spread = Spread(zs, ground.z);
        ground.ok = ground.spread <= cfg_.ground_max_spread;
      }
      if (ground.ok && cfg_.use_rgb) {
        std::array<std::vector<double>, 3> ch;
        for (const auto& p : ring) {
          if (!p.color || std::abs(p.z - ground.z) > std::max(2.0 * ground.spread, 0.003)) continue;
          for (int k = 0; k < 3; ++k) ch[k].push_back(p.rgb[k]);
        }
        if (static_cast<int>(ch[0].size()) >= cfg_.ground_min_points) {
          floor_rgb = std::array<double, 3>{Median(ch[0]), Median(ch[1]), Median(ch[2])};
        }
      }
    }

    if (single_cylinder) {
      std::vector<Pt> obj_floor;
      obj_floor.reserve(obj.size());
      for (const auto& p : obj) {
        if (std::abs(p.z - seed_floor_z) <= cfg_.z_margin) obj_floor.push_back(p);
      }
      obj_floor = Thin(obj_floor, static_cast<size_t>(cfg_.max_points));
      double ref_z = seed_floor_z;
      if (ground.ok) {
        ref_z = ground.z;
      } else if (const Support cand = EstimateFloorCandidate(obj_floor, ring, seed_floor_z, cfg_); cand.ok) {
        ref_z = cand.z;
      }
      int n_low = 0;
      int n_high = 0;
      for (const auto& p : obj) {
        const double t = p.z - ref_z;
        if (floor_rgb && p.color && t < cfg_.rgb_floor_band &&
            ColorDistance(p.rgb, *floor_rgb) < cfg_.rgb_floor_distance) {
          continue;
        }
        if (t > 2.0 * cyl_r + 0.015 && t <= cyl_len + cfg_.inlier_threshold + 0.02) {
          ++n_high;
        } else if (t >= cfg_.ground_clearance && t <= 2.0 * cyl_r + 0.015) {
          ++n_low;
        }
      }
      const bool try_upright = n_high > std::max(15, static_cast<int>(0.03 * static_cast<double>(n_low + n_high)));
      if (!try_upright) {
        const CylinderFitResult fit = FitHorizontalCylinder(
            obj, obj_floor, ring, ground, floor_rgb, seed, seed_floor_z, seed_axis_xy, cyl_r, cyl_len, cfg_);
        const double offset = std::hypot(fit.cx - seed[0], fit.cy - seed[1]);
        char buf[640];
        std::snprintf(buf, sizeof(buf),
                      "horizontal pose (%.3f, %.3f, %.3f) axis (%.3f, %.3f, 0) phi %.3f (%.1f deg), offset %.1f mm "
                      "dz %.1f mm, %d/%d inliers, rms %.1f mm, std %.1f/%.1f mm %.2f deg, z from %s (floor %.3f m %d "
                      "pts %.1f mm spread), axial %.1f mm lat %.1f mm arc %.1f deg h95 %.1f mm 4dof-dz %.1f mm, %zu "
                      "frames rgb %d contrast %.0f floor-rgb rejected %d, camera (%.3f, %.3f, %.3f)",
                      fit.cx, fit.cy, fit.cz, fit.ux, fit.uy, fit.phi, fit.phi * 180.0 / kPi, Mm(offset),
                      Mm(fit.support_z - seed_floor_z), fit.inliers, fit.total_points, Mm(fit.rms), Mm(fit.sx),
                      Mm(fit.sy), fit.sphi * 180.0 / kPi, fit.support_source.c_str(), fit.support_z, fit.support_count,
                      Mm(fit.support_spread), Mm(fit.axial_span), Mm(fit.lateral_span), fit.arc_rad * 180.0 / kPi,
                      Mm(fit.h95), Mm(fit.cz_4dof_diff), shots.size(), rgb_frames, fit.contrast, fit.rgb_rejected,
                      cam.x(), cam.y(), cam.z());
        const std::string summary = buf;
        res.residual = std::isfinite(fit.rms) ? fit.rms : 0.0;
        res.points = static_cast<uint32_t>(std::max(0, fit.inliers));
        if (!fit.success) {
          msg = fit.reject + ": " + summary;
          return false;
        }
        res.pose.pose.position.x = fit.cx;
        res.pose.pose.position.y = fit.cy;
        res.pose.pose.position.z = fit.cz;
        res.pose.pose.orientation = fit.orientation;
        msg = summary;
        return true;
      }
      if (ground.ok) {
        std::vector<Pt> filtered;
        filtered.reserve(obj.size());
        for (const auto& p : obj) {
          if (p.z >= ground.z + 0.003) filtered.push_back(p);
        }
        obj = Thin(filtered, static_cast<size_t>(cfg_.max_points));
      } else {
        obj = Thin(obj, static_cast<size_t>(cfg_.max_points));
      }
    }

    double bz = ground.ok ? ground.z : seed_floor_z;
    int rgb_rejected = 0;
    auto samples = Assign(m, obj, bz, cfg_, floor_rgb, rgb_rejected);
    if (static_cast<int>(samples.size()) < cfg_.min_points) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "only %zu object surface points in the seed ROI (need %d, %zu frames, %zu ROI)",
                    samples.size(), cfg_.min_points, shots.size(), obj.size());
      msg = buf;
      return false;
    }
    const auto coarse = Coarse(m, Thin(samples, static_cast<size_t>(cfg_.coarse_points)), seed, cfg_);
    auto est = Refine(m, samples, Refine(m, samples, coarse, cfg_.coarse_threshold, cfg_).p, cfg_.inlier_threshold, cfg_);

    const auto top = Top(m, obj, est.p, bz, cam.z(), cfg_);
    std::string source;
    std::string z_reject;
    if (top.ok && ground.ok && std::abs(top.z - m.height - ground.z) > cfg_.support_tolerance) {
      char zb[160];
      std::snprintf(zb, sizeof(zb), "visible top and floor ring disagree on bottom z by %.1f mm (tolerance %.1f mm)",
                    Mm(top.z - m.height - ground.z), Mm(cfg_.support_tolerance));
      z_reject = zb;
      source = "unresolved (top vs floor conflict)";
      bz = ground.z;
    } else if (top.ok) {
      source = ground.ok ? "visible top (floor agrees)" : "visible top";
      bz = top.z - m.height;
    } else if (ground.ok) {
      source = "floor ring";
      bz = ground.z;
    } else {
      z_reject = "bottom z unconstrained: no reliable visible top or floor ring in this view";
      source = "seed z (no reliable top or floor)";
      bz = seed_floor_z;
    }
    if (std::abs(bz - (ground.ok ? ground.z : seed_floor_z)) > 1e-3) {
      samples = Assign(m, obj, bz, cfg_, floor_rgb, rgb_rejected);
      if (static_cast<int>(samples.size()) >= cfg_.min_points) {
        est = Refine(m, samples, Refine(m, samples, est.p, cfg_.coarse_threshold, cfg_).p, cfg_.inlier_threshold,
                     cfg_);
      }
    }

    double contrast = -1.0;
    if (floor_rgb) {
      double sum = 0.0;
      int n = 0;
      const auto q = MakePose2(est.p);
      for (const auto& s : samples) {
        if (!obj[s.index].color || std::abs(Residual(m, s, q)) > cfg_.inlier_threshold) continue;
        sum += ColorDistance(obj[s.index].rgb, *floor_rgb);
        ++n;
      }
      if (n > 0) contrast = sum / n;
    }

    double yaw = seed[2];
    if (!m.round) yaw = seed[2] + std::remainder(est.p[2] - seed[2], m.period);
    const double ratio = samples.empty() ? 0.0 : static_cast<double>(est.inliers) / samples.size();
    const double offset = std::hypot(est.p[0] - seed[0], est.p[1] - seed[1]);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "pose (%.3f, %.3f, %.3f) yaw %.3f%s, offset %.1f mm dz %.1f mm, %d/%zu inliers, rms %.1f mm, std "
                  "%.1f/%.1f mm %.2f deg, z from %s (top %d pts %.1f mm spread, floor %d pts), %zu frames rgb %d "
                  "contrast %.0f floor-rgb rejected %d, camera (%.3f, %.3f, %.3f)",
                  est.p[0], est.p[1], bz, yaw, m.round ? " (round: seed yaw)" : "", Mm(offset), Mm(bz - seed_floor_z),
                  est.inliers, samples.size(), Mm(est.rms), Mm(est.sx), Mm(est.sy), est.syaw * 180.0 / kPi,
                  source.c_str(), top.count, Mm(top.spread), ground.count, shots.size(), rgb_frames, contrast,
                  rgb_rejected, cam.x(), cam.y(), cam.z());
    const std::string summary = buf;
    res.residual = std::isfinite(est.rms) ? est.rms : 0.0;
    res.points = static_cast<uint32_t>(std::max(0, est.inliers));

    std::string reject;
    if (!z_reject.empty()) {
      reject = z_reject;
    } else if (static_cast<int>(samples.size()) < cfg_.min_points) {
      reject = "too few object points after support update";
    } else if (est.inliers < cfg_.min_inliers) {
      reject = "too few inliers";
    } else if (ratio < cfg_.min_inlier_ratio) {
      reject = "inlier ratio " + std::to_string(ratio) + " below minimum (occluded or wrong model)";
    } else if (est.rms > cfg_.max_residual) {
      reject = "residual above maximum";
    } else if (!(est.sx <= cfg_.max_center_std && est.sy <= cfg_.max_center_std)) {
      reject = "ill-conditioned center (view sees too little of the outline)";
    } else if (!m.round && !(est.syaw <= cfg_.max_yaw_std)) {
      reject = "ill-conditioned yaw (view sees too little of the outline)";
    } else if (offset > cfg_.translation_margin + cfg_.grid_step) {
      reject = "estimate outside the seed search window";
    } else if (std::abs(bz - seed_floor_z) > cfg_.z_margin) {
      reject = "bottom height outside the seed window";
    }
    if (!reject.empty()) {
      msg = reject + ": " + summary;
      return false;
    }
    res.pose.pose.position.x = est.p[0];
    res.pose.pose.position.y = est.p[1];
    res.pose.pose.position.z = bz;
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, yaw);
    res.pose.pose.orientation = tf2::toMsg(q);
    msg = summary;
    return true;
  }

  Config cfg_;
  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  rclcpp::CallbackGroup::SharedPtr subs_group_;
  rclcpp::CallbackGroup::SharedPtr srv_group_;
  rclcpp::Subscription<Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<Image>::SharedPtr rgb_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr info_sub_;
  rclcpp::Service<Observe>::SharedPtr srv_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Image::ConstSharedPtr> depths_;
  std::deque<Image::ConstSharedPtr> rgbs_;
  std::deque<CameraInfo::ConstSharedPtr> infos_;
  std::atomic<bool> busy_{false};
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<astra::GraspVision>(rclcpp::NodeOptions());
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
