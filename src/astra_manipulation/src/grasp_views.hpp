#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "arm.hpp"
#include "astra_interfaces/srv/observe.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/LinearMath/Vector3.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"

namespace astra {
namespace views {

using Observe = astra_interfaces::srv::Observe;
using Steady = std::chrono::steady_clock;

inline const std::string kToolFrame = "end_effector_link";
inline const std::string kCameraFrame = "camera_color_optical_frame";
inline constexpr double kPi = std::numbers::pi;
inline constexpr double kDeg = kPi / 180.0;
inline constexpr double kHalfWidth = 0.606;
inline constexpr double kHalfHeight = 0.371;
inline constexpr double kFovMargin = 0.06;
inline constexpr double kNear = 0.17;
inline constexpr double kFar = 0.8;
inline constexpr double kRange = 0.33;
inline constexpr double kFinger = 0.023;
inline constexpr double kFloorClear = 0.015;
inline constexpr double kObjectClear = 0.03;
inline constexpr double kSelfClear = 0.02;
inline constexpr double kBodyPad = 0.01;
inline constexpr double kBodyMin[3] = {-0.197, -0.133, 0.0};
inline constexpr double kBodyMax[3] = {0.069, 0.133, 0.104};
inline constexpr double kSides[] = {0.0,  -0.15, 0.15, -0.30, 0.30, -0.45, 0.45, -0.60, 0.60, -0.75,
                                    0.75, -0.90, 0.90, -1.20, 1.20, -1.50, 1.50, -1.80, 1.80};
inline constexpr double kElevations[] = {35 * kDeg, 40 * kDeg, 45 * kDeg, 50 * kDeg, 55 * kDeg, 60 * kDeg,
                                         65 * kDeg, 70 * kDeg, 75 * kDeg, 80 * kDeg, 85 * kDeg};
inline constexpr double kRanges[] = {0.26, 0.28, 0.30, 0.33, 0.36, 0.38, 0.40, 0.44, 0.48};
inline constexpr double kPitchSteps[] = {0.0, -0.08, 0.08, -0.16, 0.16, -0.24, 0.24, -0.32, 0.32};
inline constexpr double kFirstElevation = 60.0 * kDeg;
inline constexpr double kMinSeparation = 10.0 * kDeg;
inline constexpr double kPlanSeparation = 12.0 * kDeg;
inline constexpr double kMinBaseline = 0.04;
inline constexpr double kPlanBaseline = 0.05;
inline constexpr double kFailedJoints = 0.05;
inline constexpr double kFailedCamera = 0.03;
inline constexpr double kFlush = 0.35;
inline constexpr double kFlushWall = 5.0;
inline constexpr double kObserveTimeout = 8.0;
inline constexpr int kMaxViews = 5;
inline constexpr int kMaxMoves = 10;
inline constexpr int kTries = 3;
inline constexpr uint32_t kMinPoints = 80;
inline constexpr double kMaxResidual = 0.008;
inline constexpr double kMaxTilt = 0.2;
inline constexpr double kMaxShift = 0.12;
inline constexpr double kMaxDrop = 0.03;
inline constexpr double kCameraTol = 0.03;
inline constexpr double kReachTol = 0.04;
inline constexpr double kPosTol = 0.015;
inline constexpr double kHeightTol = 0.012;
inline constexpr double kYawTol = 8.0 * kDeg;

struct Part {
  double sx = 0.0;
  double sy = 0.0;
  double sz = 0.0;
  double h = 0.0;
};

struct Model {
  tf2::Vector3 bottom{0.0, 0.0, 0.0};
  tf2::Vector3 seed_pos{0.0, 0.0, 0.0};
  double yaw = 0.0;
  double origin_yaw = 0.0;
  std::vector<Part> parts;
  bool round = false;
  bool can_lie = false;
  bool check_upright = true;
  bool check_side = false;
  bool side_known = false;
  tf2::Vector3 side_center{0.0, 0.0, 0.0};
  double side_yaw = 0.0;
  tf2::Vector3 aim_point{0.0, 0.0, 0.0};
  double period = kPi;
  double top = 0.0;

  double Radius(const Part& p) const { return round ? p.sx / 2.0 : std::hypot(p.sx, p.sy) / 2.0; }
  tf2::Vector3 UprightAim() const { return bottom + tf2::Vector3(0.0, 0.0, top / 2.0); }
  tf2::Vector3 Aim() const {
    if (!can_lie) return UprightAim();
    if (check_upright && check_side) {
      return side_known ? aim_point : bottom + tf2::Vector3(0.0, 0.0, 0.5 * (parts[0].h + Radius(parts[0])));
    }
    return check_side ? side_center : UprightAim();
  }
};

struct View {
  Joints q{};
  tf2::Vector3 camera{0.0, 0.0, 0.0};
  double elevation = 0.0;
  double side = 0.0;
  double range = 0.0;
  double off = 0.0;
  double cost = 0.0;
};

struct Shot {
  bool side = false;
  tf2::Vector3 pos{0.0, 0.0, 0.0};
  double yaw = 0.0;
  tf2::Vector3 camera{0.0, 0.0, 0.0};
  double residual = 0.0;
  uint32_t points = 0;
  double weight = 0.0;
};

struct Fused {
  bool side = false;
  tf2::Vector3 pos{0.0, 0.0, 0.0};
  double yaw = 0.0;
  std::vector<size_t> members;
  double weight = 0.0;
  double separation = 0.0;
  double baseline = 0.0;
};

inline tf2::Vector3 Vec(const Point& p) { return tf2::Vector3(p.x, p.y, p.z); }

inline Point Pt(const tf2::Vector3& v) { return {v.x(), v.y(), v.z()}; }

inline tf2::Transform ToolTf(const Arm& arm, const Joints& q) {
  const Tool t = arm.Forward(q);
  tf2::Quaternion r;
  r.setRPY(0.0, t.pitch, t.yaw);
  return tf2::Transform(r, Vec(t.position));
}

inline double YawOf(const tf2::Quaternion& q) {
  double roll = 0.0;
  double pitch = 0.0;
  double yaw = 0.0;
  tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);
  return yaw;
}

inline double CanonicalAxis(double a) {
  a = std::remainder(a, kPi);
  if (a <= -kPi / 2.0) a += kPi;
  if (a > kPi / 2.0) a -= kPi;
  return a;
}

inline tf2::Vector3 AxisVec(double yaw) { return tf2::Vector3(std::cos(yaw), std::sin(yaw), 0.0); }

inline tf2::Transform Upright(const tf2::Vector3& p, double yaw) {
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  return tf2::Transform(q, p);
}

inline tf2::Transform SidePose(const tf2::Vector3& center, double axis_yaw, double length) {
  const double yaw = CanonicalAxis(axis_yaw);
  tf2::Quaternion q;
  q.setRPY(0.0, kPi / 2.0, yaw);
  return tf2::Transform(q, center - AxisVec(yaw) * (length / 2.0));
}

inline tf2::Transform DefaultMount() {
  tf2::Quaternion mount;
  mount.setRPY(0.0, 30.0 * kDeg, 0.0);
  tf2::Quaternion optical;
  optical.setRPY(-kPi / 2.0, 0.0, -kPi / 2.0);
  return tf2::Transform(mount * optical, tf2::Vector3(-0.0780, 0.0325, 0.0636));
}

inline std::optional<tf2::Transform> Lookup(tf2_ros::Buffer& tf, const std::string& target, const std::string& source,
                                            double timeout) {
  try {
    const auto s = tf.lookupTransform(target, source, tf2::TimePointZero, tf2::durationFromSec(timeout));
    tf2::Transform t;
    tf2::fromMsg(s.transform, t);
    return t;
  } catch (const tf2::TransformException&) {
    return std::nullopt;
  }
}

inline double Travel(const Joints& a, const Joints& b) {
  double d = 0.0;
  for (int i = 0; i < 4; ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}

inline double Deg(double rad) { return rad / kDeg; }

inline double Horizontal(const tf2::Vector3& a, const tf2::Vector3& b) { return std::hypot(a.x() - b.x(), a.y() - b.y()); }

inline double SegmentDistance(const tf2::Vector3& a, const tf2::Vector3& b, const tf2::Vector3& c) {
  const tf2::Vector3 ab = b - a;
  const double t = std::clamp((c - a).dot(ab) / std::max(ab.length2(), 1e-12), 0.0, 1.0);
  return (a + ab * t - c).length();
}

inline bool SegmentHitsBody(const tf2::Vector3& a, const tf2::Vector3& b) {
  double t0 = 0.0;
  double t1 = 1.0;
  for (int k = 0; k < 3; ++k) {
    const double lo = kBodyMin[k] - kBodyPad;
    const double hi = kBodyMax[k] + kBodyPad;
    const double d = b[k] - a[k];
    if (std::abs(d) < 1e-12) {
      if (a[k] < lo || a[k] > hi) return false;
      continue;
    }
    double u = (lo - a[k]) / d;
    double v = (hi - a[k]) / d;
    if (u > v) std::swap(u, v);
    t0 = std::max(t0, u);
    t1 = std::min(t1, v);
    if (t0 > t1) return false;
  }
  return true;
}

inline double PartGap(const Model& m, const Part& p, const tf2::Vector3& c) {
  const double radial = Horizontal(c, m.bottom) - m.Radius(p);
  const double z0 = m.bottom.z() + p.h - p.sz / 2.0;
  const double z1 = m.bottom.z() + p.h + p.sz / 2.0;
  const double vertical = std::max(z0 - c.z(), c.z() - z1);
  if (radial <= 0.0 && vertical <= 0.0) return std::max(radial, vertical);
  return std::hypot(std::max(radial, 0.0), std::max(vertical, 0.0));
}

inline double CylinderGap(const tf2::Vector3& center, const tf2::Vector3& axis, double radius, double length,
                          const tf2::Vector3& c) {
  const tf2::Vector3 d = c - center;
  const double along = d.dot(axis);
  const double perp = (d - axis * along).length();
  const double radial = perp - radius;
  const double axial = std::abs(along) - length / 2.0;
  if (radial <= 0.0 && axial <= 0.0) return std::max(radial, axial);
  return std::hypot(std::max(radial, 0.0), std::max(axial, 0.0));
}

inline double DiskGap(const tf2::Vector3& bottom, double radius, double height, const tf2::Vector3& c) {
  const double radial = Horizontal(c, bottom) - radius;
  const double vertical = std::max(bottom.z() - c.z(), c.z() - (bottom.z() + height));
  if (radial <= 0.0 && vertical <= 0.0) return std::max(radial, vertical);
  return std::hypot(std::max(radial, 0.0), std::max(vertical, 0.0));
}

inline double ObjectGap(const Model& m, const tf2::Vector3& c) {
  double gap = 1e9;
  if (m.check_upright) {
    for (const auto& part : m.parts) gap = std::min(gap, PartGap(m, part, c));
  }
  if (m.can_lie && m.check_side) {
    const double r = m.Radius(m.parts[0]);
    const double l = m.parts[0].sz;
    if (m.side_known) {
      gap = std::min(gap, CylinderGap(m.side_center, AxisVec(m.side_yaw), r, l, c));
    } else {
      gap = std::min(gap, DiskGap(m.bottom, std::hypot(l / 2.0, r), 2.0 * r, c));
    }
  }
  return gap;
}

inline std::vector<tf2::Vector3> Extent(const Model& m) {
  std::vector<tf2::Vector3> out;
  if (m.check_upright) {
    for (const auto& p : m.parts) {
      const double r = m.Radius(p);
      for (double z : {p.h - p.sz / 2.0, p.h + p.sz / 2.0}) {
        for (int k = 0; k < 8; ++k) {
          const double a = m.yaw + k * kPi / 4.0;
          out.push_back(m.bottom + tf2::Vector3(r * std::cos(a), r * std::sin(a), z));
        }
      }
    }
  }
  if (m.can_lie && m.check_side) {
    const double r = m.Radius(m.parts[0]);
    const double l = m.parts[0].sz;
    if (m.side_known) {
      const tf2::Vector3 u = AxisVec(m.side_yaw);
      const tf2::Vector3 v(-u.y(), u.x(), 0.0);
      const tf2::Vector3 w(0.0, 0.0, 1.0);
      for (double s : {-l / 2.0, l / 2.0}) {
        for (int k = 0; k < 8; ++k) {
          const double a = k * kPi / 4.0;
          out.push_back(m.side_center + u * s + v * (r * std::cos(a)) + w * (r * std::sin(a)));
        }
      }
      out.push_back(m.side_center);
    } else {
      const double er = std::hypot(l / 2.0, r);
      for (double z : {0.0, 2.0 * r}) {
        for (int k = 0; k < 8; ++k) {
          const double a = k * kPi / 4.0;
          out.push_back(m.bottom + tf2::Vector3(er * std::cos(a), er * std::sin(a), z));
        }
      }
    }
  }
  out.push_back(m.Aim());
  return out;
}

inline std::optional<View> Evaluate(const Arm& arm, const Model& m, const tf2::Transform& mount, const Joints& q,
                                    const std::vector<tf2::Vector3>& extent) {
  const tf2::Transform cam = ToolTf(arm, q) * mount;
  const tf2::Transform inv = cam.inverse();
  const double tw = std::tan(kHalfWidth - kFovMargin);
  const double th = std::tan(kHalfHeight - kFovMargin);
  for (const auto& p : extent) {
    const tf2::Vector3 l = inv * p;
    if (l.z() < kNear || l.z() > kFar || std::abs(l.x()) > tw * l.z() || std::abs(l.y()) > th * l.z()) {
      return std::nullopt;
    }
  }
  const tf2::Vector3 eye = cam.getOrigin();
  for (const auto& s : arm.Spheres(q, kFinger)) {
    const tf2::Vector3 c = Vec(s.center);
    if (s.center.z - s.radius < kFloorClear) return std::nullopt;
    if (ObjectGap(m, c) - s.radius < kObjectClear) return std::nullopt;
    if ((c - eye).length() < s.radius + kSelfClear) continue;
    for (const auto& p : extent) {
      if (SegmentDistance(eye, p, c) < s.radius) return std::nullopt;
    }
  }
  for (const auto& p : extent) {
    if (SegmentHitsBody(eye, p)) return std::nullopt;
  }
  const tf2::Vector3 aim = m.Aim();
  const tf2::Vector3 ray = eye - aim;
  View v;
  v.q = q;
  v.camera = eye;
  v.range = ray.length();
  v.elevation = std::asin(std::clamp(ray.z() / v.range, -1.0, 1.0));
  v.side = std::remainder(std::atan2(ray.y(), ray.x()) - arm.Azimuth(Pt(aim)) - kPi, 2.0 * kPi);
  v.off = cam.getBasis().getColumn(2).angle(aim - eye);
  return v;
}

inline std::vector<View> Generate(const Arm& arm, const Model& m, const tf2::Transform& mount, double tilt) {
  const auto extent = Extent(m);
  const tf2::Vector3 aim = m.Aim();
  const double back = arm.Azimuth(Pt(aim)) + kPi;
  const tf2::Vector3 offset = mount.getOrigin();
  std::vector<View> out;
  for (double side : kSides) {
    for (double elevation : kElevations) {
      for (double range : kRanges) {
        const double psi = back + side;
        const tf2::Vector3 eye =
            aim + tf2::Vector3(range * std::cos(elevation) * std::cos(psi), range * std::cos(elevation) * std::sin(psi),
                               range * std::sin(elevation));
        for (double step : kPitchSteps) {
          const double pitch = elevation - tilt + step;
          tf2::Vector3 tool = eye;
          for (int k = 0; k < 4; ++k) {
            tf2::Quaternion r;
            r.setRPY(0.0, pitch, arm.Azimuth(Pt(tool)));
            tool = eye - tf2::quatRotate(r, offset);
          }
          const auto q = arm.Solve(Pt(tool), pitch);
          if (!q) continue;
          if (auto v = Evaluate(arm, m, mount, *q, extent)) out.push_back(*v);
        }
      }
    }
  }
  return out;
}

inline bool Agree(bool side_a, const tf2::Vector3& pa, double ya, bool side_b, const tf2::Vector3& pb, double yb,
                  const Model& m) {
  if (side_a != side_b) return false;
  if (Horizontal(pa, pb) > kPosTol || std::abs(pa.z() - pb.z()) > kHeightTol) return false;
  if (side_a) return std::abs(std::remainder(ya - yb, kPi)) <= kYawTol;
  return m.round || std::abs(std::remainder(ya - yb, m.period)) <= kYawTol;
}

inline Fused Fuse(const std::vector<Shot>& shots, const std::vector<size_t>& idx, const Model& m) {
  const bool side = shots[idx[0]].side;
  const double period = side ? kPi : m.period;
  const double k = 2.0 * kPi / period;
  tf2::Vector3 sum(0.0, 0.0, 0.0);
  double w = 0.0;
  double c = 0.0;
  double s = 0.0;
  for (size_t i : idx) {
    const Shot& o = shots[i];
    sum += o.pos * o.weight;
    w += o.weight;
    c += o.weight * std::cos(k * o.yaw);
    s += o.weight * std::sin(k * o.yaw);
  }
  Fused f;
  f.side = side;
  f.members = idx;
  f.weight = w;
  f.pos = sum / w;
  if (side) {
    f.yaw = CanonicalAxis(std::atan2(s, c) / k);
  } else {
    f.yaw = m.round ? m.origin_yaw : m.origin_yaw + std::remainder(std::atan2(s, c) / k - m.origin_yaw, m.period);
  }
  return f;
}

inline std::optional<Fused> Consensus(const std::vector<Shot>& shots, const Model& m) {
  std::optional<Fused> best;
  for (size_t i = 0; i < shots.size(); ++i) {
    std::vector<size_t> members;
    for (size_t j = 0; j < shots.size(); ++j) {
      if (Agree(shots[i].side, shots[i].pos, shots[i].yaw, shots[j].side, shots[j].pos, shots[j].yaw, m)) {
        members.push_back(j);
      }
    }
    const Fused first = Fuse(shots, members, m);
    std::vector<size_t> kept;
    for (size_t j : members) {
      if (Agree(first.side, first.pos, first.yaw, shots[j].side, shots[j].pos, shots[j].yaw, m)) kept.push_back(j);
    }
    if (kept.size() < 2) continue;
    Fused f = Fuse(shots, kept, m);
    const tf2::Vector3 aim = f.side ? f.pos : f.pos + tf2::Vector3(0.0, 0.0, m.top / 2.0);
    bool distinct = false;
    for (size_t a = 0; a < kept.size(); ++a) {
      for (size_t b = a + 1; b < kept.size(); ++b) {
        const tf2::Vector3& ca = shots[kept[a]].camera;
        const tf2::Vector3& cb = shots[kept[b]].camera;
        const double angle = (ca - aim).angle(cb - aim);
        const double baseline = (ca - cb).length();
        if (angle >= kMinSeparation && baseline >= kMinBaseline) {
          distinct = true;
          f.separation = std::max(f.separation, angle);
          f.baseline = std::max(f.baseline, baseline);
        }
      }
    }
    if (!distinct) continue;
    if (!best || f.members.size() > best->members.size() ||
        (f.members.size() == best->members.size() && f.weight > best->weight)) {
      best = f;
    }
  }
  return best;
}

}

inline bool Survey(rclcpp::Node& node, tf2_ros::Buffer& tf,
                   rclcpp::Client<astra_interfaces::srv::Observe>::SharedPtr client, const astra::Arm& arm,
                   const astra::Joints& initial, const astra_interfaces::srv::Observe::Request& model,
                   const std::function<bool(const astra::Joints&, std::string&)>& move,
                   const std::function<std::string()>& abort, geometry_msgs::msg::PoseStamped& result,
                   std::string& why) {
  using namespace views;
  using namespace std::chrono_literals;
  const auto log = node.get_logger();
  const std::string frame = model.seed.header.frame_id;
  if (frame.empty()) {
    why = "observe seed has no frame";
    return false;
  }
  if (model.sizes.empty() || model.sizes.size() != model.heights.size()) {
    why = "object model needs one height per part size";
    return false;
  }

  Model m;
  m.round = model.round_object;
  bool square = true;
  for (size_t i = 0; i < model.sizes.size(); ++i) {
    const auto& s = model.sizes[i];
    const double h = model.heights[i];
    if (!(s.x > 0.0 && s.y > 0.0 && s.z > 0.0) || !std::isfinite(h)) {
      why = "object part sizes must be positive and heights finite";
      return false;
    }
    m.parts.push_back({s.x, s.y, s.z, h});
    m.top = std::max(m.top, h + s.z / 2.0);
    square = square && std::abs(s.x - s.y) <= 0.05 * std::max(s.x, s.y);
  }
  m.period = square ? kPi / 2.0 : kPi;
  m.can_lie = m.round && m.parts.size() == 1;
  m.check_upright = true;
  m.check_side = m.can_lie;

  tf2::Transform base = tf2::Transform::getIdentity();
  if (const auto ee = Lookup(tf, frame, kToolFrame, 1.0)) {
    const tf2::Transform d = *ee * ToolTf(arm, initial).inverse();
    base = Upright(d.getOrigin(), YawOf(d.getRotation()));
  } else {
    RCLCPP_WARN(log, "survey: no TF %s -> %s, using %s as the arm base frame", frame.c_str(), kToolFrame.c_str(),
                frame.c_str());
  }
  const tf2::Transform to_arm = base.inverse();

  tf2::Transform mount = DefaultMount();
  if (const auto t = Lookup(tf, kToolFrame, kCameraFrame, 1.0)) {
    mount = *t;
  } else {
    RCLCPP_WARN(log, "survey: no static TF %s -> %s, using the waffle.urdf wrist mount", kToolFrame.c_str(),
                kCameraFrame.c_str());
  }
  const tf2::Vector3 axis = mount.getBasis().getColumn(2);
  const double tilt = std::atan2(-axis.z(), std::hypot(axis.x(), axis.y()));

  tf2::Transform seed;
  tf2::fromMsg(model.seed.pose, seed);
  const tf2::Transform seed_arm = to_arm * seed;
  m.bottom = seed_arm.getOrigin();
  m.seed_pos = m.bottom;
  m.yaw = YawOf(seed_arm.getRotation());
  m.origin_yaw = m.yaw;
  const Model origin = m;

  const auto in_seed = [&](const tf2::Vector3& v) { return base * v; };
  const auto ray_text = [&](const tf2::Vector3& camera, const tf2::Vector3& aim) {
    const tf2::Vector3 r = camera - aim;
    const tf2::Vector3 c = in_seed(camera);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "ray az %.1f el %.1f deg range %.0f mm, camera (%.3f, %.3f, %.3f)",
                  Deg(std::atan2(r.y(), r.x()) + YawOf(base.getRotation())),
                  Deg(std::asin(std::clamp(r.z() / r.length(), -1.0, 1.0))), r.length() * 1000.0, c.x(), c.y(), c.z());
    return std::string(buf);
  };

  if (!client->wait_for_service(2s)) {
    why = std::string("observe service unavailable: ") + client->get_service_name();
    return false;
  }
  RCLCPP_INFO(log, "survey: seed (%.3f, %.3f, %.3f) yaw %.1f deg in %s, %zu parts, top %.0f mm, %s, camera tilt %.1f deg",
              model.seed.pose.position.x, model.seed.pose.position.y, model.seed.pose.position.z,
              Deg(YawOf(seed.getRotation())), frame.c_str(), m.parts.size(), m.top * 1000.0,
              m.can_lie ? "round single-cylinder (upright or lying)"
                        : (m.round ? "round (yaw unobservable)"
                                   : (square ? "square (yaw period 90 deg)" : "box (yaw period 180 deg)")),
              Deg(tilt));

  std::vector<Shot> shots;
  std::vector<tf2::Vector3> visited;
  std::vector<std::pair<Joints, tf2::Vector3>> failed;
  Joints current = initial;
  std::string last = "no reachable unobstructed camera view of the object";
  int views = 0;
  int moves = 0;

  while (views < kMaxViews && moves < kMaxMoves) {
    if (why = abort(); !why.empty()) return false;
    const tf2::Vector3 aim = m.Aim();
    std::vector<View> pool;
    const auto candidates = Generate(arm, m, mount, tilt);
    for (View v : candidates) {
      if (visited.empty() && std::none_of(candidates.begin(), candidates.end(), [&](const View& other) {
            return (v.camera - other.camera).length() >= kPlanBaseline &&
                   (v.camera - aim).angle(other.camera - aim) >= kPlanSeparation;
          })) continue;
      if (std::any_of(failed.begin(), failed.end(), [&](const auto& f) {
            return Travel(f.first, v.q) < kFailedJoints || (f.second - v.camera).length() < kFailedCamera;
          })) {
        continue;
      }
      v.cost = v.off + 0.8 * std::abs(v.range - kRange) / kRange + 0.1 * Travel(current, v.q);
      if (visited.empty()) {
        v.cost += 0.6 * std::abs(v.elevation - kFirstElevation);
      } else {
        double separation = kPi;
        double baseline = 1e9;
        for (const auto& c : visited) {
          separation = std::min(separation, (v.camera - aim).angle(c - aim));
          baseline = std::min(baseline, (v.camera - c).length());
        }
        if (separation < kPlanSeparation || baseline < kPlanBaseline) continue;
        v.cost -= std::min(separation, 35.0 * kDeg) + 2.0 * std::min(baseline, 0.1);
      }
      pool.push_back(v);
    }
    if (pool.empty()) {
      last = shots.empty() ? last : "no further distinct reachable view of the object";
      break;
    }
    std::sort(pool.begin(), pool.end(), [](const View& a, const View& b) { return a.cost < b.cost; });
    RCLCPP_INFO(log, "survey: %zu candidate views around (%.3f, %.3f, %.3f)", pool.size(), in_seed(aim).x(),
                in_seed(aim).y(), in_seed(aim).z());

    std::optional<View> chosen;
    for (size_t k = 0; k < pool.size() && k < static_cast<size_t>(kTries) && moves < kMaxMoves && !chosen; ++k) {
      const View& v = pool[k];
      ++moves;
      RCLCPP_INFO(log, "survey view %d requested: %s, side %.1f deg, off-axis %.1f deg, joints [%.3f %.3f %.3f %.3f]",
                  views + 1, ray_text(v.camera, aim).c_str(), Deg(v.side), Deg(v.off), v.q[0], v.q[1], v.q[2],
                  v.q[3]);
      std::string reason;
      if (move(v.q, reason)) {
        chosen = v;
        break;
      }
      if (why = abort(); !why.empty()) return false;
      failed.push_back({v.q, v.camera});
      last = "view move failed: " + reason;
      RCLCPP_WARN(log, "survey view %d: %s", views + 1, last.c_str());
    }
    if (!chosen) continue;
    current = chosen->q;
    ++views;

    const auto clock = node.get_clock();
    const rclcpp::Time settled = clock->now();
    const auto wall = Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(kFlushWall));
    while ((clock->now() - settled).seconds() < kFlush) {
      if (why = abort(); !why.empty()) return false;
      if (Steady::now() > wall) {
        why = "clock did not advance while flushing the camera pipeline";
        return false;
      }
      std::this_thread::sleep_for(10ms);
    }

    tf2::Vector3 camera = chosen->camera;
    std::optional<tf2::Vector3> measured;
    if (const auto t = Lookup(tf, frame, kCameraFrame, 0.5)) measured = to_arm * t->getOrigin();

    auto request = std::make_shared<Observe::Request>(model);
    request->seed.header.stamp = node.now();
    tf2::toMsg(base * Upright(m.seed_pos, m.round ? m.origin_yaw : m.yaw), request->seed.pose);
    auto pending = client->async_send_request(request);
    const auto deadline =
        Steady::now() + std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(kObserveTimeout));
    bool timed_out = false;
    while (pending.future.wait_for(20ms) != std::future_status::ready) {
      if (why = abort(); !why.empty()) {
        client->remove_pending_request(pending.request_id);
        return false;
      }
      if (Steady::now() > deadline) {
        client->remove_pending_request(pending.request_id);
        timed_out = true;
        break;
      }
    }
    visited.push_back(measured ? *measured : chosen->camera);
    if (timed_out) {
      last = "observe timed out";
      RCLCPP_WARN(log, "survey view %d rejected: %s", views, last.c_str());
      continue;
    }
    const auto res = pending.future.get();

    std::string reject;
    Shot shot;
    if (!res) {
      reject = "observe returned no response";
    } else if (!res->success) {
      reject = "observe failed: " + res->message;
    } else if (!res->pose.header.frame_id.empty() && res->pose.header.frame_id != frame) {
      reject = "observe answered in " + res->pose.header.frame_id + ", expected " + frame;
    } else if (res->points < kMinPoints) {
      reject = "only " + std::to_string(res->points) + " object points";
    } else if (!std::isfinite(res->residual) || res->residual > kMaxResidual) {
      reject = "fit residual " + std::to_string(res->residual * 1000.0) + " mm";
    } else {
      const auto& pq = res->pose.pose.position;
      const auto& oq = res->pose.pose.orientation;
      const double qn2 = oq.x * oq.x + oq.y * oq.y + oq.z * oq.z + oq.w * oq.w;
      if (!std::isfinite(pq.x) || !std::isfinite(pq.y) || !std::isfinite(pq.z) ||
          !std::isfinite(oq.x) || !std::isfinite(oq.y) || !std::isfinite(oq.z) || !std::isfinite(oq.w) ||
          !(qn2 > 1e-12) ||
          !std::isfinite(res->camera.x) || !std::isfinite(res->camera.y) || !std::isfinite(res->camera.z)) {
        reject = "observe returned non-finite values";
      } else {
        tf2::Quaternion q(oq.x, oq.y, oq.z, oq.w);
        q.normalize();
        const tf2::Transform local = to_arm * tf2::Transform(q, tf2::Vector3(pq.x, pq.y, pq.z));
        const tf2::Vector3 seen = to_arm * tf2::Vector3(res->camera.x, res->camera.y, res->camera.z);
        const tf2::Vector3 z_axis = local.getBasis().getColumn(2).normalized();
        shot.pos = local.getOrigin();
        shot.residual = res->residual;
        shot.points = res->points;
        shot.weight = 1.0 / (res->residual * res->residual + 1e-6);
        if (z_axis.z() >= std::cos(kMaxTilt)) {
          shot.side = false;
          shot.yaw = m.round ? origin.origin_yaw : YawOf(local.getRotation());
          if (Horizontal(shot.pos, origin.bottom) > kMaxShift ||
              std::abs(shot.pos.z() - origin.bottom.z()) > kMaxDrop) {
            reject = "estimate is " + std::to_string(static_cast<int>(Horizontal(shot.pos, origin.bottom) * 1000.0)) +
                     " mm from the seed";
          }
        } else if (m.can_lie && std::abs(z_axis.z()) <= std::sin(kMaxTilt)) {
          shot.side = true;
          shot.yaw = CanonicalAxis(std::atan2(z_axis.y(), z_axis.x()));
          const double r = m.Radius(m.parts[0]);
          if (Horizontal(shot.pos, origin.bottom) > kMaxShift) {
            reject = "side center is " + std::to_string(static_cast<int>(Horizontal(shot.pos, origin.bottom) * 1000.0)) +
                     " mm from the seed";
          } else if (std::abs(shot.pos.z() - (origin.bottom.z() + r)) > kMaxDrop) {
            reject = "side center height is " +
                     std::to_string(static_cast<int>((shot.pos.z() - (origin.bottom.z() + r)) * 1000.0)) +
                     " mm from expected";
          }
        } else {
          reject = m.can_lie ? "estimate is neither upright nor horizontal" : "estimate is not upright";
        }
        if (reject.empty()) {
          if (measured && (*measured - chosen->camera).length() > kReachTol) {
            reject = "camera is " + std::to_string(static_cast<int>((*measured - chosen->camera).length() * 1000.0)) +
                     " mm from the planned view";
          } else if (measured && (seen - *measured).length() > kCameraTol) {
            reject = "observed camera center is " +
                     std::to_string(static_cast<int>((seen - *measured).length() * 1000.0)) + " mm from TF";
          } else if (!measured && (seen - chosen->camera).length() > kReachTol) {
            reject = "observed camera center is " +
                     std::to_string(static_cast<int>((seen - chosen->camera).length() * 1000.0)) +
                     " mm from the planned view";
          } else {
            camera = measured ? *measured : seen;
            const tf2::Vector3 shot_aim = shot.side ? shot.pos : shot.pos + tf2::Vector3(0.0, 0.0, m.top / 2.0);
            const double range = (camera - shot_aim).length();
            if (range < kNear || range > kFar) reject = "estimate is outside the depth range of the view";
          }
        }
      }
    }
    if (!reject.empty()) {
      last = reject;
      RCLCPP_WARN(log, "survey view %d rejected: %s", views, reject.c_str());
      continue;
    }
    shot.camera = camera;
    visited.back() = camera;
    shots.push_back(shot);
    const tf2::Vector3 fit = in_seed(shot.pos);
    const double yaw_frame = shot.side ? CanonicalAxis(shot.yaw + YawOf(base.getRotation()))
                                       : shot.yaw + YawOf(base.getRotation());
    if (shot.side) {
      RCLCPP_INFO(log, "survey view %d accepted (side): %s, center (%.3f, %.3f, %.3f) axis %.1f deg, residual %.1f mm, %u points",
                  views, ray_text(camera, shot.pos).c_str(), fit.x(), fit.y(), fit.z(), Deg(yaw_frame),
                  shot.residual * 1000.0, shot.points);
    } else {
      RCLCPP_INFO(log, "survey view %d accepted: %s, fit (%.3f, %.3f, %.3f) yaw %.1f deg, residual %.1f mm, %u points",
                  views, ray_text(camera, shot.pos + tf2::Vector3(0.0, 0.0, m.top / 2.0)).c_str(), fit.x(), fit.y(),
                  fit.z(), Deg(yaw_frame), shot.residual * 1000.0, shot.points);
    }

    if (Consensus(shots, m)) break;
    if (m.can_lie) {
      bool has_up = false;
      bool has_side = false;
      Shot last_up;
      Shot last_side;
      for (const auto& s : shots) {
        if (s.side) {
          has_side = true;
          last_side = s;
        } else {
          has_up = true;
          last_up = s;
        }
      }
      m.check_upright = has_up;
      m.check_side = has_side;
      m.side_known = has_side;
      if (has_up) m.bottom = last_up.pos;
      if (has_side) {
        m.side_center = last_side.pos;
        m.side_yaw = last_side.yaw;
      }
      const double r = m.Radius(m.parts[0]);
      m.seed_pos = shot.side ? tf2::Vector3(shot.pos.x(), shot.pos.y(), shot.pos.z() - r) : shot.pos;
      m.yaw = m.origin_yaw;
      if (has_up && has_side) {
        m.aim_point = 0.5 * (last_up.pos + tf2::Vector3(0.0, 0.0, m.top / 2.0) + last_side.pos);
      }
    } else {
      m.bottom = shot.pos;
      m.seed_pos = shot.pos;
      m.yaw = m.round ? m.origin_yaw : shot.yaw;
    }
  }

  const auto fused = Consensus(shots, m);
  if (!fused) {
    why = "survey found no two agreeing views at least " + std::to_string(static_cast<int>(Deg(kMinSeparation))) +
          " deg and " + std::to_string(static_cast<int>(kMinBaseline * 1000.0)) + " mm apart (" +
          std::to_string(shots.size()) + " accepted of " + std::to_string(views) + " views): " + last;
    RCLCPP_WARN(log, "survey failed: %s", why.c_str());
    return false;
  }

  result.header.frame_id = frame;
  result.header.stamp = node.now();
  if (fused->side) {
    const tf2::Vector3 center_frame = base * fused->pos;
    const double axis_frame = CanonicalAxis(fused->yaw + YawOf(base.getRotation()));
    const tf2::Transform out = SidePose(center_frame, axis_frame, m.parts[0].sz);
    tf2::toMsg(out, result.pose);
    RCLCPP_INFO(log,
                "survey fused %zu of %zu views (side): center (%.3f, %.3f, %.3f) axis %.1f deg bottom (%.3f, %.3f, %.3f) "
                "in %s, separation %.1f deg, baseline %.0f mm",
                fused->members.size(), shots.size(), center_frame.x(), center_frame.y(), center_frame.z(),
                Deg(axis_frame), out.getOrigin().x(), out.getOrigin().y(), out.getOrigin().z(), frame.c_str(),
                Deg(fused->separation), fused->baseline * 1000.0);
  } else {
    const tf2::Transform out = base * Upright(fused->pos, fused->yaw);
    tf2::toMsg(out, result.pose);
    RCLCPP_INFO(log,
                "survey fused %zu of %zu views: bottom (%.3f, %.3f, %.3f) yaw %.1f deg%s in %s, separation %.1f deg, "
                "baseline %.0f mm",
                fused->members.size(), shots.size(), out.getOrigin().x(), out.getOrigin().y(), out.getOrigin().z(),
                Deg(YawOf(out.getRotation())), m.round ? " (seed, round)" : "", frame.c_str(), Deg(fused->separation),
                fused->baseline * 1000.0);
  }
  return true;
}

}
