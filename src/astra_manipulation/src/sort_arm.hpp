#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "arm.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "moveit_msgs/msg/collision_object.hpp"
#include "shape_msgs/msg/solid_primitive.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/LinearMath/Vector3.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace astra {

using CollisionObject = moveit_msgs::msg::CollisionObject;
using Pose = geometry_msgs::msg::Pose;
using Primitive = shape_msgs::msg::SolidPrimitive;

inline constexpr double kInf = std::numeric_limits<double>::infinity();

struct Box {
  std::string id;
  Pose pose;
  double sx = 0.0;
  double sy = 0.0;
  double sz = 0.0;
  bool round = false;
};

struct Solid {
  std::string id;
  tf2::Transform pose;
  uint8_t type = Primitive::BOX;
  std::vector<double> dims;
};

struct Margin {
  double gap = kInf;
  std::string what;
};

struct HeldObject {
  std::string object_id;
  std::vector<Solid> rel_solids;
  double contact_finger = 0.0;
  double min_finger = 0.0;
  double grasp_finger = 0.0;
  Joints lift_joints{};
};

struct BinRegion {
  tf2::Transform pose = tf2::Transform::getIdentity();
  double floor_z = 0.003;
  double lip_top_z = 0.025;
  double wall_top_z = 0.160;
  double inner_half_x = 0.095;
  double inner_half_y = 0.120;
  bool has_walls = false;
};

inline Point Add(const Point& a, const Point& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

inline std::string Mm(double m) { return std::to_string(static_cast<int>(std::lround(m * 1000.0))) + " mm"; }

template <typename... A>
inline std::string Format(const char* f, A... a) {
  char text[256];
  std::snprintf(text, sizeof(text), f, a...);
  return text;
}

inline std::string Text(const Margin& m) { return Format("%s at %+.1f mm from its margin", m.what.c_str(), m.gap * 1e3); }

inline double MaxDiff(const Joints& a, const Joints& b) {
  double d = 0.0;
  for (int i = 0; i < 4; ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}

inline Pose MakePose(const Point& p, double yaw) {
  Pose pose;
  pose.position.x = p.x;
  pose.position.y = p.y;
  pose.position.z = p.z;
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  pose.orientation = tf2::toMsg(q);
  return pose;
}

inline double Yaw(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

inline tf2::Transform ToTf(const Pose& p) {
  tf2::Transform t;
  tf2::fromMsg(p, t);
  return t;
}

inline tf2::Vector3 Vec(const Point& p) { return tf2::Vector3(p.x, p.y, p.z); }

inline tf2::Vector3 Vec(const geometry_msgs::msg::Point& p) { return tf2::Vector3(p.x, p.y, p.z); }

inline tf2::Transform ToolTfFor(const Arm& arm, const Joints& q) {
  const Tool t = arm.Forward(q);
  tf2::Quaternion r;
  r.setRPY(0.0, t.pitch, t.yaw);
  return tf2::Transform(r, Vec(t.position));
}

inline Solid ToSolid(const Box& b) {
  if (b.round) return {b.id, ToTf(b.pose), Primitive::CYLINDER, {b.sz, b.sx / 2.0}};
  return {b.id, ToTf(b.pose), Primitive::BOX, {b.sx, b.sy, b.sz}};
}

inline std::vector<Solid> ToSolids(const CollisionObject& o) {
  std::vector<Solid> out;
  for (size_t i = 0; i < o.primitives.size(); ++i) {
    const auto& p = o.primitives[i];
    const size_t need = p.type == Primitive::BOX ? 3 : p.type == Primitive::CYLINDER ? 2 : 1;
    if ((p.type != Primitive::BOX && p.type != Primitive::CYLINDER && p.type != Primitive::SPHERE) ||
        p.dimensions.size() < need) {
      continue;
    }
    tf2::Transform local = tf2::Transform::getIdentity();
    if (i < o.primitive_poses.size()) local = ToTf(o.primitive_poses[i]);
    out.push_back({o.id, ToTf(o.pose) * local, p.type, std::vector<double>(p.dimensions.begin(), p.dimensions.end())});
  }
  return out;
}

inline double Distance(const Solid& s, const tf2::Vector3& point) {
  const tf2::Vector3 l = s.pose.inverse() * point;
  if (s.type == Primitive::SPHERE) return l.length() - s.dims[0];
  std::vector<double> d;
  if (s.type == Primitive::CYLINDER) {
    d = {std::hypot(l.x(), l.y()) - s.dims[1], std::abs(l.z()) - s.dims[0] / 2.0};
  } else {
    d = {std::abs(l.x()) - s.dims[0] / 2.0, std::abs(l.y()) - s.dims[1] / 2.0, std::abs(l.z()) - s.dims[2] / 2.0};
  }
  double outside = 0.0;
  double inside = -kInf;
  for (double v : d) {
    outside += std::pow(std::max(v, 0.0), 2);
    inside = std::max(inside, v);
  }
  return std::sqrt(outside) + std::min(inside, 0.0);
}

inline double Support(const Solid& s, const tf2::Vector3& n) {
  const tf2::Matrix3x3& b = s.pose.getBasis();
  if (s.type == Primitive::SPHERE) return s.dims[0];
  if (s.type == Primitive::CYLINDER) {
    const double c = std::min(1.0, std::abs(n.dot(b.getColumn(2))));
    return c * s.dims[0] / 2.0 + s.dims[1] * std::sqrt(1.0 - c * c);
  }
  double out = 0.0;
  for (int i = 0; i < 3; ++i) out += std::abs(n.dot(b.getColumn(i))) * s.dims[i] / 2.0;
  return out;
}

inline double Gap(const Solid& box, const Solid& t) {
  if (t.type == Primitive::SPHERE) return Distance(box, t.pose.getOrigin()) - t.dims[0];
  const tf2::Matrix3x3& bb = box.pose.getBasis();
  const tf2::Matrix3x3& tb = t.pose.getBasis();
  std::vector<tf2::Vector3> axes;
  for (int i = 0; i < 3; ++i) axes.push_back(bb.getColumn(i));
  const bool round = t.type == Primitive::CYLINDER;
  for (int j = round ? 2 : 0; j < 3; ++j) {
    axes.push_back(tb.getColumn(j));
    for (int i = 0; i < 3; ++i) axes.push_back(bb.getColumn(i).cross(tb.getColumn(j)));
  }
  if (round) {
    const tf2::Vector3 a = tb.getColumn(2);
    for (int k = 0; k < 9; ++k) {
      tf2::Vector3 p = box.pose.getOrigin();
      if (k < 8) {
        p = box.pose * tf2::Vector3((k & 1 ? 0.5 : -0.5) * box.dims[0], (k & 2 ? 0.5 : -0.5) * box.dims[1],
                                    (k & 4 ? 0.5 : -0.5) * box.dims[2]);
      }
      const tf2::Vector3 v = p - t.pose.getOrigin();
      axes.push_back(v - a * v.dot(a));
    }
  }
  const tf2::Vector3 d = t.pose.getOrigin() - box.pose.getOrigin();
  double gap = -kInf;
  for (auto n : axes) {
    if (n.length2() < 1e-12) continue;
    n.normalize();
    gap = std::max(gap, std::abs(n.dot(d)) - Support(box, n) - Support(t, n));
  }
  return gap;
}

inline double Lowest(const Solid& s) {
  const tf2::Vector3 row = s.pose.getBasis().getRow(2);
  const double z = s.pose.getOrigin().z();
  if (s.type == Primitive::SPHERE) return z - s.dims[0];
  if (s.type == Primitive::CYLINDER) {
    return z - s.dims[0] / 2.0 * std::abs(row.z()) - s.dims[1] * std::sqrt(std::max(0.0, 1.0 - row.z() * row.z()));
  }
  return z - (s.dims[0] * std::abs(row.x()) + s.dims[1] * std::abs(row.y()) + s.dims[2] * std::abs(row.z())) / 2.0;
}

inline std::vector<Sphere> Cover(const Solid& s, double step) {
  if (s.type == Primitive::SPHERE) return {{{0.0, 0.0, 0.0}, s.dims[0]}};
  std::vector<Sphere> out;
  if (s.type == Primitive::CYLINDER) {
    const double h = s.dims[0];
    const int n = std::max(1, static_cast<int>(std::ceil(h / s.dims[1])));
    const double slice = h / n;
    for (int i = 0; i < n; ++i) {
      out.push_back({{0.0, 0.0, -h / 2.0 + (i + 0.5) * slice}, std::hypot(s.dims[1], slice / 2.0)});
    }
    return out;
  }
  int n[3];
  double c[3];
  for (int k = 0; k < 3; ++k) {
    n[k] = std::max(1, static_cast<int>(std::ceil(s.dims[k] / step)));
    c[k] = s.dims[k] / n[k];
  }
  const double r = 0.5 * std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
  for (int i = 0; i < n[0]; ++i) {
    for (int j = 0; j < n[1]; ++j) {
      for (int k = 0; k < n[2]; ++k) {
        out.push_back({{-s.dims[0] / 2.0 + (i + 0.5) * c[0], -s.dims[1] / 2.0 + (j + 0.5) * c[1],
                        -s.dims[2] / 2.0 + (k + 0.5) * c[2]},
                       r});
      }
    }
  }
  return out;
}

inline bool FinitePose(const Pose& p) {
  const auto& t = p.position;
  const auto& q = p.orientation;
  const double n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  return std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z) && std::isfinite(q.x) &&
         std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w) && n2 > 1e-12;
}

inline std::vector<Solid> RelativeSolids(const tf2::Transform& tool, const std::vector<Solid>& base_solids) {
  const tf2::Transform inv = tool.inverse();
  std::vector<Solid> out;
  out.reserve(base_solids.size());
  for (const auto& s : base_solids) {
    Solid rel = s;
    rel.pose = inv * s.pose;
    out.push_back(std::move(rel));
  }
  return out;
}

inline std::vector<Solid> TransformSolids(const tf2::Transform& tool, const std::vector<Solid>& rel_solids) {
  std::vector<Solid> out;
  out.reserve(rel_solids.size());
  for (const auto& s : rel_solids) {
    Solid moved = s;
    moved.pose = tool * s.pose;
    out.push_back(std::move(moved));
  }
  return out;
}

inline std::vector<std::vector<Sphere>> CoverSolids(const std::vector<Solid>& solids, double step) {
  std::vector<std::vector<Sphere>> out;
  out.reserve(solids.size());
  for (const auto& s : solids) out.push_back(Cover(s, step));
  return out;
}

inline double HeldLowest(const tf2::Transform& tool, const std::vector<Solid>& rel_solids) {
  double low = kInf;
  for (const auto& s : rel_solids) {
    Solid moved = s;
    moved.pose = tool * s.pose;
    low = std::min(low, Lowest(moved));
  }
  return low;
}

inline double HeldSolidGap(const tf2::Transform& tool, const std::vector<Solid>& rel_solids,
                           const std::vector<std::vector<Sphere>>& covers, const Solid& w) {
  double gap = kInf;
  for (size_t i = 0; i < rel_solids.size(); ++i) {
    const tf2::Transform pose = tool * rel_solids[i].pose;
    for (const auto& s : covers[i]) gap = std::min(gap, Distance(w, pose * Vec(s.center)) - s.radius);
  }
  return gap;
}

inline std::string CheckSweptHeld(const Arm& arm, const std::vector<Joints>& dense_path,
                                  const std::vector<Solid>& rel_solids,
                                  const std::vector<std::vector<Sphere>>& covers, const std::vector<Solid>& world,
                                  const std::vector<double>& limits, double min_floor_z,
                                  const std::string& floor_error, const std::string& hit_prefix) {
  for (const auto& q : dense_path) {
    const tf2::Transform tool = ToolTfFor(arm, q);
    if (HeldLowest(tool, rel_solids) < min_floor_z) return floor_error;
    for (size_t w = 0; w < world.size(); ++w) {
      if (HeldSolidGap(tool, rel_solids, covers, world[w]) < limits[w]) return hit_prefix + world[w].id;
    }
  }
  return "";
}

inline bool CalibratedClassParts(const std::string& observed_class, const std::string& id, const Pose& bottom_pose,
                                 std::vector<Box>& out, std::string& why) {
  if (!FinitePose(bottom_pose)) {
    why = "measured target pose has non-finite values or zero quaternion";
    return false;
  }
  struct PartSpec {
    double sx, sy, z0, z1;
  };
  bool round = false;
  std::vector<PartSpec> specs;
  if (observed_class == "can") {
    round = true;
    specs = {{0.053, 0.053, 0.0, 0.134}};
  } else if (observed_class == "pet") {
    round = true;
    specs = {{0.065, 0.065, 0.0, 0.160}, {0.044, 0.044, 0.160, 0.175}, {0.030, 0.030, 0.175, 0.210}};
  } else if (observed_class == "paper") {
    round = false;
    constexpr double kScale = 40.0 / 55.0;
    specs = {{0.055 * kScale, 0.055 * kScale, 0.0, 0.095 * kScale}};
  } else {
    why = "unknown observed_class '" + observed_class + "'";
    return false;
  }

  tf2::Quaternion q;
  tf2::fromMsg(bottom_pose.orientation, q);
  q.normalize();
  const tf2::Transform base_tf(q, Vec(bottom_pose.position));
  out.clear();
  for (const auto& p : specs) {
    Box b;
    b.id = id;
    tf2::toMsg(base_tf * tf2::Transform(tf2::Quaternion::getIdentity(), tf2::Vector3(0.0, 0.0, 0.5 * (p.z0 + p.z1))),
               b.pose);
    b.sx = p.sx;
    b.sy = p.sy;
    b.sz = p.z1 - p.z0;
    b.round = round;
    out.push_back(std::move(b));
  }
  return true;
}

inline std::optional<BinRegion> BuildBinRegion(const std::string& bin_id, const std::vector<Box>& world_boxes_in_base,
                                               const std::optional<Pose>& bin_center_in_base, std::string& why) {
  auto has_suffix = [](const std::string& id, const std::string& suffix) {
    return id.size() >= suffix.size() && id.compare(id.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  const Box* floor_box = nullptr;
  const Box* lip_box = nullptr;
  const Box* back_box = nullptr;
  const Box* left_box = nullptr;
  const Box* right_box = nullptr;
  const Box* whole_box = nullptr;
  const std::string prefix = bin_id.empty() ? std::string() : bin_id + "/";
  for (const auto& b : world_boxes_in_base) {
    if (!bin_id.empty() && b.id == bin_id) whole_box = &b;
    if (prefix.empty() || b.id.rfind(prefix, 0) != 0) continue;
    if (has_suffix(b.id, "/floor")) floor_box = &b;
    if (has_suffix(b.id, "/lip")) lip_box = &b;
    if (has_suffix(b.id, "/back")) back_box = &b;
    if (has_suffix(b.id, "/left")) left_box = &b;
    if (has_suffix(b.id, "/right")) right_box = &b;
  }

  if (!bin_center_in_base && !floor_box && !whole_box) {
    why = "place requires bin_center or known bin_id";
    return std::nullopt;
  }
  if (bin_center_in_base && !FinitePose(*bin_center_in_base)) {
    why = "bin_center has non-finite values or zero quaternion";
    return std::nullopt;
  }

  BinRegion region;
  double yaw = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double base_z = 0.0;
  if (floor_box) {
    region.has_walls = lip_box && back_box && left_box && right_box;
    region.floor_z = floor_box->pose.position.z + 0.5 * floor_box->sz;
    base_z = floor_box->pose.position.z - 0.5 * floor_box->sz;
    cx = floor_box->pose.position.x;
    cy = floor_box->pose.position.y;
    yaw = Yaw(floor_box->pose.orientation);
    if (lip_box) region.lip_top_z = lip_box->pose.position.z + 0.5 * lip_box->sz;
    if (back_box) region.wall_top_z = back_box->pose.position.z + 0.5 * back_box->sz;
    if (lip_box && back_box) {
      const double dx = lip_box->pose.position.x - back_box->pose.position.x;
      const double dy = lip_box->pose.position.y - back_box->pose.position.y;
      const double dist = std::hypot(dx, dy);
      if (dist > 0.05) {
        yaw = std::atan2(dy, dx);
        region.inner_half_x = std::max(0.04, 0.5 * (dist - 0.5 * (lip_box->sx + back_box->sx)));
      }
    }
    if (left_box && right_box) {
      const double dist = std::hypot(left_box->pose.position.x - right_box->pose.position.x,
                                     left_box->pose.position.y - right_box->pose.position.y);
      if (dist > 0.05) {
        region.inner_half_y = std::max(0.04, 0.5 * (dist - 0.5 * (left_box->sy + right_box->sy)));
      }
    }
  } else if (whole_box) {
    cx = whole_box->pose.position.x;
    cy = whole_box->pose.position.y;
    yaw = Yaw(whole_box->pose.orientation);
    region.floor_z = 0.003;
  }

  if (bin_center_in_base) {
    cx = bin_center_in_base->position.x;
    cy = bin_center_in_base->position.y;
    if (!floor_box) {
      const double pz = bin_center_in_base->position.z;
      base_z = pz < 0.02 ? pz : 0.0;
      region.floor_z = base_z + 0.003;
      const double c_yaw = Yaw(bin_center_in_base->orientation);
      const tf2::Vector3 x_axis(std::cos(c_yaw), std::sin(c_yaw), 0.0);
      const tf2::Vector3 to_robot(-cx, -cy, 0.0);
      yaw = x_axis.dot(to_robot) >= 0.0 ? c_yaw : std::atan2(-cy, -cx);
    }
  }
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  region.pose = tf2::Transform(q, tf2::Vector3(cx, cy, base_z));
  return region;
}

inline bool BinInteriorContains(const BinRegion& bin, const tf2::Transform& tool, const std::vector<Solid>& rel_solids,
                                const std::vector<std::vector<Sphere>>& covers, double wall_margin, double min_floor_z,
                                double max_drop_height, std::string& why) {
  const tf2::Transform bin_inv = bin.pose.inverse();
  const double bottom = HeldLowest(tool, rel_solids);
  if (bottom > bin.floor_z + max_drop_height) {
    why = Format("held bottom %.1f mm too high above support %.1f mm", bottom * 1e3, bin.floor_z * 1e3);
    return false;
  }
  for (size_t i = 0; i < rel_solids.size(); ++i) {
    Solid moved = rel_solids[i];
    moved.pose = tool * rel_solids[i].pose;
    const double low = Lowest(moved);
    if (low < min_floor_z) {
      why = Format("held bottom %.1f mm below floor limit %.1f mm", low * 1e3, min_floor_z * 1e3);
      return false;
    }
    for (const auto& s : covers[i]) {
      const tf2::Vector3 pt = bin_inv * (moved.pose * Vec(s.center));
      if (std::abs(pt.x()) + s.radius > bin.inner_half_x - wall_margin) {
        why = Format("held object x %.1f mm outside bin depth +/-%.1f mm", pt.x() * 1e3,
                     (bin.inner_half_x - wall_margin) * 1e3);
        return false;
      }
      if (std::abs(pt.y()) + s.radius > bin.inner_half_y - wall_margin) {
        why = Format("held object y %.1f mm outside bin width +/-%.1f mm", pt.y() * 1e3,
                     (bin.inner_half_y - wall_margin) * 1e3);
        return false;
      }
    }
  }
  return true;
}

inline std::pair<Point, double> HeldOffsets(double pitch, double yaw, const std::vector<Solid>& rel_solids) {
  tf2::Quaternion r;
  r.setRPY(0.0, pitch, yaw);
  const tf2::Transform tool_only(r, tf2::Vector3(0.0, 0.0, 0.0));
  double obj_rel_zmin = kInf;
  double cx = 0.0;
  double cy = 0.0;
  for (const auto& s : rel_solids) {
    Solid moved = s;
    moved.pose = tool_only * s.pose;
    obj_rel_zmin = std::min(obj_rel_zmin, Lowest(moved));
    cx += moved.pose.getOrigin().x();
    cy += moved.pose.getOrigin().y();
  }
  const double n = static_cast<double>(std::max<size_t>(1, rel_solids.size()));
  return {{cx / n, cy / n, 0.0}, -obj_rel_zmin};
}

inline std::vector<std::pair<double, Joints>> LookPoseCandidates(const Arm& arm, const tf2::Transform& mount,
                                                                 const Joints& current, double pitch_min,
                                                                 double pitch_max) {
  const tf2::Vector3 aim(0.22, 0.0, 0.04);
  std::vector<std::pair<double, Joints>> out;
  for (double x : {0.08, 0.10, 0.12, 0.14, 0.16}) {
    for (double z : {0.20, 0.22, 0.24, 0.26, 0.28}) {
      for (double pitch : {0.35, 0.45, 0.55, 0.65, 0.75, 0.85}) {
        if (pitch < pitch_min || pitch > pitch_max) continue;
        const auto q = arm.Solve({x, 0.0, z}, pitch);
        if (!q) continue;
        const tf2::Transform cam = ToolTfFor(arm, *q) * mount;
        const tf2::Vector3 eye = cam.getOrigin();
        const tf2::Vector3 axis = cam.getBasis().getColumn(2);
        if (eye.z() < 0.18 || axis.x() < 0.15 || axis.z() > -0.35) continue;
        const double hit_x = eye.x() + (aim.z() - eye.z()) / axis.z() * axis.x();
        if (hit_x < 0.16 || hit_x > 0.30) continue;
        const double dist = (aim - eye).length();
        if (dist < 0.17 || dist > 0.60) continue;
        const double off = axis.angle(aim - eye);
        if (off > 0.35) continue;
        const double score = off + 2.0 * std::abs(hit_x - aim.x()) + 0.05 * MaxDiff(current, *q);
        out.push_back({score, *q});
      }
    }
  }
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  return out;
}

struct JointPrediction {
  Joints measured{};
  Joints velocity{};
  Joints predicted{};
  double dt = 0.0;
};

inline std::optional<JointPrediction> PredictJointsBounded(const Joints& q, const Joints& v, const Joints& lower,
                                                           const Joints& upper, double latency, double lead,
                                                           double max_age, double max_horizon, double max_vel,
                                                           std::string& why) {
  if (!std::isfinite(latency) || latency < 0.0 || latency > max_age) {
    why = "joint prediction stale";
    return std::nullopt;
  }
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(q[i]) || q[i] < lower[i] || q[i] > upper[i] || !std::isfinite(v[i]) || std::abs(v[i]) > max_vel) {
      why = "joint velocity missing or invalid";
      return std::nullopt;
    }
  }
  const double dt = std::clamp(latency + std::max(0.0, lead), 0.0, max_horizon);
  JointPrediction out;
  out.measured = q;
  out.velocity = v;
  out.dt = dt;
  for (int i = 0; i < 4; ++i) {
    out.predicted[i] = q[i] + v[i] * dt;
  }
  return out;
}

inline std::vector<Joints> PredictedSegmentPath(const Joints& measured, const Joints& predicted,
                                                const std::vector<Joints>& path, const std::vector<double>& times,
                                                double dt) {
  std::vector<Joints> seg = {measured};
  if (MaxDiff(measured, predicted) > 1e-6) seg.push_back(predicted);
  if (path.empty()) return seg;
  size_t nearest = 0;
  double best = MaxDiff(measured, path[0]);
  for (size_t i = 1; i < path.size(); ++i) {
    const double d = MaxDiff(measured, path[i]);
    if (d < best) {
      best = d;
      nearest = i;
    }
  }
  size_t next = nearest;
  const double t0 = nearest < times.size() ? times[nearest] : 0.0;
  const double pred_step = MaxDiff(measured, predicted);
  while (next + 1 < path.size()) {
    ++next;
    const bool time_reached = next < times.size() && times[next] - t0 >= dt;
    const bool dist_reached = MaxDiff(path[nearest], path[next]) >= std::max(0.01, pred_step);
    if (time_reached && dist_reached) break;
  }
  if (MaxDiff(seg.back(), path[next]) > 1e-6) seg.push_back(path[next]);
  return seg;
}

}
