#pragma once
// Lying-object grasp orientation for the 4-DOF OpenMANIPULATOR-X (no wrist roll): the jaws always close
// across the joint1 -> object direction, so a lying can / PET bottle is graspable only when its long axis
// points roughly at joint1. Rotating the base in place does not help (joint1 follows the object); the base
// has to stand on the object's axis line instead (factrio_mission re-approaches along `axis_yaw`).
// Footprint estimate follows the Turtle Ninja lying-puck pose (yolo/wrist/scripts/wrist_pose.py): PCA long
// axis of the floor-projected points, extents from the 3-97 % percentiles so a few smeared depth points at
// the edges do not stretch the size. ROS-free (test/test_grasp_orientation.cpp).

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace factrio_policy
{

struct Footprint
{
  bool ok{false};
  double cx{0.0}, cy{0.0};   // mean of the points (same frame as the input)
  double axis_yaw{0.0};      // long axis direction, rad in (-pi/2, pi/2] (the axis has no sign)
  double length_m{0.0};      // extent along the axis (3-97 %)
  double width_m{0.0};       // extent across it
};

struct JawCheck
{
  double radial_yaw{0.0};    // joint1 -> object centre (= approach direction of the arm)
  double jaw_span_m{0.0};    // what the jaws must span: extent across radial_yaw (3-97 %)
  double misalign_rad{0.0};  // |long axis - radial|, 0 .. pi/2
  bool ok{false};            // jaw_span_m <= grip_max_width_m
  bool fixable{false};       // !ok but the narrow side fits: standing on the axis line makes it graspable
};

namespace grasp_orientation_detail
{
inline double percentile(std::vector<double> v, double p)
{
  if (v.empty()) {return 0.0;}
  const size_t k = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5));
  std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
  return v[k];
}
}  // namespace grasp_orientation_detail

// axis direction folded into (-pi/2, pi/2]
inline double fold_axis(double a)
{
  a = std::remainder(a, M_PI);
  return a <= -M_PI / 2.0 ? a + M_PI : a;
}

// extent of `xy` along direction `yaw` (lo..hi percentiles)
inline double span_along(const std::vector<std::array<double, 2>> & xy, double yaw, double lo = 0.03, double hi = 0.97)
{
  const double c = std::cos(yaw), s = std::sin(yaw);
  std::vector<double> p;
  p.reserve(xy.size());
  for (const auto & q : xy) {p.push_back(q[0] * c + q[1] * s);}
  return grasp_orientation_detail::percentile(p, hi) - grasp_orientation_detail::percentile(p, lo);
}

inline Footprint footprint_pca(const std::vector<std::array<double, 2>> & xy, size_t min_points = 8)
{
  Footprint f;
  if (xy.size() < min_points) {return f;}
  for (const auto & q : xy) {f.cx += q[0]; f.cy += q[1];}
  f.cx /= static_cast<double>(xy.size());
  f.cy /= static_cast<double>(xy.size());
  double cxx = 0.0, cxy = 0.0, cyy = 0.0;
  for (const auto & q : xy) {
    const double dx = q[0] - f.cx, dy = q[1] - f.cy;
    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
  }
  f.axis_yaw = fold_axis(0.5 * std::atan2(2.0 * cxy, cxx - cyy));
  f.length_m = span_along(xy, f.axis_yaw);
  f.width_m = span_along(xy, f.axis_yaw + M_PI / 2.0);
  f.ok = true;
  return f;
}

// `xy` and `f` in base_link; joint1 sits at (joint1_x, 0). The span is taken over the points the finger pads can
// touch: within +-pad_half_m of the grasp centre along joint1 -> item. The whole footprint overstated it (Isaac
// 2026-12-08: a 114 x 46 mm carton 16 deg off the arm read 63.4 mm > 63 mm, twice pick_bad_orientation).
inline JawCheck check_jaw(
  const Footprint & f, const std::vector<std::array<double, 2>> & xy, double joint1_x, double grip_max_width_m,
  double pad_half_m = 0.020)
{
  JawCheck j;
  j.radial_yaw = std::atan2(f.cy, f.cx - joint1_x);
  const double rc = std::cos(j.radial_yaw), rs = std::sin(j.radial_yaw);
  std::vector<std::array<double, 2>> band;
  band.reserve(xy.size());
  for (const auto & q : xy) {
    if (std::abs((q[0] - f.cx) * rc + (q[1] - f.cy) * rs) <= pad_half_m) {band.push_back(q);}
  }
  j.jaw_span_m = span_along(band.size() >= 8 ? band : xy, j.radial_yaw + M_PI / 2.0);
  j.misalign_rad = std::abs(fold_axis(f.axis_yaw - j.radial_yaw));
  j.ok = j.jaw_span_m <= grip_max_width_m;
  j.fixable = !j.ok && f.width_m <= grip_max_width_m;
  return j;
}

}  // namespace factrio_policy
