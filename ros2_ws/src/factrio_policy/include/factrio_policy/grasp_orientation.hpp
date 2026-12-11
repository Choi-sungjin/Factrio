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
  if (!f.ok || !(f.length_m > 0.0) || !(f.width_m > 0.0) || !(grip_max_width_m > 0.0)) {return j;}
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

// Sampled minimum-area 2D bounding rectangle (~0.35 deg angular resolution) of an upright item's horizontal top face.
// Filters non-finite / out-of-workspace coordinates and isolated depth flying pixels (< 3 distinct neighbours >= 1.5 mm
// away within 8 mm), rejects degenerate / collinear sets, and minimises (u_max - u_min) * (v_max - v_min).
inline Footprint upright_rect_footprint(const std::vector<std::array<double, 2>> & xy_in, size_t min_points = 20)
{
  Footprint f;
  std::vector<std::array<double, 2>> valid_xy;
  valid_xy.reserve(xy_in.size());
  for (const auto & q : xy_in) {
    if (std::isfinite(q[0]) && std::isfinite(q[1]) && std::abs(q[0]) <= 5.0 && std::abs(q[1]) <= 5.0) {
      valid_xy.push_back(q);
    }
  }
  if (valid_xy.size() < min_points) {return f;}

  // Fast 2D grid radius-8mm neighbour filter to strip isolated rim flying pixels while keeping true sharp corners
  constexpr double kCell = 0.008;
  constexpr double kR2 = kCell * kCell;
  constexpr double kMinDistinct2 = 0.0015 * 0.0015;
  struct CellKey
  {
    int gx, gy;
    bool operator<(const CellKey & o) const {return gx != o.gx ? gx < o.gx : gy < o.gy;}
  };
  std::vector<std::pair<CellKey, size_t>> grid;
  grid.reserve(valid_xy.size());
  for (size_t i = 0; i < valid_xy.size(); ++i) {
    grid.push_back({{static_cast<int>(std::floor(valid_xy[i][0] / kCell)),
                     static_cast<int>(std::floor(valid_xy[i][1] / kCell))}, i});
  }
  std::sort(grid.begin(), grid.end(), [](const auto & a, const auto & b) {return a.first < b.first;});
  auto cell_range = [&](int gx, int gy) {
      const CellKey k{gx, gy};
      auto lo = std::lower_bound(grid.begin(), grid.end(), k,
        [](const auto & e, const CellKey & key) {return e.first < key;});
      auto hi = std::upper_bound(lo, grid.end(), k,
        [](const CellKey & key, const auto & e) {return key < e.first;});
      return std::make_pair(lo, hi);
    };
  std::vector<std::array<double, 2>> xy;
  xy.reserve(valid_xy.size());
  for (size_t i = 0; i < valid_xy.size(); ++i) {
    const int gx = static_cast<int>(std::floor(valid_xy[i][0] / kCell));
    const int gy = static_cast<int>(std::floor(valid_xy[i][1] / kCell));
    std::vector<std::array<double, 2>> distinct_nbs;
    for (int dx = -1; dx <= 1 && distinct_nbs.size() < 3; ++dx) {
      for (int dy = -1; dy <= 1 && distinct_nbs.size() < 3; ++dy) {
        const auto [lo, hi] = cell_range(gx + dx, gy + dy);
        for (auto it = lo; it != hi && distinct_nbs.size() < 3; ++it) {
          if (it->second == i) {continue;}
          const auto & cand = valid_xy[it->second];
          const double ddx = cand[0] - valid_xy[i][0];
          const double ddy = cand[1] - valid_xy[i][1];
          const double d2 = ddx * ddx + ddy * ddy;
          if (d2 < kMinDistinct2 || d2 > kR2) {continue;}
          bool dup = false;
          for (const auto & prev : distinct_nbs) {
            const double pdx = cand[0] - prev[0], pdy = cand[1] - prev[1];
            if (pdx * pdx + pdy * pdy < kMinDistinct2) {dup = true; break;}
          }
          if (!dup) {distinct_nbs.push_back(cand);}
        }
      }
    }
    if (distinct_nbs.size() >= 3) {xy.push_back(valid_xy[i]);}
  }
  if (xy.size() < min_points) {return f;}

  auto eval_angle = [&](double th, double & s1, double & s2, double & m1, double & m2) {
      const double c = std::cos(th), s = std::sin(th);
      double u_lo = 1e18, u_hi = -1e18, v_lo = 1e18, v_hi = -1e18;
      for (const auto & q : xy) {
        const double u = q[0] * c + q[1] * s;
        const double v = -q[0] * s + q[1] * c;
        u_lo = std::min(u_lo, u);
        u_hi = std::max(u_hi, u);
        v_lo = std::min(v_lo, v);
        v_hi = std::max(v_hi, v);
      }
      s1 = u_hi - u_lo;
      s2 = v_hi - v_lo;
      m1 = 0.5 * (u_lo + u_hi);
      m2 = 0.5 * (v_lo + v_hi);
    };

  double best_area = 1e18, best_th = 0.0;
  for (int deg = 0; deg < 90; deg += 2) {
    double s1 = 0.0, s2 = 0.0, m1 = 0.0, m2 = 0.0;
    const double th = deg * M_PI / 180.0;
    eval_angle(th, s1, s2, m1, m2);
    if (s1 * s2 < best_area) {
      best_area = s1 * s2;
      best_th = th;
    }
  }
  double fine_th = best_th;
  for (int step = -6; step <= 6; ++step) {
    double s1 = 0.0, s2 = 0.0, m1 = 0.0, m2 = 0.0;
    const double th = best_th + step * 0.35 * M_PI / 180.0;
    eval_angle(th, s1, s2, m1, m2);
    if (s1 * s2 < best_area) {
      best_area = s1 * s2;
      fine_th = th;
    }
  }
  double s1 = 0.0, s2 = 0.0, m1 = 0.0, m2 = 0.0;
  eval_angle(fine_th, s1, s2, m1, m2);
  if (!(s1 >= 0.005) || !(s2 >= 0.005)) {return f;}   // reject degenerate / collinear point sets
  const double c = std::cos(fine_th), s = std::sin(fine_th);
  f.cx = m1 * c - m2 * s;
  f.cy = m1 * s + m2 * c;
  if (s1 >= s2) {
    f.axis_yaw = fold_axis(fine_th);
    f.length_m = s1;
    f.width_m = s2;
  } else {
    f.axis_yaw = fold_axis(fine_th + M_PI / 2.0);
    f.length_m = s2;
    f.width_m = s1;
  }
  f.ok = true;
  return f;
}

// Projected outer jaw span S(theta) = L*|sin(theta)| + W*|cos(theta)| of an upright rectangular box (L >= W)
// when parallel jaws approach along `joint1 -> (f.cx, f.cy)` and close perpendicular to that radial line.
// At theta = 0 (approaching along the long axis), the jaws span the narrow side W; for a 58x46 mm box at 45 deg
// S(45 deg) = 73.5 mm (peak diagonal ~74.0 mm at 51.6 deg) > 63 mm max opening.
inline JawCheck check_upright_rect_jaw(const Footprint & f, double joint1_x, double grip_max_width_m)
{
  JawCheck j;
  if (!f.ok || !(f.length_m > 0.0) || !(f.width_m > 0.0) || !(grip_max_width_m > 0.0) ||
    !std::isfinite(f.cx) || !std::isfinite(f.cy) || !std::isfinite(f.axis_yaw))
  {
    return j;
  }
  j.radial_yaw = std::atan2(f.cy, f.cx - joint1_x);
  j.misalign_rad = std::abs(fold_axis(f.axis_yaw - j.radial_yaw));
  j.jaw_span_m = f.length_m * std::abs(std::sin(j.misalign_rad)) + f.width_m * std::abs(std::cos(j.misalign_rad));
  j.ok = j.jaw_span_m <= grip_max_width_m;
  j.fixable = !j.ok && f.width_m <= grip_max_width_m;
  return j;
}

}  // namespace factrio_policy
