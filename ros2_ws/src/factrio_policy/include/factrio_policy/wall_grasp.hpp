#pragma once
// Near-wall grasp point for a lying item (shared by gpt_action_node and gemini_action_node).
//
// Rules (2026-12-10):
//   d  = distance from the item footprint to the wall, alpha = angle between the item's long axis and the wall normal
//   1. middle of the footprint >= min_wall_dist from the wall           -> keep the middle (normal pick)
//   2. alpha <= alpha_max_deg (item points at the wall, "세로")          -> grasp the free end: slide the grasp point
//      along the axis away from the wall until it is min_wall_dist off it, staying pad_half inside the body.
//      min_wall_dist 65 mm: the arm then reaches toward the wall and the wrist D435 (58 mm above link5) sits up to
//      53 mm past the fingertip on the steep (55..82 deg) wall arcs; fingers alone need ~30 mm (Isaac 12-10)
//   3./4./5. (parallel / diagonal / flush) are not decided here: the caller keeps the middle and reports why
// All coordinates are base_link [m].

#include <cmath>
#include <string>
#include <vector>
#include <array>

namespace factrio_policy
{

struct WallLine
{
  bool ok{false};
  double nx{0.0}, ny{0.0};   // unit normal, pointing from the wall toward the item
  double c{0.0};             // wall: nx * x + ny * y = c
  int n_pts{0};
  double dist(double x, double y) const {return nx * x + ny * y - c;}
};

// Fits a vertical wall (a line in xy) to wall-height depth points near (ref_x, ref_y). Needs >= min_pts points spread
// >= min_span_m along the line and <= max_thick_m (std) across it.
inline WallLine fit_wall_line_once(
  const std::vector<std::array<double, 2>> & pts, double ref_x, double ref_y,
  int min_pts, double min_span_m, double max_thick_m)
{
  WallLine w;
  w.n_pts = static_cast<int>(pts.size());
  if (w.n_pts < min_pts) {return w;}
  double mx = 0.0, my = 0.0;
  for (const auto & p : pts) {mx += p[0]; my += p[1];}
  mx /= w.n_pts;
  my /= w.n_pts;
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (const auto & p : pts) {
    const double dx = p[0] - mx, dy = p[1] - my;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  sxx /= w.n_pts; syy /= w.n_pts; sxy /= w.n_pts;
  const double ang = 0.5 * std::atan2(2.0 * sxy, sxx - syy);   // major axis = along the wall
  const double ux = std::cos(ang), uy = std::sin(ang);
  double lo = 1e9, hi = -1e9, across2 = 0.0;
  for (const auto & p : pts) {
    const double a = (p[0] - mx) * ux + (p[1] - my) * uy;
    const double b = -(p[0] - mx) * uy + (p[1] - my) * ux;
    lo = std::min(lo, a); hi = std::max(hi, a); across2 += b * b;
  }
  if (hi - lo < min_span_m || std::sqrt(across2 / w.n_pts) > max_thick_m) {return w;}
  w.nx = -uy;
  w.ny = ux;
  w.c = w.nx * mx + w.ny * my;
  if (w.dist(ref_x, ref_y) < 0.0) {w.nx = -w.nx; w.ny = -w.ny; w.c = -w.c;}
  w.ok = true;
  return w;
}

// Fit, keep the points within trim_m of that line, fit again (a wide window also holds posts, a second wall, items).
// ref_x/ref_y: a point on the robot side (the normal points toward it).
inline WallLine fit_wall_line(
  const std::vector<std::array<double, 2>> & pts, double ref_x, double ref_y,
  int min_pts = 30, double min_span_m = 0.06, double max_thick_m = 0.010, double trim_m = 0.015)
{
  WallLine w = fit_wall_line_once(pts, ref_x, ref_y, min_pts, min_span_m, 1e9);
  if (w.ok) {
    std::vector<std::array<double, 2>> kept;
    kept.reserve(pts.size());
    for (const auto & p : pts) {
      if (std::abs(w.dist(p[0], p[1])) <= trim_m) {kept.push_back(p);}
    }
    w = fit_wall_line_once(kept, ref_x, ref_y, min_pts, min_span_m, max_thick_m);
  }
  return w;
}

struct FreeEndGrasp
{
  bool applied{false};
  double ax{0.0}, ay{0.0};
  double alpha_deg{0.0};       // long axis vs wall normal (0 = pointing at the wall)
  double d_mid{0.0};           // footprint middle -> wall
  double d_grasp{0.0};         // chosen grasp point -> wall
  std::string why;             // decision, for the log
};

inline FreeEndGrasp free_end_grasp(
  const WallLine & wall, double cx, double cy, double axis_yaw, double length_m,
  double min_wall_dist = 0.065, double pad_half = 0.011, double alpha_max_deg = 35.0, double near_dist = 0.085)
{
  FreeEndGrasp r;
  r.ax = cx;
  r.ay = cy;
  if (!wall.ok) {r.why = "no wall fit"; return r;}
  r.d_mid = wall.dist(cx, cy);
  const double ux = std::cos(axis_yaw), uy = std::sin(axis_yaw);
  const double un = ux * wall.nx + uy * wall.ny;                 // axis . normal
  r.alpha_deg = std::acos(std::min(1.0, std::abs(un))) * 180.0 / M_PI;
  r.d_grasp = r.d_mid;
  const double d_near = r.d_mid - 0.5 * length_m * std::abs(un);   // wall-side end (axis component only)
  if (d_near > near_dist) {r.why = "wall farther than near_dist"; return r;}
  if (r.d_mid >= min_wall_dist) {r.why = "middle already clear of the wall"; return r;}
  if (r.alpha_deg > alpha_max_deg) {r.why = "axis not pointing at the wall (parallel / diagonal)"; return r;}
  // slide along the axis, away from the wall (sign so that moving +t increases the wall distance)
  const double s = un >= 0.0 ? 1.0 : -1.0;
  const double t_need = (min_wall_dist - r.d_mid) / std::max(1e-3, std::abs(un));
  const double t_max = 0.5 * length_m - pad_half;
  if (t_need > t_max) {r.why = "free end too short for the wall clearance"; return r;}
  r.ax = cx + s * t_need * ux;
  r.ay = cy + s * t_need * uy;
  r.d_grasp = wall.dist(r.ax, r.ay);
  r.applied = true;
  r.why = "free end";
  return r;
}

}  // namespace factrio_policy
