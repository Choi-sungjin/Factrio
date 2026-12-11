#pragma once
// [EXPERIMENTAL `--geom`] Shape-agnostic grasp target from the wrist RGB-D blob around the VLM pixel.
// No upright/lying class: grasp height, jaw-direction width and center come from measured 3D points,
// so crushed / lying / upright cans are handled the same way. Remove this file + the `--geom`
// block in curobo_rag_test.cpp if the experiment is dropped.

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "factrio_policy/curobo_rag_db.hpp"

namespace factrio_policy
{

struct GraspGeomParams
{
  double min_height_m{0.010};      // pixels this far above the floor belong to an object
  double neighbor_jump_m{0.015};   // max 3D gap between 4-neighbours inside one blob
  double max_blob_radius_m{0.15};  // ignore points farther than this (xy) from the seed point
  double seed_search_px{15.0};     // search radius for an object pixel if the VLM pixel hits floor
  int min_points{30};              // fewer valid points -> HOLD (depth holes / nothing there)
  double grip_max_width_m{0.070};  // widest jaw opening usable (measure on the real gripper!)
  double grasp_z_min_m{0.012};     // same lower clamp as the RAG grid (finger floor clearance)
  double grasp_z_max_m{0.075};
  double joint1_x_m{-0.080};       // arm yaw axis in base_link (jaws close perpendicular to it)
};

struct GraspGeomResult
{
  bool ok{false};
  std::string hold_reason;
  int seed_u{-1}, seed_v{-1};
  int n_points{0};
  double floor_z_m{FactrioKinematics::kFloorZBaseM};
  double z_top_m{0.0};
  double height_m{0.0};
  double grasp_z_m{0.0};
  double radial_extent_m{0.0};      // along arm direction (visible part only)
  double jaw_width_m{0.0};          // across arm direction = what the gripper must span
  double min_width_m{0.0};          // narrowest footprint over all yaw
  double min_width_yaw_deg{0.0};    // jaw-closing direction that gives min_width (base_link)
  double base_turn_needed_deg{0.0}; // base yaw so the jaws close along the narrow direction
  std::array<double, 3> target_xyz_m{0.0, 0.0, 0.0};
  cv::Mat mask;                     // CV_8U, 255 = blob pixel (for the debug image)

  std::string summary() const
  {
    std::ostringstream ss;
    ss.setf(std::ios::fixed);
    ss.precision(1);
    ss << "pts=" << n_points << " | floor_z=" << floor_z_m * 1000.0 << " mm | z_top="
       << z_top_m * 1000.0 << " mm | height=" << height_m * 1000.0 << " mm | grasp_z="
       << grasp_z_m * 1000.0 << " mm | jaw_width=" << jaw_width_m * 1000.0
       << " mm | radial_extent=" << radial_extent_m * 1000.0 << " mm | min_width="
       << min_width_m * 1000.0 << " mm @ jaw_yaw=" << min_width_yaw_deg
       << " deg | base_turn_needed=" << base_turn_needed_deg << " deg";
    return ss.str();
  }
};

namespace grasp_geom_detail
{
inline double percentile(std::vector<double> v, double p)
{
  if (v.empty()) {return 0.0;}
  const size_t k = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1)));
  std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
  return v[k];
}

inline double extent(const std::vector<std::array<double, 2>> & xy, double dx, double dy, double * lo = nullptr)
{
  std::vector<double> s;
  s.reserve(xy.size());
  for (const auto & p : xy) {s.push_back(p[0] * dx + p[1] * dy);}
  const double a = percentile(s, 0.05);
  const double b = percentile(s, 0.95);
  if (lo) {*lo = a;}
  return b - a;
}
}  // namespace grasp_geom_detail

inline GraspGeomResult estimateGraspGeometry(
  const cv::Mat & depth_mm,  // CV_16U aligned depth
  double u_norm, double v_norm,
  double fx, double fy, double cx, double cy,
  const std::array<double, 4> & q_arm,
  const GraspGeomParams & prm = {})
{
  using grasp_geom_detail::extent;
  using grasp_geom_detail::percentile;
  GraspGeomResult res;
  const int W = depth_mm.cols;
  const int H = depth_mm.rows;
  res.mask = cv::Mat::zeros(H, W, CV_8U);

  // 1) Every valid depth pixel -> base_link 3D (424x240 is cheap).
  std::vector<std::array<double, 3>> P(static_cast<size_t>(W * H));
  std::vector<uint8_t> valid(static_cast<size_t>(W * H), 0);
  std::vector<double> floor_cand;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const uint16_t d = depth_mm.at<uint16_t>(y, x);
      if (d == 0) {continue;}
      const size_t i = static_cast<size_t>(y * W + x);
      P[i] = FactrioKinematics::wristPixelDepthToBase3d(x, y, d / 1000.0, fx, fy, cx, cy, q_arm);
      valid[i] = 1;
      if (std::abs(P[i][2] - FactrioKinematics::kFloorZBaseM) < 0.020) {floor_cand.push_back(P[i][2]);}
    }
  }
  // Floor height measured from the frame itself (falls back to the calibrated constant).
  if (floor_cand.size() > 500) {res.floor_z_m = percentile(floor_cand, 0.5);}
  const double obj_z = res.floor_z_m + prm.min_height_m;
  auto is_obj = [&](int x, int y) {
      const size_t i = static_cast<size_t>(y * W + x);
      return valid[i] && P[i][2] > obj_z;
    };

  // 2) Seed: VLM pixel, or the nearest object pixel within seed_search_px.
  const int u0 = std::clamp(static_cast<int>(u_norm * W), 0, W - 1);
  const int v0 = std::clamp(static_cast<int>(v_norm * H), 0, H - 1);
  int su = -1, sv = -1;
  double best = 1e9;
  const int R = static_cast<int>(prm.seed_search_px);
  for (int y = std::max(0, v0 - R); y <= std::min(H - 1, v0 + R); ++y) {
    for (int x = std::max(0, u0 - R); x <= std::min(W - 1, u0 + R); ++x) {
      const double r2 = (x - u0) * (x - u0) + (y - v0) * (y - v0);
      if (r2 <= R * R && r2 < best && is_obj(x, y)) {best = r2; su = x; sv = y;}
    }
  }
  if (su < 0) {
    res.hold_reason = "no_object_pixel_near_vlm_point (all floor or depth holes)";
    return res;
  }
  res.seed_u = su;
  res.seed_v = sv;
  const auto seed_p = P[static_cast<size_t>(sv * W + su)];

  // 3) Region grow over object pixels with 3D continuity.
  std::deque<std::pair<int, int>> q;
  q.emplace_back(su, sv);
  res.mask.at<uint8_t>(sv, su) = 255;
  std::vector<std::array<double, 3>> pts;
  const int dxs[4] = {1, -1, 0, 0};
  const int dys[4] = {0, 0, 1, -1};
  while (!q.empty()) {
    const auto [x, y] = q.front();
    q.pop_front();
    const auto & p = P[static_cast<size_t>(y * W + x)];
    pts.push_back(p);
    for (int k = 0; k < 4; ++k) {
      const int nx = x + dxs[k];
      const int ny = y + dys[k];
      if (nx < 0 || ny < 0 || nx >= W || ny >= H || res.mask.at<uint8_t>(ny, nx)) {continue;}
      if (!is_obj(nx, ny)) {continue;}
      const auto & pn = P[static_cast<size_t>(ny * W + nx)];
      if (std::hypot(pn[0] - p[0], pn[1] - p[1], pn[2] - p[2]) > prm.neighbor_jump_m) {continue;}
      if (std::hypot(pn[0] - seed_p[0], pn[1] - seed_p[1]) > prm.max_blob_radius_m) {continue;}
      res.mask.at<uint8_t>(ny, nx) = 255;
      q.emplace_back(nx, ny);
    }
  }
  res.n_points = static_cast<int>(pts.size());
  if (res.n_points < prm.min_points) {
    res.hold_reason = "too_few_object_points (" + std::to_string(res.n_points) + ")";
    return res;
  }

  // 4) Height & grasp height (no shape class).
  std::vector<double> zs;
  std::vector<std::array<double, 2>> xy;
  for (const auto & p : pts) {zs.push_back(p[2]); xy.push_back({p[0], p[1]});}
  res.z_top_m = percentile(zs, 0.90);
  res.height_m = res.z_top_m - res.floor_z_m;
  res.grasp_z_m = std::clamp(res.floor_z_m + 0.5 * res.height_m, prm.grasp_z_min_m, prm.grasp_z_max_m);

  // 5) Footprint along / across the arm direction (jaws close across it: 4-DOF, no wrist roll).
  double mx = 0.0, my = 0.0;
  for (const auto & p : xy) {mx += p[0]; my += p[1];}
  mx /= xy.size();
  my /= xy.size();
  const double a = std::atan2(my, mx - prm.joint1_x_m);
  const double rx = std::cos(a), ry = std::sin(a);  // radial (approach)
  const double tx = -ry, ty = rx;                    // tangential (jaw closing)
  double r_lo = 0.0, t_lo = 0.0;
  res.radial_extent_m = extent(xy, rx, ry, &r_lo);
  res.jaw_width_m = extent(xy, tx, ty, &t_lo);

  res.min_width_m = 1e9;
  for (int deg = 0; deg < 180; deg += 3) {
    const double th = deg * M_PI / 180.0;
    const double w = extent(xy, std::cos(th), std::sin(th));
    if (w < res.min_width_m) {res.min_width_m = w; res.min_width_yaw_deg = deg;}
  }
  // Base turn that would make the jaw-closing (tangential) direction match the narrowest direction.
  double turn = res.min_width_yaw_deg - std::atan2(ty, tx) * 180.0 / M_PI;
  while (turn > 90.0) {turn -= 180.0;}
  while (turn < -90.0) {turn += 180.0;}
  res.base_turn_needed_deg = turn;

  // 6) Center: tangential = middle of span. Radial: far side is occluded from the wrist camera,
  //    so assume the hidden depth is at least the (capped) jaw width (round objects).
  const double t_mid = t_lo + 0.5 * res.jaw_width_m;
  const double r_depth = std::max(res.radial_extent_m, std::min(res.jaw_width_m, prm.grip_max_width_m));
  const double r_mid = r_lo + 0.5 * r_depth;
  res.target_xyz_m = {rx * r_mid + tx * t_mid, ry * r_mid + ty * t_mid, res.grasp_z_m};

  if (res.jaw_width_m > prm.grip_max_width_m) {
    std::ostringstream ss;
    ss.setf(std::ios::fixed);
    ss.precision(1);
    ss << "jaw_width " << res.jaw_width_m * 1000.0 << " mm > grip_max " << prm.grip_max_width_m * 1000.0
       << " mm (narrowest " << res.min_width_m * 1000.0 << " mm needs base turn "
       << res.base_turn_needed_deg << " deg)";
    res.hold_reason = ss.str();
    return res;
  }
  res.ok = true;
  return res;
}

}  // namespace factrio_policy
