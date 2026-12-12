#include "factrio_perception/trash_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <opencv2/imgproc.hpp>

namespace factrio_perception
{

namespace
{
struct Pt
{
  Eigen::Vector3d pm;   // map
  Eigen::Vector3d pc;   // camera optical frame
  int u, v;
  bool edge;            // next to the gripper mask or the image border
};

// z = a (x - x0) + b (y - y0) + c, least squares
bool fit_plane(
  const std::vector<const Pt *> & pts, double x0, double y0, double & a, double & b, double & c)
{
  if (pts.size() < 3) {return false;}
  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
  for (const Pt * p : pts) {
    const Eigen::Vector3d row(p->pm.x() - x0, p->pm.y() - y0, 1.0);
    A += row * row.transpose();
    rhs += row * p->pm.z();
  }
  const Eigen::Vector3d s = A.ldlt().solve(rhs);
  if (!s.allFinite()) {return false;}
  a = s.x(); b = s.y(); c = s.z();
  return true;
}

double percentile(std::vector<double> v, double q)
{
  if (v.empty()) {return 0.0;}
  const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}
}  // namespace

TrashDetector::TrashDetector(DetectorParams p)
: p_(std::move(p)) {}

void TrashDetector::set_map(const GridMap & map)
{
  map_ = map;
  wall_dist_m_.release();
  if (!map_.valid()) {return;}
  // distanceTransform measures to the nearest zero pixel -> occupied cells = 0
  cv::Mat free(map_.height, map_.width, CV_8UC1);
  for (int i = 0; i < map_.height; ++i) {
    for (int j = 0; j < map_.width; ++j) {
      free.at<uint8_t>(i, j) = map_.data[size_t(i) * map_.width + j] >= 65 ? 0 : 255;
    }
  }
  cv::distanceTransform(free, wall_dist_m_, cv::DIST_L2, cv::DIST_MASK_PRECISE);
  wall_dist_m_ *= map_.resolution;
}

cv::Mat TrashDetector::gripper_mask(int w, int h)
{
  if (mask_cache_.cols == w && mask_cache_.rows == h) {return mask_cache_;}
  mask_cache_ = cv::Mat::zeros(h, w, CV_8UC1);
  const double s = p_.mask_width > 0 ? w / p_.mask_width : 1.0;
  std::vector<std::vector<cv::Point>> polys;
  for (const auto & poly : p_.mask_polygons) {
    std::vector<cv::Point> q;
    for (const auto & pt : poly) {q.emplace_back(cvRound(pt.x * s), cvRound(pt.y * s));}
    if (q.size() >= 3) {polys.push_back(q);}
  }
  if (!polys.empty()) {cv::fillPoly(mask_cache_, polys, cv::Scalar(255));}
  return mask_cache_;
}

FrameResult TrashDetector::detect(
  const cv::Mat & depth, const Intrinsics & K,
  const Eigen::Isometry3d & T_map_cam_tf, const Eigen::Isometry3d & T_map_base)
{
  FrameResult r;
  if (depth.empty() || depth.type() != CV_16UC1 || K.fx <= 0 || K.fy <= 0) {return r;}
  // camera calibration vs the LiDAR (map): turn the camera about the joint1 axis (base frame), depth scale below
  Eigen::Isometry3d T_map_cam = T_map_cam_tf;
  if (p_.cam_joint1_offset_rad != 0.0) {
    Eigen::Isometry3d R = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d axis(p_.joint1_axis_xy[0], p_.joint1_axis_xy[1], 0.0);
    R.translate(axis);
    R.rotate(Eigen::AngleAxisd(p_.cam_joint1_offset_rad, Eigen::Vector3d::UnitZ()));
    R.translate(-axis);
    T_map_cam = T_map_base * R * T_map_base.inverse() * T_map_cam_tf;
  }
  const int w = depth.cols, h = depth.rows;
  const cv::Mat mask = gripper_mask(w, h);
  const Eigen::Isometry3d T_base_map = T_map_base.inverse();
  const auto & fp = p_.footprint;
  const double m = p_.self_margin_m;
  const int step = std::max(1, p_.stride);

  auto masked = [&](int u, int v) {
      return u < 0 || v < 0 || u >= w || v >= h || mask.at<uint8_t>(v, u) != 0;
    };

  // ---- 1. pixels -> map points
  std::vector<Pt> pts;
  pts.reserve(size_t(w / step) * size_t(h / step));
  for (int v = 0; v < h; v += step) {
    const auto * row = depth.ptr<uint16_t>(v);
    for (int u = 0; u < w; u += step) {
      const uint16_t d = row[u];
      if (d == 0 || mask.at<uint8_t>(v, u)) {continue;}
      const double z = d * 1e-3 * p_.depth_scale;
      if (z < p_.min_range_m) {continue;}
      bool jump = false;
      for (const auto & o : {cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1)}) {
        const int uu = u + o.x, vv = v + o.y;
        if (uu < 0 || vv < 0 || uu >= w || vv >= h) {continue;}
        const uint16_t dn = depth.at<uint16_t>(vv, uu);
        if (dn != 0 && std::abs(int(dn) - int(d)) > p_.depth_jump_ratio * d) {jump = true; break;}
      }
      if (jump) {continue;}
      const Eigen::Vector3d pc((u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z);
      if (pc.norm() > p_.max_range_m) {continue;}
      const Eigen::Vector3d pm = T_map_cam * pc;
      const Eigen::Vector3d pb = T_base_map * pm;
      if (pb.x() > fp[0] - m && pb.x() < fp[1] + m && pb.y() > fp[2] - m && pb.y() < fp[3] + m) {continue;}
      const bool edge = masked(u - 2, v) || masked(u + 2, v) || masked(u, v - 2) || masked(u, v + 2);
      pts.push_back({pm, pc, u, v, edge});
    }
  }

  // ---- 2. floor plane around the camera
  const double x0 = T_map_cam.translation().x(), y0 = T_map_cam.translation().y();
  std::vector<const Pt *> cand;
  for (const auto & p : pts) {
    if (std::abs(p.pm.z()) < p_.floor_band_m) {cand.push_back(&p);}
  }
  double a = 0, b = 0, c = 0;
  bool ok = false;
  if (static_cast<int>(cand.size()) >= p_.floor_min_pts && fit_plane(cand, x0, y0, a, b, c)) {
    std::vector<const Pt *> inl;
    for (const Pt * p : cand) {
      if (std::abs(p->pm.z() - (a * (p->pm.x() - x0) + b * (p->pm.y() - y0) + c)) < p_.floor_inlier_m) {
        inl.push_back(p);
      }
    }
    ok = static_cast<int>(inl.size()) >= p_.floor_min_pts && fit_plane(inl, x0, y0, a, b, c);
  }
  r.floor_tilt_deg = std::atan(std::hypot(a, b)) * 180.0 / M_PI;
  if (!ok || r.floor_tilt_deg > p_.floor_max_tilt_deg) {
    std::vector<double> zs;
    for (const Pt * p : cand) {zs.push_back(p->pm.z());}
    a = b = 0.0;
    c = percentile(zs, 0.5);
    ok = false;
  }
  r.floor_ok = ok;
  r.floor_offset_m = c;

  // ---- 3. height above the floor -> seen floor cells / obstacle points
  std::vector<char> seen(map_.valid() ? map_.data.size() : 0, 0);
  std::vector<const Pt *> obs;
  std::vector<double> obs_h;
  for (const auto & p : pts) {
    const double hgt = p.pm.z() - (a * (p.pm.x() - x0) + b * (p.pm.y() - y0) + c);
    int i = 0, j = 0;
    const bool in_map = map_.valid() && map_.cell(p.pm.x(), p.pm.y(), i, j);
    if (std::abs(hgt) < 1.5 * p_.floor_inlier_m) {
      ++r.n_floor_pts;
      if (in_map) {seen[size_t(i) * map_.width + j] = 1;}
      continue;
    }
    if (hgt < p_.min_height_m || hgt > p_.max_height_m) {continue;}
    if (map_.valid()) {
      if (!in_map) {continue;}
      if (p_.reject_unknown && map_.data[size_t(i) * map_.width + j] < 0) {continue;}
      if (wall_dist_m_.at<float>(i, j) < p_.wall_margin_m) {continue;}
    }
    obs.push_back(&p);
    obs_h.push_back(hgt);
  }
  for (size_t k = 0; k < seen.size(); ++k) {
    if (seen[k]) {r.seen_cells.push_back(static_cast<int>(k));}
  }
  r.n_obstacle_pts = static_cast<int>(obs.size());
  if (obs.empty()) {return r;}

  // ---- 4. 2D grid -> blobs
  double xmin = 1e9, ymin = 1e9, xmax = -1e9, ymax = -1e9;
  for (const Pt * p : obs) {
    xmin = std::min(xmin, p->pm.x()); xmax = std::max(xmax, p->pm.x());
    ymin = std::min(ymin, p->pm.y()); ymax = std::max(ymax, p->pm.y());
  }
  const double cs = p_.cell_m;
  const int nx = static_cast<int>((xmax - xmin) / cs) + 3, ny = static_cast<int>((ymax - ymin) / cs) + 3;
  cv::Mat count = cv::Mat::zeros(ny, nx, CV_32SC1);
  std::vector<cv::Point> cell(obs.size());
  for (size_t k = 0; k < obs.size(); ++k) {
    cell[k] = cv::Point(static_cast<int>((obs[k]->pm.x() - xmin) / cs) + 1,
      static_cast<int>((obs[k]->pm.y() - ymin) / cs) + 1);
    count.at<int>(cell[k]) += 1;
  }
  cv::Mat occ = count >= p_.min_pts_cell;
  cv::morphologyEx(occ, occ, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
  cv::Mat labels;
  const int n_lab = cv::connectedComponents(occ, labels, 8, CV_32S);

  std::vector<std::vector<size_t>> members(n_lab);
  for (size_t k = 0; k < obs.size(); ++k) {
    const int l = labels.at<int>(cell[k]);
    if (l > 0) {members[l].push_back(k);}
  }
  for (int l = 1; l < n_lab; ++l) {
    const auto & mem = members[l];
    if (static_cast<int>(mem.size()) < p_.min_blob_pts) {continue;}
    std::vector<cv::Point2f> xy;
    std::vector<double> hs;
    Detection d;
    Eigen::Vector3d sum_m = Eigen::Vector3d::Zero(), sum_c = Eigen::Vector3d::Zero();
    int u0 = w, v0 = h, u1 = 0, v1 = 0;
    for (size_t k : mem) {
      const Pt * p = obs[k];
      xy.emplace_back(static_cast<float>(p->pm.x()), static_cast<float>(p->pm.y()));
      hs.push_back(obs_h[k]);
      sum_m += p->pm;
      sum_c += p->pc;
      u0 = std::min(u0, p->u); u1 = std::max(u1, p->u);
      v0 = std::min(v0, p->v); v1 = std::max(v1, p->v);
      d.touches_border = d.touches_border || p->edge;
    }
    const cv::RotatedRect rr = cv::minAreaRect(xy);
    d.length_m = std::max(rr.size.width, rr.size.height) + cs * 0.5;
    d.width_m = std::min(rr.size.width, rr.size.height) + cs * 0.5;
    {
      // long side direction: rr.angle is the direction of the `width` side
      double a = rr.angle * M_PI / 180.0 + (rr.size.width >= rr.size.height ? 0.0 : M_PI / 2.0);
      a = std::remainder(a, M_PI);
      d.yaw_rad = a <= -M_PI / 2.0 ? a + M_PI : a;
    }
    if (d.length_m < p_.min_extent_m || d.length_m > p_.max_extent_m) {continue;}
    d.n_pts = static_cast<int>(mem.size());
    d.x = sum_m.x() / d.n_pts;
    d.y = sum_m.y() / d.n_pts;
    d.height_m = percentile(hs, 0.95);
    if (d.height_m > p_.max_trash_height_m) {continue;}
    d.camera_point = sum_c / d.n_pts;
    d.range_m = d.camera_point.norm();
    if (d.range_m >= p_.far_range_m && d.n_pts < p_.far_min_blob_pts) {continue;}
    if (d.height_m >= p_.upright_min_height_m) {
      // upright: a square as wide as the extent across the camera ray (the extent along it is stretched)
      const double rx = d.x - T_map_cam.translation().x(), ry = d.y - T_map_cam.translation().y();
      const double rn = std::max(1e-6, std::hypot(rx, ry));
      double tmin = 1e9, tmax = -1e9;
      for (const auto & q : xy) {
        const double t = (-(q.x - d.x) * ry + (q.y - d.y) * rx) / rn;
        tmin = std::min(tmin, t);
        tmax = std::max(tmax, t);
      }
      const double across = tmax - tmin + cs * 0.5;
      d.length_m = std::min(d.length_m, across);
      d.width_m = std::min(d.width_m, across);
      d.yaw_rad = std::remainder(std::atan2(rx, -ry), M_PI);
      if (d.yaw_rad <= -M_PI / 2.0) {d.yaw_rad += M_PI;}
    }
    bool near_wall = false;
    int ci = 0, cj = 0;
    if (!wall_dist_m_.empty() && map_.cell(d.x, d.y, ci, cj)) {
      near_wall = wall_dist_m_.at<float>(ci, cj) < p_.blob_wall_margin_m;
    }
    if (near_wall) {continue;}
    bool is_bin = false;
    for (const auto & b : p_.exclude_boxes) {
      int inside = 0;
      for (const auto & q : xy) {inside += b.contains(q.x, q.y) ? 1 : 0;}
      is_bin = is_bin || inside >= p_.box_point_ratio * static_cast<double>(xy.size());
    }
    if (is_bin) {continue;}
    d.bbox_px = cv::Rect(u0, v0, u1 - u0 + 1, v1 - v0 + 1);
    (in_active_circle(d.x, d.y) ? r.circle_held : r.detections).push_back(d);
  }
  return r;
}

bool TrashDetector::in_active_circle(double x, double y) const
{
  for (const auto & c : p_.exclude_circles) {
    if (std::hypot(x - c[0], y - c[1]) >= c[2]) {continue;}
    bool replaced = false;
    for (const auto & b : p_.exclude_boxes) {
      replaced = replaced || std::hypot(b.cx - c[0], b.cy - c[1]) < c[2];
    }
    if (!replaced) {return true;}
  }
  return false;
}

void TargetRegistry::merge_into(Target & t, const Detection & d, const std::string & label)
{
  const double wsum = t.n_pts + d.n_pts;
  t.x = (t.x * t.n_pts + d.x * d.n_pts) / wsum;
  t.y = (t.y * t.n_pts + d.y * d.n_pts) / wsum;
  t.height_m = std::max(t.height_m, d.height_m);
  if (d.length_m >= t.length_m) {t.yaw_rad = d.yaw_rad;}   // the most complete footprint gives the axis
  t.length_m = std::max(t.length_m, d.length_m);
  t.width_m = std::max(t.width_m, d.width_m);
  t.n_pts += d.n_pts;
  t.range_m = std::min(t.range_m, d.range_m);
  if (std::find(t.seen_in.begin(), t.seen_in.end(), label) == t.seen_in.end()) {
    t.seen_in.push_back(label);
    t.n_obs += 1;
  }
}

int TargetRegistry::add(const Detection & d, const std::string & label)
{
  int best = -1;
  double best_dist = std::numeric_limits<double>::infinity();
  for (size_t k = 0; k < targets_.size(); ++k) {
    const Target & t = targets_[k];
    const double dist = std::hypot(t.x - d.x, t.y - d.y);
    // + 3 cm: a moving capture that sees only one end of a long item puts its blob centre past the half length
    // (PET end 109 mm from its 179 mm target -> a second target for the same bottle)
    const double gate = std::min(merge_max_m_,
        std::max(merge_radius_m_, 0.5 * std::max(t.length_m, d.length_m) + 0.03));
    if (dist < gate && dist < best_dist) {
      best = static_cast<int>(k);
      best_dist = dist;
    }
  }
  if (best < 0) {
    Target t;
    t.id = next_id_++;
    t.x = d.x; t.y = d.y;
    t.height_m = d.height_m; t.length_m = d.length_m; t.width_m = d.width_m;
    t.yaw_rad = d.yaw_rad;
    t.n_obs = 1; t.n_pts = d.n_pts; t.range_m = d.range_m;
    t.seen_in.push_back(label);
    targets_.push_back(t);
    return t.id;
  }
  merge_into(targets_[best], d, label);
  return targets_[best].id;
}

int TargetRegistry::add_for_query(
  const Detection & d, const std::string & label,
  double query_x, double query_y, double query_radius_m)
{
  // 1) Prefer normal spatial gate against OPEN targets only (never swallow a live verify detection into a terminal
  // `picked`/`gone` record sitting nearby).
  int open_best = -1;
  double open_best_dist = std::numeric_limits<double>::infinity();
  for (size_t k = 0; k < targets_.size(); ++k) {
    const Target & t = targets_[k];
    if (t.status == "picked" || t.status == "gone") {continue;}
    const double dist = std::hypot(t.x - d.x, t.y - d.y);
    const double gate = std::min(merge_max_m_,
        std::max(merge_radius_m_, 0.5 * std::max(t.length_m, d.length_m) + 0.03));
    if (dist < gate && dist < open_best_dist) {
      open_best = static_cast<int>(k);
      open_best_dist = dist;
    }
  }
  if (open_best >= 0) {
    merge_into(targets_[open_best], d, label);
    return targets_[open_best].id;
  }

  // 2) Otherwise, check if this close-range verify detection uniquely belongs to the queried open target at
  // (query_x, query_y) whose initial far-range (1.0-1.2 m) stereo depth position drifted 75-130 mm along the ray
  // (standing PET #0 at (1050, 198) -> close verify (1117, 146), 84.8 mm > 77.5 mm gate).
  const double qd = std::hypot(d.x - query_x, d.y - query_y);
  const double qgate = std::min(merge_max_m_, std::max(0.08, query_radius_m) + 0.5 * d.length_m);
  if (qd <= qgate) {
    int q_idx = -1;
    int q_matches = 0;
    for (size_t k = 0; k < targets_.size(); ++k) {
      const Target & t = targets_[k];
      if (t.status == "picked" || t.status == "gone") {continue;}
      const double td = std::hypot(t.x - query_x, t.y - query_y);
      if (td <= 0.045 && std::hypot(t.x - d.x, t.y - d.y) <= merge_max_m_) {
        q_idx = static_cast<int>(k);
        ++q_matches;
      }
    }
    if (q_matches == 1 && q_idx >= 0) {
      merge_into(targets_[q_idx], d, label);
      return targets_[q_idx].id;
    }
  }

  // 3) Brand-new live object observed during verify (do not merge into terminal `picked`/`gone` targets).
  Target t;
  t.id = next_id_++;
  t.x = d.x; t.y = d.y;
  t.height_m = d.height_m; t.length_m = d.length_m; t.width_m = d.width_m;
  t.yaw_rad = d.yaw_rad;
  t.n_obs = 1; t.n_pts = d.n_pts; t.range_m = d.range_m;
  t.seen_in.push_back(label);
  targets_.push_back(t);
  return t.id;
}

void TargetRegistry::restore(const Target & t)
{
  targets_.push_back(t);
  next_id_ = std::max(next_id_, t.id + 1);
}

bool TargetRegistry::set_status(int id, const std::string & status)
{
  for (auto & t : targets_) {
    if (t.id == id) {
      t.status = status;
      return true;
    }
  }
  return false;
}

}  // namespace factrio_perception
