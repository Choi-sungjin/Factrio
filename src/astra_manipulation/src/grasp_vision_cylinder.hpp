#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "geometry_msgs/msg/quaternion.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Vector3.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace astra {

using Params = std::array<double, 3>;
using Matrix = std::array<double, 9>;

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kPi = std::numbers::pi;

struct Config {
  std::string base_frame;
  std::string still_frame;
  std::string depth_topic;
  std::string rgb_topic;
  std::string info_topic;
  bool reliable = true;
  bool use_rgb = true;
  int queue = 5;
  int buffer = 12;
  int frames = 3;
  int min_frames = 2;
  int stride = 2;
  int max_points = 8000;
  int coarse_points = 500;
  int ground_min_points = 40;
  int top_min_points = 30;
  int min_points = 80;
  int min_inliers = 60;
  double timeout = 4.0;
  double settle = 0.2;
  double max_stamp_skew = 0.1;
  double tf_timeout = 0.2;
  double still_translation = 0.003;
  double still_rotation = 0.01;
  double min_depth = 0.08;
  double max_depth = 1.5;
  double edge_jump = 0.01;
  double translation_margin = 0.05;
  double z_margin = 0.04;
  double inlier_threshold = 0.005;
  double coarse_threshold = 0.012;
  double grid_step = 0.005;
  double yaw_step = 0.035;
  double square_tolerance = 0.003;
  double ground_ring = 0.08;
  double ground_clearance = 0.008;
  double ground_max_spread = 0.006;
  double top_window = 0.03;
  double top_max_spread = 0.004;
  double top_edge = 0.004;
  double top_view = 0.02;
  double support_tolerance = 0.015;
  double min_inlier_ratio = 0.35;
  double max_residual = 0.006;
  double sensor_sigma = 0.002;
  double max_center_std = 0.004;
  double max_yaw_std = 0.05;
  double rgb_floor_band = 0.02;
  double rgb_floor_distance = 30.0;
};

struct Pt {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  std::array<double, 3> rgb{};
  bool color = false;
};

struct Estimate {
  Params p{};
  int inliers = 0;
  double rms = kInf;
  double sx = kInf;
  double sy = kInf;
  double syaw = kInf;
};

struct Support {
  double z = 0.0;
  double spread = 0.0;
  int count = 0;
  bool ok = false;
};

struct CylinderFitResult {
  bool success = false;
  double cx = 0.0;
  double cy = 0.0;
  double cz = 0.0;
  double ux = 1.0;
  double uy = 0.0;
  double phi = 0.0;
  double support_z = 0.0;
  double support_spread = 0.0;
  int support_count = 0;
  std::string support_source;
  int inliers = 0;
  int total_points = 0;
  int rgb_rejected = 0;
  double rms = kInf;
  double sx = kInf;
  double sy = kInf;
  double sphi = kInf;
  double axial_span = 0.0;
  double lateral_span = 0.0;
  double arc_rad = 0.0;
  double h95 = 0.0;
  double cz_4dof_diff = 0.0;
  double contrast = -1.0;
  std::string reject;
  geometry_msgs::msg::Quaternion orientation;
};

inline double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<long>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

inline double Quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  const double clamped = std::clamp(q, 0.0, 1.0);
  const auto idx = static_cast<size_t>(std::lround(clamped * static_cast<double>(v.size() - 1)));
  const auto it = v.begin() + static_cast<long>(idx);
  std::nth_element(v.begin(), it, v.end());
  return *it;
}

inline double Spread(const std::vector<double>& v, double m) {
  if (v.empty()) return kInf;
  std::vector<double> d;
  d.reserve(v.size());
  for (double x : v) d.push_back(std::abs(x - m));
  return 1.4826 * Median(d);
}

inline double Mm(double m) { return m * 1000.0; }

inline double ColorDistance(const std::array<double, 3>& a, const std::array<double, 3>& b) {
  return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

template <class T>
inline std::vector<T> Thin(const std::vector<T>& v, size_t n) {
  if (v.size() <= n || n == 0) return v;
  std::vector<T> out;
  out.reserve(n);
  const double step = static_cast<double>(v.size()) / static_cast<double>(n);
  for (size_t i = 0; i < n; ++i) out.push_back(v[static_cast<size_t>(i * step)]);
  return out;
}

inline bool Solve(Matrix a, Params b, int n, Params& x) {
  double scale = 0.0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::abs(a[i * 3 + i]));
  if (scale <= 0.0) return false;
  for (int c = 0; c < n; ++c) {
    int pivot = c;
    for (int r = c + 1; r < n; ++r) {
      if (std::abs(a[r * 3 + c]) > std::abs(a[pivot * 3 + c])) pivot = r;
    }
    if (std::abs(a[pivot * 3 + c]) < 1e-12 * scale) return false;
    if (pivot != c) {
      for (int k = 0; k < n; ++k) std::swap(a[c * 3 + k], a[pivot * 3 + k]);
      std::swap(b[c], b[pivot]);
    }
    for (int r = c + 1; r < n; ++r) {
      const double f = a[r * 3 + c] / a[c * 3 + c];
      for (int k = c; k < n; ++k) a[r * 3 + k] -= f * a[c * 3 + k];
      b[r] -= f * b[c];
    }
  }
  for (int r = n - 1; r >= 0; --r) {
    double sum = b[r];
    for (int k = r + 1; k < n; ++k) sum -= a[r * 3 + k] * x[k];
    x[r] = sum / a[r * 3 + r];
  }
  return true;
}

inline bool Invert(const Matrix& a, int n, Matrix& inv) {
  inv.fill(0.0);
  for (int c = 0; c < n; ++c) {
    Params e{};
    e[c] = 1.0;
    Params x{};
    if (!Solve(a, e, n, x)) return false;
    for (int r = 0; r < n; ++r) inv[r * 3 + c] = x[r];
  }
  return true;
}

inline double CylinderRadialResidual(const Pt& p, double cx, double cy, double cz, double phi, double r) {
  const double c = std::cos(phi);
  const double s = std::sin(phi);
  const double lateral = -s * (p.x - cx) + c * (p.y - cy);
  return std::hypot(lateral, p.z - cz) - r;
}

inline double CylinderSdf(const Pt& p, double cx, double cy, double cz, double phi, double r, double half_len) {
  const double c = std::cos(phi);
  const double s = std::sin(phi);
  const double dx = p.x - cx;
  const double dy = p.y - cy;
  const double dz = p.z - cz;
  const double axial = c * dx + s * dy;
  const double lateral = -s * dx + c * dy;
  const double dr = std::hypot(lateral, dz) - r;
  const double da = std::abs(axial) - half_len;
  if (dr > 0.0 || da > 0.0) return std::hypot(std::max(dr, 0.0), std::max(da, 0.0));
  return std::max(dr, da);
}

inline double CylinderCost(const std::vector<Pt>& pts, double cx, double cy, double cz, double phi, double r,
                           double half_len, double tau) {
  const double t2 = tau * tau;
  double sum = 0.0;
  for (const auto& p : pts) {
    const double d = CylinderSdf(p, cx, cy, cz, phi, r, half_len);
    sum += std::min(d * d, t2);
  }
  return sum;
}

inline Support EstimateFloorCandidate(const std::vector<Pt>& obj_floor, const std::vector<Pt>& ring,
                                      double seed_floor_z, const Config& cfg) {
  std::vector<double> zs;
  zs.reserve(obj_floor.size() + ring.size());
  for (const auto& p : obj_floor) {
    if (std::abs(p.z - seed_floor_z) <= cfg.z_margin) zs.push_back(p.z);
  }
  for (const auto& p : ring) {
    if (std::abs(p.z - seed_floor_z) <= cfg.z_margin) zs.push_back(p.z);
  }
  Support s;
  if (static_cast<int>(zs.size()) < cfg.ground_min_points) return s;
  std::sort(zs.begin(), zs.end());
  const double width = 2.0 * cfg.ground_max_spread;
  size_t best_i = 0;
  size_t best_count = 0;
  size_t j = 0;
  for (size_t i = 0; i < zs.size(); ++i) {
    while (j < zs.size() && zs[j] - zs[i] <= width) ++j;
    if (j - i > best_count) {
      best_count = j - i;
      best_i = i;
    }
  }
  if (static_cast<int>(best_count) < cfg.ground_min_points) return s;
  const double center_z = zs[best_i + best_count / 2];
  std::vector<double> kept;
  kept.reserve(best_count);
  for (double z : zs) {
    if (std::abs(z - center_z) <= 2.5 * cfg.ground_max_spread) kept.push_back(z);
  }
  s.count = static_cast<int>(kept.size());
  if (s.count < cfg.ground_min_points) return s;
  s.z = Median(kept);
  s.spread = Spread(kept, s.z);
  s.ok = s.spread <= cfg.ground_max_spread;
  return s;
}

inline Support LocalFloorSupport(const std::vector<Pt>& obj_floor, const std::vector<Pt>& ring, double cx, double cy,
                                 double phi, double r, double half_len, double seed_floor_z, double ref_z,
                                 const Config& cfg) {
  const double c = std::cos(phi);
  const double s = std::sin(phi);
  const double pad = 0.012;
  std::vector<double> zs;
  auto collect = [&](const std::vector<Pt>& src) {
    for (const auto& p : src) {
      if (std::abs(p.z - seed_floor_z) > cfg.z_margin) continue;
      if (std::abs(p.z - ref_z) > 0.020) continue;
      const double dx = p.x - cx;
      const double dy = p.y - cy;
      const double axial = c * dx + s * dy;
      const double lateral = -s * dx + c * dy;
      if (std::abs(axial) > half_len + pad || std::abs(lateral) > r + pad) zs.push_back(p.z);
    }
  };
  collect(obj_floor);
  collect(ring);
  Support out;
  out.count = static_cast<int>(zs.size());
  if (out.count >= cfg.ground_min_points) {
    out.z = Median(zs);
    out.spread = Spread(zs, out.z);
    out.ok = out.spread <= cfg.ground_max_spread;
  }
  return out;
}

inline std::optional<Params> PcaSeed(const std::vector<Pt>& pts, const Params& seed, const Config& cfg) {
  if (pts.size() < 10) return std::nullopt;
  double mx = 0.0;
  double my = 0.0;
  for (const auto& p : pts) {
    mx += p.x;
    my += p.y;
  }
  const double inv_n = 1.0 / static_cast<double>(pts.size());
  mx *= inv_n;
  my *= inv_n;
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
  if (std::hypot(diff, 2.0 * cxy) < 1e-9) return std::nullopt;
  const double phi = 0.5 * std::atan2(2.0 * cxy, diff);
  const double off = std::hypot(mx - seed[0], my - seed[1]);
  if (off > cfg.translation_margin) {
    const double scale = cfg.translation_margin / off;
    mx = seed[0] + (mx - seed[0]) * scale;
    my = seed[1] + (my - seed[1]) * scale;
  }
  return Params{mx, my, phi};
}

inline Params CoarseCylinder(const std::vector<Pt>& pts, const Params& seed, double cz, double r, double half_len,
                             std::optional<double> seed_axis_xy, const Config& cfg) {
  const auto fast_pts = Thin(pts, 200);
  const auto coarse_pts = Thin(pts, static_cast<size_t>(cfg.coarse_points));
  const double step1 = 2.0 * cfg.grid_step;
  const int n1 = std::max(1, static_cast<int>(std::ceil(cfg.translation_margin / step1)));
  const int yaws1 = std::max(1, static_cast<int>(std::ceil(kPi / (2.0 * cfg.yaw_step))));
  const double tau1 = std::max(cfg.coarse_threshold, 0.015);
  struct Cand {
    double cost = kInf;
    Params p{};
  };
  constexpr size_t kKeep = 6;
  std::vector<Cand> top;
  top.reserve(kKeep + 1);
  for (int k = 0; k < yaws1; ++k) {
    const double phi = kPi * k / yaws1;
    for (int i = -n1; i <= n1; ++i) {
      for (int j = -n1; j <= n1; ++j) {
        if (i * i + j * j > n1 * n1) continue;
        const Params p{seed[0] + i * step1, seed[1] + j * step1, phi};
        const double cost = CylinderCost(fast_pts, p[0], p[1], cz, p[2], r, half_len, tau1);
        if (top.size() < kKeep || cost < top.back().cost) {
          top.push_back({cost, p});
          std::sort(top.begin(), top.end(), [](const Cand& a, const Cand& b) { return a.cost < b.cost; });
          if (top.size() > kKeep) top.pop_back();
        }
      }
    }
  }
  std::vector<Params> seeds;
  seeds.reserve(kKeep + 2);
  for (const auto& c : top) seeds.push_back(c.p);
  if (const auto pca = PcaSeed(coarse_pts, seed, cfg)) seeds.push_back(*pca);
  if (seed_axis_xy) seeds.push_back({seed[0], seed[1], *seed_axis_xy});

  Params best = seeds.empty() ? seed : seeds.front();
  double best_cost = kInf;
  for (const auto& c : seeds) {
    for (int dk = -2; dk <= 2; ++dk) {
      const double phi = c[2] + dk * cfg.yaw_step;
      for (int di = -2; di <= 2; ++di) {
        for (int dj = -2; dj <= 2; ++dj) {
          const double x = c[0] + di * cfg.grid_step;
          const double y = c[1] + dj * cfg.grid_step;
          if (std::hypot(x - seed[0], y - seed[1]) > cfg.translation_margin + cfg.grid_step) continue;
          const double cost = CylinderCost(coarse_pts, x, y, cz, phi, r, half_len, cfg.coarse_threshold);
          if (cost < best_cost) {
            best_cost = cost;
            best = {x, y, phi};
          }
        }
      }
    }
  }
  return best;
}

inline void CylinderLateralNormal(const std::vector<Pt>& pts, double cx, double cy, double cz, double phi, double r,
                                  double half_len, double tau, std::array<double, 4>& h, std::array<double, 2>& g,
                                  double& sse, int& k) {
  constexpr double kStep = 1e-6;
  const double vx = -std::sin(phi);
  const double vy = std::cos(phi);
  h.fill(0.0);
  g.fill(0.0);
  sse = 0.0;
  k = 0;
  for (const auto& p : pts) {
    const double res = CylinderSdf(p, cx, cy, cz, phi, r, half_len);
    if (std::abs(res) > tau) continue;
    const double j0 = (CylinderSdf(p, cx + kStep * vx, cy + kStep * vy, cz, phi, r, half_len) -
                       CylinderSdf(p, cx - kStep * vx, cy - kStep * vy, cz, phi, r, half_len)) /
                      (2.0 * kStep);
    const double j1 = (CylinderSdf(p, cx, cy, cz, phi + kStep, r, half_len) -
                       CylinderSdf(p, cx, cy, cz, phi - kStep, r, half_len)) /
                      (2.0 * kStep);
    g[0] += j0 * res;
    g[1] += j1 * res;
    h[0] += j0 * j0;
    h[1] += j0 * j1;
    h[2] += j0 * j1;
    h[3] += j1 * j1;
    sse += res * res;
    ++k;
  }
}

inline void RefineLateralAndAngle(const std::vector<Pt>& pts, double& cx, double& cy, double cz, double& phi,
                                  double r, double half_len, double tau, std::array<double, 4>& h, double& sse,
                                  int& k) {
  std::array<double, 2> g{};
  for (int it = 0; it < 25; ++it) {
    CylinderLateralNormal(pts, cx, cy, cz, phi, r, half_len, tau, h, g, sse, k);
    if (k <= 2) break;
    h[0] += 1e-9 + 1e-6 * h[0];
    h[3] += 1e-9 + 1e-6 * h[3];
    const double det = h[0] * h[3] - h[1] * h[2];
    if (std::abs(det) <= 1e-18) break;
    const double d_perp = (-g[0] * h[3] + g[1] * h[1]) / det;
    const double d_phi = (-h[0] * g[1] + h[2] * g[0]) / det;
    const double vx = -std::sin(phi);
    const double vy = std::cos(phi);
    const double base = CylinderCost(pts, cx, cy, cz, phi, r, half_len, tau);
    double scale = 1.0;
    bool moved = false;
    for (int t = 0; t < 6 && !moved; ++t, scale *= 0.5) {
      const double nx = cx + scale * d_perp * vx;
      const double ny = cy + scale * d_perp * vy;
      const double np = phi + scale * d_phi;
      if (CylinderCost(pts, nx, ny, cz, np, r, half_len, tau) < base) {
        cx = nx;
        cy = ny;
        phi = np;
        moved = true;
      }
    }
    if (!moved || (std::abs(d_perp) + std::abs(d_phi) * half_len) * scale < 1e-6) break;
  }
  CylinderLateralNormal(pts, cx, cy, cz, phi, r, half_len, tau, h, g, sse, k);
}

inline void RecenterAxial(const std::vector<Pt>& pts, double& cx, double& cy, double cz, double phi, double r,
                          double half_len, double tau) {
  const double ux = std::cos(phi);
  const double uy = std::sin(phi);
  std::vector<double> axials;
  axials.reserve(pts.size());
  for (const auto& p : pts) {
    if (std::abs(CylinderRadialResidual(p, cx, cy, cz, phi, r)) > tau) continue;
    const double a = ux * (p.x - cx) + uy * (p.y - cy);
    if (std::abs(a) <= half_len + tau) axials.push_back(a);
  }
  if (axials.size() < 10) return;
  const double a_lo = Quantile(axials, 0.005);
  const double a_hi = Quantile(axials, 0.995);
  const double shift = 0.5 * (a_lo + a_hi);
  cx += shift * ux;
  cy += shift * uy;
}

inline bool Check4DofHeight(const std::vector<Pt>& pts, double cx, double cy, double cz, double phi, double r,
                           double half_len, const Config& cfg, double& cz_diff) {
  double cur_x = cx;
  double cur_y = cy;
  double cur_z = cz;
  double cur_phi = phi;
  const double tau = cfg.inlier_threshold;
  constexpr double kStep = 1e-6;
  Matrix h{};
  Params g{};
  double sse = 0.0;
  int k = 0;
  auto normal3 = [&]() {
    const double vx = -std::sin(cur_phi);
    const double vy = std::cos(cur_phi);
    h.fill(0.0);
    g.fill(0.0);
    sse = 0.0;
    k = 0;
    for (const auto& p : pts) {
      const double res = CylinderSdf(p, cur_x, cur_y, cur_z, cur_phi, r, half_len);
      if (std::abs(res) > tau) continue;
      Params jac{};
      jac[0] = (CylinderSdf(p, cur_x + kStep * vx, cur_y + kStep * vy, cur_z, cur_phi, r, half_len) -
                CylinderSdf(p, cur_x - kStep * vx, cur_y - kStep * vy, cur_z, cur_phi, r, half_len)) /
               (2.0 * kStep);
      jac[1] = (CylinderSdf(p, cur_x, cur_y, cur_z + kStep, cur_phi, r, half_len) -
                CylinderSdf(p, cur_x, cur_y, cur_z - kStep, cur_phi, r, half_len)) /
               (2.0 * kStep);
      jac[2] = (CylinderSdf(p, cur_x, cur_y, cur_z, cur_phi + kStep, r, half_len) -
                CylinderSdf(p, cur_x, cur_y, cur_z, cur_phi - kStep, r, half_len)) /
               (2.0 * kStep);
      for (int a = 0; a < 3; ++a) {
        g[a] += jac[a] * res;
        for (int b = 0; b < 3; ++b) h[a * 3 + b] += jac[a] * jac[b];
      }
      sse += res * res;
      ++k;
    }
  };
  for (int it = 0; it < 15; ++it) {
    normal3();
    if (k <= 3) break;
    for (int a = 0; a < 3; ++a) h[a * 3 + a] += 1e-9 + 1e-6 * h[a * 3 + a];
    Params rhs{-g[0], -g[1], -g[2]};
    Params step{};
    if (!Solve(h, rhs, 3, step)) break;
    const double vx = -std::sin(cur_phi);
    const double vy = std::cos(cur_phi);
    const double base = CylinderCost(pts, cur_x, cur_y, cur_z, cur_phi, r, half_len, tau);
    double scale = 1.0;
    bool moved = false;
    for (int t = 0; t < 6 && !moved; ++t, scale *= 0.5) {
      const double nx = cur_x + scale * step[0] * vx;
      const double ny = cur_y + scale * step[0] * vy;
      const double nz = cur_z + scale * step[1];
      const double np = cur_phi + scale * step[2];
      if (CylinderCost(pts, nx, ny, nz, np, r, half_len, tau) < base) {
        cur_x = nx;
        cur_y = ny;
        cur_z = nz;
        cur_phi = np;
        moved = true;
      }
    }
    if (!moved || (std::hypot(step[0], step[1]) + std::abs(step[2]) * half_len) * scale < 1e-6) break;
  }
  normal3();
  cz_diff = cur_z - cz;
  if (k <= 3) return true;
  Matrix inv{};
  if (!Invert(h, 3, inv)) return true;
  const double sigma2 = std::max(sse / (k - 3), cfg.sensor_sigma * cfg.sensor_sigma);
  const double sz_free = std::sqrt(std::max(0.0, sigma2 * inv[4]));
  if (sz_free > 2.0 * cfg.max_center_std) return true;
  return std::abs(cz_diff) <= cfg.support_tolerance;
}

inline CylinderFitResult FitHorizontalCylinder(const std::vector<Pt>& obj, const std::vector<Pt>& obj_floor,
                                               const std::vector<Pt>& ring, const Support& ground,
                                               const std::optional<std::array<double, 3>>& floor_rgb,
                                               const Params& seed, double seed_floor_z,
                                               std::optional<double> seed_axis_xy, double r, double len,
                                               const Config& cfg) {
  CylinderFitResult res;
  const double diam = 2.0 * r;
  const double half_len = 0.5 * len;
  Support init_floor = ground;
  std::string support_source = "floor ring";
  if (!init_floor.ok) {
    init_floor = EstimateFloorCandidate(obj_floor, ring, seed_floor_z, cfg);
    support_source = "local floor";
  }
  if (!init_floor.ok) {
    res.support_z = seed_floor_z;
    res.support_count = ground.count;
    res.support_spread = ground.spread;
    res.support_source = "none";
    res.reject = "bottom z unconstrained: no reliable floor support in this view";
    return res;
  }

  std::vector<Pt> pts;
  pts.reserve(obj.size());
  int n_high = 0;
  for (const auto& p : obj) {
    const double t = p.z - init_floor.z;
    if (floor_rgb && p.color && t < cfg.rgb_floor_band && ColorDistance(p.rgb, *floor_rgb) < cfg.rgb_floor_distance) {
      ++res.rgb_rejected;
      continue;
    }
    if (t > diam + 0.015 && t <= len + cfg.inlier_threshold + 0.02) {
      ++n_high;
      continue;
    }
    if (t >= cfg.ground_clearance && t <= diam + 0.020) pts.push_back(p);
  }
  pts = Thin(pts, static_cast<size_t>(cfg.max_points));
  res.total_points = static_cast<int>(pts.size());
  res.support_z = init_floor.z;
  res.support_spread = init_floor.spread;
  res.support_count = init_floor.count;
  res.support_source = support_source;
  if (res.total_points < cfg.min_points) {
    res.reject = "too few object points above floor";
    return res;
  }
  const int max_high_outliers = std::max(10, static_cast<int>(0.03 * static_cast<double>(res.total_points + n_high)));
  if (n_high > max_high_outliers) {
    res.reject = "points above horizontal cylinder height: ambiguous or non-horizontal orientation";
    return res;
  }

  double cz = init_floor.z + r;
  const Params coarse = CoarseCylinder(pts, seed, cz, r, half_len, seed_axis_xy, cfg);
  double cx = coarse[0];
  double cy = coarse[1];
  double phi = coarse[2];
  std::array<double, 4> h22{};
  double sse = 0.0;
  int k = 0;
  RefineLateralAndAngle(pts, cx, cy, cz, phi, r, half_len, cfg.coarse_threshold, h22, sse, k);
  RecenterAxial(pts, cx, cy, cz, phi, r, half_len, cfg.coarse_threshold);
  RefineLateralAndAngle(pts, cx, cy, cz, phi, r, half_len, cfg.inlier_threshold, h22, sse, k);
  RecenterAxial(pts, cx, cy, cz, phi, r, half_len, cfg.inlier_threshold);
  RefineLateralAndAngle(pts, cx, cy, cz, phi, r, half_len, cfg.inlier_threshold, h22, sse, k);

  const Support local_floor = LocalFloorSupport(obj_floor, ring, cx, cy, phi, r, half_len, seed_floor_z,
                                                init_floor.z, cfg);
  Support support = init_floor;
  if (ground.ok && local_floor.ok) {
    if (std::abs(ground.z - local_floor.z) > cfg.support_tolerance) {
      res.cx = cx;
      res.cy = cy;
      res.cz = cz;
      res.support_z = local_floor.z;
      res.support_spread = local_floor.spread;
      res.support_count = local_floor.count;
      res.support_source = "unresolved (ring vs local floor conflict)";
      res.reject = "floor ring and local floor disagree on support height";
      return res;
    }
    support = local_floor;
    support_source = "local floor (ring agrees)";
  } else if (local_floor.ok) {
    support = local_floor;
    support_source = "local floor";
  } else if (ground.ok) {
    support = ground;
    support_source = "floor ring";
  } else {
    support = Support{};
  }
  if (!support.ok) {
    res.support_source = "none";
    res.reject = "bottom z unconstrained: no reliable floor support around cylinder";
    return res;
  }

  if (std::abs((support.z + r) - cz) > 5e-4) {
    cz = support.z + r;
    RefineLateralAndAngle(pts, cx, cy, cz, phi, r, half_len, cfg.inlier_threshold, h22, sse, k);
    RecenterAxial(pts, cx, cy, cz, phi, r, half_len, cfg.inlier_threshold);
    RefineLateralAndAngle(pts, cx, cy, cz, phi, r, half_len, cfg.inlier_threshold, h22, sse, k);
  }

  double canon_phi = std::remainder(phi, kPi);
  if (canon_phi <= -kPi / 2.0) canon_phi += kPi;
  if (canon_phi > kPi / 2.0) canon_phi -= kPi;
  const double ux = std::cos(canon_phi);
  const double uy = std::sin(canon_phi);
  const double vx = -uy;
  const double vy = ux;

  std::vector<double> axials;
  std::vector<double> lats;
  std::vector<double> hs;
  std::vector<double> thetas;
  std::vector<double> h_left;
  std::vector<double> h_right;
  std::array<int, 6> bins{};
  int n_end = 0;
  double contrast_sum = 0.0;
  int contrast_n = 0;

  for (const auto& p : pts) {
    const double sdf = CylinderSdf(p, cx, cy, cz, canon_phi, r, half_len);
    if (std::abs(sdf) > cfg.inlier_threshold) continue;
    const double dx = p.x - cx;
    const double dy = p.y - cy;
    const double a = ux * dx + uy * dy;
    const double l = vx * dx + vy * dy;
    const double h = p.z - support.z;
    const double dz = p.z - cz;
    axials.push_back(a);
    lats.push_back(l);
    hs.push_back(h);
    thetas.push_back(std::atan2(l, dz));
    if (a < -0.15 * len) h_left.push_back(h);
    if (a > 0.15 * len) h_right.push_back(h);
    const int bin = std::clamp(static_cast<int>(std::floor((a + half_len) / len * 6.0)), 0, 5);
    ++bins[bin];
    if (std::abs(a) >= half_len - 0.015) ++n_end;
    if (floor_rgb && p.color) {
      contrast_sum += ColorDistance(p.rgb, *floor_rgb);
      ++contrast_n;
    }
  }

  res.cx = cx;
  res.cy = cy;
  res.cz = cz;
  res.ux = ux;
  res.uy = uy;
  res.phi = canon_phi;
  res.support_z = support.z;
  res.support_spread = support.spread;
  res.support_count = support.count;
  res.support_source = support_source;
  res.inliers = static_cast<int>(axials.size());
  res.rms = k > 0 ? std::sqrt(sse / k) : kInf;
  if (contrast_n > 0) res.contrast = contrast_sum / contrast_n;

  tf2::Quaternion q;
  q.setRPY(0.0, kPi / 2.0, canon_phi);
  q.normalize();
  res.orientation = tf2::toMsg(q);

  if (res.inliers > 0) {
    res.axial_span = Quantile(axials, 0.995) - Quantile(axials, 0.005);
    res.lateral_span = Quantile(lats, 0.98) - Quantile(lats, 0.02);
    res.arc_rad = Quantile(thetas, 0.98) - Quantile(thetas, 0.02);
    res.h95 = Quantile(hs, 0.95);
  }

  const double det = h22[0] * h22[3] - h22[1] * h22[2];
  if (res.inliers > 2 && std::abs(det) > 1e-18) {
    const double sigma2 = std::max(sse / (res.inliers - 2), cfg.sensor_sigma * cfg.sensor_sigma);
    const double inv00 = h22[3] / det;
    const double inv11 = h22[0] / det;
    const double sigma_perp = std::sqrt(std::max(0.0, sigma2 * inv00));
    res.sphi = std::sqrt(std::max(0.0, sigma2 * inv11));
    const double slack = std::max(0.0, len - res.axial_span);
    const double sigma_par = std::hypot(cfg.sensor_sigma / std::sqrt(static_cast<double>(std::max(1, n_end))),
                                        0.2 * slack);
    res.sx = std::hypot(ux * sigma_par, vx * sigma_perp);
    res.sy = std::hypot(uy * sigma_par, vy * sigma_perp);
  }

  const bool height_ok = Check4DofHeight(pts, cx, cy, cz, canon_phi, r, half_len, cfg, res.cz_4dof_diff);

  int populated_bins = 0;
  for (int b : bins) {
    if (b >= 3) ++populated_bins;
  }
  const double ratio = res.total_points > 0 ? static_cast<double>(res.inliers) / res.total_points : 0.0;
  const double offset = std::hypot(cx - seed[0], cy - seed[1]);
  const double h05 = res.inliers > 0 ? Quantile(hs, 0.05) : 0.0;
  const int min_half = std::max(5, cfg.min_inliers / 6);
  const bool halves_ok = static_cast<int>(h_left.size()) >= min_half && static_cast<int>(h_right.size()) >= min_half;
  const bool level_ok =
      halves_ok && std::abs(Quantile(h_left, 0.90) - Quantile(h_right, 0.90)) <= 0.015 &&
      Quantile(h_left, 0.90) >= 0.55 * diam && Quantile(h_right, 0.90) >= 0.55 * diam;

  if (res.inliers < cfg.min_inliers) {
    res.reject = "too few inliers";
  } else if (ratio < cfg.min_inlier_ratio) {
    res.reject = "inlier ratio " + std::to_string(ratio) + " below minimum (occluded or wrong model)";
  } else if (res.rms > cfg.max_residual) {
    res.reject = "residual above maximum";
  } else if (!height_ok) {
    res.reject = "cylinder surface height disagrees with floor support";
  } else if (!(res.h95 >= 0.65 * diam && res.h95 <= diam + 0.012 && res.h95 - h05 >= 0.25 * diam)) {
    res.reject = "measured elevation inconsistent with horizontal cylinder";
  } else if (!level_ok) {
    res.reject = "cylinder axis not level on floor or incomplete halves";
  } else if (res.axial_span < 0.75 * len || populated_bins < 5) {
    res.reject = "insufficient visible axial length";
  } else if (res.axial_span > len + 3.0 * cfg.inlier_threshold) {
    res.reject = "axial span exceeds cylinder length";
  } else if (res.lateral_span < 0.45 * diam || res.arc_rad < 50.0 * kPi / 180.0) {
    res.reject = "insufficient visible lateral cylinder surface";
  } else if (!(res.sx <= cfg.max_center_std && res.sy <= cfg.max_center_std)) {
    res.reject = "ill-conditioned center (view sees too little of the cylinder)";
  } else if (!(res.sphi <= cfg.max_yaw_std)) {
    res.reject = "ill-conditioned axis angle (view sees too little of the cylinder)";
  } else if (offset > cfg.translation_margin + cfg.grid_step) {
    res.reject = "estimate outside the seed search window";
  } else if (std::abs(support.z - seed_floor_z) > cfg.z_margin) {
    res.reject = "bottom height outside the seed window";
  } else {
    res.success = true;
  }
  return res;
}

}
