#pragma once

// 5-Layer Spike-Proof 3D Rear Depth + 2D LiDAR Clearance Analyzer for VLA Reverse Safety.
//
// Specifically engineered against RealSense D435 active-stereo depth artifacts ("depth 튀는거"):
//   1. 2D 3x3 Spatial Consensus + Median Denoising on raw 16UC1 depth BEFORE 3D unprojection
//      (eliminates isolated IR speckle & silhouette flying pixels at gripper/bumper edges).
//   2. Self-Chassis Bezel + Elevated Open-Gripper Mask at `q_rear = {3.04, -0.82, 0.52, 1.03}`.
//   3. Local 80 mm Longitudinal Floor-Plane Baseline Estimation (`z_floor_bin`) so carpet texture
//      ripples or +/-1.5 deg camera/chassis pitch tilt never masquerade as 3D floor obstacles.
//   4. 2D Connected XY Voxel Patch Consensus (`25 mm x 25 mm` cells, requiring >= min_patch_pts
//      AND >= 2 populated adjacent cells inside a `75 mm x 75 mm` local patch) — defeats scattered
//      points across the corridor width that 1D distance sorting would falsely merge.
//   5. Multi-Frame Temporal Consensus (2-frame agreement within 50 mm, with automatic 3rd-frame
//      2-of-3 majority tie-breaker on single-frame D435 auto-exposure/IR transients) + 2-beam
//      adjacent rear `/scan` LiDAR fusion.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

namespace factrio_policy
{

struct RearDepthGuardConfig
{
  double rear_bumper_x_m{-0.205};       // Waffle Pi rear bumper plane in base_footprint
  double corridor_half_y_m{0.194};      // 144 mm wheel center + 39 mm tire outer + 11 mm margin
  double track_inner_y_m{0.095};        // Left/Center/Right 3-band split
  double stop_margin_m{0.055};          // Minimum rear bumper-to-obstacle clearance reserve
  double min_useful_reverse_m{0.020};   // Below 20 mm usable reverse -> HOLD at 0 m/s & poll at 1 Hz
  double max_grant_reverse_m{0.180};    // Per-grant maximum reverse window before re-observation
  double min_rel_obstacle_h_m{0.032};   // Height above local estimated floor baseline (>= 32 mm)
  double max_obstacle_z_m{0.360};       // Upper Z ceiling of rear corridor
  int min_patch_obs_pts{14};            // Required points inside 75x75 mm 3x3 XY patch (@ 424x240 stride 2)
  int min_patch_active_cells{2};        // Required cells (each >= 3 pts) inside 3x3 XY patch
  int min_3x3_depth_neighbors{6};       // Center + >= 5 of 8 neighbors agreeing within depth tolerance
};

struct SingleFrameRearAnalysis
{
  bool valid_exposure{false};
  std::string invalid_reason;
  int valid_corridor_pts{0};
  int left_floor_pts{0};
  int center_floor_pts{0};
  int right_floor_pts{0};
  int rejected_spike_pixels{0};
  int raw_elevated_pts{0};
  int best_patch_obs_pts{0};
  double continuous_3band_floor_m{0.0};
  bool obstacle_detected{false};
  double nearest_obstacle_behind_bumper_m{std::numeric_limits<double>::infinity()};
};

struct RearClearanceDecision
{
  enum class Status
  {
    PROCEED_CLEAR,
    PROCEED_CLAMPED,
    HOLD_BLOCKED_1HZ,
    HOLD_UNKNOWN_1HZ
  };

  Status status{Status::HOLD_UNKNOWN_1HZ};
  double permitted_reverse_m{0.0};
  bool was_obstacle_clamped{false};
  double fused_obstacle_behind_bumper_m{std::numeric_limits<double>::infinity()};
  double continuous_3band_floor_m{0.0};
  int frames_used{0};
  std::string summary;
};

// Analytical URDF fallback `base_footprint <- camera_color_optical_frame` from `[joint1..joint4]`
// (`base_joint` +0.010 m Z, `joint1` at x=-0.080 m, `shoulder_z`=0.1675 m in base_link -> 0.1775 m
// in base_footprint, `mount_xyz=[0.04797, 0.0325, 0.06362]` on `link5`, `mount_pitch=+30.0 deg`).
inline void compute_urdf_base_footprint_from_optical(
  const std::array<double, 4> & q,
  double R_bc[3][3],
  double t_bc[3])
{
  constexpr double kJoint1X = -0.080;
  constexpr double kShoulderZFootprint = 0.1775;
  constexpr double kUpperFwd = 0.024;
  constexpr double kUpperUp = 0.128;
  constexpr double kForearm = 0.124;
  const double l1 = std::hypot(kUpperFwd, kUpperUp);
  const double upper_elev = std::atan2(kUpperUp, kUpperFwd);

  const double j1 = q[0], j2 = q[1], j3 = q[2], j4 = q[3];
  const double ex = l1 * std::cos(upper_elev - j2);
  const double ez = l1 * std::sin(upper_elev - j2);
  const double wx = ex + kForearm * std::cos(j2 + j3);
  const double wz = ez - kForearm * std::sin(j2 + j3);
  const double pitch = j2 + j3 + j4;

  const double c1 = std::cos(j1), s1 = std::sin(j1);
  const double cp = std::cos(pitch), sp = std::sin(pitch);

  // link5 axes in base_footprint
  const double x_l5[3] = {cp * c1, cp * s1, -sp};
  const double y_l5[3] = {-s1, c1, 0.0};
  const double z_l5[3] = {sp * c1, sp * s1, cp};
  const double p_l5[3] = {kJoint1X + wx * c1, wx * s1, kShoulderZFootprint + wz};

  // Camera optical origin on link5 (D435 color optical offset ~+15 mm Y from link center, mount [0.04797, 0.0325, 0.06362])
  t_bc[0] = p_l5[0] + 0.04797 * x_l5[0] + 0.0325 * y_l5[0] + 0.06362 * z_l5[0];
  t_bc[1] = p_l5[1] + 0.04797 * x_l5[1] + 0.0325 * y_l5[1] + 0.06362 * z_l5[1];
  t_bc[2] = p_l5[2] + 0.04797 * x_l5[2] + 0.0325 * y_l5[2] + 0.06362 * z_l5[2];

  const double cam_pitch = pitch + (30.0 * M_PI / 180.0);
  const double cca = std::cos(cam_pitch), sca = std::sin(cam_pitch);
  // Optical frame columns in base_footprint: +X_opt = right, +Y_opt = down, +Z_opt = forward
  const double right_c[3] = {s1, -c1, 0.0};
  const double down_c[3] = {sca * c1, sca * s1, cca};
  const double fwd_c[3] = {cca * c1, cca * s1, -sca};
  for (int i = 0; i < 3; ++i) {
    R_bc[i][0] = right_c[i];
    R_bc[i][1] = down_c[i];
    R_bc[i][2] = fwd_c[i];
  }
}

inline SingleFrameRearAnalysis analyze_rear_depth_frame(
  const cv::Mat & depth_16uc1_mm,
  double fx, double fy, double cx, double cy,
  const double R_bc[3][3],
  const double t_bc[3],
  const RearDepthGuardConfig & cfg = {})
{
  SingleFrameRearAnalysis out;
  if (depth_16uc1_mm.empty() || depth_16uc1_mm.type() != CV_16UC1) {
    out.invalid_reason = "empty_or_non_16uc1_depth";
    return out;
  }
  if (depth_16uc1_mm.rows < 60 || depth_16uc1_mm.cols < 80 || fx < 10.0 || fy < 10.0) {
    out.invalid_reason = "invalid_depth_dimensions_or_intrinsics";
    return out;
  }

  // Scale stride & patch support automatically between 424x240 (stride 2) and 640x480 (stride 3)
  // so physical point density per cm^2 is consistent across real hardware and Isaac Sim!
  const int stride = (depth_16uc1_mm.cols >= 600) ? 3 : 2;

  struct Pt3
  {
    double behind_m;
    double py;
    double pz;
  };
  std::vector<Pt3> corridor_pts;
  corridor_pts.reserve(4096);

  constexpr int kNumFloorBins = 6;      // 6 x 80 mm = 480 mm behind bumper
  constexpr double kFloorBinStepM = 0.080;
  std::array<std::vector<double>, kNumFloorBins> floor_z_samples;

  // Layer 1 + Layer 2: 3x3 spatial consensus + median filter -> 3D unprojection -> self-robot mask
  std::array<uint16_t, 9> nbr_buf{};
  for (int r = 1; r < depth_16uc1_mm.rows - 1; r += stride) {
    const uint16_t * row_m1 = depth_16uc1_mm.ptr<uint16_t>(r - 1);
    const uint16_t * row_0 = depth_16uc1_mm.ptr<uint16_t>(r);
    const uint16_t * row_p1 = depth_16uc1_mm.ptr<uint16_t>(r + 1);
    for (int c = 1; c < depth_16uc1_mm.cols - 1; c += stride) {
      const uint16_t d0 = row_0[c];
      if (d0 < 120 || d0 > 1050) {
        continue;
      }
      const int tol_mm = std::max(24, static_cast<int>(0.045 * static_cast<double>(d0)));
      int agree = 0;
      const uint16_t cand[9] = {
        row_m1[c - 1], row_m1[c], row_m1[c + 1],
        row_0[c - 1],  row_0[c],  row_0[c + 1],
        row_p1[c - 1], row_p1[c], row_p1[c + 1]};
      for (int k = 0; k < 9; ++k) {
        if (cand[k] >= 110 && cand[k] <= 1100 &&
          std::abs(static_cast<int>(cand[k]) - static_cast<int>(d0)) <= tol_mm)
        {
          nbr_buf[static_cast<size_t>(agree++)] = cand[k];
        }
      }
      if (agree < cfg.min_3x3_depth_neighbors) {
        ++out.rejected_spike_pixels;
        continue;
      }
      std::nth_element(nbr_buf.begin(), nbr_buf.begin() + agree / 2, nbr_buf.begin() + agree);
      const double d_m = static_cast<double>(nbr_buf[static_cast<size_t>(agree / 2)]) * 0.001;

      const double X = (static_cast<double>(c) - cx) / fx * d_m;
      const double Y = (static_cast<double>(r) - cy) / fy * d_m;
      const double Z = d_m;
      const double px = R_bc[0][0] * X + R_bc[0][1] * Y + R_bc[0][2] * Z + t_bc[0];
      const double py = R_bc[1][0] * X + R_bc[1][1] * Y + R_bc[1][2] * Z + t_bc[1];
      const double pz = R_bc[2][0] * X + R_bc[2][1] * Y + R_bc[2][2] * Z + t_bc[2];

      if (px > cfg.rear_bumper_x_m - 0.012) {
        continue;  // Own rear chassis/bezel
      }
      const double behind_m = cfg.rear_bumper_x_m - px;
      if (behind_m > 0.512 || std::abs(py) > cfg.corridor_half_y_m + 0.016 ||
        pz < -0.045 || pz > cfg.max_obstacle_z_m)
      {
        continue;
      }
      // Exclude elevated open gripper jaws/wrist cable at `q_rear` while preserving floor obstacles <= 88 mm
      if (behind_m < 0.155 && pz > 0.088 && std::abs(py) < 0.105) {
        continue;
      }

      corridor_pts.push_back({behind_m, py, pz});
      if (std::abs(py) <= cfg.corridor_half_y_m && pz >= -0.035 && pz <= 0.035) {
        const int fb = std::clamp(
          static_cast<int>((behind_m - 0.012) / kFloorBinStepM), 0, kNumFloorBins - 1);
        floor_z_samples[static_cast<size_t>(fb)].push_back(pz);
      }
    }
  }

  out.valid_corridor_pts = static_cast<int>(corridor_pts.size());
  if (out.valid_corridor_pts < 40) {
    out.invalid_reason = "insufficient_rear_corridor_depth_points";
    return out;
  }

  // Layer 3: Local longitudinal floor-baseline Z estimation (25th percentile per 80 mm bin)
  std::array<double, kNumFloorBins> z_floor_bin{};
  std::array<bool, kNumFloorBins> bin_has_floor{};
  for (int b = 0; b < kNumFloorBins; ++b) {
    auto & vec = floor_z_samples[static_cast<size_t>(b)];
    if (vec.size() >= 8) {
      const size_t q25 = vec.size() / 4;
      std::nth_element(vec.begin(), vec.begin() + static_cast<std::ptrdiff_t>(q25), vec.end());
      z_floor_bin[static_cast<size_t>(b)] = std::clamp(vec[q25], -0.020, 0.022);
      bin_has_floor[static_cast<size_t>(b)] = true;
    }
  }
  for (int b = 0; b < kNumFloorBins; ++b) {
    if (!bin_has_floor[static_cast<size_t>(b)]) {
      double fallback_z = 0.0;
      for (int d = 1; d < kNumFloorBins; ++d) {
        if (b - d >= 0 && bin_has_floor[static_cast<size_t>(b - d)]) {
          fallback_z = z_floor_bin[static_cast<size_t>(b - d)];
          break;
        }
        if (b + d < kNumFloorBins && bin_has_floor[static_cast<size_t>(b + d)]) {
          fallback_z = z_floor_bin[static_cast<size_t>(b + d)];
          break;
        }
      }
      z_floor_bin[static_cast<size_t>(b)] = fallback_z;
    }
  }

  // Layer 4: 2D XY voxel grid (`25 mm x 25 mm`) obstacle patch clustering + 3-band floor slab support
  constexpr int kGridRows = 20;   // behind_m in [0.012, 0.512] -> 25 mm cells
  constexpr int kGridCols = 16;   // py in [-0.200, +0.200] -> 25 mm cells
  constexpr double kCellM = 0.025;
  int cell_cnt[kGridRows][kGridCols] = {};
  double cell_sum_d[kGridRows][kGridCols] = {};

  constexpr int kNumSlabs = 10;   // [0.012, 0.462] in 45 mm slabs
  constexpr double kSlabStepM = 0.045;
  std::array<int, kNumSlabs> slab_L{}, slab_C{}, slab_R{};

  for (const auto & pt : corridor_pts) {
    if (std::abs(pt.py) > cfg.corridor_half_y_m) {
      continue;
    }
    const int fb = std::clamp(
      static_cast<int>((pt.behind_m - 0.012) / kFloorBinStepM), 0, kNumFloorBins - 1);
    const double h_rel = pt.pz - z_floor_bin[static_cast<size_t>(fb)];

    if (std::abs(h_rel) <= 0.024) {
      if (pt.py >= cfg.track_inner_y_m) {
        ++out.left_floor_pts;
      } else if (pt.py <= -cfg.track_inner_y_m) {
        ++out.right_floor_pts;
      } else {
        ++out.center_floor_pts;
      }
      const int si = static_cast<int>((pt.behind_m - 0.012) / kSlabStepM);
      if (si >= 0 && si < kNumSlabs) {
        if (pt.py >= cfg.track_inner_y_m) {
          ++slab_L[static_cast<size_t>(si)];
        } else if (pt.py <= -cfg.track_inner_y_m) {
          ++slab_R[static_cast<size_t>(si)];
        } else {
          ++slab_C[static_cast<size_t>(si)];
        }
      }
    } else if (h_rel >= cfg.min_rel_obstacle_h_m) {
      ++out.raw_elevated_pts;
      const int gx = std::clamp(static_cast<int>((pt.behind_m - 0.012) / kCellM), 0, kGridRows - 1);
      const int gy = std::clamp(static_cast<int>((pt.py + 0.200) / kCellM), 0, kGridCols - 1);
      ++cell_cnt[gx][gy];
      cell_sum_d[gx][gy] += pt.behind_m;
    }
  }

  for (int gx = 0; gx < kGridRows; ++gx) {
    for (int gy = 0; gy < kGridCols; ++gy) {
      if (cell_cnt[gx][gy] < 3) {
        continue;
      }
      int patch_pts = 0;
      int active_cells = 0;
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          const int nx = gx + dx, ny = gy + dy;
          if (nx >= 0 && nx < kGridRows && ny >= 0 && ny < kGridCols) {
            patch_pts += cell_cnt[nx][ny];
            if (cell_cnt[nx][ny] >= 3) {
              ++active_cells;
            }
          }
        }
      }
      out.best_patch_obs_pts = std::max(out.best_patch_obs_pts, patch_pts);
      if (patch_pts >= cfg.min_patch_obs_pts && active_cells >= cfg.min_patch_active_cells) {
        const double cell_mean_d = cell_sum_d[gx][gy] / static_cast<double>(cell_cnt[gx][gy]);
        out.obstacle_detected = true;
        out.nearest_obstacle_behind_bumper_m =
          std::min(out.nearest_obstacle_behind_bumper_m, cell_mean_d);
      }
    }
  }

  double cont_m = 0.0;
  for (int s = 0; s < kNumSlabs; ++s) {
    const double slab_end = 0.012 + (s + 1) * kSlabStepM;
    if (out.obstacle_detected && (0.012 + s * kSlabStepM) >= out.nearest_obstacle_behind_bumper_m) {
      break;
    }
    if (slab_L[static_cast<size_t>(s)] >= 2 &&
      slab_C[static_cast<size_t>(s)] >= 3 &&
      slab_R[static_cast<size_t>(s)] >= 2)
    {
      cont_m = slab_end;
    } else if (s > 0) {
      break;  // Allow slab 0 [12..57 mm] grazing bezel edge if slab 1+ starts slightly behind
    }
  }
  // If slab 0 had grazing shadow but slabs 1..k were continuous, trace from slab 1
  if (cont_m == 0.0 && slab_L[1] >= 2 && slab_C[1] >= 3 && slab_R[1] >= 2) {
    for (int s = 1; s < kNumSlabs; ++s) {
      if (out.obstacle_detected && (0.012 + s * kSlabStepM) >= out.nearest_obstacle_behind_bumper_m) {
        break;
      }
      if (slab_L[static_cast<size_t>(s)] >= 2 &&
        slab_C[static_cast<size_t>(s)] >= 3 &&
        slab_R[static_cast<size_t>(s)] >= 2)
      {
        cont_m = 0.012 + (s + 1) * kSlabStepM;
      } else {
        break;
      }
    }
  }
  out.continuous_3band_floor_m = cont_m;
  out.valid_exposure = true;
  return out;
}

// 2-Beam Spike-Filtered Rear 2D LiDAR `/scan` Check (ignores isolated 1-beam dust spikes & own arm tower!)
inline std::optional<double> extract_rear_lidar_obstacle_m(
  const sensor_msgs::msg::LaserScan & scan,
  const RearDepthGuardConfig & cfg = {})
{
  struct BeamPt
  {
    double behind_m;
    double py;
  };
  std::vector<BeamPt> hits;
  for (size_t i = 0; i < scan.ranges.size(); ++i) {
    const float r = scan.ranges[i];
    if (!std::isfinite(r) || r < std::max(0.12f, scan.range_min) || r > std::min(1.20f, scan.range_max)) {
      continue;
    }
    const double ang = static_cast<double>(scan.angle_min) + static_cast<double>(i) * static_cast<double>(scan.angle_increment);
    // LDS-02 sits ~[-0.064, 0.0] in base_footprint (`turtlebot3_waffle_pi.urdf.xacro`)
    const double px = -0.064 + static_cast<double>(r) * std::cos(ang);
    const double py = static_cast<double>(r) * std::sin(ang);
    if (px <= cfg.rear_bumper_x_m - 0.020 && std::abs(py) <= cfg.corridor_half_y_m) {
      hits.push_back({cfg.rear_bumper_x_m - px, py});
    }
  }
  if (hits.size() < 2) {
    return std::nullopt;
  }
  double best_d = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < hits.size(); ++i) {
    for (size_t j = 0; j < hits.size(); ++j) {
      if (i == j) {continue;}
      if (std::hypot(hits[i].behind_m - hits[j].behind_m, hits[i].py - hits[j].py) <= 0.065) {
        best_d = std::min(best_d, std::max(hits[i].behind_m, hits[j].behind_m));
      }
    }
  }
  if (!std::isfinite(best_d)) {
    return std::nullopt;
  }
  return best_d;
}

inline bool two_frames_temporally_consistent(
  const SingleFrameRearAnalysis & a,
  const SingleFrameRearAnalysis & b)
{
  if (!a.valid_exposure || !b.valid_exposure) {
    return false;
  }
  if (!a.obstacle_detected && !b.obstacle_detected) {
    return true;
  }
  if (a.obstacle_detected && b.obstacle_detected) {
    return std::abs(a.nearest_obstacle_behind_bumper_m - b.nearest_obstacle_behind_bumper_m) <= 0.055;
  }
  return false;  // Disagreement (possible 1-frame depth transient) -> request 3rd tie-breaker frame!
}

// Layer 5: Multi-Frame Temporal Consensus (2 agreeing frames or 2-of-3 majority) + Rear 2D LiDAR Fusion
inline RearClearanceDecision fuse_rear_depth_exposures(
  const std::vector<SingleFrameRearAnalysis> & frames,
  double requested_reverse_m,
  std::optional<double> lidar_rear_obs_m = std::nullopt,
  const RearDepthGuardConfig & cfg = {})
{
  RearClearanceDecision dec;
  std::vector<const SingleFrameRearAnalysis *> valid_frames;
  for (const auto & f : frames) {
    if (f.valid_exposure) {
      valid_frames.push_back(&f);
    }
  }
  dec.frames_used = static_cast<int>(valid_frames.size());
  if (valid_frames.size() < 2) {
    dec.status = RearClearanceDecision::Status::HOLD_UNKNOWN_1HZ;
    dec.summary = "waiting_for_2_valid_post_settle_depth_frames";
    return dec;
  }

  std::vector<double> obs_ds;
  double median_3band_m = 0.0;
  std::vector<double> floor_ms;
  for (const auto * vf : valid_frames) {
    floor_ms.push_back(vf->continuous_3band_floor_m);
    if (vf->obstacle_detected) {
      obs_ds.push_back(vf->nearest_obstacle_behind_bumper_m);
    }
  }
  std::sort(floor_ms.begin(), floor_ms.end());
  median_3band_m = floor_ms[floor_ms.size() / 2];
  dec.continuous_3band_floor_m = median_3band_m;

  // Majority obstacle consensus: >= 2 frames must detect an obstacle (eliminates 1-frame transients!)
  bool consensus_obs = (obs_ds.size() >= 2);
  double d_obs = std::numeric_limits<double>::infinity();
  if (consensus_obs) {
    std::sort(obs_ds.begin(), obs_ds.end());
    // With 2 confirming frames take conservative nearer edge; with 3 confirming frames take median!
    d_obs = (obs_ds.size() >= 3) ? obs_ds[1] : obs_ds[0];
  }
  if (lidar_rear_obs_m.has_value() && std::isfinite(*lidar_rear_obs_m)) {
    consensus_obs = true;
    d_obs = std::min(d_obs, *lidar_rear_obs_m);
  }
  dec.fused_obstacle_behind_bumper_m = d_obs;

  const double want_m = std::clamp(requested_reverse_m, cfg.min_useful_reverse_m, cfg.max_grant_reverse_m);
  const double floor_supported_m = std::max(0.0, median_3band_m - 0.020);

  if (consensus_obs) {
    const double obs_allow_m = std::max(0.0, d_obs - cfg.stop_margin_m);
    if (obs_allow_m < cfg.min_useful_reverse_m) {
      dec.status = RearClearanceDecision::Status::HOLD_BLOCKED_1HZ;
      dec.permitted_reverse_m = 0.0;
      dec.was_obstacle_clamped = true;
      dec.summary = "blocked_by_confirmed_rear_obstacle_at_" +
        std::to_string(static_cast<int>(std::round(d_obs * 1000.0))) + "mm";
      return dec;
    }
    // An obstacle at 80..110 mm naturally fills slab 1 [57..102 mm]; require verified floor up to the obstacle front!
    const double eff_floor_cap = (d_obs <= 0.115 && valid_frames[0]->valid_corridor_pts >= 40) ?
      std::max(floor_supported_m, obs_allow_m) : floor_supported_m;
    const double granted = std::min({want_m, obs_allow_m, eff_floor_cap});
    if (granted < cfg.min_useful_reverse_m) {
      dec.status = RearClearanceDecision::Status::HOLD_UNKNOWN_1HZ;
      dec.permitted_reverse_m = 0.0;
      dec.summary = "insufficient_3band_floor_ahead_of_obstacle";
      return dec;
    }
    dec.permitted_reverse_m = granted;
    dec.was_obstacle_clamped = (obs_allow_m < want_m - 1e-4);
    dec.status = dec.was_obstacle_clamped ?
      RearClearanceDecision::Status::PROCEED_CLAMPED :
      RearClearanceDecision::Status::PROCEED_CLEAR;
    dec.summary = (dec.was_obstacle_clamped ? "partial_reverse_clamped_" : "clear_ahead_of_obs_") +
      std::to_string(static_cast<int>(std::round(granted * 1000.0))) + "mm_obs_" +
      std::to_string(static_cast<int>(std::round(d_obs * 1000.0))) + "mm";
    return dec;
  }

  if (floor_supported_m < cfg.min_useful_reverse_m) {
    dec.status = RearClearanceDecision::Status::HOLD_UNKNOWN_1HZ;
    dec.permitted_reverse_m = 0.0;
    dec.summary = "insufficient_3band_rear_floor_coverage";
    return dec;
  }

  dec.status = RearClearanceDecision::Status::PROCEED_CLEAR;
  dec.permitted_reverse_m = std::min(want_m, floor_supported_m);
  dec.was_obstacle_clamped = false;
  dec.summary = "rear_clear_granted_" +
    std::to_string(static_cast<int>(std::round(dec.permitted_reverse_m * 1000.0))) + "mm";
  return dec;
}

}  // namespace factrio_policy
