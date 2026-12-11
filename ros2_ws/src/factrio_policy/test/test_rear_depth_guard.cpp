#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/core.hpp>

#include "factrio_policy/rear_depth_guard.hpp"

namespace
{

using factrio_policy::RearClearanceDecision;
using factrio_policy::RearDepthGuardConfig;
using factrio_policy::analyze_rear_depth_frame;
using factrio_policy::compute_urdf_base_footprint_from_optical;
using factrio_policy::extract_rear_lidar_obstacle_m;
using factrio_policy::fuse_rear_depth_exposures;
using factrio_policy::two_frames_temporally_consistent;

struct SynthCamera
{
  int width{424};
  int height{240};
  double fx{302.95};
  double fy{302.70};
  double cx{214.0};
  double cy{122.95};
  double R_bc[3][3]{};
  double t_bc[3]{};

  SynthCamera()
  {
    const std::array<double, 4> q_rear{3.04, -0.82, 0.52, 1.03};
    compute_urdf_base_footprint_from_optical(q_rear, R_bc, t_bc);
  }

  // Raycasts pixel (c, r) onto horizontal floor plane `z = floor_z_at(px)` and optional 3D box obstacle!
  cv::Mat render(
    double floor_slope_z_per_m = 0.0,
    bool has_box = false,
    double box_behind_min_m = 0.145,
    double box_behind_max_m = 0.210,
    double box_y_min_m = -0.060,
    double box_y_max_m = +0.060,
    double box_top_z_m = 0.055) const
  {
    cv::Mat img(height, width, CV_16UC1, cv::Scalar(0));
    constexpr double kRearBumperX = -0.205;
    const double x_box_max = kRearBumperX - box_behind_min_m;
    const double x_box_min = kRearBumperX - box_behind_max_m;

    for (int r = 0; r < height; ++r) {
      auto * row = img.ptr<uint16_t>(r);
      for (int c = 0; c < width; ++c) {
        const double xn = (static_cast<double>(c) - cx) / fx;
        const double yn = (static_cast<double>(r) - cy) / fy;
        // Ray direction in base_footprint for unit Z_opt = 1.0: p(Z) = t_bc + Z * dir_b
        const double dx = R_bc[0][0] * xn + R_bc[0][1] * yn + R_bc[0][2];
        const double dy = R_bc[1][0] * xn + R_bc[1][1] * yn + R_bc[1][2];
        const double dz = R_bc[2][0] * xn + R_bc[2][1] * yn + R_bc[2][2];

        double best_Z = std::numeric_limits<double>::infinity();

        // Intersect sloped floor plane `pz = floor_slope * (kRearBumperX - px)`
        const double denom_floor = dz + floor_slope_z_per_m * dx;
        if (std::abs(denom_floor) > 1e-6) {
          const double num_floor = floor_slope_z_per_m * (kRearBumperX - t_bc[0]) - t_bc[2];
          const double Zf = num_floor / denom_floor;
          if (Zf > 0.12 && Zf < 1.00) {
            best_Z = Zf;
          }
        }

        if (has_box) {
          // Intersect AABB `[x_box_min, x_box_max] x [box_y_min, box_y_max] x [0.0, box_top_z]` along ray param Z
          double tmin = 0.12, tmax = 1.00;
          const double bounds_min[3] = {x_box_min, box_y_min_m, 0.0};
          const double bounds_max[3] = {x_box_max, box_y_max_m, box_top_z_m};
          const double d_arr[3] = {dx, dy, dz};
          bool hit = true;
          for (int a = 0; a < 3; ++a) {
            if (std::abs(d_arr[a]) < 1e-8) {
              if (t_bc[a] < bounds_min[a] || t_bc[a] > bounds_max[a]) {
                hit = false;
                break;
              }
            } else {
              double t1 = (bounds_min[a] - t_bc[a]) / d_arr[a];
              double t2 = (bounds_max[a] - t_bc[a]) / d_arr[a];
              if (t1 > t2) {std::swap(t1, t2);}
              tmin = std::max(tmin, t1);
              tmax = std::min(tmax, t2);
              if (tmin > tmax) {
                hit = false;
                break;
              }
            }
          }
          if (hit && tmin < best_Z) {
            best_Z = tmin;
          }
        }

        if (std::isfinite(best_Z) && best_Z >= 0.12 && best_Z <= 1.00) {
          row[c] = static_cast<uint16_t>(std::round(best_Z * 1000.0));
        }
      }
    }
    return img;
  }
};

TEST(RearDepthGuardTest, RejectsIsolatedFlyingPixelSpikesOnCleanFloor)
{
  const SynthCamera cam;
  cv::Mat depth = cam.render(0.0, false);

  // Inject 30 isolated 1-2 pixel flying-pixel depth spikes ("depth 튀는거") at ~210..260 mm slant range!
  for (int k = 0; k < 30; ++k) {
    const int r = 40 + (k * 5) % 150;
    const int c = 60 + (k * 11) % 300;
    depth.at<uint16_t>(r, c) = static_cast<uint16_t>(215 + (k % 30));
    if (k % 3 == 0 && c + 1 < cam.width) {
      depth.at<uint16_t>(r, c + 1) = static_cast<uint16_t>(218 + (k % 30));
    }
  }

  const auto f1 = analyze_rear_depth_frame(depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  const auto f2 = analyze_rear_depth_frame(depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  ASSERT_TRUE(f1.valid_exposure);
  EXPECT_GT(f1.rejected_spike_pixels, 0);
  EXPECT_FALSE(f1.obstacle_detected);

  const auto dec = fuse_rear_depth_exposures({f1, f2}, 0.160);
  EXPECT_EQ(dec.status, RearClearanceDecision::Status::PROCEED_CLEAR);
  EXPECT_NEAR(dec.permitted_reverse_m, 0.160, 0.025);
}

TEST(RearDepthGuardTest, IgnoresCarpetRippleAndPitchTiltFloorSlope)
{
  const SynthCamera cam;
  // +4.5% upward floor slope (~+20 mm rise across 450 mm) + +/-5 mm carpet texture ripple
  cv::Mat depth = cam.render(0.045, false);
  for (int r = 0; r < depth.rows; ++r) {
    auto * row = depth.ptr<uint16_t>(r);
    for (int c = 0; c < depth.cols; ++c) {
      if (row[c] > 150) {
        const int ripple = ((r * 7 + c * 13) % 11) - 5;
        row[c] = static_cast<uint16_t>(static_cast<int>(row[c]) + ripple);
      }
    }
  }

  const auto f1 = analyze_rear_depth_frame(depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  ASSERT_TRUE(f1.valid_exposure);
  EXPECT_FALSE(f1.obstacle_detected);

  const auto dec = fuse_rear_depth_exposures({f1, f1}, 0.150);
  EXPECT_EQ(dec.status, RearClearanceDecision::Status::PROCEED_CLEAR);
  EXPECT_GT(dec.permitted_reverse_m, 0.120);
}

TEST(RearDepthGuardTest, RejectsSingleFrameDepthGlitchVia2Of3TemporalConsensus)
{
  const SynthCamera cam;
  const cv::Mat clean_depth = cam.render(0.0, false);
  const cv::Mat glitch_depth = cam.render(0.0, true, 0.045, 0.100, -0.050, +0.050, 0.070);

  const auto f_glitch = analyze_rear_depth_frame(glitch_depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  const auto f_clean2 = analyze_rear_depth_frame(clean_depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  const auto f_clean3 = analyze_rear_depth_frame(clean_depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);

  EXPECT_TRUE(f_glitch.obstacle_detected);
  EXPECT_FALSE(f_clean2.obstacle_detected);
  // Disagreement between Frame 1 and Frame 2 triggers 3rd tie-breaker frame
  EXPECT_FALSE(two_frames_temporally_consistent(f_glitch, f_clean2));

  const auto dec = fuse_rear_depth_exposures({f_glitch, f_clean2, f_clean3}, 0.150);
  EXPECT_EQ(dec.status, RearClearanceDecision::Status::PROCEED_CLEAR);
  EXPECT_GT(dec.permitted_reverse_m, 0.120);
}

TEST(RearDepthGuardTest, ClampsPartialReverseAheadOf52mmLyingCan)
{
  const SynthCamera cam;
  // 52.5 mm lying Coca-Cola can at 145 mm behind rear bumper (`stop_margin = 55 mm` -> `~90 mm` allowed reverse!)
  const cv::Mat can_depth = cam.render(0.0, true, 0.145, 0.198, -0.065, +0.065, 0.053);
  const auto f1 = analyze_rear_depth_frame(can_depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  const auto f2 = analyze_rear_depth_frame(can_depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);

  ASSERT_TRUE(f1.valid_exposure);
  EXPECT_TRUE(f1.obstacle_detected);
  EXPECT_TRUE(two_frames_temporally_consistent(f1, f2));

  const auto dec = fuse_rear_depth_exposures({f1, f2}, 0.180);
  EXPECT_EQ(dec.status, RearClearanceDecision::Status::PROCEED_CLAMPED);
  EXPECT_TRUE(dec.was_obstacle_clamped);
  EXPECT_NEAR(dec.permitted_reverse_m, 0.090, 0.025);
}

TEST(RearDepthGuardTest, HoldsZeroAndPolls1HzWhenCloseObstacleBlocksAndFiltersSingleLidarDustBeam)
{
  const SynthCamera cam;
  // 70 mm low floor obstacle at 45 mm behind bumper (`45 - 55 < 20 mm` -> HOLD_BLOCKED_1HZ!)
  const cv::Mat blocked_depth = cam.render(0.0, true, 0.045, 0.115, -0.080, +0.080, 0.070);
  const auto f1 = analyze_rear_depth_frame(blocked_depth, cam.fx, cam.fy, cam.cx, cam.cy, cam.R_bc, cam.t_bc);
  ASSERT_TRUE(f1.valid_exposure);
  EXPECT_TRUE(f1.obstacle_detected);

  const auto dec = fuse_rear_depth_exposures({f1, f1}, 0.150);
  EXPECT_EQ(dec.status, RearClearanceDecision::Status::HOLD_BLOCKED_1HZ);
  EXPECT_DOUBLE_EQ(dec.permitted_reverse_m, 0.0);

  // Also test 1-beam dust spike vs 2-beam real obstacle on 2D LiDAR `/scan`
  sensor_msgs::msg::LaserScan scan;
  scan.angle_min = -static_cast<float>(M_PI);
  scan.angle_max = static_cast<float>(M_PI);
  scan.angle_increment = static_cast<float>(2.0 * M_PI / 360.0);
  scan.range_min = 0.12f;
  scan.range_max = 3.50f;
  scan.ranges.assign(360, 2.50f);
  // Single isolated beam at angle = -pi (`i = 0`, rear center) at 0.25 m -> ignored as 1-beam dust spike!
  scan.ranges[0] = 0.25f;
  EXPECT_FALSE(extract_rear_lidar_obstacle_m(scan).has_value());
  // Two adjacent beams (`i = 0, 1`) at 0.25 m (`px = -0.064 - 0.25 = -0.314 m` -> `109 mm` behind `-0.205 m` bumper)
  scan.ranges[1] = 0.25f;
  const auto lidar_d = extract_rear_lidar_obstacle_m(scan);
  ASSERT_TRUE(lidar_d.has_value());
  EXPECT_NEAR(*lidar_d, 0.109, 0.010);
}

}  // namespace
