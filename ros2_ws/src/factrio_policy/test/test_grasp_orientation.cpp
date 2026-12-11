#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <vector>

#include "factrio_policy/grasp_orientation.hpp"

using namespace factrio_policy;

namespace
{
constexpr double kJoint1X = -0.080;   // curobo_rag_db.cpp
constexpr double kGripMax = 0.069 - 0.006;   // gpt_action grip_max_width(): 69 mm measured gap - 6 mm

// filled rectangle (lying can top view) centred at (cx, cy), long side `len` along `yaw`
std::vector<std::array<double, 2>> rect(double cx, double cy, double len, double wid, double yaw)
{
  std::vector<std::array<double, 2>> out;
  const double c = std::cos(yaw), s = std::sin(yaw);
  const int na = static_cast<int>(len / 0.002), nb = static_cast<int>(wid / 0.002);   // symmetric grid, ~2 mm
  for (int i = 0; i <= na; ++i) {
    for (int k = 0; k <= nb; ++k) {
      const double a = -len / 2 + len * i / na, b = -wid / 2 + wid * k / nb;
      out.push_back({cx + a * c - b * s, cy + a * s + b * c});
    }
  }
  return out;
}
}  // namespace

TEST(GraspOrientation, FootprintAxisAndSize)
{
  const auto xy = rect(0.21, 0.0, 0.115, 0.053, 0.5);
  const auto f = footprint_pca(xy);
  ASSERT_TRUE(f.ok);
  EXPECT_NEAR(f.axis_yaw, 0.5, 0.02);
  EXPECT_NEAR(f.length_m, 0.115 * 0.94, 0.006);   // 3-97 % of a uniform spread
  EXPECT_NEAR(f.width_m, 0.053 * 0.94, 0.006);
  EXPECT_NEAR(f.cx, 0.21, 1e-6);
}

TEST(GraspOrientation, CanPointingAtJoint1IsGraspable)
{
  const auto xy = rect(0.21, 0.0, 0.115, 0.053, 0.0);   // long axis along x = radial
  const auto j = check_jaw(footprint_pca(xy), xy, kJoint1X, kGripMax);
  EXPECT_TRUE(j.ok);
  EXPECT_NEAR(j.misalign_rad, 0.0, 0.02);
}

TEST(GraspOrientation, SidewaysCanNeedsTheAxisLine)
{
  const auto xy = rect(0.21, 0.0, 0.115, 0.053, M_PI / 2);   // long axis across the arm
  const auto f = footprint_pca(xy);
  const auto j = check_jaw(f, xy, kJoint1X, kGripMax);
  EXPECT_FALSE(j.ok);
  EXPECT_TRUE(j.fixable);
  EXPECT_NEAR(j.jaw_span_m, 0.115 * 0.94, 0.006);
  EXPECT_NEAR(std::abs(f.axis_yaw), M_PI / 2, 0.02);
}

TEST(GraspOrientation, RadialIsMeasuredFromJoint1NotTheBaseCentre)
{
  // object to the side: the jaws close across joint1 -> object, so an axis pointing at joint1 is fine
  const double cx = 0.18, cy = 0.10;
  const double radial = std::atan2(cy, cx - kJoint1X);
  const auto xy = rect(cx, cy, 0.115, 0.053, radial);
  const auto j = check_jaw(footprint_pca(xy), xy, kJoint1X, kGripMax);
  EXPECT_NEAR(j.radial_yaw, radial, 1e-6);
  EXPECT_TRUE(j.ok);
}

TEST(GraspOrientation, TooWideEitherWayIsNotFixable)
{
  const auto xy = rect(0.21, 0.0, 0.14, 0.09, M_PI / 2);
  const auto j = check_jaw(footprint_pca(xy), xy, kJoint1X, kGripMax);
  EXPECT_FALSE(j.ok);
  EXPECT_FALSE(j.fixable);
}

TEST(GraspOrientation, FoldAxis)
{
  EXPECT_NEAR(fold_axis(M_PI), 0.0, 1e-9);
  EXPECT_NEAR(fold_axis(-M_PI / 2), M_PI / 2, 1e-9);
  EXPECT_NEAR(fold_axis(3.0), 3.0 - M_PI, 1e-9);
}

TEST(GraspOrientation, UprightCartonDiagonalRejectedNarrowAccepted)
{
  // 58 x 46 mm standing carton centred at (0.20, 0.0): radial_yaw from joint1 (-0.08, 0) is 0 deg.
  // 1) Long axis aligned with radial (0 deg) -> jaws span narrow 46 mm <= 63 mm -> OK
  const auto xy_aligned = rect(0.20, 0.0, 0.058, 0.046, 0.0);
  const auto f_aligned = upright_rect_footprint(xy_aligned);
  ASSERT_TRUE(f_aligned.ok);
  EXPECT_NEAR(f_aligned.cx, 0.20, 0.002);
  EXPECT_NEAR(f_aligned.cy, 0.00, 0.002);
  EXPECT_NEAR(f_aligned.length_m, 0.058, 0.004);
  EXPECT_NEAR(f_aligned.width_m, 0.046, 0.004);
  const auto j_aligned = check_upright_rect_jaw(f_aligned, kJoint1X, kGripMax);
  EXPECT_TRUE(j_aligned.ok);
  EXPECT_NEAR(j_aligned.jaw_span_m, 0.046, 0.004);

  // 2) Rotated 42 deg diagonally (edge-first toward gripper, like run 1796816182):
  //    S(42 deg) = 58*sin(42) + 46*cos(42) = 73.0 mm > 63 mm -> rejected, fixable along axis!
  const double diag_yaw = 42.0 * M_PI / 180.0;
  auto xy_diag = rect(0.196, -0.050, 0.058, 0.046, diag_yaw);
  // Duplicate near-camera corner points 3x + inject 2 isolated flying rim pixels to test robustness
  const size_t n0 = xy_diag.size();
  for (size_t i = 0; i < n0; ++i) {
    if (xy_diag[i][0] < 0.196) {
      xy_diag.push_back(xy_diag[i]);
      xy_diag.push_back(xy_diag[i]);
    }
  }
  xy_diag.push_back({0.250, -0.110});
  xy_diag.push_back({0.140, +0.020});
  const auto f_diag = upright_rect_footprint(xy_diag);
  ASSERT_TRUE(f_diag.ok);
  EXPECT_NEAR(f_diag.cx, 0.196, 0.003);
  EXPECT_NEAR(f_diag.cy, -0.050, 0.003);
  EXPECT_NEAR(f_diag.axis_yaw, diag_yaw, 0.05);
  const auto j_diag = check_upright_rect_jaw(f_diag, kJoint1X, kGripMax);
  const double radial = std::atan2(-0.050, 0.196 - kJoint1X);
  const double delta = std::abs(fold_axis(diag_yaw - radial));
  const double expected_span = 0.058 * std::abs(std::sin(delta)) + 0.046 * std::abs(std::cos(delta));
  EXPECT_FALSE(j_diag.ok);
  EXPECT_TRUE(j_diag.fixable);
  EXPECT_NEAR(j_diag.jaw_span_m, expected_span, 0.003);
  EXPECT_GT(j_diag.jaw_span_m, kGripMax);

  // 3) Invalid / uninitialized Footprint must fail closed (ok == false), never pass with 0 width
  EXPECT_FALSE(check_upright_rect_jaw(Footprint{}, kJoint1X, kGripMax).ok);
  EXPECT_FALSE(check_jaw(Footprint{}, xy_aligned, kJoint1X, kGripMax).ok);
}
