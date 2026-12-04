#include <gtest/gtest.h>

#include <cmath>

#include "factrio_perception/trash_detector.hpp"

using namespace factrio_perception;

namespace
{
// Camera 0.40 m above the floor at the map origin, looking 50 deg down along +x (optical z forward,
// x right, y down). Renders a flat floor plus an optional box (x0..x1, y0..y1, height h) by ray casting.
struct Scene
{
  Intrinsics K{302.95, 302.70, 214.0, 122.95, 424, 240};
  Eigen::Isometry3d T_map_cam;
  Eigen::Isometry3d T_map_base{Eigen::Isometry3d::Identity()};

  Scene()
  {
    const double pitch = 50.0 * M_PI / 180.0;
    Eigen::Matrix3d R_level;   // optical axes for a camera looking along +x
    R_level << 0, 0, 1,
      -1, 0, 0,
      0, -1, 0;
    T_map_cam = Eigen::Isometry3d::Identity();
    T_map_cam.linear() = Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()).toRotationMatrix() * R_level;
    T_map_cam.translation() = Eigen::Vector3d(0.0, 0.0, 0.40);
  }

  cv::Mat render(bool box, double bx0 = 0.55, double bx1 = 0.62, double by0 = -0.04, double by1 = 0.04,
    double bh = 0.06) const
  {
    cv::Mat d(K.height, K.width, CV_16UC1, cv::Scalar(0));
    const Eigen::Vector3d o = T_map_cam.translation();
    for (int v = 0; v < K.height; ++v) {
      for (int u = 0; u < K.width; ++u) {
        const Eigen::Vector3d rc((u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0);
        const Eigen::Vector3d rm = T_map_cam.linear() * rc;
        double t = rm.z() < 0 ? -o.z() / rm.z() : 1e9;   // floor
        if (box) {   // slab test against the box
          double t0 = 0, t1 = 1e9;
          const double lo[3] = {bx0, by0, 0.0}, hi[3] = {bx1, by1, bh};
          bool hit = true;
          for (int k = 0; k < 3 && hit; ++k) {
            if (std::abs(rm[k]) < 1e-12) {
              hit = o[k] >= lo[k] && o[k] <= hi[k];
              continue;
            }
            double a = (lo[k] - o[k]) / rm[k], b = (hi[k] - o[k]) / rm[k];
            if (a > b) {std::swap(a, b);}
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            hit = t0 <= t1;
          }
          if (hit) {t = std::min(t, t0);}
        }
        if (t < 1e8) {d.at<uint16_t>(v, u) = static_cast<uint16_t>(std::lround(t * 1000.0));}   // z = 1
      }
    }
    return d;
  }
};

DetectorParams no_self_params()
{
  DetectorParams p;
  p.footprint = {-0.3, -0.25, -0.01, 0.01};   // keep the scene's floor in front of the camera
  return p;
}
}  // namespace

TEST(TrashDetector, FlatFloorHasNoDetections)
{
  Scene s;
  TrashDetector det(no_self_params());
  const auto r = det.detect(s.render(false), s.K, s.T_map_cam, s.T_map_base);
  EXPECT_TRUE(r.floor_ok);
  EXPECT_LT(r.floor_tilt_deg, 0.1);
  EXPECT_TRUE(r.detections.empty());
}

TEST(TrashDetector, BoxOnFloorIsFoundInMapCoordinates)
{
  Scene s;
  TrashDetector det(no_self_params());
  const auto r = det.detect(s.render(true), s.K, s.T_map_cam, s.T_map_base);
  ASSERT_EQ(r.detections.size(), 1u);
  const auto & d = r.detections[0];
  // visible faces are the near side and the top, so the centroid sits slightly towards the camera
  EXPECT_NEAR(d.x, 0.585, 0.03);
  EXPECT_NEAR(d.y, 0.0, 0.01);
  EXPECT_NEAR(d.height_m, 0.06, 0.006);
}

// lying can footprint 12 x 6.6 cm: the long side direction is the map axis it lies along
TEST(TrashDetector, FootprintYawFollowsTheLongSide)
{
  Scene s;
  TrashDetector det(no_self_params());
  const auto along_x = det.detect(s.render(true, 0.52, 0.64, -0.033, 0.033, 0.066), s.K, s.T_map_cam, s.T_map_base);
  ASSERT_EQ(along_x.detections.size(), 1u);
  EXPECT_NEAR(std::remainder(along_x.detections[0].yaw_rad, M_PI), 0.0, 10.0 * M_PI / 180.0);
  const auto along_y = det.detect(s.render(true, 0.547, 0.613, -0.06, 0.06, 0.066), s.K, s.T_map_cam, s.T_map_base);
  ASSERT_EQ(along_y.detections.size(), 1u);
  EXPECT_NEAR(std::abs(along_y.detections[0].yaw_rad), M_PI / 2.0, 10.0 * M_PI / 180.0);
  EXPECT_GT(along_y.detections[0].yaw_rad, -M_PI / 2.0);
  EXPECT_LE(along_y.detections[0].yaw_rad, M_PI / 2.0);
}

TEST(TrashDetector, FloorOffsetAndPitchErrorAreAbsorbed)
{
  Scene s;
  const cv::Mat depth = s.render(true);
  // the TF is 1.5 deg off in pitch and 1 cm off in height: the plane fit removes it
  Eigen::Isometry3d T = s.T_map_cam;
  T.linear() = Eigen::AngleAxisd(1.5 * M_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix() * T.linear();
  T.translation().z() += 0.01;
  TrashDetector det(no_self_params());
  const auto r = det.detect(depth, s.K, T, s.T_map_base);
  EXPECT_TRUE(r.floor_ok);
  ASSERT_EQ(r.detections.size(), 1u);
  EXPECT_NEAR(r.detections[0].height_m, 0.06, 0.012);
}

TEST(TrashDetector, WallCellsInTheMapAreIgnored)
{
  Scene s;
  GridMap m;
  m.resolution = 0.025;
  m.origin_x = -0.5;
  m.origin_y = -1.0;
  m.width = 120;
  m.height = 80;
  m.data.assign(size_t(m.width) * m.height, 0);
  int i, j;
  ASSERT_TRUE(m.cell(0.585, 0.0, i, j));
  m.data[size_t(i) * m.width + j] = 100;   // the box stands on a mapped wall cell
  TrashDetector det(no_self_params());
  det.set_map(m);
  const auto r = det.detect(s.render(true), s.K, s.T_map_cam, s.T_map_base);
  EXPECT_TRUE(r.detections.empty());
  EXPECT_FALSE(r.seen_cells.empty());
}

TEST(TargetRegistry, MergesNearbyAndKeepsIds)
{
  TargetRegistry reg(0.06, 0.15);
  Detection a;
  a.x = 1.0; a.y = 0.5; a.length_m = 0.12; a.n_pts = 100; a.height_m = 0.05;
  Detection b = a;
  b.x = 1.05; b.n_pts = 100; b.height_m = 0.07;
  Detection c = a;
  c.x = 1.5;
  EXPECT_EQ(reg.add(a, "f0"), 0);
  EXPECT_EQ(reg.add(b, "f1"), 0);
  EXPECT_EQ(reg.add(c, "f1"), 1);
  ASSERT_EQ(reg.targets().size(), 2u);
  EXPECT_NEAR(reg.targets()[0].x, 1.025, 1e-9);
  EXPECT_EQ(reg.targets()[0].n_obs, 2);
  EXPECT_DOUBLE_EQ(reg.targets()[0].height_m, 0.07);
  EXPECT_TRUE(reg.set_status(1, "picked"));
  EXPECT_FALSE(reg.set_status(7, "picked"));
}
