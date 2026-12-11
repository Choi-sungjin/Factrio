#include <gtest/gtest.h>

#include <cmath>

#include "factrio_base_controller/gyro_odometry.hpp"

using factrio_base_controller::GyroBias;
using factrio_base_controller::GyroOdometry;
using factrio_base_controller::SpeedLimiter;

TEST(SpeedLimiter, VelocityAccelerationAndReverseLimits)
{
  SpeedLimiter s;
  s.max_v = 0.22; s.min_v = -0.20; s.max_acc = 0.22; s.max_dec = -0.26; s.max_acc_rev = -0.20; s.max_dec_rev = 0.25;
  ASSERT_TRUE(s.valid());
  EXPECT_NEAR(s.limit(1.0, 0.22, 0.22, 0.02), 0.22, 1e-12);                 // velocity cap
  EXPECT_NEAR(s.limit(0.22, 0.0, 0.0, 0.02), 0.22 * 0.02, 1e-12);           // forward accel
  EXPECT_NEAR(s.limit(0.0, 0.20, 0.20, 0.02), 0.20 - 0.26 * 0.02, 1e-12);   // forward decel
  EXPECT_NEAR(s.limit(-0.2, -0.01, -0.01, 0.02), -0.01 - 0.20 * 0.02, 1e-12);  // reverse accel
  EXPECT_NEAR(s.limit(0.0, -0.10, -0.10, 0.02), -0.10 + 0.25 * 0.02, 1e-12);   // reverse decel
  EXPECT_NEAR(s.limit(-1.0, -0.2, -0.2, 0.02), -0.20, 1e-12);               // reverse cap
}

TEST(SpeedLimiter, JerkLimitsTheChangeOfAcceleration)
{
  SpeedLimiter s;
  s.max_jerk = 2.2; s.min_jerk = -2.2;
  // from rest, the first step may only add max_jerk * dt^2
  EXPECT_NEAR(s.limit(0.2, 0.0, 0.0, 0.02), 2.2 * 0.02 * 0.02, 1e-12);
  SpeedLimiter bad;
  bad.max_dec = 0.26;  // diff_drive sign rule: deceleration must be <= 0
  EXPECT_FALSE(bad.valid());
}

TEST(GyroBias, AveragesFirstStillWindowThenTracksOnlyWhenStill)
{
  GyroBias b(1.0, 0.5, 0.01, 1.0);
  for (int i = 0; i < 49; ++i) {b.update(0.004, true, 0.02);}
  EXPECT_FALSE(b.ready());
  b.update(0.004, false, 0.02);  // motion does not count towards the window
  EXPECT_FALSE(b.ready());
  for (int i = 0; i < 2; ++i) {b.update(0.004, true, 0.02);}
  ASSERT_TRUE(b.ready());
  EXPECT_NEAR(b.bias(), 0.004, 1e-9);
  for (int i = 0; i < 200; ++i) {b.update(0.5, false, 0.02);}  // turning: no tracking
  EXPECT_NEAR(b.bias(), 0.004, 1e-9);
  for (int i = 0; i < 500; ++i) {b.update(0.006, true, 0.02);}  // still: drifts towards new bias
  EXPECT_NEAR(b.bias(), 0.006, 2e-4);
}

TEST(GyroOdometry, FullTurnInPlaceAndStraightLine)
{
  GyroOdometry o;
  for (int i = 0; i < 100; ++i) {o.integrate(0.0, 2.0 * M_PI / 100.0, 0.02);}
  EXPECT_NEAR(o.x(), 0.0, 1e-9);
  EXPECT_NEAR(std::cos(o.yaw()), 1.0, 1e-9);
  o.integrate(0.0, M_PI / 2.0, 0.02);
  for (int i = 0; i < 50; ++i) {o.integrate(0.02, 0.0, 0.02);}
  EXPECT_NEAR(o.x(), 0.0, 1e-9);
  EXPECT_NEAR(o.y(), 1.0, 1e-9);
}
