#include "recycling_bringup/mock.hpp"
#include <gtest/gtest.h>
#include "recycling_manipulation/pitched.hpp"
using namespace recycling;
class RobotTest : public ::testing::Test {
protected:
  Json c = {{"width", 320}, {"height", 240}, {"jpeg_quality", 70}};
  Mock mock{c};
  Registry tools{mock};
};
TEST_F(RobotTest, SharedContracts) {
  auto m = schemas(true), f = schemas(false);
  ASSERT_EQ(m.size(), 20u);
  for (size_t i = 0; i < m.size(); ++i) {
    EXPECT_EQ(m[i]["inputSchema"], f[i]["parameters"]);
    EXPECT_EQ(m[i]["name"], f[i]["name"]);
  }
}
TEST(VisualGrasp, RejectsInvalidProbeAndUnreachableArm) {
  EXPECT_THROW(validate("get_grasp_alignment", {{"u",-.01},{"v",.5},{"dx",0},{"dy",0},{"dz",0}}), std::runtime_error);
  EXPECT_THROW(pitched_joints(.32,.029,.081,.45),std::runtime_error);
  auto q = pitched_joints(.22,-.06,.08,.65);
  const double pitch = q[1]+q[2]+q[3];
  const double r = .024*std::cos(q[1])+.128*std::sin(q[1])+.124*std::cos(q[1]+q[2])+.126*std::cos(pitch);
  EXPECT_NEAR(r*std::cos(q[0])-.080,.22,1e-8);
  EXPECT_NEAR(r*std::sin(q[0]),-.06,1e-8);
  EXPECT_NEAR(.1775-.024*std::sin(q[1])+.128*std::cos(q[1])-.124*std::sin(q[1]+q[2])-.126*std::sin(pitch),.08,1e-8);
  EXPECT_GT(camera_gap(pitched_joints(.22,.09,.035,1.)),.012);
  EXPECT_LT(camera_gap(pitched_joints(.22,.09,.035,.55)),.012);
}
TEST_F(RobotTest, CloseAtUsesMeasuredErrorAndLimitsTheOffset) {
  Json probe = {{"u",160./319},{"v",140./239},{"dx",0},{"dy",0},{"dz",0}};
  EXPECT_FALSE(tools.call("far","close_gripper_at",probe)["success"].get<bool>());
  ASSERT_TRUE(tools.call("place","move_arm",{{"x",.25},{"y",0},{"z",.035}})["success"].get<bool>());
  EXPECT_NEAR(tools.call("probe","get_grasp_alignment",probe)["data"]["error_m"].get<double>(),0.,1e-7);
  EXPECT_TRUE(tools.call("aligned","close_gripper_at",probe)["success"].get<bool>());
  probe["dx"]=.05;
  EXPECT_THROW(validate("close_gripper_at",probe),std::runtime_error);
  EXPECT_THROW(validate("approach_stowed",{{"distance",.08}}),std::runtime_error);
}
TEST_F(RobotTest, RejectsBeforeMoving) {
  for (Json a : {Json{{"distance", .21}}, Json{{"distance", "0.1"}}, Json{{"distance", .1}, {"x", 1}},
                 Json::object()})
    EXPECT_EQ(tools.call("bad", "move", a)["success"], false);
  EXPECT_EQ(mock.status()["pose"]["x"], 0);
}
TEST_F(RobotTest, DuplicateDoesNotRepeat) {
  ASSERT_EQ(tools.call("a", "move", {{"distance", .1}})["success"], true);
  EXPECT_EQ(tools.call("a", "move", {{"distance", .1}})["success"], false);
  EXPECT_EQ(mock.status()["pose"]["x"], .1);
}
TEST_F(RobotTest, EmergencyLatchAndRecovery) {
  mock.emergency(true);
  EXPECT_EQ(tools.call("g", "close_gripper", Json::object())["success"], false);
  EXPECT_EQ(tools.call("s", "stop", Json::object())["success"], true);
  EXPECT_EQ(mock.status()["estop"], true);
  mock.emergency(false);
  EXPECT_EQ(tools.call("g2", "close_gripper", Json::object())["success"], true);
}
TEST_F(RobotTest, WorkspaceAndLocalCollision) {
  EXPECT_EQ(tools.call("jump", "move_arm_relative", {{"dx", .1}, {"dy", 0}, {"dz", 0}})["success"],
            false);
  EXPECT_EQ(tools.call("a", "navigate_to", {{"x", 1}, {"y", 0}, {"yaw", 0}})["success"], true);
  EXPECT_EQ(tools.call("b", "navigate_to", {{"x", 1.8}, {"y", 0}, {"yaw", 0}})["success"], false);
}
TEST_F(RobotTest, ObservationAfterMotion) {
  auto before = tools.call("a", "_observe", Json::object())["data"];
  ASSERT_EQ(tools.call("b", "rotate", {{"angle", .4}})["success"], true);
  auto after = tools.call("c", "_observe", Json::object())["data"];
  EXPECT_NE(before["rgb"]["image_url"], after["rgb"]["image_url"]);
  EXPECT_NE(before["depth"]["image_url"], after["depth"]["image_url"]);
  EXPECT_EQ(after["scan"]["min_m"].size(), 36u);
}
TEST_F(RobotTest, DepthHolesAreRejected) {
  cv::Mat depth(32, 32, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
  EXPECT_THROW(encode_view(depth, true, c), std::runtime_error);
}
