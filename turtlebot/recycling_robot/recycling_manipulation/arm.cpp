#include "recycling_safety/ros_robot.hpp"
#include <shape_msgs/msg/solid_primitive.hpp>
#include "recycling_manipulation/pitched.hpp"
namespace recycling {
void RosRobot::manipulate(const std::string &n, const Json &a, uint64_t token) {
  MoveGroup::Goal goal;
  auto &r = goal.request;
  r.start_state.is_diff = true;
  goal.planning_options.planning_scene_diff.is_diff = true;
  goal.planning_options.planning_scene_diff.robot_state.is_diff = true;
  bool fingers = n == "open_gripper" || n == "close_gripper";
  r.group_name = fingers ? "gripper" : "arm";
  r.allowed_planning_time = 2;
  r.num_planning_attempts = 2;
  r.max_velocity_scaling_factor = grasp_slide_ > 0 ? .06 : .12;
  r.max_acceleration_scaling_factor = grasp_slide_ > 0 ? .035 : .12;
  moveit_msgs::msg::Constraints constraints;
  auto joint = [&](const std::string &name, double pos, double tolerance) {
    moveit_msgs::msg::JointConstraint c;
    c.joint_name = name;
    c.position = pos;
    c.tolerance_above = c.tolerance_below = tolerance;
    c.weight = 1;
    constraints.joint_constraints.push_back(c);
  };
  if (fingers)
    joint("gripper_left_joint", n == "open_gripper" ? .019 : 0, .001);
  else if (n == "move_arm_pitched") {
    auto angles = pitched_joints(a.at("x"),a.at("y"),a.at("z"),a.at("pitch"));
    if (camera_gap(angles) < .012)
      throw std::runtime_error("camera clearance below 12 mm; use a steeper downward pitch or another viewpoint");
    for (size_t i=0;i<angles.size();++i)
      joint("joint"+std::to_string(i+1), angles[i], .008);
    // Reserve 10 mm around the camera during the entire MoveIt plan, including transit.
    // Express the guard in camera_link so it follows the measured camera mounting.
    moveit_msgs::msg::AttachedCollisionObject camera;
    camera.link_name = "camera_link";
    camera.object.header.frame_id = camera.link_name;
    camera.object.id = "grasp_camera_keepout";
    camera.object.operation = camera.object.ADD;
    camera.touch_links = {"camera_link","camera_bottom_screw_frame","d435_mount","base_link","base_footprint"};
    shape_msgs::msg::SolidPrimitive box;
    box.type = box.BOX;
    box.dimensions = {.04505,.110,.045};
    geometry_msgs::msg::Pose center;
    center.position.x = -.008225;
    center.position.y = -.0175;
    center.orientation.w = 1.;
    camera.object.primitives = {box};
    camera.object.primitive_poses = {center};
    goal.planning_options.planning_scene_diff.robot_state.attached_collision_objects.push_back(camera);
  } else if (n == "reset_arm") {
    joint("joint1", 0, .03);
    joint("joint2", -1, .03);
    joint("joint3", .7, .03);
    joint("joint4", .3, .03);
  } else {
    Json target = a;
    if (n == "move_arm_relative") {
      auto t = sensors_.transform(c_["frames"]["base"], c_["frames"]["tip"]).transform.translation;
      target = {{"x", t.x + a["dx"].get<double>()},
                {"y", t.y + a["dy"].get<double>()},
                {"z", t.z + a["dz"].get<double>()}};
    }
    validate("move_arm", target);
    moveit_msgs::msg::PositionConstraint c;
    c.header.frame_id = c_["frames"]["base"];
    c.link_name = c_["frames"]["tip"];
    c.weight = 1;
    geometry_msgs::msg::Pose p;
    p.orientation.w = 1;
    p.position.x = target["x"];
    p.position.y = target["y"];
    p.position.z = target["z"];
    shape_msgs::msg::SolidPrimitive sphere;
    sphere.type = sphere.SPHERE;
    sphere.dimensions = {.005};
    c.constraint_region.primitives = {sphere};
    c.constraint_region.primitive_poses = {p};
    constraints.position_constraints = {c};
  }
  r.goal_constraints = {constraints};
  run_goal<MoveGroup>(arm_, goal, token, [&] {
    if (n == "move_arm_pitched") {
      auto q=sensors_.positions();
      if (camera_gap({q.at("joint1"),q.at("joint2"),q.at("joint3"),q.at("joint4")}) < .005)
        throw std::runtime_error("measured forearm-camera clearance below 5 mm");
    }
  });
}
} // namespace recycling
