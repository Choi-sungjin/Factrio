#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "arm.hpp"
#include "grasp_views.hpp"
#include "local_scene.hpp"
#include "sort_arm.hpp"
#include "astra_interfaces/action/grasp.hpp"
#include "astra_interfaces/srv/observe.hpp"
#include "astra_interfaces/srv/reach.hpp"
#include "astra_interfaces/srv/sort_arm.hpp"
#include "control_msgs/action/follow_joint_trajectory.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "moveit_msgs/action/move_group.hpp"
#include "moveit_msgs/msg/collision_object.hpp"
#include "moveit_msgs/msg/planning_scene_world.hpp"
#include "moveit_msgs/msg/move_it_error_codes.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp/serialization.hpp"
#include "rclcpp/serialized_message.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "shape_msgs/msg/solid_primitive.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace astra {

using namespace std::chrono_literals;
using Abort = std::function<std::string()>;
using Clock = std::chrono::steady_clock;
using Follow = control_msgs::action::FollowJointTrajectory;
using Grasp = astra_interfaces::action::Grasp;
using GraspHandle = rclcpp_action::ServerGoalHandle<Grasp>;
using MoveGroup = moveit_msgs::action::MoveGroup;
using Observe = astra_interfaces::srv::Observe;
using Reach = astra_interfaces::srv::Reach;
using SortArm = astra_interfaces::srv::SortArm;
using Trajectory = trajectory_msgs::msg::JointTrajectory;

const std::vector<std::string> kArm = {"joint1", "joint2", "joint3", "joint4"};
const std::string kGripper = "gripper_left_joint";
const Joints kStowJoints = {0.0, -1.7191, 1.2303, 0.7583};
constexpr double kFingerX = 0.0817 - 0.126;
constexpr double kFingerY = 0.021;
constexpr double kShiftStep = 0.003;
constexpr double kScantRoom = 0.001;
constexpr double kNeckRatio = 1.5;
constexpr size_t kAlignAlternatives = 8;
constexpr size_t kRestSamples = 4;
constexpr double kLiftTolerance = 0.015;
constexpr int kMaxLiftCorrections = 2;
constexpr double kMaxLiftCorrection = 0.03;
constexpr size_t kMaxViaAttempts = 3;
constexpr double kViaJoinTolerance = 0.005;
constexpr double kApproachSampleCart = 0.002;
constexpr double kApproachSamplePitch = 0.005;
constexpr double kApproachCorridor = 0.005;
constexpr double kApproachBacktrack = 0.002;
constexpr double kApproachEndMargin = 0.003;
constexpr double kApproachLengthScale = 1.15;
constexpr double kApproachLengthMargin = 0.005;
constexpr double kApproachPitchMargin = 0.025;
constexpr double kApproachYawMargin = 0.03;
constexpr double kApproachEndpointTol = 0.003;
constexpr double kLocalSceneJointStep = 0.008;
constexpr double kSeparationMaxDeficit = 0.012;
constexpr double kSeparationMonotoneTol = 1e-5;
constexpr double kSeparationLiveSlack = 0.0005;
constexpr double kSeparationMinSpan = 2.5;
constexpr double kExecCorridorTol = 0.025;
constexpr double kExecEndTol = 0.020;
constexpr double kExecBacktrackTol = 0.015;
constexpr double kExecPitchTol = 0.14;
constexpr double kExecYawMargin = 0.06;
constexpr double kSelfMargin = 0.002;
constexpr double kJointVelLimit = 4.8;
constexpr double kJointAccLimit = 1.0;
constexpr double kApproachMaxJointVel = 0.8;
constexpr double kMaxLocalJointJump = 0.06;

struct BodySphere {
  const char* id;
  double x, y, z, r;
  bool ignore_link3;
};

const BodySphere kBodySpheres[] = {
    {"base_link", -0.155, -0.085, 0.060, 0.045, false}, {"base_link", -0.155, 0.000, 0.060, 0.045, false},
    {"base_link", -0.155, 0.085, 0.060, 0.045, false},  {"base_link", -0.100, -0.085, 0.060, 0.045, false},
    {"base_link", -0.100, 0.000, 0.060, 0.045, false},  {"base_link", -0.100, 0.085, 0.060, 0.045, false},
    {"base_link", -0.045, -0.085, 0.060, 0.045, false}, {"base_link", -0.045, 0.000, 0.060, 0.045, false},
    {"base_link", -0.045, 0.085, 0.060, 0.045, false},  {"base_link", 0.020, -0.085, 0.060, 0.045, false},
    {"base_link", 0.020, 0.000, 0.060, 0.045, false},   {"base_link", 0.020, 0.085, 0.060, 0.045, false},
    {"base_link", 0.076, 0.000, 0.082, 0.018, false},   {"base_scan", -0.0212, 0.000, 0.128, 0.028, false},
    {"pi_camera", 0.078, 0.000, 0.099, 0.015, false},   {"link1", -0.092, 0.000, 0.121, 0.025, true},
    {"link2", -0.080, 0.000, 0.138, 0.024, true},       {"link2", -0.080, 0.000, 0.163, 0.024, true}};

struct FingerBox {
  const char* id;
  double x, y, sx, sy, sz;
};

const FingerBox kFingerBoxes[] = {{"pad", 0.0441, -0.0058, 0.0416, 0.0108, 0.024},
                                  {"root_a", 0.01, -0.002, 0.01, 0.03, 0.038},
                                  {"root_b", 0.01915, -0.0011, 0.0083, 0.0228, 0.0346}};

struct Grip {
  Box part;
  double open_width = 0.0;
  double contact_width = 0.0;
  double zmin = -kInf;
  double zmax = kInf;
  double face_zmax = kInf;
  bool neck = false;
};

struct Candidate {
  double pitch = 0.0;
  double depth = 0.0;
  std::vector<Joints> pre;
  Joints grasp;
  Joints lift;
  double room = -kInf;
  std::string note;
};

struct Aim {
  double pitch = 0.0;
  double depth = 0.0;
  double rise = 0.0;
};

struct Base {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  double v = 0.0;
  double w = 0.0;
  Clock::time_point stamp;
  bool valid = false;
  double ros_stamp = 0.0;
  std::string frame, child;
};

constexpr double kMeasuredTtl = 90.0;

bool MatchesSource(const std::string& oid, const std::string& src) {
  return !src.empty() && (oid == src || oid.rfind(src + "#", 0) == 0);
}

struct MeasuredSource {
  std::string source;
  std::string id;
  Base base;
  Clock::time_point stamp;
  double ros_stamp;
  std::vector<Solid> parts;
};

struct Miss {
  Point offset;
  double pitch = 0.0;
  double Length() const { return std::sqrt(offset.x * offset.x + offset.y * offset.y + offset.z * offset.z); }
};

Clock::duration Seconds(double s) {
  return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}

Joints ToJoints(const std::vector<double>& v) { return {v.at(0), v.at(1), v.at(2), v.at(3)}; }

Box ParseBox(const std::string& id, const double* v, bool round) {
  Box b;
  b.id = id;
  b.pose = MakePose({v[0], v[1], v[2]}, v[3]);
  b.sx = v[4];
  b.sy = v[5];
  b.sz = v[6];
  b.round = round;
  return b;
}

CollisionObject MakeObject(const Box& b, const std::string& frame, const std::string& id) {
  CollisionObject o;
  o.id = id;
  o.header.frame_id = frame;
  o.operation = CollisionObject::ADD;
  o.pose = b.pose;
  Primitive s;
  s.type = Primitive::BOX;
  s.dimensions = {b.sx, b.sy, b.sz};
  o.primitives.push_back(s);
  Pose identity;
  identity.orientation.w = 1.0;
  o.primitive_poses.push_back(identity);
  return o;
}

std::optional<std::vector<Joints>> ToPath(const Trajectory& t) {
  std::vector<size_t> index;
  for (const auto& name : kArm) {
    const auto it = std::find(t.joint_names.begin(), t.joint_names.end(), name);
    if (it == t.joint_names.end()) return std::nullopt;
    index.push_back(static_cast<size_t>(it - t.joint_names.begin()));
  }
  std::vector<Joints> path;
  for (const auto& p : t.points) {
    Joints q;
    for (int i = 0; i < 4; ++i) {
      if (index[i] >= p.positions.size()) return std::nullopt;
      q[i] = p.positions[index[i]];
    }
    path.push_back(q);
  }
  if (path.empty()) return std::nullopt;
  return path;
}

std::vector<Joints> Densify(const std::vector<Joints>& path, double step) {
  std::vector<Joints> out = {path.front()};
  for (size_t i = 1; i < path.size(); ++i) {
    const int n = std::max(1, static_cast<int>(std::ceil(MaxDiff(path[i], path[i - 1]) / step)));
    for (int j = 1; j <= n; ++j) {
      Joints q;
      for (int k = 0; k < 4; ++k) q[k] = path[i - 1][k] + (path[i][k] - path[i - 1][k]) * j / n;
      out.push_back(q);
    }
  }
  return out;
}

class GraspServer : public rclcpp::Node {
 public:
  explicit GraspServer(const rclcpp::NodeOptions& options)
      : Node("grasp_server", options),
        base_frame_(declare_parameter("base_frame", std::string("base_footprint"))),
        world_frame_(declare_parameter("world_frame", std::string("world"))),
        group_(declare_parameter("group", std::string("arm"))),
        joint_lower_(ToJoints(declare_parameter("joint_lower", std::vector<double>{-2.8274, -1.7907, -0.9425, -1.5}))),
        joint_upper_(ToJoints(declare_parameter("joint_upper", std::vector<double>{2.8274, 1.5708, 1.3823, 2.042}))),
        arm_(joint_lower_, joint_upper_) {
    pitch_min_ = declare_parameter("pitch_min", -0.2);
    pitch_max_ = declare_parameter("pitch_max", 1.4);
    pitch_step_ = declare_parameter("pitch_step", 0.1);
    pitch_pref_ = declare_parameter("pitch_pref", 0.7);
    max_candidates_ = declare_parameter("max_candidates", 4);
    fallback_candidates_ = declare_parameter("fallback_candidates", 17);
    survey_ = declare_parameter("survey", true);
    survey_uncertainty_ = declare_parameter("survey_uncertainty", 0.03);
    survey_yaw_uncertainty_ = declare_parameter("survey_yaw_uncertainty", 0.15);
    survey_max_shift_ = declare_parameter("survey_max_shift", 0.1);
    square_tolerance_ = declare_parameter("square_tolerance", 0.005);
    observe_name_ = declare_parameter("observe_service", std::string("/grasp_vision/observe"));
    pre_distance_ = declare_parameter("pregrasp_distance", 0.06);
    pre_lift_ = declare_parameter("pregrasp_lift", 0.02);
    pre_alternatives_ =
        declare_parameter("pregrasp_alternatives", std::vector<double>{0.04, 0.02, 0.025, 0.03, 0.025, 0.01});
    servo_reserve_ = declare_parameter("servo_reserve", std::vector<double>{0.01, 0.015, -0.07});
    servo_reserve_.resize(3, 0.0);
    depth_step_ = std::max(0.001, declare_parameter("depth_step", 0.003));
    pad_cover_ = declare_parameter("pad_cover", 0.005);
    lift_ = declare_parameter("lift", 0.08);
    floor_clearance_ = declare_parameter("floor_clearance", 0.005);
    floor_tolerance_ = declare_parameter("floor_tolerance", 0.002);
    contact_margin_ = declare_parameter("contact_margin", 0.002);
    held_margin_ = declare_parameter("held_margin", 0.005);
    sweep_step_ = declare_parameter("sweep_step", 0.01);
    cover_step_ = declare_parameter("cover_step", 0.03);
    max_misalign_ = declare_parameter("max_misalign", 0.1);
    grasp_depths_ = declare_parameter("grasp_depths", std::vector<double>{0.0, 0.006, 0.012});
    pad_offset_ = declare_parameter("pad_offset", 0.0098);
    squeeze_ = declare_parameter("squeeze", 0.005);
    open_margin_ = declare_parameter("open_margin", 0.005);
    min_clearance_ = declare_parameter("min_clearance", 0.0025);
    hold_tolerance_ = declare_parameter("hold_tolerance", 0.0025);
    gripper_open_ = declare_parameter("gripper_open", 0.0229);
    gripper_closed_ = declare_parameter("gripper_closed", -0.0063);
    gripper_time_ = declare_parameter("gripper_time", 1.5);
    reach_pref_ = declare_parameter("reach_pref", 0.24);
    scene_radius_ = declare_parameter("scene_radius", 1.2);
    plan_time_ = declare_parameter("plan_time", 5.0);
    velocity_scale_ = declare_parameter("velocity_scale", 0.3);
    acceleration_scale_ = declare_parameter("acceleration_scale", 0.3);
    transit_velocity_scale_ = std::clamp(declare_parameter("transit_velocity_scale", 0.50), 0.05, 1.0);
    transit_acceleration_scale_ = std::clamp(declare_parameter("transit_acceleration_scale", 0.45), 0.05, 1.0);
    transit_prediction_lead_ = std::clamp(declare_parameter("transit_prediction_lead", 0.06), 0.0, 0.30);
    transit_prediction_horizon_ = std::clamp(declare_parameter("transit_prediction_horizon", 0.12), 0.0, 0.30);
    timeout_scale_ = declare_parameter("timeout_scale", 4.0);
    settle_tolerance_ = declare_parameter("settle_tolerance", 0.05);
    start_delay_ = declare_parameter("start_delay", 0.2);
    terminal_velocity_tolerance_ = std::min(declare_parameter("terminal_velocity_tolerance", 0.02), 0.02);
    terminal_displacement_tolerance_ = std::min(declare_parameter("terminal_displacement_tolerance", 0.001), 0.001);
    state_timeout_ = declare_parameter("state_timeout", 0.5);
    transit_prediction_max_age_ = std::min(state_timeout_, std::max(0.0, declare_parameter("transit_prediction_max_age", 0.25)));
    align_tolerance_ = declare_parameter("align_tolerance", 0.004);
    align_pitch_tolerance_ = declare_parameter("align_pitch_tolerance", 0.035);
    align_iterations_ = declare_parameter("align_iterations", 5);
    align_max_correction_ = declare_parameter("align_max_correction", 0.03);
    align_max_pitch_correction_ = declare_parameter("align_max_pitch_correction", 0.15);
    align_drift_ = declare_parameter("align_drift", 0.01);
    align_max_shift_ = declare_parameter("align_max_shift", 0.009);
    align_max_pitch_shift_ = declare_parameter("align_max_pitch_shift", 0.05);
    rest_window_ = std::max(0.05, declare_parameter("rest_window", 0.15));
    rest_spread_ = std::min(declare_parameter("rest_spread", 0.003), 0.005);
    rest_tolerance_ = std::min(declare_parameter("rest_tolerance", 0.1), 0.15);
    base_speed_ = declare_parameter("base_speed", 0.01);
    base_turn_ = declare_parameter("base_turn", 0.03);
    base_drift_ = declare_parameter("base_drift", 0.01);
    base_drift_yaw_ = declare_parameter("base_drift_yaw", 0.02);
    planner_name_ = declare_parameter("planner_action", std::string("/cumotion/move_group"));
    arm_name_ = declare_parameter("arm_action", std::string("/arm_controller/follow_joint_trajectory"));
    gripper_name_ = declare_parameter("gripper_action", std::string("/gripper_controller/follow_joint_trajectory"));
    const auto odom_topic = declare_parameter("odom_topic", std::string("/odom"));
    LoadWorld();
    RestoreHeld();
    nav_items_ = create_publisher<moveit_msgs::msg::PlanningSceneWorld>(
        "/astra/navigation_items", rclcpp::QoS(1).reliable().transient_local());

    tf_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_);
    group_cb_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);

    planner_ = rclcpp_action::create_client<MoveGroup>(this, planner_name_, group_cb_);
    arm_client_ = rclcpp_action::create_client<Follow>(this, arm_name_, group_cb_);
    gripper_client_ = rclcpp_action::create_client<Follow>(this, gripper_name_, group_cb_);
    observe_ = create_client<Observe>(observe_name_, rclcpp::ServicesQoS(), group_cb_);

    rclcpp::SubscriptionOptions sub_options;
    sub_options.callback_group = group_cb_;
    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, [this](sensor_msgs::msg::JointState::ConstSharedPtr m) { OnJoints(*m); }, sub_options);
    obstacles_sub_ = create_subscription<CollisionObject>(
        "/astra/obstacles", 50, [this](CollisionObject::ConstSharedPtr m) { OnObstacle(*m); }, sub_options);
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, 10, [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { OnOdom(*m); }, sub_options);
    sim_obstacle_sub_ = create_subscription<std_msgs::msg::String>(
        "/astra/sim_obstacle", rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr m) {
          std::lock_guard lock(mutex_);
          if (sim_obstacle_ != m->data) measured_.reset();
          sim_obstacle_ = m->data;
        },
        sub_options);

    reach_srv_ = create_service<Reach>(
        "~/reach", [this](Reach::Request::ConstSharedPtr req, Reach::Response::SharedPtr res) { OnReach(*req, *res); },
        rclcpp::ServicesQoS(), group_cb_);
    sort_arm_srv_ = create_service<SortArm>(
        "~/sort_arm",
        [this](SortArm::Request::ConstSharedPtr req, SortArm::Response::SharedPtr res) { OnSortArm(*req, *res); },
        rclcpp::ServicesQoS(), group_cb_);
    grasp_srv_ = rclcpp_action::create_server<Grasp>(
        this, "~/grasp",
        [this](const rclcpp_action::GoalUUID&, Grasp::Goal::ConstSharedPtr) {
          return busy_.exchange(true) ? rclcpp_action::GoalResponse::REJECT
                                      : rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [this](std::shared_ptr<GraspHandle>) {
          ClearSurveyedStatic();
          return rclcpp_action::CancelResponse::ACCEPT;
        },
        [this](std::shared_ptr<GraspHandle> h) { std::thread([this, h] { Run(h); }).detach(); },
        rcl_action_server_get_default_options(), group_cb_);

    RCLCPP_INFO(get_logger(), "grasp server ready: %zu world parts, %zu obstacle variants, planner %s", world_.size(),
                obstacle_variants_.size(), planner_name_.c_str());
  }

 private:
  void LoadWorld() {
    const auto ids = declare_parameter("world_ids", std::vector<std::string>{""});
    const auto values = declare_parameter("world_boxes", std::vector<double>{});
    const auto round = declare_parameter("world_round", std::vector<std::string>{""});
    for (size_t i = 0; i < ids.size() && 7 * i + 6 < values.size(); ++i) {
      world_.push_back(ParseBox(ids[i], &values[7 * i], std::find(round.begin(), round.end(), ids[i]) != round.end()));
    }
    const auto variants = declare_parameter("obstacle_variants", std::vector<std::string>{""});
    const auto boxes = declare_parameter("obstacle_boxes", std::vector<double>{});
    for (size_t i = 0; i < variants.size() && 7 * i + 6 < boxes.size(); ++i) {
      obstacle_variants_[variants[i]] = ParseBox("sim_obstacle", &boxes[7 * i], false);
    }
  }

  [[noreturn]] static void RejectRestore(const std::string& why) {
    throw std::runtime_error("held restore rejected: " + why);
  }

  std::string HeldGripFits(const std::vector<Solid>& rel, double finger) const {
    for (int side : {1, -1}) {
      double pad = kInf;
      for (const auto& f : kFingerBoxes) {
        const Solid box{f.id,
                        tf2::Transform(tf2::Quaternion::getIdentity(),
                                       tf2::Vector3(kFingerX + f.x, side * (kFingerY + finger + f.y), 0.0)),
                        Primitive::BOX,
                        {f.sx, f.sy, f.sz}};
        for (const auto& r : rel) {
          const double gap = Gap(box, r);
          if (std::strcmp(f.id, "pad") == 0) {
            pad = std::min(pad, gap);
          } else if (gap < -0.005) {
            return Format("%s %s cuts %.1f mm into the object", side > 0 ? "left" : "right", f.id, -gap * 1e3);
          }
        }
      }
      if (std::abs(pad) > 0.005) {
        return Format("%s pad is %.1f mm from the object surface", side > 0 ? "left" : "right", pad * 1e3);
      }
    }
    return "";
  }

  moveit_msgs::msg::PlanningSceneWorld LoadSnapshot(const std::string& path) const {
    std::ifstream file(path, std::ios::binary);
    if (path.empty() || !file) RejectRestore("restore_navigation_snapshot '" + path + "' is unreadable");
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.empty()) RejectRestore("restore_navigation_snapshot '" + path + "' is empty");
    moveit_msgs::msg::PlanningSceneWorld snap;
    try {
      rclcpp::SerializedMessage raw(bytes.size());
      auto& m = raw.get_rcl_serialized_message();
      std::memcpy(m.buffer, bytes.data(), bytes.size());
      m.buffer_length = bytes.size();
      rclcpp::Serialization<moveit_msgs::msg::PlanningSceneWorld>().deserialize_message(&raw, &snap);
    } catch (const std::exception& e) {
      RejectRestore("restore_navigation_snapshot does not decode as PlanningSceneWorld: " + std::string(e.what()));
    }
    return snap;
  }

  void RestoreHeld() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto id = declare_parameter("restore_held_id", std::string(""));
    const auto kind = declare_parameter("restore_held_kind", std::string(""));
    const auto item = declare_parameter("restore_item_in_tool", std::vector<double>{});
    const double min_finger = declare_parameter("restore_min_finger", nan);
    const double contact = declare_parameter("restore_contact_finger", nan);
    const auto snapshot_path = declare_parameter("restore_navigation_snapshot", std::string(""));
    if (id.empty()) {
      if (!kind.empty() || !item.empty() || !std::isnan(min_finger) || !std::isnan(contact) || !snapshot_path.empty()) {
        RejectRestore("restore parameters given without restore_held_id");
      }
      return;
    }
    if (item.size() != 7 || !std::all_of(item.begin(), item.end(), [](double v) { return std::isfinite(v); })) {
      RejectRestore("restore_item_in_tool needs 7 finite values: x y z qx qy qz qw");
    }
    if (!std::isfinite(min_finger) || !std::isfinite(contact) || contact < gripper_closed_ || contact > gripper_open_ ||
        min_finger >= contact || contact - min_finger > 2.0 * hold_tolerance_) {
      RejectRestore(Format("implausible fingers: contact %.1f mm, min %.1f mm", contact * 1e3, min_finger * 1e3));
    }
    Pose bottom;
    bottom.position.x = item[0];
    bottom.position.y = item[1];
    bottom.position.z = item[2];
    bottom.orientation.x = item[3];
    bottom.orientation.y = item[4];
    bottom.orientation.z = item[5];
    bottom.orientation.w = item[6];
    std::vector<Box> parts;
    std::string why;
    if (!CalibratedClassParts(kind, id, bottom, parts, why)) RejectRestore(why);
    std::vector<Solid> rel;
    for (const auto& b : parts) rel.push_back(ToSolid(b));
    if (why = HeldGripFits(rel, contact); !why.empty()) RejectRestore(why);

    const auto snapshot = LoadSnapshot(snapshot_path);
    std::set<std::string> present;
    std::map<std::string, std::vector<CollisionObject>> placed;
    for (const auto& o : snapshot.collision_objects) {
      if (o.id.empty() || o.header.frame_id.empty() || ToSolids(o).empty() || !FinitePose(o.pose)) {
        RejectRestore("snapshot object '" + o.id + "' lacks a frame, pose or shape");
      }
      present.insert(o.id);
      if (o.id.rfind("placed/", 0) != 0) continue;
      const size_t hash = o.id.rfind('#');
      if (hash == std::string::npos || hash <= 7) RejectRestore("malformed placed id '" + o.id + "'");
      placed[o.id.substr(7, hash - 7)].push_back(o);
    }
    placed.erase(id);
    std::set<std::string> vacated;
    for (const auto& b : world_) {
      if (b.id.find("/Item") != std::string::npos && !present.count(b.id)) vacated.insert(b.id);
    }
    HeldObject obj;
    obj.object_id = id;
    obj.rel_solids = std::move(rel);
    obj.contact_finger = contact;
    obj.min_finger = min_finger;
    obj.grasp_finger = contact;
    std::lock_guard lock(mutex_);
    held_ = std::move(obj);
    placed_ = std::move(placed);
    vacated_ = std::move(vacated);
    RCLCPP_WARN(get_logger(), "restored held '%s' (%s), %zu placed, %zu vacated items from %s", id.c_str(),
                kind.c_str(), placed_.size(), vacated_.size(), snapshot_path.c_str());
  }

  void PublishItems() {
    moveit_msgs::msg::PlanningSceneWorld snapshot;
    std::lock_guard lock(mutex_);
    for (const auto& box : world_) {
      if (box.id.find("/Item") == std::string::npos || vacated_.count(box.id)) continue;
      auto obj = MakeObject(box, world_frame_, box.id);
      if (box.round) {
        obj.primitives[0].type = Primitive::CYLINDER;
        obj.primitives[0].dimensions = {box.sz, box.sx / 2};
      }
      snapshot.collision_objects.push_back(std::move(obj));
    }
    for (const auto& [id, parts] : placed_) {
      snapshot.collision_objects.insert(snapshot.collision_objects.end(), parts.begin(), parts.end());
    }
    nav_items_->publish(snapshot);
  }

  void OnJoints(const sensor_msgs::msg::JointState& m) {
    std::map<std::string, double> got;
    std::map<std::string, double> got_v;
    for (size_t i = 0; i < m.name.size() && i < m.position.size(); ++i) {
      got[m.name[i]] = m.position[i];
      if (i < m.velocity.size()) got_v[m.name[i]] = m.velocity[i];
    }
    double msg_age = 0.0;
    bool msg_stamp_ok = false;
    if (m.header.stamp.sec != 0 || m.header.stamp.nanosec != 0) {
      const rclcpp::Time node_now = this->now();
      if (node_now.nanoseconds() > 0) {
        msg_age = (node_now - rclcpp::Time(m.header.stamp, get_clock()->get_clock_type())).seconds();
        if (!std::isfinite(msg_age) || msg_age < -0.05) {
          msg_stamp_ok = false;
        } else {
          msg_stamp_ok = true;
          msg_age = std::max(0.0, msg_age);
        }
      }
    }
    std::lock_guard lock(mutex_);
    const auto now = Clock::now();
    Joints q{};
    Joints v{};
    bool arm = true;
    bool arm_v = msg_stamp_ok;
    for (int i = 0; i < 4 && arm; ++i) {
      const auto it = got.find(kArm[i]);
      arm = it != got.end() && std::isfinite(it->second);
      if (arm) q[i] = it->second;
      const auto vit = got_v.find(kArm[i]);
      if (arm_v) {
        arm_v = vit != got_v.end() && std::isfinite(vit->second) && std::abs(vit->second) <= kJointVelLimit * 1.25;
        if (arm_v) v[i] = vit->second;
      }
    }
    if (arm) {
      arm_q_ = q;
      arm_v_ = v;
      arm_vel_valid_ = arm_v;
      arm_msg_age_ = msg_age;
      arm_stamp_ = now;
      ++arm_seq_;
    }
    if (const auto it = got.find(kGripper); it != got.end()) {
      finger_ = it->second;
      finger_stamp_ = now;
      ++finger_seq_;
    }
    state_cv_.notify_all();
  }

  static tf2::Transform OdomPose(const Base& b) {
    return views::Upright({b.x, b.y, 0.0}, b.yaw);
  }

  bool StillAt(const Base& b) const {
    const double age = now().seconds() - base_.ros_stamp;
    return base_.valid && !base_.frame.empty() && base_.frame == b.frame && base_.child == b.child &&
           base_.ros_stamp > 0.0 && age >= -0.05 && age <= state_timeout_ &&
           Clock::now() - base_.stamp <= Seconds(state_timeout_) &&
           std::abs(base_.v) <= base_speed_ && std::abs(base_.w) <= base_turn_ &&
           std::hypot(base_.x - b.x, base_.y - b.y) <= std::min(base_drift_, 0.001) &&
           std::abs(std::remainder(base_.yaw - b.yaw, 2.0 * std::numbers::pi)) <= std::min(base_drift_yaw_, 0.003);
  }

  void ClearSurveyedStatic() {
    std::lock_guard lock(mutex_);
    measured_.reset();
  }

  bool DynamicOrPlaced(const std::string& source) const {
    for (const auto& [id, obj] : obstacles_) {
      if (MatchesSource(id, source)) return true;
    }
    for (const auto& [key, objects] : placed_) {
      if (key == source) return true;
      for (const auto& o : objects) {
        if (MatchesSource(o.id, source)) return true;
      }
    }
    return false;
  }

  bool MeasuredValid() {
    if (!measured_) return false;
    const auto& m = *measured_;
    const double age = now().seconds() - m.ros_stamp;
    if (held_ || !StillAt(m.base) || age < 0.0 || age > kMeasuredTtl ||
        Clock::now() - m.stamp > Seconds(kMeasuredTtl) ||
        vacated_.count(m.source) || Source(m.id) != m.source || DynamicOrPlaced(m.source) || DynamicOrPlaced(m.id)) {
      measured_.reset();
      return false;
    }
    return true;
  }

  void CacheSurveyedStatic(const GraspHandle& handle, const std::string& id, const std::string& source,
                           const std::vector<Box>& parts) {
    if (source.empty() || source == "floor" || parts.empty()) return;
    std::vector<Solid> solids;
    solids.reserve(parts.size());
    for (const auto& b : parts) solids.push_back(ToSolid(b));
    std::lock_guard lock(mutex_);
    measured_.reset();
    if (handle.is_canceling() || held_ || !sim_obstacle_ || Source(id) != source || !Known(source)) return;
    if (vacated_.count(source) || DynamicOrPlaced(source) || DynamicOrPlaced(id)) return;
    if (!anchor_ || !StillAt(*anchor_)) return;
    const auto odom = OdomPose(base_);
    for (Solid& s : solids) s.pose = odom * s.pose;
    measured_ = MeasuredSource{source, id, base_, Clock::now(), now().seconds(), std::move(solids)};
    RCLCPP_INFO(get_logger(), "grasp: using surveyed geometry for stationary source %s", source.c_str());
  }

  std::string CheckMeasured(const std::string& source) {
    if (source.empty()) return "";
    std::lock_guard lock(mutex_);
    if (MeasuredValid() && measured_->source == source) return "";
    return "surveyed collision model expired or the base moved";
  }

  void OnOdom(const nav_msgs::msg::Odometry& m) {
    std::lock_guard lock(mutex_);
    const double stamp = rclcpp::Time(m.header.stamp, get_clock()->get_clock_type()).seconds();
    if (measured_ && (Clock::now() - base_.stamp > Seconds(state_timeout_) || stamp < base_.ros_stamp ||
                      stamp - base_.ros_stamp > state_timeout_)) {
      measured_.reset();
    }
    base_ = {m.pose.pose.position.x, m.pose.pose.position.y, Yaw(m.pose.pose.orientation), m.twist.twist.linear.x,
             m.twist.twist.angular.z, Clock::now(), true, stamp, m.header.frame_id, m.child_frame_id};
    MeasuredValid();
  }

  void OnObstacle(const CollisionObject& m) {
    std::lock_guard lock(mutex_);
    if (measured_ && (MatchesSource(m.id, measured_->id) || MatchesSource(m.id, measured_->source))) measured_.reset();
    if (m.operation == CollisionObject::REMOVE) {
      if (m.id.empty()) obstacles_.clear();
      obstacles_.erase(m.id);
    } else {
      obstacles_[m.id] = m;
    }
  }

  std::optional<Joints> NextArm() {
    std::unique_lock lock(mutex_);
    const auto seq = arm_seq_;
    if (!state_cv_.wait_for(lock, Seconds(state_timeout_), [&] { return arm_seq_ > seq; })) return std::nullopt;
    return arm_q_;
  }

  std::optional<double> NextFinger() {
    std::unique_lock lock(mutex_);
    const auto seq = finger_seq_;
    if (!state_cv_.wait_for(lock, Seconds(state_timeout_), [&] { return finger_seq_ > seq; })) return std::nullopt;
    return finger_;
  }

  std::string BaseMoving() {
    std::lock_guard lock(mutex_);
    if (!base_.valid || Clock::now() - base_.stamp > Seconds(state_timeout_)) return "no fresh odometry";
    if (std::abs(base_.v) > base_speed_ || std::abs(base_.w) > base_turn_) return "base is moving";
    if (anchor_ && (std::hypot(base_.x - anchor_->x, base_.y - anchor_->y) > base_drift_ ||
                    std::abs(std::remainder(base_.yaw - anchor_->yaw, 2.0 * std::numbers::pi)) > base_drift_yaw_)) {
      return "base moved during the grasp";
    }
    return "";
  }

  std::string CheckState(bool check_base, double min_finger) {
    if (!rclcpp::ok()) return "node shutting down";
    if (check_base) {
      if (auto moving = BaseMoving(); !moving.empty()) return moving;
    }
    std::lock_guard lock(mutex_);
    const auto now = Clock::now();
    if (now - arm_stamp_ > Seconds(state_timeout_) || now - finger_stamp_ > Seconds(state_timeout_)) {
      return "joint states stale";
    }
    if (finger_ < min_finger) return "held object slipping";
    return "";
  }

  std::string Check(const GraspHandle& handle, double min_finger) {
    if (handle.is_canceling()) return "canceled";
    return CheckState(true, min_finger);
  }

  bool Known(const std::string& id) const {
    return std::any_of(world_.begin(), world_.end(), [&](const Box& b) { return b.id == id; });
  }

  std::optional<Pose> ToFrame(const Pose& pose, const std::string& frame, const std::string& to, std::string& why) {
    if (frame == to) return pose;
    try {
      const auto t = tf_->lookupTransform(to, frame, tf2::TimePointZero, tf2::durationFromSec(1.0));
      Pose out;
      tf2::doTransform(pose, out, t);
      return out;
    } catch (const tf2::TransformException& e) {
      why = std::string("no transform ") + frame + " -> " + to + ": " + e.what();
      return std::nullopt;
    }
  }

  std::optional<Pose> ToBase(const Pose& pose, const std::string& frame, std::string& why) {
    return ToFrame(pose, frame, base_frame_, why);
  }

  std::string Source(const std::string& id) {
    const auto it = stand_in_.find(id);
    return it == stand_in_.end() ? id : it->second;
  }

  std::optional<std::string> StandIn(const std::vector<Box>& parts, std::string& why) {
    std::set<std::string> vacated;
    std::map<std::string, std::vector<CollisionObject>> placed;
    {
      std::lock_guard lock(mutex_);
      vacated = vacated_;
      placed = placed_;
    }
    std::map<std::string, std::vector<Solid>> groups;
    for (const auto& b : world_) {
      if (vacated.count(b.id)) continue;
      const auto pose = ToBase(b.pose, world_frame_, why);
      if (!pose) return std::nullopt;
      Box local = b;
      local.pose = *pose;
      groups[b.id].push_back(ToSolid(local));
    }
    for (auto& [key, objects] : placed) {
      for (auto& o : objects) {
        const auto pose = ToBase(o.pose, o.header.frame_id, why);
        if (!pose) return std::nullopt;
        o.pose = *pose;
        for (auto& s : ToSolids(o)) groups[key].push_back(std::move(s));
      }
    }

    std::vector<Solid> target;
    for (const auto& b : parts) target.push_back(ToSolid(b));
    const auto covers = CoverSolids(target, 0.01);
    tf2::Vector3 tc(0.0, 0.0, 0.0);
    double reach = 0.0;
    for (const auto& s : target) tc += s.pose.getOrigin() / static_cast<double>(target.size());
    for (size_t i = 0; i < target.size(); ++i) {
      for (const auto& s : covers[i]) {
        const tf2::Vector3 d = target[i].pose * Vec(s.center) - tc;
        reach = std::max(reach, std::hypot(d.x(), d.y()) + s.radius);
      }
    }
    const double xy_tol = std::max(0.04, 0.6 * reach);

    std::vector<std::string> matches;
    for (const auto& [key, solids] : groups) {
      if (solids.empty()) continue;
      bool small = true;
      tf2::Vector3 gc(0.0, 0.0, 0.0);
      for (const auto& s : solids) {
        std::array<double, 3> d{0.0, 0.0, 0.0};
        if (s.type == Primitive::BOX) d = {s.dims[0], s.dims[1], s.dims[2]};
        if (s.type == Primitive::CYLINDER) d = {s.dims[0], 2.0 * s.dims[1], 2.0 * s.dims[1]};
        if (s.type == Primitive::SPHERE) d = {2.0 * s.dims[0], 2.0 * s.dims[0], 2.0 * s.dims[0]};
        std::sort(d.begin(), d.end());
        small = small && d[2] <= 0.22 && d[1] <= 0.12;
        gc += s.pose.getOrigin() / static_cast<double>(solids.size());
      }
      for (const auto& s : solids) small = small && (s.pose.getOrigin() - gc).length() <= 0.15;
      if (!small || std::hypot(gc.x() - tc.x(), gc.y() - tc.y()) > xy_tol) continue;
      double gap = kInf;
      for (const auto& w : solids) {
        gap = std::min(gap, HeldSolidGap(tf2::Transform::getIdentity(), target, covers, w));
      }
      if (gap < -0.005) matches.push_back(key);
    }
    if (matches.size() == 1) {
      RCLCPP_INFO(get_logger(), "grasp: measured target replaces collision model '%s'", matches.front().c_str());
      return matches.front();
    }
    if (matches.size() > 1) {
      std::string list;
      for (const auto& m : matches) list += (list.empty() ? "" : ", ") + m;
      RCLCPP_WARN(get_logger(), "grasp: measured target overlaps several models (%s): keeping all as collision",
                  list.c_str());
    }
    return std::string();
  }

  tf2::Transform ToolTf(const Joints& q) const { return ToolTfFor(arm_, q); }

  std::vector<Solid> Fingers(const Joints& q, double finger) const {
    const tf2::Transform tool = ToolTf(q);
    std::vector<Solid> out;
    for (int side : {1, -1}) {
      for (const auto& f : kFingerBoxes) {
        const tf2::Vector3 c(kFingerX + f.x, side * (kFingerY + finger + f.y), 0.0);
        out.push_back({std::string(side > 0 ? "left " : "right ") + f.id,
                       tool * tf2::Transform(tf2::Quaternion::getIdentity(), c), Primitive::BOX, {f.sx, f.sy, f.sz}});
      }
    }
    return out;
  }

  std::vector<Sphere> Body(const Joints& q) const {
    const auto a = arm_.Spheres(q, 0.0);
    const auto b = arm_.Spheres(q, 0.01);
    std::vector<Sphere> out;
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::hypot(a[i].center.x - b[i].center.x, a[i].center.y - b[i].center.y) < 1e-9) out.push_back(a[i]);
    }
    return out;
  }

  Margin Clearance(const Joints& q, double finger, const std::vector<Solid>& target, bool floor = true) const {
    Margin m;
    const auto take = [&m](double gap, const std::string& what) {
      if (gap < m.gap) m = {gap, what};
    };
    if (floor) {
      for (const auto& s : arm_.Spheres(q, finger)) take(s.center.z - s.radius - floor_clearance_, "arm on the floor");
    }
    for (const auto& f : Fingers(q, finger)) {
      if (floor) take(Lowest(f) - floor_clearance_, f.id + " on the floor");
      for (const auto& t : target) take(Gap(f, t) - contact_margin_, f.id + " to " + t.id);
    }
    const auto body = Body(q);
    for (size_t i = 0; i < body.size(); ++i) {
      for (const auto& t : target) {
        take(Distance(t, Vec(body[i].center)) - body[i].radius - contact_margin_,
             "arm sphere " + std::to_string(i) + " to " + t.id);
      }
    }
    return m;
  }

  Margin SelfClearance(const Joints& q, double finger) const {
    Margin m;
    const auto take = [&m](double gap, const std::string& what) {
      if (gap < m.gap) m = {gap, what};
    };
    const auto arm_spheres = arm_.Spheres(q, finger);
    const auto fingers = Fingers(q, finger);
    for (const auto& b : kBodySpheres) {
      const tf2::Vector3 center(b.x, b.y, b.z);
      const Solid s{b.id, tf2::Transform(tf2::Quaternion::getIdentity(), center), Primitive::SPHERE, {b.r}};
      for (const auto& f : fingers) take(Gap(f, s) - kSelfMargin, f.id + " to " + b.id);
      for (size_t i = 0; i < arm_spheres.size(); ++i) {
        if (b.ignore_link3 && i < 6) continue;
        take((Vec(arm_spheres[i].center) - center).length() - arm_spheres[i].radius - b.r - kSelfMargin,
             "arm sphere " + std::to_string(i) + " to " + b.id);
      }
    }
    return m;
  }

  bool Clear(const Joints& q, double finger, const std::vector<Solid>& target) const {
    return Clearance(q, finger, target).gap >= 0.0;
  }

  Margin Robust(const Joints& from, const Joints& to, double finger, const std::vector<Solid>& target) const {
    Margin worst;
    for (double t : {0.0, 0.5, 1.0}) {
      Joints q;
      for (int i = 0; i < 4; ++i) q[i] = from[i] + t * (to[i] - from[i]);
      if (const Margin m = Clearance(q, finger, target); m.gap < worst.gap) worst = m;
    }
    return worst;
  }

  Point Radial(const Point& at, double radial, double up) const {
    const double az = arm_.Azimuth(at);
    return {radial * std::cos(az), radial * std::sin(az), up};
  }

  double DeepestDepth() const { return Arm::PadHalfExtent(std::numbers::pi / 2.0) - pad_cover_; }

  double ShallowestDepth() const {
    return grasp_depths_.empty() ? 0.0 : *std::min_element(grasp_depths_.begin(), grasp_depths_.end());
  }

  std::vector<double> Depths() const {
    std::vector<double> out = grasp_depths_;
    for (double d = ShallowestDepth(); d <= DeepestDepth() + 1e-9; d += depth_step_) out.push_back(d);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end(), [](double a, double b) { return std::abs(a - b) < 5e-4; }), out.end());
    out.erase(std::remove_if(out.begin(), out.end(), [this](double d) { return d > DeepestDepth() + 1e-9; }), out.end());
    return out;
  }

  std::string PadsFit(double z, double pitch, const Grip* grip) const {
    const double ext = Arm::PadHalfExtent(pitch);
    if (z - ext < floor_clearance_) return "pads below the floor clearance";
    if (grip && (z - ext < grip->zmin - 0.001 || z + ext > grip->zmax + 0.001)) {
      return "pads leave the part height";
    }
    if (grip && grip->face_zmax < kInf) {
      const double face_height = grip->face_zmax - grip->zmin;
      const double overlap = std::min(z + ext, grip->face_zmax) - std::max(z - ext, grip->zmin);
      const double need = std::min(face_height, ext + pad_cover_);
      if (z > grip->face_zmax - std::min(pad_cover_, 0.25 * face_height) + 0.001 || overlap < need - 0.001) {
        return "pads lack vertical overlap on the part face";
      }
    }
    return "";
  }

  std::optional<Candidate> Design(const Point& p, double a, double depth, double lift, const Grip* grip,
                                  const std::vector<Solid>& target, double finger, std::string& why) const {
    const Point g = arm_.Back(p, a, depth);
    if (why = PadsFit(g.z, a, grip); !why.empty()) return std::nullopt;
    const auto q_grasp = arm_.Solve(g, a);
    const auto q_lift = arm_.Solve(Add(g, {0.0, 0.0, lift}), a);
    if (!q_grasp || !q_lift) {
      why = q_grasp ? "lift outside the joint limits" : "grasp outside the joint limits";
      return std::nullopt;
    }
    if (const Margin m = Clearance(*q_grasp, finger, target); m.gap < 0.0) {
      why = "grasp " + Text(m);
      return std::nullopt;
    }
    if (const Margin m = Clearance(*q_lift, finger, {}); m.gap < 0.0) {
      why = "lift " + Text(m);
      return std::nullopt;
    }
    if (grip && grip->part.round && grip->part.sz >= 0.13 &&
        ToTf(grip->part.pose).getBasis().getColumn(2).z() > 0.99) {
      const Point reserve = Radial(g, servo_reserve_[0], 2.0 * std::max(0.0, servo_reserve_[1]));
      const auto q_lift_reserve = Command(Add(g, {0.0, 0.0, lift}), a, reserve, 1.5 * servo_reserve_[2]);
      if (!q_lift_reserve) {
        why = "reserved lift outside the joint limits";
        return std::nullopt;
      }
    }
    Candidate c{a, depth, {}, *q_grasp, *q_lift};
    std::vector<std::pair<double, double>> withdraw = {
        {pre_distance_ * std::cos(a), pre_distance_ * std::sin(a) + pre_lift_}};
    for (size_t k = 0; k + 1 < pre_alternatives_.size(); k += 2) {
      withdraw.push_back({pre_alternatives_[k], pre_alternatives_[k + 1]});
    }
    std::string pre_why;
    for (const auto& [radial, up] : withdraw) {
      const auto q = arm_.Solve(Add(g, Radial(g, -radial, up)), a);
      Margin m = q ? Clearance(*q, finger, target) : Margin{-kInf, "joint limits"};
      if (m.gap >= 0.0) m = SelfClearance(*q, finger);
      if (m.gap >= 0.0) {
        std::vector<Joints> ik_path;
        Trajectory ik_traj;
        std::string ik_why;
        if (!BuildLocalIkTrajectory(*q, *q_grasp, ik_path, ik_traj, ik_why)) {
          m = {-kInf, ik_why};
        } else {
          for (const auto& sample : ik_path) {
            if (const Margin cm = Clearance(sample, finger, target, true); cm.gap < m.gap) m = cm;
            if (const Margin sm = SelfClearance(sample, finger); sm.gap < m.gap) m = sm;
            if (m.gap < 0.0) break;
          }
        }
      }
      if (m.gap >= 0.0) {
        c.pre.push_back(*q);
      } else {
        pre_why += Format(" %.0f/%.0f mm %s;", radial * 1e3, up * 1e3, Text(m).c_str());
      }
    }
    if (c.pre.empty()) {
      why = "no clear pregrasp:" + pre_why;
      return std::nullopt;
    }
    const auto command = Command(g, a, Radial(g, servo_reserve_[0], servo_reserve_[1]), servo_reserve_[2]);
    const Margin room = command ? Robust(*q_grasp, *command, finger, target) : Margin{-kInf, "joint or pitch limits"};
    c.room = room.gap;
    c.note = "servo reserve command " + Text(room);
    return c;
  }

  std::vector<Candidate> Candidates(const Point& p, bool fixed, double fixed_pitch, double lift, const Grip* grip,
                                    const std::vector<Solid>& target, double finger,
                                    std::vector<std::string>* log = nullptr) const {
    std::vector<double> pitches;
    if (fixed) {
      pitches.push_back(fixed_pitch);
    } else {
      for (double a = pitch_min_; a <= pitch_max_ + 1e-9; a += pitch_step_) pitches.push_back(a);
      std::sort(pitches.begin(), pitches.end(),
                [this](double a, double b) { return std::abs(a - pitch_pref_) < std::abs(b - pitch_pref_); });
    }
    std::vector<Candidate> roomy, tight;
    for (double a : pitches) {
      std::optional<Candidate> best;
      std::string notes;
      for (double depth : Depths()) {
        std::string why;
        auto c = Design(p, a, depth, lift, grip, target, finger, why);
        if (c && c->room >= 0.0) {
          best = c;
          break;
        }
        notes += Format(" depth %.0f mm: %s;", depth * 1e3, c ? c->note.c_str() : why.c_str());
        if (c && (!best || c->room > best->room)) best = c;
      }
      if (log && (!best || best->room < 0.0)) {
        log->push_back(Format("pitch %.2f %s:", a, best ? "has no servo reserve" : "rejected") + notes);
      }
      if (best) (best->room >= 0.0 ? roomy : tight).push_back(*best);
    }
    const bool neck = grip && grip->neck;
    const auto rank = [neck](const Candidate& c) {
      return std::make_tuple(std::lround(c.depth * 2e3), c.room < kScantRoom, neck ? std::abs(c.pitch) : 0.0);
    };
    std::stable_sort(roomy.begin(), roomy.end(),
                     [&rank](const Candidate& a, const Candidate& b) { return rank(a) < rank(b); });
    roomy.insert(roomy.end(), tight.begin(), tight.end());
    return roomy;
  }

  std::optional<Grip> ChooseGrip(std::vector<Box> parts, std::string& why) const {
    const auto half_z = [](const Box& x) { return x.pose.position.z - Lowest(ToSolid(x)); };
    std::sort(parts.begin(), parts.end(), [&half_z](const Box& a, const Box& b) {
      return a.pose.position.z + half_z(a) > b.pose.position.z + half_z(b);
    });
    why = "no part of the object fits the gripper";
    const double straddle = 2.0 * (gripper_open_ + pad_offset_ - min_clearance_);
    for (size_t i = 0; i < parts.size(); ++i) {
      const Box& b = parts[i];
      Grip g;
      g.part = b;
      if (b.round) {
        const tf2::Vector3 axis = ToTf(b.pose).getBasis().getColumn(2);
        if (std::abs(axis.z()) > 0.99) {
          g.open_width = g.contact_width = b.sx;
        } else {
          const double rel = std::atan2(axis.y(), axis.x()) - arm_.Azimuth({b.pose.position.x, b.pose.position.y, 0.0});
          const double off = std::remainder(rel, std::numbers::pi);
          if (std::abs(off) > max_misalign_) {
            why = b.id + " long axis is " + std::to_string(std::lround(off * 180.0 / std::numbers::pi)) +
                  " deg off the grip axis: approach from a direction rotated by that angle around the object";
            continue;
          }
          g.open_width = b.sx / std::cos(off);
          g.contact_width = b.sx;
        }
      } else {
        const double rel = Yaw(b.pose.orientation) - arm_.Azimuth({b.pose.position.x, b.pose.position.y, 0.0});
        const double off = std::remainder(rel, std::numbers::pi / 2.0);
        if (std::abs(off) > max_misalign_) {
          why = b.id + " faces are " + std::to_string(std::lround(off * 180.0 / std::numbers::pi)) +
                " deg off the grip axis: approach from a direction rotated by that angle around the object";
          continue;
        }
        g.open_width = std::abs(b.sx * std::sin(rel)) + std::abs(b.sy * std::cos(rel));
        g.contact_width = std::abs(std::remainder(rel, std::numbers::pi)) < std::numbers::pi / 4.0 ? b.sy : b.sx;
      }
      if (g.open_width > straddle) {
        why = b.id + " is " + Mm(g.open_width) + " wide at this height, the gripper straddles " + Mm(straddle);
        continue;
      }
      const double hz = half_z(b);
      g.zmin = b.pose.position.z - hz;
      g.zmax = i == 0 ? kInf : b.pose.position.z + hz;
      const auto width = [](const Box& x) { return x.round ? x.sx : std::max(x.sx, x.sy); };
      g.neck = i == 0 && std::any_of(parts.begin() + 1, parts.end(),
                                     [&](const Box& x) { return width(x) >= kNeckRatio * width(b); });
      return g;
    }
    return std::nullopt;
  }

  std::string YawFits(const Grip& g, const Joints& q, double open) const {
    const Box& b = g.part;
    if (b.round) {
      const tf2::Vector3 axis = ToTf(b.pose).getBasis().getColumn(2);
      if (std::abs(axis.z()) > 0.99) return "";
      const double rel = std::atan2(axis.y(), axis.x()) - arm_.Forward(q).yaw;
      const double off = std::remainder(rel, std::numbers::pi);
      if (std::abs(off) > max_misalign_) {
        return "approach yaw is " + std::to_string(std::lround(off * 180.0 / std::numbers::pi)) +
               " deg off the long axis of " + b.id;
      }
      if (0.5 * b.sx / std::cos(off) > open + pad_offset_ - min_clearance_) {
        return "open pads would touch " + b.id + " at this approach yaw";
      }
      return "";
    }
    const double rel = Yaw(b.pose.orientation) - arm_.Forward(q).yaw;
    const double off = std::remainder(rel, std::numbers::pi / 2.0);
    if (std::abs(off) > max_misalign_) {
      return "approach yaw is " + std::to_string(std::lround(off * 180.0 / std::numbers::pi)) + " deg off the faces of " +
             b.id;
    }
    const double contact = std::abs(std::remainder(rel, std::numbers::pi)) < std::numbers::pi / 4.0 ? b.sy : b.sx;
    if (std::abs(contact - g.contact_width) > 1e-6) {
      return "approach yaw would close on the " + Mm(contact) + " faces of " + b.id + " instead of the " +
             Mm(g.contact_width) + " faces";
    }
    const double half = (std::abs(b.sx * std::sin(rel)) + std::abs(b.sy * std::cos(rel))) / 2.0;
    if (half > open + pad_offset_ - min_clearance_) return "open pads would touch " + b.id + " at this approach yaw";
    return "";
  }

  void OnReach(const Reach::Request& req, Reach::Response& res) {
    std::string why;
    Pose in;
    in.position = req.point.point;
    in.orientation.w = 1.0;
    const auto pose = ToBase(in, req.point.header.frame_id.empty() ? base_frame_ : req.point.header.frame_id, why);
    if (!pose) {
      res.message = why;
      return;
    }
    const Point p = {pose->position.x, pose->position.y, pose->position.z};
    res.base_yaw = arm_.Azimuth(p);
    res.base_forward = arm_.Radius(p) - reach_pref_;
    const auto found = Candidates(p, req.fixed_pitch, req.pitch, 0.0, nullptr, {}, gripper_open_);
    res.tool.header.frame_id = base_frame_;
    if (found.empty()) {
      res.message = "unreachable with the 4-DOF arm at this base pose: turn the base by base_yaw and drive base_forward";
      return;
    }
    const auto& c = found.front();
    res.reachable = true;
    res.pitch = c.pitch;
    res.joints.assign(c.grasp.begin(), c.grasp.end());
    res.tool.pose = ToolPose(c.grasp);
    res.message = "reachable";
  }

  Pose ToolPose(const Joints& q) const {
    Pose pose;
    tf2::toMsg(ToolTf(q), pose);
    return pose;
  }

  std::optional<std::vector<CollisionObject>> Scene(const std::string& exclude, std::string& why,
                                                    std::string* measured_source = nullptr) {
    if (measured_source) measured_source->clear();
    std::vector<CollisionObject> out;
    Box floor;
    floor.pose = MakePose({0.0, 0.0, floor_clearance_ - 0.05}, 0.0);
    floor.sx = floor.sy = 2.0 * scene_radius_ + 1.0;
    floor.sz = 0.1;
    out.push_back(MakeObject(floor, base_frame_, "floor"));

    std::optional<std::string> variant;
    std::map<std::string, CollisionObject> dynamic;
    std::set<std::string> vacated;
    std::string source, observed;
    std::vector<Solid> parts;
    {
      std::lock_guard lock(mutex_);
      variant = sim_obstacle_;
      dynamic = obstacles_;
      vacated = vacated_;
      source = Source(exclude);
      if (MeasuredValid() && measured_->source != source) {
        observed = measured_->source;
        parts = measured_->parts;
        const auto local = OdomPose(base_).inverse();
        for (auto& part : parts) part.pose = local * part.pose;
      }
      for (const auto& [key, objects] : placed_) {
        if (key == source) continue;
        for (const auto& o : objects) dynamic[o.id] = o;
      }
    }
    if (!variant) {
      why = "no /astra/sim_obstacle from the sim (start it with src/astra_sim/run.sh)";
      return std::nullopt;
    }
    std::vector<Box> boxes = world_;
    if (*variant != "none") {
      const auto it = obstacle_variants_.find(*variant);
      if (it == obstacle_variants_.end()) {
        why = "sim obstacle variant '" + *variant + "' has no arm-world model";
        return std::nullopt;
      }
      boxes.push_back(it->second);
    }

    for (size_t i = 0; i < boxes.size(); ++i) {
      if (boxes[i].id == source || boxes[i].id == observed || vacated.count(boxes[i].id)) continue;
      const auto pose = ToBase(boxes[i].pose, world_frame_, why);
      if (!pose) return std::nullopt;
      Box local = boxes[i];
      local.pose = *pose;
      if (Distance(ToSolid(local), tf2::Vector3(0.0, 0.0, 0.0)) > scene_radius_) continue;
      out.push_back(MakeObject(local, base_frame_, local.id + "#" + std::to_string(i)));
    }

    if (!observed.empty()) {
      if (!AppendSolidObjects(parts, observed + "#", out, "surveyed source", why)) return std::nullopt;
      if (measured_source) *measured_source = observed;
    }
    for (auto& [id, o] : dynamic) {
      if (id == exclude) continue;
      const auto pose = ToBase(o.pose, o.header.frame_id, why);
      if (!pose) return std::nullopt;
      o.pose = *pose;
      o.header.frame_id = base_frame_;
      o.operation = CollisionObject::ADD;
      out.push_back(o);
    }
    return out;
  }

  std::string Swept(const Trajectory& traj, const std::vector<Solid>& target, double finger, bool floor,
                    const std::string& what) const {
    const auto path = ToPath(traj);
    if (!path) return "trajectory without the arm joints";
    const auto dense = Densify(*path, sweep_step_);
    for (size_t i = 0; i < dense.size(); ++i) {
      if (const Margin m = Clearance(dense[i], finger, target, floor); m.gap < 0.0) {
        return Format("%s sweep step %zu/%zu: ", what.c_str(), i, dense.size()) + Text(m);
      }
    }
    return "";
  }

  std::string SweptHeld(const Trajectory& traj, const Joints& grasp, const std::vector<Solid>& target,
                        const std::vector<Solid>& world) const {
    const auto path = ToPath(traj);
    if (!path) return "trajectory without the arm joints";
    const tf2::Transform attach = ToolTf(grasp);
    const auto rel = RelativeSolids(attach, target);
    const auto covers = CoverSolids(target, cover_step_);
    double lowest = kInf;
    for (const auto& t : target) lowest = std::min(lowest, Lowest(t));
    std::vector<double> limit;
    limit.reserve(world.size());
    for (const auto& w : world) {
      limit.push_back(std::min(held_margin_, HeldSolidGap(attach, rel, covers, w) - 0.001));
    }
    return CheckSweptHeld(arm_, Densify(*path, sweep_step_), rel, covers, world, limit, lowest - floor_tolerance_,
                          "lift would push the held object into the floor", "lift would move the held object into ");
  }

  std::string SweptHeldRel(const Trajectory& traj, const Joints& start, const std::vector<Solid>& rel,
                           const std::vector<std::vector<Sphere>>& covers, const std::vector<Solid>& world,
                           double min_floor_z, const std::string& what) const {
    const auto path = ToPath(traj);
    if (!path) return "trajectory without the arm joints";
    const tf2::Transform start_tf = ToolTf(start);
    std::vector<double> limit;
    limit.reserve(world.size());
    for (const auto& w : world) {
      limit.push_back(std::min(held_margin_, HeldSolidGap(start_tf, rel, covers, w) - 0.001));
    }
    return CheckSweptHeld(arm_, Densify(*path, sweep_step_), rel, covers, world, limit, min_floor_z,
                          what + " would push the held object below vertical floor",
                          what + " would move the held object into ");
  }

  template <typename A>
  std::optional<typename rclcpp_action::ClientGoalHandle<A>::WrappedResult> Await(
      typename rclcpp_action::Client<A>::SharedPtr client, const typename A::Goal& goal, double timeout,
      const Abort& abort, const std::string& name, std::string& why) {
    auto sent = client->async_send_goal(goal);
    if (sent.wait_for(5s) != std::future_status::ready) {
      client->async_cancel_all_goals();
      why = name + " did not answer the goal";
      return std::nullopt;
    }
    const auto handle = sent.get();
    if (!handle) {
      why = name + " rejected the goal";
      return std::nullopt;
    }
    auto result = client->async_get_result(handle);
    const auto deadline = Clock::now() + Seconds(timeout);
    while (result.wait_for(20ms) != std::future_status::ready) {
      std::string reason = Clock::now() > deadline ? name + " timed out" : abort();
      if (!reason.empty()) {
        client->async_cancel_goal(handle);
        why = reason;
        return std::nullopt;
      }
    }
    return result.get();
  }

  std::optional<Trajectory> Plan(const Joints& start, const Joints& goal, const std::vector<CollisionObject>& world,
                                 const Abort& abort, std::string& why, double allowed_time = -1.0,
                                 double vel_scale = -1.0, double acc_scale = -1.0) {
    if (why = abort(); !why.empty()) return std::nullopt;
    if (!planner_->wait_for_action_server(2s)) {
      why = "planner action unavailable: " + planner_name_;
      return std::nullopt;
    }
    const double plan_sec = allowed_time > 0.0 ? allowed_time : plan_time_;
    MoveGroup::Goal g;
    auto& r = g.request;
    r.group_name = group_;
    r.num_planning_attempts = 1;
    r.allowed_planning_time = plan_sec;
    r.max_velocity_scaling_factor = vel_scale > 0.0 ? vel_scale : velocity_scale_;
    r.max_acceleration_scaling_factor = acc_scale > 0.0 ? acc_scale : acceleration_scale_;
    r.start_state.is_diff = true;
    r.start_state.joint_state.name = kArm;
    r.start_state.joint_state.position.assign(start.begin(), start.end());
    moveit_msgs::msg::Constraints c;
    for (int i = 0; i < 4; ++i) {
      moveit_msgs::msg::JointConstraint j;
      j.joint_name = kArm[i];
      j.position = goal[i];
      j.tolerance_above = j.tolerance_below = 0.001;
      j.weight = 1.0;
      c.joint_constraints.push_back(j);
    }
    r.goal_constraints.push_back(c);
    g.planning_options.plan_only = true;
    g.planning_options.planning_scene_diff.is_diff = true;
    g.planning_options.planning_scene_diff.robot_state.is_diff = true;
    auto& obstacles = g.planning_options.planning_scene_diff.world.collision_objects;
    obstacles = world;
    for (auto& object : obstacles) {
      for (auto& shape : object.primitives) {
        if (shape.type == Primitive::CYLINDER && shape.dimensions.size() == 2) {
          const double height = shape.dimensions[0], diameter = 2.0 * shape.dimensions[1];
          shape.type = Primitive::BOX;
          shape.dimensions = {diameter, diameter, height};
        } else if (shape.type == Primitive::SPHERE && shape.dimensions.size() == 1) {
          const double diameter = 2.0 * shape.dimensions[0];
          shape.type = Primitive::BOX;
          shape.dimensions = {diameter, diameter, diameter};
        }
      }
    }

    const auto wrapped = Await<MoveGroup>(planner_, g, plan_sec * timeout_scale_ + 5.0, abort, "planner", why);
    if (!wrapped) return std::nullopt;
    if (wrapped->code != rclcpp_action::ResultCode::SUCCEEDED || !wrapped->result ||
        wrapped->result->error_code.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS) {
      why = "planner failed, MoveIt error code " +
            std::to_string(wrapped->result ? wrapped->result->error_code.val : 0);
      return std::nullopt;
    }
    auto traj = wrapped->result->planned_trajectory.joint_trajectory;
    if (traj.points.empty()) {
      why = "planner returned an empty trajectory";
      return std::nullopt;
    }
    return traj;
  }

  bool Send(rclcpp_action::Client<Follow>::SharedPtr client, const std::string& name, const Trajectory& traj,
            const Abort& abort, std::string& why) {
    if (why = abort(); !why.empty()) return false;
    if (!client->wait_for_action_server(2s)) {
      why = "controller unavailable: " + name;
      return false;
    }
    Follow::Goal g;
    g.trajectory = traj;
    g.trajectory.header.stamp = rclcpp::Time(0, 0, get_clock()->get_clock_type());
    g.goal_time_tolerance = rclcpp::Duration::from_seconds(1.0);
    const double span = rclcpp::Duration(traj.points.back().time_from_start).seconds();
    const auto wrapped = Await<Follow>(client, g, span * timeout_scale_ + 10.0, abort, name, why);
    if (!wrapped) return false;
    if (wrapped->code != rclcpp_action::ResultCode::SUCCEEDED || !wrapped->result ||
        wrapped->result->error_code != Follow::Result::SUCCESSFUL) {
      why = "controller failed: " + name + (wrapped->result ? " " + wrapped->result->error_string : "");
      return false;
    }
    return true;
  }

  bool Settle(const Joints& target, const Abort& abort, std::string& why) {
    const auto deadline = Clock::now() + Seconds(2.0 * timeout_scale_);
    while (Clock::now() < deadline) {
      if (why = abort(); !why.empty()) return false;
      const auto q = NextArm();
      if (!q) {
        why = "no fresh arm joint states";
        return false;
      }
      if (MaxDiff(*q, target) < settle_tolerance_) return true;
    }
    why = "arm did not settle on the planned pose";
    return false;
  }

  std::string ZeroTerminalVelocity(Trajectory& traj) const {
    auto& end = traj.points.back();
    auto& v = end.velocities;
    auto& a = end.accelerations;
    const size_t n = traj.joint_names.size();
    if ((!v.empty() && v.size() != n) || (!a.empty() && a.size() != n)) {
      return "planned trajectory has mismatched terminal velocities";
    }
    double limit = terminal_velocity_tolerance_;
    if (traj.points.size() > 1) {
      const double dt = (rclcpp::Duration(end.time_from_start) -
                         rclcpp::Duration(traj.points[traj.points.size() - 2].time_from_start)).seconds();
      if (dt > 0.0) limit = std::min(limit, terminal_displacement_tolerance_ / dt);
    }
    for (size_t i = 0; i < v.size(); ++i) {
      if (!std::isfinite(v[i]) || std::abs(v[i]) > limit) {
        return "planned trajectory ends moving: " + traj.joint_names[i] + " at " + std::to_string(v[i]) +
               " rad/s (limit " + std::to_string(limit) + ")";
      }
    }
    std::fill(v.begin(), v.end(), 0.0);
    std::fill(a.begin(), a.end(), 0.0);
    return "";
  }

  std::optional<Joints> Rest(const Joints& command, const std::string& what, const Abort& abort, std::string& why) {
    const auto begin = Clock::now();
    const auto deadline = begin + Seconds(2.0 * timeout_scale_);
    std::deque<std::pair<Clock::time_point, Joints>> window;
    double error = kInf;
    double spread = kInf;
    while (Clock::now() < deadline) {
      if (why = abort(); !why.empty()) return std::nullopt;
      const auto q = NextArm();
      if (!q) {
        why = what + ": no fresh arm joint states";
        return std::nullopt;
      }
      const auto now = Clock::now();
      window.push_back({now, *q});
      while (window.size() > kRestSamples && now - window[1].first >= Seconds(rest_window_)) window.pop_front();
      error = MaxDiff(*q, command);
      spread = 0.0;
      for (int j = 0; j < 4; ++j) {
        double lo = kInf, hi = -kInf;
        for (const auto& entry : window) {
          lo = std::min(lo, entry.second[j]);
          hi = std::max(hi, entry.second[j]);
        }
        spread = std::max(spread, hi - lo);
      }
      if (window.size() < kRestSamples || now - window.front().first < Seconds(rest_window_)) continue;
      if (spread <= rest_spread_ && error <= rest_tolerance_) {
        RCLCPP_INFO(get_logger(),
                    "grasp: %s at rest after %.2f s, encoder tracking error %.3f rad (bound %.3f), spread %.4f rad "
                    "over %zu samples",
                    what.c_str(), std::chrono::duration<double>(now - begin).count(), error, rest_tolerance_, spread,
                    window.size());
        return q;
      }
    }
    why = Format("%s: arm found no equilibrium, encoder tracking error %.3f rad (bound %.3f), spread %.4f rad "
                 "(bound %.4f) over %.2f s",
                 what.c_str(), error, rest_tolerance_, spread, rest_spread_, rest_window_);
    RCLCPP_WARN(get_logger(), "grasp: %s", why.c_str());
    return std::nullopt;
  }

  std::optional<Joints> ExecuteToRest(const Trajectory& planned, const Joints& command, const std::string& what,
                                      const Abort& abort, std::string& why) {
    if (!Dispatch(planned, abort, why)) return std::nullopt;
    return Rest(command, what, abort, why);
  }

  bool Execute(const Trajectory& planned, const Joints& goal, const Abort& abort, std::string& why) {
    return Dispatch(planned, abort, why) && Settle(goal, abort, why);
  }

  bool Dispatch(const Trajectory& planned, const Abort& abort, std::string& why) {
    const auto path = ToPath(planned);
    const auto now = NextArm();
    if (!path || !now) {
      why = path ? "no fresh arm joint states" : "trajectory without the arm joints";
      return false;
    }
    if (MaxDiff(*now, path->front()) > settle_tolerance_) {
      why = "arm is not at the planned start";
      return false;
    }
    Trajectory traj = planned;
    for (auto& p : traj.points) {
      p.time_from_start = rclcpp::Duration(p.time_from_start) + rclcpp::Duration::from_seconds(start_delay_);
    }
    if (why = ZeroTerminalVelocity(traj); !why.empty()) return false;
    return Send(arm_client_, arm_name_, traj, abort, why);
  }

  std::optional<double> MoveGripper(double position, const Abort& abort, std::string& why) {
    Trajectory traj;
    traj.joint_names = {kGripper};
    trajectory_msgs::msg::JointTrajectoryPoint p;
    p.positions = {position};
    p.time_from_start = rclcpp::Duration::from_seconds(gripper_time_);
    traj.points.push_back(p);
    if (!Send(gripper_client_, gripper_name_, traj, abort, why)) return std::nullopt;
    std::optional<double> last;
    int still = 0;
    const auto deadline = Clock::now() + Seconds(2.0 * timeout_scale_);
    while (Clock::now() < deadline && still < 4) {
      if (why = abort(); !why.empty()) return std::nullopt;
      const auto now = NextFinger();
      if (!now) {
        why = "no fresh gripper joint state";
        return std::nullopt;
      }
      still = last && std::abs(*now - *last) < 2e-4 ? still + 1 : 0;
      last = now;
    }
    if (still < 4) {
      why = "gripper did not come to rest";
      return std::nullopt;
    }
    return last;
  }

  Miss Measure(const Joints& q, const Point& want, double pitch) const {
    const Tool t = arm_.Forward(q);
    return {{want.x - t.position.x, want.y - t.position.y, want.z - t.position.z}, pitch - t.pitch};
  }

  double Excess(const Miss& m) const {
    return std::max(m.Length() / align_tolerance_, std::abs(m.pitch) / align_pitch_tolerance_);
  }

  std::string Describe(const Miss& m) const {
    char text[128];
    std::snprintf(text, sizeof(text), "tcp error %.1f mm (%.1f, %.1f, %.1f), pitch error %.3f rad", m.Length() * 1e3,
                  m.offset.x * 1e3, m.offset.y * 1e3, m.offset.z * 1e3, m.pitch);
    return text;
  }

  std::optional<Joints> Command(const Point& want, double pitch, const Point& bias, double pitch_bias) const {
    const double a = pitch + pitch_bias;
    if (a < pitch_min_ || a > pitch_max_) return std::nullopt;
    return arm_.Solve(Add(want, bias), a);
  }

  Point Want(const Point& p, const Aim& aim) const { return Add(arm_.Back(p, aim.pitch, aim.depth), {0.0, 0.0, aim.rise}); }

  std::string Correction(const Point& p, const Point& bias, double pitch_bias) const {
    const double az = arm_.Azimuth(p);
    return Format("radial %+.1f mm, lateral %+.1f mm, vertical %+.1f mm, pitch %+.3f rad",
                  (bias.x * std::cos(az) + bias.y * std::sin(az)) * 1e3,
                  (bias.y * std::cos(az) - bias.x * std::sin(az)) * 1e3, bias.z * 1e3, pitch_bias);
  }

  std::string Rejects(const Point& p, const Aim& o, const Point& bias, double pitch_bias, const Grip& grip,
                      const std::vector<Solid>& target, double finger, Joints& goal) const {
    const Point w = Want(p, o);
    if (o.pitch < pitch_min_ || o.pitch > pitch_max_) return "pitch outside its range";
    if (const auto fit = PadsFit(w.z, o.pitch, &grip); !fit.empty()) return fit;
    const auto reach = arm_.Solve(w, o.pitch);
    const auto command = Command(w, o.pitch, bias, pitch_bias);
    if (!reach || !command) return "outside the joint or pitch limits";
    if (const Margin m = Robust(*reach, *command, finger, target); m.gap < 0.0) return Text(m);
    if (auto y = YawFits(grip, *command, finger); !y.empty()) return y;
    goal = *command;
    return "";
  }

  bool BuildLocalIkTrajectory(const Joints& start, const Joints& goal, std::vector<Joints>& dense_path,
                              Trajectory& traj, std::string& why) const {
    const Tool t0 = arm_.Forward(start);
    const Tool t1 = arm_.Forward(goal);
    const Point d{t1.position.x - t0.position.x, t1.position.y - t0.position.y, t1.position.z - t0.position.z};
    const double seg_len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    const double dpitch = t1.pitch - t0.pitch;
    const int cart_steps = static_cast<int>(std::ceil(seg_len / kApproachSampleCart));
    const int pitch_steps = static_cast<int>(std::ceil(std::abs(dpitch) / kApproachSamplePitch));
    const int steps = std::max({4, cart_steps, pitch_steps});

    dense_path.clear();
    dense_path.push_back(start);
    for (int k = 1; k <= steps; ++k) {
      const double u = static_cast<double>(k) / steps;
      const auto q = k == steps ? std::optional<Joints>(goal)
                                : arm_.Solve({t0.position.x + u * d.x, t0.position.y + u * d.y, t0.position.z + u * d.z},
                                             t0.pitch + u * dpitch);
      if (!q) {
        why = "approach segment leaves joint limits";
        return false;
      }
      if (MaxDiff(*q, dense_path.back()) > kMaxLocalJointJump) {
        why = "approach segment has joint discontinuity";
        return false;
      }
      dense_path.push_back(*q);
    }

    double max_joint_travel = 0.0;
    for (int j = 0; j < 4; ++j) {
      double axis_sum = 0.0;
      for (size_t k = 1; k < dense_path.size(); ++k) {
        axis_sum += std::abs(dense_path[k][j] - dense_path[k - 1][j]);
      }
      max_joint_travel = std::max(max_joint_travel, axis_sum);
    }

    const double v_lim =
        std::min(kApproachMaxJointVel, std::max(0.05, kJointVelLimit * std::clamp(velocity_scale_, 0.05, 1.0)));
    const double a_lim = std::max(0.05, kJointAccLimit * std::clamp(acceleration_scale_, 0.05, 1.0));
    const double span =
        std::max({0.25, 1.875 * max_joint_travel / v_lim, std::sqrt(5.7735 * max_joint_travel / a_lim)});
    const int count = std::max(8, static_cast<int>(std::ceil(span / 0.04)));
    const double dt = span / count;

    std::vector<Joints> samples(static_cast<size_t>(count + 1));
    for (int k = 0; k <= count; ++k) {
      if (k == 0) {
        samples[0] = start;
        continue;
      }
      if (k == count) {
        samples[static_cast<size_t>(k)] = goal;
        continue;
      }
      const double tau = static_cast<double>(k) / count;
      const double s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau));
      const auto q = arm_.Solve({t0.position.x + s * d.x, t0.position.y + s * d.y, t0.position.z + s * d.z},
                                t0.pitch + s * dpitch);
      if (!q) {
        why = "approach trajectory leaves joint limits";
        return false;
      }
      samples[static_cast<size_t>(k)] = *q;
    }

    traj = Trajectory();
    traj.joint_names = kArm;
    traj.points.resize(samples.size());
    for (size_t k = 0; k < samples.size(); ++k) {
      auto& pt = traj.points[k];
      pt.positions.assign(samples[k].begin(), samples[k].end());
      pt.velocities.assign(4, 0.0);
      pt.accelerations.assign(4, 0.0);
      pt.time_from_start = rclcpp::Duration::from_seconds(static_cast<double>(k) * dt);
      if (k > 0 && k + 1 < samples.size()) {
        for (int j = 0; j < 4; ++j) {
          pt.velocities[j] = (samples[k + 1][j] - samples[k - 1][j]) / (2.0 * dt);
          pt.accelerations[j] = (samples[k + 1][j] - 2.0 * samples[k][j] + samples[k - 1][j]) / (dt * dt);
        }
      }
    }
    return true;
  }

  std::optional<Trajectory> BuildJointTrajectory(const Joints& start, const Joints& goal, std::string& why,
                                                 double vel_scale = -1.0, double acc_scale = -1.0) const {
    const double travel = MaxDiff(start, goal);
    if (!std::isfinite(travel)) {
      why = "non-finite joint goal";
      return std::nullopt;
    }
    const double vs = std::clamp(vel_scale > 0.0 ? vel_scale : velocity_scale_, 0.05, 1.0);
    const double as = std::clamp(acc_scale > 0.0 ? acc_scale : acceleration_scale_, 0.05, 1.0);
    const double v_cap = vs > velocity_scale_ + 1e-6 ? kJointVelLimit : kApproachMaxJointVel;
    const double v_lim = std::min(v_cap, std::max(0.05, kJointVelLimit * vs));
    const double a_lim = std::max(0.05, kJointAccLimit * as);
    const double span = std::max({0.25, 1.875 * travel / v_lim, std::sqrt(5.7735 * travel / a_lim)});
    const int count = std::max(8, static_cast<int>(std::ceil(span / 0.04)));
    Trajectory traj;
    traj.joint_names = kArm;
    traj.points.resize(static_cast<size_t>(count + 1));
    for (int k = 0; k <= count; ++k) {
      const double tau = static_cast<double>(k) / count;
      const double s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau));
      const double ds = 30.0 * tau * tau * (1.0 - tau) * (1.0 - tau) / span;
      const double dds = 60.0 * tau * (1.0 - tau) * (1.0 - 2.0 * tau) / (span * span);
      auto& pt = traj.points[static_cast<size_t>(k)];
      pt.positions.resize(4);
      pt.velocities.resize(4);
      pt.accelerations.resize(4);
      for (int j = 0; j < 4; ++j) {
        const double d = goal[j] - start[j];
        pt.positions[j] = k == count ? goal[j] : start[j] + s * d;
        pt.velocities[j] = k == 0 || k == count ? 0.0 : ds * d;
        pt.accelerations[j] = k == 0 || k == count ? 0.0 : dds * d;
      }
      pt.time_from_start = rclcpp::Duration::from_seconds(tau * span);
    }
    return traj;
  }

  std::string ValidateLocalTrajectory(const Trajectory& traj, const Joints& start, const Joints& goal, double finger,
                                      const std::vector<Solid>& target, const std::vector<Solid>& world,
                                      const std::string& what) const {
    const auto path = ToPath(traj);
    if (!path || path->empty()) return "trajectory without the arm joints";
    if (MaxDiff(path->front(), start) > kApproachEndpointTol) {
      return Format("%s trajectory start error %.3f rad", what.c_str(), MaxDiff(path->front(), start));
    }
    if (MaxDiff(path->back(), goal) > kApproachEndpointTol) {
      return Format("%s trajectory goal error %.3f rad", what.c_str(), MaxDiff(path->back(), goal));
    }
    int64_t prev_ns = -1;
    for (const auto& pt : traj.points) {
      const int64_t ns = rclcpp::Duration(pt.time_from_start).nanoseconds();
      if (ns < 0 || ns <= prev_ns) return what + " trajectory has non-monotonic timestamps";
      prev_ns = ns;
    }
    Trajectory copy = traj;
    if (const std::string vel_why = ZeroTerminalVelocity(copy); !vel_why.empty()) return vel_why;

    const auto dense = Densify(*path, std::min(sweep_step_, 0.005));
    const Tool t0 = arm_.Forward(start);
    const Tool t1 = arm_.Forward(goal);
    const tf2::Vector3 p0 = Vec(t0.position);
    const tf2::Vector3 p1 = Vec(t1.position);
    const tf2::Vector3 seg = p1 - p0;
    const double len = seg.length();
    const tf2::Vector3 dir = len > 1e-6 ? seg / len : tf2::Vector3(0.0, 0.0, 0.0);
    const double dpitch = t1.pitch - t0.pitch;
    const double p_lo = std::min(t0.pitch, t1.pitch) - kApproachPitchMargin;
    const double p_hi = std::max(t0.pitch, t1.pitch) + kApproachPitchMargin;
    const double dyaw = std::abs(std::remainder(t1.yaw - t0.yaw, 2.0 * std::numbers::pi));
    double max_proj = 0.0;
    double arc = 0.0;
    double pitch_track = t0.pitch;
    tf2::Vector3 prev_p = Vec(arm_.Forward(dense.front()).position);

    for (size_t i = 0; i < dense.size(); ++i) {
      const Tool fk = arm_.Forward(dense[i]);
      const tf2::Vector3 pt = Vec(fk.position);
      const tf2::Vector3 rel = pt - p0;
      if (len > 1e-6) {
        const double proj = rel.dot(dir);
        const double perp = (rel - dir * proj).length();
        if (perp > kApproachCorridor) {
          return Format("%s step %zu/%zu left corridor (%.1f mm > %.1f mm)", what.c_str(), i, dense.size(),
                        perp * 1e3, kApproachCorridor * 1e3);
        }
        if (proj < -kApproachEndMargin || proj > len + kApproachEndMargin) {
          return Format("%s step %zu/%zu outside segment [%.1f, %.1f] mm", what.c_str(), i, dense.size(),
                        proj * 1e3, len * 1e3);
        }
        if (proj < max_proj - kApproachBacktrack) {
          return Format("%s step %zu/%zu backtracked %.1f mm", what.c_str(), i, dense.size(),
                        (max_proj - proj) * 1e3);
        }
        max_proj = std::max(max_proj, proj);
      } else if (rel.length() > kApproachCorridor) {
        return Format("%s step %zu/%zu drifted %.1f mm", what.c_str(), i, dense.size(), rel.length() * 1e3);
      }
      arc += (pt - prev_p).length();
      prev_p = pt;
      if (fk.pitch < p_lo || fk.pitch > p_hi) {
        return Format("%s step %zu/%zu pitch %.3f rad outside [%.3f, %.3f]", what.c_str(), i, dense.size(),
                      fk.pitch, p_lo, p_hi);
      }
      if (dpitch > 0.01) {
        if (fk.pitch < pitch_track - 0.015) {
          return Format("%s step %zu/%zu pitch reversed %.3f rad", what.c_str(), i, dense.size(), fk.pitch);
        }
        pitch_track = std::max(pitch_track, fk.pitch);
      } else if (dpitch < -0.01) {
        if (fk.pitch > pitch_track + 0.015) {
          return Format("%s step %zu/%zu pitch reversed %.3f rad", what.c_str(), i, dense.size(), fk.pitch);
        }
        pitch_track = std::min(pitch_track, fk.pitch);
      }
      const double yaw_err = std::abs(std::remainder(fk.yaw - t0.yaw, 2.0 * std::numbers::pi));
      if (yaw_err > dyaw + kApproachYawMargin) {
        return Format("%s step %zu/%zu yaw shifted %.3f rad", what.c_str(), i, dense.size(), yaw_err);
      }
      if (const Margin m = Clearance(dense[i], finger, target, true); m.gap < 0.0) {
        return Format("%s sweep step %zu/%zu: ", what.c_str(), i, dense.size()) + Text(m);
      }
      if (const Margin m = Clearance(dense[i], finger, world, false); m.gap < 0.0) {
        return Format("%s world step %zu/%zu: ", what.c_str(), i, dense.size()) + Text(m);
      }
      if (const Margin m = SelfClearance(dense[i], finger); m.gap < 0.0) {
        return Format("%s self step %zu/%zu: ", what.c_str(), i, dense.size()) + Text(m);
      }
    }
    const double max_len = kApproachLengthScale * len + kApproachLengthMargin;
    if (arc > max_len) {
      return Format("%s path length %.1f mm exceeds bound %.1f mm", what.c_str(), arc * 1e3, max_len * 1e3);
    }
    return "";
  }

  bool AppendSolidObjects(const std::vector<Solid>& solids, const std::string& prefix,
                          std::vector<CollisionObject>& objects, const std::string& what, std::string& why) const {
    for (const auto& part : solids) {
      const size_t need = part.type == Primitive::BOX        ? 3
                        : part.type == Primitive::CYLINDER ? 2
                        : part.type == Primitive::SPHERE   ? 1
                                                           : 0;
      if (need == 0 || part.dims.size() < need ||
          std::any_of(part.dims.begin(), part.dims.begin() + need,
                      [](double d) { return !std::isfinite(d) || d <= 0.0; })) {
        why = what + ": invalid target primitive " + part.id;
        return false;
      }
      CollisionObject o;
      o.header.frame_id = base_frame_;
      o.id = prefix + std::to_string(objects.size());
      o.operation = CollisionObject::ADD;
      tf2::toMsg(part.pose, o.pose);
      Primitive prim;
      prim.type = part.type;
      prim.dimensions.assign(part.dims.begin(), part.dims.begin() + need);
      o.primitives.push_back(std::move(prim));
      Pose identity;
      identity.orientation.w = 1.0;
      o.primitive_poses.push_back(identity);
      objects.push_back(std::move(o));
    }
    return true;
  }

  bool CheckLocalScene(const std::vector<Joints>& path, const std::vector<CollisionObject>& objects, double finger,
                       const std::string& what, const Abort& abort, std::string& why,
                       const std::vector<std::pair<std::string, std::string>>& allowed = {}) {
    if (path.empty()) {
      why = what + ": empty trajectory";
      return false;
    }
    if (!local_scene_.Prepare(objects, finger, why, allowed)) return false;
    size_t checked = 0;
    for (size_t i = 0; i < path.size(); ++i) {
      const Joints& a = path[i ? i - 1 : 0];
      const Joints& b = path[i];
      const int count = std::max(1, static_cast<int>(std::ceil(MaxDiff(a, b) / kLocalSceneJointStep)));
      for (int k = 1; k <= count; ++k) {
        Joints q = a;
        for (size_t j = 0; j < q.size(); ++j) q[j] += (b[j] - a[j]) * k / count;
        if (why = abort(); !why.empty()) return false;
        if (!local_scene_.Clear(q, why)) return false;
        ++checked;
      }
    }
    RCLCPP_INFO(get_logger(), "%s: FCL checked %zu samples", what.c_str(), checked);
    return true;
  }

  std::optional<Trajectory> PlanLocalApproach(const Joints& start, const Joints& goal,
                                              const std::vector<CollisionObject>& scene,
                                              const std::vector<Solid>& target, const std::vector<Solid>& world,
                                              double finger, const std::string& what, const Abort& abort,
                                              std::string& why) {
    std::vector<Joints> dense_ik;
    Trajectory ik_traj;
    if (!BuildLocalIkTrajectory(start, goal, dense_ik, ik_traj, why)) return std::nullopt;
    if (why = ValidateLocalTrajectory(ik_traj, start, goal, finger, target, world, what); !why.empty()) {
      return std::nullopt;
    }
    auto objects = scene;
    if (!AppendSolidObjects(target, "grasp_target_", objects, what, why)) return std::nullopt;
    if (!CheckLocalScene(dense_ik, objects, finger, what, abort, why)) return std::nullopt;
    return ik_traj;
  }

  std::optional<Joints> ExecuteLocalApproach(const Trajectory& traj, const Joints& command, const std::string& what,
                                             const Abort& abort, std::string& why) {
    const auto path = ToPath(traj);
    if (!path || path->empty()) {
      why = what + ": trajectory without the arm joints";
      return std::nullopt;
    }
    const Tool t0 = arm_.Forward(path->front());
    const Tool t1 = arm_.Forward(path->back());
    const tf2::Vector3 p0 = Vec(t0.position);
    const tf2::Vector3 seg = Vec(t1.position) - p0;
    const double len = seg.length();
    const tf2::Vector3 dir = len > 1e-6 ? seg / len : tf2::Vector3(0.0, 0.0, 0.0);
    const double p_lo = std::min(t0.pitch, t1.pitch);
    const double p_hi = std::max(t0.pitch, t1.pitch);
    const double dyaw = std::abs(std::remainder(t1.yaw - t0.yaw, 2.0 * std::numbers::pi));

    double max_perp = 0.0;
    double max_proj = 0.0;
    double min_proj = 0.0;
    double max_backtrack = 0.0;
    double max_pitch_dev = 0.0;
    double max_yaw_dev = 0.0;
    size_t samples = 0;

    const Abort exec_abort = [&]() -> std::string {
      if (const std::string base_reason = abort(); !base_reason.empty()) return base_reason;
      Joints q{};
      {
        std::lock_guard lock(mutex_);
        if (arm_stamp_ == Clock::time_point{}) return "no arm joint states";
        q = arm_q_;
      }
      const Tool fk = arm_.Forward(q);
      const tf2::Vector3 rel = Vec(fk.position) - p0;
      double perp = rel.length();
      double proj = 0.0;
      if (len > 1e-6) {
        proj = rel.dot(dir);
        perp = (rel - dir * proj).length();
      }
      const double backtrack = len > 1e-6 ? std::max(0.0, max_proj - proj) : 0.0;
      const double pitch_dev = fk.pitch < p_lo ? p_lo - fk.pitch : (fk.pitch > p_hi ? fk.pitch - p_hi : 0.0);
      const double yaw_dev = std::abs(std::remainder(fk.yaw - t0.yaw, 2.0 * std::numbers::pi));

      if (samples == 0) {
        min_proj = proj;
        max_proj = std::max(0.0, proj);
      } else {
        min_proj = std::min(min_proj, proj);
        max_proj = std::max(max_proj, proj);
      }
      max_perp = std::max(max_perp, perp);
      max_backtrack = std::max(max_backtrack, backtrack);
      max_pitch_dev = std::max(max_pitch_dev, pitch_dev);
      max_yaw_dev = std::max(max_yaw_dev, yaw_dev);
      ++samples;

      if (perp > kExecCorridorTol) {
        return Format("%s measured FK left corridor (%.1f mm > %.1f mm)", what.c_str(), perp * 1e3,
                      kExecCorridorTol * 1e3);
      }
      if (len > 1e-6 && (proj < -kExecEndTol || proj > len + kExecEndTol)) {
        return Format("%s measured FK outside segment [%.1f mm, bound -%.1f..+%.1f mm]", what.c_str(), proj * 1e3,
                      kExecEndTol * 1e3, (len + kExecEndTol) * 1e3);
      }
      if (backtrack > kExecBacktrackTol) {
        return Format("%s measured FK backtracked %.1f mm (bound %.1f mm)", what.c_str(), backtrack * 1e3,
                      kExecBacktrackTol * 1e3);
      }
      if (pitch_dev > kExecPitchTol) {
        return Format("%s measured FK pitch deviated %.3f rad (bound %.3f rad)", what.c_str(), pitch_dev,
                      kExecPitchTol);
      }
      if (yaw_dev > dyaw + kExecYawMargin) {
        return Format("%s measured FK yaw deviated %.3f rad (bound %.3f rad)", what.c_str(), yaw_dev,
                      dyaw + kExecYawMargin);
      }
      return "";
    };

    const auto settled = ExecuteToRest(traj, command, what, exec_abort, why);
    RCLCPP_INFO(get_logger(),
                "grasp: %s FK monitor (%zu samples): perp %.1f/%.1f mm, proj [%.1f, %.1f]/[-%.1f, %.1f] mm, "
                "backtrack %.1f/%.1f mm, pitch %.3f/%.3f rad, yaw %.3f/%.3f rad%s%s",
                what.c_str(), samples, max_perp * 1e3, kExecCorridorTol * 1e3, min_proj * 1e3, max_proj * 1e3,
                kExecEndTol * 1e3, (len + kExecEndTol) * 1e3, max_backtrack * 1e3, kExecBacktrackTol * 1e3,
                max_pitch_dev, kExecPitchTol, max_yaw_dev, dyaw + kExecYawMargin, settled ? "" : ", aborted: ",
                settled ? "" : why.c_str());
    return settled;
  }

  std::optional<Trajectory> JoinTrajectories(const Trajectory& first, const Trajectory& second, const Joints& start,
                                             const Joints& via, const Joints& goal, std::string& why) const {
    const auto p1 = ToPath(first);
    const auto p2 = ToPath(second);
    if (!p1 || !p2) {
      why = "via trajectory missing arm joints";
      return std::nullopt;
    }
    if (first.joint_names.size() != kArm.size() || first.joint_names != second.joint_names) {
      why = "via trajectory joint names mismatch";
      return std::nullopt;
    }
    const auto valid_traj = [&](const Trajectory& t, const char* label) {
      const size_t n = t.joint_names.size();
      if (t.points.empty()) {
        why = std::string(label) + " trajectory is empty";
        return false;
      }
      const bool has_v = !t.points.front().velocities.empty();
      const bool has_a = !t.points.front().accelerations.empty();
      const bool has_e = !t.points.front().effort.empty();
      int64_t prev_ns = -1;
      const auto all_finite = [](const std::vector<double>& v) {
        return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
      };
      for (const auto& pt : t.points) {
        const int64_t ns = rclcpp::Duration(pt.time_from_start).nanoseconds();
        if (ns < 0 || ns <= prev_ns) {
          why = std::string(label) + " trajectory has non-monotonic timestamps";
          return false;
        }
        prev_ns = ns;
        if (pt.positions.size() != n ||
            (has_v ? pt.velocities.size() != n : !pt.velocities.empty()) ||
            (has_a ? pt.accelerations.size() != n : !pt.accelerations.empty()) ||
            (has_e ? pt.effort.size() != n : !pt.effort.empty()) ||
            !all_finite(pt.positions) || !all_finite(pt.velocities) || !all_finite(pt.accelerations) ||
            !all_finite(pt.effort)) {
          why = std::string(label) + " trajectory has invalid point fields";
          return false;
        }
      }
      return true;
    };
    if (!valid_traj(first, "first") || !valid_traj(second, "second")) return std::nullopt;
    if (first.points.front().velocities.empty() != second.points.front().velocities.empty() ||
        first.points.front().accelerations.empty() != second.points.front().accelerations.empty() ||
        first.points.front().effort.empty() != second.points.front().effort.empty()) {
      why = "via trajectory field mismatch";
      return std::nullopt;
    }
    if (MaxDiff(p1->front(), start) > kViaJoinTolerance || MaxDiff(p1->back(), via) > kViaJoinTolerance) {
      why = "via first segment endpoint mismatch";
      return std::nullopt;
    }
    if (MaxDiff(p2->front(), via) > kViaJoinTolerance || MaxDiff(p2->back(), goal) > kViaJoinTolerance) {
      why = "via second segment endpoint mismatch";
      return std::nullopt;
    }
    if (MaxDiff(p1->back(), p2->front()) > kViaJoinTolerance) {
      why = "via join discontinuity";
      return std::nullopt;
    }
    Trajectory a = first;
    Trajectory b = second;
    if (why = ZeroTerminalVelocity(a); !why.empty()) return std::nullopt;
    if (why = ZeroTerminalVelocity(b); !why.empty()) return std::nullopt;
    for (double v : b.points.front().velocities) {
      if (std::abs(v) > terminal_velocity_tolerance_) {
        why = "via second segment starts moving";
        return std::nullopt;
      }
    }
    const rclcpp::Duration offset = rclcpp::Duration(a.points.back().time_from_start);
    const size_t start_idx = rclcpp::Duration(b.points.front().time_from_start).nanoseconds() == 0 ? 1 : 0;
    if (start_idx >= b.points.size()) {
      why = "via second segment has no advancing points";
      return std::nullopt;
    }
    Trajectory out = std::move(a);
    for (size_t i = start_idx; i < b.points.size(); ++i) {
      auto pt = b.points[i];
      if (i == 0) {
        std::fill(pt.velocities.begin(), pt.velocities.end(), 0.0);
        std::fill(pt.accelerations.begin(), pt.accelerations.end(), 0.0);
      }
      pt.time_from_start = offset + rclcpp::Duration(pt.time_from_start);
      out.points.push_back(std::move(pt));
    }
    if (!valid_traj(out, "joined")) return std::nullopt;
    if (why = ZeroTerminalVelocity(out); !why.empty()) return std::nullopt;
    return out;
  }

  std::optional<Trajectory> PlanVia(const Joints& start, const Joints& goal,
                                    const std::vector<std::pair<std::string, Joints>>& waypoints,
                                    const std::vector<CollisionObject>& world,
                                    const std::function<std::string(const Trajectory&)>& check,
                                    const Abort& abort, const std::string& what, std::string& chosen,
                                    std::string& why, double vel_scale = -1.0, double acc_scale = -1.0) {
    if (waypoints.empty()) {
      why = "no valid via waypoints";
      return std::nullopt;
    }
    std::string summary;
    const size_t limit = std::min(waypoints.size(), kMaxViaAttempts);
    for (size_t i = 0; i < limit; ++i) {
      if (why = abort(); !why.empty()) return std::nullopt;
      const auto& [label, via] = waypoints[i];
      if (MaxDiff(via, start) < 1e-4 || MaxDiff(via, goal) < 1e-4) {
        summary += (summary.empty() ? "" : "; ") + label + ": waypoint too close to endpoint";
        continue;
      }
      std::string reason;
      auto first = Plan(start, via, world, abort, reason, -1.0, vel_scale, acc_scale);
      if (!first) {
        if (why = abort(); !why.empty()) return std::nullopt;
        summary += (summary.empty() ? "" : "; ") + label + " first leg: " + reason;
        continue;
      }
      if (reason = check(*first); !reason.empty()) {
        summary += (summary.empty() ? "" : "; ") + label + " first leg sweep: " + reason;
        continue;
      }
      if (why = abort(); !why.empty()) return std::nullopt;
      auto second = Plan(via, goal, world, abort, reason, -1.0, vel_scale, acc_scale);
      if (!second) {
        if (why = abort(); !why.empty()) return std::nullopt;
        summary += (summary.empty() ? "" : "; ") + label + " second leg: " + reason;
        continue;
      }
      auto joined = JoinTrajectories(*first, *second, start, via, goal, reason);
      if (!joined) {
        summary += (summary.empty() ? "" : "; ") + label + " join: " + reason;
        continue;
      }
      if (reason = check(*joined); !reason.empty()) {
        summary += (summary.empty() ? "" : "; ") + label + " sweep: " + reason;
        continue;
      }
      chosen = label;
      why = summary;
      RCLCPP_INFO(get_logger(), "grasp: %s via fallback '%s' succeeded (%zu points)%s%s", what.c_str(),
                  label.c_str(), joined->points.size(), summary.empty() ? "" : "; prior rejected: ",
                  summary.c_str());
      return joined;
    }
    why = summary;
    return std::nullopt;
  }

  std::vector<std::pair<Aim, Joints>> Avoid(const Point& p, const Aim& origin, const Aim& aim, const Point& bias,
                                            double pitch_bias, const Grip& grip, const std::vector<Solid>& target,
                                            double finger, std::string& why) const {
    std::vector<std::pair<double, Aim>> options;
    for (double dd = -align_max_shift_; dd <= align_max_shift_ + 1e-9; dd += kShiftStep) {
      for (double dr = -align_max_shift_; dr <= align_max_shift_ + 1e-9; dr += kShiftStep) {
        for (double dp : {0.0, -align_max_pitch_shift_, align_max_pitch_shift_}) {
          const Aim o{origin.pitch + dp, origin.depth + dd, origin.rise + dr};
          if (o.depth < ShallowestDepth() - 1e-9 || o.depth > DeepestDepth() + 1e-9) continue;
          const double cost =
              std::abs(o.depth - aim.depth) + std::abs(o.rise - aim.rise) + 0.1 * std::abs(o.pitch - aim.pitch);
          options.push_back({cost, o});
        }
      }
    }
    std::stable_sort(options.begin(), options.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    Joints goal;
    const auto current = Rejects(p, aim, bias, pitch_bias, grip, target, finger, goal);
    why = current.empty() ? "" : "current aim: " + current;
    std::vector<std::pair<Aim, Joints>> out;
    for (const auto& [cost, o] : options) {
      if (Rejects(p, o, bias, pitch_bias, grip, target, finger, goal).empty()) out.push_back({o, goal});
      if (out.size() == kAlignAlternatives) break;
    }
    if (out.empty()) {
      why += Format("; none of %zu shifts within %.0f mm depth/height and %.2f rad pitch is clear in reach, command "
                    "and midway",
                    options.size(), align_max_shift_ * 1e3, align_max_pitch_shift_);
    }
    return out;
  }

  std::optional<Joints> Align(const Point& p, Aim& aim, const std::vector<CollisionObject>& scene,
                              const std::vector<Solid>& target, const std::vector<Solid>& world, const Grip& grip,
                              double finger, const Abort& abort, Point& bias, double& pitch_bias, std::string& why) {
    const Aim origin = aim;
    double best = kInf;
    int non_improving = 0;
    for (int i = 0;; ++i) {
      const auto q = NextArm();
      if (!q) {
        why = "no fresh arm joint states";
        return std::nullopt;
      }
      const Miss m = Measure(*q, Want(p, aim), aim.pitch);
      RCLCPP_INFO(get_logger(), "grasp: align %d %s", i, Describe(m).c_str());
      if (Excess(m) <= 1.0) {
        if (why = YawFits(grip, *q, finger); !why.empty()) return std::nullopt;
        return q;
      }
      if (i >= align_iterations_) {
        why = "still off after " + std::to_string(i) + " corrections, " + Describe(m);
        return std::nullopt;
      }
      const double excess = Excess(m);
      const double target_excess = best > 1.25 ? 0.9 * best : best - 0.05;
      const bool improved = excess <= target_excess;
      if (improved) {
        best = excess;
        non_improving = 0;
      } else if (++non_improving > 1) {
        why = "correction made no progress, " + Describe(m);
        return std::nullopt;
      }
      const double gain = improved ? 1.0 : 0.5;
      bias = Add(bias, {gain * m.offset.x, gain * m.offset.y, gain * m.offset.z});
      pitch_bias += gain * m.pitch;
      const double size = std::sqrt(bias.x * bias.x + bias.y * bias.y + bias.z * bias.z);
      if (size > align_max_correction_ || std::abs(pitch_bias) > align_max_pitch_correction_) {
        why = "needs a correction of " + Correction(p, bias, pitch_bias) + ", beyond the bound";
        return std::nullopt;
      }
      std::string reason;
      const auto options = Avoid(p, origin, aim, bias, pitch_bias, grip, target, finger, reason);
      RCLCPP_INFO(get_logger(), "grasp: align %d correction %s, %zu clear aims%s%s", i,
                  Correction(p, bias, pitch_bias).c_str(), options.size(),
                  reason.empty() ? "" : ", ", reason.c_str());
      if (options.empty()) {
        why = "corrected command rejected (" + Correction(p, bias, pitch_bias) + "), " + reason;
        return std::nullopt;
      }
      std::optional<Trajectory> moved_traj;
      Aim moved_aim{};
      Joints moved_goal{};
      for (const auto& [o, goal] : options) {
        auto local = PlanLocalApproach(*q, goal, scene, target, world, finger, "correction", abort, reason);
        if (local) {
          moved_traj = std::move(local);
          moved_aim = o;
          moved_goal = goal;
          break;
        }
        RCLCPP_INFO(get_logger(), "grasp: align aim depth %.1f mm rise %.1f mm pitch %.3f rejected: %s",
                    o.depth * 1e3, o.rise * 1e3, o.pitch, reason.c_str());
        if (why = abort(); !why.empty()) return std::nullopt;
      }
      if (!moved_traj) {
        why = "no corrected command planned and swept, last: " + reason;
        return std::nullopt;
      }
      const auto now = NextArm();
      if (!now || MaxDiff(*now, *q) > align_drift_) {
        why = "arm moved while planning the correction";
        return std::nullopt;
      }
      if (moved_aim.depth != aim.depth || moved_aim.rise != aim.rise || moved_aim.pitch != aim.pitch) {
        RCLCPP_INFO(get_logger(), "grasp: align shifts the aim to depth %.1f mm rise %.1f mm pitch %.3f",
                    moved_aim.depth * 1e3, moved_aim.rise * 1e3, moved_aim.pitch);
        best = kInf;
        non_improving = 0;
      }
      aim = moved_aim;
      if (!ExecuteLocalApproach(*moved_traj, moved_goal, "align", abort, why)) return std::nullopt;
    }
  }

  bool Refine(const std::string& id, std::vector<Box>& parts, const Abort& abort, std::string& why) {
    if (!observe_->wait_for_service(2s)) {
      why = "view service unavailable: " + observe_name_;
      return false;
    }
    Observe::Request model;
    double volume = 0.0, cx = 0.0, cy = 0.0, bottom = kInf, seed_yaw = 0.0;
    for (const auto& b : parts) {
      const double v = b.round ? std::numbers::pi * b.sx * b.sx / 4.0 * b.sz : b.sx * b.sy * b.sz;
      volume += v;
      cx += v * b.pose.position.x;
      cy += v * b.pose.position.y;
      if (const double low = Lowest(ToSolid(b)); low < bottom) {
        bottom = low;
        seed_yaw = Yaw(b.pose.orientation);
      }
    }
    if (!(volume > 0.0) || !std::isfinite(bottom)) {
      why = "target parts have no volume";
      return false;
    }
    model.seed.header.frame_id = base_frame_;
    model.seed.header.stamp = now();
    model.seed.pose = MakePose({cx / volume, cy / volume, bottom}, seed_yaw);
    for (const auto& b : parts) {
      geometry_msgs::msg::Vector3 s;
      s.x = b.sx;
      s.y = b.round ? b.sx : b.sy;
      s.z = b.sz;
      model.sizes.push_back(s);
      model.heights.push_back(parts.size() == 1 && b.round ? 0.5 * b.sz : b.pose.position.z - bottom);
    }
    model.round_object = std::all_of(parts.begin(), parts.end(), [](const Box& b) { return b.round; });

    const auto scene = Scene(id, why);
    if (!scene) return false;
    auto view_scene = *scene;
    std::vector<Solid> padded;
    const auto add_target = [&](const Box& b, const std::string& name) {
      view_scene.push_back(MakeObject(b, base_frame_, name));
      padded.push_back(ToSolid(b));
    };
    const bool single_round = parts.size() == 1 && parts[0].round;
    if (single_round) {
      Box up = parts[0];
      up.pose = MakePose({cx / volume, cy / volume, bottom + 0.5 * up.sz}, 0.0);
      up.sx += 2.0 * survey_uncertainty_;
      up.sy = up.sx;
      up.sz += 2.0 * survey_uncertainty_;
      add_target(up, id + "#0");
      if (parts[0].sz > parts[0].sx) {
        Box lying = parts[0];
        const double h = parts[0].sx + survey_uncertainty_;
        lying.pose = MakePose({cx / volume, cy / volume, bottom + 0.5 * h}, 0.0);
        lying.sx = lying.sy = parts[0].sz + 2.0 * survey_uncertainty_;
        lying.sz = h;
        add_target(lying, id + "#0_lying");
      }
    } else {
      for (size_t i = 0; i < parts.size(); ++i) {
        Box b = parts[i];
        const double pad =
            survey_uncertainty_ + (b.round ? 0.0 : 0.5 * std::hypot(b.sx, b.sy) * survey_yaw_uncertainty_);
        b.sx += 2.0 * pad;
        b.sy += 2.0 * pad;
        b.sz += 2.0 * survey_uncertainty_;
        view_scene.push_back(MakeObject(b, base_frame_, id + "#" + std::to_string(i)));
        padded.push_back(ToSolid(b));
      }
    }

    std::string unused;
    const auto first_grip = ChooseGrip(parts, unused);
    const double want_open =
        first_grip ? std::min(gripper_open_, first_grip->open_width / 2.0 - pad_offset_ + open_margin_) : gripper_open_;
    const auto here = NextArm();
    const auto fingers = NextFinger();
    if (!here || !fingers) {
      why = "no fresh joint states before the views";
      return false;
    }
    double finger = *fingers;
    if (finger < want_open - hold_tolerance_) {
      if (!Clear(*here, want_open, padded)) {
        why = "opening the fingers here would come too close to the floor or the uncertain target";
        return false;
      }
      const auto opened = MoveGripper(want_open, abort, why);
      if (!opened) return false;
      finger = *opened;
    }
    finger = std::max(finger, want_open);

    std::vector<Solid> world;
    for (const auto& o : *scene) {
      if (o.id == "floor") continue;
      for (auto& s : ToSolids(o)) world.push_back(s);
    }
    auto fcl_objects = *scene;
    if (!AppendSolidObjects(padded, "survey_target_", fcl_objects, "view motion", why)) return false;

    const auto checked = [&, finger](const Trajectory& t, bool self, std::string& reason) -> bool {
      if (reason = Swept(t, padded, finger, true, "view motion"); !reason.empty()) return false;
      const auto path = ToPath(t);
      if (!path || path->empty()) {
        reason = "view motion without the arm joints";
        return false;
      }
      const auto dense = Densify(*path, sweep_step_);
      for (size_t i = 0; i < dense.size(); ++i) {
        if (const Margin m = Clearance(dense[i], finger, world, false); m.gap < 0.0) {
          reason = Format("view motion world step %zu/%zu: ", i, dense.size()) + Text(m);
          return false;
        }
        if (!self) continue;
        if (const Margin m = SelfClearance(dense[i], finger); m.gap < 0.0) {
          reason = Format("view motion self step %zu/%zu: ", i, dense.size()) + Text(m);
          return false;
        }
      }
      return CheckLocalScene(*path, fcl_objects, finger, "view motion", abort, reason);
    };

    auto world_with_padded = world;
    world_with_padded.insert(world_with_padded.end(), padded.begin(), padded.end());
    const auto local_view = [&](const Joints& from, const Joints& goal, double vel_scale, double acc_scale,
                                std::string& reason) -> std::optional<Trajectory> {
      std::string summary;
      const auto note = [&summary](const std::string& label, const std::string& r) {
        summary += (summary.empty() ? "" : "; ") + label + ": " + r;
      };
      if (auto direct = BuildJointTrajectory(from, goal, reason, vel_scale, acc_scale)) {
        if (checked(*direct, true, reason)) return direct;
        note("direct", reason);
      } else {
        note("direct", reason);
      }
      const Tool t0 = arm_.Forward(from);
      const Tool t1 = arm_.Forward(goal);
      for (double lift : {0.06, 0.12}) {
        if (reason = abort(); !reason.empty()) return std::nullopt;
        const std::string label = Format("via +%.0f mm", lift * 1e3);
        const Point mid{0.5 * (t0.position.x + t1.position.x), 0.5 * (t0.position.y + t1.position.y),
                        std::max(t0.position.z, t1.position.z) + lift};
        const auto via = arm_.Solve(mid, 0.5 * (t0.pitch + t1.pitch));
        if (!via) {
          note(label, "outside the joint limits");
          continue;
        }
        if (MaxDiff(*via, from) < 1e-3 || MaxDiff(*via, goal) < 1e-3) {
          note(label, "waypoint at an endpoint");
          continue;
        }
        const auto first = BuildJointTrajectory(from, *via, reason, vel_scale, acc_scale);
        std::optional<Trajectory> second;
        if (first) second = BuildJointTrajectory(*via, goal, reason, vel_scale, acc_scale);
        if (!second) {
          note(label, reason);
          continue;
        }
        auto joined = JoinTrajectories(*first, *second, from, *via, goal, reason);
        if (!joined) {
          note(label, reason);
          continue;
        }
        if (checked(*joined, true, reason)) {
          RCLCPP_INFO(get_logger(), "grasp: view motion local %s accepted after: %s", label.c_str(), summary.c_str());
          return joined;
        }
        note(label, reason);
      }
      reason = summary;
      return std::nullopt;
    };

    const auto plan_view = [&](const Joints& from, const Joints& goal, double vel_scale, double acc_scale,
                               std::string& reason) -> std::optional<Trajectory> {
      std::optional<Trajectory> traj = Plan(from, goal, view_scene, abort, reason, -1.0, vel_scale, acc_scale);
      if (traj && !checked(*traj, false, reason)) traj.reset();
      if (!traj) {
        if (const std::string stop = abort(); !stop.empty()) {
          reason = stop;
          return std::nullopt;
        }
        const std::string planner_why = reason;
        traj = local_view(from, goal, vel_scale, acc_scale, reason);
        if (!traj) {
          reason = "cuMotion: " + planner_why + "; local: " + reason;
          return std::nullopt;
        }
        RCLCPP_INFO(get_logger(), "grasp: view motion uses the locally checked joint path (cuMotion: %s)",
                    planner_why.c_str());
      }
      return traj;
    };

    const std::function<bool(const Joints&, std::string&)> move = [&, finger](const Joints& goal,
                                                                            std::string& reason) -> bool {
      if (reason = abort(); !reason.empty()) return false;
      const auto from = NextArm();
      if (!from) {
        reason = "no fresh arm joint states";
        return false;
      }
      if (const Margin m = Clearance(goal, finger, padded); m.gap < 0.0) {
        reason = "view pose " + Text(m);
        return false;
      }
      if (const Margin m = Clearance(goal, finger, world, false); m.gap < 0.0) {
        reason = "view pose world " + Text(m);
        return false;
      }
      bool use_transit = false;
      if (!PrepareTransit(fcl_objects, world_with_padded, finger, false, "view", use_transit, reason)) return false;
      const double vel = use_transit ? transit_velocity_scale_ : velocity_scale_;
      const double acc = use_transit ? transit_acceleration_scale_ : acceleration_scale_;
      auto traj = plan_view(*from, goal, vel, acc, reason);
      if (!traj) return false;
      const auto again = NextArm();
      if (!again || MaxDiff(*again, *from) > align_drift_) {
        reason = "arm moved while planning the view";
        return false;
      }
      if (use_transit) {
        bool fallback_slow = false;
        if (ExecuteTransit(*traj, goal, fcl_objects, world_with_padded, finger, false, "view", abort, fallback_slow,
                           reason)) {
          return true;
        }
        if (!fallback_slow) return false;
        const auto slow_from = NextArm();
        if (!slow_from) {
          reason = "no fresh arm joint states";
          return false;
        }
        traj = plan_view(*slow_from, goal, velocity_scale_, acceleration_scale_, reason);
        if (!traj) return false;
      }
      return Execute(*traj, goal, abort, reason);
    };

    const auto initial = NextArm();
    if (!initial) {
      why = "no fresh arm joint states before the views";
      return false;
    }
    geometry_msgs::msg::PoseStamped fused;
    why.clear();
    if (!astra::Survey(*this, *tf_, observe_, arm_, *initial, model, move, abort, fused, why)) {
      if (why.empty()) why = "views did not produce a pose";
      return false;
    }
    if (why = abort(); !why.empty()) return false;
    const auto measured =
        ToBase(fused.pose, fused.header.frame_id.empty() ? base_frame_ : fused.header.frame_id, why);
    if (!measured) return false;
    if (!std::isfinite(measured->position.x) || !std::isfinite(measured->position.y) ||
        !std::isfinite(measured->position.z) || !std::isfinite(measured->orientation.x) ||
        !std::isfinite(measured->orientation.y) || !std::isfinite(measured->orientation.z) ||
        !std::isfinite(measured->orientation.w)) {
      why = "views returned a non-finite pose";
      return false;
    }

    tf2::Quaternion q_meas;
    tf2::fromMsg(measured->orientation, q_meas);
    if (q_meas.length2() <= 1e-12) {
      why = "views returned a zero quaternion";
      return false;
    }
    q_meas.normalize();
    const tf2::Transform measured_tf(
        q_meas, tf2::Vector3(measured->position.x, measured->position.y, measured->position.z));
    const tf2::Vector3 measured_axis = measured_tf.getBasis().getColumn(2);
    const bool tilted_round = single_round && measured_axis.z() <= 0.99;

    double yaw = seed_yaw;
    tf2::Quaternion q_seed, q_fused;
    q_seed.setRPY(0.0, 0.0, seed_yaw);
    tf2::Transform seed_tf(q_seed, Vec({model.seed.pose.position.x, model.seed.pose.position.y, bottom}));
    tf2::Transform fused_tf;
    if (tilted_round) {
      seed_tf = ToTf(parts[0].pose) *
                tf2::Transform(tf2::Quaternion::getIdentity(), tf2::Vector3(0.0, 0.0, -0.5 * parts[0].sz));
      fused_tf = measured_tf;
      yaw = std::atan2(measured_axis.y(), measured_axis.x());
    } else {
      if (!model.round_object) {
        const bool square = std::all_of(parts.begin(), parts.end(), [this](const Box& b) {
          return b.round || std::abs(b.sx - b.sy) <= square_tolerance_;
        });
        yaw = seed_yaw +
              std::remainder(Yaw(measured->orientation) - seed_yaw, square ? std::numbers::pi / 2.0 : std::numbers::pi);
      }
      q_fused.setRPY(0.0, 0.0, yaw);
      fused_tf = tf2::Transform(q_fused, measured_tf.getOrigin());
    }
    const tf2::Transform delta = fused_tf * seed_tf.inverse();
    double shift = (fused_tf.getOrigin() - seed_tf.getOrigin()).length();
    if (tilted_round) {
      const tf2::Vector3 seed_center = ToTf(parts[0].pose).getOrigin();
      Box moved = parts[0];
      tf2::toMsg(delta * ToTf(parts[0].pose), moved.pose);
      shift = std::hypot(std::hypot(moved.pose.position.x - seed_center.x(), moved.pose.position.y - seed_center.y()),
                         Lowest(ToSolid(moved)) - bottom);
    }
    if (!std::isfinite(shift) || !std::isfinite(yaw) || shift > survey_max_shift_) {
      why = "views moved the object " + Mm(shift) + ", beyond survey_max_shift " + Mm(survey_max_shift_);
      return false;
    }
    for (auto& b : parts) tf2::toMsg(delta * ToTf(b.pose), b.pose);
    RCLCPP_INFO(get_logger(), "grasp: views moved %s by %s and %.1f deg", id.c_str(), Mm(shift).c_str(),
                (yaw - seed_yaw) * 180.0 / std::numbers::pi);
    return true;
  }

  bool PlanPregraspFeedforward(const Joints& pre_goal, const Joints& pre_actual, const Point& chosen_point,
                               const Aim& aim, const Grip& grip, const std::vector<CollisionObject>& scene,
                               const std::vector<Solid>& target, const std::vector<Solid>& world, double finger,
                               const Abort& abort, Joints& goal, Trajectory& approach_traj, Point& ff_bias,
                               double& ff_pitch, std::string& why) {
    const Tool pre_nom = arm_.Forward(pre_goal);
    const Miss sag = Measure(pre_actual, pre_nom.position, pre_nom.pitch);
    const bool tiny = Excess(sag) <= 1.0;
    RCLCPP_INFO(get_logger(), "grasp: pregrasp measured sag %s (%s)%s", Describe(sag).c_str(),
                Correction(chosen_point, sag.offset, sag.pitch).c_str(), tiny ? ", within tolerance" : "");

    Miss est = sag;
    const double est_len = est.Length();
    if (est_len > align_max_correction_ && est_len > 1e-12) {
      const double s = align_max_correction_ / est_len;
      est.offset.x *= s;
      est.offset.y *= s;
      est.offset.z *= s;
    }
    est.pitch = std::clamp(est.pitch, -align_max_pitch_correction_, align_max_pitch_correction_);

    const Point want = Want(chosen_point, aim);
    const std::vector<double> scales = tiny ? std::vector<double>{0.0, 1.0} : std::vector<double>{1.0, 0.5, 0.0};
    for (double scale : scales) {
      const Point cand_bias{scale * est.offset.x, scale * est.offset.y, scale * est.offset.z};
      const double cand_pitch = scale * est.pitch;
      const auto reject = [&](const std::string& reason) {
        why = Format("scale %.1f (%s): %s", scale, Correction(chosen_point, cand_bias, cand_pitch).c_str(),
                     reason.c_str());
        RCLCPP_INFO(get_logger(), "grasp: pregrasp feedforward rejected %s", why.c_str());
      };
      const auto q_cmd = Command(want, aim.pitch, cand_bias, cand_pitch);
      if (!q_cmd) {
        reject("commanded pose outside joint or pitch limits");
        continue;
      }
      if (const Margin m = Clearance(*q_cmd, finger, target); m.gap < 0.0) {
        reject("commanded " + Text(m));
        continue;
      }
      if (const auto y = YawFits(grip, *q_cmd, finger); !y.empty()) {
        reject("commanded " + y);
        continue;
      }
      const Point pred_pos{want.x + cand_bias.x - sag.offset.x, want.y + cand_bias.y - sag.offset.y,
                           want.z + cand_bias.z - sag.offset.z};
      const double pred_pitch = aim.pitch + cand_pitch - sag.pitch;
      const auto q_pred = arm_.Solve(pred_pos, pred_pitch);
      if (!q_pred) {
        reject("predicted physical pose outside joint limits");
        continue;
      }
      const Margin pred_margin = Clearance(*q_pred, finger, target);
      if (pred_margin.gap < 0.0) {
        reject("predicted physical " + Text(pred_margin));
        continue;
      }
      if (const auto y = YawFits(grip, *q_pred, finger); !y.empty()) {
        reject("predicted physical " + y);
        continue;
      }
      if (const Margin mid = Robust(*q_cmd, *q_pred, finger, target); mid.gap < 0.0) {
        reject("commanded-to-predicted " + Text(mid));
        continue;
      }
      std::string plan_why;
      auto traj = PlanLocalApproach(pre_actual, *q_cmd, scene, target, world, finger, "approach", abort, plan_why);
      if (!traj) {
        if (const std::string abort_why = abort(); !abort_why.empty()) {
          why = abort_why;
          return false;
        }
        reject("approach " + plan_why);
        continue;
      }
      goal = *q_cmd;
      approach_traj = std::move(*traj);
      ff_bias = cand_bias;
      ff_pitch = cand_pitch;
      RCLCPP_INFO(get_logger(), "grasp: selected pregrasp feedforward scale %.1f (%s), predicted clearance %s", scale,
                  Correction(chosen_point, ff_bias, ff_pitch).c_str(), Text(pred_margin).c_str());
      return true;
    }
    return false;
  }

  struct BusyGuard {
    GraspServer* self = nullptr;
    bool active = true;
    void Release() {
      if (!active || !self) return;
      {
        std::lock_guard lock(self->mutex_);
        self->anchor_.reset();
      }
      self->busy_ = false;
      active = false;
    }
    ~BusyGuard() { Release(); }
  };

  bool PredictArm(double lead, JointPrediction& pred, std::string& why) {
    Joints q{};
    Joints v{};
    Clock::time_point stamp{};
    double msg_age = 0.0;
    bool vel_valid = false;
    {
      std::lock_guard lock(mutex_);
      if (arm_stamp_ == Clock::time_point{}) {
        why = "no arm joint states";
        return false;
      }
      q = arm_q_;
      v = arm_v_;
      stamp = arm_stamp_;
      msg_age = arm_msg_age_;
      vel_valid = arm_vel_valid_;
    }
    if (!vel_valid) {
      why = "arm joint velocity missing or invalid";
      return false;
    }
    const double wall_age = std::chrono::duration<double>(Clock::now() - stamp).count();
    const auto res = PredictJointsBounded(q, v, joint_lower_, joint_upper_, wall_age + msg_age, lead,
                                          transit_prediction_max_age_, transit_prediction_horizon_,
                                          kJointVelLimit * 1.25, why);
    if (!res) return false;
    pred = *res;
    return true;
  }

  bool CheckPredictedSegment(const std::vector<Joints>& seg, double finger, const std::vector<Solid>& world,
                             bool check_self, bool check_fcl, const std::string& what, std::string& why) {
    if (seg.empty()) {
      why = what + ": empty predicted segment";
      return false;
    }
    const auto dense = Densify(seg, std::min(sweep_step_, kLocalSceneJointStep));
    for (const auto& q : dense) {
      for (int j = 0; j < 4; ++j) {
        if (q[j] < joint_lower_[j] || q[j] > joint_upper_[j]) {
          why = what + ": predicted joint outside bounds";
          return false;
        }
      }
      if (const Margin m = Clearance(q, finger, world, true); m.gap < 0.0) {
        why = what + ": " + Text(m);
        return false;
      }
      if (check_self) {
        if (const Margin m = SelfClearance(q, finger); m.gap < 0.0) {
          why = what + ": " + Text(m);
          return false;
        }
      }
      if (check_fcl && !local_scene_.Clear(q, why)) {
        why = what + ": " + why;
        return false;
      }
    }
    return true;
  }

  bool PrepareTransit(const std::vector<CollisionObject>& scene, const std::vector<Solid>& world, double finger,
                      bool check_self, const std::string& what, bool& use_transit, std::string& why) {
    use_transit = false;
    JointPrediction pred;
    std::string pred_why;
    if (!PredictArm(start_delay_, pred, pred_why)) {
      RCLCPP_INFO(get_logger(), "grasp: %s transit prediction unavailable (%s), falling back to %.2f/%.2f",
                  what.c_str(), pred_why.c_str(), velocity_scale_, acceleration_scale_);
      return true;
    }
    if (!local_scene_.Prepare(scene, finger, why)) return false;
    if (!CheckPredictedSegment({pred.measured, pred.predicted}, finger, world, check_self, true,
                               what + " transit precheck", why)) {
      return false;
    }
    use_transit = true;
    return true;
  }

  bool ExecuteTransitCore(const Trajectory& traj, const std::vector<CollisionObject>& scene,
                          const std::vector<Solid>& world, double finger, bool check_self, const std::string& what,
                          const Abort& abort, bool& fallback_slow, std::string& why) {
    fallback_slow = false;
    const auto path = ToPath(traj);
    if (!path || path->empty()) {
      why = what + ": trajectory without the arm joints";
      return false;
    }
    std::vector<double> times;
    times.reserve(traj.points.size());
    for (const auto& pt : traj.points) times.push_back(rclcpp::Duration(pt.time_from_start).seconds());

    JointPrediction pre_pred;
    if (!PredictArm(start_delay_, pre_pred, why)) {
      fallback_slow = abort().empty();
      return false;
    }
    if (!local_scene_.Prepare(scene, finger, why)) return false;
    const auto pre_seg = PredictedSegmentPath(pre_pred.measured, pre_pred.predicted, *path, times, pre_pred.dt);
    if (!CheckPredictedSegment(pre_seg, finger, world, check_self, true, what + " pre-dispatch", why)) {
      return false;
    }
    if (MaxDiff(pre_pred.predicted, path->front()) > settle_tolerance_) {
      why = what + ": predicted arm start diverges from trajectory";
      return false;
    }

    const Abort exec_abort = [&]() -> std::string {
      if (const std::string base_reason = abort(); !base_reason.empty()) return base_reason;
      JointPrediction pred;
      std::string reason;
      if (!PredictArm(transit_prediction_lead_, pred, reason)) {
        return what + " stopped: " + reason;
      }
      const auto seg = PredictedSegmentPath(pred.measured, pred.predicted, *path, times, pred.dt);
      if (!CheckPredictedSegment(seg, finger, world, check_self, true, what + " prediction", reason)) {
        return reason;
      }
      return "";
    };

    return Dispatch(traj, exec_abort, why);
  }

  bool ExecuteTransit(const Trajectory& traj, const Joints& goal, const std::vector<CollisionObject>& scene,
                      const std::vector<Solid>& world, double finger, bool check_self, const std::string& what,
                      const Abort& abort, bool& fallback_slow, std::string& why) {
    return ExecuteTransitCore(traj, scene, world, finger, check_self, what, abort, fallback_slow, why) &&
           Settle(goal, abort, why);
  }

  std::optional<Joints> ExecuteTransitToRest(const Trajectory& traj, const Joints& command,
                                             const std::vector<CollisionObject>& scene, const std::vector<Solid>& world,
                                             double finger, bool check_self, const std::string& what,
                                             const Abort& abort, bool& fallback_slow, std::string& why) {
    if (!ExecuteTransitCore(traj, scene, world, finger, check_self, what, abort, fallback_slow, why)) {
      return std::nullopt;
    }
    return Rest(command, what, abort, why);
  }

  std::optional<Trajectory> PlanChecked(
      const Joints& start, const Joints& goal, const std::vector<CollisionObject>& scene,
      const std::vector<Solid>& world, double finger, const Abort& abort, const std::string& what, std::string& why,
      const std::function<std::string(const Trajectory&)>& extra = nullptr, double vel_scale = -1.0,
      double acc_scale = -1.0) {
    auto traj = Plan(start, goal, scene, abort, why, -1.0, vel_scale, acc_scale);
    if (!traj) return std::nullopt;
    if (why = Swept(*traj, world, finger, true, what); !why.empty()) return std::nullopt;
    if (extra) {
      if (why = extra(*traj); !why.empty()) return std::nullopt;
    }
    const auto path = ToPath(*traj);
    if (!path || !CheckLocalScene(*path, scene, finger, what, abort, why)) return std::nullopt;
    return traj;
  }

  static void SlowSeparation(Trajectory& traj) {
    const double span = rclcpp::Duration(traj.points.back().time_from_start).seconds();
    if (span <= 0.0 || span >= kSeparationMinSpan) return;
    const double k = kSeparationMinSpan / span;
    for (auto& p : traj.points) {
      p.time_from_start = rclcpp::Duration::from_seconds(rclcpp::Duration(p.time_from_start).seconds() * k);
      for (auto& v : p.velocities) v /= k;
      for (auto& a : p.accelerations) a /= k * k;
    }
  }

  bool RetreatFromPreclose(const GraspHandle& handle, const std::string& id, const std::vector<Solid>& target,
                           std::string& why) {
    constexpr double kMinPhysicalGap = 0.0002;
    constexpr double kFingerTol = 0.001;

    std::string bound_source;
    {
      std::lock_guard lock(mutex_);
      if (held_) return false;
      bound_source = Source(id);
    }
    std::string observed;
    const Abort abort = [&] {
      if (const auto err = CheckMeasured(observed); !err.empty()) return err;
      return Check(handle, gripper_open_ - kFingerTol);
    };
    if (why = abort(); !why.empty()) return false;
    const auto initial = NextArm();
    if (!initial) return false;
    const auto q0 = Rest(*initial, "pre-close stop", abort, why);
    const auto f0 = NextFinger();
    if (!q0 || !f0 || std::abs(*f0 - gripper_open_) > kFingerTol) return false;
    auto full_scene = Scene("", why, &observed);
    if (!full_scene) return false;
    const bool replaced = !observed.empty() && observed == bound_source;
    std::vector<Solid> focus = replaced ? std::vector<Solid>{} : target;
    std::vector<Solid> others;
    const auto is_source = [&](const std::string& oid) {
      return MatchesSource(oid, bound_source);
    };
    for (const auto& o : *full_scene) {
      if (o.id == "floor") continue;
      auto& group = is_source(o.id) ? focus : others;
      for (auto& part : ToSolids(o)) group.push_back(std::move(part));
    }
    if (!replaced && !AppendSolidObjects(target, "unwind_target_", *full_scene, "grasp retreat", why)) return false;
    if (!local_scene_.Prepare(*full_scene, *f0, why) || !local_scene_.Clear(*q0, why)) return false;
    const auto fingers0 = Fingers(*q0, *f0);
    std::vector<double> gap0;
    bool near_pad = false;
    for (const auto& box : fingers0) {
      for (const auto& part : focus) {
        const double gap = Gap(box, part);
        if (gap < kMinPhysicalGap || (gap < contact_margin_ && box.id != "left pad" && box.id != "right pad")) {
          why = "cannot separate " + box.id + " from " + part.id;
          return false;
        }
        gap0.push_back(gap - contact_margin_);
        near_pad = near_pad || gap < contact_margin_;
      }
    }
    const auto check_step = [&](const Joints& q, double f, double mono_tol,
                                std::vector<double>& best) -> std::string {
      if (const Margin m = SelfClearance(q, f); m.gap < 0.0) return Text(m);
      if (const Margin m = Clearance(q, f, others, true); m.gap < 0.0) return Text(m);
      for (const auto& b : Body(q)) {
        const tf2::Vector3 c = Vec(b.center);
        for (const auto& s : focus) {
          if (const double g = Distance(s, c) - b.radius - contact_margin_; g < 0.0) {
            return Format("arm %+.2f mm to %s", g * 1e3, s.id.c_str());
          }
        }
      }
      const auto boxes = Fingers(q, f);
      for (size_t i = 0; i < boxes.size(); ++i) {
        for (size_t j = 0; j < focus.size(); ++j) {
          const size_t idx = i * focus.size() + j;
          const double phys = Gap(boxes[i], focus[j]);
          if (phys < kMinPhysicalGap) {
            return Format("%s physical gap %.2f mm to %s", boxes[i].id.c_str(), phys * 1e3, focus[j].id.c_str());
          }
          const double g = phys - contact_margin_;
          if (gap0[idx] >= 0.0) {
            if (g < 0.0) return Format("%s %+.2f mm to %s", boxes[i].id.c_str(), g * 1e3, focus[j].id.c_str());
          } else if (g < best[idx] - mono_tol) {
            return Format("%s shrinks to %+.2f mm from %+.2f mm (%s)", boxes[i].id.c_str(), g * 1e3, best[idx] * 1e3,
                          focus[j].id.c_str());
          } else {
            best[idx] = std::max(best[idx], g);
          }
        }
      }
      return "";
    };

    const auto full_clear = [&](const Joints& q, double f, std::string& reason) -> bool {
      for (const Margin& m : {SelfClearance(q, f), Clearance(q, f, others, true), Clearance(q, f, focus, false)}) {
        if (m.gap < 0.0) {
          reason = Text(m);
          return false;
        }
      }
      return local_scene_.Prepare(*full_scene, f, reason) && local_scene_.Clear(q, reason);
    };

    if (!near_pad) {
      if (why = abort(); !why.empty()) return false;
      return full_clear(*q0, *f0, why);
    }

    const auto sweep = [&](const std::vector<Joints>& qs) -> std::string {
      std::vector<double> best = gap0;
      for (const auto& q : qs) {
        if (const std::string err = check_step(q, *f0, kSeparationMonotoneTol, best); !err.empty()) return err;
      }
      std::string err;
      return full_clear(qs.back(), *f0, err) ? "" : err;
    };

    const Tool t0 = arm_.Forward(*q0);
    const double yaw = arm_.Azimuth(t0.position), ux = std::cos(yaw), uy = std::sin(yaw);
    struct Offset {
      double back, lat, up;
    };
    const Offset candidates[] = {{0.012, 0, 0.008}, {0.020, 0, 0}, {0, 0, 0.020},
                                 {0.012, 0.008, 0.008}, {0.012, -0.008, 0.008},
                                 {0, 0.010, 0.005}, {0, -0.010, 0.005}, {0.024, 0, 0.020}};
    std::optional<Trajectory> chosen;
    Joints goal{};
    for (const auto& c : candidates) {
      if (why = abort(); !why.empty()) return false;
      const Point goal_pt{t0.position.x - c.back * ux - c.lat * uy, t0.position.y - c.back * uy + c.lat * ux,
                          t0.position.z + c.up};
      const auto q = arm_.Solve(goal_pt, t0.pitch);
      if (!q) continue;
      std::vector<Joints> dense_ik;
      Trajectory traj;
      std::string reason;
      if (!BuildLocalIkTrajectory(*q0, *q, dense_ik, traj, reason)) continue;
      SlowSeparation(traj);
      const auto path = ToPath(traj);
      if (!path) continue;
      if (!ValidateLocalTrajectory(traj, *q0, *q, *f0, {}, others, "grasp retreat").empty()) continue;
      if (!sweep(dense_ik).empty() || !sweep(Densify(*path, 0.002)).empty()) continue;
      if (!CheckLocalScene(dense_ik, *full_scene, *f0, "grasp retreat", abort, reason) ||
          !CheckLocalScene(*path, *full_scene, *f0, "grasp retreat", abort, reason)) {
        continue;
      }
      chosen = std::move(traj);
      goal = *q;
      break;
    }
    if (!chosen) {
      why = "no collision-free separating pre-close retreat";
      return false;
    }

    std::vector<double> live_best = gap0;
    const Abort guard = [&]() -> std::string {
      if (auto s = abort(); !s.empty()) return s;
      Joints q{};
      double fq = 0.0;
      {
        std::lock_guard lock(mutex_);
        if (arm_stamp_ == Clock::time_point{} || finger_stamp_ == Clock::time_point{}) return "no joint states";
        q = arm_q_;
        fq = finger_;
      }
      if (std::abs(fq - *f0) > kFingerTol) return "finger width changed during retreat";
      return check_step(q, fq, kSeparationLiveSlack, live_best);
    };

    if (!ExecuteLocalApproach(*chosen, goal, "grasp retreat", guard, why)) return false;
    if (why = abort(); !why.empty()) return false;
    const auto q_now = NextArm();
    const auto f_now = NextFinger();
    if (!q_now || !f_now) {
      why = "no fresh joint states after retreat";
      return false;
    }
    if (std::abs(*f_now - *f0) > kFingerTol) {
      why = "finger width changed after retreat";
      return false;
    }
    if (!full_clear(*q_now, *f_now, why)) return false;
    RCLCPP_INFO(get_logger(), "grasp: pre-close retreat cleared %s", bound_source.c_str());
    return true;
  }

  std::string SeparateFromBinWall(const std::string& bin_id, const HeldObject& held, const BinRegion& bin,
                                  const std::vector<CollisionObject>& scene, const std::vector<Solid>& world,
                                  const std::vector<std::vector<Sphere>>& covers, double min_floor_z,
                                  const Abort& abort_hold, Joints& start, double& finger) {
    const auto fingers0 = Fingers(start, finger);
    std::set<size_t> touched;
    for (size_t w = 0; w < world.size(); ++w) {
      for (const auto& f : fingers0) {
        if (Gap(f, world[w]) - contact_margin_ < 0.0) touched.insert(w);
      }
    }
    if (touched.empty()) return "";
    if (touched.size() != 1) {
      std::string list;
      for (size_t w : touched) list += (list.empty() ? "" : ", ") + world[w].id;
      return "fingers start inside several obstacles: " + list;
    }
    const size_t wi = *touched.begin();
    const Solid& wall = world[wi];
    const size_t hash = wall.id.rfind('#');
    if (hash == std::string::npos) return wall.id + " is not a static bin wall";
    const std::string wall_box = wall.id.substr(0, hash);
    const auto ends_with = [&](const std::string& s) {
      return wall_box.size() >= s.size() && wall_box.compare(wall_box.size() - s.size(), s.size(), s) == 0;
    };
    if (!ends_with("/right") && !ends_with("/left")) return wall.id + " is not a bin side wall";
    if (!bin_id.empty() && wall_box.rfind(bin_id + "/", 0) != 0) return wall.id + " is not part of " + bin_id;
    if (wall.type != Primitive::BOX) return wall.id + " is not a box solid";
    if (std::count_if(world.begin(), world.end(), [&](const Solid& s) { return s.id == wall.id; }) != 1) {
      return wall.id + " is not a single solid";
    }

    const tf2::Matrix3x3& bb = bin.pose.getBasis();
    const tf2::Vector3 bin_x = bb.getColumn(0);
    const tf2::Vector3 bin_y = bb.getColumn(1);
    const tf2::Vector3 local = bin.pose.inverse() * wall.pose.getOrigin();
    const double half_len = Support(wall, bin_x);
    const double half_thick = Support(wall, bin_y);
    const double inner = std::abs(local.y()) - half_thick;
    if (half_thick > 0.03 || half_len < 2.0 * half_thick || std::abs(local.x()) > 0.06 || inner < 0.03 ||
        inner > 0.25) {
      return Format("%s does not sit as a side wall of the requested bin (along %+.1f mm, inner face %.1f mm, "
                    "half thickness %.1f mm, half length %.1f mm)",
                    wall.id.c_str(), local.x() * 1e3, inner * 1e3, half_thick * 1e3, half_len * 1e3);
    }
    tf2::Vector3 inward = bin_y * (local.y() > 0.0 ? -1.0 : 1.0);
    inward.setZ(0.0);
    if (inward.length() < 0.5) return "bin frame is not horizontal";
    inward.normalize();

    std::vector<double> gap0(fingers0.size());
    std::vector<bool> deficient(fingers0.size(), false);
    std::set<std::string> sides;
    double deepest = 0.0;
    std::string deficit_list;
    for (size_t i = 0; i < fingers0.size(); ++i) {
      gap0[i] = Gap(fingers0[i], wall) - contact_margin_;
      if (gap0[i] >= 0.0) continue;
      deficient[i] = true;
      deepest = std::min(deepest, gap0[i]);
      sides.insert(fingers0[i].id.rfind("left ", 0) == 0 ? "gripper_left_link" : "gripper_right_link");
      deficit_list += Format("%s%s %+.1f mm", deficit_list.empty() ? "" : ", ", fingers0[i].id.c_str(), gap0[i] * 1e3);
    }
    if (deepest < -kSeparationMaxDeficit) {
      return Format("finger deficit %.1f mm to %s deeper than the %.1f mm recovery bound", -deepest * 1e3,
                    wall.id.c_str(), kSeparationMaxDeficit * 1e3);
    }

    std::vector<Solid> others;
    for (size_t w = 0; w < world.size(); ++w) {
      if (w != wi) others.push_back(world[w]);
    }
    if (const Margin m = Clearance(start, finger, others, true); m.gap < 0.0) return "start also has " + Text(m);
    if (const Margin m = SelfClearance(start, finger); m.gap < 0.0) return "start also has self " + Text(m);
    const auto body_wall = [&](const Joints& q) {
      Margin m;
      const auto body = Body(q);
      for (size_t i = 0; i < body.size(); ++i) {
        const double g = Distance(wall, Vec(body[i].center)) - body[i].radius - contact_margin_;
        if (g < m.gap) m = {g, "arm sphere " + std::to_string(i) + " to " + wall.id};
      }
      return m;
    };
    if (const Margin m = body_wall(start); m.gap < 0.0) return "start also has " + Text(m);
    const tf2::Transform tool0 = ToolTf(start);
    if (HeldLowest(tool0, held.rel_solids) < min_floor_z) return "held object starts below the floor clearance";
    for (size_t w = 0; w < world.size(); ++w) {
      if (w == wi) continue;
      if (const double g = HeldSolidGap(tool0, held.rel_solids, covers, world[w]); g < held_margin_) {
        return Format("held object starts %.1f mm from ", g * 1e3) + world[w].id;
      }
    }
    const double held_gap0 = HeldSolidGap(tool0, held.rel_solids, covers, wall);
    const bool held_deficient = held_gap0 < held_margin_;

    std::string why;
    if (!local_scene_.Prepare(scene, finger, why)) return why;
    const auto contacts = local_scene_.Contacts(start, why);
    if (!contacts) return why;
    std::vector<std::pair<std::string, std::string>> allowed;
    for (const auto& [a, b] : *contacts) {
      const bool a_link = a == "gripper_left_link" || a == "gripper_right_link";
      const std::string& link = a_link ? a : b;
      const std::string& object = a_link ? b : a;
      if (object != wall.id || !sides.count(link)) {
        return "FCL start contact " + a + " / " + b + " is not a deficient finger against " + wall.id;
      }
      if (std::find(allowed.begin(), allowed.end(), std::make_pair(link, object)) == allowed.end()) {
        allowed.push_back({link, object});
      }
    }
    std::string allowed_list;
    for (const auto& [link, object] : allowed) allowed_list += (allowed_list.empty() ? "" : ", ") + link + " / " + object;
    RCLCPP_WARN(get_logger(),
                "place: preexisting finger contact with %s (%s, held gap %.1f mm), FCL contacts [%s]; trying arm-only "
                "separation",
                wall.id.c_str(), deficit_list.c_str(), held_gap0 * 1e3, allowed_list.c_str());

    const auto sweep = [&](const std::vector<Joints>& qs) -> std::string {
      std::vector<double> best = gap0;
      double held_best = held_gap0;
      for (size_t k = 0; k < qs.size(); ++k) {
        const auto f = Fingers(qs[k], finger);
        for (size_t i = 0; i < f.size(); ++i) {
          const double g = Gap(f[i], wall) - contact_margin_;
          if (!deficient[i]) {
            if (g < 0.0) return Format("step %zu/%zu %s to wall at %+.2f mm", k, qs.size(), f[i].id.c_str(), g * 1e3);
            continue;
          }
          if (g < best[i] - kSeparationMonotoneTol) {
            return Format("step %zu/%zu %s to wall shrinks to %+.2f mm from %+.2f mm", k, qs.size(), f[i].id.c_str(),
                          g * 1e3, best[i] * 1e3);
          }
          best[i] = std::max(best[i], g);
        }
        if (const Margin m = body_wall(qs[k]); m.gap < 0.0) return Format("step %zu/%zu ", k, qs.size()) + Text(m);
        const tf2::Transform tool = ToolTf(qs[k]);
        if (HeldLowest(tool, held.rel_solids) < min_floor_z) {
          return Format("step %zu/%zu held object below the floor clearance", k, qs.size());
        }
        for (size_t w = 0; w < world.size(); ++w) {
          const double g = HeldSolidGap(tool, held.rel_solids, covers, world[w]);
          if (w == wi && held_deficient) {
            if (g < held_best - kSeparationMonotoneTol) {
              return Format("step %zu/%zu held object to wall shrinks to %.2f mm", k, qs.size(), g * 1e3);
            }
            held_best = std::max(held_best, g);
          } else if (g < held_margin_) {
            return Format("step %zu/%zu held object %.1f mm from ", k, qs.size(), g * 1e3) + world[w].id;
          }
        }
      }
      const auto f = Fingers(qs.back(), finger);
      for (size_t i = 0; i < f.size(); ++i) {
        if (const double g = Gap(f[i], wall) - contact_margin_; deficient[i] && g < 0.0) {
          return Format("%s ends %+.2f mm from full margin", f[i].id.c_str(), g * 1e3);
        }
      }
      if (held_deficient && HeldSolidGap(ToolTf(qs.back()), held.rel_solids, covers, wall) < held_margin_) {
        return "held object does not reach full wall margin";
      }
      return "";
    };
    const auto full_clear = [&](const Joints& q, double f, std::string& reason) {
      if (const Margin m = Clearance(q, f, world, true); m.gap < 0.0) {
        reason = Text(m);
        return false;
      }
      if (const Margin m = SelfClearance(q, f); m.gap < 0.0) {
        reason = "self " + Text(m);
        return false;
      }
      const tf2::Transform tool = ToolTf(q);
      if (HeldLowest(tool, held.rel_solids) < min_floor_z) {
        reason = "held object below the floor clearance";
        return false;
      }
      for (const auto& w : world) {
        if (const double g = HeldSolidGap(tool, held.rel_solids, covers, w); g < held_margin_) {
          reason = Format("held object %.1f mm from ", g * 1e3) + w.id;
          return false;
        }
      }
      if (!local_scene_.Prepare(scene, f, reason) || !local_scene_.Clear(q, reason)) return false;
      return true;
    };

    const Tool t0 = arm_.Forward(start);
    std::optional<Trajectory> chosen;
    Joints goal{};
    std::string summary;
    for (const auto& [across, up] : std::vector<std::pair<double, double>>{{0.012, 0.0},
                                                                         {0.015, 0.0},
                                                                         {0.012, 0.006},
                                                                         {0.018, 0.0},
                                                                         {0.015, 0.010},
                                                                         {0.022, 0.0},
                                                                         {0.020, 0.012},
                                                                         {0.026, 0.0},
                                                                         {0.012, 0.020},
                                                                         {0.030, 0.0},
                                                                         {0.020, 0.020},
                                                                         {0.0, 0.020},
                                                                         {0.0, 0.030}}) {
      if (why = abort_hold(); !why.empty()) return why;
      std::string reason;
      const Point target{t0.position.x + across * inward.x(), t0.position.y + across * inward.y(),
                         t0.position.z + up};
      std::vector<Joints> dense_ik;
      Trajectory traj;
      const auto q = arm_.Solve(target, t0.pitch);
      if (!q) {
        reason = "outside joint limits";
      } else if (BuildLocalIkTrajectory(start, *q, dense_ik, traj, reason)) {
        SlowSeparation(traj);
        const auto path = ToPath(traj);
        if (!path) {
          reason = "trajectory without the arm joints";
        } else if ((reason = ValidateLocalTrajectory(traj, start, *q, finger, {}, others, "place separation"))
                       .empty() &&
                   (reason = sweep(dense_ik)).empty() && (reason = sweep(Densify(*path, 0.002))).empty() &&
                   full_clear(*q, finger, reason) &&
                   CheckLocalScene(dense_ik, scene, finger, "place separation", abort_hold, reason, allowed) &&
                   CheckLocalScene(*path, scene, finger, "place separation", abort_hold, reason, allowed)) {
          chosen = std::move(traj);
          goal = *q;
          RCLCPP_INFO(get_logger(), "place separation: %.0f mm inward, %.0f mm up accepted", across * 1e3, up * 1e3);
          break;
        }
      }
      if (why = abort_hold(); !why.empty()) return why;
      summary += Format("%s%.0f/%.0f mm: ", summary.empty() ? "" : "; ", across * 1e3, up * 1e3) + reason;
    }
    if (!chosen) return "no certifiable retreat from " + wall.id + " (inward/up: " + summary + ")";

    std::vector<double> live_best = gap0;
    double live_held_best = held_gap0;
    const Abort guard = [&]() -> std::string {
      if (auto s = abort_hold(); !s.empty()) return s;
      Joints q{};
      double fq = 0.0;
      {
        std::lock_guard lock(mutex_);
        if (arm_stamp_ == Clock::time_point{}) return "no arm joint states";
        q = arm_q_;
        fq = finger_;
      }
      const auto f = Fingers(q, fq);
      for (size_t i = 0; i < f.size(); ++i) {
        const double g = Gap(f[i], wall) - contact_margin_;
        if (deficient[i]) {
          if (g < live_best[i] - kSeparationLiveSlack) {
            return Format("live %s contact worsening (%+.2f mm, best %+.2f mm)", f[i].id.c_str(), g * 1e3,
                          live_best[i] * 1e3);
          }
          live_best[i] = std::max(live_best[i], g);
        } else if (g < -kSeparationLiveSlack) {
          return Format("live %s new wall contact (%+.2f mm)", f[i].id.c_str(), g * 1e3);
        }
      }
      if (const Margin m = body_wall(q); m.gap < -kSeparationLiveSlack) return "live " + Text(m);
      if (held_deficient) {
        const double g = HeldSolidGap(ToolTf(q), held.rel_solids, covers, wall);
        if (g < live_held_best - kSeparationLiveSlack) return Format("live held object closing on wall (%.2f mm)", g * 1e3);
        live_held_best = std::max(live_held_best, g);
      }
      return "";
    };
    if (!ExecuteLocalApproach(*chosen, goal, "place separation", guard, why)) return "separation stopped: " + why;
    if (why = abort_hold(); !why.empty()) return why;
    const auto q_now = NextArm();
    const auto f_now = NextFinger();
    if (!q_now || !f_now) return "no fresh joint states after separation";
    if (*f_now < held.min_finger) return "held object slipping after separation";
    if (!full_clear(*q_now, *f_now, why)) return "measured pose after separation not clear: " + why;
    RCLCPP_INFO(get_logger(), "place separation: measured pose clear of %s, refreshing placement start",
                wall.id.c_str());
    start = *q_now;
    finger = *f_now;
    return "";
  }

  void OnSortArm(const SortArm::Request& req, SortArm::Response& res) {
    if (busy_.exchange(true)) {
      res.success = false;
      res.message = "arm server is busy with another operation";
      return;
    }
    BusyGuard guard{this};
    if (req.operation == "look") {
      HandleLook(res);
    } else if (req.operation == "place" || req.operation == "place_floor") {
      ClearSurveyedStatic();
      HandlePlace(req, res);
    } else if (req.operation == "stow") {
      HandleStow(res);
      if (res.success) ClearSurveyedStatic();
    } else {
      res.success = false;
      res.message = "unknown sort_arm operation '" + req.operation + "'";
    }
  }

  void HandleLook(SortArm::Response& res) {
    const auto fail = [&](const std::string& message) {
      res.success = false;
      res.message = message;
      RCLCPP_WARN(get_logger(), "sort_arm look failed: %s", message.c_str());
    };
    {
      std::lock_guard lock(mutex_);
      if (held_) return fail("cannot look while holding '" + held_->object_id + "'");
    }
    const auto start = NextArm();
    const auto finger = NextFinger();
    if (!start || !finger) return fail("no fresh joint states");
    std::string why;
    std::string observed;
    const auto scene = Scene("", why, &observed);
    if (!scene) return fail(why);
    std::vector<Solid> world;
    for (const auto& o : *scene) {
      if (o.id == "floor") continue;
      for (auto& s : ToSolids(o)) world.push_back(s);
    }
    tf2::Transform mount = astra::views::DefaultMount();
    if (const auto t = astra::views::Lookup(*tf_, astra::views::kToolFrame, astra::views::kCameraFrame, 0.5)) {
      mount = *t;
    }
    const auto candidates = LookPoseCandidates(arm_, mount, *start, pitch_min_, pitch_max_);
    std::vector<Joints> valid;
    for (const auto& [score, q] : candidates) {
      (void)score;
      if (Clearance(q, *finger, world, true).gap < 0.0) continue;
      if (SelfClearance(q, *finger).gap < 0.0) continue;
      valid.push_back(q);
    }
    if (valid.empty()) return fail("no collision-free wrist observation pose");

    const Abort abort = [&] {
      if (const auto err = CheckMeasured(observed); !err.empty()) return err;
      return CheckState(false, -kInf);
    };
    bool use_transit = false;
    if (!PrepareTransit(*scene, world, *finger, true, "look", use_transit, why)) return fail(why);
    const double vel = use_transit ? transit_velocity_scale_ : velocity_scale_;
    const double acc = use_transit ? transit_acceleration_scale_ : acceleration_scale_;
    const size_t limit = std::min<size_t>(valid.size(), 6);
    for (size_t i = 0; i < limit; ++i) {
      const Joints& q = valid[i];
      if (MaxDiff(*start, q) <= 0.015) {
        res.success = true;
        res.message = "wrist already at observation pose";
        return;
      }
      auto traj = PlanChecked(*start, q, *scene, world, *finger, abort, "look", why, nullptr, vel, acc);
      if (!traj) {
        if (!abort().empty()) return fail(why);
        continue;
      }
      if (use_transit) {
        bool fallback_slow = false;
        if (ExecuteTransitToRest(*traj, q, *scene, world, *finger, true, "look", abort, fallback_slow, why)) {
          res.success = true;
          res.message = "wrist positioned for observation";
          return;
        }
        if (!fallback_slow) return fail(why);
        const auto now_arm = NextArm();
        if (!now_arm) return fail("no fresh arm joint states");
        auto slow_traj = PlanChecked(*now_arm, q, *scene, world, *finger, abort, "look", why);
        if (!slow_traj) {
          if (!abort().empty()) return fail(why);
          continue;
        }
        if (!ExecuteToRest(*slow_traj, q, "look", abort, why)) return fail(why);
      } else {
        if (!ExecuteToRest(*traj, q, "look", abort, why)) return fail(why);
      }
      res.success = true;
      res.message = "wrist positioned for observation";
      return;
    }
    fail("failed to plan wrist observation pose: " + why);
  }

  void HandleStow(SortArm::Response& res) {
    const auto fail = [&](const std::string& message) {
      res.success = false;
      res.message = message;
      RCLCPP_WARN(get_logger(), "sort_arm stow failed: %s", message.c_str());
    };
    {
      std::lock_guard lock(mutex_);
      if (held_) return fail("cannot stow while holding '" + held_->object_id + "'");
    }
    const auto start = NextArm();
    const auto finger = NextFinger();
    if (!start || !finger) return fail("no fresh joint states");
    std::string why;
    std::string observed;
    const auto scene = Scene("", why, &observed);
    if (!scene) return fail(why);
    std::vector<Solid> world;
    for (const auto& o : *scene) {
      if (o.id == "floor") continue;
      for (auto& s : ToSolids(o)) world.push_back(s);
    }
    const Joints stow_q = kStowJoints;
    if (const Margin m = Clearance(stow_q, *finger, world, true); m.gap < 0.0) {
      return fail("stow pose blocked: " + Text(m));
    }
    if (const Margin m = SelfClearance(stow_q, *finger); m.gap < 0.0) {
      return fail("stow pose self-collision: " + Text(m));
    }
    if (MaxDiff(*start, stow_q) <= settle_tolerance_) {
      res.success = true;
      res.message = "arm already at stow";
      return;
    }
    const Abort abort = [&] {
      if (const auto err = CheckMeasured(observed); !err.empty()) return err;
      return CheckState(false, -kInf);
    };
    bool use_transit = false;
    if (!PrepareTransit(*scene, world, *finger, true, "stow", use_transit, why)) return fail(why);
    const auto plan_stow = [&](const Joints& from, double vel, double acc,
                               std::string& reason) -> std::optional<Trajectory> {
      auto t = PlanChecked(from, stow_q, *scene, world, *finger, abort, "stow", reason, nullptr, vel, acc);
      if (!t && abort().empty()) {
        const std::string direct_why = reason;
        std::vector<std::pair<std::string, Joints>> vias;
        const Tool cur = arm_.Forward(from);
        for (double dz : {0.06, 0.10}) {
          if (const auto q = arm_.Solve(Add(cur.position, {0.0, 0.0, dz}), cur.pitch)) {
            if (Clearance(*q, *finger, world, true).gap >= 0.0 && SelfClearance(*q, *finger).gap >= 0.0) {
              vias.push_back({Format("lift +%d mm", static_cast<int>(std::lround(dz * 1e3))), *q});
            }
          }
        }
        for (const auto& [label, q] : std::vector<std::pair<std::string, Joints>>{
                 {"high", {0.0, -0.6, 0.3, 0.7}}, {"tuck", {0.0, -1.0, 0.7, 0.7}}}) {
          if (Clearance(q, *finger, world, true).gap >= 0.0 && SelfClearance(q, *finger).gap >= 0.0) {
            vias.push_back({label, q});
          }
        }
        const auto check = [&](const Trajectory& tr) -> std::string {
          if (auto r = Swept(tr, world, *finger, true, "stow"); !r.empty()) return r;
          const auto p = ToPath(tr);
          std::string fcl_why;
          if (!p || !CheckLocalScene(*p, *scene, *finger, "stow", abort, fcl_why)) return fcl_why;
          return "";
        };
        std::string chosen_via, via_why;
        t = PlanVia(from, stow_q, vias, *scene, check, abort, "stow", chosen_via, via_why, vel, acc);
        if (!t && abort().empty()) reason = direct_why + (via_why.empty() ? "" : " (via: " + via_why + ")");
      }
      return t;
    };
    const double vel = use_transit ? transit_velocity_scale_ : velocity_scale_;
    const double acc = use_transit ? transit_acceleration_scale_ : acceleration_scale_;
    auto traj = plan_stow(*start, vel, acc, why);
    if (!traj) return fail(why);
    if (use_transit) {
      bool fallback_slow = false;
      if (!ExecuteTransitToRest(*traj, stow_q, *scene, world, *finger, true, "stow", abort, fallback_slow, why)) {
        if (!fallback_slow) return fail(why);
        const auto now_arm = NextArm();
        if (!now_arm) return fail("no fresh arm joint states");
        traj = plan_stow(*now_arm, velocity_scale_, acceleration_scale_, why);
        if (!traj || !ExecuteToRest(*traj, stow_q, "stow", abort, why)) return fail(why);
      }
    } else {
      if (!ExecuteToRest(*traj, stow_q, "stow", abort, why)) return fail(why);
    }
    res.success = true;
    res.message = "arm stowed";
  }

  void HandlePlace(const SortArm::Request& req, SortArm::Response& res) {
    const auto fail = [&](const std::string& message) {
      res.success = false;
      res.message = message;
      RCLCPP_WARN(get_logger(), "sort_arm place failed: %s", message.c_str());
    };
    std::optional<HeldObject> held;
    {
      std::lock_guard lock(mutex_);
      held = held_;
    }
    if (!held) return fail("no held object to place");
    if (!req.object_id.empty() && req.object_id != held->object_id) {
      return fail("holding '" + held->object_id + "', not '" + req.object_id + "'");
    }
    if (const auto moving = BaseMoving(); !moving.empty()) return fail(moving + ": stop base before placing");
    {
      std::lock_guard lock(mutex_);
      anchor_ = base_;
    }

    auto start = NextArm();
    auto finger = NextFinger();
    if (!start || !finger) return fail("no fresh joint states");
    if (*finger < held->min_finger) return fail("held object slipping before place");

    const Abort abort_hold = [this, min_f = held->min_finger] { return CheckState(true, min_f); };
    const Abort abort_release = [this] { return CheckState(true, -kInf); };

    std::string why;
    const auto scene = Scene(held->object_id, why);
    if (!scene) return fail(why);
    std::vector<Solid> world;
    for (const auto& o : *scene) {
      if (o.id == "floor") continue;
      for (auto& s : ToSolids(o)) world.push_back(s);
    }

    std::vector<Box> bin_boxes_base;
    if (!req.bin_id.empty()) {
      const std::string prefix = req.bin_id + "/";
      for (const auto& b : world_) {
        if (b.id != req.bin_id && b.id.rfind(prefix, 0) != 0) continue;
        const auto pose = ToBase(b.pose, world_frame_, why);
        if (!pose) return fail(why);
        Box local = b;
        local.pose = *pose;
        bin_boxes_base.push_back(std::move(local));
      }
    }
    std::optional<Pose> bin_center_base;
    if (!req.bin_center.header.frame_id.empty()) {
      bin_center_base = ToBase(req.bin_center.pose, req.bin_center.header.frame_id, why);
      if (!bin_center_base) return fail(why);
    }
    const bool floor = req.operation == "place_floor";
    auto bin = BuildBinRegion(req.bin_id, bin_boxes_base, bin_center_base, why);
    if (!bin) return fail(why);
    if (floor) {
      if (!bin_center_base || !req.bin_id.empty() || std::abs(bin_center_base->position.z) > 0.015) {
        return fail("floor placement needs a measured ground patch");
      }
      bin->pose = ToTf(*bin_center_base);
      bin->floor_z = bin_center_base->position.z;
      bin->lip_top_z = bin->floor_z;
      bin->inner_half_x = bin->inner_half_y = 0.055;
    }

    const auto covers = CoverSolids(held->rel_solids, std::min(cover_step_, 0.015));
    const double min_floor_z = std::max(floor_clearance_, bin->floor_z + 0.005);
    const double lip_clear_z = std::max(min_floor_z, bin->lip_top_z + 0.012);
    const double max_release = floor ? 0.020 : 0.14;
    if (!floor) {
      if (why = SeparateFromBinWall(req.bin_id, *held, *bin, *scene, world, covers, min_floor_z, abort_hold, *start,
                                    *finger);
          !why.empty()) {
        return fail("bin wall contact recovery: " + why);
      }
    }
    const Tool start_tool = arm_.Forward(*start);

    std::vector<double> pitches;
    const auto push_pitch = [&](double p) {
      const double clamped = std::clamp(p, pitch_min_, pitch_max_);
      for (double existing : pitches) {
        if (std::abs(existing - clamped) < 0.02) return;
      }
      pitches.push_back(clamped);
    };
    push_pitch(start_tool.pitch);
    for (double p : {0.7, 0.6, 0.5, 0.8, 0.4, 0.3, 0.2, 0.9}) push_pitch(p);

    struct PlaceCandidate {
      double pitch = 0.0;
      Point drop_tool;
      Point pre_tool;
      Joints q_drop{};
      Joints q_pre{};
      std::vector<Joints> local_ik;
    };
    struct DropOption {
      bool in_x_band = false;
      bool sag_headroom = false;
      double cost = kInf;
      double pitch = 0.0;
      Point drop_tool;
      Joints q_drop{};
      std::vector<std::pair<Point, Joints>> pres;
    };

    const auto held_clear_ok = [&](const Joints& q, double margin) {
      const tf2::Transform tool = ToolTf(q);
      for (const auto& w : world) {
        if (HeldSolidGap(tool, held->rel_solids, covers, w) < margin) return false;
      }
      return true;
    };

    const auto clear_descent = [&](const Joints& pre, const Joints& drop, std::vector<Joints>& path) {
      Trajectory traj;
      std::string detail;
      return BuildLocalIkTrajectory(pre, drop, path, traj, detail) &&
             ValidateLocalTrajectory(traj, pre, drop, *finger, {}, world, "place").empty() &&
             SweptHeldRel(traj, pre, held->rel_solids, covers, world, min_floor_z, "place").empty();
    };
    std::vector<DropOption> drops;
    std::string unused;
    const std::vector<double> offsets = floor ? std::vector<double>{0.0, -0.008, 0.008}
                                               : std::vector<double>{0.0, 0.015, 0.030, -0.015, 0.045, -0.030};
    const std::vector<double> heights = floor ? std::vector<double>{0.009, 0.012, 0.016}
                                               : std::vector<double>{0.025, 0.035, 0.045, 0.015, 0.060, 0.080};
    for (double lx : offsets) {
      for (double ly : {0.0, -0.015, 0.015}) {
        const tf2::Vector3 drop_vec = bin->pose * tf2::Vector3(lx, ly, 0.0);
        const Point drop_xy{drop_vec.x(), drop_vec.y(), 0.0};
        for (double pitch : pitches) {
          for (double dh : heights) {
            if (bin->floor_z + dh < min_floor_z) continue;
            Point tool_pos{drop_xy.x, drop_xy.y, bin->floor_z + dh};
            for (int iter = 0; iter < 3; ++iter) {
              const auto [xy_off, z_above] = HeldOffsets(pitch, arm_.Azimuth(tool_pos), held->rel_solids);
              tool_pos = {drop_xy.x - xy_off.x, drop_xy.y - xy_off.y, bin->floor_z + dh + z_above};
            }
            const auto q_drop = arm_.Solve(tool_pos, pitch);
            if (!q_drop) continue;

            DropOption d;
            for (const auto& [dr, dz] : std::vector<std::pair<double, double>>{
                     {0.0, 0.06}, {0.0, 0.08}, {0.0, 0.04}, {0.0, 0.10}, {-0.03, 0.07}, {-0.05, 0.08}}) {
              const Point pre_pos = dr == 0.0 ? Add(tool_pos, {0.0, 0.0, dz}) : Add(tool_pos, Radial(tool_pos, dr, dz));
              const auto q_pre = arm_.Solve(pre_pos, pitch);
              if (!q_pre) continue;
              if (HeldLowest(ToolTf(*q_pre), held->rel_solids) < lip_clear_z) continue;
              d.pres.emplace_back(pre_pos, *q_pre);
            }
            if (d.pres.empty()) continue;
            d.in_x_band = drop_xy.x >= 0.22 && drop_xy.x <= 0.27;
            d.sag_headroom = arm_.Solve(Add(tool_pos, {0.0, 0.0, 0.015}), pitch).has_value();
            d.cost = 0.5 * std::abs(pitch - start_tool.pitch) + 2.0 * std::hypot(lx, ly) +
                     1.5 * std::abs(dh - (floor ? 0.009 : 0.030)) + 0.5 * std::abs(drop_xy.x - 0.245);
            d.pitch = pitch;
            d.drop_tool = tool_pos;
            d.q_drop = *q_drop;
            drops.push_back(std::move(d));
          }
        }
      }
    }

    if (drops.empty()) return fail("no reachable collision-clear placement in the selected area");
    std::stable_sort(drops.begin(), drops.end(), [](const DropOption& a, const DropOption& b) {
      return std::make_tuple(!a.in_x_band, !a.sag_headroom, a.cost) <
             std::make_tuple(!b.in_x_band, !b.sag_headroom, b.cost);
    });

    const auto held_check = [&](const Trajectory& t) {
      return SweptHeldRel(t, *start, held->rel_solids, covers, world, min_floor_z, "place");
    };
    const auto check_pre_via = [&](const Trajectory& t) -> std::string {
      if (auto r = Swept(t, world, *finger, true, "place pre"); !r.empty()) return r;
      if (auto r = held_check(t); !r.empty()) return r;
      const auto p = ToPath(t);
      std::string fcl_why;
      if (!p || !CheckLocalScene(*p, *scene, *finger, "place pre", abort_hold, fcl_why)) return fcl_why;
      return "";
    };
    const auto check_local_pre = [&](const Trajectory& t) -> std::string {
      const auto p = ToPath(t);
      if (!p) return "trajectory without the arm joints";
      for (const auto& q : Densify(*p, sweep_step_)) {
        if (const Margin m = SelfClearance(q, *finger); m.gap < 0.0) return "place pre self " + Text(m);
      }
      return check_pre_via(t);
    };
    const auto local_pre = [&](const Joints& goal, const std::vector<std::pair<std::string, Joints>>& vias,
                               std::string& reason) -> std::optional<Trajectory> {
      std::vector<std::pair<std::string, std::vector<Joints>>> routes = {{"direct", {}}};
      for (const auto& [label, q] : vias) routes.push_back({label, {q}});
      for (const auto& [lift_label, lift_q] : vias) {
        if (lift_label.rfind("lift", 0) != 0) continue;
        for (const auto& [lip_label, lip_q] : vias) {
          if (lip_label == "lip clear") routes.push_back({lift_label + " + " + lip_label, {lift_q, lip_q}});
        }
      }
      std::string summary;
      for (const auto& [label, mids] : routes) {
        if (reason = abort_hold(); !reason.empty()) return std::nullopt;
        std::vector<Joints> points = {*start};
        points.insert(points.end(), mids.begin(), mids.end());
        points.push_back(goal);
        auto traj = BuildJointTrajectory(points[0], points[1], reason);
        for (size_t i = 2; traj && i < points.size(); ++i) {
          const auto next = BuildJointTrajectory(points[i - 1], points[i], reason);
          if (next) {
            traj = JoinTrajectories(*traj, *next, points[0], points[i - 1], points[i], reason);
          } else {
            traj.reset();
          }
        }
        if (traj && (reason = check_local_pre(*traj)).empty()) {
          RCLCPP_INFO(get_logger(), "place pre: local %s path accepted%s%s", label.c_str(),
                      summary.empty() ? "" : " after: ", summary.c_str());
          return traj;
        }
        summary += (summary.empty() ? "" : "; ") + label + ": " + reason;
      }
      reason = summary;
      return std::nullopt;
    };

    std::optional<PlaceCandidate> chosen;
    std::optional<Trajectory> to_pre;
    bool already_at_pre = false;
    size_t tried = 0, drop_rejected = 0, pre_rejected = 0, duplicates = 0, descent_rejected = 0;
    std::vector<std::pair<Joints, Joints>> seen;
    std::string failures;
    const auto note_failure = [&](const std::string& reason) {
      failures += Format("%s[attempt %zu] ", failures.empty() ? "" : "; ", tried) + reason;
    };
    for (const auto& d : drops) {
      if (chosen || tried >= 8) break;
      if (const auto stop = abort_hold(); !stop.empty()) return fail(stop);
      if (Clearance(d.q_drop, *finger, world, true).gap < 0.0 || SelfClearance(d.q_drop, *finger).gap < 0.0 ||
          !BinInteriorContains(*bin, ToolTf(d.q_drop), held->rel_solids, covers, 0.003, min_floor_z, 0.11, unused) ||
          !held_clear_ok(d.q_drop, held_margin_)) {
        ++drop_rejected;
        continue;
      }
      for (const auto& pre : d.pres) {
        if (tried >= 8) break;
        if (Clearance(pre.second, *finger, world, true).gap < 0.0 || SelfClearance(pre.second, *finger).gap < 0.0 ||
            !held_clear_ok(pre.second, held_margin_)) {
          ++pre_rejected;
          continue;
        }
        if (std::any_of(seen.begin(), seen.end(), [&](const std::pair<Joints, Joints>& s) {
              return MaxDiff(s.first, pre.second) < 1e-4 && MaxDiff(s.second, d.q_drop) < 1e-4;
            })) {
          ++duplicates;
          continue;
        }
        seen.emplace_back(pre.second, d.q_drop);
        if (const auto stop = abort_hold(); !stop.empty()) return fail(stop);
        PlaceCandidate c;
        c.pitch = d.pitch;
        c.drop_tool = d.drop_tool;
        c.pre_tool = pre.first;
        c.q_drop = d.q_drop;
        c.q_pre = pre.second;
        if (!clear_descent(c.q_pre, c.q_drop, c.local_ik)) {
          ++descent_rejected;
          continue;
        }
        ++tried;
        std::string reason;
        if (!CheckLocalScene(c.local_ik, *scene, *finger, "place check", abort_hold, reason)) {
          if (const auto stop = abort_hold(); !stop.empty()) return fail(stop);
          note_failure("descent FCL: " + reason);
          if (!floor) break;
          continue;
        }
        if (MaxDiff(*start, c.q_pre) <= 0.015) {
          already_at_pre = true;
          chosen = c;
          break;
        }
        to_pre = PlanChecked(*start, c.q_pre, *scene, world, *finger, abort_hold, "place pre", reason, held_check);
        if (!to_pre && abort_hold().empty()) {
          std::vector<std::pair<std::string, Joints>> vias;
          for (double dz : {0.06, 0.09}) {
            if (const auto q = arm_.Solve(Add(start_tool.position, {0.0, 0.0, dz}), start_tool.pitch)) {
              if (Clearance(*q, *finger, world, true).gap >= 0.0 && SelfClearance(*q, *finger).gap >= 0.0 &&
                  held_clear_ok(*q, held_margin_)) {
                vias.push_back({Format("lift +%d mm", static_cast<int>(std::lround(dz * 1e3))), *q});
              }
            }
          }
          if (const auto q = arm_.Solve(Add(c.pre_tool, Radial(c.pre_tool, -0.05, 0.04)), c.pitch)) {
            if (Clearance(*q, *finger, world, true).gap >= 0.0 && SelfClearance(*q, *finger).gap >= 0.0 &&
                held_clear_ok(*q, held_margin_)) {
              vias.push_back({"lip clear", *q});
            }
          }
          const std::string planner_why = reason;
          std::string local_why;
          to_pre = local_pre(c.q_pre, vias, local_why);
          if (to_pre) {
            RCLCPP_INFO(get_logger(), "place pre uses the locally checked path (cuMotion: %s)", planner_why.c_str());
          } else if (abort_hold().empty()) {
            std::string chosen_via, via_why;
            to_pre = PlanVia(*start, c.q_pre, vias, *scene, check_pre_via, abort_hold, "place pre", chosen_via,
                             via_why);
            reason = "cuMotion: " + planner_why + "; local: " + local_why +
                     (via_why.empty() ? "" : "; cuMotion via: " + via_why);
          }
        }
        if (to_pre) {
          chosen = c;
          break;
        }
        if (const auto stop = abort_hold(); !stop.empty()) return fail(stop);
        note_failure(reason);
        if (!floor) break;
      }
    }
    RCLCPP_INFO(get_logger(),
                "place: %zu ranked drops, rejected %zu drop / %zu pre geometry, %zu duplicate, %zu descent; %zu attempts",
                drops.size(), drop_rejected, pre_rejected, duplicates, descent_rejected, tried);
    if (!chosen && tried == 0) return fail("no reachable collision-clear placement in the selected area");
    if (!chosen) return fail("failed to plan bin entry over lip: " + failures);

    std::optional<Joints> pre_actual;
    if (already_at_pre) {
      pre_actual = start;
    } else {
      pre_actual = ExecuteToRest(*to_pre, chosen->q_pre, "place pre", abort_hold, why);
      if (!pre_actual) return fail(why);
    }
    if (why = abort_hold(); !why.empty()) return fail(why);

    const Tool pre_nom = arm_.Forward(chosen->q_pre);
    const Miss sag = Measure(*pre_actual, pre_nom.position, pre_nom.pitch);
    Miss est = sag;
    const double est_len = est.Length();
    if (est_len > align_max_correction_ && est_len > 1e-12) {
      const double s = align_max_correction_ / est_len;
      est.offset.x *= s;
      est.offset.y *= s;
      est.offset.z *= s;
    }
    est.pitch = std::clamp(est.pitch, -align_max_pitch_correction_, align_max_pitch_correction_);
    RCLCPP_INFO(get_logger(), "place: pre measured sag %s", Describe(sag).c_str());

    const std::vector<double> scales = Excess(sag) <= 1.0 ? std::vector<double>{0.0, 1.0} : std::vector<double>{1.0, 0.5, 0.0};
    std::optional<Joints> drop_cmd;
    std::optional<Trajectory> to_drop;
    bool used_local_drop = false;
    const double wall_margin = std::min(held_margin_, 0.002);
    for (double scale : scales) {
      const Point cand_bias{scale * est.offset.x, scale * est.offset.y, scale * est.offset.z};
      const double cand_pitch = scale * est.pitch;
      const auto q_cmd = Command(chosen->drop_tool, chosen->pitch, cand_bias, cand_pitch);
      const Point pred_pos{chosen->drop_tool.x + cand_bias.x - sag.offset.x,
                           chosen->drop_tool.y + cand_bias.y - sag.offset.y,
                           chosen->drop_tool.z + cand_bias.z - sag.offset.z};
      const double pred_pitch = chosen->pitch + cand_pitch - sag.pitch;
      const auto q_pred = arm_.Solve(pred_pos, pred_pitch);
      if (!q_cmd || !q_pred) {
        why = "sag-compensated drop outside joint or pitch limits";
        continue;
      }
      if (Clearance(*q_cmd, *finger, world, true).gap < 0.0 || SelfClearance(*q_cmd, *finger).gap < 0.0 ||
          Clearance(*q_pred, *finger, world, true).gap < 0.0 || SelfClearance(*q_pred, *finger).gap < 0.0 ||
          Robust(*q_cmd, *q_pred, *finger, world).gap < 0.0) {
        why = "sag-compensated drop collides with bin or robot";
        continue;
      }
      if (!BinInteriorContains(*bin, ToolTf(*q_cmd), held->rel_solids, covers, 0.002, min_floor_z, 0.12, why) ||
          !BinInteriorContains(*bin, ToolTf(*q_pred), held->rel_solids, covers, 0.002, min_floor_z, 0.12, why)) {
        continue;
      }
      if (!held_clear_ok(*q_cmd, wall_margin) || !held_clear_ok(*q_pred, wall_margin)) {
        why = "sag-compensated drop held object too close to bin wall";
        continue;
      }
      const auto drop_held_check = [&](const Trajectory& t) {
        return SweptHeldRel(t, *pre_actual, held->rel_solids, covers, world, min_floor_z, "place drop");
      };
      auto local = PlanLocalApproach(*pre_actual, *q_cmd, *scene, {}, world, *finger, "place drop", abort_hold, why);
      if (local && (why = drop_held_check(*local)).empty()) {
        drop_cmd = q_cmd;
        to_drop = std::move(local);
        used_local_drop = true;
        break;
      }
      if (!abort_hold().empty()) return fail(why);
      const std::string local_why = why;
      auto planned = PlanChecked(*pre_actual, *q_cmd, *scene, world, *finger, abort_hold, "place drop", why,
                                 drop_held_check);
      if (planned) {
        drop_cmd = q_cmd;
        to_drop = std::move(planned);
        used_local_drop = false;
        break;
      }
      if (!abort_hold().empty()) return fail(why);
      why = "local: " + local_why + "; cuMotion: " + why;
    }
    if (!to_drop || !drop_cmd) return fail("place descent rejected: " + why);

    const auto drop_actual =
        used_local_drop ? ExecuteLocalApproach(*to_drop, *drop_cmd, "place drop", abort_hold, why)
                        : ExecuteToRest(*to_drop, *drop_cmd, "place drop", abort_hold, why);
    if (!drop_actual) return fail(why);
    if (why = abort_hold(); !why.empty()) return fail(why);

    const auto drop_now = NextArm();
    if (!drop_now) return fail("no fresh arm joint states before release");
    if (!BinInteriorContains(*bin, ToolTf(*drop_now), held->rel_solids, covers, 0.002, bin->floor_z - 0.001, max_release,
                             why)) {
      return fail("aborted release, arm not safely over bin interior: " + why);
    }

    const auto released_solids = TransformSolids(ToolTf(*drop_now), held->rel_solids);
    const auto opened = MoveGripper(gripper_open_, abort_release, why);
    const auto now_finger = opened ? opened : NextFinger();
    const bool released = opened.has_value() || (now_finger && *now_finger > held->contact_finger + hold_tolerance_);
    bool tracked = false;
    if (released) {
      double low = kInf;
      for (const auto& s : released_solids) low = std::min(low, Lowest(s));
      std::vector<Solid> settled = released_solids;
      for (auto& s : settled) s.pose.setOrigin(s.pose.getOrigin() + tf2::Vector3(0.0, 0.0, bin->floor_z - low));
      std::vector<CollisionObject> placed;
      std::string placed_why;
      bool have_placed = AppendSolidObjects(settled, "placed/" + held->object_id + "#", placed, "placed", placed_why);
      for (auto& o : placed) {
        if (!have_placed) break;
        const auto pose = ToFrame(o.pose, base_frame_, world_frame_, placed_why);
        have_placed = pose.has_value();
        if (!have_placed) break;
        o.pose = *pose;
        o.header.frame_id = world_frame_;
      }
      if (!have_placed) RCLCPP_WARN(get_logger(), "placed shape not tracked: %s", placed_why.c_str());
      std::lock_guard lock(mutex_);
      measured_.reset();
      held_.reset();
      if (have_placed) {
        placed_[held->object_id] = std::move(placed);
        tracked = true;
      }
    }
    if (tracked) PublishItems();
    if (!opened) {
      if (released) return fail("released '" + held->object_id + "' partially, gripper wait failed: " + why);
      return fail("release failed without opening gripper: " + why);
    }

    const double open_finger = *opened;
    const auto retract_start = NextArm();
    const Joints r_start = retract_start ? *retract_start : *drop_now;
    std::vector<CollisionObject> scene_with_released = *scene;
    std::vector<Solid> world_with_released = world;
    std::string obj_why;
    const bool have_released_scene =
        AppendSolidObjects(released_solids, "released_", scene_with_released, "retract", obj_why);
    if (have_released_scene) {
      world_with_released.insert(world_with_released.end(), released_solids.begin(), released_solids.end());
    }

    const Tool r_tool = arm_.Forward(r_start);
    std::vector<std::pair<bool, Joints>> retract_goals;
    for (const auto& [dr, dz] : std::vector<std::pair<double, double>>{
             {-0.06, 0.06}, {-0.08, 0.08}, {-0.05, 0.08}, {0.0, 0.08}, {0.0, 0.06}}) {
      const Point target = dr == 0.0 ? Add(r_tool.position, {0.0, 0.0, dz})
                                     : Add(r_tool.position, Radial(r_tool.position, dr, dz));
      if (const auto q = arm_.Solve(target, r_tool.pitch)) retract_goals.push_back({true, *q});
    }
    retract_goals.push_back({false, {0.0, -0.5, 0.3, 0.7}});

    std::optional<Trajectory> retract_traj;
    Joints retract_goal{};
    for (bool avoid_released : {true, false}) {
      if (floor && !avoid_released) break;
      if (avoid_released && !have_released_scene) continue;
      const auto& sc = avoid_released ? scene_with_released : *scene;
      const auto& wd = avoid_released ? world_with_released : world;
      for (const auto& [try_local, q] : retract_goals) {
        if (Clearance(q, open_finger, wd, true).gap < 0.0 || SelfClearance(q, open_finger).gap < 0.0) continue;
        if (try_local) {
          retract_traj = PlanLocalApproach(r_start, q, sc, {}, wd, open_finger, "place retract", abort_release, why);
          if (retract_traj) {
            retract_goal = q;
            break;
          }
          if (!abort_release().empty()) break;
        }
        retract_traj = PlanChecked(r_start, q, sc, wd, open_finger, abort_release, "place retract", why);
        if (retract_traj) {
          retract_goal = q;
          break;
        }
        if (!abort_release().empty()) break;
      }
      if (retract_traj || !abort_release().empty()) break;
    }

    if (!retract_traj) {
      return fail("released '" + held->object_id + "' in bin, retract plan failed: " + why);
    }
    if (!ExecuteToRest(*retract_traj, retract_goal, "place retract", abort_release, why)) {
      return fail("released '" + held->object_id + "' in bin, retract failed: " + why);
    }
    res.success = true;
    res.message = "placed '" + held->object_id + (floor ? "' on floor" : "' in " + (req.bin_id.empty() ? std::string("bin") : req.bin_id));
  }

  void Run(std::shared_ptr<GraspHandle> handle) {
    BusyGuard busy_guard{this};
    ClearSurveyedStatic();
    auto result = std::make_shared<Grasp::Result>();
    auto feedback = std::make_shared<Grasp::Feedback>();
    const auto goal = handle->get_goal();
    std::string why;
    const auto stage = [&](const std::string& s) {
      feedback->stage = s;
      handle->publish_feedback(feedback);
      RCLCPP_INFO(get_logger(), "grasp: %s", s.c_str());
    };
    const auto finish = [&] { busy_guard.Release(); };
    const auto fail = [&](const std::string& message) {
      result->success = false;
      result->message = message;
      RCLCPP_WARN(get_logger(), "grasp failed: %s", message.c_str());
      if (handle->is_canceling()) {
        handle->canceled(result);
      } else {
        handle->abort(result);
      }
      finish();
    };
    const auto guard = [this, handle](double min_finger) -> Abort {
      return [this, handle, min_finger] { return Check(*handle, min_finger); };
    };

    {
      std::lock_guard lock(mutex_);
      if (held_) {
        return fail("already carrying '" + held_->object_id + "': place it before grasping another object");
      }
    }
    if (const auto moving = BaseMoving(); !moving.empty()) return fail(moving + ": hold the base still to grasp");
    {
      std::lock_guard lock(mutex_);
      anchor_ = base_;
    }

    const std::string id = goal->object_id.empty() ? "target" : goal->object_id;
    std::vector<Box> parts;
    bool full_model = false;
    if (goal->target.header.frame_id.empty()) {
      if (!goal->observed_class.empty()) return fail("observed_class requires a measured target pose");
      {
        std::lock_guard lock(mutex_);
        if (vacated_.count(goal->object_id)) {
          return fail("world object '" + goal->object_id + "' was already picked up: give a measured target pose");
        }
      }
      for (const auto& b : world_) {
        if (b.id != goal->object_id) continue;
        const auto pose = ToBase(b.pose, world_frame_, why);
        if (!pose) return fail(why);
        parts.push_back(b);
        parts.back().pose = *pose;
      }
      if (parts.empty()) return fail("no target pose and no world object '" + goal->object_id + "'");
      full_model = true;
    } else if (!goal->observed_class.empty()) {
      const auto pose = ToBase(goal->target.pose, goal->target.header.frame_id, why);
      if (!pose) return fail(why);
      if (!CalibratedClassParts(goal->observed_class, id, *pose, parts, why)) return fail(why);
      full_model = true;
    } else {
      if (Known(id)) return fail("'" + id + "' is a known object: omit target to grasp it with its full model");
      if (goal->size.x <= 0.0 || goal->size.y <= 0.0 || goal->size.z <= 0.0) return fail("target size must be positive");
      const auto pose = ToBase(goal->target.pose, goal->target.header.frame_id, why);
      if (!pose) return fail(why);
      const Point c = {pose->position.x, pose->position.y, pose->position.z};
      Box b;
      b.id = id;
      b.pose = MakePose(c, arm_.Azimuth(c));
      b.sx = goal->size.x;
      b.sy = goal->size.y;
      b.sz = goal->size.z;
      parts.push_back(b);
    }
    std::optional<std::string> first_source;
    std::optional<std::string> second_source;
    const auto bind_source = [&](std::optional<std::string>& out_source) -> bool {
      std::optional<std::string> source;
      if (!goal->observed_class.empty()) {
        source = StandIn(parts, why);
        if (!source) return false;
      }
      out_source = source;
      std::lock_guard lock(mutex_);
      if (source) {
        stand_in_[id] = *source;
      } else {
        stand_in_.erase(id);
      }
      return true;
    };
    if (!bind_source(first_source)) return fail(why);
    if (survey_) {
      stage("survey");
      if (!Refine(id, parts, guard(-kInf), why)) return fail("multi-view survey failed, gripper not closed: " + why);
      if (handle->is_canceling()) {
        ClearSurveyedStatic();
        return fail("canceled");
      }
      if (!bind_source(second_source)) return fail(why);
      if (first_source && !first_source->empty() && first_source == second_source) {
        CacheSurveyedStatic(*handle, id, *second_source, parts);
      }
    }
    const auto grip = ChooseGrip(parts, why);
    if (!grip) return fail(why);
    std::vector<Solid> target;
    for (const auto& b : parts) target.push_back(ToSolid(b));

    const double contact = grip->contact_width / 2.0 - pad_offset_;
    const double open = gripper_open_;
    const double close = std::max(gripper_closed_, contact - squeeze_);
    if (contact - close <= hold_tolerance_) return fail("part too narrow to detect a hold with this squeeze");
    const double lift = goal->lift > 0.0 ? goal->lift : lift_;

    struct CandidateGroup {
      std::string label;
      double offset = 0.0;
      Point point;
      Grip grip;
      std::vector<Candidate> candidates;
      std::vector<Candidate> fitting;
    };
    std::vector<CandidateGroup> groups;
    const auto add_group = [&](const std::string& label, double offset, double face_zmax, bool fixed_pitch,
                               double pitch) {
      CandidateGroup group;
      group.label = label;
      group.offset = offset;
      group.point = {grip->part.pose.position.x, grip->part.pose.position.y, grip->part.pose.position.z + offset};
      group.grip = *grip;
      group.grip.face_zmax = face_zmax;
      std::vector<std::string> notes;
      group.candidates = Candidates(group.point, fixed_pitch, pitch, lift, &group.grip, target, open, &notes);
      for (const auto& n : notes) RCLCPP_INFO(get_logger(), "grasp [%s]: %s", label.c_str(), n.c_str());
      for (const auto& c : group.candidates) {
        RCLCPP_INFO(get_logger(), "grasp [%s]: candidate pitch %.2f depth %.1f mm, %zu pregrasps, %s",
                    label.c_str(), c.pitch, c.depth * 1e3, c.pre.size(), c.note.c_str());
      }
      groups.push_back(std::move(group));
    };

    const bool default_goal =
        full_model && !goal->fixed_pitch && std::abs(goal->pitch) <= 1e-9 && std::abs(goal->grasp_offset) <= 1e-9;
    const bool upright = ToTf(grip->part.pose).getBasis().getColumn(2).z() > 0.99;
    const double bottom = Lowest(ToSolid(grip->part));
    const double half_z = grip->part.pose.position.z - bottom;
    if (full_model && std::abs(goal->grasp_offset) <= 1e-9 && parts.size() == 1 && grip->part.round && !upright) {
      const double high_offset = std::min(0.008, 0.35 * half_z);
      if (high_offset > 1e-3) {
        add_group("upper half", high_offset, grip->part.pose.position.z + half_z, goal->fixed_pitch, goal->pitch);
      }
    }
    const bool low_floor_rect =
        default_goal && parts.size() == 1 && !grip->part.round && upright && grip->part.sz < 0.09 && bottom < 0.01;
    if (low_floor_rect) {
      const double high_offset = std::min(0.30 * grip->part.sz, 0.028);
      const double face_zmax = grip->part.pose.position.z + grip->part.sz / 2.0;
      if (0.7 >= pitch_min_ && 0.7 <= pitch_max_) {
        add_group("upper face", high_offset, face_zmax, true, 0.7);
      }
      add_group("height fallback", high_offset, face_zmax, goal->fixed_pitch, goal->pitch);
    } else {
      add_group("nominal", goal->grasp_offset, kInf, goal->fixed_pitch, goal->pitch);
      const bool allow_height_fallback =
          full_model && std::abs(goal->grasp_offset) <= 1e-9 && !grip->part.round && upright;
      if (allow_height_fallback) {
        const double high_offset = std::min(0.30 * grip->part.sz, 0.028);
        if (high_offset > 1e-3) {
          add_group("height fallback", high_offset, grip->part.pose.position.z + grip->part.sz / 2.0,
                    goal->fixed_pitch, goal->pitch);
        }
      }
    }

    if (default_goal && parts.size() == 1 && grip->part.round && upright && grip->part.sz >= 0.13 &&
        0.8 >= pitch_min_ && 0.8 <= pitch_max_) {
      add_group("upper side", std::min(0.050, 0.38 * grip->part.sz), kInf, true, 0.8);
    }
    if (std::all_of(groups.begin(), groups.end(), [](const CandidateGroup& g) { return g.candidates.empty(); })) {
      const Point& p0 = groups.front().point;
      return fail("no executable 4-DOF grasp of the " + Mm(grip->contact_width) + " part (radius " +
                  Mm(arm_.Radius(p0)) + ", height " + Mm(p0.z) + "): move the base about " +
                  Mm(arm_.Radius(p0) - reach_pref_) + " toward the object or change grasp_offset/pitch");
    }

    const auto start = NextArm();
    if (!start) return fail("no fresh arm joint states");
    const auto scene = Scene(id, why);
    if (!scene) return fail(why);
    auto with_target = *scene;
    for (size_t i = 0; i < parts.size(); ++i) {
      with_target.push_back(MakeObject(parts[i], base_frame_, id + "#" + std::to_string(i)));
    }
    std::vector<Solid> world;
    for (const auto& o : *scene) {
      if (o.id == "floor") continue;
      for (auto& s : ToSolids(o)) world.push_back(s);
    }
    std::vector<Solid> world_with_target = world;
    world_with_target.insert(world_with_target.end(), target.begin(), target.end());

    stage("planning");
    const auto planning = guard(-kInf);
    std::string yaw_reason;
    for (auto& g : groups) {
      for (const auto& c : g.candidates) {
        if (auto r = YawFits(g.grip, c.grasp, open); r.empty()) {
          g.fitting.push_back(c);
        } else {
          yaw_reason = r;
        }
      }
      RCLCPP_INFO(get_logger(),
                  "grasp: %s group offset %+.1f mm, point (%.4f, %.4f, %.4f) m: %zu candidates, %zu fit faces",
                  g.label.c_str(), g.offset * 1e3, g.point.x, g.point.y, g.point.z, g.candidates.size(),
                  g.fitting.size());
    }
    if (std::all_of(groups.begin(), groups.end(), [](const CandidateGroup& g) { return g.fitting.empty(); })) {
      return fail("no candidate keeps the approach on the part faces, gripper not closed: " + yaw_reason);
    }
    std::optional<Trajectory> to_pre, to_grasp, to_lift;
    const Candidate* chosen = nullptr;
    const CandidateGroup* chosen_group = nullptr;
    Joints pre_goal{};
    bool to_pre_fast = false;
    std::string last_reason = "no candidate planned";
    int total_planned = 0;
    bool use_pre_transit = false;
    if (!PrepareTransit(with_target, world_with_target, open, true, "pregrasp", use_pre_transit, why)) {
      return fail("pregrasp transit precheck failed, gripper not closed: " + why);
    }
    for (const auto& g : groups) {
      if (g.fitting.empty()) continue;
      if (const auto abort_reason = planning(); !abort_reason.empty()) return fail(abort_reason);
      const int wide = std::min<int>(static_cast<int>(g.fitting.size()),
                                     static_cast<int>(std::max(max_candidates_, fallback_candidates_)));
      total_planned += wide;
      RCLCPP_INFO(get_logger(),
                  "grasp: planning %s group (offset %+.1f mm, point (%.4f, %.4f, %.4f) m), budget %d/%zu",
                  g.label.c_str(), g.offset * 1e3, g.point.x, g.point.y, g.point.z, wide, g.fitting.size());
      for (int i = 0; i < wide && !chosen; ++i) {
        const auto& c = g.fitting[i];
        const auto reject = [&](const std::string& what) {
          last_reason = Format("[%s %+.1f mm] pitch %.2f depth %.1f mm ", g.label.c_str(), g.offset * 1e3, c.pitch,
                               c.depth * 1e3) +
                        what;
          RCLCPP_INFO(get_logger(), "grasp: %s", last_reason.c_str());
        };
        to_grasp.reset();
        to_lift.reset();
        for (size_t k = 0; k < c.pre.size() && !to_grasp; ++k) {
          bool fast_planned = false;
          if (use_pre_transit) {
            to_pre = Plan(*start, c.pre[k], with_target, planning, why, -1.0, transit_velocity_scale_,
                          transit_acceleration_scale_);
            if (to_pre) {
              std::string fast_why = Swept(*to_pre, world_with_target, open, true, "pregrasp");
              if (fast_why.empty()) {
                const auto p = ToPath(*to_pre);
                if (!p || !CheckLocalScene(*p, with_target, open, "pregrasp", planning, fast_why)) {
                  if (fast_why.empty()) fast_why = "pregrasp without arm joints";
                }
              }
              if (fast_why.empty()) {
                fast_planned = true;
              } else {
                to_pre.reset();
              }
            }
          }
          if (!to_pre) {
            if (const auto abort_reason = planning(); !abort_reason.empty()) return fail(abort_reason);
            to_pre = Plan(*start, c.pre[k], with_target, planning, why);
          }
          if (!to_pre) {
            reject("pregrasp " + std::to_string(k) + " plan: " + why);
            if (const auto abort_reason = planning(); !abort_reason.empty()) return fail(abort_reason);
            continue;
          }
          to_grasp = PlanLocalApproach(c.pre[k], c.grasp, *scene, target, world, open, "approach", planning, why);
          if (!to_grasp) {
            reject("pregrasp " + std::to_string(k) + " approach: " + why);
            if (const auto abort_reason = planning(); !abort_reason.empty()) return fail(abort_reason);
            continue;
          }
          pre_goal = c.pre[k];
          to_pre_fast = fast_planned;
        }
        if (const auto abort_reason = planning(); !abort_reason.empty()) return fail(abort_reason);
        if (!to_grasp) continue;
        to_lift = Plan(c.grasp, c.lift, *scene, planning, why);
        if (to_lift) why = SweptHeld(*to_lift, c.grasp, target, world);
        if (!to_lift || !why.empty()) {
          to_lift.reset();
          reject("lift: " + why);
          if (const auto abort_reason = planning(); !abort_reason.empty()) return fail(abort_reason);
          continue;
        }
        chosen = &c;
        chosen_group = &g;
      }
      if (chosen) break;
    }
    if (!chosen) {
      return fail("collision-aware planning failed over " + std::to_string(total_planned) + " candidates, last " +
                  last_reason);
    }
    const Point chosen_point = chosen_group->point;
    const Grip chosen_grip = chosen_group->grip;
    RCLCPP_INFO(get_logger(),
                "grasp: selected %s candidate (offset %+.1f mm, point (%.4f, %.4f, %.4f) m / z %.1f mm) pitch %.2f "
                "depth %.1f mm",
                chosen_group->label.c_str(), chosen_group->offset * 1e3, chosen_point.x, chosen_point.y,
                chosen_point.z, chosen_point.z * 1e3, chosen->pitch, chosen->depth * 1e3);
    result->pitch = chosen->pitch;
    result->joints.assign(chosen->grasp.begin(), chosen->grasp.end());
    result->tool.header.frame_id = base_frame_;
    result->tool.pose = ToolPose(chosen->grasp);

    const auto moving = guard(-kInf);
    stage("open gripper");
    {
      const auto here = NextArm();
      const auto fingers = NextFinger();
      if (!here || !fingers) return fail("no fresh joint states before opening, gripper not closed");
      if (!Clear(*here, std::max(open, *fingers), target)) {
        return fail("opening the gripper here would touch the target or the floor, gripper not closed");
      }
    }
    const auto opened = MoveGripper(open, moving, why);
    if (!opened) return fail(why);
    const double finger = *opened;
    if (const Margin m = Clearance(pre_goal, finger, target); m.gap < 0.0) {
      return fail("measured opening " + Format("%.1f mm", finger * 1e3) + ": pregrasp " + Text(m) +
                  ", gripper not closed");
    }
    if (const Margin m = Clearance(chosen->grasp, finger, target); m.gap < 0.0) {
      return fail("measured opening " + Format("%.1f mm", finger * 1e3) + ": grasp " + Text(m) +
                  ", gripper not closed");
    }
    if (why = ValidateLocalTrajectory(*to_grasp, pre_goal, chosen->grasp, finger, target, world, "approach");
        !why.empty()) {
      return fail("measured opening " + Format("%.1f mm", finger * 1e3) + ": " + why + ", gripper not closed");
    }
    stage("pregrasp");
    std::optional<Joints> pre_actual;
    if (to_pre_fast) {
      bool fallback_slow = false;
      pre_actual = ExecuteTransitToRest(*to_pre, pre_goal, with_target, world_with_target, finger, true, "pregrasp",
                                        moving, fallback_slow, why);
      if (!pre_actual && fallback_slow) {
        const auto pre_start = NextArm();
        if (!pre_start) return fail("no fresh arm joint states");
        to_pre = Plan(*pre_start, pre_goal, with_target, moving, why);
        if (to_pre && (why = Swept(*to_pre, world_with_target, finger, true, "pregrasp")).empty()) {
          const auto path = ToPath(*to_pre);
          if (path && CheckLocalScene(*path, with_target, finger, "pregrasp", moving, why)) {
            pre_actual = ExecuteToRest(*to_pre, pre_goal, "pregrasp", moving, why);
          }
        }
      }
    } else {
      pre_actual = ExecuteToRest(*to_pre, pre_goal, "pregrasp", moving, why);
    }
    if (!pre_actual) return fail(why);
    Aim aim{chosen->pitch, chosen->depth, 0.0};
    Joints approach_goal = chosen->grasp;
    Trajectory approach_traj;
    Point bias{};
    double pitch_bias = 0.0;
    if (!PlanPregraspFeedforward(pre_goal, *pre_actual, chosen_point, aim, chosen_grip, *scene, target, world, finger,
                                 moving, approach_goal, approach_traj, bias, pitch_bias, why)) {
      return fail("pregrasp feedforward approach failed, gripper not closed: " + why);
    }
    const auto pre_now = NextArm();
    if (!pre_now || MaxDiff(*pre_now, *pre_actual) > align_drift_) {
      return fail("arm moved while replanning approach, gripper not closed");
    }
    stage("approach");
    const auto approach_actual = ExecuteLocalApproach(approach_traj, approach_goal, "approach", moving, why);
    if (!approach_actual) return fail(why);
    const Miss residual = Measure(*approach_actual, Want(chosen_point, aim), aim.pitch);
    RCLCPP_INFO(get_logger(), "grasp: approach arrived with residual %s (applied feedforward %s)",
                Describe(residual).c_str(), Correction(chosen_point, bias, pitch_bias).c_str());
    stage("align");
    RCLCPP_INFO(get_logger(),
                "grasp: align target %.1f mm back from point (%.4f, %.4f, %.4f) m (offset %+.1f mm) at pitch %.3f "
                "rad, fingers %.1f mm",
                aim.depth * 1e3, chosen_point.x, chosen_point.y, chosen_point.z, chosen_group->offset * 1e3,
                aim.pitch, finger * 1e3);
    const auto achieved =
        Align(chosen_point, aim, *scene, target, world, chosen_grip, finger, moving, bias, pitch_bias, why);
    const auto fail_open = [&](const std::string& reason) {
      std::string retreat;
      if (RetreatFromPreclose(*handle, id, target, retreat)) return fail(reason + "; open pads clear");
      return fail(reason + (retreat.empty() ? "" : "; open-hand retreat: " + retreat));
    };
    if (!achieved) return fail_open("pre-close alignment rejected, gripper not closed: " + why);
    const Point want = Want(chosen_point, aim);
    result->pitch = aim.pitch;
    const auto lift_goal = Command(Add(want, {0.0, 0.0, lift}), aim.pitch, bias, pitch_bias);
    if (!lift_goal) return fail_open("corrected lift pose outside the joint limits, gripper not closed");
    if (const Margin m = Clearance(*lift_goal, finger, {}); m.gap < 0.0) {
      return fail_open("corrected lift pose " + Text(m) + ", gripper not closed");
    }
    to_lift = Plan(*achieved, *lift_goal, *scene, moving, why);
    if (to_lift && !(why = SweptHeld(*to_lift, *achieved, target, world)).empty()) to_lift.reset();
    if (!to_lift && moving().empty()) {
      const std::string direct_why = why;
      RCLCPP_INFO(get_logger(), "grasp: direct corrected lift rejected (%s), trying monotonic lift-off via fallback",
                  direct_why.c_str());
      const Tool measured_tool = arm_.Forward(*achieved);
      const Tool goal_tool = arm_.Forward(*lift_goal);
      const double max_dz = std::min(lift, goal_tool.position.z - measured_tool.position.z) - 0.002;
      std::vector<double> dz_candidates;
      for (double dz : {0.015, 0.030}) {
        if (dz > 0.002 && dz <= max_dz) dz_candidates.push_back(dz);
      }
      if (dz_candidates.empty() && max_dz > 0.004) dz_candidates.push_back(0.5 * (max_dz + 0.002));
      std::vector<std::pair<std::string, Joints>> waypoints;
      std::string skip_why;
      for (double dz : dz_candidates) {
        const auto q_mid = arm_.Solve(
            {measured_tool.position.x, measured_tool.position.y, measured_tool.position.z + dz}, measured_tool.pitch);
        const std::string label = Format("lift-off +%d mm", static_cast<int>(std::lround(dz * 1e3)));
        if (!q_mid) {
          skip_why += (skip_why.empty() ? "" : "; ") + label + ": outside joint limits";
          continue;
        }
        if (const Margin m = Clearance(*q_mid, finger, {}); m.gap < 0.0) {
          skip_why += (skip_why.empty() ? "" : "; ") + label + ": " + Text(m);
          continue;
        }
        waypoints.push_back({label, *q_mid});
      }
      std::string chosen_via, via_why;
      to_lift = PlanVia(*achieved, *lift_goal, waypoints, *scene,
                        [&](const Trajectory& t) { return SweptHeld(t, *achieved, target, world); }, moving,
                        "corrected lift", chosen_via, via_why);
      if (to_lift) {
        RCLCPP_INFO(get_logger(), "grasp: corrected lift using %s (direct rejected: %s)", chosen_via.c_str(),
                    direct_why.c_str());
      } else if (const std::string abort_why = moving(); !abort_why.empty()) {
        why = abort_why;
      } else {
        std::string all_via = skip_why;
        if (!via_why.empty()) all_via += (all_via.empty() ? "" : "; ") + via_why;
        why = direct_why + (all_via.empty() ? "" : " (via fallback: " + all_via + ")");
      }
    }
    if (!to_lift) return fail_open("corrected lift rejected, gripper not closed: " + why);
    const auto reached = NextArm();
    if (!reached || MaxDiff(*reached, *achieved) > align_drift_ || Excess(Measure(*reached, want, aim.pitch)) > 1.0) {
      return fail_open("arm left the aligned grasp while planning the lift, gripper not closed");
    }
    if (why = YawFits(chosen_grip, *reached, finger); !why.empty()) return fail_open("gripper not closed: " + why);
    const Miss final_miss = Measure(*reached, want, aim.pitch);
    result->joints.assign(reached->begin(), reached->end());
    result->tool.pose = ToolPose(*reached);
    ClearSurveyedStatic();
    stage("close");
    const auto closed = MoveGripper(close, moving, why);
    RCLCPP_INFO(get_logger(), "grasp: closed once at %s, gripper %s (expected %.1f mm)",
                Describe(final_miss).c_str(), closed ? Mm(*closed).c_str() : why.c_str(), contact * 1e3);
    if (!closed) return fail(why);
    result->gripper = *closed;
    if (*closed < contact - hold_tolerance_) return fail("gripper closed empty at " + Mm(*closed));
    if (*closed > contact + hold_tolerance_) {
      return fail("gripper stopped at " + Mm(*closed) + ", expected " + Mm(contact) + " on the " +
                  Mm(grip->contact_width) + " part: blocked or wrong contact");
    }
    stage("lift");
    const auto hold_guard = guard(contact - hold_tolerance_);
    const auto lifted = ExecuteToRest(*to_lift, *lift_goal, "lift", hold_guard, why);
    if (!lifted) return fail(why);
    const double want_z = want.z + lift;
    const double lift_tol = std::min(kLiftTolerance, std::max(0.0, 0.5 * lift));
    double lift_z = arm_.Forward(*lifted).position.z;
    const tf2::Transform grasp_inv = ToolTf(*reached).inverse();
    double extra_z = 0.0;
    int attempts = 0;
    for (int attempt = 0; attempt < kMaxLiftCorrections && lift_z < want_z - lift_tol; ++attempt) {
      if (why = hold_guard(); !why.empty()) return fail(why);
      const auto start_q = NextArm();
      if (!start_q) return fail("no fresh arm joint states");
      lift_z = arm_.Forward(*start_q).position.z;
      if (lift_z >= want_z - lift_tol) break;
      const double step = std::min(kMaxLiftCorrection - extra_z, want_z - lift_z);
      if (step <= 1e-4) break;
      std::optional<Joints> corr_goal;
      double used_step = 0.0;
      for (double scale : {1.0, 0.5}) {
        const double cand_step = scale * step;
        if (cand_step <= 1e-4) continue;
        const auto q = Command(Add(want, {0.0, 0.0, lift + extra_z + cand_step}), aim.pitch, bias, pitch_bias);
        if (!q) {
          why = "lift correction outside joint or pitch limits";
          continue;
        }
        if (const Margin m = Clearance(*q, finger, {}); m.gap < 0.0) {
          why = "lift correction " + Text(m);
          continue;
        }
        corr_goal = q;
        used_step = cand_step;
        break;
      }
      if (!corr_goal) {
        RCLCPP_WARN(get_logger(), "grasp: lift correction %d/%d rejected: %s", attempt + 1, kMaxLiftCorrections,
                    why.c_str());
        break;
      }
      extra_z += used_step;
      RCLCPP_INFO(get_logger(),
                  "grasp: lift settled at z %.1f mm (want %.1f mm, residual %.1f mm), correction %d/%d +%.1f mm "
                  "(total +%.1f mm)",
                  lift_z * 1e3, want_z * 1e3, (want_z - lift_z) * 1e3, attempt + 1, kMaxLiftCorrections,
                  used_step * 1e3, extra_z * 1e3);
      auto corr_traj = Plan(*start_q, *corr_goal, *scene, hold_guard, why);
      if (corr_traj) {
        const tf2::Transform shift = ToolTf(*start_q) * grasp_inv;
        std::vector<Solid> held_target = target;
        for (auto& s : held_target) s.pose = shift * s.pose;
        if (!(why = SweptHeld(*corr_traj, *start_q, held_target, world)).empty()) corr_traj.reset();
      }
      if (!corr_traj) {
        if (const std::string abort_why = hold_guard(); !abort_why.empty()) return fail(abort_why);
        RCLCPP_WARN(get_logger(), "grasp: lift correction %d/%d rejected: %s", attempt + 1, kMaxLiftCorrections,
                    why.c_str());
        break;
      }
      const auto moved =
          ExecuteToRest(*corr_traj, *corr_goal, Format("lift correction %d", attempt + 1), hold_guard, why);
      if (!moved) return fail(why);
      ++attempts;
      lift_z = arm_.Forward(*moved).position.z;
    }
    RCLCPP_INFO(get_logger(), "grasp: lift endpoint z %.1f mm (want %.1f mm, tol %.1f mm) after %d correction(s)",
                lift_z * 1e3, want_z * 1e3, lift_tol * 1e3, attempts);
    if (lift_z < want_z - lift_tol) {
      return fail(Format("lift settled %.1f mm below intended height (%.1f mm vs %.1f mm)",
                         (want_z - lift_z) * 1e3, lift_z * 1e3, want_z * 1e3));
    }
    if (why = hold_guard(); !why.empty()) return fail(why);
    const auto held = NextFinger();
    if (!held || *held < contact - hold_tolerance_) return fail("object slipped out during the lift");
    const auto lifted_now = NextArm();
    {
      std::lock_guard lock(mutex_);
      HeldObject obj;
      obj.object_id = id;
      obj.rel_solids = RelativeSolids(ToolTf(*reached), target);
      obj.contact_finger = contact;
      obj.min_finger = contact - hold_tolerance_;
      obj.grasp_finger = *held;
      obj.lift_joints = lifted_now ? *lifted_now : *lifted;
      held_ = std::move(obj);
      const std::string source = Source(id);
      if (Known(source)) vacated_.insert(source);
      placed_.erase(source);
    }

    PublishItems();
    result->gripper = *held;
    result->success = true;
    result->message = "grasped and lifted " + id;
    handle->succeed(result);
    finish();
  }

  std::string base_frame_;
  std::string world_frame_;
  std::string group_;
  std::string planner_name_;
  std::string arm_name_;
  std::string gripper_name_;
  LocalScene local_scene_;
  Joints joint_lower_;
  Joints joint_upper_;
  Arm arm_;
  double pitch_min_, pitch_max_, pitch_step_, pitch_pref_;
  int64_t max_candidates_, fallback_candidates_;
  bool survey_;
  double survey_uncertainty_, survey_yaw_uncertainty_, survey_max_shift_, square_tolerance_;
  std::string observe_name_;
  double pre_distance_, pre_lift_, lift_, floor_clearance_, floor_tolerance_, depth_step_, pad_cover_;
  std::vector<double> pre_alternatives_, servo_reserve_;
  double contact_margin_, held_margin_, sweep_step_, cover_step_, max_misalign_;
  std::vector<double> grasp_depths_;
  double pad_offset_, squeeze_, open_margin_, min_clearance_, hold_tolerance_, gripper_open_, gripper_closed_,
      gripper_time_;
  double reach_pref_, scene_radius_, plan_time_, velocity_scale_, acceleration_scale_, timeout_scale_;
  double transit_velocity_scale_, transit_acceleration_scale_, transit_prediction_lead_, transit_prediction_horizon_,
      transit_prediction_max_age_;
  double settle_tolerance_, start_delay_, state_timeout_, terminal_velocity_tolerance_, terminal_displacement_tolerance_;
  double base_speed_, base_turn_, base_drift_, base_drift_yaw_;
  double align_tolerance_, align_pitch_tolerance_, align_max_correction_, align_max_pitch_correction_, align_drift_;
  double align_max_shift_, align_max_pitch_shift_;
  double rest_window_, rest_spread_, rest_tolerance_;
  int64_t align_iterations_;
  std::vector<Box> world_;
  std::map<std::string, Box> obstacle_variants_;

  std::mutex mutex_;
  std::condition_variable state_cv_;
  Joints arm_q_{};
  Joints arm_v_{};
  double arm_msg_age_ = 0.0;
  bool arm_vel_valid_ = false;
  double finger_ = 0.0;
  uint64_t arm_seq_ = 0;
  uint64_t finger_seq_ = 0;
  Clock::time_point arm_stamp_;
  Clock::time_point finger_stamp_;
  Base base_;
  std::optional<Base> anchor_;
  std::optional<MeasuredSource> measured_;
  rclcpp::Publisher<moveit_msgs::msg::PlanningSceneWorld>::SharedPtr nav_items_;
  std::optional<HeldObject> held_;
  std::optional<std::string> sim_obstacle_;
  std::map<std::string, CollisionObject> obstacles_;
  std::set<std::string> vacated_;
  std::map<std::string, std::string> stand_in_;
  std::map<std::string, std::vector<CollisionObject>> placed_;
  std::atomic<bool> busy_{false};

  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<tf2_ros::TransformListener> listener_;
  rclcpp::CallbackGroup::SharedPtr group_cb_;
  rclcpp_action::Client<MoveGroup>::SharedPtr planner_;
  rclcpp_action::Client<Follow>::SharedPtr arm_client_;
  rclcpp_action::Client<Follow>::SharedPtr gripper_client_;
  rclcpp::Client<Observe>::SharedPtr observe_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<CollisionObject>::SharedPtr obstacles_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sim_obstacle_sub_;
  rclcpp::Service<Reach>::SharedPtr reach_srv_;
  rclcpp::Service<SortArm>::SharedPtr sort_arm_srv_;
  rclcpp_action::Server<Grasp>::SharedPtr grasp_srv_;
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<astra::GraspServer>(rclcpp::NodeOptions());
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
