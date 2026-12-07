#include "arena_config.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "astra_interfaces/action/grasp.hpp"
#include "astra_interfaces/srv/inspect.hpp"
#include "astra_interfaces/srv/reach.hpp"
#include "astra_interfaces/srv/sort_arm.hpp"
#include "astra_interfaces/srv/visual_step.hpp"
#include "geometry_msgs/msg/polygon.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_msgs/action/back_up.hpp"
#include "nav2_msgs/action/compute_path_to_pose.hpp"
#include "nav2_msgs/action/drive_on_heading.hpp"
#include "nav2_msgs/action/follow_path.hpp"
#include "nav2_msgs/action/spin.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace astra {

using namespace std::chrono_literals;
using BackUp = nav2_msgs::action::BackUp;
using CameraInfo = sensor_msgs::msg::CameraInfo;
using Clock = std::chrono::steady_clock;
using ComputePath = nav2_msgs::action::ComputePathToPose;
using DriveOnHeading = nav2_msgs::action::DriveOnHeading;
using FollowPath = nav2_msgs::action::FollowPath;
using Grasp = astra_interfaces::action::Grasp;
using Image = sensor_msgs::msg::Image;
using CheckReach = astra_interfaces::srv::Reach;
using Inspect = astra_interfaces::srv::Inspect;
using Path = nav_msgs::msg::Path;
using PointStamped = geometry_msgs::msg::PointStamped;
using PoseStamped = geometry_msgs::msg::PoseStamped;
using SortArm = astra_interfaces::srv::SortArm;
using Spin = nav2_msgs::action::Spin;
using VisualStep = astra_interfaces::srv::VisualStep;
using Guard = std::function<bool(std::string&)>;

constexpr double kShoulderOffsetX = -0.080;
constexpr double kBinHalfDepth = 0.098;
constexpr double kBodyMargin = 0.010;
constexpr double kGraspItemMargin = 0.015;
constexpr double kMinFinger = -0.003;
constexpr double kMaxFinger = 0.0229;
const std::array<std::string, 4> kArmJoints = {"joint1", "joint2", "joint3", "joint4"};
const std::array<double, 4> kStowArm = {0.0, -1.7191, 1.2303, 0.7583};
constexpr double kStowTolerance = 0.05;
const std::string kGripperJoint = "gripper_left_joint";
const std::string kToolFrame = "end_effector_link";

using P2 = std::array<double, 2>;

struct Ball {
  tf2::Vector3 c;
  double r;
};

struct Block {
  tf2::Vector3 c;
  tf2::Vector3 half;
};

struct LinkShape {
  std::string frame;
  std::vector<Ball> balls;
  std::vector<Block> blocks;
};

const std::vector<LinkShape>& BodyShapes() {
  static const std::vector<LinkShape> shapes = {
      {"link2", {{{0.0, 0.0, 0.02}, 0.024}, {{0.0, 0.0, 0.045}, 0.024}}, {}},
      {"link3",
       {{{0.0, 0.0, 0.0}, 0.024},
        {{0.005, 0.0, 0.03}, 0.022},
        {{0.01, 0.0, 0.055}, 0.022},
        {{0.015, 0.0, 0.08}, 0.022},
        {{0.02, 0.0, 0.105}, 0.022},
        {{0.024, 0.0, 0.128}, 0.024}},
       {}},
      {"link4",
       {{{0.03, 0.0, 0.0}, 0.022}, {{0.06, 0.0, 0.0}, 0.022}, {{0.09, 0.0, 0.0}, 0.022}, {{0.12, 0.0, 0.0}, 0.022}},
       {}},
      {"link5", {{{0.0, 0.0, 0.0}, 0.029}, {{0.03, 0.0, 0.0}, 0.029}, {{0.06, 0.0, 0.0}, 0.029}}, {}},
      {"wrist_bracket", {{{0.027, 0.0, 0.055}, 0.02}}, {}},
      {"camera_link", {}, {{{-0.008225, -0.0175, 0.0}, {0.017525, 0.05, 0.0175}}}},
      {"gripper_left_link",
       {},
       {{{0.0441, -0.0058, 0.0}, {0.0208, 0.0054, 0.012}},
        {{0.01, -0.002, 0.0}, {0.005, 0.015, 0.019}},
        {{0.01915, -0.0011, 0.0}, {0.00415, 0.0114, 0.0173}}}},
      {"gripper_right_link",
       {},
       {{{0.0441, 0.0058, 0.0}, {0.0208, 0.0054, 0.012}},
        {{0.01, 0.002, 0.0}, {0.005, 0.015, 0.019}},
        {{0.01915, 0.0011, 0.0}, {0.00415, 0.0114, 0.0173}}}},
      {kToolFrame, {{{0.0, 0.0, 0.0}, 0.005}}, {}},
  };
  return shapes;
}

const std::vector<P2>& ChassisOutline() {
  static const std::vector<P2> outline = {{-0.206, -0.144}, {-0.047, -0.156}, {0.047, -0.156}, {0.084, -0.144},
                                          {0.095, -0.040},  {0.095, 0.040},   {0.084, 0.144},  {0.047, 0.156},
                                          {-0.047, 0.156},  {-0.206, 0.144}};
  return outline;
}

const std::vector<P2>& StowRearOutline() {
  static const std::vector<P2> outline = {{-0.245, -0.065}, {-0.245, 0.065}};
  return outline;
}

struct ItemPart {
  double sx, sy, z0, z1;
};

std::vector<ItemPart> ItemParts(const std::string& kind) {
  if (kind == "can") return {{0.053, 0.053, 0.0, 0.134}};
  if (kind == "pet") return {{0.065, 0.065, 0.0, 0.160}, {0.044, 0.044, 0.160, 0.175}, {0.030, 0.030, 0.175, 0.210}};
  if (kind == "paper") {
    constexpr double kScale = 40.0 / 55.0;
    return {{0.055 * kScale, 0.055 * kScale, 0.0, 0.095 * kScale}};
  }
  return {};
}

std::vector<tf2::Vector3> ItemCloud(const std::string& kind, double margin) {
  std::vector<tf2::Vector3> out;
  const bool round = kind != "paper";
  for (const auto& p : ItemParts(kind)) {
    for (const double z : {p.z0 - margin, p.z1 + margin}) {
      if (round) {
        const double r = (0.5 * std::max(p.sx, p.sy) + margin) / std::cos(std::numbers::pi / 8.0);
        for (int i = 0; i < 8; ++i) {
          const double a = i * std::numbers::pi / 4.0;
          out.emplace_back(r * std::cos(a), r * std::sin(a), z);
        }
      } else {
        for (const double sx : {-1.0, 1.0}) {
          for (const double sy : {-1.0, 1.0}) {
            out.emplace_back(sx * (0.5 * p.sx + margin), sy * (0.5 * p.sy + margin), z);
          }
        }
      }
    }
  }
  return out;
}

double ItemBound(const std::string& kind) {
  double width = 0.0;
  double height = 0.0;
  for (const auto& p : ItemParts(kind)) {
    width = std::max({width, p.sx, p.sy});
    height = std::max(height, p.z1);
  }
  return std::hypot(width, height) + kBodyMargin;
}

void AddDisc(std::vector<P2>& pts, double x, double y, double r) {
  const double R = r / std::cos(std::numbers::pi / 8.0);
  for (int i = 0; i < 8; ++i) {
    const double a = i * std::numbers::pi / 4.0;
    pts.push_back({x + R * std::cos(a), y + R * std::sin(a)});
  }
}

std::vector<P2> ConvexHull(std::vector<P2> pts) {
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  if (pts.size() < 3) return pts;
  const auto cross = [](const P2& o, const P2& a, const P2& b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  };
  std::vector<P2> h(2 * pts.size());
  size_t k = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 1e-7) --k;
    h[k++] = pts[i];
  }
  for (size_t i = pts.size() - 1, t = k + 1; i-- > 0;) {
    while (k >= t && cross(h[k - 2], h[k - 1], pts[i]) <= 1e-7) --k;
    h[k++] = pts[i];
  }
  h.resize(k - 1);
  return h;
}

std::vector<double> Sides(const std::vector<P2>& poly) {
  std::vector<double> out;
  for (size_t i = 0; i < poly.size(); ++i) {
    const auto& a = poly[i];
    const auto& b = poly[(i + 1) % poly.size()];
    out.push_back(std::hypot(b[0] - a[0], b[1] - a[1]));
  }
  return out;
}

bool SameSides(const std::vector<double>& seen, const std::vector<double>& want, double tol) {
  const size_t n = want.size();
  if (n < 3 || seen.size() != n) return false;
  for (size_t k = 0; k < n; ++k) {
    bool fwd = true;
    bool rev = true;
    for (size_t i = 0; i < n && (fwd || rev); ++i) {
      fwd = fwd && std::abs(seen[(k + i) % n] - want[i]) <= tol;
      rev = rev && std::abs(seen[(k + n - i) % n] - want[i]) <= tol;
    }
    if (fwd || rev) return true;
  }
  return false;
}

std::vector<P2> Padded(const std::vector<P2>& poly, double padding) {
  const auto sign0 = [](double v) { return v < 0.0 ? -1.0 : (v > 0.0 ? 1.0 : 0.0); };
  std::vector<P2> out;
  for (const auto& p : poly) {
    const double x = static_cast<float>(p[0]);
    const double y = static_cast<float>(p[1]);
    out.push_back({x + sign0(x) * padding, y + sign0(y) * padding});
  }
  return out;
}

enum class Outcome { kOk, kFailed, kCanceled, kPending };
enum class Hold { kEmpty, kHeld, kSuspect, kPending };
enum class ArmPose { kUnknown, kStowed, kLook };

struct OdomState {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  double wz = 0.0;
  Clock::time_point stamp;
  bool valid = false;
};

struct JointSnapshot {
  std::array<double, 4> arm{};
  double finger = 0.0;
  bool arm_valid = false;
  bool finger_valid = false;
  Clock::time_point arm_stamp;
  Clock::time_point finger_stamp;
};

struct Camera {
  std::string name;
  Image::ConstSharedPtr depth;
  CameraInfo::ConstSharedPtr depth_info;
  CameraInfo::ConstSharedPtr rgb_info;
  rclcpp::Subscription<Image>::SharedPtr depth_sub;
  rclcpp::Subscription<CameraInfo>::SharedPtr depth_info_sub;
  rclcpp::Subscription<CameraInfo>::SharedPtr rgb_info_sub;
};

struct BinObservation {
  std::string kind;
  int32_t tag_id = -1;
  double cx = 0.0;
  double cy = 0.0;
  double nx = 1.0;
  double ny = 0.0;
  double tz = 0.0;
};

struct Placement {
  BinObservation bin;
  std::string object_id;
  bool verified = false;
};

struct LateRelease {
  std::shared_future<SortArm::Response::SharedPtr> future;
  std::string held_id;
  bool floor = false;
  BinObservation bin;
  std::optional<Clock::time_point> ready_at;
};

struct Scene {
  std::optional<PointStamped> target;
  Hold hold = Hold::kEmpty;
  std::string held_kind;
  std::string held_id;
  double min_finger = kMinFinger;
  std::vector<tf2::Vector3> held_cloud;
  bool restore_unconfirmed = false;
  ArmPose arm = ArmPose::kUnknown;
  std::optional<BinObservation> bin;
  std::string bin_for;
  std::vector<Placement> placements;
  uint8_t deposited = 0;
  uint32_t next_id = 1;
  std::optional<LateRelease> late;
};

struct BusyGuard {
  std::atomic<bool>& flag;
  ~BusyGuard() { flag = false; }
};

double YawOf(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

geometry_msgs::msg::Quaternion OrientationOf(double yaw) {
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  return tf2::toMsg(q);
}

PoseStamped MakePose(const std::string& frame, const rclcpp::Time& stamp, double x, double y, double z, double yaw) {
  PoseStamped msg;
  msg.header.frame_id = frame;
  msg.header.stamp = stamp;
  msg.pose.position.x = x;
  msg.pose.position.y = y;
  msg.pose.position.z = z;
  msg.pose.orientation = OrientationOf(yaw);
  return msg;
}

PointStamped MakePoint(const std::string& frame, const rclcpp::Time& stamp, double x, double y, double z) {
  PointStamped msg;
  msg.header.frame_id = frame;
  msg.header.stamp = stamp;
  msg.point.x = x;
  msg.point.y = y;
  msg.point.z = z;
  return msg;
}

double PathLength(const Path& path) {
  double total = 0.0;
  for (size_t i = 1; i < path.poses.size(); ++i) {
    const auto& a = path.poses[i - 1].pose.position;
    const auto& b = path.poses[i].pose.position;
    total += std::hypot(b.x - a.x, b.y - a.y);
  }
  return total;
}

int32_t TagForKind(const std::string& kind) {
  if (kind == "can") return 30;
  if (kind == "pet") return 31;
  if (kind == "paper") return 32;
  return -1;
}

bool InArmReach(const Pose2D& base, double x, double y) {
  const double sx = base.x + kShoulderOffsetX * std::cos(base.yaw);
  const double sy = base.y + kShoulderOffsetX * std::sin(base.yaw);
  const double reach = std::hypot(x - sx, y - sy);
  const double azimuth = std::abs(NormalizeAngle(std::atan2(y - sy, x - sx) - base.yaw));
  return reach >= 0.20 && reach <= 0.265 && azimuth <= 0.18;
}

Pose2D Facing(double tx, double ty, double bearing, double dist) {
  return {tx + dist * std::cos(bearing), ty + dist * std::sin(bearing), NormalizeAngle(bearing + std::numbers::pi)};
}

Pose2D BinDock(const BinObservation& bin, double dist) {
  return {bin.cx + dist * bin.nx, bin.cy + dist * bin.ny, std::atan2(-bin.ny, -bin.nx)};
}

std::optional<double> DepthAt(const Image& img, int u, int v) {
  const bool f32 = img.encoding == "32FC1";
  const bool u16 = img.encoding == "16UC1" || img.encoding == "mono16";
  if (!f32 && !u16) return std::nullopt;
  const size_t bytes = f32 ? 4 : 2;
  std::vector<double> vals;
  for (int dv = -2; dv <= 2; ++dv) {
    for (int du = -2; du <= 2; ++du) {
      const int x = u + du;
      const int y = v + dv;
      if (x < 0 || y < 0 || x >= static_cast<int>(img.width) || y >= static_cast<int>(img.height)) continue;
      const size_t off = static_cast<size_t>(y) * img.step + static_cast<size_t>(x) * bytes;
      if (off + bytes > img.data.size()) continue;
      double d = 0.0;
      if (f32) {
        float f = 0.0f;
        std::memcpy(&f, &img.data[off], 4);
        d = f;
      } else {
        uint16_t mm = 0;
        std::memcpy(&mm, &img.data[off], 2);
        d = mm * 0.001;
      }
      if (std::isfinite(d) && d > 0.0) vals.push_back(d);
    }
  }
  if (vals.size() < 8) return std::nullopt;
  std::sort(vals.begin(), vals.end());
  if (vals[vals.size() * 3 / 4] - vals[vals.size() / 4] > 0.03) return std::nullopt;
  return vals[vals.size() / 2];
}

std::optional<tf2::Vector3> Deproject(const CameraInfo& info, double u, double v, double z) {
  const double fx = info.k[0];
  const double fy = info.k[4];
  if (fx <= 0.0 || fy <= 0.0) return std::nullopt;
  const bool plumb = info.distortion_model == "plumb_bob" && info.d.size() >= 5;
  const bool rational = info.distortion_model == "rational_polynomial" && info.d.size() >= 8;
  const bool distorted = std::any_of(info.d.begin(), info.d.end(), [](double c) { return c != 0.0; });
  if (distorted && !plumb && !rational) return std::nullopt;
  std::array<double, 8> k{};
  for (size_t i = 0; distorted && i < (plumb ? 5u : 8u); ++i) k[i] = info.d[i];
  const double x0 = (u - info.k[2]) / fx;
  const double y0 = (v - info.k[5]) / fy;
  double x = x0;
  double y = y0;
  for (int i = 0; distorted && i < 10; ++i) {
    const double r2 = x * x + y * y;
    const double radial = (1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]))) / (1.0 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])));
    const double dx = 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x);
    const double dy = k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y;
    x = (x0 - dx) / radial;
    y = (y0 - dy) / radial;
  }
  return tf2::Vector3(x * z, y * z, z);
}

std::string Prefix(Outcome o) {
  switch (o) {
    case Outcome::kOk:
      return "ok: ";
    case Outcome::kCanceled:
      return "canceled: ";
    case Outcome::kPending:
      return "pending: ";
    default:
      return "failed: ";
  }
}

std::string HoldingLabel(const Scene& s) {
  switch (s.hold) {
    case Hold::kHeld:
      return s.held_kind;
    case Hold::kSuspect:
      return "suspect:" + s.held_kind;
    case Hold::kPending:
      return "pending:" + s.held_kind;
    default:
      return "";
  }
}

std::string Fixed(double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", v);
  return buf;
}

class VisualStepNode : public rclcpp::Node {
 public:
  explicit VisualStepNode(const rclcpp::NodeOptions& options)
      : Node("visual_step", options),
        global_frame_(declare_parameter("global_frame", std::string("map"))),
        base_frame_(declare_parameter("base_frame", std::string("base_footprint"))),
        planner_id_(declare_parameter("planner_id", std::string("GridBased"))),
        controller_id_(declare_parameter("controller_id", std::string("SortPath"))),
        goal_checker_id_(declare_parameter("goal_checker_id", std::string("manipulation_goal_checker"))),
        progress_checker_id_(declare_parameter("progress_checker_id", std::string("progress_checker"))),
        path_handler_id_(declare_parameter("path_handler_id", std::string("PathHandler"))),
        state_timeout_(declare_parameter("state_timeout", 0.5)),
        hold_speed_limit_(declare_parameter("hold_speed_limit", 0.01)),
        hold_turn_limit_(declare_parameter("hold_turn_limit", 0.03)),
        hold_drift_limit_(declare_parameter("hold_drift_limit", 0.01)),
        hold_drift_yaw_limit_(declare_parameter("hold_drift_yaw_limit", 0.02)),
        bin_dock_offset_(declare_parameter("bin_dock_offset", 0.23)),
        bin_tag_depth_offset_(declare_parameter("bin_tag_depth_offset", 0.0945)),
        max_scan_turn_(declare_parameter("max_scan_turn", std::numbers::pi)),
        max_advance_(declare_parameter("max_advance", 0.5)),
        max_backup_(declare_parameter("max_backup", 0.3)),
        advance_speed_(declare_parameter("advance_speed", 0.14)),
        held_speed_(declare_parameter("held_speed", 0.05)),
        close_approach_speed_(declare_parameter("close_approach_speed", 0.08)),
        turn_speed_(declare_parameter("turn_speed", 0.6)),
        max_path_length_(declare_parameter("max_path_length", 3.0)),
        max_target_range_(declare_parameter("max_target_range", 2.5)),
        max_view_orbit_(declare_parameter("max_view_orbit", 1.2)),
        min_view_radius_(declare_parameter("min_view_radius", 0.25)),
        max_view_radius_(declare_parameter("max_view_radius", 0.8)),
        max_view_move_(declare_parameter("max_view_move", 0.9)),
        cancel_wait_(declare_parameter("cancel_wait", 5.0)),
        close_range_(declare_parameter("close_range", 0.85)),
        close_standoff_(declare_parameter("close_standoff", 0.195)),
        close_standoff_tol_(declare_parameter("close_standoff_tol", 0.015)),
        close_step_(declare_parameter("close_step", 0.15)),
        close_spin_tol_(declare_parameter("close_spin_tol", 0.04)),
        close_misalign_(declare_parameter("close_misalign", 0.22)),
        no_progress_window_(declare_parameter("no_progress_window", 10.0)),
        max_plan_attempts_(declare_parameter("max_plan_attempts", 8)),
        max_follow_attempts_(declare_parameter("max_follow_attempts", 2)),
        footprint_padding_(declare_parameter("footprint_padding", 0.01)),
        footprint_ack_timeout_(declare_parameter("footprint_ack_timeout", 5.0)),
        bin_dock_margin_(declare_parameter("bin_dock_margin", 0.02)),
        place_arm_range_(declare_parameter("place_arm_range", 0.45)),
        place_arm_azimuth_(declare_parameter("place_arm_azimuth", 0.9)),
        started_(Clock::now()) {
    const auto prior = declare_parameter("pending_object", std::string());
    const auto kind = declare_parameter("pending_kind", std::string());
    const auto xy = declare_parameter("pending_bin_xy", std::vector<double>{});
    const auto verified = declare_parameter("pending_verified", false);
    if (!prior.empty()) {
      const auto tag = TagForKind(kind);
      if (tag < 0 || xy.size() != 2 || !std::isfinite(xy[0]) || !std::isfinite(xy[1])) {
        throw std::invalid_argument("pending release requires its observed kind and bin center");
      }
      if (verified) scene_.deposited = 1;
      scene_.placements.push_back({BinObservation{kind, tag, xy[0], xy[1]}, prior, verified});
    }
    const auto restore_id = declare_parameter("restore_held_id", std::string());
    const auto restore_kind = declare_parameter("restore_held_kind", std::string());
    const auto restore_finger =
        declare_parameter("restore_min_finger", std::numeric_limits<double>::quiet_NaN());
    const auto restore_item = declare_parameter("restore_item_in_tool", std::vector<double>{});
    const auto restore_bin = declare_parameter("restore_bin_observation", std::vector<double>{});
    if (!restore_item.empty() && restore_id.empty()) {
      throw std::invalid_argument("restore_item_in_tool requires restore_held_id");
    }
    if (!restore_bin.empty() && restore_id.empty()) {
      throw std::invalid_argument("restore_bin_observation requires restore_held_id");
    }
    if (!restore_id.empty() || !restore_kind.empty() || !std::isnan(restore_finger)) {
      const std::string suffix = "_" + restore_kind;
      const std::string digits =
          restore_id.size() > 3 + suffix.size() ? restore_id.substr(3, restore_id.size() - 3 - suffix.size()) : "";
      if (TagForKind(restore_kind) < 0 || CanonicalKind(restore_kind) != restore_kind) {
        throw std::invalid_argument("restore_held_kind must be can, pet, or paper");
      }
      if (restore_id.rfind("vis", 0) != 0 || !restore_id.ends_with(suffix) || digits.empty() || digits.size() > 9 ||
          !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        throw std::invalid_argument("restore_held_id must be a visual_step id vis<N>_" + restore_kind);
      }
      if (restore_id == prior) throw std::invalid_argument("restore_held_id equals pending_object");
      if (!std::isfinite(restore_finger) || restore_finger < kMinFinger || restore_finger >= kMaxFinger) {
        throw std::invalid_argument("restore_min_finger must be the calibrated threshold in [" + Fixed(kMinFinger) +
                                    ", " + Fixed(kMaxFinger) + ")");
      }
      std::string shape = "class bound " + Fixed(ItemBound(restore_kind)) + " m";
      if (!restore_item.empty()) {

        if (restore_item.size() != 7 ||
            !std::all_of(restore_item.begin(), restore_item.end(), [](double v) { return std::isfinite(v); })) {
          throw std::invalid_argument("restore_item_in_tool must be 7 finite values x, y, z, qx, qy, qz, qw");
        }
        const tf2::Quaternion q(restore_item[3], restore_item[4], restore_item[5], restore_item[6]);
        if (std::abs(q.length() - 1.0) > 1e-3) {
          throw std::invalid_argument("restore_item_in_tool quaternion must be unit length");
        }
        const tf2::Transform rel(q.normalized(), tf2::Vector3(restore_item[0], restore_item[1], restore_item[2]));
        const tf2::Vector3 grip = rel.inverse() * tf2::Vector3(0.0, 0.0, 0.0);
        double half = 0.0;
        double top = 0.0;
        for (const auto& p : ItemParts(restore_kind)) {
          half = std::max({half, 0.5 * p.sx, 0.5 * p.sy});
          top = std::max(top, p.z1);
        }
        if (rel.getOrigin().length() > ItemBound(restore_kind) || std::hypot(grip.x(), grip.y()) > half + 0.02 ||
            grip.z() < -0.02 || grip.z() > top + 0.02) {
          throw std::invalid_argument("restore_item_in_tool offset is not a plausible grasp of a " + restore_kind +
                                      " (class bound " + Fixed(ItemBound(restore_kind)) + " m)");
        }
        for (const auto& p : ItemCloud(restore_kind, kGraspItemMargin)) scene_.held_cloud.push_back(rel * p);
        shape = "restored grasp geometry";
      }
      if (!restore_bin.empty()) {
        if (restore_bin.size() != 5 ||
            !std::all_of(restore_bin.begin(), restore_bin.end(), [](double v) { return std::isfinite(v); })) {
          throw std::invalid_argument("restore_bin_observation must be 5 finite values cx, cy, nx, ny, tz");
        }
        const double n = std::hypot(restore_bin[2], restore_bin[3]);
        if (std::abs(n - 1.0) > 1e-3) {
          throw std::invalid_argument("restore_bin_observation normal nx, ny must be unit length (got " + Fixed(n) + ")");
        }
        scene_.bin = BinObservation{restore_kind,       TagForKind(restore_kind), restore_bin[0], restore_bin[1],
                                    restore_bin[2] / n, restore_bin[3] / n,       restore_bin[4]};
        scene_.bin_for = restore_id;
        shape += ", restored tag " + std::to_string(TagForKind(restore_kind)) + " bin center (" +
                 Fixed(restore_bin[0]) + ", " + Fixed(restore_bin[1]) + ")";
      }
      scene_.hold = Hold::kHeld;
      scene_.held_id = restore_id;
      scene_.held_kind = restore_kind;
      scene_.min_finger = restore_finger;
      scene_.restore_unconfirmed = true;
      scene_.next_id = static_cast<uint32_t>(std::stoul(digits)) + 1;
      RCLCPP_WARN(get_logger(), "restored hold of %s (%s), threshold %.4f, footprint %s; awaiting fresh gripper aperture",
                  restore_id.c_str(), restore_kind.c_str(), restore_finger, shape.c_str());
    }
    RestoreVerified(declare_parameter("restore_verified_json", std::string()), prior, verified, restore_id);
    fixed_bin_radius_ = declare_parameter("fixed_bin_match_radius", 0.32);
    fixed_bin_angle_ = declare_parameter("fixed_bin_match_angle", 40.0 * std::numbers::pi / 180.0);
    if (!std::isfinite(fixed_bin_radius_) || fixed_bin_radius_ <= 0.0 || !std::isfinite(fixed_bin_angle_) ||
        fixed_bin_angle_ <= 0.0 || fixed_bin_angle_ >= std::numbers::pi / 2.0) {
      throw std::invalid_argument("fixed_bin_match_radius must be > 0 and fixed_bin_match_angle in (0, pi/2)");
    }
    const auto set_name = declare_parameter("set_name", std::string());
    const auto props_path = declare_parameter("mission_props_path", std::string());
    const auto layout_path = declare_parameter("layout_path", std::string());
    if (!set_name.empty()) {
      ArenaConfig cfg;
      std::string err;
      if (!LoadArenaConfig(props_path, layout_path, set_name, cfg, err)) {
        throw std::invalid_argument("set_name '" + set_name + "': " + err);
      }
      arena_ = std::move(cfg);
      RCLCPP_INFO(get_logger(), "known map %s: %zu fixed bins for Pi tag association", set_name.c_str(),
                  arena_->bins.size());
    } else {
      RCLCPP_INFO(get_logger(), "no set_name; unknown map mode, bins from vision only");
    }
    tf_buffer_ =std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = group_;

    for (const auto* topic : {"/local_costmap/footprint", "/global_costmap/footprint"}) {
      footprints_.push_back(create_publisher<geometry_msgs::msg::Polygon>(topic, 1));
    }
    const std::array<std::string, 2> published = {"/local_costmap/published_footprint",
                                                  "/global_costmap/published_footprint"};
    for (size_t i = 0; i < published.size(); ++i) {
      footprint_acks_.push_back(create_subscription<geometry_msgs::msg::PolygonStamped>(
          published[i], rclcpp::QoS(5),
          [this, i](geometry_msgs::msg::PolygonStamped::ConstSharedPtr m) {
            std::vector<P2> pts;
            for (const auto& p : m->polygon.points) pts.push_back({p.x, p.y});
            const auto sides = Sides(pts);
            std::lock_guard lock(state_mutex_);
            acks_[i] = {sides, Clock::now()};
          },
          sub_opts));
    }
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/odom", 10, [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { OnOdom(*m); }, sub_opts);
    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, [this](sensor_msgs::msg::JointState::ConstSharedPtr m) { OnJoints(*m); }, sub_opts);
    legacy_sub_ = create_subscription<std_msgs::msg::String>(
        declare_parameter("legacy_status_topic", std::string("/sort_mission/status")),
        rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr m) { OnLegacyStatus(m->data); }, sub_opts);

    SetupCamera(cameras_[0], "d435", "/camera/aligned_depth_to_color/image_raw",
                "/camera/aligned_depth_to_color/camera_info", "/camera/color/camera_info", sub_opts);
    SetupCamera(cameras_[1], "pi", "/pi_camera/depth/image_raw", "/pi_camera/depth/camera_info",
                "/pi_camera/camera_info", sub_opts);

    compute_client_ = rclcpp_action::create_client<ComputePath>(this, "/compute_path_to_pose", group_);
    follow_client_ = rclcpp_action::create_client<FollowPath>(this, "/follow_path", group_);
    spin_client_ = rclcpp_action::create_client<Spin>(this, "/spin", group_);
    drive_client_ = rclcpp_action::create_client<DriveOnHeading>(this, "/drive_on_heading", group_);
    backup_client_ = rclcpp_action::create_client<BackUp>(this, "/backup", group_);
    grasp_client_ = rclcpp_action::create_client<Grasp>(this, "/grasp_server/grasp", group_);
    sort_arm_client_ = create_client<SortArm>("/grasp_server/sort_arm", rclcpp::ServicesQoS(), group_);
    reach_client_ = create_client<CheckReach>("/grasp_server/reach", rclcpp::ServicesQoS(), group_);
    inspect_client_ = create_client<Inspect>("/sort_vision/inspect", rclcpp::ServicesQoS(), group_);

    service_ = create_service<VisualStep>(
        "/visual_step",
        [this](VisualStep::Request::ConstSharedPtr req, VisualStep::Response::SharedPtr res) { OnStep(*req, *res); },
        rclcpp::ServicesQoS(), group_);
    RCLCPP_INFO(get_logger(), "visual_step ready on /visual_step");
  }

 private:
  void RestoreVerified(const std::string& text, const std::string& prior, bool prior_verified,
                       const std::string& held_id) {
    if (text.empty()) return;
    nlohmann::json rows;
    try {
      rows = nlohmann::json::parse(text);
    } catch (const std::exception& e) {
      throw std::invalid_argument(std::string("restore_verified_json is not valid JSON: ") + e.what());
    }
    if (!rows.is_array()) throw std::invalid_argument("restore_verified_json must be an array of {id, kind, x, y}");
    std::vector<std::string> seen;
    uint32_t next = scene_.next_id;
    for (const auto& row : rows) {
      if (!row.is_object() || row.size() != 4 || !row.contains("id") || !row.contains("kind") || !row.contains("x") ||
          !row.contains("y") || !row["id"].is_string() || !row["kind"].is_string() || !row["x"].is_number() ||
          !row["y"].is_number()) {
        throw std::invalid_argument("restore_verified_json rows must be exactly {id: str, kind: str, x: num, y: num}");
      }
      const auto id = row["id"].get<std::string>();
      const auto kind = row["kind"].get<std::string>();
      const double x = row["x"].get<double>();
      const double y = row["y"].get<double>();
      const int32_t tag = TagForKind(kind);
      if (tag < 0 || CanonicalKind(kind) != kind) {
        throw std::invalid_argument("restore_verified_json kind must be can, pet, or paper (got '" + kind + "')");
      }
      const std::string suffix = "_" + kind;
      const std::string digits = id.size() > 3 + suffix.size() ? id.substr(3, id.size() - 3 - suffix.size()) : "";
      if (id.rfind("vis", 0) != 0 || !id.ends_with(suffix) || digits.empty() || digits.size() > 9 ||
          !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        throw std::invalid_argument("restore_verified_json id '" + id + "' must be a visual_step id vis<N>_" + kind);
      }
      if (!std::isfinite(x) || !std::isfinite(y)) {
        throw std::invalid_argument("restore_verified_json " + id + " bin center must be finite");
      }
      if (std::find(seen.begin(), seen.end(), id) != seen.end()) {
        throw std::invalid_argument("restore_verified_json repeats id " + id);
      }
      if (id == held_id) throw std::invalid_argument("restore_verified_json " + id + " equals restore_held_id");
      seen.push_back(id);
      next = std::max(next, static_cast<uint32_t>(std::stoul(digits)) + 1);
      if (id == prior) {
        auto& p = scene_.placements.front();
        if (p.bin.kind != kind) {
          throw std::invalid_argument("restore_verified_json " + id + " kind differs from pending_kind");
        }
        if (!prior_verified && !p.verified) {
          p.verified = true;
          ++scene_.deposited;
        }
        continue;
      }
      if (scene_.deposited == std::numeric_limits<uint8_t>::max()) {
        throw std::invalid_argument("restore_verified_json has too many rows");
      }
      scene_.placements.push_back({BinObservation{kind, tag, x, y}, id, true});
      ++scene_.deposited;
    }
    scene_.next_id = next;
    RCLCPP_WARN(get_logger(), "restored %zu visually verified release rows; deposited=%u", seen.size(),
                static_cast<unsigned>(scene_.deposited));
  }

  bool AssociateFixedBin(BinObservation& bin) const {
    if (!arena_) return false;
    const BinSpec* match = nullptr;
    int count = 0;
    double off = 0.0;
    double ang = 0.0;
    for (const auto& b : arena_->bins) {
      if (b.bin_type != bin.kind || b.tag_id != bin.tag_id) continue;
      const double d = std::hypot(b.x - bin.cx, b.y - bin.cy);
      const double dot = std::cos(b.yaw) * bin.nx + std::sin(b.yaw) * bin.ny;
      if (d > fixed_bin_radius_ || dot <= 0.0 || dot < std::cos(fixed_bin_angle_)) continue;
      match = &b;
      off = d;
      ang = std::acos(std::clamp(dot, -1.0, 1.0));
      ++count;
    }
    if (count != 1) {
      RCLCPP_INFO(get_logger(), "tag %d %s bin at (%.3f, %.3f): %s; using vision geometry", bin.tag_id,
                  bin.kind.c_str(), bin.cx, bin.cy, count == 0 ? "no fixed bin match" : "ambiguous fixed bin match");
      return false;
    }
    RCLCPP_INFO(get_logger(), "tag %d %s bin associated to fixed %s (offset %.3f m, normal %.1f deg)", bin.tag_id,
                bin.kind.c_str(), match->name.c_str(), off, ang * 180.0 / std::numbers::pi);
    bin.cx = match->x;
    bin.cy = match->y;
    bin.nx = std::cos(match->yaw);
    bin.ny = std::sin(match->yaw);
    return true;
  }

  void SetupCamera(Camera& cam, const std::string& name, const std::string& depth, const std::string& depth_info,
                   const std::string& rgb_info, const rclcpp::SubscriptionOptions& opts) {
    cam.name = name;
    const auto qos = rclcpp::SensorDataQoS();
    cam.depth_sub = create_subscription<Image>(
        declare_parameter(name + "_depth_topic", depth), qos,
        [this, &cam](Image::ConstSharedPtr m) {
          std::lock_guard lock(state_mutex_);
          cam.depth = m;
        },
        opts);
    cam.depth_info_sub = create_subscription<CameraInfo>(
        declare_parameter(name + "_depth_info_topic", depth_info), qos,
        [this, &cam](CameraInfo::ConstSharedPtr m) {
          std::lock_guard lock(state_mutex_);
          cam.depth_info = m;
        },
        opts);
    cam.rgb_info_sub = create_subscription<CameraInfo>(
        declare_parameter(name + "_rgb_info_topic", rgb_info), qos,
        [this, &cam](CameraInfo::ConstSharedPtr m) {
          std::lock_guard lock(state_mutex_);
          cam.rgb_info = m;
        },
        opts);
  }

  void OnOdom(const nav_msgs::msg::Odometry& msg) {
    const rclcpp::Time stamp(msg.header.stamp, get_clock()->get_clock_type());
    std::lock_guard lock(state_mutex_);
    if (last_odom_stamp_ && stamp < *last_odom_stamp_ - rclcpp::Duration::from_seconds(1.0)) scene_reset_ = true;
    last_odom_stamp_ = stamp;
    odom_ = {msg.pose.pose.position.x, msg.pose.pose.position.y, YawOf(msg.pose.pose.orientation),
             msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z, Clock::now(), true};
  }

  void OnJoints(const sensor_msgs::msg::JointState& msg) {
    std::array<double, 4> arm{};
    int found = 0;
    std::optional<double> finger;
    for (size_t i = 0; i < msg.name.size() && i < msg.position.size(); ++i) {
      for (size_t j = 0; j < kArmJoints.size(); ++j) {
        if (msg.name[i] == kArmJoints[j]) {
          arm[j] = msg.position[i];
          ++found;
        }
      }
      if (msg.name[i] == kGripperJoint) finger = msg.position[i];
    }
    const auto now = Clock::now();
    std::lock_guard lock(state_mutex_);
    if (found == 4) {
      joints_.arm = arm;
      joints_.arm_valid = true;
      joints_.arm_stamp = now;
    }
    if (finger) {
      joints_.finger = *finger;
      joints_.finger_valid = true;
      joints_.finger_stamp = now;
    }
  }

  void OnLegacyStatus(const std::string& data) {
    const std::string stage = data.substr(0, data.find(' '));
    const bool active = stage != "idle" && stage != "completed" && stage != "aborted" && stage != "canceled" &&
                        stage != "config_error";
    std::lock_guard lock(state_mutex_);
    if (active) scene_reset_ = true;
    legacy_stage_ = active ? stage : "";
  }

  bool UseSimTime() const { return has_parameter("use_sim_time") && get_parameter("use_sim_time").as_bool(); }

  Clock::duration Secs(double s) const {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
  }

  struct Deadline {
    rclcpp::Time ros_end;
    Clock::time_point wall_end;
  };

  Deadline MakeDeadline(double s) {
    return {now() + rclcpp::Duration::from_seconds(s), Clock::now() + Secs(UseSimTime() ? 3.0 * s + 5.0 : s)};
  }

  bool Expired(const Deadline& d) { return Clock::now() > d.wall_end || now() > d.ros_end; }

  Outcome Stop() const { return cancel_ ? Outcome::kCanceled : Outcome::kFailed; }

  Scene Snapshot() {
    std::lock_guard lock(scene_mutex_);
    return scene_;
  }

  template <class F>
  void Mutate(F&& f) {
    std::lock_guard lock(scene_mutex_);
    f(scene_);
  }

  bool StateFresh() {
    std::lock_guard lock(state_mutex_);
    const auto now = Clock::now();
    const auto age = Secs(state_timeout_);
    return odom_.valid && joints_.arm_valid && joints_.finger_valid && now - odom_.stamp <= age &&
           now - joints_.arm_stamp <= age && now - joints_.finger_stamp <= age;
  }

  bool BasePose(Pose2D& out, std::string& why) {
    try {
      const auto tf = tf_buffer_->lookupTransform(global_frame_, base_frame_, tf2::TimePointZero,
                                                  tf2::durationFromSec(0.5));
      out = {tf.transform.translation.x, tf.transform.translation.y, YawOf(tf.transform.rotation)};
      return true;
    } catch (const tf2::TransformException& e) {
      why = "tf " + global_frame_ + " <- " + base_frame_ + ": " + e.what();
      return false;
    }
  }

  bool Ready(std::string& why) {
    bool reset = false;
    std::string legacy;
    {
      std::lock_guard lock(state_mutex_);
      reset = std::exchange(scene_reset_, false);
      legacy = legacy_stage_;
    }
    if (reset) {
      Mutate([](Scene& s) { s = Scene{.next_id = s.next_id}; });
      RCLCPP_WARN(get_logger(), "scene state invalidated (time reset or legacy sort activity)");
    }
    Pose2D base;
    if (!legacy.empty()) {
      why = "legacy sort_mission is active (stage " + legacy + ")";
    } else if (inflight_ > 0) {
      why = "downstream motion from an earlier step is still active";
    } else if (UseSimTime() && now().nanoseconds() == 0) {
      why = "no simulation clock";
    } else if (!StateFresh()) {
      why = "stale or missing odom/joint_states";
    } else if (!sort_arm_client_->service_is_ready() || !inspect_client_->service_is_ready()) {
      why = "sort_arm or inspect service unavailable";
    } else if (!BasePose(base, why)) {
    } else if (!ConfirmRestore(why)) {
    } else {
      return true;
    }
    return false;
  }

  bool ConfirmRestore(std::string& why) {
    const Scene s = Snapshot();
    if (!s.restore_unconfirmed) return true;
    bool fresh = false;
    double finger = 0.0;
    {
      std::lock_guard lock(state_mutex_);
      fresh = joints_.finger_valid && joints_.finger_stamp > started_ &&
              Clock::now() - joints_.finger_stamp <= Secs(state_timeout_);
      finger = joints_.finger;
    }
    if (!fresh) {
      why = "restored hold of " + s.held_id + " needs a fresh gripper joint state received after startup";
      return false;
    }
    if (!std::isfinite(finger) || finger <= s.min_finger) {
      why = "restored hold of " + s.held_id + ": gripper aperture " + Fixed(finger) + " is not above the calibrated " +
            Fixed(s.min_finger) + "; no motion";
      return false;
    }
    Mutate([&](Scene& sc) {
      if (sc.held_id == s.held_id) sc.restore_unconfirmed = false;
    });
    RCLCPP_INFO(get_logger(), "restored hold of %s confirmed at aperture %.4f", s.held_id.c_str(), finger);
    return true;
  }

  bool WaitStill(double timeout, OdomState& anchor, std::string& why) {
    const auto deadline = Clock::now() + Secs(timeout);
    const auto age = Secs(state_timeout_);
    std::optional<std::array<double, 4>> prev;
    int settled = 0;
    while (Clock::now() < deadline) {
      if (cancel_ || !rclcpp::ok()) {
        why = "canceled";
        return false;
      }
      {
        std::lock_guard lock(state_mutex_);
        const auto now = Clock::now();
        const bool fresh = odom_.valid && joints_.arm_valid && now - odom_.stamp <= age && now - joints_.arm_stamp <= age;
        const bool still = std::abs(odom_.vx) <= hold_speed_limit_ && std::abs(odom_.vy) <= hold_speed_limit_ &&
                           std::abs(odom_.wz) <= hold_turn_limit_;
        double delta = 0.0;
        for (size_t i = 0; prev && i < 4; ++i) delta = std::max(delta, std::abs(joints_.arm[i] - (*prev)[i]));
        prev = joints_.arm;
        settled = fresh && still && delta <= 0.01 ? settled + 1 : 0;
        if (settled >= 3) {
          anchor = odom_;
          return true;
        }
      }
      std::this_thread::sleep_for(50ms);
    }
    why = "base or arm did not settle with fresh odom/joint_states";
    return false;
  }

  bool CheckAnchor(const OdomState& anchor, std::string& why) {
    std::lock_guard lock(state_mutex_);
    if (!odom_.valid || Clock::now() - odom_.stamp > Secs(state_timeout_)) {
      why = "stale odometry";
    } else if (std::abs(odom_.vx) > hold_speed_limit_ || std::abs(odom_.vy) > hold_speed_limit_ ||
               std::abs(odom_.wz) > hold_turn_limit_) {
      why = "base moved during arm action";
    } else if (std::hypot(odom_.x - anchor.x, odom_.y - anchor.y) > hold_drift_limit_ ||
               std::abs(NormalizeAngle(odom_.yaw - anchor.yaw)) > hold_drift_yaw_limit_) {
      why = "base drifted during arm action";
    } else {
      return true;
    }
    return false;
  }

  bool CheckHeld(std::string& why) {
    const Scene s = Snapshot();
    if (s.hold != Hold::kHeld) return true;
    std::lock_guard lock(state_mutex_);
    const auto age = Secs(std::max(1.0, state_timeout_));
    if (!joints_.finger_valid || Clock::now() - joints_.finger_stamp > age) {
      why = "stale gripper joint state while holding";
      return false;
    }
    if (joints_.finger < s.min_finger) {
      why = "gripper closed past held threshold (" + Fixed(joints_.finger) + " < " + Fixed(s.min_finger) +
            "), object may be lost";
      return false;
    }
    return true;
  }

  OdomState OdomNow() {
    std::lock_guard lock(state_mutex_);
    return odom_;
  }

  Guard MotionGuard() {
    struct Track {
      bool init = false;
      double x = 0.0;
      double y = 0.0;
      double yaw = 0.0;
      int64_t since = 0;
    };
    const bool held = Snapshot().hold == Hold::kHeld;
    auto track = std::make_shared<Track>();
    const auto applied = applied_;
    return [this, held, track, applied](std::string& why) {
      if (held && !CheckHeld(why)) return false;
      if (!applied || !ArmMatches(*applied, why)) {
        if (!applied) why = "no acknowledged footprint";
        return false;
      }
      const OdomState o = OdomNow();
      const int64_t t = now().nanoseconds();
      if (!track->init || std::hypot(o.x - track->x, o.y - track->y) > 0.02 ||
          std::abs(NormalizeAngle(o.yaw - track->yaw)) > 0.05) {
        *track = {true, o.x, o.y, o.yaw, t};
        return true;
      }
      if (static_cast<double>(t - track->since) * 1e-9 > no_progress_window_) {
        why = "no progress: base moved < 0.02 m and < 0.05 rad in " + Fixed(no_progress_window_) + " s";
        return false;
      }
      return true;
    };
  }

  void MarkSuspect() {
    Mutate([](Scene& s) {
      if (s.hold == Hold::kHeld) s.hold = Hold::kSuspect;
    });
  }

  template <class ActionT>
  Outcome RunAction(const typename rclcpp_action::Client<ActionT>::SharedPtr& client,
                    const typename ActionT::Goal& goal, double timeout, const Guard& guard,
                    typename ActionT::Result& out, std::string& why) {
    using Handle = rclcpp_action::ClientGoalHandle<ActionT>;
    if (!client->action_server_is_ready()) {
      why = "action server not ready";
      return Outcome::kFailed;
    }
    auto done = std::make_shared<std::promise<typename Handle::WrappedResult>>();
    auto result = done->get_future();
    typename rclcpp_action::Client<ActionT>::SendGoalOptions opts;
    opts.goal_response_callback = [this](typename Handle::SharedPtr h) {
      if (!h) --inflight_;
    };
    opts.result_callback = [this, done](const typename Handle::WrappedResult& r) {
      done->set_value(r);
      --inflight_;
    };
    ++inflight_;
    auto accepted = client->async_send_goal(goal, opts);
    if (accepted.wait_for(10s) != std::future_status::ready) {
      why = "goal acceptance timed out; downstream state unknown";
      return Outcome::kPending;
    }
    const auto handle = accepted.get();
    if (!handle) {
      why = "goal rejected";
      return Outcome::kFailed;
    }
    const Deadline deadline = MakeDeadline(timeout);
    std::string reason;
    while (result.wait_for(20ms) != std::future_status::ready) {
      if (cancel_ || !rclcpp::ok()) {
        reason = "canceled";
      } else if (guard && !guard(reason)) {
      } else if (Expired(deadline)) {
        reason = "timed out after " + Fixed(timeout) + " s";
      } else {
        continue;
      }
      client->async_cancel_goal(handle);
      if (result.wait_for(Secs(cancel_wait_)) != std::future_status::ready) {
        why = reason + "; goal cancel sent but downstream still active";
        return Outcome::kPending;
      }
      if (const auto r = result.get(); r.result) out = *r.result;
      why = reason + "; downstream goal stopped";
      return reason == "canceled" ? Outcome::kCanceled : Outcome::kFailed;
    }
    const auto r = result.get();
    if (r.result) out = *r.result;
    if (r.code == rclcpp_action::ResultCode::SUCCEEDED) return Outcome::kOk;
    why = r.code == rclcpp_action::ResultCode::CANCELED ? "downstream canceled" : "downstream aborted";
    if constexpr (requires(const typename ActionT::Result& x) {
                    x.error_code;
                    x.error_msg;
                  }) {
      if (r.code == rclcpp_action::ResultCode::ABORTED && r.result &&
          (r.result->error_code != 0 || !r.result->error_msg.empty())) {
        why += " (error_code " + std::to_string(r.result->error_code);
        if (!r.result->error_msg.empty()) why += ": " + std::string(r.result->error_msg);
        why += ")";
      }
    }
    return Outcome::kFailed;
  }

  template <class SrvT>
  Outcome CallService(const typename rclcpp::Client<SrvT>::SharedPtr& client,
                      const typename SrvT::Request::SharedPtr& req, double timeout, bool motion,
                      typename SrvT::Response& out, std::string& why,
                      std::shared_future<typename SrvT::Response::SharedPtr>* late = nullptr) {
    if (!client->service_is_ready()) {
      why = "service not ready";
      return Outcome::kFailed;
    }
    auto done = std::make_shared<std::promise<typename SrvT::Response::SharedPtr>>();
    auto future = done->get_future().share();
    if (motion) ++inflight_;
    client->async_send_request(req, [this, done, motion](typename rclcpp::Client<SrvT>::SharedFuture f) {
      done->set_value(f.get());
      if (motion) --inflight_;
    });
    const Deadline deadline = MakeDeadline(timeout);
    while (future.wait_for(20ms) != std::future_status::ready) {
      if (!cancel_ && rclcpp::ok() && !Expired(deadline)) continue;
      why = cancel_ ? "canceled" : "timed out";
      if (motion) {
        why += "; arm service cannot be canceled and is still executing";
        if (late) *late = future;
        return Outcome::kPending;
      }
      return Stop();
    }
    const auto res = future.get();
    if (!res) {
      why = "empty service response";
      return Outcome::kFailed;
    }
    out = *res;
    return Outcome::kOk;
  }

  Outcome CallSortArm(const std::string& op, const std::string& object_id, const PoseStamped& center,
                      SortArm::Response& res, std::string& why,
                      std::shared_future<SortArm::Response::SharedPtr>* late = nullptr) {
    auto req = std::make_shared<SortArm::Request>();
    req->operation = op;
    req->object_id = object_id;
    req->bin_center = center;
    const Outcome o = CallService<SortArm>(sort_arm_client_, req, (op == "place" || op == "place_floor") ? 90.0 : 40.0,
                                           true, res, why, late);
    if (o != Outcome::kOk) {
      why = "sort_arm " + op + ": " + why;
      return o;
    }
    if (!res.success) {
      why = "sort_arm " + op + " rejected: " + res.message;
      return Outcome::kFailed;
    }
    return Outcome::kOk;
  }

  Outcome CallInspect(const std::string& mode, const PointStamped& region, const std::string& kind, int32_t tag,
                      Inspect::Response& res, std::string& why) {
    auto req = std::make_shared<Inspect::Request>();
    req->mode = mode;
    req->region = region;
    req->kind = kind;
    req->tag_id = tag;
    const Outcome o = CallService<Inspect>(inspect_client_, req, 25.0, false, res, why);
    if (o != Outcome::kOk) {
      why = "inspect " + mode + ": " + why;
      return o;
    }
    if (!res.success) {
      why = "inspect " + mode + ": " + res.message;
      return Outcome::kFailed;
    }
    if (res.pose.header.frame_id != global_frame_) {
      why = "inspect " + mode + " returned frame '" + res.pose.header.frame_id + "'";
      return Outcome::kFailed;
    }
    return Outcome::kOk;
  }

  Outcome Settle(Outcome motion, const std::string& what, const std::string& why, std::string& msg) {
    std::string held_why;
    const bool held_ok = CheckHeld(held_why);
    if (!held_ok) MarkSuspect();
    if (motion != Outcome::kOk) {
      msg = what + ": " + why + (held_ok ? "" : "; " + held_why);
      return motion;
    }
    if (!held_ok) {
      msg = what + ": " + held_why;
      return Outcome::kFailed;
    }
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) {
      msg = what + ": " + msg;
      return Stop();
    }
    return Outcome::kOk;
  }

  struct Footprint {
    std::vector<P2> hull;
    double front = 0.0;
    std::array<double, 4> arm{};
    double finger = 0.0;
    std::string item;
  };

  struct Applied {
    std::array<double, 4> arm{};
    double finger = 0.0;
    double front = 0.0;
    Clock::time_point at;
  };

  bool LinkPose(const std::string& frame, const rclcpp::Time& t, tf2::Transform& out, std::string& why) {
    try {
      const auto tf = tf_buffer_->lookupTransform(base_frame_, frame, tf2::TimePointZero, tf2::durationFromSec(0.2));
      const rclcpp::Time stamp(tf.header.stamp, t.get_clock_type());
      if (stamp.nanoseconds() == 0 || (t - stamp).seconds() > std::max(state_timeout_, 0.3)) {
        why = "stale tf " + base_frame_ + " <- " + frame + " (" + Fixed((t - stamp).seconds()) + " s old)";
        return false;
      }
      tf2::fromMsg(tf.transform, out);
      return true;
    } catch (const tf2::TransformException& e) {
      why = "tf " + base_frame_ + " <- " + frame + ": " + e.what();
      return false;
    }
  }

  bool MeasureFootprint(const Scene& s, Footprint& fp, std::string& why) {
    {
      std::lock_guard lock(state_mutex_);
      const auto now = Clock::now();
      const auto age = Secs(state_timeout_);
      if (!joints_.arm_valid || !joints_.finger_valid || now - joints_.arm_stamp > age ||
          now - joints_.finger_stamp > age) {
        why = "stale or missing arm/gripper joint states";
        return false;
      }
      fp.arm = joints_.arm;
      fp.finger = joints_.finger;
    }
    if (s.hold == Hold::kHeld && !CheckHeld(why)) return false;
    const rclcpp::Time t = now();
    std::vector<P2> pts = ChassisOutline();
    bool stowed = true;
    for (size_t i = 0; i < kStowArm.size(); ++i) {
      if (std::abs(fp.arm[i] - kStowArm[i]) > kStowTolerance) stowed = false;
    }
    if (stowed) pts.insert(pts.end(), StowRearOutline().begin(), StowRearOutline().end());
    tf2::Transform tool;
    for (const auto& shape : BodyShapes()) {
      tf2::Transform tf;
      if (!LinkPose(shape.frame, t, tf, why)) return false;
      if (shape.frame == kToolFrame) tool = tf;
      for (const auto& b : shape.balls) {
        const tf2::Vector3 c = tf * b.c;
        AddDisc(pts, c.x(), c.y(), b.r + kBodyMargin);
      }
      for (const auto& b : shape.blocks) {
        const tf2::Vector3 h = b.half + tf2::Vector3(kBodyMargin, kBodyMargin, kBodyMargin);
        for (const double sx : {-1.0, 1.0}) {
          for (const double sy : {-1.0, 1.0}) {
            for (const double sz : {-1.0, 1.0}) {
              const tf2::Vector3 p = tf * (b.c + tf2::Vector3(sx * h.x(), sy * h.y(), sz * h.z()));
              pts.push_back({p.x(), p.y()});
            }
          }
        }
      }
    }
    if (s.hold != Hold::kEmpty) {
      if (ItemParts(s.held_kind).empty()) {
        why = "unknown held class '" + s.held_kind + "'";
        return false;
      }
      if (s.hold == Hold::kHeld && !s.held_cloud.empty()) {
        for (const auto& p : s.held_cloud) {
          const tf2::Vector3 q = tool * p;
          pts.push_back({q.x(), q.y()});
        }
        fp.item = s.held_kind + " from grasp geometry";
      } else {
        AddDisc(pts, tool.getOrigin().x(), tool.getOrigin().y(), ItemBound(s.held_kind));
        fp.item = s.held_kind + " class bound " + Fixed(ItemBound(s.held_kind)) + " m";
      }
    }
    fp.hull = ConvexHull(pts);
    if (fp.hull.size() < 3) {
      why = "degenerate footprint";
      return false;
    }
    fp.front = 0.0;
    for (const auto& p : fp.hull) fp.front = std::max(fp.front, p[0]);
    return true;
  }

  void PublishFootprint(const std::vector<P2>& hull) {
    geometry_msgs::msg::Polygon polygon;
    for (const auto& p : hull) {
      auto& point = polygon.points.emplace_back();
      point.x = static_cast<float>(p[0]);
      point.y = static_cast<float>(p[1]);
    }
    for (const auto& pub : footprints_) pub->publish(polygon);
  }

  Outcome ApplyFootprint(const Footprint& fp, std::string& why) {
    const auto want = Sides(Padded(fp.hull, footprint_padding_));
    const auto sent = Clock::now();
    const Deadline deadline = MakeDeadline(footprint_ack_timeout_);
    Clock::time_point last{};
    while (true) {
      if (cancel_ || !rclcpp::ok()) {
        why = "canceled";
        return Outcome::kCanceled;
      }
      if (Clock::now() - last >= 500ms) {
        PublishFootprint(fp.hull);
        last = Clock::now();
      }
      std::array<bool, 2> ok{};
      {
        std::lock_guard lock(state_mutex_);
        for (size_t i = 0; i < acks_.size(); ++i) {
          ok[i] = acks_[i].second > sent && SameSides(acks_[i].first, want, 0.004);
        }
      }
      if (ok[0] && ok[1]) break;
      if (Expired(deadline)) {
        why = std::string("costmap footprint not acknowledged on") + (ok[0] ? "" : " local") + (ok[1] ? "" : " global") +
              " published_footprint within " + Fixed(footprint_ack_timeout_) + " s; no base motion";
        return Outcome::kFailed;
      }
      std::this_thread::sleep_for(50ms);
    }
    applied_ = Applied{fp.arm, fp.finger, fp.front, Clock::now()};
    const std::string item = fp.item.empty() ? "" : ", item " + fp.item;
    RCLCPP_INFO(get_logger(), "footprint acknowledged: %zu vertices, front %.3f m%s", fp.hull.size(), fp.front,
                item.c_str());
    return Outcome::kOk;
  }

  bool ArmMatches(const Applied& a, std::string& why) {
    std::lock_guard lock(state_mutex_);
    const auto age = Secs(state_timeout_);
    const auto now = Clock::now();
    if (!joints_.arm_valid || !joints_.finger_valid || now - joints_.arm_stamp > age ||
        now - joints_.finger_stamp > age) {
      why = "stale arm/gripper joint states during base motion";
      return false;
    }
    for (size_t i = 0; i < a.arm.size(); ++i) {
      if (std::abs(joints_.arm[i] - a.arm[i]) > 0.03) {
        why = "arm " + kArmJoints[i] + " moved since the footprint was measured";
        return false;
      }
    }
    if (std::abs(joints_.finger - a.finger) > 0.004) {
      why = "gripper opening changed since the footprint was measured";
      return false;
    }
    return true;
  }

  Outcome PrepareBase(std::string& msg, double* front = nullptr) {
    Scene s = Snapshot();
    if (s.restore_unconfirmed) {
      msg = "restored hold not confirmed; no base motion";
      return Outcome::kFailed;
    }
    if (s.hold == Hold::kEmpty && s.arm != ArmPose::kStowed) {
      SortArm::Response res;
      const Outcome o = CallSortArm("stow", "", PoseStamped(), res, msg);
      if (o != Outcome::kOk) return o;
      Mutate([](Scene& sc) { sc.arm = ArmPose::kStowed; });
      s = Snapshot();
    }
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) {
      msg = "footprint: " + msg;
      return Stop();
    }
    Footprint fp;
    if (!MeasureFootprint(s, fp, msg)) {
      msg = "footprint: " + msg + "; no base motion";
      return Outcome::kFailed;
    }
    if (const Outcome o = ApplyFootprint(fp, msg); o != Outcome::kOk) return o;
    if (front) *front = fp.front;
    return Outcome::kOk;
  }

  Outcome EnsureFootprint(std::string& msg) {
    if (!applied_) {
      msg = "no acknowledged footprint for this step; no base motion";
      return Outcome::kFailed;
    }
    if (!ArmMatches(*applied_, msg)) {
      msg += "; no base motion";
      return Outcome::kFailed;
    }
    if (Snapshot().hold != Hold::kEmpty && Clock::now() - applied_->at > 2s) return PrepareBase(msg);
    return Outcome::kOk;
  }

  double DockDistance(double front) const {
    return std::max(bin_dock_offset_, front + footprint_padding_ + kBinHalfDepth + bin_dock_margin_);
  }

  Outcome Plan(const Pose2D& goal_pose, Path& path, std::string& why) {
    ComputePath::Goal goal;
    goal.goal = MakePose(global_frame_, now(), goal_pose.x, goal_pose.y, 0.0, goal_pose.yaw);
    goal.planner_id = planner_id_;
    goal.use_start = false;
    ComputePath::Result res;
    const Outcome o = RunAction<ComputePath>(compute_client_, goal, 10.0, nullptr, res, why);
    if (o != Outcome::kOk) {
      why = "ComputePathToPose: " + why;
      return o;
    }
    if (res.path.poses.empty()) {
      why = "ComputePathToPose returned an empty path";
      return Outcome::kFailed;
    }
    const auto& end = res.path.poses.back().pose.position;
    if (std::hypot(end.x - goal_pose.x, end.y - goal_pose.y) > 0.05) {
      why = "planner endpoint does not reach the standoff";
      return Outcome::kFailed;
    }
    if (PathLength(res.path) > max_path_length_) {
      why = "planned path longer than " + Fixed(max_path_length_) + " m";
      return Outcome::kFailed;
    }
    path = res.path;
    return Outcome::kOk;
  }

  Outcome Follow(const Pose2D& goal_pose, const Path& path, double xy_tol, std::optional<double> yaw_tol,
                 std::string& msg, const std::string& controller = "", const std::string& goal_checker = "") {
    FollowPath::Goal goal;
    goal.path = path;
    goal.controller_id = controller.empty() ? controller_id_ : controller;
    goal.goal_checker_id = goal_checker.empty() ? goal_checker_id_ : goal_checker;
    goal.progress_checker_id = progress_checker_id_;
    goal.path_handler_id = path_handler_id_;
    if (const Outcome e = EnsureFootprint(msg); e != Outcome::kOk) return e;
    const double timeout = std::clamp(20.0 + PathLength(path) / 0.05, 30.0, 150.0);
    FollowPath::Result res;
    std::string why;
    const Outcome o = RunAction<FollowPath>(follow_client_, goal, timeout, MotionGuard(), res, why);
    if (const Outcome s = Settle(o, "FollowPath", why, msg); s != Outcome::kOk) return s;
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    const double dist = std::hypot(base.x - goal_pose.x, base.y - goal_pose.y);
    const double dyaw = std::abs(NormalizeAngle(base.yaw - goal_pose.yaw));
    if (dist > xy_tol || (yaw_tol && dyaw > *yaw_tol)) {
      msg = "stopped " + Fixed(dist) + " m" + (yaw_tol ? " / " + Fixed(dyaw) + " rad from standoff" : " from target");
      return Outcome::kFailed;
    }
    return Outcome::kOk;
  }

  Outcome Navigate(const std::vector<Pose2D>& goals, double xy_tol, double yaw_tol, std::string& msg) {
    std::string why = "no standoff candidates";
    int plans = 0;
    const int attempts = std::max(1, max_follow_attempts_);
    for (int attempt = 1; attempt <= attempts; ++attempt) {
      Path path;
      std::optional<Pose2D> chosen;
      for (const auto& g : goals) {
        if (cancel_) {
          msg = "canceled";
          return Outcome::kCanceled;
        }
        if (plans >= std::max(1, max_plan_attempts_)) break;
        ++plans;
        const Outcome planned = Plan(g, path, why);
        if (planned == Outcome::kCanceled || planned == Outcome::kPending) {
          msg = why;
          return planned;
        }
        if (planned == Outcome::kOk) {
          chosen = g;
          break;
        }
      }
      if (!chosen) {
        msg = (attempt > 1 ? "no replan after failed FollowPath (" + std::to_string(plans) + " plan(s)); last: "
                           : "no checked plan to a safe standoff after " + std::to_string(plans) + " plan(s): ") +
              why;
        return Outcome::kFailed;
      }
      const Outcome o = Follow(*chosen, path, xy_tol, yaw_tol, msg);
      if (o == Outcome::kOk) return o;
      if (o != Outcome::kFailed || cancel_ || Snapshot().hold == Hold::kSuspect) return o;
      why = msg;
      RCLCPP_WARN(get_logger(), "FollowPath attempt %d/%d failed: %s", attempt, attempts, msg.c_str());
    }
    msg = "FollowPath failed after " + std::to_string(attempts) + " bounded attempt(s); last: " + why +
          "; use scan/advance or reobserve";
    return Outcome::kFailed;
  }

  Camera* FindCamera(const std::string& frame) {
    std::lock_guard lock(state_mutex_);
    for (auto& cam : cameras_) {
      if (frame == cam.name || (cam.rgb_info && frame == cam.rgb_info->header.frame_id)) return &cam;
    }
    return nullptr;
  }

  Outcome PixelToMap(const PointStamped& pixel, PointStamped& out, std::string& msg) {
    Camera* cam = FindCamera(pixel.header.frame_id);
    if (!cam) {
      msg = "point.header.frame_id must name a camera (d435, pi, or its color optical frame)";
      return Outcome::kFailed;
    }
    const double u = pixel.point.x;
    const double v = pixel.point.y;
    if (!std::isfinite(u) || !std::isfinite(v)) {
      msg = "pixel is not finite";
      return Outcome::kFailed;
    }
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) return Stop();
    const rclcpp::Time t0 = now();
    Image::ConstSharedPtr depth;
    CameraInfo::ConstSharedPtr info;
    CameraInfo::ConstSharedPtr rgb;
    for (const auto end = Clock::now() + 3s; Clock::now() < end && !cancel_; std::this_thread::sleep_for(30ms)) {
      std::lock_guard lock(state_mutex_);
      if (cam->depth && rclcpp::Time(cam->depth->header.stamp, t0.get_clock_type()) >= t0) {
        depth = cam->depth;
        info = cam->depth_info;
        rgb = cam->rgb_info;
        break;
      }
    }
    if (!depth || !info || !rgb) {
      msg = cancel_ ? "canceled" : cam->name + ": no fresh depth frame with camera info after the base settled";
      return Stop();
    }
    if (info->header.frame_id != rgb->header.frame_id || info->width != rgb->width || info->height != rgb->height ||
        depth->width != info->width || depth->height != info->height) {
      msg = cam->name + ": depth is not registered to the color image";
      return Outcome::kFailed;
    }
    if (u < 0.0 || v < 0.0 || u >= depth->width || v >= depth->height) {
      msg = "pixel outside " + std::to_string(depth->width) + "x" + std::to_string(depth->height) + " image";
      return Outcome::kFailed;
    }
    const auto z = DepthAt(*depth, static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v)));
    if (!z || *z < 0.10 || *z > 3.0) {
      msg = cam->name + ": no consistent depth at pixel";
      return Outcome::kFailed;
    }
    if (pixel.point.z > 0.0 && std::abs(*z - pixel.point.z) > std::max(0.020, 0.03 * pixel.point.z)) {
      msg = cam->name + ": target depth changed since observation";
      return Outcome::kFailed;
    }
    const auto ray = Deproject(*info, u, v, *z);
    if (!ray) {
      msg = cam->name + ": unsupported camera model";
      return Outcome::kFailed;
    }
    tf2::Transform tf;
    try {
      tf2::fromMsg(tf_buffer_->lookupTransform(global_frame_, depth->header.frame_id,
                                               tf2_ros::fromMsg(depth->header.stamp), tf2::durationFromSec(0.5))
                       .transform,
                   tf);
    } catch (const tf2::TransformException& e) {
      msg = std::string("tf for depth frame: ") + e.what();
      return Outcome::kFailed;
    }
    const tf2::Vector3 p = tf * *ray;
    if (p.z() < -0.10 || p.z() > 0.45) {
      msg = "pixel maps to height " + Fixed(p.z()) + " m, outside floor/bin band";
      return Outcome::kFailed;
    }
    out = MakePoint(global_frame_, depth->header.stamp, p.x(), p.y(), p.z());
    return Outcome::kOk;
  }

  Outcome ResolveTarget(const PointStamped& point, PointStamped& out, std::string& msg) {
    if (point.header.frame_id.empty()) {
      const auto target = Snapshot().target;
      if (!target) {
        msg = "no observed target; give a camera pixel";
        return Outcome::kFailed;
      }
      out = *target;
      return Outcome::kOk;
    }
    const Outcome o = PixelToMap(point, out, msg);
    if (o == Outcome::kOk) Mutate([&](Scene& s) { s.target = out; });
    return o;
  }

  Outcome ObserveBin(const PointStamped& region, const Scene& s, BinObservation& bin, std::string& msg, bool by_frame = false) {
    const std::string& kind = s.held_kind;
    const int32_t tag = TagForKind(kind);
    if (tag < 0) {
      msg = "no tag mapping for held class '" + kind + "'";
      return Outcome::kFailed;
    }
    Inspect::Response res;
    res.tag_id = -1;
    const char* const mode = by_frame ? "bin_pi_frame" : "bin_pi";
    const std::string want = "requested tag " + std::to_string(tag) + " for held " + kind;
    if (const Outcome o = CallInspect(mode, region, kind, tag, res, msg); o != Outcome::kOk) {
      msg += "; " + want + ", observed IDs: " +
             (res.tag_id > 0 ? std::to_string(res.tag_id) + " ('" + res.kind + "')" : std::string("none decoded"));
      return o;
    }
    if (res.tag_id != tag || CanonicalKind(res.kind) != kind) {
      msg = want + " not decoded; observed IDs: " + (res.tag_id > 0 ? std::to_string(res.tag_id) : "none") + " ('" +
            res.kind + "')";
      return Outcome::kFailed;
    }
    if (res.message.rfind("pi:", 0) != 0) {
      msg = std::string("inspect ") + mode + " did not report a Pi camera sighting: " + res.message;
      return Outcome::kFailed;
    }
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    tf2::Quaternion q;
    tf2::fromMsg(res.pose.pose.orientation, q);
    const tf2::Vector3 normal = tf2::Matrix3x3(q).getColumn(2);
    const double h = std::hypot(normal.x(), normal.y());
    if (h < 0.7) {
      msg = "tag " + std::to_string(tag) + " is not upright; cannot derive bin geometry";
      return Outcome::kFailed;
    }
    const double tx = res.pose.pose.position.x;
    const double ty = res.pose.pose.position.y;
    const double sign = normal.x() * (base.x - tx) + normal.y() * (base.y - ty) >= 0.0 ? 1.0 : -1.0;
    bin = {kind, tag, 0.0, 0.0, sign * normal.x() / h, sign * normal.y() / h};
    bin.cx = tx + bin_tag_depth_offset_ * bin.nx;
    bin.cy = ty + bin_tag_depth_offset_ * bin.ny;
    bin.tz = res.pose.pose.position.z;
    AssociateFixedBin(bin);
    bool current = false;
    Mutate([&](Scene& sc) {
      current = sc.hold == Hold::kHeld && sc.held_id == s.held_id;
      if (current) {
        sc.bin = bin;
        sc.bin_for = s.held_id;
      }
    });
    if (!current) {
      msg = "hold changed during bin observation of " + s.held_id;
      return Outcome::kFailed;
    }
    return Outcome::kOk;
  }

  Outcome AcquireBin(const PointStamped& point, const Scene& s, BinObservation& bin, bool& cached, std::string& msg) {
    cached = s.bin && s.bin_for == s.held_id && !s.held_id.empty() && s.bin->kind == s.held_kind &&
             s.bin->tag_id == TagForKind(s.held_kind);
    if (cached) {
      bin = *s.bin;
      AssociateFixedBin(bin);
      return Outcome::kOk;
    }
    const std::string& frame = point.header.frame_id;
    if (frame.empty()) {
      msg = "no Pi bin observation cached for held " + s.held_id + "; give a Pi camera pixel on the tag " +
            std::to_string(TagForKind(s.held_kind)) + " " + s.held_kind + " bin";
      return Outcome::kFailed;
    }
    const Camera* cam = FindCamera(frame);
    if (!cam || cam->name != "pi") {
      msg = "first bin sighting while holding " + s.held_id + " must come from the Pi camera, not '" + frame + "'";
      return Outcome::kFailed;
    }
    PointStamped region;
    if (const Outcome o = PixelToMap(point, region, msg); o != Outcome::kOk) {
      msg = "Pi bin pixel: " + msg;
      return o;
    }
    return ObserveBin(region, s, bin, msg);
  }

  Outcome Scan(const VisualStep::Request& req, std::string& msg) {
    if (!std::isfinite(req.turn) || req.turn == 0.0 || std::abs(req.turn) > max_scan_turn_) {
      msg = "scan turn must be nonzero and within +/-" + Fixed(max_scan_turn_) + " rad";
      return Outcome::kFailed;
    }
    if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
    double turned = 0.0;
    if (const Outcome o = Turn(req.turn, turned, msg); o != Outcome::kOk) return o;
    msg = "turned " + Fixed(turned) + " of " + Fixed(req.turn) + " rad; capture new images";
    return Outcome::kOk;
  }

  Outcome Turn(double yaw, double& turned, std::string& msg) {
    if (const Outcome e = EnsureFootprint(msg); e != Outcome::kOk) return e;
    Spin::Goal goal;
    goal.target_yaw = static_cast<float>(yaw);
    goal.time_allowance = rclcpp::Duration::from_seconds(std::abs(yaw) / turn_speed_ + 5.0);
    Spin::Result res;
    std::string why;
    const OdomState start = OdomNow();
    const Outcome o = RunAction<Spin>(spin_client_, goal, std::abs(yaw) / turn_speed_ + 15.0, MotionGuard(), res, why);
    if (const Outcome s = Settle(o, "spin", why, msg); s != Outcome::kOk) return s;
    turned = NormalizeAngle(OdomNow().yaw - start.yaw);
    if (std::abs(yaw) >= 0.05 && std::abs(turned) < 0.3 * std::abs(yaw)) {
      msg = "spin made no progress: odom turned " + Fixed(turned) + " of " + Fixed(yaw) + " rad";
      return Outcome::kFailed;
    }
    return Outcome::kOk;
  }

  Outcome Drive(double d, double& moved, std::string& msg, std::optional<double> speed_override = std::nullopt) {
    if (const Outcome e = EnsureFootprint(msg); e != Outcome::kOk) return e;
    const bool held = Snapshot().hold == Hold::kHeld;
    const double speed = held ? held_speed_ : speed_override.value_or(advance_speed_);
    const double timeout = std::abs(d) / speed * 2.0 + 5.0;
    std::string why;
    Outcome o;
    const OdomState start = OdomNow();
    if (d > 0.0) {
      DriveOnHeading::Goal goal;
      goal.target.x = d;
      goal.speed = static_cast<float>(speed);
      goal.time_allowance = rclcpp::Duration::from_seconds(timeout);
      DriveOnHeading::Result res;
      o = RunAction<DriveOnHeading>(drive_client_, goal, timeout + 10.0, MotionGuard(), res, why);
    } else {
      BackUp::Goal goal;
      goal.target.x = d;
      goal.speed = static_cast<float>(-speed);
      goal.time_allowance = rclcpp::Duration::from_seconds(timeout);
      BackUp::Result res;
      o = RunAction<BackUp>(backup_client_, goal, timeout + 10.0, MotionGuard(), res, why);
    }
    if (const Outcome s = Settle(o, d > 0.0 ? "drive_on_heading" : "backup", why, msg); s != Outcome::kOk) return s;
    const OdomState end = OdomNow();
    moved = std::copysign(std::hypot(end.x - start.x, end.y - start.y), d);
    if (std::abs(d) >= 0.03 && std::abs(moved) < 0.3 * std::abs(d)) {
      msg = std::string(d > 0.0 ? "drive_on_heading" : "backup") + " made no progress: odom moved " +
            Fixed(std::abs(moved)) + " of " + Fixed(std::abs(d)) + " m";
      return Outcome::kFailed;
    }
    return Outcome::kOk;
  }

  Outcome Advance(const VisualStep::Request& req, std::string& msg) {
    const double d = req.distance;
    if (!std::isfinite(d) || d == 0.0 || d > max_advance_ || d < -max_backup_) {
      msg = "advance distance must be in [-" + Fixed(max_backup_) + ", " + Fixed(max_advance_) + "] m and nonzero";
      return Outcome::kFailed;
    }
    if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
    double moved = 0.0;
    if (const Outcome o = Drive(d, moved, msg); o != Outcome::kOk) return o;
    msg = "moved " + Fixed(moved) + " of " + Fixed(d) + " m; capture new images";
    return Outcome::kOk;
  }

  struct Reach {
    double range = 0.0;
    double azimuth = 0.0;
    double heading_error = 0.0;
  };

  static Reach CloseGeometry(const Pose2D& base, const PointStamped& target) {
    const double sx = base.x + kShoulderOffsetX * std::cos(base.yaw);
    const double sy = base.y + kShoulderOffsetX * std::sin(base.yaw);
    const double tx = target.point.x;
    const double ty = target.point.y;
    return {std::hypot(tx - sx, ty - sy), NormalizeAngle(std::atan2(ty - sy, tx - sx) - base.yaw),
            NormalizeAngle(std::atan2(ty - base.y, tx - base.x) - base.yaw)};
  }

  bool AtCloseStandoff(const Reach& r, double standoff) const {
    return std::abs(r.range - standoff) <= close_standoff_tol_ && std::abs(r.azimuth) <= 0.18;
  }

  std::string DescribeReach(const Reach& r, double standoff) const {
    return "selected surface " + Fixed(r.range) + " m from shoulder (standoff " +
           Fixed(standoff - close_standoff_tol_) + "-" + Fixed(standoff + close_standoff_tol_) +
           "), azimuth " + Fixed(r.azimuth) + " rad";
  }

  Outcome CloseApproach(const PointStamped& target, std::string& msg, double standoff) {
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    Reach r = CloseGeometry(base, target);
    if (AtCloseStandoff(r, standoff)) {
      msg = "already at close standoff, no base motion; " + DescribeReach(r, standoff) + "; grasp next";
      return Outcome::kOk;
    }
    if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
    std::string done;
    if (std::abs(r.heading_error) > close_spin_tol_) {
      const double yaw = std::clamp(r.heading_error, -max_scan_turn_, max_scan_turn_);
      double turned = 0.0;
      if (const Outcome o = Turn(yaw, turned, msg); o != Outcome::kOk) {
        msg = "close approach: " + msg;
        return o;
      }
      done = "turned " + Fixed(turned) + " of " + Fixed(yaw) + " rad";
      if (!BasePose(base, msg)) return Outcome::kFailed;
      r = CloseGeometry(base, target);
      if (std::abs(r.heading_error) > close_misalign_) {
        msg = "partial close approach, NOT at standoff: " + done + " but target still " + Fixed(r.heading_error) +
              " rad off heading; " + DescribeReach(r, standoff) + "; did not advance, capture new images and reselect";
        return Outcome::kOk;
      }
    }
    const double gap = r.range - standoff;
    if (std::abs(gap) > close_standoff_tol_) {
      const double d = std::clamp(gap, -close_step_, close_step_);
      double moved = 0.0;
      if (const Outcome o = Drive(d, moved, msg, close_approach_speed_); o != Outcome::kOk) {
        msg = "close approach" + (done.empty() ? std::string() : " after " + done) + ": " + msg;
        return o;
      }
      done += (done.empty() ? "" : ", ") + std::string(d > 0.0 ? "drove " : "backed up ") + Fixed(std::abs(moved)) +
              " of " + Fixed(std::abs(d)) + " m";
      if (!BasePose(base, msg)) return Outcome::kFailed;
      r = CloseGeometry(base, target);
    }
    if (done.empty()) done = "no base motion";
    if (AtCloseStandoff(r, standoff)) {
      msg = "at close standoff: " + done + "; " + DescribeReach(r, standoff) + "; capture new images, grasp next";
    } else {
      msg = "partial close approach, NOT at standoff: " + done + "; " + DescribeReach(r, standoff) +
            "; capture new images and approach again";
    }
    return Outcome::kOk;
  }

  Outcome CloseApproach(const PointStamped& target, std::string& msg) {
    return CloseApproach(target, msg, close_standoff_);
  }

  std::vector<Pose2D> ObjectStandoffs(const PointStamped& target, double bearing) const {
    std::vector<Pose2D> out;
    for (double dist : {0.180, 0.170, 0.185}) {
      for (double delta : {0.0, -0.35, 0.35, -0.75, 0.75}) {
        out.push_back(Facing(target.point.x, target.point.y, bearing + delta, dist));
      }
    }
    return out;
  }

  bool CartonAligned(const Pose2D& base, const PoseStamped& carton) {
    const auto& p = carton.pose.position;
    const double sx = base.x + kShoulderOffsetX * std::cos(base.yaw);
    const double sy = base.y + kShoulderOffsetX * std::sin(base.yaw);
    const double dx = p.x - sx;
    const double dy = p.y - sy;
    const double range = std::hypot(dx, dy);
    const double azimuth = std::atan2(dy, dx);
    const double error = std::remainder(YawOf(carton.pose.orientation) - azimuth,
                                        std::numbers::pi / 2.0);
    return range >= 0.19 && range <= 0.29 &&
           std::abs(NormalizeAngle(azimuth - base.yaw)) <= 0.85 &&
           std::abs(error) <= 0.075;
  }

  bool UprightCarton(const Inspect::Response& seen) {
    const auto& q = seen.pose.pose.orientation;
    return CanonicalKind(seen.kind) == "paper" && 1.0 - 2.0 * (q.x * q.x + q.y * q.y) > 0.95;
  }

  Outcome TurnTo(double heading, std::string& msg) {
    for (int i = 0; i < 4; ++i) {
      Pose2D base;
      if (!BasePose(base, msg)) return Outcome::kFailed;
      const double error = NormalizeAngle(heading - base.yaw);
      if (std::abs(error) <= 0.075) return Outcome::kOk;
      double actual;
      const auto o = Turn(0.82 * error, actual, msg);
      if (o != Outcome::kOk) return o;
    }
    msg = "could not settle on carton approach heading";
    return Outcome::kFailed;
  }

  Outcome CartonLeg(const Pose2D& goal, std::string& msg) {
    for (int i = 0; i < 16; ++i) {
      Pose2D base;
      if (!BasePose(base, msg)) return Outcome::kFailed;
      const double dx = goal.x - base.x, dy = goal.y - base.y;
      const double dist = std::hypot(dx, dy);
      if (dist <= 0.013) return TurnTo(goal.yaw, msg);
      Path path;
      if (const auto o = Plan(goal, path, msg); o != Outcome::kOk) return o;
      const bool direct = dist <= 0.45 && std::all_of(path.poses.begin(), path.poses.end(), [&](const auto& pose) {
        const auto& p = pose.pose.position;
        const double t = std::clamp(((p.x - base.x) * dx + (p.y - base.y) * dy) / (dist * dist), 0.0, 1.0);
        return std::hypot(p.x - base.x - t * dx, p.y - base.y - t * dy) <= 0.035;
      });
      if (!direct) {
        if (const auto o = Navigate({goal}, 0.035, 0.12, msg); o != Outcome::kOk) return o;
        continue;
      }
      double heading = std::atan2(dy, dx);
      const bool reverse = std::abs(NormalizeAngle(heading - base.yaw)) > std::numbers::pi / 2.0;
      if (reverse) heading = NormalizeAngle(heading + std::numbers::pi);
      if (const auto o = TurnTo(heading, msg); o != Outcome::kOk) return o;
      if (!BasePose(base, msg)) return Outcome::kFailed;
      const double along = (goal.x - base.x) * std::cos(base.yaw) + (goal.y - base.y) * std::sin(base.yaw);
      if (std::abs(along) < 0.013) continue;
      double moved;
      const double step = std::copysign(std::min(0.055, std::abs(along) - 0.006), along);
      if (const auto o = Drive(step, moved, msg, 0.05); o != Outcome::kOk) return o;
    }
    msg = "carton standoff not reached";
    return Outcome::kFailed;
  }

  Outcome DockCarton(Pose2D base, const PoseStamped& carton, std::string& msg) {
    if (CartonAligned(base, carton)) {
      msg = "carton face and gripper approach aligned";
      return Outcome::kOk;
    }
    if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
    const auto& p = carton.pose.position;
    const double yaw = YawOf(carton.pose.orientation);
    {
      const double vx = p.x - base.x;
      const double vy = p.y - base.y;
      const double bearing = std::atan2(vy, vx);
      const double face =
          yaw + std::round(NormalizeAngle(bearing - yaw) / (std::numbers::pi / 2.0)) *
                    (std::numbers::pi / 2.0);
      const double ratio = (std::cos(face) * vy - std::sin(face) * vx) / kShoulderOffsetX;
      if (std::abs(ratio) <= 1.0) {
        const double theta = NormalizeAngle(face + std::asin(ratio));
        const Pose2D predicted{base.x, base.y, theta};
        if (std::abs(NormalizeAngle(theta - base.yaw)) <= 0.85 &&
            CartonAligned(predicted, carton)) {
          const Outcome o = TurnTo(theta, msg);
          if (o == Outcome::kCanceled || o == Outcome::kPending) return o;
          if (!BasePose(base, msg)) return Outcome::kFailed;
          if (o == Outcome::kOk && CartonAligned(base, carton)) {
            msg = "carton face and gripper approach aligned";
            return Outcome::kOk;
          }
        }
      }
    }
    if (std::hypot(base.x - p.x, base.y - p.y) < 0.23) {
      const double toward = std::atan2(p.y - base.y, p.x - base.x);
      if (std::abs(NormalizeAngle(toward - base.yaw)) < 0.8) {
        double moved;
        if (const auto o = Drive(-0.16, moved, msg, 0.05); o != Outcome::kOk) return o;
        if (!BasePose(base, msg)) return Outcome::kFailed;
      }
    }
    const double bearing = std::atan2(base.y - p.y, base.x - p.x);
    std::array<double, 4> faces{yaw, yaw + std::numbers::pi / 2, yaw + std::numbers::pi,
                                yaw - std::numbers::pi / 2};
    std::sort(faces.begin(), faces.end(), [bearing](double a, double b) {
      return std::abs(NormalizeAngle(a - bearing)) < std::abs(NormalizeAngle(b - bearing));
    });
    for (const auto face : faces) {
      const Pose2D stage = Facing(p.x, p.y, face, 0.35);
      const Pose2D dock = Facing(p.x, p.y, face, 0.173);
      const double cross = std::abs((base.x - p.x) * std::sin(face) - (base.y - p.y) * std::cos(face));
      const bool stage_first = cross > 0.011 || std::abs(NormalizeAngle(face - bearing)) > 0.15;
      Path path;
      const Outcome available = Plan(stage_first ? stage : dock, path, msg);
      if (available == Outcome::kCanceled || available == Outcome::kPending) return available;
      if (available != Outcome::kOk) continue;
      if (stage_first) {
        if (const Outcome o = CartonLeg(stage, msg); o != Outcome::kOk) return o;
      }
      if (const Outcome o = CartonLeg(dock, msg); o != Outcome::kOk) return o;
      if (!BasePose(base, msg)) return Outcome::kFailed;
      if (!CartonAligned(base, carton)) {
        msg = "carton docking stopped outside jaw alignment tolerance; reobserve";
        return Outcome::kFailed;
      }
      msg = "at face-aligned carton standoff; reobserve the carton";
      return Outcome::kOk;
    }
    msg = "no collision-checked path to a carton face; reobserve";
    return Outcome::kFailed;
  }

  Outcome Approach(const VisualStep::Request& req, std::string& msg) {
    if (const Scene held = Snapshot(); held.hold != Hold::kEmpty) return ApproachBin(req, held, msg);
    if (req.point.header.frame_id.empty()) {
      msg = "approach needs a camera pixel";
      return Outcome::kFailed;
    }
    PointStamped target;
    if (const Outcome o = ResolveTarget(req.point, target, msg); o != Outcome::kOk) return o;
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    const double range = std::hypot(target.point.x - base.x, target.point.y - base.y);
    if (range > max_target_range_) {
      msg = "target " + Fixed(range) + " m away exceeds " + Fixed(max_target_range_) + " m";
      return Outcome::kFailed;
    }
    const Scene s = Snapshot();
    const auto expected = CanonicalKind(req.kind);
    if (s.hold == Hold::kEmpty && range <= close_range_ &&
        (expected.empty() || expected == "paper" || expected == "can")) {
      Inspect::Response seen;
      const auto region = MakePoint(global_frame_, now(), target.point.x, target.point.y, 0.0);
      const Outcome o = CallInspect("floor", region, expected, 0, seen, msg);
      if (o == Outcome::kCanceled || o == Outcome::kPending) return o;
      if (o == Outcome::kOk) {
        const auto seen_kind = CanonicalKind(seen.kind);
        if (expected.empty() || seen_kind == expected) {
          if (seen_kind == "paper" && UprightCarton(seen)) return DockCarton(base, seen.pose, msg);
          if (seen_kind == "can") {
            tf2::Transform item;
            tf2::fromMsg(seen.pose.pose, item);
            const auto center = item * tf2::Vector3(0.0, 0.0, 0.067);
            const bool upright = item.getBasis().getColumn(2).z() > 0.99;
            const auto target = MakePoint(global_frame_, now(), center.x(), center.y(), center.z());
            Reach r{};
            if (upright) {
              Pose2D base;
              if (!BasePose(base, msg)) return Outcome::kFailed;
              r = CloseGeometry(base, target);
            }
            if (!upright || (r.range >= 0.280 && r.range <= 0.325)) {
              for (const double dz : {upright ? 0.05 : 0.008, 0.0}) {
                auto query = std::make_shared<CheckReach::Request>();
                query->point = MakePoint(global_frame_, now(), center.x(), center.y(), center.z() + dz);
                query->fixed_pitch = upright && dz > 0.0;
                query->pitch = query->fixed_pitch ? 0.8 : 0.0;
                CheckReach::Response reach;
                if (const auto ro = CallService<CheckReach>(reach_client_, query, 5.0, false, reach, msg); ro != Outcome::kOk) {
                  return ro;
                }
                if (reach.reachable) {
                  msg = "can is within arm reach";
                  return Outcome::kOk;
                }
              }
              if (upright &&
                  (AtCloseStandoff(r, 0.300) ||
                   (std::abs(r.range - 0.300) <= close_standoff_tol_ && std::abs(r.heading_error) <= close_spin_tol_))) {
                msg = "upright can unreachable by arm IK at close standoff; " + DescribeReach(r, 0.300);
                return Outcome::kFailed;
              }
            }
            return upright ? CloseApproach(target, msg, 0.300) : CloseApproach(target, msg);
          }
        }
      }
    }
    if (s.hold == Hold::kEmpty && range <= close_range_) return CloseApproach(target, msg);
    if (s.hold != Hold::kEmpty) {
      msg = "hold changed during approach; no navigation";
      return Outcome::kFailed;
    }
    const double bearing = std::atan2(base.y - target.point.y, base.x - target.point.x);
    if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
    if (const Outcome o = Navigate(ObjectStandoffs(target, bearing), 0.045, 0.10, msg); o != Outcome::kOk) return o;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    msg = std::string("at object standoff; target ") +
          (InArmReach(base, target.point.x, target.point.y) ? "within" : "outside") + " arm reach";
    return Outcome::kOk;
  }

  Outcome ApproachBin(const VisualStep::Request& req, const Scene& s, std::string& msg) {
    if (s.hold != Hold::kHeld) {
      msg = "bin approach needs a verified held object (holding " + HoldingLabel(s) + "); no navigation";
      return Outcome::kFailed;
    }
    if (!req.kind.empty() && CanonicalKind(req.kind) != s.held_kind) {
      msg = "approach kind '" + req.kind + "' does not match held " + s.held_kind + "; no navigation";
      return Outcome::kFailed;
    }
    BinObservation bin;
    bool cached = false;
    if (const Outcome o = AcquireBin(req.point, s, bin, cached, msg); o != Outcome::kOk) {
      msg += "; no navigation toward an unverified bin";
      return o;
    }
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    if (const double range = std::hypot(bin.cx - base.x, bin.cy - base.y); range > max_target_range_) {
      msg = "bin center " + Fixed(range) + " m away exceeds " + Fixed(max_target_range_) + " m";
      return Outcome::kFailed;
    }
    double front = 0.0;
    if (const Outcome o = PrepareBase(msg, &front); o != Outcome::kOk) return o;
    const double dock = DockDistance(front);
    std::vector<Pose2D> goals;
    for (const double extra : {0.0, 0.02, 0.05}) goals.push_back(BinDock(bin, dock + extra));
    if (const Outcome o = Navigate(goals, 0.055, 0.12, msg); o != Outcome::kOk) return o;
    msg = "at bin standoff " + Fixed(dock) + " m from tag " + std::to_string(bin.tag_id) + " bin center (forward extent " +
          Fixed(front) + " m, " + (cached ? "cached" : "new") + " Pi observation); place next";
    return Outcome::kOk;
  }

  bool CameraPose(const std::string& name, tf2::Transform& pose, CameraInfo::ConstSharedPtr& info, std::string& why) {
    Camera* cam = FindCamera(name);
    {
      std::lock_guard lock(state_mutex_);
      if (cam) info = cam->rgb_info;
    }
    if (!cam || !info) {
      why = name + ": no camera info";
      return false;
    }
    try {
      tf2::fromMsg(tf_buffer_->lookupTransform(global_frame_, info->header.frame_id, tf2::TimePointZero,
                                               tf2::durationFromSec(0.5))
                       .transform,
                   pose);
      return true;
    } catch (const tf2::TransformException& e) {
      why = name + " camera tf: " + e.what();
      return false;
    }
  }

  Outcome View(const VisualStep::Request& req, std::string& msg) {
    const bool move = req.turn != 0.0 || req.distance != 0.0;
    const bool wrist = !move && !req.point.header.frame_id.empty() &&
                       (req.kind.empty() || TagForKind(CanonicalKind(req.kind)) >= 0);
    const bool look = req.kind == "look" || wrist;
    if (!move && !look) {
      msg = "view needs a target pixel (wrist look), turn/distance for a small orbit, or kind=look";
      return Outcome::kFailed;
    }
    if (look && Snapshot().hold != Hold::kEmpty) {
      msg = "sort_arm look is only allowed with an empty gripper";
      return Outcome::kFailed;
    }
    std::optional<PointStamped> seen;
    if (wrist) {
      PointStamped target;
      if (const Outcome o = ResolveTarget(req.point, target, msg); o != Outcome::kOk) return o;
      seen = target;
    }
    if (look && !move && Snapshot().arm == ArmPose::kLook) {
      msg = "wrist is already in the sort_arm look pose, another look would not move the camera; "
            "give a small orbit turn (|turn| <= " + Fixed(max_view_orbit_) + " rad) or scan/advance";
      return Outcome::kFailed;
    }
    tf2::Transform before;
    CameraInfo::ConstSharedPtr wrist_info;
    if (look && !CameraPose("d435", before, wrist_info, msg)) return Outcome::kFailed;
    if (move) {
      PointStamped target;
      if (const Outcome o = ResolveTarget(req.point, target, msg); o != Outcome::kOk) return o;
      seen = target;
      Pose2D base;
      if (!BasePose(base, msg)) return Outcome::kFailed;
      const double radius = req.distance != 0.0 ? req.distance
                                                : std::hypot(base.x - target.point.x, base.y - target.point.y);
      if (!std::isfinite(req.turn) || std::abs(req.turn) > max_view_orbit_ || !std::isfinite(radius) ||
          radius < min_view_radius_ || radius > max_view_radius_) {
        msg = "view orbit must be within +/-" + Fixed(max_view_orbit_) + " rad at radius [" + Fixed(min_view_radius_) +
              ", " + Fixed(max_view_radius_) + "] m";
        return Outcome::kFailed;
      }
      const double bearing = std::atan2(base.y - target.point.y, base.x - target.point.x) + req.turn;
      const Pose2D goal = Facing(target.point.x, target.point.y, bearing, radius);
      if (std::hypot(goal.x - base.x, goal.y - base.y) > max_view_move_) {
        msg = "viewpoint farther than " + Fixed(max_view_move_) + " m";
        return Outcome::kFailed;
      }
      if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
      if (const Outcome o = Navigate({goal}, 0.045, 0.10, msg); o != Outcome::kOk) return o;
    }
    if (look) {
      SortArm::Response res;
      Mutate([](Scene& s) { s.arm = ArmPose::kUnknown; });
      if (const Outcome o = CallSortArm("look", "", PoseStamped(), res, msg); o != Outcome::kOk) return o;
      Mutate([](Scene& s) { s.arm = ArmPose::kLook; });
      OdomState anchor;
      if (!WaitStill(4.0, anchor, msg)) return Stop();
    }
    std::string note;
    if (look) {
      tf2::Transform after;
      if (!CameraPose("d435", after, wrist_info, msg)) {
        msg = "look done but camera pose unknown: " + msg;
        return Outcome::kFailed;
      }
      const double shift = (after.getOrigin() - before.getOrigin()).length();
      const double rot = before.getRotation().angleShortestPath(after.getRotation());
      if (shift < 0.02 && rot < 0.05) {
        msg = "wrist camera did not shift (" + Fixed(shift) + " m, " + Fixed(rot) +
              " rad); view unchanged, give a small orbit turn or scan/advance";
        return Outcome::kFailed;
      }
      note = " with wrist look (wrist camera moved " + Fixed(shift) + " m, " + Fixed(rot) + " rad)";
      if (seen) {
        const tf2::Vector3 p = after.inverse() * tf2::Vector3(seen->point.x, seen->point.y, seen->point.z);
        const bool front = p.z() > 0.05;
        const double u = front ? wrist_info->k[0] * p.x() / p.z() + wrist_info->k[2] : -1.0;
        const double v = front ? wrist_info->k[4] * p.y() / p.z() + wrist_info->k[5] : -1.0;
        const bool inside = front && u >= 0.0 && v >= 0.0 && u < wrist_info->width && v < wrist_info->height;
        note += inside ? "; target expected near pixel (" + Fixed(u) + ", " + Fixed(v) + ") in the latest wrist image"
                       : "; target is NOT in the new wrist view, reselect from new images";
      }
    }
    msg = "new viewpoint" + note + "; capture new images";
    return Outcome::kOk;
  }

  std::vector<tf2::Vector3> HeldCloud(const std::string& kind, const PoseStamped& item, const PoseStamped& tool,
                                      std::string& note) {
    note = "class bound " + Fixed(ItemBound(kind)) + " m";
    const auto norm = [](const geometry_msgs::msg::Quaternion& q) {
      return std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    };
    if (item.header.frame_id.empty() || tool.header.frame_id.empty() || !(norm(item.pose.orientation) > 0.5) ||
        !(norm(tool.pose.orientation) > 0.5)) {
      return {};
    }
    tf2::Transform to_item;
    tf2::Transform to_tool;
    try {
      tf2::fromMsg(tf_buffer_->lookupTransform(base_frame_, item.header.frame_id, tf2::TimePointZero,
                                               tf2::durationFromSec(0.5))
                       .transform,
                   to_item);
      tf2::fromMsg(tf_buffer_->lookupTransform(base_frame_, tool.header.frame_id, tf2::TimePointZero,
                                               tf2::durationFromSec(0.5))
                       .transform,
                   to_tool);
    } catch (const tf2::TransformException&) {
      return {};
    }
    tf2::Transform item_tf;
    tf2::Transform tool_tf;
    tf2::fromMsg(item.pose, item_tf);
    tf2::fromMsg(tool.pose, tool_tf);
    item_tf.setRotation(item_tf.getRotation().normalized());
    tool_tf.setRotation(tool_tf.getRotation().normalized());
    const tf2::Transform rel = (to_tool * tool_tf).inverse() * (to_item * item_tf);
    const tf2::Vector3 grip = rel.inverse() * tf2::Vector3(0.0, 0.0, 0.0);
    double half = 0.0;
    double top = 0.0;
    for (const auto& p : ItemParts(kind)) {
      half = std::max({half, 0.5 * p.sx, 0.5 * p.sy});
      top = std::max(top, p.z1);
    }
    if (std::hypot(grip.x(), grip.y()) > half + 0.02 || grip.z() < -0.02 || grip.z() > top + 0.02) return {};
    std::vector<tf2::Vector3> out;
    for (const auto& p : ItemCloud(kind, kGraspItemMargin)) out.push_back(rel * p);
    note = "from observed item pose and grasp tool pose";
    return out;
  }

  Outcome GraspStep(const VisualStep::Request& req, std::string& msg) {
    const std::string kind = CanonicalKind(req.kind);
    if (TagForKind(kind) < 0) {
      msg = "grasp kind must be can, pet, or paper";
      return Outcome::kFailed;
    }
    if (Snapshot().hold != Hold::kEmpty) {
      msg = "gripper is not known empty";
      return Outcome::kFailed;
    }
    PointStamped target;
    if (const Outcome o = ResolveTarget(req.point, target, msg); o != Outcome::kOk) return o;
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) return Stop();
    Inspect::Response seen;
    const PointStamped region = MakePoint(global_frame_, now(), target.point.x, target.point.y, 0.0);
    if (const Outcome o = CallInspect("floor", region, kind, 0, seen, msg); o != Outcome::kOk) return o;
    const std::string observed = CanonicalKind(seen.kind);
    if (observed != kind) {
      msg = "measured '" + observed + "' near the point, requested '" + kind + "'";
      return Outcome::kFailed;
    }
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    if (UprightCarton(seen) && !CartonAligned(base, seen.pose)) {
      const PoseStamped previous = seen.pose;
      if (const Outcome o = DockCarton(base, previous, msg); o != Outcome::kOk) return o;
      if (!WaitStill(4.0, anchor, msg)) return Stop();
      if (const Outcome o = CallInspect("floor", region, kind, 0, seen, msg); o != Outcome::kOk) return o;
      const auto& p = seen.pose.pose.position;
      if (!BasePose(base, msg)) return Outcome::kFailed;
      if (!UprightCarton(seen) || std::hypot(p.x - previous.pose.position.x, p.y - previous.pose.position.y) > 0.02 ||
          !CartonAligned(base, seen.pose)) {
        msg = "carton pose or alignment changed after docking; reobserve before grasp";
        return Outcome::kFailed;
      }
    }

    if (kind == "pet" && Snapshot().arm != ArmPose::kStowed) {
      if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
      if (!CheckAnchor(anchor, msg)) return Outcome::kFailed;
      Inspect::Response second;
      if (const Outcome o = CallInspect("floor", region, kind, 0, second, msg); o != Outcome::kOk) return o;
      const auto& a = seen.pose.pose.position;
      const auto& b = second.pose.pose.position;
      if (CanonicalKind(second.kind) != kind || std::hypot(b.x - a.x, b.y - a.y) > 0.02 ||
          std::abs(b.z - a.z) > 0.015) {
        msg = "bottle pose changed between wrist observations; reobserve before grasp";
        return Outcome::kFailed;
      }
      seen = std::move(second);
    }
    if (!CheckAnchor(anchor, msg)) return Outcome::kFailed;
    std::string id;
    Mutate([&](Scene& s) {
      do {
        id = "vis" + std::to_string(s.next_id++) + "_" + kind;
      } while (std::any_of(s.placements.begin(), s.placements.end(), [&](const auto& p) { return p.object_id == id; }));
      s.bin.reset();
      s.bin_for.clear();
      s.arm = ArmPose::kUnknown;
      s.target = MakePoint(global_frame_, seen.pose.header.stamp, seen.pose.pose.position.x,
                           seen.pose.pose.position.y, seen.pose.pose.position.z);
    });
    Grasp::Goal goal;
    goal.object_id = id;
    goal.target = seen.pose;
    goal.observed_class = kind;
    goal.grasp_offset = 0.0;
    goal.fixed_pitch = false;
    goal.pitch = 0.0;
    goal.lift = 0.0;
    Grasp::Result res;
    std::string why;
    const Outcome o = RunAction<Grasp>(grasp_client_, goal, 260.0,
                                       [this, anchor](std::string& w) { return CheckAnchor(anchor, w); }, res, why);
    if (o == Outcome::kOk && res.success) {
      std::string shape_note;
      auto cloud = HeldCloud(kind, seen.pose, res.tool, shape_note);
      Mutate([&](Scene& s) {
        s.hold = Hold::kHeld;
        s.held_kind = kind;
        s.held_id = id;
        s.min_finger = std::max(kMinFinger, res.gripper - 0.005);
        s.held_cloud = std::move(cloud);
        s.target.reset();
      });
      msg = "grasped " + id + " (gripper " + Fixed(res.gripper) + "; held footprint " + shape_note + ")";
      return Outcome::kOk;
    }
    if (o == Outcome::kPending) {
      Mutate([&](Scene& s) {
        s.hold = Hold::kPending;
        s.held_kind = kind;
        s.held_id = id;
      });
      msg = "grasp " + id + ": " + why;
      return o;
    }
    msg = "grasp " + id + ": " + (res.message.empty() ? why : res.message) + "; grasp_server holds nothing";
    return o == Outcome::kOk ? Outcome::kFailed : o;
  }

  Outcome Place(const VisualStep::Request& req, std::string& msg) {
    const Scene s = Snapshot();
    if (s.hold != Hold::kHeld) {
      msg = "no verified held object to place";
      return Outcome::kFailed;
    }
    if (!req.kind.empty() && CanonicalKind(req.kind) != s.held_kind) {
      msg = "place kind '" + req.kind + "' does not match held " + s.held_kind;
      return Outcome::kFailed;
    }
    return req.action == "place_floor" ? PlaceFloor(req, s, msg) : PlaceBin(req, s, msg);
  }

  Outcome PlaceFloor(const VisualStep::Request& req, const Scene& s, std::string& msg) {
    const bool search = req.point.header.frame_id.empty();
    PointStamped target;
    if (search) {
      target = MakePoint(base_frame_, now(), 0.22, 0.0, 0.0);
    } else if (const auto o = ResolveTarget(req.point, target, msg); o != Outcome::kOk) {
      return o;
    }
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) return Stop();
    Inspect::Response support;
    if (const auto o = CallInspect(search ? "find_floor" : "clear_floor", target, "", 0, support, msg); o != Outcome::kOk) return o;
    return Release(s, true, BinObservation{}, support.pose, msg);
  }

  Outcome PlaceBin(const VisualStep::Request& req, const Scene& s, std::string& msg) {
    BinObservation bin;
    bool cached = false;
    if (const Outcome o = AcquireBin(req.point, s, bin, cached, msg); o != Outcome::kOk) {
      msg += "; no placement toward an unverified bin";
      return o;
    }
    const PoseStamped center = MakePose(global_frame_, now(), bin.cx, bin.cy, 0.0, std::atan2(bin.ny, bin.nx));
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    const Reach r = CloseGeometry(base, MakePoint(global_frame_, now(), bin.cx, bin.cy, bin.tz));
    std::string first;
    if (r.range <= place_arm_range_ && std::abs(r.azimuth) <= place_arm_azimuth_ &&
        (base.x - bin.cx) * bin.nx + (base.y - bin.cy) * bin.ny > kBinHalfDepth) {
      bool retry = false;
      Outcome o = Release(s, false, bin, center, msg, &retry);
      if (retry && (msg == "sort_arm place rejected: base is moving: stop base before placing" ||
                    msg == "sort_arm place rejected: base is moving")) {
        const Scene now_scene = Snapshot();
        if (now_scene.hold != Hold::kHeld || now_scene.held_id != s.held_id) return o;
        RCLCPP_WARN(get_logger(), "%s; settling and retrying arm-only place once", msg.c_str());
        retry = false;
        o = Release(s, false, bin, center, msg, &retry);
      }
      if (!retry) return o;
      first = "arm-only place at stopped base (bin center " + Fixed(r.range) + " m, " + Fixed(r.azimuth) +
              " rad from shoulder): " + msg;
      RCLCPP_WARN(get_logger(), "%s; trying bin dock", first.c_str());
    }
    const auto cause = [&](const std::string& m) { return first.empty() ? m : first + "; then " + m; };
    double front = 0.0;
    if (const Outcome o = PrepareBase(msg, &front); o != Outcome::kOk) {
      msg = cause(msg);
      return o;
    }
    const double dist = DockDistance(front);
    if (!BasePose(base, msg)) return Outcome::kFailed;
    const Pose2D dock = BinDock(bin, dist);
    const double along = (base.x - bin.cx) * bin.nx + (base.y - bin.cy) * bin.ny;
    if (std::hypot(base.x - dock.x, base.y - dock.y) > 0.035 || std::abs(NormalizeAngle(base.yaw - dock.yaw)) > 0.08 ||
        along < dist - 0.005) {
      const Outcome o = Navigate({dock, BinDock(bin, dist + 0.025)}, 0.045, 0.10, msg);
      if (o != Outcome::kOk) {
        msg = cause("bin dock refine: " + msg);
        return o;
      }
      if (!BasePose(base, msg)) return Outcome::kFailed;
      if ((base.x - bin.cx) * bin.nx + (base.y - bin.cy) * bin.ny < dist - 0.01) {
        msg = cause("base stopped inside the safe bin dock distance " + Fixed(dist) + " m; no place");
        return Outcome::kFailed;
      }
    } else if (!first.empty()) {
      msg = first + "; base already at bin dock " + Fixed(dist) + " m, no repeat";
      return Outcome::kFailed;
    }
    const Outcome o = Release(s, false, bin, center, msg);
    if (o != Outcome::kOk && !first.empty()) msg = cause("after dock: " + msg);
    return o;
  }

  Outcome Release(const Scene& s, bool floor, const BinObservation& bin, const PoseStamped& center, std::string& msg,
                  bool* retry = nullptr) {
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) return Stop();
    if (!CheckHeld(msg)) {
      MarkSuspect();
      return Outcome::kFailed;
    }
    SortArm::Response res;
    Mutate([](Scene& sc) { sc.arm = ArmPose::kUnknown; });
    std::shared_future<SortArm::Response::SharedPtr> late;
    const Outcome o = CallSortArm(floor ? "place_floor" : "place", s.held_id, center, res, msg, &late);
    const bool released = o == Outcome::kOk || res.message.find("released") != std::string::npos;
    if (released) {
      Mutate([&](Scene& sc) {
        sc.hold = Hold::kEmpty;
        sc.held_kind.clear();
        sc.held_id.clear();
        sc.held_cloud.clear();
        sc.min_finger = kMinFinger;
        sc.bin.reset();
        sc.bin_for.clear();
        if (!floor) sc.placements.push_back({bin, s.held_id, false});
      });
      if (floor) {
        if (o == Outcome::kOk) msg = "placed " + s.held_id + " on the floor; gripper empty";
        return o;
      }
      msg = o == Outcome::kOk ? "released " + s.held_id + " into tag " + std::to_string(bin.tag_id) +
                                    " bin; verify next"
                              : msg + "; object released, verify next";
      return o;
    }
    if (o == Outcome::kPending) {
      Mutate([&](Scene& sc) {
        sc.hold = Hold::kPending;
        if (late.valid() && sc.held_id == s.held_id) sc.late = LateRelease{late, s.held_id, floor, bin, std::nullopt};
      });
      if (late.valid()) msg += "; release outcome will be reconciled when sort_arm responds";
      return o;
    }
    std::string held_why;
    if (!CheckHeld(held_why)) {
      MarkSuspect();
      msg += "; " + held_why;
      return o;
    }
    if (retry) *retry = o == Outcome::kFailed;
    return o;
  }

  void ReconcileLateRelease() {
    bool finger_valid = false;
    double finger = 0.0;
    Clock::time_point finger_stamp;
    {
      std::lock_guard lock(state_mutex_);
      finger_valid = joints_.finger_valid;
      finger = joints_.finger;
      finger_stamp = joints_.finger_stamp;
    }
    std::string note;
    bool warn = true;
    {
      std::lock_guard lock(scene_mutex_);
      Scene& sc = scene_;
      if (!sc.late || sc.late->future.wait_for(0s) != std::future_status::ready) return;
      LateRelease& late = *sc.late;
      if (sc.hold != Hold::kPending || sc.held_id != late.held_id) {
        note = "late sort_arm response for " + late.held_id + " discarded; scene no longer awaits it";
        sc.late.reset();
      } else {
        const SortArm::Response::SharedPtr res = late.future.get();
        const std::string op = late.floor ? "place_floor" : "place";
        const std::string text = res ? res->message : std::string("empty response");
        if (res && (res->success || res->message.find("released") != std::string::npos)) {
          const std::string id = late.held_id;
          const bool floor = late.floor;
          const BinObservation bin = late.bin;
          sc.hold = Hold::kEmpty;
          sc.held_kind.clear();
          sc.held_id.clear();
          sc.held_cloud.clear();
          sc.min_finger = kMinFinger;
          sc.bin.reset();
          sc.bin_for.clear();
          sc.arm = ArmPose::kUnknown;
          if (!floor && std::none_of(sc.placements.begin(), sc.placements.end(),
                                     [&](const Placement& p) { return p.object_id == id; })) {
            sc.placements.push_back({bin, id, false});
          }
          sc.late.reset();
          warn = false;
          note = "late sort_arm " + op + " of " + id + " released (" + text + ")" +
                 (floor ? "; gripper empty" : "; placement recorded unverified, verify next");
        } else {
          const auto now = Clock::now();
          if (!late.ready_at) late.ready_at = now;
          const bool fresh = finger_valid && finger_stamp > *late.ready_at;
          if (!fresh && now - *late.ready_at < 2 * Secs(std::max(1.0, state_timeout_))) return;
          const bool credible = res && fresh && std::isfinite(finger) && finger >= sc.min_finger;
          sc.hold = credible ? Hold::kHeld : Hold::kSuspect;
          sc.arm = ArmPose::kUnknown;
          note = "late sort_arm " + op + " of " + late.held_id + " failed (" + text + "); " +
                 (credible ? "grip retained at aperture " + Fixed(finger) + ", hold restored"
                           : std::string(fresh ? "gripper aperture " + Fixed(finger) + " below threshold"
                                               : "no fresh gripper state") +
                                 ", hold suspect");
          sc.late.reset();
        }
      }
    }
    if (warn) {
      RCLCPP_WARN(get_logger(), "%s", note.c_str());
    } else {
      RCLCPP_INFO(get_logger(), "%s", note.c_str());
    }
  }

  Outcome Verify(std::string& msg, const std::string& kind = "") {
    const Scene s = Snapshot();
    const bool filter_kind = !kind.empty();
    const std::string want_kind = filter_kind ? CanonicalKind(kind) : std::string();
    const Placement* chosen = nullptr;
    for (auto it = s.placements.rbegin(); it != s.placements.rend(); ++it) {
      if (filter_kind && it->bin.kind != want_kind) continue;
      if (!it->verified) {
        chosen = &(*it);
        break;
      }
      if (!chosen) chosen = &(*it);
    }
    if (!chosen) {
      msg = filter_kind ? "no " + (want_kind.empty() ? kind : want_kind) + " placed to verify"
                        : "nothing placed to verify";
      return Outcome::kFailed;
    }
    if (chosen->verified) {
      msg = chosen->object_id + " already verified";
      return Outcome::kOk;
    }
    OdomState anchor;
    if (!WaitStill(4.0, anchor, msg)) return Stop();
    const auto& bin = chosen->bin;
    const std::string target_id = chosen->object_id;
    Inspect::Response res;
    const PointStamped region = MakePoint(global_frame_, now(), bin.cx, bin.cy, 0.0);
    if (const Outcome o = CallInspect("inside", region, bin.kind, bin.tag_id, res, msg); o != Outcome::kOk) {
      if (o == Outcome::kFailed && s.hold == Hold::kEmpty) {
        msg += "; release recorded, count unchanged; continue with remaining items and revisit this bin";
      }
      return o;
    }
    if (CanonicalKind(res.kind) != bin.kind) {
      msg = "inside bin observed '" + res.kind + "', expected '" + bin.kind + "'";
      return Outcome::kFailed;
    }
    bool counted = false;
    Mutate([&](Scene& sc) {
      for (auto& p : sc.placements) {
        if (p.object_id == target_id && !p.verified) {
          p.verified = true;
          ++sc.deposited;
          counted = true;
          break;
        }
      }
    });
    msg = counted ? "confirmed " + bin.kind + " inside tag " + std::to_string(bin.tag_id) + " bin"
                  : "placement changed during verify";
    return counted ? Outcome::kOk : Outcome::kFailed;
  }

  std::string StatusText() {
    const Scene s = Snapshot();
    std::string text = std::string(busy_ ? "busy" : "idle") + " inflight=" + std::to_string(inflight_.load());
    text += " arm=" + std::string(s.arm == ArmPose::kStowed ? "stowed" : s.arm == ArmPose::kLook ? "look" : "unknown");
    text += " target=" + (s.target ? "(" + Fixed(s.target->point.x) + "," + Fixed(s.target->point.y) + ")" : "none");
    text += " bin=" + (s.bin ? std::to_string(s.bin->tag_id) + "@(" + Fixed(s.bin->cx) + "," + Fixed(s.bin->cy) + ")"
                             : "none");
    if (!s.placements.empty()) {
      const auto& last = s.placements.back();
      text += " placed=" + last.object_id + (last.verified ? "(verified)" : "(unverified)");
      std::string pending_tags;
      for (const auto& p : s.placements) {
        if (!p.verified) {
          if (!pending_tags.empty()) pending_tags += ",";
          pending_tags += std::to_string(p.bin.tag_id);
        }
      }
      if (!pending_tags.empty()) text += " pending=" + pending_tags;
    }
    if (s.late) text += " late_release=" + s.late->held_id;
    std::lock_guard lock(state_mutex_);
    if (!legacy_stage_.empty()) text += " legacy=" + legacy_stage_;
    return text;
  }

  void Fill(VisualStep::Response& res, Outcome o, const std::string& msg) {
    const Scene s = Snapshot();
    res.success = o == Outcome::kOk;
    res.message = Prefix(o) + msg;
    res.holding = HoldingLabel(s);
    res.deposited = s.deposited;
  }

  void Cancel(VisualStep::Response& res) {
    if (!busy_) {
      Fill(res, inflight_ > 0 ? Outcome::kPending : Outcome::kOk,
           inflight_ > 0 ? "no active step; earlier downstream motion still running" : "nothing active");
      return;
    }
    cancel_ = true;
    const auto end = Clock::now() + Secs(cancel_wait_ + 3.0);
    while (busy_ && Clock::now() < end) std::this_thread::sleep_for(20ms);
    if (busy_) {
      Fill(res, Outcome::kPending, "cancel requested; step still unwinding");
    } else if (inflight_ > 0) {
      Fill(res, Outcome::kPending, "step stopped; downstream motion still active");
    } else {
      Fill(res, Outcome::kOk, "active step canceled and downstream stopped");
    }
  }

  static double ArrivalYaw(const Path& path, const Pose2D& base, double tx, double ty) {
    if (!path.poses.empty()) {
      const auto& back = path.poses.back().pose.position;
      for (double min_d : {0.10, 0.05}) {
        for (size_t i = path.poses.size(); i-- > 0;) {
          const auto& p = path.poses[i].pose.position;
          if (std::hypot(back.x - p.x, back.y - p.y) >= min_d) {
            return std::atan2(back.y - p.y, back.x - p.x);
          }
        }
      }
    }
    const double dx = tx - base.x;
    const double dy = ty - base.y;
    return std::hypot(dx, dy) > 0.05 ? std::atan2(dy, dx) : base.yaw;
  }

  Outcome NavigateStep(const VisualStep::Request& req, std::string& msg) {
    const Hold hold = Snapshot().hold;
    if (hold != Hold::kEmpty && hold != Hold::kHeld) {
      msg = "navigate is only allowed with an empty gripper or a verified held object";
      return Outcome::kFailed;
    }
    const bool held = hold == Hold::kHeld;
    if (!req.kind.empty() || req.turn != 0.0 || req.distance != 0.0) {
      msg = "navigate does not accept kind, turn, or distance";
      return Outcome::kFailed;
    }
    if (req.point.header.frame_id != global_frame_) {
      msg = "navigate requires point.header.frame_id '" + global_frame_ + "'";
      return Outcome::kFailed;
    }
    const double tx = req.point.point.x;
    const double ty = req.point.point.y;
    if (!std::isfinite(tx) || !std::isfinite(ty)) {
      msg = "navigate target x, y must be finite";
      return Outcome::kFailed;
    }
    Pose2D base;
    if (!BasePose(base, msg)) return Outcome::kFailed;
    const double range = std::hypot(tx - base.x, ty - base.y);
    if (range > 1.5) {
      msg = "target " + Fixed(range) + " m away exceeds 1.500 m";
      return Outcome::kFailed;
    }
    if (const Outcome o = PrepareBase(msg); o != Outcome::kOk) return o;
    std::string why;
    const int attempts = std::max(1, max_follow_attempts_);
    for (int attempt = 1; attempt <= attempts; ++attempt) {
      if (cancel_) {
        msg = "canceled";
        return Outcome::kCanceled;
      }
      if (!BasePose(base, msg)) return Outcome::kFailed;
      const double dx = tx - base.x;
      const double dy = ty - base.y;
      const double bearing = std::hypot(dx, dy) > 0.05 ? std::atan2(dy, dx) : base.yaw;
      Pose2D goal{tx, ty, bearing};
      Path path;
      const Outcome planned = Plan(goal, path, why);
      if (planned != Outcome::kOk) {
        msg = planned == Outcome::kFailed ? "no checked plan to target: " + why : why;
        return planned;
      }
      goal.yaw = ArrivalYaw(path, base, tx, ty);
      path.poses.back().pose.orientation = OrientationOf(goal.yaw);

      const std::string controller = attempt == 1 && !held ? "FollowPath" : controller_id_;
      const Outcome o = Follow(goal, path, 0.15, std::nullopt, msg, controller, "patrol_goal_checker");
      if (o == Outcome::kOk) {
        if (!BasePose(base, msg)) return Outcome::kFailed;
        const double err = std::hypot(base.x - tx, base.y - ty);
        msg = "reached (" + Fixed(base.x) + ", " + Fixed(base.y) + "), " + Fixed(err) + " m from (" + Fixed(tx) +
              ", " + Fixed(ty) + "); capture new images";
        return Outcome::kOk;
      }
      if (o != Outcome::kFailed || cancel_ || Snapshot().hold == Hold::kSuspect) return o;
      why = msg;
      RCLCPP_WARN(get_logger(), "navigate %s attempt %d/%d failed: %s", controller.c_str(), attempt, attempts, msg.c_str());
    }
    msg = "FollowPath failed after " + std::to_string(attempts) + " bounded attempt(s); last: " + why;
    return Outcome::kFailed;
  }

  Outcome RememberBin(const VisualStep::Request& req, std::string& msg) {
    const Scene s = Snapshot();
    if (s.hold != Hold::kHeld || s.held_id.empty()) {
      msg = "remember_bin requires a confirmed held object";
      return Outcome::kFailed;
    }
    if (req.kind != s.held_kind) {
      msg = "held object is '" + s.held_kind + "', not '" + req.kind + "'";
      return Outcome::kFailed;
    }
    const int32_t tag = TagForKind(s.held_kind);
    if (tag < 0) {
      msg = "no tag mapping for held class '" + s.held_kind + "'";
      return Outcome::kFailed;
    }
    if (s.bin && s.bin_for == s.held_id && s.bin->kind == s.held_kind && s.bin->tag_id == tag) {
      msg = "cached Pi tag " + std::to_string(tag) + " for " + s.held_id;
      return Outcome::kOk;
    }
    const std::string& frame = req.point.header.frame_id;
    const Camera* cam = frame.empty() ? nullptr : FindCamera(frame);
    if (!cam || cam->name != "pi") {
      msg = "remember_bin requires a Pi optical frame, not '" + frame + "'";
      return Outcome::kFailed;
    }
    const auto& stamp = req.point.header.stamp;
    if (stamp.sec < 0 || (stamp.sec == 0 && stamp.nanosec == 0)) {
      msg = "remember_bin requires a positive nonzero point stamp";
      return Outcome::kFailed;
    }
    if (!std::isfinite(req.point.point.x) || !std::isfinite(req.point.point.y)) {
      msg = "remember_bin requires finite pixel x/y";
      return Outcome::kFailed;
    }
    BinObservation bin;
    if (const Outcome o = ObserveBin(req.point, s, bin, msg, true); o != Outcome::kOk) return o;
    msg = "cached Pi tag " + std::to_string(bin.tag_id) + " for " + s.held_id;
    return Outcome::kOk;
  }

  Outcome Dispatch(const VisualStep::Request& req, std::string& msg) {
    if (req.action == "scan") return Scan(req, msg);
    if (req.action == "advance") return Advance(req, msg);
    if (req.action == "approach") return Approach(req, msg);
    if (req.action == "navigate") return NavigateStep(req, msg);
    if (req.action == "view") return View(req, msg);
    if (req.action == "grasp") return GraspStep(req, msg);
    if (req.action == "place" || req.action == "place_floor") return Place(req, msg);
    if (req.action == "remember_bin") return RememberBin(req, msg);
    if (req.action == "verify") return Verify(msg, req.kind);
    msg = "unknown action '" + req.action + "'";
    return Outcome::kFailed;
  }

  void OnStep(const VisualStep::Request& req, VisualStep::Response& res) {
    ReconcileLateRelease();
    if (req.action == "status") return Fill(res, Outcome::kOk, StatusText());
    if (req.action == "cancel") return Cancel(res);
    if (busy_.exchange(true)) return Fill(res, Outcome::kFailed, "another step is active");
    BusyGuard guard{busy_};
    cancel_ = false;
    applied_.reset();
    std::string msg;
    if (!Ready(msg)) return Fill(res, Outcome::kFailed, "not ready: " + msg);
    const Outcome o = Dispatch(req, msg);
    const Scene after = Snapshot();
    if (after.hold == Hold::kEmpty) {
      Footprint fp;
      std::string why;
      if (MeasureFootprint(after, fp, why)) PublishFootprint(fp.hull);
    }
    Fill(res, o, req.action + ": " + msg);
    RCLCPP_INFO(get_logger(), "visual_step %s", res.message.c_str());
  }

  std::optional<Applied> applied_;
  std::array<std::pair<std::vector<double>, Clock::time_point>, 2> acks_{};
  std::vector<rclcpp::Publisher<geometry_msgs::msg::Polygon>::SharedPtr> footprints_;
  std::vector<rclcpp::Subscription<geometry_msgs::msg::PolygonStamped>::SharedPtr> footprint_acks_;
  std::string global_frame_;
  std::string base_frame_;
  std::string planner_id_;
  std::string controller_id_;
  std::string goal_checker_id_;
  std::string progress_checker_id_;
  std::string path_handler_id_;
  double state_timeout_;
  double hold_speed_limit_;
  double hold_turn_limit_;
  double hold_drift_limit_;
  double hold_drift_yaw_limit_;
  double bin_dock_offset_;
  double bin_tag_depth_offset_;
  double max_scan_turn_;
  double max_advance_;
  double max_backup_;
  double advance_speed_;
  double held_speed_;
  double close_approach_speed_;
  double turn_speed_;
  double max_path_length_;
  double max_target_range_;
  double max_view_orbit_;
  double min_view_radius_;
  double max_view_radius_;
  double max_view_move_;
  double cancel_wait_;
  double close_range_;
  double close_standoff_;
  double close_standoff_tol_;
  double close_step_;
  double close_spin_tol_;
  double close_misalign_;
  double no_progress_window_;
  int max_plan_attempts_;
  int max_follow_attempts_;
  double footprint_padding_;
  double footprint_ack_timeout_;
  double bin_dock_margin_;
  double place_arm_range_;
  double place_arm_azimuth_;
  Clock::time_point started_;
  double fixed_bin_radius_ = 0.32;
  double fixed_bin_angle_ = 40.0 * std::numbers::pi / 180.0;
  std::optional<ArenaConfig> arena_;

  std::atomic<bool> busy_{false};
  std::atomic<bool> cancel_{false};
  std::atomic<int> inflight_{0};

  std::mutex scene_mutex_;
  Scene scene_;
  std::mutex state_mutex_;
  OdomState odom_;
  JointSnapshot joints_;
  std::optional<rclcpp::Time> last_odom_stamp_;
  bool scene_reset_ = false;
  std::string legacy_stage_;
  std::array<Camera, 2> cameras_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::CallbackGroup::SharedPtr group_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr legacy_sub_;
  rclcpp_action::Client<ComputePath>::SharedPtr compute_client_;
  rclcpp_action::Client<FollowPath>::SharedPtr follow_client_;
  rclcpp_action::Client<Spin>::SharedPtr spin_client_;
  rclcpp_action::Client<DriveOnHeading>::SharedPtr drive_client_;
  rclcpp_action::Client<BackUp>::SharedPtr backup_client_;
  rclcpp_action::Client<Grasp>::SharedPtr grasp_client_;
  rclcpp::Client<SortArm>::SharedPtr sort_arm_client_;
  rclcpp::Client<CheckReach>::SharedPtr reach_client_;
  rclcpp::Client<Inspect>::SharedPtr inspect_client_;
  rclcpp::Service<VisualStep>::SharedPtr service_;
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<astra::VisualStepNode>(rclcpp::NodeOptions());
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 8);
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
