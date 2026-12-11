// Nav2 costmap layer: floor trash marked by the camera search -> lethal discs in the costmap.
//
// The LiDAR plane is 142 mm above the floor, so a standing 250 mL can (133 mm) and anything lying down
// is invisible to the obstacle layer (measured on the real robot and in Isaac, 2026-12-04; a standing
// PET bottle shows only 2 beams at 0.55 m). Without this layer Nav2 plans straight over the trash.
//
// Input: factrio_interfaces/TrashTargets (the merged registry, map frame). Every message replaces the
// whole set, so a picked / deleted target disappears on the next update. Each target becomes a lethal
// disc of radius r = max(length, width) / 2 + padding_m, ringed by INSCRIBED cost out to r + clearance_m
// (robot inscribed radius), then a cost slope (INSCRIBED-1) * exp(-cost_scaling_factor * (d - R)) out to
// R + gradient_m. Without the slope the cost dropped to 0 right at R, so Navfn (a point) planned along that
// edge while MPPI / path validation (the 26 cm footprint) rejected it: paths reset every second and MPPI
// soft-reset in place. The slope keeps paths off trash where there is room, still lets them through gaps. Trash is
// low and is approached on purpose, so it does NOT get the wall inflation (0.27-0.30 m), which closed
// whole corridors between items. Targets whose status is in skip_status (picked, approaching = the one
// being driven to right now) are not drawn.
// The layer has no grid of its own: discs are re-drawn into the master grid every cycle (never lowering
// a cost), and the update bounds cover the previous discs too so removed ones are cleared.
//
// Plugin order: [..., obstacle/voxel layer, inflation_layer, trash_layer] (after inflation on purpose).

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "factrio_interfaces/msg/trash_targets.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav2_ros_common/node_utils.hpp"
#include "nav2_ros_common/qos_profiles.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace factrio_navigation
{

class TrashMarkLayer : public nav2_costmap_2d::Layer
{
public:
  void onInitialize() override
  {
    auto node = node_.lock();
    if (!node) {
      throw std::runtime_error("TrashMarkLayer: failed to lock node");
    }
    nav2::declare_parameter_if_not_declared(node, name_ + ".enabled", rclcpp::ParameterValue(true));
    nav2::declare_parameter_if_not_declared(
      node, name_ + ".targets_topic", rclcpp::ParameterValue(std::string("/trash_search_node/targets")));
    nav2::declare_parameter_if_not_declared(node, name_ + ".padding_m", rclcpp::ParameterValue(0.02));
    nav2::declare_parameter_if_not_declared(node, name_ + ".min_radius_m", rclcpp::ParameterValue(0.03));
    nav2::declare_parameter_if_not_declared(node, name_ + ".clearance_m", rclcpp::ParameterValue(0.16));
    nav2::declare_parameter_if_not_declared(node, name_ + ".gradient_m", rclcpp::ParameterValue(0.0));
    nav2::declare_parameter_if_not_declared(node, name_ + ".cost_scaling_factor", rclcpp::ParameterValue(10.0));
    nav2::declare_parameter_if_not_declared(
      node, name_ + ".skip_status",
      rclcpp::ParameterValue(std::vector<std::string>{"picked", "approaching", "gone"}));
    nav2::declare_parameter_if_not_declared(node, name_ + ".transform_tolerance_s", rclcpp::ParameterValue(0.3));
    // box: draw each target as its length_m x width_m rectangle (long side along yaw_rad) instead of a disc
    nav2::declare_parameter_if_not_declared(node, name_ + ".box", rclcpp::ParameterValue(false));

    node->get_parameter(name_ + ".enabled", enabled_);
    std::string topic;
    node->get_parameter(name_ + ".targets_topic", topic);
    node->get_parameter(name_ + ".padding_m", padding_m_);
    node->get_parameter(name_ + ".min_radius_m", min_radius_m_);
    node->get_parameter(name_ + ".clearance_m", clearance_m_);
    node->get_parameter(name_ + ".gradient_m", gradient_m_);
    node->get_parameter(name_ + ".cost_scaling_factor", cost_scaling_factor_);
    node->get_parameter(name_ + ".skip_status", skip_status_);
    node->get_parameter(name_ + ".transform_tolerance_s", transform_tolerance_s_);
    node->get_parameter(name_ + ".box", box_);
    global_frame_ = layered_costmap_->getGlobalFrameID();

    sub_ = node->create_subscription<factrio_interfaces::msg::TrashTargets>(
      joinWithParentNamespace(topic),
      [this](factrio_interfaces::msg::TrashTargets::ConstSharedPtr msg) {on_targets(msg);},
      // transient_local: a costmap started after the search still gets the last registry
      nav2::qos::LatchedSubscriptionQoS(1), callback_group_);

    RCLCPP_INFO(
      logger_, "TrashMarkLayer %s: %s -> %s, padding %.3f m, min radius %.3f m, clearance %.3f m, "
      "gradient %.3f m (scaling %.1f)%s", name_.c_str(), topic.c_str(), global_frame_.c_str(), padding_m_,
      min_radius_m_, clearance_m_, gradient_m_, cost_scaling_factor_, box_ ? ", boxes" : "");
    current_ = true;
  }

  void reset() override {}
  bool isClearable() override {return false;}  // marks come from the camera, not from clearing rays

  void updateBounds(
    double, double, double, double * min_x, double * min_y, double * max_x, double * max_y) override
  {
    std::vector<Target> targets_snap;
    const bool en = enabled_;
    if (en) {
      std::lock_guard<std::mutex> lock(mutex_);
      targets_snap = targets_;
    }
    // Transform targets outside mutex_ so TF lookupTransform() never blocks on_targets() callbacks!
    // Look up each source frame at most once per cycle; if TF is temporarily unavailable, keep previous discs_.
    std::vector<Disc> discs;
    bool tf_failed = false;
    if (en) {
      discs.reserve(targets_snap.size());
      std::string cached_frame;
      geometry_msgs::msg::TransformStamped cached_tf;
      bool have_cached_tf = false;
      for (const auto & t : targets_snap) {
        if (t.frame.empty() || t.frame == global_frame_) {
          discs.push_back({t.x, t.y, t.r, t.box, t.hl, t.hw, t.yaw});
          continue;
        }
        if (!have_cached_tf || cached_frame != t.frame) {
          if (!lookup_frame_tf(t.frame, cached_tf)) {
            tf_failed = true;
            break;
          }
          cached_frame = t.frame;
          have_cached_tf = true;
        }
        discs.push_back(apply_tf(t, cached_tf));
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (tf_failed) {
      for (const auto & d : discs_) {
        const double R = d.r + clearance_m_ + gradient_m_;
        *min_x = std::min(*min_x, d.x - R);
        *min_y = std::min(*min_y, d.y - R);
        *max_x = std::max(*max_x, d.x + R);
        *max_y = std::max(*max_y, d.y + R);
      }
      return;
    }
    // Previous discs too: a removed target must be redrawn as free (the master grid resets only
    // inside the bounds).
    for (const auto * set : {&discs_, &discs}) {
      for (const auto & d : *set) {
        const double R = d.r + clearance_m_ + gradient_m_;
        *min_x = std::min(*min_x, d.x - R);
        *min_y = std::min(*min_y, d.y - R);
        *max_x = std::max(*max_x, d.x + R);
        *max_y = std::max(*max_y, d.y + R);
      }
    }
    discs_ = std::move(discs);
  }

  void updateCosts(nav2_costmap_2d::Costmap2D & master, int min_i, int min_j, int max_i, int max_j) override
  {
    if (!enabled_) {
      return;
    }
    std::vector<Disc> discs_snap;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      discs_snap = discs_;
    }
    const double res = master.getResolution();
    for (const auto & d : discs_snap) {
      const double R = d.r + clearance_m_;
      const double G = R + gradient_m_;
      int i0, j0, i1, j1;
      master.worldToMapEnforceBounds(d.x - G, d.y - G, i0, j0);
      master.worldToMapEnforceBounds(d.x + G, d.y + G, i1, j1);
      i0 = std::max(i0, min_i);
      j0 = std::max(j0, min_j);
      i1 = std::min(i1, max_i - 1);
      j1 = std::min(j1, max_j - 1);
      // A cell is marked when its centre is inside the disc / box, or the shape centre is inside the cell
      // (a 3 cm radius still marks at least one cell at 5 cm resolution). e = distance from the shape edge.
      const double c = std::cos(d.yaw), s = std::sin(d.yaw);
      for (int j = j0; j <= j1; ++j) {
        for (int i = i0; i <= i1; ++i) {
          double wx, wy;
          master.mapToWorld(i, j, wx, wy);
          const double dx = wx - d.x, dy = wy - d.y;
          double e;
          if (d.box) {
            const double lx = std::abs(c * dx + s * dy) - d.hl, ly = std::abs(-s * dx + c * dy) - d.hw;
            e = (lx <= 0.0 && ly <= 0.0) ? -1.0 : std::hypot(std::max(lx, 0.0), std::max(ly, 0.0));
          } else {
            e = std::hypot(dx, dy) - d.r;
          }
          unsigned char cost = nav2_costmap_2d::FREE_SPACE;
          if (e <= 0.0 || (std::abs(dx) <= 0.5 * res && std::abs(dy) <= 0.5 * res)) {
            cost = nav2_costmap_2d::LETHAL_OBSTACLE;
          } else if (e <= clearance_m_) {
            cost = nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
          } else if (e <= clearance_m_ + gradient_m_) {
            cost = static_cast<unsigned char>(
              (nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE - 1) *
              std::exp(-cost_scaling_factor_ * (e - clearance_m_)));
          }
          const unsigned char old = master.getCost(i, j);
          // Only a physical LETHAL obstacle may overwrite NO_INFORMATION; non-lethal gradient/clearance must preserve
          // unknown space so allow_unknown: false cannot plan through unknown cells beside a mark.
          const bool overwrite_unknown =
            (old == nav2_costmap_2d::NO_INFORMATION && cost == nav2_costmap_2d::LETHAL_OBSTACLE);
          if (cost != nav2_costmap_2d::FREE_SPACE &&
            (overwrite_unknown || (old != nav2_costmap_2d::NO_INFORMATION && old < cost)))
          {
            master.setCost(i, j, cost);
          }
        }
      }
    }
  }

private:
  struct Target
  {
    std::string frame;
    double x, y, r;            // r: disc radius, or the box half diagonal (bounds)
    bool box;
    double hl, hw, yaw;        // box half length (along yaw), half width, long-side direction
  };
  struct Disc
  {
    double x, y, r;
    bool box;
    double hl, hw, yaw;
  };

  void on_targets(factrio_interfaces::msg::TrashTargets::ConstSharedPtr msg)
  {
    std::vector<Target> targets;
    for (const auto & t : msg->targets) {
      if (std::find(skip_status_.begin(), skip_status_.end(), t.status) != skip_status_.end()) {
        continue;
      }
      if (box_) {
        const double hl = 0.5 * std::max(t.length_m, 0.0) + padding_m_, hw = 0.5 * std::max(t.width_m, 0.0) + padding_m_;
        targets.push_back({msg->header.frame_id, t.position.x, t.position.y, std::hypot(hl, hw), true, hl, hw,
          std::isfinite(t.yaw_rad) ? t.yaw_rad : 0.0});
        continue;
      }
      const double half = 0.5 * std::max(t.length_m, t.width_m);
      const double r = std::max(std::isfinite(half) ? half : 0.0, min_radius_m_) + padding_m_;
      targets.push_back({msg->header.frame_id, t.position.x, t.position.y, r, false, 0.0, 0.0, 0.0});
    }
    std::lock_guard<std::mutex> lock(mutex_);
    targets_ = std::move(targets);
  }

  bool lookup_frame_tf(const std::string & src_frame, geometry_msgs::msg::TransformStamped & tf)
  {
    try {  // time 0 = latest: marks are static in the map
      tf = tf_->lookupTransform(global_frame_, src_frame, tf2::TimePointZero,
        tf2::durationFromSec(transform_tolerance_s_));
      return true;
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(
        logger_, *clock_, 5000, "TrashMarkLayer %s: %s -> %s: %s", name_.c_str(), src_frame.c_str(),
        global_frame_.c_str(), e.what());
      return false;
    }
  }

  static Disc apply_tf(const Target & t, const geometry_msgs::msg::TransformStamped & tf)
  {
    // box yaw turns with the frame too (local costmap = odom: map->odom yaw is the start heading + AMCL drift)
    const auto & q = tf.transform.rotation;
    const double fyaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    const double c = std::cos(fyaw), s = std::sin(fyaw);
    return {tf.transform.translation.x + c * t.x - s * t.y, tf.transform.translation.y + s * t.x + c * t.y, t.r, t.box,
      t.hl, t.hw, t.yaw + fyaw};
  }

  nav2::Subscription<factrio_interfaces::msg::TrashTargets>::SharedPtr sub_;
  std::mutex mutex_;
  std::vector<Target> targets_;
  std::vector<Disc> discs_;  // drawn in the last cycle, global frame
  std::string global_frame_;
  std::vector<std::string> skip_status_;
  double padding_m_{0.02}, min_radius_m_{0.03}, clearance_m_{0.16}, transform_tolerance_s_{0.3};
  double gradient_m_{0.0}, cost_scaling_factor_{10.0};
  bool box_{false};
};

}  // namespace factrio_navigation

PLUGINLIB_EXPORT_CLASS(factrio_navigation::TrashMarkLayer, nav2_costmap_2d::Layer)
