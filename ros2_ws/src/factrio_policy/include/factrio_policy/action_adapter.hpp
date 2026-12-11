#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace factrio_policy
{

struct AdapterConfig
{
  // Supported action layouts so single VLA works regardless of tomorrow's revised spec:
  //   5: [j1, j2, j3, j4, gripper]
  //   6: [j1, j2, j3, j4, gripper, status_gate]  (status_gate < -0.5 => HOLD, > 0.5 => DONE)
  //   7: [vx, wz, j1, j2, j3, j4, gripper]
  //   8: [vx, wz, j1, j2, j3, j4, gripper, status_gate]
  size_t expected_dim{5};

  // If true, raw_output arm/gripper/base channels are in [-1, 1] and linearly mapped to [min, max].
  bool raw_is_normalized{false};

  // Base velocity limits (used when expected_dim == 7 or 8)
  double max_linear_vel_mps{0.15};
  double max_angular_vel_rps{0.80};

  // Measured real hardware joint limits (rad) with Wrist-D435 + Pi Camera V2 (2026-12-02 `alimit`), intersected with
  // the ros2_control / URDF limits (factrio_description arm_positions.xacro: joint2 <= 1.5, joint3 >= -1.5): a pose
  // inside the measured range but outside the URDF one is clamped by controller_manager, and an actual position
  // past it deactivates arm_controller (real 20261209-101240, joint2 1.511 > 1.5)
  std::array<std::array<double, 2>, 4> joint_limits{{
    {-3.1032, 3.0986},   // joint1
    {-2.0985, 1.5000},   // joint2 (measured 1.5064, URDF 1.5)
    {-1.5000, 1.5064},   // joint3 (measured -1.5324, URDF -1.5; capped +1.5064 for cable clearance)
    {-1.1965, 1.9313}    // joint4 (Wrist-D435 bracket clearance)
  }};
  double joint_margin_rad{0.03};

  // Gripper opening range in meters (calibrated: closed=-0.0084, open=0.0192, limits=[-0.015, 0.020]).
  double gripper_min_m{-0.015};
  double gripper_max_m{0.020};

  // Maximum per-step joint jump (rad) when current joint state is known.
  double max_step_delta_rad{0.80};

  // 360-deg End-effector workspace safety box in base_link frame (meters) around joint1 (-0.080, 0).
  // Paired with Waffle Pi chassis/wheel/LiDAR keep-out in ActionAdapter::validate().
  double ws_x_min_m{-0.460};
  double ws_x_max_m{0.380};
  double ws_y_abs_max_m{0.385};
  double ws_z_min_m{-0.008};
  double ws_z_max_m{0.420};
};

struct AdapterResult
{
  std::vector<double> command;  // Physical units matching layout
  std::string unit{"rad,rad,rad,rad,m"};
  bool accepted{false};
  bool hold_requested{false};   // True when VLA status_gate signals ambiguous/absent HOLD
  bool done_requested{false};   // True when VLA status_gate signals task completion
  std::string reject_reason;
  std::array<double, 3> ee_pos_base_m{0.0, 0.0, 0.0};
};

class ActionAdapter
{
public:
  explicit ActionAdapter(AdapterConfig cfg = {});

  // Pure function of (raw_output, optional current_arm_joints) so ROS bag replay
  // can deterministically recalculate acceptance/rejection from raw_output alone.
  AdapterResult validate(
    const std::vector<double> & raw_output,
    const std::optional<std::array<double, 4>> & current_arm_joints = std::nullopt) const;

  // Forward kinematics of OpenMANIPULATOR-X on Waffle Pi in base_link frame (meters).
  static std::array<double, 3> forward_kinematics_base(const std::array<double, 4> & q);

  const AdapterConfig & config() const {return cfg_;}

private:
  AdapterConfig cfg_;
};

}  // namespace factrio_policy
