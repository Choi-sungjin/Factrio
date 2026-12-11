#include "factrio_policy/action_adapter.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace factrio_policy
{

ActionAdapter::ActionAdapter(AdapterConfig cfg)
: cfg_(cfg)
{
}

std::array<double, 3> ActionAdapter::forward_kinematics_base(const std::array<double, 4> & q)
{
  constexpr double joint1_x = -0.080;
  constexpr double joint1_y = 0.0;
  constexpr double shoulder_z = 0.1675;
  constexpr double upper_fwd = 0.024;
  constexpr double upper_up = 0.128;
  constexpr double forearm = 0.124;
  constexpr double tool = 0.126;

  const double l1 = std::hypot(upper_fwd, upper_up);
  const double upper_elevation = std::atan2(upper_up, upper_fwd);

  const double ex = l1 * std::cos(upper_elevation - q[1]);
  const double ez = l1 * std::sin(upper_elevation - q[1]);
  const double wx = ex + forearm * std::cos(q[1] + q[2]);
  const double wz = ez - forearm * std::sin(q[1] + q[2]);
  const double pitch = q[1] + q[2] + q[3];
  const double r = wx + tool * std::cos(pitch);
  const double h = wz - tool * std::sin(pitch);

  return {
    joint1_x + r * std::cos(q[0]),
    joint1_y + r * std::sin(q[0]),
    shoulder_z + h
  };
}

AdapterResult ActionAdapter::validate(
  const std::vector<double> & raw_output,
  const std::optional<std::array<double, 4>> & current_arm_joints) const
{
  AdapterResult res;
  const size_t dim = cfg_.expected_dim;
  const bool has_base = (dim == 7 || dim == 8);
  const bool has_gate = (dim == 6 || dim == 8);
  const size_t arm_offset = has_base ? 2 : 0;

  if (has_base && has_gate) {
    res.unit = "m/s,rad/s,rad,rad,rad,rad,m,gate";
  } else if (has_base) {
    res.unit = "m/s,rad/s,rad,rad,rad,rad,m";
  } else if (has_gate) {
    res.unit = "rad,rad,rad,rad,m,gate";
  } else {
    res.unit = "rad,rad,rad,rad,m";
  }

  if (raw_output.size() != dim) {
    std::ostringstream oss;
    oss << "dim_mismatch: expected " << dim << ", got " << raw_output.size();
    res.reject_reason = oss.str();
    return res;
  }

  for (size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(raw_output[i])) {
      std::ostringstream oss;
      oss << "non_finite_value at index " << i;
      res.reject_reason = oss.str();
      return res;
    }
  }

  // Check VLA status gate first (if present): <-0.5 => HOLD (ambiguous/absent), >0.5 => DONE
  if (has_gate) {
    const double gate = raw_output[dim - 1];
    if (gate < -0.5) {
      res.hold_requested = true;
      res.reject_reason = "vla_hold_gate: ambiguous_or_absent_target";
      return res;
    }
    if (gate > 0.5) {
      res.done_requested = true;
    }
  }

  res.command = raw_output;
  if (cfg_.raw_is_normalized) {
    const size_t norm_cols = has_gate ? (dim - 1) : dim;
    for (size_t i = 0; i < norm_cols; ++i) {
      if (raw_output[i] < -1.05 || raw_output[i] > 1.05) {
        std::ostringstream oss;
        oss << "normalized_out_of_range at index " << i << ": " << std::fixed
            << std::setprecision(4) << raw_output[i];
        res.reject_reason = oss.str();
        return res;
      }
    }
    if (has_base) {
      res.command[0] = raw_output[0] * cfg_.max_linear_vel_mps;
      res.command[1] = raw_output[1] * cfg_.max_angular_vel_rps;
    }
    for (size_t j = 0; j < 4; ++j) {
      const double lo = cfg_.joint_limits[j][0] + cfg_.joint_margin_rad;
      const double hi = cfg_.joint_limits[j][1] - cfg_.joint_margin_rad;
      res.command[arm_offset + j] = 0.5 * (raw_output[arm_offset + j] + 1.0) * (hi - lo) + lo;
    }
    res.command[arm_offset + 4] =
      0.5 * (raw_output[arm_offset + 4] + 1.0) * (cfg_.gripper_max_m - cfg_.gripper_min_m) +
      cfg_.gripper_min_m;
  }

  // 0. Base velocity limits check (if mobile VLA mode)
  if (has_base) {
    if (std::abs(res.command[0]) > cfg_.max_linear_vel_mps) {
      std::ostringstream oss;
      oss << "linear_vel_out_of_range: " << std::fixed << std::setprecision(3) << res.command[0]
          << " m/s exceeds +/-" << cfg_.max_linear_vel_mps;
      res.reject_reason = oss.str();
      return res;
    }
    if (std::abs(res.command[1]) > cfg_.max_angular_vel_rps) {
      std::ostringstream oss;
      oss << "angular_vel_out_of_range: " << std::fixed << std::setprecision(3) << res.command[1]
          << " rad/s exceeds +/-" << cfg_.max_angular_vel_rps;
      res.reject_reason = oss.str();
      return res;
    }
  }

  // 1. Joint limits check (with margin)
  for (size_t j = 0; j < 4; ++j) {
    const double lo = cfg_.joint_limits[j][0] + cfg_.joint_margin_rad;
    const double hi = cfg_.joint_limits[j][1] - cfg_.joint_margin_rad;
    const double qj = res.command[arm_offset + j];
    if (qj < lo || qj > hi) {
      std::ostringstream oss;
      oss << "joint" << (j + 1) << "_out_of_limits: " << std::fixed << std::setprecision(4)
          << qj << " rad not in [" << lo << ", " << hi << "]";
      res.reject_reason = oss.str();
      return res;
    }
  }

  // 2. Gripper opening check (rejects e.g. 0.029 m test input)
  const double grip = res.command[arm_offset + 4];
  if (grip < cfg_.gripper_min_m || grip > cfg_.gripper_max_m) {
    std::ostringstream oss;
    oss << "gripper_out_of_range: " << std::fixed << std::setprecision(5) << grip
        << " m not in [" << cfg_.gripper_min_m << ", " << cfg_.gripper_max_m << "]";
    res.reject_reason = oss.str();
    return res;
  }

  // 3. Per-step delta check if current arm joints are available
  if (current_arm_joints.has_value()) {
    const auto & cur = current_arm_joints.value();
    for (size_t j = 0; j < 4; ++j) {
      const double qj = res.command[arm_offset + j];
      const double delta = std::abs(qj - cur[j]);
      if (delta > cfg_.max_step_delta_rad) {
        std::ostringstream oss;
        oss << "step_delta_exceeded on joint" << (j + 1) << ": |" << std::fixed
            << std::setprecision(4) << qj << " - " << cur[j] << "| = " << delta
            << " > " << cfg_.max_step_delta_rad << " rad";
        res.reject_reason = oss.str();
        return res;
      }
    }
  }

  // 4. End-effector workspace box & floor collision check
  const std::array<double, 4> q{
    res.command[arm_offset + 0], res.command[arm_offset + 1],
    res.command[arm_offset + 2], res.command[arm_offset + 3]};
  res.ee_pos_base_m = forward_kinematics_base(q);
  const double x = res.ee_pos_base_m[0];
  const double y = res.ee_pos_base_m[1];
  const double z = res.ee_pos_base_m[2];

  if (x < cfg_.ws_x_min_m || x > cfg_.ws_x_max_m || std::abs(y) > cfg_.ws_y_abs_max_m ||
    z < cfg_.ws_z_min_m || z > cfg_.ws_z_max_m)
  {
    std::ostringstream oss;
    oss << "workspace_violation: ee_base=(" << std::fixed << std::setprecision(3)
        << x << ", " << y << ", " << z << ") m outside box ["
        << cfg_.ws_x_min_m << ".." << cfg_.ws_x_max_m << ", +/-" << cfg_.ws_y_abs_max_m
        << ", " << cfg_.ws_z_min_m << ".." << cfg_.ws_z_max_m << "]";
    res.reject_reason = oss.str();
    return res;
  }

  // 5. 360-deg TurtleBot3 Waffle Pi chassis, drive wheels, & COIN-D4 LiDAR self-collision keep-out!
  const bool in_chassis = (z < 0.132) && (x >= -0.212 && x <= 0.088) && (std::abs(y) <= 0.156);
  const bool in_wheels = (z < 0.068) && (x >= -0.050 && x <= 0.050) && (std::abs(y) <= 0.184);
  const bool in_lidar = (z >= 0.085 && z <= 0.165) && (x >= -0.075 && x <= 0.005) && (std::abs(y) <= 0.048);
  if (in_chassis || in_wheels || in_lidar) {
    std::ostringstream oss;
    oss << "chassis_collision_keepout: ee_base=(" << std::fixed << std::setprecision(3)
        << x << ", " << y << ", " << z << ") m intersects Waffle Pi chassis/wheel/LiDAR";
    res.reject_reason = oss.str();
    return res;
  }

  res.accepted = true;
  return res;
}

}  // namespace factrio_policy
