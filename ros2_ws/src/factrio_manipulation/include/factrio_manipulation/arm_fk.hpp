#pragma once

#include <array>
#include <cmath>

namespace factrio_manipulation
{

struct EndEffectorPose
{
  double x_m{0.0};
  double y_m{0.0};
  double z_m{0.0};
  double pitch_rad{0.0};  // Downward pitch from horizontal (+ = pointing down)
};

// Exact analytical Forward Kinematics for TurtleBot3 Waffle Pi + OpenMANIPULATOR-X
// Matches updated factrio_description URDF (Wrist D435 + Inverted Front Pi Camera V2):
//   base_link -> link1        : (-0.092, 0.0, 0.091)
//   link1 -> link2 (joint1 Z) : ( 0.012, 0.0, 0.017)
//   link2 -> link3 (joint2 Y) : ( 0.000, 0.0, 0.0595) -> shoulder pivot (-0.080, 0.0, 0.1675)
//   link3 -> link4 (joint3 Y) : ( 0.024, 0.0, 0.128)
//   link4 -> link5 (joint4 Y) : ( 0.124, 0.0, 0.000)
//   link5 -> end_effector     : ( 0.126, 0.0, 0.000)
//   link5 -> wrist D435 screw : ( 0.03254423, 0.0, 0.05809733), pitch = +pi/6 (30 deg down)
inline EndEffectorPose computeEndEffectorFk(const std::array<double, 4> & q)
{
  constexpr double kShoulderX = -0.092 + 0.012;           // -0.080 m
  constexpr double kShoulderZ = 0.091 + 0.017 + 0.0595;   //  0.1675 m

  const double q1 = q[0];
  const double q2 = q[1];
  const double q23 = q[1] + q[2];
  const double q234 = q[1] + q[2] + q[3];

  const double r3 = 0.024 * std::cos(q2) + 0.128 * std::sin(q2);
  const double z3 = kShoulderZ - 0.024 * std::sin(q2) + 0.128 * std::cos(q2);

  const double r4 = r3 + 0.124 * std::cos(q23);
  const double z4 = z3 - 0.124 * std::sin(q23);

  const double r_ee = r4 + 0.126 * std::cos(q234);
  const double z_ee = z4 - 0.126 * std::sin(q234);

  EndEffectorPose out;
  out.x_m = kShoulderX + r_ee * std::cos(q1);
  out.y_m = r_ee * std::sin(q1);
  out.z_m = z_ee;
  out.pitch_rad = q234;
  return out;
}

inline EndEffectorPose computeWristCameraFk(const std::array<double, 4> & q)
{
  constexpr double kShoulderX = -0.080;
  constexpr double kShoulderZ = 0.1675;
  constexpr double kCamTiltRad = M_PI / 6.0;  // 30 deg downward tilt on wrist_bracket
  // camera_link origin in link5: screw (0.03254423, 0, 0.05809733) + rotated (0.0106, 0.0175, 0.0125)
  constexpr double kCamX5 = 0.03254423 + 0.0106 * 0.8660254038 + 0.0125 * 0.5;   // 0.04797 m
  constexpr double kCamY5 = 0.0175;
  constexpr double kCamZ5 = 0.05809733 - 0.0106 * 0.5 + 0.0125 * 0.8660254038;   // 0.06362 m

  const double q1 = q[0];
  const double q2 = q[1];
  const double q23 = q[1] + q[2];
  const double q234 = q[1] + q[2] + q[3];

  const double r3 = 0.024 * std::cos(q2) + 0.128 * std::sin(q2);
  const double z3 = kShoulderZ - 0.024 * std::sin(q2) + 0.128 * std::cos(q2);
  const double r4 = r3 + 0.124 * std::cos(q23);
  const double z4 = z3 - 0.124 * std::sin(q23);

  const double r_cam = r4 + kCamX5 * std::cos(q234) + kCamZ5 * std::sin(q234);
  const double z_cam = z4 - kCamX5 * std::sin(q234) + kCamZ5 * std::cos(q234);

  EndEffectorPose out;
  out.x_m = kShoulderX + r_cam * std::cos(q1) - kCamY5 * std::sin(q1);
  out.y_m = r_cam * std::sin(q1) + kCamY5 * std::cos(q1);
  out.z_m = z_cam;
  out.pitch_rad = q234 + kCamTiltRad;
  return out;
}

// Gravity torque [N*m] pulling each pitch joint (+Y axis = downward droop)
// Matches updated URDF masses (commit f251c10):
//   link3: 0.13851 kg, CoM (0.01031, 0, 0.10170)
//   link4: 0.13275 kg, CoM (0.09091, 0, 0.00022)
//   wrist assembly (link5 0.14328 + fingers 0.04400 + wrist_bracket & bolts 0.01211 + D435 0.07200)
//         = 0.271386 kg, combined CoM in link5 = (0.050279, 0.0, 0.025440) m
inline std::array<double, 4> computeGravityTorquesNm(
  const std::array<double, 4> & q, double payload_kg = 0.0)
{
  constexpr double kG = 9.81;
  constexpr double kM3 = 0.13851;
  constexpr double kM4 = 0.13275;
  constexpr double kM5 = 0.271386;

  const double q2 = q[1];
  const double q23 = q[1] + q[2];
  const double q234 = q[1] + q[2] + q[3];

  const double r_j3 = 0.024 * std::cos(q2) + 0.128 * std::sin(q2);
  const double r_j4 = r_j3 + 0.124 * std::cos(q23);
  const double r_ee = r_j4 + 0.126 * std::cos(q234);

  const double r_c3 = 0.01031 * std::cos(q2) + 0.10170 * std::sin(q2);
  const double r_c4 = r_j3 + 0.09091 * std::cos(q23) + 0.00022 * std::sin(q23);
  const double r_c5 = r_j4 + 0.050279 * std::cos(q234) + 0.025440 * std::sin(q234);

  const double tau2 = kG * (kM3 * r_c3 + kM4 * r_c4 + kM5 * r_c5 + payload_kg * r_ee);
  const double tau3 = kG * (kM4 * (r_c4 - r_j3) + kM5 * (r_c5 - r_j3) + payload_kg * (r_ee - r_j3));
  const double tau4 = kG * (kM5 * (r_c5 - r_j4) + payload_kg * (r_ee - r_j4));

  return {0.0, tau2, tau3, tau4};
}

inline std::array<double, 4> compensateGravitySag(
  const std::array<double, 4> & q_desired,
  const std::array<double, 4> & k_sag_rad_per_nm,
  double payload_kg = 0.0)
{
  const auto tau = computeGravityTorquesNm(q_desired, payload_kg);
  std::array<double, 4> q_cmd = q_desired;
  for (size_t j = 1; j < 4; ++j) {
    q_cmd[j] = q_desired[j] - k_sag_rad_per_nm[j] * tau[j];
  }
  return q_cmd;
}

}  // namespace factrio_manipulation
