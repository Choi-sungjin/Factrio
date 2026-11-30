#pragma once

#include <array>
#include <cmath>
#include <optional>

// Closed-form IK for the OpenMANIPULATOR-X on the Waffle Pi, in the base_link frame.
// Port of the tutor's arm_ik.py (verified on this robot). Joints 2-4 rotate about +y, so a
// positive angle tilts the next link forward and down. `pitch` is the gripper angle below horizontal.
namespace factrio_manipulation
{

using Joints = std::array<double, 4>;
using Point = std::array<double, 3>;

struct ArmGeometry
{
  double joint1_x{-0.080}, joint1_y{0.0};  // joint1 axis in base_link
  double shoulder_z{0.1675};               // joint2 height in base_link
  double upper_fwd{0.024}, upper_up{0.128};  // joint2 -> joint3 at zero pose
  double forearm{0.124};                   // joint3 -> joint4
  double tool{0.126};                      // joint4 -> end_effector_link
  std::array<std::array<double, 2>, 4> limits{{
    {-M_PI * 0.9, M_PI * 0.9}, {-2.15, M_PI * 0.5}, {-M_PI * 0.3, 1.65}, {-M_PI * 0.57, M_PI * 0.65}}};
};

class ArmIk
{
public:
  explicit ArmIk(ArmGeometry g = {});

  // end_effector_link position and downward pitch for joint angles q
  Point forward(const Joints & q, double * pitch = nullptr) const;
  // joints that put end_effector_link at p pointing `pitch` below horizontal (elbow up), within limits
  std::optional<Joints> inverse(const Point & p, double pitch) const;
  // smallest distance of any joint to its limit
  double margin(const Joints & q) const;

  const ArmGeometry & geometry() const {return g_;}

private:
  ArmGeometry g_;
  double l1_, upper_elevation_;
};

}  // namespace factrio_manipulation
