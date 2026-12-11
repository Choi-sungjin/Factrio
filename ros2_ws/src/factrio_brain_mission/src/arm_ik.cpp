#include <algorithm>
#include <cmath>

#include "factrio_brain_mission/arm_ik.hpp"

namespace factrio_brain_mission
{

ArmIk::ArmIk(ArmGeometry g)
: g_(g), l1_(std::hypot(g.upper_fwd, g.upper_up)), upper_elevation_(std::atan2(g.upper_up, g.upper_fwd))
{
}

Point ArmIk::forward(const Joints & q, double * pitch) const
{
  const double ex = l1_ * std::cos(upper_elevation_ - q[1]);
  const double ez = l1_ * std::sin(upper_elevation_ - q[1]);
  const double wx = ex + g_.forearm * std::cos(q[1] + q[2]);
  const double wz = ez - g_.forearm * std::sin(q[1] + q[2]);
  const double p = q[1] + q[2] + q[3];
  const double r = wx + g_.tool * std::cos(p);
  const double h = wz - g_.tool * std::sin(p);
  if (pitch) {*pitch = p;}
  return {g_.joint1_x + r * std::cos(q[0]), g_.joint1_y + r * std::sin(q[0]), g_.shoulder_z + h};
}

std::optional<Joints> ArmIk::inverse(const Point & p, double pitch) const
{
  const double q1 = std::atan2(p[1] - g_.joint1_y, p[0] - g_.joint1_x);
  const double r = std::hypot(p[0] - g_.joint1_x, p[1] - g_.joint1_y);
  const double wr = r - g_.tool * std::cos(pitch);
  const double wh = p[2] - g_.shoulder_z + g_.tool * std::sin(pitch);
  const double d2 = wr * wr + wh * wh;
  const double c = (d2 - l1_ * l1_ - g_.forearm * g_.forearm) / (2 * l1_ * g_.forearm);
  if (std::abs(c) > 1.0) {
    return std::nullopt;
  }
  const double bend = std::acos(c);  // elbow up: forearm below the upper arm direction
  const double upper = std::atan2(wh, wr) +
    std::atan2(g_.forearm * std::sin(bend), l1_ + g_.forearm * std::cos(bend));
  const double forearm = upper - bend;
  const double q2 = upper_elevation_ - upper;
  const double q3 = -forearm - q2;
  const double q4 = pitch - q2 - q3;
  const Joints q{q1, q2, q3, q4};
  for (size_t i = 0; i < 4; ++i) {
    if (q[i] < g_.limits[i][0] || q[i] > g_.limits[i][1]) {
      return std::nullopt;
    }
  }
  return q;
}

double ArmIk::margin(const Joints & q) const
{
  double m = 1e9;
  for (size_t i = 0; i < 4; ++i) {
    m = std::min({m, q[i] - g_.limits[i][0], g_.limits[i][1] - q[i]});
  }
  return m;
}

}  // namespace factrio_brain_mission
